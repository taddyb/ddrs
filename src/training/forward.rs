//! One forward pass — direct-param path (verification) and MLP path
//! (training). Plus the scatter_add-by-group helper that turns the MC
//! engine's `(N, T)` output into per-gauge `(G, T)` via the
//! `outflow_idx`-derived `flat_indices` + `group_ids`.

use burn::backend::Autodiff;
use burn::tensor::{backend::Backend, IndexingUpdateOp, Int, Tensor, TensorData};

use crate::config::Config;
use crate::data::dataset::{RoutingTensors, StageBatch};
use crate::data::store::ReservoirRows;
use crate::routing::mmc::{DamRelease, FloodPool, MuskingumCunge, RoutingInputs, RuleCurve, SpatialParameters};
use crate::routing::utils::denormalize;
use crate::training::gate::leakance_gate;

/// Gather + grouped sum: `output[g, t] = sum_{k : group_ids[k] == g} runoff[flat_indices[k], t]`.
///
/// Mirrors DDR `~/projects/ddr/src/ddr/routing/mmc.py:401-410`. Used to
/// extract per-gauge predictions from the engine's all-segments output.
pub fn scatter_add_by_group<B: Backend>(
    runoff: Tensor<B, 2>,             // (N, T)
    flat_indices: Tensor<B, 1, Int>,  // (K,)
    group_ids: Tensor<B, 1, Int>,     // (K,)
    num_gauges: usize,
) -> Tensor<B, 2> {
    // 1. Gather rows: (K, T).
    let gathered = runoff.select(0, flat_indices);
    let [k, t] = gathered.dims();

    // 2. Expand group_ids from (K,) to (K, T) so scatter indices match values shape.
    let group_2d = group_ids.unsqueeze_dim::<2>(1).expand([k, t]);

    // 3. Scatter-add into (G, T) output.
    let zeros = Tensor::<B, 2>::zeros([num_gauges, t], &gathered.device());
    zeros.scatter(0, group_2d, gathered, IndexingUpdateOp::Add)
}

// ---------------------------------------------------------------------------
// Reach subdivision: parent -> sub-reach gather
// ---------------------------------------------------------------------------

/// Row → parent index for a subdivided network, or `None` when there is nothing
/// to gather.
///
/// `parent_offset` is the reach-subdivision map in the batch's compressed
/// space: parent `p` owns rows `[off[p], off[p + 1])`. One row per parent means
/// the map is the identity, and returning `None` makes the caller skip the
/// gather **entirely** rather than run `select` with an identity index — that is
/// what keeps `params.subdivision.enabled: false` byte-identical.
fn parent_row_index(parent_offset: Option<&Vec<i32>>, n_rows: usize) -> Option<Vec<i32>> {
    let off = parent_offset?;
    let n_parent = off.len().checked_sub(1)?;
    if n_parent == n_rows {
        return None;
    }
    let mut idx: Vec<i32> = Vec::with_capacity(n_rows);
    for (p, w) in off.windows(2).enumerate() {
        for _ in w[0]..w[1] {
            idx.push(p as i32);
        }
    }
    debug_assert_eq!(
        idx.len(),
        n_rows,
        "parent_offset covers {} rows but the network has {n_rows}",
        idx.len()
    );
    Some(idx)
}

/// Expand every KAN output from parent resolution `[N_parent]` onto the
/// routing's sub-reach resolution `[n_rows]`.
///
/// The head is run ONCE per MERIT reach. Sub-reaches inherit their parent's
/// hydraulics — `n`, `p_spatial`, `q_spatial`, slope — because MERIT carries no
/// within-reach variation, so duplicating the attribute rows would cost ~5x the
/// head compute at `max_pieces: 8` for numerically identical outputs.
///
/// `select`'s backward is a **scatter-add**, so a parent receives the SUMMED
/// gradient from all of its pieces. That is the correct semantics for a shared
/// parameter (a broadcast that only forwarded one piece's gradient would not
/// be), and `tests/subdivision_integration.rs::gradient_sums_back_to_the_parent`
/// pins it.
///
/// Returns `params` untouched — no op recorded on the tape — when the network
/// is not subdivided.
#[doc(hidden)]
pub fn gather_params_to_subreaches<B: Backend>(
    params: std::collections::HashMap<String, Tensor<B, 1>>,
    parent_offset: Option<&Vec<i32>>,
    n_rows: usize,
    device: &B::Device,
) -> std::collections::HashMap<String, Tensor<B, 1>> {
    let Some(idx) = parent_row_index(parent_offset, n_rows) else {
        return params;
    };
    let idx = Tensor::<B, 1, Int>::from_data(TensorData::from(idx.as_slice()), device);
    params
        .into_iter()
        .map(|(name, t)| {
            let gathered = t.select(0, idx.clone());
            (name, gathered)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// FrozenParams + forward_with_frozen_params
// ---------------------------------------------------------------------------

/// Scalar constants applied uniformly across every reach. Used for V1/V2
/// verification tests. **The numeric values are mirrored in
/// `scripts/dump_ddr_loss.py` — keep both in sync.**
pub struct FrozenParams {
    pub n: Vec<f32>,         // length N
    pub q_spatial: Vec<f32>, // length N
    pub p_spatial: Vec<f32>, // length N
}

/// V1/V2 verification constants. Uniform across all reaches.
pub const FROZEN_N: f32 = 0.05;
pub const FROZEN_Q_SPATIAL: f32 = 0.5;
pub const FROZEN_P_SPATIAL: f32 = 21.0;

impl FrozenParams {
    pub fn constant(n_reaches: usize) -> Self {
        Self {
            n:         std::iter::repeat_n(FROZEN_N,         n_reaches).collect(),
            q_spatial: std::iter::repeat_n(FROZEN_Q_SPATIAL, n_reaches).collect(),
            p_spatial: std::iter::repeat_n(FROZEN_P_SPATIAL, n_reaches).collect(),
        }
    }
}

/// Inverse of `src/routing/utils.rs::denormalize`.
///
/// Converts a physical parameter value back to normalized [0, 1] so it can
/// be fed into `MuskingumCunge::setup_inputs`. The log-space lower bound comes
/// from the same `src/routing/utils.rs::log_space_lower` helper `denormalize`
/// uses, so the two directions cannot drift apart.
///
/// `pub` (not `pub(crate)`): callers in `src/bin/*.rs` are separate crates
/// that depend on `ddrs` externally, so crate-visibility isn't enough.
pub fn physical_to_normalized(values: &[f32], range: [f32; 2], log_space: bool) -> Vec<f32> {
    let [lo, hi] = range;
    if log_space {
        let log_lo = crate::routing::utils::log_space_lower(lo);
        let log_hi = hi.ln();
        values
            .iter()
            .map(|&v| (v.ln() - log_lo) / (log_hi - log_lo))
            .collect()
    } else {
        values
            .iter()
            .map(|&v| (v - lo) / (hi - lo))
            .collect()
    }
}

/// The NORMALIZED constant the engine should see for a head output that is
/// not learned: `params.defaults[name]` (physical) mapped into the parameter's
/// box exactly as `denormalize` will map it back. Config load guarantees the
/// default exists and lies inside the range when the output is absent from
/// `kan_head.learnable_parameters` (`validate_fixed_q_spatial`).
pub fn fixed_output_normalized<B: Backend>(
    cfg: &Config,
    name: &str,
    range: [f32; 2],
    n: usize,
    device: &B::Device,
) -> Tensor<B, 1> {
    let phys = *cfg
        .params
        .defaults
        .get(name)
        .unwrap_or_else(|| panic!("head has no `{name}` output and params.defaults has no `{name}`"));
    let log = cfg.params.log_space_parameters.iter().any(|s| s == name);
    let v = physical_to_normalized(&[phys], range, log)[0];
    Tensor::full([n], v, device)
}

/// Arm a batch's dam rows (`params.use_reservoirs`, `.claude/RESERVOIRS.md`)
/// on an engine that has just run `setup_inputs`. Every engine built for a
/// dataset batch calls this, so the rows
/// `data::store::reservoirs::map_reservoir_rows` mapped from that batch's
/// COMID order reach train, eval and probe forwards alike. No-op when
/// `use_reservoirs` is false.
///
/// By what the rows carry:
/// - `features` (`reservoir_release: learned`): `release_head` runs on them
///   (`nn::release_head::release_params`, autodiff alive) and the dams are
///   armed with `MuskingumCunge::set_dam_release`, so `T0`, `a`, `b` train.
///   Panics without a release head: a learned table must be resolved
///   (`training::release_eval`) before any forward that has none.
/// - `seasonal` (a fixed table with `a`, `b`): `set_dam_release` with
///   constant tensors.
/// - neither (option C): `set_reservoir_rows`, byte-identical to before.
///
/// `window_start` / `n_hours` place the batch's lateral-inflow rows in the
/// year for the seasonal phase (`routing::release::seasonal_phase`).
/// `window_start` also decides which dams exist: a dam is armed only when the
/// window starts on or after 1 January of its completion year
/// (`data::store::reservoirs::dam_is_active`); an unbuilt dam's reach routes
/// as a channel.
pub fn apply_reservoir_rows<I: Backend>(
    cfg: &Config,
    engine: &mut MuskingumCunge<I>,
    rows: Option<&ReservoirRows>,
    window_start: chrono::NaiveDate,
    n_hours: usize,
    release_head: Option<&KanHead<Autodiff<I>>>,
) {
    apply_reservoir_rows_with(cfg, engine, rows, window_start, n_hours, release_head, None);
}

/// [`apply_reservoir_rows`] with the learned release's per-dam parameters
/// (`release_head.rule_curve` / `per_dam_t0`; `crate::nn::dam_params`),
/// gathered at each batch dam's feature-table row (`ReservoirRows::table_index`):
/// the rule-curve coefficients `rule_curve_max·tanh(θ)` with the table's
/// `Ibar`, and `T0 = T0_head·exp(δ)`. A fixed table carrying rule-curve
/// columns (the resolved test-phase table) arms the same rule curve from
/// constants. Panics when a learned config with either option reaches a
/// forward without `dams`, as it does without a release head.
pub fn apply_reservoir_rows_with<I: Backend>(
    cfg: &Config,
    engine: &mut MuskingumCunge<I>,
    rows: Option<&ReservoirRows>,
    window_start: chrono::NaiveDate,
    n_hours: usize,
    release_head: Option<&KanHead<Autodiff<I>>>,
    dams: Option<&crate::nn::dam_params::DamParams<Autodiff<I>>>,
) {
    if !cfg.params.use_reservoirs {
        return;
    }
    let rows = rows.expect(
        "params.use_reservoirs is true but the batch carries no reservoir rows; \
         build it with a MeritGagesDataset opened from the same config",
    );
    // Completion year: only the dams built by the window's start are dam rows
    // for this window; the others route as ordinary channels. Equal to `rows`
    // when every dam is built (or the table has no years), so the pre-year
    // behaviour is unchanged. Decided per window (90 d) / test chunk (15 d)
    // from its start date: NID resolves a year, not a day.
    let active = rows.active_on(window_start);
    let rows = &active;
    let device = engine_device(engine);
    // Replace or additive dam row (`release_head.dam_row`; `Replace` for any
    // config without the block). The resolved test-phase table takes the
    // same row as training, since it is routed from the same config.
    let dam_row = cfg.dam_row();
    let release = if let Some(features) = rows.features.as_ref() {
        let head = release_head.expect(
            "reservoir_release: learned rows reached a forward without a release head; \
             resolve the learned release into a fixed table first \
             (training::release_eval::resolve_learned_release)",
        );
        if rows.rows.is_empty() {
            return;
        }
        let (n, f) = features.dim();
        let x = Tensor::<Autodiff<I>, 1>::from_floats(
            features.as_standard_layout().as_slice().expect("standard layout"),
            &device,
        )
        .reshape([n, f]);
        let p = crate::nn::release_head::release_params(head, x, &cfg.params.parameter_ranges);
        // Per-dam free parameters, at each batch dam's feature-table row.
        let section = cfg.release_head.as_ref();
        let (rule_on, t0_on) = section.map_or((false, false), |s| (s.rule_curve, s.per_dam_t0));
        let per_dam = (rule_on || t0_on).then(|| {
            let d = dams.expect(
                "release_head.rule_curve / per_dam_t0 rows reached a forward without the \
                 per-dam parameters (training::driver::DamTrainer); resolve the learned \
                 release into a fixed table first",
            );
            assert_eq!(rows.table_index.len(), rows.rows.len(), "learned rows carry their table rows");
            (d, crate::nn::dam_params::table_index::<Autodiff<I>>(&rows.table_index, &device))
        });
        let t0_days = match (&per_dam, t0_on) {
            (Some((d, idx)), true) => {
                p.t0_days * d.t0_factor(idx.clone()).expect("per_dam_t0 carries delta")
            }
            _ => p.t0_days,
        };
        let rule_curve = match (&per_dam, rule_on) {
            (Some((d, idx)), true) => {
                assert_eq!(
                    rows.inflow_mean.len(),
                    rows.rows.len(),
                    "release_head.rule_curve needs the table's inflow_mean_m3s (checked at dataset open)"
                );
                let max = section.expect("rule_on").rule_curve_max;
                Some(RuleCurve {
                    coeffs: d.coefficients(idx.clone(), max).expect("rule_curve carries theta"),
                    inflow_mean: Tensor::<Autodiff<I>, 1>::from_floats(rows.inflow_mean.as_slice(), &device),
                    phase0: crate::routing::release::rule_curve_phase_start(window_start),
                })
            }
            _ => None,
        };
        DamRelease {
            rows: rows.rows.clone(),
            t0_days,
            seasonal: p.seasonal,
            phase: vec![],
            dam_row,
            rule_curve,
        }
    } else if rows.seasonal.is_some() || rows.rule_curve.is_some() {
        // A seasonal fixed table, or one carrying a (resolved) rule curve:
        // the release path with constant tensors.
        if rows.rows.is_empty() {
            return;
        }
        let t = |v: &[f32]| Tensor::<Autodiff<I>, 1>::from_floats(v, &device);
        let rule_curve = rows.rule_curve.as_ref().map(|c| {
            assert_eq!(rows.inflow_mean.len(), rows.rows.len(), "a rule-curve table carries Ibar");
            let flat: Vec<f32> = c.iter().flatten().copied().collect();
            RuleCurve {
                coeffs: t(&flat).reshape([c.len(), 4]),
                inflow_mean: t(&rows.inflow_mean),
                phase0: crate::routing::release::rule_curve_phase_start(window_start),
            }
        });
        DamRelease {
            rows: rows.rows.clone(),
            t0_days: t(&rows.t_days),
            seasonal: rows.seasonal.as_ref().map(|(a, b)| (t(a), t(b))),
            phase: vec![],
            dam_row,
            rule_curve,
        }
    } else {
        engine
            .set_reservoir_rows_as(&rows.rows, &rows.t_days, dam_row)
            .expect("reservoir rows are mapped from this batch's own COMID order");
        arm_flood_pool(cfg, engine, rows, dams, &device);
        return;
    };
    let phase = crate::routing::release::seasonal_phase(window_start, n_hours);
    engine
        .set_dam_release(DamRelease { phase, ..release })
        .expect("dam rows are mapped from this batch's own COMID order");
    arm_flood_pool(cfg, engine, rows, dams, &device);
}

/// Arm the per-dam flood pool (`crate::routing::mmc::FloodPool`) on the dams
/// of `rows` (the window's ACTIVE rows, already armed on `engine`) when
/// [`Config::flood_pool_on`]. A learned table pools the dams
/// `release_head.flood_pool` selects (`flood_control`: `purpose_flood`) with
/// `(kc, phi, z)` from the per-dam parameters at their feature-table rows
/// (autodiff alive); a fixed table (the resolved test-phase table, or an
/// offline fit) pools every dam whose `z > 0`, with constants. `Ibar` is the
/// table's `inflow_mean_m3s`. A no-op otherwise.
fn arm_flood_pool<I: Backend>(
    cfg: &Config,
    engine: &mut MuskingumCunge<I>,
    rows: &ReservoirRows,
    dams: Option<&crate::nn::dam_params::DamParams<Autodiff<I>>>,
    device: &I::Device,
) {
    if !cfg.flood_pool_on() || rows.rows.is_empty() {
        return;
    }
    let n = rows.rows.len();
    let ibar = |pick: &[usize]| -> Vec<f32> {
        assert_eq!(rows.inflow_mean.len(), n, "the flood pool needs the table's inflow_mean_m3s (checked at dataset open)");
        pick.iter().map(|&j| rows.inflow_mean[j]).collect()
    };
    let pool = if rows.features.is_some() {
        let mode = cfg.release_head.as_ref().map(|s| s.flood_pool).unwrap_or_default();
        let pick: Vec<usize> = match mode {
            crate::config::FloodPoolMode::None => return,
            crate::config::FloodPoolMode::FloodControl => {
                assert_eq!(
                    rows.purpose_flood.len(),
                    n,
                    "flood_pool: flood_control needs the table's purpose_flood column (checked at dataset open)"
                );
                (0..n).filter(|&j| rows.purpose_flood[j]).collect()
            }
            crate::config::FloodPoolMode::All => (0..n).collect(),
        };
        if pick.is_empty() {
            return;
        }
        let d = dams.expect(
            "release_head.flood_pool rows reached a forward without the per-dam parameters \
             (training::driver::DamTrainer); resolve the learned release into a fixed table first",
        );
        let table_rows: Vec<usize> = pick.iter().map(|&j| rows.table_index[j]).collect();
        let p = d
            .pool_params(crate::nn::dam_params::table_index::<Autodiff<I>>(&table_rows, device))
            .expect("release_head.flood_pool carries the pool parameters");
        FloodPool {
            rows: pick.iter().map(|&j| rows.rows[j]).collect(),
            kc: p.kc,
            phi: p.phi,
            z_days: p.z_days,
            inflow_mean: ibar(&pick),
        }
    } else {
        let table = rows.flood_pool.as_ref().expect(
            "params.reservoir_flood_pool: true but the table carries no kc, phi, z columns \
             (checked at dataset open)",
        );
        let pick: Vec<usize> = (0..n).filter(|&j| table[j][2] > 0.0).collect();
        if pick.is_empty() {
            return;
        }
        let col = |k: usize| {
            let v: Vec<f32> = pick.iter().map(|&j| table[j][k]).collect();
            Tensor::<Autodiff<I>, 1>::from_floats(v.as_slice(), device)
        };
        FloodPool {
            rows: pick.iter().map(|&j| rows.rows[j]).collect(),
            kc: col(0),
            phi: col(1),
            z_days: col(2),
            inflow_mean: ibar(&pick),
        }
    };
    engine.set_flood_pool(pool).expect("pooled rows are this window's armed dam rows");
}

/// Arm the implicit stage block on `engine` (`params.stage_routing`). A no-op
/// unless `cfg.stage_routing_on()`. Call right after the reservoir rows at
/// every forward. Panics with the engine's `Err` text on a misconfigured
/// batch, the way [`apply_reservoir_rows`] does.
///
/// Builds the `StageParams` from `cfg`, takes the dams active on
/// `window_start` (`ReservoirRows::active_on`) as `(row, T)`, and refuses
/// a seasonal or rule-curve dam inside the stage set. A batch with no
/// stage seed (`StageBatch::seed_rows == Some([])`) leaves the engine on MC.
pub fn apply_stage_block<I: Backend>(
    cfg: &Config,
    engine: &mut MuskingumCunge<I>,
    stage: Option<&StageBatch>,
    reservoir_rows: Option<&ReservoirRows>,
    window_start: chrono::NaiveDate,
) {
    if !cfg.stage_routing_on() {
        return;
    }
    let sr = cfg.params.stage_routing.as_ref().expect("stage_routing_on implies the block");
    let stage = stage.expect(
        "params.stage_routing is on but the batch carries no stage inputs; \
         build it with a MeritGagesDataset opened from the same config",
    );
    if stage.seed_rows.as_ref().is_some_and(|s| s.is_empty()) {
        return;
    }
    let seeds = stage.seed_rows.as_deref();
    let active = reservoir_rows.map(|r| r.active_on(window_start));
    let mut dams: Vec<(usize, f32)> = Vec::new();
    if let Some(rows) = active.as_ref() {
        let set = engine.stage_set(seeds).expect("setup_inputs ran");
        let inside = |row: usize| set.get(row).copied().unwrap_or(false);
        if rows.seasonal.is_some() && rows.rows.iter().any(|&r| inside(r)) {
            panic!(
                "params.stage_routing: a seasonal dam release (`a`, `b` columns) has a dam inside \
                 the stage set; the stage block routes only constant-T option C dams"
            );
        }
        if rows.rule_curve.is_some() && rows.rows.iter().any(|&r| inside(r)) {
            panic!(
                "params.stage_routing: a rule-curve dam release has a dam inside the stage set; \
                 the stage block routes only constant-T option C dams"
            );
        }
        dams = rows.rows.iter().copied().zip(rows.t_days.iter().copied()).collect();
    }
    let params = crate::routing::stage::StageParams {
        theta: sr.theta,
        theta_control: sr.theta_control,
        substeps: sr.substeps,
        boundary: sr.downstream_boundary,
        depth_lb: cfg.params.attribute_minimums.depth,
        bottom_width_lb: cfg.params.attribute_minimums.bottom_width,
        dt: crate::routing::mmc::DT_SECONDS,
        g: 9.81,
        // `sparse_solver: cuda` runs the CUDA arms of the stage op and the tree solve. On a CPU
        // backend the dispatch falls back to the host path with a one-shot warning.
        use_cuda: cfg.params.sparse_solver == crate::config::SparseSolver::Cuda,
    };
    let inputs = crate::routing::stage::StageInputs {
        seeds: stage.seed_rows.clone(),
        anchor_m: sr.anchor_elevation_m,
        boundary_series: stage.boundary.clone(),
        boundary_row: stage.boundary_row,
        geometry: stage
            .geometry
            .clone()
            .map(|g| (g, sr.geometry == crate::config::StageGeometry::Table)),
        dams,
    };
    engine.set_stage_block(params, inputs).unwrap_or_else(|e| panic!("{e}"));
}

/// The stage block's state across the chunks of one eval: the engine is
/// rebuilt per chunk, so the end-of-chunk `(h, Q)` and the volume account
/// live here, like `DamClampSums`.
#[derive(Debug, Default)]
pub struct StageEvalState {
    pub carry: Option<crate::routing::stage::StageCarry>,
    pub mass: crate::routing::stage::StageMassBalance,
}

/// Start `engine`'s block from the previous chunk's end state, if any.
fn carry_stage_state<I: Backend>(engine: &mut MuskingumCunge<I>, state: &StageEvalState) {
    if let Some(c) = state.carry.as_ref() {
        // A chunk with no stage seed has no block; nothing to restore.
        if engine.stage_state().is_some() {
            engine.set_stage_carry(c).unwrap_or_else(|e| panic!("{e}"));
        }
    }
}

/// Read the chunk's end state and volume account back into `state`.
fn record_stage_state<I: Backend>(engine: &MuskingumCunge<I>, state: &mut StageEvalState) {
    if let Some(mb) = engine.stage_mass_balance() {
        state.carry = engine.stage_carry();
        state.mass.merge(&mb);
    }
}

/// The device an engine was built on (its routing state lives there).
fn engine_device<I: Backend>(engine: &MuskingumCunge<I>) -> I::Device {
    engine.discharge_state().expect("setup_inputs ran").device()
}

/// Median `T0` (days) the release head emits for this batch's dams, and how
/// many dams there are. Diagnostic only: detached, read to the host, like
/// [`manning_n_stats`]. `None` when the batch has no learned dam rows.
pub fn release_t0_stats<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<Autodiff<I>>,
    release_head: &KanHead<Autodiff<I>>,
    dams: Option<&crate::nn::dam_params::DamParams<Autodiff<I>>>,
    device: &I::Device,
) -> Option<(f32, usize)> {
    let active = tensors.reservoir_rows.as_ref()?.active_on(tensors.window.window_start);
    let features = active.features.as_ref()?;
    let (n, f) = features.dim();
    if n == 0 {
        return None;
    }
    let x = Tensor::<Autodiff<I>, 1>::from_floats(
        features.as_standard_layout().as_slice().expect("standard layout"),
        device,
    )
    .reshape([n, f]);
    let p = crate::nn::release_head::release_params(release_head, x, &cfg.params.parameter_ranges);
    // The effective T0 with `per_dam_t0` (T0_head·exp(δ)).
    let factor = dams.filter(|_| active.table_index.len() == n).and_then(|d| {
        d.t0_factor(crate::nn::dam_params::table_index::<Autodiff<I>>(&active.table_index, device))
    });
    let t0_days = match factor {
        Some(f) => p.t0_days * f,
        None => p.t0_days,
    };
    let mut t0: Vec<f32> = t0_days.detach().into_data().into_vec().unwrap();
    t0.sort_unstable_by(|a, b| a.total_cmp(b));
    let mid = t0.len() / 2;
    let median = if t0.len() % 2 == 0 { 0.5 * (t0[mid - 1] + t0[mid]) } else { t0[mid] };
    Some((median, n))
}

/// Direct-param forward pass for V1/V2 verification. No MLP, no autograd
/// retention. Takes frozen physical parameters, runs the MC engine over the
/// full window, and returns per-gauge hourly predictions `(num_gauges, T_hours)`.
///
/// Parameterized on the *inner* backend `I` (e.g. `NdArray<f32>` or `LibTorch<f32>`).
/// `tensors` must have been built on backend `I`; the engine runs on `Autodiff<I>`
/// internally and `.inner()` strips the graph before the scatter call.
///
/// `engine.forward()` returns `(N, T_hours)` (segment × time); after stripping
/// autograd with `.inner()` we scatter-add by gauge group to `(G, T_hours)`.
pub fn forward_with_frozen_params<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<I>,
    frozen: &FrozenParams,
    device: &I::Device,
    carry_state: bool,
) -> Tensor<I, 2> {
    let n_active = tensors.adjacency.n;
    let ranges = &cfg.params.parameter_ranges;
    let log_space = &cfg.params.log_space_parameters;

    // Normalize physical values → [0, 1] using the exact inverse of `denormalize`.
    let n_norm = physical_to_normalized(
        &frozen.n, ranges.n, log_space.iter().any(|s| s == "n"),
    );
    let q_norm = physical_to_normalized(
        &frozen.q_spatial, ranges.q_spatial, log_space.iter().any(|s| s == "q_spatial"),
    );
    let p_norm = physical_to_normalized(
        &frozen.p_spatial, ranges.p_spatial, log_space.iter().any(|s| s == "p_spatial"),
    );

    // Wrap as Autodiff<I> tensors (inner backend's device == Autodiff device).
    let n_t: Tensor<Autodiff<I>, 1> = Tensor::from_floats(n_norm.as_slice(), device);
    let q_t: Tensor<Autodiff<I>, 1> = Tensor::from_floats(q_norm.as_slice(), device);
    let p_t: Tensor<Autodiff<I>, 1> = Tensor::from_floats(p_norm.as_slice(), device);
    let x_storage: Tensor<Autodiff<I>, 1> = Tensor::full([n_active], 0.3_f32, device);

    // Wrap q_prime (Tensor<I,2>) into Tensor<Autodiff<I>,2> via from_inner —
    // the clean BURN 0.21 API for promoting a plain tensor to the autodiff backend.
    let q_prime_autodiff: Tensor<Autodiff<I>, 2> =
        Tensor::from_inner(tensors.q_prime.clone());

    let mut engine = MuskingumCunge::<I>::new(cfg.clone(), device.clone());
    // Lift initial_state from inner backend to Autodiff (same pattern as q_prime).
    let initial_state_ad = tensors.initial_state.clone().map(Tensor::<Autodiff<I>, 1>::from_inner);
    engine.setup_inputs(
        RoutingInputs { adjacency: tensors.adjacency.clone(), x_storage },
        q_prime_autodiff,
        SpatialParameters {
            n: n_t,
            q_spatial: q_t,
            p_spatial: Some(p_t),
            k_d: None,
            d_gw: None,
            leakance_factor: None,
            impervious_mask: None,
            gamma: None,
        },
        carry_state,
        initial_state_ad,
    );
    apply_reservoir_rows(
        cfg,
        &mut engine,
        tensors.reservoir_rows.as_ref(),
        tensors.window.window_start,
        tensors.q_prime.dims()[0],
        None,
    );
    apply_stage_block(
        cfg,
        &mut engine,
        tensors.stage.as_ref(),
        tensors.reservoir_rows.as_ref(),
        tensors.window.window_start,
    );

    // engine.forward() → (N, T_hours) on Autodiff<I>.
    // Drop autograd graph immediately — this is a verification path with no backward.
    let runoff: Tensor<I, 2> = engine.forward().inner();

    // Scatter-add (N, T_hours) → (G, T_hours).
    scatter_add_by_group(
        runoff,
        tensors.flat_indices.clone(),
        tensors.group_ids.clone(),
        tensors.num_gauges,
    )
}

// ---------------------------------------------------------------------------
// MLP-integrated production forward
// ---------------------------------------------------------------------------

use crate::nn::kan_head::KanHead;

/// Summary of the physical Manning's `n` the head currently emits for this
/// batch's network: `(median, fraction within 1% of the range floor)`.
///
/// Diagnostic only. Runs the head a second time and reads the result straight
/// back to the host, so nothing survives on the autograd tape and the training
/// gradient is untouched. Cost is one KAN forward over the micro-batch's
/// reaches (milliseconds) against a ~27 s routing forward — it does not move
/// the wall clock.
///
/// Why this exists: the loss curve cannot distinguish a healthy run from one
/// whose `n` field has collapsed onto the lower bound of
/// `params.parameter_ranges.n`, where the sigmoid derivative vanishes and
/// those reaches stop learning for good. The 2026-08-01 `lr: 0.01` run ended
/// with 47% of CONUS pinned at `n = 0.015`, and that was only visible after a
/// 14 h run plus a `dump_parameters` pass. Logging it per micro-batch turns a
/// post-mortem into a first-epoch observation.
///
/// Deliberately NOT gathered onto sub-reaches: under `params.subdivision` the
/// statistic is one sample per MERIT reach, not one per piece, so long reaches
/// do not get extra votes on the median and at-floor fraction.
pub fn manning_n_stats<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<Autodiff<I>>,
    head: &KanHead<Autodiff<I>>,
) -> (f32, f32) {
    let params_map = head.forward(tensors.spatial_attributes.clone());
    let n_norm = params_map.get("n").expect("KAN head missing n").clone();
    let n_phys = denormalize(
        n_norm,
        cfg.params.parameter_ranges.n,
        cfg.params.log_space_parameters.iter().any(|s| s == "n"),
    )
    .detach();

    let mut vals: Vec<f32> = n_phys.into_data().into_vec().unwrap();
    vals.retain(|v| v.is_finite());
    if vals.is_empty() {
        return (f32::NAN, f32::NAN);
    }

    let [lo, hi] = cfg.params.parameter_ranges.n;
    // "At the floor" = within 1% of the declared span. Matches the threshold
    // the parameter-map notebooks use, so log and plot agree.
    let floor_tol = lo + 0.01 * (hi - lo);
    let at_floor = vals.iter().filter(|&&v| v <= floor_tol).count() as f32 / vals.len() as f32;

    vals.sort_unstable_by(|a, b| a.partial_cmp(b).expect("finite"));
    let mid = vals.len() / 2;
    let median = if vals.len() % 2 == 0 {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    };
    (median, at_floor)
}

/// One training-step forward pass. Computes MLP outputs from normalized
/// attributes, denormalizes through the engine's `setup_inputs`, runs MC,
/// and scatter-adds to per-gauge predictions. Returns `(num_gauges, T_hours)`
/// with autograd alive on the engine path.
///
/// Mirrors `~/projects/ddr/scripts/train.py:67-73` (MLP forward + dmc forward).
///
/// `gate_tau` — the leakance-gate temperature in force for this forward
/// (`LeakanceGate::resolve(epoch)`, resolved by the driver like the learning
/// rate). Must be `Some` exactly when `params.leakance_gate` is configured and
/// `None` otherwise; the mismatch is asserted so a caller cannot silently
/// train an ungated model against a gated config or vice versa.
pub fn forward<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<Autodiff<I>>,
    head: &KanHead<Autodiff<I>>,
    device: &I::Device,
    carry_state: bool,
    gate_tau: Option<f32>,
) -> Tensor<Autodiff<I>, 2> {
    forward_with_release(cfg, tensors, head, None, device, carry_state, gate_tau)
}

/// [`forward`] with the learned dam release head
/// (`params.reservoir_release: learned`), which [`apply_reservoir_rows`] runs
/// on the batch's dam features. `release_head: None` is exactly [`forward`].
pub fn forward_with_release<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<Autodiff<I>>,
    head: &KanHead<Autodiff<I>>,
    release_head: Option<&KanHead<Autodiff<I>>>,
    device: &I::Device,
    carry_state: bool,
    gate_tau: Option<f32>,
) -> Tensor<Autodiff<I>, 2> {
    forward_with_release_dams(cfg, tensors, head, release_head, None, device, carry_state, gate_tau)
}

/// [`forward_with_release`] with the learned release's per-dam parameters
/// (`release_head.rule_curve` / `per_dam_t0`), passed on to
/// [`apply_reservoir_rows_with`]. `dams: None` is exactly
/// [`forward_with_release`].
#[allow(clippy::too_many_arguments)]
pub fn forward_with_release_dams<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<Autodiff<I>>,
    head: &KanHead<Autodiff<I>>,
    release_head: Option<&KanHead<Autodiff<I>>>,
    dams: Option<&crate::nn::dam_params::DamParams<Autodiff<I>>>,
    device: &I::Device,
    carry_state: bool,
    gate_tau: Option<f32>,
) -> Tensor<Autodiff<I>, 2> {
    forward_with_release_dams_record(cfg, tensors, head, release_head, dams, device, carry_state, gate_tau, false).0
}

/// What [`forward_with_release_dams_record`] reads off the engine besides the
/// predictions.
#[derive(Debug, Default)]
pub struct ForwardRecord {
    /// The armed rule curve's inputs to the feasibility penalty
    /// (`crate::training::dam_terms::RuleCurveRecord`): the window's phase
    /// increments, each dam's `Ibar`, and each step's detached dam inflow
    /// `Qin = I_t + q'` from this forward, dams in the engine's (active rows')
    /// order. `None` without a rule curve or without `rule_curve_record`.
    pub rule_curve: Option<crate::training::dam_terms::RuleCurveRecord>,
    /// This forward's per-dam S28 clamp account (one window), whenever dam
    /// rows are armed; the driver logs it per mini-batch.
    pub dam_clamp: Option<crate::routing::mmc::DamClampAccount>,
    /// This forward's flood pool account (one window), whenever a pool is
    /// armed; the driver logs it per optimizer step.
    pub flood_pool: Option<crate::routing::mmc::FloodPoolAccount>,
}

/// [`forward_with_release_dams`] that also returns the [`ForwardRecord`]:
/// the dam rows' clamp account whenever dams are armed, and, with
/// `rule_curve_record`, the rule curve's penalty inputs.
#[allow(clippy::too_many_arguments)]
pub fn forward_with_release_dams_record<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<Autodiff<I>>,
    head: &KanHead<Autodiff<I>>,
    release_head: Option<&KanHead<Autodiff<I>>>,
    dams: Option<&crate::nn::dam_params::DamParams<Autodiff<I>>>,
    device: &I::Device,
    carry_state: bool,
    gate_tau: Option<f32>,
    rule_curve_record: bool,
) -> (Tensor<Autodiff<I>, 2>, ForwardRecord) {
    assert_eq!(
        gate_tau.is_some(),
        cfg.params.leakance_gate.is_some(),
        "forward: `gate_tau` must be Some exactly when `params.leakance_gate` is \
         configured (resolve it with `LeakanceGate::resolve(epoch)`)"
    );
    let n_active = tensors.adjacency.n;
    // The head runs at PARENT resolution; expand to the routing's sub-reach
    // rows before anything denormalizes or slices. No-op when not subdivided.
    let params_map = gather_params_to_subreaches(
        head.forward(tensors.spatial_attributes.clone()),
        tensors.adjacency.parent_offset.as_ref(),
        n_active,
        device,
    );

    let n_param = params_map.get("n").expect("MLP missing n").clone();
    // `q_spatial` is fixed at `params.defaults.q_spatial` when the head does
    // not emit it (the n_0 + gamma design, 2026-09-12).
    let q_param = match params_map.get("q_spatial") {
        Some(q) => q.clone(),
        None => fixed_output_normalized::<Autodiff<I>>(cfg, "q_spatial", cfg.params.parameter_ranges.q_spatial, n_active, device),
    };
    let p_param = params_map.get("p_spatial").cloned();

    // Learnable Muskingum X: when the KAN emits `x_storage`, denormalize its
    // [0,1] output to the configured range so the routing learns its own
    // attenuation-vs-translation per reach (gradient already flows via the
    // custom sparse backward in mmc_op.rs). Otherwise hold the constant 0.3.
    // Stage-roughness exponent: learned per reach when the KAN emits `gamma`,
    // otherwise absent and the solver falls back to the global
    // `params.stage_roughness.gamma` (or to no stage roughness at all).
    // Denormalisation happens in `setup_inputs`, like every other output.
    let gamma_param: Option<Tensor<Autodiff<I>, 1>> = params_map.get("gamma").cloned();

    let x_storage: Tensor<Autodiff<I>, 1> = match params_map.get("x_storage") {
        Some(x_norm) => denormalize(
            x_norm.clone(),
            cfg.params.parameter_ranges.x_storage,
            cfg.params.log_space_parameters.iter().any(|s| s == "x_storage"),
        ),
        None => Tensor::full([n_active], 0.3_f32, device),
    };

    // Forcing: learnable mass-preserving disaggregation of the daily Q' when a
    // disagg head is attached, else the flat repeat-24 already in `q_prime`.
    let n_hourly = tensors.q_prime.dims()[0];
    let q_prime_hourly = match &head.disagg {
        Some(d) => d.forward(tensors.q_prime_daily.clone(), tensors.precip_hourly.clone(), n_hourly),
        None => tensors.q_prime.clone(),
    };

    let (k_d, d_gw, leakance_factor) = if cfg.params.use_leakance {
        for key in &["K_D", "d_gw", "leakance_factor"] {
            if !params_map.contains_key(*key) {
                panic!(
                    "use_leakance=true but KAN head is missing key '{key}' — \
                     add it to kan_head.learnable_parameters in your config"
                );
            }
        }
        // Temperature-annealed 0/1 gate on the NORMALIZED factor, applied to
        // the head output before `setup_inputs` denormalizes it. Absent block
        // ⇒ `gate_tau` is `None` and the output is untouched (byte-identical).
        let factor = params_map.get("leakance_factor").cloned();
        let factor = match gate_tau {
            Some(tau) => factor.map(|u| leakance_gate(u, tau)),
            None => factor,
        };
        (params_map.get("K_D").cloned(), params_map.get("d_gw").cloned(), factor)
    } else {
        (None, None, None)
    };

    // Extract the inner-backend mask (no grad) from the Autodiff tensor.
    // `None` when the attribute was absent or leakance is off — byte-identical
    // to the pre-mask behavior.
    let impervious_mask: Option<Tensor<I, 1>> =
        tensors.impervious_mask.as_ref().map(|m| m.clone().inner());

    let mut engine = MuskingumCunge::<I>::new(cfg.clone(), device.clone());
    engine.setup_inputs(
        RoutingInputs { adjacency: tensors.adjacency.clone(), x_storage },
        q_prime_hourly,
        SpatialParameters {
            n: n_param,
            q_spatial: q_param,
            p_spatial: p_param,
            gamma: gamma_param,
            k_d,
            d_gw,
            leakance_factor,
            impervious_mask,
        },
        carry_state,
        tensors.initial_state.clone(),
    );
    apply_reservoir_rows_with(
        cfg,
        &mut engine,
        tensors.reservoir_rows.as_ref(),
        tensors.window.window_start,
        n_hourly,
        release_head,
        dams,
    );
    apply_stage_block(
        cfg,
        &mut engine,
        tensors.stage.as_ref(),
        tensors.reservoir_rows.as_ref(),
        tensors.window.window_start,
    );
    // Enable negative-discharge tracking so the count appears in the training
    // log. When use_cuda_graphs is true, forward will print UNAVAILABLE instead.
    engine.enable_negative_discharge_tracking();

    let runoff = engine.forward(); // (N, T_hours)

    // The rule curve's penalty inputs, read off the engine (host, detached).
    let rule_curve = rule_curve_record
        .then(|| {
            let dh = engine.rule_curve_increments()?.to_vec();
            let qin: Vec<f32> = engine.dam_inflow_record()?.into_data().convert::<f32>().to_vec().ok()?;
            let active = tensors.reservoir_rows.as_ref()?.active_on(tensors.window.window_start);
            Some(crate::training::dam_terms::RuleCurveRecord { inflow_mean: active.inflow_mean, dh, qin })
        })
        .flatten();

    // Scatter-add (N, T_hours) → (G, T_hours) with autograd alive.
    let pred = scatter_add_by_group(
        runoff,
        tensors.flat_indices.clone(),
        tensors.group_ids.clone(),
        tensors.num_gauges,
    );
    (
        pred,
        ForwardRecord { rule_curve, dam_clamp: engine.dam_account(), flood_pool: engine.flood_pool_account() },
    )
}

/// Running zeta accumulation across chunked `forward_eval` calls (eval builds
/// a fresh engine per chunk, so the sums merge here). `steps` counts routed
/// timesteps; mean |zeta| per reach = `abs_sum / steps`.
pub struct ZetaSums<I: Backend> {
    pub abs_sum: Option<Tensor<I, 1>>,
    pub net_sum: Option<Tensor<I, 1>>,
    pub depth_sum: Option<Tensor<I, 1>>,
    pub area_z_sum: Option<Tensor<I, 1>>,
    pub q_sum: Option<Tensor<I, 1>>,
    pub steps: usize,
}

impl<I: Backend> ZetaSums<I> {
    pub fn new() -> Self {
        Self {
            abs_sum: None,
            net_sum: None,
            depth_sum: None,
            area_z_sum: None,
            q_sum: None,
            steps: 0,
        }
    }

    fn merge(&mut self, sums: crate::routing::ZetaSumTensors<I>) {
        fn add<I: Backend>(slot: &mut Option<Tensor<I, 1>>, v: Tensor<I, 1>) {
            *slot = Some(match slot.take() {
                Some(s) => s + v,
                None => v,
            });
        }
        add(&mut self.abs_sum, sums.abs);
        add(&mut self.net_sum, sums.net);
        add(&mut self.depth_sum, sums.depth);
        add(&mut self.area_z_sum, sums.area_z);
        add(&mut self.q_sum, sums.q);
        self.steps += sums.steps;
    }
}

impl<I: Backend> Default for ZetaSums<I> {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-reach override of the NORMALIZED leakance head outputs, applied inside
/// `forward_eval` between `head.forward` and denormalization (which happens
/// in `setup_inputs`). Vectors are dense over the network's reach columns
/// (same order as `divide_comids`): `mask[i] == 1.0` replaces reach i's
/// normalized K_D/d_gw/factor with the corresponding value; `mask[i] == 0.0`
/// leaves the head's output untouched. Eval-path only — the training
/// `forward` never sees this type.
pub struct LeakanceOverride {
    pub mask: Vec<f32>,
    pub k_d: Vec<f32>,
    pub d_gw: Vec<f32>,
    pub factor: Vec<f32>,
}

impl LeakanceOverride {
    fn apply<I: Backend>(
        &self,
        param: Tensor<I, 1>,
        vals: &[f32],
        device: &I::Device,
    ) -> Tensor<I, 1> {
        debug_assert_eq!(
            vals.len(),
            self.mask.len(),
            "override vals length {} != mask length {}",
            vals.len(),
            self.mask.len()
        );
        let n = self.mask.len();
        let mask_t: Tensor<I, 1> =
            Tensor::from_data(TensorData::new(self.mask.clone(), [n]), device);
        let vals_t: Tensor<I, 1> =
            Tensor::from_data(TensorData::new(vals.to_vec(), [n]), device);
        param * (mask_t.ones_like() - mask_t.clone()) + vals_t * mask_t
    }
}

/// Per-reach override of a subset of the NORMALIZED `n`/`q_spatial`/
/// `p_spatial` head outputs, applied inside `forward_eval_core` right after
/// `head.forward` — same seam as `LeakanceOverride`, but a WHOLE-BATCH
/// replace rather than a masked blend: every populated field replaces every
/// reach in the batch's column order (same order as `divide_comids`);
/// `None` passes the head's own output through unchanged. Built for the
/// H5/H6 selective-equifinality parameter-swap tests
/// (`research/specs/2026-07-08-landscape-hypotheses-h5-h6-draft.md`)
/// — eval-path only, the training `forward` never sees this type.
#[derive(Default)]
pub struct RoutingParamOverride {
    pub n: Option<Vec<f32>>,
    pub q_spatial: Option<Vec<f32>>,
    pub p_spatial: Option<Vec<f32>>,
}

impl RoutingParamOverride {
    /// Replace `param` wholesale with `vals` when `Some`, else pass through.
    /// Panics (not a silent no-op) on a length mismatch — a mismatched
    /// override vector means the donor NetCDF's gather-by-COMID produced the
    /// wrong reach count for this batch, which would silently corrupt the
    /// routing solve if allowed through.
    fn replace_or_passthrough<I: Backend>(
        param: Tensor<I, 1>,
        vals: &Option<Vec<f32>>,
        device: &I::Device,
    ) -> Tensor<I, 1> {
        match vals {
            Some(v) => {
                assert_eq!(
                    v.len(),
                    param.dims()[0],
                    "RoutingParamOverride length {} != batch reach count {}",
                    v.len(),
                    param.dims()[0]
                );
                Tensor::from_data(TensorData::new(v.clone(), [v.len()]), device)
            }
            None => param,
        }
    }
}

/// MLP inference forward — no autograd anywhere. Used by `bin/eval` and
/// the KanHead arm of `EvalParams`.
///
/// Mirrors `forward` (production training path) but operates on the inner
/// backend `I` throughout. Caller passes an `KanHead<I>` loaded via
/// `checkpoint::load_kan_head`.
///
/// `zeta` — optional leakance-diagnostic sink; when `Some` and leakance is
/// active, the engine's per-timestep zeta sums are merged into it.
///
/// `overrides` — optional per-reach override of the NORMALIZED leakance head
/// outputs; applied after `head.forward` and before denormalization. `None`
/// is the normal eval path (no override).
///
/// `param_overrides` — optional per-reach override of a subset of the
/// NORMALIZED `n`/`q_spatial`/`p_spatial` head outputs (see
/// `RoutingParamOverride`); `None` is the normal eval path (no override).
/// Orthogonal to `overrides`/leakance and to the disaggregation head — both
/// are computed independently of `n`/`q_spatial`/`p_spatial`.
pub fn forward_eval<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<I>,
    head: &KanHead<I>,
    device: &I::Device,
    carry_state: bool,
    zeta: Option<&mut ZetaSums<I>>,
    overrides: Option<&LeakanceOverride>,
    param_overrides: Option<&RoutingParamOverride>,
) -> Tensor<I, 2> {
    let runoff = forward_eval_core(
        cfg,
        tensors,
        head,
        device,
        carry_state,
        zeta,
        overrides,
        param_overrides,
        None,
        None,
        None,
    );
    scatter_add_by_group(
        runoff,
        tensors.flat_indices.clone(),
        tensors.group_ids.clone(),
        tensors.num_gauges,
    )
}

/// Like `forward_eval` but returns per-reach `(n_reaches, T_hours)` before
/// gauge aggregation. Used by the state-cache writer to capture day-boundary
/// discharge states and by the teacher-obs writer, which needs the per-reach
/// final column for cross-chunk state injection (gauge aggregation happens at
/// the call site via `scatter_add_by_group`).
pub fn forward_eval_reaches<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<I>,
    head: &KanHead<I>,
    device: &I::Device,
    carry_state: bool,
    zeta: Option<&mut ZetaSums<I>>,
    overrides: Option<&LeakanceOverride>,
    param_overrides: Option<&RoutingParamOverride>,
) -> Tensor<I, 2> {
    forward_eval_core(
        cfg,
        tensors,
        head,
        device,
        carry_state,
        zeta,
        overrides,
        param_overrides,
        None,
        None,
        None,
    )
}

/// Carried dam floor (`DamFloor::Carry`) across test-phase chunks: start the
/// engine's armed dams from the volume each still owed at the end of the
/// previous chunk (`DamClampSums::owed_for`; 0 for a dam armed for the first
/// time, which includes one completed since). A no-op with `forgive` or
/// without armed dams. Call after [`apply_reservoir_rows`], before `forward`;
/// merge the engine's account back into `sums` afterwards
/// (`DamClampSums::merge` keeps each dam's closing owed volume).
pub fn carry_dam_owed<I: Backend>(
    engine: &mut MuskingumCunge<I>,
    sums: &crate::training::release_eval::DamClampSums,
) {
    if engine.dam_floor() != crate::config::DamFloor::Carry {
        return;
    }
    let Some(rows) = engine.dam_rows() else { return };
    let owed = sums.owed_for(rows);
    engine
        .set_dam_owed(&owed)
        .expect("carried owed volumes are finite, >= 0, one per armed dam");
}

/// Every dam state the test phase carries across its chunks (the test period
/// is continuous): the carried floor's owed volume ([`carry_dam_owed`]) and
/// the flood pools (`DamClampSums::pool_f_for`: each pooled dam starts the
/// chunk holding what it held at the end of the previous one, 0 for a dam
/// pooled for the first time, e.g. one completed since). Call after
/// [`apply_reservoir_rows`], before `forward`; merge the engine's accounts
/// back into `sums` afterwards (`DamClampSums::merge` / `merge_pool`).
pub fn carry_dam_state<I: Backend>(
    engine: &mut MuskingumCunge<I>,
    sums: &crate::training::release_eval::DamClampSums,
) {
    carry_dam_owed(engine, sums);
    let Some(rows) = engine.flood_pool_rows() else { return };
    let f = sums.pool_f_for(rows);
    engine
        .set_flood_pool_state(&f)
        .expect("carried pool volumes are finite, >= 0, one per pooled dam");
}

/// [`forward_eval_reaches`] that also merges the chunk engine's per-dam S28
/// clamp account into `dams` (`crate::routing::mmc::DamClampAccount`) when
/// dam rows are armed. The test phase (`training::eval::evaluate`) uses it
/// to write `release_clamp.csv`.
#[allow(clippy::too_many_arguments)]
pub fn forward_eval_reaches_with_dams<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<I>,
    head: &KanHead<I>,
    device: &I::Device,
    carry_state: bool,
    zeta: Option<&mut ZetaSums<I>>,
    dams: &mut crate::training::release_eval::DamClampSums,
    stage: Option<&mut StageEvalState>,
) -> Tensor<I, 2> {
    forward_eval_core(
        cfg,
        tensors,
        head,
        device,
        carry_state,
        zeta,
        None,
        None,
        Some(dams),
        stage,
        None,
    )
}

/// Same as [`forward_eval_reaches_with_dams`], reusing precomputed static KAN
/// head outputs across eval chunks so `KanHead::forward_ieee_f32` runs once per
/// eval instead of once per chunk.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_eval_reaches_with_dams_cached<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<I>,
    head: &KanHead<I>,
    device: &I::Device,
    carry_state: bool,
    zeta: Option<&mut ZetaSums<I>>,
    dams: &mut crate::training::release_eval::DamClampSums,
    stage: Option<&mut StageEvalState>,
    precomputed_params: Option<&std::collections::HashMap<String, Tensor<I, 1>>>,
) -> Tensor<I, 2> {
    forward_eval_core(
        cfg,
        tensors,
        head,
        device,
        carry_state,
        zeta,
        None,
        None,
        Some(dams),
        stage,
        precomputed_params,
    )
}

/// Shared body of `forward_eval` and `forward_eval_reaches`. Returns
/// per-reach `(n_reaches, T_hours)` on the inner backend before the
/// `scatter_add_by_group` that produces gauge-aggregated output.
#[allow(clippy::too_many_arguments)]
fn forward_eval_core<I: Backend>(
    cfg: &Config,
    tensors: &RoutingTensors<I>,
    head: &KanHead<I>,
    device: &I::Device,
    carry_state: bool,
    zeta: Option<&mut ZetaSums<I>>,
    overrides: Option<&LeakanceOverride>,
    param_overrides: Option<&RoutingParamOverride>,
    dams: Option<&mut crate::training::release_eval::DamClampSums>,
    stage: Option<&mut StageEvalState>,
    precomputed_params: Option<&std::collections::HashMap<String, Tensor<I, 1>>>,
) -> Tensor<I, 2> {
    let n_active = tensors.adjacency.n;
    // Parent → sub-reach gather, before the overrides below: `RoutingParamOverride`
    // and `LeakanceOverride` are both sized to the routing network.
    let raw_params = match precomputed_params {
        Some(p) => p.clone(),
        None => head.forward_ieee_f32(tensors.spatial_attributes.clone()),
    };
    let params_map = gather_params_to_subreaches(
        raw_params,
        tensors.adjacency.parent_offset.as_ref(),
        n_active,
        device,
    );

    let n_param = params_map.get("n").expect("MLP missing n").clone();
    // Fixed q (mirrors `forward`): the default, normalized into the box.
    let q_param = match params_map.get("q_spatial") {
        Some(q) => q.clone(),
        None => fixed_output_normalized::<I>(cfg, "q_spatial", cfg.params.parameter_ranges.q_spatial, n_active, device),
    };
    let p_param = params_map.get("p_spatial").cloned();

    // H5/H6 parameter-swap override: whole-batch replace of n/q_spatial/
    // p_spatial (normalized space), independent of leakance/disagg below.
    let (n_param, q_param, p_param) = if let Some(po) = param_overrides {
        let n_param = RoutingParamOverride::replace_or_passthrough(n_param, &po.n, device);
        let q_param = RoutingParamOverride::replace_or_passthrough(q_param, &po.q_spatial, device);
        let p_param = match (p_param, &po.p_spatial) {
            (Some(p), ov) => Some(RoutingParamOverride::replace_or_passthrough(p, ov, device)),
            (None, Some(_)) => panic!(
                "RoutingParamOverride requested a p_spatial override but this KAN head has no \
                 p_spatial output — add p_spatial to kan_head.learnable_parameters"
            ),
            (None, None) => None,
        };
        (n_param, q_param, p_param)
    } else {
        (n_param, q_param, p_param)
    };

    // Learnable Muskingum X (eval path mirrors `forward`): denormalize the
    // KAN's `x_storage` output when present, else the constant 0.3.
    let x_storage: Tensor<I, 1> = match params_map.get("x_storage") {
        Some(x_norm) => denormalize(
            x_norm.clone(),
            cfg.params.parameter_ranges.x_storage,
            cfg.params.log_space_parameters.iter().any(|s| s == "x_storage"),
        ),
        None => Tensor::full([n_active], 0.3_f32, device),
    };

    // Forcing (inner backend): disaggregate when a head is attached, else the
    // flat repeat-24. Mirrors `forward`.
    let n_hourly = tensors.q_prime.dims()[0];
    // Forcing: disaggregate when a head is attached (mirrors `forward`). Each
    // day is disaggregated independently from its own (daily Q', 24h precip)
    // — no cross-day lookahead/window, so no special handling is needed for
    // the teacher/state-cache path's lookahead-batch shape here.
    let q_prime_hourly: Tensor<I, 2> = match &head.disagg {
        Some(d) => d.forward(tensors.q_prime_daily.clone(), tensors.precip_hourly.clone(), n_hourly),
        None => tensors.q_prime.clone(),
    };

    let (k_d_inner, d_gw_inner, leakance_factor_inner) = if cfg.params.use_leakance {
        for key in &["K_D", "d_gw", "leakance_factor"] {
            if !params_map.contains_key(*key) {
                panic!(
                    "use_leakance=true but KAN head is missing key '{key}' — \
                     add it to kan_head.learnable_parameters in your config"
                );
            }
        }
        let (mut k_d_t, mut d_gw_t, mut factor_t) = (
            params_map.get("K_D").expect("checked above").clone(),
            params_map.get("d_gw").expect("checked above").clone(),
            params_map.get("leakance_factor").expect("checked above").clone(),
        );
        // Gate at the FINAL scheduled temperature (mirrors `forward`, which
        // takes the epoch's value): eval scores the model training ended on.
        // Applied to the head output, so an override below still replaces
        // the value that reaches denormalization. Pinned by
        // `tests/gamma_eval_parity.rs` and `tests/leakance_gate.rs`.
        if let Some(gate) = cfg.params.leakance_gate.as_ref() {
            factor_t = leakance_gate(factor_t, gate.final_temperature());
        }
        if let Some(ov) = overrides {
            assert_eq!(
                ov.mask.len(),
                k_d_t.dims()[0],
                "LeakanceOverride mask length doesn't match network reaches"
            );
            k_d_t = ov.apply::<I>(k_d_t, &ov.k_d, device);
            d_gw_t = ov.apply::<I>(d_gw_t, &ov.d_gw, device);
            factor_t = ov.apply::<I>(factor_t, &ov.factor, device);
        }
        (Some(k_d_t), Some(d_gw_t), Some(factor_t))
    } else {
        (None, None, None)
    };

    // Wrap to Autodiff at the engine boundary (engine requires Autodiff
    // even for forward-only). Drop the graph immediately after with .inner().
    let q_prime_ad: Tensor<Autodiff<I>, 2> = Tensor::from_inner(q_prime_hourly);
    let n_ad = Tensor::<Autodiff<I>, 1>::from_inner(n_param);
    let q_ad = Tensor::<Autodiff<I>, 1>::from_inner(q_param);
    let p_ad = p_param.map(Tensor::<Autodiff<I>, 1>::from_inner);
    // Stage-roughness exponent, when the head emits it. Mirrors `forward`:
    // the eval path once passed `gamma: None` here, so a head trained with a
    // learned gamma was scored at gamma = 0 — a different model, with no
    // error. Pinned by `tests/gamma_eval_parity.rs`.
    let gamma_ad = params_map.get("gamma").cloned().map(Tensor::<Autodiff<I>, 1>::from_inner);
    let x_ad = Tensor::<Autodiff<I>, 1>::from_inner(x_storage);
    let k_d_ad = k_d_inner.map(Tensor::<Autodiff<I>, 1>::from_inner);
    let d_gw_ad = d_gw_inner.map(Tensor::<Autodiff<I>, 1>::from_inner);
    let leakance_factor_ad = leakance_factor_inner.map(Tensor::<Autodiff<I>, 1>::from_inner);

    let mut engine = MuskingumCunge::<I>::new(cfg.clone(), device.clone());
    // Lift initial_state from inner backend to Autodiff (same pattern as q_prime_ad).
    let initial_state_ad = tensors.initial_state.clone().map(Tensor::<Autodiff<I>, 1>::from_inner);
    engine.setup_inputs(
        RoutingInputs { adjacency: tensors.adjacency.clone(), x_storage: x_ad },
        q_prime_ad,
        SpatialParameters {
            n: n_ad,
            q_spatial: q_ad,
            gamma: gamma_ad,
            p_spatial: p_ad,
            k_d: k_d_ad,
            d_gw: d_gw_ad,
            leakance_factor: leakance_factor_ad,
            impervious_mask: tensors.impervious_mask.clone(),
        },
        carry_state,
        initial_state_ad,
    );
    apply_reservoir_rows(
        cfg,
        &mut engine,
        tensors.reservoir_rows.as_ref(),
        tensors.window.window_start,
        n_hourly,
        None,
    );
    // Carried dam state: each armed dam starts this chunk owing what it owed,
    // and each pool holding what it held, at the end of the previous one (the
    // test period is continuous).
    if let Some(sink) = dams.as_deref() {
        carry_dam_state(&mut engine, sink);
    }
    apply_stage_block(
        cfg,
        &mut engine,
        tensors.stage.as_ref(),
        tensors.reservoir_rows.as_ref(),
        tensors.window.window_start,
    );
    if let Some(state) = stage.as_deref() {
        carry_stage_state(&mut engine, state);
    }
    if zeta.is_some() {
        engine.enable_zeta_accumulation();
    }
    let runoff_ad = engine.forward();
    let runoff = runoff_ad.inner();
    if let Some(state) = stage {
        record_stage_state(&engine, state);
    }
    if let Some(sink) = zeta {
        if let Some(sums) = engine.zeta_sums() {
            sink.merge(sums);
        }
    }
    if let Some(sink) = dams {
        if let Some(account) = engine.dam_account() {
            sink.merge(&account);
        }
        if let Some(pool) = engine.flood_pool_account() {
            sink.merge_pool(&pool);
        }
    }

    runoff
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;
    use burn::tensor::TensorData;

    type B = NdArray<f32>;
    type Dev = <B as burn::tensor::backend::BackendTypes>::Device;

    #[test]
    fn physical_to_normalized_round_trips_through_denormalize() {
        use crate::routing::utils::denormalize;
        type AB = Autodiff<NdArray<f32>>;

        let device = <AB as burn::tensor::backend::BackendTypes>::Device::default();

        // Linear range (n parameter).
        let range = [0.015_f32, 0.25];
        let physical = vec![0.05_f32];
        let norm = physical_to_normalized(&physical, range, false);
        let norm_t: Tensor<AB, 1> = Tensor::from_floats(norm.as_slice(), &device);
        let denorm = denormalize(norm_t, range, false);
        let recovered: Vec<f32> = denorm.into_data().into_vec().unwrap();
        assert!(
            (recovered[0] - 0.05).abs() < 1e-6,
            "linear round-trip failed: {} != 0.05",
            recovered[0]
        );

        // Log-space range (p_spatial). p_spatial range is [1.0, 200.0]; the
        // +1e-6 epsilon barely matters here but the test still verifies the
        // formula matches denormalize's branch exactly.
        let p_range = [1.0_f32, 200.0];
        let p_physical = vec![21.0_f32];
        let p_norm = physical_to_normalized(&p_physical, p_range, true);
        let p_norm_t: Tensor<AB, 1> = Tensor::from_floats(p_norm.as_slice(), &device);
        let p_denorm = denormalize(p_norm_t, p_range, true);
        let p_recovered: Vec<f32> = p_denorm.into_data().into_vec().unwrap();
        assert!(
            (p_recovered[0] - 21.0).abs() < 1e-4,
            "log round-trip failed: {} != 21.0",
            p_recovered[0]
        );
    }

    #[test]
    fn leakance_override_apply_replaces_masked_entries_only() {
        let device = <B as burn::tensor::backend::BackendTypes>::Device::default();
        let ov = LeakanceOverride {
            mask: vec![0.0, 1.0, 0.0, 1.0],
            k_d: vec![0.0, 1.0, 0.0, 0.5],
            d_gw: vec![0.0, 0.0, 0.0, 0.25],
            factor: vec![0.0, 0.9, 0.0, 0.1],
        };
        let param: Tensor<B, 1> =
            Tensor::from_floats([0.7, 0.7, 0.7, 0.7], &device);
        let out: Vec<f32> = ov
            .apply(param.clone(), &ov.k_d, &device)
            .into_data()
            .into_vec()
            .unwrap();
        assert_eq!(out, vec![0.7, 1.0, 0.7, 0.5]);
        let out_f: Vec<f32> = ov
            .apply(param, &ov.factor, &device)
            .into_data()
            .into_vec()
            .unwrap();
        assert_eq!(out_f, vec![0.7, 0.9, 0.7, 0.1]);

        // d_gw: masked positions (1, 3) take the d_gw values; unmasked stay 0.7.
        let param2: Tensor<B, 1> = Tensor::from_floats([0.7, 0.7, 0.7, 0.7], &device);
        let out_dgw: Vec<f32> = ov
            .apply(param2, &ov.d_gw, &device)
            .into_data()
            .into_vec()
            .unwrap();
        assert_eq!(out_dgw, vec![0.7, 0.0, 0.7, 0.25]);

        // All-zero mask is identity: output equals input param exactly.
        let ov_zero = LeakanceOverride {
            mask: vec![0.0; 4],
            k_d: vec![1.0, 2.0, 3.0, 4.0],
            d_gw: vec![1.0, 2.0, 3.0, 4.0],
            factor: vec![1.0, 2.0, 3.0, 4.0],
        };
        let param3: Tensor<B, 1> = Tensor::from_floats([0.1, 0.2, 0.3, 0.4], &device);
        let out_id: Vec<f32> = ov_zero
            .apply(param3, &ov_zero.k_d, &device)
            .into_data()
            .into_vec()
            .unwrap();
        assert_eq!(out_id, vec![0.1, 0.2, 0.3, 0.4]);
    }

    // -----------------------------------------------------------------------
    // RoutingParamOverride (H5/H6 parameter-swap) — unit test + parity test
    // -----------------------------------------------------------------------

    #[test]
    fn routing_param_override_replace_or_passthrough() {
        let device = Dev::default();
        let param: Tensor<B, 1> = Tensor::from_floats([0.1, 0.2, 0.3], &device);

        // None passes the input straight through, unchanged.
        let passthrough: Vec<f32> =
            RoutingParamOverride::replace_or_passthrough(param.clone(), &None, &device)
                .into_data()
                .into_vec()
                .unwrap();
        assert_eq!(passthrough, vec![0.1, 0.2, 0.3]);

        // Some(vals) replaces every entry (whole-batch, not masked).
        let replaced: Vec<f32> = RoutingParamOverride::replace_or_passthrough(
            param,
            &Some(vec![0.9, 0.8, 0.7]),
            &device,
        )
        .into_data()
        .into_vec()
        .unwrap();
        assert_eq!(replaced, vec![0.9, 0.8, 0.7]);
    }

    #[test]
    #[should_panic(expected = "RoutingParamOverride length")]
    fn routing_param_override_length_mismatch_panics() {
        let device = Dev::default();
        let param: Tensor<B, 1> = Tensor::from_floats([0.1, 0.2, 0.3], &device);
        RoutingParamOverride::replace_or_passthrough(param, &Some(vec![0.9, 0.8]), &device);
    }

    /// Build a minimal `RoutingTensors<B>` (inner backend, no Autodiff) for a
    /// linear chain of `n` reaches with `t` hourly steps and a single gauge
    /// at the outlet. Mirrors `tests/leakance_off_parity.rs::minimal_routing_tensors`
    /// but on the inner backend, matching `forward_eval`'s signature.
    fn minimal_eval_tensors(n: usize, t: usize, f_attrs: usize, device: &Dev) -> RoutingTensors<B> {
        use crate::data::{RhoWindow, Staid};
        use crate::sparse::SparseAdjacency;
        use chrono::NaiveDate;

        let adjacency = {
            let mut dense = vec![0.0_f32; n * n];
            for i in 0..n - 1 {
                dense[(i + 1) * n + i] = 1.0;
            }
            SparseAdjacency::from_dense(n, &dense, vec![1000.0; n], vec![0.001; n])
        };

        let attrs_vec = vec![0.5_f32; n * f_attrs];
        let spatial_attributes =
            Tensor::<B, 2>::from_data(TensorData::new(attrs_vec, [n, f_attrs]), device);

        let mut qp_data = vec![0.0_f32; t * n];
        for ti in 0..t {
            let phase = (ti as f32) / (t.max(2) - 1) as f32 * 4.0 * std::f32::consts::PI;
            for ri in 0..n {
                qp_data[ti * n + ri] = (5.0 + phase.sin() * 2.0).max(0.1);
            }
        }
        let q_prime = Tensor::<B, 2>::from_data(TensorData::new(qp_data, [t, n]), device);

        let q_prime_daily =
            Tensor::<B, 2>::from_data(TensorData::new(Vec::<f32>::new(), [0, n]), device);
        let precip_hourly =
            Tensor::<B, 2>::from_data(TensorData::new(Vec::<f32>::new(), [0, n]), device);
        let temp_hourly =
            Tensor::<B, 2>::from_data(TensorData::new(Vec::<f32>::new(), [0, n]), device);

        let flat_indices = Tensor::<B, 1, Int>::from_data(
            TensorData::from([(n - 1) as i32].as_slice()),
            device,
        );
        let group_ids =
            Tensor::<B, 1, Int>::from_data(TensorData::from([0i32].as_slice()), device);

        RoutingTensors {
            adjacency,
            spatial_attributes,
            q_prime,
            q_prime_daily,
            precip_hourly,
            temp_hourly,
            observations: ndarray::Array2::zeros((1, 1)),
            flat_indices,
            group_ids,
            num_gauges: 1,
            gauge_staids: vec![Staid::new("dummy")],
            window: RhoWindow {
                start_day_idx: 0,
                rho_days: 1,
                window_start: NaiveDate::from_ymd_opt(1990, 1, 1).unwrap(),
            },
            initial_state: None,
            impervious_mask: None,
            reservoir_rows: None,
            stage: None,
        }
    }

    /// Build a KAN head with `learnable_parameters = [n, q_spatial, p_spatial]`
    /// on the inner backend (no leakance, no disagg) — matches `forward_eval`'s
    /// `head: &KanHead<I>` signature.
    fn minimal_eval_head(f_attrs: usize, device: &Dev) -> KanHead<B> {
        use crate::nn::kan_head::KanHeadConfig;
        KanHeadConfig::new(
            (0..f_attrs).map(|i| format!("attr_{i}")).collect(),
            vec!["n".to_string(), "q_spatial".to_string(), "p_spatial".to_string()],
            42,
        )
        .with_hidden_size(8)
        .with_num_hidden_layers(1)
        .init::<B>(device)
    }

    /// The parity gate H5/H6 must pass before any swap result is trusted:
    /// round-tripping a head's own `n`/`q_spatial`/`p_spatial` output through
    /// denormalize -> `physical_to_normalized` -> `RoutingParamOverride` (the
    /// exact path a real donor-NetCDF injection takes) must reproduce the
    /// un-overridden forward to the same f32 floor already established by
    /// `compare_ddr_sandbox` (CLAUDE.md invariant 1, < 1e-3 m3/s absolute).
    #[test]
    fn routing_param_override_own_dump_round_trip_matches_baseline() {
        let device = Dev::default();
        let n = 5usize;
        let t = 24usize;
        let f = 4usize;

        let tensors = minimal_eval_tensors(n, t, f, &device);
        let head = minimal_eval_head(f, &device);
        let mut cfg = Config::default();
        cfg.params.parameter_ranges.n = [0.01, 0.25];
        cfg.params.parameter_ranges.q_spatial = [0.1, 0.9];
        cfg.params.parameter_ranges.p_spatial = [1.0, 200.0];

        // Baseline: no override.
        let baseline = forward_eval::<B>(&cfg, &tensors, &head, &device, false, None, None, None);
        let baseline_vals: Vec<f32> = baseline.into_data().into_vec().unwrap();

        // Round-trip the head's own normalized output through physical space
        // and back — mirrors dump_parameters::write_netcdf (denormalize) +
        // param_dump::load_comid_field + physical_to_normalized (read side).
        let params_map = head.forward(tensors.spatial_attributes.clone());
        let log_space = |name: &str| cfg.params.log_space_parameters.iter().any(|s| s == name);
        let round_trip = |name: &str, range: [f32; 2]| -> Vec<f32> {
            let norm = params_map.get(name).expect("head missing param").clone();
            let physical = denormalize(norm, range, log_space(name));
            let physical_vals: Vec<f32> = physical.into_data().into_vec().unwrap();
            physical_to_normalized(&physical_vals, range, log_space(name))
        };
        let ov = RoutingParamOverride {
            n: Some(round_trip("n", cfg.params.parameter_ranges.n)),
            q_spatial: Some(round_trip("q_spatial", cfg.params.parameter_ranges.q_spatial)),
            p_spatial: Some(round_trip("p_spatial", cfg.params.parameter_ranges.p_spatial)),
        };

        let overridden =
            forward_eval::<B>(&cfg, &tensors, &head, &device, false, None, None, Some(&ov));
        let overridden_vals: Vec<f32> = overridden.into_data().into_vec().unwrap();

        assert_eq!(baseline_vals.len(), overridden_vals.len());
        let max_abs_diff = baseline_vals
            .iter()
            .zip(overridden_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_abs_diff < 1e-3,
            "own-dump round-trip diverged from baseline: max abs diff {max_abs_diff} m3/s"
        );
    }

    #[test]
    fn scatter_add_three_gauges_two_groups() {
        // 4 segments × 2 timesteps.
        //   runoff = [[1, 10], [2, 20], [3, 30], [4, 40]]
        // outflow_idx = [[0, 1], [2], [3]]
        //   → flat_indices = [0, 1, 2, 3], group_ids = [0, 0, 1, 2]
        // expected (G=3, T=2): [[1+2=3, 10+20=30], [3, 30], [4, 40]]
        let device = Dev::default();
        let runoff = Tensor::<B, 2>::from_data(
            TensorData::new(vec![1.0f32, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0], [4, 2]),
            &device,
        );
        let flat = Tensor::<B, 1, Int>::from_data(
            TensorData::from([0i32, 1, 2, 3].as_slice()),
            &device,
        );
        let group = Tensor::<B, 1, Int>::from_data(
            TensorData::from([0i32, 0, 1, 2].as_slice()),
            &device,
        );
        let out = scatter_add_by_group(runoff, flat, group, 3);
        let v: Vec<f32> = out.into_data().into_vec().unwrap();
        assert_eq!(v, vec![3.0, 30.0, 3.0, 30.0, 4.0, 40.0]);
    }
}
