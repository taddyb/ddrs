//! Test-phase evaluation loop. Mirrors
//! `~/projects/ddr/scripts/train_and_test.py::_test` (lines 43-119).
//!
//! Unlike the training loop, batches iterate TIME (not gauges) and the
//! network is the static all-gauges union. Cross-chunk routing state is
//! threaded via `tensors.initial_state` (the final per-reach discharge column
//! of each chunk is injected as the initial discharge of the next chunk).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Once;

use burn::tensor::backend::Backend;
use chrono::NaiveDate;
use ndarray::{s, Array2};

use crate::config::Config;
use crate::data::dataset::MeritGagesDataset;
use crate::data::error::{DataError, Result};
use crate::data::TestWindow;
use crate::nn::kan_head::KanHead;
use crate::training::{
    forward_with_frozen_params, scatter_add_by_group,
    tau_trim_and_downsample, FrozenParams, Metrics, ZetaSums,
};

/// Source of MC parameters at eval time.
pub enum EvalParams<'a, I: Backend> {
    Frozen(&'a FrozenParams),
    KanHead(&'a KanHead<I>),
}

pub struct EvalOutput {
    pub predictions_daily: Array2<f32>,  // (n_all_gauges, n_days_trimmed)
    pub observations_daily: Array2<f32>, // (n_all_gauges, n_days_trimmed)
    pub gage_ids: Vec<String>,
    pub time_range_daily: Vec<NaiveDate>,
    pub metrics: Metrics,
    /// Eval-window mean |zeta| per eval-network reach (m³/s). `Some` only when
    /// leakance was active (KanHead params + `use_leakance`).
    pub zeta_abs_mean: Option<Vec<f32>>,
    /// Eval-window mean signed zeta per reach (m³/s; positive = losing).
    pub zeta_net_mean: Option<Vec<f32>>,
    /// Eval-window mean routed depth per reach (m). Same gating as zeta.
    pub zeta_depth_mean: Option<Vec<f32>>,
    /// Eval-window mean plan-view wetted area `area_z` per reach (m²).
    pub zeta_area_z_mean: Option<Vec<f32>>,
    /// Eval-window mean routed discharge per reach (m³/s).
    pub zeta_q_mean: Option<Vec<f32>>,
    /// COMIDs aligned to the zeta vectors (eval-network topological order).
    pub zeta_comids: Option<Vec<i64>>,
    /// Per-dam S28 clamp account over the test period (`release_clamp.csv`),
    /// one record per dam armed at least once. `None` without dam rows.
    pub dam_clamp: Option<Vec<crate::training::release_eval::DamClampRecord>>,
    /// Per-dam flood pool account over the test period (`release_pool.csv`),
    /// one record per dam pooled at least once. `None` without a pool.
    pub dam_pool: Option<Vec<crate::training::release_eval::PoolRecord>>,
}

/// Returns a diagnostic reason when a chunk's predictions are provably wrong
/// rather than merely low-skill: all exactly zero, or containing a
/// non-finite value. This is ONE fingerprint of the silent-corruption
/// failure mode below — kept as defense-in-depth alongside
/// [`worker_panic_detected`], since it doesn't depend on the panic hook
/// having fired.
fn corrupted_chunk_reason(pred: &Array2<f32>) -> Option<String> {
    if pred.iter().any(|v| !v.is_finite()) {
        return Some("non-finite value(s) in predictions".to_string());
    }
    if pred.iter().all(|&v| v == 0.0) {
        return Some("all-zero predictions".to_string());
    }
    None
}

/// Set by a global panic hook whenever ANY thread panics during an
/// `evaluate()` call. Primary detector for the silent-corruption failure
/// mode: a cubecl-cuda background worker thread (`DSD-0-0`) panics on a CUDA
/// OOM, but the panic never propagates to the caller and the main thread
/// keeps looping with whatever half-written buffer cubecl left behind.
/// `corrupted_chunk_reason`'s all-zero/non-finite check is NOT sufficient on
/// its own — confirmed 2026-07-16: a repeat of this exact incident produced
/// a chunk with plausible-looking finite, non-zero values (stale GPU memory
/// from a previous op) that slipped past it while the worker thread
/// panicked dozens of times underneath.
static WORKER_PANICKED: AtomicBool = AtomicBool::new(false);
static INSTALL_PANIC_HOOK: Once = Once::new();

/// Idempotent; wraps (does not replace) the default hook so panic messages
/// still print. Must be called before the eval chunk loop starts.
fn ensure_panic_hook_installed() {
    INSTALL_PANIC_HOOK.call_once(|| {
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            WORKER_PANICKED.store(true, Ordering::SeqCst);
            default_hook(info);
        }));
    });
}

/// Clears any panic recorded before this call (e.g. from an unrelated prior
/// `evaluate()` invocation in the same process) and reports whether a panic
/// happened since.
fn take_worker_panicked() -> bool {
    WORKER_PANICKED.swap(false, Ordering::SeqCst)
}

pub fn evaluate<I: Backend>(
    cfg: &Config,
    dataset: &MeritGagesDataset,
    params: EvalParams<I>,
    device: &I::Device,
    batch_size_days: usize,
    checkpoint_path: &Path,
) -> Result<EvalOutput> {
    ensure_panic_hook_installed();
    take_worker_panicked(); // clear any stale flag from an unrelated prior call

    // The gate is scored at its FINAL scheduled temperature
    // (`forward_eval_core`); say so in the run log so a reader can tell which
    // model these metrics belong to.
    if let Some(gate) = cfg.params.leakance_gate.as_ref() {
        eprintln!(
            "leakance gate: final temperature tau={} (eval applies the last scheduled value)",
            gate.final_temperature()
        );
    }

    let axis = dataset.time_axis().clone();
    let n_days_total = axis.num_days;
    assert!(batch_size_days > 0, "batch_size_days must be positive");

    // Probe with a 1-day chunk to size gauges (cheapest path that forces the
    // static-network cache to build).
    let probe = TestWindow::new(&axis, 0, 1);
    let probe_batch = dataset.collate_window(&probe)?;
    let n_all_gauges = probe_batch.gauge_staids.len();
    let gauge_staids = probe_batch.gauge_staids.clone();
    let reach_comids: Vec<i64> = probe_batch.divide_comids.iter().map(|c| c.0).collect();
    // The same COMIDs name the dam rows of the clamp account (the eval
    // network is static across chunks).
    let dam_comids = reach_comids.clone();
    let n_hours_full = n_days_total * 24;

    // Accumulator: (n_all_gauges, n_hours_full) — written per chunk.
    let mut predictions_full = Array2::<f32>::zeros((n_all_gauges, n_hours_full));

    // Leakance diagnostic: accumulate per-reach zeta sums across chunks.
    // Stays empty (steps == 0) when leakance is off or params are Frozen.
    let mut zeta_sums: ZetaSums<I> = ZetaSums::new();
    // Per-dam clamp account across chunks (empty without dam rows).
    let mut dam_clamp = crate::training::release_eval::DamClampSums::default();
    // The stage block's end-of-chunk state and volume account; unused
    // without `params.stage_routing`.
    let mut stage_state = crate::training::forward::StageEvalState::default();
    let stage_on = cfg.stage_routing_on();

    // Static network attributes do not change across eval chunks. Run the KAN
    // head once in IEEE f32 before the chunk loop so CUDA eval avoids both TF32
    // drift and 366 redundant host evaluations.
    let cached_kan_params = match &params {
        EvalParams::KanHead(head) => {
            let (n_rows, n_cols) = probe_batch.spatial_attributes_normalized.dim();
            let attrs = burn::tensor::Tensor::<I, 2>::from_data(
                burn::tensor::TensorData::new(
                    probe_batch
                        .spatial_attributes_normalized
                        .iter()
                        .copied()
                        .collect(),
                    [n_rows, n_cols],
                ),
                device,
            );
            Some(head.forward_ieee_f32(attrs))
        }
        EvalParams::Frozen(_) => None,
    };

    // Helper: dispatch the forward based on EvalParams.
    //
    // Returns `(gauge_predictions, Option<per_reach_final_col>)`:
    //   - gauge_predictions: (n_all_gauges, chunk_hours) — written into predictions_full.
    //   - per_reach_final_col: the last discharge column over all n_reaches in the
    //     eval network (not gauge-aggregated). `Some` for the KanHead path, `None`
    //     for FrozenParams (legacy baseline path that does not support state injection).
    //
    // `initial_state`: when `Some`, sets `tensors.initial_state` before the forward so
    // the engine starts from the previous chunk's final discharge instead of hotstarting.
    // Completion years: the dams active in a chunk are those built by its
    // start date (`training::forward::apply_reservoir_rows`). Logged whenever
    // the count changes, so a run.log shows when each group of dams switched on.
    let mut last_active_dams: Option<usize> = None;
    let mut run_chunk = |window: &TestWindow, initial_state: Option<Vec<f32>>| -> Result<(Array2<f32>, Option<Vec<f32>>)> {
        let batch = dataset.collate_window(window)?;
        if let Some(rows) = batch.reservoir_rows.as_ref() {
            let n_active = rows.n_active_on(window.window_start);
            if last_active_dams != Some(n_active) {
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr(),
                    "reservoirs: {n_active} of {} network dams active from {}",
                    rows.rows.len(),
                    window.window_start
                );
                last_active_dams = Some(n_active);
            }
        }
        let mut tensors = batch.to_tensors::<I>(device);
        // Inject cross-chunk state into tensors before the forward pass. This
        // takes priority over both the state cache and the hotstart heuristic.
        if let Some(ref q0) = initial_state {
            tensors.initial_state =
                Some(burn::tensor::Tensor::<I, 1>::from_floats(q0.as_slice(), device));
        }
        match &params {
            EvalParams::Frozen(frozen) => {
                // FrozenParams produces gauge-aggregated (G, T) directly with no
                // per-reach output to extract. State injection is NOT supported on
                // this path — it cold-restarts from hotstart on every chunk.
                // This is an acceptable limitation: FrozenParams is a legacy
                // verification baseline, never used in production eval.
                let pred = forward_with_frozen_params::<I>(cfg, &tensors, frozen, device, false);
                let dims = pred.dims();
                debug_assert_eq!(dims[0], n_all_gauges);
                debug_assert_eq!(dims[1], window.n_hourly());
                let v: Vec<f32> = pred.into_data().into_vec().unwrap();
                Ok((Array2::from_shape_vec((dims[0], dims[1]), v).unwrap(), None))
            }
            EvalParams::KanHead(head) => {
                // forward_eval_reaches returns per-reach (n_reaches, chunk_hours).
                // Capture the final column for cross-chunk state injection before
                // scatter-adding to gauge predictions.
                let runoff_reaches =
                    crate::training::forward::forward_eval_reaches_with_dams_cached::<I>(
                        cfg,
                        &tensors,
                        head,
                        device,
                        false,
                        Some(&mut zeta_sums),
                        &mut dam_clamp,
                        stage_on.then_some(&mut stage_state),
                        cached_kan_params.as_ref(),
                    );
                let [n_reaches, chunk_hours] = runoff_reaches.dims();
                let final_col: Vec<f32> = runoff_reaches
                    .clone()
                    .slice([0..n_reaches, chunk_hours - 1..chunk_hours])
                    .reshape([n_reaches])
                    .into_data()
                    .into_vec()
                    .unwrap();
                let pred = scatter_add_by_group(
                    runoff_reaches,
                    tensors.flat_indices.clone(),
                    tensors.group_ids.clone(),
                    tensors.num_gauges,
                );
                let dims = pred.dims();
                debug_assert_eq!(dims[0], n_all_gauges);
                debug_assert_eq!(dims[1], window.n_hourly());
                let v: Vec<f32> = pred.into_data().into_vec().unwrap();
                Ok((Array2::from_shape_vec((dims[0], dims[1]), v).unwrap(), Some(final_col)))
            }
        }
    };

    // Iterate chunks. The first chunk cold-starts (initial_state=None); each
    // subsequent chunk receives the previous chunk's final per-reach discharge
    // column as its initial state, eliminating the 35-56 m³/s restarts that
    // occurred when every chunk cold-hostarted from its own q'[0].
    //
    // FrozenParams note: the Frozen arm returns None for final_col, so
    // prev_final_state stays None and every chunk cold-restarts. This is
    // intentional — see the FrozenParams arm comment above.
    let n_chunks_total = n_days_total.div_ceil(batch_size_days);
    if cfg.godin_filter_on() && n_chunks_total > 1 {
        eprintln!(
            "warning: tidal_filter godin with {n_chunks_total} eval chunks; chunk seams leak into \
             the 71 h filter (set testing.batch_size to cover the test period)"
        );
    }
    let mut prev_final_state: Option<Vec<f32>> = None;
    let mut day_offset = 0usize;
    let mut chunk_idx = 0usize;
    while day_offset < n_days_total {
        let chunk_n = (n_days_total - day_offset).min(batch_size_days);
        let win = TestWindow::new(&axis, day_offset, chunk_n);
        if chunk_idx > 0 {
            if let EvalParams::Frozen(_) = &params {
                eprintln!(
                    "WARN(eval): FrozenParams does not support cross-chunk state injection; \
                     chunk {}/{} cold-restarts from hotstart (legacy baseline path).",
                    chunk_idx + 1,
                    n_chunks_total,
                );
            }
        }
        let (pred_arr, final_col) = run_chunk(&win, prev_final_state.take())?;
        let panic_message = take_worker_panicked()
            .then(|| "a background thread panicked during this chunk".to_string());
        if let Some(message) = panic_message.or_else(|| corrupted_chunk_reason(&pred_arr)) {
            return Err(DataError::CorruptedEvalChunk {
                path: checkpoint_path.to_path_buf(),
                chunk: chunk_idx + 1,
                total: n_chunks_total,
                message,
            });
        }
        prev_final_state = final_col;
        let h_start = day_offset * 24;
        let h_end = h_start + win.n_hourly();
        predictions_full.slice_mut(s![.., h_start..h_end]).assign(&pred_arr);
        eprintln!(
            "  chunk {}/{}: days {}..{} ({} days)",
            chunk_idx + 1,
            n_chunks_total,
            day_offset,
            day_offset + chunk_n,
            chunk_n,
        );
        day_offset += chunk_n;
        chunk_idx += 1;
    }

    // DIAGNOSTIC (opt-in, off by default): dump the PRE-TRIM hourly series so
    // `params.tau` can be swept EXACTLY offline instead of re-running eval once
    // per tau. Raw row-major f32 (n_gauges, n_hours) + a `.json` dims sidecar.
    // An env var rather than a new parameter because `evaluate` has several
    // call sites and this is a throwaway probe.
    if let Ok(dump_path) = std::env::var("DDRS_HOURLY_DUMP") {
        use std::io::Write;
        let raw: Vec<f32> = predictions_full.iter().copied().collect();
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(raw.as_ptr() as *const u8, std::mem::size_of_val(&raw[..]))
        };
        std::fs::File::create(&dump_path)
            .and_then(|mut f| f.write_all(bytes))
            .unwrap_or_else(|e| panic!("DDRS_HOURLY_DUMP write to {dump_path} failed: {e}"));
        let meta = format!(
            r#"{{"n_gauges":{n_all_gauges},"n_hours":{n_hours_full},"dtype":"f32","order":"C","tau_shipped":{}}}"#,
            cfg.params.tau
        );
        std::fs::write(format!("{dump_path}.json"), meta).ok();
        eprintln!(
            "  hourly dump -> {dump_path} ({n_all_gauges} x {n_hours_full} f32, {:.2} GB)",
            (n_all_gauges * n_hours_full * 4) as f64 / 1e9
        );
    }

    // End-of-pipeline tau-trim + daily downsample. Lift the f32 accumulator
    // into a BURN tensor for the existing tau_trim_and_downsample helper.
    let pred_full_vec: Vec<f32> = predictions_full.iter().copied().collect();
    let pred_full_t: burn::tensor::Tensor<I, 2> =
        burn::tensor::Tensor::<I, 1>::from_floats(pred_full_vec.as_slice(), device)
            .reshape([n_all_gauges, n_hours_full]);
    // Godin filter on the concatenated hourly series of gauges on stage rows,
    // before daily pooling. Chunk seams leak into the 71 h filter, hence the
    // warning above when the eval runs in more than one chunk.
    let godin_rows = if cfg.godin_filter_on() {
        crate::training::tidal_filter::stage_gauge_rows(cfg, &probe_batch, dataset.full_observations()?)
    } else {
        Vec::new()
    };
    let pred_full_t = if godin_rows.is_empty() {
        pred_full_t
    } else {
        let ids: Vec<crate::data::Staid> =
            godin_rows.iter().map(|&r| gauge_staids[r].clone()).collect();
        eprintln!("{}", crate::training::tidal_filter::godin_log_line("eval", &ids));
        crate::training::tidal_filter::godin_filter(pred_full_t, &godin_rows)
    };
    let daily_t = tau_trim_and_downsample(pred_full_t, cfg.params.tau);
    let daily_dims = daily_t.dims();
    let daily_vec: Vec<f32> = daily_t.into_data().into_vec().unwrap();
    let predictions_daily =
        Array2::from_shape_vec((daily_dims[0], daily_dims[1]), daily_vec).unwrap();

    // Observations: use the cached full-period array (does NOT trigger a
    // streamflow read). Slice [1..-1] along axis 0 and transpose to
    // (G, n_days_full - 2) to match DDR's compute_daily_runoff convention.
    let obs_full = dataset.full_observations()?; // borrow of (n_days_full, G)
    let n_days_full = obs_full.nrows();
    let obs_trimmed: Array2<f32> = obs_full.slice(s![1..n_days_full - 1, ..]).to_owned();
    // Transpose (T, G) -> (G, T) and ensure contiguous storage.
    let observations_daily: Array2<f32> = obs_trimmed
        .reversed_axes()
        .as_standard_layout()
        .to_owned();

    // Predictions after tau_trim_and_downsample: shape (G, n_days_full - 1),
    // pooled day i ↔ store day i (2026-08-08 tau convention; T_hours =
    // n_days_full * 24, trim drops 24 hours total). Observations above are
    // sliced [1..-1] (store days 1..n_days_full-2), so drop the FIRST
    // prediction day to pair store day 1..n_days_full-2 on both sides.
    // (Under the legacy convention pooled day i ↔ store day i+1 and the
    // LAST prediction day was dropped instead; the zarr time axis is
    // unchanged by the convention switch.)
    let pd_dims = predictions_daily.dim();
    let predictions_daily = predictions_daily
        .slice(s![.., 1..pd_dims.1])
        .to_owned();

    debug_assert_eq!(
        predictions_daily.shape()[1],
        observations_daily.shape()[1],
        "predictions/observations time-axis mismatch after [1..-1] alignment",
    );

    // Daily time range = axis.start + 1 .. axis.start + (n_days_full - 1).
    // Length n_days_full - 2 — matches DDR's daily_time_range[1:-1].
    let time_range_daily: Vec<NaiveDate> = (1..n_days_total - 1)
        .map(|i| axis.start + chrono::Duration::days(i as i64))
        .collect();
    debug_assert_eq!(time_range_daily.len(), predictions_daily.shape()[1]);

    let warmup = cfg.experiment.as_ref().expect("experiment").warmup;
    let metrics = Metrics::compute(
        &predictions_daily.slice(s![.., warmup..]).to_owned(),
        &observations_daily.slice(s![.., warmup..]).to_owned(),
    );

    let gage_ids: Vec<String> = gauge_staids
        .iter()
        .map(|s| s.as_str().to_string())
        .collect();

    // Leakance diagnostic: sums → per-reach means over the routed timesteps.
    let (zeta_abs_mean, zeta_net_mean, zeta_depth_mean, zeta_area_z_mean, zeta_q_mean, zeta_comids) =
        match (
            zeta_sums.abs_sum,
            zeta_sums.net_sum,
            zeta_sums.depth_sum,
            zeta_sums.area_z_sum,
            zeta_sums.q_sum,
            zeta_sums.steps,
        ) {
            (Some(abs), Some(net), Some(depth), Some(area_z), Some(q), steps) if steps > 0 => {
                let scale = 1.0_f32 / steps as f32;
                let mean = |t: burn::tensor::Tensor<I, 1>| -> Vec<f32> {
                    (t * scale).into_data().into_vec().unwrap()
                };
                (
                    Some(mean(abs)),
                    Some(mean(net)),
                    Some(mean(depth)),
                    Some(mean(area_z)),
                    Some(mean(q)),
                    Some(reach_comids),
                )
            }
            _ => (None, None, None, None, None, None),
        };

    // Dam rows: the clamp account over the whole test period, named by COMID.
    let dam_pool = (!dam_clamp.pool_by_row.is_empty()).then(|| dam_clamp.pool_records(&dam_comids));
    if let Some(records) = dam_pool.as_ref() {
        let summary = crate::training::release_eval::pool_summary(records);
        eprintln!("flood pool (test phase): {}", summary.describe("dam"));
    }
    let dam_clamp = (!dam_clamp.by_row.is_empty()).then(|| dam_clamp.records(&dam_comids));
    if let Some(records) = dam_clamp.as_ref() {
        let summary = crate::training::release_eval::clamp_summary(records, cfg.dam_floor());
        eprintln!("release clamp (test phase, {} dams): {}", records.len(), summary.describe("dam"));
    }

    if stage_on {
        use std::io::Write;
        let m = &stage_state.mass;
        if m.steps > 0 {
            let _ = writeln!(
                std::io::stderr(),
                "stage mass balance: rel {:.2e} over {} steps, gross {:.3e} m3",
                m.rel(),
                m.steps,
                m.gross_flux_m3
            );
        } else {
            let _ = writeln!(std::io::stderr(), "stage mass balance: no steps");
        }
    }

    // Final gate: the tau-trim/downsample and zeta-mean readbacks above also
    // run on the device, after the last per-chunk check — a worker panic
    // there would otherwise slip through as a clean `Ok`.
    if take_worker_panicked() {
        return Err(DataError::CorruptedEvalChunk {
            path: checkpoint_path.to_path_buf(),
            chunk: n_chunks_total,
            total: n_chunks_total,
            message: "a background thread panicked during post-loop tensor readback".to_string(),
        });
    }

    Ok(EvalOutput {
        predictions_daily,
        observations_daily,
        gage_ids,
        time_range_daily,
        metrics,
        zeta_abs_mean,
        zeta_net_mean,
        zeta_depth_mean,
        zeta_area_z_mean,
        zeta_q_mean,
        zeta_comids,
        dam_clamp,
        dam_pool,
    })
}

#[cfg(test)]
mod tests {
    use super::{corrupted_chunk_reason, ensure_panic_hook_installed, take_worker_panicked};
    use crate::config::Config;
    use crate::training::scatter_add_by_group;
    use ndarray::Array2;
    use std::sync::Mutex;

    // WORKER_PANICKED is a process-global static; serialize the two tests
    // that touch it so they can't race against each other under the default
    // parallel test harness.
    static PANIC_FLAG_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn worker_thread_panic_sets_flag() {
        let _guard = PANIC_FLAG_TEST_LOCK.lock().unwrap();
        ensure_panic_hook_installed();
        take_worker_panicked(); // clear any residual state before asserting

        let result = std::thread::spawn(|| panic!("simulated cubecl worker panic")).join();
        assert!(result.is_err());
        assert!(take_worker_panicked(), "flag should be set after a background thread panic");
        assert!(!take_worker_panicked(), "flag should be cleared by the previous take");
    }

    #[test]
    fn no_panic_leaves_flag_clear() {
        let _guard = PANIC_FLAG_TEST_LOCK.lock().unwrap();
        ensure_panic_hook_installed();
        take_worker_panicked(); // clear any residual state
        assert!(!take_worker_panicked());
    }

    #[test]
    fn healthy_chunk_is_not_corrupted() {
        let pred = Array2::from_shape_vec((2, 3), vec![0.1, 1.0, 2.5, 0.0, 3.0, 4.0]).unwrap();
        assert!(corrupted_chunk_reason(&pred).is_none());
    }

    #[test]
    fn all_zero_chunk_is_corrupted() {
        let pred = Array2::<f32>::zeros((2, 3));
        assert_eq!(
            corrupted_chunk_reason(&pred),
            Some("all-zero predictions".to_string())
        );
    }

    #[test]
    fn nan_chunk_is_corrupted() {
        let mut pred = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        pred[[1, 1]] = f32::NAN;
        assert_eq!(
            corrupted_chunk_reason(&pred),
            Some("non-finite value(s) in predictions".to_string())
        );
    }

    #[test]
    fn inf_chunk_is_corrupted() {
        let mut pred = Array2::from_shape_vec((1, 2), vec![1.0, 2.0]).unwrap();
        pred[[0, 1]] = f32::INFINITY;
        assert_eq!(
            corrupted_chunk_reason(&pred),
            Some("non-finite value(s) in predictions".to_string())
        );
    }

    /// a 30-day Juniata window routed in one chunk and in two 15-day
    /// chunks gives the same hourly gauge series, because the stage block's
    /// `(h, Q)` is carried across the chunk boundary. Control: the same two
    /// chunks without the carry differ more.
    #[test]
    fn eval_chunks_carry_the_stage_state() {
        use crate::config::{ConfigMode, SparseSolver, StageRouting};
        use crate::data::dataset::MeritGagesDataset;
        use crate::data::TestWindow;
        use crate::training::forward::{forward_eval_reaches_with_dams, StageEvalState};
        use crate::training::release_eval::DamClampSums;
        use burn::backend::NdArray;
        use burn::tensor::Tensor;

        type I = NdArray<f32>;
        let device = <I as burn::tensor::backend::BackendTypes>::Device::default();

        let mut cfg = Config::from_yaml_file_with_mode("examples/juniata/ddrs.yaml", ConfigMode::Testing)
            .expect("juniata config");
        cfg.params.sparse_solver = SparseSolver::Cpu;
        cfg.params.use_cuda_graphs = false;
        {
            let exp = cfg.experiment.as_mut().unwrap();
            exp.start_time = "1995/10/01".into();
            exp.end_time = "1995/10/30".into();
        }
        // examples/juniata/ddrs_stage.yaml settings: block on, every reach,
        // normal-depth outlet, theta 1, theta_control 0.5, 1 substep.
        cfg.params.stage_routing = Some(StageRouting { enabled: true, ..Default::default() });
        let dataset = MeritGagesDataset::open(&cfg).expect("open juniata");
        let head = crate::config::kan_config(cfg.kan_head.as_ref().unwrap(), cfg.seed).init::<I>(&device);
        let axis = dataset.time_axis().clone();
        assert_eq!(axis.num_days, 30);

        // The chunk loop of `evaluate`, hourly, with or without the stage carry.
        let hourly = |chunk_days: usize, carry: bool, stage: bool| -> Vec<f32> {
            let mut cfg = cfg.clone();
            if !stage {
                cfg.params.stage_routing = None;
            }
            let mut state = StageEvalState::default();
            let mut dams = DamClampSums::default();
            let mut prev: Option<Vec<f32>> = None;
            let mut out: Vec<Vec<f32>> = Vec::new();
            let mut day = 0;
            while day < axis.num_days {
                let n = (axis.num_days - day).min(chunk_days);
                let win = TestWindow::new(&axis, day, n);
                let batch = dataset.collate_window(&win).expect("collate");
                let mut tensors = batch.to_tensors::<I>(&device);
                if let Some(q0) = prev.as_ref() {
                    tensors.initial_state = Some(Tensor::<I, 1>::from_floats(q0.as_slice(), &device));
                }
                if !carry {
                    state.carry = None;
                }
                let reaches = forward_eval_reaches_with_dams::<I>(
                    &cfg,
                    &tensors,
                    &head,
                    &device,
                    false,
                    None,
                    &mut dams,
                    stage.then_some(&mut state),
                );
                let [nr, th] = reaches.dims();
                prev = Some(reaches.clone().slice([0..nr, th - 1..th]).reshape([nr]).into_data().into_vec().unwrap());
                let pred = scatter_add_by_group(
                    reaches,
                    tensors.flat_indices.clone(),
                    tensors.group_ids.clone(),
                    tensors.num_gauges,
                );
                out.push(pred.into_data().into_vec().unwrap());
                day += n;
            }
            // Concatenate the chunks along time (one gauge): the chunk
            // boundary column is the next chunk's first column.
            out.into_iter().flatten().collect()
        };
        let max_rel = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1e-3)).fold(0.0, f32::max)
        };
        let one = hourly(30, true, true);
        let two = hourly(15, true, true);
        let two_no_carry = hourly(15, false, true);
        let mc_one = hourly(30, true, false);
        let mc_two = hourly(15, true, false);
        assert!(one.iter().chain(&two).all(|v| v.is_finite()));
        let with_carry = max_rel(&one, &two);
        let without = max_rel(&one, &two_no_carry);
        let mc_split = max_rel(&mc_one, &mc_two);
        println!(
            "eval chunks, stage on: max rel diff 1 vs 2 chunks {with_carry:.3e} (no carry {without:.3e}); \
             MC only {mc_split:.3e}"
        );
        // The MC rows alone differ by `mc_split` between the two chunkings:
        // `forward` never reads the last q' row of a chunk, so chunk 2 uses
        // one hour of forcing early (tests/eval_chunk_continuity.rs). That is
        // the floor; the carry must add nothing beyond it and must matter.
        assert!(with_carry < 1e-2, "stage chunks differ by rel {with_carry}");
        assert!(with_carry <= mc_split * 1.5, "stage chunks differ by {with_carry}, MC floor {mc_split}");
        assert!(with_carry * 10.0 < without, "the carry does nothing: {with_carry} vs {without}");

        // `evaluate` itself threads the state (daily, tau-trimmed).
        let run = |days: usize| {
            super::evaluate::<I>(&cfg, &dataset, super::EvalParams::KanHead(&head), &device, days, std::path::Path::new("ckpt"))
                .expect("evaluate")
                .predictions_daily
        };
        let (d30, d15) = (run(30), run(15));
        let rel = d30.iter().zip(d15.iter()).map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1e-3)).fold(0.0f32, f32::max);
        println!("evaluate daily, 1 vs 2 chunks: max rel diff {rel:.3e}");
        assert!(rel < 1e-2, "evaluate daily differs by rel {rel}");
    }
}
