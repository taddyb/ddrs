//! Subset of the DDR `Config` schema needed by the routing core and dataset.
//!
//! Mirrors `~/projects/ddr/src/ddr/validation/configs.py`. The routing core
//! reads `params`; SP-3 dataset code reads `data_sources`, `experiment`, and
//! `mlp`. Higher-level fields are kept optional so `Config::default()` still
//! works for code that only needs the solver.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde::de::Error as _;
use serde::Deserialize;

use crate::data::error::{DataError, Result};

// ---------------------------------------------------------------------------
// ConfigMode
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ConfigMode {
    Training,
    Testing,
}

// ---------------------------------------------------------------------------
// Workflow
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq, clap::ValueEnum,
    serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
#[clap(rename_all = "kebab-case")]
pub enum Workflow {
    /// Train the KAN head (requires `mode: training`).
    Train,
    /// Evaluate a trained checkpoint over the testing window (requires `mode: testing`).
    Eval,
    /// Train, then evaluate, then compare against the summed-Q' baseline.
    TrainAndTest,
}

// ---------------------------------------------------------------------------
// New top-level sections (SP-3)
// ---------------------------------------------------------------------------

/// Deserialize `attributes` as either a bare path string or a YAML list of
/// path strings. A bare string maps to a single-element `Vec`; a list maps
/// one-to-one. An empty list is a hard error. Preserved so all existing
/// configs (which use the bare-path form) parse unchanged.
fn deserialize_one_or_many_paths<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<std::path::PathBuf>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, Visitor};

    struct OneOrManyPaths;

    impl<'de> Visitor<'de> for OneOrManyPaths {
        type Value = Vec<std::path::PathBuf>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a path string or a list of path strings")
        }

        fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
            Ok(vec![std::path::PathBuf::from(v)])
        }

        fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
            Ok(vec![std::path::PathBuf::from(v)])
        }

        fn visit_seq<A: de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut paths: Vec<std::path::PathBuf> = Vec::new();
            while let Some(s) = seq.next_element::<String>()? {
                paths.push(std::path::PathBuf::from(s));
            }
            if paths.is_empty() {
                return Err(A::Error::custom(
                    "data_sources.attributes: list must not be empty",
                ));
            }
            Ok(paths)
        }
    }

    deserializer.deserialize_any(OneOrManyPaths)
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataSources {
    #[serde(deserialize_with = "deserialize_one_or_many_paths")]
    pub attributes: Vec<std::path::PathBuf>,
    /// Pre-built CONUS adjacency zarr store. Either both adjacency keys must
    /// be present, or `geospatial_fabric` must be provided for managed builds.
    #[serde(default)]
    pub conus_adjacency: Option<std::path::PathBuf>,
    /// Pre-built per-gauge adjacency zarr store. Either both adjacency keys must
    /// be present, or `geospatial_fabric` must be provided for managed builds.
    #[serde(default)]
    pub gages_adjacency: Option<std::path::PathBuf>,
    pub streamflow: std::path::PathBuf,
    pub observations: std::path::PathBuf,
    pub gages: std::path::PathBuf,
    /// Optional hourly AORC precipitation store (`merit_unit_catchments.zarr`,
    /// zarr v3). CONUS-only; drives the precip-conditioned disaggregation head.
    /// Mandatory whenever `kan_head.disaggregation:` is present and enabled
    /// (the head always consumes precip); unused otherwise.
    #[serde(default)]
    pub aorc_precip: Option<std::path::PathBuf>,
    /// Path to the MERIT flowlines fabric: `.shp` (sibling `.dbf` read),
    /// `.dbf`, or `.gpkg` (attribute columns read via SQL; geometry never
    /// opened in any format). Matches DDR's `geospatial_fabric_gpkg` artifact.
    /// Required when `conus_adjacency` and `gages_adjacency` are absent;
    /// used by `ddrs plan` to build them.
    #[serde(default)]
    pub geospatial_fabric: Option<std::path::PathBuf>,
    /// Feature layer to read when `geospatial_fabric` is a `.gpkg` with more
    /// than one feature layer (e.g. a file holding both flowlines and
    /// catchments). Optional for single-layer gpkg files; invalid for
    /// `.shp`/`.dbf` fabrics.
    #[serde(default)]
    pub geospatial_fabric_layer: Option<String>,
    /// Path to a DDR gridded (ISIMIP DDM30) **sub-reach** adjacency zarr —
    /// the output of DDR's `scripts/build_subdivided_adjacency.py` (`order`,
    /// `parent_cell`, `indices_0/1`, `length_m`, `slope`). A third,
    /// mutually-exclusive adjacency source next to `geospatial_fabric` and
    /// the explicit zarr pair: `ddrs plan` turns it into ddrs's subdivided
    /// store layout (parent = grid cell, pieces = sub-reaches) plus per-gauge
    /// subgraphs under `.ddrs/adjacency/<key>/`. See
    /// `research/specs/2026-09-08-ddrs-gridded-routing-design.md`.
    #[serde(default)]
    pub gridded_network: Option<std::path::PathBuf>,
    /// Reservoir table CSV for `params.use_reservoirs` (option C in
    /// `.claude/RESERVOIRS.md`): header `COMID,T_days`, extra columns
    /// ignored; read by `data::store::reservoirs::read_reservoir_table`.
    /// Required when `params.use_reservoirs: true`; ignored otherwise.
    #[serde(default)]
    pub reservoirs: Option<std::path::PathBuf>,
    /// Prescribed downstream stage series for `params.stage_routing` with
    /// `downstream_boundary: prescribed_stage`. Required then, rejected
    /// otherwise (`validate_stage_routing`).
    #[serde(default)]
    pub stage_boundary: Option<std::path::PathBuf>,
    /// Per-reach channel-geometry table for `params.stage_routing` with
    /// `geometry: table` or `mixed`. Required then, rejected otherwise
    /// (`validate_stage_routing`).
    #[serde(default)]
    pub channel_geometry: Option<std::path::PathBuf>,
    /// Optional per-source icechunk snapshot pins: source name → snapshot id
    /// (Crockford base32, as icechunk prints it). A pinned source is opened at
    /// `VersionInfo::SnapshotId` instead of the `main` branch tip, so a run is
    /// reproducible even after the store is appended to. Only the two
    /// icechunk-backed sources can be pinned (`ICECHUNK_PINNABLE`); a pin on
    /// any other name is rejected at load rather than silently ignored.
    /// Absent (the default) ⇒ every source opens at the `main` tip, exactly as
    /// before.
    #[serde(default)]
    pub pins: Option<BTreeMap<String, String>>,
}

/// The `data_sources` keys backed by an icechunk repository, and therefore the
/// only ones `data_sources.pins` can name.
pub const ICECHUNK_PINNABLE: [&str; 2] = ["streamflow", "observations"];

impl DataSources {
    /// The pinned icechunk snapshot id for `source`, if one is configured.
    pub fn pin_for(&self, source: &str) -> Option<&str> {
        self.pins
            .as_ref()
            .and_then(|p| p.get(source))
            .map(String::as_str)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Experiment {
    pub batch_size: usize,
    pub start_time: String,
    pub end_time: String,
    pub epochs: usize,
    pub rho: Option<usize>,
    #[serde(default)]
    pub shuffle: bool,
    pub warmup: usize,
    #[serde(default)]
    pub learning_rate: BTreeMap<usize, f32>,
    #[serde(default)]
    pub grad_clip_max_norm: Option<f32>,
    #[serde(default)]
    pub checkpoint: Option<std::path::PathBuf>,
    /// Optional path to a day-boundary discharge state cache (netCDF produced
    /// by `--mode state-cache` in the probe binary). When set, `collate`
    /// attaches the window-start per-reach Q vector as
    /// `RoutingBatch::initial_state`. Absent → `None` → all behavior
    /// byte-identical to the no-cache path (the hotstart heuristic remains in
    /// effect until Task 3 wires the state into the forward pass).
    #[serde(default)]
    pub state_cache: Option<std::path::PathBuf>,
    /// Training objective. Defaults to L1 (the historical loss) so configs
    /// without a `loss:` block are byte-for-byte unchanged in behavior.
    #[serde(default)]
    pub loss: LossConfig,
    /// Master switch for optimizer micro-batching (gradient accumulation),
    /// following the `use_leakance`/`use_cuda_graphs` flag convention.
    /// Default `false` ⇒ byte-identical single-batch training regardless of
    /// `grad_accum_steps` (the tuning stays in the file, inert). `true`
    /// requires `grad_accum_steps >= 2` — rejected at load otherwise, so the
    /// switch can never be a silent no-op.
    /// Which optimizer to use. `adam` (default) preserves every historical
    /// run; `adadelta` matches dHBV's `torch.optim.Adadelta(params)` — a
    /// scale-free update that needs no lr schedule (`lr` is ignored) and can
    /// take meaningful steps when gradient accumulation reduces the run to a
    /// few dozen updates, where Adam's per-step movement is capped at `lr`.
    #[serde(default)]
    pub optimizer: OptimizerKind,
    #[serde(default)]
    pub use_grad_accum: bool,
    /// Group size for `use_grad_accum: true`: number of micro-batches (each
    /// `batch_size` gauges) whose gradients are summed into ONE optimizer
    /// step — effective batch `N × batch_size` at the peak memory of a single
    /// micro-batch. Each micro-batch loss is weighted by its share of the
    /// pooled valid-residual denominator, so the accumulated gradient equals
    /// the true large-batch gradient (see `tests/grad_accum_equivalence.rs`).
    /// When accumulating, the sampler keeps the partial tail batch
    /// (`drop_last = false`) instead of silently dropping
    /// `n_gauges % batch_size` gauges each epoch.
    /// NOTE: iterations-per-epoch shrink by ~N — keep total update count in
    /// mind when comparing to a single-batch baseline.
    #[serde(default)]
    pub grad_accum_steps: Option<usize>,
}

impl Experiment {
    /// The micro-batch group size the trainer actually runs: `1` (single
    /// batch) unless `use_grad_accum: true`, in which case the validated
    /// `grad_accum_steps`. Single source of truth for the driver.
    pub fn effective_grad_accum_steps(&self) -> usize {
        if self.use_grad_accum {
            self.grad_accum_steps.unwrap_or(1).max(1)
        } else {
            1
        }
    }
}

/// Which optimizer the training loop constructs. See `experiment.optimizer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OptimizerKind {
    /// `torch.optim.Adam` defaults (β=0.9/0.999, ε=1e-8) with the YAML
    /// `learning_rate` schedule. The historical choice.
    #[default]
    Adam,
    /// `torch.optim.Adadelta` defaults (ρ=0.9, ε=1e-6, lr=1.0). Ignores the
    /// `learning_rate` schedule by design — AdaDelta derives its own step
    /// size from the ratio of accumulated updates to accumulated gradients.
    Adadelta,
}

/// Selects the training objective and (for the composite objective) its
/// component weights. See `src/training/loss.rs`.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
#[serde(deny_unknown_fields)]
pub struct LossConfig {
    /// Which objective to optimize.
    pub kind: LossKind,
    /// Weight on the `1 - NNSE` term (composite `nnse-kge` objective, and the
    /// optional NNSE guard of the component-weighted `kge` objective).
    pub nnse_weight: f32,
    /// Weight on the `1 - KGE` Euclidean term (composite `nnse-kge` only).
    pub kge_weight: f32,
    /// Weight on the `(r - 1)²` correlation term (component-weighted `kge` only).
    pub r_weight: f32,
    /// Weight on the `(α - 1)²` variance-ratio term (component-weighted `kge`
    /// only). This is the restoring force against MC over-attenuation — raise
    /// it to push `σ_sim/σ_obs` back toward 1.
    pub alpha_weight: f32,
    /// Weight on the `(β - 1)²` mean-ratio term (component-weighted `kge` only).
    pub beta_weight: f32,
    /// Per-gauge upper bound on the weighted KGE-component sum before averaging
    /// (component-weighted `kge` only). Gauges with near-constant observed flow
    /// have a collapsing `std_o`/`mean_o` denominator, so `(α-1)²`/`(β-1)²` can
    /// explode and hijack the batch gradient (a single gauge drove batch loss to
    /// ~1e4 in testing). Clamping each gauge's contribution — DDR's
    /// `hydrograph_loss` uses the same trick at 10 — keeps the restoring signal
    /// from well-posed gauges while bounding the pathological ones.
    pub kge_clamp: f32,
    /// Stabilization constant added to variance denominators / mean-bias
    /// denominator so near-constant gauges don't produce NaN gradients.
    /// Matches DDR `hydrograph_loss`'s `eps=0.1`.
    pub eps: f32,
    /// `lambda` on the time-derivative term of [`LossKind::NseBatchDeriv`]
    /// (`L = L_nse_batch + lambda * L_deriv`). Ignored — never read — by
    /// every other objective, so an `l1` / `nnse-kge` / `kge` / `nse-batch`
    /// run is byte-identical to one from before this field existed.
    /// `0.0` reduces `nse-batch-deriv` to exactly `nse-batch`.
    pub deriv_weight: f32,
}

impl Default for LossConfig {
    fn default() -> Self {
        // L1 fallback preserves the prior training behavior exactly.
        Self {
            kind: LossKind::L1,
            nnse_weight: 1.0,
            kge_weight: 1.0,
            r_weight: 1.0,
            alpha_weight: 1.0,
            beta_weight: 1.0,
            kge_clamp: 10.0,
            eps: 0.1,
            deriv_weight: 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LossKind {
    /// `mean(|p - o|)` — the historical objective; rewards peak attenuation.
    #[default]
    L1,
    /// `λ_nnse·(1 - NNSE) + λ_kge·(1 - KGE)`, per gauge. The KGE term's
    /// `(α-1)²` restores the hydrograph variance L1/NSE shrink away.
    NnseKge,
    /// Per gauge `r_w·(r-1)² + α_w·(α-1)² + β_w·(β-1)² + nnse_w·(1-NNSE)`.
    /// The KGE components are weighted individually (no sqrt Euclidean term,
    /// so no gradient singularity at perfect KGE), letting `α_w` up-weight the
    /// anti-attenuation restoring force. See `src/training/loss.rs`.
    Kge,
    /// dHBV's batch-NSE (hydroDL `NSELossBatch`, Frederick 2019):
    /// `mean over valid (day, gauge) of (sim − obs)² / (σ_gauge + eps)²`,
    /// where `σ_gauge` is the gauge's observed-discharge standard deviation
    /// over the **training period** (fixed, not per window). Normalizing by
    /// σ stops high-variance basins from dominating the batch gradient the
    /// way raw L1 does — the conditioning half of the dHBV recipe that
    /// pairs with the AdaDelta optimizer.
    NseBatch,
    /// [`LossKind::NseBatch`] plus `deriv_weight` times the same quantity on
    /// CONSECUTIVE-DAY DIFFERENCES, each gauge normalized by its own observed
    /// difference std over the training period:
    /// `L = L_nse_batch + lambda * mean over adjacent valid (day, gauge) pairs
    /// of ((dsim - dobs)^2 / (sigma_d_gauge + eps)^2)`.
    ///
    /// Why: the landscape study's curvature probe measured the loss curvature
    /// in Manning's `n` to be governed by the mean square of the hydrograph's
    /// TIME DERIVATIVE (findings §25), so a level-only objective leaves the
    /// `n` valley nearly flat. Scoring the derivative directly deepens it
    /// (§26 predicted ~3.7x at `lambda = 0.5`, hence that default). The level
    /// term is the unchanged `nse_batch_loss`; this is the mirror of the
    /// landscape's `nse-deriv` measurement objective
    /// (`src/experiment/landscape/objective.rs`), promoted to a trainable loss.
    NseBatchDeriv,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanHeadConfigSection {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    /// B-spline grid intervals (`num` in pykan). Default 5 matches DDR.
    #[serde(default = "default_grid")]
    pub grid: usize,
    /// B-spline order. Default 3 (cubic).
    #[serde(default = "default_k")]
    pub k: usize,
    pub input_var_names: Vec<String>,
    pub learnable_parameters: Vec<String>,
    /// Optional partition of `learnable_parameters` into independently
    /// parameterized trunks, e.g. `[[n], [p_spatial, q_spatial]]`. Absent or
    /// empty ⇒ one shared trunk feeding every output (historical
    /// architecture, preserved byte-for-byte). Must partition
    /// `learnable_parameters` exactly. See `src/nn/kan_head.rs`.
    #[serde(default)]
    pub parameter_groups: Vec<Vec<String>>,
    /// Replace the `Linear(F, H)` input projection with a `KanLayer(F, H)`
    /// (per-attribute splines instead of a linear mixing before any
    /// nonlinearity). Breaks DDR `kan.py` parity — experiment arm only.
    #[serde(default)]
    pub input_layer_kan: bool,
    /// Replace the `Linear(H, P)` read-out with a `KanLayer(H, P)`, so the
    /// outputs stop being affine functionals of one shared latent (§31).
    /// Breaks DDR `kan.py` parity — experiment arm only.
    #[serde(default)]
    pub output_layer_kan: bool,
    /// B-spline grid range for the optional boundary KanLayers above. Inner
    /// trunk layers keep rskan's `[-1, 1]`.
    #[serde(default = "default_kan_grid_range")]
    pub kan_grid_range: [f64; 2],
    /// Optional learnable daily→hourly forcing disaggregation. Absent ⇒ flat
    /// `repeat-24` (current behavior). See `src/nn/disagg_head.rs`.
    #[serde(default)]
    pub disaggregation: Option<DisaggregationSection>,
}

/// YAML `params.stage_roughness:` block. Absent (the default) ⇒ `gamma = 0`,
/// which is byte-identical to every model trained before this existed.
///
/// Makes Manning's roughness depend on stage:
///
/// ```text
///   n(d) = n_0 · (d / d_ref)^(−gamma)
/// ```
///
/// **Why.** At one cross section `p`, `q`, `n` and slope are all constant in
/// time, so Manning plus continuity lock the flood response onto a
/// one-parameter curve: `m = (2/3)·f`. Observed at-a-station hydraulic geometry
/// sits at `m ≈ 0.34` against `f ≈ 0.40`, i.e. off that curve. Roughness falling
/// as the channel fills is the one physical term that can move `m` without
/// breaking width and depth. See
/// `research/specs/2026-09-12-stage-dependent-roughness-design.md`.
///
/// Two things change in the solver, both reducing exactly at `gamma = 0`:
/// the depth exponent becomes `3/(5 + 3q + 3·gamma)`, and the celerity gains
/// `beta += gamma · A/(T·d)`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageRoughnessSection {
    /// Stage exponent. `0.0` = off. `0.183` reproduces observed at-a-station
    /// hydraulic geometry when paired with `q = 0.65`.
    ///
    /// Phase 1 of the design: a single global value, NOT a learned per-reach
    /// field. It becomes a KAN output only if the landscape probe shows it is
    /// identifiable.
    #[serde(default)]
    pub gamma: f32,
    /// Reference depth in metres. `n_0` is roughness AT THIS DEPTH, so changing
    /// it re-scales `n_0` and makes published `n` values incomparable.
    #[serde(default = "default_d_ref")]
    pub d_ref: f32,
}

/// YAML `params.leakance_gate:` block. Absent by default, and absent means the
/// gate is not applied at all (byte-identical to the historical path).
///
/// Turns the head's `leakance_factor` output from a continuous multiplier into
/// a temperature-annealed 0/1 selector,
/// `g = sigmoid(logit(clamp(u, eps, 1 − eps)) / tau)`, applied to the
/// NORMALIZED head output in every reader (`src/training/gate.rs::leakance_gate`).
/// `tau = 1` is the exact identity; smaller `tau` sharpens toward a step at
/// `u = 0.5`. The motivation is the exact scaling degeneracy between
/// `leakance_factor` and `K_D` (they multiply, so only their product reaches
/// the physics); a gate and a conductance are not degenerate with each other.
///
/// Requires `params.use_leakance: true` (`validate_leakance_gate`): a gate on a
/// disabled term is silently inert.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LeakanceGate {
    /// Temperature schedule keyed by 1-indexed epoch, resolved exactly like
    /// `experiment.learning_rate` (`LeakanceGate::resolve` takes the largest
    /// key `<= epoch`; an epoch before the first key takes the first value).
    /// Training uses the epoch's value; eval, the probe and `dump_parameters`
    /// use the FINAL value (`LeakanceGate::final_temperature`), so the scored
    /// model is the one training ended on. Values must be positive and finite.
    pub temperature: BTreeMap<usize, f32>,
}

impl LeakanceGate {
    /// Temperature in force at `epoch` (1-indexed). Mirrors
    /// `src/training/optimizer.rs::resolve_lr`: largest key `<= epoch`, else
    /// the first value. Panics on an empty schedule, which
    /// `validate_leakance_gate` rejects at load.
    pub fn resolve(&self, epoch: usize) -> f32 {
        self.temperature
            .range(..=epoch)
            .next_back()
            .map(|(_, &t)| t)
            .unwrap_or_else(|| {
                *self.temperature.values().next().expect("leakance_gate.temperature is empty")
            })
    }

    /// The last scheduled temperature: what eval, the probe and
    /// `dump_parameters` apply.
    pub fn final_temperature(&self) -> f32 {
        *self.temperature.values().next_back().expect("leakance_gate.temperature is empty")
    }
}

/// YAML `kan_head.disaggregation:` block (presence enables the head, unless
/// `enabled: false`). The head always consumes `(daily Q', that day's 24h
/// precip)` — requires `data_sources.aorc_precip` to be set. See
/// `src/nn/disagg_head.rs`. `deny_unknown_fields` because phantom keys here
/// (e.g. the removed `use_precip`) silently produced a different head than
/// intended.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DisaggregationSection {
    /// On/off switch. Default `true` — a bare block enables the head,
    /// preserving the historical presence-only contract. `false` strips the
    /// whole block at config load, so the loader falls back to flat
    /// repeat-24 (nearest) daily→hourly upsampling and the block stays in
    /// the YAML inert (the ablation switch: flip one line, change nothing
    /// else).
    #[serde(default = "default_disagg_enabled")]
    pub enabled: bool,
    #[serde(default = "default_disagg_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_disagg_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_disagg_grid")]
    pub grid: usize,
    #[serde(default = "default_disagg_k")]
    pub k: usize,
    /// Day-boundary shape-continuity blend factor λ ∈ [0, 1]. Default 0.0 ⇒
    /// fully independent per-day shapes (no continuity enforcement). Only
    /// used when `chunk_days <= 1`.
    #[serde(default)]
    pub boundary_blend: f32,
    /// Mass-balance chunk size, in days. Default `1` (absent ⇒
    /// byte-identical to every checkpoint trained before this field
    /// existed) preserves the original per-calendar-day-exact contract.
    /// `> 1` relaxes mass conservation to the CHUNK aggregate (see
    /// `DisaggHeadConfig::chunk_days` in `src/nn/disagg_head.rs`), letting
    /// storms that span a day boundary be represented as one continuous
    /// event instead of being clipped at hour 0/23.
    #[serde(default = "default_disagg_chunk_days")]
    pub chunk_days: usize,
    /// Path to a standalone-pretrained DisaggHead checkpoint (CompactRecorder
    /// `.mpk`, e.g. from `pretrain_disagg_capacity`) to warm-start from
    /// instead of a fresh random init. Absent (default) = current behavior
    /// exactly. The architecture fields above (hidden_size /
    /// num_hidden_layers / grid / k / chunk_days) MUST match what the
    /// checkpoint was trained with — `load_record` fails loudly otherwise.
    /// Operational, not architecture: deliberately NOT threaded into
    /// [`kan_config`], mirroring how `experiment.checkpoint` bypasses it.
    #[serde(default)]
    pub pretrained_checkpoint: Option<std::path::PathBuf>,
    /// Freeze this head's params after loading (`Module::no_grad()`, no
    /// further training). Default false. Requires `pretrained_checkpoint` to
    /// be set — enforced by `validate_disagg_pretrained` at config load.
    #[serde(default)]
    pub freeze: bool,
}

/// Build a [`KanHeadConfig`] from a parsed YAML section + seed, threading the
/// optional disaggregation settings. Single source of truth so every call site
/// (train bootstrap, eval, dump) builds an identical head template — required
/// for `load_record` to match a disagg-trained checkpoint.
pub fn kan_config(
    section: &KanHeadConfigSection,
    seed: u64,
) -> crate::nn::kan_head::KanHeadConfig {
    let cfg = crate::nn::kan_head::KanHeadConfig::new(
        section.input_var_names.clone(),
        section.learnable_parameters.clone(),
        seed,
    )
    .with_hidden_size(section.hidden_size)
    .with_num_hidden_layers(section.num_hidden_layers)
    .with_grid(section.grid)
    .with_k(section.k)
    .with_parameter_groups(section.parameter_groups.clone())
    .with_input_layer_kan(section.input_layer_kan)
    .with_output_layer_kan(section.output_layer_kan)
    .with_kan_grid_range(section.kan_grid_range);
    match &section.disaggregation {
        Some(d) => cfg
            .with_disagg_enabled(true)
            .with_disagg_hidden_size(d.hidden_size)
            .with_disagg_num_hidden_layers(d.num_hidden_layers)
            .with_disagg_grid(d.grid)
            .with_disagg_k(d.k)
            .with_disagg_boundary_blend(d.boundary_blend)
            .with_disagg_chunk_days(d.chunk_days),
        None => cfg,
    }
}

fn default_grid() -> usize {
    5
}
fn default_d_ref() -> f32 {
    1.0
}
fn default_kan_grid_range() -> [f64; 2] {
    [-3.0, 3.0]
}
fn default_k() -> usize {
    3
}
fn default_disagg_enabled() -> bool {
    true
}
fn default_disagg_hidden() -> usize {
    16
}
fn default_disagg_chunk_days() -> usize {
    1
}
fn default_disagg_num_hidden_layers() -> usize {
    1
}
fn default_disagg_grid() -> usize {
    3
}
fn default_disagg_k() -> usize {
    3
}

// ---------------------------------------------------------------------------
// Routing parameter types (pre-existing, kept as named-field structs)
// ---------------------------------------------------------------------------

/// Physical lower bounds applied during routing to keep the math stable.
#[derive(Debug, Clone)]
pub struct AttributeMinimums {
    pub discharge: f32,
    pub slope: f32,
    pub velocity: f32,
    pub depth: f32,
    pub bottom_width: f32,
}

impl Default for AttributeMinimums {
    fn default() -> Self {
        // Matches `Params.attribute_minimums` defaults in DDR.
        Self {
            discharge: 1e-4,
            slope: 1e-3,
            velocity: 0.01,
            depth: 0.01,
            bottom_width: 0.01,
        }
    }
}

/// Physical bounds `[min, max]` used to denormalize NN [0,1] outputs.
#[derive(Debug, Clone)]
pub struct ParameterRanges {
    pub n: [f32; 2],
    pub q_spatial: [f32; 2],
    pub p_spatial: [f32; 2],
    /// Muskingum storage weight X. Only consumed when `x_storage` is listed in
    /// `kan_head.learnable_parameters`; otherwise routing uses a constant 0.3.
    pub x_storage: [f32; 2],
    /// Hydraulic diffusivity coefficient — verbatim from DDR `configs.py`
    /// (commit c2bd0f9). Only consumed when `Params.use_leakance` is true and
    /// `K_D` is listed in `kan_head.learnable_parameters`.
    pub k_d: [f32; 2],
    /// Groundwater depth parameter. Companion to `k_d`; same activation guard.
    pub d_gw: [f32; 2],
    /// Fractional leakance weight [0, 1]. Companion to `k_d`; same activation guard.
    pub leakance_factor: [f32; 2],
    /// Stage-roughness exponent for `n(d) = n_0·(d/d_ref)^(−gamma)`, when it
    /// is a learned KAN output rather than the global
    /// `params.stage_roughness.gamma`. Upper bound 0.5 because the depth
    /// exponent is `3/(5+3q+3·gamma)` and roughness grows without bound as
    /// depth goes to zero; 0.183 reproduces observed at-a-station hydraulic
    /// geometry when paired with `q ≈ 0.65`.
    pub gamma: [f32; 2],
    /// Dam residence time `T0` in days, the release head's first output
    /// (`params.reservoir_release: learned`). Always denormalised in LOG space.
    /// YAML key `reservoir_T0`. The lower bound must be at least one hour
    /// (`1/24` d): `T >= dt/2` keeps the dam row's `c3 >= 0`.
    pub reservoir_t0: [f32; 2],
    /// Seasonal coefficient `a` of `T(t) = T0·exp(a·sin ω_t + b·cos ω_t)`,
    /// linear space. YAML key `reservoir_a`.
    pub reservoir_a: [f32; 2],
    /// Seasonal coefficient `b`, linear space. YAML key `reservoir_b`.
    pub reservoir_b: [f32; 2],
}

impl Default for ParameterRanges {
    fn default() -> Self {
        Self {
            reservoir_t0: [1.0 / 24.0, 365.0],
            reservoir_a: [-2.0, 2.0],
            reservoir_b: [-2.0, 2.0],
            gamma: [0.0, 0.5],
            n: [0.015, 0.25],
            q_spatial: [0.0, 1.0],
            p_spatial: [1.0, 200.0],
            x_storage: [0.0, 0.5],
            k_d: [1e-8, 1e-6],
            d_gw: [-2.0, 2.0],
            leakance_factor: [0.0, 1.0],
        }
    }
}

/// Selects the backend implementation of the CSR triangular solve in
/// `MuskingumCunge`. `Cuda` opts into the cuSPARSE path when the runtime
/// backend is `burn::backend::Cuda`; on other backends the solver silently
/// falls back to `Cpu` (logged once at WARN).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SparseSolver {
    #[default]
    Cpu,
    Cuda,
}

/// YAML `params.subdivision:` block — static reach subdivision so
/// `Cr = c·Δt/Δx` lands near 1 network-wide.
///
/// Off by default; `enabled: false` reproduces current behaviour exactly.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Subdivision {
    #[serde(default)]
    pub enabled: bool,
    /// Hard cap on pieces per reach. Uncapped subdivision is infeasible:
    /// 13.2x reaches and 9.2x solver critical path, and Sum(m) cannot be
    /// pinned down (2.3M-10.5M across defensible reference-flow choices).
    /// Capping bounds the cost AND makes it estimable (+/-12% at M=8).
    #[serde(default = "default_max_pieces")]
    pub max_pieces: usize,
    /// Manning's n used ONLY to compute the reference celerity that sets m.
    /// Deliberately NOT taken from a checkpoint: the graph must not depend on
    /// training state. 0.05 is the trained CONUS median.
    #[serde(default = "default_reference_n")]
    pub reference_n: f32,
    /// Reference discharge Q_ref = coefficient * uparea_km2^exponent (m3/s).
    #[serde(default = "default_ref_q_coeff")]
    pub reference_discharge_coefficient: f32,
    #[serde(default = "default_ref_q_exp")]
    pub reference_discharge_exponent: f32,
    /// Short reaches get their length clamped UP to
    /// `min_length_fraction * c_ref * dt`, giving `Cr <= 1/min_length_fraction`
    /// at the reference flow. 1.0 targets Cr = 1; 0.5 targets Cr <= 2 (the
    /// non-negativity bound) with half the length distortion; 0.0 disables the
    /// clamp entirely, leaving short reaches over-Courant.
    ///
    /// This is a BUILD-TIME constant, unlike the runtime K floor in
    /// `enforce_positivity`. It therefore has no gradient path and cannot
    /// create the `X ~ Cr ~ 1/n` coupling that drove n to its floor.
    #[serde(default = "default_min_length_fraction")]
    pub min_length_fraction: f32,
    /// Hard bound on how far the short-reach clamp may stretch a reach:
    /// `length <= original_length * max_clamp_factor`.
    ///
    /// Without this the clamp is unbounded, because `reference_celerity` uses a
    /// depth relation `r = Q_ref^0.4` with no slope dependence while `v` scales
    /// as `sqrt(S)`. Steep small catchments therefore get big-river depth AND
    /// steep-slope velocity, reaching ~8.9 m/s at slope 1e-2 — a `dx_target` of
    /// 32 km that would stretch every short steep headwater to 32 km. Measured
    /// unbounded clamp factors ran to p99 = 36x and max = 48,597x.
    ///
    /// Bounding the distortion means the worst reaches stay over-Courant rather
    /// than being silently rewritten into 30 km channels. That residual is a
    /// reported number, not a hidden one.
    #[serde(default = "default_max_clamp_factor")]
    pub max_clamp_factor: f32,
}

fn default_max_pieces() -> usize {
    8
}
fn default_reference_n() -> f32 {
    0.05
}
fn default_ref_q_coeff() -> f32 {
    0.01
}
fn default_ref_q_exp() -> f32 {
    0.9
}
fn default_max_clamp_factor() -> f32 {
    4.0
}

fn default_min_length_fraction() -> f32 {
    1.0
}

impl Default for Subdivision {
    fn default() -> Self {
        Self {
            enabled: false,
            max_pieces: default_max_pieces(),
            reference_n: default_reference_n(),
            reference_discharge_coefficient: default_ref_q_coeff(),
            reference_discharge_exponent: default_ref_q_exp(),
            min_length_fraction: default_min_length_fraction(),
            max_clamp_factor: default_max_clamp_factor(),
        }
    }
}

fn default_theta() -> f32 {
    1.0
}
fn default_theta_control() -> f32 {
    0.5
}
fn default_substeps() -> u32 {
    1
}

/// Which reaches the stage solve covers.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum StageReaches {
    /// Every reach of the network (YAML: the string `all`).
    #[default]
    All,
    /// Only these COMIDs (YAML: a sequence of integers).
    Comids(Vec<i64>),
}

impl<'de> Deserialize<'de> for StageReaches {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Word(String),
            Ids(Vec<i64>),
        }
        match Raw::deserialize(d)? {
            Raw::Word(w) if w == "all" => Ok(StageReaches::All),
            Raw::Word(w) => Err(D::Error::custom(format!(
                "stage_routing.reaches: expected \"all\" or a list of COMIDs, got \"{w}\""
            ))),
            Raw::Ids(v) => Ok(StageReaches::Comids(v)),
        }
    }
}

/// Downstream boundary of the stage solve.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownstreamBoundary {
    #[default]
    NormalDepth,
    /// Needs `data_sources.stage_boundary`.
    PrescribedStage,
}

/// Where the stage solve gets channel geometry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageGeometry {
    /// From the KAN head and attributes, as in the Muskingum-Cunge path.
    #[default]
    Head,
    /// Every stage reach needs a row in `data_sources.channel_geometry`.
    Table,
    /// Table rows where present, head values elsewhere.
    Mixed,
}

/// Tidal filter on the hourly routed discharge at gauges on stage rows. It runs
/// in training and in eval, before the hourly-to-daily pooling. A daily mean of
/// an hourly M2 tide aliases to 14.8 days, the period of the spring-neap cycle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TidalFilter {
    #[default]
    None,
    /// 24, 24 and 25 h running means; needs `enabled: true`.
    Godin,
}

/// YAML `params.stage_routing:` block: implicit stage-based routing solved as a
/// tree. Absent or `enabled: false` leaves routing byte-identical.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StageRouting {
    #[serde(default)]
    pub enabled: bool,
    /// Implicitness of friction edges and the normal-depth outlet, in `[0.5, 1]`.
    #[serde(default = "default_theta")]
    pub theta: f32,
    /// Implicitness of dam edges, in `(0, 1]`.
    #[serde(default = "default_theta_control")]
    pub theta_control: f32,
    #[serde(default = "default_substeps")]
    pub substeps: u32,
    #[serde(default)]
    pub reaches: StageReaches,
    #[serde(default)]
    pub downstream_boundary: DownstreamBoundary,
    /// The stage set's outlet reach. Required with `prescribed_stage`
    /// (`validate_stage_routing`); optional with `normal_depth`, where, when
    /// set, it must be an outlet of the stage set. A COMID missing from a
    /// batch network is a `DataError` at batch time; under `prescribed_stage`
    /// `MeritGagesDataset::open` also checks that every batch holds it
    /// (`experiment.batch_size` at least the gauge count).
    #[serde(default)]
    pub boundary_comid: Option<i64>,
    /// Bed elevation `z_b` (m) at the downstream end of the stage set's outlet
    /// reach; the datum of the `stage_boundary` series. Head beds integrate up
    /// from it. When the outlet has a `channel_geometry` row, that row's
    /// `bed_z_m` replaces it (the two must not disagree), and a differing
    /// value is reported once on stderr.
    #[serde(default)]
    pub anchor_elevation_m: f32,
    #[serde(default)]
    pub geometry: StageGeometry,
    #[serde(default)]
    pub tidal_filter: TidalFilter,
}

impl Default for StageRouting {
    fn default() -> Self {
        Self {
            enabled: false,
            theta: default_theta(),
            theta_control: default_theta_control(),
            substeps: default_substeps(),
            reaches: StageReaches::default(),
            downstream_boundary: DownstreamBoundary::default(),
            boundary_comid: None,
            anchor_elevation_m: 0.0,
            geometry: StageGeometry::default(),
            tidal_filter: TidalFilter::default(),
        }
    }
}

/// Routing parameter configuration.
#[derive(Debug, Clone)]
pub struct Params {
    pub parameter_ranges: ParameterRanges,
    pub log_space_parameters: Vec<String>,
    pub defaults: HashMap<String, f32>,
    pub attribute_minimums: AttributeMinimums,
    pub tau: u32,
    pub sparse_solver: SparseSolver,
    /// SP-10: enable per-timestep CUDA-graph capture/replay on the CUDA
    /// path. No effect on the CPU path. Defaults to `false`; flipped to
    /// `true` in `config/merit_training.yaml` only after V9/V10/V7a pass.
    pub use_cuda_graphs: bool,
    /// Enable the leakance (GW–SW water-loss) term in routing. Off by default;
    /// when on, `K_D`/`d_gw`/`leakance_factor` must be in
    /// `kan_head.learnable_parameters`, and `use_cuda_graphs` must be false.
    pub use_leakance: bool,
    /// Phase C: clamp the leakance head term to `max(0, depth − d_gw)` so
    /// gaining reaches (depth ≤ d_gw) produce zeta ≡ 0. Defaults to `true`
    /// (Phase C on). Set to `false` to recover the prior unclamped behavior
    /// byte-identically (e.g. for the recovery control answer key).
    pub leakance_losing_only: bool,
    /// Streambed thickness `M` (metres) for the leakance DISCONNECTION CAP.
    ///
    /// `Some(M)` caps the driving head at `depth + M`: once the water table
    /// falls more than `M` below the bed, an unsaturated zone opens beneath the
    /// channel, stream and aquifer are no longer hydraulically connected, and
    /// the flux is set by the head across the bed layer alone rather than by
    /// how far down the table sits. This is the MODFLOW river-package `RBOT`
    /// behaviour, and it is what makes a DEEP `d_gw` box meaningful: without
    /// it the linear head `depth - d_gw` grows without bound, so a large head
    /// with a small `K_D` becomes indistinguishable from a small head with a
    /// large one, and widening the box buys degeneracy rather than coverage.
    ///
    /// `None` (the default) leaves the head uncapped, byte-identical to every
    /// run before 2026-09-17 and to the DDR `c2bd0f9` reference pinned by
    /// `tests/leakance_reference_match.rs`.
    ///
    /// Typical alluvial streambeds are 0.1 to 1 m thick.
    pub leakance_bed_thickness: Option<f32>,
    /// Mass bound on leakance: `zeta <- min(zeta, alpha * b_rhs_base)`, with
    /// `alpha` this fraction and `b_rhs_base = c2*i_t + c3*q_t + c4*q'_t` the
    /// locally available water in the Muskingum RHS.
    ///
    /// `leakance_losing_only` constrains the SIGN of the exchange (a gaining
    /// reach contributes zero) but nothing constrains its MAGNITUDE, so a large
    /// enough conductance removes more water than the reach carries. The solve
    /// then returns negative discharge and the S28 `clamp_min(discharge_lb)`
    /// manufactures mass to conceal it.
    ///
    /// Measured 2026-09-17: a `K_D` box whose geometric centre sat 31.6x too
    /// high drove 30.8% of CONUS reaches negative pre-clamp, against a
    /// no-leakance baseline of 0.013-0.114% (six prior CONUS runs), and the gradient through that many saturated
    /// clamps went non-finite on the first optimizer step. The flaw was
    /// unobservable for the whole prior history of the feature because the
    /// `log_space_lower` bug kept `K_D` frozen near 1e-7.
    ///
    /// With every Muskingum coefficient non-negative and inflows non-negative,
    /// `b_rhs_base >= 0`, so `alpha < 1` keeps the bounded RHS strictly
    /// positive and leakance can no longer drive a negative solve on its own.
    /// Must lie in `(0, 1)`; `validate_leakance_mass_bound` rejects otherwise.
    ///
    /// `None` (the default) leaves zeta unbounded, byte-identical to every run
    /// before 2026-09-17 and to the DDR `c2bd0f9` reference.
    pub leakance_max_rhs_fraction: Option<f32>,
    /// Phase C: impervious hard-zero threshold. Reaches with
    /// `corridor_impervious > threshold` get `zeta ≡ 0` and zero gradient to
    /// their leakance params. Only applied when an impervious mask tensor is
    /// supplied at routing setup (the mask is precomputed by the caller).
    /// Default 0.7 (70% impervious surface ≈ concrete-lined channel).
    pub leakance_impervious_threshold: f32,
    /// **DEPRECATED — default `false` since 2026-08-19; the legacy path will
    /// be removed.** DDR ported the corrected physics in
    /// DeepGroundwater/ddr#192 (a clean break, no flag), so `false` — the
    /// corrected physics — is now the behaviour BOTH implementations share
    /// and the DDR sandbox fixture is regenerated from post-#192 DDR.
    ///
    /// When `true`, the routing core reproduces DDR's PRE-#192 formulation
    /// bit-for-bit, including three known defects:
    ///   * celerity `c = v · 5/3` (the wide-rectangular Kleitz-Seddon limit,
    ///     ~22-27% high for the trapezoid this code actually builds),
    ///   * Muskingum `X ≡ 0.3` (constant, NOT Cunge-derived, giving a median
    ///     10-30x excess numerical diffusion), and
    ///   * `outflow_idx` = the gauge's UPSTREAM neighbours rather than the
    ///     gauge's own reach, which drops that reach's local drainage from
    ///     every prediction (`src/data/collate.rs` step 5).
    ///
    /// The only remaining reasons to set `true`: reproducing a pre-#192
    /// result, or `use_cuda_graphs: true` (the captured kernel hardcodes the
    /// legacy `5/3` celerity — see `validate_ddr_match`). Setting it emits a
    /// deprecation WARN. See `.claude/PHYSICS-CORRECTIONS.md`.
    pub ddr_match: bool,
    /// Channel section for Muskingum-Cunge rows: `trapezoid` (default, an
    /// absent key means this) or `power_law`. `power_law` needs
    /// `ddr_match: false` and `use_cuda_graphs: false`, and positive
    /// `attribute_minimums.slope`, `parameter_ranges.p_spatial` lower bound
    /// and `defaults.p_spatial` (`validate_geometry_form`). Leakance and
    /// reservoirs run on it. It does not change stage rows. Learned n and runs
    /// are not comparable across forms.
    pub geometry_form: GeometryForm,
    /// Enforce the Muskingum non-negativity window `2X <= Cr <= 2(1-X)`
    /// (`Cr = dt/K`) on every reach-timestep, so the S27 solve can never
    /// produce a negative discharge for S28's `clamp_min` to rewrite to
    /// `+1e-4` (which silently creates mass).
    ///
    /// Implemented by clamping the *inputs* — `K >= dt(1+d)/2` and
    /// `X <= min(0.5·Cr, 1 - 0.5·Cr)·(1-d)` with `d = 1e-2` — never the
    /// coefficients: `c1+c2+c3 = 1` holds for any `(K, X)`, so clamping inputs
    /// preserves mass exactly while clamping `c3` would not.
    ///
    /// Off by default. Requires `ddr_match: false` — the clamp changes K and X,
    /// which would break `examples/compare_ddr_sandbox`'s ABSOLUTE MATCH
    /// (invariant 1). See `.claude/PHYSICS-CORRECTIONS.md`.
    pub enforce_positivity: bool,
    /// Static reach subdivision (variable Δx). Off by default.
    pub subdivision: Subdivision,
    /// Stage-dependent Manning roughness, `n(d) = n_0·(d/d_ref)^(−gamma)`.
    /// Absent ⇒ `gamma = 0`, byte-identical to the historical solver.
    pub stage_roughness: Option<StageRoughnessSection>,
    /// Temperature-annealed 0/1 gate on the head's `leakance_factor` output.
    /// Absent ⇒ the output is used as-is, byte-identical to the historical
    /// readers. See `LeakanceGate`.
    pub leakance_gate: Option<LeakanceGate>,
    /// Route the dam reaches listed in `data_sources.reservoirs` as linear
    /// reservoirs `S = T·Q` (option C in `.claude/RESERVOIRS.md`, via
    /// `MuskingumCunge::set_reservoir_rows`). Off by default; `false` routes
    /// every reach as before, bit for bit. `validate_reservoirs` lists the
    /// combinations rejected at load.
    pub use_reservoirs: bool,
    /// Where each dam's residence time comes from when `use_reservoirs` is on.
    /// `fixed` (the default) reads it from `data_sources.reservoirs` (option C,
    /// optionally seasonal with `a`/`b` columns); `learned` emits
    /// `(T0, a, b)` per dam from the `release_head:` block, trained jointly
    /// with the routing head. See `.claude/RESERVOIRS.md`.
    pub reservoir_release: ReservoirRelease,
    /// The dam-row form ([`DamRow`]) of a `reservoir_release: fixed` table:
    /// `replace` (absent, the default: every earlier config) or `additive`.
    /// A learned release chooses its row with `release_head.dam_row`
    /// instead; setting this key with `learned`, or without
    /// `use_reservoirs`, is rejected at load (two sources of truth, or a
    /// silent no-op). With `additive`, a fixed table may also carry the
    /// rule-curve columns and route them on the additive row, which is how
    /// an offline fit is replayed in the engine. [`Config::dam_row`] reads it.
    pub reservoir_dam_row: Option<DamRow>,
    /// What the S28 discharge clamp does with the water it creates on a dam
    /// row ([`DamFloor`]) for a `reservoir_release: fixed` table: `forgive`
    /// (absent, the default: every earlier config) or `carry`. Mirrors
    /// `reservoir_dam_row`: a learned release sets it with
    /// `release_head.dam_floor`; this key with `learned`, or without
    /// `use_reservoirs`, is rejected at load. [`Config::dam_floor`] reads it.
    pub reservoir_dam_floor: Option<DamFloor>,
    /// Keep the additive dam row's inflow coefficient `c1 >= 0` for a
    /// `reservoir_release: fixed` table: on the dam rows only, the channel
    /// wedge `K_r·X_r` is capped at `(1 − δ)·dt/2`
    /// (`X_eff = min(X_r, 0.5·(1 − δ)·dt/K_r)`, S19p in `mmc_op`). Absent (the
    /// default) or `false` is bitwise today's routing. Mirrors
    /// `reservoir_dam_floor`: a learned release sets it with
    /// `release_head.dam_row_positivity`; this key with `learned`, or without
    /// `use_reservoirs`, is rejected at load, and so is `true` without
    /// `reservoir_dam_row: additive` (the replace row's `c1 = dt/D > 0`
    /// already) or with `enforce_positivity` (S19' caps every row at the same
    /// bound). [`Config::dam_row_positivity`] reads it.
    pub reservoir_dam_row_positivity: Option<bool>,
    /// Route the per-dam flood pool (law FA, [`FloodPoolMode`]) of a
    /// `reservoir_release: fixed` table: `true` requires the table's `kc`,
    /// `phi`, `z` columns (and `inflow_mean_m3s`) and arms a pool at every
    /// table dam with `z > 0`; absent (the default) or `false` routes no pool,
    /// bitwise today's routing, even when the table carries the columns.
    /// Mirrors `reservoir_dam_row_positivity`: a learned release sets it with
    /// `release_head.flood_pool`; this key with `learned`, or without
    /// `use_reservoirs`, is rejected at load, and so is `true` with
    /// `reservoir_dam_floor: carry`. [`Config::flood_pool_on`] reads it.
    pub reservoir_flood_pool: Option<bool>,
    /// Implicit stage-based routing (tree solve). Absent ⇒ off, routing is
    /// byte-identical. [`Config::stage_routing_on`] reads it;
    /// `validate_stage_routing` guards it.
    pub stage_routing: Option<StageRouting>,
}

/// `release_head.flood_pool`: which dams carry the per-dam flood pool (law FA
/// of `experiments/reservoir/laws_v6`, `crate::routing::mmc::FloodPool`). A
/// pooled dam captures `phi` of its inflow above a release target
/// `Qc = kc·Ibar` into a pool of `Fmax = z·Ibar` (`z` days of mean inflow)
/// and evacuates it at the target afterwards; both fluxes act on the dam
/// row's lateral inflow. `kc`, `phi`, `z` are per-dam free parameters
/// (`crate::nn::dam_params`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FloodPoolMode {
    /// No pool anywhere (the default): bitwise today's routing.
    #[default]
    None,
    /// A pool at every dam whose table row has `purpose_flood` set (the
    /// table's raw 0/1 `purpose_flood` column).
    FloodControl,
    /// A pool at every dam of the table.
    All,
}

impl FloodPoolMode {
    /// The YAML spelling: `none`, `flood_control`, `all`.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::FloodControl => "flood_control",
            Self::All => "all",
        }
    }
}

/// Channel cross-section the Muskingum-Cunge rows use. See
/// [`Params::geometry_form`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeometryForm {
    /// The Leopold-Maddock trapezoid. The default.
    #[default]
    Trapezoid,
    /// One power-law section: `T = p d^q`, `A = p d^(q+1)/(q+1)`, `R = d/(q+1)`.
    PowerLaw,
}

impl GeometryForm {
    /// The YAML spelling of this form.
    pub fn name(self) -> &'static str {
        match self {
            GeometryForm::Trapezoid => "trapezoid",
            GeometryForm::PowerLaw => "power_law",
        }
    }
}

/// `params.reservoir_release`. See [`Params::reservoir_release`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReservoirRelease {
    /// `T` (and optional seasonal `a`, `b`) prescribed by the table.
    #[default]
    Fixed,
    /// `(T0, a, b)` emitted by the release head from dam features.
    Learned,
}

/// `release_head.dam_row`: how a dam row relates to its reach's own channel
/// routing. See `crate::routing::release` for the two rows and their
/// coefficients.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DamRow {
    /// The dam row REPLACES the reach's channel routing: Muskingum `K := T`,
    /// `X := 0` (S19'' / S19''' in `mmc_op`), the linear reservoir `S = T·Q`
    /// alone. `T >= 1 h` keeps `c3 >= 0`. Every config before 2026-09-27
    /// routes this row.
    #[default]
    Replace,
    /// The reservoir's storage is ADDED to the reach's channel storage,
    /// `S = K_r·[X_r·I + (1 − X_r)·Q] + T·Q` with the reach's own Muskingum
    /// `K_r`, `X_r` (S19'''' in `mmc_op`). `T = 0` is the channel row exactly,
    /// so the release head can opt a dam out, and `T` may go down to 0.
    Additive,
}

/// `release_head.dam_floor` / `params.reservoir_dam_floor`: what happens to
/// the water the S28 discharge clamp creates on a dam row, when the dam's law
/// (a rule curve storing more than the dam receives, or the channel's
/// negative `c1` at low flow on the additive row) drives the pre-clamp solve
/// below the floor `lb`. The created volume is `Σ max(lb − x, 0)·dt/c4`
/// (`crate::routing::mmc`'s dam account).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DamFloor {
    /// The clamp forgives the deficit: the created water stays in the river.
    /// Every config before 2026-09-28; bitwise the historical routing.
    #[default]
    Forgive,
    /// Mass-conserving floor: each dam carries an owed volume (m³, >= 0).
    /// After a solve whose dam row clamped, `owed += created`; before every
    /// solve the dam repays `r = min(owed/dt, max(Qin_t − lb, 0))` m³/s out of
    /// its effective lateral inflow (`Qin_t` = routed upstream inflow plus the
    /// reach's own `q'`, before the rule-curve flux) and `owed −= r·dt`. The
    /// owed state is DETACHED (no gradient). It restarts at 0 at every training
    /// window and runs across the test phase's chunks. On the additive row it
    /// pumps debt wherever the channel's `c1 < 0`; pair it with
    /// `dam_row_positivity` there.
    Carry,
}

/// YAML `release_head:` block: the learned dam release head
/// (`params.reservoir_release: learned`). A second `KanHead` instance,
/// `Linear(F, H) -> KanLayer(H, H) x num_hidden_layers -> Linear(H, P) -> Sigmoid`
/// with `P = 3` (`T0`, `a`, `b`), or `P = 1` (`T0`) when `seasonal: false`.
/// Inputs are columns of the dam feature table (`data_sources.reservoirs`).
/// See `src/nn/release_head.rs`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseHeadSection {
    #[serde(default = "default_release_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_release_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_grid")]
    pub grid: usize,
    #[serde(default = "default_k")]
    pub k: usize,
    /// Feature-table columns fed to the head, in this order.
    pub input_var_names: Vec<String>,
    /// `true`: `T(t) = T0·exp(a·sin ω_t + b·cos ω_t)`. `false`: constant `T0`.
    #[serde(default = "default_true")]
    pub seasonal: bool,
    /// `replace` (default) or `additive`; see [`DamRow`]. The test phase
    /// routes the resolved table through the same row. With `additive` the
    /// `reservoir_T0` box may start below one hour (any `lo > 0`).
    #[serde(default)]
    pub dam_row: DamRow,
    /// `forgive` (default) or `carry`; see [`DamFloor`]. The test phase
    /// routes the resolved table with the same floor. `carry`'s owed state
    /// is detached: training sees each repayment as a fixed cut to the dam's
    /// inflow, with no gradient back to the release that caused the debt.
    #[serde(default)]
    pub dam_floor: DamFloor,
    /// Keep the additive dam row's inflow coefficient `c1 >= 0`: on the dam
    /// rows only, `X_eff = min(X_r, 0.5·(1 − δ)·dt/K_r)`, so the channel
    /// wedge `K_r·X_r` never exceeds `(1 − δ)·dt/2` (S19p / B19p in `mmc_op`).
    /// Default false: bitwise today's routing. Requires `dam_row: additive`
    /// and `params.enforce_positivity: false` (checked at load). The test
    /// phase routes the resolved table with the same setting.
    #[serde(default)]
    pub dam_row_positivity: bool,
    /// A checkpoint DIRECTORY (`.../checkpoints/epoch_E_mb_M/`) whose
    /// `head.mpk` initialises the ROUTING head. Only those weights are read:
    /// not its `optim.mpk` (the routing optimizer starts cold), not its
    /// `state.json` (the run starts at epoch 1), not any release head in it.
    /// The architecture in `kan_head:` must match the checkpoint.
    /// `experiment.checkpoint` (a full resume) is applied after it and wins.
    #[serde(default)]
    pub routing_checkpoint: Option<std::path::PathBuf>,
    /// Freeze the routing head at `routing_checkpoint`: its parameters are
    /// detached (`Module::no_grad`), so the backward spends nothing on them
    /// and the routing optimizer never steps; only the release head trains,
    /// with the gradient still flowing through the routing solve into `T`.
    /// The test phase routes with the same frozen weights. Requires
    /// `routing_checkpoint` (checked at load). Default false.
    #[serde(default)]
    pub freeze_routing: bool,
    /// Per-dam harmonic rule curve (`src/routing/release.rs`): the storage
    /// law becomes `S = T·Q + S0_d(t)`, a periodic `S0` whose flux
    /// `r_d(t) = Ibar_d·Σ_{k=1,2}(c_{k,s} sin kω_t + c_{k,c} cos kω_t)` is taken
    /// off the dam row's lateral inflow. The four coefficients are per-dam
    /// FREE parameters (`crate::nn::dam_params`), calibrated through the gauge
    /// loss; `Ibar_d` is the table's `inflow_mean_m3s` column (required,
    /// checked at dataset open). Default false.
    #[serde(default)]
    pub rule_curve: bool,
    /// Bound on each rule-curve coefficient: `c = rule_curve_max·tanh(θ)`.
    /// Default 1.0; must be finite and > 0.
    #[serde(default = "default_rule_curve_max")]
    pub rule_curve_max: f32,
    /// Per-dam free multiplier on the head's `T0`: `T0_d = T0_head,d·exp(δ_d)`.
    /// Default false.
    #[serde(default)]
    pub per_dam_t0: bool,
    /// Constant learning rate of the per-dam parameters' own optimizer (Adam):
    /// a dam's parameters get a gradient only when a gauge below it is in the
    /// batch. Default 0.05; must be finite and > 0.
    #[serde(default = "default_per_dam_lr")]
    pub per_dam_lr: f32,
    /// Weight of the L2 penalty `per_dam_l2·Σ(θ² + δ²)` over the optimizer
    /// step's dams (the union of its micro-batches' active dams, each once),
    /// added ONCE per optimizer step (`crate::training::dam_terms`), so its
    /// strength does not depend on how the batch is split into micro-batches.
    /// Default 0; rejected < 0.
    #[serde(default)]
    pub per_dam_l2: f32,
    /// Weight of the rule curve's feasibility penalty (`rule_curve: true`
    /// only; `crate::training::dam_terms`):
    /// `P = rule_curve_penalty · Σ_{d,t} relu(r_d(t) − α·Qin_d(t))² / Σ_{d,t} Qin_d(t)²`,
    /// with `r_d(t) = (S0_{t+1} − S0_t)/dt` the flux (positive = storing) and
    /// `Qin_d(t)` the dam's inflow at that step from the model's own forward
    /// (routed upstream inflow plus the reach's own `q'`), DETACHED, so `P`
    /// is differentiable in the rule-curve coefficients only. It is the
    /// restoring gradient against storing more than the dam receives, which
    /// the S28 clamp removes. Added once per optimizer step over the step's
    /// (dam, window) pairs. Default 0 (off); must be finite and >= 0; > 0
    /// requires `rule_curve: true`.
    #[serde(default)]
    pub rule_curve_penalty: f32,
    /// The penalty's `α`: the share of the dam's inflow the rule curve may
    /// store at a step before it is penalised. Default 0.9; must be in (0, 1].
    #[serde(default = "default_rule_curve_alpha")]
    pub rule_curve_alpha: f32,
    /// The per-dam flood pool ([`FloodPoolMode`]): `none` (default),
    /// `flood_control` (dams with `purpose_flood` in the table) or `all`.
    /// `kc`, `phi`, `z` are per-dam free parameters trained with the other
    /// per-dam parameters (`per_dam_lr`, `per_dam_l2`); `Ibar` is the table's
    /// `inflow_mean_m3s` (required at dataset open). Rejected with
    /// `dam_floor: carry`.
    #[serde(default)]
    pub flood_pool: FloodPoolMode,
}

impl ReleaseHeadSection {
    /// Whether the run carries per-dam free parameters (`rule_curve`,
    /// `per_dam_t0` or a flood pool), i.e. a
    /// `crate::nn::dam_params::DamParams` module.
    pub fn has_per_dam(&self) -> bool {
        self.rule_curve || self.per_dam_t0 || self.flood_pool != FloodPoolMode::None
    }
}

fn default_rule_curve_max() -> f32 {
    1.0
}
fn default_per_dam_lr() -> f32 {
    0.05
}
fn default_rule_curve_alpha() -> f32 {
    0.9
}

fn default_release_hidden_size() -> usize {
    8
}
fn default_release_num_hidden_layers() -> usize {
    1
}
fn default_true() -> bool {
    true
}

impl Config {
    /// The dam-row form: `release_head.dam_row` for a learned release (and
    /// its resolved test-phase table), `params.reservoir_dam_row` for a
    /// `fixed` table, [`DamRow::Replace`] when neither is set. The two keys
    /// never both apply: the block is rejected with `fixed` and the params key
    /// with `learned` (`validate_reservoirs`).
    pub fn dam_row(&self) -> DamRow {
        match self.release_head.as_ref() {
            Some(r) => r.dam_row,
            None => self.params.reservoir_dam_row.unwrap_or_default(),
        }
    }

    /// The dam floor ([`DamFloor`]): `release_head.dam_floor` for a learned
    /// release (and its resolved test-phase table), `params.reservoir_dam_floor`
    /// for a `fixed` table, [`DamFloor::Forgive`] when neither is set. Like
    /// [`Config::dam_row`], the two keys never both apply
    /// (`validate_reservoirs`).
    pub fn dam_floor(&self) -> DamFloor {
        match self.release_head.as_ref() {
            Some(r) => r.dam_floor,
            None => self.params.reservoir_dam_floor.unwrap_or_default(),
        }
    }

    /// Whether the additive dam rows keep `c1 >= 0` (S19p in `mmc_op`):
    /// `release_head.dam_row_positivity` for a learned release (and its
    /// resolved test-phase table), `params.reservoir_dam_row_positivity` for a
    /// `fixed` table, `false` when neither is set. Like [`Config::dam_floor`],
    /// the two keys never both apply (`validate_reservoirs`).
    pub fn dam_row_positivity(&self) -> bool {
        match self.release_head.as_ref() {
            Some(r) => r.dam_row_positivity,
            None => self.params.reservoir_dam_row_positivity.unwrap_or(false),
        }
    }

    /// Whether dams carry the flood pool: `release_head.flood_pool` is not
    /// `none` for a learned release (and its resolved test-phase table),
    /// `params.reservoir_flood_pool: true` for a `fixed` table. Like
    /// [`Config::dam_floor`], the two keys never both apply
    /// (`validate_reservoirs`). `false` without `use_reservoirs`.
    pub fn flood_pool_on(&self) -> bool {
        if !self.params.use_reservoirs {
            return false;
        }
        match self.release_head.as_ref() {
            Some(r) => r.flood_pool != FloodPoolMode::None,
            None => self.params.reservoir_flood_pool.unwrap_or(false),
        }
    }

    /// True when `params.stage_routing` is present and `enabled`.
    pub fn stage_routing_on(&self) -> bool {
        self.params.stage_routing.as_ref().is_some_and(|s| s.enabled)
    }

    /// True when the stage block is on and `tidal_filter: godin` is set.
    pub fn godin_filter_on(&self) -> bool {
        self.params
            .stage_routing
            .as_ref()
            .is_some_and(|s| s.enabled && s.tidal_filter == TidalFilter::Godin)
    }

    /// True when the routing head is frozen for release-only training
    /// (`release_head.freeze_routing` under `reservoir_release: learned`).
    pub fn routing_frozen(&self) -> bool {
        self.params.use_reservoirs
            && self.params.reservoir_release == ReservoirRelease::Learned
            && self.release_head.as_ref().is_some_and(|r| r.freeze_routing)
    }
}

impl Params {
    /// `(gamma, d_ref)` for the solver. `(0.0, 1.0)` when the block is absent
    /// or `gamma` is zero, which callers use to take the historical code path
    /// verbatim rather than relying on `powf(0.0) == 1.0`.
    pub fn stage_roughness_params(&self) -> (f32, f32) {
        match &self.stage_roughness {
            Some(sr) if sr.gamma != 0.0 => (sr.gamma, sr.d_ref),
            _ => (0.0, 1.0),
        }
    }
}

fn default_ddr_match() -> bool {
    // Corrected physics. Flipped from `true` on 2026-08-19 after
    // DeepGroundwater/ddr#192 removed DDR's legacy path — both
    // implementations now default to the same (corrected) formulation.
    false
}

impl Default for Params {
    fn default() -> Self {
        let mut defaults = HashMap::new();
        defaults.insert("p_spatial".to_string(), 21.0);
        Self {
            parameter_ranges: ParameterRanges::default(),
            log_space_parameters: vec!["p_spatial".to_string()],
            defaults,
            attribute_minimums: AttributeMinimums::default(),
            tau: 9,
            sparse_solver: SparseSolver::default(),
            use_cuda_graphs: false,
            use_leakance: false,
            leakance_losing_only: true,
            leakance_bed_thickness: None,
            leakance_max_rhs_fraction: None,
            leakance_impervious_threshold: 0.7,
            ddr_match: default_ddr_match(),
            geometry_form: GeometryForm::default(),
            enforce_positivity: false,
            subdivision: Subdivision::default(),
            stage_roughness: None,
            leakance_gate: None,
            use_reservoirs: false,
            reservoir_release: ReservoirRelease::Fixed,
            reservoir_dam_row: None,
            reservoir_dam_floor: None,
            reservoir_dam_row_positivity: None,
            reservoir_flood_pool: None,
            stage_routing: None,
        }
    }
}

// ---------------------------------------------------------------------------
// YAML intermediate for Params (dict-shaped in YAML, named fields in Rust)
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
#[serde(deny_unknown_fields)]
struct ParamsRaw {
    parameter_ranges: HashMap<String, [f32; 2]>,
    attribute_minimums: HashMap<String, f32>,
    defaults: HashMap<String, f32>,
    log_space_parameters: Vec<String>,
    tau: Option<u32>,
    sparse_solver: Option<String>,
    use_cuda_graphs: Option<bool>,
    use_leakance: Option<bool>,
    leakance_losing_only: Option<bool>,
    leakance_bed_thickness: Option<f32>,
    leakance_max_rhs_fraction: Option<f32>,
    leakance_impervious_threshold: Option<f32>,
    ddr_match: Option<bool>,
    geometry_form: Option<GeometryForm>,
    enforce_positivity: Option<bool>,
    #[serde(default)]
    subdivision: Subdivision,
    #[serde(default)]
    stage_roughness: Option<StageRoughnessSection>,
    #[serde(default)]
    leakance_gate: Option<LeakanceGate>,
    use_reservoirs: Option<bool>,
    reservoir_release: Option<ReservoirRelease>,
    reservoir_dam_row: Option<DamRow>,
    reservoir_dam_floor: Option<DamFloor>,
    reservoir_dam_row_positivity: Option<bool>,
    reservoir_flood_pool: Option<bool>,
    stage_routing: Option<StageRouting>,
}

impl From<ParamsRaw> for Params {
    fn from(r: ParamsRaw) -> Self {
        let mut p = Params::default();
        // parameter_ranges — named field mapping.
        if let Some(v) = r.parameter_ranges.get("n") {
            p.parameter_ranges.n = *v;
        }
        if let Some(v) = r.parameter_ranges.get("q_spatial") {
            p.parameter_ranges.q_spatial = *v;
        }
        if let Some(v) = r.parameter_ranges.get("p_spatial") {
            p.parameter_ranges.p_spatial = *v;
        }
        if let Some(v) = r.parameter_ranges.get("x_storage") {
            p.parameter_ranges.x_storage = *v;
        }
        if let Some(v) = r.parameter_ranges.get("gamma") {
            p.parameter_ranges.gamma = *v;
        }
        // DDR spells this uppercase (K_D); siblings are lowercase.
        if let Some(v) = r.parameter_ranges.get("K_D") {
            p.parameter_ranges.k_d = *v;
        }
        if let Some(v) = r.parameter_ranges.get("d_gw") {
            p.parameter_ranges.d_gw = *v;
        }
        if let Some(v) = r.parameter_ranges.get("leakance_factor") {
            p.parameter_ranges.leakance_factor = *v;
        }
        // Learned dam release (`reservoir_release: learned`).
        if let Some(v) = r.parameter_ranges.get("reservoir_T0") {
            p.parameter_ranges.reservoir_t0 = *v;
        }
        if let Some(v) = r.parameter_ranges.get("reservoir_a") {
            p.parameter_ranges.reservoir_a = *v;
        }
        if let Some(v) = r.parameter_ranges.get("reservoir_b") {
            p.parameter_ranges.reservoir_b = *v;
        }
        // attribute_minimums — named field mapping.
        if let Some(&v) = r.attribute_minimums.get("discharge") {
            p.attribute_minimums.discharge = v;
        }
        if let Some(&v) = r.attribute_minimums.get("slope") {
            p.attribute_minimums.slope = v;
        }
        if let Some(&v) = r.attribute_minimums.get("velocity") {
            p.attribute_minimums.velocity = v;
        }
        if let Some(&v) = r.attribute_minimums.get("depth") {
            p.attribute_minimums.depth = v;
        }
        if let Some(&v) = r.attribute_minimums.get("bottom_width") {
            p.attribute_minimums.bottom_width = v;
        }
        // defaults and log_space_parameters override if non-empty.
        if !r.defaults.is_empty() {
            p.defaults = r.defaults;
        }
        if !r.log_space_parameters.is_empty() {
            p.log_space_parameters = r.log_space_parameters;
        }
        // 2026-08-08 convention: tau = hours the routed output is advanced
        // before daily scoring (0 = day-aligned; dMC-Juniata sign). Default 9
        // (`Params::default().tau`) = the measured CONUS optimum
        // (old-convention 20; findings §5g). An absent key keeps that default.
        // Pre-2026-08-08 configs' tau values are on the OLD scale (old = new
        // + 11) and must not be reused verbatim.
        if let Some(t) = r.tau {
            p.tau = t;
        }
        assert!(p.tau < 24, "params.tau must be in [0, 24) hours; got {}", p.tau);
        p.sparse_solver = match r.sparse_solver.as_deref() {
            Some("cuda") | Some("CUDA") => SparseSolver::Cuda,
            Some("cpu") | Some("CPU") | None => SparseSolver::Cpu,
            Some(other) => panic!("unknown sparse_solver: {other:?} (expected \"cpu\" or \"cuda\")"),
        };
        if let Some(b) = r.use_cuda_graphs {
            p.use_cuda_graphs = b;
        }
        if let Some(b) = r.use_leakance {
            p.use_leakance = b;
        }
        if let Some(m) = r.leakance_bed_thickness {
            p.leakance_bed_thickness = Some(m);
        }
        if let Some(a) = r.leakance_max_rhs_fraction {
            p.leakance_max_rhs_fraction = Some(a);
        }
        if let Some(b) = r.leakance_losing_only {
            p.leakance_losing_only = b;
        }
        if let Some(v) = r.leakance_impervious_threshold {
            p.leakance_impervious_threshold = v;
        }
        if let Some(b) = r.ddr_match {
            if b {
                eprintln!(
                    "WARN(config): `ddr_match: true` is DEPRECATED (legacy pre-#192 DDR \
                     physics; DDR itself now runs the corrected formulation). It remains \
                     only for reproducing old results and for `use_cuda_graphs: true`, \
                     and will be removed in a future release."
                );
            }
            p.ddr_match = b;
        }
        if let Some(f) = r.geometry_form {
            p.geometry_form = f;
        }
        if p.geometry_form == GeometryForm::PowerLaw {
            eprintln!(
                "INFO(config): params.geometry_form: power_law (one power-law section, \
                 R = d/(q+1); see .claude/PHYSICS-CORRECTIONS.md)"
            );
            if r.stage_routing.as_ref().is_some_and(|s| s.enabled) {
                eprintln!(
                    "WARN(config): params.geometry_form: power_law applies to \
                     Muskingum-Cunge rows only; stage rows keep their own section"
                );
            }
        }
        if let Some(b) = r.enforce_positivity {
            p.enforce_positivity = b;
        }
        // Non-Option: `ParamsRaw`'s struct-level `#[serde(default)]` already
        // yields `Subdivision::default()` when the block is absent, which is
        // exactly what `Params::default()` carries.
        p.subdivision = r.subdivision;
        p.stage_roughness = r.stage_roughness;
        p.leakance_gate = r.leakance_gate;
        if let Some(b) = r.use_reservoirs {
            p.use_reservoirs = b;
        }
        if let Some(m) = r.reservoir_release {
            p.reservoir_release = m;
        }
        p.reservoir_dam_row = r.reservoir_dam_row;
        p.reservoir_dam_floor = r.reservoir_dam_floor;
        p.reservoir_dam_row_positivity = r.reservoir_dam_row_positivity;
        p.reservoir_flood_pool = r.reservoir_flood_pool;
        p.stage_routing = r.stage_routing;
        p
    }
}

// ---------------------------------------------------------------------------
// Root Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct Config {
    pub params: Params,
    pub data_sources: Option<DataSources>,
    pub experiment: Option<Experiment>,
    pub kan_head: Option<KanHeadConfigSection>,
    /// The learned dam release head (`params.reservoir_release: learned`).
    pub release_head: Option<ReleaseHeadSection>,
    pub mode: String,
    pub geodataset: String,
    pub seed: u64,
    pub np_seed: u64,
    pub workflow: Option<Workflow>,
    /// CUDA device ordinal (mirrors DDR's top-level `device:` key,
    /// e.g. `device: 2` → `cuda:2`). Defaults to 0.
    pub device: usize,
}

/// Overlay section from `testing:` in the YAML.
/// Fields are all optional so absent keys inherit from `experiment:`.
#[derive(Debug, Default, Deserialize, Clone)]
#[serde(default)]
#[serde(deny_unknown_fields)]
struct TestingOverridesRaw {
    pub start_time: Option<String>,
    pub end_time: Option<String>,
    pub batch_size: Option<usize>,
    /// Double Option: serde-yaml distinguishes "key absent" (outer None)
    /// from "key present with value null" (Some(None)). The latter
    /// explicitly clears rho even if experiment had it set.
    #[serde(default, deserialize_with = "deserialize_option_option")]
    pub rho: Option<Option<usize>>,
    pub warmup: Option<usize>,
    pub epochs: Option<usize>,
    pub grad_clip_max_norm: Option<f32>,
    pub checkpoint: Option<String>,
}

/// Allows `rho: null` in YAML to be distinct from `rho` being absent.
fn deserialize_option_option<'de, D>(d: D) -> std::result::Result<Option<Option<usize>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Some(Option::<usize>::deserialize(d)?))
}

/// YAML-shaped intermediate; the public `Config` has nicer types.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
#[serde(deny_unknown_fields)]
struct ConfigRaw {
    mode: Option<String>,
    geodataset: Option<String>,
    seed: Option<u64>,
    np_seed: Option<u64>,
    workflow: Option<Workflow>,
    device: Option<usize>,
    params: ParamsRaw,
    data_sources: Option<DataSources>,
    experiment: Option<Experiment>,
    /// `kan_head:` is the v1 YAML key; `mlp:` is accepted as a backward-compat
    /// alias so existing YAML configs still parse during the migration.
    #[serde(alias = "mlp")]
    kan_head: Option<KanHeadConfigSection>,
    release_head: Option<ReleaseHeadSection>,
    testing: TestingOverridesRaw,
}

impl From<ConfigRaw> for Config {
    fn from(r: ConfigRaw) -> Self {
        // Resolved before the struct literal moves `data_sources` out of `r`.
        let geodataset = r.geodataset.clone().unwrap_or_else(|| {
            match r.data_sources.as_ref() {
                Some(ds) if ds.gridded_network.is_some() => "ddm30".to_string(),
                _ => "merit".to_string(),
            }
        });
        Self {
            params: r.params.into(),
            data_sources: r.data_sources,
            experiment: r.experiment,
            kan_head: r.kan_head,
            release_head: r.release_head,
            mode: r.mode.unwrap_or_else(|| "training".to_string()),
            // Absent `geodataset:` is INFERRED from the adjacency source rather
            // than defaulting blindly to "merit", so a gridded config that
            // omits the key is labelled `ddm30` instead of being mislabelled.
            // An explicitly wrong value is then a real disagreement, which
            // `validate_geodataset` rejects.
            geodataset,
            seed: r.seed.unwrap_or(42),
            np_seed: r.np_seed.unwrap_or(42),
            workflow: r.workflow,
            device: r.device.unwrap_or(0),
        }
    }
}

impl Config {
    /// Back-compat: defaults to Training mode (no overlay applied).
    pub fn from_yaml_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_yaml_file_with_mode(path, ConfigMode::Training)
    }

    /// Load the YAML, optionally apply the `testing:` section as an overlay
    /// onto `experiment:`. Testing-mode batch_size has semantic shift:
    /// represents number of DAYS per chunk (not gauges).
    pub fn from_yaml_file_with_mode(
        path: impl AsRef<Path>,
        mode: ConfigMode,
    ) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| DataError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        let raw: ConfigRaw = serde_yaml::from_slice(&bytes).map_err(|e| DataError::Yaml {
            path: path.to_path_buf(),
            source: e,
        })?;
        let testing_raw = raw.testing.clone();
        let mut cfg: Self = raw.into();
        // `kan_head.disaggregation.enabled: false` disables the head by
        // stripping its block before validation — every downstream consumer
        // (dataset precip gating, head construction, the hourly-resolution
        // guard) keys off `disaggregation.is_some()`, so the stripped config
        // behaves exactly like one without the block.
        if let Some(head) = &mut cfg.kan_head {
            if head.disaggregation.as_ref().is_some_and(|d| !d.enabled) {
                head.disaggregation = None;
            }
        }
        validate_mode_workflow(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_data_sources(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_geodataset(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_geometry_form(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_reservoirs(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_stage_routing(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_leakance(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_ddr_match(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_leakance_mass_bound(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_leakance_gate(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_stage_roughness(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_learned_gamma(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_fixed_q_spatial(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_enforce_positivity(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_subdivision(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_disagg_pretrained(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_grad_accum(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        validate_loss(&cfg).map_err(|msg| DataError::Yaml {
            path: path.to_path_buf(),
            source: serde_yaml::Error::custom(msg),
        })?;
        if mode == ConfigMode::Testing {
            apply_testing_overlay(&mut cfg, testing_raw);
        }
        Ok(cfg)
    }
}

/// Validate the adjacency / geospatial-fabric combination in `data_sources`.
///
/// Rules:
/// - Both `conus_adjacency` **and** `gages_adjacency` present → OK (explicit zarr).
/// - Neither adjacency key present, but `geospatial_fabric` present → OK (managed build).
/// - Neither adjacency key and no `geospatial_fabric` → error: name missing keys.
/// - Exactly one adjacency key → error: partial adjacency.
/// - `geospatial_fabric_layer` set while the fabric is not a `.gpkg` → error
///   (the layer concept only exists for GeoPackage).
/// `data_sources.pins` may only name an icechunk-backed source.
///
/// A pin is a snapshot id handed to `VersionInfo::SnapshotId` at open. Only
/// `streamflow` and `observations` go through that path; a pin on `attributes`,
/// an adjacency zarr or the gage CSV would be read by nothing, so it is a
/// load-time error rather than a silently ignored key.
fn validate_pins(ds: &DataSources) -> std::result::Result<(), String> {
    let Some(pins) = ds.pins.as_ref() else { return Ok(()) };
    for name in pins.keys() {
        if !ICECHUNK_PINNABLE.contains(&name.as_str()) {
            return Err(format!(
                "data_sources: `pins` names `{name}`, which is not an icechunk-backed \
                 source; only {} can be pinned to a snapshot id.",
                ICECHUNK_PINNABLE.join(" and ")
            ));
        }
    }
    Ok(())
}

fn validate_data_sources(cfg: &Config) -> std::result::Result<(), String> {
    let ds = match cfg.data_sources.as_ref() {
        None => return Ok(()), // no data_sources section at all — allowed for default/test configs
        Some(ds) => ds,
    };
    validate_pins(ds)?;

    let has_conus = ds.conus_adjacency.is_some();
    let has_gages = ds.gages_adjacency.is_some();
    let has_fabric = ds.geospatial_fabric.is_some();
    let has_gridded = ds.gridded_network.is_some();

    // The gridded network is its own managed-build input; combining it with
    // either other adjacency source would leave one of them silently unused.
    if has_gridded && has_fabric {
        return Err(
            "data_sources: `gridded_network` and `geospatial_fabric` are both set; \
             they are alternative adjacency sources — keep exactly one."
                .to_string(),
        );
    }
    if has_gridded && (has_conus || has_gages) {
        return Err(
            "data_sources: `gridded_network` is set alongside explicit \
             `conus_adjacency`/`gages_adjacency` paths; the gridded store is built \
             into the managed cache by `ddrs plan` — remove the explicit paths \
             (or drop `gridded_network` to use them as-is)."
                .to_string(),
        );
    }

    // Layer selection is a gpkg-only concept; reject it for dBASE fabrics
    // (or with no fabric at all) at load time rather than silently ignoring.
    if ds.geospatial_fabric_layer.is_some() {
        let is_gpkg = ds
            .geospatial_fabric
            .as_ref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gpkg"));
        if !is_gpkg {
            return Err(
                "data_sources: `geospatial_fabric_layer` is set but `geospatial_fabric` \
                 is not a .gpkg file — the layer key only applies to GeoPackage fabrics."
                    .to_string(),
            );
        }
    }

    match (has_conus, has_gages, has_fabric || has_gridded) {
        // Both explicit zarr paths: valid.
        (true, true, _) => Ok(()),
        // Managed build: neither zarr, fabric or gridded network present: valid.
        (false, false, true) => Ok(()),
        // Partial adjacency: exactly one of the two zarr keys provided.
        (true, false, _) => Err(
            "data_sources: `conus_adjacency` is set but `gages_adjacency` is missing; \
             provide both adjacency paths or remove both and set `geospatial_fabric`."
            .to_string(),
        ),
        (false, true, _) => Err(
            "data_sources: `gages_adjacency` is set but `conus_adjacency` is missing; \
             provide both adjacency paths or remove both and set `geospatial_fabric`."
            .to_string(),
        ),
        // Neither zarr and no fabric / gridded network.
        (false, false, false) => Err(
            "data_sources: adjacency sources are missing — either set both \
             `conus_adjacency` and `gages_adjacency`, or set `geospatial_fabric` \
             (MERIT) or `gridded_network` (DDM30) for a managed adjacency build."
            .to_string(),
        ),
    }
}

/// `geodataset:` must agree with the adjacency source it is labelling.
///
/// Nothing in the routing path reads `geodataset` — it is provenance, written
/// into the managed-build zarr attrs and copied into the run's `config.yaml`
/// snapshot. That is exactly why a wrong value is dangerous: the run succeeds
/// and its audit trail names the wrong network. `ddrs sources use` replaces the
/// `data_sources:` block only, so switching MERIT ↔ gridded leaves a stale label
/// behind unless the user remembers to edit it. This turns that silent
/// mislabelling into a load-time error.
///
/// Only the two managed-build sources are decidable. Explicit
/// `conus_adjacency`/`gages_adjacency` paths can point at either kind of
/// pre-built store, so any label is accepted there.
fn validate_geodataset(cfg: &Config) -> std::result::Result<(), String> {
    let Some(ds) = cfg.data_sources.as_ref() else {
        return Ok(());
    };
    let label = cfg.geodataset.trim();
    let expected = if ds.gridded_network.is_some() {
        "ddm30"
    } else if ds.geospatial_fabric.is_some() {
        "merit"
    } else {
        return Ok(()); // explicit adjacency paths: undecidable, allow any label
    };
    if label.eq_ignore_ascii_case(expected) {
        return Ok(());
    }
    let (source_key, other) = if expected == "ddm30" {
        ("gridded_network", "merit")
    } else {
        ("geospatial_fabric", "ddm30")
    };
    Err(format!(
        "geodataset: `{label}` contradicts `data_sources.{source_key}` — that source \
         builds a `{expected}` network. Nothing reads `geodataset` at runtime, so this \
         would not fail the run; it would only mislabel the run's config snapshot and \
         the adjacency store attrs. Fix: set `geodataset: {expected}` (or omit the key \
         and it is inferred). If you meant to route the {other} network, change \
         `data_sources` instead — `ddrs sources use <group>` swaps the block for you."
    ))
}

/// `params.use_reservoirs` (option C in `.claude/RESERVOIRS.md`) is built for
/// one combination: the corrected-physics, non-leakance, uncaptured timestep
/// op on an un-split MERIT network. `route_timestep` panics if reservoir rows
/// reach the leakance or CUDA-graph path, so every other combination is
/// rejected here, before a run starts. A `data_sources.reservoirs` table with
/// the flag off is allowed and ignored.
fn validate_reservoirs(cfg: &Config) -> std::result::Result<(), String> {
    let p = &cfg.params;
    let learned = p.reservoir_release == ReservoirRelease::Learned;
    // The learned release first: both halves of its contract would otherwise
    // be silent no-ops (a `learned` switch with the flag off, or a head block
    // nothing reads).
    if cfg.release_head.is_some() && !learned {
        return Err(
            "`release_head:` is set but `params.reservoir_release` is not `learned`; the \
             block would be ignored. Set `params.reservoir_release: learned` or remove it."
                .to_string(),
        );
    }
    if let Some(row) = p.reservoir_dam_row {
        if learned {
            return Err(format!(
                "params.reservoir_dam_row = {row:?} is for `reservoir_release: fixed` tables; a \
                 learned release sets its row with `release_head.dam_row`"
            ));
        }
        if !p.use_reservoirs {
            return Err(format!(
                "params.reservoir_dam_row = {row:?} is set but `use_reservoirs` is false; no dam \
                 row would be routed"
            ));
        }
    }
    if let Some(floor) = p.reservoir_dam_floor {
        if learned {
            return Err(format!(
                "params.reservoir_dam_floor = {floor:?} is for `reservoir_release: fixed` tables; a \
                 learned release sets its floor with `release_head.dam_floor`"
            ));
        }
        if !p.use_reservoirs {
            return Err(format!(
                "params.reservoir_dam_floor = {floor:?} is set but `use_reservoirs` is false; no dam \
                 row would be routed"
            ));
        }
    }
    if let Some(pos) = p.reservoir_dam_row_positivity {
        if learned {
            return Err(format!(
                "params.reservoir_dam_row_positivity = {pos} is for `reservoir_release: fixed` \
                 tables; a learned release sets it with `release_head.dam_row_positivity`"
            ));
        }
        if !p.use_reservoirs {
            return Err(format!(
                "params.reservoir_dam_row_positivity = {pos} is set but `use_reservoirs` is false; \
                 no dam row would be routed"
            ));
        }
        if pos {
            validate_dam_row_positivity(
                p.reservoir_dam_row.unwrap_or_default(),
                p.enforce_positivity,
                "params.reservoir_dam_row_positivity",
                "params.reservoir_dam_row",
            )?;
        }
    }
    if let Some(pool) = p.reservoir_flood_pool {
        if learned {
            return Err(format!(
                "params.reservoir_flood_pool = {pool} is for `reservoir_release: fixed` tables; a \
                 learned release sets it with `release_head.flood_pool`"
            ));
        }
        if !p.use_reservoirs {
            return Err(format!(
                "params.reservoir_flood_pool = {pool} is set but `use_reservoirs` is false; no dam \
                 row would be routed"
            ));
        }
        if pool && p.reservoir_dam_floor == Some(DamFloor::Carry) {
            return Err(
                "params.reservoir_flood_pool: true does not combine with \
                 `params.reservoir_dam_floor: carry`: the carried floor repays out of the dam's \
                 inflow before the pool captures from the same inflow"
                    .to_string(),
            );
        }
    }
    if learned {
        if !p.use_reservoirs {
            return Err(
                "params: `reservoir_release: learned` requires `use_reservoirs: true`; without \
                 it no dam row is routed and the release head would never train."
                    .to_string(),
            );
        }
        let rh = cfg.release_head.as_ref().ok_or_else(|| {
            "params: `reservoir_release: learned` requires a `release_head:` block (the dam \
             release head: input_var_names, hidden_size, ...)."
                .to_string()
        })?;
        if cfg.kan_head.is_none() {
            return Err(
                "params: `reservoir_release: learned` requires `kan_head`: the release head \
                 trains jointly with the routing head."
                    .to_string(),
            );
        }
        if rh.input_var_names.is_empty() {
            return Err(
                "`release_head.input_var_names` is empty: list the dam feature-table columns \
                 the release head reads."
                    .to_string(),
            );
        }
        if !(rh.rule_curve_max.is_finite() && rh.rule_curve_max > 0.0) {
            return Err(format!(
                "release_head.rule_curve_max = {} must be finite and > 0",
                rh.rule_curve_max
            ));
        }
        if !(rh.per_dam_lr.is_finite() && rh.per_dam_lr > 0.0) {
            return Err(format!(
                "release_head.per_dam_lr = {} must be finite and > 0",
                rh.per_dam_lr
            ));
        }
        if !(rh.per_dam_l2.is_finite() && rh.per_dam_l2 >= 0.0) {
            return Err(format!(
                "release_head.per_dam_l2 = {} must be finite and >= 0",
                rh.per_dam_l2
            ));
        }
        if !(rh.rule_curve_penalty.is_finite() && rh.rule_curve_penalty >= 0.0) {
            return Err(format!(
                "release_head.rule_curve_penalty = {} must be finite and >= 0",
                rh.rule_curve_penalty
            ));
        }
        if rh.rule_curve_penalty > 0.0 && !rh.rule_curve {
            return Err(format!(
                "release_head.rule_curve_penalty = {} needs `rule_curve: true` (it penalises the \
                 rule curve's flux; without one it would silently do nothing)",
                rh.rule_curve_penalty
            ));
        }
        if !(rh.rule_curve_alpha.is_finite() && rh.rule_curve_alpha > 0.0 && rh.rule_curve_alpha <= 1.0) {
            return Err(format!(
                "release_head.rule_curve_alpha = {} must be in (0, 1]",
                rh.rule_curve_alpha
            ));
        }
        if rh.flood_pool != FloodPoolMode::None && rh.dam_floor == DamFloor::Carry {
            return Err(format!(
                "release_head.flood_pool = {} does not combine with `release_head.dam_floor: \
                 carry`: the carried floor repays out of the dam's inflow before the pool \
                 captures from the same inflow",
                rh.flood_pool.name()
            ));
        }
        if rh.dam_row_positivity {
            validate_dam_row_positivity(
                rh.dam_row,
                p.enforce_positivity,
                "release_head.dam_row_positivity",
                "release_head.dam_row",
            )?;
        }
        if rh.freeze_routing && rh.routing_checkpoint.is_none() {
            return Err(
                "release_head: `freeze_routing: true` requires `routing_checkpoint` (a \
                 checkpoint directory holding head.mpk) — freezing a randomly-initialized \
                 routing head would route every reach with untrained parameters."
                    .to_string(),
            );
        }
        let r = &p.parameter_ranges;
        let [t_lo, t_hi] = r.reservoir_t0;
        match rh.dam_row {
            DamRow::Replace => {
                if !(t_lo >= 1.0 / 24.0 && t_lo < t_hi && t_hi.is_finite()) {
                    return Err(format!(
                        "params.parameter_ranges.reservoir_T0 = [{t_lo}, {t_hi}] must satisfy \
                         1/24 <= lo < hi < inf (days; with `release_head.dam_row: replace`, \
                         T >= dt/2 keeps the dam row's c3 >= 0)"
                    ));
                }
            }
            DamRow::Additive => {
                // T0 is denormalised in log space, so lo > 0; the additive
                // row itself is the channel row at T = 0.
                if !(t_lo > 0.0 && t_lo < t_hi && t_hi.is_finite()) {
                    return Err(format!(
                        "params.parameter_ranges.reservoir_T0 = [{t_lo}, {t_hi}] must satisfy \
                         0 < lo < hi < inf (days; T0 is denormalised in log space)"
                    ));
                }
            }
        }
        for (name, [lo, hi]) in [("reservoir_a", r.reservoir_a), ("reservoir_b", r.reservoir_b)] {
            if !(lo < hi && lo.is_finite() && hi.is_finite()) {
                return Err(format!(
                    "params.parameter_ranges.{name} = [{lo}, {hi}] must be finite with lo < hi"
                ));
            }
        }
    }
    if !p.use_reservoirs {
        return Ok(());
    }
    let ds = cfg.data_sources.as_ref();
    if ds.and_then(|d| d.reservoirs.as_ref()).is_none() {
        return Err(
            "params: `use_reservoirs: true` requires `data_sources.reservoirs`, the CSV \
             (header `COMID,T_days`) listing each dam reach and its residence time."
                .to_string(),
        );
    }
    if p.use_leakance {
        return Err(
            "params: `use_reservoirs: true` requires `use_leakance: false`: the leakance \
             timestep op has no linear-reservoir K/X override."
                .to_string(),
        );
    }
    if p.use_cuda_graphs {
        return Err(
            "params: `use_reservoirs: true` requires `use_cuda_graphs: false`: the captured \
             CUDA graph has no linear-reservoir K/X override."
                .to_string(),
        );
    }
    if p.ddr_match {
        return Err(
            "params: `use_reservoirs: true` requires `ddr_match: false`: the override is \
             built and verified on the corrected physics only, and the DEPRECATED legacy \
             path exists to reproduce pre-#192 DDR results, which have no reservoirs."
                .to_string(),
        );
    }
    if p.subdivision.enabled {
        return Err(
            "params: `use_reservoirs: true` does not support `params.subdivision.enabled: \
             true`: a split reach repeats its COMID on every piece, so one dam COMID would \
             mark every piece as a reservoir with the whole reservoir's residence time."
                .to_string(),
        );
    }
    if ds.is_some_and(|d| d.gridded_network.is_some()) {
        return Err(
            "params: `use_reservoirs: true` does not support `data_sources.gridded_network`: \
             the reservoir table is keyed on MERIT COMIDs, and a gridded network's rows are \
             DDM30 cell sub-reaches."
                .to_string(),
        );
    }
    Ok(())
}

/// `dam_row_positivity: true` (either key) acts only on the additive dam row,
/// and only when S19' is not already capping every row: on the replace row
/// `X = 0`, so `c1 = dt/D > 0` already, and `enforce_positivity` caps `X` at
/// the same `0.5·Cr·(1 − δ)` on every row, dam rows included. Either would
/// make the key a silent no-op.
fn validate_dam_row_positivity(
    row: DamRow,
    enforce_positivity: bool,
    key: &str,
    row_key: &str,
) -> std::result::Result<(), String> {
    if row != DamRow::Additive {
        return Err(format!(
            "{key}: true needs `{row_key}: additive`; the replace row's c1 = dt/(2T + dt) is \
             already > 0, so the key would do nothing"
        ));
    }
    if enforce_positivity {
        return Err(format!(
            "{key}: true is redundant with `params.enforce_positivity: true`, which already \
             caps X at 0.5·Cr·(1 − δ) on every row, dam rows included; set one of the two"
        ));
    }
    Ok(())
}

/// Guards for `params.stage_routing`. Value ranges and the `godin` rule apply
/// whenever the block is present; every other rule applies only when it is
/// `enabled`. Every message starts with `params.stage_routing:`.
fn validate_stage_routing(cfg: &Config) -> std::result::Result<(), String> {
    let p = &cfg.params;
    let Some(s) = p.stage_routing.as_ref() else {
        return Ok(());
    };
    if !(s.theta.is_finite() && (0.5..=1.0).contains(&s.theta)) {
        return Err(format!(
            "params.stage_routing: `theta` must be in [0.5, 1], got {}",
            s.theta
        ));
    }
    if !(s.theta_control.is_finite() && s.theta_control > 0.0 && s.theta_control <= 1.0) {
        return Err(format!(
            "params.stage_routing: `theta_control` must be in (0, 1], got {}",
            s.theta_control
        ));
    }
    if s.substeps == 0 {
        return Err("params.stage_routing: `substeps` must be >= 1".to_string());
    }
    if s.tidal_filter == TidalFilter::Godin && !s.enabled {
        return Err("params.stage_routing: `tidal_filter: godin` needs `enabled: true`; the \
                    filter acts on gauges on stage rows"
            .to_string());
    }
    if !s.enabled {
        return Ok(());
    }
    if matches!(&s.reaches, StageReaches::Comids(v) if v.is_empty()) {
        return Err("params.stage_routing: `reaches` is an empty list; use \"all\" or list at \
                    least one COMID"
            .to_string());
    }
    let ds = cfg.data_sources.as_ref();
    let unsupported = |key: &str, why: &str| -> String {
        format!("params.stage_routing: not supported with {key}: {why}")
    };
    if p.use_cuda_graphs {
        return Err(unsupported("`use_cuda_graphs: true`", "the captured graph has no stage solve"));
    }
    if p.use_leakance {
        return Err(unsupported("`use_leakance: true`", "the leakance op has no stage path"));
    }
    if p.ddr_match {
        return Err(unsupported("`ddr_match: true`", "the legacy physics has no stage path"));
    }
    if p.subdivision.enabled {
        return Err(unsupported("`params.subdivision.enabled: true`", "split reaches repeat a COMID"));
    }
    if ds.is_some_and(|d| d.gridded_network.is_some()) {
        return Err(unsupported("`data_sources.gridded_network`", "the stage solve is built on MERIT reaches"));
    }
    if p.reservoir_release == ReservoirRelease::Learned {
        return Err(unsupported("`reservoir_release: learned`", "only fixed dam tables are supported"));
    }
    if p.stage_roughness.is_some() {
        return Err(unsupported("`params.stage_roughness`", "the stage solve has its own roughness"));
    }
    if learns_gamma(cfg) {
        return Err(unsupported("`gamma` in kan_head.learnable_parameters", "no learned-gamma stage path"));
    }
    if p.reservoir_dam_row == Some(DamRow::Additive) {
        return Err(unsupported("`reservoir_dam_row: additive`", "only the replace dam row is supported"));
    }
    if p.reservoir_flood_pool == Some(true) {
        return Err(unsupported("`reservoir_flood_pool: true`", "no flood pool in the stage solve"));
    }
    if p.reservoir_dam_floor == Some(DamFloor::Carry) {
        return Err(unsupported("`reservoir_dam_floor: carry`", "no owed-volume state in the stage solve"));
    }
    if cfg.experiment.as_ref().is_some_and(|e| e.state_cache.is_some()) {
        return Err(unsupported("`experiment.state_cache`", "the stage solve has no cached initial state"));
    }
    let has_boundary = ds.is_some_and(|d| d.stage_boundary.is_some());
    match (s.downstream_boundary, has_boundary) {
        (DownstreamBoundary::PrescribedStage, _) if s.boundary_comid.is_none() => {
            return Err("params.stage_routing: `downstream_boundary: prescribed_stage` requires \
                        `boundary_comid` (the outlet reach the series is applied to)"
                .to_string());
        }
        (DownstreamBoundary::PrescribedStage, false) => {
            return Err("params.stage_routing: `downstream_boundary: prescribed_stage` requires \
                        `data_sources.stage_boundary`"
                .to_string());
        }
        (DownstreamBoundary::NormalDepth, true) => {
            return Err("params.stage_routing: `data_sources.stage_boundary` is set but \
                        `downstream_boundary` is normal_depth; set `prescribed_stage` or drop the path"
                .to_string());
        }
        _ => {}
    }
    let has_geometry = ds.is_some_and(|d| d.channel_geometry.is_some());
    match (s.geometry, has_geometry) {
        (StageGeometry::Table | StageGeometry::Mixed, false) => {
            return Err(format!(
                "params.stage_routing: `geometry: {}` requires `data_sources.channel_geometry`",
                if s.geometry == StageGeometry::Table { "table" } else { "mixed" }
            ));
        }
        (StageGeometry::Head, true) => {
            return Err("params.stage_routing: `data_sources.channel_geometry` is set but \
                        `geometry` is head; set `table` or `mixed`, or drop the path"
                .to_string());
        }
        _ => {}
    }
    Ok(())
}

/// `params.geometry_form: power_law` is a fused-op section. It has no legacy
/// physics and no captured CUDA graph, so each of those is refused at load.
/// Leakance and reservoirs run on it. Its log arguments (slope, p) must be
/// positive.
fn validate_geometry_form(cfg: &Config) -> std::result::Result<(), String> {
    let p = &cfg.params;
    if p.geometry_form != GeometryForm::PowerLaw {
        return Ok(());
    }
    let refuse = |key: &str, why: &str| {
        Err(format!(
            "params.geometry_form: power_law requires `{key}: false`: {why}"
        ))
    };
    if p.ddr_match {
        return refuse("ddr_match", "the legacy physics only exists for the trapezoid.");
    }
    if p.use_cuda_graphs {
        return refuse("use_cuda_graphs", "the captured kernel hardcodes the trapezoid.");
    }
    // The section takes `ln p` and `ln s` with no epsilon guard.
    let positive = |key: &str, what: &str| {
        Err(format!(
            "params.geometry_form: power_law needs `{key}` > 0: {what}"
        ))
    };
    if p.attribute_minimums.slope <= 0.0 {
        return positive("attribute_minimums.slope", "the section takes ln of the slope.");
    }
    if p.parameter_ranges.p_spatial[0] <= 0.0 {
        return positive(
            "parameter_ranges.p_spatial",
            "the lower bound must be positive; the section takes ln of p.",
        );
    }
    if let Some(&v) = p.defaults.get("p_spatial") {
        if v <= 0.0 {
            return positive(
                "defaults.p_spatial",
                "the fixed p is used when p is not learned; the section takes ln of p.",
            );
        }
    }
    Ok(())
}

fn validate_leakance(cfg: &Config) -> std::result::Result<(), String> {
    if cfg.params.use_leakance && cfg.params.use_cuda_graphs {
        return Err(
            "params: `use_leakance: true` requires `use_cuda_graphs: false` — the \
             CUDA-graph capture path bakes the non-leakance b_rhs into the graph."
                .to_string(),
        );
    }
    Ok(())
}

/// `params.leakance_max_rhs_fraction` bounds zeta by the locally available
/// water. It only makes sense on a leakance run, and only in `(0, 1)`: at or
/// above 1 the bounded RHS can reach zero and the guarantee it exists to
/// provide (leakance alone never drives a negative solve) is lost.
fn validate_leakance_mass_bound(cfg: &Config) -> std::result::Result<(), String> {
    let Some(alpha) = cfg.params.leakance_max_rhs_fraction else {
        return Ok(());
    };
    if !cfg.params.use_leakance {
        return Err(
            "params: `leakance_max_rhs_fraction` requires `use_leakance: true` — it bounds \
             the leakance flux, and there is no flux to bound without leakance."
                .to_string(),
        );
    }
    if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        return Err(format!(
            "params.leakance_max_rhs_fraction must lie strictly inside (0, 1), got {alpha}. \
             It is the fraction of the Muskingum RHS that leakance may remove. At 1.0 the \
             bounded RHS can reach exactly zero, so the property this bound exists to \
             guarantee — that leakance alone cannot drive a negative solve — no longer \
             holds. At or below 0 leakance is disabled, which `use_leakance: false` \
             already expresses."
        ));
    }
    Ok(())
}

/// `params.leakance_gate` is only meaningful on a leakance run, and its
/// schedule must hold usable temperatures.
fn validate_leakance_gate(cfg: &Config) -> std::result::Result<(), String> {
    let Some(gate) = cfg.params.leakance_gate.as_ref() else {
        return Ok(());
    };
    if !cfg.params.use_leakance {
        return Err(
            "params: `leakance_gate` requires `use_leakance: true` — the gate transforms \
             the head's `leakance_factor` output, which nothing reads while leakance is \
             off, so the block would be silently inert."
                .to_string(),
        );
    }
    if gate.temperature.is_empty() {
        return Err(
            "params.leakance_gate: `temperature` must map at least one epoch to a \
             temperature (e.g. `{1: 1.0, 10: 0.2}`)."
                .to_string(),
        );
    }
    if let Some((epoch, t)) = gate.temperature.iter().find(|(_, t)| !(t.is_finite() && **t > 0.0)) {
        return Err(format!(
            "params.leakance_gate: temperature at epoch {epoch} is {t}; every temperature \
             must be positive and finite (1.0 is the exact identity, smaller sharpens)."
        ));
    }
    Ok(())
}

/// A head that does not emit `q_spatial` holds it at `params.defaults.q_spatial`
/// (the n_0 + gamma design). The default must exist and sit inside the box,
/// because the readers normalize it into the box and the engine denormalizes
/// it back; a value outside would silently clamp.
fn validate_fixed_q_spatial(cfg: &Config) -> std::result::Result<(), String> {
    let Some(head) = cfg.kan_head.as_ref() else { return Ok(()) };
    if head.learnable_parameters.iter().any(|s| s == "q_spatial") {
        return Ok(());
    }
    let [lo, hi] = cfg.params.parameter_ranges.q_spatial;
    match cfg.params.defaults.get("q_spatial") {
        None => Err("`q_spatial` is not in kan_head.learnable_parameters, so it is FIXED and \
                     params.defaults must carry `q_spatial` (e.g. 0.65, the at-a-station \
                     Leopold & Maddock value b/f)."
            .into()),
        Some(v) if !(lo..=hi).contains(v) => Err(format!(
            "params.defaults.q_spatial = {v} lies outside params.parameter_ranges.q_spatial \
             [{lo}, {hi}]; the fixed value must be inside the box."
        )),
        Some(_) => Ok(()),
    }
}

/// True when `gamma` is a KAN output rather than a global constant.
fn learns_gamma(cfg: &Config) -> bool {
    cfg.kan_head
        .as_ref()
        .map(|k| k.learnable_parameters.iter().any(|s| s == "gamma"))
        .unwrap_or(false)
}

/// Guards for a LEARNED per-reach `gamma`, which routes through the six-parent
/// `TimestepGammaOp`.
fn validate_learned_gamma(cfg: &Config) -> std::result::Result<(), String> {
    if !learns_gamma(cfg) {
        return Ok(());
    }
    let r = cfg.params.parameter_ranges.gamma;
    if !(r[0].is_finite() && r[1].is_finite()) || r[0] < -0.5 || r[1] <= r[0] || r[1] > 1.0 {
        return Err(format!(
            "params.parameter_ranges.gamma must be a valid range inside [-0.5, 1] \
             with lo < hi, got {r:?}. Above 1 the depth exponent 3/(5+3q+3·gamma) \
             collapses while roughness explodes as depth goes to zero. Below \
             -0.5 is refused as a guard, not as physics: the exponent's \
             denominator only degenerates at gamma = -(5+3q)/3 (about -2.3 at \
             q = 0.65), so -0.5 leaves a wide margin.

             Negative gamma IS admitted, and deliberately. The usual argument \
             that channels get smoother as they fill holds for an in-bank \
             section, where the relative roughness of the bed falls as depth \
             grows. It fails once flow reaches a vegetated floodplain or a \
             composite section, where the effective roughness RISES with stage. \
             A box floored at 0 cannot represent those reaches at all, and the \
             2026-09-17 parameter-range audit measured learned gamma sitting \
             hard against that floor on one product. The backward is exercised \
             at negative gamma by `tests/sp8_gradcheck.rs` and, with leakance \
             active, by `tests/leakance_gamma_gradcheck.rs`."
        ));
    }
    if cfg.params.ddr_match {
        return Err(
            "`gamma` in kan_head.learnable_parameters requires `ddr_match: false`. \
             The deprecated ddr_match celerity is the constant 5/3, with no \
             A/(T·d) term for the stage correction to attach to."
                .to_string(),
        );
    }
    if cfg.params.use_cuda_graphs {
        return Err(
            "`gamma` in kan_head.learnable_parameters requires \
             `use_cuda_graphs: false`. The captured graph is ddr_match-only and \
             bakes the constant-5/3 celerity in."
                .to_string(),
        );
    }
    Ok(())
}

fn validate_stage_roughness(cfg: &Config) -> std::result::Result<(), String> {
    let Some(sr) = cfg.params.stage_roughness.as_ref() else {
        return Ok(());
    };
    if !sr.gamma.is_finite() || sr.gamma < 0.0 || sr.gamma > 1.0 {
        return Err(format!(
            "params.stage_roughness: `gamma` must be in [0, 1], got {}. Channels get \
             SMOOTHER as they fill, so gamma is non-negative; above 1 the depth \
             exponent 3/(5+3q+3·gamma) collapses and roughness explodes as depth → 0.",
            sr.gamma
        ));
    }
    if !sr.d_ref.is_finite() || sr.d_ref <= 0.0 {
        return Err(format!(
            "params.stage_roughness: `d_ref` must be > 0 metres, got {}",
            sr.d_ref
        ));
    }
    if sr.gamma == 0.0 {
        return Ok(());
    }
    if learns_gamma(cfg) {
        return Err(
            "params.stage_roughness.gamma is a GLOBAL constant and `gamma` is \
             also in kan_head.learnable_parameters. Pick one: remove the \
             stage_roughness block to learn it per reach, or drop `gamma` from \
             learnable_parameters to hold it fixed. Setting both silently makes \
             the constant dead, because the learned field takes precedence."
                .to_string(),
        );
    }
    if sr.d_ref != 1.0 {
        return Err(format!(
            "params.stage_roughness: `d_ref` must be 1.0 while `gamma` is a single \
             global value, got {}. With gamma global, `d_ref^gamma` is a constant on \
             the Manning numerator and is therefore fully absorbed by the learned `n` \
             field — it would be a second name for the same degree of freedom. The \
             restriction lifts when gamma becomes a per-reach KAN output, where \
             `d_ref^gamma` varies across reaches and stops being absorbable.",
            sr.d_ref
        ));
    }
    if cfg.params.ddr_match {
        return Err(
            "params.stage_roughness: `gamma > 0` requires `ddr_match: false`. The \
             deprecated ddr_match celerity is the constant 5/3, which has no A/(T·d) \
             term for the stage correction to attach to."
                .to_string(),
        );
    }
    if cfg.params.use_cuda_graphs {
        return Err(
            "params.stage_roughness: `gamma > 0` requires `use_cuda_graphs: false`. \
             The CUDA-graph capture path is ddr_match-only by construction and bakes \
             the constant-5/3 celerity into the captured graph."
                .to_string(),
        );
    }
    Ok(())
}

fn validate_ddr_match(cfg: &Config) -> std::result::Result<(), String> {
    if !cfg.params.ddr_match && cfg.params.use_cuda_graphs {
        return Err(
            "params: `use_cuda_graphs: true` requires the DEPRECATED `ddr_match: true` \
             (legacy physics) — the CUDA-graph kernel hardcodes DDR's `5/3` celerity, so \
             the corrected forward would not be captured while the backward would use the \
             corrected chain rule, producing a silent forward/backward mismatch. \
             `ddr_match` now defaults to false (corrected physics). Set \
             `use_cuda_graphs: false` (recommended), or explicitly set the deprecated \
             `ddr_match: true`."
                .to_string(),
        );
    }
    Ok(())
}

/// The positivity clamp raises K and lowers X, so it CHANGES FORWARD OUTPUT.
/// Under `ddr_match: true` that would break `examples/compare_ddr_sandbox`'s
/// ABSOLUTE MATCH (invariant 1), so the combination is rejected at load rather
/// than silently producing a non-DDR forward on the DDR-faithful path.
fn validate_enforce_positivity(cfg: &Config) -> std::result::Result<(), String> {
    if cfg.params.enforce_positivity && cfg.params.ddr_match {
        return Err(
            "params: `enforce_positivity: true` requires `ddr_match: false` — the \
             positivity clamp floors K at dt(1+d)/2 and caps X at the stability \
             window, changing forward output and breaking the DDR sandbox \
             ABSOLUTE MATCH. Set `ddr_match: false` to use `enforce_positivity`."
                .to_string(),
        );
    }
    Ok(())
}

/// Subdivision expands the reach count, so a CUDA graph captured for the
/// un-split network is the wrong size; and `max_pieces: 0` would ask for a
/// network with zero rows. Both are rejected at load.
fn validate_subdivision(cfg: &Config) -> std::result::Result<(), String> {
    let s = &cfg.params.subdivision;
    if s.enabled && s.max_pieces < 1 {
        return Err("params.subdivision: `max_pieces` must be >= 1".to_string());
    }
    if s.enabled && cfg.params.use_cuda_graphs {
        return Err(
            "params.subdivision: `enabled: true` requires `use_cuda_graphs: false` \
             — the captured graph is sized to a fixed reach count."
                .to_string(),
        );
    }
    if s.enabled {
        if cfg
            .data_sources
            .as_ref()
            .is_some_and(|ds| ds.gridded_network.is_some())
        {
            // The DDM30 sub-reach store arrives already split (DDR sizes its
            // pieces from celerity at mean flow); ddrs's MERIT reach plan has
            // no `catchsize`/fabric to work from and would be silently inert.
            return Err(
                "params.subdivision: `enabled: true` does not apply to \
                 `data_sources.gridded_network` — the DDM30 sub-reach store is \
                 already subdivided by DDR's build_subdivided_adjacency.py. \
                 Set `enabled: false` (or resize the sub-reaches in DDR)."
                    .to_string(),
            );
        }
        validate_subdivision_reaches_the_builder(cfg)?;
    }
    Ok(())
}

/// Subdivision runs *inside* the managed adjacency builder
/// (`adjacency::cache::resolve_or_build`), and `cli::plan::resolve_adjacency`
/// only reaches that builder when `data_sources` supplies **no** explicit
/// adjacency paths. With `conus_adjacency`/`gages_adjacency` set, the flag would
/// be **silently inert**: no subdivision, no warning, and a run whose manifest
/// says `subdivision.enabled: true` while the routed network is the un-split
/// one. This repo has been bitten by that class of silent no-op before (the
/// 2026-07-01 stale-binary disaggregation 2×2), so it is rejected at load.
///
/// The one legitimate combination is an explicit path to a store that was
/// *already* built with subdivision — that graph really is split, and rebuilding
/// it would be wasted work. `adjacency::validate::store_is_subdivided`
/// distinguishes the two from the store's zarr metadata (`n_parent < n`) without
/// reading any array data.
fn validate_subdivision_reaches_the_builder(cfg: &Config) -> std::result::Result<(), String> {
    let Some(ds) = cfg.data_sources.as_ref() else {
        return Ok(()); // no data_sources at all — unit-test / default configs
    };
    let (Some(conus), Some(_gages)) = (&ds.conus_adjacency, &ds.gages_adjacency) else {
        return Ok(()); // managed build: the builder is reached, subdivision runs
    };
    match crate::adjacency::validate::store_is_subdivided(conus) {
        Some(true) => Ok(()),
        Some(false) => Err(format!(
            "params.subdivision: `enabled: true` conflicts with the explicit \
             adjacency paths in `data_sources`. Subdivision only runs inside the \
             managed adjacency builder, which is bypassed when `conus_adjacency` \
             and `gages_adjacency` are set — so the flag would be SILENTLY INERT \
             and the run would route the un-split network. The store at {} \
             carries no subdivision map (n_parent == n). Fix: remove \
             `conus_adjacency` and `gages_adjacency` and set `geospatial_fabric` \
             instead, so ddrs builds (and caches) the subdivided graph.",
            conus.display()
        )),
        None => Err(format!(
            "params.subdivision: `enabled: true` with explicit adjacency paths, \
             and the store at {} could not be inspected (missing or unreadable \
             `order`/`parent_order` metadata) — so ddrs cannot confirm it is a \
             subdivided graph. Subdivision only runs inside the managed adjacency \
             builder, which these keys bypass. Fix: remove `conus_adjacency` and \
             `gages_adjacency` and set `geospatial_fabric` instead.",
            conus.display()
        )),
    }
}

/// `freeze: true` without a `pretrained_checkpoint` would permanently pin the
/// disaggregation head at its random init — reject at load time.
fn validate_disagg_pretrained(cfg: &Config) -> std::result::Result<(), String> {
    if let Some(d) = cfg.kan_head.as_ref().and_then(|k| k.disaggregation.as_ref()) {
        if d.freeze && d.pretrained_checkpoint.is_none() {
            return Err(
                "kan_head.disaggregation: `freeze: true` requires `pretrained_checkpoint` \
                 — freezing a randomly-initialized disaggregation head would train nothing."
                    .to_string(),
            );
        }
    }
    Ok(())
}

/// `use_grad_accum: true` without a meaningful group size would silently run
/// single-batch training — reject at load time (mirrors the disaggregation
/// freeze/pretrained contradiction check). `grad_accum_steps: 0` is likewise
/// meaningless in any combination.
fn validate_grad_accum(cfg: &Config) -> std::result::Result<(), String> {
    if let Some(exp) = cfg.experiment.as_ref() {
        if exp.grad_accum_steps == Some(0) {
            return Err(
                "experiment: `grad_accum_steps: 0` is invalid — set 2 or more \
                 micro-batches per optimizer step (with `use_grad_accum: true`), \
                 or omit the key for single-batch training."
                    .to_string(),
            );
        }
        if exp.use_grad_accum && exp.grad_accum_steps.unwrap_or(1) < 2 {
            return Err(
                "experiment: `use_grad_accum: true` requires `grad_accum_steps: N` \
                 with N >= 2 — accumulating a single micro-batch is identical to \
                 single-batch training and would be a silent no-op."
                    .to_string(),
            );
        }
    }
    Ok(())
}

/// Validate `experiment.loss`.
///
/// `deriv_weight` multiplies a squared-error term, so a negative value would
/// turn the objective into a maximization of hydrograph roughness and a
/// non-finite one would poison every gradient — both silently, since the
/// term only shows up as a scalar addend. Reject them at load time.
fn validate_loss(cfg: &Config) -> std::result::Result<(), String> {
    let Some(exp) = cfg.experiment.as_ref() else { return Ok(()); };
    let w = exp.loss.deriv_weight;
    if !w.is_finite() || w < 0.0 {
        return Err(format!(
            "experiment.loss: `deriv-weight: {w}` is invalid — it must be a finite,              non-negative lambda on the time-derivative term of              `kind: nse-batch-deriv` (0.0 reduces that objective to `nse-batch`)."
        ));
    }
    Ok(())
}

fn validate_mode_workflow(cfg: &Config) -> std::result::Result<(), String> {
    use Workflow::*;
    let Some(wf) = cfg.workflow else { return Ok(()); };
    let ok = match (cfg.mode.as_str(), wf) {
        ("training", Train | TrainAndTest) => true,
        ("testing", Eval) => true,
        _ => false,
    };
    if !ok {
        return Err(format!(
            "conflicting top-level keys — mode: {} but workflow: {} \
             (mode=training implies workflow ∈ {{train, train-and-test}}; \
              mode=testing implies workflow=eval)",
            cfg.mode,
            match wf { Train => "train", Eval => "eval", TrainAndTest => "train-and-test" },
        ));
    }
    Ok(())
}

fn apply_testing_overlay(cfg: &mut Config, overrides: TestingOverridesRaw) {
    let Some(exp) = cfg.experiment.as_mut() else { return; };
    if let Some(v) = overrides.start_time { exp.start_time = v; }
    if let Some(v) = overrides.end_time { exp.end_time = v; }
    if let Some(v) = overrides.batch_size { exp.batch_size = v; }
    if let Some(v) = overrides.rho { exp.rho = v; }
    if let Some(v) = overrides.warmup { exp.warmup = v; }
    if let Some(v) = overrides.epochs { exp.epochs = v; }
    if let Some(v) = overrides.grad_clip_max_norm { exp.grad_clip_max_norm = Some(v); }
    if let Some(v) = overrides.checkpoint {
        exp.checkpoint = Some(std::path::PathBuf::from(v));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_merit_training_yaml() {
        let path = "config/merit_training.yaml";
        let cfg = Config::from_yaml_file(path).expect("load yaml");
        assert_eq!(cfg.experiment.as_ref().unwrap().batch_size, 64);
        assert_eq!(cfg.experiment.as_ref().unwrap().rho, Some(90));
        assert_eq!(cfg.experiment.as_ref().unwrap().warmup, 5);
        let ds = cfg.data_sources.as_ref().unwrap();
        // After the managed-adjacency change, merit_training.yaml uses
        // geospatial_fabric instead of the two explicit zarr paths.
        assert!(ds.conus_adjacency.is_none(), "conus_adjacency should be absent after Task 1");
        assert!(ds.gages_adjacency.is_none(), "gages_adjacency should be absent after Task 1");
        assert!(ds.geospatial_fabric.is_some(), "geospatial_fabric must be set");
        assert!(ds.streamflow.extension().map(|e| e == "ic").unwrap_or(false));
        // params still readable.
        let pr = &cfg.params.parameter_ranges;
        assert!((pr.n[0] - 0.015).abs() < 1e-9);
        assert!((pr.p_spatial[1] - 200.0).abs() < 1e-9);
        // log_space_parameters from YAML overrides default.
        assert_eq!(cfg.params.log_space_parameters, vec!["p_spatial".to_string()]);
        // kan_head section.
        let kan_head = cfg.kan_head.as_ref().unwrap();
        assert_eq!(kan_head.hidden_size, 21);
        assert_eq!(kan_head.input_var_names.len(), 10);
        // tau defaults to 9 when not set in YAML (2026-08-08 convention:
        // hours of advance; ≡ old-convention 20).
        assert_eq!(cfg.params.tau, 9);
        // sparse_solver is set to Cuda by merit_training.yaml (since SP-9).
        assert_eq!(cfg.params.sparse_solver, SparseSolver::Cuda);
        // 2026-08-19: back to use_cuda_graphs: false — the captured kernel
        // hardcodes the legacy (deprecated ddr_match: true) celerity, and the
        // template runs the corrected-physics default. (SP-10 had flipped it
        // true in e35af29 when legacy physics was the default.)
        assert!(!cfg.params.use_cuda_graphs);
        // ddr_match deprecated 2026-08-19: absent key ⇒ corrected physics.
        assert!(!cfg.params.ddr_match);
        // top-level scalars.
        assert_eq!(cfg.seed, 42);
        assert_eq!(cfg.mode, "training");
        assert_eq!(cfg.workflow, Some(Workflow::TrainAndTest));
        assert_eq!(cfg.device, 0);
    }

    #[test]
    fn tau_default_is_nine() {
        assert_eq!(Params::default().tau, 9);
        assert_eq!(Config::default().params.tau, 9);
    }

    #[test]
    fn device_parses_and_defaults_to_zero() {
        // Explicit `device:` key parses (mirrors DDR's top-level `device: 2`).
        let yaml = "mode: training\ngeodataset: merit\nseed: 1\nnp_seed: 1\ndevice: 3\n";
        let path = std::env::temp_dir().join("ddrs_config_device_test.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("load yaml");
        assert_eq!(cfg.device, 3);

        // Absent key defaults to device 0.
        let yaml = "mode: training\ngeodataset: merit\nseed: 1\nnp_seed: 1\n";
        let path = std::env::temp_dir().join("ddrs_config_no_device_test.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("load yaml");
        assert_eq!(cfg.device, 0);
        assert_eq!(Config::default().device, 0);
    }

    #[test]
    fn default_config_still_constructs() {
        // Sanity: existing call sites that use Config::default() still work.
        let cfg = Config::default();
        assert!(cfg.params.parameter_ranges.n[0] > 0.0);
        assert!(cfg.data_sources.is_none());
        assert!(cfg.experiment.is_none());
    }

    #[test]
    fn testing_mode_overlays_apply_to_experiment() {
        let cfg = Config::from_yaml_file_with_mode(
            "config/merit_training.yaml",
            ConfigMode::Testing,
        ).expect("yaml");
        let exp = cfg.experiment.as_ref().unwrap();
        assert_eq!(exp.batch_size, 15);
        assert_eq!(exp.start_time, "1995/10/01");
        assert_eq!(exp.end_time, "2010/09/30");
        assert!(exp.rho.is_none(), "rho should be cleared by testing overlay");
    }

    #[test]
    fn optimizer_defaults_to_adam_and_parses_adadelta() {
        // Absent key ⇒ Adam ⇒ every historical run unchanged.
        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\n",
        )
        .expect("parse experiment");
        assert_eq!(exp.optimizer, OptimizerKind::Adam);

        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\noptimizer: adadelta\n",
        )
        .expect("parse experiment");
        assert_eq!(exp.optimizer, OptimizerKind::Adadelta);

        // A typo must fail loudly, not silently fall back to Adam.
        assert!(serde_yaml::from_str::<Experiment>(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\noptimizer: adadelta_typo\n",
        )
        .is_err());
    }

    #[test]
    fn nse_batch_loss_kind_parses() {
        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\nloss:\n  kind: nse-batch\n",
        )
        .expect("parse experiment");
        assert_eq!(exp.loss.kind, LossKind::NseBatch);
    }

    #[test]
    fn nse_batch_deriv_loss_kind_parses_with_default_weight() {
        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\nloss:\n  kind: nse-batch-deriv\n",
        )
        .expect("parse experiment");
        assert_eq!(exp.loss.kind, LossKind::NseBatchDeriv);
        // §26's predicted ~3.7x valley deepening is at lambda 0.5.
        assert!((exp.loss.deriv_weight - 0.5).abs() < 1e-9);
        // An omitted `loss:` block keeps L1 with the same default lambda,
        // which that objective never reads.
        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\n",
        )
        .expect("parse experiment");
        assert_eq!(exp.loss.kind, LossKind::L1);
        assert!((exp.loss.deriv_weight - 0.5).abs() < 1e-9);
    }

    #[test]
    fn nse_batch_deriv_weight_parses_kebab_case() {
        let lc: LossConfig =
            serde_yaml::from_str("kind: nse-batch-deriv\nderiv-weight: 1.25\n").expect("parse loss");
        assert_eq!(lc.kind, LossKind::NseBatchDeriv);
        assert!((lc.deriv_weight - 1.25).abs() < 1e-9);
    }

    #[test]
    fn negative_deriv_weight_rejected() {
        let yaml = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
experiment:
  batch_size: 4
  start_time: 2000/01/01
  end_time: 2000/01/02
  epochs: 1
  rho: 10
  warmup: 1
  loss:
    kind: nse-batch-deriv
    deriv-weight: -0.5
"#;
        let path = std::env::temp_dir().join("ddrs_config_deriv_weight_test.yaml");
        std::fs::write(&path, yaml).unwrap();
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("deriv-weight") && msg.contains("non-negative"),
            "expected a deriv-weight rejection, got: {msg}"
        );
    }

    #[test]
    fn grad_accum_defaults_off_and_parses() {
        // Absent keys ⇒ toggle off ⇒ byte-identical single-batch training.
        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\n",
        )
        .expect("parse experiment");
        assert!(!exp.use_grad_accum);
        assert_eq!(exp.grad_accum_steps, None);
        assert_eq!(exp.effective_grad_accum_steps(), 1);

        // Toggle on with a step count.
        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\nuse_grad_accum: true\ngrad_accum_steps: 4\n",
        )
        .expect("parse experiment");
        assert!(exp.use_grad_accum);
        assert_eq!(exp.effective_grad_accum_steps(), 4);
    }

    #[test]
    fn grad_accum_steps_inert_when_toggle_off() {
        // Keeping the tuning in the file with the switch off must fall back
        // to single-batch training — the off switch, not an error.
        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\nuse_grad_accum: false\ngrad_accum_steps: 4\n",
        )
        .expect("parse experiment");
        assert!(!exp.use_grad_accum);
        assert_eq!(exp.effective_grad_accum_steps(), 1);
    }

    #[test]
    fn grad_accum_enabled_without_steps_rejected_at_load() {
        // `use_grad_accum: true` with no (or degenerate) step count would be
        // a silent no-op — reject at load, mirroring the freeze/pretrained
        // contradiction check.
        for steps_line in ["", "  grad_accum_steps: 1\n", "  grad_accum_steps: 0\n"] {
            let yaml = format!(
                "mode: training\ngeodataset: merit\nseed: 1\nnp_seed: 1\n\
                 experiment:\n  batch_size: 4\n  start_time: 2000/01/01\n\
                 \x20 end_time: 2000/01/02\n  epochs: 1\n  rho: 10\n  warmup: 1\n\
                 \x20 use_grad_accum: true\n{steps_line}"
            );
            let path = std::env::temp_dir().join("ddrs_config_grad_accum_bad.yaml");
            std::fs::write(&path, yaml).unwrap();
            let err = Config::from_yaml_file(&path).unwrap_err();
            assert!(
                err.to_string().contains("grad_accum"),
                "steps_line={steps_line:?}: expected grad_accum load error, got: {err}"
            );
        }
    }

    #[test]
    fn loss_config_defaults_to_l1() {
        // An experiment block without `loss:` must default to L1 so existing
        // configs train identically.
        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\n",
        )
        .expect("parse experiment");
        assert_eq!(exp.loss.kind, LossKind::L1);
        assert!((exp.loss.eps - 0.1).abs() < 1e-9);
    }

    #[test]
    fn loss_config_parses_nnse_kge_kebab_case() {
        let lc: LossConfig = serde_yaml::from_str(
            "kind: nnse-kge\nnnse-weight: 0.5\nkge-weight: 2.0\neps: 0.05\n",
        )
        .expect("parse loss");
        assert_eq!(lc.kind, LossKind::NnseKge);
        assert!((lc.nnse_weight - 0.5).abs() < 1e-9);
        assert!((lc.kge_weight - 2.0).abs() < 1e-9);
        assert!((lc.eps - 0.05).abs() < 1e-9);
    }

    #[test]
    fn loads_workflow_from_yaml() {
        let yaml = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
workflow: train-and-test
"#;
        let path = std::env::temp_dir().join("ddrs_config_workflow_test.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("load yaml");
        assert_eq!(cfg.workflow, Some(Workflow::TrainAndTest));
    }

    #[test]
    fn disagg_freeze_without_pretrained_checkpoint_fails_to_load() {
        let yaml = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
kan_head:
  hidden_size: 8
  num_hidden_layers: 1
  input_var_names: [a, b]
  learnable_parameters: [n, q_spatial]
  disaggregation:
    freeze: true
"#;
        let path = std::env::temp_dir().join("ddrs_config_disagg_freeze_test.yaml");
        std::fs::write(&path, yaml).unwrap();
        let err = Config::from_yaml_file(&path).expect_err("freeze without checkpoint must fail");
        let msg = format!("{err}");
        assert!(
            msg.contains("pretrained_checkpoint"),
            "error should name the missing key, got: {msg}"
        );
    }

    #[test]
    fn disagg_pretrained_fields_default_to_none_and_false() {
        // An existing tracked disagg config (predates the two fields) must
        // parse to (pretrained_checkpoint: None, freeze: false).
        let cfg = Config::from_yaml_file("config/experiments/kan_disagg_conus_no_leakance.yaml")
            .expect("load tracked disagg config");
        let d = cfg
            .kan_head
            .as_ref()
            .unwrap()
            .disaggregation
            .as_ref()
            .expect("disaggregation block present");
        assert!(d.pretrained_checkpoint.is_none());
        assert!(!d.freeze);

        // And the new frozen-arm config round-trips both fields.
        let cfg = Config::from_yaml_file("config/experiments/kan_disagg_conus_frozen_chunk1.yaml")
            .expect("load frozen-arm config");
        let d = cfg.kan_head.as_ref().unwrap().disaggregation.as_ref().unwrap();
        assert!(d.freeze);
        assert_eq!(
            d.pretrained_checkpoint.as_deref(),
            Some(std::path::Path::new(
                "/home/tbindas/projects/ddrs/output/disagg_pretrain/capacity_chunk1.mpk"
            ))
        );
        assert_eq!((d.hidden_size, d.num_hidden_layers, d.grid, d.k), (16, 2, 20, 3));

        // Fine-tune arm: same checkpoint, freeze: false.
        let cfg =
            Config::from_yaml_file("config/experiments/kan_disagg_conus_finetune_chunk1.yaml")
                .expect("load finetune-arm config");
        let d = cfg.kan_head.as_ref().unwrap().disaggregation.as_ref().unwrap();
        assert!(!d.freeze);
        assert!(d.pretrained_checkpoint.is_some());
    }

    #[test]
    fn workflow_absent_is_none() {
        let yaml = "mode: training\ngeodataset: merit\nseed: 1\nnp_seed: 1\n";
        let path = std::env::temp_dir().join("ddrs_config_no_workflow_test.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("load yaml");
        assert_eq!(cfg.workflow, None);
    }

    #[test]
    fn mode_workflow_conflict_rejected() {
        let yaml = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
workflow: eval
"#;
        let path = std::env::temp_dir().join("ddrs_config_conflict_test.yaml");
        std::fs::write(&path, yaml).unwrap();
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = format!("{}", err);
        assert!(
            msg.contains("conflicting") && msg.contains("mode: training") && msg.contains("workflow: eval"),
            "expected conflict message, got: {msg}"
        );
    }

    #[test]
    fn mode_testing_with_train_workflow_rejected() {
        let yaml = r#"
mode: testing
geodataset: merit
seed: 1
np_seed: 1
workflow: train
"#;
        let path = std::env::temp_dir().join("ddrs_config_conflict2_test.yaml");
        std::fs::write(&path, yaml).unwrap();
        let err = Config::from_yaml_file(&path).unwrap_err();
        assert!(format!("{}", err).contains("conflicting"));
    }

    // ── data_sources validation matrix ──────────────────────────────────────

    /// `geodataset:` is deliberately omitted so it is inferred from the block
    /// under test: stamping `merit` here would contradict any gridded
    /// `data_sources` and trip `validate_geodataset`.
    fn write_yaml_with_data_sources(name: &str, ds_block: &str) -> std::path::PathBuf {
        let yaml = format!(
            "mode: training\nseed: 1\nnp_seed: 1\n{ds_block}"
        );
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, yaml).unwrap();
        path
    }

    #[test]
    fn both_adjacency_paths_valid() {
        // Both conus_adjacency + gages_adjacency present → valid regardless of fabric.
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  conus_adjacency: /dev/null/conus.zarr
  gages_adjacency: /dev/null/gages.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_both_adj.yaml", ds_block);
        let cfg = Config::from_yaml_file(&path).expect("both adjacency paths should be valid");
        let ds = cfg.data_sources.as_ref().unwrap();
        assert!(ds.conus_adjacency.is_some());
        assert!(ds.gages_adjacency.is_some());
        assert!(ds.geospatial_fabric.is_none());
    }

    #[test]
    fn fabric_only_valid() {
        // Neither adjacency path, geospatial_fabric set → valid (managed build).
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  geospatial_fabric: /dev/null/rivers.shp
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_fabric_only.yaml", ds_block);
        let cfg = Config::from_yaml_file(&path).expect("fabric-only should be valid");
        let ds = cfg.data_sources.as_ref().unwrap();
        assert!(ds.conus_adjacency.is_none());
        assert!(ds.gages_adjacency.is_none());
        assert!(ds.geospatial_fabric.is_some());
    }

    #[test]
    fn neither_adjacency_nor_fabric_rejected() {
        // Neither adjacency keys nor geospatial_fabric → config error.
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_none_adj.yaml", ds_block);
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = format!("{}", err);
        assert!(
            msg.contains("adjacency sources are missing"),
            "expected missing-adjacency error, got: {msg}"
        );
    }

    #[test]
    fn pins_on_a_non_icechunk_source_are_rejected_by_name() {
        // `attributes` is a NetCDF file, not an icechunk repo — a pin there
        // would be silently ignored, so it is a load-time error.
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  conus_adjacency: /dev/null/conus.zarr
  gages_adjacency: /dev/null/gages.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
  pins:
    attributes: abc
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_pin_bad_source.yaml", ds_block);
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = format!("{}", err);
        assert!(msg.contains("pins"), "expected a pins error, got: {msg}");
        assert!(msg.contains("attributes"), "error must name the source, got: {msg}");
    }

    #[test]
    fn pins_on_the_icechunk_sources_parse() {
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  conus_adjacency: /dev/null/conus.zarr
  gages_adjacency: /dev/null/gages.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
  pins:
    streamflow: E0M3W6W1881H868V2KRG
    observations: BPY4SW34FJGXWC3T806G
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_pin_ok.yaml", ds_block);
        let cfg = Config::from_yaml_file(&path).expect("pins on icechunk sources are valid");
        let ds = cfg.data_sources.as_ref().unwrap();
        assert_eq!(ds.pin_for("streamflow"), Some("E0M3W6W1881H868V2KRG"));
        assert_eq!(ds.pin_for("observations"), Some("BPY4SW34FJGXWC3T806G"));
        assert_eq!(ds.pin_for("attributes"), None);
    }

    #[test]
    fn absent_pins_block_leaves_every_source_unpinned() {
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  conus_adjacency: /dev/null/conus.zarr
  gages_adjacency: /dev/null/gages.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_pin_absent.yaml", ds_block);
        let cfg = Config::from_yaml_file(&path).expect("no pins block is valid");
        let ds = cfg.data_sources.as_ref().unwrap();
        assert!(ds.pins.is_none());
        assert_eq!(ds.pin_for("streamflow"), None);
    }

    #[test]
    fn gridded_network_alone_is_a_valid_managed_build() {
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  gridded_network: /dev/null/ddm30_subreach_adjacency.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_gridded_only.yaml", ds_block);
        let cfg = Config::from_yaml_file(&path).expect("gridded_network alone must be valid");
        let ds = cfg.data_sources.as_ref().unwrap();
        assert!(ds.gridded_network.is_some());
        assert!(ds.conus_adjacency.is_none() && ds.gages_adjacency.is_none());
    }

    /// A misspelled key used to take its default in silence, which the docs
    /// call the single most common cause of "my config change did nothing".
    /// Every config section now sets `deny_unknown_fields`, so it is a load
    /// error naming the key.
    #[test]
    fn typod_keys_are_rejected_in_every_section() {
        let base = |extra: &str| {
            format!(
                "mode: training\ngeodataset: merit\nseed: 1\nnp_seed: 1\n\
                 data_sources:\n  attributes: /dev/null/a.nc\n  \
                 conus_adjacency: /dev/null/c.zarr\n  gages_adjacency: /dev/null/g.zarr\n  \
                 streamflow: /dev/null/s.ic\n  observations: /dev/null/o.ic\n  \
                 gages: /dev/null/g.csv\n{extra}"
            )
        };
        // (label, yaml fragment, the misspelled key that must be named)
        let cases = [
            ("top level", "epocs: 5\n", "epocs"),
            ("experiment", "experiment:\n  epocs: 5\n", "epocs"),
            ("kan_head", "kan_head:\n  hidden_sizes: 21\n", "hidden_sizes"),
            ("params", "params:\n  taus: 9\n", "taus"),
            ("testing", "testing:\n  batchsize: 15\n", "batchsize"),
        ];
        for (label, extra, key) in cases {
            let path = std::env::temp_dir()
                .join(format!("ddrs_typo_{}.yaml", label.replace(' ', "_")));
            std::fs::write(&path, base(extra)).unwrap();
            let err = Config::from_yaml_file(&path)
                .expect_err(&format!("{label}: typo `{key}` must be rejected"));
            let msg = format!("{err}");
            assert!(
                msg.contains(key),
                "{label}: error should name the offending key `{key}`, got: {msg}"
            );
        }
    }

    /// The guard must not reject keys that really exist, including the
    /// `mlp:` backward-compat alias for `kan_head:`.
    #[test]
    fn known_keys_and_the_mlp_alias_still_parse() {
        let yaml = "mode: training\ngeodataset: merit\nseed: 1\nnp_seed: 1\n\
                    data_sources:\n  attributes: /dev/null/a.nc\n  \
                    conus_adjacency: /dev/null/c.zarr\n  gages_adjacency: /dev/null/g.zarr\n  \
                    streamflow: /dev/null/s.ic\n  observations: /dev/null/o.ic\n  \
                    gages: /dev/null/g.csv\n\
                    mlp:\n  hidden_size: 21\n  num_hidden_layers: 2\n  grid: 50\n  k: 2\n  \
                    input_var_names: [meanP]\n  learnable_parameters: [n, q_spatial]\n";
        let path = std::env::temp_dir().join("ddrs_mlp_alias.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("mlp alias must still parse");
        assert_eq!(cfg.kan_head.as_ref().unwrap().hidden_size, 21);
    }

    #[test]
    fn absent_geodataset_is_inferred_from_the_adjacency_source() {
        // Gridded source, no `geodataset:` key → inferred `ddm30`, not the
        // blind "merit" default that used to mislabel every gridded run.
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  gridded_network: /dev/null/ddm30_subreach_adjacency.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let yaml = format!("mode: training\nseed: 1\nnp_seed: 1\n{ds_block}");
        let path = std::env::temp_dir().join("ddrs_geodataset_infer.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("infers ddm30");
        assert_eq!(cfg.geodataset, "ddm30");

        // Fabric source, no key → merit.
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  geospatial_fabric: /dev/null/rivers.shp
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let yaml = format!("mode: training\nseed: 1\nnp_seed: 1\n{ds_block}");
        let path = std::env::temp_dir().join("ddrs_geodataset_infer_merit.yaml");
        std::fs::write(&path, yaml).unwrap();
        assert_eq!(Config::from_yaml_file(&path).unwrap().geodataset, "merit");
    }

    #[test]
    fn geodataset_contradicting_the_source_is_rejected() {
        // The `ddrs sources use conus` footgun: block swapped to MERIT, stale
        // `geodataset: ddm30` left behind above it.
        let yaml = "mode: training\ngeodataset: ddm30\nseed: 1\nnp_seed: 1\n
data_sources:
  attributes: /dev/null/attrs.nc
  geospatial_fabric: /dev/null/rivers.shp
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
";
        let path = std::env::temp_dir().join("ddrs_geodataset_stale.yaml");
        std::fs::write(&path, yaml).unwrap();
        let msg = format!("{}", Config::from_yaml_file(&path).unwrap_err());
        assert!(
            msg.contains("geodataset") && msg.contains("geospatial_fabric"),
            "expected the mislabel error, got: {msg}"
        );

        // And the mirror: gridded source labelled merit.
        let yaml = "mode: training\ngeodataset: merit\nseed: 1\nnp_seed: 1\n
data_sources:
  attributes: /dev/null/attrs.nc
  gridded_network: /dev/null/ddm30.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
";
        let path = std::env::temp_dir().join("ddrs_geodataset_stale2.yaml");
        std::fs::write(&path, yaml).unwrap();
        let msg = format!("{}", Config::from_yaml_file(&path).unwrap_err());
        assert!(msg.contains("ddm30"), "expected the mislabel error, got: {msg}");
    }

    #[test]
    fn geodataset_is_unconstrained_with_explicit_adjacency_paths() {
        // A pre-built store can be either network, so the label is undecidable
        // and must not be second-guessed.
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  conus_adjacency: /dev/null/conus.zarr
  gages_adjacency: /dev/null/gages.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_geodataset_explicit.yaml", ds_block);
        // write_yaml_with_data_sources stamps `geodataset: merit`.
        assert!(Config::from_yaml_file(&path).is_ok());
    }

    #[test]
    fn gridded_network_with_fabric_rejected() {
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  gridded_network: /dev/null/ddm30_subreach_adjacency.zarr
  geospatial_fabric: /dev/null/rivers.shp
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_gridded_fabric.yaml", ds_block);
        let msg = format!("{}", Config::from_yaml_file(&path).unwrap_err());
        assert!(
            msg.contains("gridded_network") && msg.contains("geospatial_fabric"),
            "expected the both-sources error, got: {msg}"
        );
    }

    #[test]
    fn gridded_network_with_explicit_adjacency_rejected() {
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  gridded_network: /dev/null/ddm30_subreach_adjacency.zarr
  conus_adjacency: /dev/null/conus.zarr
  gages_adjacency: /dev/null/gages.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_gridded_explicit.yaml", ds_block);
        let msg = format!("{}", Config::from_yaml_file(&path).unwrap_err());
        assert!(
            msg.contains("gridded_network") && msg.contains("conus_adjacency"),
            "expected the explicit-paths error, got: {msg}"
        );
    }

    #[test]
    fn gridded_network_with_subdivision_enabled_rejected() {
        let block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  gridded_network: /dev/null/ddm30_subreach_adjacency.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
params:
  use_cuda_graphs: false
  subdivision:
    enabled: true
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_gridded_subdiv.yaml", block);
        let msg = format!("{}", Config::from_yaml_file(&path).unwrap_err());
        assert!(
            msg.contains("params.subdivision") && msg.contains("gridded_network"),
            "expected the subdivision-vs-gridded error, got: {msg}"
        );
    }

    #[test]
    fn partial_adjacency_conus_only_rejected() {
        // Only conus_adjacency, no gages_adjacency → config error.
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  conus_adjacency: /dev/null/conus.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_conus_only.yaml", ds_block);
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = format!("{}", err);
        assert!(
            msg.contains("gages_adjacency` is missing"),
            "expected partial-adjacency error, got: {msg}"
        );
    }

    #[test]
    fn partial_adjacency_gages_only_rejected() {
        // Only gages_adjacency, no conus_adjacency → config error.
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  gages_adjacency: /dev/null/gages.zarr
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_gages_only.yaml", ds_block);
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = format!("{}", err);
        assert!(
            msg.contains("conus_adjacency` is missing"),
            "expected partial-adjacency error, got: {msg}"
        );
    }

    #[test]
    fn gpkg_fabric_with_layer_valid() {
        // .gpkg fabric + explicit layer → valid managed-build config.
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  geospatial_fabric: /dev/null/global_merit_riv.gpkg
  geospatial_fabric_layer: flowlines
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_gpkg_layer.yaml", ds_block);
        let cfg = Config::from_yaml_file(&path).expect("gpkg fabric + layer should be valid");
        let ds = cfg.data_sources.as_ref().unwrap();
        assert_eq!(ds.geospatial_fabric_layer.as_deref(), Some("flowlines"));
    }

    #[test]
    fn layer_without_gpkg_fabric_rejected() {
        // geospatial_fabric_layer alongside a .shp fabric → config error.
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  geospatial_fabric: /dev/null/rivers.shp
  geospatial_fabric_layer: flowlines
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_layer_no_gpkg.yaml", ds_block);
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = format!("{}", err);
        assert!(
            msg.contains("geospatial_fabric_layer") && msg.contains(".gpkg"),
            "expected layer-without-gpkg error, got: {msg}"
        );
    }

    #[test]
    fn both_adjacency_and_fabric_valid() {
        // Both zarr paths + fabric present → valid (fabric is informational/extra).
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  conus_adjacency: /dev/null/conus.zarr
  gages_adjacency: /dev/null/gages.zarr
  geospatial_fabric: /dev/null/rivers.shp
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_ds_all.yaml", ds_block);
        let cfg = Config::from_yaml_file(&path).expect("both adjacency + fabric should be valid");
        let ds = cfg.data_sources.as_ref().unwrap();
        assert!(ds.conus_adjacency.is_some());
        assert!(ds.gages_adjacency.is_some());
        assert!(ds.geospatial_fabric.is_some());
    }

    #[test]
    fn no_data_sources_section_valid() {
        // Config without data_sources (e.g. routing-only usage) → valid.
        let yaml = "mode: training\ngeodataset: merit\nseed: 1\nnp_seed: 1\n";
        let path = std::env::temp_dir().join("ddrs_ds_absent.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("no data_sources should be valid");
        assert!(cfg.data_sources.is_none());
    }

    #[test]
    fn leakance_flag_and_ranges_parse() {
        let yaml = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
params:
  use_leakance: true
  parameter_ranges:
    K_D: [1.0e-8, 1.0e-6]
    d_gw: [-2.0, 2.0]
    leakance_factor: [0.0, 1.0]
  log_space_parameters: [p_spatial, K_D]
"#;
        let path = std::env::temp_dir().join("ddrs_leakance_cfg.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("load yaml");
        assert!(cfg.params.use_leakance);
        assert!((cfg.params.parameter_ranges.k_d[0] - 1e-8).abs() < 1e-12);
        assert!((cfg.params.parameter_ranges.k_d[1] - 1e-6).abs() < 1e-12);
        assert_eq!(cfg.params.parameter_ranges.d_gw, [-2.0, 2.0]);
        assert_eq!(cfg.params.parameter_ranges.leakance_factor, [0.0, 1.0]);
        assert!(cfg.params.log_space_parameters.iter().any(|s| s == "K_D"));
    }

    #[test]
    fn use_leakance_defaults_false() {
        assert!(!Params::default().use_leakance);
    }

    #[test]
    fn leakance_losing_only_defaults_true() {
        assert!(Params::default().leakance_losing_only,
            "leakance_losing_only must default to true for Phase C");
    }

    #[test]
    fn leakance_losing_only_parses_false() {
        // Explicit false preserves the prior unclamped behavior.
        let yaml = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
params:
  use_leakance: true
  leakance_losing_only: false
"#;
        let path = std::env::temp_dir().join("ddrs_leakance_losing_only_false.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("load yaml");
        assert!(!cfg.params.leakance_losing_only);
    }

    #[test]
    fn leakance_losing_only_absent_defaults_true() {
        // Absent key must default to true so Phase C configs without it are on.
        let yaml = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
params:
  use_leakance: true
"#;
        let path = std::env::temp_dir().join("ddrs_leakance_losing_only_absent.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("load yaml");
        assert!(cfg.params.leakance_losing_only);
    }

    #[test]
    fn leakance_impervious_threshold_defaults_to_0_7() {
        assert!(
            (Params::default().leakance_impervious_threshold - 0.7).abs() < 1e-9,
            "leakance_impervious_threshold must default to 0.7"
        );
    }

    fn write_yaml(name: &str, yaml: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, yaml).unwrap();
        path
    }

    const GATE_HEAD: &str = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
"#;

    #[test]
    fn leakance_gate_absent_is_none() {
        let path = write_yaml("ddrs_leakance_gate_absent.yaml", &format!("{GATE_HEAD}params:\n  use_leakance: true\n"));
        let cfg = Config::from_yaml_file(&path).unwrap();
        assert!(cfg.params.leakance_gate.is_none());
        assert!(Params::default().leakance_gate.is_none());
    }

    #[test]
    fn leakance_gate_rejected_without_use_leakance() {
        let path = write_yaml(
            "ddrs_leakance_gate_no_leakance.yaml",
            &format!("{GATE_HEAD}params:\n  leakance_gate:\n    temperature: {{1: 1.0, 5: 0.2}}\n"),
        );
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("leakance_gate") && msg.contains("use_leakance"),
            "error should name both keys: {msg}"
        );
    }

    #[test]
    fn leakance_gate_rejects_empty_and_nonpositive_temperatures() {
        let path = write_yaml(
            "ddrs_leakance_gate_empty.yaml",
            &format!("{GATE_HEAD}params:\n  use_leakance: true\n  leakance_gate:\n    temperature: {{}}\n"),
        );
        let msg = Config::from_yaml_file(&path).unwrap_err().to_string();
        assert!(msg.contains("temperature"), "{msg}");

        let path = write_yaml(
            "ddrs_leakance_gate_zero.yaml",
            &format!("{GATE_HEAD}params:\n  use_leakance: true\n  leakance_gate:\n    temperature: {{1: 1.0, 5: 0.0}}\n"),
        );
        let msg = Config::from_yaml_file(&path).unwrap_err().to_string();
        assert!(msg.contains("epoch 5") && msg.contains("positive"), "{msg}");
    }

    #[test]
    fn leakance_gate_schedule_resolves_at_epoch_boundaries() {
        let path = write_yaml(
            "ddrs_leakance_gate_schedule.yaml",
            &format!("{GATE_HEAD}params:\n  use_leakance: true\n  leakance_gate:\n    temperature: {{1: 1.0, 3: 0.5, 6: 0.1}}\n"),
        );
        let cfg = Config::from_yaml_file(&path).unwrap();
        let gate = cfg.params.leakance_gate.as_ref().expect("block parsed");
        // Same rule as `resolve_lr`: largest key <= epoch, first value before it.
        assert_eq!(gate.resolve(0), 1.0);
        assert_eq!(gate.resolve(1), 1.0);
        assert_eq!(gate.resolve(2), 1.0);
        assert_eq!(gate.resolve(3), 0.5);
        assert_eq!(gate.resolve(5), 0.5);
        assert_eq!(gate.resolve(6), 0.1);
        assert_eq!(gate.resolve(100), 0.1);
        assert_eq!(gate.final_temperature(), 0.1);
    }

    #[test]
    fn leakance_impervious_threshold_parses() {
        let yaml = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
params:
  use_leakance: true
  leakance_impervious_threshold: 0.5
"#;
        let path = std::env::temp_dir().join("ddrs_leakance_impervious_threshold.yaml");
        std::fs::write(&path, yaml).unwrap();
        let cfg = Config::from_yaml_file(&path).expect("load yaml");
        assert!(
            (cfg.params.leakance_impervious_threshold - 0.5).abs() < 1e-9,
            "leakance_impervious_threshold should parse to 0.5"
        );
    }

    #[test]
    fn leakance_with_cuda_graphs_rejected() {
        let yaml = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
params:
  use_leakance: true
  use_cuda_graphs: true
"#;
        let path = std::env::temp_dir().join("ddrs_leakance_graphs.yaml");
        std::fs::write(&path, yaml).unwrap();
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("use_leakance") && msg.contains("use_cuda_graphs"),
            "expected leakance/graphs conflict, got: {msg}"
        );
    }

    #[test]
    fn ddr_match_false_rejects_cuda_graphs() {
        // ddr_match: false + use_cuda_graphs: true must fail at load: the
        // CUDA-graph kernel hardcodes DDR's 5/3 celerity, so the corrected
        // forward would never be captured while the backward would use the
        // corrected chain rule — a silent forward/backward mismatch.
        let yaml_reject = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
params:
  ddr_match: false
  use_cuda_graphs: true
"#;
        let path = std::env::temp_dir().join("ddrs_ddr_match_graphs_reject.yaml");
        std::fs::write(&path, yaml_reject).unwrap();
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("ddr_match") && msg.contains("use_cuda_graphs"),
            "expected ddr_match/cuda_graphs conflict, got: {msg}"
        );

        // ddr_match: true + use_cuda_graphs: true must still load (default path).
        let yaml_ok_true = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
params:
  ddr_match: true
  use_cuda_graphs: true
"#;
        let path2 = std::env::temp_dir().join("ddrs_ddr_match_true_graphs.yaml");
        std::fs::write(&path2, yaml_ok_true).unwrap();
        let cfg2 = Config::from_yaml_file(&path2).expect("ddr_match:true + cuda_graphs:true must load");
        assert!(cfg2.params.ddr_match);
        assert!(cfg2.params.use_cuda_graphs);

        // ddr_match: false + use_cuda_graphs: false must also load.
        let yaml_ok_false = r#"
mode: training
geodataset: merit
seed: 1
np_seed: 1
params:
  ddr_match: false
  use_cuda_graphs: false
"#;
        let path3 = std::env::temp_dir().join("ddrs_ddr_match_false_no_graphs.yaml");
        std::fs::write(&path3, yaml_ok_false).unwrap();
        let cfg3 = Config::from_yaml_file(&path3).expect("ddr_match:false + cuda_graphs:false must load");
        assert!(!cfg3.params.ddr_match);
        assert!(!cfg3.params.use_cuda_graphs);
    }

    #[test]
    fn state_cache_absent_yields_none() {
        // experiment block without state_cache → None (critical byte-identity invariant).
        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\n",
        )
        .expect("parse experiment");
        assert!(exp.state_cache.is_none(), "state_cache must default to None");
    }

    #[test]
    fn state_cache_path_parses() {
        let exp: Experiment = serde_yaml::from_str(
            "batch_size: 4\nstart_time: 2000/01/01\nend_time: 2000/01/02\n\
             epochs: 1\nrho: 10\nwarmup: 1\n\
             state_cache: /tmp/state_cache.nc\n",
        )
        .expect("parse experiment with state_cache");
        assert_eq!(
            exp.state_cache.as_deref(),
            Some(std::path::Path::new("/tmp/state_cache.nc"))
        );
    }

    // ── attributes: one-or-many deserialization ──────────────────────────────

    #[test]
    fn attributes_bare_path_parses_as_single_element_vec() {
        let ds_block = r#"
data_sources:
  attributes: /dev/null/attrs.nc
  geospatial_fabric: /dev/null/rivers.shp
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_attrs_bare_path.yaml", ds_block);
        let cfg = Config::from_yaml_file(&path).expect("bare path should parse");
        let ds = cfg.data_sources.as_ref().unwrap();
        assert_eq!(ds.attributes.len(), 1);
        assert_eq!(ds.attributes[0], std::path::PathBuf::from("/dev/null/attrs.nc"));
    }

    #[test]
    fn attributes_yaml_list_parses_as_multi_element_vec() {
        let ds_block = r#"
data_sources:
  attributes:
    - /dev/null/global_attrs.nc
    - /dev/null/channel_attrs.nc
  geospatial_fabric: /dev/null/rivers.shp
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_attrs_list.yaml", ds_block);
        let cfg = Config::from_yaml_file(&path).expect("list should parse");
        let ds = cfg.data_sources.as_ref().unwrap();
        assert_eq!(ds.attributes.len(), 2);
        assert_eq!(ds.attributes[0], std::path::PathBuf::from("/dev/null/global_attrs.nc"));
        assert_eq!(ds.attributes[1], std::path::PathBuf::from("/dev/null/channel_attrs.nc"));
    }

    #[test]
    fn attributes_empty_list_rejected() {
        let ds_block = r#"
data_sources:
  attributes: []
  geospatial_fabric: /dev/null/rivers.shp
  streamflow: /dev/null/sf.ic
  observations: /dev/null/obs.ic
  gages: /dev/null/gages.csv
"#;
        let path = write_yaml_with_data_sources("ddrs_attrs_empty.yaml", ds_block);
        let err = Config::from_yaml_file(&path).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("must not be empty") || msg.contains("attributes"),
            "expected empty-list error, got: {msg}"
        );
    }

    #[test]
    fn training_mode_does_not_apply_overlays() {
        let cfg = Config::from_yaml_file_with_mode(
            "config/merit_training.yaml",
            ConfigMode::Training,
        ).expect("yaml");
        let exp = cfg.experiment.as_ref().unwrap();
        assert_eq!(exp.batch_size, 64, "training default preserved");
        assert_eq!(exp.rho, Some(90), "training default rho preserved");
        assert_eq!(exp.start_time, "1981/10/01");
    }

    // ---- params.use_reservoirs + data_sources.reservoirs (option C) ----

    /// A config whose `data_sources` uses `adjacency` (one YAML line per key,
    /// indented two spaces), optionally carries `reservoirs:`, and whose
    /// `params:` block is `params`. `/dev/null` paths are never opened at load.
    fn reservoir_yaml(name: &str, adjacency: &str, reservoirs: bool, params: &str) -> std::path::PathBuf {
        let table = if reservoirs { "  reservoirs: /dev/null/reservoirs.csv\n" } else { "" };
        write_yaml_with_data_sources(
            name,
            &format!(
                "data_sources:\n  attributes: /dev/null/attrs.nc\n{adjacency}  \
                 streamflow: /dev/null/sf.ic\n  observations: /dev/null/obs.ic\n  \
                 gages: /dev/null/gages.csv\n{table}params:\n{params}"
            ),
        )
    }

    const EXPLICIT_ADJ: &str =
        "  conus_adjacency: /dev/null/conus.zarr\n  gages_adjacency: /dev/null/gages_adj.zarr\n";

    /// Loads the config at `path` and asserts the load error names both
    /// `use_reservoirs` and the offending key.
    fn reservoir_rejection(path: std::path::PathBuf, offending: &str) {
        let msg = Config::from_yaml_file(&path)
            .expect_err("config must be rejected at load")
            .to_string();
        assert!(
            msg.contains("use_reservoirs") && msg.contains(offending),
            "error should name `use_reservoirs` and `{offending}`, got: {msg}"
        );
    }

    #[test]
    fn use_reservoirs_defaults_false() {
        assert!(!Params::default().use_reservoirs);
        let path = reservoir_yaml("ddrs_res_default.yaml", EXPLICIT_ADJ, false, "  tau: 9\n");
        let cfg = Config::from_yaml_file(&path).expect("load");
        assert!(!cfg.params.use_reservoirs);
        assert!(cfg.data_sources.unwrap().reservoirs.is_none());
    }

    #[test]
    fn use_reservoirs_with_table_loads() {
        let path = reservoir_yaml("ddrs_res_ok.yaml", EXPLICIT_ADJ, true, "  use_reservoirs: true\n");
        let cfg = Config::from_yaml_file(&path).expect("both keys, no conflicts, must load");
        assert!(cfg.params.use_reservoirs);
        assert_eq!(
            cfg.data_sources.unwrap().reservoirs,
            Some(std::path::PathBuf::from("/dev/null/reservoirs.csv"))
        );
    }

    #[test]
    fn reservoirs_table_without_the_flag_is_allowed() {
        let path = reservoir_yaml("ddrs_res_table_only.yaml", EXPLICIT_ADJ, true, "  tau: 9\n");
        let cfg = Config::from_yaml_file(&path).expect("a table with the flag off must load");
        assert!(!cfg.params.use_reservoirs);
    }

    #[test]
    fn use_reservoirs_without_table_rejected() {
        let path = reservoir_yaml("ddrs_res_no_table.yaml", EXPLICIT_ADJ, false, "  use_reservoirs: true\n");
        reservoir_rejection(path, "data_sources.reservoirs");
    }

    #[test]
    fn use_reservoirs_with_leakance_rejected() {
        let path = reservoir_yaml(
            "ddrs_res_leakance.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  use_leakance: true\n",
        );
        reservoir_rejection(path, "use_leakance");
    }

    #[test]
    fn use_reservoirs_with_cuda_graphs_rejected() {
        let path = reservoir_yaml(
            "ddrs_res_graphs.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  use_cuda_graphs: true\n",
        );
        reservoir_rejection(path, "use_cuda_graphs");
    }

    #[test]
    fn use_reservoirs_with_ddr_match_rejected() {
        let path = reservoir_yaml(
            "ddrs_res_ddr_match.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  ddr_match: true\n",
        );
        reservoir_rejection(path, "ddr_match");
    }

    #[test]
    fn use_reservoirs_with_subdivision_rejected() {
        let path = reservoir_yaml(
            "ddrs_res_subdivision.yaml",
            "  geospatial_fabric: /dev/null/rivers.shp\n",
            true,
            "  use_reservoirs: true\n  subdivision:\n    enabled: true\n",
        );
        reservoir_rejection(path, "params.subdivision");
    }

    // ---- params.reservoir_release + release_head (learned dam release) ----

    const KAN_HEAD_BLOCK: &str = "kan_head:\n  hidden_size: 4\n  num_hidden_layers: 1\n  \
        input_var_names: [aridity]\n  learnable_parameters: [n, q_spatial]\n";
    const RELEASE_HEAD_BLOCK: &str =
        "release_head:\n  input_var_names: [log10_storage, purpose_flood]\n";

    /// `reservoir_yaml` plus extra top-level blocks appended after `params:`.
    fn learned_yaml(name: &str, params: &str, extra: &str) -> std::path::PathBuf {
        let path = reservoir_yaml(name, EXPLICIT_ADJ, true, params);
        let mut text = std::fs::read_to_string(&path).unwrap();
        text.push_str(extra);
        std::fs::write(&path, text).unwrap();
        path
    }

    const LEARNED_PARAMS: &str = "  use_reservoirs: true\n  reservoir_release: learned\n";

    #[test]
    fn reservoir_dam_row_selects_the_fixed_tables_row() {
        // Absent: replace, as every earlier config.
        let path = reservoir_yaml("ddrs_rdr_default.yaml", EXPLICIT_ADJ, true, "  use_reservoirs: true\n");
        let cfg = Config::from_yaml_file(&path).expect("load");
        assert_eq!((cfg.params.reservoir_dam_row, cfg.dam_row()), (None, DamRow::Replace));
        // A fixed table on the additive row.
        let path = reservoir_yaml(
            "ddrs_rdr_additive.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  reservoir_dam_row: additive\n",
        );
        let cfg = Config::from_yaml_file(&path).expect("a fixed additive table loads");
        assert_eq!(cfg.dam_row(), DamRow::Additive);
        // Rejected with a learned release (release_head.dam_row owns that) and
        // without use_reservoirs (a silent no-op).
        let path = learned_yaml(
            "ddrs_rdr_learned.yaml",
            "  use_reservoirs: true\n  reservoir_release: learned\n  reservoir_dam_row: additive\n",
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        learned_rejection(path, &["reservoir_dam_row", "release_head.dam_row"]);
        let path = reservoir_yaml("ddrs_rdr_off.yaml", EXPLICIT_ADJ, true, "  reservoir_dam_row: additive\n");
        reservoir_rejection(path, "reservoir_dam_row");
    }

    #[test]
    fn reservoir_dam_floor_selects_the_fixed_tables_floor() {
        // Absent: forgive, as every earlier config.
        let path = reservoir_yaml("ddrs_rdf_default.yaml", EXPLICIT_ADJ, true, "  use_reservoirs: true\n");
        let cfg = Config::from_yaml_file(&path).expect("load");
        assert_eq!((cfg.params.reservoir_dam_floor, cfg.dam_floor()), (None, DamFloor::Forgive));
        assert_eq!(Config::default().dam_floor(), DamFloor::Forgive);
        // A fixed table with the carried floor.
        let path = reservoir_yaml(
            "ddrs_rdf_carry.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  reservoir_dam_row: additive\n  reservoir_dam_floor: carry\n",
        );
        let cfg = Config::from_yaml_file(&path).expect("a fixed carried table loads");
        assert_eq!(cfg.dam_floor(), DamFloor::Carry);
        // Rejected with a learned release (release_head.dam_floor owns that) and
        // without use_reservoirs (a silent no-op); an unknown value is refused.
        let path = learned_yaml(
            "ddrs_rdf_learned.yaml",
            "  use_reservoirs: true\n  reservoir_release: learned\n  reservoir_dam_floor: carry\n",
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        learned_rejection(path, &["reservoir_dam_floor", "release_head.dam_floor"]);
        let path = reservoir_yaml("ddrs_rdf_off.yaml", EXPLICIT_ADJ, true, "  reservoir_dam_floor: carry\n");
        reservoir_rejection(path, "reservoir_dam_floor");
        let path = reservoir_yaml(
            "ddrs_rdf_bogus.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  reservoir_dam_floor: repay\n",
        );
        assert!(Config::from_yaml_file(&path).is_err(), "unknown dam floor must be refused");
    }

    #[test]
    fn reservoir_release_defaults_fixed() {
        assert_eq!(Params::default().reservoir_release, ReservoirRelease::Fixed);
        let path = reservoir_yaml("ddrs_rel_default.yaml", EXPLICIT_ADJ, true, "  use_reservoirs: true\n");
        let cfg = Config::from_yaml_file(&path).expect("load");
        assert_eq!(cfg.params.reservoir_release, ReservoirRelease::Fixed);
        assert!(cfg.release_head.is_none());
        let r = &cfg.params.parameter_ranges;
        assert_eq!(r.reservoir_t0, [1.0 / 24.0, 365.0]);
        assert_eq!(r.reservoir_a, [-2.0, 2.0]);
        assert_eq!(r.reservoir_b, [-2.0, 2.0]);
    }

    #[test]
    fn learned_release_loads_with_its_blocks() {
        let path = learned_yaml(
            "ddrs_rel_learned.yaml",
            &format!(
                "{LEARNED_PARAMS}  parameter_ranges:\n    reservoir_T0: [0.05, 100.0]\n    \
                 reservoir_a: [-1.0, 1.5]\n    reservoir_b: [-0.5, 0.5]\n"
            ),
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        let cfg = Config::from_yaml_file(&path).expect("a complete learned config must load");
        assert_eq!(cfg.params.reservoir_release, ReservoirRelease::Learned);
        let rh = cfg.release_head.as_ref().expect("release_head");
        assert_eq!(rh.input_var_names, vec!["log10_storage", "purpose_flood"]);
        assert!(rh.seasonal, "seasonal defaults true");
        assert_eq!((rh.hidden_size, rh.num_hidden_layers, rh.grid, rh.k), (8, 1, 5, 3));
        let r = &cfg.params.parameter_ranges;
        assert_eq!(r.reservoir_t0, [0.05, 100.0]);
        assert_eq!(r.reservoir_a, [-1.0, 1.5]);
        assert_eq!(r.reservoir_b, [-0.5, 0.5]);
    }

    fn learned_rejection(path: std::path::PathBuf, needles: &[&str]) {
        let msg = Config::from_yaml_file(&path)
            .expect_err("config must be rejected at load")
            .to_string();
        for n in needles {
            assert!(msg.contains(n), "error should contain {n:?}, got: {msg}");
        }
    }

    #[test]
    fn learned_release_without_use_reservoirs_rejected() {
        let path = learned_yaml(
            "ddrs_rel_no_flag.yaml",
            "  reservoir_release: learned\n",
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        learned_rejection(path, &["reservoir_release: learned", "use_reservoirs"]);
    }

    #[test]
    fn learned_release_without_release_head_rejected() {
        let path = learned_yaml("ddrs_rel_no_head.yaml", LEARNED_PARAMS, KAN_HEAD_BLOCK);
        learned_rejection(path, &["reservoir_release: learned", "release_head"]);
    }

    #[test]
    fn learned_release_without_kan_head_rejected() {
        let path = learned_yaml("ddrs_rel_no_kan.yaml", LEARNED_PARAMS, RELEASE_HEAD_BLOCK);
        learned_rejection(path, &["reservoir_release: learned", "kan_head"]);
    }

    #[test]
    fn release_head_with_fixed_release_rejected() {
        let path = learned_yaml(
            "ddrs_rel_fixed_head.yaml",
            "  use_reservoirs: true\n",
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        learned_rejection(path, &["release_head", "reservoir_release: learned"]);
    }

    #[test]
    fn release_head_without_inputs_rejected() {
        let path = learned_yaml(
            "ddrs_rel_empty_inputs.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}release_head:\n  input_var_names: []\n"),
        );
        learned_rejection(path, &["release_head.input_var_names"]);
    }

    #[test]
    fn release_head_unknown_key_rejected() {
        let path = learned_yaml(
            "ddrs_rel_unknown_key.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  use_ressops: true\n"),
        );
        learned_rejection(path, &["use_ressops"]);
    }

    #[test]
    fn freeze_routing_without_routing_checkpoint_rejected() {
        let path = learned_yaml(
            "ddrs_rel_freeze_no_ckpt.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  freeze_routing: true\n"),
        );
        learned_rejection(path, &["freeze_routing", "routing_checkpoint"]);
    }

    #[test]
    fn routing_checkpoint_and_freeze_parse_and_default_off() {
        // Absent keys: no checkpoint, not frozen (every config before 2026-09-27).
        let path = learned_yaml(
            "ddrs_rel_freeze_default.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        let cfg = Config::from_yaml_file(&path).expect("load");
        let rh = cfg.release_head.as_ref().unwrap();
        assert!(rh.routing_checkpoint.is_none() && !rh.freeze_routing);
        assert!(!cfg.routing_frozen());

        // Frozen at a checkpoint.
        let path = learned_yaml(
            "ddrs_rel_freeze_on.yaml",
            LEARNED_PARAMS,
            &format!(
                "{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  routing_checkpoint: /tmp/ckpt/epoch_3_mb_1\n  \
                 freeze_routing: true\n"
            ),
        );
        let cfg = Config::from_yaml_file(&path).expect("a frozen config with a checkpoint loads");
        let rh = cfg.release_head.as_ref().unwrap();
        assert_eq!(
            rh.routing_checkpoint.as_deref(),
            Some(std::path::Path::new("/tmp/ckpt/epoch_3_mb_1"))
        );
        assert!(rh.freeze_routing && cfg.routing_frozen());

        // Warm start without freezing: the checkpoint alone is allowed.
        let path = learned_yaml(
            "ddrs_rel_warm_only.yaml",
            LEARNED_PARAMS,
            &format!(
                "{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  routing_checkpoint: /tmp/ckpt/epoch_3_mb_1\n"
            ),
        );
        let cfg = Config::from_yaml_file(&path).expect("warm start without freeze loads");
        assert!(!cfg.routing_frozen());
    }

    #[test]
    fn rule_curve_keys_default_off_and_parse() {
        let path = learned_yaml(
            "ddrs_rel_rc_default.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        let cfg = Config::from_yaml_file(&path).expect("load");
        let rh = cfg.release_head.as_ref().unwrap();
        assert!(!rh.rule_curve && !rh.per_dam_t0 && !rh.has_per_dam());
        assert_eq!((rh.rule_curve_max, rh.per_dam_lr, rh.per_dam_l2), (1.0, 0.05, 0.0));

        let path = learned_yaml(
            "ddrs_rel_rc_on.yaml",
            LEARNED_PARAMS,
            &format!(
                "{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  rule_curve: true\n  rule_curve_max: 0.5\n  \
                 per_dam_t0: true\n  per_dam_lr: 0.01\n  per_dam_l2: 0.001\n"
            ),
        );
        let cfg = Config::from_yaml_file(&path).expect("a rule-curve config loads");
        let rh = cfg.release_head.as_ref().unwrap();
        assert!(rh.rule_curve && rh.per_dam_t0 && rh.has_per_dam());
        assert_eq!((rh.rule_curve_max, rh.per_dam_lr, rh.per_dam_l2), (0.5, 0.01, 0.001));
    }

    #[test]
    fn rule_curve_penalty_keys_default_parse_and_guard() {
        let path = learned_yaml(
            "ddrs_rel_rcp_default.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  rule_curve: true\n"),
        );
        let cfg = Config::from_yaml_file(&path).expect("load");
        let rh = cfg.release_head.as_ref().unwrap();
        assert_eq!((rh.rule_curve_penalty, rh.rule_curve_alpha), (0.0, 0.9));

        let path = learned_yaml(
            "ddrs_rel_rcp_on.yaml",
            LEARNED_PARAMS,
            &format!(
                "{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  rule_curve: true\n  rule_curve_penalty: 2.5\n  \
                 rule_curve_alpha: 1.0\n"
            ),
        );
        let cfg = Config::from_yaml_file(&path).expect("a penalised rule curve loads");
        let rh = cfg.release_head.as_ref().unwrap();
        assert_eq!((rh.rule_curve_penalty, rh.rule_curve_alpha), (2.5, 1.0));

        for (name, extra, needle) in [
            ("ddrs_rel_rcp_neg.yaml", "  rule_curve: true\n  rule_curve_penalty: -1.0\n", "rule_curve_penalty"),
            ("ddrs_rel_rcp_norc.yaml", "  rule_curve_penalty: 1.0\n", "rule_curve: true"),
            ("ddrs_rel_rcp_a0.yaml", "  rule_curve: true\n  rule_curve_alpha: 0.0\n", "rule_curve_alpha"),
            ("ddrs_rel_rcp_a2.yaml", "  rule_curve: true\n  rule_curve_alpha: 1.5\n", "rule_curve_alpha"),
        ] {
            let path = learned_yaml(name, LEARNED_PARAMS, &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}{extra}"));
            learned_rejection(path, &[needle]);
        }
    }

    #[test]
    fn negative_per_dam_l2_rejected() {
        let path = learned_yaml(
            "ddrs_rel_rc_l2.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  rule_curve: true\n  per_dam_l2: -0.1\n"),
        );
        learned_rejection(path, &["per_dam_l2"]);
    }

    #[test]
    fn nonpositive_rule_curve_max_and_per_dam_lr_rejected() {
        let path = learned_yaml(
            "ddrs_rel_rc_max.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  rule_curve: true\n  rule_curve_max: 0.0\n"),
        );
        learned_rejection(path, &["rule_curve_max"]);
        let path = learned_yaml(
            "ddrs_rel_rc_lr.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  per_dam_t0: true\n  per_dam_lr: -1.0\n"),
        );
        learned_rejection(path, &["per_dam_lr"]);
    }

    #[test]
    fn dam_row_defaults_replace_and_parses_additive() {
        let path = learned_yaml(
            "ddrs_rel_dam_row_default.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        let cfg = Config::from_yaml_file(&path).expect("load");
        assert_eq!(cfg.release_head.as_ref().unwrap().dam_row, DamRow::Replace);
        assert_eq!(cfg.dam_row(), DamRow::Replace);
        assert_eq!(Config::default().dam_row(), DamRow::Replace, "no release_head block");

        // Additive allows a T0 floor far below one hour.
        let path = learned_yaml(
            "ddrs_rel_dam_row_additive.yaml",
            &format!("{LEARNED_PARAMS}  parameter_ranges:\n    reservoir_T0: [0.0001, 365.0]\n"),
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  dam_row: additive\n"),
        );
        let cfg = Config::from_yaml_file(&path).expect("additive with a sub-hour T0 floor loads");
        assert_eq!(cfg.dam_row(), DamRow::Additive);
        assert_eq!(cfg.params.parameter_ranges.reservoir_t0, [0.0001, 365.0]);
    }

    #[test]
    fn release_head_dam_floor_defaults_forgive_and_parses_carry() {
        let path = learned_yaml(
            "ddrs_rel_dam_floor_default.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        let cfg = Config::from_yaml_file(&path).expect("load");
        assert_eq!(cfg.release_head.as_ref().unwrap().dam_floor, DamFloor::Forgive);
        assert_eq!(cfg.dam_floor(), DamFloor::Forgive);
        let path = learned_yaml(
            "ddrs_rel_dam_floor_carry.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  dam_floor: carry\n"),
        );
        let cfg = Config::from_yaml_file(&path).expect("carry loads");
        assert_eq!(cfg.dam_floor(), DamFloor::Carry);
        let path = learned_yaml(
            "ddrs_rel_dam_floor_bogus.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  dam_floor: repay\n"),
        );
        assert!(Config::from_yaml_file(&path).is_err(), "unknown dam floor must be refused");
    }

    #[test]
    fn release_head_dam_row_positivity_defaults_off_and_needs_the_additive_row() {
        let path = learned_yaml(
            "ddrs_rel_pos_default.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  dam_row: additive\n"),
        );
        let cfg = Config::from_yaml_file(&path).expect("load");
        assert!(!cfg.release_head.as_ref().unwrap().dam_row_positivity);
        assert!(!cfg.dam_row_positivity());
        assert!(!Config::default().dam_row_positivity());
        let path = learned_yaml(
            "ddrs_rel_pos_on.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  dam_row: additive\n  dam_row_positivity: true\n"),
        );
        assert!(Config::from_yaml_file(&path).expect("additive + positivity loads").dam_row_positivity());
        // The replace row's c1 is already > 0: a silent no-op, refused.
        let path = learned_yaml(
            "ddrs_rel_pos_replace.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  dam_row_positivity: true\n"),
        );
        learned_rejection(path, &["release_head.dam_row_positivity", "release_head.dam_row: additive"]);
        // S19' already caps every row at the same bound.
        let path = learned_yaml(
            "ddrs_rel_pos_enforce.yaml",
            &format!("{LEARNED_PARAMS}  enforce_positivity: true\n"),
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  dam_row: additive\n  dam_row_positivity: true\n"),
        );
        learned_rejection(path, &["release_head.dam_row_positivity", "enforce_positivity"]);
    }

    #[test]
    fn reservoir_dam_row_positivity_selects_the_fixed_tables_setting() {
        let path = reservoir_yaml(
            "ddrs_rdp_on.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  reservoir_dam_row: additive\n  reservoir_dam_row_positivity: true\n",
        );
        let cfg = Config::from_yaml_file(&path).expect("a fixed additive table with positivity loads");
        assert_eq!(cfg.params.reservoir_dam_row_positivity, Some(true));
        assert!(cfg.dam_row_positivity());
        // `false` is allowed on either row; absent is false.
        let path = reservoir_yaml(
            "ddrs_rdp_off.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  reservoir_dam_row_positivity: false\n",
        );
        assert!(!Config::from_yaml_file(&path).expect("false loads").dam_row_positivity());
        // Rejected: with a learned release, without use_reservoirs, on the
        // replace row, and with enforce_positivity.
        let path = learned_yaml(
            "ddrs_rdp_learned.yaml",
            &format!("{LEARNED_PARAMS}  reservoir_dam_row_positivity: true\n"),
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        learned_rejection(path, &["reservoir_dam_row_positivity", "release_head.dam_row_positivity"]);
        let path = reservoir_yaml("ddrs_rdp_nores.yaml", EXPLICIT_ADJ, true, "  reservoir_dam_row_positivity: true\n");
        reservoir_rejection(path, "reservoir_dam_row_positivity");
        let path = reservoir_yaml(
            "ddrs_rdp_replace.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  reservoir_dam_row_positivity: true\n",
        );
        learned_rejection(path, &["params.reservoir_dam_row_positivity", "params.reservoir_dam_row: additive"]);
        let path = reservoir_yaml(
            "ddrs_rdp_enforce.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  enforce_positivity: true\n  reservoir_dam_row: additive\n  \
             reservoir_dam_row_positivity: true\n",
        );
        learned_rejection(path, &["params.reservoir_dam_row_positivity", "enforce_positivity"]);
    }

    #[test]
    fn release_head_flood_pool_defaults_none_parses_modes_and_refuses_carry() {
        let path = learned_yaml(
            "ddrs_rel_pool_default.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        let cfg = Config::from_yaml_file(&path).expect("load");
        let rh = cfg.release_head.as_ref().unwrap();
        assert_eq!(rh.flood_pool, FloodPoolMode::None);
        assert!(!rh.has_per_dam() && !cfg.flood_pool_on());
        assert!(!Config::default().flood_pool_on());
        for (mode, want) in [("flood_control", FloodPoolMode::FloodControl), ("all", FloodPoolMode::All)] {
            let path = learned_yaml(
                &format!("ddrs_rel_pool_{mode}.yaml"),
                LEARNED_PARAMS,
                &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  flood_pool: {mode}\n"),
            );
            let cfg = Config::from_yaml_file(&path).expect("a flood pool mode loads");
            let rh = cfg.release_head.as_ref().unwrap();
            assert_eq!(rh.flood_pool, want);
            // The pool's kc, phi, z are per-dam parameters.
            assert!(rh.has_per_dam() && cfg.flood_pool_on());
        }
        let path = learned_yaml(
            "ddrs_rel_pool_bogus.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  flood_pool: some\n"),
        );
        assert!(Config::from_yaml_file(&path).is_err(), "unknown flood pool mode must be refused");
        // The carried floor repays out of the same inflow the pool captures from.
        let path = learned_yaml(
            "ddrs_rel_pool_carry.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  flood_pool: all\n  dam_floor: carry\n"),
        );
        learned_rejection(path, &["release_head.flood_pool", "dam_floor: carry"]);
    }

    #[test]
    fn reservoir_flood_pool_selects_the_fixed_tables_pool() {
        let path = reservoir_yaml(
            "ddrs_rfp_on.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  reservoir_dam_row: additive\n  reservoir_flood_pool: true\n",
        );
        let cfg = Config::from_yaml_file(&path).expect("a fixed table with the pool loads");
        assert_eq!(cfg.params.reservoir_flood_pool, Some(true));
        assert!(cfg.flood_pool_on());
        // Absent and `false` route no pool.
        let path = reservoir_yaml("ddrs_rfp_absent.yaml", EXPLICIT_ADJ, true, "  use_reservoirs: true\n");
        assert!(!Config::from_yaml_file(&path).unwrap().flood_pool_on());
        let path = reservoir_yaml(
            "ddrs_rfp_off.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  reservoir_flood_pool: false\n",
        );
        assert!(!Config::from_yaml_file(&path).expect("false loads").flood_pool_on());
        // Rejected: with a learned release, without use_reservoirs, with the carried floor.
        let path = learned_yaml(
            "ddrs_rfp_learned.yaml",
            &format!("{LEARNED_PARAMS}  reservoir_flood_pool: true\n"),
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        learned_rejection(path, &["reservoir_flood_pool", "release_head.flood_pool"]);
        let path = reservoir_yaml("ddrs_rfp_nores.yaml", EXPLICIT_ADJ, true, "  reservoir_flood_pool: true\n");
        reservoir_rejection(path, "reservoir_flood_pool");
        let path = reservoir_yaml(
            "ddrs_rfp_carry.yaml",
            EXPLICIT_ADJ,
            true,
            "  use_reservoirs: true\n  reservoir_dam_floor: carry\n  reservoir_flood_pool: true\n",
        );
        learned_rejection(path, &["params.reservoir_flood_pool", "reservoir_dam_floor: carry"]);
    }

    #[test]
    fn additive_dam_row_rejects_a_nonpositive_t0_floor() {
        let path = learned_yaml(
            "ddrs_rel_additive_zero_floor.yaml",
            &format!("{LEARNED_PARAMS}  parameter_ranges:\n    reservoir_T0: [0.0, 365.0]\n"),
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  dam_row: additive\n"),
        );
        learned_rejection(path, &["reservoir_T0", "0 < lo"]);
    }

    #[test]
    fn unknown_dam_row_rejected() {
        let path = learned_yaml(
            "ddrs_rel_dam_row_bogus.yaml",
            LEARNED_PARAMS,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}  dam_row: parallel\n"),
        );
        learned_rejection(path, &["parallel"]);
    }

    #[test]
    fn reservoir_t0_floor_below_one_hour_rejected() {
        let path = learned_yaml(
            "ddrs_rel_t0_floor.yaml",
            &format!("{LEARNED_PARAMS}  parameter_ranges:\n    reservoir_T0: [0.01, 365.0]\n"),
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        learned_rejection(path, &["reservoir_T0"]);
    }

    #[test]
    fn inverted_release_ranges_rejected() {
        let path = learned_yaml(
            "ddrs_rel_a_inverted.yaml",
            &format!("{LEARNED_PARAMS}  parameter_ranges:\n    reservoir_a: [1.0, -1.0]\n"),
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        learned_rejection(path, &["reservoir_a"]);
    }

    #[test]
    fn learned_release_keeps_the_option_c_rejections() {
        let path = learned_yaml(
            "ddrs_rel_leakance.yaml",
            &format!("{LEARNED_PARAMS}  use_leakance: true\n"),
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        reservoir_rejection(path, "use_leakance");
    }

    #[test]
    fn use_reservoirs_with_gridded_network_rejected() {
        let path = reservoir_yaml(
            "ddrs_res_gridded.yaml",
            "  gridded_network: /dev/null/ddm30_subreach_adjacency.zarr\n",
            true,
            "  use_reservoirs: true\n",
        );
        reservoir_rejection(path, "gridded_network");
    }

    // ---- params.stage_routing ----

    /// Builds a config with explicit adjacency, extra `data_sources` lines,
    /// a `params:` body (each line indented by the caller), and a tail of
    /// top-level blocks.
    fn stage_yaml(name: &str, ds_extra: &str, params: &str, tail: &str) -> std::path::PathBuf {
        write_yaml_with_data_sources(
            name,
            &format!(
                "data_sources:\n  attributes: /dev/null/attrs.nc\n{EXPLICIT_ADJ}  \
                 streamflow: /dev/null/sf.ic\n  observations: /dev/null/obs.ic\n  \
                 gages: /dev/null/gages.csv\n{ds_extra}params:\n{params}{tail}"
            ),
        )
    }

    const SR_ON: &str = "  stage_routing:\n    enabled: true\n";

    /// Loads `path`, asserts the load fails and every needle is in the message.
    fn stage_rejection(path: std::path::PathBuf, needles: &[&str]) {
        let msg = Config::from_yaml_file(&path)
            .expect_err("config must be rejected at load")
            .to_string();
        for n in needles {
            assert!(msg.contains(n), "error should contain `{n}`, got: {msg}");
        }
    }

    #[test]
    fn stage_routing_defaults_absent_and_off() {
        assert!(Config::default().params.stage_routing.is_none());
        assert!(!Config::default().stage_routing_on());
        let cfg = Config::from_yaml_file("examples/juniata/ddrs.yaml").expect("juniata loads");
        assert!(cfg.params.stage_routing.is_none());
        assert!(!cfg.stage_routing_on());
    }

    #[test]
    fn stage_routing_minimal_block_parses() {
        let path = stage_yaml("ddrs_sr_min.yaml", "", SR_ON, "");
        let cfg = Config::from_yaml_file(&path).expect("load");
        let s = cfg.params.stage_routing.as_ref().expect("block");
        assert!(s.enabled && cfg.stage_routing_on());
        assert_eq!((s.theta, s.theta_control, s.substeps), (1.0, 0.5, 1));
        assert_eq!(s.reaches, StageReaches::All);
        assert_eq!(s.downstream_boundary, DownstreamBoundary::NormalDepth);
        assert_eq!(s.boundary_comid, None);
        assert_eq!(s.geometry, StageGeometry::Head);
        assert_eq!(s.tidal_filter, TidalFilter::None);
    }

    #[test]
    fn stage_routing_boundary_comid_and_reaches_parse() {
        let path = stage_yaml(
            "ddrs_sr_comid.yaml",
            "",
            "  stage_routing:\n    enabled: true\n    boundary_comid: 73005067\n    reaches: [1, 2]\n",
            "",
        );
        let cfg = Config::from_yaml_file(&path).expect("load");
        let s = cfg.params.stage_routing.unwrap();
        assert_eq!(s.boundary_comid, Some(73005067));
        assert_eq!(s.reaches, StageReaches::Comids(vec![1, 2]));
    }

    #[test]
    fn stage_routing_rejects_cuda_graphs() {
        let p = format!("{SR_ON}  use_cuda_graphs: true\n  ddr_match: true\n");
        stage_rejection(stage_yaml("ddrs_sr_graphs.yaml", "", &p, ""), &["stage_routing", "use_cuda_graphs"]);
    }

    #[test]
    fn stage_routing_accepts_cuda_solver() {
        let p = format!("{SR_ON}  sparse_solver: cuda\n");
        let cfg = Config::from_yaml_file(&stage_yaml("ddrs_sr_solver.yaml", "", &p, "")).expect("cuda solver loads");
        assert_eq!(cfg.params.sparse_solver, SparseSolver::Cuda);
        assert!(cfg.stage_routing_on());
    }

    #[test]
    fn stage_routing_rejects_leakance() {
        let p = format!("{SR_ON}  use_leakance: true\n");
        stage_rejection(stage_yaml("ddrs_sr_leak.yaml", "", &p, ""), &["stage_routing", "use_leakance"]);
    }

    #[test]
    fn stage_routing_rejects_ddr_match() {
        let p = format!("{SR_ON}  ddr_match: true\n");
        stage_rejection(stage_yaml("ddrs_sr_ddr.yaml", "", &p, ""), &["stage_routing", "ddr_match"]);
    }

    #[test]
    fn stage_routing_rejects_subdivision_and_gridded() {
        let p = format!("{SR_ON}  subdivision:\n    enabled: true\n");
        stage_rejection(stage_yaml("ddrs_sr_sub.yaml", "", &p, ""), &["stage_routing", "subdivision"]);
        let path = write_yaml_with_data_sources(
            "ddrs_sr_grid.yaml",
            &format!(
                "data_sources:\n  attributes: /dev/null/attrs.nc\n  gridded_network: /dev/null/g.zarr\n  \
                 streamflow: /dev/null/sf.ic\n  observations: /dev/null/obs.ic\n  \
                 gages: /dev/null/gages.csv\nparams:\n{SR_ON}"
            ),
        );
        stage_rejection(path, &["stage_routing", "gridded_network"]);
    }

    #[test]
    fn stage_routing_rejects_learned_release() {
        let p = format!("{SR_ON}  use_reservoirs: true\n  reservoir_release: learned\n");
        let path = stage_yaml(
            "ddrs_sr_learned.yaml",
            "  reservoirs: /dev/null/r.csv\n",
            &p,
            &format!("{KAN_HEAD_BLOCK}{RELEASE_HEAD_BLOCK}"),
        );
        stage_rejection(path, &["stage_routing", "reservoir_release: learned"]);
    }

    #[test]
    fn stage_routing_rejects_bad_theta_and_substeps() {
        let bad = |name: &str, body: &str, key: &str| {
            let p = format!("  stage_routing:\n    enabled: true\n{body}");
            stage_rejection(stage_yaml(name, "", &p, ""), &["stage_routing", key]);
        };
        bad("ddrs_sr_t04.yaml", "    theta: 0.4\n", "`theta`");
        bad("ddrs_sr_t15.yaml", "    theta: 1.5\n", "`theta`");
        bad("ddrs_sr_c0.yaml", "    theta_control: 0.0\n", "theta_control");
        bad("ddrs_sr_c15.yaml", "    theta_control: 1.5\n", "theta_control");
        bad("ddrs_sr_s0.yaml", "    substeps: 0\n", "substeps");
    }

    #[test]
    fn stage_routing_prescribed_stage_needs_boundary_source() {
        let p = "  stage_routing:\n    enabled: true\n    downstream_boundary: prescribed_stage\n    boundary_comid: 7\n";
        stage_rejection(
            stage_yaml("ddrs_sr_pres_no.yaml", "", p, ""),
            &["prescribed_stage", "data_sources.stage_boundary"],
        );
        let ds = "  stage_boundary: /dev/null/stage.csv\n";
        Config::from_yaml_file(stage_yaml("ddrs_sr_pres_ok.yaml", ds, p, "")).expect("both set loads");
        stage_rejection(
            stage_yaml("ddrs_sr_pres_conv.yaml", ds, SR_ON, ""),
            &["data_sources.stage_boundary", "normal_depth"],
        );
    }

    #[test]
    fn stage_routing_prescribed_stage_needs_boundary_comid() {
        let ds = "  stage_boundary: /dev/null/stage.csv\n";
        let no = "  stage_routing:\n    enabled: true\n    downstream_boundary: prescribed_stage\n";
        stage_rejection(
            stage_yaml("ddrs_sr_pres_nocomid.yaml", ds, no, ""),
            &["prescribed_stage", "boundary_comid"],
        );
        let yes = format!("{no}    boundary_comid: 7\n");
        Config::from_yaml_file(stage_yaml("ddrs_sr_pres_comid.yaml", ds, &yes, "")).expect("comid set loads");
    }

    #[test]
    fn stage_routing_table_geometry_needs_source() {
        let ds = "  channel_geometry: /dev/null/geom.csv\n";
        for g in ["table", "mixed"] {
            let p = format!("  stage_routing:\n    enabled: true\n    geometry: {g}\n");
            stage_rejection(
                stage_yaml(&format!("ddrs_sr_geom_no_{g}.yaml"), "", &p, ""),
                &[&format!("geometry: {g}"), "data_sources.channel_geometry"],
            );
            Config::from_yaml_file(stage_yaml(&format!("ddrs_sr_geom_ok_{g}.yaml"), ds, &p, ""))
                .expect("both set loads");
        }
        stage_rejection(
            stage_yaml("ddrs_sr_geom_conv.yaml", ds, SR_ON, ""),
            &["data_sources.channel_geometry", "head"],
        );
    }

    #[test]
    fn stage_routing_godin_needs_the_block() {
        let p = "  stage_routing:\n    enabled: false\n    tidal_filter: godin\n";
        stage_rejection(
            stage_yaml("ddrs_sr_godin_false.yaml", "", p, ""),
            &["stage_routing", "tidal_filter", "enabled"],
        );
        let p = format!("{SR_ON}    tidal_filter: godin\n");
        let cfg = Config::from_yaml_file(stage_yaml("ddrs_sr_godin_true.yaml", "", &p, ""))
            .expect("godin with the block on loads");
        assert_eq!(cfg.params.stage_routing.unwrap().tidal_filter, TidalFilter::Godin);
    }

    #[test]
    fn stage_routing_rejects_empty_reaches() {
        let p = "  stage_routing:\n    enabled: true\n    reaches: []\n";
        stage_rejection(stage_yaml("ddrs_sr_empty.yaml", "", p, ""), &["stage_routing", "reaches"]);
    }

    #[test]
    fn stage_routing_rejects_stage_roughness_and_learned_gamma() {
        let p = format!("{SR_ON}  stage_roughness:\n    gamma: 0.1\n    d_ref: 1.0\n");
        stage_rejection(stage_yaml("ddrs_sr_rough.yaml", "", &p, ""), &["stage_routing", "stage_roughness"]);
        let kan = "kan_head:\n  hidden_size: 4\n  num_hidden_layers: 1\n  \
                   input_var_names: [aridity]\n  learnable_parameters: [n, q_spatial, gamma]\n";
        stage_rejection(stage_yaml("ddrs_sr_gamma.yaml", "", SR_ON, kan), &["stage_routing", "gamma"]);
    }

    #[test]
    fn stage_routing_rejects_dam_row_variants() {
        for (key, val) in [
            ("reservoir_dam_row", "additive"),
            ("reservoir_flood_pool", "true"),
            ("reservoir_dam_floor", "carry"),
        ] {
            let p = format!("{SR_ON}  use_reservoirs: true\n  {key}: {val}\n");
            let path = stage_yaml(
                &format!("ddrs_sr_{key}.yaml"),
                "  reservoirs: /dev/null/r.csv\n",
                &p,
                "",
            );
            stage_rejection(path, &["stage_routing", key]);
        }
    }

    #[test]
    fn stage_routing_rejects_state_cache() {
        let exp = "experiment:\n  batch_size: 1\n  start_time: 1981/10/01\n  end_time: 1981/10/10\n  \
                   epochs: 1\n  warmup: 1\n  state_cache: /dev/null/sc.nc\n";
        stage_rejection(stage_yaml("ddrs_sr_cache.yaml", "", SR_ON, exp), &["stage_routing", "state_cache"]);
    }

    #[test]
    fn stage_routing_rejects_slope_eps() {
        let p = "  stage_routing:\n    enabled: true\n    slope_eps: 0.001\n";
        stage_rejection(stage_yaml("ddrs_sr_eps.yaml", "", p, ""), &["slope_eps"]);
    }

    #[test]
    fn stage_routing_allows_fixed_reservoir_table() {
        let p = format!("{SR_ON}  use_reservoirs: true\n");
        let path = stage_yaml("ddrs_sr_fixed_res.yaml", "  reservoirs: /dev/null/r.csv\n", &p, "");
        Config::from_yaml_file(&path).expect("fixed table with stage routing loads");
    }
}
