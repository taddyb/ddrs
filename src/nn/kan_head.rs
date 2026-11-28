//! KAN-based routing-parameter head.
//!
//! Matches DDR-Python's `~/projects/ddr/src/ddr/nn/kan.py` architecture exactly:
//! a `Linear(F, H)` input projection feeds a stack of `rskan::KanLayer(H, H)`
//! blocks (no inter-block ReLU — see migration spec §8.2), followed by
//! `Linear(H, P) → Sigmoid` and a per-parameter HashMap split. Replaces the
//! prior MLP placeholder.
//!
//! - Input: `Tensor<B, 2>` of shape `[N, F]` (N = num reaches, F = num attributes).
//! - Architecture:
//!   `Linear(F, H) → KanLayer(H, H) × num_hidden_layers → Linear(H, P) → Sigmoid`
//! - Output: `HashMap<String, Tensor<B, 1>>` of length `P`, with `output[key].shape == [N]`,
//!   keyed by the entries of `learnable_parameters` in order.
//!
//! Init recipe (matches DDR `kan.py:45-48` element-for-element, with
//! `StdRng`-based sampling instead of PyTorch global MT — see C4):
//! - input Linear weight:  Kaiming-normal, `std = sqrt(2)/sqrt(F)`.
//! - output Linear weight: Xavier-normal, `std = 0.1 * sqrt(2/(H+P))`.
//! - both biases:          zero.
//! - hidden KanLayers:     `rskan::KanLayerConfig::new(H, H, seed)` with
//!                         `num=grid`, `k=k`, `noise_scale=0.3`. Same
//!                         `seed` for every inner KanLayer.
//! See `src/nn/init.rs` for the actual sampling code.
//!
//! Defaults (`hidden_size=21`, `num_hidden_layers=2`, `grid=5`, `k=3`) match
//! `config/merit_training.yaml`.

use std::collections::HashMap;

use burn::config::Config;
use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::activation::sigmoid;
use burn::tensor::{backend::Backend, Tensor};
use rand::SeedableRng;
use rskan::{KanLayer, KanLayerConfig};

use crate::nn::disagg_head::{DisaggHead, DisaggHeadConfig};

#[cfg(feature = "fixtures")]
use burn::module::Param;
#[cfg(feature = "fixtures")]
use burn::tensor::TensorData;

/// Xavier gain applied to the output layer (matches DDR `kan.py:46`).
const XAVIER_GAIN_OUTPUT: f64 = 0.1;
/// pykan MultKAN default; matches DDR's `KAN([H, H], ...)` noise_scale default.
const KAN_NOISE_SCALE: f64 = 0.3;
/// Seed offset between parameter-group trunks. Arbitrary large odd number;
/// group 0 keeps `seed` unchanged so a one-group config is bit-identical to
/// the shared head.
const GROUP_SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;

/// Configuration for the KAN head.
#[derive(Config, Debug)]
pub struct KanHeadConfig {
    /// Names of input attributes. The head only uses the length to size the
    /// input layer; names are stored for traceability and to mirror the DDR
    /// `kan` constructor signature.
    pub input_var_names: Vec<String>,
    /// Names of output parameters, e.g. `["n", "q_spatial", "p_spatial"]`.
    /// The forward pass returns a `HashMap` keyed by these names.
    pub learnable_parameters: Vec<String>,
    /// Seed for KanLayer initialization. REQUIRED — no default. Passed to
    /// **every** inner KanLayer (DDR-Python quirk: same seed all blocks,
    /// `kan.py:24-34`).
    pub seed: u64,

    /// Optional partition of `learnable_parameters` into independently
    /// parameterized trunks. Empty (the default) = one shared trunk feeding
    /// every output, which is the historical architecture and is preserved
    /// byte-for-byte.
    ///
    /// When non-empty the groups must partition `learnable_parameters`
    /// exactly (every name once, no extras). Each group gets its own
    /// `Linear(F, H) -> KanLayer(H, H) x num_hidden_layers -> Linear(H, P_g)`,
    /// so no weight is shared between groups and the outputs of one group
    /// cannot be an affine relabelling of another group's latent direction.
    ///
    /// Group 0 is seeded with `seed` (so a single group reproduces the shared
    /// head exactly); group `i > 0` with `seed + i * GROUP_SEED_STRIDE`.
    #[config(default = "Vec::new()")]
    pub parameter_groups: Vec<Vec<String>>,

    /// Replace the `Linear(F, H)` input projection with a `KanLayer(F, H)`.
    ///
    /// `false` (default) is the DDR-parity architecture. `true` makes the
    /// first layer a true Kolmogorov-Arnold layer: each raw attribute gets
    /// its own learned univariate spline per edge instead of being linearly
    /// mixed before any nonlinearity is applied.
    ///
    /// Breaks DDR `kan.py` parity by construction — an experiment arm, not a
    /// default. The dead `Linear(F, H)` is still allocated so the record
    /// layout stays additive; it receives no gradient.
    #[config(default = false)]
    pub input_layer_kan: bool,

    /// Replace the `Linear(H, P)` read-out with a `KanLayer(H, P)`.
    ///
    /// `false` (default) is the DDR-parity architecture, under which every
    /// output is an affine functional of one shared latent `h`:
    /// `logit(param_j) = w_j · h + b_j`. When the informative part of `h` is
    /// effectively one direction, any two outputs are then *exactly* affinely
    /// related — the mechanism measured in
    /// `research/findings/2026-09-08-landscape-hypothesis-tests-findings.md` §31
    /// (`logit(q) = 3.979 · logit(n) + 2.752`, R² = 0.987).
    ///
    /// `true` gives every output its own spline coefficients on every edge
    /// (`y[o] = Σ_i sb[i,o]·SiLU(h[i]) + sp[i,o]·spline_{i,o}(h[i])`), so two
    /// outputs reading the same `h` are no longer forced into an affine
    /// relationship. Also breaks DDR parity.
    #[config(default = false)]
    pub output_layer_kan: bool,

    /// B-spline grid range for the *boundary* KanLayers only (the optional
    /// KAN input embedding and KAN read-out). Inner trunk KanLayers keep
    /// rskan's `[-1, 1]` default for DDR parity.
    ///
    /// Widened from `[-1, 1]` because the boundary layers see z-scored
    /// attributes (roughly ±4) and unnormalised trunk activations. Outside
    /// the grid the spline term flattens and only the `scale_base · SiLU`
    /// path survives, which is affine-in-SiLU(h) and would quietly reinstate
    /// the very coupling `output_layer_kan` exists to remove.
    #[config(default = "[-3.0, 3.0]")]
    pub kan_grid_range: [f64; 2],

    /// Hidden layer width. `21` per `config/merit_training.yaml`.
    #[config(default = 21)]
    pub hidden_size: usize,
    /// Number of `KanLayer(H, H)` blocks between input and output. `2`
    /// per `config/merit_training.yaml`.
    #[config(default = 2)]
    pub num_hidden_layers: usize,
    /// B-spline grid intervals (`num` in pykan). pykan MultKAN default = 3;
    /// `config/merit_training.yaml` overrides to 5 to match DDR.
    #[config(default = 5)]
    pub grid: usize,
    /// B-spline order. `3` per cubic-spline default.
    #[config(default = 3)]
    pub k: usize,

    /// Attach a learnable mass-preserving daily→hourly disaggregation head
    /// (replaces flat `repeat-24` for the forcing). Off by default → the head
    /// is exactly the prior KAN-only head (parity preserved). When enabled,
    /// the head consumes `(daily Q', that day's 24h precip)` only — requires
    /// a precip store wired into the dataset (`data_sources.aorc_precip`).
    #[config(default = false)]
    pub disagg_enabled: bool,
    /// Hidden width of the disaggregation KAN (only used when enabled).
    #[config(default = 16)]
    pub disagg_hidden_size: usize,
    /// Number of `KanLayer(H, H)` blocks in the disaggregation head.
    #[config(default = 1)]
    pub disagg_num_hidden_layers: usize,
    /// B-spline grid intervals for the disaggregation head's KAN layers.
    #[config(default = 3)]
    pub disagg_grid: usize,
    /// B-spline order for the disaggregation head's KAN layers.
    #[config(default = 3)]
    pub disagg_k: usize,
    /// Day-boundary shape-continuity blend factor (see `disagg_head.rs`).
    /// Only used when `disagg_chunk_days <= 1`.
    #[config(default = 0.0)]
    pub disagg_boundary_blend: f32,
    /// Mass-balance chunk size, in days (see `DisaggHeadConfig::chunk_days`
    /// doc in `disagg_head.rs`). `1` (default) is byte-identical to every
    /// checkpoint trained before this field existed.
    #[config(default = 1)]
    pub disagg_chunk_days: usize,
}

impl KanHeadConfig {
    /// Resolve `parameter_groups` into the concrete partition this head will
    /// build, validating that it covers `learnable_parameters` exactly.
    ///
    /// Empty `parameter_groups` (the default) yields a single group holding
    /// every parameter in config order — the historical shared trunk.
    fn resolved_groups(&self) -> Vec<Vec<String>> {
        if self.parameter_groups.is_empty() {
            return vec![self.learnable_parameters.clone()];
        }
        let flat: Vec<&String> = self.parameter_groups.iter().flatten().collect();
        let mut seen = std::collections::HashSet::new();
        for name in &flat {
            assert!(
                seen.insert((*name).clone()),
                "kan_head.parameter_groups: `{name}` appears in more than one group"
            );
            assert!(
                self.learnable_parameters.contains(name),
                "kan_head.parameter_groups: `{name}` is not in learnable_parameters"
            );
        }
        for name in &self.learnable_parameters {
            assert!(
                seen.contains(name),
                "kan_head.parameter_groups: `{name}` is in learnable_parameters \
                 but not assigned to any group"
            );
        }
        assert!(
            self.parameter_groups.iter().all(|g| !g.is_empty()),
            "kan_head.parameter_groups: groups must be non-empty"
        );
        self.parameter_groups.clone()
    }

    /// Build one independent trunk emitting `p` outputs, seeded with `seed`.
    ///
    /// With `input_layer_kan` / `output_layer_kan` both false and
    /// `seed == self.seed` this is bit-identical to the pre-2026-09-11 head:
    /// the same single `StdRng` draws the input Kaiming weight then the output
    /// Xavier weight, in that order.
    fn init_trunk<B: Backend>(&self, p: usize, seed: u64, device: &B::Device) -> Trunk<B> {
        let f = self.input_var_names.len();
        let h = self.hidden_size;

        // Single StdRng controls both Linears so their bytes are reproducible
        // at fixed `seed`. The inner KanLayers each get the same `seed`
        // directly (rskan reseeds internally) — they do NOT consume from this
        // RNG. The Linears are built even when their KAN replacements are
        // active: they then carry no gradient, but keeping them unconditional
        // keeps the record layout additive and the RNG stream stable.
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

        let input_weight = crate::nn::init::sample_kaiming_normal_relu(&mut rng, f, h);
        let output_weight =
            crate::nn::init::sample_xavier_normal(&mut rng, h, p, XAVIER_GAIN_OUTPUT as f32);

        let input = burn::nn::Linear {
            weight: crate::nn::init::to_param_weight::<B>(input_weight, device),
            bias: Some(crate::nn::init::zero_bias_tensor::<B>(h, device)),
        };
        let output = burn::nn::Linear {
            weight: crate::nn::init::to_param_weight::<B>(output_weight, device),
            bias: Some(crate::nn::init::zero_bias_tensor::<B>(p, device)),
        };

        // DDR-Python quirk: same `seed` passed to every inner `KAN([H, H])`
        // constructor. See migration spec §8.3.
        let hidden: Vec<KanLayer<B>> = (0..self.num_hidden_layers)
            .map(|_| {
                KanLayerConfig::new(h, h, seed)
                    .with_num(self.grid)
                    .with_k(self.k)
                    .with_noise_scale(KAN_NOISE_SCALE)
                    .init(device)
            })
            .collect();

        // Boundary KanLayers get the widened grid range — see
        // `KanHeadConfig::kan_grid_range`.
        let boundary = |i: usize, o: usize| {
            KanLayerConfig::new(i, o, seed)
                .with_num(self.grid)
                .with_k(self.k)
                .with_noise_scale(KAN_NOISE_SCALE)
                .with_grid_range(self.kan_grid_range)
                .init::<B>(device)
        };
        let input_kan = self.input_layer_kan.then(|| boundary(f, h));
        let output_kan = self.output_layer_kan.then(|| boundary(h, p));

        Trunk {
            input,
            hidden,
            output,
            input_kan,
            output_kan,
        }
    }

    /// Build the KAN head, initializing parameters per the DDR `kan.py` recipe
    /// using a project-controlled `StdRng` seeded from `self.seed`. See
    /// `src/nn/init.rs` for the sampling formulas.
    ///
    /// The same `self.seed` is also passed to every inner `KanLayer` — see
    /// the module-level docstring for why.
    pub fn init<B: Backend>(&self, device: &B::Device) -> KanHead<B> {
        assert!(
            !self.input_var_names.is_empty(),
            "input_var_names must be non-empty"
        );
        assert!(
            !self.learnable_parameters.is_empty(),
            "learnable_parameters must be non-empty"
        );

        let groups = self.resolved_groups();

        // Group 0 keeps `self.seed` so a one-group config reproduces the
        // shared head exactly; later groups are offset so their trunks are
        // independent rather than identical copies.
        let trunk0 = self.init_trunk::<B>(groups[0].len(), self.seed, device);
        let extra: Vec<Trunk<B>> = groups[1..]
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let seed = self
                    .seed
                    .wrapping_add((i as u64 + 1).wrapping_mul(GROUP_SEED_STRIDE));
                self.init_trunk::<B>(g.len(), seed, device)
            })
            .collect();

        // Optional disaggregation head: (daily Q', that day's 24h precip) ->
        // 24 hourly values. Independent of the routing KAN's attribute input.
        let disagg = if self.disagg_enabled {
            Some(
                DisaggHeadConfig::new(self.seed)
                    .with_hidden_size(self.disagg_hidden_size)
                    .with_num_hidden_layers(self.disagg_num_hidden_layers)
                    .with_grid(self.disagg_grid)
                    .with_k(self.disagg_k)
                    .with_boundary_blend(self.disagg_boundary_blend)
                    .with_chunk_days(self.disagg_chunk_days)
                    .init::<B>(device),
            )
        } else {
            None
        };

        KanHead {
            input: trunk0.input,
            hidden: trunk0.hidden,
            output: trunk0.output,
            // Column order follows the group partition, so the HashMap split
            // in `forward` stays a straight index walk.
            learnable_parameters: groups.concat(),
            disagg,
            input_kan: trunk0.input_kan,
            output_kan: trunk0.output_kan,
            extra,
        }
    }
}

/// One independent parameter-group trunk:
/// `(Linear | KanLayer)(F, H) -> KanLayer(H, H) x num_hidden_layers ->
/// (Linear | KanLayer)(H, P_g)`.
///
/// Group 0's fields are held flat on [`KanHead`] rather than in a `Trunk`, so
/// that checkpoints written before parameter groups existed still load.
#[derive(Module, Debug)]
pub struct Trunk<B: Backend> {
    pub input: Linear<B>,
    pub hidden: Vec<KanLayer<B>>,
    pub output: Linear<B>,
    /// `Some` replaces `input` with a true KAN embedding layer.
    pub input_kan: Option<KanLayer<B>>,
    /// `Some` replaces `output` with a KAN read-out.
    pub output_kan: Option<KanLayer<B>>,
}

/// Forward one trunk: attributes `[N, F]` -> pre-sigmoid logits `[N, P_g]`.
fn trunk_forward<B: Backend>(
    input: &Linear<B>,
    input_kan: &Option<KanLayer<B>>,
    hidden: &[KanLayer<B>],
    output: &Linear<B>,
    output_kan: &Option<KanLayer<B>>,
    inputs: Tensor<B, 2>,
) -> Tensor<B, 2> {
    let mut x = match input_kan {
        Some(k) => k.forward(inputs),
        None => input.forward(inputs),
    };
    for layer in hidden {
        x = layer.forward(x);
    }
    match output_kan {
        Some(k) => k.forward(x),
        None => output.forward(x),
    }
}

impl<B: Backend> Trunk<B> {
    fn forward(&self, inputs: Tensor<B, 2>) -> Tensor<B, 2> {
        trunk_forward(
            &self.input,
            &self.input_kan,
            &self.hidden,
            &self.output,
            &self.output_kan,
            inputs,
        )
    }
}

/// KAN-based head producing routing parameters from per-reach attributes.
#[derive(Module, Debug)]
pub struct KanHead<B: Backend> {
    pub input: Linear<B>,
    pub hidden: Vec<KanLayer<B>>,
    pub output: Linear<B>,
    /// Names of output parameters in column order — used to build the output
    /// HashMap. Carried as state so the head round-trips through a record
    /// without requiring callers to re-supply the keys. When
    /// `kan_head.parameter_groups` is set this is the group concatenation,
    /// not the raw config order.
    ///
    /// `pub(crate)` so the legacy-record upgrade path in
    /// `training::checkpoint` can carry it across with struct-update syntax.
    pub(crate) learnable_parameters: Vec<String>,
    /// Optional learnable daily->hourly forcing disaggregation (None = flat
    /// `repeat-24`). Trained/checkpointed/loaded with the rest of the head.
    pub disagg: Option<DisaggHead<B>>,
    /// `Some` replaces `input` with a true KAN embedding layer (group 0).
    pub input_kan: Option<KanLayer<B>>,
    /// `Some` replaces `output` with a KAN read-out (group 0).
    pub output_kan: Option<KanLayer<B>>,
    /// Trunks for parameter groups 1.., empty for the shared-trunk head.
    pub extra: Vec<Trunk<B>>,
}

impl<B: Backend> KanHead<B> {
    /// Forward pass.
    ///
    /// Mirrors `kan.forward` in DDR (`nn/kan.py:50-62`): chains the input
    /// `Linear`, the KAN blocks (each block applies SiLU+spline edge
    /// activations internally), then the output `Linear` and a sigmoid;
    /// transposes to `[P, N]` and splits row-by-row into the
    /// `learnable_parameters` slots of the returned HashMap.
    ///
    /// **No inter-block ReLU**, matching DDR's `kan.py:53` direct chaining
    /// of `KAN([H, H])` modules.
    ///
    /// With extra parameter-group trunks the groups are forwarded
    /// independently and their logits concatenated in group order, which is
    /// the order `learnable_parameters` already carries.
    pub fn forward(&self, inputs: Tensor<B, 2>) -> HashMap<String, Tensor<B, 1>> {
        let logits0 = trunk_forward(
            &self.input,
            &self.input_kan,
            &self.hidden,
            &self.output,
            &self.output_kan,
            inputs.clone(),
        );
        // Skip the concat entirely in the single-trunk case: `Tensor::cat` of
        // one tensor should be a no-op, but not going through it at all is a
        // stronger guarantee that the historical path is untouched.
        let logits = if self.extra.is_empty() {
            logits0
        } else {
            let mut parts = Vec::with_capacity(self.extra.len() + 1);
            parts.push(logits0);
            for t in &self.extra {
                parts.push(t.forward(inputs.clone()));
            }
            Tensor::cat(parts, 1)
        };
        let probs = sigmoid(logits); // [N, P] in (0, 1)

        let dims = probs.dims();
        let n = dims[0];
        let p = dims[1];
        debug_assert_eq!(
            p,
            self.learnable_parameters.len(),
            "output width {} does not match learnable_parameters.len() {}",
            p,
            self.learnable_parameters.len()
        );

        let transposed: Tensor<B, 2> = probs.swap_dims(0, 1); // [P, N]
        let mut out = HashMap::with_capacity(p);
        for (idx, key) in self.learnable_parameters.iter().enumerate() {
            let row: Tensor<B, 1> = transposed
                .clone()
                .slice([idx..idx + 1, 0..n])
                .reshape([n]);
            out.insert(key.clone(), row);
        }
        out
    }

    /// Run `forward` in IEEE-754 f32 without TF32 tensor-core downcast.
    ///
    /// `cubek-matmul` silently downcasts f32 matmuls to TF32 (10-bit mantissa)
    /// on CUDA Tensor Cores, shifting `n` by up to `3.7e-3` relative to
    /// CPU/DDR. Calls `self.forward` directly on `NdArray<f32>`; on other
    /// backends it mirrors weights and inputs to `NdArray<f32>` in full f32
    /// and uploads each `[N]` output back to the input device.
    pub fn forward_ieee_f32(&self, inputs: Tensor<B, 2>) -> HashMap<String, Tensor<B, 1>> {
        type CpuB = burn::backend::NdArray<f32>;
        if std::any::TypeId::of::<B>() == std::any::TypeId::of::<CpuB>() {
            return self.forward(inputs);
        }

        let out_device = inputs.device();
        let cpu_dev = <CpuB as burn::tensor::backend::BackendTypes>::Device::default();

        let to_cpu_2 = |t: Tensor<B, 2>| -> Tensor<CpuB, 2> {
            Tensor::<CpuB, 2>::from_data(t.into_data(), &cpu_dev)
        };
        let to_cpu_3 = |t: Tensor<B, 3>| -> Tensor<CpuB, 3> {
            Tensor::<CpuB, 3>::from_data(t.into_data(), &cpu_dev)
        };
        let to_cpu_1 = |t: Tensor<B, 1>| -> Tensor<CpuB, 1> {
            Tensor::<CpuB, 1>::from_data(t.into_data(), &cpu_dev)
        };

        let mirror_linear = |lin: &Linear<B>| -> Linear<CpuB> {
            Linear {
                weight: burn::module::Param::from_tensor(to_cpu_2(lin.weight.val())),
                bias: lin
                    .bias
                    .as_ref()
                    .map(|b| burn::module::Param::from_tensor(to_cpu_1(b.val()))),
            }
        };

        let mirror_kan = |kl: &KanLayer<B>| -> KanLayer<CpuB> {
            KanLayer {
                grid: burn::module::Param::from_tensor(to_cpu_2(kl.grid.val())),
                coef: burn::module::Param::from_tensor(to_cpu_3(kl.coef.val())),
                scale_base: burn::module::Param::from_tensor(to_cpu_2(kl.scale_base.val())),
                scale_sp: burn::module::Param::from_tensor(to_cpu_2(kl.scale_sp.val())),
                mask: burn::module::Param::from_tensor(to_cpu_2(kl.mask.val())),
                k: kl.k,
            }
        };

        let mirror_trunk = |tr: &Trunk<B>| -> Trunk<CpuB> {
            Trunk {
                input: mirror_linear(&tr.input),
                hidden: tr.hidden.iter().map(mirror_kan).collect(),
                output: mirror_linear(&tr.output),
                input_kan: tr.input_kan.as_ref().map(mirror_kan),
                output_kan: tr.output_kan.as_ref().map(mirror_kan),
            }
        };

        let cpu_head: KanHead<CpuB> = KanHead {
            input: mirror_linear(&self.input),
            hidden: self.hidden.iter().map(mirror_kan).collect(),
            output: mirror_linear(&self.output),
            learnable_parameters: self.learnable_parameters.clone(),
            disagg: None,
            input_kan: self.input_kan.as_ref().map(mirror_kan),
            output_kan: self.output_kan.as_ref().map(mirror_kan),
            extra: self.extra.iter().map(mirror_trunk).collect(),
        };

        let cpu_inputs = to_cpu_2(inputs);
        let cpu_out = cpu_head.forward(cpu_inputs);

        cpu_out
            .into_iter()
            .map(|(k, v)| (k, Tensor::<B, 1>::from_data(v.into_data(), &out_device)))
            .collect()
    }

    /// Trunk activations `h` for group 0: attributes `[N, F]` -> `[N, H]`,
    /// i.e. everything up to but excluding the read-out layer.
    ///
    /// Exposed for the head-architecture diagnostics (§31): the collapse
    /// question is about the rank of `h` and how the read-out reads it.
    pub fn trunk_activations(&self, inputs: Tensor<B, 2>) -> Tensor<B, 2> {
        let mut x = match &self.input_kan {
            Some(k) => k.forward(inputs),
            None => self.input.forward(inputs),
        };
        for layer in &self.hidden {
            x = layer.forward(x);
        }
        x
    }

    /// Names of output parameters in column order. Useful for tests + callers
    /// that need to iterate consistently.
    pub fn learnable_parameters(&self) -> &[String] {
        &self.learnable_parameters
    }
}

#[cfg(feature = "fixtures")]
mod fixture {
    use super::*;
    use ndarray::{Array1, Array2, Array3};
    use ndarray_npy::NpzReader;
    use std::fs::File;
    use std::io;
    use std::path::Path;

    fn err_other(msg: impl Into<String>) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, msg.into())
    }

    /// Build a `Linear<B>` from DDR-layout weight `[out, in]` and bias `[out]`.
    ///
    /// DDR (PyTorch) stores weight as `[out_features, in_features]`. Burn stores
    /// it as `[in_features, out_features]`. Transpose before wrapping.
    fn linear_from_parts<B: Backend>(
        weight_oi: Array2<f32>, // DDR-side shape [out, in]
        bias: Array1<f32>,
        device: &B::Device,
    ) -> Linear<B> {
        // Transpose to burn's [in, out] layout. `reversed_axes()` returns a
        // non-contiguous view; `to_param_weight` materialises a row-major copy
        // via `as_standard_layout()`.
        let weight_io: Array2<f32> = weight_oi.reversed_axes();
        let weight_param = crate::nn::init::to_param_weight::<B>(weight_io, device);

        let bias_dim = bias.shape()[0];
        let b_data = TensorData::new(bias.to_vec(), [bias_dim]);
        let bias_param = Param::from_tensor(Tensor::from_data(b_data, device));

        Linear {
            weight: weight_param,
            bias: Some(bias_param),
        }
    }

    impl<B: Backend> KanHead<B> {
        /// Build a `KanHead` from a `.npz` fixture (Python-side dump). All
        /// initializers are bypassed — every tensor is loaded byte-for-byte
        /// from the fixture file, with weight matrices transposed from DDR's
        /// `[out, in]` (PyTorch) to burn's `[in, out]` layout.
        ///
        /// Enables bitwise forward + backward parity assertions vs DDR-Python
        /// in Tasks 9 + 10.
        pub fn from_npz(
            path: &Path,
            device: &B::Device,
            cfg: &KanHeadConfig,
        ) -> io::Result<Self> {
            let file = File::open(path)?;
            let mut npz = NpzReader::new(file).map_err(|e| err_other(e.to_string()))?;

            let read_dyn = |npz: &mut NpzReader<File>, k: &str| -> io::Result<ndarray::ArrayD<f32>> {
                let arr: ndarray::ArrayD<f32> = npz
                    .by_name(k)
                    .map_err(|e| err_other(format!("read {k}: {e}")))?;
                Ok(arr)
            };
            let read_2 = |npz: &mut NpzReader<File>, k: &str| -> io::Result<Array2<f32>> {
                read_dyn(npz, k).and_then(|a| {
                    a.into_dimensionality::<ndarray::Ix2>()
                        .map_err(|e| err_other(format!("{k}: not 2D: {e}")))
                })
            };
            let read_1 = |npz: &mut NpzReader<File>, k: &str| -> io::Result<Array1<f32>> {
                read_dyn(npz, k).and_then(|a| {
                    a.into_dimensionality::<ndarray::Ix1>()
                        .map_err(|e| err_other(format!("{k}: not 1D: {e}")))
                })
            };
            let read_3 = |npz: &mut NpzReader<File>, k: &str| -> io::Result<Array3<f32>> {
                read_dyn(npz, k).and_then(|a| {
                    a.into_dimensionality::<ndarray::Ix3>()
                        .map_err(|e| err_other(format!("{k}: not 3D: {e}")))
                })
            };

            let input = linear_from_parts::<B>(
                read_2(&mut npz, "input_weight")?,
                read_1(&mut npz, "input_bias")?,
                device,
            );
            let output = linear_from_parts::<B>(
                read_2(&mut npz, "output_weight")?,
                read_1(&mut npz, "output_bias")?,
                device,
            );

            let mut hidden = Vec::with_capacity(cfg.num_hidden_layers);
            for b in 0..cfg.num_hidden_layers {
                let grid = read_2(&mut npz, &format!("block_{b}_grid"))?;
                let coef = read_3(&mut npz, &format!("block_{b}_coef"))?;
                let scale_base = read_2(&mut npz, &format!("block_{b}_scale_base"))?;
                let scale_sp = read_2(&mut npz, &format!("block_{b}_scale_sp"))?;
                let mask = read_2(&mut npz, &format!("block_{b}_mask"))?;

                let to_t2 = |a: Array2<f32>| {
                    let (r, c) = (a.shape()[0], a.shape()[1]);
                    let vec = a.as_standard_layout().to_owned().into_raw_vec_and_offset().0;
                    Tensor::<B, 2>::from_data(TensorData::new(vec, [r, c]), device)
                };
                let to_t3 = |a: Array3<f32>| {
                    let (d0, d1, d2) = (a.shape()[0], a.shape()[1], a.shape()[2]);
                    let vec = a.as_standard_layout().to_owned().into_raw_vec_and_offset().0;
                    Tensor::<B, 3>::from_data(TensorData::new(vec, [d0, d1, d2]), device)
                };

                let layer = KanLayerConfig::new(cfg.hidden_size, cfg.hidden_size, cfg.seed)
                    .with_num(cfg.grid)
                    .with_k(cfg.k)
                    .with_noise_scale(KAN_NOISE_SCALE)
                    .init_from_parts::<B>(
                        device,
                        to_t2(grid),
                        to_t3(coef),
                        to_t2(scale_base),
                        to_t2(scale_sp),
                        to_t2(mask),
                    );
                hidden.push(layer);
            }

            Ok(KanHead {
                input,
                hidden,
                output,
                learnable_parameters: cfg.learnable_parameters.clone(),
                disagg: None,
                // The DDR fixture is the shared-trunk, all-Linear head by
                // construction — parity is defined against that architecture.
                input_kan: None,
                output_kan: None,
                extra: Vec::new(),
            })
        }
    }
}
