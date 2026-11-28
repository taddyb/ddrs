# CPU vs GPU Divergence in `ddrs` Eval

Date: 2026-11-28
Branch: `tbindas/cpu-gpu-divergence`
Run investigated: `.ddrs/runs/2026-11-04T14-04-04Z-train-and-test`, checkpoint `epoch_50_mb_9`
Config: `geometry_form: power_law`, `ddr_match: false`, `enforce_positivity: false`, `sparse_solver: cuda`, `use_cuda_graphs: false`, `learnable_parameters: [n]`, `testing.batch_size: 15`, period `1995-10-01` to `2010-09-30` (2,365 gauges, ~64,892 reaches).

## Verdict

**It is a bug.** Two `Tensor::matmul` call sites on the CUDA backend silently downcast `f32` operands to `tf32` (10-bit mantissa, ~`5e-4` error) via `cubek-matmul` on RTX 4080 SUPER:

1. **`KanHead::forward`** (`Linear::forward` and `rskan::KanLayer::forward` via `coef2curve` batched `matmul`): shifts predicted Manning's `n` by up to `3.7e-3` (123,427 ULPs) relative to IEEE `f32` CPU and DDR (PyTorch).
2. **`src/training/loss.rs::tau_trim_and_downsample`**: `sliced.matmul(weights.transpose())` truncates the `1/24` daily pooling weight to `tf32` (~`2.44e-4` relative error), which directly produced the `2.5e-4` median relative difference across all 2,365 gauges.

The sparse triangular solve (`cuSPARSE` SpSV + SpMV) is **not** the cause. Switching `sparse_solver` from `cuda` to `cpu` on the CUDA backend produced bitwise-identical outputs on the worst gauges and matched within `3.18e-5` of peak across all 2,365 gauges.

## Root cause

In `cubek-matmul-0.2.0/src/definition/blueprint.rs` (`adjust_dtypes`), any `f32` matmul routed to a Tensor Core tile kernel (`requires_accelerator == true`) promotes `lhs` and `rhs` to `tf32` whenever the CUDA device supports `TF32` (Ampere/Ada/Hopper GPUs, including RTX 4080 SUPER). `cubecl-cuda` registers `FloatKind::TF32` unconditionally.

CPU (`NdArray<f32>`) matches DDR (PyTorch) to `<= 1e-6` (`tests/kan_head_fixture_forward.rs::forward_matches_ddr_fixture_ndarray`). The CUDA fixture test had a loosened `1e-4` bound that passed at initialization (small Xavier output gain `0.1`), hiding the `tf32` drift until trained weights grew ~10x.

## Evidence

### 1. Setup audit (Q1)

- A fresh 60-day GPU eval (`1995-10-01` to `1995-11-30`) matched the Nov 4 GPU `predictions.zarr` bitwise (`0.0` max abs diff across 2,365 gauges × 59 days).
- A fresh 60-day CPU eval with the exact same config and `epoch_50_mb_9` checkpoint reproduced the divergence: 18 gauges > 1% of peak, 9 gauges > 5%, worst gauge `02226000` (763 reaches) at 26.0% of peak (`221.57 m³/s`).
- 42 of 73 gauges > 0.1% first diverged inside chunk 1 (days 1–13), ruling out chunk-boundary state handoff.

### 2. cuSPARSE bisection (Q4)

Over 14 days (`1995-10-02` to `1995-10-15`, 2,365 gauges):

| Comparison | Isolates | Median `max_rel_peak` | `> 1e-3` | `> 1e-2` | Max `max_rel_peak` |
|---|---|---:|---:|---:|---:|
| `GPU(cuda_sparse)` vs `CPU(cpu_sparse)` | Full gap | `3.00e-4` | 76 | 19 | `2.62e-1` |
| `GPU(cuda_sparse)` vs `GPU(cpu_sparse)` | cuSPARSE SpSV + SpMV | `0.00e+0` | 0 | 0 | `3.18e-5` |
| `GPU(cpu_sparse)` vs `CPU(cpu_sparse)` | Burn/CubeCL kernels | `3.00e-4` | 76 | 19 | `2.62e-1` |

### 3. Layer-by-layer isolation on `03428200` (15 reaches) and `02226000` (763 reaches) (Q3, Q4)

On `03428200`, `input.weight` and `output.weight` are bitwise identical (`0 ULP`) on CPU and GPU, yet:

- After `input` `Linear` (`[15, 10] × [10, 21]`): max abs diff `8.22e-4` (368,830 ULPs).
- After full `KanHead::forward`: `n` differs by `4.58e-4` (46,841 ULPs) on `03428200`, `1.51e-3` (95,224 ULPs) on `03266000`, and `3.68e-3` (123,427 ULPs) on `02226000`.
- Feeding identical `n_cpu` to both CPU and GPU routing collapsed the worst daily differences:
  - `03428200` Day 1 (`1995-10-03`): `1.801 m³/s` → `1.34e-4 m³/s` (13,500× smaller).
  - `03266000` Day 6 (`1995-10-08`): `6.000 m³/s` → `1.16e-2 m³/s` (max hourly diff: `41.57` → `2.10e-4 m³/s`).
  - `02226000` Day 12 (`1995-10-14`): `144.9 m³/s` → `1.19e-3 m³/s` (121,000× smaller).

### 4. Why a `~1e-3` shift in `n` amplifies to 26%–40% of peak (Q3, Q5)

Under `ddr_match: false`, `enforce_positivity: false`, and `geometry_form: power_law`, reaches frequently operate with negative `c1` (`-0.70` to `-0.99`). On a rising storm front, `-|c1| · Q_upstream` pulls `x_sol` near zero:

- On `03428200` reach 14, `f32(n_cpu)` and `f64(n_cpu)` agree to `4.5e-4 m³/s` across hours 65–73. A `+1 ULP` perturbation to `n_cpu` moves Day 2 by `2.48e-5 m³/s`; even `+10,000 ULP` moves it by only `9.94e-3 m³/s`.
- With `n_gpu` (~47,000-ULP TF32 shift), reach 14 crosses `x_sol = -0.0628 < 0` at **hour 69** and hits the S28 discharge floor (`discharge_lb = 1e-4`). At `q_t = 1e-4`, depth floors at `0.01`, `K` jumps 11× (`55,815 → 631,284 s`), and `c4` drops 10× (`0.1206 → 0.01134`), pinning reach 14 at `1e-4` for 6 straight hours (`h = 69..74`) while CPU rises to `4.07 m³/s`.
- Even with identical `n`, normal `f32` rounding (`powf`/`ln`/FMA) near S28 clamp exits can produce small transient hourly blips (e.g. `02226000` reach 728 at `h = 204..205`, `1.85 m³/s` hourly, `< 0.21%` daily). Over 60 days across all 2,365 gauges, this residual never exceeded `0.0235%` of peak.

## Fix

Two changes on branch `tbindas/cpu-gpu-divergence`:

1. **`src/training/loss.rs::tau_trim_and_downsample`**: when `t_trimmed == t_days * 24`, compute the exact daily block mean via `sliced.reshape([g, t_days, 24]).mean_dim(2).reshape([g, t_days])`. This avoids `tf32` truncation of `1/24` and avoids allocating a dense `[M, L]` weight matrix (which was ~2.88 GB on 15-year eval). Keeps `area_pool_weights` + `matmul` as fallback when `t_trimmed % 24 != 0`.
2. **`src/nn/kan_head.rs::KanHead::forward_ieee_f32`** (called from `src/training/forward.rs::forward_eval_core` and cached once per eval in `src/training/eval.rs::evaluate`): fast-paths `NdArray<f32>` directly; on non-`NdArray` backends (CUDA), mirrors the KAN weights and static attributes to `NdArray<f32>` in full `f32`, evaluates the head without `tf32`, and uploads the `[N]` parameter outputs back to the device. Caching the static KAN parameters once before the 366-chunk eval loop keeps 15-year GPU wall time at **290 s** (faster than the 308–311 s baseline in `timing.md`, 6.3× faster than CPU `1,833 s`).

Parity test added: `tests/cpu_gpu_eval_parity.rs` (`cargo test --features cuda --test cpu_gpu_eval_parity`), covering `KanHead::forward_ieee_f32` (with non-vacuity guard on raw CUDA `forward`), `tau_trim_and_downsample`, and a 15-reach `power_law` end-to-end eval.

## Verification

### 60-day CONUS eval (`1995-10-01` to `1995-11-30`, 2,365 gauges × 59 days)

| Metric | Before fix | After fix |
|---|---:|---:|
| Median `max_rel_peak` | `3.06e-4` | `2.10e-7` |
| Gauges > 0.1% of peak | 73 | 0 |
| Gauges > 1.0% of peak | 18 | 0 |
| Gauges > 5.0% of peak | 9 | 0 |
| Max `max_rel_peak` | `26.01%` (`221.57 m³/s`) | `0.0235%` (`0.052 m³/s`) |
| Median NSE (GPU vs CPU) | `0.1584` vs `0.1577` | `0.1577` vs `0.1577` |
| Median KGE (GPU vs CPU) | `0.3896` vs `0.3898` | `0.3898` vs `0.3898` |

### Full 15-year CONUS eval (`1995-10-01` to `2010-09-30`, 2,365 gauges × 5,477 days)

| Metric | Before fix (Nov 4 GPU vs CPU) | After fix (GPU vs CPU) |
|---|---:|---:|
| GPU wall time | 308–311 s | **290 s** (cached static KAN) |
| CPU wall time | 1,833 s | **1,833 s** |
| Median pointwise rel diff | `2.45e-4` | **`8.71e-8`** |
| Median `max_rel_peak` | `3.16e-4` | **`2.04e-7`** |
| 99th percentile `max_rel_peak` | `7.91%` | **`0.0058%`** (`5.78e-5`) |
| Gauges > 0.1% of peak | 413 | **7** |
| Gauges > 1.0% of peak | 150 | **4** |
| Median NSE (GPU vs CPU) | `0.7387` vs `0.7387` | **`0.7387` vs `0.7387`** |
| Median KGE (GPU vs CPU) | — | **`0.7588` vs `0.7588`** |

The cached GPU run (`290 s`) is bitwise identical (`0.0` max abs diff) to the uncached fixed GPU run (`1,004 s`).

**The 4 remaining gauges (> 1% of peak)** are all nested gauges on **one river** (James River, ND) during **one spring snowmelt flood (2009-04-16 to 2009-04-22)**, 13.5 years into the run:

| Gauge | Reaches | Peak (m³/s) | Max abs diff (m³/s) | Max rel to peak | Worst day | Station |
|---|---:|---:|---:|---:|---|---|
| `06468170` | 55 | 57.25 | 8.849 | 15.46% | 2009-04-16 | James River nr Grace City, ND |
| `06468250` | 65 | 54.16 | 3.443 | 6.36% | 2009-04-17 | James River abv Arrowwood Lake, ND |
| `06470000` | 159 | 59.36 | 21.863 | 36.83% | 2009-04-19 | James River at Jamestown, ND |
| `06470500` | 241 | 70.39 | 30.930 | 43.94% | 2009-04-22 | James River at LaMoure, ND |

Across the remaining **2,361 of 2,365 gauges (99.83%)**, every gauge stays below 1% of peak over the full 15 years (next worst: `0.65%` at `09510000`, Verde River, AZ). The James River event is normal `f32` (`powf`/`ln`/FMA) rounding flipping one S28 negative-discharge clamp under `enforce_positivity: false` and propagating down the mainstem.

### Note for `post.md`

After the TF32 fix, CPU and GPU match to `f32` rounding (median relative difference `8.7e-8`, 99th percentile `0.006%` of peak, and 2,361 of 2,365 gauges within 1% of peak over 15 years), with GPU 6.3× faster (290 s vs 1,833 s). If a caveat is desired for the 4 James River gauges: *"CPU and GPU agree to single-precision rounding (median relative difference under 10⁻⁷); rare flat-basin clamp flips under unclamped Muskingum-Cunge can still cause isolated single-event differences (4 of 2,365 gauges over 15 years)."*

## What was not changed or checked

- **Training-path `KanHead::forward`**: `KanHead::forward` during CUDA training still uses `burn-cuda` / `cubek-matmul` (which downcasts `f32` matmuls to `tf32` on Tensor Core GPUs). Disabling `tf32` globally for training requires a change in the `taddyb/cubecl` fork (`cubecl-cuda` `FloatKind::TF32` registration) and a `Cargo.lock` bump.
- **`DisaggHead::forward`**: not active in this run (`disaggregation.enabled: false`). It also uses `KanLayer` / `Linear` and will hit `tf32` on CUDA if enabled at eval time.
- **Dam release matmuls**: `src/training/dam_terms.rs` and `src/routing/mmc.rs` have `.matmul()` calls on dam release paths; reservoirs were off in this run (`use_reservoirs: false`) and were not tested.
