//! CPU vs CUDA eval parity tests for the TF32 matmul fix.
//!
//! Build and run with:
//!   `cargo test --features cuda --test cpu_gpu_eval_parity`
//!
//! Covers both TF32 failure sites diagnosed in
//! `research/findings/2026-11-28-cpu-gpu-divergence.md`:
//!   1. `KanHead::forward_ieee_f32` matches CPU bitwise (whereas raw
//!      `KanHead::forward` on CUDA uses TF32 matmul and drifts by ~1e-4..4e-3).
//!   2. `tau_trim_and_downsample` matches CPU within 1e-6 relative (whereas the
//!      old `matmul` path truncated `1/24` to TF32 and drifted by ~2.4e-4).
//!   3. End-to-end eval (`forward_eval_reaches` + `tau_trim_and_downsample`) on
//!      a 15-reach power-law chain matches between `NdArray<f32>` and
//!      `Cuda<f32, i32>` (`sparse_solver: cuda`) within 1e-5 of peak.

#![cfg(feature = "cuda")]

use std::collections::HashMap;

use burn::backend::NdArray;
use burn::tensor::{backend::Backend, Int, Tensor, TensorData};
use burn_cuda::Cuda;
use cubecl::cuda::CudaDevice;

use ddrs::config::{Config, GeometryForm, SparseSolver};
use ddrs::data::dataset::RoutingTensors;
use ddrs::data::{RhoWindow, Staid};
use ddrs::nn::{KanHead, KanHeadConfig};
use ddrs::sparse::SparseAdjacency;
use ddrs::training::{forward_eval_reaches, scatter_add_by_group, tau_trim_and_downsample};

type CpuB = NdArray<f32>;
type GpuB = Cuda<f32, i32>;

fn test_kan_cfg() -> KanHeadConfig {
    KanHeadConfig::new(
        vec![
            "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9",
        ]
        .into_iter()
        .map(String::from)
        .collect(),
        vec!["n".into()],
        42,
    )
    .with_hidden_size(21)
    .with_num_hidden_layers(2)
    .with_grid(50)
    .with_k(2)
}

fn synthetic_attrs(n_reaches: usize, n_feat: usize) -> Vec<f32> {
    (0..n_reaches * n_feat)
        .map(|i| {
            let x = ((i as f32 * 0.3713).sin() * 1.7 + (i as f32 * 0.193).cos() * 0.9) * 0.6;
            x
        })
        .collect()
}

fn build_chain_tensors<B: Backend>(
    n_reaches: usize,
    n_days: usize,
    attrs: &[f32],
    n_feat: usize,
    device: &B::Device,
) -> RoutingTensors<B> {
    let n_hours = n_days * 24;
    let rows: Vec<i32> = (1..n_reaches as i32).collect();
    let cols: Vec<i32> = (0..(n_reaches - 1) as i32).collect();
    let values = vec![1.0_f32; n_reaches - 1];
    let length_m: Vec<f32> = (0..n_reaches)
        .map(|i| 4000.0 + (i as f32) * 800.0)
        .collect();
    let slope: Vec<f32> = (0..n_reaches)
        .map(|i| 0.002 + 0.0005 * ((i % 4) as f32))
        .collect();

    let adjacency = SparseAdjacency {
        n: n_reaches,
        rows,
        cols,
        values,
        length_m,
        slope,
        parent_offset: None,
    };

    // Synthetic storm hydrograph on each reach: baseflow + rising storm on days 1-2.
    let mut q_prime_data = vec![0.0_f32; n_hours * n_reaches];
    for t in 0..n_hours {
        let day = t / 24;
        let base = match day {
            0 => 0.03,
            1 => 0.25,
            2 => 2.50,
            3 => 1.10,
            _ => 0.35,
        };
        for r in 0..n_reaches {
            q_prime_data[t * n_reaches + r] = base * (1.0 + 0.1 * (r as f32 % 3.0));
        }
    }

    let q_prime = Tensor::<B, 2>::from_data(TensorData::new(q_prime_data, [n_hours, n_reaches]), device);
    let spatial_attributes = Tensor::<B, 2>::from_data(
        TensorData::new(attrs.to_vec(), [n_reaches, n_feat]),
        device,
    );
    let flat_indices = Tensor::<B, 1, Int>::from_data(
        TensorData::from([(n_reaches - 1) as i32].as_slice()),
        device,
    );
    let group_ids = Tensor::<B, 1, Int>::from_data(TensorData::from([0_i32].as_slice()), device);
    let observations = ndarray::Array2::<f32>::zeros((n_days, 1));

    let start = chrono::NaiveDate::from_ymd_opt(1995, 10, 1).unwrap();
    let window = RhoWindow {
        start_day_idx: 0,
        rho_days: n_days + 1,
        window_start: start,
    };

    RoutingTensors {
        adjacency,
        q_prime,
        q_prime_daily: Tensor::<B, 2>::zeros([n_days, n_reaches], device),
        precip_hourly: Tensor::<B, 2>::zeros([n_hours, n_reaches], device),
        temp_hourly: Tensor::<B, 2>::zeros([1, n_reaches], device),
        spatial_attributes,
        observations,
        flat_indices,
        group_ids,
        num_gauges: 1,
        gauge_staids: vec![Staid::new("00000001")],
        window,
        initial_state: None,
        impervious_mask: None,
        reservoir_rows: None,
        stage: None,
    }
}

#[test]
fn kan_head_forward_ieee_f32_matches_cpu_on_cuda() {
    let cpu_dev = <CpuB as burn::tensor::backend::BackendTypes>::Device::default();
    let gpu_dev = CudaDevice::new(0);
    <CpuB as Backend>::seed(&cpu_dev, 42);
    <GpuB as Backend>::seed(&gpu_dev, 42);

    let cfg = test_kan_cfg();
    let head_cpu: KanHead<CpuB> = cfg.init(&cpu_dev);
    let head_gpu: KanHead<GpuB> = cfg.init(&gpu_dev);

    let n_reaches = 32;
    let n_feat = 10;
    let attrs = synthetic_attrs(n_reaches, n_feat);
    let x_cpu = Tensor::<CpuB, 2>::from_data(TensorData::new(attrs.clone(), [n_reaches, n_feat]), &cpu_dev);
    let x_gpu = Tensor::<GpuB, 2>::from_data(TensorData::new(attrs, [n_reaches, n_feat]), &gpu_dev);

    let n_cpu: Vec<f32> = head_cpu.forward_ieee_f32(x_cpu)["n"]
        .clone()
        .into_data()
        .into_vec()
        .unwrap();
    let n_gpu_ieee: Vec<f32> = head_gpu.forward_ieee_f32(x_gpu.clone())["n"]
        .clone()
        .into_data()
        .into_vec()
        .unwrap();

    let max_ieee: f32 = n_cpu
        .iter()
        .zip(&n_gpu_ieee)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        max_ieee, 0.0,
        "forward_ieee_f32 must match CPU bitwise; got max_abs={max_ieee:.3e}"
    );

    // Non-vacuity guard: confirm raw CUDA forward actually drifts (TF32).
    let n_gpu_raw: Vec<f32> = head_gpu.forward(x_gpu)["n"]
        .clone()
        .into_data()
        .into_vec()
        .unwrap();
    let max_raw: f32 = n_cpu
        .iter()
        .zip(&n_gpu_raw)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_raw > 1e-6,
        "expected raw CUDA matmul TF32 drift > 1e-6, got {max_raw:.3e}"
    );
}

#[test]
fn tau_trim_and_downsample_matches_cpu_on_cuda() {
    let cpu_dev = <CpuB as burn::tensor::backend::BackendTypes>::Device::default();
    let gpu_dev = CudaDevice::new(0);

    let g = 8;
    let n_days = 6;
    let n_hours = n_days * 24;
    let data: Vec<f32> = (0..g * n_hours)
        .map(|i| 100.0 + (i as f32 * 0.13).sin() * 50.0)
        .collect();

    let t_cpu = Tensor::<CpuB, 2>::from_data(TensorData::new(data.clone(), [g, n_hours]), &cpu_dev);
    let t_gpu = Tensor::<GpuB, 2>::from_data(TensorData::new(data, [g, n_hours]), &gpu_dev);

    let d_cpu: Vec<f32> = tau_trim_and_downsample(t_cpu, 9)
        .into_data()
        .into_vec()
        .unwrap();
    let d_gpu: Vec<f32> = tau_trim_and_downsample(t_gpu, 9)
        .into_data()
        .into_vec()
        .unwrap();

    let max_rel: f32 = d_cpu
        .iter()
        .zip(&d_gpu)
        .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1e-6))
        .fold(0.0_f32, f32::max);
    assert!(
        max_rel < 1e-6,
        "tau_trim_and_downsample CPU vs CUDA max_rel={max_rel:.3e} >= 1e-6 (TF32 regression)"
    );
}

#[test]
fn small_network_eval_cpu_gpu_parity() {
    let cpu_dev = <CpuB as burn::tensor::backend::BackendTypes>::Device::default();
    let gpu_dev = CudaDevice::new(0);
    <CpuB as Backend>::seed(&cpu_dev, 42);
    <GpuB as Backend>::seed(&gpu_dev, 42);

    let mut cfg_gpu = Config::default();
    cfg_gpu.params.ddr_match = false;
    cfg_gpu.params.enforce_positivity = false;
    cfg_gpu.params.geometry_form = GeometryForm::PowerLaw;
    cfg_gpu.params.sparse_solver = SparseSolver::Cuda;
    cfg_gpu.params.use_cuda_graphs = false;
    cfg_gpu.params.defaults = HashMap::from([
        ("p_spatial".into(), 21.0_f32),
        ("q_spatial".into(), 0.65_f32),
    ]);

    let mut cfg_cpu = cfg_gpu.clone();
    cfg_cpu.params.sparse_solver = SparseSolver::Cpu;

    let kan_cfg = test_kan_cfg();
    let head_cpu: KanHead<CpuB> = kan_cfg.init(&cpu_dev);
    let head_gpu: KanHead<GpuB> = kan_cfg.init(&gpu_dev);

    let n_reaches = 15;
    let n_days = 5;
    let n_feat = 10;
    let attrs = synthetic_attrs(n_reaches, n_feat);

    let tensors_cpu = build_chain_tensors::<CpuB>(n_reaches, n_days, &attrs, n_feat, &cpu_dev);
    let tensors_gpu = build_chain_tensors::<GpuB>(n_reaches, n_days, &attrs, n_feat, &gpu_dev);

    let reaches_cpu = forward_eval_reaches::<CpuB>(
        &cfg_cpu,
        &tensors_cpu,
        &head_cpu,
        &cpu_dev,
        false,
        None,
        None,
        None,
    );
    let reaches_gpu = forward_eval_reaches::<GpuB>(
        &cfg_gpu,
        &tensors_gpu,
        &head_gpu,
        &gpu_dev,
        false,
        None,
        None,
        None,
    );

    let pred_cpu = scatter_add_by_group(
        reaches_cpu,
        tensors_cpu.flat_indices.clone(),
        tensors_cpu.group_ids.clone(),
        tensors_cpu.num_gauges,
    );
    let pred_gpu = scatter_add_by_group(
        reaches_gpu,
        tensors_gpu.flat_indices.clone(),
        tensors_gpu.group_ids.clone(),
        tensors_gpu.num_gauges,
    );

    let daily_cpu: Vec<f32> = tau_trim_and_downsample(pred_cpu, cfg_cpu.params.tau)
        .into_data()
        .into_vec()
        .unwrap();
    let daily_gpu: Vec<f32> = tau_trim_and_downsample(pred_gpu, cfg_gpu.params.tau)
        .into_data()
        .into_vec()
        .unwrap();

    let peak = daily_cpu
        .iter()
        .chain(&daily_gpu)
        .copied()
        .fold(0.0_f32, f32::max);
    let max_abs = daily_cpu
        .iter()
        .zip(&daily_gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_rel_peak = max_abs / peak.max(1e-6);

    assert!(
        max_rel_peak < 1e-5,
        "15-reach power_law eval CPU vs CUDA max_rel_peak={max_rel_peak:.3e} >= 1e-5 (max_abs={max_abs:.3e}, peak={peak:.3e})"
    );
}
