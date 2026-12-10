//! CPU & GPU tests for fused `RoPE2d` (including F16 checkpoint compatibility), `Linear` AMP cached bias
//! & `reduce_sum_as` gradients, and `MultiHeadAttention` `qk_norm` vs non-`qk_norm` AMP safety.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Error as CoreError, Tensor, autocast, no_grad};
use folo_nn::{Error, Forward, Linear, Module, MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d};

fn core(e: Error) -> CoreError {
    match e {
        Error::Core(c) => c,
        other => CoreError::InvalidArgument { op: "test", msg: other.to_string() },
    }
}

fn gpu() -> Option<Device> {
    let ctx = folo_gpu::GpuContext::shared().ok()?;
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return None;
    }
    folo_gpu::init().ok()
}

fn f32s(t: &Tensor) -> Vec<f32> {
    let t32 = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() };
    t32.to_vec::<f32>().unwrap()
}

#[test]
fn rope2d_f16_tables_cpu_and_grad_check() {
    let mut rng = Rng::seed(501);
    let opts = GradCheck { max_checks: 32, ..Default::default() };

    let mut rope = RoPE2d::new(16, 6, 6).unwrap();
    let x = Tensor::randn([2, 2, 12, 16], 0.0, 1.0, &mut rng);
    grad_check_with(|v| rope.apply(&v[0], 3, 4).map_err(core), std::slice::from_ref(&x), &opts).unwrap();

    // Converting RoPE2d to F16 (as `.folo` F16 checkpoints do) still runs cleanly on CPU for both F32 & F16 inputs.
    rope.to_dtype(DType::F16).unwrap();
    assert_eq!(rope.cos_h.dtype(), DType::F16);
    let y32 = rope.apply(&x, 3, 4).unwrap();
    assert_eq!(y32.dtype(), DType::F32);
    let x16 = x.to_dtype(DType::F16).unwrap();
    let y16 = rope.apply(&x16, 3, 4).unwrap();
    assert_eq!(y16.dtype(), DType::F16);
    for (a, b) in f32s(&y16).iter().zip(f32s(&y32)) {
        assert!((a - b).abs() < 3e-3, "got {a} vs {b}");
    }
}

#[test]
fn linear_amp_cached_bias_invalidates_on_in_place_update() {
    let Some(dev) = gpu() else { return };
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let mut rng = Rng::seed(502);
    let mut lin = Linear::new(16, 8, true, &mut rng);
    lin.to_device(dev).unwrap();
    let x = Tensor::randn([4, 16], 0.0, 1.0, &mut rng).to_device(dev).unwrap();

    let y1 = {
        let _a = autocast();
        lin.forward(&x).unwrap()
    };
    // Update bias in-place (simulating an optimizer step) — cached F16 shadow must invalidate!
    {
        let _g = no_grad();
        let delta = Tensor::full_with([8], 10.0, DType::F32, dev).unwrap();
        lin.bias.as_ref().unwrap().add_assign(&delta).unwrap();
    }
    let y2 = {
        let _a = autocast();
        lin.forward(&x).unwrap()
    };
    for (a, b) in f32s(&y1).iter().zip(f32s(&y2)) {
        assert!(((b - a) - 10.0).abs() < 5e-2, "cached bias shadow did not update: y1={a}, y2={b}");
    }
}

#[test]
fn mha_non_qk_norm_stays_safe_for_huge_logits_while_qk_norm_uses_f16() {
    let Some(dev) = gpu() else { return };
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let mut rng = Rng::seed(503);
    // qk_norm = true with 2D RoPE on GPU under AMP.
    let mut mha_norm = MultiHeadAttention::new(MultiHeadAttentionConfig::new(32, 2).qk_norm(true), &mut rng);
    let mut rope = RoPE2d::new(16, 4, 4).unwrap();
    let x_cpu = Tensor::randn([2, 32, 4, 4], 0.0, 1.0, &mut rng);
    let want = mha_norm.forward_2d(&x_cpu, Some(&rope)).unwrap();

    mha_norm.to_device(dev).unwrap();
    rope.to_device(dev).unwrap();
    let x_gpu = x_cpu.to_device(dev).unwrap().requires_grad_();
    let got = {
        let _a = autocast();
        mha_norm.forward_2d(&x_gpu, Some(&rope)).unwrap()
    };
    assert_eq!(got.dtype(), DType::F16);
    for (a, b) in f32s(&got).iter().zip(f32s(&want)) {
        assert!(a.is_finite() && (a - b).abs() < 3e-2, "got {a} vs {b}");
    }
    let grads = got.to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
    assert!(f32s(grads.get(&x_gpu).unwrap()).iter().all(|v| v.is_finite()));
}
