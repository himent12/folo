//! Frontier 2025–2026 layers in `folo-nn`: `sinkhorn_birkhoff`, `ManifoldHyperConnect`,
//! `DiffMultiHeadAttention`, and `LoopedStepModulator`.
//!
//! Covers Birkhoff doubly stochastic & spectral-norm guarantees, multi-layer norm/mean conservation,
//! finite-difference gradient checks on inputs and every learnable parameter, exact step-0 identities,
//! determinism, `StandardGroups` grouping, validation error paths, and GPU parity / AMP.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, autocast, no_grad};
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, save_weights_any};
use folo_nn::optim::StandardGroups;
use folo_nn::*;
use folo_test_support::TestDir;
use serde::{Deserialize, Serialize};

fn core_err(e: Error) -> folo_core::Error {
    match e {
        Error::Core(c) => c,
        other => folo_core::Error::InvalidArgument { op: "test", msg: other.to_string() },
    }
}

fn f32s(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::F32 {
        t.to_vec::<f32>().unwrap()
    } else {
        t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
    }
}

fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

fn randn(dims: &[usize], rng: &mut Rng) -> Tensor {
    Tensor::randn(dims, 0.0, 1.0, rng)
}

#[track_caller]
fn close(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape");
    for (i, (&a, &b)) in f32s(got).iter().zip(&f32s(want)).enumerate() {
        assert!(a.is_finite() && (a - b).abs() <= tol * (1.0 + b.abs()), "{label}[{i}]: {a} vs {b}");
    }
}

#[track_caller]
fn gc(ins: &[Tensor], opts: &GradCheck, f: impl Fn(&[Tensor]) -> Result<Tensor>) {
    grad_check_with(|v| f(v).map_err(core_err), ins, opts).unwrap();
}

fn gpu() -> Option<Device> {
    let ctx = folo_gpu::GpuContext::shared().ok()?;
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return None;
    }
    folo_gpu::init().ok()
}

fn copy_module(dst: &dyn Module, src: &dyn Module) {
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        d.tensor.copy_from(&s.tensor).unwrap();
    }
}

/// Power iteration for largest singular value `‖A‖₂` of an `n × n` row-major matrix.
fn spectral_norm(a: &[f32], n: usize) -> f64 {
    let mut v = vec![0.0f64; n];
    for (i, slot) in v.iter_mut().enumerate() {
        *slot = ((i + 1) as f64).sin() + 1.5;
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut v {
        *x /= norm;
    }
    let mut u = vec![0.0f64; n];
    let mut w = vec![0.0f64; n];
    for _ in 0..80 {
        for i in 0..n {
            u[i] = (0..n).map(|j| a[i * n + j] as f64 * v[j]).sum();
        }
        for j in 0..n {
            w[j] = (0..n).map(|i| a[i * n + j] as f64 * u[i]).sum();
        }
        let wn = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if wn == 0.0 {
            return 0.0;
        }
        for j in 0..n {
            v[j] = w[j] / wn;
        }
    }
    for i in 0..n {
        u[i] = (0..n).map(|j| a[i * n + j] as f64 * v[j]).sum();
    }
    u.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[track_caller]
fn assert_birkhoff(mat: &Tensor, tol: f32, label: &str) {
    let dims = mat.dims();
    let rank = dims.len();
    assert!(rank >= 2 && dims[rank - 2] == dims[rank - 1], "{label}: expected square matrix");
    let n = dims[rank - 1];
    let data = f32s(mat);
    let batch = data.len() / (n * n);
    for b in 0..batch {
        let slice = &data[b * n * n..(b + 1) * n * n];
        for (idx, &v) in slice.iter().enumerate() {
            assert!(v.is_finite() && v >= 0.0, "{label}[b={b}, idx={idx}]: expected >= 0, got {v}");
        }
        for i in 0..n {
            let rsum: f32 = (0..n).map(|j| slice[i * n + j]).sum();
            let csum: f32 = (0..n).map(|j| slice[j * n + i]).sum();
            assert!((rsum - 1.0).abs() <= tol, "{label}[b={b}] row {i} sum = {rsum}");
            assert!((csum - 1.0).abs() <= tol, "{label}[b={b}] col {i} sum = {csum}");
        }
        let sn = spectral_norm(slice, n);
        assert!(sn <= 1.0 + tol as f64, "{label}[b={b}] spectral norm {sn} > 1 + {tol}");
    }
}

#[test]
fn sinkhorn_birkhoff_properties_conservation_and_grad_check() {
    let mut rng = Rng::seed(2026);
    for n in [1usize, 2, 4, 8] {
        let logits = Tensor::randn([3, n, n], 0.0, 1.0, &mut rng);
        let p_def = sinkhorn_birkhoff(&logits, DEFAULT_SINKHORN_ITERS).unwrap();
        assert_eq!((p_def.dtype(), p_def.dims()), (DType::F32, &[3, n, n][..]));
        assert_birkhoff(&p_def, 1e-3, &format!("default-20 N={n}"));
        let p = sinkhorn_birkhoff(&logits, 40).unwrap();
        assert_birkhoff(&p, 1e-5, &format!("converged-40 N={n}"));
    }

    // Extreme magnitudes, underflow-prone columns, and all-zeros stay finite and doubly stochastic.
    // On extreme ±500 logits where off-diagonal f32 exponentials underflow to 0, Sinkhorn converges at
    // O(1/t) on the support boundary: verify finiteness, spectral norm <= 1, and monotonic tightening.
    let extreme =
        Tensor::from_slice(&[500.0f32, -500.0, 0.0, 100.0, 100.0, -50.0, -20.0, 400.0, 10.0], [3, 3])
            .unwrap();
    let p_ext40 = sinkhorn_birkhoff(&extreme, 40).unwrap();
    assert_birkhoff(&p_ext40, 2e-2, "extreme-40");
    let p_ext80 = sinkhorn_birkhoff(&extreme, 80).unwrap();
    assert_birkhoff(&p_ext80, 1e-2, "extreme-80");
    let wide = Tensor::from_slice(&[8.0f32, -8.0, 0.0, 4.0, 4.0, -2.0, -1.0, 6.0, 1.0], [3, 3]).unwrap();
    let p_wide = sinkhorn_birkhoff(&wide, 40).unwrap();
    assert_birkhoff(&p_wide, 1e-5, "wide");
    let col_underflow = Tensor::from_slice(&[500.0f32, -500.0, 500.0, -500.0], [2, 2]).unwrap();
    let p_col = sinkhorn_birkhoff(&col_underflow, 2).unwrap();
    assert_birkhoff(&p_col, 1e-5, "col_underflow");
    close(&p_col, &Tensor::full([2, 2], 0.5), 1e-5, "col_underflow uniform");
    let p_zero = sinkhorn_birkhoff(&Tensor::zeros([4, 4]), DEFAULT_SINKHORN_ITERS).unwrap();
    assert_birkhoff(&p_zero, 1e-5, "zeros");

    // Large logit offset does not cancel in f32 log_softmax (iters = 1 gives exact 0.5 uniform).
    let big_offset = Tensor::from_slice(&[1e8f32, 1e8, 0.0, 0.0], [2, 2]).unwrap();
    let p_big = sinkhorn_birkhoff(&big_offset, 1).unwrap();
    close(&p_big, &Tensor::full([2, 2], 0.5), 1e-5, "large offset iters=1");

    // Boundary-support finite-iteration logits are exact Birkhoff doubly stochastic matrices even at
    // iters = 1 and default iters = 20 (exact unit row/col sums, mean conservation, ||P||_2 <= 1).
    let asym = Tensor::from_slice(&[0.0f32, -500.0, 0.0, 0.0], [2, 2]).unwrap();
    let identical = Tensor::ones([2, 4]);
    let mean_in = identical.mean(0, false).unwrap();
    let n_in: f64 = f32s(&identical).iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    for iters in [1usize, DEFAULT_SINKHORN_ITERS] {
        let p_asym = sinkhorn_birkhoff(&asym, iters).unwrap();
        assert_birkhoff(&p_asym, 1e-5, &format!("asym iters={iters}"));
        let mixed = p_asym.matmul(&identical).unwrap();
        close(&mixed.mean(0, false).unwrap(), &mean_in, 1e-5, &format!("asym mean iters={iters}"));
        let n_out: f64 = f32s(&mixed).iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        assert!(n_out <= n_in + 1e-5, "finite-iter Sinkhorn amplified identical streams: {n_out} > {n_in}");
    }

    // Non-finite logits propagate non-finite values cleanly without panicking.
    let p_nan =
        sinkhorn_birkhoff(&Tensor::from_slice(&[f32::NAN, 0.0, 0.0, 0.0], [2, 2]).unwrap(), 2).unwrap();
    assert!(f32s(&p_nan).iter().any(|v| v.is_nan()));

    // Multi-layer (64-deep) Birkhoff composition preserves stream mean and never amplifies L2 norm.
    let n = 4usize;
    let x0 = Tensor::randn([2, n, 16], 0.5, 1.2, &mut rng);
    let mean0 = x0.mean(1, false).unwrap();
    let norm0: f64 = f32s(&x0).iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    let mut cur = x0.clone();
    let mut prod =
        Tensor::from_vec((0..n * n).map(|k| if k / n == k % n { 1.0f32 } else { 0.0 }).collect(), [1, n, n])
            .unwrap();
    for _ in 0..64 {
        let h = sinkhorn_birkhoff(&Tensor::randn([1, n, n], 0.0, 1.5, &mut rng), 30).unwrap();
        cur = h.matmul(&cur).unwrap();
        prod = h.matmul(&prod).unwrap();
    }
    assert_birkhoff(&prod, 2e-4, "64-layer product");
    close(&cur.mean(1, false).unwrap(), &mean0, 5e-4, "64-layer mean conservation");
    let norm_end: f64 = f32s(&cur).iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    assert!(norm_end <= norm0 * (1.0 + 1e-4), "L2 norm grew across 64 layers: {norm_end} > {norm0}");

    // Finite-difference grad checks (2-D and batched 3-D).
    let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 32, seed: 2026 };
    let l2 = Tensor::randn([4, 4], 0.0, 0.8, &mut rng);
    gc(&[l2], &opts, |v| sinkhorn_birkhoff(&v[0], 10));
    let l3 = Tensor::randn([2, 4, 4], 0.0, 0.8, &mut rng);
    gc(&[l3], &opts, |v| sinkhorn_birkhoff(&v[0], 20));

    // Validation errors.
    assert!(sinkhorn_birkhoff(&Tensor::zeros([4, 4]), 0).is_err());
    assert!(sinkhorn_birkhoff(&Tensor::zeros([4]), 5).is_err());
    assert!(sinkhorn_birkhoff(&Tensor::zeros([3, 4]), 5).is_err());
    assert!(sinkhorn_birkhoff(&Tensor::from_slice(&[1i64, 2, 3, 4], [2, 2]).unwrap(), 5).is_err());
}

#[test]
fn mhc_step0_identity_determinism_and_grad_checks() {
    let mut rng = Rng::seed(3030);
    let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 3030 };

    // 1. Step-0 identity: static and dynamic across 3-D, 4-D tokens, and 5-D spatial.
    let mhc_static = ManifoldHyperConnect::new(ManifoldHyperConnectConfig::new(4), &mut rng);
    let mhc_dyn = ManifoldHyperConnect::new(ManifoldHyperConnectConfig::new(4).dynamic(6), &mut rng);
    let x3 = randn(&[2, 4, 6], &mut rng);
    let x4 = randn(&[2, 4, 5, 6], &mut rng);
    let x5 = randn(&[2, 4, 6, 3, 3], &mut rng);

    for (label, mhc, x) in [
        ("static-3d", &mhc_static, &x3),
        ("static-4d", &mhc_static, &x4),
        ("static-5d", &mhc_static, &x5),
        ("dyn-3d", &mhc_dyn, &x3),
        ("dyn-4d", &mhc_dyn, &x4),
        ("dyn-5d", &mhc_dyn, &x5),
    ] {
        let rw = mhc.routing_weights(x).unwrap();
        assert_birkhoff(&rw.h_res, 1e-5, label);
        // H_res ≈ I_4 at step 0.
        let eye =
            Tensor::from_vec((0..16).map(|k| if k / 4 == k % 4 { 1.0f32 } else { 0.0 }).collect(), [1, 4, 4])
                .unwrap()
                .broadcast_to(rw.h_res.shape())
                .unwrap();
        close(&rw.h_res, &eye, 1e-5, &format!("{label} H_res≈I"));
        // H_pre is convex uniform 1/4.
        close(&rw.h_pre, &Tensor::full(rw.h_pre.shape(), 0.25), 1e-6, &format!("{label} H_pre"));
        // H_post is bitwise exact 0.0.
        assert!(f32s(&rw.h_post).iter().all(|&v| v == 0.0), "{label} H_post should be exact 0");
        // Residual identity holds even with a loud non-zero branch.
        let y = mhc.forward_with(x, |u| Ok(u.mul_scalar(7.5)?.add_scalar(-3.0)?)).unwrap();
        close(&y, x, 1e-5, &format!("{label} step-0 identity"));
    }

    // expand_streams / collapse_streams round-trip.
    let single = randn(&[2, 6, 3, 3], &mut rng);
    let expanded = ManifoldHyperConnect::expand_streams(&single, 4).unwrap();
    assert_eq!(expanded.dims(), &[2, 4, 6, 3, 3]);
    close(&ManifoldHyperConnect::collapse_streams(&expanded).unwrap(), &single, 1e-6, "expand/collapse");

    // 2. Determinism check.
    let a = ManifoldHyperConnect::new(ManifoldHyperConnectConfig::new(4).dynamic(6), &mut Rng::seed(77));
    let b = ManifoldHyperConnect::new(ManifoldHyperConnectConfig::new(4).dynamic(6), &mut Rng::seed(77));
    assert_eq!(bits(&a.forward(&x5).unwrap()), bits(&b.forward(&x5).unwrap()));

    // 3. Static ManifoldHyperConnect finite-difference grad check (x + res_bias + pre_bias + post_bias).
    let cfg_s = ManifoldHyperConnectConfig::new(3).sinkhorn_iters(10);
    let ins_s = [
        randn(&[2, 3, 4], &mut rng),
        Tensor::randn([3, 3], 0.0, 0.5, &mut rng),
        Tensor::randn([3], 0.0, 0.5, &mut rng),
        Tensor::randn([3], 0.0, 0.4, &mut rng),
    ];
    gc(&ins_s, &opts, |v| {
        let m = ManifoldHyperConnect::from_parts(cfg_s, v[1].clone(), v[2].clone(), v[3].clone(), None)?;
        m.forward_with(&v[0], |u| Ok(u.silu()?))
    });

    // 4. Dynamic ManifoldHyperConnect grad checks on tokens [B, N, T, D] and spatial [B, N, C, H, W].
    let cfg_d = ManifoldHyperConnectConfig::new(3).dynamic(4).sinkhorn_iters(10);
    let ins_d = [
        randn(&[2, 3, 3, 4], &mut rng),                 // x_tokens
        Tensor::randn([3, 3], 0.0, 0.4, &mut rng),      // res_bias
        Tensor::randn([3], 0.0, 0.4, &mut rng),         // pre_bias
        Tensor::randn([3], 0.0, 0.4, &mut rng),         // post_bias
        Tensor::rand_uniform([12], 0.5, 1.5, &mut rng), // dyn.norm.weight
        Tensor::randn([15, 12], 0.0, 0.3, &mut rng),    // dyn.proj.weight
        Tensor::from_slice(&[0.35f32], [1]).unwrap(),   // alpha_res
        Tensor::from_slice(&[-0.25f32], [1]).unwrap(),  // alpha_pre
        Tensor::from_slice(&[0.4f32], [1]).unwrap(),    // alpha_post
    ];
    gc(&ins_d, &opts, |v| {
        let dr = DynamicRouter {
            norm: RmsNorm::from_tensors(12, Some(v[4].clone()), RMS_NORM_EPS)?,
            proj: Linear::from_tensors(v[5].clone(), None)?,
            alpha_res: v[6].clone(),
            alpha_pre: v[7].clone(),
            alpha_post: v[8].clone(),
        };
        let m = ManifoldHyperConnect::from_parts(cfg_d, v[1].clone(), v[2].clone(), v[3].clone(), Some(dr))?;
        m.forward_tokens(&v[0], |u| Ok(u.tanh()?))
    });

    let mut ins_sp = ins_d;
    ins_sp[0] = randn(&[2, 3, 4, 2, 2], &mut rng);
    gc(&ins_sp, &opts, |v| {
        let dr = DynamicRouter {
            norm: RmsNorm::from_tensors(12, Some(v[4].clone()), RMS_NORM_EPS)?,
            proj: Linear::from_tensors(v[5].clone(), None)?,
            alpha_res: v[6].clone(),
            alpha_pre: v[7].clone(),
            alpha_post: v[8].clone(),
        };
        let m = ManifoldHyperConnect::from_parts(cfg_d, v[1].clone(), v[2].clone(), v[3].clone(), Some(dr))?;
        m.forward_spatial(&v[0], |u| Ok(u.silu()?))
    });

    // 5. Module tree, complete StandardGroups membership (biases/gates in `bn`, only dyn.proj in `decay`),
    //    overflow checks, and validation errors.
    fn group_names(v: &[(String, Tensor)]) -> Vec<&str> {
        v.iter().map(|(n, _)| n.as_str()).collect()
    }
    let mhc_static = ManifoldHyperConnect::new(ManifoldHyperConnectConfig::new(4), &mut rng);
    let sg_static = StandardGroups::from_module(&mhc_static);
    assert_eq!(group_names(&sg_static.bn), ["res_bias", "pre_bias", "post_bias"]);
    assert!(sg_static.decay.is_empty() && sg_static.bias.is_empty());

    let sg = StandardGroups::from_module(&mhc_dyn);
    assert_eq!(
        group_names(&sg.bn),
        [
            "res_bias",
            "pre_bias",
            "post_bias",
            "dyn.alpha_res",
            "dyn.alpha_pre",
            "dyn.alpha_post",
            "dyn.norm.weight"
        ]
    );
    assert_eq!(group_names(&sg.decay), ["dyn.proj.weight"]);
    assert!(sg.bias.is_empty());

    assert!(ManifoldHyperConnect::try_new(ManifoldHyperConnectConfig::new(0), &mut rng).is_err());
    assert!(
        ManifoldHyperConnect::try_new(ManifoldHyperConnectConfig::new(4).sinkhorn_iters(0), &mut rng)
            .is_err()
    );
    assert!(ManifoldHyperConnect::try_new(ManifoldHyperConnectConfig::new(4).dynamic(0), &mut rng).is_err());
    assert!(
        ManifoldHyperConnect::try_new(
            ManifoldHyperConnectConfig::new(100_000).dynamic(usize::MAX / 100_000),
            &mut rng
        )
        .is_err()
    );
    assert!(
        ManifoldHyperConnect::try_new(
            ManifoldHyperConnectConfig::new(1).dynamic(isize::MAX as usize / 4 + 1),
            &mut rng
        )
        .is_err()
    );
    assert!(mhc_dyn.forward_spatial(&x4, |u| Ok(u.clone())).is_err());
    assert!(mhc_dyn.forward_tokens(&x5, |u| Ok(u.clone())).is_err());
    assert!(ManifoldHyperConnect::collapse_streams(&Tensor::zeros([2, 0, 4])).is_err());
    // Mismatched RoutingWeights batch/shape and non-float branch_out are rejected explicitly.
    let w_bad = mhc_dyn.routing_weights(&randn(&[3, 4, 6], &mut rng)).unwrap();
    assert!(mhc_dyn.read(&randn(&[2, 4, 6], &mut rng), &w_bad).is_err());
    let w_ok = mhc_dyn.routing_weights(&randn(&[2, 4, 6], &mut rng)).unwrap();
    assert!(
        mhc_dyn
            .mix_and_write(
                &randn(&[2, 4, 6], &mut rng),
                &Tensor::from_slice(&[1i64; 12], [2, 6]).unwrap(),
                &w_ok
            )
            .is_err()
    );
    // from_parts rejects biased dyn.proj.
    let bad_dr = DynamicRouter {
        norm: RmsNorm::new(12).unwrap(),
        proj: Linear::new(12, 15, true, &mut rng),
        alpha_res: Tensor::zeros([1]),
        alpha_pre: Tensor::zeros([1]),
        alpha_post: Tensor::zeros([1]),
    };
    assert!(
        ManifoldHyperConnect::from_parts(
            ManifoldHyperConnectConfig::new(3).dynamic(4),
            Tensor::zeros([3, 3]),
            Tensor::zeros([3]),
            Tensor::zeros([3]),
            Some(bad_dr)
        )
        .is_err()
    );
}

#[test]
fn diff_mha_noise_cancellation_rope_masks_and_grad_checks() {
    let mut rng = Rng::seed(4040);
    let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 4040 };

    // 1. Depth schedule and exact algebraic lambda value.
    assert!((diff_attn_lambda_init(0) - 0.2).abs() < 1e-6);
    assert!(diff_attn_lambda_init(5) > diff_attn_lambda_init(0) && diff_attn_lambda_init(50) < 0.8);

    let cfg = DiffMultiHeadAttentionConfig::new(16, 2).layer_index(1);
    let dmha = DiffMultiHeadAttention::new(cfg, &mut rng);
    assert_eq!((dmha.qk_head_dim(), dmha.v_head_dim()), (4, 8));
    let dot = |a: &Tensor, b: &Tensor| -> f32 { f32s(a).iter().zip(f32s(b)).map(|(x, y)| x * y).sum() };
    let expected_lam = dot(&dmha.lambda_q1, &dmha.lambda_k1).exp()
        - dot(&dmha.lambda_q2, &dmha.lambda_k2).exp()
        + cfg.lambda_init;
    assert!((dmha.lambda().unwrap().item::<f32>().unwrap() - expected_lam).abs() < 1e-5);

    // 2. Common-mode noise cancellation: zero Q/K projections make A1 == A2 (uniform); with lambda == 1.0
    //    (e.g., q1=k1=q2=k2=0 and lambda_init=0.0, or tuned q1·k1 = ln(2), q2·k2 = 0 -> lam = 2 - 1 + 0 = 1),
    //    (A1 - lambda * A2) V cancels identically to zero!
    let cancel_cfg = DiffMultiHeadAttentionConfig::new(8, 1).qk_norm(false).bias(false).lambda_init(0.0);
    let mut qkv_w = vec![0.0f32; 24 * 8];
    // Non-zero V projection only (last 8 rows), Q = K = 0 so A1 == A2 == uniform.
    for r in 16..24 {
        qkv_w[r * 8 + (r - 16)] = 1.0;
    }
    let ln2 = 2.0f32.ln();
    let cancel = DiffMultiHeadAttention::from_parts(
        cancel_cfg,
        Linear::from_tensors(Tensor::from_vec(qkv_w, [24, 8]).unwrap(), None).unwrap(),
        None,
        None,
        RmsNorm::new(8).unwrap(),
        Linear::from_tensors(Tensor::ones([8, 8]), None).unwrap(),
        Tensor::from_slice(&[ln2, 0.0, 0.0, 0.0], [4]).unwrap(),
        Tensor::from_slice(&[1.0, 0.0, 0.0, 0.0], [4]).unwrap(),
        Tensor::zeros([4]),
        Tensor::zeros([4]),
    )
    .unwrap();
    assert!((cancel.lambda().unwrap().item::<f32>().unwrap() - 1.0).abs() < 1e-6);
    let y_cancel = cancel.forward(&randn(&[2, 5, 8], &mut rng)).unwrap();
    assert!(f32s(&y_cancel).iter().all(|&v| v.abs() < 1e-5), "common-mode attention should cancel to 0");

    // 2b. Large equal lambda vectors (dot = 90) avoid inf - inf = NaN and evaluate cleanly to lambda_init.
    let stable_lam = DiffMultiHeadAttention::from_parts(
        DiffMultiHeadAttentionConfig::new(8, 1).qk_norm(false).bias(false).lambda_init(0.35),
        Linear::new(8, 24, false, &mut rng),
        None,
        None,
        RmsNorm::new(8).unwrap(),
        Linear::new(8, 8, false, &mut rng),
        Tensor::from_slice(&[90.0f32, 0.0, 0.0, 0.0], [4]).unwrap(),
        Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0], [4]).unwrap(),
        Tensor::from_slice(&[90.0f32, 0.0, 0.0, 0.0], [4]).unwrap(),
        Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0], [4]).unwrap(),
    )
    .unwrap();
    let lam_val = stable_lam.lambda().unwrap().item::<f32>().unwrap();
    assert!(lam_val.is_finite() && (lam_val - 0.35).abs() < 1e-6, "expected finite 0.35, got {lam_val}");
    let y_stable = stable_lam.forward(&randn(&[1, 3, 8], &mut rng)).unwrap();
    assert!(f32s(&y_stable).iter().all(|v| v.is_finite()));

    // 2c. Asymmetric extreme lambda dots (90, 0) stay finite through F32 subln (including F16 subln weight).
    let asym_lam = DiffMultiHeadAttention::from_parts(
        DiffMultiHeadAttentionConfig::new(8, 1).qk_norm(false).bias(false).lambda_init(0.2),
        Linear::new(8, 24, false, &mut rng),
        None,
        None,
        RmsNorm::new(8).unwrap(),
        Linear::new(8, 8, false, &mut rng),
        Tensor::from_slice(&[90.0f32, 0.0, 0.0, 0.0], [4]).unwrap(),
        Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0], [4]).unwrap(),
        Tensor::zeros([4]),
        Tensor::zeros([4]),
    )
    .unwrap();
    let x_asym = randn(&[1, 3, 8], &mut rng);
    let y_asym = asym_lam.forward(&x_asym).unwrap();
    assert!(f32s(&y_asym).iter().all(|v| v.is_finite()), "asymmetric extreme lambda overflowed in F32");
    {
        let _g = no_grad();
        let mut subln_f16 = RmsNorm::new(8).unwrap();
        subln_f16.to_dtype(DType::F16).unwrap();
        let asym_subln_f16 = DiffMultiHeadAttention::from_parts(
            DiffMultiHeadAttentionConfig::new(8, 1).qk_norm(false).bias(false).lambda_init(0.2),
            Linear::from_tensors(asym_lam.qkv.weight.detach(), None).unwrap(),
            None,
            None,
            subln_f16,
            Linear::from_tensors(asym_lam.out_proj.weight.detach(), None).unwrap(),
            asym_lam.lambda_q1.detach(),
            asym_lam.lambda_k1.detach(),
            asym_lam.lambda_q2.detach(),
            asym_lam.lambda_k2.detach(),
        )
        .unwrap();
        let y_f16_w = asym_subln_f16.forward(&x_asym).unwrap();
        assert!(f32s(&y_f16_w).iter().all(|v| v.is_finite()), "F16 subln weight failed or overflowed");
    }

    // 2d. Large-offset unnormalized training logits (qk_norm=false, equal ~1e8 scores) keep exact
    //     finite gradients (no FlashAttention LSE cancellation during training).
    let no_qkn_cfg = DiffMultiHeadAttentionConfig::new(8, 1).qk_norm(false).bias(false).lambda_init(0.2);
    let mut big_w = vec![0.0f32; 24 * 8];
    for i in 0..8 {
        big_w[i * 8 + i] = 1.0;
        big_w[(8 + i) * 8 + i] = 1.0;
        big_w[(16 + i) * 8 + i] = 1.0;
    }
    let big_m = DiffMultiHeadAttention::from_parts(
        no_qkn_cfg,
        Linear::from_tensors(Tensor::from_vec(big_w, [24, 8]).unwrap(), None).unwrap(),
        None,
        None,
        RmsNorm::new(8).unwrap(),
        Linear::new(8, 8, false, &mut rng),
        Tensor::zeros([4]),
        Tensor::zeros([4]),
        Tensor::zeros([4]),
        Tensor::zeros([4]),
    )
    .unwrap();
    let x_big = Tensor::full([1, 2, 8], 1e4).requires_grad_();
    let y_big = big_m.forward(&x_big).unwrap();
    let g_big = y_big.sum_all().unwrap().backward().unwrap();
    assert!(f32s(&y_big).iter().chain(&f32s(g_big.get(&x_big).unwrap())).all(|v| v.is_finite()));

    // 3. out_zero_init produces exact zeros; determinism holds; no_grad FlashAttention matches dense masked path.
    let z =
        DiffMultiHeadAttention::new(DiffMultiHeadAttentionConfig::new(16, 2).out_zero_init(true), &mut rng);
    assert!(f32s(&z.forward(&randn(&[2, 4, 16], &mut rng)).unwrap()).iter().all(|&v| v == 0.0));
    let d_a = DiffMultiHeadAttention::new(cfg, &mut Rng::seed(99));
    let d_b = DiffMultiHeadAttention::new(cfg, &mut Rng::seed(99));
    let x_seq = randn(&[2, 4, 16], &mut rng);
    assert_eq!(bits(&d_a.forward(&x_seq).unwrap()), bits(&d_b.forward(&x_seq).unwrap()));
    let zero_mask = Tensor::zeros([1, 1, 4, 4]);
    let (y_flash_ng, y_dense_ng) = {
        let _g = no_grad();
        (dmha.forward(&x_seq).unwrap(), dmha.forward_with(&x_seq, None, None, Some(&zero_mask)).unwrap())
    };
    close(&y_flash_ng, &y_dense_ng, 1e-5, "flash vs dense unmasked no_grad");

    // 4. Causal flag matches explicit upper-triangular -inf mask, and fully masked rows stay finite.
    let mut mv = vec![0.0f32; 16];
    for i in 0..4 {
        mv[i * 4 + i + 1..(i + 1) * 4].fill(f32::NEG_INFINITY);
    }
    let y_man =
        dmha.forward_with(&x_seq, None, None, Some(&Tensor::from_vec(mv, [1, 1, 4, 4]).unwrap())).unwrap();
    let dmha_c = DiffMultiHeadAttention::new(cfg.causal(true), &mut rng);
    copy_module(&dmha_c, &dmha);
    close(&y_man, &dmha_c.forward(&x_seq).unwrap(), 1e-5, "diff causal");

    let mut pv = vec![0.0f32; 16];
    pv[12..16].fill(f32::NEG_INFINITY);
    let x_pad = randn(&[1, 4, 16], &mut rng).requires_grad_();
    let y_pad =
        dmha.forward_with(&x_pad, None, None, Some(&Tensor::from_vec(pv, [1, 1, 4, 4]).unwrap())).unwrap();
    let g_pad = y_pad.sum_all().unwrap().backward().unwrap();
    assert!(f32s(&y_pad).iter().chain(&f32s(g_pad.get(&x_pad).unwrap())).all(|v| v.is_finite()));

    // 5. Full parameter finite-difference grad check with causal + 1-D RoPE.
    let cfg_gc = DiffMultiHeadAttentionConfig::new(8, 1).qk_norm(true).causal(true).layer_index(2);
    let m_gc = DiffMultiHeadAttention::new(cfg_gc, &mut rng);
    let rope = RoPE::new(4, 16).unwrap();
    let ins = [
        randn(&[2, 4, 8], &mut rng),
        m_gc.qkv.weight.detach(),
        m_gc.qkv.bias.as_ref().unwrap().detach(),
        m_gc.q_norm.as_ref().unwrap().weight.as_ref().unwrap().detach(),
        m_gc.k_norm.as_ref().unwrap().weight.as_ref().unwrap().detach(),
        m_gc.subln.weight.as_ref().unwrap().detach(),
        m_gc.out_proj.weight.detach(),
        m_gc.out_proj.bias.as_ref().unwrap().detach(),
        m_gc.lambda_q1.detach(),
        m_gc.lambda_k1.detach(),
        m_gc.lambda_q2.detach(),
        m_gc.lambda_k2.detach(),
    ];
    gc(&ins, &opts, |v| {
        DiffMultiHeadAttention::from_parts(
            cfg_gc,
            Linear::from_tensors(v[1].clone(), Some(v[2].clone()))?,
            Some(RmsNorm::from_tensors(4, Some(v[3].clone()), RMS_NORM_EPS)?),
            Some(RmsNorm::from_tensors(4, Some(v[4].clone()), RMS_NORM_EPS)?),
            RmsNorm::from_tensors(8, Some(v[5].clone()), RMS_NORM_EPS)?,
            Linear::from_tensors(v[6].clone(), Some(v[7].clone()))?,
            v[8].clone(),
            v[9].clone(),
            v[10].clone(),
            v[11].clone(),
        )?
        .forward_with(&v[0], Some(&rope), None, None)
    });

    // 6. 2-D spatial differential attention with RoPE2d + distinct custom qk_head_dim (8 != default 4)
    //    and non-multiple qk_head_dim (6 vs v_head_dim=8) dense fallback + no_grad query tiling.
    let dmha2d = DiffMultiHeadAttention::new(
        DiffMultiHeadAttentionConfig::new(16, 2).qk_head_dim(8).bias(false),
        &mut rng,
    );
    assert_eq!((dmha2d.qk_head_dim(), dmha2d.v_head_dim()), (8, 8));
    let rope2d = RoPE2d::new(8, 4, 4).unwrap();
    let x2d = randn(&[1, 16, 2, 3], &mut rng);
    let y2d = dmha2d.forward_2d(&x2d, Some(&rope2d)).unwrap();
    assert!(y2d.is_contiguous() && y2d.dims() == [1, 16, 2, 3]);
    gc(&[x2d], &opts, |v| dmha2d.forward_2d(&v[0], Some(&rope2d)));

    let dmha_nonmult = DiffMultiHeadAttention::new(
        DiffMultiHeadAttentionConfig::new(16, 2).qk_head_dim(6).causal(true),
        &mut rng,
    );
    assert_eq!((dmha_nonmult.qk_head_dim(), dmha_nonmult.v_head_dim()), (6, 8));
    gc(&[randn(&[1, 4, 16], &mut rng)], &opts, |v| dmha_nonmult.forward(&v[0]));
    // Query-tiled no_grad path (N = 260 > 256) matches dense full-sequence path under grad mode.
    let x_long = randn(&[1, 260, 16], &mut rng);
    let y_dense = dmha_nonmult.forward(&x_long).unwrap();
    let y_tiled = {
        let _g = no_grad();
        dmha_nonmult.forward(&x_long).unwrap()
    };
    close(&y_tiled, &y_dense, 1e-5, "diff_mha query-tiled inference");

    // 7. StandardGroups places lambda_*, q_norm, k_norm, and subln weights into `bn` (no weight decay).
    fn dmha_names(v: &[(String, Tensor)]) -> Vec<&str> {
        v.iter().map(|(n, _)| n.as_str()).collect()
    }
    let sg = StandardGroups::from_module(&dmha);
    assert_eq!(
        dmha_names(&sg.bn),
        [
            "lambda_q1",
            "lambda_k1",
            "lambda_q2",
            "lambda_k2",
            "q_norm.weight",
            "k_norm.weight",
            "subln.weight"
        ]
    );
    assert_eq!(dmha_names(&sg.decay), ["qkv.weight", "out_proj.weight"]);
    assert_eq!(dmha_names(&sg.bias), ["qkv.bias", "out_proj.bias"]);

    // 8. Validation errors.
    assert!(DiffMultiHeadAttention::try_new(DiffMultiHeadAttentionConfig::new(10, 2), &mut rng).is_err());
    assert!(
        DiffMultiHeadAttention::try_new(DiffMultiHeadAttentionConfig::new(8, 2).lambda_init(1.0), &mut rng)
            .is_err()
    );
    assert!(
        DiffMultiHeadAttention::try_new(DiffMultiHeadAttentionConfig::new(8, 2).qk_head_dim(0), &mut rng)
            .is_err()
    );
    assert!(dmha.forward_with(&x_seq, Some(&rope), Some((&rope2d, 2, 2)), None).is_err());
}

#[test]
fn looped_step_modulator_identity_determinism_and_grad_checks() {
    let mut rng = Rng::seed(5050);
    let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 5050 };

    // 1. Exact bitwise step-0 (and every step) identity at initialisation + minimal parameter count.
    let lsm = LoopedStepModulator::new(8, 12, 6, &mut rng).unwrap();
    assert_eq!(lsm.num_parameters(), 8 * 12 + 12 * 12 + 12);
    let x4 = randn(&[2, 6, 3, 3], &mut rng);
    let x3 = randn(&[2, 5, 6], &mut rng);
    for k in 0..8 {
        assert_eq!(bits(&lsm.modulate_4d(&x4, k).unwrap()), bits(&x4));
        assert_eq!(bits(&lsm.modulate_3d(&x3, k).unwrap()), bits(&x3));
        assert_eq!(bits(&lsm.modulate(&x4, k).unwrap()), bits(&x4));
        assert_eq!(bits(&lsm.modulate(&x3, k).unwrap()), bits(&x3));
    }
    let steps = Tensor::from_slice(&[0i64, 3], [2]).unwrap();
    assert_eq!(bits(&lsm.modulate_4d_steps(&x4, &steps).unwrap()), bits(&x4));
    assert_eq!(bits(&lsm.modulate_3d_steps(&x3, &steps).unwrap()), bits(&x3));

    // 2. Non-zero projection: distinct steps differ, batched matches scalar, and determinism holds.
    let lsm_a = LoopedStepModulator::from_parts(
        Embedding::new(6, 8, &mut Rng::seed(11)).unwrap(),
        Linear::new(8, 12, true, &mut Rng::seed(12)),
    )
    .unwrap();
    let lsm_b = LoopedStepModulator::from_parts(
        Embedding::new(6, 8, &mut Rng::seed(11)).unwrap(),
        Linear::new(8, 12, true, &mut Rng::seed(12)),
    )
    .unwrap();
    let y0 = lsm_a.modulate_4d(&x4, 0).unwrap();
    let y3 = lsm_a.modulate_4d(&x4, 3).unwrap();
    assert_eq!(bits(&y0), bits(&lsm_b.modulate_4d(&x4, 0).unwrap()));
    assert_ne!(bits(&y0), bits(&y3));
    let batched = lsm_a.modulate_4d_steps(&x4, &steps).unwrap();
    close(&batched.narrow(0, 0, 1).unwrap(), &y0.narrow(0, 0, 1).unwrap(), 1e-6, "batch step 0");
    close(&batched.narrow(0, 1, 1).unwrap(), &y3.narrow(0, 1, 1).unwrap(), 1e-6, "batch step 3");

    // 3. Finite-difference grad checks on x, step_embed.weight, proj.weight, proj.bias (4-D, 3-D, batched).
    let ew = Tensor::randn([6, 8], 0.0, 0.5, &mut rng);
    let pw = Tensor::randn([12, 8], 0.0, 0.3, &mut rng);
    let pb = Tensor::randn([12], 0.0, 0.3, &mut rng);
    gc(&[x4.clone(), ew.clone(), pw.clone(), pb.clone()], &opts, |v| {
        LoopedStepModulator::from_parts(
            Embedding::from_tensor(v[1].clone())?,
            Linear::from_tensors(v[2].clone(), Some(v[3].clone()))?,
        )?
        .modulate_4d(&v[0], 2)
    });
    gc(&[x3, ew.clone(), pw.clone(), pb.clone()], &opts, |v| {
        LoopedStepModulator::from_parts(
            Embedding::from_tensor(v[1].clone())?,
            Linear::from_tensors(v[2].clone(), Some(v[3].clone()))?,
        )?
        .modulate_3d(&v[0], 4)
    });
    gc(&[x4.clone(), ew, pw, pb], &opts, |v| {
        LoopedStepModulator::from_parts(
            Embedding::from_tensor(v[1].clone())?,
            Linear::from_tensors(v[2].clone(), Some(v[3].clone()))?,
        )?
        .modulate_4d_steps(&v[0], &steps)
    });

    // 4. Validation errors, constructor overflow checks, and out-of-range batched step indices.
    assert!(LoopedStepModulator::new(0, 8, 6, &mut rng).is_err());
    assert!(LoopedStepModulator::new(4, 0, 6, &mut rng).is_err());
    assert!(LoopedStepModulator::new(4, 8, 0, &mut rng).is_err());
    assert!(LoopedStepModulator::new(usize::MAX / 2 + 1, 2, 1, &mut rng).is_err());
    assert!(LoopedStepModulator::new(4, usize::MAX / 2 + 1, 2, &mut rng).is_err());
    assert!(LoopedStepModulator::new(isize::MAX as usize / 4 + 1, 1, 1, &mut rng).is_err());
    assert!(lsm.modulate_4d(&x4, 8).is_err());
    assert!(lsm.modulate(&Tensor::zeros([2, 6]), 0).is_err());
    assert!(lsm.modulate_4d_steps(&x4, &Tensor::from_slice(&[0i64], [1]).unwrap()).is_err());
    let lsm4 = LoopedStepModulator::new(4, 8, 6, &mut rng).unwrap();
    assert!(lsm4.modulate_4d_steps(&x4, &Tensor::from_slice(&[0i64, 4], [2]).unwrap()).is_err());
    assert!(lsm4.modulate_4d_steps(&x4, &Tensor::from_slice(&[-1i64, 2], [2]).unwrap()).is_err());
    assert!(lsm4.modulate_4d_steps(&x4, &Tensor::from_slice(&[0u32, 4], [2]).unwrap()).is_err());
    assert!(lsm4.modulate_4d_steps_checked(&x4, &Tensor::from_slice(&[0i64, 3], [2]).unwrap()).is_ok());

    // 5. End-to-end `.folo` weights round-trip covering all three frontier layers.
    struct FrontierBundle {
        mhc: ManifoldHyperConnect,
        dmha: DiffMultiHeadAttention,
        lsm: LoopedStepModulator,
    }
    impl Module for FrontierBundle {
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
            f("mhc", &self.mhc);
            f("dmha", &self.dmha);
            f("lsm", &self.lsm);
        }
    }
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct BundleCfg {
        family: String,
        spec: u32,
    }
    let dir = TestDir::new("nn-frontier-layers-io");
    let path = dir.join("frontier.folo");
    let src = FrontierBundle {
        mhc: ManifoldHyperConnect::new(ManifoldHyperConnectConfig::new(3).dynamic(8), &mut Rng::seed(701)),
        dmha: DiffMultiHeadAttention::new(DiffMultiHeadAttentionConfig::new(8, 2), &mut Rng::seed(702)),
        lsm: LoopedStepModulator::new(4, 6, 8, &mut Rng::seed(703)).unwrap(),
    };
    let meta = CustomMetadata::new(
        TaskKind::World,
        FileKind::Weights,
        "frontier-bundle",
        BundleCfg { family: "folo-frontier".into(), spec: 1 },
    )
    .unwrap();
    save_weights_any(&path, &FileMetadata::from(meta), &src).unwrap();
    let file = FoloFile::open(&path).unwrap();
    let dst = FrontierBundle {
        mhc: ManifoldHyperConnect::new(ManifoldHyperConnectConfig::new(3).dynamic(8), &mut Rng::seed(801)),
        dmha: DiffMultiHeadAttention::new(DiffMultiHeadAttentionConfig::new(8, 2), &mut Rng::seed(802)),
        lsm: LoopedStepModulator::new(4, 6, 8, &mut Rng::seed(803)).unwrap(),
    };
    let rep = file.load_for_inference(&dst).unwrap();
    assert!(rep.missing.is_empty() && rep.skipped.is_empty());
    let xb = randn(&[2, 3, 4, 8], &mut rng);
    let _g = no_grad();
    assert_eq!(
        bits(&dst.mhc.forward_tokens(&xb, |u| dst.lsm.modulate_3d(&dst.dmha.forward(u)?, 2)).unwrap()),
        bits(&src.mhc.forward_tokens(&xb, |u| src.lsm.modulate_3d(&src.dmha.forward(u)?, 2)).unwrap()),
    );
}

#[test]
fn gpu_frontier_layers_parity_and_amp() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(6060);
    let up = |t: &Tensor| t.to_device(dev).unwrap();

    // 1. sinkhorn_birkhoff GPU forward/backward parity.
    let lc = Tensor::randn([2, 4, 4], 0.0, 1.0, &mut rng).requires_grad_();
    let lg = up(&lc.detach()).requires_grad_();
    let wc = randn(&[2, 4, 4], &mut rng);
    let wg = up(&wc);
    let pc = sinkhorn_birkhoff(&lc, 15).unwrap();
    let pg = sinkhorn_birkhoff(&lg, 15).unwrap();
    close(&pg, &pc, 1e-4, "gpu sinkhorn");
    let glc = pc.mul(&wc).unwrap().sum_all().unwrap().backward().unwrap();
    let glg = pg.mul(&wg).unwrap().sum_all().unwrap().backward().unwrap();
    close(glg.get(&lg).unwrap(), glc.get(&lc).unwrap(), 1e-3, "gpu sinkhorn grad");

    // 2. Dynamic ManifoldHyperConnect GPU forward/backward parity + AMP.
    let mhc_c = ManifoldHyperConnect::new(ManifoldHyperConnectConfig::new(4).dynamic(8), &mut rng);
    {
        let _g = no_grad();
        let dr = mhc_c.dynamic.as_ref().unwrap();
        dr.alpha_res.fill_assign(0.3).unwrap();
        dr.alpha_pre.fill_assign(0.2).unwrap();
        dr.alpha_post.fill_assign(0.25).unwrap();
        mhc_c.post_bias.copy_from(&Tensor::randn([4], 0.0, 0.3, &mut rng)).unwrap();
    }
    let mut mhc_g =
        ManifoldHyperConnect::new(ManifoldHyperConnectConfig::new(4).dynamic(8), &mut Rng::seed(1));
    copy_module(&mhc_g, &mhc_c);
    mhc_g.to_device(dev).unwrap();
    let xc = randn(&[2, 4, 8, 3, 3], &mut rng).requires_grad_();
    let xg = up(&xc.detach()).requires_grad_();
    let yc = mhc_c.forward_spatial(&xc, |u| Ok(u.silu()?)).unwrap();
    let yg = mhc_g.forward_spatial(&xg, |u| Ok(u.silu()?)).unwrap();
    close(&yg, &yc, 1e-4, "gpu mhc");
    let g_mc = yc.sum_all().unwrap().backward().unwrap();
    let g_mg = yg.sum_all().unwrap().backward().unwrap();
    close(g_mg.get(&xg).unwrap(), g_mc.get(&xc).unwrap(), 2e-3, "gpu mhc gx");
    {
        let _a = autocast();
        let ya = mhc_g.forward_spatial(&xg, |u| Ok(u.silu()?)).unwrap();
        close(&ya, &yc, 2e-2, "amp mhc");
        let ga = ya.sum_all().unwrap().backward().unwrap();
        assert!(f32s(ga.get(&xg).unwrap()).iter().all(|v| v.is_finite()));
    }

    // 3. DiffMultiHeadAttention + RoPE2d GPU parity + AMP.
    let cfg = DiffMultiHeadAttentionConfig::new(16, 2).layer_index(1);
    let dc = DiffMultiHeadAttention::new(cfg, &mut rng);
    let mut dg = DiffMultiHeadAttention::new(cfg, &mut Rng::seed(2));
    copy_module(&dg, &dc);
    dg.to_device(dev).unwrap();
    let rc = RoPE2d::new(4, 4, 4).unwrap();
    let mut rg = RoPE2d::new(4, 4, 4).unwrap();
    rg.to_device(dev).unwrap();
    let fmc = randn(&[2, 16, 3, 3], &mut rng).requires_grad_();
    let fmg = up(&fmc.detach()).requires_grad_();
    let ydc = dc.forward_2d(&fmc, Some(&rc)).unwrap();
    let ydg = dg.forward_2d(&fmg, Some(&rg)).unwrap();
    close(&ydg, &ydc, 1e-4, "gpu diff_mha");
    let gdc = ydc.sum_all().unwrap().backward().unwrap();
    let gdg = ydg.sum_all().unwrap().backward().unwrap();
    close(gdg.get(&fmg).unwrap(), gdc.get(&fmc).unwrap(), 2e-3, "gpu diff_mha gx");
    {
        let _a = autocast();
        let yda = dg.forward_2d(&fmg, Some(&rg)).unwrap();
        close(&yda, &ydc, 3e-2, "amp diff_mha");
        let gda = yda.sum_all().unwrap().backward().unwrap();
        assert!(f32s(gda.get(&fmg).unwrap()).iter().all(|v| v.is_finite()));
        // Masked vs unmasked AMP no_grad parity on large base values (no F16 pre-subtraction rounding).
        let _g = no_grad();
        let mut hi = vec![1024.0f32; 16];
        hi.extend([1025.0f32; 16]);
        let x_hi = up(&Tensor::from_slice(&hi, [1, 2, 16]).unwrap());
        let zmask = up(&Tensor::zeros([1, 1, 2, 2]));
        let yf = dg.forward(&x_hi).unwrap();
        let ym = dg.forward_with(&x_hi, None, None, Some(&zmask)).unwrap();
        close(&yf, &ym, 5e-3, "amp diff_mha flash vs masked high-value");
        // Pure-F16 inference (`to_dtype(F16)`) keeps subln weight aligned to F32 without DTypeMismatch.
        let mut df16 = DiffMultiHeadAttention::new(cfg, &mut Rng::seed(21));
        copy_module(&df16, &dc);
        df16.to_device(dev).unwrap();
        df16.to_dtype(DType::F16).unwrap();
        let y_f16 = df16.forward(&x_hi.to_dtype(DType::F16).unwrap()).unwrap();
        assert_eq!(y_f16.dtype(), DType::F16);
        assert!(f32s(&y_f16).iter().all(|v| v.is_finite()));
        // Asymmetric (90, 0) lambda stays finite under GPU AMP (F32 subln before cast back).
        let mut ag = DiffMultiHeadAttention::from_parts(
            DiffMultiHeadAttentionConfig::new(8, 1).qk_norm(false).bias(false).lambda_init(0.2),
            Linear::new(8, 24, false, &mut Rng::seed(22)),
            None,
            None,
            RmsNorm::new(8).unwrap(),
            Linear::new(8, 8, false, &mut Rng::seed(23)),
            Tensor::from_slice(&[90.0f32, 0.0, 0.0, 0.0], [4]).unwrap(),
            Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0], [4]).unwrap(),
            Tensor::zeros([4]),
            Tensor::zeros([4]),
        )
        .unwrap();
        ag.to_device(dev).unwrap();
        let ya = ag.forward(&up(&randn(&[1, 3, 8], &mut Rng::seed(24)))).unwrap();
        assert!(f32s(&ya).iter().all(|v| v.is_finite()));
    }

    // 4. LoopedStepModulator GPU parity + AMP.
    let lsmc = LoopedStepModulator::from_parts(
        Embedding::new(4, 8, &mut rng).unwrap(),
        Linear::new(8, 32, true, &mut rng),
    )
    .unwrap();
    let mut lsmg = LoopedStepModulator::new(4, 8, 16, &mut Rng::seed(3)).unwrap();
    copy_module(&lsmg, &lsmc);
    lsmg.to_device(dev).unwrap();
    let ylc = lsmc.modulate_4d(&fmc, 2).unwrap();
    let ylg = lsmg.modulate_4d(&fmg, 2).unwrap();
    close(&ylg, &ylc, 1e-4, "gpu loop_mod");
    {
        let _a = autocast();
        let yla = lsmg.modulate_4d(&fmg, 2).unwrap();
        close(&yla, &ylc, 2e-2, "amp loop_mod");
        let gla = yla.sum_all().unwrap().backward().unwrap();
        assert!(f32s(gla.get(&fmg).unwrap()).iter().all(|v| v.is_finite()));
    }
    // GPU valid batched steps (zero-readback) match CPU, while checked path rejects max_steps and -1.
    let ok_steps_c = Tensor::from_slice(&[0i64, 3], [2]).unwrap();
    let ok_steps_g = up(&ok_steps_c);
    close(
        &lsmg.modulate_4d_steps(&fmg, &ok_steps_g).unwrap(),
        &lsmc.modulate_4d_steps(&fmc, &ok_steps_c).unwrap(),
        1e-4,
        "gpu loop_mod valid batched steps",
    );
    let bad_hi = up(&Tensor::from_slice(&[0i64, 4], [2]).unwrap());
    let bad_neg = up(&Tensor::from_slice(&[-1i64, 1], [2]).unwrap());
    assert!(lsmg.modulate_4d_steps_checked(&fmg, &bad_hi).is_err());
    assert!(lsmg.modulate_4d_steps_checked(&fmg, &bad_neg).is_err());
}
