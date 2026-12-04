//! World-model layers in `folo-nn`: finite-difference gradient checks, zero-init identities,
//! `KvCache` causal/branching equivalence, `StandardGroups` norm grouping, GPU parity +
//! `ForwardPlans::run_many` replay, and `FoloFile` (`TaskKind::World`) round-trip.

mod regressions;

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, save_weights_any};
use folo_nn::optim::StandardGroups;
use folo_nn::*;
use folo_test_support::TestDir;
use serde::{Deserialize, Serialize};

pub(crate) fn core(e: Error) -> folo_core::Error {
    match e {
        Error::Core(c) => c,
        other => folo_core::Error::InvalidArgument { op: "test", msg: other.to_string() },
    }
}

pub(crate) fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}

pub(crate) fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

#[track_caller]
pub(crate) fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let (g, w) = (f32s(got), f32s(want));
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol {atol}, rtol {rtol})"
        );
    }
}

pub(crate) fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

#[test]
fn validation_and_error_paths() {
    let mut rng = Rng::seed(1);
    assert!(PixelShuffle::new(0).is_err());
    assert!(PixelUnshuffle::new(0).is_err());
    assert!(GroupNorm::new(0, 8).is_err());
    assert!(GroupNorm::new(4, 0).is_err());
    assert!(GroupNorm::new(3, 8).is_err());
    assert!(GroupNorm::new(2, 8).unwrap().eps(-1e-5).is_err());
    assert!(GroupNorm::new(2, 8).unwrap().eps(f64::NAN).is_err());
    assert!(GroupNorm::new(2, 8).unwrap().eps(f64::INFINITY).is_err());
    assert!(LayerNorm::new(0).is_err());
    assert!(LayerNorm::new(4).unwrap().eps(-0.1).is_err());
    assert!(RmsNorm::new(0).is_err());
    assert!(RmsNorm::new(4).unwrap().eps(f64::NEG_INFINITY).is_err());
    assert!(Embedding::new(0, 4, &mut rng).is_err());
    assert!(Embedding::new(4, 0, &mut rng).is_err());
    assert!(Embedding::new(4, 4, &mut rng).unwrap().forward(&Tensor::zeros([2])).is_err());
    assert!(SinusoidalTimeEmbedding::new(0).is_err());
    assert!(SinusoidalTimeEmbedding::new(3).is_err());
    assert!(SinusoidalTimeEmbedding::new(4).unwrap().max_period(0.0).is_err());
    assert!(SinusoidalTimeEmbedding::new(4).unwrap().max_period(-10.0).is_err());
    assert!(SinusoidalTimeEmbedding::new(4).unwrap().max_period(f32::INFINITY).is_err());
    assert!(SinusoidalTimeEmbedding::new(4).unwrap().forward(&Tensor::zeros([2, 2])).is_err());
    assert!(FiLM::new(0, 4).is_err() && FiLM::new(4, 0).is_err());
    assert!(AdaLNZero::new(0, 4).is_err() && AdaLNZero::new(4, 0).is_err());
    assert!(RoPE::new(3, 8).is_err() && RoPE::new(4, 0).is_err() && RoPE::with_base(4, 8, 0.0).is_err());
    assert!(RoPE2d::new(6, 4, 4).is_err() && RoPE2d::new(8, 0, 4).is_err());
    assert!(MultiHeadAttention::try_new(MultiHeadAttentionConfig::new(10, 3), &mut rng).is_err());
    assert!(GRUCell::new(0, 4, &mut rng).is_err() && NormGRUCell::new(4, 0, &mut rng).is_err());

    let mha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng);
    let r1 = RoPE::new(4, 8).unwrap();
    let r2 = RoPE2d::new(4, 4, 4).unwrap();
    let x = Tensor::randn([1, 4, 8], 0.0, 1.0, &mut rng);
    assert!(mha.forward_with(&x, Some(&r1), Some((&r2, 2, 2)), None, None).is_err());
}

#[test]
fn simple_and_norm_grad_checks() {
    let mut rng = Rng::seed(10);
    let opts = GradCheck { max_checks: 24, ..Default::default() };

    let x = Tensor::randn([2, 3, 4], 0.0, 1.0, &mut rng);
    grad_check_with(|v| Activation::Gelu.forward(&v[0]).map_err(core), &[x], &opts).unwrap();
    assert_eq!(Activation::Gelu.unary_op(), Some(folo_core::UnaryOp::Gelu));

    let ps = PixelShuffle::new(2).unwrap();
    let pu = PixelUnshuffle::new(2).unwrap();
    let x4 = Tensor::randn([2, 8, 3, 3], 0.0, 1.0, &mut rng);
    let y4 = ps.forward(&x4).unwrap();
    assert_eq!(y4.dims(), &[2, 2, 6, 6]);
    assert_eq!(bits(&pu.forward(&y4).unwrap()), bits(&x4));
    grad_check_with(|v| ps.forward(&v[0]).map_err(core), std::slice::from_ref(&x4), &opts).unwrap();
    grad_check_with(|v| pu.forward(&v[0]).map_err(core), &[y4], &opts).unwrap();

    // GroupNorm (affine & non-affine)
    let x_gn = Tensor::randn([2, 6, 3, 3], 0.2, 1.0, &mut rng);
    let w_gn = Tensor::rand_uniform([6], 0.5, 1.5, &mut rng);
    let b_gn = Tensor::rand_uniform([6], -0.5, 0.5, &mut rng);
    grad_check_with(
        |v| {
            GroupNorm::from_tensors(2, 6, Some(v[1].clone()), Some(v[2].clone()), GROUP_NORM_EPS)
                .map_err(core)?
                .forward(&v[0])
                .map_err(core)
        },
        &[x_gn.clone(), w_gn, b_gn],
        &opts,
    )
    .unwrap();
    let gn_no_aff = GroupNorm::new(2, 6).unwrap().affine(false);
    assert!(gn_no_aff.named_parameters().is_empty());
    grad_check_with(|v| gn_no_aff.forward(&v[0]).map_err(core), &[x_gn], &opts).unwrap();

    // LayerNorm (affine & non-affine)
    let x_ln = Tensor::randn([2, 3, 5], -0.3, 1.2, &mut rng);
    let w_ln = Tensor::rand_uniform([5], 0.5, 1.5, &mut rng);
    let b_ln = Tensor::rand_uniform([5], -0.5, 0.5, &mut rng);
    grad_check_with(
        |v| {
            LayerNorm::from_tensors(5, Some(v[1].clone()), Some(v[2].clone()), LAYER_NORM_EPS)
                .map_err(core)?
                .forward(&v[0])
                .map_err(core)
        },
        &[x_ln.clone(), w_ln, b_ln],
        &opts,
    )
    .unwrap();
    let ln_no_aff = LayerNorm::new(5).unwrap().affine(false);
    assert!(ln_no_aff.named_parameters().is_empty());
    grad_check_with(|v| ln_no_aff.forward(&v[0]).map_err(core), std::slice::from_ref(&x_ln), &opts).unwrap();

    // RmsNorm (affine & non-affine)
    let w_rn = Tensor::rand_uniform([5], 0.5, 1.5, &mut rng);
    grad_check_with(
        |v| {
            RmsNorm::from_tensors(5, Some(v[1].clone()), RMS_NORM_EPS)
                .map_err(core)?
                .forward(&v[0])
                .map_err(core)
        },
        &[x_ln.clone(), w_rn],
        &opts,
    )
    .unwrap();
    let rn_no_aff = RmsNorm::new(5).unwrap().affine(false);
    assert!(rn_no_aff.named_parameters().is_empty());
    grad_check_with(|v| rn_no_aff.forward(&v[0]).map_err(core), &[x_ln], &opts).unwrap();
}

#[test]
fn embedding_and_sinusoidal_time_grad_checks() {
    let mut rng = Rng::seed(20);
    let opts = GradCheck { max_checks: 24, ..Default::default() };

    let emb = Embedding::new(7, 5, &mut rng).unwrap();
    let idx_0d = Tensor::from_slice(&[3i64], []).unwrap();
    let idx_1d = Tensor::from_slice(&[0u32, 3, 6, 3], [4]).unwrap();
    let idx_2d = Tensor::from_slice(&[1i64, 4, 2, 1, 6, 0], [2, 3]).unwrap();
    assert_eq!(emb.forward(&idx_0d).unwrap().dims(), &[5]);
    assert_eq!(emb.forward(&idx_1d).unwrap().dims(), &[4, 5]);
    assert_eq!(emb.forward(&idx_2d).unwrap().dims(), &[2, 3, 5]);

    for idx in [idx_0d, idx_1d, idx_2d] {
        let w = emb.weight.detach();
        grad_check_with(
            |v| Embedding::from_tensor(v[0].clone()).map_err(core)?.forward(&idx).map_err(core),
            &[w],
            &opts,
        )
        .unwrap();
    }

    let time_emb = SinusoidalTimeEmbedding::new(8).unwrap().max_period(1000.0).unwrap();
    assert_eq!(time_emb.named_buffers().len(), 1);
    assert_eq!(time_emb.named_buffers()[0].0, "freqs");
    assert!(time_emb.named_parameters().is_empty());

    let t1 = Tensor::from_slice(&[0.25f32, 1.5, 4.0], [3]).unwrap();
    let t2 = t1.reshape([3, 1]).unwrap();
    let e1 = time_emb.forward(&t1).unwrap();
    let e2 = time_emb.forward(&t2).unwrap();
    assert_eq!(e1.dims(), &[3, 8]);
    assert_eq!(bits(&e1), bits(&e2));
    grad_check_with(|v| time_emb.forward(&v[0]).map_err(core), &[t1], &opts).unwrap();
    grad_check_with(|v| time_emb.forward(&v[0]).map_err(core), &[t2], &opts).unwrap();
}

#[test]
fn film_and_adaln_zero_identity_and_grad_checks() {
    let mut rng = Rng::seed(30);
    let opts = GradCheck { max_checks: 24, ..Default::default() };

    // Zero-init exact identity for FiLM
    let film = FiLM::new(6, 4).unwrap();
    let x4 = Tensor::randn([2, 4, 3, 3], 0.0, 1.0, &mut rng);
    let x3 = Tensor::randn([2, 5, 4], 0.0, 1.0, &mut rng);
    let cond = Tensor::randn([2, 6], 0.0, 1.0, &mut rng);
    let (sc, sh) = film.project(&cond).unwrap();
    assert!(f32s(&sc).iter().all(|&v| v == 0.0) && f32s(&sh).iter().all(|&v| v == 0.0));
    assert_eq!(bits(&film.modulate_4d(&x4, &cond).unwrap()), bits(&x4));
    assert_eq!(bits(&film.modulate_3d(&x3, &cond).unwrap()), bits(&x3));

    // FiLM grad checks (non-zero weights so all paths are active)
    let fw = Tensor::randn([8, 6], 0.0, 0.3, &mut rng);
    let fb = Tensor::randn([8], 0.0, 0.3, &mut rng);
    grad_check_with(
        |v| {
            let lin = Linear::from_tensors(v[2].clone(), Some(v[3].clone())).map_err(core)?;
            FiLM::from_linear(lin).map_err(core)?.modulate_4d(&v[0], &v[1]).map_err(core)
        },
        &[x4, cond.clone(), fw.clone(), fb.clone()],
        &opts,
    )
    .unwrap();
    grad_check_with(
        |v| {
            let lin = Linear::from_tensors(v[2].clone(), Some(v[3].clone())).map_err(core)?;
            FiLM::from_linear(lin).map_err(core)?.modulate_3d(&v[0], &v[1]).map_err(core)
        },
        &[x3.clone(), cond.clone(), fw, fb],
        &opts,
    )
    .unwrap();

    // Zero-init exact identity & zero gate for AdaLNZero
    let adaln = AdaLNZero::new(6, 4).unwrap();
    let m = adaln.forward(&cond).unwrap();
    assert_eq!(m.shift_msa.dims(), &[2, 1, 4]);
    assert_eq!(bits(&AdaLNZero::modulate(&x3, &m.shift_msa, &m.scale_msa).unwrap()), bits(&x3));
    assert_eq!(bits(&AdaLNZero::modulate(&x3, &m.shift_mlp, &m.scale_mlp).unwrap()), bits(&x3));
    assert!(f32s(&AdaLNZero::gate(&x3, &m.gate_msa).unwrap()).iter().all(|&v| v == 0.0));
    assert!(f32s(&AdaLNZero::gate(&x3, &m.gate_mlp).unwrap()).iter().all(|&v| v == 0.0));

    // AdaLNZero grad check
    let aw = Tensor::randn([24, 6], 0.0, 0.25, &mut rng);
    let ab = Tensor::randn([24], 0.0, 0.25, &mut rng);
    let res = Tensor::randn([2, 5, 4], 0.0, 1.0, &mut rng);
    grad_check_with(
        |v| {
            let lin = Linear::from_tensors(v[3].clone(), Some(v[4].clone())).map_err(core)?;
            let mods = AdaLNZero::from_linear(lin).map_err(core)?.forward(&v[2]).map_err(core)?;
            let y1 = AdaLNZero::modulate(&v[0], &mods.shift_msa, &mods.scale_msa).map_err(core)?;
            let y2 = AdaLNZero::gate(&v[1], &mods.gate_msa).map_err(core)?;
            let y3 = AdaLNZero::modulate(&y1, &mods.shift_mlp, &mods.scale_mlp).map_err(core)?;
            let y4 = AdaLNZero::gate(&y3, &mods.gate_mlp).map_err(core)?;
            y2.add(&y4)
        },
        &[x3, res, cond, aw, ab],
        &opts,
    )
    .unwrap();
}

#[test]
fn rope_1d_and_2d_invariance_and_grad_checks() {
    let mut rng = Rng::seed(40);
    let opts = GradCheck { max_checks: 24, ..Default::default() };

    let rope = RoPE::new(8, 16).unwrap();
    let x = Tensor::randn([2, 2, 5, 8], 0.0, 1.0, &mut rng);
    let rx = rope.apply(&x, 3).unwrap();
    // Rotation preserves L2 norm per token.
    assert_close(
        &rx.square().unwrap().sum(-1, false).unwrap(),
        &x.square().unwrap().sum(-1, false).unwrap(),
        1e-5,
        1e-5,
        "RoPE norm",
    );
    // Relative-position dot-product invariance: <R(q, p+d), R(k, p)> independent of p.
    let q = Tensor::randn([1, 1, 1, 8], 0.0, 1.0, &mut rng);
    let k = Tensor::randn([1, 1, 1, 8], 0.0, 1.0, &mut rng);
    let dot_at =
        |pq, pk| rope.apply(&q, pq).unwrap().mul(&rope.apply(&k, pk).unwrap()).unwrap().sum_all().unwrap();
    assert_close(&dot_at(5, 2), &dot_at(10, 7), 1e-5, 1e-5, "RoPE relative");
    grad_check_with(|v| rope.apply(&v[0], 3).map_err(core), &[x], &opts).unwrap();

    let rope2d = RoPE2d::new(8, 6, 6).unwrap();
    let x2 = Tensor::randn([2, 2, 6, 8], 0.0, 1.0, &mut rng);
    let rx2 = rope2d.apply(&x2, 2, 3).unwrap();
    assert_close(
        &rx2.square().unwrap().sum(-1, false).unwrap(),
        &x2.square().unwrap().sum(-1, false).unwrap(),
        1e-5,
        1e-5,
        "RoPE2d norm",
    );
    // 2D relative-position invariance: <R2d(q, y+dy, x+dx), R2d(k, y, x)> depends only on (dy, dx).
    let q_grid = Tensor::randn([1, 1, 1, 8], 0.0, 1.0, &mut rng)
        .broadcast_to([1, 1, 16, 8])
        .unwrap()
        .contiguous()
        .unwrap();
    let k_grid = Tensor::randn([1, 1, 1, 8], 0.0, 1.0, &mut rng)
        .broadcast_to([1, 1, 16, 8])
        .unwrap()
        .contiguous()
        .unwrap();
    let rq = rope2d.apply(&q_grid, 4, 4).unwrap().reshape([4, 4, 8]).unwrap();
    let rk = rope2d.apply(&k_grid, 4, 4).unwrap().reshape([4, 4, 8]).unwrap();
    let dot2d = |qy: usize, qx: usize, ky: usize, kx: usize| {
        let a = rq.narrow(0, qy, 1).unwrap().narrow(1, qx, 1).unwrap();
        let b = rk.narrow(0, ky, 1).unwrap().narrow(1, kx, 1).unwrap();
        a.mul(&b).unwrap().sum_all().unwrap()
    };
    assert_close(&dot2d(2, 3, 1, 1), &dot2d(3, 3, 2, 1), 1e-5, 1e-5, "RoPE2d relative (dy=1, dx=2)");
    grad_check_with(|v| rope2d.apply(&v[0], 2, 3).map_err(core), &[x2], &opts).unwrap();
}

#[test]
fn multi_head_attention_grad_checks_and_zero_init() {
    let mut rng = Rng::seed(50);
    let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 50 };

    // out_zero_init produces exact zeros at init.
    let z_mha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2).out_zero_init(true), &mut rng);
    let x_z = Tensor::randn([2, 4, 8], 0.0, 1.0, &mut rng);
    assert!(f32s(&z_mha.forward(&x_z).unwrap()).iter().all(|&v| v == 0.0));

    // Causal + QK-Norm + 1D RoPE grad check (input + all weights/norms)
    let cfg = MultiHeadAttentionConfig::new(8, 2).qk_norm(true).causal(true);
    let mha = MultiHeadAttention::new(cfg, &mut rng);
    let rope = RoPE::new(4, 16).unwrap();
    let x = Tensor::randn([2, 4, 8], 0.0, 1.0, &mut rng);
    let inputs = [
        x,
        mha.qkv.weight.detach(),
        mha.qkv.bias.as_ref().unwrap().detach(),
        mha.q_norm.as_ref().unwrap().weight.as_ref().unwrap().detach(),
        mha.k_norm.as_ref().unwrap().weight.as_ref().unwrap().detach(),
        mha.out_proj.weight.detach(),
        mha.out_proj.bias.as_ref().unwrap().detach(),
    ];
    grad_check_with(
        |v| {
            let m = MultiHeadAttention::from_parts(
                cfg,
                Linear::from_tensors(v[1].clone(), Some(v[2].clone())).map_err(core)?,
                Some(RmsNorm::from_tensors(4, Some(v[3].clone()), RMS_NORM_EPS).map_err(core)?),
                Some(RmsNorm::from_tensors(4, Some(v[4].clone()), RMS_NORM_EPS).map_err(core)?),
                Linear::from_tensors(v[5].clone(), Some(v[6].clone())).map_err(core)?,
            )
            .map_err(core)?;
            m.forward_with(&v[0], Some(&rope), None, None, None).map_err(core)
        },
        &inputs,
        &opts,
    )
    .unwrap();

    // forward_2d + RoPE2d + QK-Norm grad check
    let cfg2d = MultiHeadAttentionConfig::new(8, 2).qk_norm(true).bias(false);
    let mha2d = MultiHeadAttention::new(cfg2d, &mut rng);
    let rope2d = RoPE2d::new(4, 4, 4).unwrap();
    let img = Tensor::randn([2, 8, 2, 3], 0.0, 1.0, &mut rng);
    grad_check_with(|v| mha2d.forward_2d(&v[0], Some(&rope2d)).map_err(core), &[img], &opts).unwrap();
}

#[test]
fn kv_cache_causal_equivalence_and_branching_truncate() {
    let mut rng = Rng::seed(60);
    let _g = no_grad();
    let mha =
        MultiHeadAttention::new(MultiHeadAttentionConfig::new(12, 3).qk_norm(true).causal(true), &mut rng);
    let rope = RoPE::new(4, 16).unwrap();
    let seq = Tensor::randn([2, 6, 12], 0.0, 1.0, &mut rng);

    let full = mha.forward_with(&seq, Some(&rope), None, None, None).unwrap();

    // Token-by-token streaming matches full causal pass.
    let mut cache = KvCache::new();
    assert!(cache.is_empty());
    let mut steps = Vec::new();
    for t in 0..6 {
        let tok = seq.narrow(1, t, 1).unwrap();
        let out = mha.forward_with(&tok, Some(&rope), None, Some(&mut cache), None).unwrap();
        assert_eq!(cache.len(), t + 1);
        steps.push(out);
    }
    let streamed = Tensor::cat(&steps, 1).unwrap();
    assert_close(&streamed, &full, 1e-5, 1e-5, "KvCache step-by-step");

    // Multi-token chunked prefill + continuation also matches.
    let mut chunk_cache = KvCache::new();
    let o0 = mha
        .forward_with(&seq.narrow(1, 0, 3).unwrap(), Some(&rope), None, Some(&mut chunk_cache), None)
        .unwrap();
    let o1 = mha
        .forward_with(&seq.narrow(1, 3, 3).unwrap(), Some(&rope), None, Some(&mut chunk_cache), None)
        .unwrap();
    assert_close(&Tensor::cat(&[o0, o1], 1).unwrap(), &full, 1e-5, 1e-5, "KvCache chunked");

    // Branching rollout via clone + truncate(3).
    assert!(cache.truncate(7).is_err());
    let mut branch_a = cache.clone();
    let mut branch_b = cache.clone();
    branch_a.truncate(3).unwrap();
    branch_b.truncate(3).unwrap();
    assert_eq!((branch_a.len(), branch_b.len()), (3, 3));

    let prefix = seq.narrow(1, 0, 3).unwrap();
    let tail_a = Tensor::randn([2, 2, 12], 0.0, 1.0, &mut rng);
    let tail_b = Tensor::randn([2, 2, 12], 0.0, 1.0, &mut rng);
    let full_a = mha
        .forward_with(&Tensor::cat(&[&prefix, &tail_a], 1).unwrap(), Some(&rope), None, None, None)
        .unwrap();
    let full_b = mha
        .forward_with(&Tensor::cat(&[&prefix, &tail_b], 1).unwrap(), Some(&rope), None, None, None)
        .unwrap();

    let out_a = mha.forward_with(&tail_a, Some(&rope), None, Some(&mut branch_a), None).unwrap();
    let out_b = mha.forward_with(&tail_b, Some(&rope), None, Some(&mut branch_b), None).unwrap();
    assert_close(&out_a, &full_a.narrow(1, 3, 2).unwrap(), 1e-5, 1e-5, "KvCache branch A");
    assert_close(&out_b, &full_b.narrow(1, 3, 2).unwrap(), 1e-5, 1e-5, "KvCache branch B");

    branch_a.truncate(0).unwrap();
    assert!(branch_a.is_empty());
}

#[test]
fn rnn_cells_grad_checks() {
    let mut rng = Rng::seed(70);
    let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 70 };

    let gru = GRUCell::new(4, 3, &mut rng).unwrap();
    let x0 = Tensor::randn([2, 4], 0.0, 1.0, &mut rng);
    let x1 = Tensor::randn([2, 4], 0.0, 1.0, &mut rng);
    let gru_inputs = [
        x0.clone(),
        x1.clone(),
        gru.ih.weight.detach(),
        gru.ih.bias.as_ref().unwrap().detach(),
        gru.hh.weight.detach(),
        gru.hh.bias.as_ref().unwrap().detach(),
    ];
    grad_check_with(
        |v| {
            let cell = GRUCell::from_linears(
                Linear::from_tensors(v[2].clone(), Some(v[3].clone())).map_err(core)?,
                Linear::from_tensors(v[4].clone(), Some(v[5].clone())).map_err(core)?,
            )
            .map_err(core)?;
            let h1 = cell.step(&v[0], None).map_err(core)?;
            cell.step(&v[1], Some(&h1)).map_err(core)
        },
        &gru_inputs,
        &opts,
    )
    .unwrap();

    let ngru = NormGRUCell::new(4, 3, &mut rng).unwrap();
    let ngru_inputs = [
        x0,
        x1,
        ngru.proj.weight.detach(),
        ngru.norm.weight.as_ref().unwrap().detach(),
        ngru.norm.bias.as_ref().unwrap().detach(),
    ];
    grad_check_with(
        |v| {
            let cell = NormGRUCell::from_parts(
                4,
                3,
                Linear::from_tensors(v[2].clone(), None).map_err(core)?,
                LayerNorm::from_tensors(9, Some(v[3].clone()), Some(v[4].clone()), LAYER_NORM_EPS)
                    .map_err(core)?,
                DEFAULT_NORM_GRU_UPDATE_BIAS,
            )
            .map_err(core)?;
            let h1 = cell.step(&v[0], None).map_err(core)?;
            cell.step(&v[1], Some(&h1)).map_err(core)
        },
        &ngru_inputs,
        &opts,
    )
    .unwrap();
}

/// Composite world block exercising GroupNorm + FiLM + MultiHeadAttention::forward_2d + SinusoidalTimeEmbedding + RoPE2d.
struct WorldBlock {
    time_emb: SinusoidalTimeEmbedding,
    norm: GroupNorm,
    film: FiLM,
    attn: MultiHeadAttention,
    rope2d: RoPE2d,
}

impl WorldBlock {
    fn new(
        channels: usize,
        num_groups: usize,
        num_heads: usize,
        cond_dim: usize,
        max_hw: usize,
        rng: &mut Rng,
    ) -> Self {
        let time_emb = SinusoidalTimeEmbedding::new(cond_dim).unwrap();
        let norm = GroupNorm::new(num_groups, channels).unwrap();
        let film = FiLM::new(cond_dim, channels).unwrap();
        let attn =
            MultiHeadAttention::new(MultiHeadAttentionConfig::new(channels, num_heads).qk_norm(true), rng);
        let rope2d = RoPE2d::new(channels / num_heads, max_hw, max_hw).unwrap();
        Self { time_emb, norm, film, attn, rope2d }
    }

    fn forward_block(&self, x: &Tensor, t: &Tensor) -> Result<Tensor> {
        let cond = self.time_emb.forward(t)?;
        let h = self.norm.forward(x)?;
        let h = self.film.modulate_4d(&h, &cond)?;
        let h = Activation::Gelu.forward(&h)?;
        let out = self.attn.forward_2d(&h, Some(&self.rope2d))?;
        let x_res = if x.dtype() == out.dtype() { x.clone() } else { x.to_dtype(out.dtype())? };
        Ok(x_res.add(&out)?)
    }
}

impl Module for WorldBlock {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("time_emb", &self.time_emb);
        f("norm", &self.norm);
        f("film", &self.film);
        f("attn", &self.attn);
        f("rope2d", &self.rope2d);
    }
}

#[test]
fn checkpoint_module_matches_eager_and_passes_grad_check() {
    let mut rng = Rng::seed(80);
    let blk = Arc::new(WorldBlock::new(8, 2, 2, 6, 4, &mut rng));
    // Give FiLM non-zero weights so every parameter participates in gradients.
    {
        let _g = no_grad();
        blk.film.proj.weight.copy_from(&Tensor::randn([16, 6], 0.0, 0.3, &mut rng)).unwrap();
        blk.film.proj.bias.as_ref().unwrap().copy_from(&Tensor::randn([16], 0.0, 0.2, &mut rng)).unwrap();
    }

    let x = Tensor::randn([2, 8, 2, 2], 0.0, 1.0, &mut rng).requires_grad_();
    let t = Tensor::from_slice(&[0.5f32, 2.0], [2]).unwrap().requires_grad_();
    let w_loss = Tensor::randn([2, 8, 2, 2], 0.0, 1.0, &mut rng);

    let y_eager = blk.forward_block(&x, &t).unwrap();
    let g_eager = y_eager.mul(&w_loss).unwrap().sum_all().unwrap().backward().unwrap();

    let b_ref = blk.clone();
    let y_ckpt =
        checkpoint_module(blk.as_ref(), &[&x, &t], move |ins| b_ref.forward_block(&ins[0], &ins[1])).unwrap();
    assert_eq!(y_ckpt.grad_fn_name(), Some("checkpoint"));
    let g_ckpt = y_ckpt.mul(&w_loss).unwrap().sum_all().unwrap().backward().unwrap();

    assert_close(&y_ckpt, &y_eager, 1e-6, 1e-6, "checkpoint y");
    assert_close(g_ckpt.get(&x).unwrap(), g_eager.get(&x).unwrap(), 1e-5, 1e-5, "checkpoint gx");
    assert_close(g_ckpt.get(&t).unwrap(), g_eager.get(&t).unwrap(), 1e-5, 1e-5, "checkpoint gt");
    for (name, p) in blk.named_parameters() {
        assert_close(g_ckpt.get(&p).unwrap(), g_eager.get(&p).unwrap(), 1e-5, 1e-5, &format!("ckpt {name}"));
    }

    // Mutating a registered buffer (`freqs`) before backward must be caught as ModifiedInPlace.
    let b_mut = blk.clone();
    let y_mut =
        checkpoint_module(blk.as_ref(), &[&x, &t], move |ins| b_mut.forward_block(&ins[0], &ins[1])).unwrap();
    {
        let _g = no_grad();
        blk.time_emb.freqs.fill_assign(1.0).unwrap();
    }
    let err = y_mut.sum_all().unwrap().backward().unwrap_err();
    assert!(matches!(err, folo_core::Error::ModifiedInPlace { .. }), "expected ModifiedInPlace, got {err:?}");

    // Finite-difference grad_check through checkpoint_module.
    let blk2 = Arc::new(WorldBlock::new(8, 2, 2, 6, 4, &mut rng));
    let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 16, seed: 81 };
    grad_check_with(
        |v| {
            let b = blk2.clone();
            checkpoint_module(blk2.as_ref(), &[&v[0], &v[1]], move |ins| b.forward_block(&ins[0], &ins[1]))
                .map_err(core)
        },
        &[x.detach(), t.detach()],
        &opts,
    )
    .unwrap();
}

#[test]
fn standard_groups_places_all_norm_weights_in_bn_no_decay() {
    struct MixedModel {
        conv: Conv2d,
        bn: BatchNorm2d,
        gn: GroupNorm,
        ln: LayerNorm,
        rn: RmsNorm,
        emb: Embedding,
        lin: Linear,
        mha: MultiHeadAttention,
        ngru: NormGRUCell,
    }
    impl Module for MixedModel {
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
            f("conv", &self.conv);
            f("bn", &self.bn);
            f("gn", &self.gn);
            f("ln", &self.ln);
            f("rn", &self.rn);
            f("emb", &self.emb);
            f("lin", &self.lin);
            f("mha", &self.mha);
            f("ngru", &self.ngru);
        }
    }

    let mut rng = Rng::seed(90);
    let model = MixedModel {
        conv: Conv2d::new(Conv2dConfig::new(3, 8, 3), &mut rng),
        bn: BatchNorm2d::new(8),
        gn: GroupNorm::new(2, 8).unwrap(),
        ln: LayerNorm::new(8).unwrap(),
        rn: RmsNorm::new(8).unwrap(),
        emb: Embedding::new(16, 8, &mut rng).unwrap(),
        lin: Linear::new(8, 8, true, &mut rng),
        mha: MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2).qk_norm(true), &mut rng),
        ngru: NormGRUCell::new(8, 4, &mut rng).unwrap(),
    };

    let sg = StandardGroups::from_module(&model);
    fn names(v: &[(String, Tensor)]) -> Vec<&str> {
        v.iter().map(|(n, _)| n.as_str()).collect()
    }
    let (decay, bn, bias) = (names(&sg.decay), names(&sg.bn), names(&sg.bias));

    for expected_bn in [
        "bn.weight",
        "gn.weight",
        "ln.weight",
        "rn.weight",
        "mha.q_norm.weight",
        "mha.k_norm.weight",
        "ngru.norm.weight",
    ] {
        assert!(bn.contains(&expected_bn), "`{expected_bn}` missing from bn group: {bn:?}");
    }
    for expected_decay in [
        "conv.weight",
        "emb.weight",
        "lin.weight",
        "mha.qkv.weight",
        "mha.out_proj.weight",
        "ngru.proj.weight",
    ] {
        assert!(decay.contains(&expected_decay), "`{expected_decay}` missing from decay group: {decay:?}");
    }
    for expected_bias in [
        "conv.bias",
        "bn.bias",
        "gn.bias",
        "ln.bias",
        "lin.bias",
        "mha.qkv.bias",
        "mha.out_proj.bias",
        "ngru.norm.bias",
    ] {
        assert!(bias.contains(&expected_bias), "`{expected_bias}` missing from bias group: {bias:?}");
    }
    assert_eq!(decay.len() + bn.len() + bias.len(), model.named_parameters().len());

    let groups = sg.into_groups(1e-3, 0.9, 1e-2);
    assert_eq!((groups[0].name.as_str(), groups[0].weight_decay), ("decay", 1e-2));
    assert_eq!((groups[1].name.as_str(), groups[1].weight_decay), ("bn", 0.0));
    assert_eq!((groups[2].name.as_str(), groups[2].weight_decay), ("bias", 0.0));
}

#[test]
fn gpu_world_block_parity_amp_and_forward_plans_run_many() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(100);

    let cpu_blk = WorldBlock::new(16, 4, 4, 8, 8, &mut rng);
    {
        let _g = no_grad();
        cpu_blk.film.proj.weight.copy_from(&Tensor::randn([32, 8], 0.0, 0.2, &mut rng)).unwrap();
        cpu_blk.film.proj.bias.as_ref().unwrap().copy_from(&Tensor::randn([32], 0.0, 0.1, &mut rng)).unwrap();
    }
    let mut gpu_blk = WorldBlock::new(16, 4, 4, 8, 8, &mut Rng::seed(999));
    {
        let _g = no_grad();
        for (dst, src) in gpu_blk.named_tensors().iter().zip(cpu_blk.named_tensors()) {
            dst.tensor.copy_from(&src.tensor).unwrap();
        }
    }
    gpu_blk.to_device(dev).unwrap();

    let x_cpu = Tensor::randn([2, 16, 4, 4], 0.0, 1.0, &mut rng).requires_grad_();
    let t_cpu = Tensor::from_slice(&[0.2f32, 3.7], [2]).unwrap().requires_grad_();
    let w_cpu = Tensor::randn([2, 16, 4, 4], 0.0, 1.0, &mut rng);

    let x_gpu = x_cpu.detach().to_device(dev).unwrap().requires_grad_();
    let t_gpu = t_cpu.detach().to_device(dev).unwrap().requires_grad_();
    let w_gpu = w_cpu.to_device(dev).unwrap();

    // Forward & backward parity on GPU vs CPU.
    let y_cpu = cpu_blk.forward_block(&x_cpu, &t_cpu).unwrap();
    let y_gpu = gpu_blk.forward_block(&x_gpu, &t_gpu).unwrap();
    assert_close(&y_gpu, &y_cpu, 1e-4, 1e-4, "gpu forward");

    let g_cpu = y_cpu.mul(&w_cpu).unwrap().sum_all().unwrap().backward().unwrap();
    let g_gpu = y_gpu.mul(&w_gpu).unwrap().sum_all().unwrap().backward().unwrap();
    assert_close(g_gpu.get(&x_gpu).unwrap(), g_cpu.get(&x_cpu).unwrap(), 5e-4, 2e-3, "gpu gx");
    assert_close(g_gpu.get(&t_gpu).unwrap(), g_cpu.get(&t_cpu).unwrap(), 5e-4, 2e-3, "gpu gt");
    for ((name, pc), (_, pg)) in cpu_blk.named_parameters().into_iter().zip(gpu_blk.named_parameters()) {
        assert_close(g_gpu.get(&pg).unwrap(), g_cpu.get(&pc).unwrap(), 1e-3, 2e-3, &format!("gpu {name}"));
    }

    // AMP / autocast smoke check on GPU (forward + backward finite and close to F32),
    // including causal MultiHeadAttention with 1-D RoPE.
    {
        let _a = folo_core::autocast();
        let y_amp = gpu_blk.forward_block(&x_gpu, &t_gpu).unwrap();
        assert_close(&y_amp.to_dtype(DType::F32).unwrap(), &y_cpu, 2e-2, 2e-2, "gpu amp forward");
        let g_amp =
            y_amp.to_dtype(DType::F32).unwrap().mul(&w_gpu).unwrap().sum_all().unwrap().backward().unwrap();
        assert!(f32s(g_amp.get(&x_gpu).unwrap()).iter().all(|v| v.is_finite()));

        let mut causal_mha = MultiHeadAttention::new(
            MultiHeadAttentionConfig::new(16, 4).qk_norm(true).causal(true),
            &mut rng,
        );
        let mut rope = RoPE::new(4, 16).unwrap();
        let seq_cpu = Tensor::randn([2, 6, 16], 0.0, 1.0, &mut rng);
        let want_causal = folo_core::with_autocast(false, || {
            causal_mha.forward_with(&seq_cpu, Some(&rope), None, None, None)
        })
        .unwrap();
        causal_mha.to_device(dev).unwrap();
        rope.to_device(dev).unwrap();
        let seq_gpu = seq_cpu.to_device(dev).unwrap().requires_grad_();
        let got_causal = causal_mha.forward_with(&seq_gpu, Some(&rope), None, None, None).unwrap();
        assert_close(
            &got_causal.to_dtype(DType::F32).unwrap(),
            &want_causal,
            2e-2,
            2e-2,
            "gpu amp causal mha",
        );
        let g_causal = got_causal.to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
        assert!(f32s(g_causal.get(&seq_gpu).unwrap()).iter().all(|v| v.is_finite()));
    }

    // ForwardPlans::run_many: zero host uploads during GPU forward -> replays() >= 1.
    let _g = no_grad();
    let plans = folo_gpu::ForwardPlans::new();
    let externals: Vec<Tensor> = gpu_blk.named_tensors().into_iter().map(|nt| nt.tensor).collect();
    let list_ext = |f: &mut dyn FnMut(&Tensor)| {
        for t in &externals {
            f(t);
        }
    };
    let run_once = |x: &Tensor, t: &Tensor| {
        plans
            .run_many(&[1], &[x, t], &list_ext, |ins| {
                gpu_blk.forward_block(ins[0], ins[1]).map(|o| vec![o]).map_err(core)
            })
            .unwrap()
    };
    let mut last = Vec::new();
    for _ in 0..4 {
        last = run_once(&x_gpu, &t_gpu);
    }
    assert!(
        plans.replays() >= 1,
        "expected ForwardPlans::run_many to replay (replays={}, refusal={:?})",
        plans.replays(),
        plans.refusal()
    );
    assert_close(&last[0], &y_cpu, 1e-4, 1e-4, "ForwardPlans replay");
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct WorldBlockConfig {
    family: String,
    spec: u32,
    channels: usize,
    num_groups: usize,
    num_heads: usize,
    cond_dim: usize,
    max_hw: usize,
}

#[test]
fn folo_file_world_task_save_load_roundtrip() {
    let dir = TestDir::new("nn-world-layers-io");
    let path = dir.join("world-block.folo");

    let mut rng = Rng::seed(110);
    let src = WorldBlock::new(16, 4, 4, 8, 8, &mut rng);
    {
        let _g = no_grad();
        src.film.proj.weight.copy_from(&Tensor::randn([32, 8], 0.0, 0.25, &mut rng)).unwrap();
        src.film.proj.bias.as_ref().unwrap().copy_from(&Tensor::randn([32], 0.0, 0.1, &mut rng)).unwrap();
    }
    let x = Tensor::randn([2, 16, 4, 4], 0.0, 1.0, &mut rng);
    let t = Tensor::from_slice(&[0.5f32, 1.5], [2]).unwrap();
    let want = {
        let _g = no_grad();
        src.forward_block(&x, &t).unwrap()
    };

    let cfg = WorldBlockConfig {
        family: "folo-world".into(),
        spec: 1,
        channels: 16,
        num_groups: 4,
        num_heads: 4,
        cond_dim: 8,
        max_hw: 8,
    };
    let meta =
        CustomMetadata::new(TaskKind::World, FileKind::Weights, "folo-world-block", cfg.clone()).unwrap();
    save_weights_any(&path, &FileMetadata::from(meta), &src).unwrap();

    let file = FoloFile::open(&path).unwrap();
    assert_eq!(file.task(), TaskKind::World);
    assert_eq!(file.as_custom_metadata().unwrap().parse_config::<WorldBlockConfig>().unwrap(), cfg);

    let dst = WorldBlock::new(16, 4, 4, 8, 8, &mut Rng::seed(222));
    let report = file.load_for_inference(&dst).unwrap();
    assert!(report.missing.is_empty() && report.skipped.is_empty());
    for (a, b) in dst.named_tensors().iter().zip(src.named_tensors()) {
        assert_eq!(a.name, b.name);
        assert_eq!(bits(&a.tensor), bits(&b.tensor), "tensor {}", a.name);
    }

    let got = {
        let _g = no_grad();
        dst.forward_block(&x, &t).unwrap()
    };
    assert_eq!(bits(&got), bits(&want));
}
