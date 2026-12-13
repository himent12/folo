//! World-model layers in `folo-nn`: validation, finite-difference grad checks, zero-init identities,
//! `KvCache` causal/branching & transactional error paths, `StandardGroups` norm grouping,
//! `checkpoint_module` (incl. non-leaf & BatchNorm replay), GPU parity + AMP + `ForwardPlans::run_many`,
//! and `FoloFile` (`TaskKind::World`) round-trip.

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, autocast, no_grad};
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, save_weights_any};
use folo_nn::optim::StandardGroups;
use folo_nn::*;
use folo_test_support::TestDir;
use serde::{Deserialize, Serialize};

fn core(e: Error) -> folo_core::Error {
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
    grad_check_with(|v| f(v).map_err(core), ins, opts).unwrap();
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

#[test]
fn validation_and_error_paths() {
    let mut rng = Rng::seed(1);
    assert!(PixelShuffle::new(0).is_err() && PixelUnshuffle::new(0).is_err());
    for (g, c) in [(0, 8), (4, 0), (3, 8)] {
        assert!(GroupNorm::new(g, c).is_err());
    }
    for e in [-1e-5, f64::NAN, f64::INFINITY] {
        assert!(GroupNorm::new(2, 8).unwrap().eps(e).is_err());
    }
    assert!(LayerNorm::new(0).is_err() && LayerNorm::new(4).unwrap().eps(-0.1).is_err());
    assert!(RmsNorm::new(0).is_err() && RmsNorm::new(4).unwrap().eps(f64::NEG_INFINITY).is_err());
    assert!(Embedding::new(0, 4, &mut rng).is_err() && Embedding::new(4, 0, &mut rng).is_err());
    assert!(Embedding::new(4, 4, &mut rng).unwrap().forward(&Tensor::zeros([2])).is_err());
    assert!(SinusoidalTimeEmbedding::new(0).is_err() && SinusoidalTimeEmbedding::new(3).is_err());
    for mp in [0.0, -10.0, f32::INFINITY] {
        assert!(SinusoidalTimeEmbedding::new(4).unwrap().max_period(mp).is_err());
    }
    assert!(SinusoidalTimeEmbedding::new(4).unwrap().forward(&Tensor::zeros([2, 2])).is_err());
    assert!(FiLM::new(0, 4).is_err() && AdaLNZero::new(0, 4).is_err());
    assert!(RoPE::new(3, 8).is_err() && RoPE::new(4, 0).is_err() && RoPE::with_base(4, 8, 0.0).is_err());
    assert!(RoPE2d::new(6, 4, 4).is_err() && RoPE2d::new(8, 0, 4).is_err());
    assert!(MultiHeadAttention::try_new(MultiHeadAttentionConfig::new(10, 3), &mut rng).is_err());
    assert!(MultiHeadAttention::try_new(MultiHeadAttentionConfig::new(usize::MAX, 1), &mut rng).is_err());
    assert!(GRUCell::new(0, 4, &mut rng).is_err() && NormGRUCell::new(4, 0, &mut rng).is_err());
    let bad_lin = Linear::new(2, 6, false, &mut rng);
    assert!(NormGRUCell::from_parts(usize::MAX, 2, bad_lin, LayerNorm::new(6).unwrap(), -1.0).is_err());
    let cfg = MultiHeadAttentionConfig::new(8, 2).qk_norm(false).bias(true);
    let qkv = Linear::new(8, 24, false, &mut rng);
    let out = Linear::new(8, 8, false, &mut rng);
    assert!(MultiHeadAttention::from_parts(cfg, qkv, None, None, out).is_err());
    let mha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng);
    let (r1, r2) = (RoPE::new(4, 8).unwrap(), RoPE2d::new(4, 4, 4).unwrap());
    assert!(
        mha.forward_with(&randn(&[1, 4, 8], &mut rng), Some(&r1), Some((&r2, 2, 2)), None, None).is_err()
    );
}

#[test]
fn simple_norm_embed_and_conditioning_grad_checks() {
    let mut rng = Rng::seed(10);
    let opts = GradCheck { max_checks: 20, ..Default::default() };

    gc(&[randn(&[2, 3, 4], &mut rng)], &opts, |v| Activation::Gelu.forward(&v[0]));
    assert_eq!(Activation::Gelu.unary_op(), Some(folo_core::UnaryOp::Gelu));

    let (ps, pu) = (PixelShuffle::new(2).unwrap(), PixelUnshuffle::new(2).unwrap());
    let x4 = randn(&[2, 8, 3, 3], &mut rng);
    let y4 = ps.forward(&x4).unwrap();
    assert_eq!((y4.dims(), bits(&pu.forward(&y4).unwrap())), (&[2, 2, 6, 6][..], bits(&x4)));
    gc(&[x4], &opts, |v| ps.forward(&v[0]));
    gc(&[y4], &opts, |v| pu.forward(&v[0]));

    let x_gn = Tensor::randn([2, 6, 3, 3], 0.2, 1.0, &mut rng);
    let w_gn = Tensor::rand_uniform([6], 0.5, 1.5, &mut rng);
    let b_gn = Tensor::rand_uniform([6], -0.5, 0.5, &mut rng);
    gc(&[x_gn.clone(), w_gn, b_gn], &opts, |v| {
        GroupNorm::from_tensors(2, 6, Some(v[1].clone()), Some(v[2].clone()), GROUP_NORM_EPS)?.forward(&v[0])
    });
    let gn0 = GroupNorm::new(2, 6).unwrap().affine(false);
    assert!(gn0.named_parameters().is_empty());
    gc(&[x_gn], &opts, |v| gn0.forward(&v[0]));

    let x_ln = Tensor::randn([2, 3, 5], -0.3, 1.2, &mut rng);
    let w5 = Tensor::rand_uniform([5], 0.5, 1.5, &mut rng);
    let b5 = Tensor::rand_uniform([5], -0.5, 0.5, &mut rng);
    gc(&[x_ln.clone(), w5.clone(), b5], &opts, |v| {
        LayerNorm::from_tensors(5, Some(v[1].clone()), Some(v[2].clone()), LAYER_NORM_EPS)?.forward(&v[0])
    });
    gc(&[x_ln.clone(), w5], &opts, |v| {
        RmsNorm::from_tensors(5, Some(v[1].clone()), RMS_NORM_EPS)?.forward(&v[0])
    });
    for m in [
        Box::new(LayerNorm::new(5).unwrap().affine(false)) as Box<dyn Layer>,
        Box::new(RmsNorm::new(5).unwrap().affine(false)),
    ] {
        assert!(m.named_parameters().is_empty());
        gc(std::slice::from_ref(&x_ln), &opts, |v| m.forward(&v[0]));
    }

    // Embedding (scalar/1D/2D + trainable F16) & SinusoidalTimeEmbedding (F32 & pure F16).
    let emb = Embedding::new(7, 5, &mut rng).unwrap();
    for (idx, want) in [
        (Tensor::from_slice(&[3i64], []).unwrap(), vec![5]),
        (Tensor::from_slice(&[0u32, 3, 6, 3], [4]).unwrap(), vec![4, 5]),
        (Tensor::from_slice(&[1i64, 4, 2, 1, 6, 0], [2, 3]).unwrap(), vec![2, 3, 5]),
    ] {
        assert_eq!(emb.forward(&idx).unwrap().dims(), want.as_slice());
    }
    let idx2 = Tensor::from_slice(&[1i64, 4, 2, 1, 6, 0], [2, 3]).unwrap();
    gc(&[emb.weight.detach()], &opts, |v| Embedding::from_tensor(v[0].clone())?.forward(&idx2));

    let ew = Tensor::randn([8, 4], 0.0, 0.1, &mut rng).to_dtype(DType::F16).unwrap().requires_grad_();
    let emb_f16 = Embedding::from_tensor(ew).unwrap();
    let out = emb_f16.forward(&Tensor::from_slice(&[0i64, 3, 7, 3], [2, 2]).unwrap()).unwrap();
    assert_eq!((out.dtype(), out.dims()), (DType::F16, &[2, 2, 4][..]));
    let gw = out.to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
    assert!(f32s(gw.get(&emb_f16.weight).unwrap()).iter().all(|v| v.is_finite()));

    let time_emb = SinusoidalTimeEmbedding::new(8).unwrap().max_period(1000.0).unwrap();
    assert_eq!(time_emb.named_buffers().len(), 1);
    let t1 = Tensor::from_slice(&[0.25f32, 1.5, 4.0], [3]).unwrap();
    let (e1, e2) = (time_emb.forward(&t1).unwrap(), time_emb.forward(&t1.reshape([3, 1]).unwrap()).unwrap());
    assert_eq!((e1.dims(), bits(&e1)), (&[3, 8][..], bits(&e2)));
    gc(&[t1], &opts, |v| time_emb.forward(&v[0]));

    let mut sin16 = SinusoidalTimeEmbedding::new(16).unwrap();
    sin16.to_dtype(DType::F16).unwrap();
    let t16 = Tensor::from_slice(&[500.0f32, 999.0], [2]).unwrap().to_dtype(DType::F16).unwrap();
    let got16 = sin16.forward(&t16).unwrap();
    assert_eq!(got16.dtype(), DType::F16);
    let t32 = t16.to_dtype(DType::F32).unwrap().reshape([2, 1]).unwrap();
    let f32_f = sin16.freqs.to_dtype(DType::F32).unwrap().reshape([1, 8]).unwrap();
    let ang = t32.mul(&f32_f).unwrap();
    close(&got16, &Tensor::cat(&[ang.cos().unwrap(), ang.sin().unwrap()], 1).unwrap(), 1e-3, "f16 sin");

    // FiLM & AdaLNZero zero-init identities + grad checks.
    let (film, adaln) = (FiLM::new(6, 4).unwrap(), AdaLNZero::new(6, 4).unwrap());
    let (f4, f3, cond) =
        (randn(&[2, 4, 3, 3], &mut rng), randn(&[2, 5, 4], &mut rng), randn(&[2, 6], &mut rng));
    assert_eq!(bits(&film.modulate_4d(&f4, &cond).unwrap()), bits(&f4));
    assert_eq!(bits(&film.modulate_3d(&f3, &cond).unwrap()), bits(&f3));
    let m = adaln.forward(&cond).unwrap();
    assert_eq!(bits(&AdaLNZero::modulate(&f3, &m.shift_msa, &m.scale_msa).unwrap()), bits(&f3));
    assert!(f32s(&AdaLNZero::gate(&f3, &m.gate_msa).unwrap()).iter().all(|&v| v == 0.0));
    assert!(f32s(&AdaLNZero::gate(&f3, &m.gate_mlp).unwrap()).iter().all(|&v| v == 0.0));

    let (fw, fb) = (Tensor::randn([8, 6], 0.0, 0.3, &mut rng), Tensor::randn([8], 0.0, 0.3, &mut rng));
    gc(&[f4, cond.clone(), fw.clone(), fb.clone()], &opts, |v| {
        FiLM::from_linear(Linear::from_tensors(v[2].clone(), Some(v[3].clone()))?)?.modulate_4d(&v[0], &v[1])
    });
    gc(&[f3.clone(), cond.clone(), fw, fb], &opts, |v| {
        FiLM::from_linear(Linear::from_tensors(v[2].clone(), Some(v[3].clone()))?)?.modulate_3d(&v[0], &v[1])
    });
    let (aw, ab, res) = (
        Tensor::randn([24, 6], 0.0, 0.25, &mut rng),
        Tensor::randn([24], 0.0, 0.25, &mut rng),
        randn(&[2, 5, 4], &mut rng),
    );
    gc(&[f3, res, cond, aw, ab], &opts, |v| {
        let lin = Linear::from_tensors(v[3].clone(), Some(v[4].clone()))?;
        let mods = AdaLNZero::from_linear(lin)?.forward(&v[2])?;
        let y1 = AdaLNZero::modulate(&v[0], &mods.shift_msa, &mods.scale_msa)?;
        let y2 = AdaLNZero::gate(&v[1], &mods.gate_msa)?;
        let y3 = AdaLNZero::modulate(&y1, &mods.shift_mlp, &mods.scale_mlp)?;
        Ok(y2.add(&AdaLNZero::gate(&y3, &mods.gate_mlp)?)?)
    });
}

#[test]
fn rope_mha_kv_cache_and_rnn_cells() {
    let mut rng = Rng::seed(40);
    let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 40 };

    // 1-D & 2-D RoPE norm preservation, relative position invariance, F16 tables, and grad checks.
    let rope = RoPE::new(8, 16).unwrap();
    let x = randn(&[2, 2, 5, 8], &mut rng);
    let rx = rope.apply(&x, 3).unwrap();
    close(
        &rx.square().unwrap().sum(-1, false).unwrap(),
        &x.square().unwrap().sum(-1, false).unwrap(),
        1e-5,
        "r1",
    );
    let (q, k) = (randn(&[1, 1, 1, 8], &mut rng), randn(&[1, 1, 1, 8], &mut rng));
    let dot1 = |a, b| rope.apply(&q, a).unwrap().mul(&rope.apply(&k, b).unwrap()).unwrap().sum_all().unwrap();
    close(&dot1(5, 2), &dot1(10, 7), 1e-5, "RoPE rel");
    gc(&[x], &opts, |v| rope.apply(&v[0], 3));

    let mut r2 = RoPE2d::new(8, 6, 6).unwrap();
    let x2 = randn(&[2, 2, 6, 8], &mut rng);
    let rx2 = r2.apply(&x2, 2, 3).unwrap();
    close(
        &rx2.square().unwrap().sum(-1, false).unwrap(),
        &x2.square().unwrap().sum(-1, false).unwrap(),
        1e-5,
        "r2",
    );
    let grid =
        |r: &mut Rng| randn(&[1, 1, 1, 8], r).broadcast_to([1, 1, 16, 8]).unwrap().contiguous().unwrap();
    let rq = r2.apply(&grid(&mut rng), 4, 4).unwrap().reshape([4, 4, 8]).unwrap();
    let rk = r2.apply(&grid(&mut rng), 4, 4).unwrap().reshape([4, 4, 8]).unwrap();
    let dot2 = |qy, qx, ky, kx| {
        let a = rq.narrow(0, qy, 1).unwrap().narrow(1, qx, 1).unwrap();
        let b = rk.narrow(0, ky, 1).unwrap().narrow(1, kx, 1).unwrap();
        a.mul(&b).unwrap().sum_all().unwrap()
    };
    close(&dot2(2, 3, 1, 1), &dot2(3, 3, 2, 1), 1e-5, "RoPE2d rel");
    gc(std::slice::from_ref(&x2), &opts, |v| r2.apply(&v[0], 2, 3));
    r2.to_dtype(DType::F16).unwrap();
    let (y32, y16) =
        (r2.apply(&x2, 2, 3).unwrap(), r2.apply(&x2.to_dtype(DType::F16).unwrap(), 2, 3).unwrap());
    assert_eq!((y32.dtype(), y16.dtype()), (DType::F32, DType::F16));
    close(&y16, &y32, 3e-3, "RoPE2d F16");

    // MultiHeadAttention: zero-init, causal+RoPE grad check, forward_2d grad check, mask & KvCache.
    let zmha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2).out_zero_init(true), &mut rng);
    assert!(f32s(&zmha.forward(&randn(&[2, 4, 8], &mut rng)).unwrap()).iter().all(|&v| v == 0.0));

    let cfg = MultiHeadAttentionConfig::new(8, 2).qk_norm(true).causal(true);
    let mha = MultiHeadAttention::new(cfg, &mut rng);
    let rope4 = RoPE::new(4, 16).unwrap();
    let ins = [
        randn(&[2, 4, 8], &mut rng),
        mha.qkv.weight.detach(),
        mha.qkv.bias.as_ref().unwrap().detach(),
        mha.q_norm.as_ref().unwrap().weight.as_ref().unwrap().detach(),
        mha.k_norm.as_ref().unwrap().weight.as_ref().unwrap().detach(),
        mha.out_proj.weight.detach(),
        mha.out_proj.bias.as_ref().unwrap().detach(),
    ];
    gc(&ins, &opts, |v| {
        MultiHeadAttention::from_parts(
            cfg,
            Linear::from_tensors(v[1].clone(), Some(v[2].clone()))?,
            Some(RmsNorm::from_tensors(4, Some(v[3].clone()), RMS_NORM_EPS)?),
            Some(RmsNorm::from_tensors(4, Some(v[4].clone()), RMS_NORM_EPS)?),
            Linear::from_tensors(v[5].clone(), Some(v[6].clone()))?,
        )?
        .forward_with(&v[0], Some(&rope4), None, None, None)
    });
    let mha2d = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2).bias(false), &mut rng);
    let r2_4 = RoPE2d::new(4, 4, 4).unwrap();
    gc(&[randn(&[2, 8, 2, 3], &mut rng)], &opts, |v| mha2d.forward_2d(&v[0], Some(&r2_4)));

    // Mask validation, transactional KvCache, manual causal mask, fully masked query rows.
    let nc = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng);
    let x1 = randn(&[1, 4, 8], &mut rng).requires_grad_();
    for bad in [&[1usize, 1, 1, 4, 4][..], &[2, 1, 4, 4]] {
        assert!(nc.forward_with(&x1, None, None, None, Some(&Tensor::zeros(bad))).is_err());
    }
    let mut tcache = KvCache::new();
    nc.forward_with(&x1.narrow(1, 0, 2).unwrap(), None, None, Some(&mut tcache), None).unwrap();
    let bad_m = Tensor::zeros([1, 1, 2, 99]);
    assert!(
        nc.forward_with(&x1.narrow(1, 2, 2).unwrap(), None, None, Some(&mut tcache), Some(&bad_m)).is_err()
    );
    assert_eq!(tcache.len(), 2);
    let mut empty = KvCache::new();
    empty.append(Tensor::zeros([1, 2, 0, 4]), Tensor::zeros([1, 2, 0, 4])).unwrap();
    assert!(empty.is_empty() && empty.keys().is_none());

    let mut mv = vec![0.0f32; 16];
    for i in 0..4 {
        mv[i * 4 + i + 1..(i + 1) * 4].fill(f32::NEG_INFINITY);
    }
    let y_man =
        nc.forward_with(&x1, None, None, None, Some(&Tensor::from_vec(mv, [1, 1, 4, 4]).unwrap())).unwrap();
    let cmha = MultiHeadAttention::new(nc.config().causal(true), &mut rng);
    copy_module(&cmha, &nc);
    close(&y_man, &cmha.forward(&x1).unwrap(), 1e-6, "manual causal");

    let mut pv = vec![0.0f32; 16];
    pv[12..16].fill(f32::NEG_INFINITY);
    let y_pad =
        nc.forward_with(&x1, None, None, None, Some(&Tensor::from_vec(pv, [1, 1, 4, 4]).unwrap())).unwrap();
    let g_pad = y_pad.sum_all().unwrap().backward().unwrap();
    assert!(f32s(&y_pad).iter().chain(&f32s(g_pad.get(&x1).unwrap())).all(|v| v.is_finite()));

    // KvCache streaming, chunked prefill, and branching clone + truncate.
    {
        let _g = no_grad();
        let smha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(12, 3).causal(true), &mut rng);
        let seq = randn(&[2, 6, 12], &mut rng);
        let full = smha.forward_with(&seq, Some(&rope4), None, None, None).unwrap();
        let (mut cache, mut steps) = (KvCache::new(), Vec::new());
        for t in 0..6 {
            let chunk = seq.narrow(1, t, 1).unwrap();
            steps.push(smha.forward_with(&chunk, Some(&rope4), None, Some(&mut cache), None).unwrap());
            assert_eq!(cache.len(), t + 1);
        }
        close(&Tensor::cat(&steps, 1).unwrap(), &full, 1e-5, "KvCache step");
        let mut cc = KvCache::new();
        let o0 = smha
            .forward_with(&seq.narrow(1, 0, 3).unwrap(), Some(&rope4), None, Some(&mut cc), None)
            .unwrap();
        let o1 = smha
            .forward_with(&seq.narrow(1, 3, 3).unwrap(), Some(&rope4), None, Some(&mut cc), None)
            .unwrap();
        close(&Tensor::cat(&[o0, o1], 1).unwrap(), &full, 1e-5, "KvCache chunk");
        assert!(cache.truncate(7).is_err());
        let prefix = seq.narrow(1, 0, 3).unwrap();
        for idx in 0..2 {
            let mut br = cache.clone();
            br.truncate(3).unwrap();
            let tail = randn(&[2, 2, 12], &mut rng);
            let full_b = Tensor::cat(&[&prefix, &tail], 1).unwrap();
            let want =
                smha.forward_with(&full_b, Some(&rope4), None, None, None).unwrap().narrow(1, 3, 2).unwrap();
            let out = smha.forward_with(&tail, Some(&rope4), None, Some(&mut br), None).unwrap();
            close(&out, &want, 1e-5, "KvCache branch");
            if idx == 0 {
                br.truncate(0).unwrap();
                assert!(br.is_empty());
            }
        }
    }

    // GRUCell & NormGRUCell grad checks + carried F16 hidden state.
    let (x0, x1) = (randn(&[2, 4], &mut rng), randn(&[2, 4], &mut rng));
    let gru = GRUCell::new(4, 3, &mut rng).unwrap();
    let gins = [
        x0.clone(),
        x1.clone(),
        gru.ih.weight.detach(),
        gru.ih.bias.as_ref().unwrap().detach(),
        gru.hh.weight.detach(),
        gru.hh.bias.as_ref().unwrap().detach(),
    ];
    gc(&gins, &opts, |v| {
        let cell = GRUCell::from_linears(
            Linear::from_tensors(v[2].clone(), Some(v[3].clone()))?,
            Linear::from_tensors(v[4].clone(), Some(v[5].clone()))?,
        )?;
        let h1 = cell.step(&v[0], None)?;
        cell.step(&v[1], Some(&h1))
    });
    let h16 = randn(&[2, 3], &mut rng).to_dtype(DType::F16).unwrap();
    close(
        &gru.step(&x0, Some(&h16)).unwrap(),
        &gru.step(&x0, Some(&h16.to_dtype(DType::F32).unwrap())).unwrap(),
        1e-6,
        "gru f16",
    );

    let ngru = NormGRUCell::new(4, 3, &mut rng).unwrap();
    let nins = [
        x0,
        x1,
        ngru.proj.weight.detach(),
        ngru.norm.weight.as_ref().unwrap().detach(),
        ngru.norm.bias.as_ref().unwrap().detach(),
    ];
    gc(&nins, &opts, |v| {
        let cell = NormGRUCell::from_parts(
            4,
            3,
            Linear::from_tensors(v[2].clone(), None)?,
            LayerNorm::from_tensors(9, Some(v[3].clone()), Some(v[4].clone()), LAYER_NORM_EPS)?,
            DEFAULT_NORM_GRU_UPDATE_BIAS,
        )?;
        let h1 = cell.step(&v[0], None)?;
        cell.step(&v[1], Some(&h1))
    });
}

struct WorldBlock {
    time_emb: SinusoidalTimeEmbedding,
    norm: GroupNorm,
    film: FiLM,
    attn: MultiHeadAttention,
    rope2d: RoPE2d,
}

impl WorldBlock {
    fn new(ch: usize, groups: usize, heads: usize, cd: usize, max_hw: usize, rng: &mut Rng) -> Self {
        let blk = Self {
            time_emb: SinusoidalTimeEmbedding::new(cd).unwrap(),
            norm: GroupNorm::new(groups, ch).unwrap(),
            film: FiLM::new(cd, ch).unwrap(),
            attn: MultiHeadAttention::new(MultiHeadAttentionConfig::new(ch, heads), rng),
            rope2d: RoPE2d::new(ch / heads, max_hw, max_hw).unwrap(),
        };
        let _g = no_grad();
        blk.film.proj.weight.copy_from(&Tensor::randn([2 * ch, cd], 0.0, 0.25, rng)).unwrap();
        blk.film.proj.bias.as_ref().unwrap().copy_from(&Tensor::randn([2 * ch], 0.0, 0.1, rng)).unwrap();
        blk
    }

    fn forward_block(&self, x: &Tensor, t: &Tensor) -> Result<Tensor> {
        let cond = self.time_emb.forward(t)?;
        let h = Activation::Gelu.forward(&self.film.modulate_4d(&self.norm.forward(x)?, &cond)?)?;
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
fn checkpoint_module_standard_groups_and_folo_file() {
    let mut rng = Rng::seed(80);
    let blk = Arc::new(WorldBlock::new(8, 2, 2, 6, 4, &mut rng));
    let x = randn(&[2, 8, 2, 2], &mut rng).requires_grad_();
    let t = Tensor::from_slice(&[0.5f32, 2.0], [2]).unwrap().requires_grad_();
    let wl = randn(&[2, 8, 2, 2], &mut rng);

    let y_e = blk.forward_block(&x, &t).unwrap();
    let g_e = y_e.mul(&wl).unwrap().sum_all().unwrap().backward().unwrap();
    let b1 = blk.clone();
    let y_c =
        checkpoint_module(blk.as_ref(), &[&x, &t], move |ins| b1.forward_block(&ins[0], &ins[1])).unwrap();
    assert_eq!(y_c.grad_fn_name(), Some("checkpoint"));
    let g_c = y_c.mul(&wl).unwrap().sum_all().unwrap().backward().unwrap();
    close(&y_c, &y_e, 1e-6, "ckpt y");
    for p in [&x, &t] {
        close(g_c.get(p).unwrap(), g_e.get(p).unwrap(), 1e-5, "ckpt in");
    }
    for (n, p) in blk.named_parameters() {
        close(g_c.get(&p).unwrap(), g_e.get(&p).unwrap(), 1e-5, &n);
    }
    let b_gc = blk.clone();
    let wl_gc = wl.clone();
    gc(
        &[x.detach(), t.detach()],
        &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 16, seed: 81 },
        |ins| {
            let b_in = b_gc.clone();
            Ok(checkpoint_module(b_gc.as_ref(), &[&ins[0], &ins[1]], move |a| {
                b_in.forward_block(&a[0], &a[1])
            })?
            .mul(&wl_gc)?
            .sum_all()?)
        },
    );

    // Mutating registered buffer before backward triggers ModifiedInPlace.
    let b2 = blk.clone();
    let y_m =
        checkpoint_module(blk.as_ref(), &[&x, &t], move |ins| b2.forward_block(&ins[0], &ins[1])).unwrap();
    {
        let _g = no_grad();
        blk.time_emb.freqs.fill_assign(1.0).unwrap();
    }
    assert!(matches!(y_m.sum_all().unwrap().backward(), Err(folo_core::Error::ModifiedInPlace { .. })));

    // Non-leaf intermediate + detached input, and BatchNorm2d stats updated ONCE on replay.
    let (pre, mid) = (Linear::new(8, 8, true, &mut rng), Arc::new(Linear::new(8, 8, true, &mut rng)));
    let (xn, det) = (randn(&[2, 8], &mut rng).requires_grad_(), randn(&[2, 8], &mut rng));
    let y_ref =
        mid.forward(&pre.forward(&xn).unwrap().gelu().unwrap().add(&det).unwrap()).unwrap().silu().unwrap();
    let g_ref = y_ref.sum_all().unwrap().backward().unwrap();
    let h_ck = pre.forward(&xn).unwrap().gelu().unwrap();
    let mc = Arc::clone(&mid);
    let y_ck = checkpoint_module(mid.as_ref(), &[&h_ck, &det], move |i| {
        Ok(mc.forward(&i[0].add(&i[1])?)?.silu()?)
    })
    .unwrap();
    let g_ck = y_ck.sum_all().unwrap().backward().unwrap();
    close(&y_ck, &y_ref, 1e-6, "non-leaf");
    close(g_ck.get(&xn).unwrap(), g_ref.get(&xn).unwrap(), 1e-6, "non-leaf gx");
    close(g_ck.get(&mid.weight).unwrap(), g_ref.get(&mid.weight).unwrap(), 1e-6, "non-leaf gw");

    let (bn_ref, bn_ck) = (BatchNorm2d::new(4), Arc::new(BatchNorm2d::new(4)));
    let img = Tensor::randn([2, 4, 4, 4], 1.5, 0.8, &mut rng).requires_grad_();
    let g_br = bn_ref.forward(&img).unwrap().square().unwrap().sum_all().unwrap().backward().unwrap();
    let bc = Arc::clone(&bn_ck);
    let g_bc = checkpoint_module(bn_ck.as_ref(), &[&img], move |i| bc.forward(&i[0]))
        .unwrap()
        .square()
        .unwrap()
        .sum_all()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(
        (bits(&bn_ck.running_mean), bits(&bn_ck.running_var)),
        (bits(&bn_ref.running_mean), bits(&bn_ref.running_var))
    );
    close(g_bc.get(&img).unwrap(), g_br.get(&img).unwrap(), 1e-5, "BN ckpt gx");
    close(g_bc.get(&bn_ck.weight).unwrap(), g_br.get(&bn_ref.weight).unwrap(), 1e-5, "BN ckpt gw");

    // StandardGroups puts all norm weights (BN/GN/LN/RmsNorm/QK-Norm/NormGRU) into `bn` with wd = 0.
    let model = Sequential::new()
        .push_named("conv", Conv2d::new(Conv2dConfig::new(3, 8, 3), &mut rng))
        .push_named("bn", BatchNorm2d::new(8))
        .push_named("gn", GroupNorm::new(2, 8).unwrap())
        .push_named("ln", LayerNorm::new(8).unwrap())
        .push_named("rn", RmsNorm::new(8).unwrap())
        .push_named("emb", Embedding::new(16, 8, &mut rng).unwrap())
        .push_named("lin", Linear::new(8, 8, true, &mut rng))
        .push_named("mha", MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng));
    let sg = StandardGroups::from_module(&model);
    fn names(v: &[(String, Tensor)]) -> Vec<&str> {
        v.iter().map(|(n, _)| n.as_str()).collect()
    }
    assert_eq!(
        names(&sg.bn),
        ["bn.weight", "gn.weight", "ln.weight", "rn.weight", "mha.q_norm.weight", "mha.k_norm.weight"]
    );
    assert_eq!(
        names(&sg.decay),
        ["conv.weight", "emb.weight", "lin.weight", "mha.qkv.weight", "mha.out_proj.weight"]
    );
    assert_eq!(
        names(&sg.bias),
        ["conv.bias", "bn.bias", "gn.bias", "ln.bias", "lin.bias", "mha.qkv.bias", "mha.out_proj.bias"]
    );
    assert_eq!(
        names(&StandardGroups::from_module(&NormGRUCell::new(8, 4, &mut rng).unwrap()).bn),
        ["norm.weight"]
    );
    let gs = sg.into_groups(1e-3, 0.9, 1e-2);
    assert_eq!([gs[0].weight_decay, gs[1].weight_decay, gs[2].weight_decay], [1e-2, 0.0, 0.0]);

    // FoloFile TaskKind::World round-trip on WorldBlock.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct WorldCfg {
        family: String,
        spec: u32,
        channels: usize,
    }
    let dir = TestDir::new("nn-world-layers-io");
    let path = dir.join("world-block.folo");
    let src = WorldBlock::new(16, 4, 4, 8, 8, &mut rng);
    let (wx, wt) = (randn(&[2, 16, 4, 4], &mut rng), Tensor::from_slice(&[0.5f32, 1.5], [2]).unwrap());
    let want = {
        let _g = no_grad();
        src.forward_block(&wx, &wt).unwrap()
    };
    let cfg = WorldCfg { family: "folo-world".into(), spec: 1, channels: 16 };
    let meta =
        CustomMetadata::new(TaskKind::World, FileKind::Weights, "folo-world-block", cfg.clone()).unwrap();
    save_weights_any(&path, &FileMetadata::from(meta), &src).unwrap();
    let file = FoloFile::open(&path).unwrap();
    assert_eq!(
        (file.task(), file.as_custom_metadata().unwrap().parse_config::<WorldCfg>().unwrap()),
        (TaskKind::World, cfg)
    );
    let dst = WorldBlock::new(16, 4, 4, 8, 8, &mut Rng::seed(222));
    let rep = file.load_for_inference(&dst).unwrap();
    assert!(rep.missing.is_empty() && rep.skipped.is_empty());
    let _g = no_grad();
    assert_eq!(bits(&dst.forward_block(&wx, &wt).unwrap()), bits(&want));
}

fn assert_plan_replays(
    key: &[u64],
    inputs: &[&Tensor],
    mods: &[&dyn Module],
    want: &Tensor,
    label: &str,
    f: impl Fn(&[&Tensor]) -> Result<Tensor>,
) {
    let _g = no_grad();
    let plans = folo_gpu::ForwardPlans::new();
    let exts: Vec<Tensor> =
        mods.iter().flat_map(|m| m.named_tensors().into_iter().map(|nt| nt.tensor)).collect();
    let list = |cb: &mut dyn FnMut(&Tensor)| exts.iter().for_each(cb);
    let mut last = Vec::new();
    for _ in 0..4 {
        last = plans.run_many(key, inputs, &list, |ins| f(ins).map(|o| vec![o]).map_err(core)).unwrap();
    }
    assert!(plans.replays() >= 1, "{label}: replays={}, refusal={:?}", plans.replays(), plans.refusal());
    close(&last[0], want, 1e-4, label);
}

#[test]
fn gpu_world_layers_parity_amp_and_forward_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(100);
    let up = |t: &Tensor| t.to_device(dev).unwrap();

    // 1. WorldBlock GPU forward/backward parity + AMP + ForwardPlans replay.
    let cpu_blk = WorldBlock::new(16, 4, 4, 8, 8, &mut rng);
    let mut gpu_blk = WorldBlock::new(16, 4, 4, 8, 8, &mut Rng::seed(999));
    copy_module(&gpu_blk, &cpu_blk);
    gpu_blk.to_device(dev).unwrap();
    let (xc, tc, wc) = (
        randn(&[2, 16, 4, 4], &mut rng).requires_grad_(),
        Tensor::from_slice(&[0.2f32, 3.7], [2]).unwrap().requires_grad_(),
        randn(&[2, 16, 4, 4], &mut rng),
    );
    let (xg, tg, wg) = (up(&xc.detach()).requires_grad_(), up(&tc.detach()).requires_grad_(), up(&wc));
    let (yc, yg) = (cpu_blk.forward_block(&xc, &tc).unwrap(), gpu_blk.forward_block(&xg, &tg).unwrap());
    close(&yg, &yc, 1e-4, "gpu WorldBlock");
    let (gc_m, gg_m) = (
        yc.mul(&wc).unwrap().sum_all().unwrap().backward().unwrap(),
        yg.mul(&wg).unwrap().sum_all().unwrap().backward().unwrap(),
    );
    close(gg_m.get(&xg).unwrap(), gc_m.get(&xc).unwrap(), 2e-3, "gpu gx");
    close(gg_m.get(&tg).unwrap(), gc_m.get(&tc).unwrap(), 2e-3, "gpu gt");
    for ((n, pc), (_, pg)) in cpu_blk.named_parameters().into_iter().zip(gpu_blk.named_parameters()) {
        close(gg_m.get(&pg).unwrap(), gc_m.get(&pc).unwrap(), 2e-3, &n);
    }
    assert_plan_replays(&[1], &[&xg, &tg], &[&gpu_blk], &yc, "WorldBlock replay", |i| {
        gpu_blk.forward_block(i[0], i[1])
    });

    // 2. Causal MHA + standalone forward_2d replay.
    let mut cmha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(16, 4).causal(true), &mut rng);
    let mut rope = RoPE::new(4, 16).unwrap();
    let seq_c = randn(&[2, 6, 16], &mut rng);
    let want_c = cmha.forward_with(&seq_c, Some(&rope), None, None, None).unwrap();
    cmha.to_device(dev).unwrap();
    rope.to_device(dev).unwrap();
    let seq_g = up(&seq_c).requires_grad_();
    assert_plan_replays(&[2], &[&seq_g], &[&cmha, &rope], &want_c, "causal MHA replay", |i| {
        cmha.forward_with(i[0], Some(&rope), None, None, None)
    });

    let mut sp = MultiHeadAttention::new(MultiHeadAttentionConfig::new(16, 4), &mut rng);
    let mut r2d = RoPE2d::new(4, 4, 4).unwrap();
    let fm_c = randn(&[2, 16, 4, 4], &mut rng);
    let want_2d = sp.forward_2d(&fm_c, Some(&r2d)).unwrap();
    sp.to_device(dev).unwrap();
    r2d.to_device(dev).unwrap();
    let fm_g = up(&fm_c);
    assert_plan_replays(&[3], &[&fm_g], &[&sp, &r2d], &want_2d, "forward_2d replay", |i| {
        sp.forward_2d(i[0], Some(&r2d))
    });

    // 3. AMP: WorldBlock, causal MHA + RoPE, large-logit non-qk_norm MHA, and KvCache + attn_mask.
    let f16 = folo_core::backend::computes_f16(dev);
    {
        let _a = autocast();
        let ya = gpu_blk.forward_block(&xg, &tg).unwrap();
        if f16 {
            assert_eq!(ya.dtype(), DType::F16);
        }
        close(&ya, &yc, 2e-2, "amp WorldBlock");
        let ga = ya.to_dtype(DType::F32).unwrap().mul(&wg).unwrap().sum_all().unwrap().backward().unwrap();
        assert!(f32s(ga.get(&xg).unwrap()).iter().all(|v| v.is_finite()));
        let ca = cmha.forward_with(&seq_g, Some(&rope), None, None, None).unwrap();
        if f16 {
            assert_eq!(ca.dtype(), DType::F16);
        }
        close(&ca, &want_c, 2e-2, "amp causal");
        assert!(
            f32s(
                ca.to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap().get(&seq_g).unwrap()
            )
            .iter()
            .all(|v| v.is_finite())
        );
    }
    let mut big = MultiHeadAttention::from_parts(
        MultiHeadAttentionConfig::new(64, 1).qk_norm(false).bias(false).causal(true),
        Linear::from_tensors(Tensor::full([192, 64], 1.0 / 64.0).requires_grad_(), None).unwrap(),
        None,
        None,
        Linear::from_tensors(Tensor::full([64, 64], 1.0 / 64.0).requires_grad_(), None).unwrap(),
    )
    .unwrap();
    // Q = K = 200 -> scaled logits = 200*200*64/sqrt(64) = 320_000 > f16::MAX (65_504).
    let bx_c = Tensor::full([1, 4, 64], 200.0);
    let want_b = big.forward(&bx_c).unwrap();
    big.to_device(dev).unwrap();
    let bx_g = up(&bx_c).requires_grad_();
    {
        let _a = autocast();
        let gb = big.forward(&bx_g).unwrap();
        if f16 {
            assert_eq!(gb.dtype(), DType::F16);
        }
        close(&gb, &want_b, 5e-2, "amp large-logit");
        assert!(
            f32s(gb.to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap().get(&bx_g).unwrap())
                .iter()
                .all(|v| v.is_finite())
        );
    }
    if folo_core::backend::computes_f16(dev) {
        let cfg_k = MultiHeadAttentionConfig::new(32, 2).causal(true);
        let mk_c = MultiHeadAttention::new(cfg_k, &mut rng);
        let mut mk_g = MultiHeadAttention::new(cfg_k, &mut Rng::seed(999));
        copy_module(&mk_g, &mk_c);
        mk_g.to_device(dev).unwrap();
        let (c1, c2) = (randn(&[1, 3, 32], &mut rng), randn(&[1, 2, 32], &mut rng));
        let m1 = Tensor::from_slice(&[f32::NEG_INFINITY, 0.0, 0.0], [1, 1, 1, 3]).unwrap();
        let m2 = Tensor::from_slice(&[0.0, f32::NEG_INFINITY, 0.0, 0.0, 0.0], [1, 1, 1, 5]).unwrap();
        let (mut cc, mut cg) = (KvCache::new(), KvCache::new());
        let r1 = mk_c.forward_with(&c1, None, None, Some(&mut cc), Some(&m1)).unwrap();
        let r2 = mk_c.forward_with(&c2, None, None, Some(&mut cc), Some(&m2)).unwrap();
        let (_a, _ng) = (autocast(), no_grad());
        let g1 = mk_g.forward_with(&up(&c1), None, None, Some(&mut cg), Some(&up(&m1))).unwrap();
        let g2 = mk_g.forward_with(&up(&c2), None, None, Some(&mut cg), Some(&up(&m2))).unwrap();
        assert_eq!((cg.len(), g1.dtype(), g2.dtype()), (5, DType::F16, DType::F16));
        close(&g1, &r1, 3e-2, "amp kv1");
        close(&g2, &r2, 3e-2, "amp kv2");
    }

    // 4. Extra layer GPU parity: Embedding (F32 & F16 bwd), F16 Sinusoidal, AdaLNZero+LN, GRU, NormGRU.
    let mut emb = Embedding::new(12, 8, &mut rng).unwrap();
    let idx = Tensor::from_slice(&[1i64, 5, 11, 2], [2, 2]).unwrap();
    let want_e = emb.forward(&idx).unwrap();
    emb.to_device(dev).unwrap();
    close(&emb.forward(&up(&idx)).unwrap(), &want_e, 1e-6, "gpu emb");

    let ef_w = up(&Tensor::randn([8, 4], 0.0, 0.1, &mut rng)).to_dtype(DType::F16).unwrap().requires_grad_();
    let ef = Embedding::from_tensor(ef_w).unwrap();
    let gf = ef.forward(&up(&Tensor::from_slice(&[0i64, 2, 5, 2], [2, 2]).unwrap())).unwrap();
    let g_ef = gf.to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
    assert!(f32s(g_ef.get(&ef.weight).unwrap()).iter().all(|v| v.is_finite()));

    let mut sin = SinusoidalTimeEmbedding::new(16).unwrap();
    let t16 = Tensor::from_slice(&[500.0f32, 999.0], [2]).unwrap().to_dtype(DType::F16).unwrap();
    sin.to_dtype(DType::F16).unwrap();
    let want_s = sin.forward(&t16).unwrap();
    sin.to_device(dev).unwrap();
    close(&sin.forward(&up(&t16)).unwrap(), &want_s, 1e-3, "gpu f16 sin");

    let mut adaln = AdaLNZero::new(8, 12).unwrap();
    {
        let _g = no_grad();
        adaln.proj.weight.copy_from(&Tensor::randn([72, 8], 0.0, 0.2, &mut rng)).unwrap();
    }
    let mut ln = LayerNorm::new(12).unwrap();
    let mut gru = GRUCell::new(8, 12, &mut rng).unwrap();
    let mut ngru = NormGRUCell::new(8, 12, &mut rng).unwrap();
    let (cc, tc, hc) = (randn(&[2, 8], &mut rng), randn(&[2, 3, 12], &mut rng), randn(&[2, 12], &mut rng));
    let mc = adaln.forward(&cc).unwrap();
    let want_ad = AdaLNZero::modulate(&ln.forward(&tc).unwrap(), &mc.shift_msa, &mc.scale_msa).unwrap();
    let (want_g, want_n) = (gru.step(&cc, Some(&hc)).unwrap(), ngru.step(&cc, Some(&hc)).unwrap());
    for m in [&mut adaln as &mut dyn Module, &mut ln, &mut gru, &mut ngru] {
        m.to_device(dev).unwrap();
    }
    let (cg, tg, hg) = (up(&cc), up(&tc), up(&hc));
    let mg = adaln.forward(&cg).unwrap();
    close(
        &AdaLNZero::modulate(&ln.forward(&tg).unwrap(), &mg.shift_msa, &mg.scale_msa).unwrap(),
        &want_ad,
        1e-4,
        "adaln",
    );
    close(&gru.step(&cg, Some(&hg)).unwrap(), &want_g, 1e-4, "gpu gru");
    close(&ngru.step(&cg, Some(&hg)).unwrap(), &want_n, 1e-4, "gpu ngru");
}
