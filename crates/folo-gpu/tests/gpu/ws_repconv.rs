//! GPU integration tests for fused `WsQARepConv3x3::effective_weight` folding (`try_ws_repconv_fold` / `ws_repconv_fold`):
//! - Forward & backward parity vs unfused `pad + add + eye` across F32, F16, `has_gamma_id` true/false,
//!   shapes `{1, 7, 16, 64, 256, 512}`, non-contiguous / offset views, AMP mixed-dtype upstream grads, and `!shader_f16`
//! - Zero-copy `dw3x3`, partial `requires_grad`, zero-dim, `poison_uninit`, `NaN`/`Inf` & `F16` overflow clamping
//! - Finite-difference gradient checks on GPU (`has_gamma_id` true & false)
//! - `ForwardPlans` bit-exact replay, single-dispatch fwd & bwd collapse, `GradScaler`, zero tape VRAM growth, and precompile registry.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{try_ws_repconv_fold, ws_repconv_fold};

use super::{
    PoisonGuard, TEST_LOCK, assert_nan_pattern_matches, assert_ops, assert_registered, check_grad,
    check_replay, f16_bits, f32_bits, f32s, float_dtypes, full_on, gpu_finite_diff_check, gpu_vec, leaf,
    measure_vram_delta, private_dev_with_buffers, private_no_f16_dev, rounded, rounded_leaf, to_dev,
    zeros_on,
};

fn ref_ws_repconv_fold(
    w3x3: &Tensor,
    w1x3: &Tensor,
    w3x1: &Tensor,
    w1x1: &Tensor,
    gid: Option<&Tensor>,
) -> Tensor {
    let mut w = w3x3
        .add(&w1x3.pad(&[(1, 1), (0, 0)], 0.0).unwrap())
        .unwrap()
        .add(&w3x1.pad(&[(0, 0), (1, 1)], 0.0).unwrap())
        .unwrap()
        .add(&w1x1.pad(&[(1, 1), (1, 1)], 0.0).unwrap())
        .unwrap();
    if let Some(g) = gid {
        let c = w3x3.dims()[0];
        let eye = with_no_grad(|| to_dev(&Tensor::eye(c), g.device(), g.dtype()));
        let id = g.reshape([c, 1]).unwrap().mul(&eye).unwrap().reshape([c, c, 1, 1]).unwrap();
        w = w.add(&id.pad(&[(1, 1), (1, 1)], 0.0).unwrap()).unwrap();
    }
    w
}

struct Branches {
    w3x3: Tensor,
    w1x3: Tensor,
    w3x1: Tensor,
    w1x1: Tensor,
    gamma_id: Option<Tensor>,
}

impl Branches {
    fn rand(seed: u64, co: usize, ci: usize, has_gid: bool) -> Self {
        let mut rng = Rng::seed(seed);
        Self {
            w3x3: Tensor::randn([co, ci, 3, 3], 0.0, 0.5, &mut rng),
            w1x3: Tensor::randn([co, ci, 1, 3], 0.0, 0.5, &mut rng),
            w3x1: Tensor::randn([co, ci, 3, 1], 0.0, 0.5, &mut rng),
            w1x1: Tensor::randn([co, ci, 1, 1], 0.0, 0.5, &mut rng),
            gamma_id: has_gid.then(|| Tensor::randn([co], 1.0, 0.4, &mut rng)),
        }
    }
    fn map(&self, f: impl Fn(&Tensor) -> Tensor) -> Self {
        Self {
            w3x3: f(&self.w3x3),
            w1x3: f(&self.w1x3),
            w3x1: f(&self.w3x1),
            w1x1: f(&self.w1x1),
            gamma_id: self.gamma_id.as_ref().map(f),
        }
    }
    fn refs(&self, dt: DType) -> Self {
        self.map(|t| rounded_leaf(t, dt))
    }
    fn leaves(&self, dev: Device, dt: DType) -> Self {
        self.map(|t| leaf(t, dev, dt))
    }
    fn on_dev(&self, dev: Device, dt: DType) -> Self {
        self.map(|t| to_dev(t, dev, dt))
    }
    fn fold_ref(&self) -> Tensor {
        ref_ws_repconv_fold(&self.w3x3, &self.w1x3, &self.w3x1, &self.w1x1, self.gamma_id.as_ref())
    }
    fn fold_gpu(&self) -> Tensor {
        ws_repconv_fold(&self.w3x3, &self.w1x3, &self.w3x1, &self.w1x1, self.gamma_id.as_ref()).unwrap()
    }
    fn try_fold(&self) -> folo_core::Result<Option<Tensor>> {
        try_ws_repconv_fold(&self.w3x3, &self.w1x3, &self.w3x1, &self.w1x1, self.gamma_id.as_ref())
    }
}

#[track_caller]
fn assert_bits_eq(got: &Tensor, want_f32: &Tensor, dt: DType, label: &str) {
    assert_eq!(got.dtype(), dt, "{label} dtype");
    if dt == DType::F32 {
        assert_eq!(f32_bits(got), f32_bits(want_f32), "{label} bits");
    } else {
        assert_eq!(f16_bits(got), f16_bits(&want_f32.to_dtype(DType::F16).unwrap()), "{label} f16 bits");
    }
}

#[test]
fn ws_repconv_parity_f32_f16_shapes_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };

    let cases = [
        (1usize, 1usize, true),
        (1, 1, false),
        (1, 16, false),
        (7, 13, false),
        (16, 16, true),
        (16, 16, false),
        (64, 64, true),
        (64, 256, false),
        (256, 256, true),
        (512, 512, true),
    ];
    for &dt in float_dtypes(ctx.caps().shader_f16) {
        for (i, &(co, ci, has_gid)) in cases.iter().enumerate() {
            let br = Branches::rand(1000 + i as u64, co, ci, has_gid);
            let upstream = Tensor::randn([co, ci, 3, 3], 0.0, 0.7, &mut Rng::seed(2000 + i as u64));
            let (r, g) = (br.refs(dt), br.leaves(dev, dt));
            let (w_ref, w_gpu, up_gpu) = (r.fold_ref(), g.fold_gpu(), to_dev(&upstream, dev, dt));
            let (g_ref, g_gpu) = (
                w_ref.backward_with(&rounded(&upstream, dt)).unwrap(),
                w_gpu.backward_with(&up_gpu).unwrap(),
            );
            assert_eq!((w_gpu.dtype(), w_gpu.dims()), (dt, &[co, ci, 3, 3][..]));
            let lbl = format!("ws_repconv {dt} {co}x{ci} gid={has_gid}");
            assert_bits_eq(&w_gpu, &w_ref, dt, &format!("{lbl} fwd"));
            for (nm, gt, rt) in [
                ("dw3x3", &g.w3x3, &r.w3x3),
                ("dw1x3", &g.w1x3, &r.w1x3),
                ("dw3x1", &g.w3x1, &r.w3x1),
                ("dw1x1", &g.w1x1, &r.w1x1),
            ] {
                assert_bits_eq(g_gpu.get(gt).unwrap(), g_ref.get(rt).unwrap(), dt, &format!("{lbl} {nm}"));
            }
            if let (Some(gl), Some(rl)) = (&g.gamma_id, &r.gamma_id) {
                assert_bits_eq(
                    g_gpu.get(gl).unwrap(),
                    g_ref.get(rl).unwrap(),
                    dt,
                    &format!("{lbl} dgamma_id"),
                );
            }
            assert!(g_gpu.get(&g.w3x3).unwrap().same_storage(&up_gpu), "{lbl}: dw3x3 should be zero-copy");
        }
    }

    // 2. Non-contiguous transposed & offset-narrow inputs + non-contiguous upstream grad + mixed AMP grad dtype.
    let (co, ci) = (12usize, 12usize);
    let (br, up_cpu) =
        (Branches::rand(3001, co, ci, true), Tensor::randn([co, ci, 3, 3], 0.0, 1.0, &mut Rng::seed(3002)));
    let w33_s = leaf(&br.w3x3.transpose(0, 1).unwrap().contiguous().unwrap(), dev, DType::F32);
    let w13_s = leaf(&Tensor::cat(&[&Tensor::zeros([2, ci, 1, 3]), &br.w1x3], 0).unwrap(), dev, DType::F32);
    let w31_s = leaf(&br.w3x1.transpose(0, 1).unwrap().contiguous().unwrap(), dev, DType::F32);
    let w11_v = leaf(&br.w1x1, dev, DType::F32);
    let g_s = leaf(
        &Tensor::cat(&[&Tensor::zeros([3]), br.gamma_id.as_ref().unwrap()], 0).unwrap(),
        dev,
        DType::F32,
    );
    let w_gpu = ws_repconv_fold(
        &w33_s.transpose(0, 1).unwrap(),
        &w13_s.narrow(0, 2, co).unwrap(),
        &w31_s.transpose(0, 1).unwrap(),
        &w11_v,
        Some(&g_s.narrow(0, 3, co).unwrap()),
    )
    .unwrap();
    assert_eq!(f32_bits(&w_gpu), f32_bits(&br.fold_ref()), "non-contig fwd");
    let up_t = to_dev(&up_cpu.transpose(0, 1).unwrap().contiguous().unwrap(), dev, DType::F32)
        .transpose(0, 1)
        .unwrap();
    let (r, g_gpu) = (br.refs(DType::F32), w_gpu.backward_with(&up_t).unwrap());
    let g_ref = r.fold_ref().backward_with(&up_cpu).unwrap();
    for (got, want) in [
        (g_gpu.get(&w33_s).unwrap().transpose(0, 1).unwrap(), g_ref.get(&r.w3x3).unwrap()),
        (g_gpu.get(&w13_s).unwrap().narrow(0, 2, co).unwrap(), g_ref.get(&r.w1x3).unwrap()),
        (g_gpu.get(&w31_s).unwrap().transpose(0, 1).unwrap(), g_ref.get(&r.w3x1).unwrap()),
        (g_gpu.get(&w11_v).unwrap().clone(), g_ref.get(&r.w1x1).unwrap()),
        (
            g_gpu.get(&g_s).unwrap().narrow(0, 3, co).unwrap(),
            g_ref.get(r.gamma_id.as_ref().unwrap()).unwrap(),
        ),
    ] {
        assert_eq!(f32_bits(&got), f32_bits(want));
    }
    if ctx.caps().shader_f16 {
        let f16 = br.leaves(dev, DType::F16);
        let g16 = f16.fold_gpu().backward_with(&to_dev(&up_cpu, dev, DType::F32)).unwrap();
        let fg = f16.gamma_id.as_ref().unwrap();
        assert_eq!(
            (g16.get(&f16.w3x3).unwrap().dtype(), g16.get(fg).unwrap().dtype()),
            (DType::F16, DType::F16)
        );
        check_grad(&g16, &g_ref, fg, r.gamma_id.as_ref().unwrap(), 2e-3, 2e-3, "amp mixed grad");
    }

    // 3. `!shader_f16` device & CPU fallback.
    let br = Branches::rand(3100, 8, 8, true);
    assert!(br.try_fold().unwrap().is_none());
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        let g = br.leaves(dev_nf, DType::F32);
        let w_nf = g.try_fold().unwrap().unwrap();
        assert_eq!(f32_bits(&w_nf), f32_bits(&br.fold_ref()), "!f16 f32 parity");
        let gs = w_nf.sum_all().unwrap().backward().unwrap();
        assert_eq!(f32s(gs.get(g.gamma_id.as_ref().unwrap()).unwrap()), vec![1.0; 8]);
        let h = br.on_dev(dev_nf, DType::F16);
        assert!(h.try_fold().unwrap().is_none());
        assert!(matches!(
            ws_repconv_fold(&h.w3x3, &h.w1x3, &h.w3x1, &h.w1x1, h.gamma_id.as_ref()),
            Err(CoreError::NotSupported { .. })
        ));
        ctx_nf.sync().unwrap();
        assert_registered(&ctx_nf, "ws_repconv !f16");
    }
    assert_registered(&ctx, "ws_repconv parity");
}

#[test]
fn ws_repconv_finite_diff_grad_checks_on_gpu() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, _ctx)) = private_dev_with_buffers(6) else { return };
    let mut rng = Rng::seed(4100);
    for &(co, ci, has_gid) in &[(3usize, 3usize, true), (3, 4, false)] {
        let br = Branches::rand(4101 + ci as u64, co, ci, has_gid).on_dev(dev, DType::F32);
        let proj = Tensor::randn([co, ci, 3, 3], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let mut ins = vec![br.w3x3, br.w1x3, br.w3x1, br.w1x1];
        if let Some(g) = br.gamma_id {
            ins.push(g);
        }
        gpu_finite_diff_check(
            &ins,
            |xs| ws_repconv_fold(&xs[0], &xs[1], &xs[2], &xs[3], xs.get(4)).unwrap().mul(&proj).unwrap(),
            1e-3,
            &format!("ws_repconv fd {co}x{ci} gid={has_gid}"),
        );
    }
}

#[test]
fn ws_repconv_edge_cases_nan_inf_grad_scaler_partial_grad_and_poison() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };

    for &dt in float_dtypes(ctx.caps().shader_f16) {
        let (mut v33, mut v13, mut v31, mut v11, mut vg) =
            (vec![1.0f32; 144], vec![0.5f32; 48], vec![0.25f32; 48], vec![0.125f32; 16], vec![2.0f32; 4]);
        (v33[0], v33[2], v13[0], v31[5], v11[2], vg[3]) =
            (f32::NAN, f32::NEG_INFINITY, f32::INFINITY, f32::NAN, f32::INFINITY, f32::NAN);
        let g = Branches {
            w3x3: Tensor::from_vec(v33, [4, 4, 3, 3]).unwrap(),
            w1x3: Tensor::from_vec(v13, [4, 4, 1, 3]).unwrap(),
            w3x1: Tensor::from_vec(v31, [4, 4, 3, 1]).unwrap(),
            w1x1: Tensor::from_vec(v11, [4, 4, 1, 1]).unwrap(),
            gamma_id: Some(Tensor::from_vec(vg, [4]).unwrap()),
        }
        .leaves(dev, dt);
        let w = g.fold_gpu();
        let wv = f32s(&w);
        assert!(wv[0].is_nan() && wv[2].is_infinite() && wv[2] < 0.0 && wv[3].is_infinite() && wv[3] > 0.0);
        assert!(
            wv[16].is_nan()
                && wv[22].is_infinite()
                && wv[22] > 0.0
                && wv[139].is_nan()
                && wv[112].is_finite()
        );

        let mut up = vec![1.0f32; 144];
        (up[3], up[10], up[139]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        let up_t = gpu_vec(up, [4, 4, 3, 3], dev, dt);
        let gs = w.backward_with(&up_t).unwrap();
        assert_nan_pattern_matches(gs.get(&g.w3x3).unwrap(), &up_t, 0.0, 0.0, "bwd nan dw3x3");
        assert!(
            f32s(gs.get(&g.w1x3).unwrap())[0].is_nan() && f32s(gs.get(&g.w3x1).unwrap())[3].is_infinite()
        );
        let dgv = f32s(gs.get(g.gamma_id.as_ref().unwrap()).unwrap());
        assert!(dgv[0] == 1.0 && dgv[1] == 1.0 && dgv[2] == 1.0 && dgv[3].is_infinite() && dgv[3] < 0.0);

        if dt == DType::F16 {
            let (mut a33, mut a11) = (vec![0.0f32; 36], vec![0.0f32; 4]);
            (a33[4], a11[0], a33[13], a11[1], a33[22], a11[2]) =
                (65_504.0, 12.0, 65_504.0, 32.0, -65_504.0, -32.0);
            let o = ws_repconv_fold(
                &gpu_vec(a33, [2, 2, 3, 3], dev, DType::F16),
                &zeros_on([2, 2, 1, 3], DType::F16, dev),
                &zeros_on([2, 2, 3, 1], DType::F16, dev),
                &gpu_vec(a11, [2, 2, 1, 1], dev, DType::F16),
                None,
            )
            .unwrap();
            let ov = f32s(&o);
            assert!(
                ov[4] == 65_504.0
                    && ov[13].is_infinite()
                    && ov[13] > 0.0
                    && ov[22].is_infinite()
                    && ov[22] < 0.0
            );
        }
    }

    // 2. GradScaler high loss scale in F16 & F32.
    {
        let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
        let (g, want) = (
            Branches::rand(5010, 32, 32, true).leaves(dev, dt),
            if dt == DType::F16 { 16_384.0 } else { 65_536.0 },
        );
        let gs = g
            .fold_gpu()
            .backward_with(&full_on([32, 32, 3, 3], 1.0, dt, dev).mul_scalar(want).unwrap())
            .unwrap();
        for p in [&g.w3x3, &g.w1x3, &g.w3x1, &g.w1x1, g.gamma_id.as_ref().unwrap()] {
            assert!(f32s(gs.get(p).unwrap()).iter().all(|&x| x == want));
        }
    }

    // 3. Partial requires_grad.
    {
        let b = Branches::rand(5020, 8, 8, true).on_dev(dev, DType::F32);
        let (w33, wg, up) = (
            b.w3x3.detach().requires_grad_(),
            b.gamma_id.as_ref().unwrap(),
            full_on([8, 8, 3, 3], 1.0, DType::F32, dev),
        );
        let out = ws_repconv_fold(&w33, &b.w1x3, &b.w3x1, &b.w1x1, Some(wg)).unwrap();
        let gs = assert_ops(&ctx, &[], "only-w3x3 bwd", || out.backward_with(&up).unwrap());
        assert!(gs.get(&w33).is_some() && gs.get(&b.w1x3).is_none() && gs.get(wg).is_none());
        let wg_only = wg.detach().requires_grad_();
        let gs2 = ws_repconv_fold(&w33.detach(), &b.w1x3, &b.w3x1, &b.w1x1, Some(&wg_only))
            .unwrap()
            .backward_with(&up)
            .unwrap();
        assert!(
            gs2.get(&w33).is_none()
                && f32s(gs2.get(&wg_only).unwrap()) == vec![1.0; 8]
                && !b.fold_gpu().requires_grad()
        );
    }

    // 4. Zero-dim tensors & validation error paths.
    let (z33, z13, z31, z11) = (
        zeros_on([0, 4, 3, 3], DType::F32, dev).requires_grad_(),
        zeros_on([0, 4, 1, 3], DType::F32, dev).requires_grad_(),
        zeros_on([0, 4, 3, 1], DType::F32, dev).requires_grad_(),
        zeros_on([0, 4, 1, 1], DType::F32, dev).requires_grad_(),
    );
    let out = ws_repconv_fold(&z33, &z13, &z31, &z11, None).unwrap();
    assert_eq!(out.dims(), &[0, 4, 3, 3]);
    assert_eq!(
        out.backward_with(&zeros_on([0, 4, 3, 3], DType::F32, dev)).unwrap().get(&z13).unwrap().dims(),
        &[0, 4, 1, 3]
    );

    let br = Branches::rand(5030, 4, 8, false);
    let a = br.on_dev(dev, DType::F32);
    assert!(
        try_ws_repconv_fold(&a.w3x3, &a.w1x3, &a.w3x1, &a.w1x1, Some(&full_on([4], 1.0, DType::F32, dev)))
            .is_err()
    );
    assert!(try_ws_repconv_fold(&a.w3x3, &br.w1x3, &a.w3x1, &a.w1x1, None).is_err());
    assert!(try_ws_repconv_fold(&a.w3x3, &a.w3x1, &a.w3x1, &a.w1x1, None).is_err());
    if ctx.caps().shader_f16 {
        assert!(
            try_ws_repconv_fold(&a.w3x3, &to_dev(&br.w1x3, dev, DType::F16), &a.w3x1, &a.w1x1, None).is_err()
        );
    }
}

#[test]
fn ws_repconv_forward_plans_dispatch_collapse_and_zero_tape_vram() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };

    let g = Branches::rand(6001, 64, 64, true).leaves(dev, dt);
    let w_fwd = assert_ops(&ctx, &["ws_repconv_fold_fwd"], "repconv fwd", || g.fold_gpu());
    let up = full_on([64, 64, 3, 3], 1.0, dt, dev);
    assert_ops(&ctx, &["ws_repconv_fold_bwd"], "repconv bwd", || w_fwd.backward_with(&up).unwrap());

    let d = g.map(Tensor::detach);
    let dg = d.gamma_id.as_ref().unwrap();
    let direct = with_no_grad(|| d.fold_gpu());
    check_replay(&ctx, 1, &[&direct], |plans| {
        plans.run(&[32], &d.w3x3, &|f| [&d.w1x3, &d.w3x1, &d.w1x1, dg].into_iter().for_each(f), |x| {
            Ok(vec![ws_repconv_fold(x, &d.w1x3, &d.w3x1, &d.w1x1, Some(dg))?])
        })
    });

    let layers: Vec<_> =
        (0..14).map(|i| Branches::rand(7000 + i as u64, 256, 256, true).leaves(dev, DType::F32)).collect();
    let sum_fold = |fused: bool| {
        layers.iter().fold(zeros_on([], DType::F32, dev), |acc, b| {
            acc.add(&(if fused { b.fold_gpu() } else { b.fold_ref() }).sum_all().unwrap()).unwrap()
        })
    };
    let (r_d, f_d) =
        (measure_vram_delta(&ctx, || sum_fold(false)), measure_vram_delta(&ctx, || sum_fold(true)));
    assert!(r_d > 3 * 1024 * 1024 && f_d <= 4096, "ref={r_d}B vs fused={f_d}B");

    let b = Branches::rand(7100, 8, 8, true).leaves(dev, DType::F32);
    let l = b.fold_gpu().sum_all().unwrap();
    with_no_grad(|| b.w3x3.copy_from(&b.w3x3.add_scalar(1.0).unwrap()).unwrap());
    assert!(l.backward().is_ok());
    assert_registered(&ctx, "ws_repconv plans+vram");
}
