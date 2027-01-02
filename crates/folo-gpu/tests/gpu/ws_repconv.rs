//! GPU integration tests for fused `WsQARepConv3x3::effective_weight` folding (`try_ws_repconv_fold` / `ws_repconv_fold`).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{try_ws_repconv_fold, ws_repconv_fold};

use super::{
    PoisonGuard, TEST_LOCK, assert_nan_pattern_matches, assert_ops, assert_registered, check_grad,
    check_replay, f16_bits, f32_bits, f32s, float_dtypes, full_on, gpu_finite_diff_check, gpu_vec, leaf,
    measure_vram_delta, nc_leaf_t, nc_pad_leaf, nc_view_t, private_dev_with_buffers, private_no_f16_dev,
    rounded, rounded_leaf, to_dev, zeros_on,
};

fn ref_fold(w33: &Tensor, w13: &Tensor, w31: &Tensor, w11: &Tensor, gid: Option<&Tensor>) -> Tensor {
    let mut w = w33
        .add(&w13.pad(&[(1, 1), (0, 0)], 0.0).unwrap())
        .unwrap()
        .add(&w31.pad(&[(0, 0), (1, 1)], 0.0).unwrap())
        .unwrap()
        .add(&w11.pad(&[(1, 1), (1, 1)], 0.0).unwrap())
        .unwrap();
    if let Some(g) = gid {
        let c = w33.dims()[0];
        let eye = with_no_grad(|| to_dev(&Tensor::eye(c), g.device(), g.dtype()));
        let id = g.reshape([c, 1]).unwrap().mul(&eye).unwrap().reshape([c, c, 1, 1]).unwrap();
        w = w.add(&id.pad(&[(1, 1), (1, 1)], 0.0).unwrap()).unwrap();
    }
    w
}

struct Branches {
    w33: Tensor,
    w13: Tensor,
    w31: Tensor,
    w11: Tensor,
    gid: Option<Tensor>,
}
impl Branches {
    fn rand(seed: u64, co: usize, ci: usize, has_gid: bool) -> Self {
        let mut r = Rng::seed(seed);
        Self {
            w33: Tensor::randn([co, ci, 3, 3], 0.0, 0.5, &mut r),
            w13: Tensor::randn([co, ci, 1, 3], 0.0, 0.5, &mut r),
            w31: Tensor::randn([co, ci, 3, 1], 0.0, 0.5, &mut r),
            w11: Tensor::randn([co, ci, 1, 1], 0.0, 0.5, &mut r),
            gid: has_gid.then(|| Tensor::randn([co], 1.0, 0.4, &mut r)),
        }
    }
    fn map(&self, f: impl Fn(&Tensor) -> Tensor) -> Self {
        Self {
            w33: f(&self.w33),
            w13: f(&self.w13),
            w31: f(&self.w31),
            w11: f(&self.w11),
            gid: self.gid.as_ref().map(f),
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
        ref_fold(&self.w33, &self.w13, &self.w31, &self.w11, self.gid.as_ref())
    }
    fn fold_gpu(&self) -> Tensor {
        ws_repconv_fold(&self.w33, &self.w13, &self.w31, &self.w11, self.gid.as_ref()).unwrap()
    }
    fn try_fold(&self) -> folo_core::Result<Option<Tensor>> {
        try_ws_repconv_fold(&self.w33, &self.w13, &self.w31, &self.w11, self.gid.as_ref())
    }
}

#[track_caller]
fn assert_bits_eq(got: &Tensor, want: &Tensor, dt: DType, label: &str) {
    assert_eq!(got.dtype(), dt, "{label} dtype");
    if dt == DType::F32 {
        assert_eq!(f32_bits(got), f32_bits(want), "{label}");
    } else {
        assert_eq!(f16_bits(got), f16_bits(&want.to_dtype(DType::F16).unwrap()), "{label}");
    }
}

#[test]
fn ws_repconv_parity_fd_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };

    for &dt in float_dtypes(ctx.caps().shader_f16) {
        for (i, &(co, ci, gid)) in
            [(1, 1, true), (7, 13, false), (16, 16, true), (64, 256, false), (256, 256, true)]
                .iter()
                .enumerate()
        {
            let (br, up) = (
                Branches::rand(1000 + i as u64, co, ci, gid),
                Tensor::randn([co, ci, 3, 3], 0.0, 0.7, &mut Rng::seed(2000 + i as u64)),
            );
            let (r, g, up_g) = (br.refs(dt), br.leaves(dev, dt), to_dev(&up, dev, dt));
            let (w_r, w_g) = (r.fold_ref(), g.fold_gpu());
            let (gr, gg) = (w_r.backward_with(&rounded(&up, dt)).unwrap(), w_g.backward_with(&up_g).unwrap());
            assert_eq!((w_g.dtype(), w_g.dims()), (dt, &[co, ci, 3, 3][..]));
            assert_bits_eq(&w_g, &w_r, dt, "fwd");
            for (gt, rt) in [(&g.w33, &r.w33), (&g.w13, &r.w13), (&g.w31, &r.w31), (&g.w11, &r.w11)] {
                assert_bits_eq(gg.get(gt).unwrap(), gr.get(rt).unwrap(), dt, "bwd");
            }
            if let (Some(gl), Some(rl)) = (&g.gid, &r.gid) {
                assert_bits_eq(gg.get(gl).unwrap(), gr.get(rl).unwrap(), dt, "dgid");
            }
            assert!(gg.get(&g.w33).unwrap().same_storage(&up_g));
        }
    }

    // Non-contiguous views + mixed AMP grad dtype.
    let (co, ci) = (12usize, 12usize);
    let (br, up_c) =
        (Branches::rand(3001, co, ci, true), Tensor::randn([co, ci, 3, 3], 0.0, 1.0, &mut Rng::seed(3002)));
    let ((w33_s, w33_v), (w13_s, w13_v), (w31_s, w31_v), (g_s, g_v)) = (
        nc_leaf_t(&br.w33, 0, 1, dev),
        nc_pad_leaf(&br.w13, 0, 2, dev),
        nc_leaf_t(&br.w31, 0, 1, dev),
        nc_pad_leaf(br.gid.as_ref().unwrap(), 0, 3, dev),
    );
    let w11_v = leaf(&br.w11, dev, DType::F32);
    let w_g = ws_repconv_fold(&w33_v, &w13_v, &w31_v, &w11_v, Some(&g_v)).unwrap();
    assert_eq!(f32_bits(&w_g), f32_bits(&br.fold_ref()));
    let (r, gg) = (br.refs(DType::F32), w_g.backward_with(&nc_view_t(&up_c, 0, 1, dev)).unwrap());
    let gr = r.fold_ref().backward_with(&up_c).unwrap();
    for (got, want) in [
        (gg.get(&w33_s).unwrap().transpose(0, 1).unwrap(), gr.get(&r.w33).unwrap()),
        (gg.get(&w13_s).unwrap().narrow(0, 2, co).unwrap(), gr.get(&r.w13).unwrap()),
        (gg.get(&w31_s).unwrap().transpose(0, 1).unwrap(), gr.get(&r.w31).unwrap()),
        (gg.get(&w11_v).unwrap().clone(), gr.get(&r.w11).unwrap()),
        (gg.get(&g_s).unwrap().narrow(0, 3, co).unwrap(), gr.get(r.gid.as_ref().unwrap()).unwrap()),
    ] {
        assert_eq!(f32_bits(&got), f32_bits(want));
    }

    if ctx.caps().shader_f16 {
        let f16 = br.leaves(dev, DType::F16);
        let g16 = f16.fold_gpu().backward_with(&to_dev(&up_c, dev, DType::F32)).unwrap();
        let fg = f16.gid.as_ref().unwrap();
        assert_eq!(
            (g16.get(&f16.w33).unwrap().dtype(), g16.get(fg).unwrap().dtype()),
            (DType::F16, DType::F16)
        );
        check_grad(&g16, &gr, fg, r.gid.as_ref().unwrap(), 2e-3, 2e-3, "amp mixed grad");
    }

    // FD grad checks + CPU / !shader_f16 fallback.
    let mut rng = Rng::seed(4100);
    for &(co, ci, gid) in &[(3usize, 3usize, true), (3, 4, false)] {
        let b = Branches::rand(4101 + ci as u64, co, ci, gid).on_dev(dev, DType::F32);
        let proj = Tensor::randn([co, ci, 3, 3], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let mut ins = vec![b.w33, b.w13, b.w31, b.w11];
        if let Some(g) = b.gid {
            ins.push(g);
        }
        gpu_finite_diff_check(
            &ins,
            |xs| ws_repconv_fold(&xs[0], &xs[1], &xs[2], &xs[3], xs.get(4)).unwrap().mul(&proj).unwrap(),
            1e-3,
            "ws_repconv fd",
        );
    }

    let br = Branches::rand(3100, 8, 8, true);
    assert!(br.try_fold().unwrap().is_none());
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        let g = br.leaves(dev_nf, DType::F32);
        let w_nf = g.try_fold().unwrap().unwrap();
        assert_eq!(f32_bits(&w_nf), f32_bits(&br.fold_ref()));
        assert_eq!(
            f32s(w_nf.sum_all().unwrap().backward().unwrap().get(g.gid.as_ref().unwrap()).unwrap()),
            vec![1.0; 8]
        );
        let h = br.on_dev(dev_nf, DType::F16);
        assert!(
            h.try_fold().unwrap().is_none()
                && matches!(
                    ws_repconv_fold(&h.w33, &h.w13, &h.w31, &h.w11, h.gid.as_ref()),
                    Err(CoreError::NotSupported { .. })
                )
        );
        ctx_nf.sync().unwrap();
        assert_registered(&ctx_nf, "ws_repconv !f16");
    }
    assert_registered(&ctx, "ws_repconv parity");
}

#[test]
fn ws_repconv_edges_plans_dispatch_and_zero_tape_vram() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };

    // 1. NaN/Inf, F16 overflow clamping, GradScaler, partial grads, zero-dim, validation.
    for &dt in float_dtypes(ctx.caps().shader_f16) {
        let (mut v33, mut v13, mut v31, mut v11, mut vg) =
            (vec![1.0f32; 144], vec![0.5f32; 48], vec![0.25f32; 48], vec![0.125f32; 16], vec![2.0f32; 4]);
        (v33[0], v33[2], v13[0], v31[5], v11[2], vg[3]) =
            (f32::NAN, f32::NEG_INFINITY, f32::INFINITY, f32::NAN, f32::INFINITY, f32::NAN);
        let g = Branches {
            w33: Tensor::from_vec(v33, [4, 4, 3, 3]).unwrap(),
            w13: Tensor::from_vec(v13, [4, 4, 1, 3]).unwrap(),
            w31: Tensor::from_vec(v31, [4, 4, 3, 1]).unwrap(),
            w11: Tensor::from_vec(v11, [4, 4, 1, 1]).unwrap(),
            gid: Some(Tensor::from_vec(vg, [4]).unwrap()),
        }
        .leaves(dev, dt);
        let w = g.fold_gpu();
        let wv = f32s(&w);
        assert!(
            wv[0].is_nan()
                && wv[2] == f32::NEG_INFINITY
                && wv[3] == f32::INFINITY
                && wv[16].is_nan()
                && wv[22] == f32::INFINITY
                && wv[139].is_nan()
                && wv[112].is_finite()
        );

        let mut up = vec![1.0f32; 144];
        (up[3], up[10], up[139]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        let up_t = gpu_vec(up, [4, 4, 3, 3], dev, dt);
        let gs = w.backward_with(&up_t).unwrap();
        assert_nan_pattern_matches(gs.get(&g.w33).unwrap(), &up_t, 0.0, 0.0, "bwd nan");
        assert!(f32s(gs.get(&g.w13).unwrap())[0].is_nan() && f32s(gs.get(&g.w31).unwrap())[3].is_infinite());
        assert_eq!(f32s(gs.get(g.gid.as_ref().unwrap()).unwrap()), [1.0, 1.0, 1.0, f32::NEG_INFINITY]);

        if dt == DType::F16 {
            let (mut a33, mut a11) = (vec![0.0f32; 36], vec![0.0f32; 4]);
            (a33[4], a11[0], a33[13], a11[1], a33[22], a11[2]) =
                (65_504.0, 12.0, 65_504.0, 32.0, -65_504.0, -32.0);
            let ov = f32s(
                &ws_repconv_fold(
                    &gpu_vec(a33, [2, 2, 3, 3], dev, DType::F16),
                    &zeros_on([2, 2, 1, 3], DType::F16, dev),
                    &zeros_on([2, 2, 3, 1], DType::F16, dev),
                    &gpu_vec(a11, [2, 2, 1, 1], dev, DType::F16),
                    None,
                )
                .unwrap(),
            );
            assert!(ov[4] == 65_504.0 && ov[13] == f32::INFINITY && ov[22] == f32::NEG_INFINITY);
        }
    }

    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let (g, want) = (
        Branches::rand(5010, 32, 32, true).leaves(dev, dt),
        if dt == DType::F16 { 16_384.0 } else { 65_536.0 },
    );
    let gs =
        g.fold_gpu().backward_with(&full_on([32, 32, 3, 3], 1.0, dt, dev).mul_scalar(want).unwrap()).unwrap();
    for p in [&g.w33, &g.w13, &g.w31, &g.w11, g.gid.as_ref().unwrap()] {
        assert!(f32s(gs.get(p).unwrap()).iter().all(|&x| x == want));
    }

    let b = Branches::rand(5020, 8, 8, true).on_dev(dev, DType::F32);
    let (w33, wg, up) = (
        b.w33.detach().requires_grad_(),
        b.gid.as_ref().unwrap(),
        full_on([8, 8, 3, 3], 1.0, DType::F32, dev),
    );
    let out = ws_repconv_fold(&w33, &b.w13, &b.w31, &b.w11, Some(wg)).unwrap();
    let gs = assert_ops(&ctx, &[], "only-w33", || out.backward_with(&up).unwrap());
    assert!(gs.get(&w33).is_some() && gs.get(&b.w13).is_none() && gs.get(wg).is_none());
    let wg_o = wg.detach().requires_grad_();
    let gs2 = ws_repconv_fold(&w33.detach(), &b.w13, &b.w31, &b.w11, Some(&wg_o))
        .unwrap()
        .backward_with(&up)
        .unwrap();
    assert!(
        gs2.get(&w33).is_none()
            && f32s(gs2.get(&wg_o).unwrap()) == vec![1.0; 8]
            && !b.fold_gpu().requires_grad()
    );

    let [z33, z13, z31, z11] = [[0, 4, 3, 3], [0, 4, 1, 3], [0, 4, 3, 1], [0, 4, 1, 1]]
        .map(|s| zeros_on(s, DType::F32, dev).requires_grad_());
    let zo = ws_repconv_fold(&z33, &z13, &z31, &z11, None).unwrap();
    assert_eq!(
        (
            zo.dims(),
            zo.backward_with(&zeros_on([0, 4, 3, 3], DType::F32, dev)).unwrap().get(&z13).unwrap().dims()
        ),
        (&[0, 4, 3, 3][..], &[0, 4, 1, 3][..])
    );

    let br = Branches::rand(5030, 4, 8, false);
    let a = br.on_dev(dev, DType::F32);
    assert!(
        try_ws_repconv_fold(&a.w33, &a.w13, &a.w31, &a.w11, Some(&full_on([4], 1.0, DType::F32, dev)))
            .is_err()
    );
    assert!(try_ws_repconv_fold(&a.w33, &br.w13, &a.w31, &a.w11, None).is_err());
    assert!(try_ws_repconv_fold(&a.w33, &a.w31, &a.w31, &a.w11, None).is_err());
    if ctx.caps().shader_f16 {
        assert!(
            try_ws_repconv_fold(&a.w33, &to_dev(&br.w13, dev, DType::F16), &a.w31, &a.w11, None).is_err()
        );
    }

    // 2. Dispatch collapse, ForwardPlans replay, zero tape VRAM, no saved-input mutation error.
    drop(_poison);
    let _lk = TEST_LOCK.read().unwrap();
    let g = Branches::rand(6001, 64, 64, true).leaves(dev, dt);
    let w_fwd = assert_ops(&ctx, &["ws_repconv_fold_fwd"], "repconv fwd", || g.fold_gpu());
    let up = full_on([64, 64, 3, 3], 1.0, dt, dev);
    assert_ops(&ctx, &["ws_repconv_fold_bwd"], "repconv bwd", || w_fwd.backward_with(&up).unwrap());

    let d = g.map(Tensor::detach);
    let dg = d.gid.as_ref().unwrap();
    let direct = with_no_grad(|| d.fold_gpu());
    check_replay(&ctx, 1, &[&direct], |plans| {
        plans.run(&[32], &d.w33, &|f| [&d.w13, &d.w31, &d.w11, dg].into_iter().for_each(f), |x| {
            Ok(vec![ws_repconv_fold(x, &d.w13, &d.w31, &d.w11, Some(dg))?])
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

    let bm = Branches::rand(7100, 8, 8, true).leaves(dev, DType::F32);
    let l = bm.fold_gpu().sum_all().unwrap();
    with_no_grad(|| bm.w33.copy_from(&bm.w33.add_scalar(1.0).unwrap()).unwrap());
    assert!(l.backward().is_ok());
    assert_registered(&ctx, "ws_repconv plans+vram");
}
