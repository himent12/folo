//! GPU integration tests for fused `cwd_loss` and `vfm_cosine_loss`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_no_grad};
use folo_gpu::distill::{cwd_loss, supports_cwd, supports_vfm, vfm_cosine_loss};

use super::{
    TEST_LOCK, assert_all_finite, assert_all_zero, assert_close, assert_modified_in_place, assert_ops,
    assert_registered, check_grad, check_replay, close, dev_randn, f32s, float_dtypes, full_on,
    gpu_finite_diff_check, gpu_vec, leaf, leaf_vec, measure_vram_delta, private_dev_with_buffers,
    private_no_f16_dev, rounded, rounded_leaf, to_dev, zeros_on,
};

fn ref_cwd(s: &[Tensor; 3], t: &[Tensor; 3], temp: f32, gain: f32) -> Tensor {
    let (b, t2) = (s[0].dims()[0], temp * temp);
    (0..3)
        .map(|l| {
            let [bl, c, h, w] = *s[l].dims() else { panic!("rank 4") };
            let prep = |x: &Tensor, det: bool| {
                let y = x.to_dtype(DType::F32).unwrap();
                let y =
                    (if det { y.detach() } else { y }).contiguous().unwrap().reshape([bl, c, h * w]).unwrap();
                if temp == 1.0 { y } else { y.div_scalar(temp).unwrap() }
            };
            let lps = prep(&s[l], false).log_softmax(2).unwrap();
            let (pt, lpt) = with_no_grad(|| {
                let lp = prep(&t[l], true).log_softmax(2).unwrap();
                (lp.exp().unwrap(), lp)
            });
            pt.mul(&lpt.sub(&lps).unwrap())
                .unwrap()
                .sum(2, false)
                .unwrap()
                .sum_all()
                .unwrap()
                .mul_scalar(t2 / (bl * c) as f32)
                .unwrap()
        })
        .reduce(|a, b| a.add(&b).unwrap())
        .unwrap()
        .mul_scalar(gain * b as f32 / 3.0)
        .unwrap()
}

fn ref_vfm(pred: &Tensor, target: &Tensor, mask: &Tensor, gain: f32) -> Tensor {
    let (dev, b) = (pred.device(), pred.dims()[0]);
    let n1 = |x: &Tensor| {
        x.mul(&x.square().unwrap().sum(1, true).unwrap().add_scalar(1e-12).unwrap().rsqrt().unwrap()).unwrap()
    };
    let (tn, mp, mc, z) = with_no_grad(|| {
        let (z, m) = (
            zeros_on([], DType::F32, dev),
            mask.to_dtype(DType::F32).unwrap().detach().contiguous().unwrap(),
        );
        let mp = m.gt_scalar(0.0).unwrap();
        let tc =
            mp.where_cond(&target.to_dtype(DType::F32).unwrap().detach().contiguous().unwrap(), &z).unwrap();
        (n1(&tc), mp.clone(), mp.where_cond(&m, &z).unwrap(), z)
    });
    let pc = mp.where_cond(&pred.to_dtype(DType::F32).unwrap().contiguous().unwrap(), &z).unwrap();
    let cos = n1(&pc).mul(&tn).unwrap().sum(1, true).unwrap();
    let den = with_no_grad(|| mc.sum_all().unwrap().maximum_scalar(1.0).unwrap());
    cos.rsub_scalar(1.0)
        .unwrap()
        .mul(&mc)
        .unwrap()
        .sum_all()
        .unwrap()
        .div(&den)
        .unwrap()
        .mul_scalar(gain * b as f32)
        .unwrap()
}

fn rand_pyr(seed: u64, dims: [[usize; 4]; 3]) -> [Tensor; 3] {
    let mut r = Rng::seed(seed);
    dims.map(|s| Tensor::randn(s, 0.0, 1.5, &mut r))
}
fn mod_mask(b: usize, h: usize, w: usize, m: usize) -> Tensor {
    Tensor::from_vec((0..b * h * w).map(|i| if i % m == 0 { 0.0 } else { 1.0 }).collect(), [b, 1, h, w])
        .unwrap()
}
fn bwd_opt(l: &Tensor, up: Option<f32>, dev: Option<Device>) -> folo_core::Grads {
    match up {
        Some(v) => l
            .backward_with(
                &dev.map_or_else(|| Tensor::scalar(v), |d| Tensor::scalar(v).to_device(d).unwrap()),
            )
            .unwrap(),
        None => l.backward().unwrap(),
    }
}

fn check_cwd(
    dev: Device,
    (sc, tc): (&[Tensor; 3], &[Tensor; 3]),
    (sd, td): (DType, DType),
    (temp, gain, up): (f32, f32, Option<f32>),
    (lt, gt): (f32, f32),
) {
    let (cs, ct) = (sc.each_ref().map(|t| rounded_leaf(t, sd)), tc.each_ref().map(|t| rounded(t, td)));
    let (gs, g_t) = (sc.each_ref().map(|t| leaf(t, dev, sd)), tc.each_ref().map(|t| to_dev(t, dev, td)));
    let (lr, lg) = (ref_cwd(&cs, &ct, temp, gain), cwd_loss(&gs, &g_t, temp, gain).unwrap());
    let (gr, gg) = (bwd_opt(&lr, up, None), bwd_opt(&lg, up, Some(dev)));
    assert_eq!(lg.dtype(), DType::F32);
    close(&lg, &lr, lt, "cwd loss");
    for l in 0..3 {
        let g = gg.get(&gs[l]).unwrap();
        assert_eq!(g.dtype(), sd);
        close(g, gr.get(&cs[l]).unwrap(), gt, "cwd grad");
    }
}

fn check_vfm(
    dev: Device,
    (pc, tc, mc): (&Tensor, &Tensor, &Tensor),
    (pd, td, md): (DType, DType, DType),
    (gain, up): (f32, Option<f32>),
    (lt, gt): (f32, f32),
) {
    let (pr, pg) = (rounded_leaf(pc, pd), leaf(pc, dev, pd));
    let (lr, lg) = (
        ref_vfm(&pr, &rounded(tc, td), &rounded(mc, md), gain),
        vfm_cosine_loss(&pg, &to_dev(tc, dev, td), &to_dev(mc, dev, md), gain).unwrap(),
    );
    let (gr, gg) = (bwd_opt(&lr, up, None), bwd_opt(&lg, up, Some(dev)));
    assert_eq!(lg.dtype(), DType::F32);
    close(&lg, &lr, lt, "vfm loss");
    let g = gg.get(&pg).unwrap();
    assert_eq!(g.dtype(), pd);
    close(g, gr.get(&pr).unwrap(), gt, "vfm grad");
}

#[test]
fn distill_feat_cwd_and_vfm_parity_fd_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let (mut rng, f16) = (Rng::seed(4040), ctx.caps().shader_f16);

    for (si, &dims) in [
        [[2, 4, 1, 1], [2, 6, 3, 5], [2, 8, 4, 4]],
        [[1, 3, 80, 80], [1, 4, 40, 40], [1, 5, 20, 20]],
        [[2, 2, 50, 50], [2, 3, 25, 25], [2, 4, 7, 13]],
    ]
    .iter()
    .enumerate()
    {
        assert!(supports_cwd(dev, &dims));
        let (sc, tc) = (rand_pyr(100 + si as u64, dims), rand_pyr(200 + si as u64, dims));
        for temp in [1.0f32, 4.0] {
            check_cwd(dev, (&sc, &tc), (DType::F32, DType::F32), (temp, 0.75, Some(1.3)), (1e-4, 1e-4));
        }
    }
    let dims = [[2, 4, 12, 16], [2, 6, 7, 9], [2, 8, 4, 4]];
    let (sc, tc) = (rand_pyr(301, dims), rand_pyr(302, dims));
    if f16 {
        for dts in [(DType::F16, DType::F16), (DType::F16, DType::F32), (DType::F32, DType::F16)] {
            check_cwd(dev, (&sc, &tc), dts, (4.0, 1.25, None), (5e-4, 3e-3));
        }
    }
    let (s0, t0) = (
        to_dev(&sc[0], dev, DType::F32).transpose(2, 3).unwrap(),
        to_dev(&tc[0], dev, DType::F32).transpose(2, 3).unwrap().requires_grad_(),
    );
    let (s1, t1, s2, t2) = (
        leaf(&sc[1], dev, DType::F32),
        to_dev(&tc[1], dev, DType::F32).requires_grad_(),
        to_dev(&sc[2], dev, DType::F32),
        to_dev(&tc[2], dev, DType::F32),
    );
    let g = cwd_loss(&[s0.clone(), s1.clone(), s2.clone()], &[t0.clone(), t1.clone(), t2.clone()], 2.0, 1.0)
        .unwrap()
        .backward()
        .unwrap();
    assert!(g.get(&s1).is_some() && g.get(&t0).is_none() && g.get(&t1).is_none());
    assert!(!cwd_loss(&[s0, s1.detach(), s2], &[t0, t1, t2], 2.0, 1.0).unwrap().requires_grad());

    for (b, c, h, w) in [(2, 7, 3, 5), (2, 32, 8, 8), (1, 256, 10, 12), (2, 384, 5, 7), (2, 32, 80, 80)] {
        assert!(supports_vfm(dev, [b, c, h, w]));
        let (pc, t, mc) = (
            Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng),
            Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng),
            mod_mask(b, h, w, 5),
        );
        check_vfm(
            dev,
            (&pc, &t, &mc),
            (DType::F32, DType::F32, DType::F32),
            (0.85, Some(2.25)),
            (1e-4, 1e-4),
        );
    }
    if f16 {
        let (pc, t, mc) = (
            Tensor::randn([2, 35, 5, 5], 0.0, 1.2, &mut rng),
            Tensor::randn([2, 35, 5, 5], 0.0, 1.2, &mut rng),
            mod_mask(2, 5, 5, 4),
        );
        for dts in [
            (DType::F16, DType::F16, DType::F16),
            (DType::F16, DType::F32, DType::F32),
            (DType::F32, DType::F16, DType::F16),
        ] {
            check_vfm(dev, (&pc, &t, &mc), dts, (1.0, None), (5e-4, 3e-3));
        }
    }

    if let Some((dnf, _)) = private_no_f16_dev() {
        check_cwd(dnf, (&sc, &tc), (DType::F16, DType::F16), (4.0, 1.0, None), (5e-4, 3e-3));
        let (pc, t) = (
            Tensor::randn([2, 32, 4, 4], 0.0, 1.2, &mut rng),
            Tensor::randn([2, 32, 4, 4], 0.0, 1.2, &mut rng),
        );
        check_vfm(
            dnf,
            (&pc, &t, &Tensor::ones([2, 1, 4, 4])),
            (DType::F16, DType::F16, DType::F16),
            (1.0, None),
            (5e-4, 3e-3),
        );
    }

    let fdims = [[2, 2, 2, 2], [2, 2, 3, 3], [2, 2, 1, 1]];
    let sdev: Vec<_> = rand_pyr(501, fdims).iter().map(|x| to_dev(x, dev, DType::F32)).collect();
    let tdev = rand_pyr(502, fdims).each_ref().map(|t| to_dev(t, dev, DType::F32));
    for temp in [1.0f32, 4.0] {
        gpu_finite_diff_check(
            &sdev,
            |x| cwd_loss(&[x[0].clone(), x[1].clone(), x[2].clone()], &tdev, temp, 0.75).unwrap(),
            2e-3,
            "cwd fd",
        );
    }
    let (p, t, m) = (
        dev_randn([2, 5, 2, 2], 1.2, dev, DType::F32, &mut rng),
        dev_randn([2, 5, 2, 2], 1.2, dev, DType::F32, &mut rng),
        to_dev(&mod_mask(2, 2, 2, 3), dev, DType::F32),
    );
    gpu_finite_diff_check(
        std::slice::from_ref(&p),
        |x| vfm_cosine_loss(&x[0], &t, &m, 0.9).unwrap(),
        2e-3,
        "vfm fd",
    );
    assert_registered(&ctx, "distill parity+fd");
}

#[test]
fn distill_feat_edges_scaler_inplace_plans_and_vram() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let (mut rng, f16) = (Rng::seed(606), ctx.caps().shader_f16);
    let dims = [[1, 3, 4, 4], [1, 4, 3, 3], [1, 2, 2, 2]];
    let (sb, tb) = (rand_pyr(607, dims), rand_pyr(608, dims));

    // 1. CWD gain==0 (with NaN/Inf), teacher -Inf, active NaN, bad upstream.
    for &dt in float_dtypes(f16) {
        let mut bad = f32s(&sb[0]);
        (bad[0], bad[1]) = (f32::NAN, f32::INFINITY);
        let gs = [leaf_vec(bad, dims[0], dev, dt), leaf(&sb[1], dev, dt), leaf(&sb[2], dev, dt)];
        let z = cwd_loss(&gs, &tb.each_ref().map(|t| to_dev(t, dev, dt)), 4.0, 0.0).unwrap();
        assert_eq!(f32s(&z), vec![0.0]);
        let g = z.backward().unwrap();
        for l in &gs {
            assert_eq!(g.get(l).unwrap().dtype(), dt);
            assert_all_zero(g.get(l).unwrap(), "cwd g=0");
        }
    }
    let mut tv = f32s(&tb[0]);
    tv[0] = f32::NEG_INFINITY;
    let gs = sb.each_ref().map(|t| leaf(t, dev, DType::F32));
    let gt = [
        gpu_vec(tv, dims[0], dev, DType::F32),
        to_dev(&tb[1], dev, DType::F32),
        to_dev(&tb[2], dev, DType::F32),
    ];
    let l = cwd_loss(&gs, &gt, 4.0, 1.0).unwrap();
    assert!(f32s(&l)[0].is_finite());
    assert_all_finite(l.backward().unwrap().get(&gs[0]).unwrap(), "cwd -Inf");
    let mut sv = f32s(&sb[0]);
    sv[0] = f32::NAN;
    let gsn = [
        leaf_vec(sv, dims[0], dev, DType::F32),
        gs[1].detach().requires_grad_(),
        gs[2].detach().requires_grad_(),
    ];
    let ln = cwd_loss(&gsn, &gt, 4.0, 1.0).unwrap();
    assert!(
        f32s(&ln)[0].is_nan()
            && f32s(ln.backward().unwrap().get(&gsn[0]).unwrap())[..16].iter().all(|v| v.is_nan())
    );
    for bad_up in [f32::NAN, f32::INFINITY] {
        let gu = l.backward_with(&Tensor::scalar(bad_up).to_device(dev).unwrap()).unwrap();
        assert!(f32s(gu.get(&gs[0]).unwrap()).iter().any(|v| !v.is_finite()));
    }

    // 2. VFM masked-out NaN/Inf, all-zero mask, pred==0, target==0, active NaN.
    let (b, c, h, w, hw) = (2usize, 16usize, 4usize, 4usize, 16usize);
    let (pc, tc) =
        (Tensor::randn([b, c, h, w], 0.0, 1.0, &mut rng), Tensor::randn([b, c, h, w], 0.0, 1.0, &mut rng));
    let mut mv: Vec<f32> = (0..b * hw).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
    let mc = Tensor::from_vec(mv.clone(), [b, 1, h, w]).unwrap();
    let (mut pvb, mut tvb) = (f32s(&pc), f32s(&tc));
    for (bi, pos) in (0..b).flat_map(|bi| (0..hw).map(move |pos| (bi, pos))) {
        let mi = bi * hw + pos;
        if mv[mi] == 0.0 {
            if pos == 0 {
                mv[mi] = f32::NAN;
            }
            for ch in 0..c {
                let idx = (bi * c + ch) * hw + pos;
                (pvb[idx], tvb[idx]) = (
                    if (ch + pos) % 2 == 0 { f32::NAN } else { f32::INFINITY },
                    if ch % 2 == 0 { f32::NEG_INFINITY } else { f32::NAN },
                );
            }
        }
    }
    let (tcg, mcg, pcg) =
        (to_dev(&tc, dev, DType::F32), to_dev(&mc, dev, DType::F32), leaf(&pc, dev, DType::F32));
    let lc = vfm_cosine_loss(&pcg, &tcg, &mcg, 0.75).unwrap();
    let gc = lc.backward().unwrap();
    let (pbg, tbg, mbg) = (
        leaf_vec(pvb, [b, c, h, w], dev, DType::F32),
        gpu_vec(tvb, [b, c, h, w], dev, DType::F32),
        gpu_vec(mv, [b, 1, h, w], dev, DType::F32),
    );
    let lb = vfm_cosine_loss(&pbg, &tbg, &mbg, 0.75).unwrap();
    close(&lb, &lc, 1e-6, "vfm mnan");
    check_grad(&lb.backward().unwrap(), &gc, &pbg, &pcg, 1e-6, 1e-6, "vfm mnan g");

    let pbz = full_on([b, c, h, w], f32::NAN, DType::F32, dev).requires_grad_();
    let lz = vfm_cosine_loss(&pbz, &tbg, &zeros_on([b, 1, h, w], DType::F32, dev), 1.0).unwrap();
    assert_eq!(f32s(&lz), vec![0.0]);
    assert_all_zero(lz.backward().unwrap().get(&pbz).unwrap(), "vfm zmask");

    let (pzc, pzg) = (
        Tensor::zeros([b, c, h, w]).requires_grad_(),
        zeros_on([b, c, h, w], DType::F32, dev).requires_grad_(),
    );
    let (lzr, lzg) = (ref_vfm(&pzc, &tc, &mc, 1.0), vfm_cosine_loss(&pzg, &tcg, &mcg, 1.0).unwrap());
    close(&lzg, &lzr, 1e-4, "vfm p=0");
    assert_close(
        lzg.backward().unwrap().get(&pzg).unwrap(),
        lzr.backward().unwrap().get(&pzc).unwrap(),
        1e-1,
        1e-4,
        "vfm p=0 g",
    );

    let ptz = leaf(&pc, dev, DType::F32);
    let ltz = vfm_cosine_loss(&ptz, &zeros_on([b, c, h, w], DType::F32, dev), &mcg, 1.0).unwrap();
    assert!(f32s(&ltz)[0].is_finite());
    assert_all_zero(ltz.backward().unwrap().get(&ptz).unwrap(), "vfm t=0");

    let mut pva = f32s(&pc);
    pva[1] = f32::NAN;
    let pag = leaf_vec(pva, [b, c, h, w], dev, DType::F32);
    let lan = vfm_cosine_loss(&pag, &tcg, &mcg, 1.0).unwrap();
    let gan = f32s(lan.backward().unwrap().get(&pag).unwrap());
    assert!(f32s(&lan)[0].is_nan() && gan[1].is_nan() && gan[0] == 0.0);

    // 3. GradScaler(16384), ModifiedInPlace, ForwardPlans, VRAM savings.
    if f16 {
        let dsc = [[2, 32, 16, 16], [2, 64, 8, 8], [2, 64, 4, 4]];
        let (gs16, gt16) = (
            rand_pyr(701, dsc).each_ref().map(|t| leaf(t, dev, DType::F16)),
            rand_pyr(702, dsc).each_ref().map(|t| to_dev(t, dev, DType::F16)),
        );
        let up = Tensor::scalar(16_384.0f32).to_device(dev).unwrap();
        let g = cwd_loss(&gs16, &gt16, 4.0, 1.0).unwrap().backward_with(&up).unwrap();
        let chk = |t: &Tensor| {
            let v = f32s(t);
            assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| x.abs() > 1.0));
        };
        gs16.iter().for_each(|l| chk(g.get(l).unwrap()));
        let (vp, vt) = (
            dev_randn([2, 64, 8, 8], 1.0, dev, DType::F16, &mut rng).requires_grad_(),
            dev_randn([2, 64, 8, 8], 1.0, dev, DType::F16, &mut rng),
        );
        chk(vfm_cosine_loss(&vp, &vt, &full_on([2, 1, 8, 8], 1.0, DType::F16, dev), 1.0)
            .unwrap()
            .backward_with(&up)
            .unwrap()
            .get(&vp)
            .unwrap());
    }
    assert_modified_in_place(&gt[0], &cwd_loss(&gs, &gt, 4.0, 1.0).unwrap());
    assert_modified_in_place(&tcg, &vfm_cosine_loss(&pcg, &tcg, &mcg, 1.0).unwrap());

    let dt = if f16 { DType::F16 } else { DType::F32 };
    let pdims = [[2, 16, 16, 16], [2, 32, 8, 8], [2, 32, 4, 4]];
    let (gsp, gtp) = (
        rand_pyr(801, pdims).each_ref().map(|t| to_dev(t, dev, dt)),
        rand_pyr(802, pdims).each_ref().map(|t| to_dev(t, dev, dt)),
    );
    let dc = assert_ops(&ctx, &["cwd_fwd", "cwd_fwd", "cwd_fwd", "cwd_combine"], "cwd", || {
        with_no_grad(|| cwd_loss(&gsp, &gtp, 4.0, 1.0).unwrap())
    });
    check_replay(&ctx, 4, &[&dc], |p| {
        p.run_many(&[11], &gsp.each_ref(), &|f| gtp.iter().for_each(f), |x| {
            Ok(vec![cwd_loss(&std::array::from_fn(|i| x[i].clone()), &gtp, 4.0, 1.0)?])
        })
    });
    let (vp, vt, vm) = (
        dev_randn([2, 64, 12, 12], 1.0, dev, dt, &mut rng),
        dev_randn([2, 64, 12, 12], 1.0, dev, dt, &mut rng),
        full_on([2, 1, 12, 12], 1.0, dt, dev),
    );
    let dv = assert_ops(&ctx, &["vfm_fwd", "vfm_combine"], "vfm", || {
        with_no_grad(|| vfm_cosine_loss(&vp, &vt, &vm, 1.0).unwrap())
    });
    check_replay(&ctx, 2, &[&dv], |p| {
        p.run(&[22], &vp, &|f| [&vt, &vm].into_iter().for_each(f), |x| {
            Ok(vec![vfm_cosine_loss(x, &vt, &vm, 1.0)?])
        })
    });

    let vdims = [[8, 128, 40, 40], [8, 256, 20, 20], [8, 256, 10, 10]];
    let (gsv, gtv) = (
        rand_pyr(804, vdims).each_ref().map(|t| leaf(t, dev, dt)),
        rand_pyr(805, vdims).each_ref().map(|t| to_dev(t, dev, dt)),
    );
    assert!(
        measure_vram_delta(&ctx, || ref_cwd(&gsv, &gtv, 4.0, 1.0)) > 20 * 1024 * 1024
            && measure_vram_delta(&ctx, || cwd_loss(&gsv, &gtv, 4.0, 1.0).unwrap()) < 1024 * 1024
    );
    let (vp2, vt2, vm2) = (
        dev_randn([8, 256, 20, 20], 1.0, dev, dt, &mut rng).requires_grad_(),
        dev_randn([8, 256, 20, 20], 1.0, dev, dt, &mut rng),
        full_on([8, 1, 20, 20], 1.0, dt, dev),
    );
    assert!(
        measure_vram_delta(&ctx, || ref_vfm(&vp2, &vt2, &vm2, 1.0)) > 6 * 1024 * 1024
            && measure_vram_delta(&ctx, || vfm_cosine_loss(&vp2, &vt2, &vm2, 1.0).unwrap()) < 1024 * 1024
    );
    assert_registered(&ctx, "distill edges");
}
