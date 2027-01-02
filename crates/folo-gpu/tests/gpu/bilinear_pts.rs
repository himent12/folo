//! GPU integration tests for differentiable WebGPU-portable 2-D bilinear point sampling (`try_bilinear_pts_sample`).

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::try_bilinear_pts_sample;

use super::{
    PoisonGuard, PreflightCapGuard, TEST_LOCK, assert_deterministic, assert_modified_in_place,
    assert_nan_pattern_matches, assert_ops, assert_registered, assert_slice_close, assert_vram_less,
    check_grad, check_named_grads, check_nan_grads, check_replay, cpu_leaf, dev_unif, f32_bits, f32s,
    full_on, gpu_finite_diff_sampled, gpu_vec, leaf, leaf_vec, maybe_leaf, nc_leaf_t, nc_pad_leaf, nc_view_t,
    private_dev_with_buffers, private_no_f16_dev, rand_u, rounded, rounded_leaf, to_dev, to_f32_t, zeros_on,
};

fn bpts(f: &Tensor, px: &Tensor, py: &Tensor, st: f32, pts: usize) -> Tensor {
    try_bilinear_pts_sample(f, px, py, st, pts).unwrap().unwrap()
}

fn unfused_bpts(feat: &Tensor, px: &Tensor, py: &Tensor, st: f32, pts: usize) -> Tensor {
    let ((b, c, h, w), (_, m)) = (feat.dims4().unwrap(), px.dims2().unwrap());
    let (mx, my) = ((w - 1) as f32, (h - 1) as f32);
    let gx = px.div_scalar(st).unwrap().sub_scalar(0.5).unwrap().clamp(0.0, mx).unwrap();
    let gy = py.div_scalar(st).unwrap().sub_scalar(0.5).unwrap().clamp(0.0, my).unwrap();
    let (x0, y0, idx4) = with_no_grad(|| {
        let (x0, y0) = (gx.floor().unwrap(), gy.floor().unwrap());
        let (x1, y1) = (
            x0.add_scalar(1.0).unwrap().clamp(0.0, mx).unwrap(),
            y0.add_scalar(1.0).unwrap().clamp(0.0, my).unwrap(),
        );
        let (r0, r1) = (y0.mul_scalar(w as f32).unwrap(), y1.mul_scalar(w as f32).unwrap());
        let ix = |r: &Tensor, x: &Tensor| r.add(x).unwrap().to_dtype(DType::U32).unwrap();
        (
            x0.clone(),
            y0.clone(),
            Tensor::cat(&[&ix(&r0, &x0), &ix(&r0, &x1), &ix(&r1, &x0), &ix(&r1, &x1)], 1).unwrap(),
        )
    });
    let (wx1, wy1) = (gx.sub(&x0).unwrap(), gy.sub(&y0).unwrap());
    let (wx0, wy0) = (wx1.rsub_scalar(1.0).unwrap(), wy1.rsub_scalar(1.0).unwrap());
    let wt = Tensor::stack(
        &[&wy0.mul(&wx0).unwrap(), &wy0.mul(&wx1).unwrap(), &wy1.mul(&wx0).unwrap(), &wy1.mul(&wx1).unwrap()],
        1,
    )
    .unwrap()
    .unsqueeze(1)
    .unwrap();
    let ix = idx4.unsqueeze(1).unwrap().broadcast_to([b, c, 4 * m]).unwrap().contiguous().unwrap();
    let g =
        to_f32_t(feat).reshape([b, c, h * w]).unwrap().gather(2, &ix).unwrap().reshape([b, c, 4, m]).unwrap();
    g.mul(&wt)
        .unwrap()
        .sum(2, false)
        .unwrap()
        .reshape([b, c, m / pts, pts])
        .unwrap()
        .transpose(1, 2)
        .unwrap()
        .contiguous()
        .unwrap()
        .reshape([b, m / pts, c * pts])
        .unwrap()
}

fn make_coords(b: usize, m: usize, h: usize, w: usize, st: f32, rng: &mut Rng) -> (Tensor, Tensor) {
    let (mx, my) = (w as f32 * st, h as f32 * st);
    let (mut px, mut py) = (Vec::with_capacity(b * m), Vec::with_capacity(b * m));
    for i in 0..b * m {
        let (x, y) = match i % 13 {
            0 => (-4.0, -4.0),
            1 => (mx + 8.0, my + 8.0),
            2 => (0.5 * st, 0.5 * st),
            3 => ((w as f32 - 0.5) * st, (h as f32 - 0.5) * st),
            4 => (0.0, my),
            5 => (mx, 0.0),
            6 => (f32::NEG_INFINITY, rng.uniform(0.0, my)),
            7 => (rng.uniform(0.0, mx), f32::INFINITY),
            _ => (rng.uniform(-2.0, mx + 2.0), rng.uniform(-2.0, my + 2.0)),
        };
        px.push(x);
        py.push(y);
    }
    (Tensor::from_vec(px, [b, m]).unwrap(), Tensor::from_vec(py, [b, m]).unwrap())
}

#[test]
fn bilinear_pts_parity_dtypes_shapes_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let (mut rng, f16) = (Rng::seed(5610), ctx.caps().shader_f16);

    let check = |d, (b, c, h, w, k, pts, st), (fdt, udt), (ft, dft, dct), rng: &mut Rng| {
        let (fc, (pxc, pyc), uc) = (
            rand_u([b, c, h, w], -1.5, 1.5, rng),
            make_coords(b, k * pts, h, w, st, rng),
            rand_u([b, k, c * pts], -1.0, 1.0, rng),
        );
        let (fr, pxr, pyr) = (rounded_leaf(&fc, fdt), cpu_leaf(&pxc), cpu_leaf(&pyc));
        let yr = unfused_bpts(&fr, &pxr, &pyr, st, pts);
        let gr = yr.backward_with(&rounded(&uc, udt)).unwrap();
        let (fg, pxg, pyg) = (leaf(&fc, d, fdt), leaf(&pxc, d, DType::F32), leaf(&pyc, d, DType::F32));
        let yg = bpts(&fg, &pxg, &pyg, st, pts);
        assert_eq!((yg.dtype(), yg.dims()), (DType::F32, &[b, k, c * pts][..]));
        let gg = yg.backward_with(&to_dev(&uc, d, udt)).unwrap();
        assert_eq!(
            (gg.get(&fg).unwrap().dtype(), gg.get(&pxg).unwrap().dtype(), gg.get(&pyg).unwrap().dtype()),
            (fdt, DType::F32, DType::F32)
        );
        assert_slice_close(&f32s(&yg), &f32s(&yr), ft, ft, "bpts fwd");
        check_grad(&gg, &gr, &fg, &fr, dft, dft, "bpts df");
        check_named_grads(&gg, &gr, &[("dpx", &pxg, &pxr), ("dpy", &pyg, &pyr)], dct, dct, "bpts");
    };

    let combos: &[(DType, DType)] = if f16 {
        &[
            (DType::F32, DType::F32),
            (DType::F16, DType::F16),
            (DType::F16, DType::F32),
            (DType::F32, DType::F16),
        ]
    } else {
        &[(DType::F32, DType::F32)]
    };
    for &dts in combos {
        let f32_all = dts == (DType::F32, DType::F32);
        let tols = if f32_all { (2e-5, 1e-4, 1e-4) } else { (1e-4, 3e-2, 5e-3) };
        for &sh in &[
            (2, 8, 6, 7, 5, 9, 8.0),
            (2, 16, 40, 40, 17, 9, 16.0),
            (1, 4, 1, 1, 4, 9, 32.0),
            (2, 6, 5, 4, 13, 1, 1.0),
        ] {
            if f32_all || sh.2 * sh.3 <= 1600 {
                check(dev, sh, dts, tols, &mut rng);
            }
        }
    }

    let (fc, (pxc, pyc), uc) = (
        rand_u([2, 8, 5, 6], -1.0, 1.0, &mut rng),
        make_coords(2, 36, 5, 6, 8.0, &mut rng),
        rand_u([2, 4, 72], -0.8, 0.8, &mut rng),
    );
    let [fr, pxr, pyr] = [&fc, &pxc, &pyc].map(cpu_leaf);
    let yr = unfused_bpts(&fr, &pxr, &pyr, 8.0, 9);
    let gr = yr.backward_with(&uc).unwrap();
    let fpad = Tensor::cat(&[&Tensor::zeros([1, 8, 5, 6]), &fc], 0).unwrap();
    let ((fs, fv), (pxs, pxv), (pys, pyv)) =
        (nc_leaf_t(&fpad, 2, 3, dev), nc_pad_leaf(&pxc, 1, 3, dev), nc_pad_leaf(&pyc, 1, 2, dev));
    let ync = bpts(&fv.narrow(0, 1, 2).unwrap(), &pxv, &pyv, 8.0, 9);
    let gnc = ync.backward_with(&nc_view_t(&uc, 1, 2, dev)).unwrap();
    assert_slice_close(&f32s(&ync), &f32s(&yr), 2e-5, 2e-5, "nc fwd");
    assert_slice_close(
        &f32s(&gnc.get(&fs).unwrap().transpose(2, 3).unwrap().narrow(0, 1, 2).unwrap()),
        &f32s(gr.get(&fr).unwrap()),
        5e-5,
        5e-5,
        "nc df",
    );
    assert_slice_close(
        &f32s(&gnc.get(&pxs).unwrap().narrow(1, 3, 36).unwrap()),
        &f32s(gr.get(&pxr).unwrap()),
        5e-5,
        5e-5,
        "nc dpx",
    );
    assert_slice_close(
        &f32s(&gnc.get(&pys).unwrap().narrow(1, 2, 36).unwrap()),
        &f32s(gr.get(&pyr).unwrap()),
        5e-5,
        5e-5,
        "nc dpy",
    );

    assert!(try_bilinear_pts_sample(&fc, &pxc, &pyc, 8.0, 9).unwrap().is_none());
    if let Some((nfd, nfc)) = private_no_f16_dev() {
        check(nfd, (2, 8, 4, 5, 3, 9, 8.0), (DType::F16, DType::F16), (2e-4, 3e-2, 5e-3), &mut rng);
        assert_registered(&nfc, "bpts !f16");
    }
    assert_registered(&ctx, "bpts parity");
}

#[test]
fn bilinear_pts_fd_edges_nan_poison_partial_grads_and_determinism() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let mut rng = Rng::seed(5620);

    // 1. GPU FD check (interior non-integer coords).
    let (mut pxv, mut pyv) = (Vec::with_capacity(54), Vec::with_capacity(54));
    for _ in 0..54 {
        pxv.push(((rng.next_u64() as usize % 5) as f32 + rng.uniform(0.2, 0.8) + 0.5) * 8.0);
        pyv.push(((rng.next_u64() as usize % 4) as f32 + rng.uniform(0.2, 0.8) + 0.5) * 8.0);
    }
    let ins = [
        dev_unif([2, 4, 6, 7], -0.8, 0.8, dev, DType::F32, &mut rng).requires_grad_(),
        leaf_vec(pxv, [2, 27], dev, DType::F32),
        leaf_vec(pyv, [2, 27], dev, DType::F32),
    ];
    let wt = dev_unif([2, 3, 36], -0.6, 0.6, dev, DType::F32, &mut rng);
    gpu_finite_diff_sampled(
        &ins,
        |x| bpts(&x[0], &x[1], &x[2], 8.0, 9).mul(&wt).unwrap(),
        Some(24),
        1e-2,
        "bpts fd",
    );

    // 2. Partial grads, validation, MIP, CDN frozen coords, NaN/Inf, AB-BA deadlock, zero-dim, preflight cap.
    let (fc, (pxc, pyc), uc) = (
        rand_u([2, 8, 5, 6], -1.0, 1.0, &mut rng),
        make_coords(2, 27, 5, 6, 8.0, &mut rng),
        rand_u([2, 3, 72], -0.8, 0.8, &mut rng),
    );
    let [fr, pxr, pyr] = [&fc, &pxc, &pyc].map(cpu_leaf);
    let (gr, ug) =
        (unfused_bpts(&fr, &pxr, &pyr, 8.0, 9).backward_with(&uc).unwrap(), to_dev(&uc, dev, DType::F32));
    for [rf, rx, ry] in
        [[true, false, false], [false, true, true], [true, true, false], [false, false, false]]
    {
        let [fg, pxg, pyg] =
            [(&fc, rf), (&pxc, rx), (&pyc, ry)].map(|(t, r)| maybe_leaf(t, dev, DType::F32, r));
        let y = bpts(&fg, &pxg, &pyg, 8.0, 9);
        if !(rf || rx || ry) {
            assert!(!y.requires_grad());
            continue;
        }
        let gs = y.backward_with(&ug).unwrap();
        assert_eq!([&fg, &pxg, &pyg].map(|t| gs.get(t).is_some()), [rf, rx, ry]);
        for (on, g, r) in [(rf, &fg, &fr), (rx, &pxg, &pxr), (ry, &pyg, &pyr)] {
            if on {
                check_grad(&gs, &gr, g, r, 5e-5, 5e-5, "part");
            }
        }
    }

    let [fg, pxg, pyg] = [&fc, &pxc, &pyc].map(|t| leaf(t, dev, DType::F32));
    assert!(matches!(
        try_bilinear_pts_sample(&fg, &pxc, &pyg, 8.0, 9),
        Err(CoreError::DeviceMismatch { .. })
    ));
    for (sv, pv) in [(8.0, 0), (0.0, 9), (f32::NAN, 9)] {
        assert!(matches!(
            try_bilinear_pts_sample(&fg, &pxg, &pyg, sv, pv),
            Err(CoreError::InvalidArgument { .. })
        ));
    }
    assert_modified_in_place(&fg, &bpts(&fg, &pxg, &pyg, 8.0, 9).sum_all().unwrap());
    let (pxb, pxn) = nc_pad_leaf(&pxc, 1, 2, dev);
    assert_modified_in_place(&pxb, &bpts(&fg, &pxn, &pyg, 8.0, 9).sum_all().unwrap());
    let fcdn = leaf(&fc, dev, DType::F32);
    let ycdn = bpts(&fcdn, &pxg.detach(), &pyg.detach(), 8.0, 9).sum_all().unwrap();
    with_no_grad(|| fcdn.copy_from(&fcdn.add_scalar(1.0).unwrap()).unwrap());
    assert!(ycdn.backward().is_ok());

    let (fn_c, mut pxn, mut pyn, un_c) = (
        rand_u([1, 3, 3, 4], -1.2, 1.2, &mut rng),
        vec![12.0f32; 9],
        vec![10.0f32; 9],
        rand_u([1, 1, 27], -0.8, 0.8, &mut rng),
    );
    (pxn[1], pyn[2], pxn[3], pyn[3]) = (f32::NAN, f32::NAN, f32::NAN, f32::NAN);
    let (pxnc, pync) = (Tensor::from_vec(pxn, [1, 9]).unwrap(), Tensor::from_vec(pyn, [1, 9]).unwrap());
    let ([fr2, pxr2, pyr2], [fgn, pxgn, pygn]) =
        ([&fn_c, &pxnc, &pync].map(cpu_leaf), [&fn_c, &pxnc, &pync].map(|t| leaf(t, dev, DType::F32)));
    let (yr2, yg2) = (unfused_bpts(&fr2, &pxr2, &pyr2, 8.0, 9), bpts(&fgn, &pxgn, &pygn, 8.0, 9));
    let (grn, ggn) =
        (yr2.backward_with(&un_c).unwrap(), yg2.backward_with(&to_dev(&un_c, dev, DType::F32)).unwrap());
    assert_slice_close(&f32s(&yg2), &f32s(&yr2), 2e-5, 2e-5, "nan coord");
    check_named_grads(
        &ggn,
        &grn,
        &[("df", &fgn, &fr2), ("dpx", &pxgn, &pxr2), ("dpy", &pygn, &pyr2)],
        5e-5,
        5e-5,
        "nan coord",
    );
    assert_eq!(
        (
            f32s(ggn.get(&pxgn).unwrap())[1],
            f32s(ggn.get(&pygn).unwrap())[2],
            f32s(ggn.get(&pxgn).unwrap())[3],
            f32s(ggn.get(&pygn).unwrap())[3]
        ),
        (0.0, 0.0, 0.0, 0.0)
    );

    for &(hn, wn, vals) in &[
        (3usize, 3usize, [10.0f32, -8.0, 14.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
        (1, 1, [4.0, -4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]),
    ] {
        let (fc2, pxc2, mut uv) = (
            rand_u([1, 2, hn, wn], -1.0, 1.0, &mut rng),
            Tensor::from_vec(vals.to_vec(), [1, 9]).unwrap(),
            vec![0.5f32; 18],
        );
        (uv[0], uv[1]) = (f32::NAN, f32::NAN);
        let uc2 = Tensor::from_vec(uv, [1, 1, 18]).unwrap();
        let ([fr3, pxr3, pyr3], [fgu, pxgu, pygu]) =
            ([&fc2, &pxc2, &pxc2].map(cpu_leaf), [&fc2, &pxc2, &pxc2].map(|t| leaf(t, dev, DType::F32)));
        let (yr3, yg3) = (unfused_bpts(&fr3, &pxr3, &pyr3, 8.0, 9), bpts(&fgu, &pxgu, &pygu, 8.0, 9));
        assert_nan_pattern_matches(&yg3, &yr3, 2e-5, 2e-5, "gnan");
        let (gru, ggu) =
            (yr3.backward_with(&uc2).unwrap(), yg3.backward_with(&to_dev(&uc2, dev, DType::F32)).unwrap());
        check_nan_grads(&ggu, &gru, &[(&fgu, &fr3), (&pxgu, &pxr3), (&pygu, &pyr3)], 5e-5, "gnan");
        assert!(f32s(ggu.get(&pxgu).unwrap())[0].is_nan() && f32s(ggu.get(&pxgu).unwrap())[1] == 0.0);
    }
    let (f1, px1, py1, mut ui) = (
        leaf_vec(vec![0.5, -0.25], [1, 2, 1, 1], dev, DType::F32),
        leaf_vec(vec![4.0; 9], [1, 9], dev, DType::F32),
        leaf_vec(vec![4.0; 9], [1, 9], dev, DType::F32),
        vec![0.0f32; 18],
    );
    ui[0] = f32::INFINITY;
    let df1 = f32s(
        bpts(&f1, &px1, &py1, 8.0, 9)
            .backward_with(&gpu_vec(ui, [1, 1, 18], dev, DType::F32))
            .unwrap()
            .get(&f1)
            .unwrap(),
    );
    assert_eq!((df1[0], df1[1]), (f32::INFINITY, 0.0));

    // AB-BA deadlock regression.
    {
        let [fab, pxab, pyab, upab] = [&fc, &pxc, &pyc, &uc].map(|t| to_dev(t, dev, DType::F32).detach());
        let (s1, s2, (tx, rx)) = (
            full_on([1], 1.0, DType::F32, dev).detach(),
            full_on([1], 1.0, DType::F32, dev).detach(),
            std::sync::mpsc::channel(),
        );
        std::thread::spawn(move || {
            let (fw, pxw, pyw, upw) = (fab.clone(), pxab.clone(), pyab.clone(), upab.clone());
            let wr = std::thread::spawn(move || {
                with_no_grad(|| {
                    for _ in 0..40 {
                        assert!(Tensor::scale_many_(&[&pyw, &pxw, &fw], &s1, &s2).unwrap());
                        assert!(Tensor::scale_many_(&[&fw, &pyw, &pxw, &upw], &s1, &s2).unwrap());
                    }
                })
            });
            let (fl, pxl, pyl) = (fab.requires_grad_(), pxab.requires_grad_(), pyab.requires_grad_());
            for _ in 0..25 {
                match bpts(&fl, &pxl, &pyl, 8.0, 9).backward_with(&upab) {
                    Ok(gs) => {
                        assert!(gs.get(&fl).is_some() && gs.get(&pxl).is_some() && gs.get(&pyl).is_some())
                    }
                    Err(CoreError::ModifiedInPlace { .. }) => {}
                    Err(e) => panic!("{e:?}"),
                }
            }
            wr.join().unwrap();
            let _ = tx.send(());
        });
        rx.recv_timeout(std::time::Duration::from_secs(5)).expect("AB-BA deadlock");
    }

    let (zfc, zpx, zpy) = (
        zeros_on([1, 0, 3, 3], DType::F32, dev).requires_grad_(),
        leaf_vec(vec![8.0; 9], [1, 9], dev, DType::F32),
        leaf_vec(vec![8.0; 9], [1, 9], dev, DType::F32),
    );
    let zyc = bpts(&zfc, &zpx, &zpy, 8.0, 9);
    let zgc = zyc.backward_with(&zeros_on([1, 1, 0], DType::F32, dev)).unwrap();
    assert_eq!(
        (zyc.dims(), f32s(zgc.get(&zpx).unwrap()), f32s(zgc.get(&zpy).unwrap())),
        (&[1, 1, 0][..], vec![0.0; 9], vec![0.0; 9])
    );
    let (zfk, zpxk, zpyk) = (
        dev_unif([1, 2, 3, 3], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_(),
        zeros_on([1, 0], DType::F32, dev).requires_grad_(),
        zeros_on([1, 0], DType::F32, dev).requires_grad_(),
    );
    let zyk = bpts(&zfk, &zpxk, &zpyk, 8.0, 9);
    assert_eq!(
        (
            zyk.dims(),
            f32s(zyk.backward_with(&zeros_on([1, 0, 18], DType::F32, dev)).unwrap().get(&zfk).unwrap())
        ),
        (&[1, 0, 18][..], vec![0.0; 18])
    );
    assert!(
        try_bilinear_pts_sample(
            &zeros_on([1, 2, 0, 3], DType::F32, dev),
            &zpx.detach(),
            &zpy.detach(),
            8.0,
            9
        )
        .unwrap()
        .is_none()
    );
    let (ovl, zc2) = (
        zeros_on([2, 1, 0, 1], DType::F32, dev).broadcast_to([2, usize::MAX, 0, 1]).unwrap(),
        zeros_on([2, 0], DType::F32, dev),
    );
    assert!(try_bilinear_pts_sample(&ovl, &zc2, &zc2, 8.0, 9).unwrap().is_none());
    {
        let _cap = PreflightCapGuard::set(512);
        let (fb, pxb, pyb) = (
            dev_unif([64, 1, 1, 1], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_(),
            dev_unif([64, 1], 0.0, 1.0, dev, DType::F32, &mut rng),
            dev_unif([64, 1], 0.0, 1.0, dev, DType::F32, &mut rng),
        );
        assert!(
            try_bilinear_pts_sample(&fb, &pxb, &pyb, 1.0, 1).unwrap().is_none()
                && with_no_grad(|| try_bilinear_pts_sample(&fb, &pxb, &pyb, 1.0, 1).unwrap()).is_some()
        );
    }

    // 3. 16-replay bitwise determinism (DIRECT 4x4 & BUCKETED 60x60) + dispatch collapse + replay + VRAM.
    for &(h, w) in &[(4usize, 4usize), (60, 60)] {
        let (fc, (pxc, pyc), ug) = (
            rand_u([2, 8, h, w], -1.0, 1.0, &mut rng),
            make_coords(2, 576, h, w, 8.0, &mut rng),
            dev_unif([2, 64, 72], -1.0, 1.0, dev, DType::F32, &mut rng),
        );
        assert_deterministic(16, "bpts det", || {
            let [fg, pxg, pyg] = [&fc, &pxc, &pyc].map(|t| leaf(t, dev, DType::F32));
            let gs = bpts(&fg, &pxg, &pyg, 8.0, 9).backward_with(&ug).unwrap();
            [&fg, &pxg, &pyg].map(|t| f32_bits(gs.get(t).unwrap()))
        });
    }

    drop(_poison);
    let _lk = TEST_LOCK.read().unwrap();
    let (fg, pxg, pyg, ug) = (
        dev_unif([2, 16, 20, 20], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([2, 288], 0.0, 160.0, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([2, 288], 0.0, 160.0, dev, DType::F32, &mut rng).requires_grad_(),
        full_on([2, 32, 144], 1.0, DType::F32, dev),
    );
    for ([f, px, py], wb) in [
        (
            [fg.clone(), pxg.clone(), pyg.clone()],
            &["bilinear_pts_bwd_coords", "clear", "bilinear_pts_bwd_mark", "bilinear_pts_bwd_accum"][..],
        ),
        (
            [fg.clone(), pxg.detach(), pyg.detach()],
            &["clear", "bilinear_pts_bwd_mark", "bilinear_pts_bwd_accum"][..],
        ),
        ([fg.detach(), pxg.clone(), pyg.clone()], &["bilinear_pts_bwd_coords"][..]),
    ] {
        let y = assert_ops(&ctx, &["bilinear_pts_fwd"], "bpts fwd", || bpts(&f, &px, &py, 8.0, 9));
        assert_ops(&ctx, wb, "bpts bwd", || y.backward_with(&ug).unwrap());
    }
    let [fd, pxd, pyd] = [&fg, &pxg, &pyg].map(Tensor::detach);
    let want = with_no_grad(|| bpts(&fd, &pxd, &pyd, 8.0, 9));
    check_replay(&ctx, 1, &[&want], |plans| {
        plans.run(&[56], &fd, &|f| [&pxd, &pyd].into_iter().for_each(f), |i| {
            Ok(vec![try_bilinear_pts_sample(i, &pxd, &pyd, 8.0, 9)?.unwrap()])
        })
    });
    let (fb, pxb, pyb) = (
        dev_unif([8, 48, 40, 40], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([8, 2700], 0.0, 640.0, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([8, 2700], 0.0, 640.0, dev, DType::F32, &mut rng).requires_grad_(),
    );
    assert_vram_less(
        &ctx,
        3,
        "bpts VRAM",
        || bpts(&fb, &pxb, &pyb, 16.0, 9),
        || unfused_bpts(&fb, &pxb, &pyb, 16.0, 9),
    );
    assert_registered(&ctx, "bpts edges");
}
