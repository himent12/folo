//! GPU integration tests for fused differentiable `SparseQueryRefiner` CDN loss kernels:
//! `folo_gpu::{try_sparse_cdn_decode, try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss}`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Tensor, no_grad, with_no_grad};
use folo_gpu::detect::ClsLossKind;
use folo_gpu::{
    CdnBoxLossConfig, CdnClsLossConfig, try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss,
    try_sparse_cdn_decode,
};

use super::{
    PoisonGuard, PreflightCapGuard, TEST_LOCK, assert_deterministic, assert_modified_in_place,
    assert_nan_pattern_matches, assert_ops, assert_registered, assert_slice_close, assert_vram_less,
    check_grad, check_nan_grads, check_replay, check_unscaled_grads, cpu_leaf, dev_unif, f32_bits, f32s,
    gpu_finite_diff_sampled, gpu_vec, leaf, maybe_leaf, nc_leaf_t, nc_view_t, op_names,
    private_dev_with_buffers, rand_u, to_dev, trace_ops, zeros_on,
};

const EPS: f32 = 1e-7;

fn box_cfg(rm: usize, dfl_margin: u32, img: f32, box_scale: f32, iou_scale: f32) -> CdnBoxLossConfig {
    CdnBoxLossConfig {
        reg_max: rm,
        dfl_margin,
        img_h: img,
        img_w: img,
        box_scale,
        iou_scale,
        need_boxes_grad: false,
    }
}

fn cls_cfg(cls_scale: f32) -> CdnClsLossConfig {
    CdnClsLossConfig {
        cls_loss: ClsLossKind::Bce,
        mal_gamma: 0.0,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        cls_scale,
    }
}

fn decode_ref(logits: &Tensor, ax: &Tensor, ay: &Tensor, st: &Tensor, rm: usize, margin: u32) -> [Tensor; 4] {
    let n = ax.numel();
    let bins = gpu_vec((0..rm).map(|r| r as f32).collect(), [1, 1, rm], logits.device(), DType::F32);
    let dist =
        logits.reshape([n, 4, rm]).unwrap().softmax(2).unwrap().mul(&bins).unwrap().sum(2, false).unwrap();
    let [dl, dt, dr, db] =
        [0, 1, 2, 3].map(|i| dist.narrow(1, i, 1).unwrap().squeeze(1).unwrap().mul(st).unwrap());
    let (mut x1, mut y1, mut x2, mut y2) =
        (ax.sub(&dl).unwrap(), ay.sub(&dt).unwrap(), ax.add(&dr).unwrap(), ay.add(&db).unwrap());
    if margin > 0 {
        let mf = margin as f32;
        let sh = |a: &Tensor, b: &Tensor| {
            let d = b.sub(a).unwrap().relu().unwrap();
            d.sub_scalar(0.5).unwrap().mul_scalar(0.5).unwrap().clamp(0.0, mf).unwrap()
        };
        let (dx, dy) = (sh(&x1, &x2), sh(&y1, &y2));
        (x1, y1, x2, y2) =
            (x1.add(&dx).unwrap(), y1.add(&dy).unwrap(), x2.sub(&dx).unwrap(), y2.sub(&dy).unwrap());
    }
    [x1, y1, x2, y2]
}

fn box_loss_ref(
    bb: &Tensor,
    db: &Tensor,
    di: Option<&Tensor>,
    anc: &Tensor,
    gt: &Tensor,
    cfg: CdnBoxLossConfig,
) -> (Tensor, Tensor, Tensor) {
    let n = gt.dims()[0];
    let [ax, ay, st, pw] = [0, 1, 2, 3].map(|i| anc.narrow(0, i, 1).unwrap().squeeze(0).unwrap());
    let logits = bb.add(db).unwrap().reshape([n, 4 * cfg.reg_max]).unwrap();
    let [px1, py1, px2, py2] = decode_ref(&logits, &ax, &ay, &st, cfg.reg_max, cfg.dfl_margin);
    let [gx1, gy1, gx2, gy2] = [0, 1, 2, 3].map(|i| gt.narrow(1, i, 1).unwrap().squeeze(1).unwrap());
    let pos = |a: &Tensor, b: &Tensor| b.sub(a).unwrap().relu().unwrap().add_scalar(EPS).unwrap();
    let (w1, h1, w2, h2) = (pos(&px1, &px2), pos(&py1, &py2), pos(&gx1, &gx2), pos(&gy1, &gy2));
    let iw = px2.minimum(&gx2).unwrap().sub(&px1.maximum(&gx1).unwrap()).unwrap().relu().unwrap();
    let ih = py2.minimum(&gy2).unwrap().sub(&py1.maximum(&gy1).unwrap()).unwrap().relu().unwrap();
    let inter = iw.mul(&ih).unwrap();
    let a12 = w1.mul(&h1).unwrap().add(&w2.mul(&h2).unwrap()).unwrap();
    let union = a12.sub(&inter).unwrap().relu().unwrap().add_scalar(EPS).unwrap();
    let iou = inter.div(&union).unwrap();
    let cw = px2.maximum(&gx2).unwrap().sub(&px1.minimum(&gx1).unwrap()).unwrap().relu().unwrap();
    let ch = py2.maximum(&gy2).unwrap().sub(&py1.minimum(&gy1).unwrap()).unwrap().relu().unwrap();
    let dx = gx1.add(&gx2).unwrap().sub(&px1).unwrap().sub(&px2).unwrap();
    let dy = gy1.add(&gy2).unwrap().sub(&py1).unwrap().sub(&py2).unwrap();
    let c2 = cw.square().unwrap().add(&ch.square().unwrap()).unwrap().add_scalar(EPS).unwrap();
    let rho2 =
        dx.square().unwrap().add(&dy.square().unwrap()).unwrap().mul_scalar(0.25).unwrap().div(&c2).unwrap();
    let asp = |w: &Tensor, h: &Tensor| {
        let u = w.sub(h).unwrap().div(&w.add(h).unwrap().add_scalar(EPS).unwrap()).unwrap();
        u.div(&u.square().unwrap().mul_scalar(0.28125).unwrap().add_scalar(1.0).unwrap()).unwrap()
    };
    let v = asp(&w2, &h2)
        .sub(&asp(&w1, &h1))
        .unwrap()
        .square()
        .unwrap()
        .mul_scalar(4.0 / (std::f32::consts::PI * std::f32::consts::PI))
        .unwrap();
    let alpha = with_no_grad(|| {
        v.div(&v.sub(&iou).unwrap().add_scalar(1.0 + EPS).unwrap().maximum_scalar(EPS).unwrap()).unwrap()
    });
    let ciou = iou.rsub_scalar(1.0).unwrap().add(&rho2).unwrap().add(&v.mul(&alpha).unwrap()).unwrap();
    let sabs = |a: &Tensor, b: &Tensor, d: f32| {
        let x = a.sub(b).unwrap().div_scalar(d).unwrap();
        x.square().unwrap().add_scalar(1e-6).unwrap().sqrt().unwrap().sub_scalar(1e-3).unwrap()
    };
    let l1 = sabs(&px1, &gx1, cfg.img_w)
        .add(&sabs(&py1, &gy1, cfg.img_h))
        .unwrap()
        .add(&sabs(&px2, &gx2, cfg.img_w))
        .unwrap()
        .add(&sabs(&py2, &gy2, cfg.img_h))
        .unwrap();
    let mut tot =
        ciou.add(&l1).unwrap().mul(&pw).unwrap().sum_all().unwrap().mul_scalar(cfg.box_scale).unwrap();
    let iou_det = with_no_grad(|| iou.clamp(0.0, 1.0).unwrap());
    if let Some(d_i) = di
        && cfg.iou_scale > 0.0
    {
        let z = d_i.reshape([n]).unwrap();
        let li = z
            .softplus()
            .unwrap()
            .sub(&z.mul(&iou_det).unwrap())
            .unwrap()
            .mul(&pw)
            .unwrap()
            .sum_all()
            .unwrap();
        tot = tot.add(&li.mul_scalar(cfg.iou_scale).unwrap()).unwrap();
    }
    (tot, iou_det, Tensor::stack(&[&px1, &py1, &px2, &py2], 1).unwrap())
}

fn cls_loss_ref(
    cb: &Tensor,
    dc: &Tensor,
    oh: &Tensor,
    pw: &Tensor,
    am: &Tensor,
    iou: &Tensor,
    cfg: CdnClsLossConfig,
) -> Tensor {
    let (n, nc) = (iou.dims()[0], *dc.dims().last().unwrap());
    let logits = cb.add(dc).unwrap().reshape([n, nc]).unwrap();
    let (am, pw) = (am.reshape([n, 1]).unwrap(), pw.reshape([n]).unwrap());
    let (ns, ng, uq) = match cfg.cls_loss {
        ClsLossKind::Bce => (1.0f32, cfg.mal_gamma, cfg.mal_gamma > 0.0),
        ClsLossKind::Vfl => (cfg.vfl_alpha, cfg.vfl_gamma, true),
        ClsLossKind::Qfl => (1.0f32, cfg.qfl_beta, true),
    };
    let (tm, bg) = with_no_grad(|| {
        let q = if uq { iou.clamp(0.05, 1.0).unwrap().mul(&pw).unwrap() } else { pw.clone() };
        (oh.mul(&q.unsqueeze(1).unwrap()).unwrap(), am.sub(oh).unwrap())
    });
    let sp = logits.softplus().unwrap();
    let neg_b = match ng {
        2.0 => logits.sigmoid().unwrap().square().unwrap().mul(&sp).unwrap(),
        1.0 => logits.sigmoid().unwrap().mul(&sp).unwrap(),
        g if g > 0.0 => {
            logits.neg().unwrap().softplus().unwrap().mul_scalar(-g).unwrap().exp().unwrap().mul(&sp).unwrap()
        }
        _ => sp.clone(),
    };
    let neg = if ns == 1.0 { neg_b } else { neg_b.mul_scalar(ns).unwrap() }.mul(&bg).unwrap();
    let bce = sp.sub(&logits.mul(&tm).unwrap()).unwrap();
    let pos = match cfg.cls_loss {
        ClsLossKind::Bce => bce.mul(oh).unwrap(),
        ClsLossKind::Vfl => bce.mul(&tm).unwrap(),
        ClsLossKind::Qfl if cfg.qfl_beta == 0.0 => bce.mul(oh).unwrap(),
        ClsLossKind::Qfl => {
            let d = logits.sigmoid().unwrap().sub(&tm).unwrap();
            let w = if cfg.qfl_beta == 2.0 {
                d.square().unwrap()
            } else {
                let s = d.square().unwrap().add_scalar(1e-12).unwrap().sqrt().unwrap();
                if cfg.qfl_beta == 1.0 { s } else { s.powf(cfg.qfl_beta).unwrap() }
            };
            w.mul(&bce).unwrap().mul(oh).unwrap()
        }
    };
    neg.add(&pos).unwrap().sum_all().unwrap().mul_scalar(cfg.cls_scale).unwrap()
}

struct SynthCdn {
    box_base: Tensor,
    d_box: Tensor,
    d_iou: Tensor,
    anc: Tensor,
    gt: Tensor,
    cls_base: Tensor,
    d_cls: Tensor,
    onehot: Tensor,
    pos_w: Tensor,
    active: Tensor,
    iou_det: Tensor,
}

fn make_synth(b: usize, n_dn: usize, rm: usize, nc: usize, rng: &mut Rng) -> SynthCdn {
    let (n, ch) = (b * n_dn, 4 * rm);
    let mut bb = Vec::with_capacity(n * ch);
    for q in 0..n {
        for _ in 0..4 {
            let pk = match q % 7 {
                0 => 0.0,
                1 => (rm - 1) as f32,
                _ => rng.uniform(0.5, (rm - 1) as f32 - 0.5),
            };
            bb.extend((0..rm).map(|r| (-0.5 * (r as f32 - pk).powi(2) / 0.5625).max(-12.0)));
        }
    }
    let (mut anc, mut gt, mut pw, mut act) =
        (vec![0.0f32; 4 * n], vec![0.0f32; 4 * n], vec![0.0f32; n], vec![0.0f32; n]);
    let (mut oh, mut cb, mut dc, mut di, mut iou) =
        (vec![0.0f32; n * nc], vec![0.0f32; n * nc], vec![0.0f32; n * nc], vec![0.0f32; n], vec![0.0f32; n]);
    for q in 0..n {
        let (st, ax, ay) = ([8.0f32, 16.0, 32.0][q % 3], rng.uniform(32.0, 288.0), rng.uniform(32.0, 288.0));
        let (is_a, is_p) = (q % 5 != 0, q % 5 >= 3);
        (act[q], pw[q]) = (f32::from(is_a), if is_p { rng.uniform(0.3, 1.0) } else { 0.0 });
        (anc[q], anc[n + q], anc[2 * n + q], anc[3 * n + q]) = (ax, ay, st, pw[q]);
        let g = match q % 9 {
            0 => [ax, ay, ax, ay],
            1 => [ax - 12.0, ay - 10.0, ax + 12.0, ay + 10.0],
            _ => {
                let (x1, y1) = (
                    (ax - rng.uniform(8.0, 64.0)).clamp(0.0, 310.0),
                    (ay - rng.uniform(8.0, 64.0)).clamp(0.0, 310.0),
                );
                [x1, y1, (x1 + rng.uniform(6.0, 96.0)).min(320.0), (y1 + rng.uniform(6.0, 96.0)).min(320.0)]
            }
        };
        gt[q * 4..q * 4 + 4].copy_from_slice(&g);
        (di[q], iou[q]) = (rng.uniform(-2.0, 2.0), if is_p { rng.uniform(0.0, 1.0) } else { 0.0 });
        if is_a {
            let lbl = q % nc;
            (0..nc).for_each(|c| cb[q * nc + c] = if c == lbl { 1.0 } else { -2.0 });
            if is_p {
                oh[q * nc + lbl] = 1.0;
            }
        }
        (0..nc).for_each(|c| dc[q * nc + c] = rng.uniform(-1.5, 1.5));
    }
    SynthCdn {
        box_base: Tensor::from_vec(bb, [b, n_dn, ch]).unwrap(),
        d_box: rand_u([b, n_dn, ch], -0.6, 0.6, rng),
        d_iou: Tensor::from_vec(di, [b, n_dn, 1]).unwrap(),
        anc: Tensor::from_vec(anc, [4, n]).unwrap(),
        gt: Tensor::from_vec(gt, [n, 4]).unwrap(),
        cls_base: Tensor::from_vec(cb, [b, n_dn, nc]).unwrap(),
        d_cls: Tensor::from_vec(dc, [b, n_dn, nc]).unwrap(),
        onehot: Tensor::from_vec(oh, [n, nc]).unwrap(),
        pos_w: Tensor::from_vec(pw, [n]).unwrap(),
        active: Tensor::from_vec(act, [n, 1]).unwrap(),
        iou_det: Tensor::from_vec(iou, [n]).unwrap(),
    }
}

fn pack_gpu(s: &SynthCdn, dev: Device) -> [Tensor; 8] {
    let _ng = no_grad();
    let src = [&s.box_base, &s.anc, &s.gt, &s.cls_base, &s.onehot, &s.pos_w, &s.active];
    let parts: [Vec<f32>; 7] = src.map(f32s);
    let (mut offs, mut cur) = ([0usize; 7], 0usize);
    for (i, p) in parts.iter().enumerate() {
        offs[i] = cur;
        cur = (cur + p.len() + 3) & !3;
    }
    let mut buf = vec![0.0f32; cur.max(4)];
    for (i, p) in parts.iter().enumerate() {
        buf[offs[i]..offs[i] + p.len()].copy_from_slice(p);
    }
    let pk = Tensor::from_vec(buf, [cur.max(4)]).unwrap().to_device(dev).unwrap();
    let sl = |i: usize| pk.narrow(0, offs[i], parts[i].len()).unwrap().reshape(src[i].dims()).unwrap();
    [pk.clone(), sl(0), sl(1), sl(2), sl(3), sl(4), sl(5), sl(6)]
}

#[test]
fn cdn_loss_box_cls_decode_parity_all_modes_packed_and_noncontig() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(8) else { return };
    let mut rng = Rng::seed(2110);

    for &(b, n_dn, rm, margin, has_iou, bsc, isc, need_bg) in &[
        (1usize, 1usize, 8usize, 0u32, false, 7.5f32, 0.0f32, false),
        (2, 19, 8, 1, true, 7.5, 1.0, true),
        (4, 32, 16, 0, true, 7.5, 1.0, false),
        (4, 33, 16, 1, true, 7.5, 0.5, true),
        (3, 64, 16, 2, false, 0.0, 0.0, true),
        (1, 7, 36, 1, true, 5.0, 0.5, false),
    ] {
        let s = make_synth(b, n_dn, rm, 5, &mut rng);
        let cfg = CdnBoxLossConfig { need_boxes_grad: need_bg, ..box_cfg(rm, margin, 320.0, bsc, isc) };
        let [_, bb_g, anc_g, gt_g, ..] = pack_gpu(&s, dev);

        let dec_g = try_sparse_cdn_decode(&bb_g, &anc_g, rm, margin).unwrap().unwrap();
        let [ax, ay, st] = [0, 1, 2].map(|i| s.anc.narrow(0, i, 1).unwrap().squeeze(0).unwrap());
        let dec_r = Tensor::stack(&decode_ref(&s.box_base, &ax, &ay, &st, rm, margin).each_ref(), 1).unwrap();
        assert_slice_close(&f32s(&dec_g), &f32s(&dec_r), 1e-4, 1e-4, "decode");

        let (db_r, di_r, bw) =
            (cpu_leaf(&s.d_box), cpu_leaf(&s.d_iou), rand_u([b * n_dn, 4], -0.2, 0.2, &mut rng));
        let (lr, ir, pr) = box_loss_ref(&s.box_base, &db_r, has_iou.then_some(&di_r), &s.anc, &s.gt, cfg);
        let obj_r =
            if need_bg { lr.add(&pr.mul(&bw).unwrap().sum_all().unwrap()).unwrap() } else { lr.clone() };
        let gr = obj_r.backward().unwrap();

        let (db_g, di_g) = (leaf(&s.d_box, dev, DType::F32), leaf(&s.d_iou, dev, DType::F32));
        let og = try_sparse_cdn_box_loss(&bb_g, &db_g, has_iou.then_some(&di_g), &anc_g, &gt_g, cfg)
            .unwrap()
            .unwrap();
        let bw_g = to_dev(&bw, dev, DType::F32);
        let obj_g = if need_bg {
            og.loss.add(&og.pd_boxes.mul(&bw_g).unwrap().sum_all().unwrap()).unwrap()
        } else {
            og.loss.clone()
        };
        let gg = obj_g.backward().unwrap();

        let tag = format!("b={b} n={n_dn} r={rm} m={margin}");
        assert_slice_close(&f32s(&og.loss), &f32s(&lr), 2e-3, 1e-4, &format!("{tag} loss"));
        assert_slice_close(&f32s(&og.iou_det), &f32s(&ir), 1e-5, 1e-5, &format!("{tag} iou"));
        assert_slice_close(&f32s(&og.pd_boxes), &f32s(&pr), 1e-4, 1e-4, &format!("{tag} pd"));
        check_grad(&gg, &gr, &db_g, &db_r, 5e-4, 5e-4, &format!("{tag} db"));
        assert_eq!(gg.get(&di_g).is_some(), has_iou && isc > 0.0);
        if has_iou && isc > 0.0 {
            check_grad(&gg, &gr, &di_g, &di_r, 2e-4, 2e-4, &format!("{tag} di"));
        }
    }

    let bc = cls_cfg(0.5);
    let modes = [
        ("bce", bc),
        ("mal1", CdnClsLossConfig { mal_gamma: 1.0, ..bc }),
        ("mal15", CdnClsLossConfig { mal_gamma: 1.5, ..bc }),
        ("mal2", CdnClsLossConfig { mal_gamma: 2.0, ..bc }),
        ("vfl15", CdnClsLossConfig { cls_loss: ClsLossKind::Vfl, vfl_gamma: 1.5, ..bc }),
        ("vfl2", CdnClsLossConfig { cls_loss: ClsLossKind::Vfl, ..bc }),
        ("qfl0", CdnClsLossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 0.0, ..bc }),
        ("qfl1", CdnClsLossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 1.0, ..bc }),
        ("qfl15", CdnClsLossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 1.5, ..bc }),
        ("qfl2", CdnClsLossConfig { cls_loss: ClsLossKind::Qfl, ..bc }),
    ];
    for &(b, n_dn, nc) in &[(1usize, 13usize, 1usize), (4, 32, 80)] {
        let s = make_synth(b, n_dn, 8, nc, &mut rng);
        let [_, _, _, _, cb_g, oh_g, pw_g, am_g] = pack_gpu(&s, dev);
        let iou_g = to_dev(&s.iou_det, dev, DType::F32).detach();
        for &(mt, cfg) in &modes {
            let (dc_r, dc_g) = (cpu_leaf(&s.d_cls), leaf(&s.d_cls, dev, DType::F32));
            let lr = cls_loss_ref(&s.cls_base, &dc_r, &s.onehot, &s.pos_w, &s.active, &s.iou_det, cfg);
            let lg =
                try_sparse_cdn_cls_loss(&cb_g, &dc_g, &oh_g, &pw_g, &am_g, &iou_g, cfg).unwrap().unwrap();
            let (gr, gg) = (lr.backward().unwrap(), lg.backward().unwrap());
            assert_slice_close(&f32s(&lg), &f32s(&lr), 2e-3, 1e-4, mt);
            check_grad(&gg, &gr, &dc_g, &dc_r, 2e-4, 2e-4, mt);
        }
    }

    // Non-contiguous / transposed inputs parity (nc=5) + CPU Ok(None).
    let s = make_synth(2, 11, 8, 5, &mut rng);
    let cb = CdnBoxLossConfig { need_boxes_grad: true, ..box_cfg(8, 1, 256.0, 1.0, 0.5) };
    let cc = CdnClsLossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 1.5, ..cls_cfg(0.5) };
    let (db_r, di_r, dc_r) = (cpu_leaf(&s.d_box), cpu_leaf(&s.d_iou), cpu_leaf(&s.d_cls));
    let (lb_r, iou_r, _) = box_loss_ref(&s.box_base, &db_r, Some(&di_r), &s.anc, &s.gt, cb);
    let lc_r = cls_loss_ref(&s.cls_base, &dc_r, &s.onehot, &s.pos_w, &s.active, &iou_r, cc);
    let gr = lb_r.add(&lc_r).unwrap().backward().unwrap();
    let ((dbs, dbv), (dis, div), (dcs, dcv)) =
        (nc_leaf_t(&s.d_box, 1, 2, dev), nc_leaf_t(&s.d_iou, 0, 1, dev), nc_leaf_t(&s.d_cls, 1, 2, dev));
    let ob = try_sparse_cdn_box_loss(
        &nc_view_t(&s.box_base, 1, 2, dev),
        &dbv,
        Some(&div),
        &nc_view_t(&s.anc, 0, 1, dev),
        &nc_view_t(&s.gt, 0, 1, dev),
        cb,
    )
    .unwrap()
    .unwrap();
    let lcg = try_sparse_cdn_cls_loss(
        &nc_view_t(&s.cls_base, 1, 2, dev),
        &dcv,
        &nc_view_t(&s.onehot, 0, 1, dev),
        &to_dev(&s.pos_w, dev, DType::F32),
        &to_dev(&s.active, dev, DType::F32),
        &ob.iou_det,
        cc,
    )
    .unwrap()
    .unwrap();
    let gg = ob.loss.add(&lcg).unwrap().backward().unwrap();
    let chk_nc = |g: &Tensor, r: &Tensor, a, b, tol, lbl| {
        assert_slice_close(
            &f32s(&gg.get(g).unwrap().transpose(a, b).unwrap()),
            &f32s(gr.get(r).unwrap()),
            tol,
            tol,
            lbl,
        );
    };
    chk_nc(&dbs, &db_r, 1, 2, 5e-4, "nc db");
    chk_nc(&dis, &di_r, 0, 1, 2e-4, "nc di");
    chk_nc(&dcs, &dc_r, 1, 2, 2e-4, "nc dc");

    assert!(try_sparse_cdn_decode(&s.box_base, &s.anc, 8, 0).unwrap().is_none());
    assert!(
        try_sparse_cdn_box_loss(&s.box_base, &s.d_box, Some(&s.d_iou), &s.anc, &s.gt, cb).unwrap().is_none()
    );
    assert!(
        try_sparse_cdn_cls_loss(&s.cls_base, &s.d_cls, &s.onehot, &s.pos_w, &s.active, &s.iou_det, cc)
            .unwrap()
            .is_none()
    );
    assert_registered(&ctx, "cdn_loss parity");
}

fn fd_box_loss_frozen(
    [bb_t, db_t, di_t, anc_t, gt_t]: [&Tensor; 5],
    cfg: CdnBoxLossConfig,
    pd_w: Option<&Tensor>,
    lbl: &str,
) {
    let (n, r) = (gt_t.dims()[0], cfg.reg_max);
    let (anc, gt_v, bb, di, db, w) =
        (f32s(anc_t), f32s(gt_t), f32s(bb_t), f32s(di_t), f32s(db_t), pd_w.map(f32s));
    let pw = &anc[3 * n..];
    let asp = |b: &[f32]| {
        let (bw, bh) = (f64::from(b[2]) - f64::from(b[0]), f64::from(b[3]) - f64::from(b[1]));
        let u = (bw - bh) / (bw + bh);
        u / (1.0 + 0.28125 * u * u)
    };
    let eval = |dbt: &Tensor, dit: &Tensor, fr: Option<&[(f64, f64)]>| -> (f64, Vec<(f64, f64)>) {
        let o = try_sparse_cdn_box_loss(bb_t, dbt, Some(dit), anc_t, gt_t, cfg).unwrap().unwrap();
        let (pd, iou, z) = (f32s(&o.pd_boxes), f32s(&o.iou_det), f32s(dit));
        let (mut loss, mut det) = (f64::from(f32s(&o.loss)[0]), Vec::with_capacity(n));
        for q in 0..n {
            let iq = f64::from(iou[q]);
            let v = 4.0 / std::f64::consts::PI.powi(2)
                * (asp(&gt_v[q * 4..q * 4 + 4]) - asp(&pd[q * 4..q * 4 + 4])).powi(2);
            let alpha = v / (v - iq + 1.0);
            if let Some(f) = fr {
                loss += f64::from(pw[q])
                    * (f64::from(cfg.box_scale) * v * (f[q].0 - alpha)
                        + f64::from(cfg.iou_scale) * f64::from(z[q]) * (iq - f[q].1));
            }
            det.push((alpha, iq));
        }
        if let Some(wv) = &w {
            loss += pd.iter().zip(wv).map(|(&b, &w)| f64::from(b) * f64::from(w)).sum::<f64>();
        }
        (loss, det)
    };
    let (dbl, dil) = (cpu_leaf(db_t), cpu_leaf(di_t));
    let o = try_sparse_cdn_box_loss(bb_t, &dbl, Some(&dil), anc_t, gt_t, cfg).unwrap().unwrap();
    let obj = pd_w
        .map_or(o.loss.clone(), |wv| o.loss.add(&o.pd_boxes.mul(wv).unwrap().sum_all().unwrap()).unwrap());
    let g = obj.backward().unwrap();
    let (gb, gi, (_, fr)) = (f32s(g.get(&dbl).unwrap()), f32s(g.get(&dil).unwrap()), eval(db_t, di_t, None));
    let diff = |base: &[f32], like: &Tensor, j: usize, run: &dyn Fn(&Tensor) -> f64| {
        let at = |x: f32| {
            let mut v = base.to_vec();
            v[j] = x;
            run(&gpu_vec(v, like.dims(), like.device(), DType::F32))
        };
        let (hi, lo) = (base[j] + 1e-2, base[j] - 1e-2);
        (at(hi) - at(lo)) / (f64::from(hi) - f64::from(lo))
    };
    let (mut chk, mut max_g) = (0usize, 0.0f64);
    for q in (0..n).filter(|&q| pw[q] > 0.0) {
        for side in 0..4 {
            let row = (q * 4 + side) * r;
            let e: Vec<f64> = (0..r).map(|k| f64::from(bb[row + k] + db[row + k]).exp()).collect();
            let z: f64 = e.iter().sum();
            let dist = e.iter().enumerate().map(|(k, e)| e * k as f64).sum::<f64>() / z;
            let mut bins: Vec<usize> = (0..r).collect();
            bins.sort_by(|&a, &b| {
                (e[b] / z * (b as f64 - dist)).abs().total_cmp(&(e[a] / z * (a as f64 - dist)).abs())
            });
            for &k in &bins[..2] {
                let (j, num) = (row + k, diff(&db, db_t, row + k, &|t| eval(t, di_t, Some(&fr)).0));
                assert!((f64::from(gb[j]) - num).abs() <= 1e-2 * num.abs() + 1e-4, "{lbl} db q={q}");
                chk += usize::from(num.abs() > 5e-3);
                max_g = max_g.max(num.abs());
            }
        }
        let num = diff(&di, di_t, q, &|t| eval(db_t, t, Some(&fr)).0);
        assert!((f64::from(gi[q]) - num).abs() <= 1e-2 * num.abs() + 1e-4, "{lbl} di q={q}");
    }
    let tot = 8 * pw.iter().filter(|&&w| w > 0.0).count();
    assert!(chk * 4 >= tot * 3 && max_g > 2e-2, "{lbl}: {chk}/{tot}");
}

#[test]
fn cdn_loss_fd_edges_gradscaler_poison_determinism_and_dispatch() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(8) else { return };
    let mut rng = Rng::seed(2120);

    // 1. GPU finite-difference checks (box + IoU + iterative decode; all 4 cls modes).
    let s_fd = make_synth(2, 8, 8, 4, &mut rng);
    let [bb_f, anc_f, db_f, di_f] =
        [&s_fd.box_base, &s_fd.anc, &s_fd.d_box, &s_fd.d_iou].map(|t| to_dev(t, dev, DType::F32).detach());
    let pd = f32s(&try_sparse_cdn_decode(&bb_f.add(&db_f).unwrap(), &anc_f, 8, 1).unwrap().unwrap());
    let offs = [
        [-0.3f32, -0.2, 0.25, 0.6],
        [0.2, 0.15, -0.25, -0.1],
        [0.25, -0.2, 0.3, -0.35],
        [-0.25, 0.3, -0.3, 0.3],
        [1.4, 0.2, 1.9, 0.4],
        [-1.0, 0.35, 1.0, -0.35],
    ];
    let (mut pos_n, mut gt_v) = (0usize, Vec::with_capacity(64));
    for (q, bx) in pd.chunks(4).enumerate() {
        let ((w, h), f) = ((bx[2] - bx[0], bx[3] - bx[1]), offs[pos_n % offs.len()]);
        pos_n += usize::from(f32s(&s_fd.pos_w)[q] > 0.0);
        gt_v.extend([bx[0] + f[0] * w, bx[1] + f[1] * h, bx[2] + f[2] * w, bx[3] + f[3] * h]);
    }
    assert!(pos_n >= offs.len());
    let (gt_f, pd_w, cfg_f) = (
        gpu_vec(gt_v, [16, 4], dev, DType::F32),
        dev_unif([16, 4], -0.2, 0.2, dev, DType::F32, &mut rng),
        box_cfg(8, 1, 320.0, 1.0, 1.0),
    );
    fd_box_loss_frozen([&bb_f, &db_f, &di_f, &anc_f, &gt_f], cfg_f, None, "cdn box fd");
    let cfg_it = CdnBoxLossConfig { box_scale: 0.0, need_boxes_grad: true, ..cfg_f };
    fd_box_loss_frozen([&bb_f, &db_f, &di_f, &anc_f, &gt_f], cfg_it, Some(&pd_w), "cdn iter fd");

    let [cb_f, oh_f, pw_f, am_f, iou_f] =
        [&s_fd.cls_base, &s_fd.onehot, &s_fd.pos_w, &s_fd.active, &s_fd.iou_det]
            .map(|t| to_dev(t, dev, DType::F32).detach());
    let bc = cls_cfg(1.0);
    for (tag, cc) in [
        ("bce fd", bc),
        ("mal fd", CdnClsLossConfig { mal_gamma: 1.5, ..bc }),
        ("vfl fd", CdnClsLossConfig { cls_loss: ClsLossKind::Vfl, ..bc }),
        ("qfl fd", CdnClsLossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 1.5, ..bc }),
    ] {
        gpu_finite_diff_sampled(
            &[leaf(&s_fd.d_cls, dev, DType::F32)],
            |x| try_sparse_cdn_cls_loss(&cb_f, &x[0], &oh_f, &pw_f, &am_f, &iou_f, cc).unwrap().unwrap(),
            Some(24),
            1e-2,
            tag,
        );
    }

    // 2. Partial grads, iou_scale==0, GradScaler, validation, MIP, NaN/Inf, zero-dim, preflight cap.
    let s = make_synth(2, 13, 8, 5, &mut rng);
    let [packed, bb_g, anc_g, gt_g, cb_g, oh_g, pw_g, am_g] = pack_gpu(&s, dev);
    let iou_g = to_dev(&s.iou_det, dev, DType::F32).detach();
    let cfg_b = box_cfg(8, 1, 320.0, 0.8, 0.4);
    let cfg_c = CdnClsLossConfig { cls_loss: ClsLossKind::Vfl, ..cls_cfg(0.5) };
    let (db_r, di_r, dc_r) = (cpu_leaf(&s.d_box), cpu_leaf(&s.d_iou), cpu_leaf(&s.d_cls));
    let (lb_r, _, _) = box_loss_ref(&s.box_base, &db_r, Some(&di_r), &s.anc, &s.gt, cfg_b);
    let lc_r = cls_loss_ref(&s.cls_base, &dc_r, &s.onehot, &s.pos_w, &s.active, &s.iou_det, cfg_c);
    let (gr_b, gr_c) = (lb_r.backward().unwrap(), lc_r.backward().unwrap());

    for &(rb, ri) in &[(true, false), (false, true), (true, true), (false, false)] {
        let (db, di) = (maybe_leaf(&s.d_box, dev, DType::F32, rb), maybe_leaf(&s.d_iou, dev, DType::F32, ri));
        let o = try_sparse_cdn_box_loss(&bb_g, &db, Some(&di), &anc_g, &gt_g, cfg_b).unwrap().unwrap();
        if !(rb || ri) {
            assert!(!o.loss.requires_grad());
            continue;
        }
        let g = o.loss.backward().unwrap();
        assert_eq!((g.get(&db).is_some(), g.get(&di).is_some()), (rb, ri));
        if rb {
            check_grad(&g, &gr_b, &db, &db_r, 5e-4, 5e-4, "part db");
        }
        if ri {
            check_grad(&g, &gr_b, &di, &di_r, 2e-4, 2e-4, "part di");
        }
    }
    let [db_g, di_g, dc_g] = [&s.d_box, &s.d_iou, &s.d_cls].map(|t| leaf(t, dev, DType::F32));
    let c_no_iou = CdnBoxLossConfig { iou_scale: 0.0, ..cfg_b };
    let g0 = try_sparse_cdn_box_loss(&bb_g, &db_g, Some(&di_g), &anc_g, &gt_g, c_no_iou)
        .unwrap()
        .unwrap()
        .loss
        .backward()
        .unwrap();
    assert!(g0.get(&db_g).is_some() && g0.get(&di_g).is_none());

    let ob = try_sparse_cdn_box_loss(&bb_g, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().unwrap();
    let lc = try_sparse_cdn_cls_loss(&cb_g, &dc_g, &oh_g, &pw_g, &am_g, &iou_g, cfg_c).unwrap().unwrap();
    let up = gpu_vec(vec![65536.0], &[] as &[usize], dev, DType::F32);
    let (gb_s, gc_s) = (ob.loss.backward_with(&up).unwrap(), lc.backward_with(&up).unwrap());
    check_unscaled_grads(&gb_s, &gr_b, 65536.0, &[("db", &db_g, &db_r)], 5e-4, "gs");
    check_unscaled_grads(&gb_s, &gr_b, 65536.0, &[("di", &di_g, &di_r)], 2e-4, "gs");
    check_unscaled_grads(&gc_s, &gr_c, 65536.0, &[("dc", &dc_g, &dc_r)], 2e-4, "gs");
    if ctx.caps().shader_f16 {
        let up16 = gpu_vec(vec![2.5], &[] as &[usize], dev, DType::F16);
        check_unscaled_grads(
            &ob.loss.backward_with(&up16).unwrap(),
            &gr_b,
            2.5,
            &[("db", &db_g, &db_r)],
            5e-4,
            "f16",
        );
        check_unscaled_grads(
            &lc.backward_with(&up16).unwrap(),
            &gr_c,
            2.5,
            &[("dc", &dc_g, &dc_r)],
            2e-4,
            "f16",
        );
    }

    assert!(matches!(
        try_sparse_cdn_box_loss(&s.box_base, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b),
        Err(CoreError::DeviceMismatch { .. })
    ));
    assert!(matches!(
        try_sparse_cdn_box_loss(&bb_g, &db_g, None, &anc_g, &gt_g, CdnBoxLossConfig { img_w: 0.0, ..cfg_b }),
        Err(CoreError::InvalidArgument { .. })
    ));
    assert!(matches!(
        try_sparse_cdn_cls_loss(&s.cls_base, &dc_g, &oh_g, &pw_g, &am_g, &iou_g, cfg_c),
        Err(CoreError::DeviceMismatch { .. })
    ));
    assert!(matches!(
        try_sparse_cdn_cls_loss(
            &cb_g,
            &dc_g,
            &oh_g,
            &pw_g,
            &am_g,
            &iou_g,
            CdnClsLossConfig { cls_scale: -1.0, ..cfg_c }
        ),
        Err(CoreError::InvalidArgument { .. })
    ));

    let (db_m, dc_m, pk_m) = (
        leaf(&s.d_box, dev, DType::F32),
        leaf(&s.d_cls, dev, DType::F32),
        packed.add_scalar(0.0).unwrap().detach(),
    );
    assert_modified_in_place(
        &db_m,
        &try_sparse_cdn_box_loss(&bb_g, &db_m, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().unwrap().loss,
    );
    assert_modified_in_place(
        &dc_m,
        &try_sparse_cdn_cls_loss(&cb_g, &dc_m, &oh_g, &pw_g, &am_g, &iou_g, cfg_c).unwrap().unwrap(),
    );
    let bb_m = pk_m.narrow(0, 0, s.box_base.numel()).unwrap().reshape(s.box_base.dims()).unwrap();
    assert_modified_in_place(
        &pk_m,
        &try_sparse_cdn_box_loss(&bb_m, &db_g, None, &anc_g, &gt_g, cfg_b).unwrap().unwrap().loss,
    );

    let (nan_g, nan_c) = (
        gpu_vec(vec![f32::NAN], &[] as &[usize], dev, DType::F32),
        Tensor::from_slice(&[f32::NAN], &[] as &[usize]).unwrap(),
    );
    let ob_n = try_sparse_cdn_box_loss(&bb_g, &db_g, None, &anc_g, &gt_g, cfg_b).unwrap().unwrap();
    let (lb_nr, _, _) = box_loss_ref(&s.box_base, &db_r, None, &s.anc, &s.gt, cfg_b);
    check_nan_grads(
        &ob_n.loss.backward_with(&nan_g).unwrap(),
        &lb_nr.backward_with(&nan_c).unwrap(),
        &[(&db_g, &db_r)],
        5e-4,
        "nan box",
    );
    check_nan_grads(
        &lc.backward_with(&nan_g).unwrap(),
        &lc_r.backward_with(&nan_c).unwrap(),
        &[(&dc_g, &dc_r)],
        5e-4,
        "nan cls",
    );
    for (tag, bins, val) in
        [("nan", 2..3, f32::NAN), ("+inf", 0..1, f32::INFINITY), ("-inf", 0..8, f32::NEG_INFINITY)]
    {
        let mut v = f32s(&s.d_box);
        v[104 + bins.start..104 + bins.end].fill(val);
        let db_c = Tensor::from_vec(v, s.d_box.dims()).unwrap().requires_grad_();
        let db_x = leaf(&db_c.detach(), dev, DType::F32);
        let (lr, ir, pr) = box_loss_ref(&s.box_base, &db_c, None, &s.anc, &s.gt, cfg_b);
        let o = try_sparse_cdn_box_loss(&bb_g, &db_x, None, &anc_g, &gt_g, cfg_b).unwrap().unwrap();
        assert!(f32s(&lr)[0].is_nan());
        assert_nan_pattern_matches(&o.loss, &lr, 2e-3, 1e-4, tag);
        assert_nan_pattern_matches(&o.pd_boxes, &pr, 2e-3, 1e-4, tag);
        assert_nan_pattern_matches(&o.iou_det, &ir, 1e-4, 1e-4, tag);
        check_nan_grads(&o.loss.backward().unwrap(), &lr.backward().unwrap(), &[(&db_x, &db_c)], 5e-4, tag);
    }

    let (z_db, z_di) = (
        zeros_on([0, 32], DType::F32, dev).requires_grad_(),
        zeros_on([0], DType::F32, dev).requires_grad_(),
    );
    let zc = CdnBoxLossConfig { need_boxes_grad: true, ..cfg_b };
    let zbo = try_sparse_cdn_box_loss(
        &zeros_on([0, 32], DType::F32, dev),
        &z_db,
        Some(&z_di),
        &zeros_on([4, 0], DType::F32, dev),
        &zeros_on([0, 4], DType::F32, dev),
        zc,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        (f32s(&zbo.loss), zbo.iou_det.dims(), zbo.pd_boxes.dims()),
        (vec![0.0], &[0][..], &[0, 4][..])
    );
    let zgb = zbo.loss.backward().unwrap();
    assert_eq!((zgb.get(&z_db).unwrap().dims(), zgb.get(&z_di).unwrap().dims()), (&[0, 32][..], &[0][..]));
    assert_eq!(
        zbo.pd_boxes.backward_with(&zeros_on([0, 4], DType::F32, dev)).unwrap().get(&z_db).unwrap().dims(),
        &[0, 32]
    );
    let z_dc = zeros_on([4, 0], DType::F32, dev).requires_grad_();
    let zcl = try_sparse_cdn_cls_loss(
        &zeros_on([4, 0], DType::F32, dev),
        &z_dc,
        &zeros_on([4, 0], DType::F32, dev),
        &zeros_on([4], DType::F32, dev),
        &zeros_on([4, 1], DType::F32, dev),
        &zeros_on([4], DType::F32, dev),
        cfg_c,
    )
    .unwrap()
    .unwrap();
    assert_eq!((f32s(&zcl), zcl.backward().unwrap().get(&z_dc).unwrap().dims()), (vec![0.0], &[4, 0][..]));

    {
        let _cap = PreflightCapGuard::set(256);
        assert!(try_sparse_cdn_box_loss(&bb_g, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().is_none());
        assert!(try_sparse_cdn_cls_loss(&cb_g, &dc_g, &oh_g, &pw_g, &am_g, &iou_g, cfg_c).unwrap().is_none());
    }

    // 3. 16-replay bitwise determinism on multi-WG workload.
    let s_det = make_synth(4, 50, 16, 80, &mut rng);
    let [_, bbd, ancd, gtd, cbd, ohd, pwd, amd] = pack_gpu(&s_det, dev);
    let cbd_cfg = CdnBoxLossConfig { need_boxes_grad: true, ..box_cfg(16, 1, 640.0, 0.25, 0.1) };
    let ccd_cfg = CdnClsLossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 1.5, ..cls_cfg(0.1) };
    let pdw_d = dev_unif([200, 4], -0.1, 0.1, dev, DType::F32, &mut rng);
    assert_deterministic(16, "cdn det", || {
        let [db, di, dc] = [&s_det.d_box, &s_det.d_iou, &s_det.d_cls].map(|t| leaf(t, dev, DType::F32));
        let ob = try_sparse_cdn_box_loss(&bbd, &db, Some(&di), &ancd, &gtd, cbd_cfg).unwrap().unwrap();
        let lc = try_sparse_cdn_cls_loss(&cbd, &dc, &ohd, &pwd, &amd, &ob.iou_det, ccd_cfg).unwrap().unwrap();
        let tot =
            ob.loss.add(&lc).unwrap().add(&ob.pd_boxes.mul(&pdw_d).unwrap().sum_all().unwrap()).unwrap();
        let gs = tot.backward().unwrap();
        (f32_bits(&tot), [&db, &di, &dc].map(|t| f32_bits(gs.get(t).unwrap())))
    });

    // 4. Dispatch collapse, ForwardPlans replay, and tape VRAM savings.
    drop(_poison);
    let _lk = TEST_LOCK.read().unwrap();
    let s_sm = make_synth(1, 32, 16, 4, &mut rng);
    let [_, bbs, ancs, gts, cbs, ohs, pws, ams] = pack_gpu(&s_sm, dev);
    let [dbs, dis, dcs] = [&s_sm.d_box, &s_sm.d_iou, &s_sm.d_cls].map(|t| leaf(t, dev, DType::F32));
    let (cb_s, cc_s) =
        (box_cfg(16, 1, 640.0, 0.5, 0.25), CdnClsLossConfig { mal_gamma: 1.5, ..cls_cfg(0.25) });
    let one = gpu_vec(vec![1.0], &[] as &[usize], dev, DType::F32);
    let obs = assert_ops(&ctx, &["sparse_cdn_box_fwd"], "box fwd", || {
        try_sparse_cdn_box_loss(&bbs, &dbs, Some(&dis), &ancs, &gts, cb_s).unwrap().unwrap()
    });
    assert_ops(&ctx, &["sparse_cdn_box_bwd"], "box bwd", || obs.loss.backward_with(&one).unwrap());
    let lcs = assert_ops(&ctx, &["sparse_cdn_cls_fwd"], "cls fwd", || {
        try_sparse_cdn_cls_loss(&cbs, &dcs, &ohs, &pws, &ams, &obs.iou_det, cc_s).unwrap().unwrap()
    });
    assert_ops(&ctx, &["sparse_cdn_cls_bwd"], "cls bwd", || lcs.backward_with(&one).unwrap());

    let (bbi, dbd, did, dcd) =
        (to_dev(&s_sm.box_base, dev, DType::F32).detach(), dbs.detach(), dis.detach(), dcs.detach());
    let run_all = |ins: &[&Tensor]| -> Result<Vec<Tensor>, CoreError> {
        let dec = try_sparse_cdn_decode(ins[0], &ancs, 16, 1)?.unwrap();
        let ob = try_sparse_cdn_box_loss(&bbs, ins[1], Some(&did), &ancs, &gts, cb_s)?.unwrap();
        let lc = try_sparse_cdn_cls_loss(&cbs, ins[2], &ohs, &pws, &ams, &ob.iou_det, cc_s)?.unwrap();
        Ok(vec![dec, ob.loss, ob.iou_det, ob.pd_boxes, lc])
    };
    let eager = with_no_grad(|| run_all(&[&bbi, &dbd, &dcd]).unwrap());
    let erefs: Vec<_> = eager.iter().collect();
    check_replay(&ctx, 3, &erefs, |plans| {
        plans.run_many(
            &[211],
            &[&bbi, &dbd, &dcd],
            &|f| [&bbs, &did, &ancs, &gts, &cbs, &ohs, &pws, &ams].into_iter().for_each(f),
            run_all,
        )
    });

    let s_lg = make_synth(24, 100, 16, 80, &mut rng);
    let [_, bbl, ancl, gtl, cbl, ohl, pwl, aml] = pack_gpu(&s_lg, dev);
    let [dbl, dil, dcl] = [&s_lg.d_box, &s_lg.d_iou, &s_lg.d_cls].map(|t| leaf(t, dev, DType::F32));
    let run_unf = || {
        let (lb, iou, _) = box_loss_ref(&bbl, &dbl, Some(&dil), &ancl, &gtl, cb_s);
        lb.add(&cls_loss_ref(&cbl, &dcl, &ohl, &pwl, &aml, &iou, cc_s)).unwrap()
    };
    let run_fus = || {
        let ob = try_sparse_cdn_box_loss(&bbl, &dbl, Some(&dil), &ancl, &gtl, cb_s).unwrap().unwrap();
        let lc = try_sparse_cdn_cls_loss(&cbl, &dcl, &ohl, &pwl, &aml, &ob.iou_det, cc_s).unwrap().unwrap();
        ob.loss.add(&lc).unwrap()
    };
    assert!(trace_ops(&ctx, run_unf).1.len() >= 100);
    let (_, fops) = trace_ops(&ctx, run_fus);
    assert_eq!(fops.len(), 5, "got {:?}", op_names(&fops));
    assert_vram_less(&ctx, 4, "cdn_loss VRAM", run_fus, run_unf);
    assert_registered(&ctx, "cdn_loss edges");
}
