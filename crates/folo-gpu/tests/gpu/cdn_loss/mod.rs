//! GPU integration tests for fused differentiable `SparseQueryRefiner` CDN loss kernels:
//! `folo_gpu::{try_sparse_cdn_decode, try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss}`.

mod edges;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_no_grad};
use folo_gpu::detect::ClsLossKind;
use folo_gpu::{
    CdnBoxLossConfig, CdnClsLossConfig, try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss,
    try_sparse_cdn_decode,
};

use super::{TEST_LOCK, assert_registered, assert_slice_close, f32s, leaf, private_dev_with_buffers, to_dev};

const EPS: f32 = 1e-7;

/// Exact unfused reference matching `cdn::decode_dn_boxes_raw`.
fn decode_ref(
    box_logits: &Tensor,
    ax: &Tensor,
    ay: &Tensor,
    st: &Tensor,
    reg_max: usize,
    dfl_margin: u32,
) -> (Tensor, Tensor, Tensor, Tensor) {
    let n = ax.numel();
    let bins = Tensor::from_vec((0..reg_max).map(|r| r as f32).collect(), [1, 1, reg_max])
        .unwrap()
        .to_device(box_logits.device())
        .unwrap();
    let dist = box_logits
        .reshape([n, 4, reg_max])
        .unwrap()
        .softmax(2)
        .unwrap()
        .mul(&bins)
        .unwrap()
        .sum(2, false)
        .unwrap();
    let dl = dist.narrow(1, 0, 1).unwrap().squeeze(1).unwrap().mul(st).unwrap();
    let dt = dist.narrow(1, 1, 1).unwrap().squeeze(1).unwrap().mul(st).unwrap();
    let dr = dist.narrow(1, 2, 1).unwrap().squeeze(1).unwrap().mul(st).unwrap();
    let db = dist.narrow(1, 3, 1).unwrap().squeeze(1).unwrap().mul(st).unwrap();
    let mut x1 = ax.sub(&dl).unwrap();
    let mut y1 = ay.sub(&dt).unwrap();
    let mut x2 = ax.add(&dr).unwrap();
    let mut y2 = ay.add(&db).unwrap();
    if dfl_margin > 0 {
        let mf = dfl_margin as f32;
        let dx = x2
            .sub(&x1)
            .unwrap()
            .relu()
            .unwrap()
            .sub_scalar(0.5)
            .unwrap()
            .mul_scalar(0.5)
            .unwrap()
            .clamp(0.0, mf)
            .unwrap();
        let dy = y2
            .sub(&y1)
            .unwrap()
            .relu()
            .unwrap()
            .sub_scalar(0.5)
            .unwrap()
            .mul_scalar(0.5)
            .unwrap()
            .clamp(0.0, mf)
            .unwrap();
        x1 = x1.add(&dx).unwrap();
        y1 = y1.add(&dy).unwrap();
        x2 = x2.sub(&dx).unwrap();
        y2 = y2.sub(&dy).unwrap();
    }
    (x1, y1, x2, y2)
}

/// Exact unfused reference matching `cdn::dn_box_ciou_l1` + optional `d_iou` BCE.
#[allow(clippy::too_many_arguments)]
pub(super) fn box_loss_ref(
    dn_box_base: &Tensor,
    d_box: &Tensor,
    d_iou: Option<&Tensor>,
    anchors_and_weight: &Tensor,
    gt_boxes: &Tensor,
    cfg: CdnBoxLossConfig,
) -> (Tensor, Tensor, Tensor) {
    let n = gt_boxes.dims()[0];
    let ax = anchors_and_weight.narrow(0, 0, 1).unwrap().squeeze(0).unwrap();
    let ay = anchors_and_weight.narrow(0, 1, 1).unwrap().squeeze(0).unwrap();
    let st = anchors_and_weight.narrow(0, 2, 1).unwrap().squeeze(0).unwrap();
    let pos_w = anchors_and_weight.narrow(0, 3, 1).unwrap().squeeze(0).unwrap();

    let box_logits = dn_box_base.add(d_box).unwrap().reshape([n, 4 * cfg.reg_max]).unwrap();
    let (pd_x1, pd_y1, pd_x2, pd_y2) = decode_ref(&box_logits, &ax, &ay, &st, cfg.reg_max, cfg.dfl_margin);

    let gt_x1 = gt_boxes.narrow(1, 0, 1).unwrap().squeeze(1).unwrap();
    let gt_y1 = gt_boxes.narrow(1, 1, 1).unwrap().squeeze(1).unwrap();
    let gt_x2 = gt_boxes.narrow(1, 2, 1).unwrap().squeeze(1).unwrap();
    let gt_y2 = gt_boxes.narrow(1, 3, 1).unwrap().squeeze(1).unwrap();

    let w1 = pd_x2.sub(&pd_x1).unwrap().relu().unwrap().add_scalar(EPS).unwrap();
    let h1 = pd_y2.sub(&pd_y1).unwrap().relu().unwrap().add_scalar(EPS).unwrap();
    let w2 = gt_x2.sub(&gt_x1).unwrap().relu().unwrap().add_scalar(EPS).unwrap();
    let h2 = gt_y2.sub(&gt_y1).unwrap().relu().unwrap().add_scalar(EPS).unwrap();

    let iw = pd_x2.minimum(&gt_x2).unwrap().sub(&pd_x1.maximum(&gt_x1).unwrap()).unwrap().relu().unwrap();
    let ih = pd_y2.minimum(&gt_y2).unwrap().sub(&pd_y1.maximum(&gt_y1).unwrap()).unwrap().relu().unwrap();
    let inter = iw.mul(&ih).unwrap();
    let union = w1
        .mul(&h1)
        .unwrap()
        .add(&w2.mul(&h2).unwrap())
        .unwrap()
        .sub(&inter)
        .unwrap()
        .relu()
        .unwrap()
        .add_scalar(EPS)
        .unwrap();
    let iou = inter.div(&union).unwrap();

    let cw = pd_x2.maximum(&gt_x2).unwrap().sub(&pd_x1.minimum(&gt_x1).unwrap()).unwrap().relu().unwrap();
    let ch = pd_y2.maximum(&gt_y2).unwrap().sub(&pd_y1.minimum(&gt_y1).unwrap()).unwrap().relu().unwrap();
    let dx = gt_x1.add(&gt_x2).unwrap().sub(&pd_x1).unwrap().sub(&pd_x2).unwrap();
    let dy = gt_y1.add(&gt_y2).unwrap().sub(&pd_y1).unwrap().sub(&pd_y2).unwrap();
    let rho2 = dx.square().unwrap().add(&dy.square().unwrap()).unwrap().mul_scalar(0.25).unwrap();
    let c2 = cw.square().unwrap().add(&ch.square().unwrap()).unwrap().add_scalar(EPS).unwrap();
    let rho2_over_c2 = rho2.div(&c2).unwrap();

    let aspect = |w: &Tensor, h: &Tensor| {
        let u = w.sub(h).unwrap().div(&w.add(h).unwrap().add_scalar(EPS).unwrap()).unwrap();
        u.div(&u.square().unwrap().mul_scalar(0.28125).unwrap().add_scalar(1.0).unwrap()).unwrap()
    };
    let v = aspect(&w2, &h2)
        .sub(&aspect(&w1, &h1))
        .unwrap()
        .square()
        .unwrap()
        .mul_scalar(4.0 / (std::f32::consts::PI * std::f32::consts::PI))
        .unwrap();
    let alpha = with_no_grad(|| {
        let raw = v.sub(&iou).unwrap().add_scalar(1.0 + EPS).unwrap();
        v.div(&raw.maximum_scalar(EPS).unwrap()).unwrap()
    });
    let ciou =
        iou.rsub_scalar(1.0).unwrap().add(&rho2_over_c2).unwrap().add(&v.mul(&alpha).unwrap()).unwrap();
    let smooth_abs =
        |d: Tensor| d.square().unwrap().add_scalar(1e-6).unwrap().sqrt().unwrap().sub_scalar(1e-3).unwrap();
    let l1 = smooth_abs(pd_x1.sub(&gt_x1).unwrap().div_scalar(cfg.img_w).unwrap())
        .add(&smooth_abs(pd_y1.sub(&gt_y1).unwrap().div_scalar(cfg.img_h).unwrap()))
        .unwrap()
        .add(&smooth_abs(pd_x2.sub(&gt_x2).unwrap().div_scalar(cfg.img_w).unwrap()))
        .unwrap()
        .add(&smooth_abs(pd_y2.sub(&gt_y2).unwrap().div_scalar(cfg.img_h).unwrap()))
        .unwrap();
    let box_per_q = ciou.add(&l1).unwrap();
    let mut total = box_per_q.mul(&pos_w).unwrap().sum_all().unwrap().mul_scalar(cfg.box_scale).unwrap();
    let iou_det = with_no_grad(|| iou.clamp(0.0, 1.0).unwrap());
    if let Some(di) = d_iou
        && cfg.iou_scale > 0.0
    {
        let iou_logits = di.reshape([n]).unwrap();
        let bce = iou_logits.softplus().unwrap().sub(&iou_logits.mul(&iou_det).unwrap()).unwrap();
        let l_iou = bce.mul(&pos_w).unwrap().sum_all().unwrap().mul_scalar(cfg.iou_scale).unwrap();
        total = total.add(&l_iou).unwrap();
    }
    let pd_boxes = Tensor::stack(&[&pd_x1, &pd_y1, &pd_x2, &pd_y2], 1).unwrap();
    (total, iou_det, pd_boxes)
}

/// Exact unfused reference matching `cdn::dn_cls_loss`.
#[allow(clippy::too_many_arguments)]
pub(super) fn cls_loss_ref(
    dn_cls_base: &Tensor,
    d_cls: &Tensor,
    pos_onehot: &Tensor,
    pos_weight: &Tensor,
    active_mask: &Tensor,
    iou_det: &Tensor,
    cfg: CdnClsLossConfig,
) -> Tensor {
    let n = iou_det.dims()[0];
    let nc = *d_cls.dims().last().unwrap();
    let logits = dn_cls_base.add(d_cls).unwrap().reshape([n, nc]).unwrap();
    let am = active_mask.reshape([n, 1]).unwrap();
    let pw = pos_weight.reshape([n]).unwrap();
    let (neg_sc, neg_gm, uses_quality) = match cfg.cls_loss {
        ClsLossKind::Bce => (1.0f32, cfg.mal_gamma, cfg.mal_gamma > 0.0),
        ClsLossKind::Vfl => (cfg.vfl_alpha, cfg.vfl_gamma, true),
        ClsLossKind::Qfl => (1.0f32, cfg.qfl_beta, true),
    };
    let (t_mat, bg_mask) = with_no_grad(|| {
        let q = if uses_quality { iou_det.clamp(0.05, 1.0).unwrap().mul(&pw).unwrap() } else { pw.clone() };
        let t_mat = pos_onehot.mul(&q.unsqueeze(1).unwrap()).unwrap();
        let bg_mask = am.sub(pos_onehot).unwrap();
        (t_mat, bg_mask)
    });
    let sp = logits.softplus().unwrap();
    let neg_base = if neg_gm == 2.0 {
        logits.sigmoid().unwrap().square().unwrap().mul(&sp).unwrap()
    } else if neg_gm == 1.0 {
        logits.sigmoid().unwrap().mul(&sp).unwrap()
    } else if neg_gm > 0.0 {
        logits
            .neg()
            .unwrap()
            .softplus()
            .unwrap()
            .mul_scalar(-neg_gm)
            .unwrap()
            .exp()
            .unwrap()
            .mul(&sp)
            .unwrap()
    } else {
        sp.clone()
    };
    let neg_scaled = if neg_sc == 1.0 { neg_base } else { neg_base.mul_scalar(neg_sc).unwrap() };
    let neg_loss = neg_scaled.mul(&bg_mask).unwrap();
    let bce_pos = sp.sub(&logits.mul(&t_mat).unwrap()).unwrap();
    let pos_loss = match cfg.cls_loss {
        ClsLossKind::Bce => bce_pos.mul(pos_onehot).unwrap(),
        ClsLossKind::Vfl => bce_pos.mul(&t_mat).unwrap(),
        ClsLossKind::Qfl if cfg.qfl_beta == 0.0 => bce_pos.mul(pos_onehot).unwrap(),
        ClsLossKind::Qfl => {
            let d = logits.sigmoid().unwrap().sub(&t_mat).unwrap();
            let w = if cfg.qfl_beta == 2.0 {
                d.square().unwrap()
            } else if cfg.qfl_beta == 1.0 {
                d.square().unwrap().add_scalar(1e-12).unwrap().sqrt().unwrap()
            } else {
                d.square().unwrap().add_scalar(1e-12).unwrap().sqrt().unwrap().powf(cfg.qfl_beta).unwrap()
            };
            w.mul(&bce_pos).unwrap().mul(pos_onehot).unwrap()
        }
    };
    neg_loss.add(&pos_loss).unwrap().sum_all().unwrap().mul_scalar(cfg.cls_scale).unwrap()
}

pub(super) struct SynthCdnInputs {
    pub(super) box_base: Tensor,
    pub(super) d_box: Tensor,
    pub(super) d_iou: Tensor,
    pub(super) anchors_and_weight: Tensor,
    pub(super) gt_boxes: Tensor,
    pub(super) cls_base: Tensor,
    pub(super) d_cls: Tensor,
    pub(super) pos_onehot: Tensor,
    pub(super) pos_weight: Tensor,
    pub(super) active_mask: Tensor,
    pub(super) iou_det: Tensor,
}

pub(super) fn make_synth_cdn(
    b: usize,
    n_dn: usize,
    reg_max: usize,
    nc: usize,
    rng: &mut Rng,
) -> SynthCdnInputs {
    let n = b * n_dn;
    let ch = 4 * reg_max;
    let mut box_base = Vec::with_capacity(n * ch);
    for q in 0..n {
        for side in 0..4 {
            let peak = match q % 7 {
                0 => 0.0,                  // degenerate zero-size box candidate
                1 => (reg_max - 1) as f32, // boundary bin
                _ => rng.uniform(0.5, (reg_max - 1) as f32 - 0.5),
            };
            for r in 0..reg_max {
                let d = r as f32 - peak;
                box_base.push((-0.5 * d * d / (0.75 * 0.75)).max(-12.0));
            }
            let _ = side;
        }
    }
    let mut d_box = vec![0.0f32; n * ch];
    for v in &mut d_box {
        *v = rng.uniform(-0.6, 0.6);
    }
    let mut anc = vec![0.0f32; 4 * n];
    let mut gt = vec![0.0f32; 4 * n];
    let mut pos_w = vec![0.0f32; n];
    let mut active = vec![0.0f32; n];
    let mut onehot = vec![0.0f32; n * nc];
    let mut cls_base = vec![0.0f32; n * nc];
    let mut d_cls = vec![0.0f32; n * nc];
    let mut d_iou = vec![0.0f32; n];
    let mut iou_det = vec![0.0f32; n];

    for q in 0..n {
        let st = [8.0f32, 16.0, 32.0][q % 3];
        let ax = rng.uniform(32.0, 288.0);
        let ay = rng.uniform(32.0, 288.0);
        anc[q] = ax;
        anc[n + q] = ay;
        anc[2 * n + q] = st;

        let kind = q % 5; // 0: padded, 1..=2: hard-neg, 3..=4: positive
        let is_active = kind != 0;
        let is_pos = kind >= 3;
        active[q] = if is_active { 1.0 } else { 0.0 };
        pos_w[q] = if is_pos { rng.uniform(0.3, 1.0) } else { 0.0 };
        anc[3 * n + q] = pos_w[q];

        let (gx1, gy1, gx2, gy2) = match q % 9 {
            0 => (ax, ay, ax, ay), // zero-area GT
            1 => (ax - 12.0, ay - 10.0, ax + 12.0, ay + 10.0),
            _ => {
                let x1 = (ax - rng.uniform(8.0, 64.0)).clamp(0.0, 310.0);
                let y1 = (ay - rng.uniform(8.0, 64.0)).clamp(0.0, 310.0);
                (x1, y1, (x1 + rng.uniform(6.0, 96.0)).min(320.0), (y1 + rng.uniform(6.0, 96.0)).min(320.0))
            }
        };
        gt[q * 4] = gx1;
        gt[q * 4 + 1] = gy1;
        gt[q * 4 + 2] = gx2;
        gt[q * 4 + 3] = gy2;

        d_iou[q] = rng.uniform(-2.0, 2.0);
        iou_det[q] = if is_pos { rng.uniform(0.0, 1.0) } else { 0.0 };
        if is_active {
            let lbl = q % nc;
            for c in 0..nc {
                cls_base[q * nc + c] = if c == lbl { 1.0 } else { -2.0 };
            }
            if is_pos {
                onehot[q * nc + lbl] = 1.0;
            }
        }
        for c in 0..nc {
            d_cls[q * nc + c] = rng.uniform(-1.5, 1.5);
        }
    }

    SynthCdnInputs {
        box_base: Tensor::from_vec(box_base, [b, n_dn, ch]).unwrap(),
        d_box: Tensor::from_vec(d_box, [b, n_dn, ch]).unwrap(),
        d_iou: Tensor::from_vec(d_iou, [b, n_dn, 1]).unwrap(),
        anchors_and_weight: Tensor::from_vec(anc, [4, n]).unwrap(),
        gt_boxes: Tensor::from_vec(gt, [n, 4]).unwrap(),
        cls_base: Tensor::from_vec(cls_base, [b, n_dn, nc]).unwrap(),
        d_cls: Tensor::from_vec(d_cls, [b, n_dn, nc]).unwrap(),
        pos_onehot: Tensor::from_vec(onehot, [n, nc]).unwrap(),
        pos_weight: Tensor::from_vec(pos_w, [n]).unwrap(),
        active_mask: Tensor::from_vec(active, [n, 1]).unwrap(),
        iou_det: Tensor::from_vec(iou_det, [n]).unwrap(),
    }
}

/// Pack all read-only staging tensors into ONE GPU buffer and slice zero-copy `narrow` views.
#[allow(clippy::type_complexity)]
pub(super) fn pack_on_gpu(
    s: &SynthCdnInputs,
    dev: Device,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) {
    let _ng = no_grad();
    let align4 = |x: usize| (x + 3) & !3;
    let parts = [
        f32s(&s.box_base),
        f32s(&s.anchors_and_weight),
        f32s(&s.gt_boxes),
        f32s(&s.cls_base),
        f32s(&s.pos_onehot),
        f32s(&s.pos_weight),
        f32s(&s.active_mask),
    ];
    let mut offs = [0usize; 7];
    let mut cur = 0usize;
    for (i, p) in parts.iter().enumerate() {
        offs[i] = cur;
        cur = align4(cur + p.len());
    }
    let mut buf = vec![0.0f32; cur.max(4)];
    for (i, p) in parts.iter().enumerate() {
        buf[offs[i]..offs[i] + p.len()].copy_from_slice(p);
    }
    let packed = Tensor::from_vec(buf, [cur.max(4)]).unwrap().to_device(dev).unwrap();
    let sl = |i: usize, shape: &[usize]| {
        packed.narrow(0, offs[i], parts[i].len()).unwrap().reshape(shape).unwrap()
    };
    (
        packed.clone(),
        sl(0, s.box_base.dims()),
        sl(1, s.anchors_and_weight.dims()),
        sl(2, s.gt_boxes.dims()),
        sl(3, s.cls_base.dims()),
        sl(4, s.pos_onehot.dims()),
        sl(5, s.pos_weight.dims()),
        sl(6, s.active_mask.dims()),
    )
}

#[test]
fn cdn_loss_box_cls_decode_parity_all_modes_packed_and_noncontig() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(8) else { return };
    let mut rng = Rng::seed(2110);

    // 1. Box + IoU + iterative pd_boxes parity across B=1..4, N=1..193, reg_max={4,8,16,36}, dfl_margin={0,1,2}.
    let box_cases = [
        (1usize, 1usize, 8usize, 0u32, false, 7.5f32, 0.0f32, false), // N=1 singleton
        (2, 19, 8, 1, true, 7.5, 1.0, true), // N=38 (1-dispatch), iterative need_boxes_grad=true
        (4, 32, 16, 0, true, 7.5, 1.0, false), // N=128 exact 1-WG boundary
        (4, 33, 16, 1, true, 7.5, 0.5, true), // N=132 crosses 1-WG boundary -> 2-dispatch reduce + iter
        (3, 64, 16, 2, false, 0.0, 0.0, true), // N=192 box_scale=0.0 + iterative pd_boxes grad
        (1, 7, 36, 1, true, 5.0, 0.5, false), // reg_max=36 (> MAX_REG_MAX=32 -> R=0 dynamic loop)
    ];
    for &(b, n_dn, reg_max, dfl_margin, has_iou, box_scale, iou_scale, need_boxes_grad) in &box_cases {
        let s = make_synth_cdn(b, n_dn, reg_max, 5, &mut rng);
        let cfg = CdnBoxLossConfig {
            reg_max,
            dfl_margin,
            img_h: 320.0,
            img_w: 320.0,
            box_scale,
            iou_scale,
            need_boxes_grad,
        };
        let (_, bb_g, anc_g, gt_g, _, _, _, _) = pack_on_gpu(&s, dev);

        // Non-grad decode parity.
        let dec_g = try_sparse_cdn_decode(&bb_g, &anc_g, reg_max, dfl_margin).unwrap().unwrap();
        let (dx1, dy1, dx2, dy2) = decode_ref(
            &s.box_base,
            &s.anchors_and_weight.narrow(0, 0, 1).unwrap().squeeze(0).unwrap(),
            &s.anchors_and_weight.narrow(0, 1, 1).unwrap().squeeze(0).unwrap(),
            &s.anchors_and_weight.narrow(0, 2, 1).unwrap().squeeze(0).unwrap(),
            reg_max,
            dfl_margin,
        );
        let dec_r = Tensor::stack(&[&dx1, &dy1, &dx2, &dy2], 1).unwrap();
        assert_slice_close(&f32s(&dec_g), &f32s(&dec_r), 1e-4, 1e-4, "decode_fwd");

        // Box loss + optional IoU + optional iterative pd_boxes dual-consumer backward parity.
        let db_r = s.d_box.detach().requires_grad_();
        let di_r = s.d_iou.detach().requires_grad_();
        let (loss_r, iou_r, pd_r) = box_loss_ref(
            &s.box_base,
            &db_r,
            has_iou.then_some(&di_r),
            &s.anchors_and_weight,
            &s.gt_boxes,
            cfg,
        );
        let box_w_c = Tensor::rand_uniform([b * n_dn, 4], -0.2, 0.2, &mut rng);
        let obj_r = if need_boxes_grad {
            loss_r.add(&pd_r.mul(&box_w_c).unwrap().sum_all().unwrap()).unwrap()
        } else {
            loss_r.clone()
        };
        let gr = obj_r.backward().unwrap();

        let db_g = leaf(&s.d_box, dev, DType::F32);
        let di_g = leaf(&s.d_iou, dev, DType::F32);
        let out_g = try_sparse_cdn_box_loss(&bb_g, &db_g, has_iou.then_some(&di_g), &anc_g, &gt_g, cfg)
            .unwrap()
            .unwrap();
        let obj_g = if need_boxes_grad {
            out_g
                .loss
                .add(&out_g.pd_boxes.mul(&to_dev(&box_w_c, dev, DType::F32)).unwrap().sum_all().unwrap())
                .unwrap()
        } else {
            out_g.loss.clone()
        };
        let gg = obj_g.backward().unwrap();

        let tag =
            format!("b={b} n_dn={n_dn} r={reg_max} m={dfl_margin} iou={has_iou} iter={need_boxes_grad}");
        assert_slice_close(&f32s(&out_g.loss), &f32s(&loss_r), 2e-3, 1e-4, &format!("{tag} loss"));
        assert_slice_close(&f32s(&out_g.iou_det), &f32s(&iou_r), 1e-5, 1e-5, &format!("{tag} iou_det"));
        assert_slice_close(&f32s(&out_g.pd_boxes), &f32s(&pd_r), 1e-4, 1e-4, &format!("{tag} pd_boxes"));
        assert_slice_close(
            &f32s(gg.get(&db_g).unwrap()),
            &f32s(gr.get(&db_r).unwrap()),
            5e-4,
            5e-4,
            &format!("{tag} d_box"),
        );
        assert_eq!(gg.get(&di_g).is_some(), has_iou && iou_scale > 0.0);
        if has_iou && iou_scale > 0.0 {
            assert_slice_close(
                &f32s(gg.get(&di_g).unwrap()),
                &f32s(gr.get(&di_r).unwrap()),
                2e-4,
                2e-4,
                &format!("{tag} d_iou"),
            );
        }
    }

    // 2. Cls loss parity across ALL 4 ClsLossKind modes and nc ∈ {1, 5, 80}, both 1-WG and multi-WG!
    let cls_modes: &[(&str, CdnClsLossConfig)] = &[
        (
            "bce",
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Bce,
                mal_gamma: 0.0,
                vfl_alpha: 0.75,
                vfl_gamma: 2.0,
                qfl_beta: 2.0,
                cls_scale: 0.5,
            },
        ),
        (
            "mal_1.0",
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Bce,
                mal_gamma: 1.0,
                vfl_alpha: 0.75,
                vfl_gamma: 2.0,
                qfl_beta: 2.0,
                cls_scale: 0.5,
            },
        ),
        (
            "mal_1.5",
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Bce,
                mal_gamma: 1.5,
                vfl_alpha: 0.75,
                vfl_gamma: 2.0,
                qfl_beta: 2.0,
                cls_scale: 0.5,
            },
        ),
        (
            "mal_2.0",
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Bce,
                mal_gamma: 2.0,
                vfl_alpha: 0.75,
                vfl_gamma: 2.0,
                qfl_beta: 2.0,
                cls_scale: 0.5,
            },
        ),
        (
            "vfl_1.5",
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Vfl,
                mal_gamma: 0.0,
                vfl_alpha: 0.75,
                vfl_gamma: 1.5,
                qfl_beta: 2.0,
                cls_scale: 0.5,
            },
        ),
        (
            "vfl_2.0",
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Vfl,
                mal_gamma: 0.0,
                vfl_alpha: 0.75,
                vfl_gamma: 2.0,
                qfl_beta: 2.0,
                cls_scale: 0.5,
            },
        ),
        (
            "qfl_0.0",
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Qfl,
                mal_gamma: 0.0,
                vfl_alpha: 0.75,
                vfl_gamma: 2.0,
                qfl_beta: 0.0,
                cls_scale: 0.5,
            },
        ),
        (
            "qfl_1.0",
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Qfl,
                mal_gamma: 0.0,
                vfl_alpha: 0.75,
                vfl_gamma: 2.0,
                qfl_beta: 1.0,
                cls_scale: 0.5,
            },
        ),
        (
            "qfl_1.5",
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Qfl,
                mal_gamma: 0.0,
                vfl_alpha: 0.75,
                vfl_gamma: 2.0,
                qfl_beta: 1.5,
                cls_scale: 0.5,
            },
        ),
        (
            "qfl_2.0",
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Qfl,
                mal_gamma: 0.0,
                vfl_alpha: 0.75,
                vfl_gamma: 2.0,
                qfl_beta: 2.0,
                cls_scale: 0.5,
            },
        ),
    ];
    for &(b, n_dn, nc) in &[(1usize, 13usize, 1usize), (2, 21, 5), (4, 32, 80)] {
        let s = make_synth_cdn(b, n_dn, 8, nc, &mut rng);
        let (_, _, _, _, cb_g, oh_g, pw_g, am_g) = pack_on_gpu(&s, dev);
        let iou_g = to_dev(&s.iou_det, dev, DType::F32).detach();
        for &(m_tag, cfg) in cls_modes {
            let dc_r = s.d_cls.detach().requires_grad_();
            let loss_r = cls_loss_ref(
                &s.cls_base,
                &dc_r,
                &s.pos_onehot,
                &s.pos_weight,
                &s.active_mask,
                &s.iou_det,
                cfg,
            );
            let gr = loss_r.backward().unwrap();

            let dc_g = leaf(&s.d_cls, dev, DType::F32);
            let loss_g =
                try_sparse_cdn_cls_loss(&cb_g, &dc_g, &oh_g, &pw_g, &am_g, &iou_g, cfg).unwrap().unwrap();
            let gg = loss_g.backward().unwrap();

            let tag = format!("{m_tag} b={b} n_dn={n_dn} nc={nc}");
            assert_slice_close(&f32s(&loss_g), &f32s(&loss_r), 2e-3, 1e-4, &format!("{tag} fwd"));
            assert_slice_close(
                &f32s(gg.get(&dc_g).unwrap()),
                &f32s(gr.get(&dc_r).unwrap()),
                2e-4,
                2e-4,
                &format!("{tag} bwd"),
            );
        }
    }

    // 3. Non-contiguous / transposed inputs parity.
    {
        let s = make_synth_cdn(2, 11, 8, 5, &mut rng);
        let cfg_b = CdnBoxLossConfig {
            reg_max: 8,
            dfl_margin: 1,
            img_h: 256.0,
            img_w: 256.0,
            box_scale: 1.0,
            iou_scale: 0.5,
            need_boxes_grad: true,
        };
        let cfg_c = CdnClsLossConfig {
            cls_loss: ClsLossKind::Qfl,
            mal_gamma: 0.0,
            vfl_alpha: 0.75,
            vfl_gamma: 2.0,
            qfl_beta: 1.5,
            cls_scale: 0.5,
        };
        let db_r = s.d_box.detach().requires_grad_();
        let di_r = s.d_iou.detach().requires_grad_();
        let dc_r = s.d_cls.detach().requires_grad_();
        let (lb_r, iou_r, _) =
            box_loss_ref(&s.box_base, &db_r, Some(&di_r), &s.anchors_and_weight, &s.gt_boxes, cfg_b);
        let lc_r =
            cls_loss_ref(&s.cls_base, &dc_r, &s.pos_onehot, &s.pos_weight, &s.active_mask, &iou_r, cfg_c);
        let gr = lb_r.add(&lc_r).unwrap().backward().unwrap();

        let bb_t = to_dev(&s.box_base.transpose(1, 2).unwrap().contiguous().unwrap(), dev, DType::F32)
            .transpose(1, 2)
            .unwrap();
        let db_src = leaf(&s.d_box.transpose(1, 2).unwrap().contiguous().unwrap(), dev, DType::F32);
        let di_src = leaf(&s.d_iou.transpose(0, 1).unwrap().contiguous().unwrap(), dev, DType::F32);
        let anc_t =
            to_dev(&s.anchors_and_weight.t().unwrap().contiguous().unwrap(), dev, DType::F32).t().unwrap();
        let gt_t = to_dev(&s.gt_boxes.t().unwrap().contiguous().unwrap(), dev, DType::F32).t().unwrap();
        let cb_t = to_dev(&s.cls_base.transpose(1, 2).unwrap().contiguous().unwrap(), dev, DType::F32)
            .transpose(1, 2)
            .unwrap();
        let dc_src = leaf(&s.d_cls.transpose(1, 2).unwrap().contiguous().unwrap(), dev, DType::F32);
        let oh_t = to_dev(&s.pos_onehot.t().unwrap().contiguous().unwrap(), dev, DType::F32).t().unwrap();

        let out_b = try_sparse_cdn_box_loss(
            &bb_t,
            &db_src.transpose(1, 2).unwrap(),
            Some(&di_src.transpose(0, 1).unwrap()),
            &anc_t,
            &gt_t,
            cfg_b,
        )
        .unwrap()
        .unwrap();
        let lc_g = try_sparse_cdn_cls_loss(
            &cb_t,
            &dc_src.transpose(1, 2).unwrap(),
            &oh_t,
            &to_dev(&s.pos_weight, dev, DType::F32),
            &to_dev(&s.active_mask, dev, DType::F32),
            &out_b.iou_det,
            cfg_c,
        )
        .unwrap()
        .unwrap();
        let gg = out_b.loss.add(&lc_g).unwrap().backward().unwrap();
        assert_slice_close(
            &f32s(&gg.get(&db_src).unwrap().transpose(1, 2).unwrap()),
            &f32s(gr.get(&db_r).unwrap()),
            5e-4,
            5e-4,
            "nc d_box",
        );
        assert_slice_close(
            &f32s(&gg.get(&di_src).unwrap().transpose(0, 1).unwrap()),
            &f32s(gr.get(&di_r).unwrap()),
            2e-4,
            2e-4,
            "nc d_iou",
        );
        assert_slice_close(
            &f32s(&gg.get(&dc_src).unwrap().transpose(1, 2).unwrap()),
            &f32s(gr.get(&dc_r).unwrap()),
            2e-4,
            2e-4,
            "nc d_cls",
        );
    }

    // 4. CPU returns Ok(None).
    let sc = make_synth_cdn(1, 4, 8, 3, &mut rng);
    assert!(try_sparse_cdn_decode(&sc.box_base, &sc.anchors_and_weight, 8, 0).unwrap().is_none());
    assert!(
        try_sparse_cdn_box_loss(
            &sc.box_base,
            &sc.d_box,
            Some(&sc.d_iou),
            &sc.anchors_and_weight,
            &sc.gt_boxes,
            CdnBoxLossConfig {
                reg_max: 8,
                dfl_margin: 0,
                img_h: 64.0,
                img_w: 64.0,
                box_scale: 1.0,
                iou_scale: 0.5,
                need_boxes_grad: false,
            }
        )
        .unwrap()
        .is_none()
    );
    assert!(
        try_sparse_cdn_cls_loss(
            &sc.cls_base,
            &sc.d_cls,
            &sc.pos_onehot,
            &sc.pos_weight,
            &sc.active_mask,
            &sc.iou_det,
            CdnClsLossConfig {
                cls_loss: ClsLossKind::Bce,
                mal_gamma: 0.0,
                vfl_alpha: 0.75,
                vfl_gamma: 2.0,
                qfl_beta: 2.0,
                cls_scale: 0.5,
            }
        )
        .unwrap()
        .is_none()
    );
    assert_registered(&ctx, "cdn_loss parity");
}
