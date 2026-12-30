//! Paired A/B warm timing, dispatch count, and tape/peak VRAM benchmark for Wave-3 PR #21:
//! Fused Differentiable WGSL `SparseQueryRefiner` CDN Loss (`folo_gpu::{try_sparse_cdn_decode,
//! try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss}`) and Single-Upload Packed `DnBatch` staging
//! vs the unfused composite (10 host uploads + 1 GPU clear, per-op autograd) across
//! `B=1/16/24, N_dn=40/100, nc=80, reg_max=16, L=2/3`.

mod common;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_no_grad};
use folo_gpu::detect::ClsLossKind;
use folo_gpu::{
    CdnBoxLossConfig, CdnClsLossConfig, try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss,
    try_sparse_cdn_decode,
};

const EPS: f32 = 1e-7;

struct CdnBench {
    dev: Device,
    b: usize,
    n_dn: usize,
    reg_max: usize,
    nc: usize,
    layers: usize,
    box_cfg: CdnBoxLossConfig,
    cls_cfg: CdnClsLossConfig,
    // Host staging slices for upload benchmark
    h_box_base: Vec<f32>,
    h_cls_base: Vec<f32>,
    h_max_cls: Vec<f32>,
    h_ax: Vec<f32>,
    h_ay: Vec<f32>,
    h_st: Vec<f32>,
    h_gt: Vec<f32>,
    h_onehot: Vec<f32>,
    h_pos_w: Vec<f32>,
    h_active: Vec<f32>,
    // Packed GPU staging views
    box_base: Tensor,
    anchors_and_weight: Tensor,
    dn_ax: Tensor,
    dn_ay: Tensor,
    dn_st: Tensor,
    pos_weight: Tensor,
    gt_boxes: Tensor,
    cls_base: Tensor,
    pos_onehot: Tensor,
    active_mask: Tensor,
    bins_1d: Tensor,
    // Per-layer leaves
    d_box: Vec<Tensor>,
    d_cls: Vec<Tensor>,
    d_iou: Vec<Tensor>,
}

impl CdnBench {
    #[allow(clippy::too_many_arguments)]
    fn new(
        dev: Device,
        b: usize,
        n_dn: usize,
        reg_max: usize,
        nc: usize,
        layers: usize,
        dfl_margin: u32,
        cls_cfg: CdnClsLossConfig,
        rng: &mut Rng,
    ) -> Self {
        let n = b * n_dn;
        let ch = 4 * reg_max;
        let mut h_box_base = Vec::with_capacity(n * ch);
        for _ in 0..n * 4 {
            let peak = rng.uniform(1.0, (reg_max - 2) as f32);
            for r in 0..reg_max {
                let d = r as f32 - peak;
                h_box_base.push((-0.5 * d * d / (0.75 * 0.75)).max(-12.0));
            }
        }
        let mut h_cls_base = vec![-2.0f32; n * nc];
        let mut h_max_cls = vec![1.0f32; n];
        let mut h_ax = vec![0.0f32; n];
        let mut h_ay = vec![0.0f32; n];
        let mut h_st = vec![0.0f32; n];
        let mut h_gt = vec![0.0f32; n * 4];
        let mut h_onehot = vec![0.0f32; n * nc];
        let mut h_pos_w = vec![0.0f32; n];
        let mut h_active = vec![1.0f32; n];
        let mut sum_pos = 0.0f32;

        for q in 0..n {
            let st = [8.0f32, 16.0, 32.0][q % 3];
            let ax = rng.uniform(48.0, 592.0);
            let ay = rng.uniform(48.0, 592.0);
            h_ax[q] = ax;
            h_ay[q] = ay;
            h_st[q] = st;
            let is_pos = q % 2 == 0;
            let lbl = q % nc;
            h_cls_base[q * nc + lbl] = 1.0;
            h_max_cls[q] = 1.0;
            h_active[q] = 1.0;
            if is_pos {
                let x1 = (ax - rng.uniform(8.0, 80.0)).clamp(0.0, 620.0);
                let y1 = (ay - rng.uniform(8.0, 80.0)).clamp(0.0, 620.0);
                h_gt[q * 4] = x1;
                h_gt[q * 4 + 1] = y1;
                h_gt[q * 4 + 2] = (x1 + rng.uniform(12.0, 120.0)).min(640.0);
                h_gt[q * 4 + 3] = (y1 + rng.uniform(12.0, 120.0)).min(640.0);
                h_onehot[q * nc + lbl] = 1.0;
                h_pos_w[q] = 1.0;
                sum_pos += 1.0;
            } else {
                h_gt[q * 4 + 2] = 1.0;
                h_gt[q * 4 + 3] = 1.0;
            }
        }

        let inv_norm = 1.0 / sum_pos.max(1.0);
        let box_cfg = CdnBoxLossConfig {
            reg_max,
            dfl_margin,
            img_h: 640.0,
            img_w: 640.0,
            box_scale: 7.5 * inv_norm,
            iou_scale: 1.0 * inv_norm,
            need_boxes_grad: false,
        };
        let cls_cfg = CdnClsLossConfig { cls_scale: 0.5 * inv_norm, ..cls_cfg };

        let _ng = no_grad();
        let align4 = |x: usize| (x + 3) & !3;
        let off_box = 0;
        let off_cls = align4(off_box + n * ch);
        let off_anc = align4(off_cls + n * nc);
        let off_gt = align4(off_anc + 4 * n);
        let off_oh = align4(off_gt + 4 * n);
        let off_am = align4(off_oh + n * nc);
        let total = off_am + n;
        let mut packed = vec![0.0f32; total];
        packed[off_box..off_box + n * ch].copy_from_slice(&h_box_base);
        packed[off_cls..off_cls + n * nc].copy_from_slice(&h_cls_base);
        packed[off_anc..off_anc + n].copy_from_slice(&h_ax);
        packed[off_anc + n..off_anc + 2 * n].copy_from_slice(&h_ay);
        packed[off_anc + 2 * n..off_anc + 3 * n].copy_from_slice(&h_st);
        packed[off_anc + 3 * n..off_anc + 4 * n].copy_from_slice(&h_pos_w);
        packed[off_gt..off_gt + 4 * n].copy_from_slice(&h_gt);
        packed[off_oh..off_oh + n * nc].copy_from_slice(&h_onehot);
        packed[off_am..off_am + n].copy_from_slice(&h_active);
        let p_gpu = Tensor::from_vec(packed, [total]).unwrap().to_device(dev).unwrap();

        let box_base = p_gpu.narrow(0, off_box, n * ch).unwrap().reshape([b, n_dn, ch]).unwrap();
        let cls_base = p_gpu.narrow(0, off_cls, n * nc).unwrap().reshape([b, n_dn, nc]).unwrap();
        let anchors_and_weight = p_gpu.narrow(0, off_anc, 4 * n).unwrap().reshape([4, n]).unwrap();
        let dn_ax = p_gpu.narrow(0, off_anc, n).unwrap();
        let dn_ay = p_gpu.narrow(0, off_anc + n, n).unwrap();
        let dn_st = p_gpu.narrow(0, off_anc + 2 * n, n).unwrap();
        let pos_weight = p_gpu.narrow(0, off_anc + 3 * n, n).unwrap();
        let gt_boxes = p_gpu.narrow(0, off_gt, 4 * n).unwrap().reshape([n, 4]).unwrap();
        let pos_onehot = p_gpu.narrow(0, off_oh, n * nc).unwrap().reshape([n, nc]).unwrap();
        let active_mask = p_gpu.narrow(0, off_am, n).unwrap().reshape([n, 1]).unwrap();
        let bins_1d = Tensor::from_vec((0..reg_max).map(|r| r as f32).collect(), [1, 1, reg_max])
            .unwrap()
            .to_device(dev)
            .unwrap();

        let d_box =
            (0..layers).map(|_| common::dev_leaf(dev, &[b, n_dn, ch], 0.0, 0.25, DType::F32, rng)).collect();
        let d_cls =
            (0..layers).map(|_| common::dev_leaf(dev, &[b, n_dn, nc], 0.0, 0.5, DType::F32, rng)).collect();
        let d_iou =
            (0..layers).map(|_| common::dev_leaf(dev, &[b, n_dn, 1], 0.0, 0.5, DType::F32, rng)).collect();

        Self {
            dev,
            b,
            n_dn,
            reg_max,
            nc,
            layers,
            box_cfg,
            cls_cfg,
            h_box_base,
            h_cls_base,
            h_max_cls,
            h_ax,
            h_ay,
            h_st,
            h_gt,
            h_onehot,
            h_pos_w,
            h_active,
            box_base,
            anchors_and_weight,
            dn_ax,
            dn_ay,
            dn_st,
            pos_weight,
            gt_boxes,
            cls_base,
            pos_onehot,
            active_mask,
            bins_1d,
            d_box,
            d_cls,
            d_iou,
        }
    }

    /// Per-op DFL decode of `[N, 4 * reg_max]` logits, including the `dfl_margin` shrinkage.
    fn decode_unfused(&self, logits: &Tensor, ax: &Tensor, ay: &Tensor, st: &Tensor) -> [Tensor; 4] {
        let dist = logits
            .reshape([ax.numel(), 4, self.reg_max])
            .unwrap()
            .softmax(2)
            .unwrap()
            .mul(&self.bins_1d)
            .unwrap()
            .sum(2, false)
            .unwrap();
        let side = |i: usize| dist.narrow(1, i, 1).unwrap().squeeze(1).unwrap().mul(st).unwrap();
        let (x1, y1) = (ax.sub(&side(0)).unwrap(), ay.sub(&side(1)).unwrap());
        let (x2, y2) = (ax.add(&side(2)).unwrap(), ay.add(&side(3)).unwrap());
        if self.box_cfg.dfl_margin == 0 {
            return [x1, y1, x2, y2];
        }
        let shrink = |lo: &Tensor, hi: &Tensor| {
            let w = hi.sub(lo).unwrap().relu().unwrap();
            let half = w.sub_scalar(0.5).unwrap().mul_scalar(0.5).unwrap();
            half.clamp(0.0, self.box_cfg.dfl_margin as f32).unwrap()
        };
        let (dx, dy) = (shrink(&x1, &x2), shrink(&y1, &y2));
        [x1.add(&dx).unwrap(), y1.add(&dy).unwrap(), x2.sub(&dx).unwrap(), y2.sub(&dy).unwrap()]
    }

    /// Staging before packing: 10 host uploads, 1 GPU clear (`iou_base`), and the per-op decode. Returns
    /// every staged tensor followed by the decoded `x1, y1, x2, y2`.
    fn upload_staging_unfused(&self) -> Vec<Tensor> {
        let _ng = no_grad();
        let (b, q, n) = (self.b, self.n_dn, self.b * self.n_dn);
        let ch = 4 * self.reg_max;
        let up =
            |v: &[f32], dims: &[usize]| Tensor::from_slice(v, dims).unwrap().to_device(self.dev).unwrap();
        let mut out = vec![
            up(&self.h_box_base, &[b, q, ch]),
            up(&self.h_cls_base, &[b, q, self.nc]),
            up(&self.h_max_cls, &[b, q]),
            Tensor::zeros_with([b, q], DType::F32, self.dev).unwrap(),
            up(&self.h_ax, &[n]),
            up(&self.h_ay, &[n]),
            up(&self.h_st, &[n]),
            up(&self.h_pos_w, &[n]),
            up(&self.h_gt, &[n, 4]),
            up(&self.h_onehot, &[n, self.nc]),
            up(&self.h_active, &[n, 1]),
        ];
        out.extend(self.decode_unfused(&out[0], &out[4], &out[5], &out[6]));
        out
    }

    /// Packed staging: 1 host upload, zero-copy views, and the fused decode. Same outputs, in order, as
    /// [`Self::upload_staging_unfused`].
    fn upload_staging_packed(&self) -> Vec<Tensor> {
        let _ng = no_grad();
        let (b, q, n) = (self.b, self.n_dn, self.b * self.n_dn);
        let ch = 4 * self.reg_max;
        let align4 = |x: usize| (x + 3) & !3;
        let off_box = 0;
        let off_cls = align4(off_box + n * ch);
        let off_mc = align4(off_cls + n * self.nc);
        let off_ib = align4(off_mc + n);
        let off_anc = align4(off_ib + n);
        let off_gt = align4(off_anc + 4 * n);
        let off_oh = align4(off_gt + 4 * n);
        let off_am = align4(off_oh + n * self.nc);
        let total = off_am + n;
        let mut packed = vec![0.0f32; total];
        packed[off_box..off_box + n * ch].copy_from_slice(&self.h_box_base);
        packed[off_cls..off_cls + n * self.nc].copy_from_slice(&self.h_cls_base);
        packed[off_mc..off_mc + n].copy_from_slice(&self.h_max_cls);
        packed[off_anc..off_anc + n].copy_from_slice(&self.h_ax);
        packed[off_anc + n..off_anc + 2 * n].copy_from_slice(&self.h_ay);
        packed[off_anc + 2 * n..off_anc + 3 * n].copy_from_slice(&self.h_st);
        packed[off_anc + 3 * n..off_anc + 4 * n].copy_from_slice(&self.h_pos_w);
        packed[off_gt..off_gt + 4 * n].copy_from_slice(&self.h_gt);
        packed[off_oh..off_oh + n * self.nc].copy_from_slice(&self.h_onehot);
        packed[off_am..off_am + n].copy_from_slice(&self.h_active);
        let p = Tensor::from_vec(packed, [total]).unwrap().to_device(self.dev).unwrap();
        let view = |off: usize, dims: &[usize]| {
            p.narrow(0, off, dims.iter().product()).unwrap().reshape(dims).unwrap()
        };
        let mut out = vec![
            view(off_box, &[b, q, ch]),
            view(off_cls, &[b, q, self.nc]),
            view(off_mc, &[b, q]),
            view(off_ib, &[b, q]),
            view(off_anc, &[n]),
            view(off_anc + n, &[n]),
            view(off_anc + 2 * n, &[n]),
            view(off_anc + 3 * n, &[n]),
            view(off_gt, &[n, 4]),
            view(off_oh, &[n, self.nc]),
            view(off_am, &[n, 1]),
        ];
        let anc = view(off_anc, &[4, n]);
        let pd =
            try_sparse_cdn_decode(&out[0], &anc, self.reg_max, self.box_cfg.dfl_margin).unwrap().unwrap();
        out.extend((0..4).map(|i| pd.narrow(1, i, 1).unwrap().squeeze(1).unwrap()));
        out
    }

    fn layer_unfused(&self, l: usize) -> Tensor {
        let n = self.b * self.n_dn;
        let ch = 4 * self.reg_max;
        let box_logits = self.box_base.add(&self.d_box[l]).unwrap().reshape([n, ch]).unwrap();
        let [x1, y1, x2, y2] = self.decode_unfused(&box_logits, &self.dn_ax, &self.dn_ay, &self.dn_st);
        let gx1 = self.gt_boxes.narrow(1, 0, 1).unwrap().squeeze(1).unwrap();
        let gy1 = self.gt_boxes.narrow(1, 1, 1).unwrap().squeeze(1).unwrap();
        let gx2 = self.gt_boxes.narrow(1, 2, 1).unwrap().squeeze(1).unwrap();
        let gy2 = self.gt_boxes.narrow(1, 3, 1).unwrap().squeeze(1).unwrap();
        let w1 = x2.sub(&x1).unwrap().relu().unwrap().add_scalar(EPS).unwrap();
        let h1 = y2.sub(&y1).unwrap().relu().unwrap().add_scalar(EPS).unwrap();
        let w2 = gx2.sub(&gx1).unwrap().relu().unwrap().add_scalar(EPS).unwrap();
        let h2 = gy2.sub(&gy1).unwrap().relu().unwrap().add_scalar(EPS).unwrap();
        let iw = x2.minimum(&gx2).unwrap().sub(&x1.maximum(&gx1).unwrap()).unwrap().relu().unwrap();
        let ih = y2.minimum(&gy2).unwrap().sub(&y1.maximum(&gy1).unwrap()).unwrap().relu().unwrap();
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
        let cw = x2.maximum(&gx2).unwrap().sub(&x1.minimum(&gx1).unwrap()).unwrap().relu().unwrap();
        let ch_b = y2.maximum(&gy2).unwrap().sub(&y1.minimum(&gy1).unwrap()).unwrap().relu().unwrap();
        let dx = gx1.add(&gx2).unwrap().sub(&x1).unwrap().sub(&x2).unwrap();
        let dy = gy1.add(&gy2).unwrap().sub(&y1).unwrap().sub(&y2).unwrap();
        let rho2 = dx.square().unwrap().add(&dy.square().unwrap()).unwrap().mul_scalar(0.25).unwrap();
        let c2 = cw.square().unwrap().add(&ch_b.square().unwrap()).unwrap().add_scalar(EPS).unwrap();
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
        let ciou = iou
            .rsub_scalar(1.0)
            .unwrap()
            .add(&rho2.div(&c2).unwrap())
            .unwrap()
            .add(&v.mul(&alpha).unwrap())
            .unwrap();
        let sa = |d: Tensor| {
            d.square().unwrap().add_scalar(1e-6).unwrap().sqrt().unwrap().sub_scalar(1e-3).unwrap()
        };
        let l1 = sa(x1.sub(&gx1).unwrap().div_scalar(640.0).unwrap())
            .add(&sa(y1.sub(&gy1).unwrap().div_scalar(640.0).unwrap()))
            .unwrap()
            .add(&sa(x2.sub(&gx2).unwrap().div_scalar(640.0).unwrap()))
            .unwrap()
            .add(&sa(y2.sub(&gy2).unwrap().div_scalar(640.0).unwrap()))
            .unwrap();
        let l_box = ciou
            .add(&l1)
            .unwrap()
            .mul(&self.pos_weight)
            .unwrap()
            .sum_all()
            .unwrap()
            .mul_scalar(self.box_cfg.box_scale)
            .unwrap();
        let iou_det = with_no_grad(|| iou.clamp(0.0, 1.0).unwrap());

        let cls_logits = self.cls_base.add(&self.d_cls[l]).unwrap().reshape([n, self.nc]).unwrap();
        let (neg_sc, neg_gm, uses_q) = match self.cls_cfg.cls_loss {
            ClsLossKind::Bce => (1.0f32, self.cls_cfg.mal_gamma, self.cls_cfg.mal_gamma > 0.0),
            ClsLossKind::Vfl => (self.cls_cfg.vfl_alpha, self.cls_cfg.vfl_gamma, true),
            ClsLossKind::Qfl => (1.0f32, self.cls_cfg.qfl_beta, true),
        };
        let (t_mat, bg_mask) = with_no_grad(|| {
            let q = if uses_q {
                iou_det.clamp(0.05, 1.0).unwrap().mul(&self.pos_weight).unwrap()
            } else {
                self.pos_weight.clone()
            };
            (
                self.pos_onehot.mul(&q.unsqueeze(1).unwrap()).unwrap(),
                self.active_mask.sub(&self.pos_onehot).unwrap(),
            )
        });
        let sp = cls_logits.softplus().unwrap();
        let neg_base = if neg_gm == 2.0 {
            cls_logits.sigmoid().unwrap().square().unwrap().mul(&sp).unwrap()
        } else if neg_gm == 1.0 {
            cls_logits.sigmoid().unwrap().mul(&sp).unwrap()
        } else if neg_gm > 0.0 {
            cls_logits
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
        let neg_loss = (if neg_sc == 1.0 { neg_base } else { neg_base.mul_scalar(neg_sc).unwrap() })
            .mul(&bg_mask)
            .unwrap();
        let bce_pos = sp.sub(&cls_logits.mul(&t_mat).unwrap()).unwrap();
        let pos_loss = match self.cls_cfg.cls_loss {
            ClsLossKind::Bce => bce_pos.mul(&self.pos_onehot).unwrap(),
            ClsLossKind::Vfl => bce_pos.mul(&t_mat).unwrap(),
            ClsLossKind::Qfl if self.cls_cfg.qfl_beta == 0.0 => bce_pos.mul(&self.pos_onehot).unwrap(),
            ClsLossKind::Qfl => {
                let beta = self.cls_cfg.qfl_beta;
                let d2 = cls_logits.sigmoid().unwrap().sub(&t_mat).unwrap().square().unwrap();
                let abs = || d2.add_scalar(1e-12).unwrap().sqrt().unwrap();
                let w = if beta == 2.0 {
                    d2
                } else if beta == 1.0 {
                    abs()
                } else {
                    abs().powf(beta).unwrap()
                };
                w.mul(&bce_pos).unwrap().mul(&self.pos_onehot).unwrap()
            }
        };
        let l_cls =
            neg_loss.add(&pos_loss).unwrap().sum_all().unwrap().mul_scalar(self.cls_cfg.cls_scale).unwrap();
        let il = self.d_iou[l].reshape([n]).unwrap();
        let l_iou = il
            .softplus()
            .unwrap()
            .sub(&il.mul(&iou_det).unwrap())
            .unwrap()
            .mul(&self.pos_weight)
            .unwrap()
            .sum_all()
            .unwrap()
            .mul_scalar(self.box_cfg.iou_scale)
            .unwrap();
        l_box.add(&l_cls).unwrap().add(&l_iou).unwrap()
    }

    fn layer_fused(&self, l: usize) -> Tensor {
        let ob = try_sparse_cdn_box_loss(
            &self.box_base,
            &self.d_box[l],
            Some(&self.d_iou[l]),
            &self.anchors_and_weight,
            &self.gt_boxes,
            self.box_cfg,
        )
        .unwrap()
        .unwrap();
        let lc = try_sparse_cdn_cls_loss(
            &self.cls_base,
            &self.d_cls[l],
            &self.pos_onehot,
            &self.pos_weight,
            &self.active_mask,
            &ob.iou_det,
            self.cls_cfg,
        )
        .unwrap()
        .unwrap();
        ob.loss.add(&lc).unwrap()
    }

    fn forward_all(&self, fused: bool) -> Tensor {
        let mut acc: Option<Tensor> = None;
        for l in 0..self.layers {
            let term = if fused { self.layer_fused(l) } else { self.layer_unfused(l) };
            acc = Some(match acc {
                Some(prev) => prev.add(&term).unwrap(),
                None => term,
            });
        }
        acc.unwrap()
    }

    fn run_train(&self, fused: bool) {
        let loss = self.forward_all(fused);
        let g = loss.backward().unwrap();
        drop(g);
    }
}

fn main() {
    let Some((dev, ctx)) = common::init_with_buffers("cdn_loss", 8) else { return };
    let mut rng = Rng::seed(2199);

    let mal = CdnClsLossConfig {
        cls_loss: ClsLossKind::Bce,
        mal_gamma: 1.5,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        cls_scale: 0.5,
    };
    let vfl = CdnClsLossConfig { cls_loss: ClsLossKind::Vfl, ..mal };
    let qfl = CdnClsLossConfig { cls_loss: ClsLossKind::Qfl, ..mal };
    let qfl15 = CdnClsLossConfig { qfl_beta: 1.5, ..qfl };

    println!("\n=== SparseQueryRefiner CDN Loss & Single-Upload Packed DnBatch: Fused WGSL vs Unfused ===");
    println!(
        "{:<36} {:>8} {:>8} {:>8} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9}",
        "case",
        "unf_ms",
        "fus_ms",
        "speedup",
        "u_disp",
        "f_disp",
        "u_tapeMB",
        "f_tapeMB",
        "u_peakMB",
        "f_peakMB"
    );

    // 1. prepare_dn_batch upload + decode benchmark (B=24, N_dn=100, nc=80, reg_max=16).
    {
        let bench = CdnBench::new(dev, 24, 100, 16, 80, 2, 1, mal, &mut rng);
        // Compute dispatches only (`trace_count` would also count the unfused side's buffer clear).
        let dispatches = |f: &dyn Fn() -> Vec<Tensor>| {
            let before = ctx.work_stats().dispatches;
            let out = f();
            ctx.sync().unwrap();
            (out, ctx.work_stats().dispatches - before)
        };
        let (u_out, ud) = dispatches(&|| bench.upload_staging_unfused());
        let (f_out, fd) = dispatches(&|| bench.upload_staging_packed());
        // Verify parity before timing: staged tensors bit for bit, decoded boxes within rounding.
        assert_eq!(u_out.len(), f_out.len());
        for (i, (u, f)) in u_out.iter().zip(&f_out).enumerate() {
            assert_eq!(u.dims(), f.dims(), "staging output {i}");
            let (err, tol) = (common::max_abs_err(u, f), if i < 11 { 0.0 } else { 1e-3 });
            assert!(err <= tol, "staging output {i} differs by {err}");
        }
        drop((u_out, f_out));
        let (u_ms, f_ms) = common::time_pair::<7, 2>(
            &ctx,
            10,
            1e3,
            || drop(bench.upload_staging_unfused()),
            || drop(bench.upload_staging_packed()),
        );
        println!("prepare_dn_batch transfers: 10 host uploads + 1 GPU clear -> 1 host upload");
        println!(
            "{:<36} {:>8.3} {:>8.3} {:>7.2}x {:>7} {:>7} {:>9} {:>9} {:>9} {:>9}",
            "prepare_dn_batch B=24 N=100 nc=80",
            u_ms,
            f_ms,
            u_ms / f_ms,
            ud,
            fd,
            "-",
            "-",
            "-",
            "-"
        );
        ctx.release_memory().unwrap();
    }

    // 2. cdn_layer_loss fwd+bwd benchmarks across batch/layer/loss configs.
    let cases = [
        ("B=1  N=40  nc=80 R=16 L=2 MAL", 1usize, 40usize, 16usize, 80usize, 2usize, 1u32, mal),
        ("B=16 N=100 nc=80 R=16 L=2 MAL", 16, 100, 16, 80, 2, 1, mal),
        ("B=24 N=100 nc=80 R=16 L=2 MAL", 24, 100, 16, 80, 2, 1, mal),
        ("B=24 N=100 nc=80 R=16 L=2 VFL", 24, 100, 16, 80, 2, 1, vfl),
        ("B=24 N=100 nc=80 R=16 L=2 QFL", 24, 100, 16, 80, 2, 1, qfl),
        ("B=24 N=100 nc=80 R=16 L=2 QFL b=1.5", 24, 100, 16, 80, 2, 1, qfl15),
        ("B=24 N=100 nc=80 R=16 L=3 MAL", 24, 100, 16, 80, 3, 1, mal),
    ];

    for &(label, b, n_dn, reg_max, nc, layers, dfl_margin, cls_cfg) in &cases {
        let bench = CdnBench::new(dev, b, n_dn, reg_max, nc, layers, dfl_margin, cls_cfg, &mut rng);

        // Verify parity before timing.
        let (lu, lf) = (bench.forward_all(false), bench.forward_all(true));
        let l_err = common::max_abs_err(&lu, &lf);
        assert!(l_err < 5e-3, "{label}: loss mismatch {l_err}");
        let (gu, gf) = (lu.backward().unwrap(), lf.backward().unwrap());
        for l in 0..layers {
            assert!(
                common::max_abs_err(gu.get(&bench.d_box[l]).unwrap(), gf.get(&bench.d_box[l]).unwrap())
                    < 1e-3
            );
            assert!(
                common::max_abs_err(gu.get(&bench.d_cls[l]).unwrap(), gf.get(&bench.d_cls[l]).unwrap())
                    < 1e-3
            );
            assert!(
                common::max_abs_err(gu.get(&bench.d_iou[l]).unwrap(), gf.get(&bench.d_iou[l]).unwrap())
                    < 1e-3
            );
        }
        drop((gu, gf));
        ctx.release_memory().unwrap();

        let (ut, up, ud) = common::measure_step(
            &ctx,
            || vec![bench.forward_all(false)],
            |mut os| vec![os.pop().unwrap().backward().unwrap()],
        );
        ctx.release_memory().unwrap();
        let (ft, fp, fd) = common::measure_step(
            &ctx,
            || vec![bench.forward_all(true)],
            |mut os| vec![os.pop().unwrap().backward().unwrap()],
        );
        ctx.release_memory().unwrap();

        let reps = if b <= 1 { 20 } else { 10 };
        let (u_ms, f_ms) =
            common::time_pair::<7, 2>(&ctx, reps, 1e3, || bench.run_train(false), || bench.run_train(true));
        println!(
            "{:<36} {:>8.3} {:>8.3} {:>7.2}x {:>7} {:>7} {:>9.2} {:>9.2} {:>9.2} {:>9.2}",
            label,
            u_ms,
            f_ms,
            u_ms / f_ms,
            ud,
            fd,
            ut,
            ft,
            up,
            fp
        );
        ctx.release_memory().unwrap();
    }
}
