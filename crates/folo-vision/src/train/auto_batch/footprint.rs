//! Analytic GPU training and validation memory footprint estimator for `FoloModel` and `FoloV2Model`.

use folo_nn::io::ModelConfig;
use folo_nn::optim::OptimKind;
use serde::{Deserialize, Serialize};

use super::{AutoBatchRequest, parse_arch};
use crate::error::{Error, Result};
use crate::model::head::Detect;
use crate::model::v2::{FoloV2Config, ScalingV2};
use crate::model::{HeadMode, Scaling};

const POOL_OVERHEAD_NUM: u64 = 5;
const POOL_OVERHEAD_DEN: u64 = 4;
pub(super) const FIXED_WORKSPACE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_PARTIAL_ELEMS: usize = 16 << 20;
const MAX_DEPTHWISE_TAPS: usize = 49;

type Tile = (usize, usize, usize, usize);

#[inline]
fn mul(a: u64, b: u64) -> u64 {
    a.saturating_mul(b)
}
#[inline]
fn mul3(a: u64, b: u64, c: u64) -> u64 {
    mul(mul(a, b), c)
}
#[inline]
fn add(a: u64, b: u64) -> u64 {
    a.saturating_add(b)
}
fn pool_round(bytes: u64) -> u64 {
    mul(bytes, POOL_OVERHEAD_NUM).div_ceil(POOL_OVERHEAD_DEN)
}

/// Analytic GPU training memory footprint for a detector configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryFootprint {
    /// Exact trainable parameter count of the student model.
    pub model_params: usize,
    /// Fixed resident bytes (weights, BN buffers, grads, optimizer state, optional EMA & teacher, overhead).
    pub fixed_bytes: u64,
    /// Estimated per-sample activation, backward, loss/assigner, and optional teacher working bytes.
    pub per_sample_bytes: u64,
    /// Largest single per-sample GPU storage tensor in bytes (linear in batch size).
    pub max_single_tensor_per_sample: u64,
}

pub(super) struct FootprintDetails {
    pub fp: MemoryFootprint,
    pub max_fixed_tensor_bytes: u64,
    pub eval_fixed_bytes: u64,
    pub eval_per_sample_bytes: u64,
    pub eval_max_single_tensor: u64,
    pub convs: Vec<ConvWgradShape>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ConvWgradShape {
    cin: usize,
    cout: usize,
    k: usize,
    groups: usize,
    oh: usize,
    ow: usize,
}

pub(super) fn model_config_for(arch: &str, nc: usize, head: HeadMode) -> Result<ModelConfig> {
    let (is_v2, scale) = parse_arch(arch)?;
    let mut mc = if is_v2 { ModelConfig::new_v2(scale, nc)? } else { ModelConfig::new(scale, nc)? };
    mc.head = head.as_str().into();
    Ok(mc)
}

fn optimizer_state_bytes(kind: OptimKind, params: u64, conv_weights: u64) -> u64 {
    match kind {
        OptimKind::Sgd => mul(params, 4),
        OptimKind::MuSgd => mul(add(params, conv_weights), 4),
        OptimKind::AdamW => mul(params, 8),
    }
}

fn trainable_fixed_bytes(kind: OptimKind, params: u64, conv_weights: u64, bn_buffers: u64) -> u64 {
    add(add(mul(params, 8), optimizer_state_bytes(kind, params, conv_weights)), mul(bn_buffers, 4))
}

pub(super) fn estimate_footprint_details(req: &AutoBatchRequest) -> Result<FootprintDetails> {
    req.validate()?;
    let mconf = match &req.model_config {
        Some(mc) => ModelConfig { head: req.head.as_str().into(), ..mc.clone() },
        None => model_config_for(&req.arch, req.num_classes, req.head)?,
    };
    let imgsz = req.imgsz as usize;
    let mut st = analyze_model(&mconf, imgsz, req.amp, true, req.grad_checkpoint)?;
    let (params_b, buffers_b) = (mul(st.params, 4), mul(st.bn_buffers, 4));
    let mut fixed = trainable_fixed_bytes(req.optimizer, st.params, st.conv_weight_params, st.bn_buffers);
    if req.ema {
        fixed = add(fixed, add(params_b, buffers_b));
    }
    let (mut per_sample, mut max_single, mut max_fixed) =
        (st.per_sample_bytes, st.max_single_tensor, mul(st.max_weight_elems, 4));

    if req.aux_head {
        let (bb_ch, c_box, c_cls, reg_max, num_classes) = if mconf.is_v2() {
            let v2_cfg = FoloV2Config::from_model_config(&mconf)?;
            let s = ScalingV2::of(&v2_cfg);
            ([s.ch(512), s.ch(512), s.ch(1024)], s.c_box, s.c_cls, v2_cfg.reg_max, v2_cfg.num_classes)
        } else {
            let s = Scaling::of(&mconf);
            let reg_max = mconf.reg_max as usize;
            let [_, c_box] = Detect::box_widths(s.ch(256), reg_max, mconf.compact_box);
            let c_cls = Detect::cls_width(s.ch(256), mconf.num_classes, mconf.cls_channels);
            ([s.ch(512), s.ch(512), s.ch(1024)], c_box, c_cls, reg_max, mconf.num_classes)
        };
        let mut aux_st = ModelStats::new(req.amp, true);
        for (cin, h) in [(bb_ch[0], imgsz / 8), (bb_ch[1], imgsz / 16), (bb_ch[2], imgsz / 32)] {
            let tap_b = aux_st.sq_bytes(cin, h);
            aux_st.add_act(tap_b, 0, tap_b);
            aux_st.conv(cin, c_box, 3, 1, h);
            aux_st.conv2d_bias(c_box, 4 * reg_max, 1, h);
            aux_st.conv(cin, c_cls, 3, 1, h);
            aux_st.conv2d_bias(c_cls, num_classes, 1, h);
        }
        let anchors = total_anchors(imgsz);
        let (box_b, cls_b) = (mul3(mul(4, reg_max as u64), anchors, 4), mul3(num_classes as u64, anchors, 4));
        let loss_work = add(mul(add(box_b, cls_b), 3), mul(anchors, 32));
        fixed = add(
            fixed,
            trainable_fixed_bytes(req.optimizer, aux_st.params, aux_st.conv_weight_params, aux_st.bn_buffers),
        );
        per_sample = add(per_sample, add(aux_st.per_sample_bytes, loss_work));
        max_single = max_single.max(aux_st.max_single_tensor).max(box_b).max(cls_b);
        max_fixed = max_fixed.max(mul(aux_st.max_weight_elems, 4));
        st.convs.extend(aux_st.convs);
    }

    if (req.sparse_aux || req.sparse_cdn) && mconf.is_v2() && mconf.sparse_refine_k.unwrap_or(0) > 0 {
        let v2_cfg = FoloV2Config::from_model_config(&mconf)?;
        let d_q = crate::model::v2::default_sparse_dim(&v2_cfg.scale);
        let d_s = d_q / 4;
        let heads = crate::model::v2::default_sparse_heads(d_q);
        let r4 = 4 * v2_cfg.reg_max;
        let nc = v2_cfg.num_classes;
        let has_iou = usize::from(v2_cfg.iou_head);
        let l = v2_cfg.sparse_refine_layers as u64;
        let anchors = total_anchors(imgsz);
        if req.sparse_aux && l >= 2 {
            let k = (v2_cfg.sparse_refine_k as u64).min(anchors);
            let q_head_b = mul(mul(k, (2 * d_q + r4 + nc + has_iou) as u64), 4);
            let (box_b, cls_b, iou_b) =
                (mul3(r4 as u64, anchors, 4), mul3(nc as u64, anchors, 4), mul3(has_iou as u64, anchors, 4));
            let loss_work = add(add(mul(add(box_b, cls_b), 3), mul(anchors, 32)), mul(iou_b, 2));
            per_sample = add(per_sample, mul(add(q_head_b, loss_work), l - 1));
            max_single = max_single.max(box_b).max(cls_b);
        }
        if req.sparse_cdn {
            let n_dn = crate::model::v2::SPARSE_CDN_MAX_QUERIES as u64;
            let q_in = 3 * 9 * d_s + 7;
            let sample_b = mul(mul(3 * (72 * d_s as u64 + 36), n_dn), 4);
            let sup_layers = l.max(1);
            let linear_b = mul(
                mul(
                    n_dn,
                    q_in as u64
                        + mul(l, (10 * d_q) as u64)
                        + mul(sup_layers, (2 * d_q + 3 * (r4 + nc + has_iou)) as u64),
                ),
                4,
            );
            let geo_b =
                if l > 0 { mul(mul3(n_dn, n_dn, 18 + mul(l, (32 + 3 * heads) as u64)), 4) } else { 0 };
            let cdn_peak = mul(mul(36 * d_s as u64, n_dn), 4)
                .max(mul3(4, n_dn, nc as u64))
                .max(mul3(4, n_dn, r4 as u64))
                .max(if l > 0 { mul(mul3(n_dn, n_dn, 16u64.max(heads as u64)), 4) } else { 0 });
            per_sample = add(per_sample, add(add(sample_b, linear_b), geo_b));
            max_single = max_single.max(cdn_peak);
        }
    }

    let add_adapter_fixed = |fixed: &mut u64, max_fixed: &mut u64, w: u64, b: u64, max_w: u64| {
        *fixed = add(*fixed, trainable_fixed_bytes(req.optimizer, add(w, b), w, 0));
        *max_fixed = (*max_fixed).max(mul(max_w, 4));
    };
    let s_elem = st.elem();
    let fallback = match (&req.teacher_config, &req.teacher_arch) {
        (None, Some(arch)) => Some(model_config_for(arch, req.num_classes, req.teacher_head)?),
        _ => None,
    };
    // A standalone caller can supply just the primary teacher's shape and a parameter count.
    let primary = req.cross_kd_teacher_config.as_ref().filter(|_| req.distill_cross_kd);
    let teacher = req.teacher_config.as_ref().or(fallback.as_ref()).or(primary);
    if teacher.is_some() || req.teacher_params.is_some() {
        let t_elem = if req.amp { 2 } else { 4 };
        let t_stats = teacher.map(|tc| analyze_model(tc, imgsz, req.amp, false, false)).transpose()?;
        let t_params =
            req.teacher_params.map(|p| p as u64).or_else(|| t_stats.as_ref().map(|s| s.params)).unwrap_or(0);
        fixed = add(fixed, mul(t_params, t_elem));
        let head_ch = add(mul(4, mconf.reg_max as u64), req.num_classes as u64);
        per_sample = add(per_sample, mul3(head_ch, total_anchors(imgsz), t_elem));
        if let Some(ts) = &t_stats {
            per_sample = add(per_sample, (ts.eval_forward_bytes / 2).max(ts.max_single_tensor));
            max_single = max_single.max(ts.max_single_tensor);
            max_fixed = max_fixed.max(mul(ts.max_weight_elems, t_elem));
        }
        if req.distill_cwd {
            let (s_ch, t_ch) =
                (st.neck_channels, t_stats.as_ref().map_or(st.neck_channels, |ts| ts.neck_channels));
            let (mut ad_w, mut ad_b, mut ad_max_w) = (0u64, 0u64, 0u64);
            for l in 0..3 {
                let (cs, ct, h) = (s_ch[l], t_ch[l], imgsz / [8usize, 16, 32][l]);
                let w = mul(cs as u64, ct as u64);
                (ad_w, ad_b, ad_max_w) = (add(ad_w, w), add(ad_b, ct as u64), ad_max_w.max(w).max(ct as u64));
                st.push_conv(cs, ct, 1, 1, h);
                let (elems_s, elems_t) =
                    (mul3(cs as u64, h as u64, h as u64), mul3(ct as u64, h as u64, h as u64));
                // Retained student neck input + adapter output/grad + teacher pyramid + F32 CWD
                // working tensors (`sf_f32`, `log_ps`, `pt`, `log_pt`, diff/grad intermediates).
                let pyr_b = add(add(mul(elems_s, s_elem), mul3(elems_t, s_elem, 2)), mul(elems_t, t_elem));
                per_sample = add(per_sample, add(pyr_b, mul3(elems_t, 6, 4)));
                max_single = max_single.max(mul(elems_t, 4));
            }
            add_adapter_fixed(&mut fixed, &mut max_fixed, ad_w, ad_b, ad_max_w);
        }
    }
    if req.distill_cross_kd {
        let tc = primary.or(teacher).filter(|tc| tc.is_v2()).ok_or_else(|| {
            Error::Config("auto_batch: CrossKD requires a FOLO v2 teacher architecture or config".into())
        })?;
        let cross = analyze_cross_kd(st.cross_widths, &FoloV2Config::from_model_config(tc)?, imgsz, req.amp);
        fixed = add(fixed, trainable_fixed_bytes(req.optimizer, cross.params, cross.conv_weight_params, 0));
        if req.amp {
            // Autocast caches F16 copies of the projections' F32 weights and biases.
            fixed = add(fixed, mul(cross.params, 2));
        }
        max_fixed = max_fixed.max(mul(cross.max_weight_elems, 4));
        per_sample = add(per_sample, cross.per_sample_bytes);
        max_single = max_single.max(cross.max_single_tensor);
        st.convs.extend(cross.convs);
    }
    for (cs, h, opt_c_vfm) in [
        (st.neck_channels[2], imgsz / 32, req.distill_vfm_channels),
        (st.neck_channels[1], imgsz / 16, req.distill_vfm_p4_channels),
        (st.neck_channels[0], imgsz / 8, req.distill_vfm_p3_channels),
    ] {
        let Some(c_vfm) = opt_c_vfm else { continue };
        let (w, b) = (mul(cs as u64, c_vfm as u64), c_vfm as u64);
        add_adapter_fixed(&mut fixed, &mut max_fixed, w, b, w.max(b));
        st.push_conv(cs, c_vfm, 1, 1, h);
        let (elems_s, elems_v, elems_m) = (
            mul3(cs as u64, h as u64, h as u64),
            mul3(c_vfm as u64, h as u64, h as u64),
            mul(h as u64, h as u64),
        );
        // Retained student neck feature + adapter output/grad + target/mask + F32 cosine normalization intermediates.
        let act_b = add(mul(elems_s, s_elem), mul3(elems_v, s_elem, 2));
        per_sample = add(per_sample, add(act_b, add(mul3(elems_v, 6, 4), mul3(elems_m, 4, 4))));
        max_single = max_single.max(mul(elems_v, 4));
    }
    if let Some(cv) = req.distill_vfm_rel_channels {
        // Raw P5 needs no adapter. Budget F32 normalization, two Grams, the pair mask,
        // squared differences and backward scratch at the largest sampled canvas.
        let side = (imgsz / 32) as u64;
        let n = mul(side, side);
        let pairs = mul(n, n);
        let student = mul(n, st.neck_channels[2] as u64);
        let bank = mul(n, cv as u64);
        let features = add(mul(student, 6), mul(bank, 4));
        per_sample = add(per_sample, mul(add(features, mul(pairs, 6)), 4));
        max_single = max_single.max(mul(pairs.max(student).max(bank), 4));
    }
    let (fixed_bytes, eval) =
        (add(pool_round(fixed), FIXED_WORKSPACE_BYTES), analyze_model(&mconf, imgsz, false, false, false)?);
    Ok(FootprintDetails {
        fp: MemoryFootprint {
            model_params: usize::try_from(st.params).unwrap_or(usize::MAX),
            fixed_bytes,
            per_sample_bytes: pool_round(per_sample).max(max_single),
            max_single_tensor_per_sample: max_single,
        },
        max_fixed_tensor_bytes: max_fixed,
        eval_fixed_bytes: add(fixed_bytes, pool_round(params_b)),
        eval_per_sample_bytes: pool_round((eval.eval_forward_bytes / 2).max(eval.max_single_tensor)),
        eval_max_single_tensor: eval.max_single_tensor,
        convs: st.convs,
    })
}

pub(super) fn max_wgrad_scratch_bytes(convs: &[ConvWgradShape], batch: usize, amp: bool) -> u64 {
    convs.iter().map(|&c| conv_wgrad_scratch_bytes(c, batch, amp)).max().unwrap_or(0)
}

fn slabs_bytes(slabs: usize, wn: usize) -> u64 {
    if slabs > 1 { mul3(slabs as u64, wn as u64, 4) } else { 0 }
}

fn conv_wgrad_scratch_bytes(c: ConvWgradShape, batch: usize, amp: bool) -> u64 {
    if batch == 0 || c.groups == 0 {
        return 0;
    }
    let (cin_g, cout_g, khkw) = (c.cin / c.groups, c.cout / c.groups, c.k.saturating_mul(c.k));
    let (wn, ohow) = (c.cout.saturating_mul(cin_g).saturating_mul(khkw), c.oh.saturating_mul(c.ow));
    let np = batch.saturating_mul(ohow);
    if wn == 0 || np == 0 {
        return 0;
    }
    if c.groups == c.cin && c.cin == c.cout && khkw <= MAX_DEPTHWISE_TAPS {
        let np_u = if c.ow.is_multiple_of(4) { np / 4 } else { np };
        if np_u == 0 {
            return 0;
        }
        let ch = 1024usize
            .div_ceil(c.cout.max(1))
            .clamp(1, np.div_ceil(4096))
            .min(MAX_PARTIAL_ELEMS / wn)
            .min(np_u)
            .max(1);
        return slabs_bytes(np_u.div_ceil(np_u.div_ceil(ch)), wn);
    }
    let ncols = cin_g.saturating_mul(khkw);
    let plan_sp = |groups: usize, tiles: usize, bk: usize, threads: usize, min_k: usize| {
        let target = (512 * 256 / threads).min(1024);
        let max_sp = ohow
            .div_ceil(min_k * bk)
            .min((MAX_PARTIAL_ELEMS / batch.saturating_mul(wn).max(1)).max(1))
            .min(65_535 / batch.saturating_mul(groups).max(1))
            .max(1);
        let want = target.div_ceil(tiles.saturating_mul(batch).max(1)).min(max_sp).max(1);
        if want <= 1 { 1 } else { ohow.div_ceil(ohow.div_ceil(want).next_multiple_of(bk)) }
    };
    let eval_gemm = |pw: Tile, (bm, bn, bk, threads): Tile| {
        if c.k == 1
            && c.groups == 1
            && ohow >= pw.2
            && batch <= 65_535
            && batch.saturating_mul(wn) <= MAX_PARTIAL_ELEMS
        {
            let tiles = cout_g.div_ceil(pw.0).saturating_mul(cin_g.div_ceil(pw.1));
            return slabs_bytes(batch.saturating_mul(plan_sp(1, tiles, pw.2, pw.3, 8)), wn);
        }
        let tiles = cout_g.div_ceil(bm).saturating_mul(ncols.div_ceil(bn)).saturating_mul(c.groups);
        let want = (512 * 256 / threads)
            .min(1024)
            .div_ceil(tiles.max(1))
            .min(np.div_ceil(16 * bk))
            .min(MAX_PARTIAL_ELEMS / wn)
            .min(65_535 / c.groups)
            .max(1);
        let per_img = ohow >= bk
            && batch.saturating_mul(c.groups) <= 65_535
            && batch.saturating_mul(wn) <= MAX_PARTIAL_ELEMS
            && want >= batch;
        slabs_bytes(
            if per_img { batch.saturating_mul(plan_sp(c.groups, tiles, bk, threads, 16)) } else { want },
            wn,
        )
    };
    let reg = eval_gemm(pick_pw_tile(cout_g, cin_g), pick_wg_tile(cout_g, ncols));
    if !amp { reg } else { reg.max(eval_gemm(pick_coop_tile(cout_g, cin_g), pick_coop_tile(cout_g, ncols))) }
}

fn pick_coop_tile(m: usize, n: usize) -> Tile {
    const W: usize = 65_535;
    match (m, n) {
        _ if m.div_ceil(64) > W => (128, 128, 32, 256),
        (0..=16, 0..=32) => (16, 32, 32, 64),
        (0..=16, _) if n.div_ceil(64) <= W => (16, 64, 32, 128),
        (0..=16, _) => (16, 256, 32, 256),
        _ if (n <= 32 || (m <= 32 && n <= 64)) && m.div_ceil(32) <= W && n.div_ceil(32) <= W => {
            (32, 32, 32, 128)
        }
        (0..=32, 0..=192) if n.div_ceil(64) <= W => (32, 64, 32, 128),
        (0..=32, _) => (32, 128, 32, 128),
        _ if n >= 128 || n.div_ceil(64) > W => (64, 128, 32, 256),
        _ => (64, 64, 32, 128),
    }
}

fn pick_pw_tile(m: usize, n: usize) -> Tile {
    match (m, n) {
        (0..=32, 0..=32) => (32, 32, 16, 64),
        (0..=32, 33..=64) => (32, 64, 16, 128),
        (33..=64, 0..=32) => (64, 32, 16, 128),
        _ => pick_wg_tile(m, n),
    }
}

fn pick_wg_tile(m: usize, n: usize) -> Tile {
    match m {
        0..=16 if n <= 32 => (16, 32, 32, 32),
        _ if n < 128 => (64, 64, 16, 256),
        0..=32 => (32, 128, 32, 256),
        _ if m.div_ceil(128) * 128 * 4 <= m * 5 => (128, 128, 8, 256),
        _ => (64, 128, 16, 256),
    }
}

#[derive(Default)]
struct ModelStats {
    amp: bool,
    record_convs: bool,
    params: u64,
    conv_weight_params: u64,
    max_weight_elems: u64,
    bn_buffers: u64,
    per_sample_bytes: u64,
    eval_forward_bytes: u64,
    max_single_tensor: u64,
    neck_channels: [usize; 3],
    cross_widths: (usize, usize),
    convs: Vec<ConvWgradShape>,
}

impl ModelStats {
    fn new(amp: bool, record_convs: bool) -> Self {
        Self { amp, record_convs, ..Self::default() }
    }
    fn elem(&self) -> u64 {
        if self.amp { 2 } else { 4 }
    }
    fn sq_bytes(&self, c: usize, h: usize) -> u64 {
        mul(mul3(c as u64, h as u64, h as u64), self.elem())
    }
    fn add_params(&mut self, conv_w: u64, extra_p: u64, max_w: u64, bn_buf: u64) {
        self.conv_weight_params = add(self.conv_weight_params, conv_w);
        self.max_weight_elems = self.max_weight_elems.max(max_w);
        self.params = add(self.params, add(conv_w, extra_p));
        self.bn_buffers = add(self.bn_buffers, bn_buf);
    }
    fn add_act(&mut self, train: u64, eval: u64, single: u64) {
        self.per_sample_bytes = add(self.per_sample_bytes, train);
        self.eval_forward_bytes = add(self.eval_forward_bytes, eval);
        self.max_single_tensor = self.max_single_tensor.max(single);
    }
    fn push_conv(&mut self, cin: usize, cout: usize, k: usize, groups: usize, h: usize) {
        if self.record_convs {
            self.convs.push(ConvWgradShape { cin, cout, k, groups, oh: h, ow: h });
        }
    }
    fn conv(&mut self, cin: usize, cout: usize, k: usize, groups: usize, h: usize) {
        let (wp, bn) =
            (mul(mul3(cout as u64, (cin / groups) as u64, k as u64), k as u64), mul(cout as u64, 2));
        self.add_params(wp, bn, wp.max(cout as u64), bn);
        self.add_bn_act(cout, h);
        self.push_conv(cin, cout, k, groups, h);
    }
    fn pw(&mut self, cin: usize, cout: usize, h: usize) {
        self.conv(cin, cout, 1, 1, h);
    }
    fn add_bn_act(&mut self, cout: usize, h: usize) {
        let elems = mul3(cout as u64, h as u64, h as u64);
        let out_b = mul(elems, self.elem());
        self.add_act(mul(elems, if self.amp { 8 } else { 12 }), out_b, out_b);
    }
    fn add_cat(&mut self, c: usize, h: usize) {
        let b = self.sq_bytes(c, h);
        self.add_act(b, b, b);
    }
    fn conv2d_bias(&mut self, cin: usize, cout: usize, k: usize, h: usize) {
        let wp = mul(mul3(cout as u64, cin as u64, k as u64), k as u64);
        self.add_params(wp, cout as u64, wp.max(cout as u64), 0);
        let out_b = self.sq_bytes(cout, h);
        self.add_act(mul(out_b, 2), out_b, out_b);
        self.push_conv(cin, cout, k, 1, h);
    }
    fn linear_bias(&mut self, cin: usize, cout: usize, tokens: usize) {
        self.linear_bias_inner(cin, cout, tokens, true);
    }
    fn linear_bias_inner(&mut self, cin: usize, cout: usize, tokens: usize, count_train_act: bool) {
        let wp = mul(cout as u64, cin as u64);
        self.add_params(wp, cout as u64, wp.max(cout as u64), 0);
        let out_b = mul3(tokens as u64, cout as u64, 4);
        self.add_act(if count_train_act { mul(out_b, 2) } else { 0 }, out_b, out_b);
    }
    fn ws_qarep(&mut self, cin: usize, cout: usize, h: usize) {
        let (base, bn) = (mul(cout as u64, cin as u64), mul(cout as u64, 2));
        let extra = add(if cin == cout { cout as u64 } else { 0 }, bn);
        self.add_params(mul(base, 16), extra, mul(base, 9).max(cout as u64), bn);
        self.add_bn_act(cout, h);
        self.push_conv(cin, cout, 3, 1, h);
    }
    fn bottleneck(&mut self, c1: usize, c2: usize, e: f64, h: usize) {
        let hid = (c2 as f64 * e) as usize;
        self.conv(c1, hid, 3, 1, h);
        self.conv(hid, c2, 3, 1, h);
    }
    fn c3k(&mut self, c1: usize, c2: usize, n: usize, h: usize) {
        let mid = c2 / 2;
        self.pw(c1, mid, h);
        self.pw(c1, mid, h);
        (0..n).for_each(|_| self.bottleneck(mid, mid, 1.0, h));
        self.max_single_tensor = self.max_single_tensor.max(self.sq_bytes(2 * mid, h));
        self.pw(2 * mid, c2, h);
    }
    fn c3k2(&mut self, c1: usize, c2: usize, n: usize, use_c3k: bool, e: f64, h: usize) {
        let mid = (c2 as f64 * e) as usize;
        self.pw(c1, 2 * mid, h);
        for _ in 0..n {
            if use_c3k { self.c3k(mid, mid, 2, h) } else { self.bottleneck(mid, mid, 0.5, h) }
        }
        let cat_c = (2 + n).saturating_mul(mid);
        self.add_cat(cat_c, h);
        self.pw(cat_c, c2, h);
    }
    fn sppf(&mut self, c1: usize, c2: usize, h: usize) {
        let mid = c1 / 2;
        self.pw(c1, mid, h);
        let pb = self.sq_bytes(mid, h);
        self.add_act(mul(pb, 7), mul(pb, 7), mul(pb, 4));
        self.pw(4 * mid, c2, h);
    }
    fn c2psa(&mut self, c: usize, n: usize, h: usize) {
        let mid = c / 2;
        self.pw(c, 2 * mid, h);
        let heads = (mid / 64).max(1);
        let hd = mid / heads;
        let qkv = heads * (2 * (hd / 2) + hd);
        let toks = mul(h as u64, h as u64);
        let ae = mul3(heads as u64, toks, toks);
        let (tr, ev) = if self.amp { (mul(ae, 14), mul(ae, 10)) } else { (mul(ae, 12), mul(ae, 8)) };
        for _ in 0..n {
            self.pw(mid, qkv, h);
            self.add_act(tr, ev, mul(ae, 4));
            self.conv(mid, mid, 3, mid, h);
            self.pw(mid, mid, h);
            self.pw(mid, 2 * mid, h);
            self.pw(2 * mid, mid, h);
        }
        self.pw(2 * mid, c, h);
    }
    fn folo_block(&mut self, c1: usize, c2: usize, m: usize, c_mid: usize, h: usize) {
        self.pw(c1, 2 * c_mid, h);
        (0..m).for_each(|_| self.ws_qarep(c_mid, c_mid, h));
        let cat_c = (2usize + if m <= 2 { 1 } else { 2 }).saturating_mul(c_mid);
        self.add_cat(cat_c, h);
        self.pw(cat_c, c2, h);
    }
    fn hyper_context(&mut self, c5: usize, m_edges: usize, spatial_pe: bool, h: usize) {
        let c_g = c5 / 2;
        self.pw(c5, m_edges + c_g, h);
        if spatial_pe {
            self.conv(c_g, c_g, 5, c_g, h);
        }
        let ae = mul(mul3(m_edges as u64, h as u64, h as u64), 4);
        self.add_act(mul(ae, 6), mul(ae, 3), ae);
        (0..2).for_each(|_| self.linear_bias(c_g, c_g, m_edges));
        self.pw(c_g, c5, h);
    }
    fn area_attn(&mut self, c: usize, h: usize) {
        self.pw(c, 3 * c, h);
        let f32_map = mul(mul3(c as u64, h as u64, h as u64), 4);
        // FlashAttention retains O(N) Q, K, V, O in F32 (no L×L score buffer).
        self.add_act(mul(f32_map, 6), mul(f32_map, 4), f32_map);
        self.conv(c, c, 7, c, h);
        self.pw(c, c, h);
        self.pw(c, 2 * c, h);
        self.pw(2 * c, c, h);
        // Zero-init 1-D LayerScale gamma1 + gamma2.
        self.add_params(0, mul(c as u64, 2), c as u64, 0);
    }
    fn aifi_block(&mut self, c: usize, h: usize) {
        let toks = h.saturating_mul(h);
        // Pre-Norm LayerNorm1 + LayerNorm2 (weight + bias each) + LayerScale gamma1 + gamma2.
        self.add_params(0, mul(c as u64, 6), c as u64, 0);
        let f32_tok = mul3(toks as u64, c as u64, 4);
        self.add_act(mul(f32_tok, 8), mul(f32_tok, 4), f32_tok);
        self.linear_bias(c, 3 * c, toks);
        self.linear_bias(c, c, toks);
        self.linear_bias(c, 2 * c, toks);
        self.linear_bias(2 * c, c, toks);
    }
    fn vit_sta_backbone(
        &mut self,
        spec: crate::model::v2::VitBackboneSpec,
        in_ch: usize,
        [c_p2, c_p3, c_p4, c_p5]: [usize; 4],
        imgsz: usize,
        grad_checkpoint: bool,
    ) {
        let (h2, h4, h8, h16, h32) = (imgsz / 2, imgsz / 4, imgsz / 8, imgsz / 16, imgsz / 32);
        let g = imgsz / spec.patch_size;
        let dim = spec.dim;
        let toks = g.saturating_mul(g).saturating_add(spec.num_register_tokens);
        self.conv2d_bias(in_ch, dim, spec.patch_size, g);
        let pos_elems = mul3(spec.base_grid as u64, spec.base_grid as u64, dim as u64);
        let reg_elems = mul(spec.num_register_tokens as u64, dim as u64);
        self.add_params(0, add(add(pos_elems, reg_elems), mul(dim as u64, 2)), pos_elems.max(dim as u64), 0);
        let hidden = dim * spec.mlp_ratio;
        let f32_tok = mul3(toks as u64, dim as u64, 4);
        let (wh, ww) = crate::model::v2::resolve_window_grid(g, g, spec.window_size);
        let win_padded = !g.is_multiple_of(wh) || !g.is_multiple_of(ww);
        let first_pad_blk = (0..spec.depth).find(|&i| !spec.is_global_layer(i));
        let (pad_tr, pad_ev, pad_one) = if win_padded {
            let nw = g.div_ceil(wh).saturating_mul(g.div_ceil(ww)) as u64;
            let sw = wh.saturating_mul(ww).saturating_add(spec.num_register_tokens) as u64;
            let attn_e = mul3(mul(nw, spec.heads as u64), sw, sw);
            let pad_qkv = mul3(mul(nw, sw).saturating_sub(toks as u64), (3 * dim) as u64, self.elem());
            let probs_b = mul(attn_e, if self.amp { 6 } else { 4 });
            let one = mul(attn_e, 4).max(mul3(mul(nw, sw), (3 * dim) as u64, self.elem()));
            (add(probs_b, mul(pad_qkv, 2)), mul(attn_e, 4), one)
        } else {
            (0, 0, 0)
        };
        for block_idx in 0..spec.depth {
            let full = !grad_checkpoint || block_idx == 0;
            self.add_params(0, mul(dim as u64, 6), dim as u64, 0);
            // Per-block checkpointing retains only the block boundary input (plus upstream grad
            // headroom) while one block rematerializes at a time; params and eval cost are unchanged.
            self.add_act(mul(f32_tok, if full { 8 } else { 2 }), mul(f32_tok, 4), f32_tok);
            if win_padded && !spec.is_global_layer(block_idx) {
                let pad_full = !grad_checkpoint || first_pad_blk == Some(block_idx);
                self.add_act(if pad_full { pad_tr } else { 0 }, pad_ev, pad_one);
            }
            self.linear_bias_inner(dim, 3 * dim, toks, full);
            self.linear_bias_inner(dim, dim, toks, full);
            self.linear_bias_inner(dim, hidden, toks, full);
            self.linear_bias_inner(hidden, dim, toks, full);
        }
        let [cs4, cs8, cs16] = spec.sta_channels;
        self.conv(in_ch, cs4, 3, 1, h2);
        self.conv(cs4, cs4, 3, 1, h4);
        self.conv(cs4, cs8, 3, 1, h8);
        self.conv(cs8, cs16, 3, 1, h16);
        self.pw(cs4, c_p2, h4);
        self.pw(dim + cs8, c_p3, h8);
        self.pw(dim + cs16, c_p4, h16);
        self.conv(dim, dim, 3, dim, h32);
        self.pw(dim, c_p5, h32);
    }
    fn v2_box_branch(&mut self, cin: usize, c_box: usize, reg_max: usize, h: usize, iou_head: bool) {
        self.ws_qarep(cin, c_box, h);
        self.ws_qarep(c_box, c_box, h);
        self.conv2d_bias(c_box, 4 * reg_max, 1, h);
        if iou_head {
            self.conv2d_bias(c_box, 1, 1, h);
        }
    }
    fn cls_branch_v2(&mut self, cin: usize, c_cls: usize, nc: usize, h: usize) {
        if cin != c_cls {
            self.pw(cin, c_cls, h);
        }
        self.ws_qarep(c_cls, c_cls, h);
        self.conv2d_bias(c_cls, nc, 1, h);
    }
    fn detect_branch(
        &mut self,
        chs: [usize; 3],
        imgsz: usize,
        nc: usize,
        reg_max: usize,
        compact: bool,
        cls_channels: Option<usize>,
    ) {
        let [hidden, c2] = crate::model::head::Detect::box_widths(chs[0], reg_max, compact);
        let c3 = crate::model::head::Detect::cls_width(chs[0], nc, cls_channels);
        // CrossKD taps conv0, before the compact box branch widens from 24 to 32.
        self.cross_widths = (hidden, c3);
        for (&cin, &s) in chs.iter().zip(&[8usize, 16, 32]) {
            let h = imgsz / s;
            self.conv(cin, hidden, 3, 1, h);
            self.conv(hidden, c2, 3, 1, h);
            self.conv2d_bias(c2, 4 * reg_max, 1, h);
            self.conv(cin, cin, 3, cin, h);
            self.pw(cin, c3, h);
            self.conv(c3, c3, 3, c3, h);
            self.pw(c3, c3, h);
            self.conv2d_bias(c3, nc, 1, h);
        }
    }
    fn finish_loss(&mut self, in_ch: usize, imgsz: usize, reg_max: usize, nc: usize, o2o: bool) {
        let in_b = mul(mul3(in_ch as u64, imgsz as u64, imgsz as u64), 4);
        self.add_act(in_b, in_b, in_b);
        let anchors = total_anchors(imgsz);
        let (box_b, cls_b) = (mul3(mul(4, reg_max as u64), anchors, 4), mul3(nc as u64, anchors, 4));
        let work = add(mul(add(box_b, cls_b), 3), mul(anchors, 32));
        self.per_sample_bytes = add(self.per_sample_bytes, mul(work, if o2o { 2 } else { 1 }));
        self.max_single_tensor = self.max_single_tensor.max(box_b).max(cls_b);
    }
}

// Only the extra graph from Teacher::cross_forward. The frozen parameters, ordinary teacher
// forward and targets are already resident. forward_cross_tail bypasses FDR, IoU and o2o.
fn analyze_cross_kd((sb, sc): (usize, usize), teacher: &FoloV2Config, imgsz: usize, amp: bool) -> ModelStats {
    let mut cross = ModelStats::new(amp, true);
    let t = ScalingV2::of(teacher);
    let adapted = (sb, sc) != (t.c_box, t.c_cls);
    let anchors = total_anchors(imgsz);
    for (cs, ct, logits) in [(sb, t.c_box, 4 * teacher.reg_max), (sc, t.c_cls, teacher.num_classes)] {
        for h in [imgsz / 8, imgsz / 16, imgsz / 32] {
            // DistillAdapters creates BOTH triples if either width differs. Only these
            // convolutions need parameter gradients, optimizer state and split-K weight-gradient scratch.
            if adapted {
                cross.conv2d_bias(cs, ct, 1, h);
            }
            // Student taps alias existing activations. Budget their extra gradient, plus
            // pre/post-activation maps and their gradients through the frozen 3x3.
            let tap = cross.sq_bytes(cs, h);
            let tail = cross.sq_bytes(ct, h);
            cross.add_act(add(tap, mul(tail, 4)), 0, tap.max(tail));
        }
        // Frozen 1x1 outputs and gradients at each level, concatenated logits and
        // gradients (also in F16 under AMP), and F32 loss workspace.
        let full = mul3(logits as u64, anchors, 4);
        let level = mul3(logits as u64, anchors, cross.elem());
        cross.add_act(add(mul(level, if amp { 4 } else { 2 }), mul(full, 3)), 0, full);
    }
    // Optional GT verification weight for each anchor.
    cross.add_act(mul(anchors, 4), 0, mul(anchors, 4));
    cross
}

fn analyze_model(
    cfg: &ModelConfig,
    imgsz: usize,
    amp: bool,
    record_convs: bool,
    grad_checkpoint: bool,
) -> Result<ModelStats> {
    if cfg.is_v2() {
        Ok(analyze_folo_v2_model(
            &FoloV2Config::from_model_config(cfg)?,
            imgsz,
            amp,
            record_convs,
            grad_checkpoint,
        ))
    } else {
        Ok(analyze_folo_model(cfg, imgsz, amp, record_convs))
    }
}

fn analyze_folo_v2_model(
    cfg: &FoloV2Config,
    imgsz: usize,
    amp: bool,
    record_convs: bool,
    grad_checkpoint: bool,
) -> ModelStats {
    let (s, mut st) = (ScalingV2::of(cfg), ModelStats::new(amp, record_convs));
    let (h2, h4, h8, h16, h32) = (imgsz / 2, imgsz / 4, imgsz / 8, imgsz / 16, imgsz / 32);
    let (c0, c1, c3, c4) = (s.ch(64), s.ch(128), s.ch(256), s.ch(512));
    let (c5, c6, c7, c8) = (s.ch(512), s.ch(512), s.ch(1024), s.ch(1024));
    let (c9, c13, c16, c19, c22) = (c8, s.ch(512), s.ch(256), s.ch(512), s.ch(1024));
    if let Some(vit_name) = &cfg.vit_backbone {
        let spec = crate::model::v2::VitBackboneSpec::from_name(vit_name)
            .expect("validated FoloV2Config::vit_backbone");
        st.vit_sta_backbone(spec, cfg.in_channels, [c1, c4, c6, c9], imgsz, grad_checkpoint);
    } else {
        if cfg.spd_stem {
            st.pw(4 * cfg.in_channels, c0, h2)
        } else {
            st.conv(cfg.in_channels, c0, 3, 1, h2)
        }
        st.conv(c0, c1, 3, 1, h4);
        if cfg.is_legacy_spec() {
            (0..s.stage2_m).for_each(|_| st.ws_qarep(c1, c1, h4));
        } else {
            st.folo_block(c1, c1, s.stage2_m, c1 / 2, h4);
        }
        st.conv(c1, c3, 3, 1, h8);
        st.folo_block(c3, c4, s.bb_m, c3 / 2, h8);
        st.conv(c4, c5, 3, 1, h16);
        st.folo_block(c5, c6, s.bb_m, c6 / 2, h16);
        if cfg.area_attn {
            st.area_attn(c6, h16);
        }
        st.conv(c6, c7, 3, 1, h32);
        st.folo_block(c7, c8, s.stage5_m, c8 / 2, h32);
        st.sppf(c8, c9, h32);
        st.hyper_context(c9, s.hyper_edges, cfg.spatial_pe, h32);
        (0..cfg.aifi_layers).for_each(|_| st.aifi_block(c9, h32));
    }
    st.max_single_tensor = st.max_single_tensor.max(st.sq_bytes(c9 + c6, h16));
    st.folo_block(c9 + c6, c13, s.neck_m, c13 / 2, h16);
    st.pw(4 * c1, c1, h8);
    st.max_single_tensor = st.max_single_tensor.max(st.sq_bytes(c13 + c4 + c1, h8));
    st.folo_block(c13 + c4 + c1, c16, s.out3_m, c16 / 2, h8);
    for (cd, cat_c, co, m, h) in [(c16, c16 + c13, c19, s.neck_m, h16), (c19, c19 + c9, c22, s.out5_m, h32)] {
        st.conv(cd, cd, 3, 1, h);
        st.max_single_tensor = st.max_single_tensor.max(st.sq_bytes(cat_c, h));
        st.folo_block(cat_c, co, m, co / 2, h);
    }
    if cfg.fullpad {
        st.linear_bias(c9 / 2, c16, 1);
        st.linear_bias(c9 / 2, c19, 1);
    }
    if cfg.mhc_neck {
        let d_ctx = crate::model::v2::BirkhoffNeckMix::default_d_ctx([c16, c19, c22]);
        for c in [c16, c19, c22] {
            st.linear_bias(c, d_ctx, 1);
            st.linear_bias(d_ctx, c, 1);
        }
        st.add_params(0, 9, 9, 0);
    }
    let levels = [(c16, h8), (c19, h16), (c22, h32)];
    st.neck_channels = [c16, c19, c22];
    st.cross_widths = (s.c_box, s.c_cls);
    for (cin, h) in levels {
        st.v2_box_branch(cin, s.c_box, cfg.reg_max, h, cfg.iou_head);
        st.cls_branch_v2(cin, s.c_cls, cfg.num_classes, h);
    }
    if cfg.fdr_loops > 0 {
        let r4 = 4 * cfg.reg_max;
        let in_w = ((s.c_box + 8) * s.c_box) as u64;
        let cls_w = if cfg.fdr_cls_ctx { (s.c_cls * s.c_box) as u64 } else { 0 };
        let c_edge =
            if cfg.fdr_edge_sample { crate::model::v2::LoopedFdrHead::edge_channels(s.c_box) } else { 0 };
        let edge_in_w = (s.c_box * c_edge) as u64;
        let edge_proj_w = (4 * c_edge * s.c_box) as u64;
        let dw_w = (s.c_box * 9) as u64;
        let bx_w = (s.c_box * r4) as u64;
        let cl_w = (s.c_box * cfg.num_classes) as u64;
        let iou_w = if cfg.iou_head { s.c_box as u64 } else { 0 };
        let conv_w = in_w + cls_w + edge_in_w + edge_proj_w + dw_w + bx_w + cl_w + iou_w;
        let biases = (2 * s.c_box + r4 + cfg.num_classes + usize::from(cfg.iou_head)) as u64;
        let film = (2 * cfg.fdr_loops * s.c_box) as u64;
        st.add_params(
            conv_w,
            biases + film,
            in_w.max(cls_w).max(edge_in_w).max(edge_proj_w).max(bx_w).max(cl_w),
            0,
        );
        for &(_, h) in &levels {
            // Retained F32 tensors per loop: softmax/log_softmax/safe_log_p (`3 * r4`), summary (`8`),
            // and F32 FiLM intermediates (`2 * c_box`).
            let f32_loop = mul(mul3((3 * r4 + 8 + 2 * s.c_box) as u64, h as u64, h as u64), 4);
            // Retained active-precision (F16 under AMP, F32 otherwise) conv/delta activations per loop.
            let edge_loop_ch = if cfg.fdr_edge_sample { 4 * c_edge + s.c_box } else { 0 };
            let act_loop = st.sq_bytes(
                (s.c_box + 8) + 3 * s.c_box + edge_loop_ch + r4 + cfg.num_classes + usize::from(cfg.iou_head),
                h,
            );
            let per_loop = add(f32_loop, act_loop);
            let f32_single = mul(mul3(r4 as u64, h as u64, h as u64), 4);
            let eval_edge_ch = if cfg.fdr_edge_sample { 4 * c_edge } else { 0 };
            let eval_b = add(st.sq_bytes(s.c_box + 8 + eval_edge_ch, h), f32_single);
            st.add_act(
                mul(per_loop, cfg.fdr_loops as u64),
                eval_b,
                f32_single.max(st.sq_bytes(cfg.num_classes, h)).max(st.sq_bytes(eval_edge_ch, h)),
            );
            st.push_conv(s.c_box + 8, s.c_box, 1, 1, h);
            if cfg.fdr_cls_ctx {
                let cc_b = st.sq_bytes(s.c_box, h);
                st.add_act(mul(cc_b, 2), cc_b, cc_b);
                st.push_conv(s.c_cls, s.c_box, 1, 1, h);
            }
            if cfg.fdr_edge_sample {
                let ef_b = st.sq_bytes(c_edge, h);
                st.add_act(ef_b, ef_b, ef_b);
                st.push_conv(s.c_box, c_edge, 1, 1, h);
                st.push_conv(4 * c_edge, s.c_box, 1, 1, h);
            }
            st.push_conv(s.c_box, s.c_box, 3, s.c_box, h);
            st.push_conv(s.c_box, r4, 1, 1, h);
            st.push_conv(s.c_box, cfg.num_classes, 1, 1, h);
            if cfg.iou_head {
                st.push_conv(s.c_box, 1, 1, 1, h);
            }
        }
    }
    if cfg.sparse_refine_k > 0 {
        let d_q = crate::model::v2::default_sparse_dim(&cfg.scale);
        let d_s = d_q / 4;
        let heads = crate::model::v2::default_sparse_heads(d_q);
        let k = cfg.sparse_refine_k.min(h8 * h8 + h16 * h16 + h32 * h32) as u64;
        let r4 = 4 * cfg.reg_max;
        let q_in = 3 * 9 * d_s + 7;
        let mut proj_act = 0u64;
        for (cin, h) in levels {
            st.conv2d_bias(cin, d_s, 1, h);
            proj_act = add(proj_act, st.sq_bytes(d_s, h));
        }
        let lin_w = (q_in * d_q + d_q * r4 + d_q * cfg.num_classes + usize::from(cfg.iou_head) * d_q) as u64;
        let lin_b = (d_q + 2 * d_q + r4 + cfg.num_classes + usize::from(cfg.iou_head)) as u64;
        let per_layer_w = (8 * d_q * d_q + 5 * 16 + 16 * heads) as u64;
        let per_layer_b = (13 * d_q + 16) as u64;
        let l = cfg.sparse_refine_layers as u64;
        st.add_params(
            add(lin_w, mul(per_layer_w, l)),
            add(lin_b, mul(per_layer_b, l)),
            (q_in * d_q).max(3 * d_q * d_q) as u64,
            0,
        );
        // 9-point bilinear sampling across 3 levels (gathered + bilinear weights + U32 indices).
        let sample_b = mul(mul(3 * (72 * d_s as u64 + 36), k), 4);
        let sample_peak = mul(mul(36 * d_s as u64, k), 4);
        // Query projection, out_norm, residual heads, and per-layer attention/FFN (including SiLU input).
        let q_base_b =
            mul(mul(k, (q_in + 2 * d_q + r4 + cfg.num_classes + usize::from(cfg.iou_head)) as u64), 4);
        let layer_q_b = mul(mul(k, (10 * d_q) as u64), 4);
        // Pairwise box relations and geometry-biased attention (strictly 0 when `sparse_refine_layers == 0`).
        let (pair_b, layer_geo_b, geo_peak) = if l > 0 {
            let pair_b = mul(mul3(k, k, 18), 4);
            let layer_geo_b = mul(mul3(k, k, (32 + 3 * heads) as u64), 4);
            let geo_peak = mul(mul3(k, k, 16u64.max(heads as u64)), 4);
            (pair_b, layer_geo_b, geo_peak)
        } else {
            (0, 0, 0)
        };
        let train_pass = add(add(sample_b, q_base_b), add(pair_b, mul(add(layer_q_b, layer_geo_b), l)));
        let train_b = if cfg.has_o2o() {
            // Training runs `sparse.refine` a second time for the O2O branch (including proj_p3/p4/p5).
            add(mul(train_pass, 2), proj_act)
        } else {
            train_pass
        };
        let eval_b = add(add(sample_peak, q_base_b), pair_b.max(layer_geo_b));
        let single = sample_peak.max(q_base_b).max(geo_peak);
        st.add_act(train_b, eval_b, single);
    }
    if cfg.has_o2o() {
        for (cin, h) in levels {
            st.cls_branch_v2(cin, s.c_cls, cfg.num_classes, h);
            st.conv2d_bias(s.c_cls, 1, 1, h);
            let lb = st.sq_bytes(cfg.num_classes, h);
            st.add_act(mul(lb, 4), mul(lb, 4), lb);
            st.params = add(st.params, cfg.num_classes as u64);
            st.max_weight_elems = st.max_weight_elems.max(cfg.num_classes as u64);
        }
        let saved = (st.eval_forward_bytes, st.params, st.conv_weight_params, st.bn_buffers, st.convs.len());
        levels.into_iter().for_each(|(cin, h)| st.v2_box_branch(cin, s.c_box, cfg.reg_max, h, false));
        if cfg.fdr_loops > 0 && cfg.fdr_edge_sample {
            // O2O replays box_branch + FDR box refinement under autograd (shared params, separate tape activations).
            let c_edge = crate::model::v2::LoopedFdrHead::edge_channels(s.c_box);
            for &(_, h) in &levels {
                let ef_b = st.sq_bytes(c_edge, h);
                let edge_loop_b = st.sq_bytes(4 * c_edge + s.c_box, h);
                st.add_act(add(ef_b, mul(edge_loop_b, cfg.fdr_loops as u64)), 0, 0);
            }
        }
        (st.eval_forward_bytes, st.params, st.conv_weight_params, st.bn_buffers) =
            (saved.0, saved.1, saved.2, saved.3);
        st.convs.truncate(saved.4);
    }
    st.finish_loss(cfg.in_channels, imgsz, cfg.reg_max, cfg.num_classes, cfg.has_o2o());
    st
}

fn analyze_folo_model(cfg: &ModelConfig, imgsz: usize, amp: bool, record_convs: bool) -> ModelStats {
    let (s, mut st) = (Scaling::of(cfg), ModelStats::new(amp, record_convs));
    let (ch, r2) = (|c| s.ch(c), s.rep(2));
    let (h2, h4, h8, h16, h32) = (imgsz / 2, imgsz / 4, imgsz / 8, imgsz / 16, imgsz / 32);
    let (c0, c1, c2, c3, c4) = (ch(64), ch(128), ch(256), ch(256), ch(512));
    let (c5, c6, c7, c8, c9) = (ch(512), ch(512), ch(1024), ch(1024), ch(1024));
    let (c13, c16, c17, c19, c20, c22) = (ch(512), ch(256), ch(256), ch(512), ch(512), ch(1024));
    st.conv(cfg.in_channels, c0, 3, 1, h2);
    for (ci, cd, co, c3k, e, h) in [
        (c0, c1, c2, false, 0.25, h4),
        (c2, c3, c4, false, 0.25, h8),
        (c4, c5, c6, true, 0.5, h16),
        (c6, c7, c8, true, 0.5, h32),
    ] {
        st.conv(ci, cd, 3, 1, h);
        st.c3k2(cd, co, r2, s.c3k(c3k), e, h);
    }
    st.sppf(c8, c9, h32);
    st.c2psa(c9, r2, h32);
    for (down, cat_c, co, c3k, h) in [
        (None, c9 + c6, c13, false, h16),
        (None, c13 + c4, c16, false, h8),
        (Some((c16, c17)), c17 + c13, c19, false, h16),
        (Some((c19, c20)), c20 + c9, c22, true, h32),
    ] {
        if let Some((di, do_)) = down {
            st.conv(di, do_, 3, 1, h);
        }
        st.max_single_tensor = st.max_single_tensor.max(st.sq_bytes(cat_c, h));
        st.c3k2(cat_c, co, r2, s.c3k(c3k), 0.5, h);
    }
    let (reg_max, nc, o2o) = (cfg.reg_max as usize, cfg.num_classes, cfg.has_o2o());
    st.neck_channels = [c16, c19, c22];
    st.detect_branch([c16, c19, c22], imgsz, nc, reg_max, cfg.compact_box, cfg.cls_channels);
    if o2o {
        let saved = st.eval_forward_bytes;
        st.detect_branch([c16, c19, c22], imgsz, nc, reg_max, cfg.compact_box, cfg.cls_channels);
        st.eval_forward_bytes = saved;
    }
    st.finish_loss(cfg.in_channels, imgsz, reg_max, nc, o2o);
    st
}

fn total_anchors(imgsz: usize) -> u64 {
    [8usize, 16, 32].into_iter().map(|s| ((imgsz / s) as u64).saturating_pow(2)).sum()
}
