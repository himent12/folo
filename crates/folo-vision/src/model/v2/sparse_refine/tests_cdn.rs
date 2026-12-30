use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Tensor, no_grad};

use super::cdn::{
    build_cdn_block_mask, cdn_layer_loss, cdn_layer_loss_ref, prepare_dn_batch, select_anchor_for_box,
};
use super::layer::lin_f32;
use super::sample::{
    box_geometry_embedding, canonical_9pt_coords, decode_topk_boxes, pairwise_box_relations, sample_9pt_level,
};
use super::*;
use crate::boxes::Xyxy;
use crate::loss::{ClsLossKind, ImageTargets, LossConfig};
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::test_util::{
    assert_all_params_finite_nonzero, assert_tensors_close, copy_matching_state, copy_uniform, f32v,
    hardware_gpu, randomize_linear,
};

fn randomize_sparse(sp: &SparseQueryRefiner, rng: &mut Rng) {
    let _g = no_grad();
    for blk in sp.layers.items() {
        copy_uniform(&blk.gamma1, -0.25, 0.25, rng);
        copy_uniform(&blk.gamma2, -0.25, 0.25, rng);
    }
    randomize_linear(&sp.delta_box, 0.08, 0.05, rng);
    randomize_linear(&sp.delta_cls, 0.08, 0.05, rng);
    if let Some(di) = &sp.delta_iou {
        randomize_linear(di, 0.08, 0.05, rng);
    }
}

pub(super) fn small_refiner(
    layers: usize,
    reg_max: usize,
    nc: usize,
    iou: bool,
    rng: &mut Rng,
) -> SparseQueryRefiner {
    let sp = SparseQueryRefiner::new(
        [8, 12, 16],
        [8, 16, 32],
        16,
        layers,
        16,
        2,
        reg_max,
        nc,
        iou,
        &mut Init::new(rng),
    )
    .unwrap();
    randomize_sparse(&sp, rng);
    sp
}

fn small_inputs(b: usize, reg_max: usize, nc: usize, rng: &mut Rng) -> ([Tensor; 3], Tensor, Tensor, Tensor) {
    let p3 = Tensor::rand_uniform([b, 8, 4, 4], -0.8, 0.8, rng);
    let p4 = Tensor::rand_uniform([b, 12, 2, 2], -0.8, 0.8, rng);
    let p5 = Tensor::rand_uniform([b, 16, 1, 1], -0.8, 0.8, rng);
    let a = 21usize;
    let box_raw = Tensor::rand_uniform([b, 4 * reg_max, a], -0.6, 0.6, rng);
    let mut cls_data = vec![0.0f32; b * nc * a];
    for bi in 0..b {
        for ai in 0..a {
            let base = if ai < 16 { 1.5 + 0.04 * ai as f32 } else { -2.0 - 0.1 * (ai - 16) as f32 };
            let win = (ai + bi) % nc;
            for c in 0..nc {
                cls_data[(bi * nc + c) * a + ai] = if c == win { base } else { base - 1.2 - 0.1 * c as f32 };
            }
        }
    }
    let cls_raw = Tensor::from_vec(cls_data, [b, nc, a]).unwrap();
    let iou_raw = Tensor::rand_uniform([b, 1, a], -0.5, 0.5, rng);
    ([p3, p4, p5], box_raw, cls_raw, iou_raw)
}

pub(super) fn sample_targets_32() -> Vec<ImageTargets> {
    vec![
        ImageTargets {
            boxes: vec![Xyxy::new(4.0, 4.0, 18.0, 20.0), Xyxy::new(12.0, 10.0, 29.0, 28.0)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(6.0, 8.0, 24.0, 26.0)], labels: vec![1], weights: None },
    ]
}

#[test]
fn cdn_zero_gt_leakage_and_block_diagonal_mask_equivalence() {
    let mut rng = Rng::seed(2027);
    let sp = small_refiner(2, 4, 3, true, &mut rng);
    let ([p3, p4, p5], box_raw, cls_raw, iou_raw) = small_inputs(2, 4, 3, &mut rng);
    let loss_cfg = LossConfig { reg_max: 4, ..LossConfig::default() };

    let targets_a = sample_targets_32();
    let targets_b = vec![
        ImageTargets {
            boxes: vec![
                Xyxy::new(1.0, 1.0, 31.0, 31.0),
                Xyxy::new(2.0, 15.0, 12.0, 30.0),
                Xyxy::new(18.0, 2.0, 30.0, 14.0),
            ],
            labels: vec![2, 1, 0],
            weights: None,
        },
        ImageTargets::default(),
    ];

    // 1. Baseline matching-only forward & matching-input gradients (no CDN).
    let run_match_grads = |cdn: Option<(&[ImageTargets], u64)>, include_cdn_in_loss: bool| {
        let p3_l = p3.detach().requires_grad_();
        let p4_l = p4.detach().requires_grad_();
        let p5_l = p5.detach().requires_grad_();
        let b_l = box_raw.detach().requires_grad_();
        let c_l = cls_raw.detach().requires_grad_();
        let i_l = iou_raw.detach().requires_grad_();
        let ctx = cdn.map(|(tgts, seed)| SparseTrainContext {
            want_aux_layers: false,
            cdn: Some(SparseCdnInput {
                targets: tgts,
                cdn_cfg: CdnConfig::with_groups(3),
                loss_cfg: &loss_cfg,
                iou_loss_gain: 1.0,
                cdn_gain: 1.0,
                seed,
            }),
        });
        let out = sp
            .refine_with_train([&p3_l, &p4_l, &p5_l], &b_l, &c_l, Some(&i_l), 32, 32, ctx.as_ref())
            .unwrap();
        let mut loss = out
            .box_raw
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&out.cls_raw.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&out.iou_raw.as_ref().unwrap().square().unwrap().mean_all().unwrap())
            .unwrap();
        if include_cdn_in_loss {
            loss = loss.add(out.train.cdn_loss.as_ref().unwrap()).unwrap();
        }
        let grads = loss.backward().unwrap();
        (
            f32v(&out.box_raw),
            f32v(&out.cls_raw),
            f32v(out.iou_raw.as_ref().unwrap()),
            f32v(grads.get(&b_l).unwrap()),
            f32v(grads.get(&c_l).unwrap()),
            f32v(grads.get(&i_l).unwrap()),
            f32v(grads.get(&sp.delta_box.weight).unwrap()),
        )
    };

    let base = run_match_grads(None, false);
    let with_a_only_match = run_match_grads(Some((&targets_a, 11)), false);
    let with_a_total = run_match_grads(Some((&targets_a, 11)), true);
    let with_b_total = run_match_grads(Some((&targets_b, 99)), true);

    // Matching-query outputs AND matching-query input gradients must be bit-for-bit identical
    // regardless of arbitrary GT perturbations or CDN loss!
    for (tag, cand) in [
        ("cdn_a match-only", &with_a_only_match),
        ("cdn_a total", &with_a_total),
        ("cdn_b perturbed total", &with_b_total),
    ] {
        assert_eq!(base.0, cand.0, "{tag}: box_raw leaked GT");
        assert_eq!(base.1, cand.1, "{tag}: cls_raw leaked GT");
        assert_eq!(base.2, cand.2, "{tag}: iou_raw leaked GT");
        assert_eq!(base.3, cand.3, "{tag}: d_box_raw leaked GT");
        assert_eq!(base.4, cand.4, "{tag}: d_cls_raw leaked GT");
        assert_eq!(base.5, cand.5, "{tag}: d_iou_raw leaked GT");
    }
    // Shared layer weights MUST receive additive gradients from CDN loss.
    assert_ne!(base.6, with_a_total.6, "shared delta_box.weight must receive CDN gradients");

    // 2. Verify exact structure of full [B, 1, K+N_dn, K+N_dn] block-diagonal attention mask AND
    //    numerical forward+backward equivalence between joint masked layer and factored fast path!
    let level_hw = [(4, 4), (2, 2), (1, 1)];
    let bins = sp.bins_on(Device::Cpu).unwrap();
    let cdn_in = SparseCdnInput {
        targets: &targets_a,
        cdn_cfg: CdnConfig::with_groups(2),
        loss_cfg: &loss_cfg,
        iou_loss_gain: 1.0,
        cdn_gain: 1.0,
        seed: 77,
    };
    let dn = prepare_dn_batch(&sp, &cdn_in, level_hw, 32.0, 32.0, &bins, Device::Cpu).unwrap().unwrap();
    let k_match = 16usize;
    let t_tot = k_match + dn.n_dn;
    let full_mask = build_cdn_block_mask(k_match, dn.g_eff, dn.max_gt, &dn.gt_counts, Device::Cpu).unwrap();
    assert_eq!(full_mask.dims(), [2, 1, t_tot, t_tot]);
    let mv = f32v(&full_mask);
    for (bi, &n_gt) in dn.gt_counts.iter().enumerate() {
        let base_off = bi * t_tot * t_tot;
        for i in 0..t_tot {
            for j in 0..t_tot {
                let want = if i < k_match {
                    if j < k_match { 0.0 } else { CDN_ATTN_MASK_VALUE }
                } else if j < k_match {
                    CDN_ATTN_MASK_VALUE
                } else {
                    let gi = (i - k_match) / dn.group_size;
                    let gj = (j - k_match) / dn.group_size;
                    let si = (i - k_match) % dn.group_size;
                    let sj = (j - k_match) % dn.group_size;
                    let ai = (si % dn.max_gt) < n_gt;
                    let aj = (sj % dn.max_gt) < n_gt;
                    if ai {
                        if gi == gj && aj { 0.0 } else { CDN_ATTN_MASK_VALUE }
                    } else if i == j {
                        0.0
                    } else {
                        CDN_ATTN_MASK_VALUE
                    }
                };
                assert_eq!(mv[base_off + i * t_tot + j], want, "mask mismatch b={bi} i={i} j={j}");
            }
        }
    }

    // Compare joint [B, K+N_dn, d_q] masked SparseRefineLayer against factored matching + grouped DN.
    let anchors_tbl = sp.cached_anchors(Device::Cpu, level_hw).unwrap();
    let idx_u32 = Tensor::from_vec((0..2).flat_map(|_| 0u32..16).collect(), [2, k_match]).unwrap();
    let idx_box = idx_u32.unsqueeze(1).unwrap().broadcast_to([2, 16, k_match]).unwrap().contiguous().unwrap();
    let match_boxes = decode_topk_boxes(
        &box_raw.gather(2, &idx_box).unwrap(),
        &anchors_tbl,
        &idx_u32,
        &bins,
        4,
        0,
        32.0,
        32.0,
    )
    .unwrap();
    let p3_c = super::conv_f32(&sp.proj_p3, &p3).unwrap();
    let p4_c = super::conv_f32(&sp.proj_p4, &p4).unwrap();
    let p5_c = super::conv_f32(&sp.proj_p5, &p5).unwrap();
    let build_q = |boxes: &super::sample::TopkBoxes, mc: &Tensor, io: &Tensor, k: usize| {
        let (px, py) = canonical_9pt_coords(boxes).unwrap();
        let s3 = sample_9pt_level(&p3_c, &px, &py, 8, k).unwrap();
        let s4 = sample_9pt_level(&p4_c, &px, &py, 16, k).unwrap();
        let s5 = sample_9pt_level(&p5_c, &px, &py, 32, k).unwrap();
        let g = box_geometry_embedding(boxes, mc, io, 32.0, 32.0).unwrap();
        lin_f32(&sp.query_proj, &Tensor::cat(&[&s3, &s4, &s5, &g], 2).unwrap()).unwrap()
    };
    let q_m = build_q(&match_boxes, &Tensor::zeros([2, k_match]), &Tensor::zeros([2, k_match]), k_match);
    let q_d = build_q(&dn.sampling_boxes, &dn.dn_max_cls, &dn.dn_iou_base, dn.n_dn);
    let joint_boxes = super::sample::TopkBoxes {
        x1: Tensor::cat(&[&match_boxes.x1, &dn.sampling_boxes.x1], 1).unwrap(),
        y1: Tensor::cat(&[&match_boxes.y1, &dn.sampling_boxes.y1], 1).unwrap(),
        x2: Tensor::cat(&[&match_boxes.x2, &dn.sampling_boxes.x2], 1).unwrap(),
        y2: Tensor::cat(&[&match_boxes.y2, &dn.sampling_boxes.y2], 1).unwrap(),
        cx: Tensor::cat(&[&match_boxes.cx, &dn.sampling_boxes.cx], 1).unwrap(),
        cy: Tensor::cat(&[&match_boxes.cy, &dn.sampling_boxes.cy], 1).unwrap(),
        bw: Tensor::cat(&[&match_boxes.bw, &dn.sampling_boxes.bw], 1).unwrap(),
        bh: Tensor::cat(&[&match_boxes.bh, &dn.sampling_boxes.bh], 1).unwrap(),
    };
    let blk = &sp.layers.items()[0];
    let q_joint_in = Tensor::cat(&[&q_m, &q_d], 1).unwrap().detach().requires_grad_();
    let geo_joint = pairwise_box_relations(&joint_boxes).unwrap();
    let out_joint = blk.forward_with_geo_and_mask(&q_joint_in, &geo_joint, Some(&full_mask)).unwrap();

    let q_m_l = q_m.detach().requires_grad_();
    let q_d_l = q_d.detach().requires_grad_();
    let out_m_fac = blk.forward_with_geo(&q_m_l, &pairwise_box_relations(&match_boxes).unwrap()).unwrap();
    let out_d_fac = blk
        .forward_with_geo_and_mask(
            &q_d_l.reshape([2 * dn.g_eff, dn.group_size, sp.d_q]).unwrap(),
            &pairwise_box_relations(&dn.grouped_boxes).unwrap(),
            dn.group_mask.as_ref(),
        )
        .unwrap()
        .reshape([2, dn.n_dn, sp.d_q])
        .unwrap();
    let out_fac = Tensor::cat(&[&out_m_fac, &out_d_fac], 1).unwrap();
    assert_tensors_close(&out_fac, &out_joint, 1e-5, "factored vs joint block-diagonal fwd");

    let w_g = Tensor::randn([2, t_tot, sp.d_q], 0.0, 0.5, &mut rng);
    let g_joint = out_joint.mul(&w_g).unwrap().sum_all().unwrap().backward().unwrap();
    let g_fac = out_fac.mul(&w_g).unwrap().sum_all().unwrap().backward().unwrap();
    assert_tensors_close(
        &Tensor::cat(&[g_fac.get(&q_m_l).unwrap(), g_fac.get(&q_d_l).unwrap()], 1).unwrap(),
        g_joint.get(&q_joint_in).unwrap(),
        1e-5,
        "factored vs joint block-diagonal input grad",
    );
    assert_tensors_close(
        g_fac.get(&blk.qkv.weight).unwrap(),
        g_joint.get(&blk.qkv.weight).unwrap(),
        1e-5,
        "factored vs joint block-diagonal qkv grad",
    );
}

#[test]
fn cdn_and_aux_layer_finite_difference_grad_checks() {
    let mut rng = Rng::seed(4242);
    let sp = small_refiner(2, 4, 3, true, &mut rng);
    let ([p3, p4, p5], box_raw, cls_raw, iou_raw) = small_inputs(2, 4, 3, &mut rng);
    let targets = sample_targets_32();
    let loss_cfg = LossConfig { reg_max: 4, ..LossConfig::default() };

    // 1. Finite-difference grad check on CDN loss w.r.t. [p3, p4, p5] (PlainBce, iou_loss_gain=0 so
    //    all terms are strictly smooth with zero stop-grad target drift).
    grad_check_with(
        |v| {
            let ctx = SparseTrainContext {
                want_aux_layers: false,
                cdn: Some(SparseCdnInput {
                    targets: &targets,
                    cdn_cfg: CdnConfig::with_groups(2),
                    loss_cfg: &loss_cfg,
                    iou_loss_gain: 0.0,
                    cdn_gain: 0.75,
                    seed: 55,
                }),
            };
            let out = sp
                .refine_with_train_inner(
                    [&v[0], &v[1], &v[2]],
                    &box_raw,
                    &cls_raw,
                    Some(&iou_raw),
                    32,
                    32,
                    Some(&ctx),
                )
                .map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
            Ok(out.train.cdn_loss.unwrap())
        },
        &[p3.clone(), p4.clone(), p5.clone()],
        &GradCheck { eps: 5e-3, atol: 4e-3, rtol: 3e-2, max_checks: 30, seed: 7 },
    )
    .unwrap();

    // Every SparseQueryRefiner parameter receives finite non-zero gradients from CDN loss alone
    // across all 4 ClsLossKind modes (PlainBce, MAL, VFL, QFL).
    for (tag, cfg_c) in [
        ("bce", loss_cfg),
        ("mal", LossConfig { mal_gamma: 1.5, ..loss_cfg }),
        ("vfl", LossConfig { cls_loss: ClsLossKind::Vfl, ..loss_cfg }),
        ("qfl", LossConfig { cls_loss: ClsLossKind::Qfl, ..loss_cfg }),
    ] {
        let ctx = SparseTrainContext {
            want_aux_layers: false,
            cdn: Some(SparseCdnInput {
                targets: &targets,
                cdn_cfg: CdnConfig::with_groups(2),
                loss_cfg: &cfg_c,
                iou_loss_gain: 1.0,
                cdn_gain: 0.8,
                seed: 55,
            }),
        };
        let out = sp
            .refine_with_train([&p3, &p4, &p5], &box_raw, &cls_raw, Some(&iou_raw), 32, 32, Some(&ctx))
            .unwrap();
        let l = out.train.cdn_loss.unwrap();
        assert!(l.item::<f32>().unwrap().is_finite(), "{tag}: non-finite CDN loss");
        let grads = l.backward().unwrap();
        assert_all_params_finite_nonzero(&sp, &grads, 1e-8);
    }

    // 2. Finite-difference grad check on intermediate-layer auxiliary outputs (x_1 for L=2).
    let wb = Tensor::randn([2, 16, 21], 0.0, 0.3, &mut rng);
    let wc = Tensor::randn([2, 3, 21], 0.0, 0.3, &mut rng);
    let wi = Tensor::randn([2, 1, 21], 0.0, 0.3, &mut rng);
    let aux_inputs =
        vec![p3.clone(), p4.clone(), p5.clone(), box_raw.clone(), cls_raw.clone(), iou_raw.clone()];
    grad_check_with(
        |v| {
            let ctx = SparseTrainContext { want_aux_layers: true, cdn: None };
            let out = sp
                .refine_with_train_inner([&v[0], &v[1], &v[2]], &v[3], &v[4], Some(&v[5]), 32, 32, Some(&ctx))
                .map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
            let (ab, ac, ai) = &out.train.aux_layers[0];
            let lb = ab.mul(&wb)?.mean_all()?;
            let lc = ac.mul(&wc)?.mean_all()?;
            let li = ai.as_ref().unwrap().mul(&wi)?.mean_all()?;
            lb.add(&lc)?.add(&li)
        },
        &aux_inputs,
        &GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2.5e-2, max_checks: 30, seed: 9 },
    )
    .unwrap();

    // Direct aux_layers[0] backward updates layer0 while leaving layer1 untouched (zero grad).
    let ctx_aux = SparseTrainContext { want_aux_layers: true, cdn: None };
    let out_aux = sp
        .refine_with_train([&p3, &p4, &p5], &box_raw, &cls_raw, Some(&iou_raw), 32, 32, Some(&ctx_aux))
        .unwrap();
    assert_eq!(out_aux.train.aux_layers.len(), 1);
    let (ab, ac, ai) = &out_aux.train.aux_layers[0];
    let g_aux = ab
        .mul(&wb)
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&ac.mul(&wc).unwrap().mean_all().unwrap())
        .unwrap()
        .add(&ai.as_ref().unwrap().mul(&wi).unwrap().mean_all().unwrap())
        .unwrap()
        .backward()
        .unwrap();
    assert_all_params_finite_nonzero(&sp.layers.items()[0], &g_aux, 1e-8);
    assert!(g_aux.get(&sp.layers.items()[1].qkv.weight).is_none(), "layer1 must not get layer0 aux grad");
}

#[test]
fn cdn_empty_variable_dense_gt_dfl_margin_and_zero_layers() {
    let mut rng = Rng::seed(9001);
    let sp = small_refiner(2, 4, 3, true, &mut rng).with_dfl_margin(2);
    let ([p3, p4, p5], box_raw, cls_raw, iou_raw) = small_inputs(3, 4, 3, &mut rng);
    let loss_cfg = LossConfig {
        reg_max: 4,
        pseudo_weight_gamma: 1.5,
        pseudo_ignore_below: 0.3,
        ..LossConfig::default()
    };

    // 1. All-empty GT batch -> graph-connected 0.0 scalar loss, finite zero grads, no NaNs.
    let empty_targets = vec![ImageTargets::default(); 3];
    let p3_l = p3.detach().requires_grad_();
    let ctx_empty = SparseTrainContext {
        want_aux_layers: true,
        cdn: Some(SparseCdnInput {
            targets: &empty_targets,
            cdn_cfg: CdnConfig::with_groups(3),
            loss_cfg: &loss_cfg,
            iou_loss_gain: 1.0,
            cdn_gain: 1.0,
            seed: 1,
        }),
    };
    let out_e = sp
        .refine_with_train([&p3_l, &p4, &p5], &box_raw, &cls_raw, Some(&iou_raw), 32, 32, Some(&ctx_empty))
        .unwrap();
    let l_e = out_e.train.cdn_loss.unwrap();
    assert_eq!(l_e.item::<f32>().unwrap(), 0.0);
    let g_e = l_e.backward().unwrap();
    assert!(f32v(g_e.get(&p3_l).unwrap()).iter().all(|&v| v == 0.0));

    // 2. Mixed batch: image 0 has 60 boxes (> SPARSE_CDN_MAX_QUERIES/2 = 50 -> capped!),
    //    image 1 has 0 boxes, image 2 has 1 active + 1 pseudo-ignored box.
    let dense_boxes: Vec<Xyxy> = (0..60)
        .map(|i| {
            let x = (i % 10) as f32 * 2.5 + 1.0;
            let y = (i / 10) as f32 * 4.0 + 1.0;
            Xyxy::new(x, y, (x + 5.0).min(31.0), (y + 5.0).min(31.0))
        })
        .collect();
    let mixed = vec![
        ImageTargets { boxes: dense_boxes, labels: (0..60).map(|i| (i % 3) as u32).collect(), weights: None },
        ImageTargets::default(),
        ImageTargets {
            boxes: vec![Xyxy::new(4.0, 4.0, 20.0, 20.0), Xyxy::new(10.0, 10.0, 26.0, 26.0)],
            labels: vec![1, 2],
            weights: Some(vec![0.8, 0.1]), // second box ignored (< 0.3)
        },
    ];
    let cdn_in = SparseCdnInput {
        targets: &mixed,
        cdn_cfg: CdnConfig::with_groups(5),
        loss_cfg: &loss_cfg,
        iou_loss_gain: 1.0,
        cdn_gain: 1.0,
        seed: 2,
    };
    let dn = prepare_dn_batch(
        &sp,
        &cdn_in,
        [(4, 4), (2, 2), (1, 1)],
        32.0,
        32.0,
        &sp.bins_on(Device::Cpu).unwrap(),
        Device::Cpu,
    )
    .unwrap()
    .unwrap();
    assert_eq!(dn.max_gt, SPARSE_CDN_MAX_QUERIES / 2);
    assert!(dn.n_dn <= SPARSE_CDN_MAX_QUERIES);
    assert_eq!(dn.gt_counts, vec![50, 0, 1]);

    let ctx_mixed = SparseTrainContext { want_aux_layers: false, cdn: Some(cdn_in) };
    let out_m = sp
        .refine_with_train([&p3, &p4, &p5], &box_raw, &cls_raw, Some(&iou_raw), 32, 32, Some(&ctx_mixed))
        .unwrap();
    let l_m = out_m.train.cdn_loss.unwrap();
    assert!(l_m.item::<f32>().unwrap().is_finite() && l_m.item::<f32>().unwrap() > 0.0);
    let g_m = l_m.backward().unwrap();
    assert_all_params_finite_nonzero(&sp, &g_m, 1e-8);

    // 3. sparse_refine_layers == 0 still runs CDN cleanly; sparse_refine_layers == 1 emits 0 aux layers.
    let sp0 = small_refiner(0, 4, 3, false, &mut rng);
    let ctx0 = SparseTrainContext {
        want_aux_layers: true,
        cdn: Some(SparseCdnInput {
            targets: &mixed[..2],
            cdn_cfg: CdnConfig::with_groups(2),
            loss_cfg: &loss_cfg,
            iou_loss_gain: 0.0,
            cdn_gain: 0.5,
            seed: 3,
        }),
    };
    let ([p3_2, p4_2, p5_2], b2, c2, _) = small_inputs(2, 4, 3, &mut rng);
    let out0 = sp0.refine_with_train([&p3_2, &p4_2, &p5_2], &b2, &c2, None, 32, 32, Some(&ctx0)).unwrap();
    assert!(out0.train.aux_layers.is_empty());
    let l0 = out0.train.cdn_loss.unwrap();
    assert!(l0.item::<f32>().unwrap().is_finite());
    assert_all_params_finite_nonzero(&sp0, &l0.backward().unwrap(), 1e-8);

    // 4. Direct SparseQueryRefiner::refine_with_train enforces no_grad(), validates targets.len() == B,
    //    and FoloV2Model skips both aux_layers and CDN in eval mode or no_grad.
    {
        let _ng = no_grad();
        let ref_out = sp.refine([&p3, &p4, &p5], &box_raw, &cls_raw, Some(&iou_raw), 32, 32).unwrap();
        let ng_out = sp
            .refine_with_train([&p3, &p4, &p5], &box_raw, &cls_raw, Some(&iou_raw), 32, 32, Some(&ctx_empty))
            .unwrap();
        assert!(ng_out.train.aux_layers.is_empty() && ng_out.train.cdn_loss.is_none());
        assert_eq!(f32v(&ng_out.box_raw), f32v(&ref_out.0));
        assert_eq!(f32v(&ng_out.cls_raw), f32v(&ref_out.1));
    }
    for bad_tgts in [&[][..], &mixed[..1]] {
        let bad_ctx = SparseTrainContext {
            want_aux_layers: false,
            cdn: Some(SparseCdnInput {
                targets: bad_tgts,
                cdn_cfg: CdnConfig::with_groups(2),
                loss_cfg: &loss_cfg,
                iou_loss_gain: 0.0,
                cdn_gain: 1.0,
                seed: 4,
            }),
        };
        assert!(
            sp.refine_with_train([&p3, &p4, &p5], &box_raw, &cls_raw, Some(&iou_raw), 32, 32, Some(&bad_ctx))
                .is_err(),
            "targets len {} != B=3 must error",
            bad_tgts.len()
        );
    }

    let v2_cfg = FoloV2Config::new("n", 3).unwrap().with_sparse_refine_k(16).with_sparse_refine_layers(2);
    let m = FoloV2Model::with_rng(v2_cfg, &mut Rng::seed(19)).unwrap();
    let img = Tensor::rand_uniform([3, 3, 64, 64], 0.0, 1.0, &mut rng);
    {
        let _ng = no_grad();
        let pass_ng = m.forward_sparse_train(&img, false, false, false, &ctx_empty).unwrap();
        assert!(pass_ng.sparse.aux_layers.is_empty() && pass_ng.sparse.cdn_loss.is_none());
    }
    m.eval();
    let pass_ev = m.forward_sparse_train(&img, false, false, false, &ctx_empty).unwrap();
    assert!(pass_ev.sparse.aux_layers.is_empty() && pass_ev.sparse.cdn_loss.is_none());

    // 5. Zero-weight pseudo-boxes (pseudo_ignore_below = 0, gamma > 0): all-zero -> zero loss,
    //    mixed -> bit-identical to omitting zero-weight boxes, and zero-weight boxes never displace
    //    valid GTs at the 50-GT cap.
    let pw_cfg = LossConfig {
        reg_max: 4,
        pseudo_weight_gamma: 1.5,
        pseudo_ignore_below: 0.0,
        ..LossConfig::default()
    };
    let all_zero_w = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(4.0, 4.0, 18.0, 18.0)],
            labels: vec![0],
            weights: Some(vec![0.0]),
        },
        ImageTargets {
            boxes: vec![Xyxy::new(6.0, 6.0, 22.0, 22.0)],
            labels: vec![1],
            weights: Some(vec![-0.5]),
        },
    ];
    let ctx_zw = SparseTrainContext {
        want_aux_layers: false,
        cdn: Some(SparseCdnInput {
            targets: &all_zero_w,
            cdn_cfg: CdnConfig::with_groups(2),
            loss_cfg: &pw_cfg,
            iou_loss_gain: 0.0,
            cdn_gain: 1.0,
            seed: 12,
        }),
    };
    let p3_2l = p3_2.detach().requires_grad_();
    let l_zw = sp
        .refine_with_train([&p3_2l, &p4_2, &p5_2], &b2, &c2, None, 32, 32, Some(&ctx_zw))
        .unwrap()
        .train
        .cdn_loss
        .unwrap();
    assert_eq!(l_zw.item::<f32>().unwrap(), 0.0);
    assert!(f32v(l_zw.backward().unwrap().get(&p3_2l).unwrap()).iter().all(|&v| v == 0.0));

    let mixed_zw = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(2.0, 2.0, 14.0, 14.0), Xyxy::new(8.0, 8.0, 24.0, 24.0)],
            labels: vec![0, 2],
            weights: Some(vec![0.0, 0.7]),
        },
        ImageTargets::default(),
    ];
    let clean_pos = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(8.0, 8.0, 24.0, 24.0)],
            labels: vec![2],
            weights: Some(vec![0.7]),
        },
        ImageTargets::default(),
    ];
    let eval_cdn_pair = |tgts: &[ImageTargets]| {
        let ctx_p = SparseTrainContext {
            want_aux_layers: false,
            cdn: Some(SparseCdnInput {
                targets: tgts,
                cdn_cfg: CdnConfig::with_groups(2),
                loss_cfg: &pw_cfg,
                iou_loss_gain: 0.0,
                cdn_gain: 1.0,
                seed: 13,
            }),
        };
        let l = sp
            .refine_with_train([&p3_2, &p4_2, &p5_2], &b2, &c2, None, 32, 32, Some(&ctx_p))
            .unwrap()
            .train
            .cdn_loss
            .unwrap();
        let g = l.backward().unwrap();
        (l.item::<f32>().unwrap(), f32v(g.get(&sp.delta_cls.weight).unwrap()))
    };
    assert_eq!(eval_cdn_pair(&mixed_zw), eval_cdn_pair(&clean_pos));

    let cap = SPARSE_CDN_MAX_QUERIES / 2;
    let mut cap_boxes = vec![Xyxy::new(1.0, 1.0, 6.0, 6.0); 10];
    let mut cap_weights = vec![0.0f32; 10];
    cap_boxes.extend((0..cap).map(|i| {
        let x = (i % 10) as f32 * 2.5 + 1.0;
        let y = (i / 10) as f32 * 4.0 + 1.0;
        Xyxy::new(x, y, (x + 5.0).min(31.0), (y + 5.0).min(31.0))
    }));
    cap_weights.extend(std::iter::repeat_n(0.9f32, cap));
    let cap_tgts =
        vec![ImageTargets { boxes: cap_boxes, labels: vec![0; 10 + cap], weights: Some(cap_weights) }];
    let dn_cap = prepare_dn_batch(
        &sp,
        &SparseCdnInput {
            targets: &cap_tgts,
            cdn_cfg: CdnConfig::with_groups(2),
            loss_cfg: &pw_cfg,
            iou_loss_gain: 0.0,
            cdn_gain: 1.0,
            seed: 14,
        },
        [(4, 4), (2, 2), (1, 1)],
        32.0,
        32.0,
        &sp.bins_on(Device::Cpu).unwrap(),
        Device::Cpu,
    )
    .unwrap()
    .unwrap();
    assert_eq!(dn_cap.gt_counts, vec![cap]);

    // 6. Noise-aware DFL headroom in select_anchor_for_box & single-class (nc == 1, cls_noise_prob = 1.0).
    let hw640 = [(80, 80), (40, 40), (20, 20)];
    assert_eq!(
        select_anchor_for_box(Xyxy::new(100.0, 100.0, 140.0, 140.0), hw640, [8, 16, 32], 16, 0, 0.5).2,
        8.0
    );
    // Medium noisy box (160 px wide -> max_d ~= 10.0 on P3, above 15*0.6=9.0) promotes to P4 (stride 16).
    assert_eq!(
        select_anchor_for_box(Xyxy::new(100.0, 100.0, 260.0, 260.0), hw640, [8, 16, 32], 16, 0, 0.5).2,
        16.0
    );
    assert_eq!(
        select_anchor_for_box(Xyxy::new(80.0, 80.0, 420.0, 420.0), hw640, [8, 16, 32], 16, 0, 0.5).2,
        32.0
    );

    let sp1 = small_refiner(2, 4, 1, false, &mut rng);
    let ([p3_1, p4_1, p5_1], b1, c1, _) = small_inputs(2, 4, 1, &mut rng);
    let t1 = vec![
        ImageTargets { boxes: vec![Xyxy::new(4.0, 4.0, 20.0, 20.0)], labels: vec![0], weights: None },
        ImageTargets { boxes: vec![Xyxy::new(8.0, 6.0, 26.0, 24.0)], labels: vec![0], weights: None },
    ];
    let ctx1 = SparseTrainContext {
        want_aux_layers: false,
        cdn: Some(SparseCdnInput {
            targets: &t1,
            cdn_cfg: CdnConfig { num_groups: 2, box_noise_scale: 0.5, cls_noise_prob: 1.0 },
            loss_cfg: &loss_cfg,
            iou_loss_gain: 0.0,
            cdn_gain: 1.0,
            seed: 15,
        }),
    };
    let l1 = sp1
        .refine_with_train([&p3_1, &p4_1, &p5_1], &b1, &c1, None, 32, 32, Some(&ctx1))
        .unwrap()
        .train
        .cdn_loss
        .unwrap();
    assert!(l1.item::<f32>().unwrap().is_finite() && l1.item::<f32>().unwrap() > 0.0);
    assert_all_params_finite_nonzero(&sp1, &l1.backward().unwrap(), 1e-8);
}

#[test]
fn cdn_and_aux_cpu_vs_gpu_f32_and_amp_parity() {
    let Some((dev, ctx)) = hardware_gpu() else { return };
    let mut rng = Rng::seed(3131);
    let cfg = FoloV2Config::new("n", 4)
        .unwrap()
        .with_iou_head(true)
        .with_sparse_refine_k(32)
        .with_sparse_refine_layers(2);
    let cpu = FoloV2Model::with_rng(cfg.clone(), &mut Rng::seed(17)).unwrap();
    randomize_sparse(cpu.head.sparse.as_ref().unwrap(), &mut rng);
    let mut gpu = FoloV2Model::with_rng(cfg, &mut Rng::seed(17)).unwrap();
    copy_matching_state(&cpu, &gpu);
    gpu.to_device(dev).unwrap();

    let x_cpu = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
    let x_gpu = x_cpu.to_device(dev).unwrap();
    let targets = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(6.0, 6.0, 34.0, 38.0), Xyxy::new(24.0, 20.0, 56.0, 54.0)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(10.0, 12.0, 48.0, 52.0)], labels: vec![1], weights: None },
    ];
    let loss_cfg = LossConfig { cls_loss: ClsLossKind::Vfl, ..LossConfig::default() };
    let sparse_ctx = SparseTrainContext {
        want_aux_layers: true,
        cdn: Some(SparseCdnInput {
            targets: &targets,
            cdn_cfg: CdnConfig::with_groups(3),
            loss_cfg: &loss_cfg,
            iou_loss_gain: 1.0,
            cdn_gain: 0.75,
            seed: 42,
        }),
    };

    cpu.train();
    gpu.train();
    let pass_c = cpu.forward_sparse_train(&x_cpu, false, false, false, &sparse_ctx).unwrap();
    let pass_g = gpu.forward_sparse_train(&x_gpu, false, false, false, &sparse_ctx).unwrap();
    assert_eq!(pass_c.sparse.aux_layers.len(), 1);
    assert_eq!(pass_g.sparse.aux_layers.len(), 1);
    assert_tensors_close(
        &pass_g.sparse.aux_layers[0].0,
        &pass_c.sparse.aux_layers[0].0,
        3e-3,
        "gpu f32 aux box",
    );
    assert_tensors_close(
        &pass_g.sparse.aux_layers[0].1,
        &pass_c.sparse.aux_layers[0].1,
        3e-3,
        "gpu f32 aux cls",
    );
    assert_tensors_close(
        pass_g.sparse.cdn_loss.as_ref().unwrap(),
        pass_c.sparse.cdn_loss.as_ref().unwrap(),
        3e-3,
        "gpu f32 cdn_loss",
    );

    let g_c = pass_c.sparse.cdn_loss.unwrap().backward().unwrap();
    let g_g = pass_g.sparse.cdn_loss.unwrap().backward().unwrap();
    let (sp_c, sp_g) = (cpu.head.sparse.as_ref().unwrap(), gpu.head.sparse.as_ref().unwrap());
    assert_all_params_finite_nonzero(sp_g, &g_g, 1e-10);
    assert_tensors_close(
        g_g.get(&sp_g.delta_box.weight).unwrap(),
        g_c.get(&sp_c.delta_box.weight).unwrap(),
        5e-3,
        "gpu f32 cdn delta_box grad",
    );

    if ctx.caps().shader_f16 {
        let pass_amp = folo_core::with_autocast(true, || {
            gpu.forward_sparse_train(&x_gpu, false, false, false, &sparse_ctx)
        })
        .unwrap();
        let cdn_amp = pass_amp.sparse.cdn_loss.unwrap();
        let amp_val = cdn_amp.item::<f32>().unwrap();
        let cpu_val = pass_c.sparse.aux_layers[0].0.dims(); // shape sanity
        assert_eq!(cpu_val, pass_amp.sparse.aux_layers[0].0.dims());
        assert!(amp_val.is_finite() && amp_val > 0.0, "gpu amp cdn_loss={amp_val}");
        let g_amp = cdn_amp.backward().unwrap();
        assert_all_params_finite_nonzero(sp_g, &g_amp, 1e-10);
    }
}

#[test]
fn cdn_layer_loss_fused_gpu_matches_unfused_ref_and_collapses_dispatches() {
    let Ok(ctx) = folo_gpu::GpuContext::new() else { return };
    if ctx.summary().device_type == "Cpu" || ctx.caps().max_storage_buffers < 8 {
        return;
    }
    let dev = Device::Gpu(23);
    folo_gpu::register(ctx.clone(), dev).unwrap();
    let mut rng = Rng::seed(2142);
    let sp_cpu = small_refiner(2, 8, 5, true, &mut rng).with_dfl_margin(1);
    let mut sp_gpu = small_refiner(2, 8, 5, true, &mut Rng::seed(2142)).with_dfl_margin(1);
    copy_matching_state(&sp_cpu, &sp_gpu);
    sp_gpu.to_device(dev).unwrap();

    let targets = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(4.0, 6.0, 26.0, 28.0), Xyxy::new(14.0, 10.0, 30.0, 29.0)],
            labels: vec![0, 4],
            weights: Some(vec![0.9, 0.6]),
        },
        ImageTargets { boxes: vec![Xyxy::new(5.0, 5.0, 22.0, 24.0)], labels: vec![2], weights: None },
    ];
    let bins_g = sp_gpu.bins_on(dev).unwrap();
    let bins_1d = bins_g.reshape([1, 1, sp_gpu.reg_max]).unwrap();

    for (tag, loss_cfg, need_boxes_grad) in [
        ("bce", LossConfig { reg_max: 8, pseudo_weight_gamma: 1.5, ..LossConfig::default() }, false),
        ("mal_iter", LossConfig { reg_max: 8, mal_gamma: 1.5, ..LossConfig::default() }, true),
        ("vfl", LossConfig { reg_max: 8, cls_loss: ClsLossKind::Vfl, ..LossConfig::default() }, false),
        (
            "qfl_iter",
            LossConfig { reg_max: 8, cls_loss: ClsLossKind::Qfl, qfl_beta: 1.5, ..LossConfig::default() },
            true,
        ),
    ] {
        let cdn_in = SparseCdnInput {
            targets: &targets,
            cdn_cfg: CdnConfig::with_groups(3),
            loss_cfg: &loss_cfg,
            iou_loss_gain: 0.75,
            cdn_gain: 1.0,
            seed: sparse_cdn_seed(42, 0, 3, 0),
        };
        let dn = prepare_dn_batch(&sp_gpu, &cdn_in, [(4, 4), (2, 2), (1, 1)], 32.0, 32.0, &bins_g, dev)
            .unwrap()
            .unwrap();
        let db_base =
            Tensor::rand_uniform(dn.dn_box_base.dims(), -0.5, 0.5, &mut rng).to_device(dev).unwrap();
        let dc_base =
            Tensor::rand_uniform(dn.dn_cls_base.dims(), -0.8, 0.8, &mut rng).to_device(dev).unwrap();
        let di_base = Tensor::rand_uniform([dn.b * dn.g_eff, dn.group_size, 1], -0.8, 0.8, &mut rng)
            .to_device(dev)
            .unwrap();
        let bw = Tensor::rand_uniform([dn.b * dn.n_dn], -0.2, 0.2, &mut rng).to_device(dev).unwrap();

        let (db_f, dc_f, di_f) = (
            db_base.detach().requires_grad_(),
            dc_base.detach().requires_grad_(),
            di_base.detach().requires_grad_(),
        );
        ctx.trace_begin();
        let (lf, (fx1, fy1, fx2, fy2)) = cdn_layer_loss(
            &dn,
            &db_f,
            &dc_f,
            Some(&di_f),
            &bins_1d,
            sp_gpu.reg_max,
            sp_gpu.dfl_margin,
            32.0,
            32.0,
            &loss_cfg,
            0.75,
            need_boxes_grad,
        )
        .unwrap();
        let fused_ops = ctx.trace_end();
        assert!(fused_ops.len() <= 5, "{tag}: expected <= 5 fused fwd dispatches, got {}", fused_ops.len());

        let (db_r, dc_r, di_r) = (
            db_base.detach().requires_grad_(),
            dc_base.detach().requires_grad_(),
            di_base.detach().requires_grad_(),
        );
        ctx.trace_begin();
        let (lr, (rx1, ry1, rx2, ry2)) = cdn_layer_loss_ref(
            &dn,
            &db_r,
            &dc_r,
            Some(&di_r),
            &bins_1d,
            sp_gpu.reg_max,
            sp_gpu.dfl_margin,
            32.0,
            32.0,
            &loss_cfg,
            0.75,
        )
        .unwrap();
        let ref_ops = ctx.trace_end();
        assert!(ref_ops.len() >= 100, "{tag}: expected >= 100 ref fwd dispatches, got {}", ref_ops.len());

        assert_tensors_close(&lf, &lr, 2e-3, &format!("{tag} loss"));
        for (k, (a, b)) in [(&fx1, &rx1), (&fy1, &ry1), (&fx2, &rx2), (&fy2, &ry2)].into_iter().enumerate() {
            assert_tensors_close(a, b, 1e-4, &format!("{tag} box[{k}]"));
        }

        let obj_f = if need_boxes_grad {
            lf.add(
                &fx1.add(&fy1)
                    .unwrap()
                    .add(&fx2)
                    .unwrap()
                    .add(&fy2)
                    .unwrap()
                    .mul(&bw)
                    .unwrap()
                    .sum_all()
                    .unwrap(),
            )
            .unwrap()
        } else {
            lf
        };
        let obj_r = if need_boxes_grad {
            lr.add(
                &rx1.add(&ry1)
                    .unwrap()
                    .add(&rx2)
                    .unwrap()
                    .add(&ry2)
                    .unwrap()
                    .mul(&bw)
                    .unwrap()
                    .sum_all()
                    .unwrap(),
            )
            .unwrap()
        } else {
            lr
        };
        let (gf, gr) = (obj_f.backward().unwrap(), obj_r.backward().unwrap());
        assert_tensors_close(gf.get(&db_f).unwrap(), gr.get(&db_r).unwrap(), 5e-4, &format!("{tag} d_box"));
        assert_tensors_close(gf.get(&dc_f).unwrap(), gr.get(&dc_r).unwrap(), 5e-4, &format!("{tag} d_cls"));
        assert_tensors_close(gf.get(&di_f).unwrap(), gr.get(&di_r).unwrap(), 5e-4, &format!("{tag} d_iou"));
    }
    assert!(ctx.kernels_without_registry().is_empty());
}
