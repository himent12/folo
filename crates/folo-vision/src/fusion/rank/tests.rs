use super::*;
use crate::fusion::{BoxFusion, ScoreRule, dfl_loop_scores, dfl_rank_scores};
use crate::nms::{Candidate, DflInputs, NmsConfig, nms_candidates_with_inputs};

fn rect(x: f32) -> Xyxy {
    Xyxy::new(x, 0., x + 32., 24.)
}

#[test]
fn serialization_and_required_metadata() {
    let s = ScoreRule::DflRank;
    assert_eq!(s.as_str(), "dfl-rank");
    assert_eq!(serde_json::to_string(&s).unwrap(), r#""dfl-rank""#);
    assert_eq!(serde_json::from_str::<ScoreRule>(r#""dfl-rank""#).unwrap(), s);
    assert!(s.is_calibrated() && s.wants_dfl_entropy() && s.wants_strides() && !s.wants_bin_precisions());
}

#[test]
fn top_senders_match_a_stable_sort_at_ties_and_skip_invalid_boxes() {
    let mut boxes = [rect(0.); 137];
    let mut p = std::array::from_fn::<_, 137, _>(|i| ((i * 7) % 9) as f32 * 0.1);
    p[2] = f32::NAN;
    p[3] = FLOOR;
    p[4] = 1.;
    boxes[5] = rect(f32::NAN);
    boxes[6] = Xyxy::new(2., 0., 2., 1.);
    let kept: [usize; 137] = std::array::from_fn(|i| i);
    let classes = [0u32; 137];
    for n in [0, 1, 23, 24, 25, 137] {
        let got = Sources::select(&boxes[..n], &p[..n], &kept[..n], &classes);
        let mut want: Vec<_> = (0..n).filter(|&i| p[i] > FLOOR && i != 5 && i != 6).collect();
        want.sort_by(|&i, &j| p[j].total_cmp(&p[i]));
        want.truncate(SENDERS);
        assert_eq!(&got.slot[..got.count], want.as_slice());
    }
}

#[test]
fn missing_fields_and_malformed_cluster_data_preserve_loop_scores() {
    let boxes = [rect(0.), rect(8.), rect(1.)];
    let scores = [0.85, 0.7, 0.4];
    let classes = [1, 1, 1];
    let kept = [0, 1];
    let fused = [rect(0.2), rect(8.)];
    let e = |i: usize| [0.6, 0.9, 1.1][i];
    let st = |i: usize| [8., 8., 16.][i];
    let compare = |h: Option<&dyn Fn(usize) -> f32>, s: Option<&dyn Fn(usize) -> f32>| {
        let a = dfl_loop_scores(&kept, &boxes, &fused, &scores, &classes, None, 0.78, h, s);
        let b = dfl_rank_scores(&kept, &boxes, &fused, &scores, &classes, None, 0.78, h, s);
        (a, b)
    };
    for (a, b) in [compare(None, None), compare(None, Some(&st)), compare(Some(&e), None)] {
        assert_eq!(a, b);
    }
    let (a, b) = compare(Some(&e), Some(&st));
    assert_ne!(a, b);
    for (a, b) in [
        compare(Some(&|i| if i == 2 { f32::INFINITY } else { e(i) }), Some(&st)),
        compare(Some(&e), Some(&|i| if i == 2 { 0. } else { st(i) })),
    ] {
        assert_eq!(a[0], b[0]);
        assert!(b.iter().all(|q| q.is_finite()));
    }
}

#[test]
fn ambiguity_and_shape_evidence_read_only_frozen_senders() {
    let boxes = [rect(0.), rect(0.), rect(120.), rect(280.)];
    let classes = [0, 1, 0, 2];
    let kept = [0, 1, 2, 3];
    let scores = [0.8, 0.65, 0.9, 0.7];
    let members = Members::new(&kept, &classes, false, &[0, 1, 2, 3]);
    let input = RankInput {
        kept: &kept,
        boxes: &boxes,
        fused: &boxes,
        scores: &scores,
        classes: &classes,
        members: &members,
        entropy: &|_| 0.9,
        stride: &|_| 8.,
    };
    let p = [0.5, 0.5, 0.7, 0.9];
    let senders = Sources::select(&boxes, &p, &kept, &classes);
    let x = input.neighbors(0, p[0], &senders).unwrap();
    assert_eq!(x[0], 0.7); // separate same-class shape
    assert_eq!(x[3], 0.5f32.ln_1p()); // one overlapping different-class prediction
    assert_eq!(x[8], 0.5);
    assert_eq!(input.neighbors(3, p[3], &senders), Some([0.; 10]));
    let expected = std::array::from_fn(|i| readout(input.features(i, p[i], &senders).unwrap()));
    let mut refined = p;
    input.refine(&mut refined);
    assert_eq!(refined, expected);
    assert_ne!(refined, p);
}

#[test]
fn bounded_logit_update_fades_for_weak_detections() {
    let boxes = [rect(0.); 7];
    let classes = [0; 7];
    let kept = [0, 1, 2, 3, 4, 5, 6];
    let scores = [0.9; 7];
    let members = Members::new(&kept, &classes, false, &[0, 1, 2, 3, 4, 5, 6]);
    let input = RankInput {
        kept: &kept,
        boxes: &boxes,
        fused: &boxes,
        scores: &scores,
        classes: &classes,
        members: &members,
        entropy: &|_| 1e18,
        stride: &|_| 8.,
    };
    let p = [0., FLOOR, 0.003, 0.006, FULL, 0.8, 1.];
    let mut refined = p;
    input.refine(&mut refined);
    for (before, after) in p.into_iter().zip(refined) {
        assert!((0.0..=1.).contains(&after));
        if before <= FLOOR || before == 1. {
            assert_eq!(before, after);
        } else {
            let fade = ((before - FLOOR) / (FULL - FLOOR)).min(1.);
            let logit = |p: f32| (p / (1. - p)).ln();
            assert!((logit(before) - logit(after)).abs() <= BOUND * fade + 1e-5);
        }
    }
}

#[test]
fn near_certain_cluster_updates_the_unclipped_loop_logit() {
    let boxes = [rect(0.); 80];
    let scores = [1.; 80];
    let classes = [0; 80];
    let h: Option<&dyn Fn(usize) -> f32> = Some(&|_| 0.);
    let st: Option<&dyn Fn(usize) -> f32> = Some(&|_| 8.);
    let p = dfl_loop_scores(&[0], &boxes, &boxes[..1], &scores, &classes, None, 0.78, h, st)[0];
    let q = dfl_rank_scores(&[0], &boxes, &boxes[..1], &scores, &classes, None, 0.78, h, st)[0];
    assert!(p > FEATURE_CEILING && p < 1. && q < p, "{p} -> {q}");
    let odds = |x: f32| f64::from(x) / (1. - f64::from(x));
    assert!((odds(q) / odds(p)).ln().abs() <= f64::from(BOUND));
}

#[test]
fn overflow_in_relative_distance_preserves_the_loop_score() {
    let boxes = [Xyxy::new(-1e19, 0., 0., 1e19), Xyxy::new(0., 0., 1e19, 1e19)];
    let members = Members::new(&[0, 1], &[0, 0], false, &[0, 1]);
    let input = RankInput {
        kept: &[0, 1],
        boxes: &boxes,
        fused: &boxes,
        scores: &[0.8, 0.7],
        classes: &[0, 0],
        members: &members,
        entropy: &|_| 0.7,
        stride: &|_| 8.,
    };
    let mut p = [0.8, 0.7];
    assert!(input.neighbors(0, p[0], &Sources::select(&boxes, &p, &[0, 1], &[0, 0])).is_none());
    input.refine(&mut p);
    assert_eq!(p, [0.8, 0.7]);
}

#[test]
fn nms_keeps_sebf_geometry_and_uses_raw_members_after_fusion() {
    let boxes = [rect(0.), rect(1.), rect(8.), rect(0.)];
    let scores = [0.91, 0.68, 0.73, 0.53];
    let classes = [2, 2, 2, 5];
    let entropy = [0.5, 1.1, 0.6, 1.];
    let strides = [8., 16., 8., 8.];
    let candidates = [0, 1, 2, 3].map(|i| Candidate {
        anchor: i as u32,
        class: classes[i],
        score: scores[i],
        bbox: boxes[i],
    });
    let run = |score| {
        let cfg = NmsConfig { conf: 0., iou: 0.78, fusion: BoxFusion::Sebf, score, ..Default::default() };
        let dfl = DflInputs { entropy: Some(&entropy), strides: Some(&strides), ..Default::default() };
        nms_candidates_with_inputs(&candidates, dfl, &cfg)
    };
    let original = run(ScoreRule::None);
    assert_eq!(original.len(), 3);
    assert_ne!(original[0].bbox, boxes[0]);
    let fused: Vec<_> = original.iter().map(|d| d.bbox).collect();
    let expected = dfl_rank_scores(
        &[0, 2, 3],
        &boxes,
        &fused,
        &scores,
        &classes,
        Some(&[0, 0, 1, 2]),
        0.78,
        Some(&|i| entropy[i]),
        Some(&|i| strides[i]),
    );
    let ranked = run(ScoreRule::DflRank);
    assert_eq!(ranked.len(), 3);
    assert!(ranked.windows(2).all(|w| w[0].score >= w[1].score));
    for (d, p) in original.iter().zip(expected) {
        assert!(ranked.iter().any(|r| r.class == d.class && r.bbox == d.bbox && r.score == p));
    }
}

#[test]
fn readout_simd_and_fused_sebf_dfl_rank_match_reference_on_dense_80_class_scene() {
    use crate::fusion::{fuse_boxes_sebf, fuse_sebf_and_dfl_rank};

    // 1. Verify AVX2+FMA readout matches scalar reference within 1e-6.
    let mut seed = 0x5EED_FACEu64;
    let mut next_f32 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32) / ((1u32 << 24) as f32)
    };
    for _ in 0..200 {
        let mut f = [0f32; FEATURES];
        for v in &mut f {
            *v = (next_f32() * 2.0 - 1.0) * 4.0;
        }
        f[1] = next_f32().clamp(0.003, 0.999);
        f[2] = feature_logit(f[1]);
        let got = readout(f);
        let corr_scalar = readout_correction_scalar(&f);
        let fade = ((f[1] - FLOOR) / (FULL - FLOOR)).min(1.);
        let delta = fade * corr_scalar.clamp(-BOUND, BOUND);
        let base = if f[1] > FEATURE_CEILING { (f[1] / (1. - f[1])).ln() } else { f[2] };
        let want = branch_safe_sigmoid(f64::from(base + delta)) as f32;
        assert!((got - want).abs() < 1e-6, "readout {got} vs scalar {want}");
    }

    // 2. Dense stress test: 300 candidates across 80 classes (with overlapping clusters + cross-class rivals)
    // testing both default fusion_iou == ELC_IOU (0.75) and custom fusion_iou (0.80).
    let n = 300usize;
    let mut boxes = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut classes = Vec::with_capacity(n);
    let mut prec = Vec::with_capacity(n);
    let mut entropy = Vec::with_capacity(n);
    let mut strides = Vec::with_capacity(n);
    let mut cands = Vec::with_capacity(n);
    for i in 0..n {
        let group = i / 3;
        let cls = (group % 80) as u32;
        let bx = ((group * 37) % 520) as f32;
        let by = ((group * 53) % 520) as f32;
        let bw = 24.0 + ((group * 19) % 90) as f32;
        let bh = 20.0 + ((group * 29) % 85) as f32;
        let jx = (i % 3) as f32 * 1.4;
        let jy = (i % 3) as f32 * 0.9;
        let bb = Xyxy::new(bx + jx, by + jy, bx + bw + jx, by + bh + jy);
        let sc = (0.95 - (i % 3) as f32 * 0.14 - (group as f32) * 0.004).clamp(0.05, 0.99);
        boxes.push(bb);
        scores.push(sc);
        classes.push(cls);
        prec.push([
            1.0 + next_f32() * 4.0,
            1.0 + next_f32() * 4.0,
            1.0 + next_f32() * 4.0,
            1.0 + next_f32() * 4.0,
        ]);
        entropy.push(0.3 + next_f32() * 1.8);
        strides.push([8.0, 16.0, 32.0][i % 3]);
        cands.push(Candidate { anchor: i as u32, class: cls, score: sc, bbox: bb });
    }

    for fusion_iou in [0.75f32, 0.82f32] {
        let cfg_sebf = NmsConfig {
            conf: 0.01,
            iou: 0.78,
            fusion: BoxFusion::Sebf,
            fusion_iou,
            score: ScoreRule::None,
            ..Default::default()
        };
        let cfg_rank = NmsConfig { score: ScoreRule::DflRank, ..cfg_sebf.clone() };
        let dfl = DflInputs {
            precision: Some(&prec),
            entropy: Some(&entropy),
            strides: Some(&strides),
            ..Default::default()
        };
        let ranked_nms = nms_candidates_with_inputs(&cands, dfl, &cfg_rank);
        let kept = crate::nms::batched_nms(&boxes, &scores, &classes, 0.78, cfg_sebf.max_det, false);
        let owner =
            crate::fusion::resolve_owners("test", &kept, &boxes, &scores, &classes, false, None, 0.78, true);
        let (fused_fast, scores_fast) = fuse_sebf_and_dfl_rank(
            &kept,
            &boxes,
            &scores,
            &classes,
            fusion_iou,
            Some(&owner),
            0.78,
            Some(|i| prec[i]),
            Some(|i| entropy[i]),
            Some(|i| strides[i]),
        );
        let fused_ref = fuse_boxes_sebf(
            &kept,
            &boxes,
            &scores,
            &classes,
            false,
            fusion_iou,
            Some(&owner),
            0.78,
            Some(&|i| prec[i]),
        );
        let scores_ref = dfl_rank_scores(
            &kept,
            &boxes,
            &fused_ref,
            &scores,
            &classes,
            Some(&owner),
            0.78,
            Some(&|i| entropy[i]),
            Some(&|i| strides[i]),
        );
        assert_eq!(fused_fast, fused_ref, "fusion_iou={fusion_iou}");
        assert_eq!(scores_fast, scores_ref, "fusion_iou={fusion_iou}");

        // Compare against independent two-pass RankInput::refine reference too.
        let mut loop_scores = dfl_loop_scores(
            &kept,
            &boxes,
            &fused_ref,
            &scores,
            &classes,
            Some(&owner),
            0.78,
            Some(&|i| entropy[i]),
            Some(&|i| strides[i]),
        );
        let members = Members::new(&kept, &classes, false, &owner);
        RankInput {
            kept: &kept,
            boxes: &boxes,
            fused: &fused_ref,
            scores: &scores,
            classes: &classes,
            members: &members,
            entropy: &|i| entropy[i],
            stride: &|i| strides[i],
        }
        .refine(&mut loop_scores);
        assert_eq!(scores_fast, loop_scores, "single-pass must match two-pass RankInput");
        assert!(!ranked_nms.is_empty());
    }
}
