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
            None,
            None::<fn(usize) -> f32>,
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

/// Independent scalar neighbor reference matching the original `origin/main` arithmetic directly
/// (without delegating to `build_features()` or `neighbors_soa()`).
fn reference_neighbors(
    i: usize,
    p: f32,
    fused: &[Xyxy],
    kept: &[usize],
    classes: &[u32],
    senders: &[(usize, f32)],
) -> Option<[f32; 10]> {
    let b = &fused[i];
    let (w, h) = (b.width().max(1.), b.height().max(1.));
    let mut same = SameClass::default();
    let mut other = OtherClasses::default();
    for &(j, q) in senders {
        if i == j {
            continue;
        }
        let c = &fused[j];
        let d = overlap(b, b.area(), c).clamp(0., 1.);
        let d2 = d * d;
        let share = q / (p + q);
        if classes[kept[i]] == classes[kept[j]] {
            let (cw, ch) = (c.width().max(1.), c.height().max(1.));
            let dx = b.x1 + b.x2 - c.x1 - c.x2;
            let dy = b.y1 + b.y2 - c.y1 - c.y2;
            let dist2 = 0.25 * (dx * dx + dy * dy);
            let shape = ((cw / w).min(w / cw) * (ch / h).min(h / ch)).sqrt();
            let separated = q * (shape * (1. - 2. * d).max(0.).sqrt());
            let vote = (q / p).min(1.);
            same.similar = same.similar.max(separated);
            let local = separated / (1. + dist2 / (8. * (w * h + cw * ch)));
            if !local.is_finite() {
                return None;
            }
            same.local = same.local.max(local);
            same.overlap = same.overlap.max(d * vote);
            same.strength = same.strength.max(d * q.sqrt() * vote);
            same.mass += q * d2;
            same.competition += share * d2 * d2;
            same.rival = same.rival.max(d * share);
        } else if d > 0.2 {
            let pressure = d2 * d2 * share;
            other.competition += pressure;
            other.mass += q * d2;
            other.rival = other.rival.max(pressure);
        }
    }
    Some([
        same.similar,
        same.overlap,
        same.strength,
        other.competition.ln_1p(),
        other.mass.ln_1p(),
        same.local,
        same.mass.ln_1p(),
        same.competition.ln_1p(),
        other.rival,
        same.rival,
    ])
}

#[test]
fn neighbors_soa_matches_independent_scalar_reference_including_large_coordinates() {
    // Overlapping, disjoint, fractional-coordinate, and large-coordinate (`2e38`) boxes.
    let fused = [
        Xyxy::new(10.125, 20.375, 45.625, 62.875),
        Xyxy::new(14.5, 22.25, 49.75, 64.5),  // overlapping same class
        Xyxy::new(12.25, 21.5, 46.75, 61.25), // overlapping other class (IoU > 0.2)
        Xyxy::new(180.375, 95.125, 215.875, 137.625), // disjoint same class
        Xyxy::new(300.5, 200.25, 340.75, 250.5), // disjoint other class
        Xyxy::new(2.0e38, 0.0, 2.000_001e38, 10.0),
        Xyxy::new(2.000_002e38, 0.0, 2.000_003e38, 10.0), // disjoint large coords near f32::MAX / 2
    ];
    let classes = [0u32, 0, 1, 0, 2, 3, 3];
    let kept = [0usize, 1, 2, 3, 4, 5, 6];
    let probs = [0.81f32, 0.72, 0.67, 0.59, 0.91, 0.64, 0.55];
    let senders = Sources::select(&fused, &probs, &kept, &classes);
    let sender_pairs: Vec<(usize, f32)> =
        (0..senders.count).map(|s| (senders.slot[s], senders.prob[s])).collect();

    for i in 0..fused.len() {
        let b = &fused[i];
        let got = neighbors_soa(
            i,
            probs[i],
            b,
            b.area(),
            b.width().max(1.),
            b.height().max(1.),
            classes[kept[i]],
            &senders,
        );
        let want = reference_neighbors(i, probs[i], &fused, &kept, &classes, &sender_pairs);
        assert_eq!(got, want, "box {i} mismatch: got={got:?} want={want:?}");
    }
    // Specifically verify the large-coordinate pair does NOT produce `None` (no `inf - inf` NaN).
    let b5 = &fused[5];
    assert!(
        neighbors_soa(
            5,
            probs[5],
            b5,
            b5.area(),
            b5.width().max(1.),
            b5.height().max(1.),
            classes[5],
            &senders
        )
        .is_some()
    );
}

#[test]
fn fuse_sebf_and_dfl_rank_matches_reference_for_custom_owners_non_finite_and_missing_metadata() {
    use crate::fusion::{fuse_boxes_sebf, fuse_sebf_and_dfl_rank};

    // 1. Custom owners omitting self (`has_self == false`).
    let boxes = [rect(0.), rect(1.2), rect(10.), rect(0.5), rect(11.0)];
    let scores = [0.90, 0.71, 0.80, 0.60, 0.55];
    let classes = [0u32, 0, 0, 1, 0];
    let kept = [0usize, 2, 3];
    // Deliberately omit self entries for kept[0]=0 and kept[2]=3 (`u32::MAX`).
    let custom_owner = [u32::MAX, 0, 1, u32::MAX, 1];
    let prec = [[2.0f32; 4], [1.5; 4], [3.0; 4], [1.0; 4], [2.5; 4]];
    let ent = [0.5f32, 0.9, 0.7, 1.1, 0.8];
    let st = [8.0f32, 16.0, 8.0, 8.0, 16.0];
    let (fused_fast, scores_fast) = fuse_sebf_and_dfl_rank(
        &kept,
        &boxes,
        &scores,
        &classes,
        0.75,
        Some(&custom_owner),
        0.78,
        Some(|i| prec[i]),
        Some(|i| ent[i]),
        Some(|i| st[i]),
        None,
        None::<fn(usize) -> f32>,
    );
    let fused_ref = fuse_boxes_sebf(
        &kept,
        &boxes,
        &scores,
        &classes,
        false,
        0.75,
        Some(&custom_owner),
        0.78,
        Some(&|i| prec[i]),
    );
    let scores_ref = dfl_rank_scores(
        &kept,
        &boxes,
        &fused_ref,
        &scores,
        &classes,
        Some(&custom_owner),
        0.78,
        Some(&|i| ent[i]),
        Some(&|i| st[i]),
    );
    assert_eq!(fused_fast, fused_ref);
    assert_eq!(scores_fast, scores_ref);

    // 2. Non-finite boxes with `owner: None` (aligning `skip_non_finite = true` with `dfl_repulse_scores_with`).
    let nf_boxes =
        [rect(0.), Xyxy::new(f32::NAN, 0., 10., 10.), rect(1.0), Xyxy::new(0., f32::INFINITY, 10., 10.)];
    let nf_scores = [0.88, 0.75, 0.65, 0.50];
    let nf_classes = [0u32, 0, 0, 0];
    let nf_kept = [0usize, 1, 3];
    let (nf_fused_fast, nf_scores_fast) = fuse_sebf_and_dfl_rank(
        &nf_kept,
        &nf_boxes,
        &nf_scores,
        &nf_classes,
        0.75,
        None,
        0.78,
        None::<fn(usize) -> [f32; 4]>,
        Some(|i| ent[i]),
        Some(|i| st[i]),
        None,
        None::<fn(usize) -> f32>,
    );
    let nf_fused_ref =
        fuse_boxes_sebf(&nf_kept, &nf_boxes, &nf_scores, &nf_classes, false, 0.75, None, 0.78, None);
    let nf_scores_ref = dfl_rank_scores(
        &nf_kept,
        &nf_boxes,
        &nf_fused_ref,
        &nf_scores,
        &nf_classes,
        None,
        0.78,
        Some(&|i| ent[i]),
        Some(&|i| st[i]),
    );
    assert_eq!(nf_fused_fast.len(), nf_fused_ref.len());
    for (a, b) in nf_fused_fast.iter().zip(&nf_fused_ref) {
        assert_eq!(a.to_array().map(f32::to_bits), b.to_array().map(f32::to_bits));
    }
    assert_eq!(nf_scores_fast, nf_scores_ref);

    // 3. Missing metadata (`entropy: None` and/or `stride: None`) matches `dfl_rank_scores` (= `dfl_loop_scores`).
    for (has_ent, has_st) in [(false, false), (true, false), (false, true)] {
        let (ff, sf) = fuse_sebf_and_dfl_rank(
            &kept,
            &boxes,
            &scores,
            &classes,
            0.75,
            None,
            0.78,
            Some(|i| prec[i]),
            has_ent.then_some(|i| ent[i]),
            has_st.then_some(|i| st[i]),
            None,
            None::<fn(usize) -> f32>,
        );
        let fr =
            fuse_boxes_sebf(&kept, &boxes, &scores, &classes, false, 0.75, None, 0.78, Some(&|i| prec[i]));
        let sr = dfl_rank_scores(
            &kept,
            &boxes,
            &fr,
            &scores,
            &classes,
            None,
            0.78,
            has_ent.then_some(&(|i| ent[i]) as &dyn Fn(usize) -> f32),
            has_st.then_some(&(|i| st[i]) as &dyn Fn(usize) -> f32),
        );
        assert_eq!(ff, fr, "has_ent={has_ent} has_st={has_st}");
        assert_eq!(sf, sr, "has_ent={has_ent} has_st={has_st}");
    }
}

#[test]
fn rank_table_matches_frozen_25_and_evaluates_27_feature_iou_table() {
    use super::weights::{BIAS, CENTER, GAIN, INPUT, LINEAR, OUTPUT, SHIFT};

    let t25 = RankTable {
        center: CENTER,
        gain: GAIN,
        bias: BIAS,
        output: OUTPUT,
        linear: LINEAR,
        shift: SHIFT,
        input: INPUT,
    };
    let mut base = [0.0f32; FEATURES];
    base[0] = 0.55;
    base[1] = 0.60;
    base[2] = (0.60f32 / 0.40f32).ln();
    base[4] = 1.2;
    base[5] = 0.9;
    let p_scalar = {
        let correction = readout_correction_scalar(&base);
        let fade = ((base[1] - FLOOR) / (FULL - FLOOR)).min(1.);
        branch_safe_sigmoid(f64::from(base[2] + fade * correction.clamp(-BOUND, BOUND))) as f32
    };
    assert_eq!(readout_with_table(&base, &t25).to_bits(), p_scalar.to_bits());

    // 27-feature IoU table rejects non-finite IoU features and responds to finite IoU logits.
    assert!(append_iou_features(base, f32::NAN, 0.0).is_none());
    assert!(append_iou_features(base, 0.0, f32::INFINITY).is_none());
    let f_low = append_iou_features(base, -2.0, -2.0).unwrap();
    let f_high = append_iou_features(base, 2.0, 2.0).unwrap();
    let mut linear27 = [0.0f32; IOU_FEATURES];
    linear27[FEATURES] = 0.2;
    linear27[FEATURES + 1] = 0.1;
    let t27 = RankTable {
        center: [0.0; IOU_FEATURES],
        gain: [1.0; IOU_FEATURES],
        bias: [0.0; 12],
        output: [0.0; 12],
        linear: linear27,
        shift: 0.0,
        input: [[0.0; 12]; IOU_FEATURES],
    };
    let p_low = readout_with_table(&f_low, &t27);
    let p_high = readout_with_table(&f_high, &t27);
    assert!(p_low > 0.0 && p_low < p_high && p_high < 1.0, "p_low={p_low} p_high={p_high}");
}

#[test]
fn loaded_rank_table_json_validation_and_25_feature_parity() {
    use std::sync::Arc;

    use super::weights::{BIAS, CENTER, GAIN, INPUT, LINEAR, OUTPUT, SHIFT};

    let builtin = LoadedRankTable::Base(Box::new(RankTable {
        center: CENTER,
        gain: GAIN,
        bias: BIAS,
        output: OUTPUT,
        linear: LINEAR,
        shift: SHIFT,
        input: INPUT,
    }));
    let json_25 = builtin.to_json_string().unwrap();
    let parsed_25 = LoadedRankTable::from_json_str(&json_25).unwrap();
    assert_eq!(parsed_25, builtin);
    assert_eq!(parsed_25.num_features(), 25);
    assert!(!parsed_25.is_iou_aware());

    // File loading round-trip via TestDir.
    let dir = folo_test_support::TestDir::new("rank-table-json");
    let path = dir.join("rank25.json");
    std::fs::write(&path, &json_25).unwrap();
    assert_eq!(LoadedRankTable::from_file(&path).unwrap(), builtin);

    // 25-feature runtime table matches default built-in DFL-Rank on NMS candidates (SEBF + plain).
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
    let dfl = DflInputs { entropy: Some(&entropy), strides: Some(&strides), ..Default::default() };
    let table_arc = Arc::new(parsed_25);
    for fusion in [BoxFusion::Sebf, BoxFusion::None] {
        let cfg_builtin =
            NmsConfig { conf: 0., iou: 0.78, fusion, score: ScoreRule::DflRank, ..Default::default() };
        let cfg_loaded = cfg_builtin.clone().with_rank_table(Arc::clone(&table_arc));
        let dets_builtin = nms_candidates_with_inputs(&candidates, dfl, &cfg_builtin);
        let dets_loaded = nms_candidates_with_inputs(&candidates, dfl, &cfg_loaded);
        assert_eq!(dets_builtin.len(), dets_loaded.len());
        for (a, b) in dets_builtin.iter().zip(&dets_loaded) {
            assert_eq!(a.class, b.class);
            assert_eq!(a.bbox, b.bbox);
            assert!((a.score - b.score).abs() < 1e-6, "fusion={fusion:?} a={} b={}", a.score, b.score);
        }
    }

    // 27-feature IoU table parses, validates, and responds to `iou_logits` on both SEBF and non-SEBF paths.
    let mut linear27 = [0.0f32; IOU_FEATURES];
    linear27[FEATURES] = 0.25;
    linear27[FEATURES + 1] = 0.15;
    let table27 = LoadedRankTable::Iou(Box::new(RankTable {
        center: [0.0; IOU_FEATURES],
        gain: [1.0; IOU_FEATURES],
        bias: [0.0; HIDDEN],
        output: [0.0; HIDDEN],
        linear: linear27,
        shift: 0.0,
        input: [[0.0; HIDDEN]; IOU_FEATURES],
    }));
    let json_27 = table27.to_json_string().unwrap();
    let parsed_27 = LoadedRankTable::from_json_str(&json_27).unwrap();
    assert_eq!(parsed_27, table27);
    assert_eq!(parsed_27.num_features(), 27);
    assert!(parsed_27.is_iou_aware());

    let table27_arc = Arc::new(parsed_27);
    let low_iou = [-2.5f32, -2.5, -2.5, -2.5];
    let high_iou = [2.5f32, 2.5, 2.5, 2.5];
    for fusion in [BoxFusion::Sebf, BoxFusion::None] {
        let cfg = NmsConfig { conf: 0., iou: 0.78, fusion, score: ScoreRule::DflRank, ..Default::default() }
            .with_rank_table(Arc::clone(&table27_arc));
        let d_low =
            nms_candidates_with_inputs(&candidates, DflInputs { iou_logits: Some(&low_iou), ..dfl }, &cfg);
        let d_high =
            nms_candidates_with_inputs(&candidates, DflInputs { iou_logits: Some(&high_iou), ..dfl }, &cfg);
        assert_eq!(d_low.len(), d_high.len());
        assert!(d_low[0].score < d_high[0].score, "low={} high={}", d_low[0].score, d_high[0].score);
    }

    // Invalid JSON cases must fail cleanly.
    let base_val: serde_json::Value = serde_json::from_str(&json_25).unwrap();
    let bad_cases = [
        {
            let mut v = base_val.clone();
            v["num_features"] = serde_json::json!(26);
            v.to_string()
        },
        {
            let mut v = base_val.clone();
            v["center"].as_array_mut().unwrap().pop();
            v.to_string()
        },
        {
            let mut v = base_val.clone();
            v["bias"].as_array_mut().unwrap().pop();
            v.to_string()
        },
        {
            let mut v = base_val.clone();
            v["input"][0].as_array_mut().unwrap().pop();
            v.to_string()
        },
        {
            let mut v = base_val.clone();
            v["gain"][0] = serde_json::json!(0.0);
            v.to_string()
        },
        {
            let mut v = base_val.clone();
            v["shift"] = serde_json::json!(1e300);
            v.to_string()
        },
        {
            let mut v = base_val.clone();
            v["extra_field"] = serde_json::json!(1);
            v.to_string()
        },
        json_25.replace("-0.123962", "NaN"),
        json_25.replace("-0.123962", "Infinity"),
    ];
    for (idx, bad) in bad_cases.iter().enumerate() {
        assert!(LoadedRankTable::from_json_str(bad).is_err(), "case {idx} should fail: {bad}");
    }

    // Extreme finite weights that overflow `w * u` and `exp(-u)` must stay finite (never NaN)
    // and fingerprints must be deterministic across `-0.0` / `+0.0` and distinct across tables.
    let extreme_neg = LoadedRankTable::Base(Box::new(RankTable {
        center: [0.0; FEATURES],
        gain: [1.0; FEATURES],
        bias: [-100.0; HIDDEN],
        output: [1e38; HIDDEN],
        linear: [0.0; FEATURES],
        shift: 0.0,
        input: [[0.0; HIDDEN]; FEATURES],
    }));
    let extreme_cancel = LoadedRankTable::Base(Box::new(RankTable {
        center: [0.0; FEATURES],
        gain: [1.0; FEATURES],
        bias: [100.0; HIDDEN],
        output: [1e38, -1e38, 1e38, -1e38, 1e38, -1e38, 1e38, -1e38, 1e38, -1e38, 1e38, -1e38],
        linear: [0.0; FEATURES],
        shift: 0.0,
        input: [[0.0; HIDDEN]; FEATURES],
    }));
    for tbl in [&extreme_neg, &extreme_cancel] {
        let parsed = LoadedRankTable::from_json_str(&tbl.to_json_string().unwrap()).unwrap();
        let cfg = NmsConfig {
            conf: 0.,
            iou: 0.78,
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflRank,
            ..Default::default()
        }
        .with_rank_table(Arc::new(parsed));
        let dets = nms_candidates_with_inputs(&candidates, dfl, &cfg);
        assert_eq!(dets.len(), 3);
        assert!(dets.iter().all(|d| d.score.is_finite() && (0.0..=1.0).contains(&d.score)), "{dets:?}");
    }

    let neg_zero = LoadedRankTable::Base(Box::new(RankTable {
        center: [-0.0; FEATURES],
        gain: [1.0; FEATURES],
        bias: [-100.0; HIDDEN],
        output: [1e38; HIDDEN],
        linear: [-0.0; FEATURES],
        shift: -0.0,
        input: [[-0.0; HIDDEN]; FEATURES],
    }));
    assert_eq!(extreme_neg.fingerprint(), neg_zero.fingerprint());
    assert_ne!(extreme_neg.fingerprint(), extreme_cancel.fingerprint());
    assert!(extreme_neg.fingerprint().starts_with("dfl-rank-25:"));
    assert!(table27_arc.fingerprint().starts_with("dfl-rank-27:"));
}

#[test]
fn runtime_iou_rank_table_end_to_end_head_predictor_and_val() {
    use std::sync::Arc;

    use folo_core::{Tensor, no_grad};
    use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
    use folo_data::{Dataset, Image, Split};

    use crate::model::v2::{FoloV2Config, FoloV2Model};
    use crate::model::{Detector, DetectorOutput};
    use crate::predict::{PredictConfig, Predictor};
    use crate::preset::{PresetOverrides, resolve_inference};
    use crate::val::{ValConfig, validate_v2};

    let mut linear27 = [0.0f32; IOU_FEATURES];
    linear27[FEATURES] = 0.35;
    linear27[FEATURES + 1] = 0.25;
    let table27 = Arc::new(LoadedRankTable::Iou(Box::new(RankTable {
        center: [0.0; IOU_FEATURES],
        gain: [1.0; IOU_FEATURES],
        bias: [0.0; HIDDEN],
        output: [0.0; HIDDEN],
        linear: linear27,
        shift: 0.0,
        input: [[0.0; HIDDEN]; IOU_FEATURES],
    })));

    let make_model = |iou_head: bool, iou_bias: f32| {
        let mut cfg = FoloV2Config::new("n", 2).unwrap();
        cfg.iou_head = iou_head;
        let mut m = FoloV2Model::new(cfg).unwrap();
        m.set_imgsz(64);
        if iou_head {
            let _g = no_grad();
            for lv in &m.head.levels {
                if let Some(iou_out) = &lv.box_branch.iou_out
                    && let Some(bias) = &iou_out.bias
                {
                    bias.copy_from(&Tensor::from_vec(vec![iou_bias], [1]).unwrap()).unwrap();
                }
            }
        }
        m.fused_eval_clone().unwrap()
    };

    let m_low = make_model(true, -3.5);
    let m_high = make_model(true, 3.5);
    let m_no_iou = make_model(false, 0.0);

    let x = Tensor::full([1, 3, 64, 64], 0.45f32);
    let (out_low, out_high, out_no_iou) = {
        let _g = no_grad();
        (m_low.forward(&x).unwrap(), m_high.forward(&x).unwrap(), m_no_iou.forward(&x).unwrap())
    };
    let nms27 = NmsConfig {
        conf: 0.0,
        iou: 0.78,
        max_det: 20,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        ..NmsConfig::val()
    }
    .with_rank_table(Arc::clone(&table27));

    // 1. Positive vs negative IoU logits shift final DFL-Rank scores on HeadOutputV2::detections.
    let d_low = out_low.detections(&nms27, 0.0).unwrap();
    let d_high = out_high.detections(&nms27, 0.0).unwrap();
    assert!(!d_low[0].is_empty() && d_low[0].len() == d_high[0].len());
    assert!(
        d_low[0][0].score < d_high[0][0].score,
        "expected 27-feature IoU table to boost positive iou_logits: low={} high={}",
        d_low[0][0].score,
        d_high[0][0].score
    );

    // 2. Rejects iou_alpha > 0.0, score != DflRank, and models without an IoU head across all entry points.
    assert!(out_high.detections(&nms27, 0.5).is_err());
    assert!(DetectorOutput::from_v2(out_high.clone()).detections(&nms27, 0.5).is_err());
    assert!(out_no_iou.detections(&nms27, 0.0).is_err());
    assert!(DetectorOutput::from_v2(out_no_iou.clone()).detections(&nms27, 0.0).is_err());
    assert!(out_no_iou.clone().into_head_output().detections(&nms27).is_err());
    let bad_score_nms = NmsConfig { score: ScoreRule::None, ..nms27.clone() };
    assert!(out_high.detections(&bad_score_nms, 0.0).is_err());

    let pcfg_bad_alpha = PredictConfig {
        imgsz: 64,
        conf: 0.0,
        iou_alpha: 0.5,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        rank_table: Some(Arc::clone(&table27)),
        ..PredictConfig::default()
    };
    assert!(pcfg_bad_alpha.validate().is_err());
    let pcfg_ok = PredictConfig { iou_alpha: 0.0, ..pcfg_bad_alpha };
    assert!(Predictor::new_v2(m_no_iou.fused_eval_clone().unwrap(), pcfg_ok.clone()).is_err());

    let img = Image::new(64, 64, [115, 115, 115]);
    let p_low =
        Predictor::new_v2(m_low.fused_eval_clone().unwrap(), pcfg_ok.clone()).unwrap().predict(&img).unwrap();
    let p_high =
        Predictor::new_v2(m_high.fused_eval_clone().unwrap(), pcfg_ok).unwrap().predict(&img).unwrap();
    assert!(!p_low.detections.is_empty() && p_low.detections[0].score < p_high.detections[0].score);

    let ds: Arc<dyn Dataset> = Arc::new(
        SyntheticDataset::new(
            SyntheticConfig {
                images: 1,
                classes: vec!["circle".into(), "square".into()],
                imgsz: 64,
                seed: 7,
                val_fraction: 0.0,
                ..SyntheticConfig::default()
            },
            Split::Train,
        )
        .unwrap(),
    );
    let vcfg_bad_alpha =
        ValConfig { nms: nms27.clone(), keep_detections: true, iou_alpha: 0.5, ..ValConfig::new(64, 1) };
    assert!(validate_v2(&m_high, ds.clone(), &vcfg_bad_alpha).is_err());
    let vcfg_ok = ValConfig { iou_alpha: 0.0, ..vcfg_bad_alpha };
    assert!(validate_v2(&m_no_iou, ds.clone(), &vcfg_ok).is_err());
    let v_low = validate_v2(&m_low, ds.clone(), &vcfg_ok).unwrap().detections;
    let v_high = validate_v2(&m_high, ds, &vcfg_ok).unwrap().detections;
    assert!(!v_low[0].1.is_empty() && v_low[0].1[0].score < v_high[0].1[0].score);

    // Preset resolution rejects 27-feature IoU table on non-IoU profile or with iou_alpha > 0.
    let prof_no_iou = Detector::from(m_no_iou).checkpoint_profile();
    let prof_iou = Detector::from(m_high).checkpoint_profile();
    let ov_ok = PresetOverrides {
        score: Some(ScoreRule::DflRank),
        iou_alpha: Some(0.0),
        rank_table: Some(Arc::clone(&table27)),
        ..Default::default()
    };
    assert!(resolve_inference(&prof_no_iou, None, folo_api::InferenceTask::Val, &ov_ok).is_err());
    assert!(
        resolve_inference(
            &prof_iou,
            None,
            folo_api::InferenceTask::Val,
            &PresetOverrides { iou_alpha: Some(0.5), ..ov_ok.clone() }
        )
        .is_err()
    );
    assert!(resolve_inference(&prof_iou, None, folo_api::InferenceTask::Val, &ov_ok).is_ok());
}
