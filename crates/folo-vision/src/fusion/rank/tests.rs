use super::*;
use crate::fusion::{BoxFusion, ScoreRule, dfl_loop_scores, dfl_rank_scores};
use crate::nms::{Candidate, DflInputs, NmsConfig, nms_candidates_with_inputs};

fn rect(x: f32) -> Xyxy {
    Xyxy::new(x, 0., x + 32., 24.)
}

type RankScene = ([Xyxy; 4], [f32; 4], [u32; 4], [f32; 4], [f32; 4], [Candidate; 4]);

fn sample_scene() -> RankScene {
    let boxes = [rect(0.), rect(1.), rect(8.), rect(0.)];
    let scores = [0.91, 0.68, 0.73, 0.53];
    let classes = [2, 2, 2, 5];
    let entropy = [0.5, 1.1, 0.6, 1.];
    let strides = [8., 16., 8., 8.];
    let cands = [0, 1, 2, 3].map(|i| Candidate {
        anchor: i as u32,
        class: classes[i],
        score: scores[i],
        bbox: boxes[i],
    });
    (boxes, scores, classes, entropy, strides, cands)
}

#[allow(clippy::too_many_arguments)]
fn assert_sebf_rank_matches_ref(
    kept: &[usize],
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    fusion_iou: f32,
    owner: Option<&[u32]>,
    prec: Option<&[[f32; 4]]>,
    ent: Option<&[f32]>,
    st: Option<&[f32]>,
    bit_exact_nan: bool,
    tag: &str,
) -> (Vec<Xyxy>, Vec<f32>) {
    use crate::fusion::{fuse_boxes_sebf, fuse_sebf_and_dfl_rank};
    let (ff, sf) = fuse_sebf_and_dfl_rank(
        kept,
        boxes,
        scores,
        classes,
        fusion_iou,
        owner,
        0.78,
        prec.map(|p| move |i| p[i]),
        ent.map(|e| move |i| e[i]),
        st.map(|s| move |i| s[i]),
        None,
        None::<fn(usize) -> f32>,
    );
    let fr = fuse_boxes_sebf(
        kept,
        boxes,
        scores,
        classes,
        false,
        fusion_iou,
        owner,
        0.78,
        prec.map(|p| move |i| p[i]).as_ref().map(|f| f as &dyn Fn(usize) -> [f32; 4]),
    );
    let sr = dfl_rank_scores(
        kept,
        boxes,
        &fr,
        scores,
        classes,
        owner,
        0.78,
        ent.map(|e| move |i| e[i]).as_ref().map(|f| f as &dyn Fn(usize) -> f32),
        st.map(|s| move |i| s[i]).as_ref().map(|f| f as &dyn Fn(usize) -> f32),
    );
    if bit_exact_nan {
        assert_eq!(ff.len(), fr.len(), "{tag}");
        for (a, b) in ff.iter().zip(&fr) {
            assert_eq!(a.to_array().map(f32::to_bits), b.to_array().map(f32::to_bits), "{tag}");
        }
    } else {
        assert_eq!(ff, fr, "{tag}");
    }
    assert_eq!(sf, sr, "{tag}");
    (fr, sf)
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

fn const_rank_input<'a>(
    kept: &'a [usize],
    boxes: &'a [Xyxy],
    scores: &'a [f32],
    classes: &'a [u32],
    members: &'a Members,
    entropy: &'a dyn Fn(usize) -> f32,
    stride: &'a dyn Fn(usize) -> f32,
) -> RankInput<'a> {
    RankInput { kept, boxes, fused: boxes, scores, classes, members, entropy, stride }
}

#[test]
fn ambiguity_and_shape_evidence_read_only_frozen_senders() {
    let (boxes, classes, kept, scores) =
        ([rect(0.), rect(0.), rect(120.), rect(280.)], [0, 1, 0, 2], [0, 1, 2, 3], [0.8, 0.65, 0.9, 0.7]);
    let members = Members::new(&kept, &classes, false, &[0, 1, 2, 3]);
    let input = const_rank_input(&kept, &boxes, &scores, &classes, &members, &|_| 0.9, &|_| 8.);
    let p = [0.5, 0.5, 0.7, 0.9];
    let senders = Sources::select(&boxes, &p, &kept, &classes);
    let x = input.neighbors(0, p[0], &senders).unwrap();
    assert_eq!((x[0], x[3], x[8]), (0.7, 0.5f32.ln_1p(), 0.5));
    assert_eq!(input.neighbors(3, p[3], &senders), Some([0.; 10]));
    let expected = std::array::from_fn(|i| readout(input.features(i, p[i], &senders).unwrap()));
    let mut refined = p;
    input.refine(&mut refined);
    assert_eq!(refined, expected);
    assert_ne!(refined, p);
}

#[test]
fn bounded_logit_update_fades_for_weak_detections() {
    let (boxes, classes, kept, scores) = ([rect(0.); 7], [0; 7], [0, 1, 2, 3, 4, 5, 6], [0.9; 7]);
    let members = Members::new(&kept, &classes, false, &[0, 1, 2, 3, 4, 5, 6]);
    let input = const_rank_input(&kept, &boxes, &scores, &classes, &members, &|_| 1e18, &|_| 8.);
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
    let input = const_rank_input(&[0, 1], &boxes, &[0.8, 0.7], &[0, 0], &members, &|_| 0.7, &|_| 8.);
    let mut p = [0.8, 0.7];
    assert!(input.neighbors(0, p[0], &Sources::select(&boxes, &p, &[0, 1], &[0, 0])).is_none());
    input.refine(&mut p);
    assert_eq!(p, [0.8, 0.7]);
}

#[test]
fn nms_keeps_sebf_geometry_and_uses_raw_members_after_fusion() {
    let (boxes, scores, classes, entropy, strides, candidates) = sample_scene();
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
    let (mut boxes, mut scores, mut classes, mut prec, mut entropy, mut strides, mut cands) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for i in 0..n {
        let (group, cls) = (i / 3, ((i / 3) % 80) as u32);
        let (bx, by) = (((group * 37) % 520) as f32, ((group * 53) % 520) as f32);
        let (bw, bh) = (24.0 + ((group * 19) % 90) as f32, 20.0 + ((group * 29) % 85) as f32);
        let (jx, jy) = ((i % 3) as f32 * 1.4, (i % 3) as f32 * 0.9);
        let bb = Xyxy::new(bx + jx, by + jy, bx + bw + jx, by + bh + jy);
        let sc = (0.95 - (i % 3) as f32 * 0.14 - (group as f32) * 0.004).clamp(0.05, 0.99);
        boxes.push(bb);
        scores.push(sc);
        classes.push(cls);
        prec.push(std::array::from_fn(|_| 1.0 + next_f32() * 4.0));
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
        let (fused_ref, scores_fast) = assert_sebf_rank_matches_ref(
            &kept,
            &boxes,
            &scores,
            &classes,
            fusion_iou,
            Some(&owner),
            Some(&prec),
            Some(&entropy),
            Some(&strides),
            false,
            &format!("fusion_iou={fusion_iou}"),
        );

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

    let call_soa = |i: usize| {
        let b = &fused[i];
        neighbors_soa(
            i,
            probs[i],
            b,
            b.area(),
            b.width().max(1.),
            b.height().max(1.),
            classes[kept[i]],
            &senders,
        )
    };
    assert_eq!(probs.len(), fused.len());
    for (i, &prob) in probs.iter().enumerate() {
        let got = call_soa(i);
        let want = reference_neighbors(i, prob, &fused, &kept, &classes, &sender_pairs);
        assert_eq!(got, want, "box {i} mismatch: got={got:?} want={want:?}");
    }
    // Specifically verify the large-coordinate pair does NOT produce `None` (no `inf - inf` NaN).
    assert!(call_soa(5).is_some());
}

#[test]
fn fuse_sebf_and_dfl_rank_matches_reference_for_custom_owners_non_finite_and_missing_metadata() {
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
    assert_sebf_rank_matches_ref(
        &kept,
        &boxes,
        &scores,
        &classes,
        0.75,
        Some(&custom_owner),
        Some(&prec),
        Some(&ent),
        Some(&st),
        false,
        "custom_owner",
    );

    // 2. Non-finite boxes with `owner: None` (aligning `skip_non_finite = true` with `dfl_repulse_scores_with`).
    let nf_boxes =
        [rect(0.), Xyxy::new(f32::NAN, 0., 10., 10.), rect(1.0), Xyxy::new(0., f32::INFINITY, 10., 10.)];
    assert_sebf_rank_matches_ref(
        &[0, 1, 3],
        &nf_boxes,
        &[0.88, 0.75, 0.65, 0.50],
        &[0; 4],
        0.75,
        None,
        None,
        Some(&ent),
        Some(&st),
        true,
        "non_finite",
    );

    // 3. Missing metadata (`entropy: None` and/or `stride: None`) matches `dfl_rank_scores` (= `dfl_loop_scores`).
    for (has_ent, has_st) in [(false, false), (true, false), (false, true)] {
        assert_sebf_rank_matches_ref(
            &kept,
            &boxes,
            &scores,
            &classes,
            0.75,
            None,
            Some(&prec),
            has_ent.then_some(&ent[..]),
            has_st.then_some(&st[..]),
            false,
            &format!("has_ent={has_ent} has_st={has_st}"),
        );
    }
}

fn frozen_rank() -> RankTable<FEATURES> {
    use super::weights::{BIAS, CENTER, GAIN, INPUT, LINEAR, OUTPUT, SHIFT};
    RankTable {
        center: CENTER,
        gain: GAIN,
        bias: BIAS,
        output: OUTPUT,
        linear: LINEAR,
        shift: SHIFT,
        input: INPUT,
    }
}

fn iou_rank(coefficients: [f32; 2]) -> RankTable<IOU_FEATURES> {
    let mut linear = [0.; IOU_FEATURES];
    linear[FEATURES..].copy_from_slice(&coefficients);
    RankTable {
        center: [0.; IOU_FEATURES],
        gain: [1.; IOU_FEATURES],
        bias: [0.; 12],
        output: [0.; 12],
        linear,
        shift: 0.,
        input: [[0.; 12]; IOU_FEATURES],
    }
}

#[test]
fn rank_table_matches_frozen_25_and_evaluates_27_feature_iou_table() {
    let t25 = frozen_rank();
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
    let t27 = iou_rank([0.2, 0.1]);
    let p_low = readout_with_table(&f_low, &t27);
    let p_high = readout_with_table(&f_high, &t27);
    assert!(p_low > 0.0 && p_low < p_high && p_high < 1.0, "p_low={p_low} p_high={p_high}");
}

#[test]
fn loaded_rank_table_json_validation_and_25_feature_parity() {
    use std::sync::Arc;

    let builtin = LoadedRankTable::Base(Box::new(frozen_rank()));
    let json_25 = builtin.to_json_string().unwrap();
    let parsed_25 = LoadedRankTable::from_json_str(&json_25).unwrap();
    assert_eq!(
        (builtin.fingerprint(), parsed_25.num_features(), parsed_25.is_iou_aware()),
        ("dfl-rank-25:fe9204ec6a1018b556940716c0061927".into(), 25, false)
    );
    assert_eq!(parsed_25, builtin);

    // File loading round-trip via TestDir.
    let dir = folo_test_support::TestDir::new("rank-table-json");
    let path = dir.join("rank25.json");
    std::fs::write(&path, &json_25).unwrap();
    assert_eq!(LoadedRankTable::from_file(&path).unwrap(), builtin);

    // 25-feature runtime table matches default built-in DFL-Rank on NMS candidates (SEBF + plain).
    let (_, _, _, entropy, strides, candidates) = sample_scene();
    let dfl = DflInputs { entropy: Some(&entropy), strides: Some(&strides), ..Default::default() };
    let table_arc = Arc::new(parsed_25);
    let rank_cfg =
        |fusion| NmsConfig { conf: 0., iou: 0.78, fusion, score: ScoreRule::DflRank, ..Default::default() };
    for fusion in [BoxFusion::Sebf, BoxFusion::None] {
        let cfg_builtin = rank_cfg(fusion);
        let dets_builtin = nms_candidates_with_inputs(&candidates, dfl, &cfg_builtin);
        let dets_loaded = nms_candidates_with_inputs(
            &candidates,
            dfl,
            &cfg_builtin.with_rank_table(Arc::clone(&table_arc)),
        );
        assert_eq!(dets_builtin.len(), dets_loaded.len());
        for (a, b) in dets_builtin.iter().zip(&dets_loaded) {
            assert!((a.class, a.bbox) == (b.class, b.bbox) && (a.score - b.score).abs() < 1e-6);
        }
    }

    // 27-feature IoU table parses, validates, and responds to `iou_logits` on both SEBF and non-SEBF paths.
    let table27 = LoadedRankTable::Iou(Box::new(iou_rank([0.25, 0.15])));
    let parsed_27 = LoadedRankTable::from_json_str(&table27.to_json_string().unwrap()).unwrap();
    assert!(parsed_27 == table27 && parsed_27.num_features() == 27 && parsed_27.is_iou_aware());

    let table27_arc = Arc::new(parsed_27);
    for fusion in [BoxFusion::Sebf, BoxFusion::None] {
        let cfg = rank_cfg(fusion).with_rank_table(table27_arc.clone());
        let d_low =
            nms_candidates_with_inputs(&candidates, DflInputs { iou_logits: Some(&[-2.5; 4]), ..dfl }, &cfg);
        let d_high =
            nms_candidates_with_inputs(&candidates, DflInputs { iou_logits: Some(&[2.5; 4]), ..dfl }, &cfg);
        assert!(d_low.len() == d_high.len() && d_low[0].score < d_high[0].score);
    }

    // Invalid JSON cases must fail cleanly.
    let base_val: serde_json::Value = serde_json::from_str(&json_25).unwrap();
    use serde_json::json;
    let reject = |bad: String| {
        assert!(LoadedRankTable::from_json_str(&bad).is_err(), "invalid rank table accepted: {bad}");
    };
    for path in ["/center", "/bias", "/input/0"] {
        let mut v = base_val.clone();
        v.pointer_mut(path).unwrap().as_array_mut().unwrap().pop();
        reject(v.to_string());
    }
    for (key, value) in [("num_features", json!(26)), ("shift", json!(1e300)), ("extra_field", json!(1))] {
        let mut v = base_val.clone();
        v[key] = value;
        reject(v.to_string());
    }
    let mut zero_gain = base_val;
    zero_gain["gain"][0] = json!(0.0);
    reject(zero_gain.to_string());
    for invalid in ["NaN", "Infinity"] {
        reject(json_25.replace("-0.123962", invalid));
    }

    // Extreme finite weights that overflow `w * u` and `exp(-u)` must stay finite (never NaN)
    // and fingerprints must be deterministic across `-0.0` / `+0.0` and distinct across tables.
    let extreme = |zero, bias, output| {
        LoadedRankTable::Base(Box::new(RankTable {
            center: [zero; FEATURES],
            gain: [1.0; FEATURES],
            bias: [bias; HIDDEN],
            output,
            linear: [zero; FEATURES],
            shift: zero,
            input: [[zero; HIDDEN]; FEATURES],
        }))
    };
    let extreme_neg = extreme(0.0, -100.0, [1e38; HIDDEN]);
    let alternating = std::array::from_fn(|i| if i % 2 == 0 { 1e38 } else { -1e38 });
    let extreme_cancel = extreme(0.0, 100.0, alternating);
    for tbl in [&extreme_neg, &extreme_cancel] {
        let parsed = LoadedRankTable::from_json_str(&tbl.to_json_string().unwrap()).unwrap();
        let cfg = rank_cfg(BoxFusion::Sebf).with_rank_table(Arc::new(parsed));
        let dets = nms_candidates_with_inputs(&candidates, dfl, &cfg);
        assert_eq!(dets.len(), 3);
        assert!(dets.iter().all(|d| d.score.is_finite() && (0.0..=1.0).contains(&d.score)), "{dets:?}");
    }

    let neg_zero = extreme(-0.0, -100.0, [1e38; HIDDEN]);
    assert_eq!(extreme_neg.fingerprint(), neg_zero.fingerprint());
    assert_ne!(extreme_neg.fingerprint(), extreme_cancel.fingerprint());
    assert!(extreme_neg.fingerprint().starts_with("dfl-rank-25:"));
    assert_eq!(table27_arc.fingerprint(), "dfl-rank-27:2386c17d6618c13cc6a5091576a9179f");
}

#[test]
fn runtime_iou_rank_table_end_to_end_head_predictor_and_val() {
    use std::sync::Arc;

    use folo_core::{Tensor, no_grad};
    use folo_data::Image;

    use crate::model::v2::{FoloV2Config, FoloV2Model};
    use crate::model::{Detector, DetectorOutput};
    use crate::predict::{PredictConfig, Predictor};
    use crate::preset::{PresetOverrides, resolve_inference};
    use crate::test_util::{set_v2_iou_bias, tiny_synth_dataset};
    use crate::val::{ValConfig, validate_v2};

    let table27 = Arc::new(LoadedRankTable::Iou(Box::new(iou_rank([0.35, 0.25]))));

    let make_model = |iou_head: bool, iou_bias: f32| {
        let mut m = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap().with_iou_head(iou_head)).unwrap();
        m.set_imgsz(64);
        if iou_head {
            set_v2_iou_bias(&m, iou_bias);
        }
        m.fused_eval_clone().unwrap()
    };
    let (m_low, m_high, m_no_iou) = (make_model(true, -3.5), make_model(true, 3.5), make_model(false, 0.0));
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

    let (d_low, d_high) =
        (out_low.detections(&nms27, 0.0).unwrap(), out_high.detections(&nms27, 0.0).unwrap());
    assert!(
        !d_low[0].is_empty() && d_low[0].len() == d_high[0].len() && d_low[0][0].score < d_high[0][0].score
    );

    for (out, nms, alpha) in [
        (&out_high, &nms27, 0.5),
        (&out_no_iou, &nms27, 0.0),
        (&out_high, &NmsConfig { score: ScoreRule::None, ..nms27.clone() }, 0.0),
    ] {
        assert!(
            out.detections(nms, alpha).is_err()
                && DetectorOutput::from_v2(out.clone()).detections(nms, alpha).is_err()
        );
    }
    assert!(out_no_iou.clone().into_head_output().detections(&nms27).is_err());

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
    let pred_score = |m: &FoloV2Model| {
        let dets = Predictor::new_v2(m.fused_eval_clone().unwrap(), pcfg_ok.clone())
            .unwrap()
            .predict(&img)
            .unwrap()
            .detections;
        assert!(!dets.is_empty());
        dets[0].score
    };
    assert!(pred_score(&m_low) < pred_score(&m_high));

    let ds = tiny_synth_dataset(1, &["circle", "square"], 64, 7);
    let vcfg_bad_alpha =
        ValConfig { nms: nms27.clone(), keep_detections: true, iou_alpha: 0.5, ..ValConfig::new(64, 1) };
    assert!(validate_v2(&m_high, ds.clone(), &vcfg_bad_alpha).is_err());
    let vcfg_ok = ValConfig { iou_alpha: 0.0, ..vcfg_bad_alpha };
    assert!(validate_v2(&m_no_iou, ds.clone(), &vcfg_ok).is_err());
    let (v_low, v_high) = (
        validate_v2(&m_low, ds.clone(), &vcfg_ok).unwrap().detections,
        validate_v2(&m_high, ds, &vcfg_ok).unwrap().detections,
    );
    assert!(!v_low[0].1.is_empty() && v_low[0].1[0].score < v_high[0].1[0].score);

    let (prof_no_iou, prof_iou) =
        (Detector::from(m_no_iou).checkpoint_profile(), Detector::from(m_high).checkpoint_profile());
    let ov_ok = PresetOverrides {
        score: Some(ScoreRule::DflRank),
        iou_alpha: Some(0.0),
        rank_table: Some(Arc::clone(&table27)),
        ..Default::default()
    };
    let res = |p: &crate::preset::CheckpointProfile, ov: &PresetOverrides| {
        resolve_inference(p, None, folo_api::InferenceTask::Val, ov)
    };
    assert!(
        res(&prof_no_iou, &ov_ok).is_err()
            && res(&prof_iou, &PresetOverrides { iou_alpha: Some(0.5), ..ov_ok.clone() }).is_err()
            && res(&prof_iou, &ov_ok).is_ok()
    );
}
