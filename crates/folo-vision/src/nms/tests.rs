use super::*;
use crate::test_util::xyxy as b;

fn det(bbox: Xyxy, score: f32, class: u32) -> Detection {
    Detection { bbox, score, class }
}

fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 40) as f32 / (1u64 << 24) as f32
}

#[test]
fn basic_class_aware_sparse_ties_and_post_filters() {
    let boxes = [b(0., 0., 10., 10.), b(1., 1., 11., 11.), b(0., 0., 10., 10.), b(50., 50., 60., 60.)];
    let (scores, classes) = ([0.9, 0.8, 0.7, 0.6], [0, 0, 1, 0]);
    for (iou, md, ag, want) in [
        (0.5, 300, false, vec![0, 2, 3]),
        (0.5, 300, true, vec![0, 3]),
        (0.7, 300, false, vec![0, 1, 2, 3]),
        (0.5, 2, false, vec![0, 2]),
    ] {
        assert_eq!(batched_nms(&boxes, &scores, &classes, iou, md, ag), want);
    }
    assert_eq!(batched_nms(&boxes[..3], &[0.9, 0.8, 0.7], &[u32::MAX, u32::MAX, 7], 0.5, 300, false), [0, 2]);
    assert_eq!(batched_nms(&[b(0., 0., 10., 10.); 2], &[0.5, 0.5], &[0, 0], 0.5, 10, false), [0]);

    let (fb, fs) =
        ([b(0., 0., 10., 10.), b(0., 0., 10., 10.), b(20., 20., 30., 30.)], [0.9, 0.3, 0.2, 0.8, 0.1, 0.05]);
    let cfg = NmsConfig { conf: 0.25, iou: 0.5, ..Default::default() };
    for (c, want) in [
        (cfg.clone(), vec![(0, 0.9), (1, 0.8)]),
        (NmsConfig { multi_label: true, ..cfg.clone() }, vec![(0, 0.9), (1, 0.8)]),
        (NmsConfig { classes: Some(vec![1]), ..cfg.clone() }, vec![(1, 0.8)]),
        (NmsConfig { max_candidates: 1, ..cfg }, vec![(0, 0.9)]),
    ] {
        let got: Vec<_> = non_max_suppression(&fb, &fs, 2, &c).iter().map(|d| (d.class, d.score)).collect();
        assert_eq!(got, want);
    }
    assert!(non_max_suppression(&[], &[], 2, &NmsConfig::default()).is_empty());

    let d = det(b(1., 2., 3., 4.), 0.5, 7);
    let v = serde_json::to_value(d).unwrap();
    assert_eq!(
        v,
        serde_json::json!({ "x1": 1.0, "y1": 2.0, "x2": 3.0, "y2": 4.0, "score": 0.5, "class": 7 })
    );
    assert_eq!(serde_json::from_value::<Detection>(v).unwrap(), d);
}

#[test]
fn rows_pairs_and_candidates_match_split_nms() {
    let (a, nc, mut state) = (5000usize, 3usize, 12345u64);
    let (mut rows, mut boxes, mut scores) = (Vec::with_capacity(a * (4 + nc)), Vec::new(), Vec::new());
    for _ in 0..a {
        let (x, y) = (lcg(&mut state) * 600.0, lcg(&mut state) * 600.0);
        let bx = b(x, y, x + 5.0 + lcg(&mut state) * 60.0, y + 5.0 + lcg(&mut state) * 60.0);
        rows.extend_from_slice(&bx.to_array());
        boxes.push(bx);
        for _ in 0..nc {
            let s = (lcg(&mut state) * 16.0).floor() / 16.0;
            rows.push(s);
            scores.push(s);
        }
    }
    for multi_label in [false, true] {
        let cfg = NmsConfig { conf: 0.05, multi_label, max_candidates: 4000, ..Default::default() };
        let want = non_max_suppression(&boxes, &scores, nc, &cfg);
        assert!(want.len() > 50 && non_max_suppression_rows(&rows, nc, &cfg) == want);
    }
    assert!(non_max_suppression_rows(&[], nc, &NmsConfig::val()).is_empty());

    let (pa, conf) = (40usize, 0.25f32);
    let levels = [0.5, 0.5, conf, 0.3, f32::NAN, 0.1, 0.5, 0.0, f32::from_bits(conf.to_bits() + 1)];
    let (mut prows, mut pairs) = (Vec::new(), Vec::new());
    for i in 0..pa + 2 {
        let x = if i < pa { (i / 4 * 30 + i % 4) as f32 } else { (i * 30) as f32 };
        prows.extend_from_slice(&[x, 0.0, x + 20.0, 20.0]);
        let srow = match i {
            x if x == pa => [conf, f32::NAN, 0.1],
            x if x == pa + 1 => [0.0, conf, f32::NAN],
            _ => std::array::from_fn(|c| levels[(i * 3 + c * 5) % levels.len()]),
        };
        prows.extend_from_slice(&srow);
        pairs.extend((0..nc).map(|c| (i as u32, c as u32, srow[c])));
    }
    let mut shuf = 7u64;
    for k in (1..pairs.len()).rev() {
        shuf = shuf.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        pairs.swap(k, (shuf >> 33) as usize % (k + 1));
    }
    let bbox = |i: u32| Xyxy::from_array(prows[i as usize * (4 + nc)..][..4].try_into().unwrap());
    let val = NmsConfig { conf, ..NmsConfig::val() };
    for cfg in [
        val.clone(),
        NmsConfig { classes: Some(vec![0, 2]), ..val.clone() },
        NmsConfig { agnostic: true, ..val.clone() },
        NmsConfig { max_candidates: 9, max_det: 5, ..val.clone() },
    ] {
        let want = non_max_suppression_rows(&prows, nc, &cfg);
        assert!(want.len() >= 5 && non_max_suppression_pairs(pairs.clone(), bbox, &cfg) == want);
    }
    let none = NmsConfig { conf: 0.5, ..val };
    assert!(non_max_suppression_rows(&prows, nc, &none).is_empty());
    assert!(non_max_suppression_pairs(pairs, bbox, &none).is_empty());
    assert!(non_max_suppression_pairs(Vec::new(), bbox, &NmsConfig::val()).is_empty());

    let (ca, cnc) = (50usize, 4usize);
    let cboxes: Vec<_> = (0..ca)
        .map(|i| b((i % 7) as f32, (i % 5) as f32, (i % 7) as f32 + 9., (i % 5) as f32 + 9.))
        .collect();
    let cscores: Vec<_> = (0..ca * cnc).map(|i| ((i * 37) % 11) as f32 / 10.0).collect();
    for cfg in [
        NmsConfig { conf: 0.25, iou: 0.5, ..Default::default() },
        NmsConfig { conf: 0.05, iou: 0.3, max_det: 7, max_candidates: 20, ..Default::default() },
        NmsConfig { classes: Some(vec![1, 3]), agnostic: true, ..Default::default() },
    ] {
        let want = non_max_suppression(&cboxes, &cscores, cnc, &cfg);
        let cands: Vec<Candidate> = (0..ca)
            .filter_map(|i| {
                let (best, bs) = cscores[i * cnc..(i + 1) * cnc]
                    .iter()
                    .enumerate()
                    .fold((0, f32::NEG_INFINITY), |(bc, bs), (c, &s)| if s > bs { (c, s) } else { (bc, bs) });
                (bs > cfg.conf).then_some(Candidate {
                    anchor: i as u32,
                    class: best as u32,
                    score: bs,
                    bbox: cboxes[i],
                })
            })
            .collect();
        assert_eq!(nms_candidates(&cands, &cfg), want);
    }
}

#[test]
fn nms_sorted_avx2_matches_naive_across_vector_lengths() {
    for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
        let mut s = 0x1234_5678u64 ^ n as u64;
        let boxes: Vec<Xyxy> = (0..n)
            .map(|_| {
                let (x, y) = (lcg(&mut s) * 40.0, lcg(&mut s) * 40.0);
                b(x, y, x + 2.0 + lcg(&mut s) * 20.0, y + 2.0 + lcg(&mut s) * 20.0)
            })
            .collect();
        let (thr, (kept, own)) = (0.45f32, nms_sorted_with_owner(&boxes, 0.45, n));
        let (mut ref_sup, mut ref_kept, mut ref_own) = (vec![false; n], Vec::new(), vec![u32::MAX; n]);
        for i in 0..n {
            if ref_sup[i] {
                continue;
            }
            let kp = ref_kept.len() as u32;
            ref_kept.push(i);
            ref_own[i] = kp;
            for j in i + 1..n {
                if !ref_sup[j] && crate::boxes::box_iou(&boxes[i], &boxes[j]) > thr {
                    (ref_sup[j], ref_own[j]) = (true, kp);
                }
            }
        }
        assert_eq!((kept, own, nms_sorted(&boxes, thr, n)), (ref_kept.clone(), ref_own, ref_kept));
    }
}

#[test]
fn soft_nms_decay_monotonicity_boundaries_ties_and_degenerate() {
    let (boxes, scores) = ([b(0., 0., 10., 10.), b(0., 0., 10., 5.), b(50., 50., 60., 60.)], [0.9, 0.8, 0.6]);
    let want_g = 0.8 * (-0.5f32).exp();
    for (iou, thr, sigma, want2) in [(0.4, 0.25, None, 0.4), (0.7, 0.25, Some(0.5), want_g)] {
        let out = soft_nms_sorted(&boxes, &scores, iou, thr, sigma, 10);
        assert!(
            out.len() == 3
                && out[0] == (0, 0.9)
                && out[1] == (2, 0.6)
                && out[2].0 == 1
                && (out[2].1 - want2).abs() < 1e-6
        );
    }
    assert_eq!(soft_nms_sorted(&boxes, &scores, 0.4, 0.45, None, 10), [(0, 0.9), (2, 0.6)]);

    let dets: Vec<Detection> = boxes.iter().zip(scores).map(|(&bx, s)| det(bx, s, 0)).collect();
    let cfg = NmsConfig {
        conf: 0.25,
        iou: 0.4,
        nms_kind: NmsKind::SoftGaussian { sigma: 0.5 },
        ..Default::default()
    };
    let gd = nms_detections(&dets, &cfg);
    assert!(gd.len() == 3 && (gd[2].score - want_g).abs() < 1e-6);
    assert!(!serde_json::to_string(&NmsConfig::default()).unwrap().contains("nms_kind"));
    let cfg_json = serde_json::to_string(&cfg).unwrap();
    assert!(
        cfg_json.contains("soft_gaussian") && serde_json::from_str::<NmsConfig>(&cfg_json).unwrap() == cfg
    );

    let same = [b(0., 0., 10., 10.); 2];
    for sigma in [None, Some(0.5)] {
        assert_eq!(soft_nms_sorted(&same, &[-0.1, -0.2], 0.5, -1.0, sigma, 10), [(0, -0.1), (1, -0.2)]);
    }
    let mut cfg_sebf = NmsConfig {
        iou: 0.2,
        fusion: crate::fusion::BoxFusion::Sebf,
        score: crate::fusion::ScoreRule::Elc,
        ..cfg
    };
    let out_a = nms_detections(&dets, &cfg_sebf);
    cfg_sebf.iou = 0.9;
    assert!(out_a == nms_detections(&dets, &cfg_sebf) && (out_a[2].score - want_g).abs() < 1e-6);

    assert_eq!(soft_nms_sorted(&boxes[..2], &[0.9, 0.8], 0.5, 0.0, None, 10), [(0, 0.9), (1, 0.8)]);
    let (crowd, cscores) = (
        [b(0., 0., 10., 10.), b(5., 0., 15., 10.), b(0., 0., 10., 5.), b(1., 0., 11., 10.)],
        [0.95, 0.80, 0.80, 0.80],
    );
    for sigma in [None, Some(0.5), Some(0.25)] {
        let out = soft_nms_sorted(&crowd, &cscores, 0.2, 0.0, sigma, 10);
        assert!(
            out.len() == 4
                && out.windows(2).all(|w| w[0].1 >= w[1].1)
                && out.iter().all(|&(i, s)| s <= cscores[i])
        );
        assert!(
            out.iter().find(|&&(i, _)| i == 1).unwrap().1 > out.iter().find(|&&(i, _)| i == 3).unwrap().1
        );
    }

    let tie = [b(0., 0., 10., 10.), b(50., 0., 60., 10.), b(100., 0., 110., 10.)];
    assert_eq!(soft_nms_sorted(&tie, &[0.7; 3], 0.5, 0.1, None, 10), [(0, 0.7), (1, 0.7), (2, 0.7)]);
    let sym = [b(0., 0., 10., 10.), b(0., 0., 10., 5.), b(0., 5., 10., 10.)];
    assert_eq!(soft_nms_sorted(&sym, &[0.9, 0.8, 0.8], 0.4, 0.1, None, 10), [(0, 0.9), (1, 0.4), (2, 0.4)]);

    assert!(soft_nms_sorted(&[], &[], 0.5, 0.1, None, 10).is_empty());
    assert!(soft_nms_sorted(&boxes[..2], &[0.9, 0.8], 0.5, 0.1, None, 0).is_empty());
    let dup = [b(0., 0., 10., 10.); 3];
    assert_eq!(soft_nms_sorted(&dup, &[f32::INFINITY, f32::NAN, 0.8], 0.5, 0.1, None, 10), [(2, 0.8)]);
    let kept_inf = nms_detections(
        &[det(dup[0], f32::INFINITY, 0), det(dup[1], 0.8, 0)],
        &NmsConfig {
            conf: 0.25,
            max_candidates: 1,
            nms_kind: NmsKind::SoftGaussian { sigma: 0.5 },
            ..Default::default()
        },
    );
    assert!(kept_inf.len() == 1 && kept_inf[0].score == 0.8);

    for (dx, want, tol) in [(1e-8, 8e-9, 1e-9), (1e-20, 8e-21, 1e-22)] {
        let out = soft_nms_sorted(&[b(0., 0., 1., 1.), b(dx, 0., 1., 1.)], &[0.9, 0.8], 0.5, 0.0, None, 10);
        assert!(out.len() == 2 && (out[1].1 - want).abs() < tol);
    }

    let sboxes = [b(0., 0., 10., 10.), b(50., 50., 60., 60.)];
    for kind in [NmsKind::SoftLinear, NmsKind::SoftGaussian { sigma: 0.5 }, NmsKind::MatrixLinear] {
        let out = non_max_suppression(
            &sboxes,
            &[f32::INFINITY, 0.8, f32::NAN, 0.75],
            2,
            &NmsConfig { conf: 0.25, nms_kind: kind, ..Default::default() },
        );
        assert_eq!(out.iter().map(|d| (d.class, d.score)).collect::<Vec<_>>(), [(1, 0.8), (1, 0.75)]);
    }
    assert_eq!(soft_nms_sorted(&[b(0., 0., 1e25, 1e25); 2], &[0.9, 0.8], 0.5, 0.01, None, 10), [(0, 0.9)]);
    let messy = [b(0., 0., 10., 10.), b(5., 5., 5., 5.), b(10., 10., 2., 2.), b(f32::NAN, 0., 10., 10.)];
    let mo = soft_nms_sorted(&messy, &[0.9, 0.7, 0.6, 0.5], 0.5, 0.1, Some(0.5), 10);
    assert!(mo.len() == 4 && mo.iter().all(|(_, s)| s.is_finite() && *s > 0.1));
}

#[test]
fn diou_nms_behavior_ownership_and_random_reference_parity() {
    use crate::boxes::{IouKind, iou};

    let boxes = [b(0., 0., 8., 10.), b(2., 0., 10., 10.), b(0., 0., 8., 10.)];
    assert_eq!((nms_sorted(&boxes, 0.59, 10), diou_nms_sorted(&boxes, 0.59, 10)), (vec![0], vec![0, 1]));
    assert_eq!(diou_nms_sorted_with_owner(&boxes, 0.59, 10), (vec![0, 1], vec![0, 1, 0]));
    let dets = [det(boxes[0], 0.9, 0), det(boxes[1], 0.8, 0), det(boxes[2], 0.7, 0)];
    let out = nms_detections(
        &dets,
        &NmsConfig { conf: 0.25, iou: 0.59, nms_kind: NmsKind::Diou, ..Default::default() },
    );
    assert_eq!(out.iter().map(|d| d.score).collect::<Vec<_>>(), [0.9, 0.8]);

    let ag_dets = [
        det(b(1.2, 0., 11.2, 10.), 0.95, 1),
        det(b(0., 0., 10., 10.), 0.90, 0),
        det(b(1.2, 0., 11.2, 10.), 0.80, 0),
    ];
    let ag_out = nms_detections(
        &ag_dets,
        &NmsConfig {
            conf: 0.01,
            iou: 0.782,
            agnostic: true,
            nms_kind: NmsKind::Diou,
            score: crate::fusion::ScoreRule::Elc,
            ..Default::default()
        },
    );
    let solo = crate::fusion::elc_scores(&[0], &[b(0., 0., 10., 10.)], &[0.90], &[0], None, 0.782)[0];
    assert!((ag_out.iter().find(|d| d.class == 0).unwrap().score - solo).abs() < 1e-6);

    let exact_diou = iou(&boxes[0], &boxes[1], IouKind::Diou);
    assert_eq!(
        (diou_nms_sorted(&boxes[..2], exact_diou, 10), diou_nms_sorted(&boxes[..2], exact_diou - 1e-5, 10)),
        (vec![0, 1], vec![0])
    );
    assert!(diou_nms_sorted(&[], 0.5, 10).is_empty() && diou_nms_sorted(&boxes[..2], 0.5, 0).is_empty());
    assert_eq!(
        batched_nms_with_kind(
            &[b(0., 0., 10., 10.); 2],
            &[0.7, 0.7],
            &[0, 0],
            0.5,
            0.0,
            10,
            false,
            NmsKind::Diou
        ),
        [(0, 0.7)]
    );

    let mut s = 0xD100_BEEFu64;
    for &thr in &[-0.25f32, 0.0, 0.35, 0.55, 0.85] {
        let mut rboxes: Vec<Xyxy> = (0..45)
            .map(|i| match i {
                3 => b(5., 5., 5., 5.),
                7 => b(20., 20., 10., 10.),
                _ => {
                    let (x, y) = (lcg(&mut s) * 25.0, lcg(&mut s) * 25.0);
                    b(x, y, x + 5.0 + lcg(&mut s) * 12.0, y + 5.0 + lcg(&mut s) * 12.0)
                }
            })
            .collect();
        rboxes.push(b(f32::NAN, 0., 10., 10.));
        let rscores: Vec<f32> = (0..rboxes.len()).map(|_| (lcg(&mut s) * 10.0).floor() / 10.0).collect();
        let rclasses: Vec<u32> = (0..rboxes.len()).map(|i| (i % 3) as u32).collect();
        for agnostic in [false, true] {
            let got =
                batched_nms_with_kind(&rboxes, &rscores, &rclasses, thr, 0.0, 20, agnostic, NmsKind::Diou);
            let mut order: Vec<usize> = (0..rboxes.len()).collect();
            order.sort_by(|&i, &j| rscores[j].total_cmp(&rscores[i]).then(i.cmp(&j)));
            let mut want = Vec::new();
            for i in order {
                if !want.iter().any(|&(k, _): &(usize, f32)| {
                    (agnostic || rclasses[k] == rclasses[i])
                        && iou(&rboxes[k], &rboxes[i], IouKind::Diou) > thr
                }) {
                    want.push((i, rscores[i]));
                }
            }
            want.truncate(20);
            assert_eq!(got, want);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn naive_batched_ref(
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    iou_thr: f32,
    max_det: usize,
    agnostic: bool,
    track_owner: bool,
    diou: bool,
) -> (Vec<usize>, Option<Vec<u32>>) {
    use crate::boxes::{IouKind, box_iou, iou};

    let n = boxes.len();
    if n == 0 || max_det == 0 {
        return (Vec::new(), None);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        kernel::nan_last(scores[b]).total_cmp(&kernel::nan_last(scores[a])).then(a.cmp(&b))
    });
    let mut kept = Vec::new();
    let mut suppressed = vec![false; n];
    let mut owner = vec![u32::MAX; n];
    for (pos, &i) in order.iter().enumerate() {
        if suppressed[i] {
            continue;
        }
        let kp = kept.len() as u32;
        kept.push(i);
        owner[i] = kp;
        for &j in &order[pos + 1..] {
            if suppressed[j] || (!agnostic && classes[i] != classes[j]) {
                continue;
            }
            let hit = if diou {
                iou(&boxes[i], &boxes[j], IouKind::Diou) > iou_thr
            } else {
                boxes[i].is_finite() && boxes[j].is_finite() && box_iou(&boxes[i], &boxes[j]) > iou_thr
            };
            if hit {
                suppressed[j] = true;
                owner[j] = kp;
            }
        }
        if kept.len() == max_det {
            break;
        }
    }
    (kept, track_owner.then_some(owner))
}

#[track_caller]
fn check_batched_parity(boxes: &[Xyxy], scores: &[f32], classes: &[u32], caps: &[usize], tag: &str) {
    for &cap in caps {
        for agnostic in [false, true] {
            for diou in [false, true] {
                for own in [false, true] {
                    assert_eq!(
                        kernel::batched_nms_inner(boxes, scores, classes, 0.5, cap, agnostic, own, diou),
                        naive_batched_ref(boxes, scores, classes, 0.5, cap, agnostic, own, diou),
                        "{tag} cap={cap} ag={agnostic} diou={diou} own={own}"
                    );
                }
            }
        }
    }
}

#[test]
fn capped_nms_edge_cases_and_threshold_boundaries() {
    for (agnostic, diou, track_owner) in [
        (false, false, false),
        (false, false, true),
        (true, false, true),
        (false, true, true),
        (true, true, false),
    ] {
        for cap in [0, 5] {
            assert_eq!(
                kernel::batched_nms_inner(&[], &[], &[], 0.5, cap, agnostic, track_owner, diou),
                (vec![], None)
            );
        }
    }
    for n in [127usize, 128] {
        let boxes: Vec<_> = (0..n)
            .map(|i| {
                let x = (i % 41) as f32 * 8.;
                b(x, 0., x + 4., 4.)
            })
            .collect();
        let scores: Vec<_> = (0..n).map(|i| ((i * 7) % 13) as f32 * 0.1).collect();
        let classes: Vec<_> = (0..n).map(|i| (i % 3) as u32).collect();
        check_batched_parity(
            &boxes,
            &scores,
            &classes,
            &[0, 1, 32, 33, n, n + 10, usize::MAX],
            &format!("n={n}"),
        );
    }
}

#[test]
fn iou_ties_overflow_and_every_threshold_sign_match_reference() {
    // Integer boxes on a small grid put many IoUs exactly on 1/3 and 1/2. The last boxes have areas that overflow
    // `f32`, where the union is infinite or NaN.
    let mut s = 0x71E5_0001u64;
    let mut boxes: Vec<_> = (0..190)
        .map(|_| {
            let mut v = || (lcg(&mut s) * 5.0).floor();
            let (x, y) = (v(), v());
            b(x, y, x + v(), y + v())
        })
        .collect();
    boxes.extend([
        b(-1e20, -1e20, 1e20, 1e20),
        b(0., 0., 1e20, 1e20),
        b(-3e38, -3e38, 3e38, 3e38),
        b(1., 1., 3e38, 2.),
    ]);
    let scores: Vec<_> = (0..boxes.len()).map(|i| ((i * 31) % 17) as f32 * 0.05).collect();
    let classes: Vec<_> = (0..boxes.len()).map(|i| (i % 3) as u32).collect();
    for thr in [f32::NEG_INFINITY, -0.1, -0.0, 0.0, 1e-30, 1.0 / 3.0, 0.5, 1.0, f32::INFINITY, f32::NAN] {
        for (cap, agnostic, own) in
            [(20, false, false), (20, false, true), (20, true, true), (400, true, false)]
        {
            for diou in [false, true] {
                assert_eq!(
                    kernel::batched_nms_inner(&boxes, &scores, &classes, thr, cap, agnostic, own, diou),
                    naive_batched_ref(&boxes, &scores, &classes, thr, cap, agnostic, own, diou),
                    "thr={thr} cap={cap} ag={agnostic} own={own} diou={diou}"
                );
            }
        }
    }
}

/// Concentric boxes have DIoU = IoU, so a height a few units of roundoff around `thr` times the winner's lands on
/// both sides of the threshold. That is where a too tight `f32` prefilter would drop a box the exact check removes.
#[test]
fn diou_prefilter_keeps_every_box_near_the_threshold() {
    let mut removed = 0;
    for thr in [0.0f32, 1e-20, 1e-7, 1e-6, 2e-6, 0.3, 0.5, 0.7, 0.95, 1.0] {
        for size in [1e-22f32, 1e-16, 1e-3, 1.0, 37.3, 5e3, 1e10, 8e18, 1e19] {
            for shift in [0.0f32, 3.7, 1021.3] {
                let (cx, cy) = (shift * size, shift * size * 0.77);
                let winner = b(cx - size, cy - size * 0.6, cx + size, cy + size * 0.6);
                let mut boxes = vec![winner];
                for step in -24i32..=24 {
                    let h = size * 0.6 * thr * (1.0 + step as f32 * f32::EPSILON);
                    boxes.push(b(winner.x1, cy - h, winner.x2, cy + h));
                }
                let n = boxes.len();
                // One winner against all others: the reference is the exact DIoU itself.
                let (kept, owner) = diou_nms_sorted_with_owner(&boxes, thr, 1);
                assert_eq!(kept, [0]);
                for i in 1..n {
                    let hit = crate::boxes::iou(&winner, &boxes[i], crate::boxes::IouKind::Diou) > thr;
                    assert_eq!(owner[i] == 0, hit, "thr={thr} size={size} shift={shift} box {i}");
                    removed += usize::from(hit);
                }
            }
        }
    }
    assert!(removed > 1000, "the cases must reach both sides of the threshold, removed {removed}");
}

#[test]
fn candidate_extraction_matches_a_plain_scan() {
    let mut s = 0xCA4D_1DA7u64;
    let special =
        [0.25, 0.25f32.next_down(), 0.25f32.next_up(), f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0];
    let per_class = |v: &[(u32, f32)]| Some(v.iter().copied().collect());
    for nc in [1usize, 2, 15, 16, 17, 33, 80] {
        let (a, stride) = (300usize, nc + 4);
        let data: Vec<f32> = (0..a * stride)
            .map(|i| match (i / stride) % 3 {
                // Quiet rows, rows with one or two scores at the threshold, and busy rows.
                0 => lcg(&mut s) * 0.05,
                1 if lcg(&mut s) * (nc as f32) < 1.5 => special[(lcg(&mut s) * 7.0) as usize],
                1 => lcg(&mut s) * 0.05,
                _ => lcg(&mut s) * 0.5,
            })
            .collect();
        let base = NmsConfig { conf: 0.25, ..Default::default() };
        for cfg in [
            base.clone(),
            NmsConfig { conf_inclusive: true, ..base.clone() },
            NmsConfig { classes: Some(vec![0, 16, 40]), ..base.clone() },
            NmsConfig { nms_kind: NmsKind::SoftLinear, ..base.clone() },
            NmsConfig { per_class_conf: per_class(&[(0, 0.4), (1, 0.01), (16, 0.3)]), ..base.clone() },
            NmsConfig { per_class_conf: per_class(&[(0, f32::NAN), (1, 0.3)]), ..base.clone() },
            NmsConfig { conf: f32::NAN, ..base.clone() },
            NmsConfig { conf: -1.0, ..base.clone() },
        ] {
            for multi_label in [false, true] {
                let cfg = NmsConfig { multi_label, ..cfg.clone() };
                let ok = |s: f32, c: usize| {
                    (!cfg.nms_kind.is_soft() || s.is_finite()) && cand_allowed(&cfg, s, c as u32)
                };
                let mut want = Vec::new();
                for i in 0..a {
                    let row = &data[i * stride + 4..][..nc];
                    if multi_label {
                        want.extend((0..nc).filter(|&c| ok(row[c], c)).map(|c| (i, c, row[c].to_bits())));
                        continue;
                    }
                    let mut best: Option<usize> = None;
                    for c in (0..nc).filter(|&c| !cfg.nms_kind.is_soft() || row[c].is_finite()) {
                        if best.is_none_or(|b| row[c] > row[b]) {
                            best = Some(c);
                        }
                    }
                    want.extend(best.filter(|&c| ok(row[c], c)).map(|c| (i, c, row[c].to_bits())));
                }
                let got: Vec<_> = extract_candidates(&data, a, nc, stride, 4, &cfg)
                    .iter()
                    .map(|c| (c.idx as usize, c.class as usize, c.score.to_bits()))
                    .collect();
                assert_eq!(got, want, "nc={nc} cfg={cfg:?}");
            }
        }
    }
}

#[test]
fn crowded_nms_settles_on_any_prefix_step() {
    // Clusters of 40 identical boxes in score order: the winners are 40 ranks apart, so each cap needs another
    // number of prefix extensions, up to the full list. The second half is noise below every cluster.
    let n = 2000;
    let mut s = 0xC10D_0040u64;
    let boxes: Vec<_> = (0..n)
        .map(|i| {
            let x = if i < n / 2 { (i / 40) as f32 * 30. } else { (lcg(&mut s) * 30.0).floor() * 25. };
            b(x, 0., x + 20., 20.)
        })
        .collect();
    let scores: Vec<_> = (0..n).map(|i| if i < n / 2 { 1.0 - (i / 8) as f32 * 1e-3 } else { 0.2 }).collect();
    let classes: Vec<_> = (0..n).map(|i| (i / 40 % 2) as u32).collect();
    check_batched_parity(&boxes, &scores, &classes, &[1, 2, 3, 7, 20, 60, 400], "crowded");
}

#[test]
fn candidate_cap_keeps_the_best_in_order() {
    let mut s = 0xCA9_0001u64;
    let odd = [f32::NAN, -f32::NAN, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, -0.5];
    for n in [1usize, 5, 200] {
        let cands: Vec<Cand> = (0..n as u32)
            .map(|i| {
                let v = (lcg(&mut s) * 14.0) as usize;
                let score = odd.get(v).copied().unwrap_or((lcg(&mut s) * 6.0).floor() / 6.0);
                Cand { score, idx: i / 3, class: i % 3 }
            })
            .collect();
        let bits = |v: &[Cand]| v.iter().map(|c| (c.idx, c.class, c.score.to_bits())).collect::<Vec<_>>();
        for max in [0, 1, 2, n / 2, n - 1, n, n + 1] {
            let mut want = cands.clone();
            want.sort_by(|a, b| kernel::nan_last(b.score).total_cmp(&kernel::nan_last(a.score)));
            want.truncate(max);
            want.sort_by_key(|c| (c.idx, c.class));
            let mut got = cands.clone();
            cap_candidates(&mut got, max, |&c| c);
            assert_eq!(bits(&got), bits(&want), "n={n} max={max}");
        }
    }
}

#[test]
fn shuffled_pairs_give_the_result_of_ordered_ones() {
    // Equal scores everywhere, so the result depends on the order that the sort restores. The largest ids use every
    // bit of the packed key.
    let mut s = 0x5EED_9A17u64;
    let boxes: Vec<_> =
        (0..64).map(|i| b((i % 8) as f32 * 6., (i / 8) as f32 * 6., (i % 8) as f32 * 6. + 9., 60.)).collect();
    for ids in [[0u32, 1, 40, 79], [3, 1024, 70_000, u32::MAX]] {
        for (anchors, anchor_of) in [(200u32, 1u32), (900, 4_000_000)] {
            let pairs: Vec<_> = (0..anchors)
                .flat_map(|a| ids.map(|c| (a * anchor_of, c)))
                .map(|(a, c)| (a, c, (lcg(&mut s) * 4.0).floor() * 0.25))
                .collect();
            let mut shuffled = pairs.clone();
            for k in (1..shuffled.len()).rev() {
                shuffled.swap(k, (lcg(&mut s) * (k + 1) as f32) as usize);
            }
            let bbox = |a: u32| boxes[(a / anchor_of) as usize % boxes.len()];
            let cfg = NmsConfig { conf: 0.1, max_det: 50, ..NmsConfig::val() };
            let want = nms_sorted_pairs(pairs, bbox, DflInputs::default(), &cfg);
            assert!(want.len() > 20);
            assert_eq!(non_max_suppression_pairs(shuffled, bbox, &cfg), want);
        }
    }
}

#[test]
fn capped_nms_all_tail_owned_nan_scores_boxes_and_fusion_parity() {
    let n = 128;
    let mut boxes: Vec<_> =
        (0..n).map(|i| if i % 2 == 0 { b(0., 0., 4., 4.) } else { b(20., 0., 24., 4.) }).collect();
    let classes: Vec<_> = (0..n).map(|i| (i % 2) as u32).collect();
    let mut scores: Vec<_> = (0..n).map(|i| 0.5 - i as f32 * 1e-3).collect();
    check_batched_parity(&boxes, &scores, &classes, &[8], "tail_owned");
    assert_eq!(kernel::batched_nms_inner(&boxes, &scores, &classes, 0.5, 8, false, true, false).0.len(), 2);

    for (i, s) in scores.iter_mut().enumerate().skip(6) {
        *s = [f32::NAN, -f32::NAN, f32::NEG_INFINITY][i % 3];
    }
    (boxes[4], boxes[120]) = (b(f32::NAN, 0., 4., 4.), b(0., f32::NAN, 4., 4.));
    check_batched_parity(&boxes, &scores, &classes, &[4, 10], "nan_straddle");

    // End-to-end SEBF + ELC fusion parity under the capped path: NMS keeps 300 of 401 boxes, and the 10 best by their
    // new scores are returned.
    let (m, max_det, iou_thr) = (1604usize, 10usize, 0.5f32);
    let fboxes: Vec<_> = (0..m)
        .map(|i| {
            let x = (i % 401) as f32 * 12. + (i / 401) as f32 * 0.25;
            b(x, 0., x + 10., 10.)
        })
        .collect();
    let fscores: Vec<_> = (0..m).map(|i| 0.2 + ((i * 11) % 17) as f32 * 0.04).collect();
    let fclasses: Vec<_> = (0..m).map(|i| (i % 3) as u32).collect();
    let dets: Vec<_> = (0..m).map(|i| det(fboxes[i], fscores[i], fclasses[i])).collect();
    for agnostic in [false, true] {
        let cfg = NmsConfig {
            conf: 0.01,
            iou: iou_thr,
            max_det,
            agnostic,
            fusion: BoxFusion::Sebf,
            fusion_iou: 0.5,
            score: ScoreRule::Elc,
            ..Default::default()
        };
        let got = nms_detections(&dets, &cfg);
        let (kept, own) =
            naive_batched_ref(&fboxes, &fscores, &fclasses, iou_thr, MIN_RESCORED, agnostic, true, false);
        assert_eq!(kept.len(), MIN_RESCORED);
        let own = own.unwrap();
        let fused =
            fuse_boxes_sebf(&kept, &fboxes, &fscores, &fclasses, agnostic, 0.5, Some(&own), iou_thr, None);
        let score_own = (!agnostic).then_some(own.as_slice());
        let new_scores = elc_scores(&kept, &fboxes, &fscores, &fclasses, score_own, iou_thr);
        let mut want: Vec<_> =
            kept.iter().enumerate().map(|(i, &k)| det(fused[i], new_scores[i], fclasses[k])).collect();
        want.sort_by(|a, b| b.score.total_cmp(&a.score));
        want.truncate(max_det);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(
                (g.class, g.score.to_bits(), g.bbox.to_array().map(f32::to_bits)),
                (w.class, w.score.to_bits(), w.bbox.to_array().map(f32::to_bits))
            );
        }
    }
}

fn naive_soft_nms_ref(
    boxes: &[Xyxy],
    scores: &[f32],
    iou_thr: f32,
    score_thr: f32,
    sigma: Option<f32>,
    limit: usize,
) -> Vec<(usize, f32)> {
    let (iou_thr64, sigma64) = (iou_thr as f64, sigma.map(|s| s as f64));
    let mut work = scores.to_vec();
    let mut active: Vec<usize> =
        (0..boxes.len()).filter(|&i| work[i].is_finite() && work[i] > score_thr).collect();
    let mut kept = Vec::new();
    while kept.len() < limit && !active.is_empty() {
        let (mut bp, mut bi) = (0, active[0]);
        let mut bs = work[bi];
        for (pos, &idx) in active.iter().enumerate().skip(1) {
            if work[idx] > bs || (work[idx] == bs && idx < bi) {
                (bp, bi, bs) = (pos, idx, work[idx]);
            }
        }
        active.swap_remove(bp);
        if !bs.is_finite() || bs <= score_thr {
            continue;
        }
        kept.push((bi, bs));
        if kept.len() == limit || !boxes[bi].is_finite() {
            continue;
        }
        let (ax1, ay1, ax2, ay2) = boxes[bi].collapsed_f64();
        let mut pos = active.len();
        while pos > 0 {
            pos -= 1;
            let idx = active[pos];
            let cur = work[idx];
            if cur <= 0.0 || !boxes[idx].is_finite() {
                continue;
            }
            let (bx1, by1, bx2, by2) = boxes[idx].collapsed_f64();
            let (ix1, iy1, ix2, iy2) = (ax1.max(bx1), ay1.max(by1), ax2.min(bx2), ay2.min(by2));
            let (iw, ih) = ((ix2 - ix1).max(0.0), (iy2 - iy1).max(0.0));
            let decayed = if iw == 0.0 || ih == 0.0 {
                cur
            } else {
                let inter = iw * ih;
                let (dw_a, dh_a) = ((ix1 - ax1) + (ax2 - ix2), (iy1 - ay1) + (ay2 - iy2));
                let (dw_b, dh_b) = ((ix1 - bx1) + (bx2 - ix2), (iy1 - by1) + (by2 - iy2));
                let deficit = (dw_a * ih + iw * dh_a + dw_a * dh_a) + (dw_b * ih + iw * dh_b + dw_b * dh_b);
                let union = inter + deficit;
                let ov = if union > 0.0 { (inter / union).clamp(0.0, 1.0) } else { 0.0 };
                match sigma64 {
                    Some(s) if ov > 0.0 => (cur as f64 * (-(ov * ov) / s).exp()) as f32,
                    None if ov > iou_thr64 => (cur as f64 * (deficit / union)) as f32,
                    _ => cur,
                }
            };
            work[idx] = decayed;
            if !decayed.is_finite() || decayed <= score_thr {
                active.swap_remove(pos);
            }
        }
    }
    kept
}

#[test]
fn soft_nms_and_diou_avx2_match_naive_reference_bit_exact() {
    let mut s = 0x50F7_D100u64;
    let mut boxes: Vec<Xyxy> = (0..180)
        .map(|i| match i {
            5 => b(10., 10., 10., 10.),
            11 => b(30., 30., 10., 10.),
            23 => b(f32::NAN, 0., 20., 20.),
            37 => b(0., f32::INFINITY, 20., 20.),
            _ => {
                let (x, y) = (lcg(&mut s) * 180.0, lcg(&mut s) * 180.0);
                b(x, y, x + 6.0 + lcg(&mut s) * 40.0, y + 6.0 + lcg(&mut s) * 40.0)
            }
        })
        .collect();
    let scores: Vec<f32> = (0..boxes.len())
        .map(|i| match i {
            17 => f32::NAN,
            29 => f32::INFINITY,
            41 => -0.0,
            _ => (lcg(&mut s) * 20.0).floor() / 20.0,
        })
        .collect();
    let to_bits = |v: Vec<(usize, f32)>| v.into_iter().map(|(i, sc)| (i, sc.to_bits())).collect::<Vec<_>>();
    for sigma in [None, Some(0.5), Some(0.2)] {
        for thr in [0.0, 0.15, 0.5] {
            for limit in [10, 50, boxes.len()] {
                let got = soft_nms_sorted(&boxes, &scores, 0.45, thr, sigma, limit);
                let want = naive_soft_nms_ref(&boxes, &scores, 0.45, thr, sigma, limit);
                assert_eq!(to_bits(got), to_bits(want), "sigma={sigma:?} thr={thr} limit={limit}");
            }
        }
    }

    // Exercise AVX2 DIoU-NMS across vector tail lengths (16-lane, 8-lane, scalar tail) with
    // finite-only boxes (triggers `suppress_diou_avx2`) and inverted/zero-area boxes.
    boxes.retain(|bx| bx.is_finite());
    let finite_scores: Vec<f32> = (0..boxes.len()).map(|i| 0.99 - i as f32 * 0.004).collect();
    let classes: Vec<u32> = (0..boxes.len()).map(|i| (i % 4) as u32).collect();
    for n in [1usize, 7, 8, 9, 15, 16, 17, 33, boxes.len()] {
        for thr in [-0.2f32, 0.0, 0.45, 0.7] {
            for agnostic in [false, true] {
                for own in [false, true] {
                    assert_eq!(
                        kernel::batched_nms_inner(
                            &boxes[..n],
                            &finite_scores[..n],
                            &classes[..n],
                            thr,
                            40,
                            agnostic,
                            own,
                            true
                        ),
                        naive_batched_ref(
                            &boxes[..n],
                            &finite_scores[..n],
                            &classes[..n],
                            thr,
                            40,
                            agnostic,
                            own,
                            true
                        ),
                        "diou n={n} thr={thr} ag={agnostic} own={own}"
                    );
                }
            }
        }
    }
}

#[test]
fn diou_nms_non_finite_boxes_match_reference() {
    const BAD: [f32; 3] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let mut s = 0xD10F_1217u64;
    let mut boxes: Vec<Xyxy> = (0..60)
        .map(|_| {
            let (x, y) = (lcg(&mut s) * 60.0, lcg(&mut s) * 60.0);
            b(x, y, x + 10.0 + lcg(&mut s) * 30.0, y + 10.0 + lcg(&mut s) * 30.0)
        })
        .collect();
    // Each bad value in each coordinate, from the top-scoring box (a non-finite winner) onward.
    for (k, bx) in boxes.iter_mut().step_by(4).take(12).enumerate() {
        let v = BAD[k % 3];
        match k / 3 {
            0 => bx.x1 = v,
            1 => bx.y1 = v,
            2 => bx.x2 = v,
            _ => bx.y2 = v,
        }
    }
    boxes.push(b(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::INFINITY));
    let scores: Vec<f32> = (0..boxes.len()).map(|i| 0.99 - i as f32 * 0.01).collect();
    let classes: Vec<u32> = (0..boxes.len()).map(|i| (i % 2) as u32).collect();
    for thr in [-0.2f32, 0.0, 0.45] {
        for agnostic in [false, true] {
            for own in [false, true] {
                let n = boxes.len();
                assert_eq!(
                    kernel::batched_nms_inner(&boxes, &scores, &classes, thr, n, agnostic, own, true),
                    naive_batched_ref(&boxes, &scores, &classes, thr, n, agnostic, own, true),
                    "thr={thr} agnostic={agnostic} own={own}"
                );
            }
        }
    }
}

#[test]
fn a_small_max_det_gives_the_first_boxes_of_the_default_result() {
    // Crowded boxes of two classes: the score rules reorder them and push some below `conf`.
    let mut state = 11;
    let mut next = |from: f32, size: f32| from + lcg(&mut state) * size;
    let dets: Vec<_> = (0..900)
        .map(|i| {
            let (x, y, w, h) = (next(0., 300.), next(0., 300.), next(20., 40.), next(20., 40.));
            det(b(x, y, x + w, y + h), next(0.05, 0.9), i % 2)
        })
        .collect();
    let precision: Vec<_> = dets.iter().map(|_| [(); 4].map(|()| next(0.2, 2.))).collect();
    let entropy: Vec<_> = dets.iter().map(|_| next(0.2, 2.)).collect();
    let strides: Vec<_> = (0..dets.len()).map(|i| [8., 16., 32.][i % 3]).collect();
    let run = |cfg: &NmsConfig| {
        let dfl = DflInputs {
            precision: Some(&precision),
            bin_precision: Some(&precision),
            entropy: Some(&entropy),
            strides: Some(&strides),
            ..Default::default()
        };
        let cand = |(i, d): (usize, &Detection)| Cand { score: d.score, idx: i as u32, class: d.class };
        finish(dets.iter().enumerate().map(cand).collect(), cfg, |i| dets[i as usize].bbox, dfl)
    };
    for score in [
        ScoreRule::None,
        ScoreRule::Consensus,
        ScoreRule::Elc,
        ScoreRule::DflConsensus,
        ScoreRule::DflRepulse,
        ScoreRule::DflCgr,
        ScoreRule::DflCgrDiou,
        ScoreRule::DflLoop,
        ScoreRule::DflRank,
    ] {
        for fusion in [BoxFusion::None, BoxFusion::Vote, BoxFusion::Dfl, BoxFusion::Sebf, BoxFusion::W2] {
            for agnostic in [false, true] {
                let cfg = NmsConfig { conf: 0.3, iou: 0.6, fusion, score, agnostic, ..Default::default() };
                let all = run(&cfg);
                assert!(all.len() > 50, "{score:?} {fusion:?} agnostic={agnostic}: {}", all.len());
                for max_det in [0, 1, 2, 7, 50, all.len() - 1, all.len(), 299] {
                    let some = run(&NmsConfig { max_det, ..cfg.clone() });
                    let want = &all[..max_det.min(all.len())];
                    assert_eq!(some, want, "{score:?} {fusion:?} agnostic={agnostic} max_det={max_det}");
                }
            }
        }
    }
}
