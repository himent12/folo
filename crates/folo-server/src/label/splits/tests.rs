//! Unit tests for leakage-safe video splitting, guard gaps, `64x36` local luminance verification,
//! and exact-copy protection.

use std::path::PathBuf;
use std::sync::Arc;

use folo_api::{BBox, LabelDatasetRequest, LabelImageProvenance, LabelSplitStrategy, Split};

use super::*;

fn cand(
    file: &str,
    clip: Option<&str>,
    ts_ms: Option<u64>,
    dhash: u64,
    luma_sig: Option<[u8; LUMA_GRID_LEN]>,
    split_hint: Option<Split>,
) -> SplitCandidate {
    SplitCandidate {
        item: dataset::Item {
            source: PathBuf::from(file),
            file: file.into(),
            sha256: Some(format!("sha-{file}")),
            width: 800,
            height: 450,
            boxes: vec![BBox { class: 0, x1: 2.0, y1: 2.0, x2: 20.0, y2: 20.0 }],
        },
        dhash: Some(dhash),
        luma_sig: luma_sig.map(Arc::new),
        luma_sig_path: None,
        provenance: clip.map(|c| {
            Box::new(LabelImageProvenance {
                clip: c.into(),
                timestamp_ms: ts_ms,
                frame_index: None,
                model_id: None,
                model_name: None,
                compare_model_id: None,
                compare_model_name: None,
                reasons: Vec::new(),
                detail: None,
                score: None,
                dhash: Some(format!("{dhash:016x}")),
                proposed_boxes: Some(1),
                split_hint,
            })
        }),
    }
}

crate::util::delegate_methods! {
    fn c_clip(file: &str, clip: &str, ts_ms: Option<u64>, i: u64, split: Option<Split>) -> SplitCandidate => cand(file, Some(clip), ts_ms, distinct_hash(i), None, split);
    fn c_sig(file: &str, clip: &str, ts_ms: u64, i: u64, luma: u8, split: Split) -> SplitCandidate => cand(file, Some(clip), Some(ts_ms), distinct_hash(i), Some([luma; LUMA_GRID_LEN]), Some(split));
    fn temporal_req(val_fraction: f32) -> LabelDatasetRequest => LabelDatasetRequest { val_fraction, split_strategy: LabelSplitStrategy::TemporalBlocks, ..Default::default() };
    fn plan(eligible: Vec<SplitCandidate>, req: LabelDatasetRequest) -> SplitPlan => plan_with_counts(eligible, 0, 0, req);
    fn files(items: &[dataset::Item]) -> Vec<&str> => items.iter().map(|i| i.file.as_str()).collect();
}

fn plan_with_counts(
    eligible: Vec<SplitCandidate>,
    unlabeled: u64,
    unreviewed: u64,
    req: LabelDatasetRequest,
) -> SplitPlan {
    let input = SplitInput {
        total_images: eligible.len() as u64 + unlabeled + unreviewed,
        excluded_unlabeled: unlabeled,
        excluded_unreviewed: unreviewed,
        eligible,
        unreviewed_reserved_test: Vec::new(),
    };
    plan_dataset_split(input, &req, false).unwrap()
}

fn distinct_hash(i: u64) -> u64 {
    const BASE: [u64; 12] = [
        0x0000_0000_0000_0000,
        0x0000_ffff_0000_ffff,
        0xffff_0000_ffff_0000,
        0x0f0f_0f0f_0f0f_0f0f,
        0xf0f0_f0f0_f0f0_f0f0,
        0x3333_3333_3333_3333,
        0xcccc_cccc_cccc_cccc,
        0x5555_5555_5555_5555,
        0xaaaa_aaaa_aaaa_aaaa,
        0x00ff_00ff_ff00_ff00,
        0xff00_ff00_00ff_00ff,
        0x1234_5678_9abc_def0,
    ];
    BASE[(i as usize) % BASE.len()]
}

fn stationary_court_image(player_x: u32, player_y: u32) -> folo_data::Image {
    let (w, h) = (800u32, 450u32);
    let mut data = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let base = (40 + (x * 160 / w)) as u8;
            let idx = ((y * w + x) * 3) as usize;
            data[idx..idx + 3].copy_from_slice(&[base, base.saturating_add(12), base.saturating_sub(15)]);
        }
    }
    for y in player_y..(player_y + 70).min(h) {
        for x in player_x..(player_x + 40).min(w) {
            let idx = ((y * w + x) * 3) as usize;
            data[idx..idx + 3].copy_from_slice(&[245, 20, 20]);
        }
    }
    folo_data::Image { width: w, height: h, data }
}

#[test]
fn luma_grid_64x36_matches_exact_formula_and_keeps_fixed_camera_motion_distinct() {
    let tiny = folo_data::Image { width: 8, height: 6, data: [100, 150, 200].repeat(48) };
    let expected = ((77u64 * 100 + 150 * 150 + 29 * 200 + 128) / 256) as u8;
    assert!(luma_grid_64x36(&tiny).iter().all(|&v| v == expected));

    let a = [100u8; LUMA_GRID_LEN];
    let mut b = a;
    b[..LUMA_MAX_DIFF_CELLS].fill(100 + LUMA_CELL_DIFF_THRESH);
    assert!(luma_grids_near_duplicate(&a, &b));
    b[LUMA_MAX_DIFF_CELLS] = 100 + LUMA_CELL_DIFF_THRESH;
    assert!(!luma_grids_near_duplicate(&a, &b));

    let (f1, f2) = (stationary_court_image(120, 180), stationary_court_image(540, 200));
    let (h1, h2) = (folo_data::dhash_image(&f1), folo_data::dhash_image(&f2));
    assert!(
        folo_data::hamming_distance(h1, h2) <= 6,
        "global 9x8 dHash collapses fixed-camera motion (got dist {})",
        folo_data::hamming_distance(h1, h2)
    );
    let (g1, g2) = (luma_grid_64x36(&f1), luma_grid_64x36(&f2));
    assert!(!luma_grids_near_duplicate(&g1, &g2));

    let pair = || {
        vec![
            cand("f1.jpg", Some("game.mp4"), Some(0), h1, Some(g1), Some(Split::Train)),
            cand("f2.jpg", Some("game.mp4"), Some(60_000), h2, Some(g2), Some(Split::Val)),
        ]
    };
    let base_req =
        LabelDatasetRequest { guard_gap_s: Some(15.0), dedup_dhash_distance: Some(6), ..temporal_req(0.5) };
    let plan_video = plan(pair(), base_req.clone());
    assert_eq!((plan_video.summary.train_images, plan_video.summary.val_images), (1, 1));
    assert_eq!(plan_video.summary.excluded_near_duplicates, 0);

    let plan_classic = plan(pair(), LabelDatasetRequest { dedup_local_luma: Some(false), ..base_req });
    assert_eq!((plan_classic.summary.train_images, plan_classic.summary.val_images), (1, 0));
    assert_eq!(plan_classic.summary.excluded_near_duplicates, 1);
}

#[test]
fn test_clips_preserves_unlisted_test_hints_and_val_clips_overrides_explicitly() {
    let make = || {
        vec![
            c_sig("a0.jpg", "game1.mp4", 0, 0, 10, Split::Train),
            c_sig("a1.jpg", "game1.mp4", 20_000, 1, 20, Split::Train),
            c_sig("b0.jpg", "game2.mp4", 0, 2, 30, Split::Train),
            c_sig("c0.jpg", "game3.mp4", 0, 3, 40, Split::Test),
        ]
    };

    let added_test =
        plan(make(), LabelDatasetRequest { test_clips: vec!["game2.mp4".into()], ..temporal_req(0.0) });
    assert_eq!(added_test.summary.train_clips, ["game1.mp4"]);
    assert_eq!(added_test.summary.test_clips, ["game2.mp4", "game3.mp4"]);

    let val_override =
        plan(make(), LabelDatasetRequest { val_clips: vec!["game3.mp4".into()], ..temporal_req(0.25) });
    assert_eq!(val_override.summary.val_clips, ["game3.mp4"]);
    assert!(val_override.summary.test_clips.is_empty());
    assert!(val_override.summary.warnings.iter().any(|w| w.contains("overridden to 'val'")));
}

#[test]
fn guard_gap_enforces_exact_boundaries_untimed_exclusion_and_val_empty_warning() {
    let gap_req = |vf, g| LabelDatasetRequest { guard_gap_s: Some(g), ..temporal_req(vf) };

    // 1. Exact boundary across train<->val, train<->test, and val<->test on one clip + untimed frame.
    let p1 = plan(
        vec![
            c_clip("t_ok.jpg", "c.mp4", Some(0), 0, Some(Split::Train)),
            c_clip("t_edge.jpg", "c.mp4", Some(15_000), 1, Some(Split::Train)),
            c_clip("t_close.jpg", "c.mp4", Some(15_001), 2, Some(Split::Train)),
            c_clip("t_untimed.jpg", "c.mp4", None, 3, Some(Split::Train)),
            c_clip("v_ok.jpg", "c.mp4", Some(30_000), 4, Some(Split::Val)),
            c_clip("v_close_test.jpg", "c.mp4", Some(40_000), 5, Some(Split::Val)),
            c_clip("v_untimed.jpg", "c.mp4", None, 6, Some(Split::Val)),
            c_clip("u_test.jpg", "c.mp4", Some(50_000), 7, Some(Split::Test)),
        ],
        gap_req(0.25, 15.0),
    );
    assert_eq!(p1.summary.excluded_guard_gap, 4);
    assert_eq!(files(&p1.train), ["t_ok.jpg", "t_edge.jpg"]);
    assert_eq!(files(&p1.val), ["v_ok.jpg"]);
    assert_eq!(files(&p1.test), ["u_test.jpg"]);
    assert_eq!(p1.summary.min_cross_split_gap_s, Some(15.0));
    assert!(p1.summary.warnings.iter().any(|w| w.contains("untimed frame")));

    // 2. Val emptied completely by val<->test guard gap MUST emit a warning.
    let val_wiped = plan(
        vec![
            c_clip("t0.jpg", "clip_train.mp4", Some(0), 0, Some(Split::Train)),
            c_clip("v0.jpg", "clip_hold.mp4", Some(5_000), 1, Some(Split::Val)),
            c_clip("u0.jpg", "clip_hold.mp4", Some(10_000), 2, Some(Split::Test)),
        ],
        gap_req(0.3, 15.0),
    );
    assert_eq!(
        (val_wiped.summary.train_images, val_wiped.summary.val_images, val_wiped.summary.test_images),
        (1, 0, 1)
    );
    assert!(val_wiped.summary.warnings.iter().any(|w| w.contains("Guard gap") && w.contains("validation")));

    // 3. Tiny positive guard_gap_s (< 1e-9) blocks identical timestamps, and fractional ms gaps.
    let tiny_gap = plan(
        vec![
            c_clip("t0.jpg", "c.mp4", Some(0), 0, Some(Split::Train)),
            c_clip("t1.jpg", "c.mp4", Some(5_000), 1, Some(Split::Train)),
            c_clip("v0.jpg", "c.mp4", Some(5_000), 2, Some(Split::Val)),
        ],
        gap_req(0.3, 1e-10),
    );
    assert_eq!(
        (tiny_gap.summary.train_images, tiny_gap.summary.val_images, tiny_gap.summary.excluded_guard_gap),
        (1, 1, 1)
    );
    assert!(within_guard_gap(0, 1, 0.001_000_000_5));
    assert!(!within_guard_gap(0, 15_000, 15.0));
    assert!(!within_guard_gap(0, 300, 0.3));

    // 4. Mixed untimed shared clips.
    let mixed_untimed = plan(
        vec![
            c_clip("ta.jpg", "clip_a.mp4", None, 0, Some(Split::Train)),
            c_clip("tb.jpg", "clip_b.mp4", None, 1, Some(Split::Train)),
            c_clip("vb.jpg", "clip_b.mp4", Some(5_000), 2, Some(Split::Val)),
            c_clip("ua.jpg", "clip_a.mp4", Some(5_000), 3, Some(Split::Test)),
        ],
        gap_req(0.25, 15.0),
    );
    assert_eq!(
        (
            mixed_untimed.summary.train_images,
            mixed_untimed.summary.val_images,
            mixed_untimed.summary.test_images,
            mixed_untimed.summary.excluded_guard_gap,
        ),
        (1, 0, 1, 2)
    );
    assert!(
        mixed_untimed.summary.warnings.iter().any(|w| w.contains("validation") && w.contains("Guard gap"))
    );

    // 5. Untimed reserved `test` frame MUST NOT be evicted when `train`/`val` frames share its clip.
    let untimed_test = plan(
        vec![
            c_clip("t_other.jpg", "other.mp4", Some(0), 0, Some(Split::Train)),
            c_clip("t_shared.jpg", "shared.mp4", Some(0), 1, Some(Split::Train)),
            c_clip("v_shared.jpg", "shared.mp4", Some(30_000), 2, Some(Split::Val)),
            c_clip("u_untimed.jpg", "shared.mp4", None, 3, Some(Split::Test)),
        ],
        gap_req(0.25, 15.0),
    );
    assert_eq!(
        (
            untimed_test.summary.train_images,
            untimed_test.summary.val_images,
            untimed_test.summary.test_images,
            untimed_test.summary.excluded_guard_gap,
        ),
        (1, 0, 1, 2)
    );
    assert_eq!(files(&untimed_test.test), ["u_untimed.jpg"]);
    assert!(untimed_test.summary.warnings.iter().any(|w| w.contains("reserved untouched test frame")));

    // 6. Preview reports unmatched clip warnings even when eligible is empty or all frames are test.
    let empty_elig = plan_with_counts(
        Vec::new(),
        0,
        2,
        LabelDatasetRequest {
            val_clips: vec!["missing_val.mp4".into()],
            test_clips: vec!["missing_test.mp4".into()],
            ..temporal_req(0.2)
        },
    );
    assert!(empty_elig.summary.warnings.iter().any(|w| w.contains("missing_val.mp4")));
    assert!(empty_elig.summary.warnings.iter().any(|w| w.contains("missing_test.mp4")));

    let all_test = plan(
        vec![c_clip("u0.jpg", "only_test.mp4", Some(0), 0, Some(Split::Test))],
        LabelDatasetRequest { val_clips: vec!["missing_val.mp4".into()], ..temporal_req(0.2) },
    );
    assert!(all_test.summary.warnings.iter().any(|w| w.contains("missing_val.mp4")));
}

#[test]
fn fallback_filename_order_emits_unknown_frame_order_warning() {
    let p = plan(
        vec![
            c_clip("z.jpg", "clip.mp4", None, 0, None),
            c_clip("a.jpg", "clip.mp4", None, 1, None),
            c_clip("m.jpg", "clip.mp4", None, 2, None),
        ],
        temporal_req(0.34),
    );
    assert!(p.summary.warnings.iter().any(|w| w.contains("filename order")));

    let with_fi = |file: &str, ts: Option<u64>, i: u64, fi: Option<u64>| {
        let mut c = c_clip(file, "clip.mp4", ts, i, None);
        c.provenance.as_deref_mut().unwrap().frame_index = fi;
        c
    };

    // Mixed timestamps with complete frame_index MUST order consistently by frame_index.
    let by_index = plan(
        vec![
            with_fi("f20.jpg", Some(2_000), 2, Some(20)),
            with_fi("f0.jpg", Some(0), 0, Some(0)),
            with_fi("f10.jpg", None, 1, Some(10)),
        ],
        temporal_req(0.34),
    );
    assert_eq!(files(&by_index.train), ["f0.jpg", "f10.jpg"]);
    assert_eq!(files(&by_index.val), ["f20.jpg"]);
    assert!(by_index.summary.warnings.is_empty(), "{:?}", by_index.summary.warnings);

    // Partial timestamps AND incomplete frame_index -> warn + filename order.
    let mixed = plan(
        vec![
            with_fi("03.jpg", Some(2_000), 2, None),
            with_fi("01.jpg", Some(0), 0, None),
            with_fi("02.jpg", None, 1, Some(10)),
        ],
        temporal_req(0.34),
    );
    assert_eq!(files(&mixed.val), ["03.jpg"]);
    assert!(mixed.summary.warnings.iter().any(|w| w.contains("filename order")));
}

#[test]
fn exact_copies_across_different_clip_ids_are_always_blocked_and_protect_reserved_test() {
    let mut a = c_sig("a.jpg", "clip_a.mp4", 0, 0, 80, Split::Train);
    let mut b = c_sig("b.jpg", "clip_b.mp4", 0, 1, 200, Split::Test);
    a.item.sha256 = Some("same-sha".into());
    b.item.sha256 = Some("same-sha".into());
    let p = plan(vec![a, b], LabelDatasetRequest { dedup_dhash_distance: Some(6), ..temporal_req(0.0) });
    assert_eq!(
        (p.summary.train_images, p.summary.test_images, p.summary.excluded_near_duplicates),
        (0, 1, 1)
    );
    assert!(p.summary.warnings.iter().any(|w| w.contains("reserved untouched test set")));

    let gap_plan = plan(
        vec![
            c_clip("t0.jpg", "short.mp4", Some(0), 0, Some(Split::Train)),
            c_clip("u0.jpg", "short.mp4", Some(5_000), 1, Some(Split::Test)),
        ],
        LabelDatasetRequest { guard_gap_s: Some(30.0), ..temporal_req(0.0) },
    );
    assert_eq!(
        (gap_plan.summary.train_images, gap_plan.summary.test_images, gap_plan.summary.excluded_guard_gap),
        (0, 1, 1)
    );
    assert!(gap_plan.summary.warnings.iter().any(|w| w.contains("reserved untouched test set")));
}

#[test]
fn validation_rejects_invalid_and_contradictory_options() {
    for req in [
        LabelDatasetRequest { val_fraction: 0.8, ..Default::default() },
        LabelDatasetRequest { val_fraction: f32::NAN, ..Default::default() },
        LabelDatasetRequest { guard_gap_s: Some(10.0), ..Default::default() },
        LabelDatasetRequest { val_clips: vec!["a.mp4".into()], ..Default::default() },
        LabelDatasetRequest {
            val_clips: vec!["a.mp4".into()],
            test_clips: vec!["a.mp4".into()],
            ..temporal_req(0.2)
        },
        LabelDatasetRequest { guard_gap_s: Some(-1.0), ..temporal_req(0.2) },
        LabelDatasetRequest { dedup_dhash_distance: Some(65), ..Default::default() },
    ] {
        assert!(validate_dataset_request(&req).is_err());
    }
}
