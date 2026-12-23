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

fn input_of(eligible: Vec<SplitCandidate>, unlabeled: u64, unreviewed: u64) -> SplitInput {
    SplitInput {
        total_images: eligible.len() as u64 + unlabeled + unreviewed,
        excluded_unlabeled: unlabeled,
        excluded_unreviewed: unreviewed,
        eligible,
        unreviewed_reserved_test: Vec::new(),
    }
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

fn uniform_sig(val: u8) -> [u8; LUMA_GRID_LEN] {
    [val; LUMA_GRID_LEN]
}

fn stationary_court_image(player_x: u32, player_y: u32) -> folo_data::Image {
    let (w, h) = (800u32, 450u32);
    let mut data = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            // Smooth horizontal court gradient so 9x8 global dHash is completely dominated by background.
            let base = (40 + (x * 160 / w)) as u8;
            let idx = ((y * w + x) * 3) as usize;
            data[idx] = base;
            data[idx + 1] = base.saturating_add(12);
            data[idx + 2] = base.saturating_sub(15);
        }
    }
    // Paint a small moving player (~40x70 px) contrasting against the court.
    for y in player_y..(player_y + 70).min(h) {
        for x in player_x..(player_x + 40).min(w) {
            let idx = ((y * w + x) * 3) as usize;
            data[idx] = 245;
            data[idx + 1] = 20;
            data[idx + 2] = 20;
        }
    }
    folo_data::Image { width: w, height: h, data }
}

#[test]
fn luma_grid_64x36_matches_exact_formula_and_keeps_fixed_camera_motion_distinct() {
    // Tiny image (< 64x36) fallback never panics and computes exact rounded BT.601 luma.
    let tiny = folo_data::Image { width: 8, height: 6, data: [100, 150, 200].repeat(48) };
    let expected = ((77u64 * 100 + 150 * 150 + 29 * 200 + 128) / 256) as u8;
    let tiny_grid = luma_grid_64x36(&tiny);
    assert!(tiny_grid.iter().all(|&v| v == expected));

    // Boundary check: exactly 6 differing cells -> near duplicate; 7th differing cell -> distinct.
    let a = uniform_sig(100);
    let mut b = a;
    b[..LUMA_MAX_DIFF_CELLS].fill(100 + LUMA_CELL_DIFF_THRESH);
    assert!(luma_grids_near_duplicate(&a, &b));
    b[LUMA_MAX_DIFF_CELLS] = 100 + LUMA_CELL_DIFF_THRESH;
    assert!(!luma_grids_near_duplicate(&a, &b));

    // Real stationary 800x450 background + moving player: 9x8 global dHash collapses within default
    // threshold 6, yet 64x36 local luminance detects the moving subject cleanly!
    let f1 = stationary_court_image(120, 180);
    let f2 = stationary_court_image(540, 200);
    let h1 = folo_data::dhash_image(&f1);
    let h2 = folo_data::dhash_image(&f2);
    assert!(
        folo_data::hamming_distance(h1, h2) <= 6,
        "global 9x8 dHash collapses fixed-camera motion (got dist {})",
        folo_data::hamming_distance(h1, h2)
    );
    let g1 = luma_grid_64x36(&f1);
    let g2 = luma_grid_64x36(&f2);
    assert!(!luma_grids_near_duplicate(&g1, &g2));

    // In video mode (temporal_blocks -> dedup_local_luma defaults true), both frames stay distinct.
    let plan_video = plan_dataset_split(
        input_of(
            vec![
                cand("f1.jpg", Some("game.mp4"), Some(0), h1, Some(g1), Some(Split::Train)),
                cand("f2.jpg", Some("game.mp4"), Some(60_000), h2, Some(g2), Some(Split::Val)),
            ],
            0,
            0,
        ),
        &LabelDatasetRequest {
            val_fraction: 0.5,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            guard_gap_s: Some(15.0),
            dedup_dhash_distance: Some(6),
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!((plan_video.summary.train_images, plan_video.summary.val_images), (1, 1));
    assert_eq!(plan_video.summary.excluded_near_duplicates, 0);

    // Classic pure dHash mode (dedup_local_luma: Some(false)) still collapses dHash collisions.
    let plan_classic = plan_dataset_split(
        input_of(
            vec![
                cand("f1.jpg", Some("game.mp4"), Some(0), h1, Some(g1), Some(Split::Train)),
                cand("f2.jpg", Some("game.mp4"), Some(60_000), h2, Some(g2), Some(Split::Val)),
            ],
            0,
            0,
        ),
        &LabelDatasetRequest {
            val_fraction: 0.5,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            guard_gap_s: Some(15.0),
            dedup_dhash_distance: Some(6),
            dedup_local_luma: Some(false),
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!((plan_classic.summary.train_images, plan_classic.summary.val_images), (1, 0));
    assert_eq!(plan_classic.summary.excluded_near_duplicates, 1);
}

#[test]
fn test_clips_preserves_unlisted_test_hints_and_val_clips_overrides_explicitly() {
    let make = || {
        vec![
            cand(
                "a0.jpg",
                Some("game1.mp4"),
                Some(0),
                distinct_hash(0),
                Some(uniform_sig(10)),
                Some(Split::Train),
            ),
            cand(
                "a1.jpg",
                Some("game1.mp4"),
                Some(20_000),
                distinct_hash(1),
                Some(uniform_sig(20)),
                Some(Split::Train),
            ),
            cand(
                "b0.jpg",
                Some("game2.mp4"),
                Some(0),
                distinct_hash(2),
                Some(uniform_sig(30)),
                Some(Split::Train),
            ),
            cand(
                "c0.jpg",
                Some("game3.mp4"),
                Some(0),
                distinct_hash(3),
                Some(uniform_sig(40)),
                Some(Split::Test),
            ),
        ]
    };

    // Adding game2.mp4 to test_clips MUST preserve game3.mp4's existing split_hint: test!
    let added_test = plan_dataset_split(
        input_of(make(), 0, 0),
        &LabelDatasetRequest {
            val_fraction: 0.0,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            test_clips: vec!["game2.mp4".into()],
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!(added_test.summary.train_clips, ["game1.mp4"]);
    assert_eq!(added_test.summary.test_clips, ["game2.mp4", "game3.mp4"]);

    // Explicit val_clips naming a test-hinted clip overrides it into val and emits a clear warning.
    let val_override = plan_dataset_split(
        input_of(make(), 0, 0),
        &LabelDatasetRequest {
            val_fraction: 0.25,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            val_clips: vec!["game3.mp4".into()],
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!(val_override.summary.val_clips, ["game3.mp4"]);
    assert!(val_override.summary.test_clips.is_empty());
    assert!(val_override.summary.warnings.iter().any(|w| w.contains("overridden to 'val'")));
}

#[test]
fn guard_gap_enforces_exact_boundaries_untimed_exclusion_and_val_empty_warning() {
    // 1. Exact boundary across train<->val, train<->test, and val<->test on one clip + untimed frame.
    let mut cands = vec![
        cand("t_ok.jpg", Some("c.mp4"), Some(0), distinct_hash(0), None, Some(Split::Train)),
        cand("t_edge.jpg", Some("c.mp4"), Some(15_000), distinct_hash(1), None, Some(Split::Train)),
        cand("t_close.jpg", Some("c.mp4"), Some(15_001), distinct_hash(2), None, Some(Split::Train)),
        cand("t_untimed.jpg", Some("c.mp4"), None, distinct_hash(3), None, Some(Split::Train)),
        cand("v_ok.jpg", Some("c.mp4"), Some(30_000), distinct_hash(4), None, Some(Split::Val)),
        cand("v_close_test.jpg", Some("c.mp4"), Some(40_000), distinct_hash(5), None, Some(Split::Val)),
        cand("v_untimed.jpg", Some("c.mp4"), None, distinct_hash(6), None, Some(Split::Val)),
        cand("u_test.jpg", Some("c.mp4"), Some(50_000), distinct_hash(7), None, Some(Split::Test)),
    ];
    let plan = plan_dataset_split(
        input_of(std::mem::take(&mut cands), 0, 0),
        &LabelDatasetRequest {
            val_fraction: 0.25,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            guard_gap_s: Some(15.0),
            ..Default::default()
        },
        false,
    )
    .unwrap();
    // t_untimed + v_untimed excluded (2), v_close_test excluded vs u_test (10s < 15s),
    // t_close excluded vs v_ok (14.999s < 15s), t_edge kept (exact 15.000s == 15s)!
    assert_eq!(plan.summary.excluded_guard_gap, 4);
    assert_eq!(plan.train.iter().map(|i| i.file.as_str()).collect::<Vec<_>>(), ["t_ok.jpg", "t_edge.jpg"]);
    assert_eq!(plan.val.iter().map(|i| i.file.as_str()).collect::<Vec<_>>(), ["v_ok.jpg"]);
    assert_eq!(plan.test.iter().map(|i| i.file.as_str()).collect::<Vec<_>>(), ["u_test.jpg"]);
    assert_eq!(plan.summary.min_cross_split_gap_s, Some(15.0));
    assert!(plan.summary.warnings.iter().any(|w| w.contains("untimed frame")));

    // 2. Val emptied completely by val<->test guard gap MUST emit a warning!
    let val_wiped = plan_dataset_split(
        input_of(
            vec![
                cand("t0.jpg", Some("clip_train.mp4"), Some(0), distinct_hash(0), None, Some(Split::Train)),
                cand("v0.jpg", Some("clip_hold.mp4"), Some(5_000), distinct_hash(1), None, Some(Split::Val)),
                cand(
                    "u0.jpg",
                    Some("clip_hold.mp4"),
                    Some(10_000),
                    distinct_hash(2),
                    None,
                    Some(Split::Test),
                ),
            ],
            0,
            0,
        ),
        &LabelDatasetRequest {
            val_fraction: 0.3,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            guard_gap_s: Some(15.0),
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!(
        (val_wiped.summary.train_images, val_wiped.summary.val_images, val_wiped.summary.test_images),
        (1, 0, 1)
    );
    assert!(val_wiped.summary.warnings.iter().any(|w| w.contains("Guard gap") && w.contains("validation")));

    // 3. Tiny positive guard_gap_s (< 1e-9) blocks identical timestamps, and fractional ms gaps
    //    (e.g. 0.0010000005s) strictly exclude 1ms separations via direct seconds comparison.
    let tiny_gap = plan_dataset_split(
        input_of(
            vec![
                cand("t0.jpg", Some("c.mp4"), Some(0), distinct_hash(0), None, Some(Split::Train)),
                cand("t1.jpg", Some("c.mp4"), Some(5_000), distinct_hash(1), None, Some(Split::Train)),
                cand("v0.jpg", Some("c.mp4"), Some(5_000), distinct_hash(2), None, Some(Split::Val)),
            ],
            0,
            0,
        ),
        &LabelDatasetRequest {
            val_fraction: 0.3,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            guard_gap_s: Some(1e-10),
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!(
        (tiny_gap.summary.train_images, tiny_gap.summary.val_images, tiny_gap.summary.excluded_guard_gap),
        (1, 1, 1)
    );
    assert!(within_guard_gap(0, 1, 0.001_000_000_5));
    assert!(!within_guard_gap(0, 15_000, 15.0));
    assert!(!within_guard_gap(0, 300, 0.3));

    // 4. Mixed untimed shared clips: untimed `train` on clip_a (shared with `test`) is dropped to
    // protect `test`, and untimed `train` on clip_b (shared with `val`) cannot leak alongside `val`.
    let mixed_untimed = plan_dataset_split(
        input_of(
            vec![
                cand("ta.jpg", Some("clip_a.mp4"), None, distinct_hash(0), None, Some(Split::Train)),
                cand("tb.jpg", Some("clip_b.mp4"), None, distinct_hash(1), None, Some(Split::Train)),
                cand("vb.jpg", Some("clip_b.mp4"), Some(5_000), distinct_hash(2), None, Some(Split::Val)),
                cand("ua.jpg", Some("clip_a.mp4"), Some(5_000), distinct_hash(3), None, Some(Split::Test)),
            ],
            0,
            0,
        ),
        &LabelDatasetRequest {
            val_fraction: 0.25,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            guard_gap_s: Some(15.0),
            ..Default::default()
        },
        false,
    )
    .unwrap();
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

    // 5. Untimed reserved `test` frame MUST NOT be evicted when `train`/`val` frames share its clip;
    //    conflicting lower-priority frames on that clip are excluded instead with an explicit warning.
    let untimed_test = plan_dataset_split(
        input_of(
            vec![
                cand("t_other.jpg", Some("other.mp4"), Some(0), distinct_hash(0), None, Some(Split::Train)),
                cand("t_shared.jpg", Some("shared.mp4"), Some(0), distinct_hash(1), None, Some(Split::Train)),
                cand(
                    "v_shared.jpg",
                    Some("shared.mp4"),
                    Some(30_000),
                    distinct_hash(2),
                    None,
                    Some(Split::Val),
                ),
                cand("u_untimed.jpg", Some("shared.mp4"), None, distinct_hash(3), None, Some(Split::Test)),
            ],
            0,
            0,
        ),
        &LabelDatasetRequest {
            val_fraction: 0.25,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            guard_gap_s: Some(15.0),
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!(
        (
            untimed_test.summary.train_images,
            untimed_test.summary.val_images,
            untimed_test.summary.test_images,
            untimed_test.summary.excluded_guard_gap,
        ),
        (1, 0, 1, 2)
    );
    assert_eq!(untimed_test.test.iter().map(|i| i.file.as_str()).collect::<Vec<_>>(), ["u_untimed.jpg"]);
    assert!(untimed_test.summary.warnings.iter().any(|w| w.contains("reserved untouched test frame")));

    // 6. Preview reports unmatched clip warnings even when eligible is empty or all frames are test.
    let empty_elig = plan_dataset_split(
        input_of(Vec::new(), 0, 2),
        &LabelDatasetRequest {
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            val_clips: vec!["missing_val.mp4".into()],
            test_clips: vec!["missing_test.mp4".into()],
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert!(empty_elig.summary.warnings.iter().any(|w| w.contains("missing_val.mp4")));
    assert!(empty_elig.summary.warnings.iter().any(|w| w.contains("missing_test.mp4")));

    let all_test = plan_dataset_split(
        input_of(
            vec![cand("u0.jpg", Some("only_test.mp4"), Some(0), distinct_hash(0), None, Some(Split::Test))],
            0,
            0,
        ),
        &LabelDatasetRequest {
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            val_clips: vec!["missing_val.mp4".into()],
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert!(all_test.summary.warnings.iter().any(|w| w.contains("missing_val.mp4")));
}

#[test]
fn fallback_filename_order_emits_unknown_frame_order_warning() {
    let plan = plan_dataset_split(
        input_of(
            vec![
                cand("z.jpg", Some("clip.mp4"), None, distinct_hash(0), None, None),
                cand("a.jpg", Some("clip.mp4"), None, distinct_hash(1), None, None),
                cand("m.jpg", Some("clip.mp4"), None, distinct_hash(2), None, None),
            ],
            0,
            0,
        ),
        &LabelDatasetRequest {
            val_fraction: 0.34,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert!(plan.summary.warnings.iter().any(|w| w.contains("filename order")));

    // Mixed timestamps with complete frame_index MUST order consistently by frame_index (no out-of-order tail!).
    let mut f0 = cand("f0.jpg", Some("clip.mp4"), Some(0), distinct_hash(0), None, None);
    let mut f10 = cand("f10.jpg", Some("clip.mp4"), None, distinct_hash(1), None, None);
    let mut f20 = cand("f20.jpg", Some("clip.mp4"), Some(2_000), distinct_hash(2), None, None);
    f0.provenance.as_deref_mut().unwrap().frame_index = Some(0);
    f10.provenance.as_deref_mut().unwrap().frame_index = Some(10);
    f20.provenance.as_deref_mut().unwrap().frame_index = Some(20);
    let by_index = plan_dataset_split(
        input_of(vec![f20, f0, f10], 0, 0),
        &LabelDatasetRequest {
            val_fraction: 0.34,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!(by_index.train.iter().map(|i| i.file.as_str()).collect::<Vec<_>>(), ["f0.jpg", "f10.jpg"]);
    assert_eq!(by_index.val.iter().map(|i| i.file.as_str()).collect::<Vec<_>>(), ["f20.jpg"]);
    assert!(by_index.summary.warnings.is_empty(), "{:?}", by_index.summary.warnings);

    // Partial timestamps AND incomplete frame_index cannot guarantee chronology -> warn + filename order.
    let mut m0 = cand("01.jpg", Some("clip.mp4"), Some(0), distinct_hash(0), None, None);
    let mut m1 = cand("02.jpg", Some("clip.mp4"), None, distinct_hash(1), None, None);
    let m2 = cand("03.jpg", Some("clip.mp4"), Some(2_000), distinct_hash(2), None, None);
    m0.provenance.as_deref_mut().unwrap().frame_index = None;
    m1.provenance.as_deref_mut().unwrap().frame_index = Some(10);
    let mixed = plan_dataset_split(
        input_of(vec![m2, m0, m1], 0, 0),
        &LabelDatasetRequest {
            val_fraction: 0.34,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!(mixed.val.iter().map(|i| i.file.as_str()).collect::<Vec<_>>(), ["03.jpg"]);
    assert!(mixed.summary.warnings.iter().any(|w| w.contains("filename order")));
}

#[test]
fn exact_copies_across_different_clip_ids_are_always_blocked_and_protect_reserved_test() {
    let mut a = cand(
        "a.jpg",
        Some("clip_a.mp4"),
        Some(0),
        distinct_hash(0),
        Some(uniform_sig(80)),
        Some(Split::Train),
    );
    let mut b = cand(
        "b.jpg",
        Some("clip_b.mp4"),
        Some(0),
        distinct_hash(1),
        Some(uniform_sig(200)),
        Some(Split::Test),
    );
    a.item.sha256 = Some("same-sha".into());
    b.item.sha256 = Some("same-sha".into());
    let plan = plan_dataset_split(
        input_of(vec![a, b], 0, 0),
        &LabelDatasetRequest {
            val_fraction: 0.0,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            dedup_dhash_distance: Some(6),
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!(
        (plan.summary.train_images, plan.summary.test_images, plan.summary.excluded_near_duplicates),
        (0, 1, 1)
    );
    assert!(plan.summary.warnings.iter().any(|w| w.contains("reserved untouched test set")));

    // Same-clip guard gap also protects reserved `test` frames when all `train` frames collide.
    let gap_plan = plan_dataset_split(
        input_of(
            vec![
                cand("t0.jpg", Some("short.mp4"), Some(0), distinct_hash(0), None, Some(Split::Train)),
                cand("u0.jpg", Some("short.mp4"), Some(5_000), distinct_hash(1), None, Some(Split::Test)),
            ],
            0,
            0,
        ),
        &LabelDatasetRequest {
            val_fraction: 0.0,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            guard_gap_s: Some(30.0),
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!(
        (gap_plan.summary.train_images, gap_plan.summary.test_images, gap_plan.summary.excluded_guard_gap),
        (0, 1, 1)
    );
    assert!(gap_plan.summary.warnings.iter().any(|w| w.contains("reserved untouched test set")));
}

#[test]
fn validation_rejects_invalid_and_contradictory_options() {
    assert!(
        validate_dataset_request(&LabelDatasetRequest { val_fraction: 0.8, ..Default::default() }).is_err()
    );
    assert!(
        validate_dataset_request(&LabelDatasetRequest { val_fraction: f32::NAN, ..Default::default() })
            .is_err()
    );
    assert!(
        validate_dataset_request(&LabelDatasetRequest { guard_gap_s: Some(10.0), ..Default::default() })
            .is_err()
    );
    assert!(
        validate_dataset_request(&LabelDatasetRequest {
            val_clips: vec!["a.mp4".into()],
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        validate_dataset_request(&LabelDatasetRequest {
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            val_clips: vec!["a.mp4".into()],
            test_clips: vec!["a.mp4".into()],
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        validate_dataset_request(&LabelDatasetRequest {
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            guard_gap_s: Some(-1.0),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        validate_dataset_request(&LabelDatasetRequest {
            dedup_dhash_distance: Some(65),
            ..Default::default()
        })
        .is_err()
    );
}
