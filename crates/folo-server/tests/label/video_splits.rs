//! Video active-learning provenance uploads, model-proposed boxes (including empty frames),
//! split preview, and leakage-safe temporal-block + perceptual-dedup dataset exports.

use std::path::Path;

use axum::body::Body;
use axum::http::Request;
use folo_data::{AuditOptions, Image, ImageFormat, audit_dataset_with, encode};
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::common::dir_names_opt;
use crate::{common, fixture};

/// Synthesizes a 72x48 RGB PNG with a strongly distinct spatial gradient pattern per `seed`
/// so distinct seeds have large 64-bit `dHash` Hamming distances while identical seeds match.
fn patterned_png(seed: u32) -> Vec<u8> {
    let (w, h) = (72u32, 48u32);
    let mut data = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        let gy = y * 8 / h;
        for x in 0..w {
            let gx = x * 9 / w;
            // Deterministic pseudo-random tile brightness per (seed, gx, gy).
            let mut v = seed.wrapping_mul(0x9e37_79b9)
                ^ (gx.wrapping_mul(0x85eb_ca6b))
                ^ (gy.wrapping_mul(0xc2b2_ae35));
            v ^= v >> 16;
            v = v.wrapping_mul(0x7feb_352d);
            let luma = ((v >> 24) as u8).saturating_mul(1);
            let idx = ((y * w + x) * 3) as usize;
            data[idx] = luma;
            data[idx + 1] = luma.wrapping_add((seed as u8).wrapping_mul(13));
            data[idx + 2] = luma.wrapping_add((gx as u8).wrapping_mul(7));
        }
    }
    encode(&Image { width: w, height: h, data }, ImageFormat::Png).unwrap()
}

/// Slightly perturbs one pixel so file bytes / SHA-256 differ while perceptual `dHash` stays identical (or distance <= 1).
fn near_duplicate_png(seed: u32) -> Vec<u8> {
    let (w, h) = (72u32, 48u32);
    let mut data = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        let gy = y * 8 / h;
        for x in 0..w {
            let gx = x * 9 / w;
            let mut v = seed.wrapping_mul(0x9e37_79b9)
                ^ (gx.wrapping_mul(0x85eb_ca6b))
                ^ (gy.wrapping_mul(0xc2b2_ae35));
            v ^= v >> 16;
            v = v.wrapping_mul(0x7feb_352d);
            let mut luma = (v >> 24) as u8;
            if x == 0 && y == 0 {
                luma = luma.wrapping_add(3);
            }
            let idx = ((y * w + x) * 3) as usize;
            data[idx] = luma;
            data[idx + 1] = luma.wrapping_add((seed as u8).wrapping_mul(13));
            data[idx + 2] = luma.wrapping_add((gx as u8).wrapping_mul(7));
        }
    }
    encode(&Image { width: w, height: h, data }, ImageFormat::Png).unwrap()
}

fn upload_with_meta(uri: &str, files: &[(&str, Vec<u8>)], meta: &Value) -> Request<Body> {
    let meta_str = serde_json::to_string(meta).unwrap();
    let parts: Vec<(&str, &str, Option<&str>, &[u8])> =
        files.iter().map(|(n, b)| ("image", *n, Some("image/png"), b.as_slice())).collect();
    common::multipart(uri, &[("meta", meta_str.as_str())], &parts)
}

#[tokio::test]
async fn provenance_model_proposals_empty_frames_and_validation() {
    let t = TestDir::new("label-video-prov");
    let home = t.join("home");
    let f = fixture(&home, vec![]);

    let system: Value = f.app.get("/api/system").await;
    let features = system["features"].as_array().unwrap();
    assert!(features.contains(&json!("label_provenance")), "{system}");
    assert!(features.contains(&json!("label_video_splits")), "{system}");

    let job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "court-al", "classes": ["player", "ball"] })).await;
    let uri = format!("/api/label/jobs/{}", job.id);

    // Invalid meta payloads fail atomically without leaving temp files or images behind.
    let bad_files = [("f1.png", patterned_png(1)), ("f2.png", patterned_png(2))];
    let bad_box_meta = json!([
        {
            "file": "f1.png",
            "boxes": [{ "class": 99, "x1": 2, "y1": 2, "x2": 20, "y2": 20 }],
            "provenance": { "clip": "game.mp4", "timestamp_ms": 1000 }
        },
        {
            "file": "f2.png",
            "boxes": [],
            "provenance": { "clip": "game.mp4", "timestamp_ms": 2000 }
        }
    ]);
    f.app
        .err(upload_with_meta(&format!("{uri}/images"), &bad_files, &bad_box_meta), 400, "invalid_body")
        .await;
    assert_eq!(f.images(&job.id, "").await.total, 0);
    assert!(dir_names_opt(&home.join("label").join(&job.id).join("images")).is_empty());

    // Unmatched named meta entry rejected.
    let unmatched = json!([{ "file": "does-not-exist.png", "boxes": [] }]);
    f.app
        .err(upload_with_meta(&format!("{uri}/images"), &bad_files[..1], &unmatched), 400, "invalid_body")
        .await;

    // Upload 3 frames: model-proposed box, model-proposed empty frame, and pending frame with provenance.
    let files = [
        ("game_001.png", patterned_png(10)),
        ("game_002.png", patterned_png(20)),
        ("game_003.png", patterned_png(30)),
    ];
    let meta = json!([
        {
            "file": "game_001.png",
            "boxes": [{ "class": 0, "x1": 5, "y1": 5, "x2": 40, "y2": 30 }],
            "provenance": {
                "clip": "game.mp4",
                "timestamp_ms": 12_500,
                "frame_index": 300,
                "model_id": "m_folo_n",
                "model_name": "folo-n",
                "compare_model_id": "m_folo_s",
                "compare_model_name": "folo-s",
                "reasons": ["uncertain", "disagreement"],
                "detail": "Model A missed ball predicted by Model B",
                "score": 0.91,
                "split_hint": "train"
            }
        },
        {
            "file": "game_002.png",
            "boxes": [],
            "provenance": {
                "clip": "game.mp4",
                "timestamp_ms": 25_000,
                "model_id": "m_folo_n",
                "reasons": ["disappeared", "empty_frame"],
                "detail": "Track #4 disappeared mid-court",
                "score": 0.87,
                "split_hint": "train"
            }
        },
        {
            "file": "game_003.png",
            "provenance": {
                "clip": "game3.mp4",
                "timestamp_ms": 5_000,
                "reasons": ["uncertain"],
                "split_hint": "val"
            }
        }
    ]);
    let added: LabelImagesAdded = f.app.ok(upload_with_meta(&format!("{uri}/images"), &files, &meta)).await;
    assert_eq!(added.added.len(), 3);
    assert_eq!(added.job.counts, LabelCounts { images: 3, pending: 1, labeled: 2, failed: 0, boxes: 1 });

    let (img1, img2, img3) = (&added.added[0], &added.added[1], &added.added[2]);
    assert_eq!(
        (img1.status, img1.source, img1.reviewed, img1.boxes.len()),
        (LabelImageStatus::Labeled, Some(LabelSource::Model), false, 1)
    );
    assert_eq!(
        (img2.status, img2.source, img2.reviewed, img2.boxes.len()),
        (LabelImageStatus::Labeled, Some(LabelSource::Model), false, 0)
    );
    assert_eq!(
        (img3.status, img3.source, img3.reviewed, img3.boxes.len()),
        (LabelImageStatus::Pending, None, false, 0)
    );

    let p1 = img1.provenance.as_ref().unwrap();
    assert_eq!(
        (p1.clip.as_str(), p1.timestamp_ms, p1.proposed_boxes, p1.split_hint),
        ("game.mp4", Some(12_500), Some(1), Some(Split::Train))
    );
    assert_eq!(p1.dhash.as_deref().map(str::len), Some(16));
    assert_eq!(img2.provenance.as_ref().unwrap().proposed_boxes, Some(0));

    // Reviewing img2 as an empty frame keeps source=model and preserves provenance.
    let rev2 = f.put_img(&job.id, &img2.id, json!({ "reviewed": true })).await;
    assert_eq!((rev2.reviewed, rev2.source), (true, Some(LabelSource::Model)));
    assert_eq!(rev2.provenance.as_ref().unwrap().clip, "game.mp4");

    // Editing img1 switches source=manual, reviewed=true, and preserves original provenance & proposed_boxes.
    let edit1 = f
        .put_img(
            &job.id,
            &img1.id,
            json!({
                "boxes": [
                    { "class": 0, "x1": 5, "y1": 5, "x2": 40, "y2": 30 },
                    { "class": 1, "x1": 44, "y1": 10, "x2": 60, "y2": 26 }
                ]
            }),
        )
        .await;
    assert_eq!((edit1.reviewed, edit1.source, edit1.boxes.len()), (true, Some(LabelSource::Manual), 2));
    assert_eq!(edit1.provenance.as_ref().unwrap().proposed_boxes, Some(1));

    // Reload from disk: provenance and review state survive restart.
    drop(f);
    let f = fixture(&home, vec![]);
    let reloaded = f.images(&job.id, "").await;
    assert_eq!(reloaded.images[0].provenance.as_ref().unwrap().clip, "game.mp4");
    assert_eq!(reloaded.images[0].provenance.as_ref().unwrap().compare_model_id.as_deref(), Some("m_folo_s"));
    assert!(reloaded.images[1].reviewed);
}

#[tokio::test]
async fn temporal_blocks_guard_gaps_and_perceptual_dedup_produce_clean_leak_free_dataset() {
    let t = TestDir::new("label-video-splits");
    let home = t.join("home");
    let f = fixture(&home, vec![]);

    let job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "court-al-split", "classes": ["player"] })).await;
    let uri = format!("/api/label/jobs/{}", job.id);

    // 10 frames from clip "game.mp4" spaced by 10s (0s..90s):
    // - 0s..60s are train block, 80s..90s are val block; 70s falls inside a 15s guard gap before 80s.
    // - Plus 1 near-duplicate of frame 0 placed at 85s (in the val block!) with different PNG bytes
    //   so byte-hashing alone would miss it, and 1 unreviewed frame at 95s.
    let mut files = Vec::new();
    let mut meta = Vec::new();
    for i in 0..10u32 {
        let name = format!("frame_{i:02}.png");
        files.push((name.clone(), patterned_png(100 + i)));
        meta.push(json!({
            "file": name,
            "boxes": [{ "class": 0, "x1": 6, "y1": 6, "x2": 36, "y2": 30 }],
            "provenance": {
                "clip": "game.mp4",
                "timestamp_ms": (i as u64) * 10_000,
                "split_hint": if i >= 8 { "val" } else { "train" }
            }
        }));
    }
    // Cross-split near-duplicate (1-pixel tweak of frame_00) placed in val block at 85s.
    files.push(("frame_leak.png".into(), near_duplicate_png(100)));
    meta.push(json!({
        "file": "frame_leak.png",
        "boxes": [{ "class": 0, "x1": 6, "y1": 6, "x2": 36, "y2": 30 }],
        "provenance": { "clip": "game.mp4", "timestamp_ms": 85_000, "split_hint": "val" }
    }));
    // Unreviewed model proposal placed at 95s.
    files.push(("frame_unreviewed.png".into(), patterned_png(999)));
    meta.push(json!({
        "file": "frame_unreviewed.png",
        "boxes": [{ "class": 0, "x1": 10, "y1": 10, "x2": 40, "y2": 36 }],
        "provenance": { "clip": "game.mp4", "timestamp_ms": 95_000, "split_hint": "val" }
    }));

    let refs: Vec<(&str, Vec<u8>)> = files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
    let added: LabelImagesAdded =
        f.app.ok(upload_with_meta(&format!("{uri}/images"), &refs, &Value::Array(meta))).await;
    assert_eq!(added.added.len(), 12);

    // Before reviewing any frame, reviewed_only=true preview reports 0 eligible and export fails cleanly.
    let req = json!({
        "name": "court-clean",
        "val_fraction": 0.2,
        "reviewed_only": true,
        "split_strategy": "temporal_blocks",
        "guard_gap_s": 15.0,
        "dedup_dhash_distance": 6
    });
    let pre_empty: LabelSplitSummary = f.app.post(&format!("{uri}/dataset/preview"), req.clone()).await;
    assert_eq!(
        (pre_empty.eligible_images, pre_empty.excluded_unreviewed, pre_empty.train_images),
        (0, 12, 0)
    );
    f.app.err_post(&format!("{uri}/dataset"), req.clone(), 400, "invalid_dataset").await;

    // Review the first 11 frames (leaving frame_unreviewed unreviewed).
    let review_ids: Vec<String> = added.added[..11].iter().map(|i| i.id.clone()).collect();
    let rev = f.review(&job.id, json!({ "image_ids": review_ids, "reviewed": true })).await;
    assert_eq!(rev.updated, 11);

    let preview: LabelSplitSummary = f.app.post(&format!("{uri}/dataset/preview"), req.clone()).await;
    // Train frames: 0s..60s (7 images; 70s dropped by 15s guard gap against 80s).
    // Val frames: 80s and 90s (2 images; 85s frame_leak dropped by dHash dedup against 0s).
    assert_eq!(preview.strategy, LabelSplitStrategy::TemporalBlocks);
    assert!(preview.reviewed_only);
    assert_eq!(preview.excluded_unreviewed, 1);
    assert_eq!(preview.excluded_guard_gap, 1);
    assert_eq!(preview.excluded_near_duplicates, 1);
    assert_eq!((preview.train_images, preview.val_images), (7, 2));
    assert_eq!(preview.min_cross_split_gap_s, Some(20.0));
    assert!(preview.min_cross_split_dhash_distance.is_some_and(|d| d > 6));

    // Export and verify the written dataset passes folo_data's perceptual leakage audit cleanly!
    let ds: Dataset = f.app.created(&format!("{uri}/dataset"), req).await;
    assert_eq!(ds.splits, Splits { train: 7, val: 2, test: 0 });
    let ds_path = Path::new(&ds.path);
    assert!(ds_path.join("active_learning_split.json").is_file());
    let loaded = folo_data::open(ds_path).unwrap();
    let audit = audit_dataset_with(&loaded, &AuditOptions::perceptual(6));
    assert!(audit.is_clean(), "expected leak-free dataset, got audit: {audit:?}");
    assert!(!audit.has_split_leakage());

    // Job persists `last_export` across reload.
    let job_after = f.job(&job.id).await;
    assert_eq!(job_after.last_export.as_ref(), Some(&preview));
    drop(f);
    let f = fixture(&home, vec![]);
    assert_eq!(f.job(&job.id).await.last_export.as_ref(), Some(&preview));
}

#[tokio::test]
async fn repeated_scene_cross_split_duplicates_are_blocked_with_warning() {
    let t = TestDir::new("label-video-repeat-trap");
    let f = fixture(&t.join("home"), vec![]);
    let job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "repeat-trap", "classes": ["player"] })).await;
    let uri = format!("/api/label/jobs/{}", job.id);

    // Train clip and val clip contain near-identical scenes (like a looped 30-min video).
    let files = [
        ("t0.png", patterned_png(1)),
        ("t1.png", patterned_png(2)),
        ("t2.png", patterned_png(3)),
        ("v0.png", near_duplicate_png(1)),
        ("v1.png", near_duplicate_png(2)),
    ];
    let meta = json!([
        { "file": "t0.png", "boxes": [{ "class": 0, "x1": 4, "y1": 4, "x2": 30, "y2": 30 }], "provenance": { "clip": "loop.webm", "timestamp_ms": 0, "split_hint": "train" } },
        { "file": "t1.png", "boxes": [{ "class": 0, "x1": 4, "y1": 4, "x2": 30, "y2": 30 }], "provenance": { "clip": "loop.webm", "timestamp_ms": 10_000, "split_hint": "train" } },
        { "file": "t2.png", "boxes": [{ "class": 0, "x1": 4, "y1": 4, "x2": 30, "y2": 30 }], "provenance": { "clip": "loop.webm", "timestamp_ms": 20_000, "split_hint": "train" } },
        { "file": "v0.png", "boxes": [{ "class": 0, "x1": 4, "y1": 4, "x2": 30, "y2": 30 }], "provenance": { "clip": "loop.webm", "timestamp_ms": 1_500_000, "split_hint": "val" } },
        { "file": "v1.png", "boxes": [{ "class": 0, "x1": 4, "y1": 4, "x2": 30, "y2": 30 }], "provenance": { "clip": "loop.webm", "timestamp_ms": 1_510_000, "split_hint": "val" } }
    ]);
    let added: LabelImagesAdded = f.app.ok(upload_with_meta(&format!("{uri}/images"), &files, &meta)).await;
    let ids: Vec<String> = added.added.iter().map(|i| i.id.clone()).collect();
    f.review(&job.id, json!({ "image_ids": ids, "reviewed": true })).await;

    let summary: LabelSplitSummary = f
        .app
        .post(
            &format!("{uri}/dataset/preview"),
            json!({
                "reviewed_only": true,
                "split_strategy": "temporal_blocks",
                "guard_gap_s": 30.0,
                "dedup_dhash_distance": 6
            }),
        )
        .await;
    assert_eq!((summary.train_images, summary.val_images, summary.excluded_near_duplicates), (3, 0, 2));
    assert!(summary.warnings.iter().any(|w| w.contains("prevent leakage")));
}

#[tokio::test]
async fn three_way_train_val_untouched_test_split_and_empty_proposal_review_gate() {
    let t = TestDir::new("label-video-three-way");
    let f = fixture(&t.join("home"), vec![]);
    let job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "court-3way", "classes": ["player", "ball"] })).await;
    let uri = format!("/api/label/jobs/{}", job.id);

    // Independent train clip, validation clip (checkpoint selection), untouched test clip (representative holdout),
    // plus an unreviewed empty proposal and a near-duplicate placed in the test clip.
    let files = [
        ("t0.png", patterned_png(11)),
        ("t1.png", patterned_png(12)),
        ("t2.png", patterned_png(13)),
        ("t_empty_unreviewed.png", patterned_png(14)),
        ("v0.png", patterned_png(21)),
        ("v1.png", patterned_png(22)),
        ("test0.png", patterned_png(31)),
        ("test1.png", patterned_png(32)),
        ("test_leak.png", near_duplicate_png(11)),
    ];
    let b = json!([{ "class": 0, "x1": 4, "y1": 4, "x2": 32, "y2": 28 }]);
    let meta = json!([
        { "file": "t0.png", "boxes": b, "provenance": { "clip": "game1.mp4", "timestamp_ms": 0, "split_hint": "train" } },
        { "file": "t1.png", "boxes": b, "provenance": { "clip": "game1.mp4", "timestamp_ms": 10_000, "split_hint": "train" } },
        { "file": "t2.png", "boxes": b, "provenance": { "clip": "game1.mp4", "timestamp_ms": 20_000, "split_hint": "train" } },
        { "file": "t_empty_unreviewed.png", "boxes": [], "provenance": { "clip": "game1.mp4", "timestamp_ms": 30_000, "reasons": ["empty_frame"], "split_hint": "train" } },
        { "file": "v0.png", "boxes": b, "provenance": { "clip": "game2.mp4", "timestamp_ms": 0, "split_hint": "val" } },
        { "file": "v1.png", "boxes": b, "provenance": { "clip": "game2.mp4", "timestamp_ms": 10_000, "split_hint": "val" } },
        { "file": "test0.png", "boxes": b, "provenance": { "clip": "game3.mp4", "timestamp_ms": 0, "reasons": ["representative_holdout"], "split_hint": "test" } },
        { "file": "test1.png", "boxes": b, "provenance": { "clip": "game3.mp4", "timestamp_ms": 15_000, "reasons": ["representative_holdout"], "split_hint": "test" } },
        { "file": "test_leak.png", "boxes": b, "provenance": { "clip": "game3.mp4", "timestamp_ms": 30_000, "reasons": ["representative_holdout"], "split_hint": "test" } }
    ]);
    let added: LabelImagesAdded = f.app.ok(upload_with_meta(&format!("{uri}/images"), &files, &meta)).await;
    assert_eq!(added.added.len(), 9);
    // Review every frame EXCEPT the unreviewed empty proposal (index 3).
    let review_ids: Vec<String> =
        added.added.iter().enumerate().filter(|(idx, _)| *idx != 3).map(|(_, img)| img.id.clone()).collect();
    f.review(&job.id, json!({ "image_ids": review_ids, "reviewed": true })).await;

    let req = json!({
        "name": "court-3way-ds",
        "val_fraction": 0.25,
        "reviewed_only": true,
        "split_strategy": "temporal_blocks",
        "guard_gap_s": 15.0,
        "dedup_dhash_distance": 6
    });
    // Unreviewed empty proposal must stay excluded under reviewed_only=true.
    // Because reserved `test` is protected first during dedup, `test_leak.png` stays in `test` (3 frames)
    // and its colliding `t0.png` duplicate in `train` is dropped instead (2 train, 2 val, 3 test).
    let pre: LabelSplitSummary = f.app.post(&format!("{uri}/dataset/preview"), req.clone()).await;
    assert_eq!((pre.train_images, pre.val_images, pre.test_images), (2, 2, 3));
    assert_eq!((pre.excluded_unreviewed, pre.excluded_near_duplicates), (1, 1));
    assert_eq!(pre.train_clips, ["game1.mp4"]);
    assert_eq!(pre.val_clips, ["game2.mp4"]);
    assert_eq!(pre.test_clips, ["game3.mp4"]);

    // Once the empty proposal is explicitly reviewed, it enters `train` as a verified background image.
    f.put_img(&job.id, &added.added[3].id, json!({ "reviewed": true })).await;
    let ds: Dataset = f.app.created(&format!("{uri}/dataset"), req).await;
    assert_eq!(ds.splits, Splits { train: 3, val: 2, test: 3 });
    let loaded = folo_data::open(Path::new(&ds.path)).unwrap();
    assert_eq!(loaded.split_sizes(), [3, 2, 3]);
    let audit = audit_dataset_with(&loaded, &AuditOptions::perceptual(6));
    assert!(audit.is_clean() && !audit.has_split_leakage(), "{audit:?}");
}

/// Builds a stationary 800x450 background with a moving contrasting subject so global 9x8 dHash
/// collides (distance 0) while 64x36 local luminance distinguishes real motion.
fn fixed_camera_frame(player_x: u32, player_y: u32) -> Image {
    let (w, h) = (800u32, 450u32);
    let mut data = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let base = (40 + (x * 160 / w)) as u8;
            let idx = ((y * w + x) * 3) as usize;
            data[idx] = base;
            data[idx + 1] = base.saturating_add(12);
            data[idx + 2] = base.saturating_sub(15);
        }
    }
    for y in player_y..(player_y + 70).min(h) {
        for x in player_x..(player_x + 40).min(w) {
            let idx = ((y * w + x) * 3) as usize;
            data[idx] = 245;
            data[idx + 1] = 20;
            data[idx + 2] = 20;
        }
    }
    Image { width: w, height: h, data }
}

/// Builds a JPEG with a valid SOF0 header (`probe_size` succeeds) followed by truncated/corrupt scan data.
fn corrupt_header_valid_jpeg() -> Vec<u8> {
    let mut jpg = encode(&Image::new(32, 24, [100, 120, 140]), ImageFormat::Jpeg(85)).unwrap();
    let cut = jpg.len().saturating_sub(24);
    jpg.truncate(cut);
    jpg
}

#[tokio::test]
async fn fixed_camera_motion_stays_distinct_while_cross_clip_reencoded_copies_are_blocked() {
    let t = TestDir::new("label-video-luma64");
    let home = t.join("home");
    let f = fixture(&home, vec![]);
    let job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "fixed-cam", "classes": ["player"] })).await;
    let uri = format!("/api/label/jobs/{}", job.id);

    let f_train1 = fixed_camera_frame(120, 180);
    let f_train2 = fixed_camera_frame(340, 200);
    let f_val_distinct = fixed_camera_frame(580, 170);
    let f_test_distinct = fixed_camera_frame(240, 300);

    // Confirm global 9x8 dHash collapses all four moving-subject frames within threshold 6!
    assert!(
        folo_data::hamming_distance(folo_data::dhash_image(&f_train1), folo_data::dhash_image(&f_train2))
            <= 6
    );
    assert!(
        folo_data::hamming_distance(
            folo_data::dhash_image(&f_train1),
            folo_data::dhash_image(&f_val_distinct)
        ) <= 6
    );
    assert!(
        folo_data::hamming_distance(
            folo_data::dhash_image(&f_train1),
            folo_data::dhash_image(&f_test_distinct)
        ) <= 6
    );

    // Re-encoded JPEG quality-75 copy of f_train1 placed under a DIFFERENT clip ID in `test`!
    let reencoded_leak = encode(&f_train1, ImageFormat::Jpeg(75)).unwrap();
    let files = [
        ("t1.png", encode(&f_train1, ImageFormat::Png).unwrap()),
        ("t2.png", encode(&f_train2, ImageFormat::Png).unwrap()),
        ("v1.png", encode(&f_val_distinct, ImageFormat::Png).unwrap()),
        ("test_ok.png", encode(&f_test_distinct, ImageFormat::Png).unwrap()),
        ("test_reenc.jpg", reencoded_leak),
    ];
    let b = json!([{ "class": 0, "x1": 100, "y1": 160, "x2": 180, "y2": 260 }]);
    let meta = json!([
        { "file": "t1.png", "boxes": b, "provenance": { "clip": "game1.mp4", "timestamp_ms": 0, "dhash": "ffffffffffffffff", "split_hint": "train" } },
        { "file": "t2.png", "boxes": b, "provenance": { "clip": "game1.mp4", "timestamp_ms": 10_000, "split_hint": "train" } },
        { "file": "v1.png", "boxes": b, "provenance": { "clip": "game2.mp4", "timestamp_ms": 0, "split_hint": "val" } },
        { "file": "test_ok.png", "boxes": b, "provenance": { "clip": "game3.mp4", "timestamp_ms": 0, "split_hint": "test" } },
        { "file": "test_reenc.jpg", "boxes": b, "provenance": { "clip": "game3.mp4", "timestamp_ms": 20_000, "split_hint": "test" } }
    ]);
    let added: LabelImagesAdded = f.app.ok(upload_with_meta(&format!("{uri}/images"), &files, &meta)).await;
    assert_eq!(added.added.len(), 5);
    // Client-spoofed dHash on t1.png MUST be overwritten by the authoritative server hash.
    let want_hash = format!("{:016x}", folo_data::dhash_image(&f_train1));
    assert_eq!(added.added[0].provenance.as_ref().unwrap().dhash.as_deref(), Some(want_hash.as_str()));

    let ids: Vec<String> = added.added.iter().map(|i| i.id.clone()).collect();
    f.review(&job.id, json!({ "image_ids": ids, "reviewed": true })).await;

    // Video mode (`temporal_blocks` defaults `dedup_local_luma: true`): keeps moving subjects
    // distinct while protecting reserved `test` first (dropping colliding `t1.png` from `train`
    // rather than mutating the untouched `test` set -> 1 train / 1 val / 2 test, 1 duplicate dropped).
    let preview: LabelSplitSummary = f
        .app
        .post(
            &format!("{uri}/dataset/preview"),
            json!({
                "reviewed_only": true,
                "split_strategy": "temporal_blocks",
                "guard_gap_s": 15.0,
                "dedup_dhash_distance": 6
            }),
        )
        .await;
    assert_eq!((preview.train_images, preview.val_images, preview.test_images), (1, 1, 2));
    assert_eq!(preview.excluded_near_duplicates, 1);

    // Classic pure dHash mode (`dedup_local_luma: false`) collapses all 5 frames onto the first reserved
    // `test` frame (0 train / 0 val / 1 test, 4 duplicates dropped) with an explicit leakage warning.
    let classic: LabelSplitSummary = f
        .app
        .post(
            &format!("{uri}/dataset/preview"),
            json!({
                "reviewed_only": true,
                "split_strategy": "temporal_blocks",
                "dedup_dhash_distance": 6,
                "dedup_local_luma": false
            }),
        )
        .await;
    assert_eq!(
        (classic.train_images, classic.val_images, classic.test_images, classic.excluded_near_duplicates),
        (0, 0, 1, 4)
    );
    assert!(classic.warnings.iter().any(|w| w.contains("reserved untouched test set")));
}

#[tokio::test]
async fn meta_security_bounds_corrupt_header_skip_and_folder_tamper_verification() {
    let t = TestDir::new("label-video-security");
    let home = t.join("home");
    let f = fixture(&home, vec![]);
    let job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "sec-test", "classes": ["cat"] })).await;
    let uri = format!("/api/label/jobs/{}", job.id);
    let ok_png = patterned_png(42);

    // 1. Malformed meta JSON returns 400 invalid_body.
    let bad_json = common::multipart(
        &format!("{uri}/images"),
        &[("meta", "[{broken")],
        &[("image", "a.png", Some("image/png"), ok_png.as_slice())],
    );
    f.app.err(bad_json, 400, "invalid_body").await;

    // 2. Duplicate meta fields rejected with 400 invalid_body.
    let dup_meta = common::multipart(
        &format!("{uri}/images"),
        &[("meta", "[]"), ("meta", "[]")],
        &[("image", "a.png", Some("image/png"), ok_png.as_slice())],
    );
    f.app.err(dup_meta, 400, "invalid_body").await;

    // 3. Entry-count cap (> MAX_IMAGES) rejected during streaming parse without allocating all entries.
    let over_entries = format!("[{}]", vec!["{}"; 10_001].join(","));
    let over_req = common::multipart(
        &format!("{uri}/images"),
        &[("meta", over_entries.as_str())],
        &[("image", "a.png", Some("image/png"), ok_png.as_slice())],
    );
    f.app.err(over_req, 400, "invalid_body").await;

    // 4. Meta byte cap (> 4 MiB) rejected while streaming chunks.
    let huge_meta =
        format!(r#"[{{"file":"a.png","provenance":{{"clip":"{}"}}}}]"#, "x".repeat(4 * 1024 * 1024 + 64));
    let huge_req = common::multipart(
        &format!("{uri}/images"),
        &[("meta", huge_meta.as_str())],
        &[("image", "a.png", Some("image/png"), ok_png.as_slice())],
    );
    f.app.err(huge_req, 400, "invalid_body").await;

    // 4b. Per-image box cap (> MAX_BOXES = 1000) rejected during streaming parse.
    let too_many_boxes = format!(
        r#"[{{"file":"a.png","boxes":[{}]}}]"#,
        vec![r#"{"class":0,"x1":1,"y1":1,"x2":5,"y2":5}"#; 1_001].join(",")
    );
    let box_cap_req = common::multipart(
        &format!("{uri}/images"),
        &[("meta", too_many_boxes.as_str())],
        &[("image", "a.png", Some("image/png"), ok_png.as_slice())],
    );
    f.app.err(box_cap_req, 400, "invalid_body").await;

    // 5. Verbatim whitespace filename matching + exact-before-basename resolution + ambiguous basename
    //    rejection + positional matching.
    let ws_files = [(" frame.png", patterned_png(50)), ("frame.png", patterned_png(51))];
    let ws_meta = json!([
        { "file": " frame.png", "boxes": [], "provenance": { "clip": "ws_clip.mp4", "timestamp_ms": 1000 } }
    ]);
    let ws_added: LabelImagesAdded =
        f.app.ok(upload_with_meta(&format!("{uri}/images"), &ws_files, &ws_meta)).await;
    assert_eq!(ws_added.added.len(), 2);
    assert_eq!(ws_added.added[0].provenance.as_ref().unwrap().clip, "ws_clip.mp4");
    assert!(ws_added.added[1].provenance.is_none());

    // Exact match `exact.png` must succeed even when `nested/exact.png` shares its basename!
    let exact_nested_files = [("exact.png", patterned_png(56)), ("nested/exact.png", patterned_png(57))];
    let exact_nested_meta = json!([
        { "file": "exact.png", "boxes": [], "provenance": { "clip": "exact_clip.mp4", "timestamp_ms": 1000 } }
    ]);
    let exact_nested: LabelImagesAdded =
        f.app.ok(upload_with_meta(&format!("{uri}/images"), &exact_nested_files, &exact_nested_meta)).await;
    assert_eq!(exact_nested.added.len(), 2);
    assert_eq!(exact_nested.added[0].provenance.as_ref().unwrap().clip, "exact_clip.mp4");
    assert!(exact_nested.added[1].provenance.is_none());

    // Ambiguous basename across two subdirectories must fail with 400 invalid_body.
    let ambig_files = [("dir1/same.png", patterned_png(52)), ("dir2/same.png", patterned_png(53))];
    let ambig_meta = json!([{ "file": "same.png", "boxes": [] }]);
    f.app
        .err(upload_with_meta(&format!("{uri}/images"), &ambig_files, &ambig_meta), 400, "invalid_body")
        .await;

    // Positional matching (no `file` on any entry).
    let pos_files = [("p1.png", patterned_png(54)), ("p2.png", patterned_png(55))];
    let pos_meta = json!([
        { "boxes": [], "provenance": { "clip": "pos.mp4", "timestamp_ms": 1000 } },
        { "boxes": [], "provenance": { "clip": "pos.mp4", "timestamp_ms": 2000 } }
    ]);
    let pos_added: LabelImagesAdded =
        f.app.ok(upload_with_meta(&format!("{uri}/images"), &pos_files, &pos_meta)).await;
    assert_eq!(pos_added.added[0].provenance.as_ref().unwrap().timestamp_ms, Some(1000));
    assert_eq!(pos_added.added[1].provenance.as_ref().unwrap().timestamp_ms, Some(2000));

    // 6. Corrupt image with readable JPEG header + spoofed provenance.dhash is skipped cleanly!
    let corrupt_files = [("bad_tail.jpg", corrupt_header_valid_jpeg())];
    let corrupt_meta = json!([{
        "file": "bad_tail.jpg",
        "boxes": [],
        "provenance": { "clip": "bad.mp4", "dhash": "0123456789abcdef" }
    }]);
    let corrupt_res: LabelImagesAdded =
        f.app.ok(upload_with_meta(&format!("{uri}/images"), &corrupt_files, &corrupt_meta)).await;
    assert_eq!((corrupt_res.added.len(), corrupt_res.skipped.len()), (0, 1));
    assert!(
        !dir_names_opt(&home.join("label").join(&job.id).join("images"))
            .iter()
            .any(|n| n.starts_with(".upload-"))
    );

    // 7. Folder import: changed source image fails export BEFORE deduplication (never silently dropped!),
    //    and exact duplicate via two distinct folder paths is cleanly deduplicated.
    let folder = t.join("folder_imgs");
    std::fs::create_dir_all(&folder).unwrap();
    let img_a = patterned_png(70);
    let img_b = patterned_png(71);
    std::fs::write(folder.join("01_a.png"), &img_a).unwrap();
    std::fs::write(folder.join("02_a_copy.png"), &img_a).unwrap();
    std::fs::write(folder.join("03_b.png"), &img_b).unwrap();
    let fjob: LabelJob = f
        .app
        .post("/api/label/jobs", json!({ "name": "folder-dedup", "classes": ["cat"], "path": folder }))
        .await;
    let furi = format!("/api/label/jobs/{}", fjob.id);
    let fpage = f.images(&fjob.id, "").await;
    assert_eq!(fpage.total, 3);
    for img in &fpage.images {
        f.put_img(
            &fjob.id,
            &img.id,
            json!({ "boxes": [{ "class": 0, "x1": 2, "y1": 2, "x2": 20, "y2": 20 }] }),
        )
        .await;
    }
    // Exact duplicate across distinct folder paths is deduplicated (3 -> 2 train/val images).
    let pre: LabelSplitSummary = f
        .app
        .post(&format!("{furi}/dataset/preview"), json!({ "val_fraction": 0.34, "dedup_dhash_distance": 6 }))
        .await;
    assert_eq!(pre.excluded_near_duplicates, 1);
    assert_eq!(pre.train_images + pre.val_images, 2);

    // Overwrite 03_b.png on disk with 01_a.png's bytes (tampered folder image that now collides with 01_a!).
    // Strict export MUST fail with 400 invalid_dataset (ContentChanged), NOT silently deduplicate it away!
    std::fs::write(folder.join("03_b.png"), &img_a).unwrap();
    f.app
        .err_post(
            &format!("{furi}/dataset"),
            json!({ "val_fraction": 0.34, "dedup_dhash_distance": 6 }),
            400,
            "invalid_dataset",
        )
        .await;

    // 8. Partial and full unmatched explicit test_clips / val_clips rejected on export (never silently
    //    routes intended holdout clip into train), AND tampered metadata-bearing upload with cached
    //    sha256/dhash/luma fails strict export BEFORE deduplication can discard it!
    let unmatched_job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "typo-clip", "classes": ["cat"] })).await;
    let uuri = format!("/api/label/jobs/{}", unmatched_job.id);
    let u_a = patterned_png(80);
    let u_b = patterned_png(81);
    let u_c = near_duplicate_png(80);
    let uadded: LabelImagesAdded = f
        .app
        .ok(upload_with_meta(
            &format!("{uuri}/images"),
            &[("u1.png", u_a.clone()), ("u2.png", u_b.clone()), ("u3.png", u_c)],
            &json!([
                { "file": "u1.png", "boxes": [], "provenance": { "clip": "real_train.mp4", "timestamp_ms": 0, "split_hint": "train" } },
                { "file": "u2.png", "boxes": [], "provenance": { "clip": "real_test.mp4", "timestamp_ms": 0, "split_hint": "test" } },
                { "file": "u3.png", "boxes": [], "provenance": { "clip": "real_val.mp4", "timestamp_ms": 0, "split_hint": "val" } }
            ]),
        ))
        .await;
    let uids: Vec<String> = uadded.added.iter().map(|i| i.id.clone()).collect();
    f.review(&unmatched_job.id, json!({ "image_ids": uids, "reviewed": true })).await;

    // Partial mismatch: one real clip + one misspelled clip in test_clips -> 400 invalid_dataset!
    f.app
        .err_post(
            &format!("{uuri}/dataset"),
            json!({
                "reviewed_only": true,
                "split_strategy": "temporal_blocks",
                "test_clips": ["real_test.mp4", "misspelled.mp4"]
            }),
            400,
            "invalid_dataset",
        )
        .await;
    // Partial mismatch in val_clips -> 400 invalid_dataset!
    f.app
        .err_post(
            &format!("{uuri}/dataset"),
            json!({
                "reviewed_only": true,
                "split_strategy": "temporal_blocks",
                "val_clips": ["real_val.mp4", "misspelled_val.mp4"]
            }),
            400,
            "invalid_dataset",
        )
        .await;

    // Tamper u3.png on disk (metadata-bearing upload whose sha256, dHash AND .luma sidecar are all
    // cached, AND which deduplication would discard as a near-duplicate of u1.png!).
    // Strict export MUST still catch ContentChanged (400 invalid_dataset) rather than dropping it!
    let u3_disk = home.join("label").join(&unmatched_job.id).join("images").join(&uadded.added[2].file);
    assert!(u3_disk.is_file());
    std::fs::write(&u3_disk, &u_a).unwrap();
    f.app
        .err_post(
            &format!("{uuri}/dataset"),
            json!({
                "reviewed_only": true,
                "split_strategy": "temporal_blocks",
                "dedup_dhash_distance": 6
            }),
            400,
            "invalid_dataset",
        )
        .await;

    // 9. Upload order invariance: uploading a `train` exact copy FIRST and the reserved `test` copy
    //    SECOND preserves both through ingest so split deduplication protects `test` and drops the
    //    colliding `train` copy (never leaking the test frame into `train`!).
    let ord_job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "order-invariant", "classes": ["cat"] })).await;
    let ouri = format!("/api/label/jobs/{}", ord_job.id);
    let shared_bytes = patterned_png(91);
    let distinct_train = patterned_png(92);
    // First upload: train copy + distinct train frame.
    let first: LabelImagesAdded = f
        .app
        .ok(upload_with_meta(
            &format!("{ouri}/images"),
            &[("train_dup.png", shared_bytes.clone()), ("train_ok.png", distinct_train)],
            &json!([
                { "file": "train_dup.png", "boxes": [], "provenance": { "clip": "train.mp4", "timestamp_ms": 0, "split_hint": "train" } },
                { "file": "train_ok.png", "boxes": [], "provenance": { "clip": "train.mp4", "timestamp_ms": 20_000, "split_hint": "train" } }
            ]),
        ))
        .await;
    assert_eq!(first.added.len(), 2);
    // Second upload: byte-identical frame with distinct `test` provenance arrives AFTER `train`!
    let second: LabelImagesAdded = f
        .app
        .ok(upload_with_meta(
            &format!("{ouri}/images"),
            &[("test_orig.png", shared_bytes.clone())],
            &json!([
                { "file": "test_orig.png", "boxes": [], "provenance": { "clip": "holdout.mp4", "timestamp_ms": 0, "split_hint": "test" } }
            ]),
        ))
        .await;
    assert_eq!((second.added.len(), second.skipped.len()), (1, 0));
    // Re-uploading the exact same `(bytes, clip, split_hint, timestamp_ms)` still deduplicates cleanly!
    let repeat: LabelImagesAdded = f
        .app
        .ok(upload_with_meta(
            &format!("{ouri}/images"),
            &[("test_orig_again.png", shared_bytes)],
            &json!([
                { "file": "test_orig_again.png", "boxes": [], "provenance": { "clip": "holdout.mp4", "timestamp_ms": 0, "split_hint": "test" } }
            ]),
        ))
        .await;
    assert_eq!((repeat.added.len(), repeat.skipped.len()), (0, 1));

    // Reviewing ONLY the training frames while `test_orig.png` remains unreviewed MUST warn on preview
    // and refuse `reviewed_only` export atomically so `train_dup.png` can never leak into training!
    let train_ids: Vec<String> = first.added.iter().map(|i| i.id.clone()).collect();
    f.review(&ord_job.id, json!({ "image_ids": train_ids, "reviewed": true })).await;
    let unrev_pre: LabelSplitSummary = f
        .app
        .post(
            &format!("{ouri}/dataset/preview"),
            json!({ "val_fraction": 0.0, "reviewed_only": true, "split_strategy": "temporal_blocks" }),
        )
        .await;
    assert!(unrev_pre.warnings.iter().any(|w| w.contains("test_orig.png") && w.contains("unreviewed")));
    f.app
        .err_post(
            &format!("{ouri}/dataset"),
            json!({ "val_fraction": 0.0, "reviewed_only": true, "split_strategy": "temporal_blocks" }),
            400,
            "invalid_dataset",
        )
        .await;
    // Random strategy does not reserve a `test` holdout, so reviewed_only=true skips unreviewed frames cleanly.
    let rand_ok: LabelSplitSummary = f
        .app
        .post(
            &format!("{ouri}/dataset/preview"),
            json!({ "val_fraction": 0.0, "reviewed_only": true, "split_strategy": "random" }),
        )
        .await;
    assert_eq!((rand_ok.train_images, rand_ok.excluded_unreviewed), (2, 1));
    assert!(!rand_ok.warnings.iter().any(|w| w.contains("reserved untouched test")));
    let rand_ds: Dataset = f
        .app
        .created(
            &format!("{ouri}/dataset"),
            json!({ "name": "order-rand-ok", "val_fraction": 0.0, "reviewed_only": true, "split_strategy": "random" }),
        )
        .await;
    assert_eq!(rand_ds.splits.train, 2);

    let test_ids: Vec<String> = second.added.iter().map(|i| i.id.clone()).collect();
    f.review(&ord_job.id, json!({ "image_ids": test_ids, "reviewed": true })).await;
    let ord_pre: LabelSplitSummary = f
        .app
        .post(
            &format!("{ouri}/dataset/preview"),
            json!({
                "val_fraction": 0.0,
                "reviewed_only": true,
                "split_strategy": "temporal_blocks",
                "dedup_dhash_distance": 6
            }),
        )
        .await;
    // Reserved `test` keeps `test_orig.png` (1 test), colliding `train_dup.png` is dropped (1 train, 1 dedup)!
    assert_eq!(
        (ord_pre.train_images, ord_pre.val_images, ord_pre.test_images, ord_pre.excluded_near_duplicates),
        (1, 0, 1, 1)
    );
    assert_eq!(ord_pre.test_clips, ["holdout.mp4"]);

    // Exact SHA-256 protection MUST ALSO hold when `dedup_dhash_distance` is OMITTED (`None`),
    // both for `temporal_blocks` (preserving reserved `test` first) and for `random` exports!
    let ord_no_dhash: LabelSplitSummary = f
        .app
        .post(
            &format!("{ouri}/dataset/preview"),
            json!({
                "val_fraction": 0.0,
                "reviewed_only": true,
                "split_strategy": "temporal_blocks"
            }),
        )
        .await;
    assert_eq!(
        (
            ord_no_dhash.train_images,
            ord_no_dhash.val_images,
            ord_no_dhash.test_images,
            ord_no_dhash.excluded_near_duplicates
        ),
        (1, 0, 1, 1)
    );
    assert_eq!(ord_no_dhash.test_clips, ["holdout.mp4"]);
    let ord_ds: Dataset = f
        .app
        .created(
            &format!("{ouri}/dataset"),
            json!({
                "name": "order-no-dhash",
                "val_fraction": 0.0,
                "reviewed_only": true,
                "split_strategy": "temporal_blocks"
            }),
        )
        .await;
    assert_eq!(ord_ds.splits, Splits { train: 1, val: 0, test: 1 });
    let ord_loaded = folo_data::open(Path::new(&ord_ds.path)).unwrap();
    let ord_audit = audit_dataset_with(&ord_loaded, &AuditOptions::default());
    assert!(ord_audit.is_clean() && !ord_audit.has_split_leakage(), "{ord_audit:?}");

    // Even under `random` export with `dedup_dhash_distance` omitted, exact duplicates among
    // provenance-bearing uploads are deduplicated cleanly (3 images -> 2 unique, 1 excluded).
    let rand_no_dhash: LabelSplitSummary = f
        .app
        .post(
            &format!("{ouri}/dataset/preview"),
            json!({
                "val_fraction": 0.5,
                "reviewed_only": true,
                "split_strategy": "random"
            }),
        )
        .await;
    assert_eq!(rand_no_dhash.excluded_near_duplicates, 1);
    assert_eq!(rand_no_dhash.train_images + rand_no_dhash.val_images, 2);

    // Mixed plain + provenance exact duplicate exported with `random` and `dedup_dhash_distance`
    // omitted MUST still write `active_learning_split.json` even when the sole provenance copy is
    // the one deduplicated away (leaving all surviving clip lists empty).
    let mix_job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "mixed-random-manifest", "classes": ["cat"] })).await;
    let muri = format!("/api/label/jobs/{}", mix_job.id);
    let shared_mix = patterned_png(95);
    let plain_req = common::multipart(
        &format!("{muri}/images"),
        &[],
        &[("image", "plain.png", Some("image/png"), shared_mix.as_slice())],
    );
    let plain_added: LabelImagesAdded = f.app.ok(plain_req).await;
    let prov_added: LabelImagesAdded = f
        .app
        .ok(upload_with_meta(
            &format!("{muri}/images"),
            &[("video_copy.png", shared_mix)],
            &json!([{ "file": "video_copy.png", "boxes": [], "provenance": { "clip": "clip_x.mp4", "timestamp_ms": 0 } }]),
        ))
        .await;
    f.put_img(&mix_job.id, &plain_added.added[0].id, json!({ "boxes": [] })).await;
    f.put_img(&mix_job.id, &prov_added.added[0].id, json!({ "reviewed": true })).await;
    let mix_ds: Dataset = f
        .app
        .created(
            &format!("{muri}/dataset"),
            json!({ "name": "mixed-rand", "val_fraction": 0.5, "seed": 1, "split_strategy": "random" }),
        )
        .await;
    assert_eq!(mix_ds.splits.train + mix_ds.splits.val, 1);
    assert!(Path::new(&mix_ds.path).join("active_learning_split.json").is_file());
    let mix_summary = f.job(&mix_job.id).await.last_export.unwrap();
    assert_eq!(mix_summary.excluded_near_duplicates, 1);
    assert!(
        mix_summary.train_clips.is_empty()
            && mix_summary.val_clips.is_empty()
            && mix_summary.test_clips.is_empty(),
        "expected plain image to survive and provenance copy to be dropped, got {mix_summary:?}"
    );
}
