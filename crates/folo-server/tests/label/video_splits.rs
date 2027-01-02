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
use crate::{Fixture, common, fixture};

crate::test_fns! {
    /// Synthesizes a 72x48 RGB PNG with a strongly distinct spatial gradient pattern per `seed`.
    pub(super) fn patterned_png(seed: u32) -> Vec<u8> => patterned_frame(seed, 0);
    fn near_duplicate_png(seed: u32) -> Vec<u8> => patterned_frame(seed, 3);
    /// Builds a `reviewed_only` + `temporal_blocks` split request merged with `extra`.
    pub(super) fn reviewed_temporal(extra: Value) -> Value => common::merge(json!({ "reviewed_only": true, "split_strategy": "temporal_blocks" }), extra);
    fn temporal_split(gap: f64) -> Value => reviewed_temporal(json!({ "guard_gap_s": gap, "dedup_dhash_distance": 6 }));
}

/// Builds a frame metadata JSON entry with provenance clip, timestamp, and split hint.
pub(super) fn frame_meta(file: &str, clip: &str, timestamp_ms: u64, split: &str, boxes: &Value) -> Value {
    json!({ "file": file, "boxes": boxes, "provenance": { "clip": clip, "timestamp_ms": timestamp_ms, "split_hint": split } })
}

fn patterned_frame(seed: u32, delta: u8) -> Vec<u8> {
    let (w, h) = (72u32, 48u32);
    let mut data = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        let gy = y * 8 / h;
        for x in 0..w {
            let gx = x * 9 / w;
            let mut v =
                seed.wrapping_mul(0x9e37_79b9) ^ gx.wrapping_mul(0x85eb_ca6b) ^ gy.wrapping_mul(0xc2b2_ae35);
            v = (v ^ (v >> 16)).wrapping_mul(0x7feb_352d);
            let mut luma = (v >> 24) as u8;
            if x == 0 && y == 0 {
                luma = luma.wrapping_add(delta);
            }
            let idx = ((y * w + x) * 3) as usize;
            data[idx..idx + 3].copy_from_slice(&[
                luma,
                luma.wrapping_add((seed as u8).wrapping_mul(13)),
                luma.wrapping_add((gx as u8).wrapping_mul(7)),
            ]);
        }
    }
    encode(&Image { width: w, height: h, data }, ImageFormat::Png).unwrap()
}

fn upload_with_meta(job: &str, files: &[(impl AsRef<str>, Vec<u8>)], meta: &Value) -> Request<Body> {
    let meta_str = serde_json::to_string(meta).unwrap();
    crate::image_upload(&format!("/api/label/jobs/{job}/images"), files, "image/png", &[("meta", &meta_str)])
}

impl Fixture {
    /// Creates a video labeling job with `name` and `classes`.
    pub(super) async fn video_job(&self, name: &str, classes: &[&str]) -> LabelJob {
        self.new_job(json!({ "name": name, "classes": classes })).await
    }
    /// Previews dataset split counts for `job`.
    pub(super) async fn preview(&self, job: &str, body: Value) -> LabelSplitSummary {
        self.app.post(&format!("/api/label/jobs/{job}/dataset/preview"), body).await
    }
    /// Exports `job` into a registered dataset.
    pub(super) async fn export(&self, job: &str, body: Value) -> Dataset {
        self.mk_dataset(job, body).await
    }
    /// Asserts dataset export returns 400 `invalid_dataset`.
    pub(super) async fn reject_export(&self, job: &str, body: Value) {
        self.app.err_post(&format!("/api/label/jobs/{job}/dataset"), body, 400, "invalid_dataset").await;
    }
    /// Uploads frames with named metadata JSON.
    pub(super) async fn upload_frames(
        &self,
        job: &str,
        files: &[(impl AsRef<str>, Vec<u8>)],
        meta: &Value,
    ) -> LabelImagesAdded {
        self.app.ok(upload_with_meta(job, files, meta)).await
    }
    /// Marks every frame in `frames` as reviewed.
    pub(super) async fn review_frames<'a>(
        &self,
        job: &str,
        frames: impl IntoIterator<Item = &'a LabelImage>,
    ) -> LabelReviewResult {
        let ids: Vec<_> = frames.into_iter().map(|i| &i.id).collect();
        self.review(job, json!({ "image_ids": ids, "reviewed": true })).await
    }
}

#[tokio::test]
async fn provenance_proposals_temporal_blocks_guard_gaps_and_three_way_splits() {
    let t = TestDir::new("label-video-splits");
    let home = t.join("home");
    let f = fixture(&home, vec![]);
    for feat in ["label_provenance", "label_video_splits", "label_random_holdout_guard"] {
        assert!(f.app.has_feature(feat).await, "missing {feat}");
    }

    // 1. Provenance upload, atomic validation rejection, empty proposal review, edit & restart reload.
    let job = f.video_job("court-al", &["player", "ball"]).await;
    let bad = [("f1.png", patterned_png(1))];
    f.app.err(upload_with_meta(&job.id, &bad, &json!([{ "file": "f1.png", "boxes": [{ "class": 99, "x1": 2, "y1": 2, "x2": 20, "y2": 20 }] }])), 400, "invalid_body").await;
    assert!(dir_names_opt(&home.join("label").join(&job.id).join("images")).is_empty());

    let meta = json!([
        { "file": "g1.png", "boxes": [{ "class": 0, "x1": 5, "y1": 5, "x2": 40, "y2": 30 }], "provenance": { "clip": "game.mp4", "timestamp_ms": 12_500, "compare_model_id": "m_folo_s", "split_hint": "train" } },
        { "file": "g2.png", "boxes": [], "provenance": { "clip": "game.mp4", "timestamp_ms": 25_000, "split_hint": "train" } },
        { "file": "g3.png", "provenance": { "clip": "game3.mp4", "timestamp_ms": 5_000, "split_hint": "val" } }
    ]);
    let added = f
        .upload_frames(
            &job.id,
            &[("g1.png", patterned_png(10)), ("g2.png", patterned_png(20)), ("g3.png", patterned_png(30))],
            &meta,
        )
        .await;
    assert_eq!(
        (added.added[0].source, added.added[1].source, added.added[2].status),
        (Some(LabelSource::Model), Some(LabelSource::Model), LabelImageStatus::Pending)
    );
    assert_eq!(added.added[0].provenance.as_ref().unwrap().dhash.as_deref().map(str::len), Some(16));
    assert_eq!(
        f.put_img(&job.id, &added.added[1].id, json!({ "reviewed": true })).await.source,
        Some(LabelSource::Model)
    );
    let edit = f
        .put_img(
            &job.id,
            &added.added[0].id,
            json!({ "boxes": [{ "class": 0, "x1": 5, "y1": 5, "x2": 40, "y2": 30 }] }),
        )
        .await;
    assert_eq!((edit.source, edit.provenance.unwrap().proposed_boxes), (Some(LabelSource::Manual), Some(1)));

    // 2. Temporal blocks + 15s guard gap + near-dup dedup + reviewed_only + last_export persistence.
    let j2 = f.video_job("court-split", &["player"]).await;
    let bx = json!([{ "class": 0, "x1": 6, "y1": 6, "x2": 36, "y2": 30 }]);
    let mut files: Vec<_> = (0..10u32).map(|i| (format!("f_{i:02}.png"), patterned_png(100 + i))).collect();
    let mut smeta: Vec<_> = (0..10u32)
        .map(|i| {
            frame_meta(
                &format!("f_{i:02}.png"),
                "game.mp4",
                u64::from(i) * 10_000,
                if i >= 8 { "val" } else { "train" },
                &bx,
            )
        })
        .collect();
    files.extend([("leak.png".into(), near_duplicate_png(100)), ("unrev.png".into(), patterned_png(999))]);
    smeta.extend([
        frame_meta("leak.png", "game.mp4", 85_000, "val", &bx),
        frame_meta("unrev.png", "game.mp4", 95_000, "val", &bx),
    ]);
    let a2 = f.upload_frames(&j2.id, &files, &Value::Array(smeta)).await;
    let req = common::merge(temporal_split(15.0), json!({ "name": "court-clean", "val_fraction": 0.2 }));
    assert_eq!(f.preview(&j2.id, req.clone()).await.eligible_images, 0);
    f.reject_export(&j2.id, req.clone()).await;
    f.review_frames(&j2.id, &a2.added[..11]).await;
    let pre = f.preview(&j2.id, req.clone()).await;
    assert_eq!(
        (
            pre.excluded_unreviewed,
            pre.excluded_guard_gap,
            pre.excluded_near_duplicates,
            pre.train_images,
            pre.val_images
        ),
        (1, 1, 1, 7, 2)
    );
    let ds = f.export(&j2.id, req).await;
    assert_eq!(ds.splits, Splits { train: 7, val: 2, test: 0 });
    assert!(Path::new(&ds.path).join("active_learning_split.json").is_file());
    let audit =
        audit_dataset_with(&folo_data::open(Path::new(&ds.path)).unwrap(), &AuditOptions::perceptual(6));
    assert!(audit.is_clean() && !audit.has_split_leakage());

    // 3. Repeated-scene warning + 3-way train/val/test split protecting reserved test first.
    let j3 = f.video_job("court-3way", &["player"]).await;
    let f3 = [
        ("t0.png", patterned_png(11)),
        ("t1.png", patterned_png(12)),
        ("t_empty.png", patterned_png(14)),
        ("v0.png", patterned_png(21)),
        ("test0.png", patterned_png(31)),
        ("test_leak.png", near_duplicate_png(11)),
    ];
    let m3 = json!([
        frame_meta("t0.png", "g1.mp4", 0, "train", &bx),
        frame_meta("t1.png", "g1.mp4", 10_000, "train", &bx),
        { "file": "t_empty.png", "boxes": [], "provenance": { "clip": "g1.mp4", "timestamp_ms": 20_000, "split_hint": "train" } },
        frame_meta("v0.png", "g2.mp4", 0, "val", &bx),
        frame_meta("test0.png", "g3.mp4", 0, "test", &bx),
        frame_meta("test_leak.png", "g3.mp4", 15_000, "test", &bx),
    ]);
    let a3 = f.upload_frames(&j3.id, &f3, &m3).await;
    f.review_frames(&j3.id, a3.added[..2].iter().chain(&a3.added[3..])).await;
    let r3 = common::merge(temporal_split(15.0), json!({ "name": "court-3way-ds", "val_fraction": 0.25 }));
    let p3 = f.preview(&j3.id, r3.clone()).await;
    assert_eq!(
        (p3.train_images, p3.val_images, p3.test_images, p3.excluded_unreviewed, p3.excluded_near_duplicates),
        (1, 1, 2, 1, 1)
    );
    f.put_img(&j3.id, &a3.added[2].id, json!({ "reviewed": true })).await;
    f.reject_export(&j3.id, reviewed_temporal(json!({ "test_clips": ["g3.mp4", "typo.mp4"] }))).await;
    assert_eq!(f.export(&j3.id, r3).await.splits, Splits { train: 2, val: 1, test: 2 });

    drop(f);
    let f = fixture(&home, vec![]);
    assert_eq!(f.job(&j2.id).await.last_export.as_ref(), Some(&pre));
    assert_eq!(
        f.images(&job.id, "").await.images[0].provenance.as_ref().unwrap().compare_model_id.as_deref(),
        Some("m_folo_s")
    );
}

fn fixed_camera_frame(px: u32, py: u32) -> Image {
    let (w, h) = (800u32, 450u32);
    let mut data = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let b = (40 + (x * 160 / w)) as u8;
            let idx = ((y * w + x) * 3) as usize;
            data[idx..idx + 3].copy_from_slice(&[b, b.saturating_add(12), b.saturating_sub(15)]);
        }
    }
    for y in py..(py + 70).min(h) {
        for x in px..(px + 40).min(w) {
            let idx = ((y * w + x) * 3) as usize;
            data[idx..idx + 3].copy_from_slice(&[245, 20, 20]);
        }
    }
    Image { width: w, height: h, data }
}

#[tokio::test]
async fn fixed_camera_luma64_security_bounds_and_tamper_verification() {
    let t = TestDir::new("label-video-luma-sec");
    let home = t.join("home");
    let f = fixture(&home, vec![]);

    // 1. Fixed-camera 64x36 local luminance distinguishes moving subjects while blocking re-encoded leaks & spoofed dHash.
    let job = f.video_job("fixed-cam", &["player"]).await;
    let (ft1, ft2, fv1, ftest) = (
        fixed_camera_frame(120, 180),
        fixed_camera_frame(340, 200),
        fixed_camera_frame(580, 170),
        fixed_camera_frame(240, 300),
    );
    let b = json!([{ "class": 0, "x1": 100, "y1": 160, "x2": 180, "y2": 260 }]);
    let files = [
        ("t1.png", encode(&ft1, ImageFormat::Png).unwrap()),
        ("t2.png", encode(&ft2, ImageFormat::Png).unwrap()),
        ("v1.png", encode(&fv1, ImageFormat::Png).unwrap()),
        ("test_ok.png", encode(&ftest, ImageFormat::Png).unwrap()),
        ("test_reenc.jpg", encode(&ft1, ImageFormat::Jpeg(75)).unwrap()),
    ];
    let meta = json!([
        { "file": "t1.png", "boxes": b, "provenance": { "clip": "g1.mp4", "timestamp_ms": 0, "dhash": "ffffffffffffffff", "split_hint": "train" } },
        frame_meta("t2.png", "g1.mp4", 10_000, "train", &b),
        frame_meta("v1.png", "g2.mp4", 0, "val", &b),
        frame_meta("test_ok.png", "g3.mp4", 0, "test", &b),
        frame_meta("test_reenc.jpg", "g3.mp4", 20_000, "test", &b),
    ]);
    let added = f.upload_frames(&job.id, &files, &meta).await;
    assert_eq!(
        added.added[0].provenance.as_ref().unwrap().dhash.as_deref(),
        Some(format!("{:016x}", folo_data::dhash_image(&ft1)).as_str())
    );
    f.review_frames(&job.id, &added.added).await;

    let pre = f.preview(&job.id, temporal_split(15.0)).await;
    assert_eq!(
        (pre.train_images, pre.val_images, pre.test_images, pre.excluded_near_duplicates),
        (1, 1, 2, 1)
    );
    let classic = f
        .preview(&job.id, reviewed_temporal(json!({ "dedup_dhash_distance": 6, "dedup_local_luma": false })))
        .await;
    assert_eq!(
        (classic.train_images, classic.val_images, classic.test_images, classic.excluded_near_duplicates),
        (0, 0, 1, 4)
    );

    // 2. Meta JSON security caps, basename disambiguation, and corrupt JPEG skip.
    let sjob = f.video_job("sec", &["cat"]).await;
    let ok_png = patterned_png(42);
    let invalid = async |fields: &[(&str, &str)]| {
        let req = common::multipart(
            &format!("/api/label/jobs/{}/images", sjob.id),
            fields,
            &[("image", "a.png", Some("image/png"), &ok_png)],
        );
        f.app.err(req, 400, "invalid_body").await;
    };
    invalid(&[("meta", "[{broken")]).await;
    let many_boxes = vec![r#"{"class":0,"x1":1,"y1":1,"x2":5,"y2":5}"#; 1_001].join(",");
    invalid(&[("meta", &format!(r#"[{{"file":"a.png","boxes":[{many_boxes}]}}]"#))]).await;

    let ambig = [("dir1/same.png", patterned_png(52)), ("dir2/same.png", patterned_png(53))];
    f.app
        .err(
            upload_with_meta(&sjob.id, &ambig, &json!([{ "file": "same.png", "boxes": [] }])),
            400,
            "invalid_body",
        )
        .await;

    let mut bad_jpg = encode(&Image::new(32, 24, [100, 120, 140]), ImageFormat::Jpeg(85)).unwrap();
    bad_jpg.truncate(bad_jpg.len() - 24);
    let cres = f.upload_frames(&sjob.id, &[("bad.jpg", bad_jpg)], &json!([{ "file": "bad.jpg", "boxes": [], "provenance": { "clip": "b.mp4", "dhash": "0123456789abcdef" } }])).await;
    assert_eq!((cres.added.len(), cres.skipped.len()), (0, 1));
}
