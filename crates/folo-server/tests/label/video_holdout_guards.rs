//! Upload-order invariance, atomic reserved-test holdout guards (`reviewed_only` and
//! `refuse_discarding_test_holdout`), and `active_learning_split.json` manifest guarantees.

use std::path::Path;

use folo_data::{AuditOptions, audit_dataset_with};
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::json;

use crate::video_splits::{frame_meta, patterned_png, reviewed_temporal};
use crate::{common, fixture};

fn named(split: &serde_json::Value, name: &str) -> serde_json::Value {
    common::merge(split.clone(), json!({ "name": name }))
}

#[track_caller]
fn assert_holdout(summary: &LabelSplitSummary) {
    assert_eq!(
        (summary.train_images, summary.val_images, summary.test_images, summary.excluded_near_duplicates),
        (1, 0, 1, 1)
    );
    assert_eq!(summary.test_clips, ["holdout.mp4"]);
}

#[tokio::test]
async fn upload_order_holdout_guards_and_manifests() {
    let t = TestDir::new("label-video-holdout");
    let home = t.join("home");
    let f = fixture(&home, vec![]);

    // Upload order invariance: uploading a `train` exact copy FIRST and the reserved `test` copy
    // SECOND preserves both through ingest so split deduplication protects `test` and drops the
    // colliding `train` copy (never leaking the test frame into `train`!).
    let ord_job = f.video_job("order-invariant", &["cat"]).await;
    let shared_bytes = patterned_png(91);
    let distinct_train = patterned_png(92);
    let first = f
        .upload_frames(
            &ord_job.id,
            &[("train_dup.png", shared_bytes.clone()), ("train_ok.png", distinct_train)],
            &json!([
                frame_meta("train_dup.png", "train.mp4", 0, "train", &json!([])),
                frame_meta("train_ok.png", "train.mp4", 20_000, "train", &json!([]))
            ]),
        )
        .await;
    assert_eq!(first.added.len(), 2);
    let second = f
        .upload_frames(
            &ord_job.id,
            &[("test_orig.png", shared_bytes.clone())],
            &json!([frame_meta("test_orig.png", "holdout.mp4", 0, "test", &json!([]))]),
        )
        .await;
    assert_eq!((second.added.len(), second.skipped.len()), (1, 0));
    let repeat = f
        .upload_frames(
            &ord_job.id,
            &[("test_orig_again.png", shared_bytes)],
            &json!([frame_meta("test_orig_again.png", "holdout.mp4", 0, "test", &json!([]))]),
        )
        .await;
    assert_eq!((repeat.added.len(), repeat.skipped.len()), (0, 1));

    // Reviewing ONLY the training frames while `test_orig.png` remains unreviewed MUST warn on preview
    // and refuse `reviewed_only` export atomically so `train_dup.png` can never leak into training!
    f.review_frames(&ord_job.id, &first.added).await;
    let temporal = reviewed_temporal(json!({ "val_fraction": 0.0 }));
    let unrev_pre = f.preview(&ord_job.id, temporal.clone()).await;
    assert!(unrev_pre.warnings.iter().any(|w| w.contains("test_orig.png") && w.contains("unreviewed")));
    f.reject_export(&ord_job.id, temporal.clone()).await;

    // Random strategy with refuse_discarding_test_holdout must refuse export whenever any test frame exists.
    let random = json!({ "val_fraction": 0.0, "reviewed_only": true, "split_strategy": "random" });
    let guarded = common::merge(random.clone(), json!({ "refuse_discarding_test_holdout": true }));
    let rand_refused_pre = f.preview(&ord_job.id, guarded.clone()).await;
    assert!(rand_refused_pre.warnings.iter().any(|w| w.contains("would be discarded by random split")));
    f.reject_export(&ord_job.id, named(&guarded, "order-rand-refused")).await;

    // Random strategy without the guard keeps backward compatibility.
    let rand_ok = f.preview(&ord_job.id, random.clone()).await;
    assert_eq!((rand_ok.train_images, rand_ok.excluded_unreviewed), (2, 1));
    assert!(!rand_ok.warnings.iter().any(|w| w.contains("reserved untouched test")));
    let rand_ds = f.export(&ord_job.id, named(&random, "order-rand-ok")).await;
    assert_eq!(rand_ds.splits.train, 2);

    f.review_frames(&ord_job.id, &second.added).await;
    // Even after the reserved test frame is reviewed, the guard still blocks random export.
    f.reject_export(&ord_job.id, named(&guarded, "order-rand-reviewed-refused")).await;

    let with_dhash = common::merge(temporal.clone(), json!({ "dedup_dhash_distance": 6 }));
    let ord_pre = f.preview(&ord_job.id, with_dhash).await;
    // Reserved `test` keeps `test_orig.png` (1 test), colliding `train_dup.png` is dropped (1 train, 1 dedup)!
    assert_holdout(&ord_pre);

    // Exact SHA-256 protection MUST ALSO hold when `dedup_dhash_distance` is OMITTED (`None`),
    // both for `temporal_blocks` (preserving reserved `test` first) and for `random` exports!
    let ord_no_dhash = f.preview(&ord_job.id, temporal.clone()).await;
    assert_holdout(&ord_no_dhash);
    let ord_ds = f.export(&ord_job.id, named(&temporal, "order-no-dhash")).await;
    assert_eq!(ord_ds.splits, Splits { train: 1, val: 0, test: 1 });
    let ord_loaded = folo_data::open(Path::new(&ord_ds.path)).unwrap();
    let ord_audit = audit_dataset_with(&ord_loaded, &AuditOptions::default());
    assert!(ord_audit.is_clean() && !ord_audit.has_split_leakage(), "{ord_audit:?}");

    // Even under `random` export with `dedup_dhash_distance` omitted, exact duplicates among
    // provenance-bearing uploads are deduplicated cleanly (3 images -> 2 unique, 1 excluded).
    let rand_no_dhash = f.preview(&ord_job.id, common::merge(random, json!({ "val_fraction": 0.5 }))).await;
    assert_eq!(rand_no_dhash.excluded_near_duplicates, 1);
    assert_eq!(rand_no_dhash.train_images + rand_no_dhash.val_images, 2);

    // Mixed plain + provenance exact duplicate exported with `random` and `dedup_dhash_distance`
    // omitted MUST still write `active_learning_split.json` even when the sole provenance copy is
    // the one deduplicated away (leaving all surviving clip lists empty).
    let mix_job = f.video_job("mixed-random-manifest", &["cat"]).await;
    let shared_mix = patterned_png(95);
    let plain_req = common::multipart(
        &format!("/api/label/jobs/{}/images", mix_job.id),
        &[],
        &[("image", "plain.png", Some("image/png"), shared_mix.as_slice())],
    );
    let plain_added: LabelImagesAdded = f.app.ok(plain_req).await;
    let prov_added = f
        .upload_frames(
            &mix_job.id,
            &[("video_copy.png", shared_mix)],
            &json!([{
                "file": "video_copy.png",
                "boxes": [],
                "provenance": { "clip": "clip_x.mp4", "timestamp_ms": 0 }
            }]),
        )
        .await;
    f.put_img(&mix_job.id, &plain_added.added[0].id, json!({ "boxes": [] })).await;
    f.put_img(&mix_job.id, &prov_added.added[0].id, json!({ "reviewed": true })).await;
    let mix_ds = f
        .export(
            &mix_job.id,
            json!({
                "name": "mixed-rand", "val_fraction": 0.5, "seed": 1, "split_strategy": "random"
            }),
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
