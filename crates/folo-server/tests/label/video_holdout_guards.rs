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
    let f = fixture(&t.join("home"), vec![]);

    // Uploading train copy first and reserved test copy second preserves both; duplicate test skips.
    let ord_job = f.video_job("order-invariant", &["cat"]).await;
    let shared = patterned_png(91);
    let first = f
        .upload_frames(
            &ord_job.id,
            &[("train_dup.png", shared.clone()), ("train_ok.png", patterned_png(92))],
            &json!([
                frame_meta("train_dup.png", "train.mp4", 0, "train", &json!([])),
                frame_meta("train_ok.png", "train.mp4", 20_000, "train", &json!([])),
            ]),
        )
        .await;
    let second = f
        .upload_frames(
            &ord_job.id,
            &[("test_orig.png", shared.clone())],
            &json!([frame_meta("test_orig.png", "holdout.mp4", 0, "test", &json!([]))]),
        )
        .await;
    let repeat = f
        .upload_frames(
            &ord_job.id,
            &[("test_again.png", shared)],
            &json!([frame_meta("test_again.png", "holdout.mp4", 0, "test", &json!([]))]),
        )
        .await;
    assert_eq!((first.added.len(), second.added.len(), repeat.skipped.len()), (2, 1, 1));

    // Unreviewed test frame blocks reviewed_only temporal export; random guard blocks random export.
    f.review_frames(&ord_job.id, &first.added).await;
    let temporal = reviewed_temporal(json!({ "val_fraction": 0.0 }));
    assert!(
        f.preview(&ord_job.id, temporal.clone())
            .await
            .warnings
            .iter()
            .any(|w| w.contains("test_orig.png") && w.contains("unreviewed"))
    );
    f.reject_export(&ord_job.id, temporal.clone()).await;

    let random = json!({ "val_fraction": 0.0, "reviewed_only": true, "split_strategy": "random" });
    let guarded = common::merge(random.clone(), json!({ "refuse_discarding_test_holdout": true }));
    f.reject_export(&ord_job.id, named(&guarded, "order-rand-refused")).await;
    assert_eq!(f.export(&ord_job.id, named(&random, "order-rand-ok")).await.splits.train, 2);

    f.review_frames(&ord_job.id, &second.added).await;
    f.reject_export(&ord_job.id, named(&guarded, "order-rand-reviewed-refused")).await;

    // Reserved test is protected both with and without dHash; exact dedup holds under random too.
    assert_holdout(
        &f.preview(&ord_job.id, common::merge(temporal.clone(), json!({ "dedup_dhash_distance": 6 }))).await,
    );
    assert_holdout(&f.preview(&ord_job.id, temporal.clone()).await);
    let ord_ds = f.export(&ord_job.id, named(&temporal, "order-no-dhash")).await;
    assert_eq!(ord_ds.splits, Splits { train: 1, val: 0, test: 1 });
    assert!(
        audit_dataset_with(&folo_data::open(Path::new(&ord_ds.path)).unwrap(), &AuditOptions::default())
            .is_clean()
    );
    assert_eq!(
        f.preview(&ord_job.id, common::merge(random, json!({ "val_fraction": 0.5 })))
            .await
            .excluded_near_duplicates,
        1
    );

    // Mixed plain + provenance exact dup under random still writes `active_learning_split.json`.
    let mix = f.video_job("mixed-random", &["cat"]).await;
    let s = patterned_png(95);
    let plain: LabelImagesAdded = f
        .app
        .ok(common::multipart(
            &format!("/api/label/jobs/{}/images", mix.id),
            &[],
            &[("image", "plain.png", Some("image/png"), s.as_slice())],
        ))
        .await;
    let prov = f.upload_frames(&mix.id, &[("video.png", s)], &json!([{ "file": "video.png", "boxes": [], "provenance": { "clip": "c.mp4", "timestamp_ms": 0 } }])).await;
    f.put_img(&mix.id, &plain.added[0].id, json!({ "boxes": [] })).await;
    f.put_img(&mix.id, &prov.added[0].id, json!({ "reviewed": true })).await;
    let mds = f
        .export(
            &mix.id,
            json!({ "name": "mixed-rand", "val_fraction": 0.5, "seed": 1, "split_strategy": "random" }),
        )
        .await;
    assert!(Path::new(&mds.path).join("active_learning_split.json").is_file());
    let ms = f.job(&mix.id).await.last_export.unwrap();
    assert!(ms.excluded_near_duplicates == 1 && ms.train_clips.is_empty());
}
