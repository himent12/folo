//! Upload-order invariance, atomic reserved-test holdout guards (`reviewed_only` and
//! `refuse_discarding_test_holdout`), and `active_learning_split.json` manifest guarantees.

use std::path::Path;

use folo_data::{AuditOptions, audit_dataset_with};
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::json;

use crate::video_splits::{patterned_png, upload_with_meta};
use crate::{common, fixture};

#[tokio::test]
async fn upload_order_holdout_guards_and_manifests() {
    let t = TestDir::new("label-video-holdout");
    let home = t.join("home");
    let f = fixture(&home, vec![]);

    // Upload order invariance: uploading a `train` exact copy FIRST and the reserved `test` copy
    // SECOND preserves both through ingest so split deduplication protects `test` and drops the
    // colliding `train` copy (never leaking the test frame into `train`!).
    let ord_job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "order-invariant", "classes": ["cat"] })).await;
    let ouri = format!("/api/label/jobs/{}", ord_job.id);
    let shared_bytes = patterned_png(91);
    let distinct_train = patterned_png(92);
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

    // Random strategy with `refuse_discarding_test_holdout: true` MUST atomically refuse export
    // against the job snapshot whenever any `split_hint: "test"` frame exists (reviewed or not).
    let rand_refused_pre: LabelSplitSummary = f
        .app
        .post(
            &format!("{ouri}/dataset/preview"),
            json!({
                "val_fraction": 0.0,
                "reviewed_only": true,
                "split_strategy": "random",
                "refuse_discarding_test_holdout": true
            }),
        )
        .await;
    assert!(rand_refused_pre.warnings.iter().any(|w| w.contains("would be discarded by random split")));
    f.app
        .err_post(
            &format!("{ouri}/dataset"),
            json!({
                "name": "order-rand-refused",
                "val_fraction": 0.0,
                "reviewed_only": true,
                "split_strategy": "random",
                "refuse_discarding_test_holdout": true
            }),
            400,
            "invalid_dataset",
        )
        .await;

    // Random strategy without `refuse_discarding_test_holdout` (or explicit false) keeps backward compatibility.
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
    // Even after the reserved test frame IS reviewed, `refuse_discarding_test_holdout: true` still blocks random export.
    f.app
        .err_post(
            &format!("{ouri}/dataset"),
            json!({
                "name": "order-rand-reviewed-refused",
                "val_fraction": 0.0,
                "reviewed_only": true,
                "split_strategy": "random",
                "refuse_discarding_test_holdout": true
            }),
            400,
            "invalid_dataset",
        )
        .await;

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
