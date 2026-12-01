//! `GET /api/datasets/{id}/issues` in mock and real mode.

mod common;

use common::{Http, create_dangling_link, patch_json, write_shapes};
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::json;

fn count(page: &IssuePage, kind: &str) -> usize {
    page.issues.iter().filter(|i| i.kind == kind).count()
}

async fn issues(app: &Http, id: &str, q: &str) -> IssuePage {
    app.get(&format!("/api/datasets/{id}/issues{q}")).await
}

fn has_issue(p: &IssuePage, kind: &str, needle: &str) -> bool {
    p.issues.iter().any(|i| i.kind == kind && i.message.contains(needle))
}

#[tokio::test]
async fn mock_issues_agree_with_the_stats() {
    let app = Http::mock_app();
    let list: DatasetList = app.get("/api/datasets").await;
    for d in &list.datasets {
        let stats = app.get::<Dataset>(&format!("/api/datasets/{}", d.id)).await.stats.unwrap();
        let all = issues(&app, &d.id, "?limit=1000").await;
        assert!(all.total <= 1000 || all.issues.len() == 1000);
        let empty = issues(&app, &d.id, "?kind=empty_image&limit=1000").await;
        assert_eq!(empty.total, stats.empty_images, "{}", d.name);
        assert!(empty.issues.iter().all(|i| i.severity == IssueSeverity::Info && i.line.is_none()));
        let errors = all.issues.iter().filter(|i| i.severity == IssueSeverity::Error).count() as u64;
        assert_eq!(errors, stats.broken_labels, "{}: one error per broken label file", d.name);
        for i in &all.issues {
            assert!(ISSUE_KINDS.contains(&i.kind.as_str()), "{}", i.kind);
            assert!(i.file.starts_with("images/") || i.file.starts_with("labels/"), "{}", i.file);
            assert_eq!(i.line.is_some(), i.file.starts_with("labels/"), "{i:?}");
        }
        assert_eq!(issues(&app, &d.id, "?limit=1000").await, all);
    }
    let tid = &list.datasets.iter().find(|d| d.name == "traffic-cams").unwrap().id;
    let all = issues(&app, tid, "?limit=1000").await;
    assert!(count(&all, "clipped_box") + count(&all, "duplicate_image") > 0, "a few warnings");
    let page = issues(&app, tid, "?offset=2&limit=3").await;
    assert_eq!((page.total, page.issues.as_slice()), (all.total, &all.issues[2..5]));
    let errors = issues(&app, tid, "?severity=error&limit=1000").await;
    assert_eq!((errors.total, &errors.counts), (3, &all.counts));
    assert!(errors.issues.iter().all(|i| i.severity == IssueSeverity::Error && i.fix.is_some()));
    assert_eq!(all.counts.error + all.counts.warning + all.counts.info, all.total);
    assert_eq!(all.counts.by_kind.values().sum::<u64>(), all.total);
    assert_eq!(
        all.counts.by_kind.get("empty_image").copied().unwrap_or(0),
        count(&all, "empty_image") as u64
    );
    assert!(all.issues.iter().filter(|i| i.kind == "empty_image").all(|i| i.fix.is_none()));
    for (uri, st, code) in [
        (format!("/api/datasets/{tid}/issues?kind=nope"), 400, "invalid_query"),
        (format!("/api/datasets/{tid}/issues?severity=fatal"), 400, "invalid_query"),
        ("/api/datasets/ds_none/issues".into(), 404, "dataset_not_found"),
    ] {
        app.err_get(&uri, st, code).await;
    }
}

/// `stats.broken_labels` counts images left out for a broken label, one per broken label file, while `/issues`
/// lists every broken line.
#[tokio::test]
async fn real_broken_labels_count_the_images_left_out_not_the_lines() {
    let t = TestDir::new("issues-broken-count");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 10, 2);
    let clean = folo_data::open(&data).unwrap().split_sizes().iter().sum::<usize>() as u64;
    let three = "0 0.5 0.5 0.2 0.2\n42 0.5 0.5 0.1 0.1\n0 0.5 0.5\n0 1.5 1.5 0.2 0.2\n";
    std::fs::write(data.join("labels/train/000001.txt"), three).unwrap();
    std::fs::write(data.join("labels/train/000002.txt"), "42 0.5 0.5 0.1 0.1\n").unwrap();
    let app = Http::real_recheck(&home);
    let ds: Dataset = app.post("/api/datasets", json!({ "path": data })).await;
    assert_eq!(ds.stats.clone().unwrap().broken_labels, 2, "two broken label files");
    assert_eq!(ds.splits.train + ds.splits.val + ds.splits.test, clean - 2);
    let errors: IssuePage =
        app.get(&format!("/api/datasets/{}/issues?severity=error&limit=1000", ds.id)).await;
    let mut lines: Vec<(&str, Option<u32>)> =
        errors.issues.iter().map(|i| (i.file.as_str(), i.line)).collect();
    lines.sort();
    assert_eq!(
        lines,
        [
            ("labels/train/000001.txt", Some(2)),
            ("labels/train/000001.txt", Some(3)),
            ("labels/train/000001.txt", Some(4)),
            ("labels/train/000002.txt", Some(1)),
        ]
    );
}

#[tokio::test]
async fn real_coco_broken_labels_count_the_entries_dropped() {
    let t = TestDir::new("issues-broken-coco");
    let (home, yolo, coco) = (t.join("home"), t.join("shapes"), t.join("coco"));
    write_shapes(&yolo, 10, 2);
    let loaded = folo_data::open(&yolo).unwrap();
    let clean = loaded.split_sizes().iter().sum::<usize>() as u64;
    folo_data::convert::convert(&loaded, &coco, folo_data::Format::Coco).unwrap();
    let file = coco.join("annotations/instances_train.json");
    patch_json(&file, |v| {
        v["categories"].as_array_mut().unwrap().push(json!({}));
        v["annotations"]
            .as_array_mut()
            .unwrap()
            .push(json!({ "id": 999_999, "category_id": 0, "bbox": [1, 1, 4, 4], "area": 16, "iscrowd": 0 }));
    });
    let app = Http::real_recheck(&home);
    let ds: Dataset = app.post("/api/datasets", json!({ "path": coco, "format": "coco" })).await;
    assert_eq!(ds.stats.unwrap().broken_labels, 2, "a category and an annotation dropped");
    assert_eq!(ds.splits.train + ds.splits.val + ds.splits.test, clean, "no image left out");

    patch_json(&file, |v| {
        let (img, cat) = (v["images"][0]["id"].clone(), v["annotations"][0]["category_id"].clone());
        for (n, bbox) in [json!([1, 1, -4, 4]), json!("4 4")].into_iter().enumerate() {
            v["annotations"].as_array_mut().unwrap().push(
                json!({ "id": 999_000 + n, "image_id": img, "category_id": cat, "bbox": bbox, "area": 16, "iscrowd": 0 }),
            );
        }
    });
    let copy = t.join("coco2");
    std::fs::rename(&coco, &copy).unwrap();
    let ds: Dataset = app.post("/api/datasets", json!({ "path": copy, "format": "coco" })).await;
    assert_eq!(ds.stats.unwrap().broken_labels, 3, "one image for its two bad annotations, not two");
    assert_eq!(ds.splits.train + ds.splits.val + ds.splits.test, clean - 1);
}

#[tokio::test]
async fn real_issues_are_cached_and_refreshed() {
    let t = TestDir::new("issues-real");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 10, 2);
    std::fs::write(data.join("labels/train/000001.txt"), "0 0.5 0.5 0.2 0.2\n42 0.5 0.5 0.1 0.1\n").unwrap();
    std::fs::write(data.join("images/train/000002.png"), b"not a png").unwrap();
    std::fs::copy(data.join("images/train/000003.png"), data.join("images/train/000003b.png")).unwrap();
    let app = Http::real_recheck(&home);
    let ds: Dataset = app.post("/api/datasets", json!({ "path": data })).await;
    let uri = format!("/api/datasets/{}/issues?limit=1000", ds.id);
    let all: IssuePage = app.get(&uri).await;
    let find = |page: &IssuePage, kind: &str| page.issues.iter().find(|i| i.kind == kind).cloned();
    let overflow = find(&all, "class_overflow").expect("class_overflow");
    assert_eq!(
        (overflow.file.as_str(), overflow.line, overflow.severity, overflow.fix.as_deref()),
        ("labels/train/000001.txt", Some(2), IssueSeverity::Error, Some("delete line 2"))
    );
    assert_eq!(all.counts.by_kind["class_overflow"], 1);
    assert_eq!(find(&all, "corrupt_image").unwrap().file, "images/train/000002.png");
    assert_eq!(find(&all, "duplicate_image").unwrap().file, "images/train/000003b.png");
    assert_eq!(count(&all, "empty_image") as u64, ds.stats.unwrap().empty_images);
    let only: IssuePage = app.get(&format!("/api/datasets/{}/issues?kind=corrupt_image", ds.id)).await;
    assert_eq!((only.total, only.issues.len()), (1, 1));

    std::fs::write(data.join("labels/train/000001.txt"), "0 0.5 0.5 0.2 0.2\n").unwrap();
    std::fs::remove_file(data.join("images/train/000002.png")).unwrap();
    let fixed: IssuePage = app.get(&uri).await;
    assert!(find(&fixed, "class_overflow").is_none() && find(&fixed, "corrupt_image").is_none(), "{fixed:?}");
    drop(app);
    let app2 = Http::real_recheck(&home);
    assert_eq!(app2.get::<IssuePage>(&uri).await, fixed);
    app2.err_get("/api/datasets/ds_none/issues", 404, "dataset_not_found").await;
}

#[tokio::test]
async fn real_issues_report_and_refresh_dangling_links() {
    let t = TestDir::new("issues-dangling-link");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 10, 2);
    let guard = create_dangling_link(&data.join("images/train/dead"), &t.join("dead-target"));
    let app = Http::real_recheck(&home);
    let ds: Dataset = app.post("/api/datasets", json!({ "path": data })).await;
    let uri = format!("/api/datasets/{}/issues?limit=1000", ds.id);
    let all: IssuePage = app.get(&uri).await;
    let link_issue = all
        .issues
        .iter()
        .find(|i| i.file == "images/train/dead")
        .unwrap_or_else(|| panic!("expected dangling link issue in {all:?}"));
    assert_eq!((link_issue.kind.as_str(), link_issue.severity), ("other", IssueSeverity::Warning));
    assert!(link_issue.message.contains("dangling symlink"), "{link_issue:?}");

    drop(guard);
    let after: IssuePage = app.get(&uri).await;
    assert!(after.issues.iter().all(|i| i.file != "images/train/dead"), "{after:?}");
}

async fn external_yaml(t: &TestDir, val: &str) -> (Http, String) {
    write_shapes(&t.join("data"), 10, 2);
    std::fs::create_dir_all(t.join("cfg/nested")).unwrap();
    let yaml = t.join("cfg/nested/data.yaml");
    std::fs::write(
        &yaml,
        format!("path: ../../data\ntrain: images/train\nval: {val}\nnames: [circle, square, triangle]\n"),
    )
    .unwrap();
    let app = Http::real_recheck(&t.join("home"));
    let ds: Dataset = app.post("/api/datasets", json!({ "path": yaml })).await;
    (app, ds.id)
}

#[tokio::test]
async fn real_issues_refresh_dangling_split_outside_manifest_and_dataset_root() {
    let t = TestDir::new("issues-dangling-split-outside");
    let dead_val = t.join("cfg/external/val_dead");
    std::fs::create_dir_all(dead_val.parent().unwrap()).unwrap();
    let guard = create_dangling_link(&dead_val, &t.join("dead-target-a"));
    let (app, id) = external_yaml(&t, "../external/val_dead").await;
    assert!(has_issue(&issues(&app, &id, "?limit=1000").await, "other", "dead-target-a"));
    drop(guard);
    assert!(!has_issue(&issues(&app, &id, "?limit=1000").await, "other", "dangling symlink"));
    let guard_b = create_dangling_link(&dead_val, &t.join("dead-target-b"));
    assert!(has_issue(&issues(&app, &id, "?limit=1000").await, "other", "dead-target-b"));
    drop(guard_b);
    let _guard_c = create_dangling_link(&dead_val, &t.join("dead-target-c"));
    assert!(has_issue(&issues(&app, &id, "?limit=1000").await, "other", "dead-target-c"));
}

#[tokio::test]
async fn real_issues_refresh_external_mirrored_label_dangling_link_for_empty_split() {
    let t = TestDir::new("issues-dangling-ext-mirror-label");
    std::fs::create_dir_all(t.join("cfg/external/images/val")).unwrap();
    std::fs::create_dir_all(t.join("cfg/external/labels/val")).unwrap();
    let dead_lbl = t.join("cfg/external/labels/val/bad.txt");
    let guard = create_dangling_link(&dead_lbl, &t.join("lbl-target-a"));
    let (app, id) = external_yaml(&t, "../external/images/val").await;
    assert!(has_issue(&issues(&app, &id, "?limit=1000").await, "broken_label", "lbl-target-a"));
    drop(guard);
    assert!(issues(&app, &id, "?limit=1000").await.issues.iter().all(|i| i.kind != "broken_label"));
    let _guard_b = create_dangling_link(&dead_lbl, &t.join("lbl-target-b"));
    assert!(has_issue(&issues(&app, &id, "?limit=1000").await, "broken_label", "lbl-target-b"));
}
