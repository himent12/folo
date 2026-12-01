//! The hints of a dataset registration that failed honour the process-wide read guard (`folo mcp --confine`): a
//! folder or YAML it refuses is not looked into to phrase the error. A separate test binary, because a guard stays
//! installed for the whole process: here it refuses any `forbidden` folder and any `custom.yaml`.

mod common;

use std::path::Path;

use common::{Http, create_dangling_link, post_req};
use folo_test_support::TestDir;
use serde_json::{Value, json};

fn write_mini_ds(dir: &Path, px: [u8; 3], yaml: &str) -> std::path::PathBuf {
    std::fs::create_dir_all(dir.join("images/train")).unwrap();
    std::fs::create_dir_all(dir.join("labels/train")).unwrap();
    image::RgbImage::from_pixel(16, 16, image::Rgb(px)).save(dir.join("images/train/a.png")).unwrap();
    let lbl = dir.join("labels/train/a.txt");
    std::fs::write(&lbl, "0 0.5 0.5 0.4 0.4\n").unwrap();
    std::fs::write(dir.join("data.yaml"), yaml).unwrap();
    lbl
}

#[tokio::test]
async fn a_failed_registration_does_not_read_what_the_guard_refuses() {
    assert!(folo_data::guard::install(|p: &Path| {
        let in_root = p.components().any(|c| c.as_os_str() == "confined_root");
        let in_parent = p.components().any(|c| c.as_os_str() == "confined_parent");
        (!in_parent || in_root)
            && !p.components().any(|c| c.as_os_str() == "forbidden")
            && p.file_name().is_none_or(|n| n != "custom.yaml")
    }));
    let t = TestDir::new("confined-diagnostics");
    let yaml = "path: .\ntrain: images\nnames: [x]\n";
    for (dir, file) in [("a/child", "custom.yaml"), ("b/forbidden", "data.yaml"), ("c/open", "other.yaml")] {
        std::fs::create_dir_all(t.join(dir).join("images")).unwrap();
        std::fs::write(t.join(dir).join(file), yaml).unwrap();
    }
    let app = Http::real_recheck(&t.join("home"));
    let mut said = Vec::new();
    for parent in ["a", "b", "c"] {
        let (st, _, b) = app.send(post_req("/api/datasets", json!({ "path": t.join(parent) }))).await;
        assert_eq!(st.as_u16(), 400, "{parent}");
        let body: Value = serde_json::from_slice(&b).unwrap();
        said.push(body["error"]["message"].as_str().unwrap().replace('\\', "/"));
    }
    let names_inside = |m: &str| m.ends_with("inside it holds a dataset");
    assert!(!names_inside(&said[0]), "a refused YAML is not read: {}", said[0]);
    assert!(!names_inside(&said[1]), "a refused folder is not looked into: {}", said[1]);
    assert!(names_inside(&said[2]) && said[2].contains("c/open"), "an allowed one is: {}", said[2]);

    // Dangling-link probing must also honour the read guard and never overwrite a guard-denied issue.
    let forbidden_link = t.join("b/forbidden/dead");
    let link_guard = create_dangling_link(&forbidden_link, &t.join("dead-target"));
    assert_eq!(folo_server::dangling_link_message(&forbidden_link), None);
    let fp_with_link = folo_server::Fingerprint::of(std::slice::from_ref(&forbidden_link), &[]);
    assert_eq!((fp_with_link.files, fp_with_link.bytes), (0, 0));
    let mut report = folo_data::check::CheckReport {
        root: t.join("c/open"),
        format: folo_data::Format::Yolo,
        classes: vec!["x".into()],
        splits: [0, 0, 0],
        issues: vec![folo_data::check::CheckIssue {
            kind: folo_data::check::CheckKind::MissingImage,
            file: forbidden_link.clone(),
            line: None,
            message: format!("cannot read: {}", folo_data::guard::DENIED),
            fix: None,
        }],
    };
    folo_server::enrich_dangling_symlinks(&t.join("c/open"), &mut report);
    assert!(report.issues[0].message.contains(folo_data::guard::DENIED));

    // End-to-end confined registration referencing a refused dangling split: no dangling-link probe or issue.
    let allowed_ds = t.join("d/allowed");
    write_mini_ds(
        &allowed_ds,
        [10, 20, 30],
        "path: .\ntrain: images/train\nval: ../../b/forbidden/dead\nnames: [x]\n",
    );
    let ds: Value = app.created("/api/datasets", json!({ "path": allowed_ds })).await;
    let issues_body: Value =
        app.get(&format!("/api/datasets/{}/issues?limit=100", ds["id"].as_str().unwrap())).await;
    assert!(
        issues_body["issues"]
            .as_array()
            .unwrap()
            .iter()
            .all(|i| !i["message"].as_str().unwrap_or("").contains("dangling symlink")),
        "refused forbidden link must not be probed during registration: {issues_body}"
    );

    // A denied descendant under an allowed watch root is never enumerated or hashed by `Fingerprint::of`.
    let denied_sub = allowed_ds.join("forbidden");
    std::fs::create_dir_all(&denied_sub).unwrap();
    let fp_before = folo_server::Fingerprint::of(std::slice::from_ref(&allowed_ds), &[]);
    std::fs::write(denied_sub.join("secret.txt"), "top-secret-contents").unwrap();
    assert_eq!(fp_before, folo_server::Fingerprint::of(std::slice::from_ref(&allowed_ds), &[]));

    // Multi-level absent path under a refused folder is also rejected without probing.
    let fp_deep = folo_server::Fingerprint::of(&[t.join("b/forbidden/missing_a/missing_b")], &[]);
    assert_eq!((fp_deep.files, fp_deep.bytes, fp_deep.hash.as_str()), (0, 0, "cbf29ce484222325"));

    // A dataset directly at a confinement root still fingerprints its files and refreshes when labels change.
    let confined_root = t.join("confined_parent/confined_root");
    let lbl = write_mini_ds(&confined_root, [40, 50, 60], "path: .\ntrain: images/train\nnames: [x]\n");
    let fp_root = folo_server::Fingerprint::of(std::slice::from_ref(&confined_root), &[]);
    assert!(fp_root.files >= 3, "confinement root must be fingerprinted: {fp_root:?}");
    let root_ds: Value = app.created("/api/datasets", json!({ "path": confined_root })).await;
    let root_issues = format!("/api/datasets/{}/issues?limit=100", root_ds["id"].as_str().unwrap());
    assert_eq!(app.get::<Value>(&root_issues).await["total"], 0);
    std::fs::write(&lbl, "99 0.5 0.5 0.4 0.4\n").unwrap();
    let after: Value = app.get(&root_issues).await;
    assert!(
        after["issues"].as_array().unwrap().iter().any(|i| i["kind"] == "class_overflow"),
        "editing a dataset at the confinement root must invalidate its fingerprint: {after}"
    );

    drop(link_guard);
    assert_eq!(fp_with_link, folo_server::Fingerprint::of(&[forbidden_link], &[]));
}
