//! The process-wide read guard (`folo_data::guard`). A separate test binary, because a guard stays installed for the
//! whole process: here it refuses any path with a `forbidden` component and any `classes.txt` or `denied.png`.

mod common;

use common::{TempDir, age_hours, assert_err_contains, img_entry, write, write_png};
use folo_data::disk_cache::{DiskCacheOptions, DiskImageCache};
use folo_data::world::{WorldCheckKind, check_world, open_world};
use folo_data::{FileDataset, Format, ImageEntry, LoadedDataset, OpenOptions, Split, open, open_with};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static DENIED_ENTRY: OnceLock<PathBuf> = OnceLock::new();

#[test]
fn refused_reads_are_reported_and_not_descended() {
    assert!(
        folo_data::guard::install(|p: &Path| {
            !p.components().any(|c| c.as_os_str() == "forbidden")
                && DENIED_ENTRY.get().is_none_or(|entry| p != entry)
                && p.file_name().is_none_or(|n| n != "classes.txt" && n != "denied.png")
        }) && folo_data::guard::installed()
    );
    let root = TempDir::new("guard-walk");
    write_png(&root.join("images/train/ok.png"), 16, 12, [200, 10, 10]);
    write(&root.join("labels/train/ok.txt"), "0 0.5 0.5 0.2 0.2\n");
    for i in 0..5 {
        write_png(&root.join(format!("images/train/forbidden/deep/{i}.png")), 16, 12, [200, 10, 10]);
    }
    write(&root.join("classes.txt"), "secret\n");

    let ds = open(root.path()).unwrap();
    let msgs: Vec<&str> = ds.report.issues.iter().map(|i| i.message.as_str()).collect();
    assert!(
        ds.train.entries().len() == 1
            && msgs.iter().filter(|m| m.starts_with("cannot read folder")).count() == 1
            && !msgs.iter().any(|m| m.starts_with("cannot read image:"))
            && msgs.iter().any(|m| m.starts_with("cannot read class names"))
            && msgs.iter().all(|m| !m.contains("secret"))
            && !ds.classes.contains(&"secret".to_string())
            && msgs.iter().filter(|m| m.starts_with("cannot")).all(|m| m.contains(folo_data::guard::DENIED))
    );
    assert_err_contains(
        folo_data::read_image(&root.join("images/train/forbidden/deep/0.png")),
        folo_data::guard::DENIED,
    );

    let (big, cache) = (TempDir::new("guard-cache"), TempDir::new("guard-cache-dir"));
    for i in 0..folo_data::SCAN_CACHE_MIN_FILES + 4 {
        let p = big.join(format!("images/train/{i}.png"));
        write_png(&p, 16, 12, [200, 10, 10]);
        age_hours(&p, 1);
    }
    std::fs::create_dir_all(big.join("labels/train")).unwrap();
    folo_data::set_scan_cache_dir(Some(cache.path().to_path_buf()));
    let ds = open(big.path()).unwrap();
    folo_data::set_scan_cache_dir(None);
    assert_eq!(
        (ds.train.entries().len(), std::fs::read_dir(cache.path()).map(|r| r.count()).unwrap_or(0)),
        (folo_data::SCAN_CACHE_MIN_FILES + 4, 0)
    );

    let voc = TempDir::new("guard-voc");
    write_png(&voc.join("JPEGImages/ok.png"), 16, 12, [200, 10, 10]);
    write_png(&voc.join("forbidden/secret.png"), 16, 12, [200, 10, 10]);
    let obj = "<size><width>16</width><height>12</height></size><object><name>box</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>";
    write(
        &voc.join("Annotations/ok.xml"),
        format!("<annotation><filename>ok.png</filename>{obj}</annotation>"),
    );
    write(
        &voc.join("Annotations/bad.xml"),
        format!("<annotation><folder>forbidden</folder><filename>secret.png</filename>{obj}</annotation>"),
    );
    for verify_images in [true, false] {
        assert_eq!(
            open_with(voc.path(), &OpenOptions { format: Format::Voc, verify_images })
                .unwrap()
                .train
                .entries()
                .len(),
            1
        );
    }
    let cls = vec!["x".into()];
    let entry = ImageEntry { size: Some((16, 12)), ..img_entry(voc.join("forbidden/secret.png"), vec![]) };
    let forbidden_ds = LoadedDataset {
        format: Format::Yolo,
        root: voc.path().to_path_buf(),
        classes: cls.clone(),
        train: FileDataset::new(Split::Train, cls.clone(), vec![entry]),
        val: FileDataset::new(Split::Val, cls.clone(), vec![]),
        test: FileDataset::new(Split::Test, cls, vec![]),
        report: Default::default(),
        sources: vec![],
    };
    let out = TempDir::new("guard-voc-out");
    assert_err_contains(
        folo_data::convert::convert(&forbidden_ds, out.path(), Format::Yolo),
        folo_data::guard::DENIED,
    );

    // Denied world frame.
    let wroot = TempDir::new("guard-world");
    common::world::write_loose_train_manifest(wroot.path(), [16, 16], &["noop"], false, "episode");
    let denied = wroot.join("episode/frames/denied.png");
    write_png(&wroot.join("episode/frames/a.png"), 16, 16, [1, 2, 3]);
    write_png(&denied, 16, 16, [4, 5, 6]);
    let steps = wroot.join("episode/steps.jsonl");
    write(&steps, "");
    assert_err_contains(open_world(wroot.path()), "expected 1 transitions for 2 frames");
    write(&steps, r#"{"action":0}"#);
    assert_err_contains(open_world(wroot.path()), folo_data::guard::DENIED);
    let rep = check_world(wroot.path(), &Default::default()).unwrap();
    assert!(
        (rep.frames_checked, rep.error_count()) == (2, 1)
            && (rep.issues[0].kind, &rep.issues[0].file) == (WorldCheckKind::CorruptFrame, &denied)
            && rep.issues[0].message.contains(folo_data::guard::DENIED)
    );

    // Denied disk cache dir and entry.
    let droot = TempDir::new("guard-disk-cache");
    let image = droot.join("a.png");
    write_png(&image, 16, 12, [200, 10, 10]);
    age_hours(&image, 1);
    assert_err_contains(
        DiskImageCache::open(droot.join("forbidden"), DiskCacheOptions::default()),
        folo_data::guard::DENIED,
    );
    assert!(!droot.join("forbidden").exists());
    let dc = DiskImageCache::open(droot.join("cache"), DiskCacheOptions::default()).unwrap();
    let first = dc.get_or_decode(&image).unwrap();
    assert_eq!((dc.get_or_decode(&image).unwrap(), dc.stats().hits), (first.clone(), 1));
    let centry = std::fs::read_dir(dc.dir()).unwrap().next().unwrap().unwrap().path();
    DENIED_ENTRY.set(centry.clone()).unwrap();
    assert_eq!((dc.get_or_decode(&image).unwrap(), dc.stats().hits, dc.stats().misses), (first, 1, 2));
    assert!(centry.exists());
    dc.clear().unwrap();
    assert!(!centry.exists());
}
