//! The process-wide read guard (`folo_data::guard`). A separate test binary, because a guard stays installed for the
//! whole process: here it refuses any path with a `forbidden` component and any `classes.txt` or `denied.png`.

mod common;

use common::{TempDir, write, write_png};
use folo_data::{FileDataset, Format, ImageEntry, LoadedDataset, OpenOptions, Split, open, open_with};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// One more path to refuse, known only later.
static DENIED_ENTRY: OnceLock<PathBuf> = OnceLock::new();

#[test]
fn refused_reads_are_reported_and_not_descended() {
    assert!(folo_data::guard::install(|p: &Path| {
        !p.components().any(|c| c.as_os_str() == "forbidden")
            && DENIED_ENTRY.get().is_none_or(|entry| p != entry)
            && p.file_name().is_none_or(|n| n != "classes.txt" && n != "denied.png")
    }));
    assert!(folo_data::guard::installed());
    let root = TempDir::new("guard-walk");
    write_png(&root.join("images/train/ok.png"), 16, 12, [200, 10, 10]);
    write(&root.join("labels/train/ok.txt"), "0 0.5 0.5 0.2 0.2\n");
    for i in 0..5 {
        write_png(&root.join(format!("images/train/forbidden/deep/{i}.png")), 16, 12, [200, 10, 10]);
    }
    write(&root.join("classes.txt"), "secret\n");

    let ds = open(root.path()).unwrap();
    assert_eq!(ds.train.entries().len(), 1);
    let msgs: Vec<&str> = ds.report.issues.iter().map(|i| i.message.as_str()).collect();
    assert_eq!(msgs.iter().filter(|m| m.starts_with("cannot read folder")).count(), 1, "{msgs:?}");
    assert!(!msgs.iter().any(|m| m.starts_with("cannot read image:")), "{msgs:?}");
    assert!(msgs.iter().any(|m| m.starts_with("cannot read class names")), "{msgs:?}");
    assert!(msgs.iter().all(|m| !m.contains("secret")) && !ds.classes.contains(&"secret".to_string()));
    assert!(msgs.iter().filter(|m| m.starts_with("cannot")).all(|m| m.contains(folo_data::guard::DENIED)));
    let e = folo_data::read_image(&root.join("images/train/forbidden/deep/0.png")).unwrap_err();
    assert!(e.to_string().contains(folo_data::guard::DENIED), "{e}");

    let (big, cache) = (TempDir::new("guard-cache"), TempDir::new("guard-cache-dir"));
    for i in 0..folo_data::SCAN_CACHE_MIN_FILES + 4 {
        let p = big.join(format!("images/train/{i}.png"));
        write_png(&p, 16, 12, [200, 10, 10]);
        std::fs::File::options()
            .write(true)
            .open(&p)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(3600))
            .unwrap();
    }
    std::fs::create_dir_all(big.join("labels/train")).unwrap();
    folo_data::set_scan_cache_dir(Some(cache.path().to_path_buf()));
    let ds = open(big.path()).unwrap();
    folo_data::set_scan_cache_dir(None);
    assert_eq!(ds.train.entries().len(), folo_data::SCAN_CACHE_MIN_FILES + 4);
    assert_eq!(std::fs::read_dir(cache.path()).map(|r| r.count()).unwrap_or(0), 0);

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
        let ds = open_with(voc.path(), &OpenOptions { format: Format::Voc, verify_images }).unwrap();
        assert_eq!(ds.train.entries().len(), 1, "verify={verify_images}");
    }

    let cls = vec!["x".into()];
    let entry = ImageEntry {
        image: voc.join("forbidden/secret.png"),
        label: None,
        size: Some((16, 12)),
        boxes: vec![],
        weights: None,
    };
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
    let err = folo_data::convert::convert(&forbidden_ds, out.path(), Format::Yolo).unwrap_err();
    assert!(err.to_string().contains(folo_data::guard::DENIED), "{err}");

    check_denied_world_frame();
    check_denied_disk_cache();
}

/// A disk cache is not opened in a refused folder, nor is the folder made. A refused entry in an allowed folder is not
/// read, and looking for it leaves it there. (The size limit and `clear` do delete it: the guard is about reading.)
fn check_denied_disk_cache() {
    use folo_data::disk_cache::{DiskCacheOptions, DiskImageCache};

    let root = TempDir::new("guard-disk-cache");
    let image = root.join("a.png");
    write_png(&image, 16, 12, [200, 10, 10]);
    let hour_ago = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
    std::fs::File::options().write(true).open(&image).unwrap().set_modified(hour_ago).unwrap();
    let err = DiskImageCache::open(root.join("forbidden"), DiskCacheOptions::default()).unwrap_err();
    assert!(err.to_string().contains(folo_data::guard::DENIED), "{err}");
    assert!(!root.join("forbidden").exists());

    let cache = DiskImageCache::open(root.join("cache"), DiskCacheOptions::default()).unwrap();
    let first = cache.get_or_decode(&image).unwrap();
    assert_eq!((cache.get_or_decode(&image).unwrap(), cache.stats().hits), (first.clone(), 1));
    let entry = std::fs::read_dir(cache.dir()).unwrap().next().unwrap().unwrap().path();
    DENIED_ENTRY.set(entry.clone()).unwrap();
    assert_eq!(cache.get_or_decode(&image).unwrap(), first);
    assert_eq!((cache.stats().hits, cache.stats().misses), (1, 2));
    assert!(entry.exists());
    cache.clear().unwrap();
    assert!(!entry.exists());
}

fn check_denied_world_frame() {
    use common::world::{train_splits, write_discrete_world_manifest};
    use folo_data::world::{FrameCodec, WorldCheckKind, WorldStorage, check_world, open_world};

    let root = TempDir::new("guard-world");
    write_discrete_world_manifest(
        root.path(),
        WorldStorage::Frames,
        FrameCodec::Png,
        [16, 16],
        &["noop"],
        false,
        train_splits(&["episode"]),
    );
    let denied = root.join("episode/frames/denied.png");
    write_png(&root.join("episode/frames/a.png"), 16, 16, [1, 2, 3]);
    write_png(&denied, 16, 16, [4, 5, 6]);
    let steps = root.join("episode/steps.jsonl");
    write(&steps, "");
    let err = open_world(root.path()).err().unwrap();
    assert!(err.to_string().contains("expected 1 transitions for 2 frames"), "{err}");

    write(&steps, r#"{"action":0}"#);
    let err = open_world(root.path()).err().unwrap();
    assert!(err.to_string().contains(folo_data::guard::DENIED), "{err}");
    let report = check_world(root.path(), &Default::default()).unwrap();
    assert_eq!((report.frames_checked, report.error_count()), (2, 1));
    let issue = &report.issues[0];
    assert_eq!((issue.kind, &issue.file), (WorldCheckKind::CorruptFrame, &denied));
    assert!(issue.message.contains(folo_data::guard::DENIED), "{issue:?}");
}
