//! The process-wide read guard (`folo_data::guard`). A separate test binary, because a guard stays installed for the
//! whole process: here it refuses any path with a `forbidden` component and any `classes.txt`.

mod common;

use common::{TempDir, write, write_png};
use folo_data::{FileDataset, Format, ImageEntry, LoadedDataset, OpenOptions, Split, open, open_with};
use std::path::Path;

#[test]
fn refused_reads_are_reported_and_not_descended() {
    assert!(folo_data::guard::install(|p: &Path| {
        !p.components().any(|c| c.as_os_str() == "forbidden")
            && p.file_name().is_none_or(|n| n != "classes.txt")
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

    let forbidden_ds = LoadedDataset {
        format: Format::Yolo,
        root: voc.path().to_path_buf(),
        classes: vec!["x".into()],
        train: FileDataset::new(
            Split::Train,
            vec!["x".into()],
            vec![ImageEntry {
                image: voc.join("forbidden/secret.png"),
                label: None,
                size: Some((16, 12)),
                boxes: vec![],
            }],
        ),
        val: FileDataset::new(Split::Val, vec!["x".into()], vec![]),
        test: FileDataset::new(Split::Test, vec!["x".into()], vec![]),
        report: Default::default(),
        sources: vec![],
    };
    let out = TempDir::new("guard-voc-out");
    let err = folo_data::convert::convert(&forbidden_ds, out.path(), Format::Yolo).unwrap_err();
    assert!(err.to_string().contains(folo_data::guard::DENIED), "{err}");
}
