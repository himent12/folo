//! What a recorded dataset knows about its files, and what it refuses.

use super::*;
use crate::loader::{DataLoader, LoaderConfig};
use crate::ram_cache::CacheMode;
use crate::{AugmentConfig, FileDataset};
use folo_test_support::TestDir;

fn write(path: &Path, content: impl AsRef<[u8]>) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, content).unwrap();
}

/// A PNG with a byte behind its end, which no decoder looks at.
fn png(path: &Path, shade: u8, behind: u8) {
    let mut bytes = Vec::new();
    image::RgbImage::from_pixel(40, 30, image::Rgb([shade, 90, 30]))
        .write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png)
        .unwrap();
    bytes.push(behind);
    write(path, bytes);
}

/// Changes the last byte of a file, which keeps its length and time.
fn change_last_byte(path: &Path) {
    let time = std::fs::metadata(path).unwrap().modified().unwrap();
    let mut bytes = std::fs::read(path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(path, bytes).unwrap();
    std::fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
}

fn yolo(root: &Path) {
    write(&root.join("data.yaml"), "path: .\ntrain: train.txt\nval: images/val\nnames: [a, b]\n");
    write(&root.join("train.txt"), "./images/train/0.png\n./images/train/1.png\n./images/train/empty.png\n");
    for (i, name) in ["train/0", "train/1", "train/empty", "val/0"].into_iter().enumerate() {
        png(&root.join(format!("images/{name}.png")), 50 * i as u8, 0);
        if i != 2 {
            write(&root.join(format!("labels/{name}.txt")), format!("{} 0.5 0.5 0.2 0.3\n", i % 2));
        }
    }
    write(
        &root.join("soft_scores.jsonl"),
        "{\"file\":\"images/train/0.png\",\"is_pseudo\":true,\"scores\":[0.5]}\n",
    );
}

fn coco(root: &Path) {
    for split in ["train", "val"] {
        for i in 0..3 {
            png(&root.join(format!("{split}2017/{i}.png")), 40 * i + split.len() as u8, 0);
        }
        write(
            &root.join(format!("annotations/instances_{split}2017.json")),
            r#"{"images":[{"id":1,"file_name":"0.png","width":40,"height":30},{"id":2,"file_name":"1.png","width":40,"height":30},{"id":2,"file_name":"2.png","width":40,"height":30},{"id":4,"file_name":"gone.png","width":40,"height":30}],"annotations":[{"image_id":1,"category_id":1,"bbox":[1,2,10,5]}],"categories":[{"id":1,"name":"cat"}]}"#,
        );
    }
}

fn voc(root: &Path) {
    let xml = |name: &str| {
        format!(
            "<annotation><filename>{name}.png</filename><size><width>40</width><height>30</height></size><object>\
             <name>cat</name><bndbox><xmin>3</xmin><ymin>4</ymin><xmax>20</xmax><ymax>20</ymax></bndbox></object>\
             </annotation>"
        )
    };
    for (i, name) in ["a", "b", "bad"].into_iter().enumerate() {
        png(&root.join(format!("JPEGImages/{name}.png")), 60 * i as u8, 0);
        let text = if name == "bad" { "<annotation><object>".into() } else { xml(name) };
        write(&root.join(format!("Annotations/{name}.xml")), text);
    }
    write(&root.join("ImageSets/Main/train.txt"), "a\nbad\ngone\n");
    write(&root.join("ImageSets/Main/val.txt"), "b\n");
}

fn recorded(root: &Path) -> LoadedDataset {
    open_recorded(root, &OpenOptions::default(), &[Split::Train, Split::Val]).unwrap()
}

fn log_of(ds: &LoadedDataset) -> &Arc<FileLog> {
    ds.train.file_log().unwrap()
}

/// The names of the files with a role, after a check of every digest against the file.
fn names(ds: &LoadedDataset, role: FileRole) -> Vec<String> {
    let log = log_of(ds);
    let mut names = Vec::new();
    for f in log.files() {
        let digest: [u8; 32] = Sha256::digest(std::fs::read(&f.path).unwrap()).into();
        assert_eq!((f.sha256, log.sha256(&f.path)), (digest, Some(digest)), "{}", f.path.display());
        if f.role == role {
            names.push(log.relative(&f.path).unwrap());
        }
    }
    names.sort();
    names
}

#[test]
fn every_file_is_listed_with_the_digest_of_its_content() {
    type Case = (fn(&Path), &'static [&'static str], &'static [&'static str], &'static [&'static str]);
    let cases: [Case; 3] = [
        (
            yolo,
            &["images/train/0.png", "images/train/1.png", "images/train/empty.png", "images/val/0.png"],
            &["labels/train/0.txt", "labels/train/1.txt", "labels/val/0.txt"],
            &["data.yaml", "soft_scores.jsonl", "train.txt"],
        ),
        (
            coco,
            &["train2017/0.png", "train2017/1.png", "val2017/0.png", "val2017/1.png"],
            &[],
            &["annotations/instances_train2017.json", "annotations/instances_val2017.json"],
        ),
        (
            voc,
            &["JPEGImages/a.png", "JPEGImages/b.png", "JPEGImages/bad.png"],
            &["Annotations/a.xml", "Annotations/b.xml", "Annotations/bad.xml"],
            &["ImageSets/Main/train.txt", "ImageSets/Main/val.txt"],
        ),
    ];
    for (make, images, labels, about) in cases {
        let dir = TestDir::new("recorded-files");
        make(&dir);
        let ds = recorded(&dir);
        assert_eq!(names(&ds, FileRole::Image), images);
        assert_eq!(names(&ds, FileRole::Label), labels);
        assert_eq!(names(&ds, FileRole::Description), about);
        let plain = super::super::open(&*dir).unwrap();
        for (a, b) in [(&ds.train, &plain.train), (&ds.val, &plain.val)] {
            assert_eq!(a.entries(), b.entries());
            assert!(Arc::ptr_eq(a.file_log().unwrap(), log_of(&ds)) && b.file_log().is_none());
        }
        assert_eq!(log_of(&ds).relative(&dir.join("../elsewhere.png")), None);
    }
}

#[test]
fn a_picture_that_is_left_out_is_named_with_its_reason() {
    let left = |make: fn(&Path)| {
        let dir = TestDir::new("recorded-left-out");
        make(&dir);
        let ds = recorded(&dir);
        let log = log_of(&ds);
        let name = |p: &Path| log.relative(p).unwrap_or_else(|| p.display().to_string());
        let left = log.left_out();
        left.iter().map(|l| (name(&l.image), name(&l.file), l.kind)).collect::<Vec<_>>()
    };
    let of = |image: &str, file: &str, kind| (image.to_string(), file.to_string(), kind);
    let broken_yolo = |root: &Path| {
        yolo(root);
        write(&root.join("labels/train/1.txt"), "0 0.5 half 0.2 0.3\n");
        write(&root.join("images/val/0.png"), "not a picture");
    };
    assert_eq!(
        left(broken_yolo),
        [
            of("images/train/1.png", "labels/train/1.txt", IssueKind::BrokenLabel),
            of("images/val/0.png", "images/val/0.png", IssueKind::CorruptImage),
        ]
    );
    let coco_left = left(coco);
    for split in ["train", "val"] {
        let (gone, json) =
            (format!("{split}2017/gone.png"), format!("annotations/instances_{split}2017.json"));
        for (file, kind) in [(gone, IssueKind::MissingImage), (json, IssueKind::Other)] {
            assert!(coco_left.iter().any(|l| l.1 == file && l.2 == kind), "{file} {kind:?}: {coco_left:?}");
        }
    }
    assert_eq!(coco_left.len(), 4);
    let voc_left = left(voc);
    assert!(voc_left.iter().any(|l| l.0 == "gone" && l.1 == "ImageSets/Main/train.txt"), "{voc_left:?}");
    assert!(voc_left.iter().any(|l| l.1 == "Annotations/bad.xml" && l.2 == IssueKind::BrokenLabel));
    assert_eq!(voc_left.len(), 2);
}

/// The first epoch of a loader over the training pictures: the error, if there is one.
fn epoch(ds: &FileDataset, cache: CacheMode, augment: Option<AugmentConfig>) -> Result<()> {
    let cfg = LoaderConfig { batch_size: 2, imgsz: 32, workers: 2, cache, augment, ..Default::default() };
    DataLoader::new(Arc::new(ds.clone()), cfg).unwrap().epoch(0).try_for_each(|b| b.map(drop))
}

#[test]
fn a_picture_with_other_content_is_refused_when_it_is_read() {
    let dir = TestDir::new("recorded-changed");
    yolo(&dir);
    let (ds, plain) = (recorded(&dir), super::super::open(&*dir).unwrap());
    let mosaic = || Some(AugmentConfig::default());
    for cache in [CacheMode::None, CacheMode::Ram] {
        epoch(&ds.train, cache, mosaic()).unwrap();
    }
    let index =
        |ds: &FileDataset| (0..ds.len()).find(|&i| ds.image_path(i).unwrap().ends_with("1.png")).unwrap();
    assert_eq!(ds.train.get(index(&ds.train)).unwrap(), plain.train.get(index(&plain.train)).unwrap());

    change_last_byte(&dir.join("images/train/1.png"));
    let refused = |r: Result<()>| {
        let e = r.unwrap_err();
        assert!(matches!(&e, DataError::Changed { path, .. } if path.ends_with("1.png")), "{e}");
        assert!(e.to_string().contains("images/train/1.png"), "{e}");
    };
    refused(ds.train.get(index(&ds.train)).map(drop));
    for cache in [CacheMode::None, CacheMode::Ram] {
        for augment in [None, mosaic()] {
            refused(epoch(&ds.train, cache, augment));
            epoch(&plain.train, cache, augment).unwrap();
        }
    }
    // The other pictures, and the same one with its old content, are still right.
    assert!(ds.val.get(0).is_ok());
    change_last_byte(&dir.join("images/train/1.png"));
    epoch(&ds.train, CacheMode::None, None).unwrap();

    std::fs::remove_file(dir.join("images/train/1.png")).unwrap();
    refused(epoch(&ds.train, CacheMode::None, None));
}

#[test]
fn the_first_read_of_a_file_fixes_its_content() {
    let log = FileLog::default();
    let (a, b) = (Path::new("a.txt"), Path::new("b.txt"));
    log.see(a, FileRole::Label, b"1").unwrap();
    log.see(a, FileRole::Label, b"1").unwrap();
    assert!(log.changed.get().is_none());
    assert!(matches!(log.see(a, FileRole::Label, b"2"), Err(DataError::Changed { .. })));
    assert_eq!(log.changed.get().map(PathBuf::as_path), Some(a));
    log.see(b, FileRole::Label, b"2").unwrap();
    // After opening, a file that was not read then is as wrong as a changed one.
    log.root.set(PathBuf::from(".")).unwrap();
    assert!(log.see(b, FileRole::Label, b"2").is_ok());
    assert!(matches!(log.see(Path::new("c.txt"), FileRole::Label, b"3"), Err(DataError::Changed { .. })));
    assert_eq!(log.files().len(), 2);
}

#[test]
fn a_file_has_one_digest_however_its_path_is_spelled() {
    let (log, dir) = (FileLog::default(), TestDir::new("recorded-spelling"));
    let see = |path: &str, bytes: &[u8]| log.see(&dir.join(path), FileRole::Image, bytes);
    see("images/a.png", b"one").unwrap();
    see("labels/../images/a.png", b"one").unwrap();
    assert!(matches!(see("labels/../images/a.png", b"two"), Err(DataError::Changed { .. })));
    assert_eq!(log.files().len(), 1);
    assert!(log.sha256(&dir.join("images/../images/a.png")).is_some());
}
