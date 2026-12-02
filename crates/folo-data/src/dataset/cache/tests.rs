//! The scan cache tests.

use super::*;
use crate::dataset::{LoadedDataset, OpenOptions, Split, open_with};
use folo_test_support::TestDir;
use std::time::Duration;

fn settings(cache: &Path) -> Settings {
    Settings { dir: Some(cache.to_path_buf()), min_files: 1, list: true, now: None }
}
fn uncached() -> Settings {
    Settings { dir: None, min_files: usize::MAX, list: false, now: None }
}
fn set_mtime(path: &Path, t: SystemTime) {
    std::fs::File::options().write(true).open(path).unwrap().set_modified(t).unwrap();
}
fn age(path: &Path) {
    set_mtime(path, SystemTime::now() - Duration::from_secs(3600));
}
fn png(path: &Path, w: u32, h: u32) {
    image::RgbImage::from_pixel(w, h, image::Rgb([90, 120, 30])).save(path).unwrap();
    age(path);
}
fn write(path: &Path, text: &str) {
    std::fs::write(path, text).unwrap();
    age(path);
}
fn padded_png(path: &Path, w: u32, h: u32, len: usize) {
    let mut bytes = Vec::new();
    image::RgbImage::from_pixel(w, h, image::Rgb([90, 120, 30]))
        .write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png)
        .unwrap();
    assert!(bytes.len() <= len);
    bytes.resize(len, 0);
    std::fs::write(path, bytes).unwrap();
}
fn view(d: &LoadedDataset) -> String {
    format!(
        "{:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        d.format,
        d.classes,
        d.train.entries(),
        d.val.entries(),
        d.test.entries(),
        d.report,
        d.sources
    )
}
fn open(path: &Path, s: Settings) -> String {
    with_settings(s, || view(&open_with(path, &OpenOptions::default()).unwrap()))
}

struct Env {
    data: TestDir,
    cache: TestDir,
}
impl Env {
    fn new(name: &str, make: fn(&Path)) -> Self {
        let data = TestDir::new(&format!("scan-{name}"));
        let cache = TestDir::new(&format!("scan-{name}-cache"));
        make(&data);
        Env { data, cache }
    }
    fn plain(&self) -> String {
        open(&self.data, uncached())
    }
    fn cached(&self) -> String {
        open(&self.data, settings(&self.cache))
    }
    fn settings(&self) -> Settings {
        settings(&self.cache)
    }
}

fn yolo(root: &Path) {
    for split in ["train", "val"] {
        for kind in ["images", "labels"] {
            std::fs::create_dir_all(root.join(kind).join(split)).unwrap();
        }
    }
    write(&root.join("data.yaml"), "path: .\ntrain: images/train\nval: images/val\nnames: [a, b]\n");
    for i in 0..4 {
        png(&root.join(format!("images/train/{i}.png")), 20 + i, 10);
        write(&root.join(format!("labels/train/{i}.txt")), &format!("{} 0.5 0.5 0.2 0.{}\n", i % 2, i + 1));
    }
    for (img, lbl) in [
        ("background", None),
        ("broken", Some("7 0.5 0.5 0.2 0.2\n")),
        ("warned", Some("0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n")),
    ] {
        png(&root.join(format!("images/train/{img}.png")), 8, 8);
        if let Some(t) = lbl {
            write(&root.join(format!("labels/train/{img}.txt")), t);
        }
    }
    write(&root.join("images/train/corrupt.png"), "not a png");
    png(&root.join("images/val/v.png"), 30, 12);
    write(&root.join("labels/val/v.txt"), "1 0.4 0.4 0.1 0.1\n");
}

fn coco(root: &Path) {
    for d in ["annotations", "train2017", "val2017"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    for (dir, n) in [("train2017", 5), ("val2017", 2)] {
        for i in 0..n {
            png(&root.join(dir).join(format!("{i}.png")), 40, 30);
        }
    }
    write(&root.join("train2017/bad.png"), "x");
    write(
        &root.join("annotations/instances_train2017.json"),
        r#"{"images":[{"id":1,"file_name":"0.png","width":40,"height":30},{"id":2,"file_name":"1.png","width":41,"height":30},{"id":3,"file_name":"2.png"},{"id":3,"file_name":"3.png"},{"id":4,"file_name":"4.png","width":40,"height":30},{"id":5,"file_name":"bad.png","width":4,"height":3},{"id":6,"file_name":"gone.png","width":4,"height":3}],"annotations":[{"image_id":1,"category_id":1,"bbox":[1.25,2,10.1,5]},{"image_id":1,"category_id":3,"bbox":[0,0,39,29]},{"image_id":2,"category_id":9,"bbox":[0,0,1,1]},{"image_id":3,"category_id":1,"bbox":[0,0,0,1]},{"image_id":4,"category_id":1,"bbox":"x"},{"image_id":99,"category_id":1,"bbox":[0,0,1,1]},{"image_id":1,"category_id":1,"bbox":[0,0,1,1],"iscrowd":1}],"categories":[{"id":1,"name":"cat"},{"id":3,"name":"dog"}]}"#,
    );
    write(
        &root.join("annotations/instances_val2017.json"),
        r#"{"images":[{"id":1,"file_name":"0.png","width":40,"height":30},{"id":2,"file_name":"1.png","width":40,"height":30}],"annotations":[{"image_id":2,"category_id":3,"bbox":[3,4,5,6]}],"categories":[{"id":1,"name":"cat"},{"id":3,"name":"dog"},{"id":4,"name":"eel"}]}"#,
    );
}

#[test]
fn yolo_opens_the_same_with_and_without_the_cache_and_sees_changes() {
    let e = Env::new("yolo", yolo);
    let plain = e.plain();
    assert_eq!(e.cached(), plain);
    assert!(std::fs::read_dir(&*e.cache).unwrap().count() >= 2);
    assert_eq!(e.cached(), plain);

    let label = e.data.join("labels/train/0.txt");
    let meta = std::fs::metadata(&label).unwrap();
    let (stamp, mtime) = (Stamp::of(&meta).unwrap(), meta.modified().unwrap());
    std::fs::write(&label, "1 0.5 0.5 0.2 0.1\n").unwrap();
    set_mtime(&label, mtime);
    assert_eq!(Stamp::of(&std::fs::metadata(&label).unwrap()).unwrap(), stamp);
    assert_eq!(e.cached(), plain);

    age(&label);
    let changed = e.plain();
    assert_ne!(changed, plain);
    assert_eq!(e.cached(), changed);

    png(&e.data.join("images/train/corrupt.png"), 9, 9);
    png(&e.data.join("images/train/new.png"), 9, 9);
    std::fs::remove_file(e.data.join("images/train/1.png")).unwrap();
    assert_eq!(e.cached(), e.plain());
}

#[test]
fn image_probes_are_reused_only_while_the_stamp_and_class_count_match() {
    let e = Env::new("probe", yolo);
    let img = e.data.join("images/train/0.png");
    padded_png(&img, 20, 10, 4096);
    age(&img);
    let plain = e.plain();
    assert_eq!(e.cached(), plain);

    let mtime = std::fs::metadata(&img).unwrap().modified().unwrap();
    padded_png(&img, 33, 17, 4096);
    set_mtime(&img, mtime);
    assert_ne!(e.plain(), plain);
    assert_eq!(e.cached(), plain);

    padded_png(&img, 33, 17, 4097);
    set_mtime(&img, mtime);
    let changed = e.plain();
    assert_ne!(changed, plain);
    assert_eq!(e.cached(), changed);

    write(
        &e.data.join("data.yaml"),
        "path: .\ntrain: images/train\nval: images/val\nnames: [a, b, c, d, e, f, g, h]\n",
    );
    let eight = e.plain();
    assert_ne!(eight, changed);
    assert_eq!(e.cached(), eight);
}

#[test]
fn files_modified_in_the_last_seconds_are_not_cached() {
    let now = SystemTime::now();
    let stamp =
        |t: SystemTime| Stamp { len: 1, mtime: t.duration_since(UNIX_EPOCH).unwrap().as_nanos() as i64 };
    assert!(
        !stamp(now - Duration::from_millis(500)).settled(now)
            && !stamp(now + Duration::from_secs(60)).settled(now)
            && stamp(now - SETTLE).settled(now)
    );

    let e = Env::new("recent", yolo);
    let img = e.data.join("images/train/0.png");
    let recent = now - Duration::from_millis(500);
    let at = |t: SystemTime| Settings { now: Some(t), ..e.settings() };
    let rewrite = |w, h| {
        padded_png(&img, w, h, 4096);
        set_mtime(&img, recent);
    };
    rewrite(20, 10);
    open(&e.data, at(now));
    rewrite(33, 17);
    let big = e.plain();
    assert_eq!(open(&e.data, at(now)), big);

    let later = now + SETTLE;
    assert_eq!(open(&e.data, at(later)), big);
    rewrite(20, 10);
    assert_ne!(e.plain(), big);
    assert_eq!(open(&e.data, at(later)), big);
}

#[test]
fn nothing_is_cached_or_listed_with_a_read_guard() {
    let e = Env::new("guard", yolo);
    let guarded = Settings::new(Some(e.cache.to_path_buf()), true);
    assert!(
        guarded.dir.is_none()
            && !guarded.list
            && Settings::new(Some(e.cache.to_path_buf()), false).dir.is_some()
    );
    assert_eq!(open(&e.data, Settings { min_files: 1, ..guarded }), e.plain());
    assert_eq!(std::fs::read_dir(&*e.cache).unwrap().count(), 0);
}

#[test]
fn prune_deletes_only_old_cache_files_and_evicts_oldest_past_total() {
    let cache = TestDir::new("scan-prune");
    let names = [
        "dir-0123456789abcdef.bin",
        "coco-0123456789abcdef.bin",
        ".dir-0123456789abcdef.bin.42-7.tmp",
        "notes.bin",
        "coco-0123456789abcdeg.bin",
        "dir-0123.bin",
        "other-0123456789abcdef.bin",
        "dir-0123456789abcdef.bin.tmp",
        ".notes.bin.42-7.tmp",
    ];
    for n in names {
        let p = cache.join(n);
        std::fs::write(&p, "x").unwrap();
        set_mtime(&p, SystemTime::now() - MAX_AGE - Duration::from_secs(60));
    }
    std::fs::write(cache.join("dir-fedcba9876543210.bin"), "new").unwrap();
    prune_to(&cache, &cache.join("dir-fedcba9876543210.bin"), MAX_TOTAL);
    let mut left: Vec<String> =
        std::fs::read_dir(&*cache).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    left.sort();
    let mut want: Vec<&str> =
        names[3..].iter().copied().chain(std::iter::once("dir-fedcba9876543210.bin")).collect();
    want.sort();
    assert_eq!(left, want);

    let dir = TestDir::new("scan-prune-total");
    let name = |i: u64| dir.join(format!("dir-{i:016x}.bin"));
    let now = SystemTime::now();
    for i in 0..4u64 {
        std::fs::write(name(i), vec![0u8; 100]).unwrap();
        set_mtime(&name(i), now - Duration::from_secs(3600 * (4 - i)));
    }
    std::fs::write(dir.join("other.bin"), vec![0u8; 1000]).unwrap();
    let exists = || (0..4).map(|i| name(i).exists()).collect::<Vec<_>>();
    prune_to(&dir, &name(0), 300);
    assert_eq!(exists(), [true, false, true, true]);
    prune_to(&dir, &name(3), 150);
    assert_eq!(exists(), [false, false, false, true]);
    assert!(dir.join("other.bin").exists());
}

#[test]
fn corrupt_or_foreign_cache_files_fall_back_to_a_normal_open() {
    for (name, make) in [("yolo", yolo as fn(&Path)), ("coco", coco)] {
        let e = Env::new(&format!("corrupt-{name}"), make);
        let plain = e.plain();
        e.cached();
        let files: Vec<PathBuf> = std::fs::read_dir(&*e.cache).unwrap().map(|x| x.unwrap().path()).collect();
        assert!(!files.is_empty());
        if name == "coco" {
            assert!(files.iter().any(|f| f.file_name().unwrap().to_str().unwrap().starts_with("coco-")));
        }
        for f in &files {
            let good = std::fs::read(f).unwrap();
            for cut in [7, good.len() / 2, good.len() - 1] {
                std::fs::write(f, &good[..cut]).unwrap();
                assert_eq!(e.cached(), plain);
            }
            for i in [9, good.len() / 3, good.len() - 2] {
                let mut bad = good.clone();
                bad[i] ^= 0x40;
                std::fs::write(f, &bad).unwrap();
                assert_eq!(e.cached(), plain);
            }
        }
    }
}

#[test]
fn small_folders_are_not_cached() {
    let e = Env::new("small", yolo);
    assert_eq!(open(&e.data, Settings { min_files: 1000, ..e.settings() }), e.plain());
    assert_eq!(std::fs::read_dir(&*e.cache).map(|r| r.count()).unwrap_or(0), 0);
}

#[test]
fn coco_opens_the_same_with_and_without_the_cache_and_sees_changes() {
    let e = Env::new("coco", coco);
    let plain = e.plain();
    assert_eq!(e.cached(), plain);
    assert!(
        std::fs::read_dir(&*e.cache).unwrap().any(|x| x
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("coco-"))
    );
    assert_eq!(e.cached(), plain);

    let val_only = |s| {
        with_settings(s, || {
            view(&crate::dataset::open_splits(&*e.data, &OpenOptions::default(), &[Split::Val]).unwrap())
        })
    };
    assert_eq!(val_only(e.settings()), val_only(uncached()));
    assert_eq!(val_only(e.settings()), val_only(uncached()));

    let json = e.data.join("annotations/instances_train2017.json");
    let mtime = std::fs::metadata(&json).unwrap().modified().unwrap();
    std::fs::write(
        &json,
        std::fs::read_to_string(&json).unwrap().replace("[1.25,2,10.1,5]", "[2.25,2,10.1,5]"),
    )
    .unwrap();
    set_mtime(&json, mtime);
    assert_eq!(e.cached(), plain);
    age(&json);
    let changed = e.plain();
    assert_ne!(changed, plain);
    assert_eq!(e.cached(), changed);
}

#[test]
fn annotations_round_trip_exactly() {
    let data = TestDir::new("scan-coco-codec");
    coco(&data);
    let a =
        crate::dataset::coco::read_annotations(&data, &crate::dataset::coco::find_jsons(&data), &Split::ALL)
            .unwrap();
    let stamps = [Stamp { len: 1, mtime: -5 }, Stamp { len: 2, mtime: 7 }];
    let bytes = coco::encode(&a, &stamps).unwrap();
    assert_eq!(coco::decode(&bytes, &stamps), Some(a));
    assert!(
        coco::decode(&bytes, &stamps[..1]).is_none()
            && coco::decode(&bytes, &[stamps[0], Stamp { len: 2, mtime: 8 }]).is_none()
    );
    for cut in 0..bytes.len() {
        assert_eq!(coco::decode(&bytes[..cut], &stamps), None);
    }
}

#[test]
fn skipped_label_images_matches_across_yolo_coco_and_scan_cache() {
    let check = |e: &Env, want: (usize, usize, usize)| {
        let plain = with_settings(uncached(), || open_with(&*e.data, &OpenOptions::default()).unwrap());
        assert_eq!(
            (
                plain.report.skipped_images(),
                plain.report.broken_labels(),
                plain.report.skipped_label_images()
            ),
            want
        );
        for _ in 0..2 {
            assert_eq!(
                with_settings(e.settings(), || open_with(&*e.data, &OpenOptions::default()).unwrap()).report,
                plain.report
            );
        }
    };
    check(&Env::new("skipped-yolo", yolo), (1, 1, 1));
    check(
        &Env::new("skipped-coco", |c| {
            for d in ["images/train", "annotations"] {
                std::fs::create_dir_all(c.join(d)).unwrap();
            }
            for f in ["a.png", "b.png"] {
                png(&c.join("images/train").join(f), 20, 20);
            }
            write(
                &c.join("annotations/instances_train.json"),
                r#"{"images":[{"id":1,"file_name":"a.png","width":20,"height":20},{"id":2,"file_name":"b.png","width":20,"height":20},{"file_name":"no_id.png","width":20,"height":20}],"annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[1,1,5,5]},{"id":2,"category_id":1,"bbox":[1,1,5,5]},{"id":3,"image_id":2,"category_id":1,"bbox":[1,1,-2,5]}],"categories":[{"id":1,"name":"cat"},{"name":"no_id"}]}"#,
            );
        }),
        (0, 4, 2),
    );
}
