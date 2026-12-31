use super::*;
use crate::image::{Image, ImageFormat, write_image};
use folo_test_support::TestDir;
use std::sync::Arc;

fn put(dir: &TestDir, path: &str) {
    let path = dir.join(path);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    write_image(&Image::new(12, 8, [7; 3]), &path, ImageFormat::Png).unwrap();
}

#[test]
fn classes_are_the_sorted_train_folders() {
    let dir = TestDir::new("classify-open");
    for p in [
        "train/rose/2.png",
        "train/rose/1.png",
        "train/Tulip/x.png",
        "train/daisy/deep/er/9.png",
        "val/rose/3.png",
    ] {
        put(&dir, p);
    }
    std::fs::create_dir_all(dir.join("train/.cache")).unwrap();
    std::fs::write(dir.join("train/rose/notes.txt"), "no image").unwrap();
    std::fs::write(dir.join("train/rose/3.jpg"), "broken").unwrap();
    let ds = open_image_folder(dir.path()).unwrap();
    assert_eq!(ds.classes, ["Tulip", "daisy", "rose"]);
    assert_eq!(ds.train.class_counts(), [1, 1, 2]);
    let files: Vec<_> = ds.train.entries.iter().map(|e| e.image.file_name().unwrap().to_owned()).collect();
    assert_eq!(files, ["x.png", "9.png", "1.png", "2.png"], "by class, then path");
    assert_eq!((ds.val.class_counts(), ds.val.label(0)), (vec![0, 0, 1], 2));
    assert_eq!(ds.train.image(0).unwrap().width, 12);
    assert!(ds.train.image(4).is_err());
    // One corrupt image, and two classes that validation does not cover.
    assert_eq!((ds.report.skipped_images(), ds.report.count(IssueKind::Other)), (1, 2), "{:?}", ds.report);
}

#[test]
fn splits_are_validated() {
    let dir = TestDir::new("classify-splits");
    assert!(open_image_folder(dir.path()).unwrap_err().to_string().contains("expected train/"));
    std::fs::create_dir_all(dir.join("train")).unwrap();
    assert!(open_image_folder(dir.path()).unwrap_err().to_string().contains("no class folders"));
    std::fs::create_dir_all(dir.join("train/a")).unwrap();
    assert!(open_image_folder(dir.path()).unwrap_err().to_string().contains("no readable images"));
    put(&dir, "train/a/1.png");
    put(&dir, "test/a/1.png");
    let ds = open_image_folder(dir.path()).unwrap();
    assert_eq!((ds.val.len(), ds.test.len()), (1, 0), "test/ stands in for a missing val/");
    assert!(ds.report.issues[0].message.contains("validating on test/"));
    put(&dir, "valid/a/1.png");
    let ds = open_image_folder(dir.path()).unwrap();
    assert_eq!((ds.val.len(), ds.test.len(), ds.report.issues.len()), (1, 1, 0));
    put(&dir, "valid/b/1.png");
    let e = open_image_folder(dir.path()).unwrap_err().to_string();
    assert!(e.contains("classes that train/ does not: b"), "{e}");
}

#[test]
fn a_written_dataset_opens_with_the_same_images() {
    let dir = TestDir::new("classify-write");
    let cfg = SyntheticClassifyConfig {
        train_per_class: 3,
        val_per_class: 1,
        imgsz: 48,
        seed: 2,
        ..Default::default()
    };
    let out = dir.join("shapes");
    assert_eq!(write_synthetic_image_folder(&cfg, &out, ImageFormat::Png).unwrap(), [12, 4]);
    let ds = open_image_folder(&out).unwrap();
    assert!(ds.report.issues.is_empty());
    let made = SyntheticClassify::new(cfg.clone(), Split::Train).unwrap();
    assert_eq!(ds.classes, made.class_names());
    for (i, e) in ds.train.entries.iter().enumerate() {
        // Files are named by their index in the generated split.
        let k: usize = e.image.file_stem().unwrap().to_str().unwrap().parse().unwrap();
        assert_eq!((made.label(k), made.image(k).unwrap()), (e.class, ds.train.image(i).unwrap()));
    }
    assert!(write_synthetic_image_folder(&cfg, &out, ImageFormat::Png).is_err(), "the folder is not empty");
    for bad in [
        SyntheticClassifyConfig { classes: vec![], ..cfg.clone() },
        SyntheticClassifyConfig { classes: vec!["blob".into()], ..cfg.clone() },
        SyntheticClassifyConfig { imgsz: 8, ..cfg },
    ] {
        assert!(matches!(SyntheticClassify::new(bad, Split::Train), Err(DataError::Config(_))));
    }
}

#[test]
fn batches_are_reproducible_and_validation_takes_the_centre() {
    let cfg = SyntheticClassifyConfig { train_per_class: 3, imgsz: 64, ..Default::default() };
    let src = Arc::new(SyntheticClassify::new(cfg, Split::Train).unwrap());
    let cfg = ClassifyLoaderConfig { batch_size: 5, imgsz: 32, seed: 4, ..Default::default() };
    let run = |cfg: ClassifyLoaderConfig, e| {
        ClassifyLoader::new(src.clone(), cfg).unwrap().epoch(e).map(|b| b.unwrap()).collect::<Vec<_>>()
    };
    let (a, b) = (run(cfg, 0), run(cfg, 1));
    assert_eq!(a, run(cfg, 0));
    assert_ne!(a[0].indices, b[0].indices);
    assert_eq!(a.iter().map(|b| b.shape[0]).collect::<Vec<_>>(), [5, 5, 2]);
    let mut all: Vec<usize> = a.iter().flat_map(|b| b.indices.clone()).collect();
    all.sort_unstable();
    assert_eq!(all, (0..12).collect::<Vec<_>>());
    for b in &a {
        assert!(b.images.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(b.indices.iter().zip(&b.labels).all(|(&i, &l)| src.label(i) == l));
    }
    let val = run(ClassifyLoaderConfig::val(5, 32), 0);
    assert_eq!(val[0].indices, [0, 1, 2, 3, 4]);
    let want = center_crop(&src.image(1).unwrap(), 32);
    let got = &val[0].images[3 * 32 * 32..][..3 * 32 * 32];
    assert!(want.data.iter().enumerate().all(|(i, &v)| got[(i % 3) * 1024 + i / 3] == v as f32 / 255.0));
}

#[test]
fn centre_crop_keeps_the_middle_of_a_wide_image() {
    let mut img = Image::new(30, 10, [0; 3]);
    img.fill_rect(10, 0, 20, 10, [200; 3]);
    assert_eq!(center_crop(&img, 10), Image::new(10, 10, [200; 3]));
}

#[test]
fn augmentation_settings_are_checked_and_long_images_still_crop() {
    let src: Arc<dyn ClassifySource> =
        Arc::new(SyntheticClassify::new(SyntheticClassifyConfig::default(), Split::Val).unwrap());
    let ok = ClassifyAugment::default();
    for bad in [
        ClassifyAugment { min_area: 0.0, ..ok },
        ClassifyAugment { max_stretch: 0.5, ..ok },
        ClassifyAugment { fliplr: 1.5, ..ok },
        ClassifyAugment { hsv: [f32::NAN, 0.0, 0.0], ..ok },
    ] {
        let cfg = ClassifyLoaderConfig { augment: Some(bad), ..Default::default() };
        assert!(ClassifyLoader::new(src.clone(), cfg).is_err(), "{bad:?}");
    }
    let mut rng = crate::rng::Rng::new(1);
    for (w, h) in [(1, 1), (1, 900), (900, 7), (33, 47)] {
        for _ in 0..50 {
            let img = ok.apply(&Image::new(w, h, [50; 3]), 32, &mut rng);
            assert_eq!((img.width, img.height), (32, 32));
        }
    }
}
