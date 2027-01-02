use super::*;
use crate::image::{Image, ImageFormat};
use crate::test_util::{assert_err_contains, write_png};
use folo_test_support::TestDir;
use std::sync::Arc;

crate::short_fns!(fn put(dir: &TestDir, path: &str) => { write_png(&dir.join(path), 12, 8, [7; 3]); };);

#[test]
fn image_folder_classes_splits_and_synthetic_roundtrip() {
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
    assert_eq!(files, ["x.png", "9.png", "1.png", "2.png"]);
    assert_eq!(
        (ds.val.class_counts(), ds.val.label(0), ds.train.image(0).unwrap().width),
        (vec![0, 0, 1], 2, 12)
    );
    assert!(ds.train.image(4).is_err());
    assert_eq!((ds.report.skipped_images(), ds.report.count(IssueKind::Other)), (1, 2), "{:?}", ds.report);

    let sdir = TestDir::new("classify-splits");
    assert_err_contains(open_image_folder(sdir.path()), "expected train/");
    std::fs::create_dir_all(sdir.join("train")).unwrap();
    assert_err_contains(open_image_folder(sdir.path()), "no class folders");
    std::fs::create_dir_all(sdir.join("train/a")).unwrap();
    assert_err_contains(open_image_folder(sdir.path()), "no readable images");
    put(&sdir, "train/a/1.png");
    put(&sdir, "test/a/1.png");
    let ds = open_image_folder(sdir.path()).unwrap();
    assert_eq!((ds.val.len(), ds.test.len()), (1, 0));
    assert!(ds.report.issues[0].message.contains("validating on test/"));
    put(&sdir, "valid/a/1.png");
    let ds = open_image_folder(sdir.path()).unwrap();
    assert_eq!((ds.val.len(), ds.test.len(), ds.report.issues.len()), (1, 1, 0));
    put(&sdir, "valid/b/1.png");
    assert_err_contains(open_image_folder(sdir.path()), "classes that train/ does not: b");

    let wdir = TestDir::new("classify-write");
    let cfg = SyntheticClassifyConfig {
        train_per_class: 3,
        val_per_class: 1,
        imgsz: 48,
        seed: 2,
        ..Default::default()
    };
    let out = wdir.join("shapes");
    assert_eq!(write_synthetic_image_folder(&cfg, &out, ImageFormat::Png).unwrap(), [12, 4]);
    let ds = open_image_folder(&out).unwrap();
    let made = SyntheticClassify::new(cfg.clone(), Split::Train).unwrap();
    assert!(ds.report.issues.is_empty() && ds.classes == made.class_names());
    for (i, e) in ds.train.entries.iter().enumerate() {
        let k: usize = e.image.file_stem().unwrap().to_str().unwrap().parse().unwrap();
        assert_eq!((made.label(k), made.image(k).unwrap()), (e.class, ds.train.image(i).unwrap()));
    }
    assert!(write_synthetic_image_folder(&cfg, &out, ImageFormat::Png).is_err());
    for bad in [
        SyntheticClassifyConfig { classes: vec![], ..cfg.clone() },
        SyntheticClassifyConfig { classes: vec!["blob".into()], ..cfg.clone() },
        SyntheticClassifyConfig { imgsz: 8, ..cfg },
    ] {
        assert!(matches!(SyntheticClassify::new(bad, Split::Train), Err(DataError::Config(_))));
    }
}

#[test]
fn batches_center_crop_and_augment_validation() {
    let cfg = SyntheticClassifyConfig { train_per_class: 3, imgsz: 64, ..Default::default() };
    let src = Arc::new(SyntheticClassify::new(cfg, Split::Train).unwrap());
    let lcfg = ClassifyLoaderConfig { batch_size: 5, imgsz: 32, seed: 4, ..Default::default() };
    let run = |c: ClassifyLoaderConfig, e| {
        ClassifyLoader::new(src.clone(), c).unwrap().epoch(e).map(Result::unwrap).collect::<Vec<_>>()
    };
    let (a, b) = (run(lcfg, 0), run(lcfg, 1));
    assert!(a == run(lcfg, 0) && a[0].indices != b[0].indices);
    assert_eq!(a.iter().map(|b| b.shape[0]).collect::<Vec<_>>(), [5, 5, 2]);
    let mut all: Vec<usize> = a.iter().flat_map(|b| b.indices.clone()).collect();
    all.sort_unstable();
    assert_eq!(all, (0..12).collect::<Vec<_>>());
    for batch in &a {
        assert!(batch.images.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(batch.indices.iter().zip(&batch.labels).all(|(&i, &l)| src.label(i) == l));
    }
    let val = run(ClassifyLoaderConfig::val(5, 32), 0);
    assert_eq!(val[0].indices, [0, 1, 2, 3, 4]);
    let want = center_crop(&src.image(1).unwrap(), 32);
    let got = &val[0].images[3 * 32 * 32..][..3 * 32 * 32];
    assert!(want.data.iter().enumerate().all(|(i, &v)| got[(i % 3) * 1024 + i / 3] == v as f32 / 255.0));

    let mut wide = Image::new(30, 10, [0; 3]);
    wide.fill_rect(10, 0, 20, 10, [200; 3]);
    assert_eq!(center_crop(&wide, 10), Image::new(10, 10, [200; 3]));

    let ok = ClassifyAugment::default();
    for bad in [
        ClassifyAugment { min_area: 0.0, ..ok },
        ClassifyAugment { max_stretch: 0.5, ..ok },
        ClassifyAugment { fliplr: 1.5, ..ok },
        ClassifyAugment { hsv: [f32::NAN, 0.0, 0.0], ..ok },
    ] {
        assert!(
            ClassifyLoader::new(
                src.clone(),
                ClassifyLoaderConfig { augment: Some(bad), ..Default::default() }
            )
            .is_err()
        );
    }
    let mut rng = crate::rng::Rng::new(1);
    for (w, h) in [(1, 1), (1, 900), (900, 7), (33, 47)] {
        for _ in 0..50 {
            let img = ok.apply(&Image::new(w, h, [50; 3]), 32, &mut rng);
            assert_eq!((img.width, img.height), (32, 32));
        }
    }
}
