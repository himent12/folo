//! The synthetic generator: determinism, label sanity, golden files, and a round trip through the YOLO reader.

mod common;

use common::{TempDir, assert_boxes_close, sorted_files};
use folo_data::synthetic::{SHAPES, SyntheticConfig, SyntheticDataset, generate, write_yolo};
use folo_data::{Dataset, Format, ImageFormat, Split, open};

#[test]
fn synthetic_determinism_labels_golden_files_and_yolo_roundtrip() {
    let small = |seed| SyntheticConfig { images: 24, imgsz: 96, seed, ..Default::default() };
    let a = generate(&small(1), 5).unwrap();
    assert!(
        a == generate(&small(1), 5).unwrap()
            && a.image != generate(&small(2), 5).unwrap().image
            && a.image != generate(&small(1), 6).unwrap().image
    );

    let cfg = SyntheticConfig {
        images: 120,
        imgsz: 128,
        classes: SHAPES.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    };
    let ds = SyntheticDataset::new(cfg.clone(), Split::Train).unwrap();
    let stats = ds.stats();
    assert!(
        ds.len() == cfg.train_count()
            && stats.class_counts.iter().all(|&c| c > 0)
            && stats.empty_images > 0
            && stats.box_size_hist.counts[..3].iter().sum::<u64>() > 0
            && ds.get(3).unwrap().boxes == ds.boxes(3)
    );
    for i in 0..ds.len() {
        let (w, h) = ds.image_size(i).unwrap();
        assert_eq!(w.max(h), 128);
        for b in ds.boxes(i) {
            let [x1, y1, x2, y2] = b.xyxy();
            assert!(
                x1 >= -1e-6
                    && y1 >= -1e-6
                    && x2 <= 1.0 + 1e-6
                    && y2 <= 1.0 + 1e-6
                    && b.w * w as f32 >= 2.9
                    && b.h * h as f32 >= 2.9
                    && (b.class as usize) < SHAPES.len()
            );
        }
    }
    for bad in [vec!["blob".into()], vec![]] {
        assert!(
            SyntheticDataset::new(SyntheticConfig { classes: bad, ..cfg.clone() }, Split::Train).is_err()
        );
    }

    let tg = TempDir::new("synth-golden");
    write_yolo(
        &SyntheticConfig { images: 6, imgsz: 64, seed: 7, ..Default::default() },
        tg.path(),
        ImageFormat::Jpeg(90),
    )
    .unwrap();
    let files = sorted_files(tg.path());
    let h = files.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, n| {
        common::fnv1a_step(common::fnv1a_step(h, n.as_bytes()), &std::fs::read(tg.join(n)).unwrap())
    });
    assert_eq!((files.len(), h), (13, 0x8088ee73020d4c72));

    let (t, t2, rcfg) = (TempDir::new("synth"), TempDir::new("synth-jpg"), small(9));
    let written = write_yolo(&rcfg, t.path(), ImageFormat::Png).unwrap();
    let rds = open(t.path()).unwrap();
    assert!(
        written.splits == [rcfg.train_count(), rcfg.images - rcfg.train_count()]
            && (rds.format, &rds.classes, rds.split_sizes())
                == (Format::Yolo, &rcfg.classes, [written.splits[0], written.splits[1], 0])
            && rds.report.issues.is_empty()
            && rds.stats().boxes as usize == written.boxes
    );
    for split in [Split::Train, Split::Val] {
        let (mem, disk) = (SyntheticDataset::new(rcfg.clone(), split).unwrap(), rds.split(split));
        assert_eq!(mem.len(), disk.len());
        for i in 0..mem.len() {
            let (a, b) = (mem.get(i).unwrap(), disk.get(i).unwrap());
            assert_eq!(a.image, b.image);
            assert_boxes_close(&a.boxes, &b.boxes, 2e-6);
        }
    }
    write_yolo(&rcfg, t2.path(), ImageFormat::Jpeg(90)).unwrap();
    assert_eq!(open(t2.path()).unwrap().train.image_size(0), rds.train.image_size(0));
}
