//! `pack`: a dataset as one tar stream in the canonical YOLO layout. Unpacked and opened again it is the same
//! dataset: class names, split sizes, image order and bytes, and boxes.

mod common;

use common::TempDir;
use folo_data::convert::convert;
use folo_data::pack::{pack, packed_len};
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::{DataError, Dataset, Format, ImageFormat, LoadedDataset, Split, open};

fn synthetic(t: &TempDir) -> LoadedDataset {
    let cfg = SyntheticConfig {
        images: 14,
        imgsz: 48,
        seed: 11,
        empty_fraction: 0.4,
        vary_aspect: true,
        ..Default::default()
    };
    write_yolo(&cfg, &t.join("yolo"), ImageFormat::Jpeg(85)).unwrap();
    open(t.join("yolo")).unwrap()
}

fn round_trip(ds: &LoadedDataset, out: &std::path::Path) -> LoadedDataset {
    let (mut bytes, mut again) = (Vec::new(), Vec::new());
    let written = pack(ds, &mut bytes).unwrap();
    assert_eq!((written, packed_len(ds).unwrap()), (bytes.len() as u64, written));
    pack(ds, &mut again).unwrap();
    assert_eq!(again, bytes);
    tar::Archive::new(bytes.as_slice()).unpack(out).unwrap();
    let back = open(out).unwrap();
    assert!(back.format == Format::Yolo && back.report.issues.is_empty(), "{:?}", back.report.issues);
    back
}

fn assert_same(a: &LoadedDataset, b: &LoadedDataset) {
    assert_eq!((&a.classes, a.split_sizes()), (&b.classes, b.split_sizes()));
    for split in Split::ALL {
        let (x, y) = (a.split(split).entries(), b.split(split).entries());
        assert_eq!(x.len(), y.len(), "{split}");
        for (i, (ex, ey)) in x.iter().zip(y).enumerate() {
            let name = ey.image.file_name().unwrap().to_string_lossy();
            let ext = ex.image.extension().unwrap().to_string_lossy();
            assert_eq!(name, format!("{i:07}.{ext}"), "{split} image {i}");
            assert_eq!(std::fs::read(&ex.image).unwrap(), std::fs::read(&ey.image).unwrap(), "{name}");
            assert_eq!((ex.size, &ex.boxes), (ey.size, &ey.boxes), "{name}");
        }
    }
}

#[test]
fn a_yolo_dataset_round_trips() {
    let t = TempDir::new("pack-yolo");
    let ds = synthetic(&t);
    assert!(!ds.train.is_empty() && !ds.val.is_empty());
    assert!(
        (0..ds.train.len()).any(|i| ds.train.boxes(i).is_empty())
            && (0..ds.train.len()).any(|i| ds.train.boxes(i).len() > 1)
    );
    assert_same(&ds, &round_trip(&ds, &t.join("unpacked")));
    let empty = (0..ds.train.len()).find(|&i| ds.train.boxes(i).is_empty()).unwrap();
    assert_eq!(std::fs::read(t.join(format!("unpacked/labels/train/{empty:07}.txt"))).unwrap().len(), 0);
}

#[test]
fn a_coco_dataset_round_trips() {
    let t = TempDir::new("pack-coco");
    convert(&synthetic(&t), &t.join("coco"), Format::Coco).unwrap();
    let coco = open(t.join("coco")).unwrap();
    assert_eq!(coco.format, Format::Coco);
    assert_same(&coco, &round_trip(&coco, &t.join("unpacked")));
}

#[test]
fn a_dataset_without_train_or_val_images_is_refused() {
    let t = TempDir::new("pack-empty");
    let mut ds = synthetic(&t);
    ds.train = folo_data::FileDataset::new(Split::Train, ds.classes.clone(), Vec::new());
    ds.val = folo_data::FileDataset::new(Split::Val, ds.classes.clone(), Vec::new());
    let mut out = Vec::new();
    assert!(matches!(pack(&ds, &mut out), Err(DataError::Config(_))) && out.is_empty());
    assert!(matches!(packed_len(&ds), Err(DataError::Config(_))));
}
