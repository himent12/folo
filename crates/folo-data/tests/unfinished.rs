//! A dataset folder being written stays recognisably unfinished until complete: readers refuse a
//! marked folder however they reach it, and a writer never writes into, clears or deletes one.

mod common;

use common::{TempDir, sorted_files, write};
use folo_data::check::{CheckOptions, check};
use folo_data::synthetic::{SyntheticConfig, write_yolo, write_yolo_with_progress};
use folo_data::unfinished::{MARKER, claim};
use folo_data::{DataError, Format, ImageFormat, detect_format, open};
use std::io::ErrorKind;
use std::path::Path;

fn small(images: usize) -> SyntheticConfig {
    SyntheticConfig { images, imgsz: 64, seed: 3, ..Default::default() }
}

fn assert_refused(err: DataError) {
    assert!(matches!(&err, DataError::Unfinished(_)) && err.to_string().contains(MARKER), "{err}");
}

fn assert_unfinished(path: &Path) {
    assert_refused(open(path).unwrap_err());
    assert_refused(detect_format(path, Format::Auto).unwrap_err());
    assert_refused(check(path, &CheckOptions::default()).unwrap_err());
}

fn assert_refused_output(err: &DataError, kind: ErrorKind) {
    assert!(
        matches!(err, DataError::Io { source, .. } if source.kind() == kind && source.to_string().ends_with("exists and is not an empty folder")),
        "{err}"
    );
}

fn write_small(dir: &Path) -> folo_data::Result<folo_data::synthetic::WrittenDataset> {
    write_yolo(&small(6), dir, ImageFormat::Png)
}

#[test]
fn unfinished_marker_lifecycle_writer_refusal_and_reader_paths() {
    let t = TempDir::new("unfinished-all");

    // 1. Stopped midway stays marked & refuses overwrite; clean write removes marker.
    let mid = t.join("midway");
    assert!(
        std::panic::catch_unwind(|| write_yolo_with_progress(
            &small(40),
            claim(&mid).unwrap(),
            ImageFormat::Png,
            |d| assert!(d < 20)
        ))
        .is_err()
    );
    let left = sorted_files(&mid);
    assert!(left.contains(&MARKER.to_string()) && left.len() > 20);
    assert_unfinished(&mid);
    assert_refused_output(&write_small(&mid).unwrap_err(), ErrorKind::AlreadyExists);
    assert_eq!(sorted_files(&mid), left);

    let src = t.join("src");
    write_small(&src).unwrap();
    assert!(!src.join(MARKER).exists() && open(&src).unwrap().split_sizes() == [5, 1, 0]);
    let ds = open(&src).unwrap();

    // 2. Second writer & non-empty folder both refused untouched.
    let busy = t.join("busy");
    write(&busy.join(MARKER), "theirs");
    assert_refused_output(&write_small(&busy).unwrap_err(), ErrorKind::AlreadyExists);
    for to in [Format::Yolo, Format::Coco] {
        assert_refused_output(
            &folo_data::convert::convert(&ds, &busy, to).unwrap_err(),
            ErrorKind::AlreadyExists,
        );
    }
    assert_eq!(std::fs::read_to_string(busy.join(MARKER)).unwrap(), "theirs");

    let filled = t.join("filled");
    write(&filled.join("theirs.txt"), "theirs");
    for err in [
        claim(&filled).unwrap_err(),
        write_small(&filled).unwrap_err(),
        folo_data::convert::convert(&ds, &filled, Format::Coco).unwrap_err(),
    ] {
        assert_refused_output(&err, ErrorKind::DirectoryNotEmpty);
    }
    assert_eq!(sorted_files(&filled), vec!["theirs.txt"]);

    // 3. External YAML pointing into marked dir, COCO annotation inside vs beside marked dir.
    let ym = t.join("ym");
    write_small(&ym).unwrap();
    write(&ym.join(MARKER), "");
    let outside = t.join("outside.yaml");
    write(
        &outside,
        format!("path: {}\ntrain: images/train\nval: images/val\nnames: [a]\n", ym.display())
            .replace('\\', "/"),
    );
    assert_refused(open(&outside).unwrap_err());
    assert_refused(check(&outside, &CheckOptions::default()).unwrap_err());
    assert_unfinished(&ym.join("data.yaml"));

    let coco = t.join("coco");
    folo_data::convert::convert(&ds, &coco, Format::Coco).unwrap();
    assert!(!coco.join(MARKER).exists());
    write(&coco.join(MARKER), "");
    assert_unfinished(&coco);
    assert_unfinished(&coco.join("annotations/instances_train.json"));

    let beside = t.join("beside");
    folo_data::convert::convert(&ds, &beside, Format::Coco).unwrap();
    std::fs::rename(beside.join("annotations/instances_val.json"), beside.join("instances_val.json"))
        .unwrap();
    write(&beside.join("partial").join(MARKER), "");
    assert_eq!(open(beside.join("partial/../instances_val.json")).unwrap().split_sizes(), [0, 1, 0]);

    // 4. Interrupted convert dir & bare marker refused; empty/missing errors distinct.
    let part = t.join("partial");
    write(&part.join(MARKER), "");
    write(&part.join("images/train/000000.png"), "x");
    assert_unfinished(&part);
    assert_refused(folo_data::open_coco_ground_truth(&part, folo_data::Split::Train).unwrap_err());
    assert_refused(folo_data::coco_annotation_files(&part).unwrap_err());
    let empty = t.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    assert!(detect_format(&empty, Format::Auto).unwrap_err().to_string().contains(folo_data::UNDETECTED));
    assert!(
        matches!(detect_format(t.join("nope"), Format::Auto).unwrap_err(), DataError::Io { source, .. } if source.kind() == ErrorKind::NotFound)
    );
}
