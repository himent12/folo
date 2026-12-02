//! A dataset folder being written stays recognisably unfinished until complete (issue #316): readers refuse a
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

#[test]
fn a_write_stopped_part_way_is_refused_and_kept() {
    let t = TempDir::new("unfinished-midway");
    let dir = t.join("shapes");
    assert!(
        std::panic::catch_unwind(|| write_yolo_with_progress(
            &small(40),
            claim(&dir).unwrap(),
            ImageFormat::Png,
            |done| assert!(done < 20)
        ))
        .is_err()
    );
    let left = sorted_files(&dir);
    assert!(left.contains(&MARKER.to_string()) && left.len() > 20);
    assert_unfinished(&dir);

    assert_refused_output(
        &write_yolo(&small(6), &dir, ImageFormat::Png).unwrap_err(),
        ErrorKind::AlreadyExists,
    );
    assert_eq!(sorted_files(&dir), left);

    let done = t.join("done");
    write_yolo(&small(6), &done, ImageFormat::Png).unwrap();
    assert!(!done.join(MARKER).exists() && open(&done).unwrap().split_sizes() == [5, 1, 0]);
}

#[test]
fn a_second_writer_is_refused_and_changes_nothing() {
    let t = TempDir::new("unfinished-second");
    write_yolo(&small(6), &t.join("src"), ImageFormat::Png).unwrap();
    let ds = open(t.join("src")).unwrap();
    let dir = t.join("busy");
    write(&dir.join(MARKER), "theirs");
    assert_refused_output(
        &write_yolo(&small(6), &dir, ImageFormat::Png).unwrap_err(),
        ErrorKind::AlreadyExists,
    );
    for to in [Format::Yolo, Format::Coco] {
        assert_refused_output(
            &folo_data::convert::convert(&ds, &dir, to).unwrap_err(),
            ErrorKind::AlreadyExists,
        );
    }
    assert_eq!(
        (sorted_files(&dir), std::fs::read_to_string(dir.join(MARKER)).unwrap()),
        (vec![MARKER.into()], "theirs".into())
    );
}

#[test]
fn a_folder_filled_before_the_claim_is_refused_as_not_empty() {
    let t = TempDir::new("unfinished-filled");
    write_yolo(&small(6), &t.join("src"), ImageFormat::Png).unwrap();
    let ds = open(t.join("src")).unwrap();
    let dir = t.join("filled");
    write(&dir.join("theirs.txt"), "theirs");
    for err in [
        claim(&dir).unwrap_err(),
        write_yolo(&small(6), &dir, ImageFormat::Png).unwrap_err(),
        folo_data::convert::convert(&ds, &dir, Format::Coco).unwrap_err(),
    ] {
        assert_refused_output(&err, ErrorKind::DirectoryNotEmpty);
    }
    assert_eq!(
        (sorted_files(&dir), std::fs::read_to_string(dir.join("theirs.txt")).unwrap()),
        (vec!["theirs.txt".into()], "theirs".into())
    );
}

#[test]
fn a_yaml_pointing_into_a_marked_folder_is_refused() {
    let t = TempDir::new("unfinished-yaml");
    let dir = t.join("shapes");
    write_yolo(&small(6), &dir, ImageFormat::Png).unwrap();
    write(&dir.join(MARKER), "");
    let outside = t.join("outside.yaml");
    write(
        &outside,
        format!("path: {}\ntrain: images/train\nval: images/val\nnames: [a]\n", dir.display())
            .replace('\\', "/"),
    );
    assert_refused(open(&outside).unwrap_err());
    assert_refused(check(&outside, &CheckOptions::default()).unwrap_err());
    assert_unfinished(&dir.join("data.yaml"));
}

#[test]
fn a_coco_annotation_file_of_a_marked_folder_is_refused() {
    let t = TempDir::new("unfinished-coco");
    write_yolo(&small(6), &t.join("src"), ImageFormat::Png).unwrap();
    let out = t.join("coco");
    folo_data::convert::convert(&open(t.join("src")).unwrap(), &out, Format::Coco).unwrap();
    assert!(!out.join(MARKER).exists());
    write(&out.join(MARKER), "");
    assert_unfinished(&out);
    assert_unfinished(&out.join("annotations/instances_train.json"));
    #[cfg(windows)]
    assert_unfinished(&out.join("ANNOTATIONS/instances_train.json"));
}

#[test]
fn a_coco_file_beside_a_marked_folder_opens() {
    let t = TempDir::new("unfinished-coco-beside");
    write_yolo(&small(6), &t.join("src"), ImageFormat::Png).unwrap();
    let out = t.join("coco");
    folo_data::convert::convert(&open(t.join("src")).unwrap(), &out, Format::Coco).unwrap();
    std::fs::rename(out.join("annotations/instances_val.json"), out.join("instances_val.json")).unwrap();
    write(&out.join("partial").join(MARKER), "");
    let json = out.join("partial/../instances_val.json");
    assert_eq!(
        (open(&json).unwrap().split_sizes(), detect_format(&json, Format::Auto).unwrap()),
        ([0, 1, 0], Format::Coco)
    );
}

#[test]
fn an_interrupted_convert_folder_is_refused_as_unfinished() {
    let t = TempDir::new("unfinished-convert-early");
    let dir = t.join("partial");
    write(&dir.join(MARKER), "");
    write(&dir.join("images/train/000000.png"), "placeholder");
    assert_unfinished(&dir);
    assert_refused(detect_format(&dir, Format::Coco).unwrap_err());
    assert_refused(detect_format(&dir, Format::Yolo).unwrap_err());
    assert_refused(folo_data::open_coco_ground_truth(&dir, folo_data::Split::Train).unwrap_err());
    assert_refused(folo_data::coco_annotation_files(&dir).unwrap_err());

    let bare = t.join("bare");
    write(&bare.join(MARKER), "");
    assert_unfinished(&bare);

    let empty = t.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    assert!(detect_format(&empty, Format::Auto).unwrap_err().to_string().contains(folo_data::UNDETECTED));
    assert!(
        matches!(detect_format(t.join("nope"), Format::Auto).unwrap_err(), DataError::Io { source, .. } if source.kind() == ErrorKind::NotFound)
    );
}
