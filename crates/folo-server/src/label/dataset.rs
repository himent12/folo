//! Writing a job's labeled images as a YOLO dataset folder (`images/`, `labels/`, `data.yaml`).

use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use axum::http::StatusCode;
use folo_api::BBox;
use sha2::{Digest, Sha256};

use crate::error::Error;
use crate::util::Rng;

/// The provenance line of a dataset made from a labeling job.
pub const PROVENANCE: &str = "# made with FOLO agent labeling";

crate::util::delegate_methods! {
    pub(crate) fn sha256_bytes(bytes: &[u8]) -> String => hex_digest(&Sha256::digest(bytes));
    /// How many of `n` images go to `val`: `round(n * val_fraction)`, keeping at least one image in `train`.
    pub fn val_count(n: usize, val_fraction: f32) -> usize =>
        ((n as f64 * f64::from(val_fraction)).round() as usize).min(n.saturating_sub(1));
}

pub(crate) fn sha256_file(path: &Path) -> std::io::Result<String> {
    let (mut file, mut hasher, mut buf) = (std::fs::File::open(path)?, Sha256::new(), [0u8; 8192]);
    while let n @ 1.. = file.read(&mut buf)? {
        hasher.update(&buf[..n]);
    }
    Ok(hex_digest(&hasher.finalize()))
}

pub(crate) fn hex_digest(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn label_text(item: &Item) -> String {
    let ((w, h), mut text) = ((f64::from(item.width), f64::from(item.height)), String::new());
    for b in &item.boxes {
        let (x1, y1, x2, y2) = (f64::from(b.x1), f64::from(b.y1), f64::from(b.x2), f64::from(b.y2));
        let _ = writeln!(
            text,
            "{} {:.6} {:.6} {:.6} {:.6}",
            b.class,
            (x1 + x2) / 2.0 / w,
            (y1 + y2) / 2.0 / h,
            (x2 - x1) / w,
            (y2 - y1) / h
        );
    }
    text
}

/// Why writing a labeling job's dataset failed.
#[derive(Debug)]
pub enum WriteError {
    Missing { file: String, path: PathBuf },
    Unreadable { file: String, path: PathBuf, reason: String },
    DimensionsChanged { file: String, path: PathBuf, expected: (u32, u32), actual: (u32, u32) },
    ContentChanged { file: String, path: PathBuf },
    Io(std::io::Error),
}

impl From<std::io::Error> for WriteError {
    fn from(e: std::io::Error) -> Self {
        WriteError::Io(e)
    }
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteError::Missing { file, path } => {
                write!(f, "'{file}' ({}) is no longer on disk", path.display())
            }
            WriteError::Unreadable { file, path, reason } => {
                write!(f, "'{file}' ({}) cannot be decoded: {reason}", path.display())
            }
            WriteError::DimensionsChanged { file, path, expected, actual } => write!(
                f,
                "'{file}' ({}) changed size on disk: expected {}x{}, found {}x{}",
                path.display(),
                expected.0,
                expected.1,
                actual.0,
                actual.1
            ),
            WriteError::ContentChanged { file, path } => {
                write!(f, "'{file}' ({}) changed on disk since it was added", path.display())
            }
            WriteError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl WriteError {
    /// Maps a verification/write failure to its HTTP API error for label export (`for_job = true`) or bench snapshotting.
    pub(crate) fn into_api_error(self, for_job: bool, io_what: &str, io_path: &Path) -> Error {
        let (kind, src) = if for_job { ("labeled image", "the job") } else { ("image", "the source") };
        let changed_hint = format!(
            "restore the original image, or remove it from {src}, add the new image and label it again"
        );
        match self {
            WriteError::Missing { path, .. } if for_job => super::export::missing_image_error(1, &path),
            e @ WriteError::Missing { .. } => {
                Error::new(StatusCode::NOT_FOUND, "image_not_found", format!("{kind} {e}"))
                    .hint("restore the missing image file, or remove it from the source")
            }
            e @ WriteError::Unreadable { .. } => {
                Error::new(StatusCode::UNPROCESSABLE_ENTITY, "image_decode_failed", format!("{kind} {e}"))
                    .hint(format!("restore the original image file, or remove the corrupt image from {src}"))
            }
            e @ WriteError::DimensionsChanged { .. } => {
                Error::new(StatusCode::BAD_REQUEST, "invalid_dataset", format!("{kind} {e}"))
                    .hint(changed_hint)
            }
            e @ WriteError::ContentChanged { .. } => Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_dataset",
                format!("labeled image {e} to the job"),
            )
            .hint(
                "restore the original image, or remove it from the job, add the new image and label it again",
            ),
            WriteError::Io(e) => Error::internal(format!("{io_what} {}: {e}", io_path.display())),
        }
    }
}

/// Reads `path` once, verifies it is not a truncated JPEG, decodes it, and checks its dimensions and optional
/// SHA-256 digest. Returns `(bytes, sha256_or_empty, decoded)`.
pub(crate) fn read_verified_image(
    path: &Path,
    file: &str,
    expected_size: (u32, u32),
    expected_sha256: Option<&str>,
    need_hash: bool,
) -> std::result::Result<(Vec<u8>, String, folo_data::Image), WriteError> {
    let bytes = std::fs::read(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            WriteError::Missing { file: file.into(), path: path.to_path_buf() }
        } else {
            WriteError::Io(e)
        }
    })?;
    if folo_data::jpeg_truncated(&bytes) {
        return Err(WriteError::Unreadable {
            file: file.into(),
            path: path.to_path_buf(),
            reason: "truncated JPEG (missing end-of-image marker)".into(),
        });
    }
    let decoded = folo_data::decode(&bytes).map_err(|err| {
        let reason = match err {
            folo_data::DataError::Image { message, .. } => message,
            other => other.to_string(),
        };
        WriteError::Unreadable { file: file.into(), path: path.to_path_buf(), reason }
    })?;
    if (decoded.width, decoded.height) != expected_size {
        return Err(WriteError::DimensionsChanged {
            file: file.into(),
            path: path.to_path_buf(),
            expected: expected_size,
            actual: (decoded.width, decoded.height),
        });
    }
    let digest = if need_hash || expected_sha256.is_some() { sha256_bytes(&bytes) } else { String::new() };
    if expected_sha256.is_some_and(|expected| digest != expected) {
        return Err(WriteError::ContentChanged { file: file.into(), path: path.to_path_buf() });
    }
    Ok((bytes, digest, decoded))
}

/// A labeled image to write.
#[derive(Clone)]
pub struct Item {
    pub source: PathBuf,
    pub file: String,
    pub sha256: Option<String>,
    pub width: u32,
    pub height: u32,
    pub boxes: Vec<BBox>,
}

/// Writes `items` into `dir` as a YOLO dataset with a seeded train/val split. Returns `[train, val]`.
pub fn write(
    dir: &Path,
    classes: &[String],
    items: &[Item],
    val_fraction: f32,
    seed: u64,
    provenance: &str,
) -> std::result::Result<[usize; 2], WriteError> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    let mut rng = Rng::new(seed);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let val = val_count(items.len(), val_fraction);
    let val_items: Vec<&Item> = order[..val].iter().map(|&i| &items[i]).collect();
    let train_items: Vec<&Item> = order[val..].iter().map(|&i| &items[i]).collect();
    let [t, v, _] = write_split(dir, classes, &train_items, &val_items, &[], provenance, None)?;
    Ok([t, v])
}

/// Writes pre-partitioned `train`, `val` and untouched `test` items into `dir` as a YOLO dataset,
/// optionally storing `active_learning_split.json` with the leakage/deduplication audit summary.
pub fn write_split(
    dir: &Path,
    classes: &[String],
    train: &[&Item],
    val: &[&Item],
    test: &[&Item],
    provenance: &str,
    split_summary: Option<&folo_api::LabelSplitSummary>,
) -> std::result::Result<[usize; 3], WriteError> {
    for (split, part) in [("test", test), ("val", val), ("train", train)] {
        if part.is_empty() {
            continue;
        }
        let (images, labels) = (dir.join("images").join(split), dir.join("labels").join(split));
        std::fs::create_dir_all(&images)?;
        std::fs::create_dir_all(&labels)?;
        for item in part {
            let (bytes, _, _) = read_verified_image(
                &item.source,
                &item.file,
                (item.width, item.height),
                item.sha256.as_deref(),
                false,
            )?;
            std::fs::write(images.join(&item.file), &bytes)?;
            let stem = Path::new(&item.file).file_stem().unwrap_or_default().to_string_lossy();
            std::fs::write(labels.join(format!("{stem}.txt")), label_text(item))?;
        }
    }
    let mut yaml = format!("{provenance}\ntrain: images/train\n");
    if !val.is_empty() {
        yaml.push_str("val: images/val\n");
    }
    if !test.is_empty() {
        yaml.push_str("test: images/test\n");
    }
    yaml.push_str("names:\n");
    for (i, c) in classes.iter().enumerate() {
        let _ = writeln!(yaml, "  {i}: {}", serde_json::to_string(c).expect("strings serialize"));
    }
    std::fs::write(dir.join("data.yaml"), yaml)?;
    if let Some(summary) = split_summary {
        let json = serde_json::to_vec_pretty(summary).expect("split summary serializes");
        std::fs::write(dir.join("active_learning_split.json"), json)?;
    }
    Ok([train.len(), val.len(), test.len()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    fn write_png(path: &Path, w: u32, h: u32, rgb: [u8; 3]) {
        folo_data::write_image(&folo_data::Image::new(w, h, rgb), path, folo_data::ImageFormat::Png).unwrap()
    }

    #[test]
    fn splits_labels_and_folo_data_round_trip() {
        for (n, frac, want) in
            [(10, 0.2, 2), (3, 0.2, 1), (2, 0.2, 0), (2, 0.5, 1), (1, 0.5, 0), (0, 0.5, 0), (10, 0.0, 0)]
        {
            assert_eq!(val_count(n, frac), want);
        }
        let item = Item {
            source: PathBuf::new(),
            file: "a.jpg".into(),
            sha256: None,
            width: 200,
            height: 100,
            boxes: vec![
                BBox { class: 2, x1: 20.0, y1: 10.0, x2: 120.0, y2: 60.0 },
                BBox { class: 0, x1: 0.0, y1: 0.0, x2: 200.0, y2: 100.0 },
            ],
        };
        assert_eq!(
            label_text(&item),
            "2 0.350000 0.350000 0.500000 0.500000\n0 0.500000 0.500000 1.000000 1.000000\n"
        );

        let dir = TestDir::new("label-dataset-write");
        let (source, out) = (dir.join("src"), dir.join("out"));
        std::fs::create_dir_all(&source).unwrap();
        std::fs::create_dir_all(&out).unwrap();
        let items: Vec<Item> = (0..10)
            .map(|i| {
                let p = source.join(format!("in{i}.png"));
                write_png(&p, 32, 24, [i as u8 * 20, 90, 200]);
                Item {
                    source: p,
                    file: format!("img{i}.png"),
                    sha256: None,
                    width: 32,
                    height: 24,
                    boxes: if i % 3 == 0 {
                        vec![]
                    } else {
                        vec![BBox { class: i % 2, x1: 4.0, y1: 4.0, x2: 20.0, y2: 16.0 }]
                    },
                }
            })
            .collect();
        let classes = vec!["cat".into(), "traffic: \"light\"".into()];
        assert_eq!(write(&out, &classes, &items, 0.2, 7, PROVENANCE).unwrap(), [8, 2]);
        let ds = folo_data::open(&out).unwrap();
        assert_eq!((&ds.classes, ds.split_sizes()), (&classes, [8, 2, 0]));
        assert_eq!(
            folo_data::Split::ALL
                .into_iter()
                .flat_map(|s| ds.split(s).entries().iter().map(|e| e.boxes.len()))
                .sum::<usize>(),
            6
        );
        let split_of = |seed: u64| {
            let again = dir.join(format!("again{seed}"));
            std::fs::create_dir_all(&again).unwrap();
            write(&again, &classes, &items, 0.2, seed, PROVENANCE).unwrap();
            let mut val: Vec<_> = std::fs::read_dir(again.join("images/val"))
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            val.sort();
            val
        };
        assert!(split_of(7) == split_of(7) && split_of(7) != split_of(8));

        let (only_src, only_out) = (dir.join("only.png"), dir.join("only-out"));
        write_png(&only_src, 8, 8, [1, 2, 3]);
        std::fs::create_dir_all(&only_out).unwrap();
        let one = [Item {
            source: only_src,
            file: "only.png".into(),
            sha256: None,
            width: 8,
            height: 8,
            boxes: vec![],
        }];
        assert_eq!(write(&only_out, &["a".into()], &one, 0.5, 0, PROVENANCE).unwrap(), [1, 0]);
        assert!(
            !only_out.join("images/val").exists()
                && folo_data::open(&only_out).unwrap().split_sizes() == [1, 0, 0]
        );
    }
}
