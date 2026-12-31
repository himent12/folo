//! Image-classification datasets: folders of images named after their class, a loader, and synthetic shapes.
//!
//! ```text
//! flowers/
//!   train/daisy/001.jpg   train/rose/001.jpg   ...
//!   val/daisy/101.jpg     val/rose/101.jpg     ...
//! ```
//!
//! Class ids are the sorted folder names of `train/`, so they do not depend on the file system. The validation folder
//! may be called `val`, `valid` or `validation`; without one, `test` is used for validation.
//!
//! ```no_run
//! use folo_data::dataset::classify::{ClassifyLoader, ClassifyLoaderConfig, open_image_folder};
//! use std::sync::Arc;
//!
//! # fn main() -> folo_data::Result<()> {
//! let ds = open_image_folder("flowers")?;
//! let loader = ClassifyLoader::new(Arc::new(ds.train), ClassifyLoaderConfig::default())?;
//! for batch in loader.epoch(0) {
//!     let batch = batch?;
//!     // batch.images: NCHW f32 in 0..1; batch.labels: one class id per image
//!     assert_eq!(batch.labels.len(), batch.shape[0]);
//! }
//! # Ok(())
//! # }
//! ```

mod loader;
mod synth;
#[cfg(test)]
mod tests;

pub use loader::{
    ClassifyAugment, ClassifyBatch, ClassifyEpoch, ClassifyLoader, ClassifyLoaderConfig, center_crop,
};
pub use synth::{SyntheticClassify, SyntheticClassifyConfig, write_synthetic_image_folder};

use super::batching::probe_images;
use super::labels::MAX_CLASSES;
use super::{IssueKind, LoadReport, Split, guarded_is_dir};
use crate::error::{DataError, Result, bail_fmt};
use crate::image::{IMAGE_EXTENSIONS, Image, read_image};
use crate::paths::shown;
use std::path::{Path, PathBuf};

/// Random access to images with one class each.
pub trait ClassifySource: Send + Sync {
    /// Number of images.
    fn len(&self) -> usize;
    /// Whether there are no images.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Decodes image `index`.
    fn image(&self, index: usize) -> Result<Image>;
    /// Class id of image `index`.
    fn label(&self, index: usize) -> u32;
    /// Class names; labels index into this.
    fn class_names(&self) -> &[String];
}

crate::data_structs! {
    /// One image of a [`ClassifyDataset`].
    @plain Clone, Debug, PartialEq, Eq ClassifyEntry {
        pub image: PathBuf => "Image file.",
        pub class: u32 => "Class id.",
    }
    /// One split of an image-folder dataset.
    @plain Clone, Debug ClassifyDataset {
        pub split: Split => "Which split this is.",
        pub classes: Vec<String> => "Class names, sorted.",
        pub entries: Vec<ClassifyEntry> => "The images, sorted by class and then path.",
    }
    /// An opened image-folder dataset ([`open_image_folder`]).
    @plain Clone, Debug LoadedClassifyDataset {
        pub root: PathBuf => "Dataset root directory.",
        pub classes: Vec<String> => "Class names, sorted. The same for every split.",
        pub train: ClassifyDataset => "Training split.",
        pub val: ClassifyDataset => "Validation split.",
        pub test: ClassifyDataset => "Test split (often empty).",
        pub report: LoadReport => "Problems found while loading. Unreadable images are left out.",
    }
}

impl ClassifyDataset {
    /// Images per class.
    pub fn class_counts(&self) -> Vec<usize> {
        let mut counts = vec![0; self.classes.len()];
        self.entries.iter().for_each(|e| counts[e.class as usize] += 1);
        counts
    }
}

impl ClassifySource for ClassifyDataset {
    fn len(&self) -> usize {
        self.entries.len()
    }
    fn image(&self, index: usize) -> Result<Image> {
        let e = self.entries.get(index).ok_or(DataError::OutOfRange { index, len: self.entries.len() })?;
        read_image(&e.image)
    }
    fn label(&self, index: usize) -> u32 {
        self.entries[index].class
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
}

/// Names of the class folders in `dir`, sorted by their bytes. Hidden folders do not count.
fn class_folders(dir: &Path) -> Result<Vec<String>> {
    let read =
        crate::guard::check(dir).and_then(|()| std::fs::read_dir(dir)).map_err(|e| DataError::io(dir, e))?;
    let mut names = Vec::new();
    for entry in read {
        let entry = entry.map_err(|e| DataError::io(dir, e))?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        match entry.file_name().into_string() {
            Ok(name) if !name.starts_with('.') => names.push(name),
            Ok(_) => {}
            Err(_) => bail_fmt!("{}: a class folder name must be UTF-8", shown(&path)),
        }
    }
    names.sort_unstable();
    Ok(names)
}

/// The images below `dir`, at any depth, sorted.
fn images_below(dir: &Path, report: &mut LoadReport) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in walkdir::WalkDir::new(dir).follow_links(true).sort_by_file_name() {
        match entry {
            Ok(e) => {
                let ext = e.path().extension().and_then(|x| x.to_str());
                if e.file_type().is_file()
                    && ext.is_some_and(|x| IMAGE_EXTENSIONS.iter().any(|k| k.eq_ignore_ascii_case(x)))
                {
                    out.push(e.into_path());
                }
            }
            Err(e) => report.push(IssueKind::Other, e.path().unwrap_or(dir), e.to_string()),
        }
    }
    out
}

/// Opens an image-folder dataset: `train/<class>/*` and, if present, `val/<class>/*` and `test/<class>/*`.
///
/// Fails when there is no `train/` folder, when it has no class folders or no readable image, and when another split has
/// a class that `train/` lacks: its images could only be scored as mistakes. A class without images in `train/` or in the
/// validation split is recorded in the report.
pub fn open_image_folder(root: impl AsRef<Path>) -> Result<LoadedClassifyDataset> {
    let root = root.as_ref();
    crate::unfinished::check(root)?;
    let find = |names: &[&str]| names.iter().map(|n| root.join(n)).find(|d| guarded_is_dir(d));
    let Some(train_dir) = find(&["train"]) else {
        bail_fmt!("no image folder dataset in {}: expected train/<class name>/<image>", shown(root));
    };
    let classes = class_folders(&train_dir)?;
    if classes.is_empty() {
        bail_fmt!("{} has no class folders: expected train/<class name>/<image>", shown(&train_dir));
    }
    if classes.len() > MAX_CLASSES {
        bail_fmt!("{} has {} class folders (limit {MAX_CLASSES})", shown(&train_dir), classes.len());
    }
    let mut report = LoadReport::default();
    let val_dir = find(&["val", "valid", "validation"]);
    let test_dir = find(&["test"]);
    if val_dir.is_none() {
        let instead =
            if test_dir.is_some() { "validating on test/" } else { "there is nothing to validate on" };
        report.push(IssueKind::Other, root, format!("no val/ folder: {instead}"));
    }
    let mut load = |split: Split, dir: Option<&Path>| -> Result<ClassifyDataset> {
        let mut entries = Vec::new();
        if let Some(dir) = dir {
            let present = class_folders(dir)?;
            let unknown: Vec<&str> =
                present.iter().filter(|n| classes.binary_search(n).is_err()).map(String::as_str).collect();
            if !unknown.is_empty() {
                bail_fmt!("{} has classes that train/ does not: {}", shown(dir), unknown.join(", "));
            }
            for (id, name) in classes.iter().enumerate() {
                let folder = dir.join(name);
                let found = if present.binary_search(name).is_ok() {
                    images_below(&folder, &mut report)
                } else {
                    vec![]
                };
                let ok = probe_images(found, &mut report)?;
                if ok.is_empty() {
                    report.push(
                        IssueKind::Other,
                        &folder,
                        format!("class {name:?} has no images in {split}"),
                    );
                }
                entries.extend(ok.into_iter().map(|e| ClassifyEntry { image: e.image, class: id as u32 }));
            }
        }
        Ok(ClassifyDataset { split, classes: classes.clone(), entries })
    };
    let train = load(Split::Train, Some(&train_dir))?;
    if train.entries.is_empty() {
        bail_fmt!("{} has no readable images", shown(&train_dir));
    }
    let val = load(Split::Val, val_dir.as_deref().or(test_dir.as_deref()))?;
    let test = load(Split::Test, val_dir.is_some().then_some(test_dir.as_deref()).flatten())?;
    Ok(LoadedClassifyDataset { root: root.to_path_buf(), classes, train, val, test, report })
}
