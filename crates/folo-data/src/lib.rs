//! FOLO data pipeline: datasets, image IO, augmentation and batching for training object detectors.
//!
//! folo-data does not depend on folo-core. It produces plain buffers (`Vec<f32>` images in `NCHW`, `0..1`, and
//! `[batch_idx, class, cx, cy, w, h]` targets) that the trainer wraps in tensors.
//!
//! - **Datasets** ([`open`]): YOLO (`data.yaml`, `images/` + `labels/`, segment polygons become boxes), COCO
//!   instances JSON (category ids remapped to `0..n`), and Pascal VOC XML (`Annotations/*.xml`, `JPEGImages/`,
//!   optional `ImageSets/Main/*.txt`), auto-detected. Corrupt images and broken labels are recorded in a
//!   [`LoadReport`] and skipped; JPEG EXIF orientation is applied. [`DatasetStats`] matches `docs/API.md`.
//! - **Segmentation and pose** ([`dataset::seg`], [`dataset::pose`]): YOLO polygon and keypoint labels with exact mask
//!   rasterisation, mirroring and batching ([`dataset::task`]).
//! - **Semantic segmentation** ([`dataset::semseg`]): images with one PNG of class IDs each, in the layout and with the
//!   `data.yaml` keys of Ultralytics' semantic datasets.
//! - **Depth** ([`dataset::depth`]): images with a 16-bit or 8-bit depth PNG each, and rendered rooms with exact depth.
//! - **Geometry**: [`letterbox`] with exact box mapping both ways, a fixed-point, row-parallel bilinear
//!   [`resize`](resize::resize) and [`warp_affine`](warp::warp_affine).
//! - **Augmentation** ([`augment`]): mosaic, random affine, HSV, flips and mixup, all box-aware and driven by a
//!   seeded [`Rng`]; [`TrainTransform`] chains them like YOLO training (with `close_mosaic`).
//! - **Loading** ([`DataLoader`]): worker threads decode and augment ahead; batches are identical for a given seed
//!   and epoch whatever the number of workers.
//! - **Other tasks**: image folders for classification ([`dataset::classify`]) and rotated boxes in YOLO-OBB format
//!   ([`dataset::obb`]), each with a loader, augmentation and a synthetic dataset.
//! - **Decoded images on disk** ([`disk_cache`]): a checked cache for datasets that do not fit in memory.
//! - **Synthetic data** ([`synthetic`]): procedural shapes datasets, with boxes or outlines, and stick figures with
//!   keypoints, for tests, demos and benchmarks.
//! - **World models** ([`world`]): `.fep` v1 binary episode shards, loose `frames` datasets, deterministic
//!   multi-threaded [`world::SequenceLoader`], RAM caching, IEEE-exact synthetic environments (`arena`,
//!   `breakout`, `drive`), scripted policies, and dataset validation/statistics.
//! - **Tools** ([`audit`], [`check`], [`convert`], [`curate`], [`split`], [`pack`]): exact & perceptual (`dHash`)
//!   duplicate and cross-split leakage auditing, line-level dataset validation, YOLO / COCO / Pascal VOC conversion,
//!   dataset merging, class remapping and subset filtering, deterministic multi-label stratified splitting, and a
//!   dataset as one tar stream for another FOLO server. [`unfinished`]: the marker of a folder being written.
//! - **Support**: [`guard`] (a process-wide read guard, installed by `folo mcp --confine`), [`par`] (row
//!   parallelism that the loader's workers switch off), [`paths`] (file names shared by `folo dataset check --json`
//!   and the server), [`CacheMode`] (`--cache ram`) and [`DatasetStats`].
//!
//! See `docs/DATA.md` for formats, augmentation parameters and the determinism rules.
//!
//! # Example
//!
//! ```no_run
//! use folo_data::synthetic::{SyntheticConfig, write_yolo};
//! use folo_data::{DataLoader, ImageFormat, LoaderConfig, Split, open};
//! use std::sync::Arc;
//!
//! # fn main() -> folo_data::Result<()> {
//! // Write a small shapes dataset, then read it back like any YOLO dataset.
//! let dir = std::env::temp_dir().join("folo-shapes");
//! let cfg = SyntheticConfig { images: 64, imgsz: 320, ..Default::default() };
//! write_yolo(&cfg, &dir, ImageFormat::Jpeg(90))?;
//!
//! let ds = open(&dir)?;
//! println!("{} classes, splits {:?}, {} issues", ds.classes.len(), ds.split_sizes(), ds.report.issues.len());
//! println!("{}", serde_json::to_string(&ds.stats()).unwrap());
//!
//! let loader = DataLoader::new(
//!     Arc::new(ds.split(Split::Train).clone()),
//!     LoaderConfig { batch_size: 8, imgsz: 320, seed: 7, epochs: 50, ..Default::default() },
//! )?;
//! let mut epoch = loader.epoch(0);
//! for batch in epoch.by_ref() {
//!     let batch = batch?;
//!     assert_eq!(batch.shape[1..], [3, 320, 320]);
//!     // batch.images: NCHW f32 in 0..1; batch.targets: [batch_idx, class, cx, cy, w, h]
//! }
//! println!("{:.0} images/s", epoch.throughput().images_per_s);
//! # Ok(())
//! # }
//! ```

pub mod audit;
pub mod augment;
mod bbox;
mod buffers;
pub mod check;
pub mod convert;
pub mod curate;
pub mod dataset;
mod decoder;
pub mod disk_cache;
mod error;
pub mod guard;
mod image;
mod jpeg;
#[cfg(target_arch = "x86_64")]
mod jpeg_enc;
mod letterbox;
mod loader;
pub mod pack;
pub mod par;
pub mod paths;
mod ram_cache;
mod read;
pub mod resize;
mod rng;
mod simd;
pub mod split;
mod stats;
pub mod synthetic;
pub mod unfinished;
pub mod vfm;
pub mod warp;
pub mod world;

pub use audit::{
    AuditImageRef, AuditOptions, AuditReport, DEFAULT_DHASH_THRESHOLD, DuplicateGroup, NearDuplicateGroup,
    NearDuplicateLeakage, PerceptualImageRef, SplitLeakage, UnreadableImage, audit_dataset,
    audit_dataset_with, dhash_bytes, dhash_file, dhash_image, hamming_distance,
};
pub use augment::{AugmentConfig, Fetched, TrainTransform, Transformed};
pub use bbox::BBox;
pub use convert::{
    CocoExportOptions, CocoExportReport, CocoImageMode, CocoSplitReport, VocExportOptions, VocExportReport,
    VocImageMode, VocSplitReport, export_coco, export_voc,
};
pub use curate::{
    ClassNormalize, CollisionPolicy, CrossSplitPolicy, DedupGroup, DedupItem, DedupKeepPolicy,
    DedupMatchKind, DedupOptions, DedupReport, FilterConfig, MergeConfig, MergeReport, MergeSplitPolicy,
    RemapConfig, deduplicate_dataset, deduplicate_path, filter_dataset, merge_datasets, merge_paths,
    remap_classes, write_deduplicated, write_filtered, write_merged,
};
pub use dataset::cache::{MIN_FILES as SCAN_CACHE_MIN_FILES, scan_cache_dir, set_scan_cache_dir};
pub use dataset::{
    ClassMap, CocoAnnotation, CocoGroundTruth, CocoImage, Dataset, DatasetView, FileDataset, FileLog,
    FileRole, Format, ImageEntry, InMemoryDataset, Issue, IssueKind, LeftOut, LoadReport, LoadedDataset,
    LoggedFile, OpenOptions, SINGLE_CLASS_NAME, Split, UNDETECTED, VocAnnotation, VocCoordMode, VocObject,
    VocOptions, coco_annotation_files, detect_format, label_path_for, open, open_coco_ground_truth,
    open_recorded, open_splits, open_voc_with, open_with, parse_voc_xml, read_coco_ground_truth,
};
pub use decoder::{Decoded, ImageDecoder};
pub use error::{DataError, Result};
pub use image::{
    IMAGE_EXTENSIONS, Image, ImageFormat, Sample, decode, encode, is_image_path, jpeg_exif_orientation,
    jpeg_truncated, probe_size, read_image, read_image_checked, write_image,
};
pub use letterbox::{Letterbox, LetterboxOptions, PAD_VALUE, letterbox, letterbox_sample};
pub use loader::{
    Batch, BatchRecycler, DataLoader, EpochIter, ImageMeta, LoaderConfig, Throughput, multi_scale_bounds,
    multi_scale_imgsz, multi_scale_imgsz_at,
};
pub use ram_cache::{
    CacheMode, RAM_CACHE_SHARE, RamCache, memory_limit, ram_cache_bytes, ram_cache_bytes_rect,
};
pub use rng::{Rng, mix_seed, splitmix64};
// Shared with folo-ffi for raw detector frames. Keep the SIMD implementation private.
#[doc(hidden)]
pub use simd::planar::rgba_to_rgb;
pub use split::{
    SplitConfig, SplitIndices, split_dataset, split_file_dataset, split_indices, stratified_indices,
    write_split,
};
pub use stats::{BOX_SIZE_EDGES, BOXES_PER_IMAGE_EDGES, DatasetStats, Histogram};
pub use vfm::{VFM_P3_STRIDE, VFM_P4_STRIDE, VFM_P5_STRIDE, VfmLoc, VfmMeta, VfmSample, VfmStore};

#[cfg(test)]
pub(crate) mod test_util;

/// Compact public struct definitions preserving every doc comment, derive, serde attribute, and optional `Default`.
#[doc(hidden)]
#[macro_export]
macro_rules! data_structs {
    (@val) => { ::core::default::Default::default() };
    (@val $e:expr) => { $e };
    (@go) => {};
    (@go $(#[$meta:meta])* @bare $name:ident $(<$($lt:lifetime),+>)? { $($body:tt)* } $($rest:tt)*) => {
        $crate::data_structs!(@b [$(#[$meta])*] $name [$($($lt),+)?] [] $($body)*);
        $crate::data_structs!(@go $($rest)*);
    };
    (@go $(#[$meta:meta])* @default @plain $($rest:tt)*) => {
        $crate::data_structs!(@plain yes [$(#[$meta])*] [] $($rest)*);
    };
    (@go $(#[$meta:meta])* @plain $($rest:tt)*) => {
        $crate::data_structs!(@plain no [$(#[$meta])*] [] $($rest)*);
    };
    (@go $(#[$meta:meta])* @default $([$($extra:ident),*])? $name:ident $(<$($lt:lifetime),+>)? { $($body:tt)* } $($rest:tt)*) => {
        $crate::data_structs!(@s yes [$(#[$meta])*] [Clone, Debug, PartialEq, $($($extra,)*)? serde::Serialize, serde::Deserialize] $name [$($($lt),+)?] [] [] $($body)*);
        $crate::data_structs!(@go $($rest)*);
    };
    (@go $(#[$meta:meta])* $([$($extra:ident),*])? $name:ident $(<$($lt:lifetime),+>)? { $($body:tt)* } $($rest:tt)*) => {
        $crate::data_structs!(@s no [$(#[$meta])*] [Clone, Debug, PartialEq, $($($extra,)*)? serde::Serialize, serde::Deserialize] $name [$($($lt),+)?] [] [] $($body)*);
        $crate::data_structs!(@go $($rest)*);
    };
    (@plain $df:ident $m:tt [$($d:tt)*] $p:ident , $($rest:tt)*) => {
        $crate::data_structs!(@plain $df $m [$($d)* $p,] $($rest)*);
    };
    (@plain $df:ident $m:tt [$($d:tt)*] $last:ident $name:ident $(<$($lt:lifetime),+>)? { $($body:tt)* } $($rest:tt)*) => {
        $crate::data_structs!(@s $df $m [$($d)* $last] $name [$($($lt),+)?] [] [] $($body)*);
        $crate::data_structs!(@go $($rest)*);
    };
    (@b [$($meta:tt)*] $name:ident [$($lt:lifetime),*] [$($out:tt)*]) => {
        $($meta)*
        pub struct $name<$($lt),*> { $($out)* }
    };
    (@b $m:tt $n:ident $g:tt [$($o:tt)*] $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $doc:literal)? $(, $($r:tt)*)?) => {
        $crate::data_structs!(@b $m $n $g [$($o)* $(#[$fm])* $(#[doc = $doc])? $vis $f: $t,] $($($r)*)?);
    };
    (@s no [$($meta:tt)*] [$($derives:tt)*] $name:ident [$($lt:lifetime),*] [$($out:tt)*] [$($defs:tt)*]) => {
        #[derive($($derives)*)]
        $($meta)*
        pub struct $name<$($lt),*> { $($out)* }
    };
    (@s yes [$($meta:tt)*] [$($derives:tt)*] $name:ident [$($lt:lifetime),*] [$($out:tt)*] [$($defs:tt)*]) => {
        #[derive($($derives)*)]
        $($meta)*
        pub struct $name<$($lt),*> { $($out)* }
        impl<$($lt),*> Default for $name<$($lt),*> {
            fn default() -> Self { Self { $($defs)* } }
        }
    };
    (@s $df:ident $m:tt $d:tt $n:ident $g:tt [$($o:tt)*] [$($dv:tt)*] @opt $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(= $val:expr)? $(=> $doc:literal)? $(, $($r:tt)*)?) => {
        $crate::data_structs!(@s $df $m $d $n $g [$($o)* #[serde(default, skip_serializing_if = "Option::is_none")] $(#[$fm])* $(#[doc = $doc])? $vis $f: $t,] [$($dv)* $f: $crate::data_structs!(@val $($val)?),] $($($r)*)?);
    };
    (@s $df:ident $m:tt $d:tt $n:ident $g:tt [$($o:tt)*] [$($dv:tt)*] @def($fn:literal) $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(= $val:expr)? $(=> $doc:literal)? $(, $($r:tt)*)?) => {
        $crate::data_structs!(@s $df $m $d $n $g [$($o)* #[serde(default = $fn)] $(#[$fm])* $(#[doc = $doc])? $vis $f: $t,] [$($dv)* $f: $crate::data_structs!(@val $($val)?),] $($($r)*)?);
    };
    (@s $df:ident $m:tt $d:tt $n:ident $g:tt [$($o:tt)*] [$($dv:tt)*] @def $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(= $val:expr)? $(=> $doc:literal)? $(, $($r:tt)*)?) => {
        $crate::data_structs!(@s $df $m $d $n $g [$($o)* #[serde(default)] $(#[$fm])* $(#[doc = $doc])? $vis $f: $t,] [$($dv)* $f: $crate::data_structs!(@val $($val)?),] $($($r)*)?);
    };
    (@s $df:ident $m:tt $d:tt $n:ident $g:tt [$($o:tt)*] [$($dv:tt)*] $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(= $val:expr)? $(=> $doc:literal)? $(, $($r:tt)*)?) => {
        $crate::data_structs!(@s $df $m $d $n $g [$($o)* $(#[$fm])* $(#[doc = $doc])? $vis $f: $t,] [$($dv)* $f: $crate::data_structs!(@val $($val)?),] $($($r)*)?);
    };
    ($($tt:tt)*) => { $crate::data_structs!(@go $($tt)*); };
}

/// Compact public enum definitions preserving every variant/field doc comment, derive, and serde attribute.
#[doc(hidden)]
#[macro_export]
macro_rules! data_enums {
    (@go) => {};
    (@go $(#[$meta:meta])* @plain $($rest:tt)*) => {
        $crate::data_enums!(@plain [$(#[$meta])*] [] $($rest)*);
    };
    (@go $(#[$meta:meta])* @data $([$($extra:ident),*])? $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $crate::data_enums!(@e [$(#[$meta])*] [Clone, Debug, PartialEq, $($($extra,)*)? serde::Serialize, serde::Deserialize] $name [] $($body)*);
        $crate::data_enums!(@go $($rest)*);
    };
    (@go $(#[$meta:meta])* $([$($extra:ident),*])? $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $crate::data_enums!(@e [$(#[$meta])*] [Clone, Copy, Debug, PartialEq, Eq, $($($extra,)*)? serde::Serialize, serde::Deserialize] $name [] $($body)*);
        $crate::data_enums!(@go $($rest)*);
    };
    (@plain $m:tt [$($d:tt)*] $p:ident , $($rest:tt)*) => {
        $crate::data_enums!(@plain $m [$($d)* $p,] $($rest)*);
    };
    (@plain $m:tt [$($d:tt)*] $last:ident $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $crate::data_enums!(@e $m [$($d)* $last] $name [] $($body)*);
        $crate::data_enums!(@go $($rest)*);
    };
    (@e [$($meta:tt)*] [$($derives:tt)*] $name:ident [$($out:tt)*]) => {
        #[derive($($derives)*)]
        $($meta)*
        pub enum $name { $($out)* }
    };
    (@e $m:tt $d:tt $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident { $($(#[$fm:meta])* $f:ident: $ft:ty $(=> $fdoc:literal)?),* $(,)? } $(=> $doc:literal)? $(, $($r:tt)*)?) => {
        $crate::data_enums!(@e $m $d $n [$($o)* $(#[$vm])* $(#[doc = $doc])? $v { $($(#[$fm])* $(#[doc = $fdoc])? $f: $ft,)* },] $($($r)*)?);
    };
    (@e $m:tt $d:tt $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident ( $($t:ty),+ ) $(=> $doc:literal)? $(, $($r:tt)*)?) => {
        $crate::data_enums!(@e $m $d $n [$($o)* $(#[$vm])* $(#[doc = $doc])? $v($($t),+), ] $($($r)*)?);
    };
    (@e $m:tt $d:tt $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident $(= $disc:expr)? $(=> $doc:literal)? $(, $($r:tt)*)?) => {
        $crate::data_enums!(@e $m $d $n [$($o)* $(#[$vm])* $(#[doc = $doc])? $v $(= $disc)?,] $($($r)*)?);
    };
    ($($tt:tt)*) => { $crate::data_enums!(@go $($tt)*); };
}

/// Generate single-field `pub fn with_*` builder setters while preserving doc comments.
#[doc(hidden)]
#[macro_export]
macro_rules! builder_setters {
    ($( $(#[$meta:meta])* $fn_name:ident($field:ident: $ty:ty) $(=> $doc:literal)?; )*) => {
        $(
            $(#[$meta])*
            $(#[doc = $doc])?
            pub fn $fn_name(mut self, $field: $ty) -> Self {
                self.$field = $field;
                self
            }
        )*
    };
}

/// Generate trivial public getters, setters, and zero-arg field delegations while preserving docs.
#[doc(hidden)]
#[macro_export]
macro_rules! pub_accessors {
    () => {};
    ($(#[$meta:meta])* copy $fn_name:ident => $($path:ident).+ : $ty:ty $(= $doc:literal)?; $($rest:tt)*) => {
        $(#[$meta])* $(#[doc = $doc])? pub fn $fn_name(&self) -> $ty { self.$($path).+ }
        $crate::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* ref $fn_name:ident => $($path:ident).+ : $ty:ty $(= $doc:literal)?; $($rest:tt)*) => {
        $(#[$meta])* $(#[doc = $doc])? pub fn $fn_name(&self) -> &$ty { &self.$($path).+ }
        $crate::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* mut $fn_name:ident => $($path:ident).+ : $ty:ty $(= $doc:literal)?; $($rest:tt)*) => {
        $(#[$meta])* $(#[doc = $doc])? pub fn $fn_name(&mut self) -> &mut $ty { &mut self.$($path).+ }
        $crate::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* opt_ref $fn_name:ident => $($path:ident).+ : $ty:ty $(= $doc:literal)?; $($rest:tt)*) => {
        $(#[$meta])* $(#[doc = $doc])? pub fn $fn_name(&self) -> Option<&$ty> { self.$($path).+.as_ref() }
        $crate::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* set $fn_name:ident => $field:ident : $ty:ty $(= $doc:literal)?; $($rest:tt)*) => {
        $(#[$meta])* $(#[doc = $doc])? pub fn $fn_name(&mut self, value: $ty) { self.$field = value; }
        $crate::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* call $fn_name:ident => $field:ident . $method:ident() -> $ty:ty $(= $doc:literal)?; $($rest:tt)*) => {
        $(#[$meta])* $(#[doc = $doc])? pub fn $fn_name(&self) -> $ty { self.$field.$method() }
        $crate::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* opt_deref $fn_name:ident => $($path:ident).+ : $ty:ty $(= $doc:literal)?; $($rest:tt)*) => {
        $(#[$meta])* $(#[doc = $doc])? pub fn $fn_name(&self) -> Option<&$ty> { self.$($path).+.as_deref() }
        $crate::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* fn $fn_name:ident(&$self:ident) -> $ty:ty => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[$meta])* $(#[doc = $doc])? pub fn $fn_name(&$self) -> $ty { $body }
        $crate::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* const $fn_name:ident(&$self:ident) -> $ty:ty => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[$meta])* $(#[doc = $doc])? pub const fn $fn_name(&$self) -> $ty { $body }
        $crate::pub_accessors!($($rest)*);
    };
}

/// Compact `Default` implementations preserving attributes and exact initializer expressions.
macro_rules! impl_default {
    () => {};
    ($(#[$m:meta])* $ty:ty => { $($body:tt)* }; $($rest:tt)*) => {
        $(#[$m])*
        impl Default for $ty {
            fn default() -> Self { $($body)* }
        }
        $crate::impl_default!($($rest)*);
    };
    ($(#[$m:meta])* $ty:ty => $body:expr; $($rest:tt)*) => {
        $(#[$m])*
        impl Default for $ty {
            fn default() -> Self { $body }
        }
        $crate::impl_default!($($rest)*);
    };
}

/// Compact struct definitions preserving every struct and field doc comment, derive list, and attribute.
macro_rules! pub_structs {
    () => {};
    ($(#[$meta:meta])* $svis:vis struct $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $crate::pub_structs!(@fields [$(#[$meta])*] $svis $name [] [] $($body)*);
        $crate::pub_structs!($($rest)*);
    };
    ($(#[$meta:meta])* $svis:vis struct $name:ident < $($rest:tt)*) => {
        $crate::pub_structs!(@sgen [$(#[$meta])*] [$svis] [$name] [] $($rest)*);
    };
    (@sgen $m:tt [$sv:vis] [$n:ident] [$($g:tt)*] > { $($body:tt)* } $($rest:tt)*) => {
        $crate::pub_structs!(@fields $m $sv $n [<$($g)*>] [] $($body)*);
        $crate::pub_structs!($($rest)*);
    };
    (@sgen $m:tt $sv:tt $n:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::pub_structs!(@sgen $m $sv $n [$($g)* $t] $($rest)*);
    };
    (@fields [$($meta:tt)*] $svis:vis $name:ident [$($g:tt)*] [$($out:tt)*]) => {
        $($meta)*
        $svis struct $name $($g)* { $($out)* }
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @opt $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? #[serde(default, skip_serializing_if = "Option::is_none")] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @skip($s:literal) $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? #[serde(default, skip_serializing_if = $s)] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @def $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? #[serde(default)] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
}

/// Compact enum definitions preserving every enum and variant doc comment, derive list, and attribute.
macro_rules! pub_enums {
    () => {};
    ($(#[$meta:meta])* $svis:vis enum $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $crate::pub_enums!(@v [$(#[$meta])*] $svis $name [] $($body)*);
        $crate::pub_enums!($($rest)*);
    };
    (@v [$($meta:tt)*] $svis:vis $name:ident [$($out:tt)*]) => {
        $($meta)*
        $svis enum $name { $($out)* }
    };
    (@v $m:tt $sv:vis $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident { $($(#[$fm:meta])* $f:ident: $ft:ty $(=> $fd:literal)?),* $(,)? } $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_enums!(@v $m $sv $n [$($o)* $(#[doc = $d])? $(#[$vm])* $v { $($(#[doc = $fd])? $(#[$fm])* $f: $ft,)* },] $($($r)*)?);
    };
    (@v $m:tt $sv:vis $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident ( $($(#[$fm:meta])* $t:ty),* $(,)? ) $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_enums!(@v $m $sv $n [$($o)* $(#[doc = $d])? $(#[$vm])* $v($($(#[$fm])* $t),*), ] $($($r)*)?);
    };
    (@v $m:tt $sv:vis $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident $(= $disc:expr)? $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_enums!(@v $m $sv $n [$($o)* $(#[doc = $d])? $(#[$vm])* $v $(= $disc)?,] $($($r)*)?);
    };
}

/// Compact one-line function/method definitions preserving doc comments, attributes, generics, and `const`.
macro_rules! short_fns {
    () => {};
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis const fn $name:ident < $($rest:tt)*) => {
        $crate::short_fns!(@cgen [$(#[$m])*] [$vis] [$name] [] $($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => {
        $crate::short_fns!(@gen [$(#[$m])*] [$vis] [$name] [] $($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)*>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)*>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)* >>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)* >>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@cgen $m:tt $vis:tt $name:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::short_fns!(@cgen $m $vis $name [$($g)* $t] $($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)*>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)*>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)* >>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)* >>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@gen $m:tt $vis:tt $name:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::short_fns!(@gen $m $vis $name [$($g)* $t] $($rest)*);
    };
}
pub(crate) use {impl_default, pub_enums, pub_structs, short_fns};
