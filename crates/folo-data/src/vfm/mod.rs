//! Precomputed Vision Foundation Model (VFM) `.fvfm` binary feature banks and exact
//! augmentation-aligned stride-32 (`P5`) and opt-in stride-16 (`P4`) and stride-8 (`P3`) bilinear feature warping.
//!
//! A `.fvfm` directory holds:
//! - `meta.json`: format metadata (`version = 1`, `dtype = "i8"`, `layout = "hwc"`,
//!   `(grid_h, grid_w, channels)`, `count`, `record_bytes = 4 + grid_h * grid_w * channels`, and
//!   ordered `files` list matching record slots).
//! - `features.bin`: flat binary file of `count * record_bytes` bytes. Record `slot` at byte offset
//!   `slot * record_bytes` starts with a little-endian `f32` `scale` (`> 0.0`, finite), followed by
//!   `grid_h * grid_w * channels` signed `i8` values in HWC layout (`[gy, gx, c]`) where
//!   `val_f32 = (q as f32) * scale`.
//!
//! [`VfmStore`] supports one directory or a comma-separated list of directories sharing identical
//! `(grid_h, grid_w, channels)` (e.g. `train2017` + `unlabeled2017` for semi-supervised runs),
//! resolves images by exact normalized path, any trailing directory suffix (longest to shortest),
//! or unambiguous basename, and reads records with thread-safe positional I/O across `DataLoader`
//! worker threads.

#[cfg(test)]
mod tests;
mod warp;

pub(crate) use warp::{
    PasteOp, VfmContext, VfmSamples, VfmTile, apply_copy_paste_vfm, blend_mixup_vfm, check_vfm_output_size,
    collate_vfm, flip_vfm_in_place, paste_vfm_rect, warp_vfm_from_tiles,
};
pub use warp::{VFM_P3_STRIDE, VFM_P4_STRIDE, VFM_P5_STRIDE, VfmSample};

use crate::error::{DataError, Result, bail_cfg, bail_fmt};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

crate::data_structs! {
    /// Parsed `meta.json` of a `.fvfm` v1 feature bank directory.
    [Eq] VfmMeta {
        pub version: u32 => "Format version (must be `1`).",
        pub model: String => "Source foundation model identifier (e.g. `\"vit_large_patch14_reg4_dinov2.lvd142m\"`).",
        @def pub license: String => "Upstream model license (e.g. `\"Apache-2.0\"`).",
        pub grid_h: usize => "Feature grid height.",
        pub grid_w: usize => "Feature grid width.",
        pub channels: usize => "Feature channel count `C_vfm`.",
        pub dtype: String => "Storage dtype (must be `\"i8\"`).",
        pub layout: String => "Memory layout per record (must be `\"hwc\"`).",
        pub count: usize => "Number of records in `features.bin` (must equal `files.len()`).",
        pub record_bytes: usize => "Byte length of each record (`4 + grid_h * grid_w * channels`).",
        pub files: Vec<String> => "Image filenames (or relative paths) indexed by record slot `0..count`.",
    }
    /// Location of a single image's precomputed feature grid inside a [`VfmStore`].
    @plain Clone, Copy, Debug, PartialEq, Eq, Hash VfmLoc {
        pub bank: usize => "Index into the store's bank list.",
        pub slot: usize => "0-based record slot inside that bank's `features.bin`.",
    }
}

struct VfmBank {
    dir: PathBuf,
    meta: VfmMeta,
    /// SHA-256 of the `meta.json` that `meta` was parsed from.
    meta_sha256: [u8; 32],
    #[cfg(any(unix, windows))]
    file: File,
    #[cfg(not(any(unix, windows)))]
    file: std::sync::Mutex<File>,
    #[cfg(test)]
    reads: AtomicUsize,
}

impl VfmBank {
    fn open(dir: &Path) -> Result<Self> {
        let meta_path = dir.join("meta.json");
        let bin_path = dir.join("features.bin");
        crate::guard::check(&meta_path).map_err(|e| DataError::io(&meta_path, e))?;
        crate::guard::check(&bin_path).map_err(|e| DataError::io(&bin_path, e))?;
        let raw_meta = std::fs::read_to_string(&meta_path).map_err(|e| DataError::io(&meta_path, e))?;
        let meta: VfmMeta = serde_json::from_str(&raw_meta).map_err(|e| {
            DataError::Format(format!("invalid VFM meta.json at {}: {e}", crate::paths::shown(&meta_path)))
        })?;
        validate_meta(&meta, &meta_path)?;
        let file = File::open(&bin_path).map_err(|e| DataError::io(&bin_path, e))?;
        let file_len = file.metadata().map_err(|e| DataError::io(&bin_path, e))?.len();
        let need_bytes = (meta.count as u64).checked_mul(meta.record_bytes as u64).ok_or_else(|| {
            DataError::Format(format!("VFM bank {} total byte size overflows u64", crate::paths::shown(dir)))
        })?;
        if file_len != need_bytes {
            bail_fmt!(
                "VFM features.bin at {} has {} bytes on disk, expected exactly {} ({} × {})",
                crate::paths::shown(&bin_path),
                file_len,
                need_bytes,
                meta.count,
                meta.record_bytes
            );
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            meta,
            meta_sha256: Sha256::digest(raw_meta.as_bytes()).into(),
            #[cfg(any(unix, windows))]
            file,
            #[cfg(not(any(unix, windows)))]
            file: std::sync::Mutex::new(file),
            #[cfg(test)]
            reads: AtomicUsize::new(0),
        })
    }

    fn read_record_raw(&self, slot: usize, buf: &mut [u8]) -> Result<f32> {
        if slot >= self.meta.count {
            return Err(DataError::OutOfRange { index: slot, len: self.meta.count });
        }
        if buf.len() != self.meta.record_bytes {
            bail_cfg!("VFM record buffer has {} bytes, expected {}", buf.len(), self.meta.record_bytes);
        }
        let offset = (slot as u64) * (self.meta.record_bytes as u64);
        let bin_path = self.dir.join("features.bin");
        self.read_exact_at(buf, offset).map_err(|e| DataError::io(&bin_path, e))?;
        #[cfg(test)]
        self.reads.fetch_add(1, Ordering::Relaxed);
        let scale = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if !(scale.is_finite() && scale > 0.0) {
            bail_fmt!(
                "VFM record {slot} in {} has invalid scale {scale} (must be finite and > 0)",
                crate::paths::shown(&bin_path)
            );
        }
        Ok(scale)
    }

    /// SHA-256 of all records, read through the open handle.
    fn features_sha256(&self) -> Result<[u8; 32]> {
        let len = self.meta.count as u64 * self.meta.record_bytes as u64;
        let (mut sha, mut buf, mut at) = (Sha256::new(), vec![0; 1 << 20], 0);
        while at < len {
            let part = &mut buf[..(len - at).min(1 << 20) as usize];
            self.read_exact_at(part, at).map_err(|e| DataError::io(self.dir.join("features.bin"), e))?;
            sha.update(&*part);
            at += part.len() as u64;
        }
        Ok(sha.finalize().into())
    }

    #[cfg(unix)]
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.read_exact_at(buf, offset)
    }

    #[cfg(windows)]
    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            match self.file.seek_read(buf, offset) {
                Ok(0) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "unexpected EOF reading VFM record",
                    ));
                }
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    #[cfg(not(any(unix, windows)))]
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = self.file.lock().unwrap_or_else(|p| p.into_inner());
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)
    }
}

fn validate_meta(meta: &VfmMeta, path: &Path) -> Result<()> {
    let shown = crate::paths::shown(path);
    if meta.version != 1 {
        bail_fmt!("{shown}: unsupported VFM version {} (expected 1)", meta.version);
    }
    if meta.dtype != "i8" {
        bail_fmt!("{shown}: unsupported VFM dtype `{}` (expected `i8`)", meta.dtype);
    }
    if meta.layout != "hwc" {
        bail_fmt!("{shown}: unsupported VFM layout `{}` (expected `hwc`)", meta.layout);
    }
    if meta.grid_h == 0 || meta.grid_w == 0 || meta.channels == 0 {
        bail_fmt!(
            "{shown}: VFM dimensions ({}×{}×{}) must all be > 0",
            meta.grid_h,
            meta.grid_w,
            meta.channels
        );
    }
    if meta.count != meta.files.len() {
        bail_fmt!("{shown}: VFM count ({}) does not match files.len() ({})", meta.count, meta.files.len());
    }
    let payload = meta
        .grid_h
        .checked_mul(meta.grid_w)
        .and_then(|hw| hw.checked_mul(meta.channels))
        .and_then(|n| n.checked_add(4))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| DataError::Format(format!("{shown}: VFM record_bytes overflows usize")))?;
    if meta.record_bytes != payload {
        bail_fmt!(
            "{shown}: VFM record_bytes ({}) != 4 + {}*{}*{} ({payload})",
            meta.record_bytes,
            meta.grid_h,
            meta.grid_w,
            meta.channels
        );
    }
    Ok(())
}

/// Thread-safe random-access reader over one or more `.fvfm` v1 feature bank directories.
pub struct VfmStore {
    banks: Vec<VfmBank>,
    grid_h: usize,
    grid_w: usize,
    channels: usize,
    record_bytes: usize,
    total_count: usize,
    /// Normalized entry name -> `Some(loc)` when unique across all indexed entries, or `None` when ambiguous.
    exact_map: HashMap<String, Option<VfmLoc>>,
    /// Basename -> `Some(loc)` when unique across all indexed entries, or `None` when ambiguous.
    basename_map: HashMap<String, Option<VfmLoc>>,
}

impl std::fmt::Debug for VfmStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VfmStore")
            .field("dirs", &self.dirs())
            .field("grid_h", &self.grid_h)
            .field("grid_w", &self.grid_w)
            .field("channels", &self.channels)
            .field("total_count", &self.total_count)
            .finish()
    }
}

impl PartialEq for VfmStore {
    fn eq(&self, other: &Self) -> bool {
        self.grid_h == other.grid_h
            && self.grid_w == other.grid_w
            && self.channels == other.channels
            && self.total_count == other.total_count
            && self.banks.len() == other.banks.len()
            && self.banks.iter().zip(&other.banks).all(|(a, b)| a.dir == b.dir)
    }
}

impl VfmStore {
    /// Parse a single directory path, comma-separated directory list, or JSON string array into paths.
    ///
    /// If the raw trimmed string names an existing directory (even one whose name contains a comma),
    /// it is treated as a single path. A valid JSON array of non-empty directory strings preserves
    /// paths containing commas across serialization. Otherwise commas split multiple directories,
    /// rejecting empty items.
    pub fn parse_spec(spec: &str) -> Result<Vec<PathBuf>> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            bail_cfg!("vfm_dir must not be empty");
        }
        if Path::new(trimmed).is_dir() {
            return Ok(vec![PathBuf::from(trimmed)]);
        }
        if trimmed.starts_with('[')
            && let Ok(items) = serde_json::from_str::<Vec<String>>(trimmed)
        {
            if items.is_empty() {
                bail_cfg!("vfm_dir must not be empty");
            }
            return parse_dir_list(items.iter().map(String::as_str), spec, "directory list");
        }
        if trimmed.contains(',') {
            return parse_dir_list(trimmed.split(','), spec, "comma-separated directory list");
        }
        Ok(vec![PathBuf::from(trimmed)])
    }

    /// Formats one or more `.fvfm` directory paths back into a lossless [`Self::parse_spec`] string.
    ///
    /// Uses plain comma separation when safe, falling back to a JSON string array when multiple
    /// paths include a comma or leading `[` so re-parsing never splits inside a path component.
    pub fn format_spec<P: AsRef<Path>>(dirs: &[P]) -> String {
        let strs: Vec<String> = dirs.iter().map(|p| p.as_ref().to_string_lossy().into_owned()).collect();
        if strs.len() > 1 && strs.iter().any(|s| s.contains(',') || s.trim_start().starts_with('[')) {
            serde_json::to_string(&strs).expect("Vec<String> serializes")
        } else {
            strs.join(",")
        }
    }

    /// Open a single `.fvfm` directory.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        Self::open_dirs(&[dir.as_ref()])
    }

    /// Open one or more comma-separated `.fvfm` directories.
    pub fn open_spec(spec: &str) -> Result<Self> {
        let dirs = Self::parse_spec(spec)?;
        Self::open_dirs(&dirs)
    }

    /// Open and validate one or more `.fvfm` directories, requiring identical `(grid_h, grid_w, channels)`.
    pub fn open_dirs<P: AsRef<Path>>(dirs: &[P]) -> Result<Self> {
        if dirs.is_empty() {
            bail_cfg!("VfmStore requires at least one directory");
        }
        let mut banks: Vec<VfmBank> = Vec::with_capacity(dirs.len());
        let mut total_count = 0usize;
        for dir in dirs {
            let bank = VfmBank::open(dir.as_ref())?;
            if let Some(first) = banks.first() {
                let (a, b) = (&first.meta, &bank.meta);
                if (a.grid_h, a.grid_w, a.channels) != (b.grid_h, b.grid_w, b.channels) {
                    bail_fmt!(
                        "VFM bank {} has shape {}×{}×{}, expected {}×{}×{} to match {}",
                        crate::paths::shown(&bank.dir),
                        b.grid_h,
                        b.grid_w,
                        b.channels,
                        a.grid_h,
                        a.grid_w,
                        a.channels,
                        crate::paths::shown(&first.dir)
                    );
                }
            }
            total_count = total_count.saturating_add(bank.meta.count);
            banks.push(bank);
        }
        let (grid_h, grid_w, channels, record_bytes) = {
            let m = &banks[0].meta;
            (m.grid_h, m.grid_w, m.channels, m.record_bytes)
        };
        let mut exact_map: HashMap<String, Option<VfmLoc>> = HashMap::with_capacity(total_count);
        let mut basename_map: HashMap<String, Option<VfmLoc>> = HashMap::with_capacity(total_count);
        for (bank_idx, bank) in banks.iter().enumerate() {
            for (slot, raw) in bank.meta.files.iter().enumerate() {
                let loc = VfmLoc { bank: bank_idx, slot };
                let norm = normalize_slashes(raw);
                insert_unique_loc(&mut exact_map, norm.clone(), loc);
                if let Some(fname) = basename_of(&norm) {
                    insert_unique_loc(&mut basename_map, fname.to_string(), loc);
                }
            }
        }
        Ok(Self { banks, grid_h, grid_w, channels, record_bytes, total_count, exact_map, basename_map })
    }

    /// Feature grid height.
    pub fn grid_h(&self) -> usize {
        self.grid_h
    }
    /// Feature grid width.
    pub fn grid_w(&self) -> usize {
        self.grid_w
    }
    /// Feature channels `C_vfm`.
    pub fn channels(&self) -> usize {
        self.channels
    }
    /// Bytes per record (`4 + grid_h * grid_w * channels`).
    pub fn record_bytes(&self) -> usize {
        self.record_bytes
    }
    /// Total records across all banks.
    pub fn len(&self) -> usize {
        self.total_count
    }
    /// Whether all banks together contain zero records.
    pub fn is_empty(&self) -> bool {
        self.total_count == 0
    }
    /// Bank directories in open order.
    pub fn dirs(&self) -> Vec<&Path> {
        self.banks.iter().map(|b| b.dir.as_path()).collect()
    }
    /// Parsed `meta.json` of each opened bank.
    pub fn banks_meta(&self) -> Vec<&VfmMeta> {
        self.banks.iter().map(|b| &b.meta).collect()
    }

    /// SHA-256 of `meta.json` and of `features.bin` of each bank in open order. They are those of the metadata that was
    /// parsed and of the file that the records come from, also when other files are in their place by now. This reads
    /// every `features.bin` completely.
    pub fn sha256(&self) -> Result<Vec<[[u8; 32]; 2]>> {
        self.banks.iter().map(|b| Ok([b.meta_sha256, b.features_sha256()?])).collect()
    }

    /// Look up an image path by exact normalized path, longest matching relative suffix, or unique basename.
    pub fn lookup_path(&self, path: &Path) -> Option<VfmLoc> {
        let norm = normalize_slashes(&path.to_string_lossy());
        self.lookup_normalized(&norm)
    }

    /// Look up an image filename or relative path string.
    pub fn lookup_name(&self, name: &str) -> Option<VfmLoc> {
        let norm = normalize_slashes(name);
        self.lookup_normalized(&norm)
    }

    fn lookup_normalized(&self, norm: &str) -> Option<VfmLoc> {
        if let Some(&entry) = self.exact_map.get(norm) {
            return entry;
        }
        // Scan all multi-segment relative suffixes from longest to shortest before falling back to basename
        // so arbitrarily deep recursive trees disambiguate colliding basenames cleanly without bypassing
        // `exact_map`/`basename_map` ambiguity masking.
        if let Some(last_slash) = norm.rfind('/') {
            for (i, _) in norm[..last_slash].match_indices('/') {
                if let Some(&entry) = self.exact_map.get(&norm[i + 1..]) {
                    return entry;
                }
            }
        }
        basename_of(norm).and_then(|fname| self.basename_map.get(fname).copied().flatten())
    }

    /// Read one raw record (`[f32_le_scale | i8_hwc_payload]`) into `buf` (`buf.len() == self.record_bytes()`),
    /// returning the validated `scale`.
    pub fn read_record_raw(&self, loc: VfmLoc, buf: &mut [u8]) -> Result<f32> {
        let bank = self
            .banks
            .get(loc.bank)
            .ok_or(DataError::OutOfRange { index: loc.bank, len: self.banks.len() })?;
        bank.read_record_raw(loc.slot, buf)
    }

    /// Read and dequantize one record into `[grid_h * grid_w * channels]` HWC `f32` values.
    pub fn read_record_f32(&self, loc: VfmLoc) -> Result<Vec<f32>> {
        let mut buf = vec![0u8; self.record_bytes];
        let scale = self.read_record_raw(loc, &mut buf)?;
        Ok(buf[4..].iter().map(|&b| (b as i8) as f32 * scale).collect())
    }

    #[cfg(test)]
    pub(crate) fn total_reads(&self) -> usize {
        self.banks.iter().map(|b| b.reads.load(Ordering::Relaxed)).sum()
    }

    #[cfg(test)]
    pub(crate) fn reset_reads(&self) {
        for b in &self.banks {
            b.reads.store(0, Ordering::Relaxed);
        }
    }
}

fn parse_dir_list<'a>(
    items: impl IntoIterator<Item = &'a str>,
    spec: &str,
    kind: &str,
) -> Result<Vec<PathBuf>> {
    items
        .into_iter()
        .map(|item| {
            let p = item.trim();
            if p.is_empty() {
                bail_cfg!("vfm_dir `{spec}` contains an empty entry in its {kind}");
            }
            Ok(PathBuf::from(p))
        })
        .collect()
}

fn insert_unique_loc(map: &mut HashMap<String, Option<VfmLoc>>, key: String, loc: VfmLoc) {
    map.entry(key)
        .and_modify(|existing| {
            if *existing != Some(loc) {
                *existing = None;
            }
        })
        .or_insert(Some(loc));
}

fn normalize_slashes(s: &str) -> String {
    let owned = if s.contains('\\') { Cow::Owned(s.replace('\\', "/")) } else { Cow::Borrowed(s) };
    let mut slice = owned.as_ref();
    while let Some(rest) = slice.strip_prefix("./") {
        slice = rest;
    }
    slice.to_string()
}

fn basename_of(norm: &str) -> Option<&str> {
    let base = norm.rsplit('/').next().unwrap_or(norm);
    (!base.is_empty()).then_some(base)
}
