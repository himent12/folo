//! Precomputed Vision Foundation Model (VFM) `.fvfm` binary feature banks and exact
//! augmentation-aligned stride-32 (`P5`) bilinear feature warping.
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

use crate::error::{DataError, Result};
use crate::warp::Affine;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Stride of FOLO's P5 representation (`H / 32 × W / 32`).
pub const VFM_P5_STRIDE: u32 = 32;

/// Parsed `meta.json` of a `.fvfm` v1 feature bank directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfmMeta {
    /// Format version (must be `1`).
    pub version: u32,
    /// Source foundation model identifier (e.g. `"vit_large_patch14_reg4_dinov2.lvd142m"`).
    pub model: String,
    /// Upstream model license (e.g. `"Apache-2.0"`).
    #[serde(default)]
    pub license: String,
    /// Feature grid height.
    pub grid_h: usize,
    /// Feature grid width.
    pub grid_w: usize,
    /// Feature channel count `C_vfm`.
    pub channels: usize,
    /// Storage dtype (must be `"i8"`).
    pub dtype: String,
    /// Memory layout per record (must be `"hwc"`).
    pub layout: String,
    /// Number of records in `features.bin` (must equal `files.len()`).
    pub count: usize,
    /// Byte length of each record (`4 + grid_h * grid_w * channels`).
    pub record_bytes: usize,
    /// Image filenames (or relative paths) indexed by record slot `0..count`.
    pub files: Vec<String>,
}

/// Location of a single image's precomputed feature grid inside a [`VfmStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VfmLoc {
    /// Index into the store's bank list.
    pub bank: usize,
    /// 0-based record slot inside that bank's `features.bin`.
    pub slot: usize,
}

/// Aligned stride-32 P5 VFM target feature map and binary validity mask for one augmented sample.
#[derive(Clone, Debug, PartialEq)]
pub struct VfmSample {
    /// Contiguous `[channels, gh, gw]` `f32` L2-normalized target features (CHW).
    pub target: Vec<f32>,
    /// Contiguous `[gh, gw]` `f32` binary validity mask (`1.0` valid, `0.0` pad or missing image).
    pub mask: Vec<f32>,
    /// Feature channels `C_vfm`.
    pub channels: usize,
    /// P5 grid height `H / 32`.
    pub gh: usize,
    /// P5 grid width `W / 32`.
    pub gw: usize,
}

struct VfmBank {
    dir: PathBuf,
    meta: VfmMeta,
    #[cfg(any(unix, windows))]
    file: File,
    #[cfg(not(any(unix, windows)))]
    file: std::sync::Mutex<File>,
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
            return Err(DataError::Format(format!(
                "VFM features.bin at {} has {} bytes on disk, expected exactly {} ({} × {})",
                crate::paths::shown(&bin_path),
                file_len,
                need_bytes,
                meta.count,
                meta.record_bytes
            )));
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            meta,
            #[cfg(any(unix, windows))]
            file,
            #[cfg(not(any(unix, windows)))]
            file: std::sync::Mutex::new(file),
        })
    }

    fn read_record_raw(&self, slot: usize, buf: &mut [u8]) -> Result<f32> {
        if slot >= self.meta.count {
            return Err(DataError::OutOfRange { index: slot, len: self.meta.count });
        }
        if buf.len() != self.meta.record_bytes {
            return Err(DataError::Config(format!(
                "VFM record buffer has {} bytes, expected {}",
                buf.len(),
                self.meta.record_bytes
            )));
        }
        let offset = (slot as u64) * (self.meta.record_bytes as u64);
        let bin_path = self.dir.join("features.bin");
        self.read_exact_at(buf, offset).map_err(|e| DataError::io(&bin_path, e))?;
        let scale = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if !(scale.is_finite() && scale > 0.0) {
            return Err(DataError::Format(format!(
                "VFM record {slot} in {} has invalid scale {scale} (must be finite and > 0)",
                crate::paths::shown(&bin_path)
            )));
        }
        Ok(scale)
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
        return Err(DataError::Format(format!(
            "{shown}: unsupported VFM version {} (expected 1)",
            meta.version
        )));
    }
    if meta.dtype != "i8" {
        return Err(DataError::Format(format!(
            "{shown}: unsupported VFM dtype `{}` (expected `i8`)",
            meta.dtype
        )));
    }
    if meta.layout != "hwc" {
        return Err(DataError::Format(format!(
            "{shown}: unsupported VFM layout `{}` (expected `hwc`)",
            meta.layout
        )));
    }
    if meta.grid_h == 0 || meta.grid_w == 0 || meta.channels == 0 {
        return Err(DataError::Format(format!(
            "{shown}: VFM dimensions ({}×{}×{}) must all be > 0",
            meta.grid_h, meta.grid_w, meta.channels
        )));
    }
    if meta.count != meta.files.len() {
        return Err(DataError::Format(format!(
            "{shown}: VFM count ({}) does not match files.len() ({})",
            meta.count,
            meta.files.len()
        )));
    }
    let payload = meta
        .grid_h
        .checked_mul(meta.grid_w)
        .and_then(|hw| hw.checked_mul(meta.channels))
        .and_then(|n| n.checked_add(4))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| DataError::Format(format!("{shown}: VFM record_bytes overflows usize")))?;
    if meta.record_bytes != payload {
        return Err(DataError::Format(format!(
            "{shown}: VFM record_bytes ({}) != 4 + {}*{}*{} ({payload})",
            meta.record_bytes, meta.grid_h, meta.grid_w, meta.channels
        )));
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
            return Err(DataError::Config("vfm_dir must not be empty".into()));
        }
        if Path::new(trimmed).is_dir() {
            return Ok(vec![PathBuf::from(trimmed)]);
        }
        if trimmed.starts_with('[')
            && let Ok(items) = serde_json::from_str::<Vec<String>>(trimmed)
        {
            if items.is_empty() {
                return Err(DataError::Config("vfm_dir must not be empty".into()));
            }
            let mut dirs = Vec::with_capacity(items.len());
            for item in items {
                let p = item.trim();
                if p.is_empty() {
                    return Err(DataError::Config(format!(
                        "vfm_dir `{spec}` contains an empty entry in its directory list"
                    )));
                }
                dirs.push(PathBuf::from(p));
            }
            return Ok(dirs);
        }
        if trimmed.contains(',') {
            let mut dirs = Vec::new();
            for part in trimmed.split(',') {
                let p = part.trim();
                if p.is_empty() {
                    return Err(DataError::Config(format!(
                        "vfm_dir `{spec}` contains an empty entry in its comma-separated directory list"
                    )));
                }
                dirs.push(PathBuf::from(p));
            }
            return Ok(dirs);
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
            return Err(DataError::Config("VfmStore requires at least one directory".into()));
        }
        let mut banks: Vec<VfmBank> = Vec::with_capacity(dirs.len());
        let mut total_count = 0usize;
        for dir in dirs {
            let bank = VfmBank::open(dir.as_ref())?;
            if let Some(first) = banks.first() {
                let (a, b) = (&first.meta, &bank.meta);
                if (a.grid_h, a.grid_w, a.channels) != (b.grid_h, b.grid_w, b.channels) {
                    return Err(DataError::Format(format!(
                        "VFM bank {} has shape {}×{}×{}, expected {}×{}×{} to match {}",
                        crate::paths::shown(&bank.dir),
                        b.grid_h,
                        b.grid_w,
                        b.channels,
                        a.grid_h,
                        a.grid_w,
                        a.channels,
                        crate::paths::shown(&first.dir)
                    )));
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
                exact_map
                    .entry(norm.clone())
                    .and_modify(|existing| {
                        if *existing != Some(loc) {
                            *existing = None;
                        }
                    })
                    .or_insert(Some(loc));
                if let Some(fname) = basename_of(&norm) {
                    basename_map
                        .entry(fname.to_string())
                        .and_modify(|existing| {
                            if *existing != Some(loc) {
                                *existing = None;
                            }
                        })
                        .or_insert(Some(loc));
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

/// One donor image tile placed on a pre-affine canvas (`LetterboxTile` or `mosaic_plane_rect`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct VfmTile {
    /// Dataset index of this donor image.
    pub dataset_index: usize,
    /// Visible rectangle `[x1a, y1a, x2a, y2a]` on the plane.
    pub dst: [i64; 4],
    /// Top-left source pixel `[x1b, y1b]` in the fitted donor image corresponding to `(x1a, y1a)`.
    pub src: [i64; 2],
    /// Full `[width, height]` of the fitted donor image (represents normalized `[0, 1]^2`).
    pub img_size: [u32; 2],
}

/// One object crop pasted by `copy_paste`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PasteOp {
    /// Source crop `[sx0, sy0, sx1, sy1]` in the donor image.
    pub src: [u32; 4],
    /// Destination rect `[dx0, dy0, dx1, dy1]` in the canvas.
    pub dst: [u32; 4],
}

/// Store + dataset-index lookup passed into `TrainTransform` when VFM distillation is enabled.
#[derive(Clone, Copy)]
pub(crate) struct VfmContext<'a> {
    pub store: &'a VfmStore,
    pub lookup: &'a dyn Fn(usize) -> Option<VfmLoc>,
}

thread_local! {
    static VFM_SCRATCH: RefCell<(Vec<u8>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Validate that `size` has stride-32 P5 grid dimensions (`>= 32` and divisible by 32).
pub(crate) fn check_vfm_output_size([ow, oh]: [u32; 2]) -> Result<(usize, usize)> {
    if ow < VFM_P5_STRIDE
        || oh < VFM_P5_STRIDE
        || !ow.is_multiple_of(VFM_P5_STRIDE)
        || !oh.is_multiple_of(VFM_P5_STRIDE)
    {
        return Err(DataError::Config(format!(
            "VFM feature distillation requires output dimensions to be multiples of {VFM_P5_STRIDE} (>= {VFM_P5_STRIDE}), got {ow}x{oh}"
        )));
    }
    Ok(((ow / VFM_P5_STRIDE) as usize, (oh / VFM_P5_STRIDE) as usize))
}

#[inline]
fn sample_bilinear_l2_hwc(
    q: &[u8],
    scale: f32,
    [grid_h, grid_w, channels]: [usize; 3],
    [u, v]: [f64; 2],
    tmp: &mut [f32],
    out_target: &mut [f32],
    (hw, cell_idx): (usize, usize),
) {
    let fx = (u * grid_w as f64 - 0.5).clamp(0.0, (grid_w - 1) as f64);
    let fy = (v * grid_h as f64 - 0.5).clamp(0.0, (grid_h - 1) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(grid_w - 1);
    let y1 = (y0 + 1).min(grid_h - 1);
    let wx = (fx - x0 as f64) as f32;
    let wy = (fy - y0 as f64) as f32;
    let (w00, w01, w10, w11) =
        ((1.0 - wy) * (1.0 - wx) * scale, (1.0 - wy) * wx * scale, wy * (1.0 - wx) * scale, wy * wx * scale);
    let s00 = &q[(y0 * grid_w + x0) * channels..][..channels];
    let s01 = &q[(y0 * grid_w + x1) * channels..][..channels];
    let s10 = &q[(y1 * grid_w + x0) * channels..][..channels];
    let s11 = &q[(y1 * grid_w + x1) * channels..][..channels];

    let mut norm_sq = 0.0f32;
    for (ch, slot) in tmp.iter_mut().enumerate().take(channels) {
        let val = w00 * (s00[ch] as i8 as f32)
            + w01 * (s01[ch] as i8 as f32)
            + w10 * (s10[ch] as i8 as f32)
            + w11 * (s11[ch] as i8 as f32);
        *slot = val;
        norm_sq += val * val;
    }
    let inv_norm = 1.0 / norm_sq.sqrt().max(1e-6);
    for (ch, &val) in tmp[..channels].iter().enumerate() {
        out_target[ch * hw + cell_idx] = val * inv_norm;
    }
}

/// Bilinearly warp precomputed VFM features from `tiles` through affine `m` (and optional flips)
/// onto the stride-32 P5 grid of `out_size = [ow, oh]`.
pub(crate) fn warp_vfm_from_tiles(
    ctx: &VfmContext<'_>,
    tiles: &[VfmTile],
    m: &Affine,
    out_size: [u32; 2],
    flip_ud: bool,
    flip_lr: bool,
) -> Result<VfmSample> {
    let (gw, gh) = check_vfm_output_size(out_size)?;
    let hw = gh * gw;
    let c = ctx.store.channels();
    let mut target = vec![0.0f32; c * hw];
    let mut mask = vec![0.0f32; hw];
    let Some(inv) = m.inverse() else {
        return Ok(VfmSample { target, mask, channels: c, gh, gw });
    };

    // Map each output P5 cell center back through inv(m) into its owning donor tile and normalized (u, v).
    debug_assert!(tiles.len() <= 4);
    let mut hits: Vec<Option<(u8, f64, f64)>> = vec![None; hw];
    let mut tile_used = [false; 4];
    for gy in 0..gh {
        let src_gy = if flip_ud { gh - 1 - gy } else { gy };
        let cy = (src_gy as f64 + 0.5) * f64::from(VFM_P5_STRIDE);
        for gx in 0..gw {
            let src_gx = if flip_lr { gw - 1 - gx } else { gx };
            let cx = (src_gx as f64 + 0.5) * f64::from(VFM_P5_STRIDE);
            let (px, py) = inv.apply(cx, cy);
            for (ti, tile) in tiles.iter().enumerate() {
                if px >= tile.dst[0] as f64
                    && px < tile.dst[2] as f64
                    && py >= tile.dst[1] as f64
                    && py < tile.dst[3] as f64
                    && tile.img_size[0] > 0
                    && tile.img_size[1] > 0
                {
                    let sx = px - tile.dst[0] as f64 + tile.src[0] as f64;
                    let sy = py - tile.dst[1] as f64 + tile.src[1] as f64;
                    let u = (sx / tile.img_size[0] as f64).clamp(0.0, 1.0);
                    let v = (sy / tile.img_size[1] as f64).clamp(0.0, 1.0);
                    hits[gy * gw + gx] = Some((ti as u8, u, v));
                    tile_used[ti] = true;
                    break;
                }
            }
        }
    }

    let (grid_h, grid_w, rec_bytes) = (ctx.store.grid_h(), ctx.store.grid_w(), ctx.store.record_bytes());
    VFM_SCRATCH.with(|cell| -> Result<()> {
        let mut scratch = cell.borrow_mut();
        let (rec_buf, tmp) = &mut *scratch;
        if rec_buf.len() != rec_bytes {
            rec_buf.resize(rec_bytes, 0);
        }
        if tmp.len() < c {
            tmp.resize(c, 0.0);
        }
        let mut last_loc: Option<VfmLoc> = None;
        let mut last_scale = 0.0f32;
        for (ti, tile) in tiles.iter().enumerate() {
            if !tile_used[ti] {
                continue;
            }
            let Some(loc) = (ctx.lookup)(tile.dataset_index) else {
                continue;
            };
            if last_loc != Some(loc) {
                last_scale = ctx.store.read_record_raw(loc, rec_buf)?;
                last_loc = Some(loc);
            }
            let q = &rec_buf[4..];
            for (p, hit) in hits.iter().enumerate() {
                if let Some((hti, u, v)) = *hit
                    && hti as usize == ti
                {
                    sample_bilinear_l2_hwc(
                        q,
                        last_scale,
                        [grid_h, grid_w, c],
                        [u, v],
                        tmp,
                        &mut target,
                        (hw, p),
                    );
                    mask[p] = 1.0;
                }
            }
        }
        Ok(())
    })?;

    Ok(VfmSample { target, mask, channels: c, gh, gw })
}

/// Update `dst` P5 VFM cells overwritten by `copy_paste` crops from `donor_index`.
pub(crate) fn apply_copy_paste_vfm(
    ctx: &VfmContext<'_>,
    dst: &mut VfmSample,
    donor_index: usize,
    donor_size: [u32; 2],
    pastes: &[PasteOp],
) -> Result<()> {
    if pastes.is_empty() || donor_size[0] == 0 || donor_size[1] == 0 {
        return Ok(());
    }
    let (gh, gw, c) = (dst.gh, dst.gw, dst.channels);
    let hw = gh * gw;
    let mut cell_uv: Vec<(usize, f64, f64)> = Vec::new();
    for gy in 0..gh {
        let cy = (gy as f64 + 0.5) * f64::from(VFM_P5_STRIDE);
        for gx in 0..gw {
            let cx = (gx as f64 + 0.5) * f64::from(VFM_P5_STRIDE);
            if let Some(op) = pastes.iter().rev().find(|op| {
                cx >= op.dst[0] as f64
                    && cx < op.dst[2] as f64
                    && cy >= op.dst[1] as f64
                    && cy < op.dst[3] as f64
            }) {
                let dw = (op.dst[2] - op.dst[0]) as f64;
                let dh = (op.dst[3] - op.dst[1]) as f64;
                let sx = op.src[0] as f64 + (cx - op.dst[0] as f64) * (op.src[2] - op.src[0]) as f64 / dw;
                let sy = op.src[1] as f64 + (cy - op.dst[1] as f64) * (op.src[3] - op.src[1]) as f64 / dh;
                let u = (sx / donor_size[0] as f64).clamp(0.0, 1.0);
                let v = (sy / donor_size[1] as f64).clamp(0.0, 1.0);
                cell_uv.push((gy * gw + gx, u, v));
            }
        }
    }
    if cell_uv.is_empty() {
        return Ok(());
    }
    let Some(loc) = (ctx.lookup)(donor_index) else {
        for &(p, _, _) in &cell_uv {
            for ch in 0..c {
                dst.target[ch * hw + p] = 0.0;
            }
            dst.mask[p] = 0.0;
        }
        return Ok(());
    };
    let (grid_h, grid_w, rec_bytes) = (ctx.store.grid_h(), ctx.store.grid_w(), ctx.store.record_bytes());
    VFM_SCRATCH.with(|cell| -> Result<()> {
        let mut scratch = cell.borrow_mut();
        let (rec_buf, tmp) = &mut *scratch;
        if rec_buf.len() != rec_bytes {
            rec_buf.resize(rec_bytes, 0);
        }
        if tmp.len() < c {
            tmp.resize(c, 0.0);
        }
        let scale = ctx.store.read_record_raw(loc, rec_buf)?;
        let q = &rec_buf[4..];
        for &(p, u, v) in &cell_uv {
            sample_bilinear_l2_hwc(q, scale, [grid_h, grid_w, c], [u, v], tmp, &mut dst.target, (hw, p));
            dst.mask[p] = 1.0;
        }
        Ok(())
    })
}

/// Blend two aligned P5 VFM samples under mixup (`lam = wa / 256.0`), L2-normalizing valid cells.
pub(crate) fn blend_mixup_vfm(a: &mut VfmSample, b: &VfmSample, wa: u32) {
    debug_assert_eq!((a.channels, a.gh, a.gw), (b.channels, b.gh, b.gw));
    let (c, hw) = (a.channels, a.gh * a.gw);
    let lam = wa as f32 / 256.0;
    let lam_b = 1.0 - lam;
    VFM_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let tmp = &mut scratch.1;
        if tmp.len() < c {
            tmp.resize(c, 0.0);
        }
        for p in 0..hw {
            match (a.mask[p] > 0.0, b.mask[p] > 0.0) {
                (true, true) => {
                    let mut norm_sq = 0.0f32;
                    for (ch, slot) in tmp.iter_mut().enumerate().take(c) {
                        let off = ch * hw + p;
                        let val = lam * a.target[off] + lam_b * b.target[off];
                        *slot = val;
                        norm_sq += val * val;
                    }
                    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
                    for (ch, &val) in tmp[..c].iter().enumerate() {
                        a.target[ch * hw + p] = val * inv;
                    }
                    a.mask[p] = 1.0;
                }
                (true, false) => {}
                (false, true) => {
                    for ch in 0..c {
                        let off = ch * hw + p;
                        a.target[off] = b.target[off];
                    }
                    a.mask[p] = 1.0;
                }
                (false, false) => {}
            }
        }
    });
}

/// Flip an aligned P5 VFM sample vertically and/or horizontally in place.
pub(crate) fn flip_vfm_in_place(vfm: &mut VfmSample, flip_ud: bool, flip_lr: bool) {
    let (c, gh, gw) = (vfm.channels, vfm.gh, vfm.gw);
    let hw = gh * gw;
    if flip_ud {
        for ch in 0..c {
            let plane = &mut vfm.target[ch * hw..(ch + 1) * hw];
            for gy in 0..gh / 2 {
                let (top, bot) = plane.split_at_mut((gh - 1 - gy) * gw);
                top[gy * gw..(gy + 1) * gw].swap_with_slice(&mut bot[..gw]);
            }
        }
        for gy in 0..gh / 2 {
            let (top, bot) = vfm.mask.split_at_mut((gh - 1 - gy) * gw);
            top[gy * gw..(gy + 1) * gw].swap_with_slice(&mut bot[..gw]);
        }
    }
    if flip_lr {
        for ch in 0..c {
            let plane = &mut vfm.target[ch * hw..(ch + 1) * hw];
            for row in plane.chunks_exact_mut(gw) {
                row.reverse();
            }
        }
        for row in vfm.mask.chunks_exact_mut(gw) {
            row.reverse();
        }
    }
}

/// Collated batch VFM buffers: `(vfm_target, vfm_mask, vfm_shape)`.
pub(crate) type CollatedVfm = (Option<Vec<f32>>, Option<Vec<f32>>, Option<[usize; 4]>);

/// Collate per-sample VFM feature maps into contiguous `[B, C_vfm, gh, gw]` and `[B, 1, gh, gw]` buffers.
pub(crate) fn collate_vfm(samples: &[Option<VfmSample>]) -> CollatedVfm {
    let Some(first) = samples.first().and_then(Option::as_ref) else {
        return (None, None, None);
    };
    let (n, c, gh, gw) = (samples.len(), first.channels, first.gh, first.gw);
    let mut target = Vec::with_capacity(n * c * gh * gw);
    let mut mask = Vec::with_capacity(n * gh * gw);
    for s in samples {
        let v = s.as_ref().expect("all samples in a VFM-enabled batch carry VfmSample");
        debug_assert_eq!((v.channels, v.gh, v.gw), (c, gh, gw));
        target.extend_from_slice(&v.target);
        mask.extend_from_slice(&v.mask);
    }
    (Some(target), Some(mask), Some([n, c, gh, gw]))
}
