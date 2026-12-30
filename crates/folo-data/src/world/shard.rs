//! `.fep` v1 binary episode shard format: streaming writer ([`FepWriter`]) and O(1) random-access reader ([`FepShard`]).

use crate::error::{DataError, Result, read_guarded};
use crate::image::{Image, ImageFormat, decode, encode};
use crate::world::digest::{FNV_OFFSET_BASIS, fnv1a_parts, fnv1a_update, write_hashed};
use crate::world::manifest::FrameCodec;
use crate::world::types::DoneFlag;
use crate::world::{bail_cfg, bail_fmt, checked_rgb_bytes};
use rayon::prelude::*;
use std::borrow::Cow;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

/// 8-byte magic header for finalized `.fep` v1 shards.
pub const FEP_MAGIC: [u8; 8] = *b"FOLOEP01";
/// Provisional magic written before [`FepWriter::finish`] finalizes the shard; rejected by [`FepShard`].
const FEP_PROVISIONAL_MAGIC: [u8; 8] = *b"FOLOWIP0";
/// Supported `.fep` format version.
pub const FEP_VERSION: u32 = 1;
/// Fixed header size in bytes (8-byte aligned).
pub const FEP_HEADER_SIZE: usize = 64;
/// Fixed size of each trailing [`EpisodeIndexEntry`] in bytes.
pub const FEP_INDEX_ENTRY_SIZE: usize = 32;

const FLAG_HAS_REWARDS: u32 = 1 << 0;
const FLAG_HAS_DONES: u32 = 1 << 1;
const FLAG_CONTINUOUS: u32 = 1 << 2;

fn ferr(msg: impl Into<String>) -> DataError {
    DataError::Format(msg.into())
}

fn cerr(msg: impl Into<String>) -> DataError {
    DataError::Config(msg.into())
}

#[inline]
fn align_up(v: usize, align: usize, cfg: bool) -> Result<usize> {
    let mask = align - 1;
    v.checked_add(mask).map(|x| x & !mask).ok_or_else(|| {
        if cfg { cerr("episode header size overflow") } else { ferr("episode alignment overflow") }
    })
}

#[inline]
fn to_u32(v: usize, msg: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| cerr(msg))
}

#[inline]
fn to_usize(v: u64, msg: &str) -> Result<usize> {
    usize::try_from(v).map_err(|_| ferr(msg))
}

#[inline]
fn add_u(a: usize, b: usize, msg: &str) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| ferr(msg))
}

#[inline]
fn mul_u(a: usize, b: usize, msg: &str) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| ferr(msg))
}

crate::data_structs! {
    /// Parsed 64-byte `.fep` shard header.
    @plain Clone, Copy, Debug, PartialEq FepHeader {
        pub version: u32 => "Format version (`1`).",
        pub has_rewards: bool => "Whether episodes store per-step scalar rewards.",
        pub has_dones: bool => "Whether episodes store per-step [`DoneFlag`] bytes.",
        pub continuous_actions: bool => "Whether actions are continuous (`true`) or discrete (`false`).",
        pub codec: FrameCodec => "Frame encoding codec.",
        pub action_dim: u32 => "Discrete action count or continuous action dimension.",
        pub width: u32 => "Nominal frame width in pixels.",
        pub height: u32 => "Nominal frame height in pixels.",
        pub fps: f32 => "Nominal frames per second.",
        pub episode_count: u32 => "Number of episodes stored in this shard.",
        pub index_offset: u64 => "Byte offset of the trailing `EpisodeIndex` table.",
        pub payload_hash: u64 => "64-bit FNV-1a digest of `[64..EOF]` (payload blocks and trailing `EpisodeIndex`).",
    }
}

impl FepHeader {
    /// Creates a header template for a dataset split's `.fep` shards.
    pub(crate) fn for_dataset(
        space: &crate::world::types::ActionSpace,
        codec: FrameCodec,
        resolution: [u32; 2],
        fps: f32,
        has_rewards: bool,
        has_dones: bool,
    ) -> Self {
        Self {
            version: FEP_VERSION,
            has_rewards,
            has_dones,
            continuous_actions: space.is_continuous(),
            codec,
            action_dim: space.size() as u32,
            width: resolution[0],
            height: resolution[1],
            fps,
            episode_count: 0,
            index_offset: FEP_HEADER_SIZE as u64,
            payload_hash: 0,
        }
    }

    /// Creates a header template from a [`crate::world::manifest::WorldManifest`] and target `codec`.
    pub(crate) fn for_manifest(m: &crate::world::manifest::WorldManifest, codec: FrameCodec) -> Self {
        Self::for_dataset(&m.action_space, codec, m.resolution, m.fps, m.has_rewards, m.has_dones)
    }

    /// Encodes the header into 64 little-endian bytes.
    pub fn to_bytes(&self) -> [u8; FEP_HEADER_SIZE] {
        let mut buf = [0u8; FEP_HEADER_SIZE];
        let flags = (u32::from(self.has_rewards) * FLAG_HAS_REWARDS)
            | (u32::from(self.has_dones) * FLAG_HAS_DONES)
            | (u32::from(self.continuous_actions) * FLAG_CONTINUOUS);
        buf[0..8].copy_from_slice(&FEP_MAGIC);
        for (i, v) in [
            self.version,
            flags,
            self.codec.to_u32(),
            self.action_dim,
            self.width,
            self.height,
            self.fps.to_bits(),
            self.episode_count,
        ]
        .into_iter()
        .enumerate()
        {
            buf[8 + i * 4..12 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        buf[40..48].copy_from_slice(&self.index_offset.to_le_bytes());
        buf[48..56].copy_from_slice(&self.payload_hash.to_le_bytes());
        buf
    }

    fn params_valid(&self) -> bool {
        self.action_dim > 0 && self.width > 0 && self.height > 0 && self.fps.is_finite() && self.fps > 0.0
    }

    /// Parses a 64-byte `.fep` header using alignment-safe `from_le_bytes`.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() < FEP_HEADER_SIZE {
            bail_fmt!("truncated .fep header: {} bytes (need {FEP_HEADER_SIZE})", buf.len());
        }
        if buf[0..8] != FEP_MAGIC {
            bail_fmt!("invalid .fep magic (expected FOLOEP01)");
        }
        let version = read_u32(buf, 8)?;
        if version != FEP_VERSION {
            bail_fmt!("unsupported .fep version {version} (expected {FEP_VERSION})");
        }
        let flags = read_u32(buf, 12)?;
        let unknown = flags & !(FLAG_HAS_REWARDS | FLAG_HAS_DONES | FLAG_CONTINUOUS);
        if unknown != 0 {
            bail_fmt!("unknown .fep header flags 0x{unknown:x}");
        }
        let codec_raw = read_u32(buf, 16)?;
        let codec = FrameCodec::from_u32(codec_raw)
            .ok_or_else(|| ferr(format!("unknown .fep codec id {codec_raw}")))?;
        let header = FepHeader {
            version,
            has_rewards: (flags & FLAG_HAS_REWARDS) != 0,
            has_dones: (flags & FLAG_HAS_DONES) != 0,
            continuous_actions: (flags & FLAG_CONTINUOUS) != 0,
            codec,
            action_dim: read_u32(buf, 20)?,
            width: read_u32(buf, 24)?,
            height: read_u32(buf, 28)?,
            fps: f32::from_bits(read_u32(buf, 32)?),
            episode_count: read_u32(buf, 36)?,
            index_offset: read_u64(buf, 40)?,
            payload_hash: read_u64(buf, 48)?,
        };
        if !header.params_valid() {
            bail_fmt!(
                "invalid .fep header parameters: action_dim={}, size={}x{}, fps={}",
                header.action_dim,
                header.width,
                header.height,
                header.fps
            );
        }
        if header.index_offset < FEP_HEADER_SIZE as u64 || !header.index_offset.is_multiple_of(8) {
            bail_fmt!("invalid .fep index_offset {}", header.index_offset);
        }
        Ok(header)
    }
}

crate::data_structs! {
    /// One 32-byte entry in the trailing `.fep` episode index table.
    @plain Clone, Copy, Debug, PartialEq, Eq EpisodeIndexEntry {
        pub offset: u64 => "Byte offset of the episode payload block from the start of the shard.",
        pub length: u64 => "Byte length of the episode payload block.",
        pub num_frames: u32 => "Number of frames `N` in this episode (`N >= 2`).",
        pub width: u32 => "Episode frame width in pixels.",
        pub height: u32 => "Episode frame height in pixels.",
    }
}

impl EpisodeIndexEntry {
    fn to_bytes(self) -> [u8; FEP_INDEX_ENTRY_SIZE] {
        let mut buf = [0u8; FEP_INDEX_ENTRY_SIZE];
        buf[0..8].copy_from_slice(&self.offset.to_le_bytes());
        buf[8..16].copy_from_slice(&self.length.to_le_bytes());
        buf[16..20].copy_from_slice(&self.num_frames.to_le_bytes());
        buf[20..24].copy_from_slice(&self.width.to_le_bytes());
        buf[24..28].copy_from_slice(&self.height.to_le_bytes());
        buf
    }

    /// Parses one 32-byte trailing [`EpisodeIndexEntry`] from little-endian bytes.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        Ok(EpisodeIndexEntry {
            offset: read_u64(buf, 0)?,
            length: read_u64(buf, 8)?,
            num_frames: read_u32(buf, 16)?,
            width: read_u32(buf, 20)?,
            height: read_u32(buf, 24)?,
        })
    }
}

crate::data_structs! {
    /// In-memory episode payload ready to be written into a `.fep` shard.
    @plain Clone, Debug EpisodeWrite<'a> {
        pub id: &'a str => "Unique episode identifier.",
        pub width: u32 => "Frame width in pixels.",
        pub height: u32 => "Frame height in pixels.",
        pub frames: &'a [Vec<u8>] => "Encoded frame byte slices (length `N >= 2`; for [`FrameCodec::RawRgb24`], each must be `width * height * 3`).",
        pub actions_discrete: &'a [u32] => "Discrete actions (`N - 1` values) when `!header.continuous_actions`.",
        pub actions_continuous: &'a [f32] => "Continuous actions (`(N - 1) * action_dim` values) when `header.continuous_actions`.",
        pub rewards: Option<&'a [f32]> => "Optional scalar rewards (`N - 1` values when `header.has_rewards`).",
        pub dones: Option<&'a [DoneFlag]> => "Optional done flags (`N - 1` values when `header.has_dones`).",
        pub meta_json: Option<&'a str> => "Optional UTF-8 JSON episode metadata.",
    }
}

/// Encodes an [`Image`] according to `codec` (using `jpeg_quality` for [`FrameCodec::Jpeg`]).
pub fn encode_frame(img: &Image, codec: FrameCodec, jpeg_quality: u8) -> Result<Vec<u8>> {
    match codec {
        FrameCodec::RawRgb24 => Ok(img.data.clone()),
        FrameCodec::Png => encode(img, ImageFormat::Png),
        FrameCodec::Jpeg => encode(img, ImageFormat::Jpeg(jpeg_quality)),
    }
}

/// [`encode_frame`] for an image that is no longer needed.
pub(crate) fn encode_owned_frame(img: Image, codec: FrameCodec, jpeg_quality: u8) -> Result<Vec<u8>> {
    match codec {
        FrameCodec::RawRgb24 => Ok(img.data),
        _ => encode_frame(&img, codec, jpeg_quality),
    }
}

/// `(0..n).map(f)`, a few in parallel at a time: frames are large, so few should follow one that fails. The error, if
/// any, is the first one in order.
pub(crate) fn try_map_frames<T: Send>(
    n: usize,
    f: impl Fn(usize) -> Result<T> + Send + Sync,
) -> Result<Vec<T>> {
    if crate::par::is_serial() {
        return (0..n).map(f).collect();
    }
    let ahead = 2 * rayon::current_num_threads();
    let mut out = Vec::with_capacity(n);
    for from in (0..n).step_by(ahead) {
        let batch: Vec<_> = (from..n.min(from + ahead)).into_par_iter().map(&f).collect();
        for frame in batch {
            out.push(frame?);
        }
    }
    Ok(out)
}

// Check shard dimensions without allocating an Image for callers that can borrow the payload.
pub(super) fn validate_raw_frame(bytes: &[u8], width: u32, height: u32) -> Result<(), String> {
    let expected =
        checked_rgb_bytes(width, height).ok_or_else(|| "raw frame dimensions overflow".to_string())?;
    if bytes.len() != expected {
        return Err(format!(
            "raw rgb24 frame has {} bytes, expected {expected} ({width}x{height}x3)",
            bytes.len()
        ));
    }
    Ok(())
}

/// Decodes frame bytes according to `codec` and validates the declared codec signature and `(width, height)`.
pub fn decode_frame_bytes(bytes: &[u8], codec: FrameCodec, width: u32, height: u32) -> Result<Image> {
    let (magic, label): (&[u8], &str) = match codec {
        FrameCodec::RawRgb24 => {
            validate_raw_frame(bytes, width, height).map_err(DataError::Format)?;
            return Ok(Image { width, height, data: bytes.to_vec() });
        }
        FrameCodec::Png => (&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A], "PNG"),
        FrameCodec::Jpeg => (&[0xFF, 0xD8], "JPEG"),
    };
    if !bytes.starts_with(magic) {
        bail_fmt!("frame bytes do not match declared {label} codec");
    }
    let img = decode(bytes)?;
    if img.width != width || img.height != height {
        bail_fmt!("decoded {label} frame is {}x{}, expected {width}x{height}", img.width, img.height);
    }
    Ok(img)
}

/// Streaming writer for `.fep` v1 binary shards.
pub struct FepWriter<W: Write + Seek> {
    out: W,
    header: FepHeader,
    index: Vec<EpisodeIndexEntry>,
    cursor: u64,
    payload_hash: u64,
    failed: bool,
}

impl FepWriter<BufWriter<std::fs::File>> {
    /// Creates a new `.fep` file at `path`.
    pub fn create(path: &Path, header: FepHeader) -> Result<Self> {
        let file = std::fs::File::create(path).map_err(|e| DataError::io(path, e))?;
        Self::new(BufWriter::new(file), header)
    }
}

impl<W: Write + Seek> FepWriter<W> {
    /// Starts writing a `.fep` shard into `out`, reserving the 64-byte header.
    pub fn new(mut out: W, mut header: FepHeader) -> Result<Self> {
        header.version = FEP_VERSION;
        header.episode_count = 0;
        header.index_offset = FEP_HEADER_SIZE as u64;
        header.payload_hash = FNV_OFFSET_BASIS;
        if !header.params_valid() {
            return Err(cerr("invalid FepHeader parameters"));
        }
        let mut provisional = header.to_bytes();
        provisional[0..8].copy_from_slice(&FEP_PROVISIONAL_MAGIC);
        out.write_all(&provisional).map_err(|e| DataError::io("fep header", e))?;
        Ok(FepWriter {
            out,
            header,
            index: Vec::new(),
            cursor: FEP_HEADER_SIZE as u64,
            payload_hash: FNV_OFFSET_BASIS,
            failed: false,
        })
    }

    /// Bytes written to the shard so far (excluding the trailing index table).
    pub fn bytes_written(&self) -> u64 {
        self.cursor
    }

    /// Number of episodes written so far.
    pub fn episode_count(&self) -> usize {
        self.index.len()
    }

    fn write_payload(&mut self, parts: &[&[u8]]) -> Result<()> {
        let end = parts
            .iter()
            .try_fold(self.cursor, |at, p| at.checked_add(p.len() as u64))
            .ok_or_else(|| cerr("fep shard size overflow"))?;
        match write_hashed(&mut self.out, self.payload_hash, parts) {
            Ok(hash) => (self.payload_hash, self.cursor) = (hash, end),
            Err(e) => {
                self.failed = true;
                return Err(DataError::io("fep payload", e));
            }
        }
        Ok(())
    }

    /// Appends one episode to the shard.
    pub fn write_episode(&mut self, ep: &EpisodeWrite<'_>) -> Result<()> {
        self.write_episode_frames(ep, ep.frames)
    }

    /// [`Self::write_episode`] with `frames` instead of the episode's own.
    fn write_episode_frames(&mut self, ep: &EpisodeWrite<'_>, frames: &[impl AsRef<[u8]>]) -> Result<()> {
        let frames: Vec<&[u8]> = frames.iter().map(AsRef::as_ref).collect();
        if self.failed {
            bail_fmt!("FepWriter is poisoned after a prior I/O failure");
        }
        let n = frames.len();
        if n < 2 {
            bail_cfg!("episode {:?} needs at least 2 frames, got {n}", ep.id);
        }
        let n_u32 = to_u32(n, "episode frame count exceeds u32::MAX")?;
        if ep.width == 0 || ep.height == 0 {
            bail_cfg!("episode {:?} has zero resolution", ep.id);
        }
        let transitions = n - 1;
        let check_len = |kind: &str, got: usize, need: usize| -> Result<()> {
            if got != need {
                bail_cfg!("episode {:?}: expected {need} {kind}, got {got}", ep.id);
            }
            Ok(())
        };
        if self.header.continuous_actions {
            let need = transitions
                .checked_mul(self.header.action_dim as usize)
                .ok_or_else(|| cerr("episode continuous action count overflow"))?;
            check_len("continuous action floats", ep.actions_continuous.len(), need)?;
        } else {
            check_len("discrete actions", ep.actions_discrete.len(), transitions)?;
        }
        if self.header.has_rewards {
            let r = ep.rewards.ok_or_else(|| cerr(format!("episode {:?} missing rewards", ep.id)))?;
            check_len("rewards", r.len(), transitions)?;
        }
        if self.header.has_dones {
            let d = ep.dones.ok_or_else(|| cerr(format!("episode {:?} missing dones", ep.id)))?;
            check_len("dones", d.len(), transitions)?;
        }
        if self.header.codec == FrameCodec::RawRgb24 {
            let expected = checked_rgb_bytes(ep.width, ep.height)
                .ok_or_else(|| cerr("raw frame dimensions overflow"))?;
            if let Some((fi, f)) = frames.iter().enumerate().find(|(_, f)| f.len() != expected) {
                bail_cfg!("episode {:?} frame {fi} has {} bytes, expected {expected}", ep.id, f.len());
            }
        }

        let start_offset = self.cursor;
        debug_assert_eq!(start_offset % 8, 0);
        let (id_bytes, meta_bytes) = (ep.id.as_bytes(), ep.meta_json.unwrap_or("").as_bytes());
        let id_len = to_u32(id_bytes.len(), "episode id exceeds u32::MAX")?;
        let meta_len = to_u32(meta_bytes.len(), "episode meta_json exceeds u32::MAX")?;
        let mut head = Vec::with_capacity(
            32usize
                .saturating_add(id_bytes.len())
                .saturating_add(meta_bytes.len())
                .saturating_add(n.saturating_mul(12))
                .saturating_add(transitions.saturating_mul(16)),
        );
        push_u32s(&mut head, [n_u32, n_u32 - 1, id_len, meta_len]);
        head.extend_from_slice(id_bytes);
        head.extend_from_slice(meta_bytes);
        head.resize(align_up(head.len(), 4, true)?, 0);

        let mut frame_off = 0u64;
        for f in &frames {
            head.extend_from_slice(&frame_off.to_le_bytes());
            frame_off = frame_off
                .checked_add(f.len() as u64)
                .ok_or_else(|| cerr("episode frame offsets overflow u64"))?;
        }
        for f in &frames {
            head.extend_from_slice(&to_u32(f.len(), "single frame exceeds u32::MAX bytes")?.to_le_bytes());
        }
        if self.header.continuous_actions {
            push_u32s(&mut head, ep.actions_continuous.iter().map(|v| v.to_bits()));
        } else {
            push_u32s(&mut head, ep.actions_discrete.iter().copied());
        }
        if self.header.has_rewards
            && let Some(rewards) = ep.rewards
        {
            push_u32s(&mut head, rewards.iter().map(|v| v.to_bits()));
        }
        if self.header.has_dones
            && let Some(dones) = ep.dones
        {
            head.extend(dones.iter().map(|d| d.as_u8()));
        }
        head.resize(align_up(head.len(), 8, true)?, 0);

        // `head` is a multiple of 8 bytes long.
        let trail_pad = (frame_off.wrapping_neg() % 8) as usize;
        let mut parts = Vec::with_capacity(n + 2);
        parts.push(head.as_slice());
        parts.extend(frames);
        parts.push(&[0u8; 8][..trail_pad]);
        self.write_payload(&parts)?;
        self.index.push(EpisodeIndexEntry {
            offset: start_offset,
            length: self.cursor - start_offset,
            num_frames: n_u32,
            width: ep.width,
            height: ep.height,
        });
        Ok(())
    }

    /// Writes the trailing `EpisodeIndex`, updates the 64-byte header with final magic and digest, and flushes.
    pub fn finish(mut self) -> Result<FepHeader> {
        if self.failed {
            return Err(ferr("cannot finalize FepWriter after a prior I/O failure"));
        }
        let index_offset = self.cursor;
        debug_assert_eq!(index_offset % 8, 0);
        for entry in &self.index {
            let bytes = entry.to_bytes();
            self.out.write_all(&bytes).map_err(|e| DataError::io("fep index", e))?;
            self.payload_hash = fnv1a_update(self.payload_hash, &bytes);
        }
        self.header.episode_count = to_u32(self.index.len(), "too many episodes in shard")?;
        self.header.index_offset = index_offset;
        self.header.payload_hash = self.payload_hash;
        self.out.seek(SeekFrom::Start(0)).map_err(|e| DataError::io("fep header seek", e))?;
        self.out.write_all(&self.header.to_bytes()).map_err(|e| DataError::io("fep header write", e))?;
        self.out.flush().map_err(|e| DataError::io("fep flush", e))?;
        Ok(self.header)
    }
}

/// Parsed offsets inside one episode block of a [`FepShard`].
#[derive(Clone, Debug)]
pub struct ParsedEpisodeBlock<'a> {
    /// Episode ID string.
    pub id: &'a str,
    /// Optional UTF-8 JSON metadata string (empty if omitted).
    pub meta_json: &'a str,
    /// Number of frames `N >= 2`.
    pub num_frames: usize,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    frame_offsets_pos: usize,
    frame_lengths_pos: usize,
    actions_pos: usize,
    rewards_pos: Option<usize>,
    dones_pos: Option<usize>,
    frame_blob_pos: usize,
    block: &'a [u8],
    header: FepHeader,
}

impl<'a> ParsedEpisodeBlock<'a> {
    /// Returns the raw byte slice of frame `frame_idx` (zero-copy into the shard buffer).
    pub fn frame_bytes(&self, frame_idx: usize) -> Result<&'a [u8]> {
        if frame_idx >= self.num_frames {
            return Err(DataError::OutOfRange { index: frame_idx, len: self.num_frames });
        }
        let rel_off = to_usize(
            read_u64(self.block, self.frame_offsets_pos + frame_idx * 8)?,
            "frame offset overflows usize",
        )?;
        let len = to_usize(
            read_u32(self.block, self.frame_lengths_pos + frame_idx * 4)? as u64,
            "frame length overflows usize",
        )?;
        let start = add_u(self.frame_blob_pos, rel_off, "frame offset overflow")?;
        let end = add_u(start, len, "frame end overflow")?;
        if end > self.block.len() {
            bail_fmt!(
                "frame {frame_idx} range {start}..{end} exceeds episode block length {}",
                self.block.len()
            );
        }
        Ok(&self.block[start..end])
    }

    /// Reads discrete actions (`N - 1` values). Empty if the shard stores continuous actions.
    pub fn discrete_actions(&self) -> Result<Vec<u32>> {
        if self.header.continuous_actions {
            Ok(Vec::new())
        } else {
            read_u32_vec(self.block, self.actions_pos, self.num_frames - 1)
        }
    }

    /// Reads continuous actions (`(N - 1) * action_dim` floats). Empty if the shard stores discrete actions.
    pub fn continuous_actions(&self) -> Result<Vec<f32>> {
        if !self.header.continuous_actions {
            return Ok(Vec::new());
        }
        read_f32_vec(self.block, self.actions_pos, (self.num_frames - 1) * self.header.action_dim as usize)
    }

    /// Reads rewards if stored in the shard.
    pub fn rewards(&self) -> Result<Option<Vec<f32>>> {
        self.rewards_pos.map(|pos| read_f32_vec(self.block, pos, self.num_frames - 1)).transpose()
    }

    /// Reads done flags if stored in the shard.
    pub fn dones(&self) -> Result<Option<Vec<DoneFlag>>> {
        let Some(pos) = self.dones_pos else { return Ok(None) };
        let bytes = self
            .block
            .get(pos..pos + self.num_frames - 1)
            .ok_or_else(|| DataError::Format("truncated episode dones".into()))?;
        bytes
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                DoneFlag::from_u8(b)
                    .ok_or_else(|| DataError::Format(format!("invalid done flag byte {b} at transition {i}")))
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }
}

/// A shard's bytes: read from a file, or shared with the caller.
enum ShardBytes {
    Read(Vec<u8>),
    Shared(Arc<[u8]>),
}

impl std::ops::Deref for ShardBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            ShardBytes::Read(b) => b,
            ShardBytes::Shared(b) => b,
        }
    }
}

/// An opened `.fep` v1 binary shard supporting O(1) random access to episodes and frames.
pub struct FepShard {
    bytes: ShardBytes,
    header: FepHeader,
    index: Vec<EpisodeIndexEntry>,
}

impl FepShard {
    /// Opens a `.fep` shard from disk into owned memory, honouring [`crate::guard::check`].
    ///
    /// Note: digest verification is opt-in via [`Self::verify_digest`] (called automatically by
    /// `check_world` when `verify_digests` is enabled).
    pub fn open(path: &Path) -> Result<Self> {
        Self::parse(ShardBytes::Read(read_guarded(path)?))
    }

    /// Opens a `.fep` shard from in-memory bytes.
    pub fn from_bytes(bytes: Arc<[u8]>) -> Result<Self> {
        Self::parse(ShardBytes::Shared(bytes))
    }

    fn parse(bytes: ShardBytes) -> Result<Self> {
        let header = FepHeader::from_bytes(&bytes)?;
        let idx_off = to_usize(header.index_offset, "index_offset overflows usize")?;
        let idx_bytes =
            mul_u(header.episode_count as usize, FEP_INDEX_ENTRY_SIZE, "episode index size overflow")?;
        let expected_end = add_u(idx_off, idx_bytes, "shard end offset overflow")?;
        if bytes.len() < expected_end {
            bail_fmt!("truncated .fep shard: file has {} bytes, index requires {expected_end}", bytes.len());
        } else if bytes.len() != expected_end {
            bail_fmt!(
                "corrupt .fep shard: file has {} bytes, expected exact end {expected_end}",
                bytes.len()
            );
        }
        let mut index = Vec::with_capacity(header.episode_count as usize);
        let mut prev_end = FEP_HEADER_SIZE as u64;
        for i in 0..header.episode_count as usize {
            let pos = idx_off + i * FEP_INDEX_ENTRY_SIZE;
            let entry = EpisodeIndexEntry::from_bytes(&bytes[pos..pos + FEP_INDEX_ENTRY_SIZE])?;
            let end = entry
                .offset
                .checked_add(entry.length)
                .ok_or_else(|| ferr(format!("episode {i} offset/length overflow")))?;
            if entry.offset % 8 != 0 || entry.length < 16 || entry.length % 8 != 0 {
                bail_fmt!(
                    "episode {i} block [{}..{end}) is unaligned or shorter than 16 bytes",
                    entry.offset
                );
            }
            if entry.offset < prev_end || end > header.index_offset {
                bail_fmt!(
                    "episode {i} block [{}..{end}) overlaps prior data or lies outside payload [{prev_end}..{})",
                    entry.offset,
                    header.index_offset
                );
            }
            usize::try_from(entry.offset)
                .and_then(|_| usize::try_from(end))
                .map_err(|_| ferr(format!("episode {i} offset overflows usize")))?;
            prev_end = end;
            if entry.num_frames < 2 {
                bail_fmt!("episode {i} has {} frames (need >= 2)", entry.num_frames);
            }
            if entry.width == 0 || entry.height == 0 {
                bail_fmt!("episode {i} has zero resolution");
            }
            index.push(entry);
        }
        Ok(FepShard { bytes, header, index })
    }

    /// Parsed shard header.
    pub fn header(&self) -> FepHeader {
        self.header
    }

    /// Number of episodes in this shard.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// True if the shard holds zero episodes.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Total shard size in bytes.
    pub fn file_len(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// Trailing index entry for episode `ep`.
    pub fn episode_index(&self, ep: usize) -> Result<EpisodeIndexEntry> {
        self.index.get(ep).copied().ok_or(DataError::OutOfRange { index: ep, len: self.index.len() })
    }

    /// Verifies the 64-bit FNV-1a digest stored in the header against `[64..EOF]` (payload + trailing index).
    pub fn verify_digest(&self) -> Result<()> {
        let got = fnv1a_parts(FNV_OFFSET_BASIS, std::iter::once(&self.bytes[FEP_HEADER_SIZE..]));
        if got != self.header.payload_hash {
            bail_fmt!(
                "corrupt .fep shard: payload FNV-1a digest mismatch (expected 0x{:016x}, got 0x{got:016x})",
                self.header.payload_hash
            );
        }
        Ok(())
    }

    /// Parses episode `ep`'s block header and section offsets in O(1) time.
    pub fn episode(&self, ep: usize) -> Result<ParsedEpisodeBlock<'_>> {
        let entry = self.episode_index(ep)?;
        let start = usize::try_from(entry.offset)
            .map_err(|_| ferr(format!("episode {ep} offset overflows usize")))?;
        let length = usize::try_from(entry.length)
            .map_err(|_| ferr(format!("episode {ep} length overflows usize")))?;
        let end = add_u(start, length, "episode end overflow")?;
        let block =
            self.bytes.get(start..end).ok_or_else(|| ferr(format!("episode {ep} block out of bounds")))?;
        if block.len() < 16 {
            bail_fmt!("episode {ep} block too short ({} bytes)", block.len());
        }
        let (num_frames, num_transitions) = (read_u32(block, 0)? as usize, read_u32(block, 4)? as usize);
        let (id_len, meta_len) = (read_u32(block, 8)? as usize, read_u32(block, 12)? as usize);
        if num_frames != entry.num_frames as usize || num_frames < 2 || num_transitions != num_frames - 1 {
            bail_fmt!(
                "episode {ep} frame/transition mismatch: num_frames={num_frames}, transitions={num_transitions}, index={}",
                entry.num_frames
            );
        }
        let id_end = add_u(16, id_len, "episode id length overflow")?;
        let meta_end = add_u(id_end, meta_len, "episode meta length overflow")?;
        if meta_end > block.len() {
            bail_fmt!("episode {ep} id/meta truncated");
        }
        let id = std::str::from_utf8(&block[16..id_end])
            .map_err(|_| ferr(format!("episode {ep} id is not valid UTF-8")))?;
        let meta_json = std::str::from_utf8(&block[id_end..meta_end])
            .map_err(|_| ferr(format!("episode {ep} meta_json is not valid UTF-8")))?;

        let frame_offsets_pos = align_up(meta_end, 4, false)?;
        let frame_lengths_pos = add_u(frame_offsets_pos, mul_u(num_frames, 8, "overflow")?, "overflow")?;
        let actions_pos = add_u(frame_lengths_pos, mul_u(num_frames, 4, "overflow")?, "overflow")?;
        let action_bytes = mul_u(
            num_transitions,
            if self.header.continuous_actions {
                mul_u(self.header.action_dim as usize, 4, "action byte size overflow")?
            } else {
                4
            },
            "action byte size overflow",
        )?;
        let mut cursor = add_u(actions_pos, action_bytes, "actions end overflow")?;
        let rewards_pos = self
            .header
            .has_rewards
            .then(|| {
                let p = cursor;
                cursor = add_u(cursor, mul_u(num_transitions, 4, "overflow")?, "rewards end overflow")?;
                Ok::<_, DataError>(p)
            })
            .transpose()?;
        let dones_pos = self
            .header
            .has_dones
            .then(|| {
                let p = cursor;
                cursor = add_u(cursor, num_transitions, "dones end overflow")?;
                Ok::<_, DataError>(p)
            })
            .transpose()?;
        let frame_blob_pos = align_up(cursor, 8, false)?;
        if cursor > block.len() || frame_blob_pos > block.len() {
            bail_fmt!("episode {ep} section header exceeds block length");
        }
        Ok(ParsedEpisodeBlock {
            id,
            meta_json,
            num_frames,
            width: entry.width,
            height: entry.height,
            frame_offsets_pos,
            frame_lengths_pos,
            actions_pos,
            rewards_pos,
            dones_pos,
            frame_blob_pos,
            block,
            header: self.header,
        })
    }

    /// Zero-copy byte slice of frame `frame_idx` in episode `ep`.
    pub fn frame_bytes(&self, ep: usize, frame_idx: usize) -> Result<&[u8]> {
        self.episode(ep)?.frame_bytes(frame_idx)
    }

    /// Decodes frame `frame_idx` in episode `ep` to an RGB [`Image`].
    pub fn decode_frame(&self, ep: usize, frame_idx: usize) -> Result<Image> {
        let block = self.episode(ep)?;
        let raw = block.frame_bytes(frame_idx)?;
        decode_frame_bytes(raw, self.header.codec, block.width, block.height)
    }
}

fn push_u32s(buf: &mut Vec<u8>, vals: impl IntoIterator<Item = u32>) {
    vals.into_iter().for_each(|v| buf.extend_from_slice(&v.to_le_bytes()));
}

pub(crate) fn prepare_shards_dir(root: &Path) -> Result<()> {
    let dir = root.join("shards");
    std::fs::create_dir_all(&dir).map_err(|e| DataError::io(&dir, e))
}

pub(crate) fn finalize_packed_manifest(
    base: &crate::world::manifest::WorldManifest,
    codec: FrameCodec,
    splits: crate::world::manifest::WorldSplits,
    claim: crate::unfinished::Claim,
) -> Result<crate::world::manifest::WorldManifest> {
    let mut manifest = base.clone();
    manifest.storage = crate::world::manifest::WorldStorage::Packed;
    manifest.codec = codec;
    manifest.splits = splits;
    manifest.write_to(&claim.dir().join(crate::world::manifest::WORLD_MANIFEST_FILE))?;
    claim.finish()?;
    Ok(manifest)
}

#[inline]
fn read_le<const N: usize>(buf: &[u8], off: usize, kind: &str) -> Result<[u8; N]> {
    let end = off.checked_add(N).ok_or_else(|| ferr(format!("{kind} offset overflow at {off}")))?;
    let s =
        buf.get(off..end).ok_or_else(|| ferr(format!("unexpected EOF reading {kind} at offset {off}")))?;
    Ok(s.try_into().unwrap())
}

#[inline]
fn read_u32(buf: &[u8], off: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(read_le(buf, off, "u32")?))
}

#[inline]
fn read_u64(buf: &[u8], off: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(read_le(buf, off, "u64")?))
}

fn read_u32_vec(buf: &[u8], pos: usize, count: usize) -> Result<Vec<u32>> {
    read_words(buf, pos, count, |v| v)
}

fn read_f32_vec(buf: &[u8], pos: usize, count: usize) -> Result<Vec<f32>> {
    read_words(buf, pos, count, f32::from_bits)
}

fn read_words<T>(buf: &[u8], pos: usize, count: usize, of: impl Fn(u32) -> T) -> Result<Vec<T>> {
    let words = count.checked_mul(4).and_then(|n| buf.get(pos..pos.checked_add(n)?));
    match words {
        Some(b) => Ok(b.as_chunks::<4>().0.iter().map(|w| of(u32::from_le_bytes(*w))).collect()),
        // Word by word, to say where the data ends.
        None => (0..count).map(|i| Ok(of(read_u32(buf, pos + i * 4)?))).collect(),
    }
}

pub(crate) struct ShardRoller<'a> {
    dir: &'a Path,
    split_name: &'a str,
    header: FepHeader,
    max_bytes: u64,
    writer: Option<FepWriter<BufWriter<std::fs::File>>>,
    paths: Vec<String>,
}

impl<'a> ShardRoller<'a> {
    pub(crate) fn new(dir: &'a Path, split_name: &'a str, header: FepHeader, max_bytes: u64) -> Self {
        Self { dir, split_name, header, max_bytes: max_bytes.max(1), writer: None, paths: Vec::new() }
    }

    fn roll_if_full(&mut self) -> Result<()> {
        if self.writer.as_ref().is_some_and(|w| w.bytes_written() >= self.max_bytes && w.episode_count() > 0)
        {
            self.writer.take().expect("checked").finish()?;
        }
        Ok(())
    }

    pub(crate) fn write_episode(&mut self, ep: &EpisodeWrite<'_>) -> Result<()> {
        self.write_episode_frames(ep, ep.frames)
    }

    fn write_episode_frames(&mut self, ep: &EpisodeWrite<'_>, frames: &[impl AsRef<[u8]>]) -> Result<()> {
        self.roll_if_full()?;
        if self.writer.is_none() {
            let rel = format!("shards/{}-{:04}.fep", self.split_name, self.paths.len());
            self.writer = Some(FepWriter::create(&self.dir.join(&rel), self.header)?);
            self.paths.push(rel);
        }
        self.writer.as_mut().expect("opened").write_episode_frames(ep, frames)
    }

    pub(crate) fn write_dataset_episode(
        &mut self,
        ds: &dyn crate::world::dataset::WorldDataset,
        ep: usize,
        jpeg_quality: u8,
    ) -> Result<()> {
        self.roll_if_full()?;
        let n = ds.episode_len(ep);
        let res = ds.episode_resolution(ep);
        let codec = self.header.codec;
        let frames = try_map_frames(n, |f| {
            if codec == FrameCodec::RawRgb24
                && let Some(raw) = ds.get_raw_rgb24(ep, f)
                && validate_raw_frame(raw, res[0], res[1]).is_ok()
            {
                return Ok(Cow::Borrowed(raw));
            }
            encode_owned_frame(ds.get_frame(ep, f)?, codec, jpeg_quality).map(Cow::Owned)
        })?;
        let tr = ds.get_transitions(ep)?;
        let meta = ds.get_meta_json(ep)?;
        let write = EpisodeWrite {
            id: ds.episode_id(ep),
            width: res[0],
            height: res[1],
            frames: &[],
            actions_discrete: &tr.actions_discrete,
            actions_continuous: &tr.actions_continuous,
            rewards: tr.rewards.as_deref(),
            dones: tr.dones.as_deref(),
            meta_json: meta.as_deref(),
        };
        self.write_episode_frames(&write, &frames)
    }

    pub(crate) fn finish(mut self) -> Result<Vec<String>> {
        if let Some(w) = self.writer.take() {
            w.finish()?;
        }
        Ok(self.paths)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn few_frames_are_made_after_one_that_fails() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let made = AtomicUsize::new(0);
            let fail = |i| {
                made.fetch_add(1, Ordering::Relaxed);
                if i % 5 == 2 { Err(ferr(format!("frame {i}"))) } else { Ok(i) }
            };
            let got = pool.install(|| try_map_frames(10_000, fail));
            assert!(got.unwrap_err().to_string().ends_with("frame 2"));
            // Frames 0 and 1, and at most a batch from the one that fails.
            assert!(made.into_inner() <= 2 + 2 * threads);
            assert!(pool.install(|| try_map_frames(1000, Ok)).unwrap().into_iter().eq(0..1000));
        }
    }
}
