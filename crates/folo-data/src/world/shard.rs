//! `.fep` v1 binary episode shard format: streaming writer ([`FepWriter`]) and O(1) random-access reader ([`FepShard`]).

use crate::error::{DataError, Result};
use crate::image::{Image, ImageFormat, decode, encode};
use crate::world::manifest::FrameCodec;
use crate::world::types::DoneFlag;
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

pub(super) const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
pub(crate) fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
pub(crate) fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    fnv1a_update(FNV_OFFSET_BASIS, bytes)
}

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
fn add_u(a: usize, b: usize, msg: &str) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| ferr(msg))
}

#[inline]
fn mul_u(a: usize, b: usize, msg: &str) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| ferr(msg))
}

/// Parsed 64-byte `.fep` shard header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FepHeader {
    /// Format version (`1`).
    pub version: u32,
    /// Whether episodes store per-step scalar rewards.
    pub has_rewards: bool,
    /// Whether episodes store per-step [`DoneFlag`] bytes.
    pub has_dones: bool,
    /// Whether actions are continuous (`true`) or discrete (`false`).
    pub continuous_actions: bool,
    /// Frame encoding codec.
    pub codec: FrameCodec,
    /// Discrete action count or continuous action dimension.
    pub action_dim: u32,
    /// Nominal frame width in pixels.
    pub width: u32,
    /// Nominal frame height in pixels.
    pub height: u32,
    /// Nominal frames per second.
    pub fps: f32,
    /// Number of episodes stored in this shard.
    pub episode_count: u32,
    /// Byte offset of the trailing `EpisodeIndex` table.
    pub index_offset: u64,
    /// 64-bit FNV-1a digest of `[64..EOF]` (payload blocks and trailing `EpisodeIndex`).
    pub payload_hash: u64,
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

    /// Encodes the header into 64 little-endian bytes.
    pub fn to_bytes(&self) -> [u8; FEP_HEADER_SIZE] {
        let mut buf = [0u8; FEP_HEADER_SIZE];
        let flags = (u32::from(self.has_rewards) * FLAG_HAS_REWARDS)
            | (u32::from(self.has_dones) * FLAG_HAS_DONES)
            | (u32::from(self.continuous_actions) * FLAG_CONTINUOUS);
        buf[0..8].copy_from_slice(&FEP_MAGIC);
        let u32s = [
            self.version,
            flags,
            self.codec.to_u32(),
            self.action_dim,
            self.width,
            self.height,
            self.fps.to_bits(),
            self.episode_count,
        ];
        for (i, v) in u32s.into_iter().enumerate() {
            buf[8 + i * 4..12 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        buf[40..48].copy_from_slice(&self.index_offset.to_le_bytes());
        buf[48..56].copy_from_slice(&self.payload_hash.to_le_bytes());
        buf
    }

    /// Parses a 64-byte `.fep` header using alignment-safe `from_le_bytes`.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() < FEP_HEADER_SIZE {
            return Err(ferr(format!("truncated .fep header: {} bytes (need {FEP_HEADER_SIZE})", buf.len())));
        }
        if buf[0..8] != FEP_MAGIC {
            return Err(ferr("invalid .fep magic (expected FOLOEP01)"));
        }
        let version = read_u32(buf, 8)?;
        if version != FEP_VERSION {
            return Err(ferr(format!("unsupported .fep version {version} (expected {FEP_VERSION})")));
        }
        let flags = read_u32(buf, 12)?;
        let unknown = flags & !(FLAG_HAS_REWARDS | FLAG_HAS_DONES | FLAG_CONTINUOUS);
        if unknown != 0 {
            return Err(ferr(format!("unknown .fep header flags 0x{unknown:x}")));
        }
        let codec_raw = read_u32(buf, 16)?;
        let codec = FrameCodec::from_u32(codec_raw)
            .ok_or_else(|| ferr(format!("unknown .fep codec id {codec_raw}")))?;
        let (action_dim, width, height) = (read_u32(buf, 20)?, read_u32(buf, 24)?, read_u32(buf, 28)?);
        let (fps, episode_count) = (f32::from_bits(read_u32(buf, 32)?), read_u32(buf, 36)?);
        let (index_offset, payload_hash) = (read_u64(buf, 40)?, read_u64(buf, 48)?);
        if action_dim == 0 || width == 0 || height == 0 || !fps.is_finite() || fps <= 0.0 {
            return Err(ferr(format!(
                "invalid .fep header parameters: action_dim={action_dim}, size={width}x{height}, fps={fps}"
            )));
        }
        if index_offset < FEP_HEADER_SIZE as u64 || index_offset % 8 != 0 {
            return Err(ferr(format!("invalid .fep index_offset {index_offset}")));
        }
        Ok(FepHeader {
            version,
            has_rewards: (flags & FLAG_HAS_REWARDS) != 0,
            has_dones: (flags & FLAG_HAS_DONES) != 0,
            continuous_actions: (flags & FLAG_CONTINUOUS) != 0,
            codec,
            action_dim,
            width,
            height,
            fps,
            episode_count,
            index_offset,
            payload_hash,
        })
    }
}

/// One 32-byte entry in the trailing `.fep` episode index table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpisodeIndexEntry {
    /// Byte offset of the episode payload block from the start of the shard.
    pub offset: u64,
    /// Byte length of the episode payload block.
    pub length: u64,
    /// Number of frames `N` in this episode (`N >= 2`).
    pub num_frames: u32,
    /// Episode frame width in pixels.
    pub width: u32,
    /// Episode frame height in pixels.
    pub height: u32,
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

/// In-memory episode payload ready to be written into a `.fep` shard.
#[derive(Clone, Debug)]
pub struct EpisodeWrite<'a> {
    /// Unique episode identifier.
    pub id: &'a str,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Encoded frame byte slices (length `N >= 2`; for [`FrameCodec::RawRgb24`], each must be `width * height * 3`).
    pub frames: &'a [Vec<u8>],
    /// Discrete actions (`N - 1` values) when `!header.continuous_actions`.
    pub actions_discrete: &'a [u32],
    /// Continuous actions (`(N - 1) * action_dim` values) when `header.continuous_actions`.
    pub actions_continuous: &'a [f32],
    /// Optional scalar rewards (`N - 1` values when `header.has_rewards`).
    pub rewards: Option<&'a [f32]>,
    /// Optional done flags (`N - 1` values when `header.has_dones`).
    pub dones: Option<&'a [DoneFlag]>,
    /// Optional UTF-8 JSON episode metadata.
    pub meta_json: Option<&'a str>,
}

/// Encodes an [`Image`] according to `codec` (using `jpeg_quality` for [`FrameCodec::Jpeg`]).
pub fn encode_frame(img: &Image, codec: FrameCodec, jpeg_quality: u8) -> Result<Vec<u8>> {
    match codec {
        FrameCodec::RawRgb24 => Ok(img.data.clone()),
        FrameCodec::Png => encode(img, ImageFormat::Png),
        FrameCodec::Jpeg => encode(img, ImageFormat::Jpeg(jpeg_quality)),
    }
}

// Check shard dimensions without allocating an Image for callers that can borrow the payload.
pub(super) fn validate_raw_frame(bytes: &[u8], width: u32, height: u32) -> Result<(), String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "raw frame dimensions overflow".to_string())?;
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
        return Err(DataError::Format(format!("frame bytes do not match declared {label} codec")));
    }
    let img = decode(bytes)?;
    if img.width != width || img.height != height {
        return Err(DataError::Format(format!(
            "decoded {label} frame is {}x{}, expected {width}x{height}",
            img.width, img.height
        )));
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
        if header.action_dim == 0
            || header.width == 0
            || header.height == 0
            || !header.fps.is_finite()
            || header.fps <= 0.0
        {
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

    fn write_payload(&mut self, bytes: &[u8]) -> Result<()> {
        let next =
            self.cursor.checked_add(bytes.len() as u64).ok_or_else(|| cerr("fep shard size overflow"))?;
        if let Err(e) = self.out.write_all(bytes) {
            self.failed = true;
            return Err(DataError::io("fep payload", e));
        }
        self.payload_hash = fnv1a_update(self.payload_hash, bytes);
        self.cursor = next;
        Ok(())
    }

    /// Appends one episode to the shard.
    pub fn write_episode(&mut self, ep: &EpisodeWrite<'_>) -> Result<()> {
        if self.failed {
            return Err(ferr("FepWriter is poisoned after a prior I/O failure"));
        }
        let n = ep.frames.len();
        if n < 2 {
            return Err(cerr(format!("episode {:?} needs at least 2 frames, got {n}", ep.id)));
        }
        let n_u32 = u32::try_from(n).map_err(|_| cerr("episode frame count exceeds u32::MAX"))?;
        if ep.width == 0 || ep.height == 0 {
            return Err(cerr(format!("episode {:?} has zero resolution", ep.id)));
        }
        let transitions = n - 1;
        let check_len = |kind: &str, got: usize, need: usize| -> Result<()> {
            if got == need {
                Ok(())
            } else {
                Err(cerr(format!("episode {:?}: expected {need} {kind}, got {got}", ep.id)))
            }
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
            let expected = (ep.width as usize)
                .checked_mul(ep.height as usize)
                .and_then(|p| p.checked_mul(3))
                .ok_or_else(|| cerr("raw frame dimensions overflow"))?;
            if let Some((fi, f)) = ep.frames.iter().enumerate().find(|(_, f)| f.len() != expected) {
                return Err(cerr(format!(
                    "episode {:?} frame {fi} has {} bytes, expected {expected}",
                    ep.id,
                    f.len()
                )));
            }
        }

        let start_offset = self.cursor;
        debug_assert_eq!(start_offset % 8, 0);
        let (id_bytes, meta_bytes) = (ep.id.as_bytes(), ep.meta_json.unwrap_or("").as_bytes());
        let id_len = u32::try_from(id_bytes.len()).map_err(|_| cerr("episode id exceeds u32::MAX"))?;
        let meta_len =
            u32::try_from(meta_bytes.len()).map_err(|_| cerr("episode meta_json exceeds u32::MAX"))?;
        let mut head = Vec::with_capacity(
            32usize
                .saturating_add(id_bytes.len())
                .saturating_add(meta_bytes.len())
                .saturating_add(n.saturating_mul(12))
                .saturating_add(transitions.saturating_mul(16)),
        );
        for v in [n_u32, n_u32 - 1, id_len, meta_len] {
            head.extend_from_slice(&v.to_le_bytes());
        }
        head.extend_from_slice(id_bytes);
        head.extend_from_slice(meta_bytes);
        head.resize(align_up(head.len(), 4, true)?, 0);

        let mut frame_off = 0u64;
        for f in ep.frames {
            head.extend_from_slice(&frame_off.to_le_bytes());
            frame_off = frame_off
                .checked_add(f.len() as u64)
                .ok_or_else(|| cerr("episode frame offsets overflow u64"))?;
        }
        for f in ep.frames {
            let len = u32::try_from(f.len()).map_err(|_| cerr("single frame exceeds u32::MAX bytes"))?;
            head.extend_from_slice(&len.to_le_bytes());
        }
        if self.header.continuous_actions {
            for &v in ep.actions_continuous {
                head.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        } else {
            for &a in ep.actions_discrete {
                head.extend_from_slice(&a.to_le_bytes());
            }
        }
        if self.header.has_rewards
            && let Some(rewards) = ep.rewards
        {
            for &r in rewards {
                head.extend_from_slice(&r.to_bits().to_le_bytes());
            }
        }
        if self.header.has_dones
            && let Some(dones) = ep.dones
        {
            head.extend(dones.iter().map(|d| d.as_u8()));
        }
        head.resize(align_up(head.len(), 8, true)?, 0);

        self.write_payload(&head)?;
        for f in ep.frames {
            self.write_payload(f)?;
        }
        let trail_pad = ((8 - ((self.cursor - start_offset) % 8)) % 8) as usize;
        if trail_pad > 0 {
            self.write_payload(&[0u8; 8][..trail_pad])?;
        }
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
        self.header.episode_count =
            u32::try_from(self.index.len()).map_err(|_| cerr("too many episodes in shard"))?;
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
        let rel_off = usize::try_from(read_u64(self.block, self.frame_offsets_pos + frame_idx * 8)?)
            .map_err(|_| DataError::Format("frame offset overflows usize".into()))?;
        let len = usize::try_from(read_u32(self.block, self.frame_lengths_pos + frame_idx * 4)?)
            .map_err(|_| DataError::Format("frame length overflows usize".into()))?;
        let start = self
            .frame_blob_pos
            .checked_add(rel_off)
            .ok_or_else(|| DataError::Format("frame offset overflow".into()))?;
        let end = start.checked_add(len).ok_or_else(|| DataError::Format("frame end overflow".into()))?;
        if end > self.block.len() {
            return Err(DataError::Format(format!(
                "frame {frame_idx} range {start}..{end} exceeds episode block length {}",
                self.block.len()
            )));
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

/// An opened `.fep` v1 binary shard supporting O(1) random access to episodes and frames.
pub struct FepShard {
    bytes: Arc<[u8]>,
    header: FepHeader,
    index: Vec<EpisodeIndexEntry>,
}

impl FepShard {
    /// Opens a `.fep` shard from disk into owned memory, honouring [`crate::guard::check`].
    ///
    /// Note: digest verification is opt-in via [`Self::verify_digest`] (called automatically by
    /// `check_world` when `verify_digests` is enabled).
    pub fn open(path: &Path) -> Result<Self> {
        crate::guard::check(path).map_err(|e| DataError::io(path, e))?;
        let raw = std::fs::read(path).map_err(|e| DataError::io(path, e))?;
        Self::from_bytes(Arc::from(raw))
    }

    /// Opens a `.fep` shard from in-memory bytes.
    pub fn from_bytes(bytes: Arc<[u8]>) -> Result<Self> {
        let header = FepHeader::from_bytes(&bytes)?;
        let idx_off = usize::try_from(header.index_offset)
            .map_err(|_| DataError::Format("index_offset overflows usize".into()))?;
        let idx_bytes = (header.episode_count as usize)
            .checked_mul(FEP_INDEX_ENTRY_SIZE)
            .ok_or_else(|| DataError::Format("episode index size overflow".into()))?;
        let expected_end = idx_off
            .checked_add(idx_bytes)
            .ok_or_else(|| DataError::Format("shard end offset overflow".into()))?;
        if bytes.len() < expected_end {
            return Err(DataError::Format(format!(
                "truncated .fep shard: file has {} bytes, index requires {expected_end}",
                bytes.len()
            )));
        }
        if bytes.len() != expected_end {
            return Err(DataError::Format(format!(
                "corrupt .fep shard: file has {} bytes, expected exact end {expected_end}",
                bytes.len()
            )));
        }
        let mut index = Vec::with_capacity(header.episode_count as usize);
        let mut prev_end = FEP_HEADER_SIZE as u64;
        for i in 0..header.episode_count as usize {
            let pos = idx_off + i * FEP_INDEX_ENTRY_SIZE;
            let entry = EpisodeIndexEntry::from_bytes(&bytes[pos..pos + FEP_INDEX_ENTRY_SIZE])?;
            let end = entry
                .offset
                .checked_add(entry.length)
                .ok_or_else(|| DataError::Format(format!("episode {i} offset/length overflow")))?;
            if entry.offset % 8 != 0 || entry.length < 16 || entry.length % 8 != 0 {
                return Err(DataError::Format(format!(
                    "episode {i} block [{}..{end}) is unaligned or shorter than 16 bytes",
                    entry.offset
                )));
            }
            if entry.offset < prev_end || end > header.index_offset {
                return Err(DataError::Format(format!(
                    "episode {i} block [{}..{end}) overlaps prior data or lies outside payload [{prev_end}..{})",
                    entry.offset, header.index_offset
                )));
            }
            usize::try_from(entry.offset)
                .and_then(|_| usize::try_from(end))
                .map_err(|_| DataError::Format(format!("episode {i} offset overflows usize")))?;
            prev_end = end;
            if entry.num_frames < 2 {
                return Err(DataError::Format(format!(
                    "episode {i} has {} frames (need >= 2)",
                    entry.num_frames
                )));
            }
            if entry.width == 0 || entry.height == 0 {
                return Err(DataError::Format(format!("episode {i} has zero resolution")));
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
        let got = fnv1a_bytes(&self.bytes[FEP_HEADER_SIZE..]);
        if got != self.header.payload_hash {
            return Err(DataError::Format(format!(
                "corrupt .fep shard: payload FNV-1a digest mismatch (expected 0x{:016x}, got 0x{got:016x})",
                self.header.payload_hash
            )));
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
            return Err(ferr(format!("episode {ep} block too short ({} bytes)", block.len())));
        }
        let (num_frames, num_transitions) = (read_u32(block, 0)? as usize, read_u32(block, 4)? as usize);
        let (id_len, meta_len) = (read_u32(block, 8)? as usize, read_u32(block, 12)? as usize);
        if num_frames != entry.num_frames as usize || num_frames < 2 || num_transitions != num_frames - 1 {
            return Err(ferr(format!(
                "episode {ep} frame/transition mismatch: num_frames={num_frames}, transitions={num_transitions}, index={}",
                entry.num_frames
            )));
        }
        let id_end = add_u(16, id_len, "episode id length overflow")?;
        let meta_end = add_u(id_end, meta_len, "episode meta length overflow")?;
        if meta_end > block.len() {
            return Err(ferr(format!("episode {ep} id/meta truncated")));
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
        let rewards_pos = if self.header.has_rewards {
            let p = cursor;
            cursor = add_u(cursor, mul_u(num_transitions, 4, "overflow")?, "rewards end overflow")?;
            Some(p)
        } else {
            None
        };
        let dones_pos = if self.header.has_dones {
            let p = cursor;
            cursor = add_u(cursor, num_transitions, "dones end overflow")?;
            Some(p)
        } else {
            None
        };
        if cursor > block.len() {
            return Err(ferr(format!("episode {ep} section header exceeds block length")));
        }
        let frame_blob_pos = align_up(cursor, 8, false)?;
        if frame_blob_pos > block.len() {
            return Err(ferr(format!("episode {ep} section header exceeds block length")));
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

#[inline]
fn read_u32(buf: &[u8], off: usize) -> Result<u32> {
    let end = off.checked_add(4).ok_or_else(|| DataError::Format(format!("u32 offset overflow at {off}")))?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| DataError::Format(format!("unexpected EOF reading u32 at offset {off}")))?;
    Ok(u32::from_le_bytes(s.try_into().unwrap()))
}

#[inline]
fn read_u64(buf: &[u8], off: usize) -> Result<u64> {
    let end = off.checked_add(8).ok_or_else(|| DataError::Format(format!("u64 offset overflow at {off}")))?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| DataError::Format(format!("unexpected EOF reading u64 at offset {off}")))?;
    Ok(u64::from_le_bytes(s.try_into().unwrap()))
}

fn read_u32_vec(buf: &[u8], pos: usize, count: usize) -> Result<Vec<u32>> {
    (0..count).map(|i| read_u32(buf, pos + i * 4)).collect()
}

fn read_f32_vec(buf: &[u8], pos: usize, count: usize) -> Result<Vec<f32>> {
    (0..count).map(|i| Ok(f32::from_bits(read_u32(buf, pos + i * 4)?))).collect()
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
        self.roll_if_full()?;
        if self.writer.is_none() {
            let rel = format!("shards/{}-{:04}.fep", self.split_name, self.paths.len());
            self.writer = Some(FepWriter::create(&self.dir.join(&rel), self.header)?);
            self.paths.push(rel);
        }
        self.writer.as_mut().expect("opened").write_episode(ep)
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
        let frames = (0..n)
            .map(|f| encode_frame(&ds.get_frame(ep, f)?, self.header.codec, jpeg_quality))
            .collect::<Result<Vec<_>>>()?;
        let tr = ds.get_transitions(ep)?;
        let meta = ds.get_meta_json(ep)?;
        self.write_episode(&EpisodeWrite {
            id: ds.episode_id(ep),
            width: res[0],
            height: res[1],
            frames: &frames,
            actions_discrete: &tr.actions_discrete,
            actions_continuous: &tr.actions_continuous,
            rewards: tr.rewards.as_deref(),
            dones: tr.dones.as_deref(),
            meta_json: meta.as_deref(),
        })
    }

    pub(crate) fn finish(mut self) -> Result<Vec<String>> {
        if let Some(w) = self.writer.take() {
            w.finish()?;
        }
        Ok(self.paths)
    }
}
