//! `.fep` v1 binary episode shard format: streaming writer ([`FepWriter`]) and O(1) random-access reader ([`FepShard`]).
//!
//! Layout (all integers and floats little-endian):
//! - **64-byte header** (8-byte aligned):
//!   - `[0..8]`: magic `b"FOLOEP01"`
//!   - `[8..12]`: version `1u32`
//!   - `[12..16]`: flags (`bit 0 = has_rewards`, `bit 1 = has_dones`, `bit 2 = continuous_actions`)
//!   - `[16..20]`: codec (`0 = RawRgb24`, `1 = Png`, `2 = Jpeg`)
//!   - `[20..24]`: `action_dim` (discrete: number of actions; continuous: vector dim)
//!   - `[24..28]`: nominal `width`
//!   - `[28..32]`: nominal `height`
//!   - `[32..36]`: `fps` (`f32::to_bits`)
//!   - `[36..40]`: `episode_count`
//!   - `[40..48]`: `index_offset` (8-byte aligned byte offset of trailing `EpisodeIndex`)
//!   - `[48..56]`: `payload_hash` (64-bit FNV-1a digest over `[64..EOF]`, covering payload blocks and trailing `EpisodeIndex`)
//!   - `[56..64]`: `reserved` (`0`)
//! - **Episode payload blocks** (`[64..index_offset]`): each 8-byte aligned, holding `num_frames`, `num_transitions`,
//!   UTF-8 `id` and optional `meta_json`, per-frame offsets/lengths, actions, optional rewards & dones, and frame bytes.
//! - **Trailing `EpisodeIndex`** (`episode_count * 32` bytes at `index_offset..EOF`): O(1) random access per episode.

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

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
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

#[inline]
fn checked_align_up(v: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    v.checked_add(mask).map(|x| x & !mask)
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
    /// Encodes the header into 64 little-endian bytes.
    pub fn to_bytes(&self) -> [u8; FEP_HEADER_SIZE] {
        let mut buf = [0u8; FEP_HEADER_SIZE];
        let mut flags = 0u32;
        if self.has_rewards {
            flags |= FLAG_HAS_REWARDS;
        }
        if self.has_dones {
            flags |= FLAG_HAS_DONES;
        }
        if self.continuous_actions {
            flags |= FLAG_CONTINUOUS;
        }
        buf[0..8].copy_from_slice(&FEP_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&flags.to_le_bytes());
        buf[16..20].copy_from_slice(&self.codec.to_u32().to_le_bytes());
        buf[20..24].copy_from_slice(&self.action_dim.to_le_bytes());
        buf[24..28].copy_from_slice(&self.width.to_le_bytes());
        buf[28..32].copy_from_slice(&self.height.to_le_bytes());
        buf[32..36].copy_from_slice(&self.fps.to_bits().to_le_bytes());
        buf[36..40].copy_from_slice(&self.episode_count.to_le_bytes());
        buf[40..48].copy_from_slice(&self.index_offset.to_le_bytes());
        buf[48..56].copy_from_slice(&self.payload_hash.to_le_bytes());
        buf[56..64].copy_from_slice(&0u64.to_le_bytes());
        buf
    }

    /// Parses a 64-byte `.fep` header using alignment-safe `from_le_bytes`.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() < FEP_HEADER_SIZE {
            return Err(DataError::Format(format!(
                "truncated .fep header: {} bytes (need {FEP_HEADER_SIZE})",
                buf.len()
            )));
        }
        if buf[0..8] != FEP_MAGIC {
            return Err(DataError::Format("invalid .fep magic (expected FOLOEP01)".into()));
        }
        let version = read_u32(buf, 8)?;
        if version != FEP_VERSION {
            return Err(DataError::Format(format!(
                "unsupported .fep version {version} (expected {FEP_VERSION})"
            )));
        }
        let flags = read_u32(buf, 12)?;
        let unknown_flags = flags & !(FLAG_HAS_REWARDS | FLAG_HAS_DONES | FLAG_CONTINUOUS);
        if unknown_flags != 0 {
            return Err(DataError::Format(format!("unknown .fep header flags 0x{unknown_flags:x}")));
        }
        let codec_raw = read_u32(buf, 16)?;
        let codec = FrameCodec::from_u32(codec_raw)
            .ok_or_else(|| DataError::Format(format!("unknown .fep codec id {codec_raw}")))?;
        let action_dim = read_u32(buf, 20)?;
        let width = read_u32(buf, 24)?;
        let height = read_u32(buf, 28)?;
        let fps = f32::from_bits(read_u32(buf, 32)?);
        let episode_count = read_u32(buf, 36)?;
        let index_offset = read_u64(buf, 40)?;
        let payload_hash = read_u64(buf, 48)?;
        if action_dim == 0 || width == 0 || height == 0 || !fps.is_finite() || fps <= 0.0 {
            return Err(DataError::Format(format!(
                "invalid .fep header parameters: action_dim={action_dim}, size={width}x{height}, fps={fps}"
            )));
        }
        if index_offset < FEP_HEADER_SIZE as u64 || index_offset % 8 != 0 {
            return Err(DataError::Format(format!("invalid .fep index_offset {index_offset}")));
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
        buf[28..32].copy_from_slice(&0u32.to_le_bytes());
        buf
    }

    fn from_bytes(buf: &[u8]) -> Result<Self> {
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

/// Decodes frame bytes according to `codec` and validates the declared codec signature and `(width, height)`.
pub fn decode_frame_bytes(bytes: &[u8], codec: FrameCodec, width: u32, height: u32) -> Result<Image> {
    match codec {
        FrameCodec::RawRgb24 => {
            let expected = (width as usize)
                .checked_mul(height as usize)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| DataError::Format("raw frame dimensions overflow".into()))?;
            if bytes.len() != expected {
                return Err(DataError::Format(format!(
                    "raw rgb24 frame has {} bytes, expected {expected} ({width}x{height}x3)",
                    bytes.len()
                )));
            }
            Ok(Image { width, height, data: bytes.to_vec() })
        }
        FrameCodec::Png => {
            if !bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
                return Err(DataError::Format("frame bytes do not match declared PNG codec".into()));
            }
            let img = decode(bytes)?;
            if img.width != width || img.height != height {
                return Err(DataError::Format(format!(
                    "decoded PNG frame is {}x{}, expected {width}x{height}",
                    img.width, img.height
                )));
            }
            Ok(img)
        }
        FrameCodec::Jpeg => {
            if !bytes.starts_with(&[0xFF, 0xD8]) {
                return Err(DataError::Format("frame bytes do not match declared JPEG codec".into()));
            }
            let img = decode(bytes)?;
            if img.width != width || img.height != height {
                return Err(DataError::Format(format!(
                    "decoded JPEG frame is {}x{}, expected {width}x{height}",
                    img.width, img.height
                )));
            }
            Ok(img)
        }
    }
}

/// Streaming writer for `.fep` v1 binary shards.
pub struct FepWriter<W: Write + Seek> {
    out: W,
    header: FepHeader,
    index: Vec<EpisodeIndexEntry>,
    cursor: u64,
    payload_hash: u64,
    finished: bool,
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
            return Err(DataError::Config("invalid FepHeader parameters".into()));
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
            finished: false,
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
        let next = self
            .cursor
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| DataError::Config("fep shard size overflow".into()))?;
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
            return Err(DataError::Format("FepWriter is poisoned after a prior I/O failure".into()));
        }
        let n = ep.frames.len();
        if n < 2 {
            return Err(DataError::Config(format!("episode {:?} needs at least 2 frames, got {n}", ep.id)));
        }
        let n_u32 =
            u32::try_from(n).map_err(|_| DataError::Config("episode frame count exceeds u32::MAX".into()))?;
        if ep.width == 0 || ep.height == 0 {
            return Err(DataError::Config(format!("episode {:?} has zero resolution", ep.id)));
        }
        let transitions = n - 1;
        let transitions_u32 = n_u32 - 1;
        if self.header.continuous_actions {
            let need = transitions
                .checked_mul(self.header.action_dim as usize)
                .ok_or_else(|| DataError::Config("episode continuous action count overflow".into()))?;
            if ep.actions_continuous.len() != need {
                return Err(DataError::Config(format!(
                    "episode {:?}: expected {need} continuous action floats, got {}",
                    ep.id,
                    ep.actions_continuous.len()
                )));
            }
        } else if ep.actions_discrete.len() != transitions {
            return Err(DataError::Config(format!(
                "episode {:?}: expected {transitions} discrete actions, got {}",
                ep.id,
                ep.actions_discrete.len()
            )));
        }
        if self.header.has_rewards {
            let Some(r) = ep.rewards else {
                return Err(DataError::Config(format!("episode {:?} missing rewards", ep.id)));
            };
            if r.len() != transitions {
                return Err(DataError::Config(format!(
                    "episode {:?}: expected {transitions} rewards, got {}",
                    ep.id,
                    r.len()
                )));
            }
        }
        if self.header.has_dones {
            let Some(d) = ep.dones else {
                return Err(DataError::Config(format!("episode {:?} missing dones", ep.id)));
            };
            if d.len() != transitions {
                return Err(DataError::Config(format!(
                    "episode {:?}: expected {transitions} dones, got {}",
                    ep.id,
                    d.len()
                )));
            }
        }
        if self.header.codec == FrameCodec::RawRgb24 {
            let expected = (ep.width as usize)
                .checked_mul(ep.height as usize)
                .and_then(|p| p.checked_mul(3))
                .ok_or_else(|| DataError::Config("raw frame dimensions overflow".into()))?;
            for (fi, f) in ep.frames.iter().enumerate() {
                if f.len() != expected {
                    return Err(DataError::Config(format!(
                        "episode {:?} frame {fi} has {} bytes, expected {expected}",
                        ep.id,
                        f.len()
                    )));
                }
            }
        }

        let start_offset = self.cursor;
        debug_assert_eq!(start_offset % 8, 0);

        let id_bytes = ep.id.as_bytes();
        let meta_bytes = ep.meta_json.unwrap_or("").as_bytes();
        let id_len_u32 = u32::try_from(id_bytes.len())
            .map_err(|_| DataError::Config("episode id exceeds u32::MAX".into()))?;
        let meta_len_u32 = u32::try_from(meta_bytes.len())
            .map_err(|_| DataError::Config("episode meta_json exceeds u32::MAX".into()))?;
        let mut head = Vec::with_capacity(
            16usize
                .saturating_add(id_bytes.len())
                .saturating_add(meta_bytes.len())
                .saturating_add(8)
                .saturating_add(n.saturating_mul(12))
                .saturating_add(transitions.saturating_mul(16))
                .saturating_add(8),
        );
        head.extend_from_slice(&n_u32.to_le_bytes());
        head.extend_from_slice(&transitions_u32.to_le_bytes());
        head.extend_from_slice(&id_len_u32.to_le_bytes());
        head.extend_from_slice(&meta_len_u32.to_le_bytes());
        head.extend_from_slice(id_bytes);
        head.extend_from_slice(meta_bytes);
        let aligned4 = checked_align_up(head.len(), 4)
            .ok_or_else(|| DataError::Config("episode header size overflow".into()))?;
        head.resize(aligned4, 0);

        let mut frame_off = 0u64;
        for f in ep.frames {
            head.extend_from_slice(&frame_off.to_le_bytes());
            frame_off = frame_off
                .checked_add(f.len() as u64)
                .ok_or_else(|| DataError::Config("episode frame offsets overflow u64".into()))?;
        }
        for f in ep.frames {
            let len_u32 = u32::try_from(f.len())
                .map_err(|_| DataError::Config("single frame exceeds u32::MAX bytes".into()))?;
            head.extend_from_slice(&len_u32.to_le_bytes());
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
            for &d in dones {
                head.push(d.as_u8());
            }
        }
        let aligned8 = checked_align_up(head.len(), 8)
            .ok_or_else(|| DataError::Config("episode header size overflow".into()))?;
        head.resize(aligned8, 0);

        self.write_payload(&head)?;
        for f in ep.frames {
            self.write_payload(f)?;
        }
        let block_len = self.cursor - start_offset;
        let trail_pad = ((8 - (block_len % 8)) % 8) as usize;
        if trail_pad > 0 {
            let zeros = [0u8; 8];
            self.write_payload(&zeros[..trail_pad])?;
        }
        let total_len = self.cursor - start_offset;
        self.index.push(EpisodeIndexEntry {
            offset: start_offset,
            length: total_len,
            num_frames: n_u32,
            width: ep.width,
            height: ep.height,
        });
        Ok(())
    }

    /// Writes the trailing `EpisodeIndex`, updates the 64-byte header with final magic and digest, and flushes.
    pub fn finish(mut self) -> Result<FepHeader> {
        if self.failed {
            return Err(DataError::Format("cannot finalize FepWriter after a prior I/O failure".into()));
        }
        let index_offset = self.cursor;
        debug_assert_eq!(index_offset % 8, 0);
        for entry in &self.index {
            let entry_bytes = entry.to_bytes();
            self.out.write_all(&entry_bytes).map_err(|e| DataError::io("fep index", e))?;
            self.payload_hash = fnv1a_update(self.payload_hash, &entry_bytes);
        }
        self.header.episode_count = u32::try_from(self.index.len())
            .map_err(|_| DataError::Config("too many episodes in shard".into()))?;
        self.header.index_offset = index_offset;
        self.header.payload_hash = self.payload_hash;
        self.out.seek(SeekFrom::Start(0)).map_err(|e| DataError::io("fep header seek", e))?;
        self.out.write_all(&self.header.to_bytes()).map_err(|e| DataError::io("fep header write", e))?;
        self.out.flush().map_err(|e| DataError::io("fep flush", e))?;
        self.finished = true;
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
            return Ok(Vec::new());
        }
        let t = self.num_frames - 1;
        let mut out = Vec::with_capacity(t);
        for i in 0..t {
            out.push(read_u32(self.block, self.actions_pos + i * 4)?);
        }
        Ok(out)
    }

    /// Reads continuous actions (`(N - 1) * action_dim` floats). Empty if the shard stores discrete actions.
    pub fn continuous_actions(&self) -> Result<Vec<f32>> {
        if !self.header.continuous_actions {
            return Ok(Vec::new());
        }
        let count = (self.num_frames - 1) * self.header.action_dim as usize;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(f32::from_bits(read_u32(self.block, self.actions_pos + i * 4)?));
        }
        Ok(out)
    }

    /// Reads rewards if stored in the shard.
    pub fn rewards(&self) -> Result<Option<Vec<f32>>> {
        let Some(pos) = self.rewards_pos else { return Ok(None) };
        let t = self.num_frames - 1;
        let mut out = Vec::with_capacity(t);
        for i in 0..t {
            out.push(f32::from_bits(read_u32(self.block, pos + i * 4)?));
        }
        Ok(Some(out))
    }

    /// Reads done flags if stored in the shard.
    pub fn dones(&self) -> Result<Option<Vec<DoneFlag>>> {
        let Some(pos) = self.dones_pos else { return Ok(None) };
        let t = self.num_frames - 1;
        let mut out = Vec::with_capacity(t);
        for i in 0..t {
            let b = *self
                .block
                .get(pos + i)
                .ok_or_else(|| DataError::Format("truncated episode dones".into()))?;
            let flag = DoneFlag::from_u8(b)
                .ok_or_else(|| DataError::Format(format!("invalid done flag byte {b} at transition {i}")))?;
            out.push(flag);
        }
        Ok(Some(out))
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
            .map_err(|_| DataError::Format(format!("episode {ep} offset overflows usize")))?;
        let length = usize::try_from(entry.length)
            .map_err(|_| DataError::Format(format!("episode {ep} length overflows usize")))?;
        let end = start
            .checked_add(length)
            .ok_or_else(|| DataError::Format(format!("episode {ep} end overflows usize")))?;
        let block = self
            .bytes
            .get(start..end)
            .ok_or_else(|| DataError::Format(format!("episode {ep} block out of bounds")))?;
        if block.len() < 16 {
            return Err(DataError::Format(format!("episode {ep} block too short ({} bytes)", block.len())));
        }
        let num_frames = read_u32(block, 0)? as usize;
        let num_transitions = read_u32(block, 4)? as usize;
        let id_len = read_u32(block, 8)? as usize;
        let meta_len = read_u32(block, 12)? as usize;
        if num_frames != entry.num_frames as usize || num_frames < 2 || num_transitions != num_frames - 1 {
            return Err(DataError::Format(format!(
                "episode {ep} frame/transition mismatch: num_frames={num_frames}, transitions={num_transitions}, index={}",
                entry.num_frames
            )));
        }
        let id_end = 16usize
            .checked_add(id_len)
            .ok_or_else(|| DataError::Format("episode id length overflow".into()))?;
        let meta_end = id_end
            .checked_add(meta_len)
            .ok_or_else(|| DataError::Format("episode meta length overflow".into()))?;
        if meta_end > block.len() {
            return Err(DataError::Format(format!("episode {ep} id/meta truncated")));
        }
        let id = std::str::from_utf8(&block[16..id_end])
            .map_err(|_| DataError::Format(format!("episode {ep} id is not valid UTF-8")))?;
        let meta_json = std::str::from_utf8(&block[id_end..meta_end])
            .map_err(|_| DataError::Format(format!("episode {ep} meta_json is not valid UTF-8")))?;

        let frame_offsets_pos = checked_align_up(meta_end, 4)
            .ok_or_else(|| DataError::Format("episode frame offsets alignment overflow".into()))?;
        let frame_lengths_pos = frame_offsets_pos
            .checked_add(num_frames.checked_mul(8).ok_or_else(|| DataError::Format("overflow".into()))?)
            .ok_or_else(|| DataError::Format("overflow".into()))?;
        let actions_pos = frame_lengths_pos
            .checked_add(num_frames.checked_mul(4).ok_or_else(|| DataError::Format("overflow".into()))?)
            .ok_or_else(|| DataError::Format("overflow".into()))?;
        let action_bytes = if self.header.continuous_actions {
            num_transitions.checked_mul(self.header.action_dim as usize).and_then(|n| n.checked_mul(4))
        } else {
            num_transitions.checked_mul(4)
        }
        .ok_or_else(|| DataError::Format("action byte size overflow".into()))?;
        let mut cursor = actions_pos
            .checked_add(action_bytes)
            .ok_or_else(|| DataError::Format("actions end overflow".into()))?;
        let rewards_pos = if self.header.has_rewards {
            let p = cursor;
            cursor = cursor
                .checked_add(
                    num_transitions.checked_mul(4).ok_or_else(|| DataError::Format("overflow".into()))?,
                )
                .ok_or_else(|| DataError::Format("rewards end overflow".into()))?;
            Some(p)
        } else {
            None
        };
        let dones_pos = if self.header.has_dones {
            let p = cursor;
            cursor = cursor
                .checked_add(num_transitions)
                .ok_or_else(|| DataError::Format("dones end overflow".into()))?;
            Some(p)
        } else {
            None
        };
        if cursor > block.len() {
            return Err(DataError::Format(format!("episode {ep} section header exceeds block length")));
        }
        let frame_blob_pos = checked_align_up(cursor, 8)
            .ok_or_else(|| DataError::Format("episode frame blob alignment overflow".into()))?;
        if frame_blob_pos > block.len() {
            return Err(DataError::Format(format!("episode {ep} section header exceeds block length")));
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
    let slice = buf
        .get(off..end)
        .ok_or_else(|| DataError::Format(format!("unexpected EOF reading u32 at offset {off}")))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64(buf: &[u8], off: usize) -> Result<u64> {
    let end = off.checked_add(8).ok_or_else(|| DataError::Format(format!("u64 offset overflow at {off}")))?;
    let slice = buf
        .get(off..end)
        .ok_or_else(|| DataError::Format(format!("unexpected EOF reading u64 at offset {off}")))?;
    Ok(u64::from_le_bytes([slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7]]))
}
