//! Binary-framed stdin/stdout RPC protocol (`FLV1` request / `FLR1` response) for `omni-poe2 live`.
//!
//! Designed for zero-disk-I/O real-time streaming between `live_poe2_hud.py` and the Rust
//! `omni-poe2 live --stdin-frames` subprocess while keeping `stdout` 100% pure binary frames
//! (all human diagnostics go to `stderr`).

use std::io::{self, Read, Write};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::NUM_ACTIONS;

use super::control::LiveControlOutput;

/// Request magic header bytes (`FLV1` = FOLO Live Video v1).
pub const REQ_MAGIC: [u8; 4] = *b"FLV1";
/// Response magic header bytes (`FLR1` = FOLO Live Response v1).
pub const RESP_MAGIC: [u8; 4] = *b"FLR1";

/// Fixed little-endian request header byte length (`4 + 4*1 + 2*4 + 4*4 = 32` bytes).
pub const REQ_HEADER_LEN: usize = 32;
/// Fixed little-endian response header byte length (`4 + 1 + 3 + 4*4 = 24` bytes).
pub const RESP_HEADER_LEN: usize = 24;

/// Maximum accepted frame side (pixels) in `FLV1` requests.
pub const MAX_FRAME_DIM: u32 = 4096;
/// Maximum accepted RGB payload size (32 MiB).
pub const MAX_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;
/// Maximum accepted JSON payload size in `FLR1` frames (4 MiB).
pub const MAX_JSON_BYTES: usize = 4 * 1024 * 1024;

/// Per-frame flag bit 0: include raw RGB8 imagined future frame in response when available.
pub const FLAG_WANT_IMAGINED_RGB: u8 = 1 << 0;
/// Per-frame flag bit 1: run ultra-low-latency Fast-Actor-Only path (skip 8-action rollout).
pub const FLAG_FAST_ACTOR_ONLY: u8 = 1 << 1;
/// Per-frame flag bit 2: run zero-dynamics single-plan 60+ Hz Reflex path (`OmniReflexRunner`).
pub const FLAG_REFLEX_ONLY: u8 = 1 << 2;

/// Maximum valid lookahead horizon (`1..=4`, `0` = CLI default).
pub const MAX_HORIZON: u8 = 4;
/// Maximum valid ODE sample steps (`1..=8`, `0` = CLI default).
pub const MAX_SAMPLE_STEPS: u8 = 8;

/// Fallback hero HP fraction when a request supplies a non-finite float.
pub const DEFAULT_HP_PCT: f32 = 0.85;
/// Fallback hero Mana fraction when a request supplies a non-finite float.
pub const DEFAULT_MANA_PCT: f32 = 0.80;

/// RPC command byte in an `FLV1` request header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LiveCommand {
    /// Run live inference on the attached RGB8 frame payload.
    Infer = 0,
    /// Reset temporal detector memory & rolling context ring buffer.
    Reset = 1,
    /// Gracefully terminate the stdin RPC loop.
    Shutdown = 2,
}

impl LiveCommand {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Infer),
            1 => Ok(Self::Reset),
            2 => Ok(Self::Shutdown),
            other => {
                Err(format!("invalid FLV1 command byte `{other}` (expected 0=infer, 1=reset, 2=shutdown)"))
            }
        }
    }
}

/// Decoded and sanitized `FLV1` client request frame.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveRequest {
    pub cmd: LiveCommand,
    pub flags: u8,
    /// `0` = use CLI default, otherwise `1..=4`.
    pub horizon: u8,
    /// `0` = use CLI default, otherwise `1..=8`.
    pub sample_steps: u8,
    pub width: u32,
    pub height: u32,
    pub hp_pct: f32,
    pub mana_pct: f32,
    pub obs_action: u32,
    pub obs_flow: f32,
    /// Raw `RGB8` bytes (`width * height * 3`) when `cmd == LiveCommand::Infer`, else empty.
    pub rgb_payload: Vec<u8>,
}

impl LiveRequest {
    #[inline]
    pub fn want_imagined_rgb(&self) -> bool {
        (self.flags & FLAG_WANT_IMAGINED_RGB) != 0
    }

    #[inline]
    pub fn fast_actor_only(&self) -> bool {
        (self.flags & FLAG_FAST_ACTOR_ONLY) != 0
    }

    #[inline]
    pub fn reflex_only(&self) -> bool {
        (self.flags & FLAG_REFLEX_ONLY) != 0
    }
}

/// Decoded `FLR1` server response frame (used for framing & round-trip tests).
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveResponseFrame {
    /// `0 = ok`, `1 = error`.
    pub status: u8,
    pub json_bytes: Vec<u8>,
    pub imag_w: u32,
    pub imag_h: u32,
    pub imag_rgb: Vec<u8>,
}

/// Normalized bounding box emitted in live JSON telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveBoxOut {
    pub class_id: u32,
    pub class_name: String,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub score: f32,
}

fn default_true() -> bool {
    true
}

/// Per-action branch score emitted in live JSON telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveActionBranch {
    pub action_id: u32,
    pub action_name: String,
    pub cum_reward: f64,
    pub threat_risk: f64,
    pub max_done_prob: f64,
    pub terminal_value: f64,
    pub rl_score: f64,
    #[serde(default = "default_true")]
    pub valid: bool,
}

/// Startup handshake JSON sent immediately after model load in `--stdin-frames` mode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveReadyResponse {
    pub ready: bool,
    pub read_only: bool,
    pub resolution: [u32; 2],
    pub model_arch: String,
    pub model_params: u64,
    pub precision: String,
    pub rl_mode: String,
    pub prior_mode: String,
    pub memory_channels: usize,
    pub default_horizon: usize,
    pub default_sample_steps: usize,
    pub default_fast_actor_only: bool,
    pub default_want_imagined_rgb: bool,
    #[serde(default)]
    pub default_mode: String,
    #[serde(default)]
    pub reflex_stride: usize,
}

/// Per-tick live inference response payload (`FLR1` JSON body).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveTickResponse {
    pub read_only: bool,
    pub tick_idx: u64,
    pub detect_ms: f64,
    pub plan_ms: f64,
    pub total_ms: f64,
    pub cur_threat_risk: f64,
    pub hp_pct: f32,
    pub mana_pct: f32,
    pub observed_action: String,
    pub observed_flow_speed: f32,
    pub used_prior: bool,
    pub cur_boxes: Vec<LiveBoxOut>,
    pub fut_boxes: Vec<LiveBoxOut>,
    pub chosen_action_id: u32,
    pub chosen_action_name: String,
    pub chosen_value: f64,
    pub chosen_reward: f64,
    pub chosen_done_prob: f64,
    pub chosen_risk: f64,
    #[serde(default = "default_true")]
    pub recommendation_valid: bool,
    pub callout_banner: String,
    pub action_branches: Vec<LiveActionBranch>,
    pub model_arch: String,
    pub model_params: u64,
    pub resolution: [u32; 2],
    pub precision: String,
    pub rl_mode: String,
    pub prior_mode: String,
    pub memory_channels: usize,
    pub horizon: usize,
    pub sample_steps: usize,
    pub lookahead_sec: f64,
    pub mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<LiveControlOutput>,
}

/// Acknowledgement JSON for `cmd == 1` (reset) or `cmd == 2` (shutdown).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveControlResponse {
    pub ok: bool,
    pub read_only: bool,
    pub event: String,
}

/// Error JSON payload sent with `FLR1` `status == 1`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveErrorResponse {
    pub ok: bool,
    pub read_only: bool,
    pub error: String,
}

/// Sanitize a unit-range float (HP/Mana) to `[0.0, 1.0]`, replacing `NaN`/`±Inf` with `default`.
#[inline]
pub fn sanitize_unit_f32(v: f32, default: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { default }
}

/// Sanitize a non-negative flow speed float, replacing `NaN`/`±Inf`/negative values safely.
#[inline]
pub fn sanitize_flow_f32(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 10_000.0) } else { 0.0 }
}

/// Sanitize an observed discrete action index into `0..NUM_ACTIONS`.
#[inline]
pub fn sanitize_action_id(v: u32) -> u32 {
    v.min((NUM_ACTIONS - 1) as u32)
}

/// Validate `(width, height)` for an `Infer` frame and return the exact `RGB8` byte length.
pub fn validate_frame_dims(width: u32, height: u32) -> Result<usize, String> {
    if width == 0 || height == 0 || width > MAX_FRAME_DIM || height > MAX_FRAME_DIM {
        return Err(format!(
            "invalid frame dimensions {width}x{height} (expected each side in 1..={MAX_FRAME_DIM})"
        ));
    }
    let payload_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| format!("frame dimensions {width}x{height} overflow payload size"))?;
    if payload_len > MAX_PAYLOAD_BYTES {
        return Err(format!(
            "frame RGB payload {payload_len} bytes ({width}x{height}x3) exceeds 32 MiB limit ({MAX_PAYLOAD_BYTES} bytes)"
        ));
    }
    Ok(payload_len)
}

/// Read one `FLV1` request frame from `reader`.
///
/// Returns `Ok(None)` on clean EOF at byte 0 of the header; returns `Err` on truncated frames,
/// bad magic, invalid command/ranges, or oversized dimensions.
pub fn read_request<R: Read>(reader: &mut R) -> Result<Option<LiveRequest>, Box<dyn std::error::Error>> {
    let mut hdr = [0u8; REQ_HEADER_LEN];
    let mut read_n = 0usize;
    while read_n < REQ_HEADER_LEN {
        match reader.read(&mut hdr[read_n..]) {
            Ok(0) => {
                if read_n == 0 {
                    return Ok(None);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("truncated FLV1 header ({read_n}/{REQ_HEADER_LEN} bytes)"),
                )
                .into());
            }
            Ok(n) => read_n += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }

    if hdr[0..4] != REQ_MAGIC {
        return Err(format!("invalid FLV1 magic {:?} (expected {:?})", &hdr[0..4], REQ_MAGIC).into());
    }
    let cmd = LiveCommand::from_u8(hdr[4])?;
    let flags = hdr[5];
    let horizon = hdr[6];
    let sample_steps = hdr[7];
    if horizon > MAX_HORIZON {
        return Err(format!("FLV1 horizon `{horizon}` out of range (expected 0 or 1..={MAX_HORIZON})").into());
    }
    if sample_steps > MAX_SAMPLE_STEPS {
        return Err(format!(
            "FLV1 sample_steps `{sample_steps}` out of range (expected 0 or 1..={MAX_SAMPLE_STEPS})"
        )
        .into());
    }

    let width = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let height = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let hp_raw = f32::from_le_bytes(hdr[16..20].try_into().unwrap());
    let mana_raw = f32::from_le_bytes(hdr[20..24].try_into().unwrap());
    let obs_act_raw = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
    let obs_flow_raw = f32::from_le_bytes(hdr[28..32].try_into().unwrap());

    let rgb_payload = if cmd == LiveCommand::Infer {
        let payload_len = validate_frame_dims(width, height)?;
        let mut buf = vec![0u8; payload_len];
        reader.read_exact(&mut buf).map_err(|e| {
            format!("failed reading FLV1 RGB payload ({payload_len} bytes for {width}x{height}): {e}")
        })?;
        buf
    } else {
        Vec::new()
    };

    Ok(Some(LiveRequest {
        cmd,
        flags,
        horizon,
        sample_steps,
        width: if cmd == LiveCommand::Infer { width } else { 0 },
        height: if cmd == LiveCommand::Infer { height } else { 0 },
        hp_pct: sanitize_unit_f32(hp_raw, DEFAULT_HP_PCT),
        mana_pct: sanitize_unit_f32(mana_raw, DEFAULT_MANA_PCT),
        obs_action: sanitize_action_id(obs_act_raw),
        obs_flow: sanitize_flow_f32(obs_flow_raw),
        rgb_payload,
    }))
}

/// Encode and write one `FLV1` request frame to `writer`.
#[cfg(test)]
pub fn write_request<W: Write>(writer: &mut W, req: &LiveRequest) -> Result<(), Box<dyn std::error::Error>> {
    if req.horizon > MAX_HORIZON {
        return Err(
            format!("FLV1 horizon `{}` out of range (expected 0..={MAX_HORIZON})", req.horizon).into()
        );
    }
    if req.sample_steps > MAX_SAMPLE_STEPS {
        return Err(format!(
            "FLV1 sample_steps `{}` out of range (expected 0..={MAX_SAMPLE_STEPS})",
            req.sample_steps
        )
        .into());
    }
    let (w, h, payload): (u32, u32, &[u8]) = if req.cmd == LiveCommand::Infer {
        let expected = validate_frame_dims(req.width, req.height)?;
        if req.rgb_payload.len() != expected {
            return Err(format!(
                "FLV1 RGB payload length {} does not match {}x{}x3 ({expected})",
                req.rgb_payload.len(),
                req.width,
                req.height
            )
            .into());
        }
        (req.width, req.height, &req.rgb_payload)
    } else {
        (0, 0, &[])
    };

    let mut hdr = [0u8; REQ_HEADER_LEN];
    hdr[0..4].copy_from_slice(&REQ_MAGIC);
    hdr[4] = req.cmd as u8;
    hdr[5] = req.flags;
    hdr[6] = req.horizon;
    hdr[7] = req.sample_steps;
    hdr[8..12].copy_from_slice(&w.to_le_bytes());
    hdr[12..16].copy_from_slice(&h.to_le_bytes());
    hdr[16..20].copy_from_slice(&req.hp_pct.to_le_bytes());
    hdr[20..24].copy_from_slice(&req.mana_pct.to_le_bytes());
    hdr[24..28].copy_from_slice(&req.obs_action.to_le_bytes());
    hdr[28..32].copy_from_slice(&req.obs_flow.to_le_bytes());

    writer.write_all(&hdr)?;
    if !payload.is_empty() {
        writer.write_all(payload)?;
    }
    writer.flush()?;
    Ok(())
}

fn find_null_path(val: &Value, path: &str) -> Option<String> {
    match val {
        Value::Null => Some(path.to_string()),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                if let Some(found) = find_null_path(item, &format!("{path}[{i}]")) {
                    return Some(found);
                }
            }
            None
        }
        Value::Object(map) => {
            for (k, v) in map {
                let child = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                if let Some(found) = find_null_path(v, &child) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

/// Serialize `value` to compact UTF-8 JSON bytes while rejecting any `NaN`/`±Inf` serialized as `null`.
pub fn serialize_finite_json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let v = serde_json::to_value(value)?;
    if let Some(null_path) = find_null_path(&v, "") {
        return Err(format!("refusing to emit non-finite float (JSON null) at `{null_path}`").into());
    }
    Ok(serde_json::to_vec(&v)?)
}

/// Write one `FLR1` response frame with raw JSON bytes and optional `RGB8` imagined image bytes.
pub fn write_response_raw<W: Write>(
    writer: &mut W,
    status: u8,
    json_bytes: &[u8],
    imag: Option<(u32, u32, &[u8])>,
) -> Result<(), Box<dyn std::error::Error>> {
    if json_bytes.len() > MAX_JSON_BYTES {
        return Err(format!("FLR1 JSON payload {} exceeds limit {MAX_JSON_BYTES}", json_bytes.len()).into());
    }
    let (imag_w, imag_h, imag_bytes): (u32, u32, &[u8]) = match imag {
        Some((w, h, bytes)) if !bytes.is_empty() => {
            let expected = validate_frame_dims(w, h)?;
            if bytes.len() != expected {
                return Err(format!(
                    "FLR1 imagined RGB length {} does not match {w}x{h}x3 ({expected})",
                    bytes.len()
                )
                .into());
            }
            (w, h, bytes)
        }
        _ => (0, 0, &[]),
    };

    let mut hdr = [0u8; RESP_HEADER_LEN];
    hdr[0..4].copy_from_slice(&RESP_MAGIC);
    hdr[4] = status;
    hdr[5..8].copy_from_slice(&[0u8; 3]);
    hdr[8..12].copy_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&imag_w.to_le_bytes());
    hdr[16..20].copy_from_slice(&imag_h.to_le_bytes());
    hdr[20..24].copy_from_slice(&(imag_bytes.len() as u32).to_le_bytes());

    writer.write_all(&hdr)?;
    writer.write_all(json_bytes)?;
    if !imag_bytes.is_empty() {
        writer.write_all(imag_bytes)?;
    }
    writer.flush()?;
    Ok(())
}

/// Serialize `payload` to finite JSON and write one `FLR1` response frame (`status = 0` ok or `1` error).
pub fn write_json_response<W: Write, T: Serialize>(
    writer: &mut W,
    status: u8,
    payload: &T,
    imag: Option<(u32, u32, &[u8])>,
) -> Result<(), Box<dyn std::error::Error>> {
    let json_bytes = serialize_finite_json_bytes(payload)?;
    write_response_raw(writer, status, &json_bytes, imag)
}

/// Read one `FLR1` response frame from `reader` (used for tests and protocol verification).
#[cfg(test)]
pub fn read_response<R: Read>(reader: &mut R) -> Result<LiveResponseFrame, Box<dyn std::error::Error>> {
    let mut hdr = [0u8; RESP_HEADER_LEN];
    reader.read_exact(&mut hdr)?;
    if hdr[0..4] != RESP_MAGIC {
        return Err(format!("invalid FLR1 magic {:?}", &hdr[0..4]).into());
    }
    let status = hdr[4];
    let json_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let imag_w = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let imag_h = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
    let imag_len = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
    if json_len > MAX_JSON_BYTES {
        return Err(format!("FLR1 json_len {json_len} exceeds {MAX_JSON_BYTES}").into());
    }
    if imag_len > MAX_PAYLOAD_BYTES {
        return Err(format!("FLR1 imag_len {imag_len} exceeds {MAX_PAYLOAD_BYTES}").into());
    }
    if imag_len > 0 {
        let expected = validate_frame_dims(imag_w, imag_h)?;
        if imag_len != expected {
            return Err(format!("FLR1 imag_len {imag_len} != {imag_w}x{imag_h}x3 ({expected})").into());
        }
    }
    let mut json_bytes = vec![0u8; json_len];
    reader.read_exact(&mut json_bytes)?;
    let mut imag_rgb = vec![0u8; imag_len];
    if imag_len > 0 {
        reader.read_exact(&mut imag_rgb)?;
    }
    Ok(LiveResponseFrame { status, json_bytes, imag_w, imag_h, imag_rgb })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn request_roundtrip_infer_reset_shutdown_and_eof() {
        let mut wire = Vec::new();
        let rgb = vec![10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let req_infer = LiveRequest {
            cmd: LiveCommand::Infer,
            flags: FLAG_WANT_IMAGINED_RGB | FLAG_FAST_ACTOR_ONLY,
            horizon: 3,
            sample_steps: 4,
            width: 2,
            height: 2,
            hp_pct: 0.72,
            mana_pct: 0.55,
            obs_action: 5,
            obs_flow: 0.42,
            rgb_payload: rgb.clone(),
        };
        let req_reset = LiveRequest {
            cmd: LiveCommand::Reset,
            flags: 0,
            horizon: 0,
            sample_steps: 0,
            width: 0,
            height: 0,
            hp_pct: 0.5,
            mana_pct: 0.5,
            obs_action: 0,
            obs_flow: 0.0,
            rgb_payload: Vec::new(),
        };
        let req_shutdown = LiveRequest { cmd: LiveCommand::Shutdown, ..req_reset.clone() };

        write_request(&mut wire, &req_infer).unwrap();
        write_request(&mut wire, &req_reset).unwrap();
        write_request(&mut wire, &req_shutdown).unwrap();

        let mut cur = Cursor::new(wire);
        let d1 = read_request(&mut cur).unwrap().expect("infer frame");
        assert_eq!(d1, req_infer);
        assert!(d1.want_imagined_rgb());
        assert!(d1.fast_actor_only());
        assert_eq!(d1.rgb_payload, rgb);

        let d2 = read_request(&mut cur).unwrap().expect("reset frame");
        assert_eq!(d2.cmd, LiveCommand::Reset);
        assert!(d2.rgb_payload.is_empty());

        let d3 = read_request(&mut cur).unwrap().expect("shutdown frame");
        assert_eq!(d3.cmd, LiveCommand::Shutdown);
        assert!(d3.rgb_payload.is_empty());

        // Clean EOF at packet boundary returns Ok(None).
        assert!(read_request(&mut cur).unwrap().is_none());
    }

    #[test]
    fn request_sanitizes_non_finite_floats_and_out_of_range_action() {
        let mut raw = [0u8; REQ_HEADER_LEN + 3];
        raw[0..4].copy_from_slice(&REQ_MAGIC);
        raw[4] = LiveCommand::Infer as u8;
        raw[5] = FLAG_WANT_IMAGINED_RGB;
        raw[6] = 2;
        raw[7] = 2;
        raw[8..12].copy_from_slice(&1u32.to_le_bytes());
        raw[12..16].copy_from_slice(&1u32.to_le_bytes());
        raw[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        raw[20..24].copy_from_slice(&f32::INFINITY.to_le_bytes());
        raw[24..28].copy_from_slice(&999u32.to_le_bytes());
        raw[28..32].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        raw[32..35].copy_from_slice(&[1, 2, 3]);

        let mut cur = Cursor::new(&raw[..]);
        let req = read_request(&mut cur).unwrap().unwrap();
        assert_eq!(req.hp_pct, DEFAULT_HP_PCT);
        assert_eq!(req.mana_pct, DEFAULT_MANA_PCT);
        assert_eq!(req.obs_action, (NUM_ACTIONS - 1) as u32);
        assert_eq!(req.obs_flow, 0.0);

        // Also clamp out-of-range finite HP/Mana into [0, 1] and negative flow to 0.
        raw[16..20].copy_from_slice(&(-0.4f32).to_le_bytes());
        raw[20..24].copy_from_slice(&1.7f32.to_le_bytes());
        raw[28..32].copy_from_slice(&(-2.5f32).to_le_bytes());
        let mut cur2 = Cursor::new(&raw[..]);
        let req2 = read_request(&mut cur2).unwrap().unwrap();
        assert_eq!(req2.hp_pct, 0.0);
        assert_eq!(req2.mana_pct, 1.0);
        assert_eq!(req2.obs_flow, 0.0);
    }

    #[test]
    fn request_rejects_malformed_magic_cmd_ranges_oversized_and_truncated() {
        // Bad magic
        let mut bad_magic = [0u8; REQ_HEADER_LEN];
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert!(read_request(&mut Cursor::new(&bad_magic[..])).is_err());

        // Invalid cmd byte
        let mut bad_cmd = [0u8; REQ_HEADER_LEN];
        bad_cmd[0..4].copy_from_slice(&REQ_MAGIC);
        bad_cmd[4] = 9;
        assert!(read_request(&mut Cursor::new(&bad_cmd[..])).is_err());

        // Horizon > 4
        let mut bad_h = [0u8; REQ_HEADER_LEN];
        bad_h[0..4].copy_from_slice(&REQ_MAGIC);
        bad_h[4] = 1;
        bad_h[6] = 5;
        assert!(read_request(&mut Cursor::new(&bad_h[..])).is_err());

        // Sample steps > 8
        let mut bad_s = [0u8; REQ_HEADER_LEN];
        bad_s[0..4].copy_from_slice(&REQ_MAGIC);
        bad_s[4] = 1;
        bad_s[7] = 9;
        assert!(read_request(&mut Cursor::new(&bad_s[..])).is_err());

        // Oversized dimensions: 4096x4096x3 = 48 MiB > 32 MiB limit
        let mut huge = [0u8; REQ_HEADER_LEN];
        huge[0..4].copy_from_slice(&REQ_MAGIC);
        huge[4] = 0;
        huge[8..12].copy_from_slice(&4096u32.to_le_bytes());
        huge[12..16].copy_from_slice(&4096u32.to_le_bytes());
        assert!(read_request(&mut Cursor::new(&huge[..])).is_err());

        // Zero dimensions on infer
        let mut zero_dim = [0u8; REQ_HEADER_LEN];
        zero_dim[0..4].copy_from_slice(&REQ_MAGIC);
        zero_dim[4] = 0;
        assert!(read_request(&mut Cursor::new(&zero_dim[..])).is_err());

        // Truncated header
        assert!(read_request(&mut Cursor::new(&REQ_MAGIC[..])).is_err());

        // Truncated RGB payload
        let mut trunc = [0u8; REQ_HEADER_LEN + 2];
        trunc[0..4].copy_from_slice(&REQ_MAGIC);
        trunc[4] = 0;
        trunc[8..12].copy_from_slice(&2u32.to_le_bytes());
        trunc[12..16].copy_from_slice(&2u32.to_le_bytes());
        assert!(read_request(&mut Cursor::new(&trunc[..])).is_err());
    }

    #[test]
    fn response_roundtrip_ok_with_imagined_rgb_and_error_frame() {
        let mut wire = Vec::new();
        let ctrl = LiveControlResponse { ok: true, read_only: true, event: "reset".into() };
        let imag = vec![200u8; 4 * 3 * 3];
        write_json_response(&mut wire, 0, &ctrl, Some((4, 3, &imag))).unwrap();
        let err_msg = LiveErrorResponse { ok: false, read_only: true, error: "bad frame".into() };
        write_json_response(&mut wire, 1, &err_msg, None).unwrap();

        let mut cur = Cursor::new(wire);
        let r1 = read_response(&mut cur).unwrap();
        assert_eq!(r1.status, 0);
        assert_eq!((r1.imag_w, r1.imag_h), (4, 3));
        assert_eq!(r1.imag_rgb, imag);
        let parsed1: LiveControlResponse = serde_json::from_slice(&r1.json_bytes).unwrap();
        assert_eq!(parsed1, ctrl);

        let r2 = read_response(&mut cur).unwrap();
        assert_eq!(r2.status, 1);
        assert_eq!((r2.imag_w, r2.imag_h), (0, 0));
        assert!(r2.imag_rgb.is_empty());
        let parsed2: LiveErrorResponse = serde_json::from_slice(&r2.json_bytes).unwrap();
        assert_eq!(parsed2, err_msg);
    }
}
