//! Wire helpers for [`super::HttpStore`]: additive JSON decoding, multipart encoding, content-type mapping, and
//! safetensors header probing against older servers.

use std::io::Write as _;

use folo_client::{Client, encode};
use folo_server::store::check_arch_override;
use http::StatusCode;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::errors::Error;
use crate::proxy::store_error;

/// Fetches `path`, extracting an optional additive JSON field `field` alongside the base payload.
pub(super) fn get_with_additive<Base: DeserializeOwned, Extra: DeserializeOwned>(
    client: &Client,
    path: &str,
    field: &str,
) -> Result<(Base, Option<Extra>), Error> {
    let mut raw: Value = client.get(path).map_err(store_error)?;
    let dec = |e| {
        Error::new(
            StatusCode::BAD_GATEWAY,
            "bad_gateway",
            format!("unexpected response from {}: {e}", client.base()),
        )
        .hint("the server may be a different FOLO version")
    };
    let extra = raw
        .as_object_mut()
        .and_then(|o| o.remove(field))
        .filter(|v| !v.is_null())
        .map(serde_json::from_value)
        .transpose()
        .map_err(dec)?;
    Ok((serde_json::from_value(raw).map_err(dec)?, extra))
}

/// Probes canonical detector architecture (`folo-*` / `folo2-*`) from the safetensors header of
/// `GET /api/models/{id}/weights` via bounded `Range` requests (for older servers without `x-folo-arch`).
pub(super) fn probe_weights_arch(client: &Client, base: &str, id: &str) -> Result<String, Error> {
    const INITIAL_BYTES: u64 = 64 * 1024;
    const MAX_HEADER_BYTES: u64 = 4 * 1024 * 1024;
    let path = format!("/models/{}/weights", encode(id));
    let fail = |detail: &str| {
        Error::new(
            StatusCode::NOT_IMPLEMENTED,
            "not_implemented",
            format!(
                "the folo serve at {base} is too old to report `x-folo-arch` for weights '{id}' ({detail})"
            ),
        )
        .hint("update folo serve so it advertises `folo2_arch` and `x-folo-arch`")
    };
    let first = client.get_range(&path, 0..INITIAL_BYTES, None).map_err(|e| fail(&e.error.message))?;
    let mut buf = first.bytes;
    let header_len =
        u64::from_le_bytes(buf.get(..8).ok_or_else(|| fail("weights header truncated"))?.try_into().unwrap());
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(fail("invalid weights header length"));
    }
    let need = 8u64.saturating_add(header_len);
    if (buf.len() as u64) < need {
        let etag = (!first.etag.is_empty()).then_some(first.etag.as_str());
        let rest =
            client.get_range(&path, buf.len() as u64..need, etag).map_err(|e| fail(&e.error.message))?;
        buf.extend_from_slice(&rest.bytes);
        if (buf.len() as u64) < need {
            return Err(fail("weights header truncated"));
        }
    }
    let header: Value =
        serde_json::from_slice(&buf[8..need as usize]).map_err(|_| fail("unreadable weights header"))?;
    let cfg_str = header
        .get("__metadata__")
        .and_then(|m| m.get("folo.config"))
        .and_then(Value::as_str)
        .ok_or_else(|| fail("missing folo.config metadata"))?;
    let cfg: Value = serde_json::from_str(cfg_str).map_err(|_| fail("invalid folo.config metadata"))?;
    let cfg_str = |k, err| cfg.get(k).and_then(Value::as_str).ok_or_else(|| fail(err));
    let family = cfg_str("family", "missing family in folo.config")?;
    let scale = cfg_str("scale", "missing scale in folo.config")?;
    let canonical = match family {
        "folo2" | "folo" => format!("{family}-{scale}"),
        _ => return Err(fail("unknown model family in folo.config")),
    };
    check_arch_override(Some(&canonical))?;
    Ok(canonical)
}

pub(super) fn static_content_type(ct: &str) -> &'static str {
    match ct.split(';').next().unwrap_or("").trim() {
        "image/png" => "image/png",
        "image/bmp" => "image/bmp",
        "image/webp" => "image/webp",
        "image/jpeg" => "image/jpeg",
        _ => "application/octet-stream",
    }
}

fn choose_boundary(fields: &[(&str, String)], image: &[u8]) -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let nanos =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    loop {
        let candidate =
            format!("folo-mcp-{nanos:x}-{:x}", NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        if !image.windows(candidate.len()).any(|w| w == candidate.as_bytes())
            && !fields.iter().any(|(_, v)| v.contains(&candidate))
        {
            return candidate;
        }
    }
}

/// Builds a `multipart/form-data` body for `POST /api/predict`.
pub(super) fn multipart(fields: &[(&str, String)], image: &[u8]) -> Result<(String, Vec<u8>), Error> {
    for (name, value) in fields {
        if value.contains(['\r', '\n', '\0']) {
            return Err(crate::errors::invalid_arguments(format!(
                "{name} must not contain line breaks or NUL bytes"
            )));
        }
    }
    let b = choose_boundary(fields, image);
    let mut body = Vec::with_capacity(image.len() + 512);
    for (name, value) in fields {
        let _ = write!(body, "--{b}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n");
    }
    let _ = write!(
        body,
        "--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"image\"\r\n\
         Content-Type: application/octet-stream\r\n\r\n"
    );
    body.extend_from_slice(image);
    let _ = write!(body, "\r\n--{b}--\r\n");
    Ok((format!("multipart/form-data; boundary={b}"), body))
}
