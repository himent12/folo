//! HTTP transport: agents, path encoding, JSON/byte requests, paging, and error decoding.

use std::time::Duration;

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::api::*;

use super::HttpBackend;

/// Unroutable scheme for invalid addresses so ureq rejects them before DNS or connect.
pub(super) const NOT_SENT: &str = "folo-not-sent";

/// Default response body cap for error/health JSON reads (10 MiB).
pub(super) const BODY_LIMIT: u64 = 10 << 20;

/// Decode JSON from a buffered slice so serde compiles one parser per response type (faster builds).
pub(super) fn json<T: DeserializeOwned>(body: &mut ureq::Body, limit: u64) -> Result<T, ureq::Error> {
    let bytes = body.with_config().limit(limit).read_to_vec()?;
    serde_json::from_slice(&bytes).map_err(ureq::Error::Json)
}

pub(super) fn agent(timeout: Option<Duration>) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(2)))
        .timeout_global(timeout)
        .build()
        .into()
}

/// SSE agent: bounds connect/headers by `headers` and per-read silence by `silence`.
pub(super) fn stream_agent(headers: Duration, silence: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(2)))
        .timeout_recv_response(Some(headers))
        .timeout_per_read(Some(silence))
        .build()
        .into()
}

/// Format a server message/hint as a sentence (capitalized, ending in punctuation; backtick names preserved).
pub(super) fn sentence(s: &str) -> String {
    let t = s.trim();
    let mut chars = t.chars();
    let mut out: String = match chars.next() {
        None => return String::new(),
        Some('`') => t.to_string(),
        Some(first) => first.to_uppercase().chain(chars).collect(),
    };
    if !out.ends_with(['.', '!', '?']) {
        out.push('.');
    }
    out
}

/// Error for a `folo serve --token` server (FOLO Desktop cannot send a bearer token).
pub(crate) fn needs_token() -> ApiError {
    ApiError::new("unauthorized", "This server needs a token").with_hint(
        "It was started with `folo serve --token`, and FOLO Desktop can't send one. Start it without `--token`, or connect to another server.",
    )
}

/// 4xx/5xx response without a valid FOLO error body.
pub(super) fn status_error(status: u16) -> ApiError {
    match status {
        401 => needs_token(),
        _ => ApiError::new("http_error", format!("folo serve answered HTTP {status}")).with_status(status),
    }
}

/// Convert FOLO error JSON into an [`ApiError`] with sentence-formatted text.
pub(super) fn server_error(b: folo_api::ErrorBody, status: u16) -> ApiError {
    if b.error.code == "unauthorized" {
        return needs_token();
    }
    ApiError {
        code: b.error.code,
        message: sentence(&b.error.message),
        hint: b.error.hint.as_deref().map(sentence),
        status: Some(status),
    }
}

/// Percent-encode one path segment.
pub(super) fn seg(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Whether `typed` names a valid `http`/`https` server (valid host/IPv6 and optional port 1..=65535).
pub(crate) fn address_ok(typed: &str) -> bool {
    let typed = typed.trim();
    let url = if typed.contains("://") { typed.to_string() } else { format!("http://{typed}") };
    url.parse::<ureq::http::Uri>().is_ok_and(|u| {
        matches!(u.scheme_str(), Some("http" | "https"))
            && u.host().is_some_and(host_ok)
            && u.authority().is_some_and(|a| port_ok(a.as_str()))
    })
}

fn host_ok(host: &str) -> bool {
    match host.strip_prefix('[') {
        Some(v6) => v6.strip_suffix(']').is_some_and(|a| a.parse::<std::net::Ipv6Addr>().is_ok()),
        None => !host.is_empty(),
    }
}

fn port_ok(authority: &str) -> bool {
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let after_host = match host_port.strip_prefix('[') {
        Some(v6) => v6.split_once(']').map_or("", |(_, rest)| rest),
        None => host_port.find(':').map_or("", |i| &host_port[i..]),
    };
    match after_host.strip_prefix(':') {
        None => after_host.is_empty(),
        Some(port) => {
            !port.is_empty()
                && port.bytes().all(|b| b.is_ascii_digit())
                && port.parse::<u16>().is_ok_and(|p| p > 0)
        }
    }
}

impl HttpBackend {
    pub(super) fn url(&self, path: &str) -> String {
        match &self.not_an_address {
            Some(_) => format!("{NOT_SENT}:///api{path}"),
            None => format!("{}/api{path}", self.base),
        }
    }

    pub(super) fn unreachable(&self, _e: &ureq::Error) -> ApiError {
        if let Some(typed) = &self.not_an_address {
            let what = if typed.is_empty() { "An empty address".to_string() } else { typed.clone() };
            return ApiError::new("server_unreachable", format!("{what} {NOT_AN_ADDRESS}"))
                .with_hint("Type it as http://host:port, like http://127.0.0.1:7878.");
        }
        ApiError::new("server_unreachable", format!("Could not reach folo serve at {}", self.host()))
            .with_hint("Start it with `folo serve`, or switch to the built-in demo in Settings.")
    }

    #[cfg(test)]
    pub(super) fn address_ok(&self) -> bool {
        self.not_an_address.is_none()
    }

    pub(super) fn host(&self) -> String {
        self.base.trim_start_matches("http://").trim_start_matches("https://").to_string()
    }

    /// Scheme + host + port only (never logs path, query, or userinfo, which may contain tokens).
    pub(super) fn origin(&self) -> String {
        let uri = self.base.parse::<ureq::http::Uri>().ok();
        let (scheme, host) =
            uri.as_ref().map_or(("", ""), |u| (u.scheme_str().unwrap_or(""), u.host().unwrap_or("")));
        let port = uri.as_ref().and_then(|u| u.port_u16()).map(|p| format!(":{p}")).unwrap_or_default();
        format!("{scheme}://{host}{port}")
    }

    pub(super) fn not_folo(&self, status: u16) -> ApiError {
        eprintln!("{}", self.not_folo_log(status));
        let authority = self.base.find("://").map_or(0, |i| i + 3);
        let hint = match self.base[authority..].find('/') {
            Some(path) => format!(
                "Check the address: folo serve answers at its base address. Try {}.",
                &self.base[..authority + path]
            ),
            None => "Check the address: it should be folo serve's base address, like http://127.0.0.1:7878."
                .into(),
        };
        ApiError::new("not_folo", format!("{} answered HTTP {status}, but not as a FOLO server", self.host()))
            .with_hint(hint)
    }

    pub(super) fn not_folo_log(&self, status: u16) -> String {
        format!("folo-desktop: {} answered HTTP {status}, not as a FOLO server", self.origin())
    }

    /// Decode a >=400 HTTP response into an [`ApiError`].
    pub(super) fn error_response(&self, mut resp: ureq::http::Response<ureq::Body>) -> ApiError {
        let status = resp.status().as_u16();
        match json::<folo_api::ErrorBody>(resp.body_mut(), BODY_LIMIT).ok() {
            Some(b) => server_error(b, status),
            None => status_error(status),
        }
    }

    /// Reject >=400 responses via [`Self::error_response`], passing successful responses through.
    pub(super) fn check_status(
        &self,
        resp: ureq::http::Response<ureq::Body>,
    ) -> ApiResult<ureq::http::Response<ureq::Body>> {
        if resp.status().as_u16() >= 400 { Err(self.error_response(resp)) } else { Ok(resp) }
    }

    pub(super) fn decode<T: DeserializeOwned>(
        &self,
        mut resp: ureq::http::Response<ureq::Body>,
    ) -> ApiResult<T> {
        let status = resp.status().as_u16();
        if status >= 400 {
            return Err(self.error_response(resp));
        }
        if status == 204 {
            return serde_json::from_slice(b"null").map_err(|e| ApiError::new("bad_response", e.to_string()));
        }
        json(resp.body_mut(), 256 << 20)
            .map_err(|e| self.body_failed(e, "Unexpected response from folo serve: "))
    }

    /// Transport interruption while reading a body maps to `server_unreachable`; malformed bodies to `bad_response`.
    pub(super) fn body_failed(&self, e: ureq::Error, what: &str) -> ApiError {
        match e {
            ureq::Error::Io(_) | ureq::Error::Timeout(_) | ureq::Error::ConnectionFailed => {
                self.unreachable(&e)
            }
            e => ApiError::new("bad_response", format!("{what}{e}")),
        }
    }

    fn finish<T: DeserializeOwned>(
        &self,
        res: Result<ureq::http::Response<ureq::Body>, ureq::Error>,
    ) -> ApiResult<T> {
        self.decode(res.map_err(|e| self.unreachable(&e))?)
    }

    pub(super) fn get<T: DeserializeOwned>(&self, path: &str) -> ApiResult<T> {
        self.finish(self.agent.get(&self.url(path)).call())
    }

    pub(super) fn get_bytes(&self, path: &str, limit: u64) -> ApiResult<Vec<u8>> {
        let mut resp =
            self.check_status(self.agent.get(&self.url(path)).call().map_err(|e| self.unreachable(&e))?)?;
        resp.body_mut().with_config().limit(limit).read_to_vec().map_err(|e| self.body_failed(e, ""))
    }

    pub(super) fn get_with_header<T: DeserializeOwned>(
        &self,
        path: &str,
        header: &str,
    ) -> ApiResult<(T, Option<String>)> {
        let resp = self.agent.get(&self.url(path)).call().map_err(|e| self.unreachable(&e))?;
        let hdr = resp
            .headers()
            .get(header)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Ok((self.decode(resp)?, hdr))
    }

    /// Fetch up to `limit` (default 100) items across server pages capped at 1000 each.
    pub(super) fn paged<P: DeserializeOwned, T>(
        &self,
        offset: u32,
        limit: u32,
        mut make_path: impl FnMut(u64, u64) -> String,
        mut split: impl FnMut(P) -> (u64, Vec<T>),
    ) -> ApiResult<(u64, Vec<T>)> {
        let want = if limit == 0 { 100 } else { limit } as u64;
        let mut items = Vec::new();
        let mut total;
        let mut cur = offset as u64;
        loop {
            let chunk = (want - items.len() as u64).min(1000);
            let (t, page_items) = split(self.get::<P>(&make_path(cur, chunk))?);
            total = t;
            let n = page_items.len() as u64;
            items.extend(page_items);
            cur += n;
            if n == 0 || items.len() as u64 >= want || cur >= total {
                break;
            }
        }
        Ok((total, items))
    }

    pub(super) fn post<B: Serialize, T: DeserializeOwned>(&self, path: &str, body: &B) -> ApiResult<T> {
        self.finish(self.agent.post(&self.url(path)).send_json(body))
    }

    /// POST with a 10-minute timeout for slow server operations (indexing, image generation, val).
    pub(super) fn post_slow<B: Serialize, T: DeserializeOwned>(&self, path: &str, body: &B) -> ApiResult<T> {
        self.finish(agent(Some(Duration::from_secs(600))).post(&self.url(path)).send_json(body))
    }

    pub(super) fn post_empty<T: DeserializeOwned>(&self, path: &str) -> ApiResult<T> {
        self.finish(self.agent.post(&self.url(path)).header("Content-Type", "application/json").send("{}"))
    }

    pub(super) fn put<B: Serialize, T: DeserializeOwned>(&self, path: &str, body: &B) -> ApiResult<T> {
        self.finish(self.agent.put(&self.url(path)).send_json(body))
    }

    pub(super) fn delete<T: DeserializeOwned>(&self, path: &str) -> ApiResult<T> {
        self.finish(self.agent.delete(&self.url(path)).call())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_segments_are_encoded() {
        assert_eq!(seg("ds_8f2c"), "ds_8f2c");
        assert_eq!(seg("a b/c"), "a%20b%2Fc");
    }

    #[test]
    fn server_messages_read_as_sentences() {
        assert_eq!(sentence("the dataset has no training images"), "The dataset has no training images.");
        assert_eq!(sentence("  'D:/x' does not exist. "), "'D:/x' does not exist.");
        assert_eq!(sentence("`claude` printed no result"), "`claude` printed no result.");
        assert_eq!(sentence("étiquettes manquantes!"), "Étiquettes manquantes!");
        assert_eq!(sentence(""), "");
    }
}
