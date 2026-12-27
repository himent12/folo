//! JSON over HTTPS for provider APIs: a bearer key per call, timeouts for interactive use, a bounded body, and
//! `429 Too Many Requests` (plus idempotent `502`/`503`/`504`) waited out briefly. A request that gets no answer
//! is [`ErrorKind::Unavailable`]; any answer, whatever its status, is a [`Reply`] for the provider to map.
//!
//! Keys travel only in the `Authorization` header, never in a URL, so a transport error (which may quote the URL)
//! cannot carry one, and a key a provider echoes in an answer is blanked out of every message made from it,
//! however the body spells it ([`Reply::scrub`]; so is any other credential the request carried via
//! [`Api::post_with_secrets`]). The body itself is read as it came: the ids in it are used again.

use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use http::Method;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderValue, RETRY_AFTER};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::{Error, ErrorKind, Result};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const STATUS_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_BODY: u64 = 16 * 1024 * 1024;
const MAX_ERROR_BODY: u64 = 1024 * 1024;
const STATUS_DRAIN_BYTES: u64 = 16 * 1024;
const MAX_ATTEMPTS: u32 = 3;
const MAX_WAIT: Duration = Duration::from_secs(10);
const MAX_TOTAL_WAIT: Duration = Duration::from_secs(20);
const DEFAULT_WAIT: Duration = Duration::from_secs(2);

/// One provider's API: a connection pool with its timeouts, and the provider's name for messages.
#[derive(Clone, Debug)]
pub(crate) struct Api {
    agent: ureq::Agent,
    service: &'static str,
}

/// An answer: its status and its body, as it came.
#[derive(Clone)]
pub(crate) struct Reply {
    pub status: u16,
    pub body: Vec<u8>,
    service: &'static str,
    secrets: Vec<String>,
}

// Not derived: the secrets must not reach a log through `{:?}`, and the body may spell them.
impl std::fmt::Debug for Reply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reply")
            .field("status", &self.status)
            .field("body_bytes", &self.body.len())
            .field("service", &self.service)
            .finish_non_exhaustive()
    }
}

impl Reply {
    /// A `2xx` answer.
    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }

    /// `text` for a person, read out of the body (decoded), with every credential the request carried blanked out.
    pub fn scrub(&self, text: &str) -> String {
        crate::scrub(text, self.secrets.iter().map(String::as_str))
    }

    /// The body, parsed; [`ErrorKind::Unavailable`] when it is not what the provider documents.
    pub fn json<T: DeserializeOwned>(&self) -> Result<T> {
        serde_json::from_slice(&self.body).map_err(|e| {
            Error::new(
                ErrorKind::Unavailable,
                format!("{} answered something unexpected: {}", self.service, self.scrub(&e.to_string())),
            )
        })
    }
}

impl Api {
    /// A client of `service` (never follows redirects so bearer keys and worker tokens cannot be forwarded).
    pub fn new(service: &'static str) -> Api {
        Self::with_timeout(service, REQUEST_TIMEOUT)
    }

    pub(crate) fn with_timeout(service: &'static str, timeout: Duration) -> Api {
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .max_redirects_will_error(false)
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_global(Some(timeout))
            .tls_config(folo_client::ureq_tls_config())
            .build()
            .into();
        Api { agent, service }
    }

    fn json_call<B: Serialize + ?Sized>(
        &self,
        method: Method,
        url: &str,
        key: &str,
        headers: &[(&str, &str)],
        body: &B,
        secrets: &[&str],
    ) -> Result<Reply> {
        let json = serde_json::to_vec(body).expect("request bodies serialize");
        self.call(method, url, key, headers, Some(("application/json", &json)), secrets)
    }

    pub fn get(&self, url: &str, key: &str) -> Result<Reply> {
        self.call(Method::GET, url, key, &[], None, &[])
    }

    pub fn get_with_headers(
        &self,
        url: &str,
        key: &str,
        headers: &[(&str, &str)],
        secrets: &[&str],
    ) -> Result<Reply> {
        self.call(Method::GET, url, key, headers, None, secrets)
    }

    pub fn post<B: Serialize + ?Sized>(&self, url: &str, key: &str, body: &B) -> Result<Reply> {
        self.json_call(Method::POST, url, key, &[], body, &[])
    }

    pub fn post_with_secrets<B: Serialize + ?Sized>(
        &self,
        url: &str,
        key: &str,
        body: &B,
        secrets: &[&str],
    ) -> Result<Reply> {
        self.json_call(Method::POST, url, key, &[], body, secrets)
    }

    pub fn post_with_headers<B: Serialize + ?Sized>(
        &self,
        url: &str,
        key: &str,
        headers: &[(&str, &str)],
        body: &B,
        secrets: &[&str],
    ) -> Result<Reply> {
        self.json_call(Method::POST, url, key, headers, body, secrets)
    }

    pub fn put_with_headers<B: Serialize + ?Sized>(
        &self,
        url: &str,
        key: &str,
        headers: &[(&str, &str)],
        body: &B,
        secrets: &[&str],
    ) -> Result<Reply> {
        self.json_call(Method::PUT, url, key, headers, body, secrets)
    }

    pub fn post_form(&self, url: &str, form_body: &str, secrets: &[&str]) -> Result<Reply> {
        self.call(
            Method::POST,
            url,
            "",
            &[],
            Some(("application/x-www-form-urlencoded", form_body.as_bytes())),
            secrets,
        )
    }

    pub fn delete(&self, url: &str, key: &str) -> Result<Reply> {
        self.call(Method::DELETE, url, key, &[], None, &[])
    }

    pub fn delete_with_headers(
        &self,
        url: &str,
        key: &str,
        headers: &[(&str, &str)],
        secrets: &[&str],
    ) -> Result<Reply> {
        self.call(Method::DELETE, url, key, headers, None, secrets)
    }

    fn call(
        &self,
        method: Method,
        url: &str,
        key: &str,
        headers: &[(&str, &str)],
        body: Option<(&str, &[u8])>,
        extra_secrets: &[&str],
    ) -> Result<Reply> {
        let (mut waited, mut attempt) = (Duration::ZERO, 1);
        loop {
            let res = self
                .send(&method, url, key, headers, body)
                .map_err(|e| self.unavailable(e, key, extra_secrets))?;
            let status = res.status().as_u16();
            if should_retry(&method, status)
                && attempt < MAX_ATTEMPTS
                && let Some(wait) = retry_wait_at(res.headers().get(RETRY_AFTER), waited, SystemTime::now())
            {
                std::thread::sleep(wait);
                waited += wait;
                attempt += 1;
                continue;
            }
            let body = if (200..300).contains(&status) {
                res.into_body()
                    .with_config()
                    .limit(MAX_BODY)
                    .read_to_vec()
                    .map_err(|e| self.unavailable(e, key, extra_secrets))?
            } else {
                let mut bytes = Vec::new();
                let _ = std::io::Read::read_to_end(
                    &mut std::io::Read::take(res.into_body().into_reader(), MAX_ERROR_BODY),
                    &mut bytes,
                );
                bytes
            };
            let secrets =
                std::iter::once(key).chain(extra_secrets.iter().copied()).map(str::to_string).collect();
            return Ok(Reply { status, body, service: self.service, secrets });
        }
    }

    fn send(
        &self,
        method: &Method,
        url: &str,
        key: &str,
        headers: &[(&str, &str)],
        body: Option<(&str, &[u8])>,
    ) -> std::result::Result<http::Response<ureq::Body>, ureq::Error> {
        let mut request = http::Request::builder().method(method).uri(url).header(ACCEPT, "application/json");
        if !key.is_empty() {
            request = request.header(AUTHORIZATION, format!("Bearer {key}"));
        }
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        match body {
            Some((ct, data)) => self.agent.run(request.header(CONTENT_TYPE, ct).body(data)?),
            None => self.agent.run(request.body(())?),
        }
    }

    fn unavailable(&self, e: ureq::Error, key: &str, extra_secrets: &[&str]) -> Error {
        let why = crate::scrub(&e.to_string(), std::iter::once(key).chain(extra_secrets.iter().copied()));
        Error::new(
            ErrorKind::Unavailable,
            format!("{} does not answer ({why}); check this machine's internet connection", self.service),
        )
    }
}

/// `429` was not acted on so every method may be retried; `502`/`503`/`504` only for idempotent methods.
fn should_retry(method: &Method, status: u16) -> bool {
    status == 429
        || (matches!(*method, Method::GET | Method::DELETE | Method::HEAD | Method::PUT)
            && matches!(status, 502..=504))
}

fn status_agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_global(Some(STATUS_TIMEOUT))
            .tls_config(folo_client::ureq_tls_config())
            .build()
            .into()
    })
}

/// The status `GET url` is answered with, redirects followed, without credentials. Drains only a tiny body
/// prefix so small responses recycle their pooled keep-alive connection while large archives are not fetched.
pub(crate) fn status_of(url: &str) -> std::result::Result<u16, String> {
    let res = status_agent().get(url).call().map_err(|e| e.to_string())?;
    let status = res.status().as_u16();
    let known_len = res
        .headers()
        .get(http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok());
    if known_len.is_none_or(|len| len <= STATUS_DRAIN_BYTES) {
        let mut reader = std::io::Read::take(res.into_body().into_reader(), STATUS_DRAIN_BYTES + 1);
        let _ = std::io::copy(&mut reader, &mut std::io::sink());
    }
    Ok(status)
}

fn retry_wait_at(retry_after: Option<&HeaderValue>, waited: Duration, now: SystemTime) -> Option<Duration> {
    let asked = retry_after
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .and_then(|s| {
            (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                .then(|| s.parse::<u64>().ok())
                .flatten()
                .map(Duration::from_secs)
                .or_else(|| parse_http_date(s).map(|at| at.duration_since(now).unwrap_or(Duration::ZERO)))
        })
        .unwrap_or(DEFAULT_WAIT);
    let wait = asked.min(MAX_WAIT);
    (waited + wait <= MAX_TOTAL_WAIT).then_some(wait)
}

fn parse_digits<T: std::str::FromStr>(s: &str, min: usize, max: usize) -> Option<T> {
    ((min..=max).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse().ok())
        .flatten()
}

/// Parses an RFC 9110 §5.6.7 HTTP-date (`IMF-fixdate`, `RFC 850`, or `asctime`) as a UTC [`SystemTime`].
fn parse_http_date(s: &str) -> Option<SystemTime> {
    const SHORT: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const LONG: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
    const MONTHS: [&str; 12] =
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let month_of = |m: &str| MONTHS.iter().position(|&x| x == m).map(|i| i as u32 + 1);
    fn split3(s: &str, sep: char) -> Option<(&str, &str, &str)> {
        let mut it = s.split(sep);
        let (a, b, c) = (it.next()?, it.next()?, it.next()?);
        it.next().is_none().then_some((a, b, c))
    }
    let (day, month, year, hms): (u32, u32, i32, &str) = if let Some((wday, rest)) = s.split_once(", ") {
        let parts: Vec<&str> = rest.split_ascii_whitespace().collect();
        match parts.as_slice() {
            [dmy, hms, "GMT"] if LONG.contains(&wday) => {
                let (d, m, y) = split3(dmy, '-')?;
                let yy: i32 = parse_digits(y, 2, 2)?;
                (parse_digits(d, 2, 2)?, month_of(m)?, if yy >= 70 { 1900 + yy } else { 2000 + yy }, hms)
            }
            [d, m, y, hms, "GMT"] if SHORT.contains(&wday) => {
                (parse_digits(d, 2, 2)?, month_of(m)?, parse_digits(y, 4, 4)?, hms)
            }
            _ => return None,
        }
    } else {
        match s.split_ascii_whitespace().collect::<Vec<_>>().as_slice() {
            [wday, m, d, hms, y] if SHORT.contains(wday) => {
                (parse_digits(d, 1, 2)?, month_of(m)?, parse_digits(y, 4, 4)?, hms)
            }
            _ => return None,
        }
    };
    let (h, min, sec) = split3(hms, ':')?;
    let (hour, minute, second): (u32, u32, u32) =
        (parse_digits(h, 2, 2)?, parse_digits(min, 2, 2)?, parse_digits(sec, 2, 2)?);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let max_day =
        [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month as usize - 1];
    if hour > 23 || minute > 59 || second > 59 || day == 0 || day > max_day {
        return None;
    }
    // Howard Hinnant's civil-from-days inverse (days since 1970-01-01).
    let y = i64::from(year) - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let (m, d) = (u64::from(month), u64::from(day));
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let days = era * 146_097 + (yoe * 365 + yoe / 4 - yoe / 100 + doy) as i64 - 719_468;
    let secs = days
        .checked_mul(86_400)?
        .checked_add(i64::from(hour) * 3_600 + i64::from(minute) * 60 + i64::from(second))?;
    if secs >= 0 {
        UNIX_EPOCH.checked_add(Duration::from_secs(secs as u64))
    } else {
        Some(UNIX_EPOCH.checked_sub(Duration::from_secs(secs.unsigned_abs())).unwrap_or(UNIX_EPOCH))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Answer, Fixture};

    #[test]
    fn retry_waits_and_http_date_parsing() {
        let now = UNIX_EPOCH + Duration::from_secs(1_792_567_680); // 2026-10-21T07:28:00Z
        for (hdr, waited_s, want) in [
            (Some("3"), 0, Some(Duration::from_secs(3))),
            (Some("0"), 0, Some(Duration::ZERO)),
            (Some("3600"), 0, Some(MAX_WAIT)),
            (Some("+5"), 0, Some(DEFAULT_WAIT)),
            (None, 0, Some(DEFAULT_WAIT)),
            (Some("Wed, 21 Oct 2026 07:28:04 GMT"), 0, Some(Duration::from_secs(4))),
            (Some("Wed, 21 Oct 2026 07:27:55 GMT"), 0, Some(Duration::ZERO)),
            (Some("Wednesday, 21-Oct-26 07:28:06 GMT"), 0, Some(Duration::from_secs(6))),
            (Some("Wed Oct 21 07:28:07 2026"), 0, Some(Duration::from_secs(7))),
            (Some("Sat, 29 Feb 2025 00:00:00 GMT"), 0, Some(DEFAULT_WAIT)),
            (Some("10"), 15, None),
            (Some("5"), 15, Some(Duration::from_secs(5))),
        ] {
            let v = hdr.map(HeaderValue::from_static);
            assert_eq!(retry_wait_at(v.as_ref(), Duration::from_secs(waited_s), now), want, "{hdr:?}");
        }
        assert!(parse_http_date("Thu, 29 Feb 2024 00:00:00 GMT").is_some());
    }

    #[test]
    fn retries_429_and_idempotent_5xx_redirects_and_scrubbing() {
        let api = Api::new("Test");
        let retry = |s| Answer::empty(s).header("Retry-After", "0");

        let f = Fixture::serve(vec![retry(429), Answer::json(200, r#"{"echo":"rpa_SECRET"}"#)]);
        let reply = api.post(&f.url("/things"), "rpa_SECRET", &serde_json::json!({ "a": 1 })).unwrap();
        assert_eq!((reply.status, reply.scrub("rpa_SECRET").as_str()), (200, "[redacted]"));
        assert_eq!(f.requests().len(), 2);
        assert_eq!(f.requests()[0].header("authorization"), Some("Bearer rpa_SECRET"));

        let f = Fixture::serve(vec![retry(429), retry(429), retry(429), Answer::json(200, "{}")]);
        assert_eq!(
            (api.get(&f.url("/x"), "k").unwrap().status, f.requests().len()),
            (429, MAX_ATTEMPTS as usize)
        );

        let f = Fixture::serve(vec![retry(502), retry(503), Answer::json(200, "{}")]);
        assert_eq!((api.get(&f.url("/items"), "k").unwrap().status, f.requests().len()), (200, 3));
        let f = Fixture::serve(vec![retry(504), Answer::empty(204)]);
        assert_eq!((api.delete(&f.url("/items/1"), "k").unwrap().status, f.requests().len()), (204, 2));
        let f = Fixture::serve(vec![retry(502), Answer::json(200, "{}")]);
        assert_eq!(
            (api.post(&f.url("/launch"), "k", &serde_json::json!({})).unwrap().status, f.requests().len()),
            (502, 1)
        );
        let f = Fixture::serve(vec![Answer::empty(500), Answer::json(200, "{}")]);
        assert_eq!((api.get(&f.url("/x"), "k").unwrap().status, f.requests().len()), (500, 1));

        let e = api.get(&Fixture::hang_up().url("/x"), "rpa_SECRET").unwrap_err();
        assert!(e.kind == ErrorKind::Unavailable && !format!("{e:?}").contains("rpa_SECRET"));
        let f = Fixture::serve(vec![Answer::json(200, "<html>")]);
        assert_eq!(
            api.get(&f.url("/x"), "k").unwrap().json::<serde_json::Value>().unwrap_err().kind,
            ErrorKind::Unavailable
        );

        let target = Fixture::serve(vec![Answer::json(200, "{}")]);
        let redir = Fixture::serve(vec![Answer::empty(302).header("Location", &target.url("/steal"))]);
        assert!(
            api.get(&redir.url("/p"), "rpa_SECRET_KEY").unwrap().status == 302
                && target.requests().is_empty()
        );

        let f = Fixture::serve(vec![Answer::json(401, "x".repeat(MAX_ERROR_BODY as usize + 64 * 1024))]);
        assert_eq!(api.get(&f.url("/p"), "rpa_SECRET_KEY").unwrap().body.len(), MAX_ERROR_BODY as usize);

        let (key, tok) = ("rpa_KEY_SECRET_1234", "wrk_TOKEN+SECRET/5678");
        let f = Fixture::serve(vec![Answer::json(400, format!(r#"{{"error":"bad {tok} {key}"}}"#))]);
        let r = api.post_with_secrets(&f.url("/p"), key, &serde_json::json!({}), &[tok]).unwrap();
        let text = r.scrub(&String::from_utf8_lossy(&r.body));
        assert!(!text.contains(tok) && !text.contains(key));
        let err = api
            .post_with_secrets(
                &Fixture::hang_up().url(&format!("/p?t={}", folo_client::encode(tok))),
                key,
                &serde_json::json!({}),
                &[tok],
            )
            .unwrap_err();
        assert!(!err.message.contains(tok) && !err.message.contains(&folo_client::encode(tok)));
    }

    #[test]
    fn status_of_reuses_keep_alive_without_credentials() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        assert!(std::ptr::eq(status_agent(), status_agent()));
        let f = Fixture::serve(vec![Answer::json(404, "{}"), Answer::json(200, "ok")]);
        assert_eq!((status_of(&f.url("/install.sh")), status_of(&f.url("/install.sh"))), (Ok(404), Ok(200)));
        assert!(f.requests().iter().all(|r| r.header("authorization").is_none()));
        assert!(status_of(&Fixture::hang_up().url("/x")).is_err());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let accepts = Arc::new(AtomicUsize::new(0));
        let accepts_srv = accepts.clone();
        let srv = std::thread::spawn(move || {
            let mut served = 0usize;
            while served < 2 {
                let (mut stream, _) = listener.accept().unwrap();
                accepts_srv.fetch_add(1, Ordering::SeqCst);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                while served < 2 {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    while {
                        let mut h = String::new();
                        reader.read_line(&mut h).unwrap_or(0) > 0 && h != "\r\n" && h != "\n"
                    } {}
                    served += 1;
                    let conn = if served == 2 { "close" } else { "keep-alive" };
                    let _ = stream.write_all(
                        format!("HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: {conn}\r\n\r\nhello")
                            .as_bytes(),
                    );
                }
            }
        });
        assert_eq!(
            (status_of(&format!("http://{addr}/a")), status_of(&format!("http://{addr}/b"))),
            (Ok(200), Ok(200))
        );
        srv.join().unwrap();
        assert_eq!(accepts.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn https_agents_initiate_tls_client_hello_with_configured_provider() {
        use std::io::Read;
        use std::net::TcpListener;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Instant;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let done_srv = Arc::clone(&done);
        let srv = std::thread::spawn(move || {
            let mut headers = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                match listener.accept() {
                    Ok((mut s, _)) => {
                        let _ = s.set_nonblocking(false);
                        let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut hdr = [0u8; 2];
                        if s.read_exact(&mut hdr).is_ok() {
                            headers.push(hdr);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        if done_srv.load(Ordering::Acquire) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
            headers
        });
        let url = format!("https://{addr}/probe");
        assert!(Api::with_timeout("test", Duration::from_secs(2)).get(&url, "").is_err());
        assert!(status_of(&url).is_err());
        done.store(true, Ordering::Release);
        assert_eq!(
            srv.join().unwrap(),
            vec![[0x16, 0x03]; 2],
            "expected TLS handshake records from aws-lc-rs"
        );
    }
}
