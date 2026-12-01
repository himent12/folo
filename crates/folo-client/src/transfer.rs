//! Chunked, resumable file [`upload`] and [`download`] over [`Client`] (`docs/API.md`, `docs/CLOUD.md`), retrying
//! transient failures ([`Error::is_transient`]) while keeping memory at roughly one part.

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use folo_api::{ApiError, CreateUpload, TransferProgress, Upload, UploadCreated, Uploaded};
use http::StatusCode;

use crate::{Client, Error, StreamError, StreamedPart, encode};

/// Largest part sent or fetched (capped by `Upload.max_part_bytes` on upload).
pub const PART_BYTES: u64 = 8 * 1024 * 1024;
/// Tries of one request before a transient failure counts as final.
pub const ATTEMPTS: u32 = 6;
/// Times a download restarts when the remote file is replaced mid-transfer.
pub const RESTARTS: u32 = 3;
/// Maximum remaining bytes fetched in a single streamed request after part 0.
pub const REST_MAX_BYTES: u64 = 192 * 1024 * 1024;
/// Target arrival window for single-request remainder streaming.
pub const REST_WITHIN: Duration = Duration::from_secs(30);
/// Wait before the first retry ([`Control::backoff`]); doubles up to `MAX_BACKOFF`.
pub const FIRST_BACKOFF: Duration = Duration::from_millis(500);
const MAX_BACKOFF: Duration = Duration::from_secs(8);
const STOP_POLL: Duration = Duration::from_millis(50);

/// Why a transfer did not finish.
#[derive(Debug)]
pub enum TransferError {
    /// The caller asked it to stop ([`Control::stop`]).
    Stopped,
    /// A non-transient error or a transient failure that exhausted retries.
    Failed(Error),
    /// The file was replaced every time it was fetched ([`RESTARTS`] restarts).
    Replaced,
    /// The stream could not be produced, or the destination file could not be written.
    Io(std::io::Error),
}

impl From<StreamError> for TransferError {
    fn from(e: StreamError) -> Self {
        match e {
            StreamError::Stopped => Self::Stopped,
            StreamError::Http(e) => Self::Failed(e),
            StreamError::Io(e) => Self::Io(e),
        }
    }
}

impl std::fmt::Display for TransferError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stopped => f.write_str("the transfer was stopped"),
            Self::Failed(e) => write!(f, "{e}"),
            Self::Replaced => {
                write!(f, "the file was replaced {} times while it was downloaded", RESTARTS + 1)
            }
            Self::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for TransferError {}

/// Callbacks and retry settings for a transfer.
pub struct Control<'a> {
    /// Called after every part with bytes moved so far (`total_bytes` 0 when unknown).
    pub progress: &'a mut dyn FnMut(TransferProgress),
    /// Polled before every part and during retry backoff; `true` aborts with [`TransferError::Stopped`].
    pub stop: &'a dyn Fn() -> bool,
    /// Wait before the first retry ([`FIRST_BACKOFF`] in production; shorter in tests).
    pub backoff: Duration,
}

/// What [`download`] fetched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Downloaded {
    /// Length of the file.
    pub bytes: u64,
    /// The ETag of the version fetched, quoted as the server sent it.
    pub etag: String,
}

/// Sends what `write` produces as upload `req` and completes it (returning an existing upload immediately on
/// fingerprint hit). Cleans up the upload session on error or stop.
pub fn upload(
    client: &Client,
    req: &CreateUpload,
    write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
    ctl: &mut Control<'_>,
) -> Result<Uploaded, TransferError> {
    let session = match retry(ctl, || client.post::<_, UploadCreated>("/uploads", req))? {
        UploadCreated { existing: Some(existing), .. } => return Ok(existing),
        UploadCreated { upload: Some(u), .. } => u,
        UploadCreated { upload: None, existing: None } => {
            return Err(TransferError::Failed(
                client.bad_gateway("POST /api/uploads answered neither an upload nor what exists"),
            ));
        }
    };
    let id = encode(&session.id);
    let result = send(client, &session, req, write, ctl).and_then(|()| complete(client, &id, req, ctl));
    if result.is_err() {
        let _ = client.delete(&format!("/uploads/{id}"));
    }
    result
}

fn send(
    client: &Client,
    session: &Upload,
    req: &CreateUpload,
    write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
    ctl: &mut Control<'_>,
) -> Result<(), TransferError> {
    let size = session.max_part_bytes.clamp(1, PART_BYTES) as usize;
    let mut parts = Parts {
        client,
        id: encode(&session.id),
        size,
        buf: Vec::with_capacity(size),
        next: session.part,
        sent: session.received_bytes,
        total: req.bytes.unwrap_or(0),
        ctl,
        failure: None,
    };
    let written = write(&mut parts);
    if let Some(failure) = parts.failure.take() {
        return Err(failure);
    }
    written.map_err(TransferError::Io)?;
    if !parts.buf.is_empty() {
        parts.send_buffered()?;
    }
    Ok(())
}

fn complete(
    client: &Client,
    id: &str,
    req: &CreateUpload,
    ctl: &mut Control<'_>,
) -> Result<Uploaded, TransferError> {
    let mut lost = false;
    let completed = retry(ctl, || {
        client.post_empty(&format!("/uploads/{id}/complete")).inspect_err(|e| lost |= e.is_transient())
    });
    match completed {
        Err(TransferError::Failed(e))
            if lost && e.code() == "upload_not_found" && req.fingerprint.is_some() =>
        {
            match retry(ctl, || client.post::<_, UploadCreated>("/uploads", req))? {
                UploadCreated { existing: Some(existing), .. } => Ok(existing),
                created => {
                    if let Some(u) = created.upload {
                        let _ = client.delete(&format!("/uploads/{}", encode(&u.id)));
                    }
                    Err(TransferError::Failed(e))
                }
            }
        }
        other => other,
    }
}

struct Parts<'c, 'a> {
    client: &'c Client,
    id: String,
    size: usize,
    buf: Vec<u8>,
    next: u32,
    sent: u64,
    total: u64,
    ctl: &'c mut Control<'a>,
    failure: Option<TransferError>,
}

impl Parts<'_, '_> {
    fn send_buffered(&mut self) -> Result<(), TransferError> {
        if (self.ctl.stop)() {
            return Err(TransferError::Stopped);
        }
        self.put(self.next)?;
        self.next += 1;
        self.sent += self.buf.len() as u64;
        self.buf.clear();
        (self.ctl.progress)(TransferProgress { done_bytes: self.sent, total_bytes: self.total });
        Ok(())
    }

    fn put(&mut self, n: u32) -> Result<(), TransferError> {
        let path = format!("/uploads/{}/parts/{n}", self.id);
        let status_path = format!("/uploads/{}", self.id);
        let expected_bytes = self.sent.saturating_add(self.buf.len() as u64);
        let (mut wait, mut attempt) = (self.ctl.backoff, 1);
        loop {
            let e = match self.client.put::<Upload>(&path, &self.buf) {
                Ok(_) => return Ok(()),
                Err(e) if e.is_transient() && attempt < ATTEMPTS => e,
                Err(e) => return Err(TransferError::Failed(e)),
            };
            attempt += 1;
            pause(self.ctl, &mut wait)?;
            match self.client.get::<Upload>(&status_path) {
                Ok(u) if u.part == n + 1 && u.received_bytes == expected_bytes => return Ok(()),
                Ok(u) if u.part == n && u.received_bytes == self.sent => {}
                Ok(u) => {
                    let message = if u.part == n + 1 || u.part == n {
                        format!(
                            "the server has {} bytes at part {} of the upload, expected {} (or {})",
                            u.received_bytes, u.part, expected_bytes, self.sent
                        )
                    } else {
                        format!("the server expects part {} of the upload, the stream is at part {n}", u.part)
                    };
                    return Err(TransferError::Failed(Error {
                        status: Some(StatusCode::CONFLICT),
                        error: ApiError {
                            code: "upload_conflict".into(),
                            message,
                            hint: Some(format!(
                                "start the upload again (the failed part: {})",
                                e.error.message
                            )),
                        },
                    }));
                }
                Err(e) if e.is_transient() => {}
                Err(e) => return Err(TransferError::Failed(e)),
            }
        }
    }
}

impl Write for Parts<'_, '_> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.failure.is_some() {
            return Err(std::io::Error::other("the upload failed"));
        }
        let n = data.len().min(self.size - self.buf.len());
        self.buf.extend_from_slice(&data[..n]);
        if self.buf.len() == self.size
            && let Err(e) = self.send_buffered()
        {
            self.failure = Some(e);
            return Err(std::io::Error::other("the upload failed"));
        }
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Fetches `GET /api{path}` into `dest` via `Range` + `If-Match`, restarting up to [`RESTARTS`] times if the file
/// changes mid-download, and atomically renaming the temporary sibling file into place.
pub fn download(
    client: &Client,
    path: &str,
    dest: &Path,
    ctl: &mut Control<'_>,
) -> Result<Downloaded, TransferError> {
    let tmp = temp_path(dest);
    let fetched = fetch(client, path, &tmp, ctl)
        .and_then(|d| std::fs::rename(&tmp, dest).map(|()| d).map_err(TransferError::Io));
    if fetched.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    fetched
}

/// Removes leftover `.<name>.<pid>.<n>.download` temporary files in `dir`.
pub fn remove_partial(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for path in entries.flatten().map(|e| e.path()) {
        if path.file_name().is_some_and(|n| {
            let s = n.to_string_lossy();
            s.starts_with('.') && s.ends_with(".download")
        }) {
            let _ = std::fs::remove_file(&path);
        }
    }
}

fn temp_path(dest: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let name = dest.file_name().map_or_else(Default::default, |n| n.to_string_lossy());
    dest.with_file_name(format!(
        ".{name}.{}.{}.download",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ))
}

fn fetch(
    client: &Client,
    path: &str,
    tmp: &Path,
    ctl: &mut Control<'_>,
) -> Result<Downloaded, TransferError> {
    let mut whole: Option<u64> = None;
    'version: for _ in 0..=RESTARTS {
        let mut file = std::fs::File::create(tmp).map_err(TransferError::Io)?;
        let (mut etag, mut expected_total, mut done) = (None::<String>, None::<u64>, 0u64);
        let mut rest = whole.take();
        loop {
            if (ctl.stop)() {
                return Err(TransferError::Stopped);
            }
            let asked = Instant::now();
            let if_match = etag.as_deref().filter(|e| !e.is_empty());
            let answer = match rest.take() {
                Some(end) => match client.get_range_to(path, done..end, if_match, &mut file, ctl.stop) {
                    Ok(p) => Ok(p),
                    Err(StreamError::Http(e)) if e.is_transient() => {
                        rewind(&mut file, done)?;
                        continue;
                    }
                    Err(e) => Err(TransferError::from(e)),
                },
                None => fetch_part(client, path, done..done + PART_BYTES, if_match, &mut file, done, ctl),
            };
            let part = match answer {
                Ok(p) => p,
                Err(TransferError::Failed(e))
                    if e.status == Some(StatusCode::PRECONDITION_FAILED)
                        || (e.status == Some(StatusCode::RANGE_NOT_SATISFIABLE) && done > 0) =>
                {
                    continue 'version;
                }
                Err(TransferError::Failed(e)) if e.status == Some(StatusCode::RANGE_NOT_SATISFIABLE) => {
                    let (headers, bytes) = retry(ctl, || client.get_bytes(path))?;
                    file.write_all(&bytes).map_err(TransferError::Io)?;
                    file.sync_all().map_err(TransferError::Io)?;
                    let len = bytes.len() as u64;
                    (ctl.progress)(TransferProgress { done_bytes: len, total_bytes: len });
                    let etag =
                        headers.get(http::header::ETAG).and_then(|v| v.to_str().ok()).unwrap_or_default();
                    return Ok(Downloaded { bytes: len, etag: etag.to_string() });
                }
                Err(e) => return Err(e),
            };
            if part.written == 0 && done < part.total {
                return Err(TransferError::Failed(client.bad_gateway("a range of the file came back empty")));
            }
            if expected_total.is_some_and(|t| t != part.total)
                || etag.as_deref().is_some_and(|e| e != part.etag)
            {
                continue 'version;
            }
            expected_total.get_or_insert(part.total);
            let first = done == 0;
            done += part.written;
            (ctl.progress)(TransferProgress { done_bytes: done, total_bytes: part.total });
            let version = etag.get_or_insert(part.etag);
            if done >= part.total {
                file.sync_all().map_err(TransferError::Io)?;
                return Ok(Downloaded { bytes: done, etag: version.clone() });
            }
            let (got, took) = (part.written, asked.elapsed());
            if first && rest_fits(part.total - done, got, took) {
                rest = Some(part.total);
                whole = rest_fits(part.total, got, took).then_some(part.total);
            }
        }
    }
    Err(TransferError::Replaced)
}

fn fetch_part(
    client: &Client,
    path: &str,
    range: std::ops::Range<u64>,
    etag: Option<&str>,
    file: &mut std::fs::File,
    done: u64,
    ctl: &Control<'_>,
) -> Result<StreamedPart, TransferError> {
    let (mut wait, mut attempt) = (ctl.backoff, 1);
    loop {
        match client.get_range_to(path, range.clone(), etag, file, ctl.stop) {
            Ok(p) => return Ok(p),
            Err(StreamError::Http(e)) if e.is_transient() && attempt < ATTEMPTS => {
                rewind(file, done)?;
                attempt += 1;
                pause(ctl, &mut wait)?;
            }
            Err(e) => return Err(TransferError::from(e)),
        }
    }
}

fn rewind(file: &mut std::fs::File, pos: u64) -> Result<(), TransferError> {
    file.set_len(pos).map_err(TransferError::Io)?;
    file.seek(SeekFrom::Start(pos)).map_err(TransferError::Io)?;
    Ok(())
}

fn rest_fits(rest: u64, got: u64, took: Duration) -> bool {
    let rate = got as f64 / took.as_secs_f64().max(1e-3);
    rest <= REST_MAX_BYTES && rest as f64 <= rate * REST_WITHIN.as_secs_f64()
}

fn retry<T>(ctl: &Control<'_>, mut call: impl FnMut() -> crate::Result<T>) -> Result<T, TransferError> {
    let (mut wait, mut attempt) = (ctl.backoff, 1);
    loop {
        match call() {
            Ok(v) => return Ok(v),
            Err(e) if e.is_transient() && attempt < ATTEMPTS => {
                attempt += 1;
                pause(ctl, &mut wait)?;
            }
            Err(e) => return Err(TransferError::Failed(e)),
        }
    }
}

fn pause(ctl: &Control<'_>, wait: &mut Duration) -> Result<(), TransferError> {
    let deadline = Instant::now() + *wait;
    loop {
        if (ctl.stop)() {
            return Err(TransferError::Stopped);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        std::thread::sleep(left.min(STOP_POLL));
    }
    *wait = (*wait * 2).min(MAX_BACKOFF);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{http_resp, serve_raw, serve_raw_recording};

    #[test]
    fn the_rest_is_one_request_when_it_arrives_in_time_and_fits_in_memory() {
        let (mib, secs) = (1024 * 1024, Duration::from_secs_f64);
        assert!(rest_fits(34 * mib, PART_BYTES, secs(1.0)));
        assert!(rest_fits(REST_MAX_BYTES, PART_BYTES, secs(1.0)));
        assert!(!rest_fits(REST_MAX_BYTES + 1, PART_BYTES, secs(0.01)), "more than is held in memory");
        assert!(rest_fits(15 * mib, PART_BYTES, secs(16.0)));
        assert!(!rest_fits(16 * mib, PART_BYTES, secs(16.0)));
        assert!(rest_fits(mib, PART_BYTES, Duration::ZERO));
    }

    #[test]
    fn pause_stops_promptly_when_cancelled_mid_backoff() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            flag.store(true, Ordering::SeqCst);
        });
        let stop_fn = || stop.load(Ordering::SeqCst);
        let ctl = Control { progress: &mut |_| {}, stop: &stop_fn, backoff: Duration::from_secs(10) };
        let mut wait = ctl.backoff;
        let started = Instant::now();
        let result = pause(&ctl, &mut wait);
        stopper.join().unwrap();
        assert!(matches!(result, Err(TransferError::Stopped)));
        assert!(started.elapsed() < Duration::from_secs(2), "pause waited despite stop signal");
    }

    #[test]
    fn download_restarts_when_etag_changes_mid_transfer_and_omits_empty_if_match() {
        let part = |range: &str, etag: Option<&str>, body: &[u8]| {
            let hdrs = match etag {
                Some(e) => format!("Content-Range: bytes {range}\r\nETag: {e}"),
                None => format!("Content-Range: bytes {range}"),
            };
            http_resp("206 Partial Content", &hdrs, body)
        };
        let (base, reqs, srv) = serve_raw_recording(vec![
            part("0-3/10", Some("\"v1\""), b"AAAA"),
            part("4-9/10", Some("\"v2\""), b"BBBBBB"),
            part("0-9/10", Some("\"v2\""), b"CCCCCCCCCC"),
            part("0-3/8", None, b"1111"),
            part("4-7/8", Some("\"v2\""), b"2222"),
            part("0-7/8", Some("\"v2\""), b"33334444"),
        ]);

        let dir = folo_test_support::TestDir::new("client-download-version-check");
        let client = Client::new(&base);
        let stop = || false;

        for (file, bytes, content) in [("m1.folo", 10, &b"CCCCCCCCCC"[..]), ("m2.folo", 8, &b"33334444"[..])]
        {
            let dest = dir.join(file);
            let mut ctl = Control { progress: &mut |_| {}, stop: &stop, backoff: Duration::from_millis(1) };
            let got = download(&client, "/m/weights", &dest, &mut ctl).unwrap();
            assert_eq!(got, Downloaded { bytes, etag: "\"v2\"".into() });
            assert_eq!(std::fs::read(&dest).unwrap(), content);
        }

        srv.join().unwrap();
        let reqs = reqs.lock().unwrap();
        assert!(
            !reqs[4].to_ascii_lowercase().contains("if-match:"),
            "must not send empty If-Match header: {}",
            reqs[4]
        );
    }

    #[test]
    fn get_range_to_rejects_truncated_200_content_length() {
        let (base, srv) = serve_raw(vec![
            b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\nABCD".to_vec(),
        ]);
        let mut out = Vec::new();
        let err = Client::new(&base).get_range_to("/m/weights", 0..10, None, &mut out, || false).unwrap_err();
        srv.join().unwrap();
        assert!(
            matches!(err, StreamError::Http(ref e) if e.status == Some(StatusCode::BAD_GATEWAY) || e.code() == crate::UNREACHABLE),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn upload_part_retry_rejects_received_bytes_mismatch() {
        let make_upload = |part, received_bytes| Upload {
            id: "u_1".into(),
            kind: folo_api::UploadKind::Model,
            name: "m".into(),
            part,
            received_bytes,
            max_part_bytes: 4,
            expires: "2099-01-01T00:00:00Z".into(),
        };
        let wrong = serde_json::to_vec(&make_upload(1, 1)).unwrap();
        let (base, srv) = serve_raw(vec![
            http_resp(
                "503 Service Unavailable",
                "Content-Type: application/json",
                br#"{"error":{"code":"internal","message":"busy"}}"#,
            ),
            http_resp("200 OK", "Content-Type: application/json", &wrong),
        ]);

        let stop = || false;
        let mut ctl = Control { progress: &mut |_| {}, stop: &stop, backoff: Duration::from_millis(1) };
        let req = CreateUpload {
            kind: folo_api::UploadKind::Model,
            name: "m".into(),
            format: folo_api::DatasetFormat::Auto,
            fingerprint: None,
            bytes: Some(4),
        };
        let err = send(&Client::new(&base), &make_upload(0, 0), &req, |w| w.write_all(b"ABCD"), &mut ctl)
            .unwrap_err();
        srv.join().unwrap();
        assert!(
            matches!(err, TransferError::Failed(ref e) if e.code() == "upload_conflict" && e.error.message.contains("bytes")),
            "expected upload_conflict on received_bytes mismatch, got {err:?}"
        );
    }
}
