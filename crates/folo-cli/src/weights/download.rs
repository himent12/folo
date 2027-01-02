//! How `folo weights pull` fetches a release's files: plain HTTPS without credentials first, else `gh release
//! download` for private/draft releases the user can access.

use std::fs::File;
use std::io::{ErrorKind, IsTerminal, Read, Write};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use folo_api::json;

use crate::bench::{io_err, rt_err};
use crate::output::{CliError, Out};

pub const BASE_URL_ENV: &str = "FOLO_WEIGHTS_BASE_URL";
pub const GH_ENV: &str = "FOLO_GH";
pub const RETRY_DELAY_ENV: &str = "FOLO_WEIGHTS_RETRY_DELAY_MS";

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const READ_TIMEOUT: Duration = Duration::from_secs(60);
const PROGRESS_MIN_BYTES: u64 = 1 << 20;
const MAX_RETRIES: u32 = 3;
const DEFAULT_RETRY_BASE: Duration = Duration::from_millis(500);
const RETRY_MAX_DELAY: Duration = Duration::from_secs(10);
const RATE_MIN_ELAPSED: Duration = Duration::from_millis(100);

delegate_methods! {
    /// The mirror that [`BASE_URL_ENV`] names.
    fn mirror() -> Option<String> { let url = std::env::var(BASE_URL_ENV).ok()?; let url = url.trim(); (!url.is_empty()).then(|| url.trim_end_matches('/').to_string()) }
    /// Base URL for downloading published release weights.
    pub fn base_url(repo: &str) -> String { mirror().unwrap_or_else(|| format!("https://github.com/{repo}/releases/download")) }
    /// Whether the weights come from another repository than FOLO's own or from a mirror, so that the cache may well hold other files.
    pub fn custom_source(repo: &str) -> bool { !repo.eq_ignore_ascii_case(folo_cli::WEIGHTS_REPO) || mirror().is_some() }
    fn is_retryable_status(status: u16) -> bool { matches!(status, 408 | 429 | 500..=599) }
    fn parse_retry_after(raw: Option<&str>, now: SystemTime) -> Option<Duration> {
        let raw = raw?.trim();
        if let Ok(secs) = raw.parse::<u64>() { return Some(Duration::from_secs(secs)); }
        Some(parse_http_date(raw, now)?.duration_since(now).unwrap_or(Duration::ZERO))
    }
    fn fixed_digits(s: &str, len: usize) -> Option<i64> { (s.len() == len && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse().ok()).flatten() }
    fn retry_delay_base() -> Duration { std::env::var(RETRY_DELAY_ENV).ok().and_then(|raw| raw.trim().parse::<u64>().ok()).map_or(DEFAULT_RETRY_BASE, |ms| Duration::from_millis(ms).min(RETRY_MAX_DELAY)) }
    fn backoff_delay(attempt: u32, base: Duration, retry_after: Option<Duration>) -> Duration {
        if base.is_zero() { return Duration::ZERO; }
        let exp = base.saturating_mul(1u32 << attempt.min(10)).min(RETRY_MAX_DELAY);
        retry_after.map_or(exp, |ra| exp.max(ra).min(RETRY_MAX_DELAY))
    }
    fn format_delay(d: Duration) -> String {
        if d < Duration::from_secs(1) { format!("{}ms", d.as_millis()) } else if d.subsec_millis() == 0 { format!("{}s", d.as_secs()) } else { format!("{:.1}s", d.as_secs_f64()) }
    }
    fn mb(bytes: u64) -> String { format!("{:.1} MB", bytes as f64 / 1e6) }
    fn render_progress_clear(prev_width: usize, max_width: usize) -> String { format!("\r{:w$}\r", "", w = prev_width.min(max_width.max(1))) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Via {
    Https,
    Gh,
}

impl Via {
    /// Wire name of the download transport (`"https"` or `"gh"`).
    pub fn name(self) -> &'static str {
        match self {
            Via::Https => "https",
            Via::Gh => "gh",
        }
    }
}

struct Refused {
    url: String,
    status: u16,
}

/// Shared `ureq::Agent` configured with FOLO's user agent and resolve/connect/read timeouts.
pub(crate) fn http_agent(connect: Duration, read: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .user_agent(format!("folo/{}", env!("CARGO_PKG_VERSION")))
        .timeout_resolve(Some(connect))
        .timeout_connect(Some(connect))
        .timeout_send_request(Some(read))
        .timeout_per_write(Some(read))
        .timeout_recv_response(Some(read))
        .timeout_per_read(Some(read))
        .tls_config(folo_client::ureq_tls_config())
        .build()
        .into()
}

/// Downloads `files` of release `tag` into `dir` over HTTPS, falling back to `gh` on 401/403/404.
pub fn release_files(
    base: &str,
    repo: &str,
    tag: &str,
    files: &[&str],
    dir: &Path,
    out: Out,
) -> Result<Via, CliError> {
    let agent = http_agent(CONNECT_TIMEOUT, READ_TIMEOUT);
    let mut refused = None;
    for f in files {
        refused = fetch(&agent, &format!("{base}/{tag}/{f}"), f, &dir.join(f), out)?;
        if refused.is_some() {
            break;
        }
    }
    let Some(refused) = refused else { return Ok(Via::Https) };
    out.human(format!(
        "{} answered {}: the release is not public (or does not exist); trying the GitHub CLI",
        refused.url, refused.status
    ));
    for f in files {
        let _ = std::fs::remove_file(dir.join(f));
    }
    gh(repo, tag, files, dir, &refused)?;
    Ok(Via::Gh)
}

enum Attempt {
    Done,
    Refused(Refused),
    Retryable { err: CliError, summary: String, retry_after: Option<Duration> },
    Fatal(CliError),
}

fn is_retryable_transport(err: &ureq::Error) -> bool {
    use ErrorKind::*;
    match err {
        ureq::Error::Io(io) => matches!(
            io.kind(),
            ConnectionReset
                | ConnectionAborted
                | ConnectionRefused
                | NotConnected
                | BrokenPipe
                | TimedOut
                | Interrupted
                | UnexpectedEof
                | WouldBlock
                | HostUnreachable
                | NetworkUnreachable
                | NetworkDown
        ),
        ureq::Error::Timeout(_)
        | ureq::Error::HostNotFound
        | ureq::Error::ConnectionFailed
        | ureq::Error::BodyStalled => true,
        _ => false,
    }
}

/// Parses RFC 9110 §5.6.7 HTTP-date formats (IMF-fixdate, RFC 850, asctime) as UTC `SystemTime`.
fn parse_http_date(raw: &str, now: SystemTime) -> Option<SystemTime> {
    const MONTHS: [&str; 12] =
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let mon_of = |s: &str| MONTHS.iter().position(|&m| m == s).map(|i| i as u32 + 1);
    let (day, month, year, hms) = if let Some((_, rest)) = raw.split_once(", ") {
        let p: Vec<&str> = rest.split_whitespace().collect();
        match p.as_slice() {
            [d, m, y, hms, "GMT"] => (d.parse::<u32>().ok()?, mon_of(m)?, fixed_digits(y, 4)?, *hms),
            [dmy, hms, "GMT"] => {
                let [d, m, y2] = dmy.split('-').collect::<Vec<_>>()[..] else { return None };
                let cur = civil_year_from_time(now);
                let mut y = (cur / 100) * 100 + fixed_digits(y2, 2)?;
                if y > cur + 50 {
                    y -= 100;
                } else if y <= cur - 50 {
                    y += 100;
                }
                (d.parse::<u32>().ok()?, mon_of(m)?, y, *hms)
            }
            _ => return None,
        }
    } else {
        let p: Vec<&str> = raw.split_whitespace().collect();
        let [_, m, d, hms, y] = p.as_slice() else { return None };
        (d.parse::<u32>().ok()?, mon_of(m)?, fixed_digits(y, 4)?, *hms)
    };
    let [h, mi, s] = hms.split(':').collect::<Vec<_>>()[..] else { return None };
    let (hour, min, sec): (u32, u32, u32) = (h.parse().ok()?, mi.parse().ok()?, s.parse().ok()?);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let max_day = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        .get(month.checked_sub(1)? as usize)
        .copied()?;
    if hour > 23 || min > 59 || sec > 60 || day == 0 || day > max_day {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if days < 0 {
        return Some(UNIX_EPOCH);
    }
    let secs = (days as u64)
        .checked_mul(86_400)?
        .checked_add(u64::from(hour) * 3600 + u64::from(min) * 60 + u64::from(sec.min(59)))?;
    UNIX_EPOCH.checked_add(Duration::from_secs(secs))
}

fn civil_year_from_time(time: SystemTime) -> i64 {
    let days = time.duration_since(UNIX_EPOCH).map_or(0, |d| (d.as_secs() / 86_400) as i64);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    yoe as i64 + era * 400 + i64::from(m <= 2)
}

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + u64::from(day) - 1;
    era * 146_097 + (yoe * 365 + yoe / 4 - yoe / 100 + doy) as i64 - 719_468
}

fn fetch(
    agent: &ureq::Agent,
    url: &str,
    name: &str,
    dest: &Path,
    out: Out,
) -> Result<Option<Refused>, CliError> {
    let base = retry_delay_base();
    for attempt in 0..=MAX_RETRIES {
        match fetch_once(agent, url, name, dest, out) {
            Attempt::Done => return Ok(None),
            Attempt::Refused(r) => return Ok(Some(r)),
            Attempt::Fatal(e) => return Err(e),
            Attempt::Retryable { err, summary, retry_after } => {
                bail_if!(attempt == MAX_RETRIES, err);
                let delay = backoff_delay(attempt, base, retry_after);
                out.human(format!(
                    "{name}: {summary}; retrying ({}/{MAX_RETRIES}) in {} ...",
                    attempt + 1,
                    format_delay(delay)
                ));
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
            }
        }
    }
    unreachable!()
}

fn fetch_once(agent: &ureq::Agent, url: &str, name: &str, dest: &Path, out: Out) -> Attempt {
    let retry = |err, summary, retry_after| Attempt::Retryable { err, summary, retry_after };
    let res = match agent.get(url).call() {
        Ok(res) => res,
        Err(e) => {
            let summary = e.to_string();
            let err = rt_err("download_failed", format!("could not download {url}: {summary}")).hint(format!(
                "check this machine's network connection (or proxy) and try again; {BASE_URL_ENV} downloads from a mirror instead"
            ));
            return if is_retryable_transport(&e) { retry(err, summary, None) } else { Attempt::Fatal(err) };
        }
    };
    let status = res.status().as_u16();
    if matches!(status, 401 | 403 | 404) {
        return Attempt::Refused(Refused { url: url.to_string(), status });
    }
    if !res.status().is_success() {
        let ra = parse_retry_after(
            res.headers().get("retry-after").and_then(|v| v.to_str().ok()),
            SystemTime::now(),
        );
        let err = rt_err("download_failed", format!("{url} answered {status}")).hint(format!(
            "the server's trouble: try again later; {BASE_URL_ENV} downloads from a mirror instead"
        ));
        return if is_retryable_status(status) {
            retry(err, format!("HTTP {status}"), ra)
        } else {
            Attempt::Fatal(err)
        };
    }
    let total = res.body().content_length();
    let mut body = res.into_body().into_reader();
    let mut file = match File::create(dest) {
        Ok(file) => file,
        Err(e) => return Attempt::Fatal(io_err(format!("cannot create {}: {e}", json::path(dest)))),
    };
    let broke_off = |done: u64, why: String| {
        let of = total.map_or(String::new(), |t| format!(" of {}", mb(t)));
        rt_err("download_failed", format!("the download of {url} broke off after {}{of}: {why}", mb(done)))
            .hint("the connection was cut or stalled: try again (nothing was installed)")
    };
    let (mut progress, mut buf, mut done) = (Progress::new(out, name, total), vec![0u8; 256 << 10], 0u64);
    let outcome = loop {
        let n = match body.read(&mut buf) {
            Ok(0) => break Ok(()),
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                let why = e.to_string();
                break Err(retry(broke_off(done, why.clone()), format!("connection broke off: {why}"), None));
            }
        };
        if let Err(e) = file.write_all(&buf[..n]) {
            break Err(Attempt::Fatal(io_err(format!("cannot write {}: {e}", json::path(dest)))));
        }
        done += n as u64;
        progress.update(done);
    };
    progress.finish();
    let outcome = outcome.and_then(|()| match total.filter(|&t| t != done) {
        Some(t) => Err(retry(
            broke_off(done, format!("the server announced {t} bytes")),
            format!("incomplete download ({done}/{t} bytes)"),
            None,
        )),
        None => Ok(()),
    });
    if let Err(attempt) = outcome {
        drop(file);
        let _ = std::fs::remove_file(dest);
        return attempt;
    }
    Attempt::Done
}

fn gh(repo: &str, tag: &str, files: &[&str], dir: &Path, refused: &Refused) -> Result<(), CliError> {
    let program = std::env::var_os(GH_ENV).filter(|p| !p.is_empty()).unwrap_or_else(|| "gh".into());
    let not_public =
        format!("{} answered {} (the release is not public, or does not exist)", refused.url, refused.status);
    let mut cmd = Command::new(&program);
    cmd.args(["release", "download", tag, "--repo", repo]);
    for f in files {
        cmd.args(["--pattern", f]);
    }
    let status = cmd.arg("--dir").arg(dir).stdout(std::io::stderr()).status().map_err(|e| {
        rt_err("gh_failed", format!("{not_public}, and the GitHub CLI `{}` could not run: {e}", program.to_string_lossy())).hint(format!(
            "if {repo} is a private repository you can see, install the GitHub CLI (https://cli.github.com), run `gh auth login` and pull again; a public release needs neither. `folo weights list` shows the names"
        ))
    })?;
    if !status.success() {
        return Err(rt_err(
            "gh_failed",
            format!("{not_public}, and `gh release download {tag} --repo {repo}` failed ({status})"),
        )
        .hint(format!(
            "check `gh auth status`, and that `gh release view {tag} --repo {repo}` shows the release (a draft only to the repository's writers)"
        )));
    }
    Ok(())
}

fn format_progress(name: &str, done: u64, total: Option<u64>, elapsed: Duration) -> String {
    let of = total.map_or(String::new(), |t| {
        format!(" / {} ({:.0}%)", mb(t), (100.0 * done as f64 / t.max(1) as f64).min(100.0))
    });
    let mut line = format!("{name}: {}{of}", mb(done));
    if done > 0 && elapsed >= RATE_MIN_ELAPSED {
        let rate = done as f64 / elapsed.as_secs_f64();
        if rate.is_finite() && rate > 0.0 {
            let r = if rate >= 1e6 {
                format!("{:.1} MB/s", rate / 1e6)
            } else if rate >= 1e3 {
                format!("{:.0} KB/s", rate / 1e3)
            } else {
                format!("{rate:.0} B/s")
            };
            line.push_str(&format!(", {r}"));
            if let Some(rem) = total.and_then(|t| t.checked_sub(done)).filter(|&r| r > 0) {
                let s = (rem as f64 / rate).ceil().min(u64::MAX as f64) as u64;
                let eta = if s < 60 {
                    format!("{s}s")
                } else if s < 3600 {
                    format!("{}m{:02}s", s / 60, s % 60)
                } else {
                    format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
                };
                line.push_str(&format!(", eta {eta}"));
            }
        }
    }
    line
}

fn render_progress_frame(line: &str, prev_width: usize, max_width: usize) -> (String, usize) {
    let mw = max_width.max(1);
    let fitted = if line.chars().count() <= mw {
        line.to_string()
    } else if mw <= 3 {
        line.chars().take(mw).collect()
    } else {
        format!("{}...", line.chars().take(mw - 3).collect::<String>())
    };
    let width = fitted.chars().count();
    let pad = prev_width.min(mw).saturating_sub(width);
    (format!("\r{fitted}{:pad$}", ""), width)
}

struct Progress {
    name: String,
    total: Option<u64>,
    show: bool,
    started: Instant,
    last: Option<Instant>,
    last_width: usize,
    max_width: usize,
}

impl Progress {
    fn new(out: Out, name: &str, total: Option<u64>) -> Progress {
        let max_width = std::env::var("COLUMNS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&w| w > 0)
            .unwrap_or(80)
            .saturating_sub(1)
            .max(1);
        Progress {
            name: name.to_string(),
            total,
            started: Instant::now(),
            last: None,
            last_width: 0,
            show: !out.json
                && std::io::stderr().is_terminal()
                && total.is_none_or(|t| t >= PROGRESS_MIN_BYTES),
            max_width,
        }
    }

    fn write_stderr(s: &str) {
        let mut e = std::io::stderr().lock();
        let _ = write!(e, "{s}");
        let _ = e.flush();
    }

    fn update(&mut self, done: u64) {
        let now = Instant::now();
        if !self.show || self.last.is_some_and(|t| now.duration_since(t) < Duration::from_millis(200)) {
            return;
        }
        self.last = Some(now);
        let line = format_progress(&self.name, done, self.total, now.duration_since(self.started));
        let (frame, width) = render_progress_frame(&line, self.last_width, self.max_width);
        self.last_width = width;
        Self::write_stderr(&frame);
    }

    fn finish(&mut self) {
        if self.show && self.last.take().is_some() {
            let clear = render_progress_clear(self.last_width, self.max_width);
            self.last_width = 0;
            Self::write_stderr(&clear);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retryable_status_and_transport_classification() {
        assert!([408, 429, 500, 502, 503, 504].into_iter().all(is_retryable_status));
        assert!([200, 302, 400, 401, 403, 404, 410, 451].into_iter().all(|s| !is_retryable_status(s)));
        let io = |k| ureq::Error::Io(std::io::Error::new(k, "err"));
        let yes = [
            ureq::Error::HostNotFound,
            ureq::Error::ConnectionFailed,
            ureq::Error::BodyStalled,
            io(ErrorKind::UnexpectedEof),
            io(ErrorKind::ConnectionReset),
        ];
        let no = [
            io(ErrorKind::InvalidData),
            ureq::Error::BadUri("bad".into()),
            ureq::Error::TooManyRedirects,
            ureq::Error::InvalidProxyUrl,
            ureq::Error::Tls("cert rejected"),
        ];
        assert!(yes.iter().all(is_retryable_transport) && no.iter().all(|e| !is_retryable_transport(e)));
    }

    #[test]
    fn backoff_delay_grows_exponentially_and_caps() {
        let (s, ms) = (Duration::from_secs, Duration::from_millis);
        let base = ms(500);
        for (attempt, b, ra, want) in [
            (0, base, None, ms(500)),
            (1, base, None, s(1)),
            (2, base, None, s(2)),
            (3, base, None, s(4)),
            (8, base, None, RETRY_MAX_DELAY),
            (0, base, Some(s(3)), s(3)),
            (0, base, Some(s(60)), RETRY_MAX_DELAY),
            (2, Duration::ZERO, Some(s(3)), Duration::ZERO),
        ] {
            assert_eq!(backoff_delay(attempt, b, ra), want);
        }
        for (d, want) in
            [(Duration::ZERO, "0ms"), (ms(250), "250ms"), (s(1), "1s"), (ms(1500), "1.5s"), (s(10), "10s")]
        {
            assert_eq!(format_delay(d), want);
        }
    }

    #[test]
    fn parse_retry_after_handles_seconds_and_http_dates() {
        let s = Duration::from_secs;
        let base = UNIX_EPOCH + s(784_111_767);
        for (raw, want) in [
            ("3", 3),
            (" 12 ", 12),
            ("0", 0),
            ("Sun, 06 Nov 1994 08:49:37 GMT", 10),
            ("Sunday, 06-Nov-94 08:49:37 GMT", 10),
            ("Sun Nov  6 08:49:37 1994", 10),
        ] {
            assert_eq!(parse_retry_after(Some(raw), base), Some(s(want)), "{raw}");
        }
        assert_eq!(
            parse_retry_after(Some("Sun, 06 Nov 1994 08:49:37 GMT"), UNIX_EPOCH + s(784_111_800)),
            Some(Duration::ZERO)
        );
        let y2040 = UNIX_EPOCH + s(days_from_civil(2040, 1, 1) as u64 * 86_400);
        assert_eq!(parse_retry_after(Some("Sunday, 06-Nov-94 08:49:37 GMT"), y2040), Some(Duration::ZERO));
        assert!(
            parse_retry_after(Some("Tuesday, 01-Jan-41 00:00:00 GMT"), y2040)
                .is_some_and(|d| d > s(86_400 * 300))
        );
        for bad in [
            Some("not-a-date"),
            Some("Sun, 31 Feb 1994 08:49:37 GMT"),
            Some("Sun, 06 Nov 9223372036854775807 08:49:37 GMT"),
            Some("Sun, 06 Nov -1994 08:49:37 GMT"),
            Some("Sun Nov  6 08:49:37 999999999999999999"),
            Some("-1"),
            None,
        ] {
            assert_eq!(parse_retry_after(bad, base), None, "{bad:?}");
        }
    }

    #[test]
    fn format_progress_and_narrow_frames() {
        let (s, ms) = (Duration::from_secs, Duration::from_millis);
        for (done, total, elapsed, want) in [
            (1_000_000, Some(10_000_000), ms(50), "m.folo: 1.0 MB / 10.0 MB (10%)"),
            (12_500_000, Some(50_000_000), s(2), "m.folo: 12.5 MB / 50.0 MB (25%), 6.2 MB/s, eta 6s"),
            (500_000, Some(33_000_000), s(1), "m.folo: 0.5 MB / 33.0 MB (2%), 500 KB/s, eta 1m05s"),
            (1_000, Some(3_721_000), s(1), "m.folo: 0.0 MB / 3.7 MB (0%), 1 KB/s, eta 1h02m"),
            (50_000_000, Some(50_000_000), s(4), "m.folo: 50.0 MB / 50.0 MB (100%), 12.5 MB/s"),
            (10_000_000, None, s(2), "m.folo: 10.0 MB, 5.0 MB/s"),
            (12_000_000, Some(10_000_000), s(2), "m.folo: 12.0 MB / 10.0 MB (100%), 6.0 MB/s"),
        ] {
            assert_eq!(format_progress("m.folo", done, total, elapsed), want);
        }
        let max_w = 36;
        let (f1, w1) =
            render_progress_frame("folo-n.folo: 12.5 MB / 50.0 MB (25%), 6.2 MB/s, eta 1m05s", 0, max_w);
        assert!(
            w1 == max_w && f1.chars().count() - 1 == max_w && f1.starts_with('\r') && f1.ends_with("...")
        );
        let short = "m.folo: 5.0 MB (50%)";
        let (f2, w2) = render_progress_frame(short, w1, max_w);
        assert_eq!(
            (w2, f2.chars().count() - 1, f2),
            (short.chars().count(), w1, format!("\r{short}{}", " ".repeat(w1 - w2)))
        );
        assert_eq!(render_progress_clear(w2, max_w), format!("\r{}\r", " ".repeat(w2)));
    }

    #[test]
    fn http_agent_initiates_tls_client_hello_with_configured_provider() {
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
        let agent = http_agent(Duration::from_secs(2), Duration::from_secs(2));
        assert!(agent.get(&format!("https://{addr}/weights")).call().is_err());
        done.store(true, Ordering::Release);
        assert_eq!(srv.join().unwrap(), vec![[0x16, 0x03]]);
    }
}
