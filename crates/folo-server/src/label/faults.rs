//! What a CLI's failure says: a passing fault of the provider that the same call can get past a little later
//! ([`is_transient`]), a limit of the account or of the provider ([`limit_hint`]), or something else.

use std::time::Duration;

/// The longest wait a passing fault may ask for before it counts as a hard limit.
pub const SHORT_RATE_LIMIT: Duration = Duration::from_secs(60);

/// The hint of a run that ended on passing faults ([`is_transient`]).
pub const BUSY: &str =
    "the provider is overloaded or failing right now; start again in a few minutes, or use another agent";

const HARD_ACCOUNT_LIMIT: [&str; 8] = [
    "usage limit",
    "session limit",
    "weekly limit",
    "hour limit",
    "hit your",
    "credit balance",
    "spending cap",
    "out of extra usage",
];
const SOFT_USAGE_LIMIT: [&str; 4] = ["quota", "credits", "spend", "billing"];
const RATE_LIMIT: [&str; 4] = ["rate limit", "rate_limit", "too many requests", "resource_exhausted"];
const PASSING: [&str; 21] = [
    "overloaded",
    "high demand",
    "high load",
    "internal server error",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "server_error",
    "api_error",
    "api error: terminated",
    "stream error",
    "connection error",
    "connection reset",
    "connection closed",
    "error sending request",
    "econnreset",
    "econnrefused",
    "etimedout",
    "socket hang up",
    "temporarily unavailable",
    "request timed out",
];
const PASSING_STATUS: [u16; 5] = [500, 502, 503, 504, 529];
const WAIT_MARKERS: [&str; 4] = ["try again in ", "retry after ", "retry in ", "retry-after:"];

struct Classified<'m> {
    lower: String,
    statuses: Vec<u16>,
    wait: Option<Wait<'m>>,
    usage: bool,
    rate: bool,
}

impl<'m> Classified<'m> {
    fn new(message: &'m str, status: Option<u16>) -> Self {
        let lower = message.to_lowercase();
        let statuses = status.map_or_else(|| statuses(&lower), |s| vec![s]);
        let wait = longest_wait(message);
        let usage = is_usage_limit(&lower, wait.as_ref().map(|w| w.wait));
        let rate = RATE_LIMIT.iter().any(|w| lower.contains(w)) || statuses.contains(&429);
        Self { lower, statuses, wait, usage, rate }
    }
    fn long_wait(&self) -> bool {
        self.wait.as_ref().is_some_and(|w| w.wait > SHORT_RATE_LIMIT)
    }
}

/// Whether a CLI's failure is a passing fault on the provider's side that the same call can get past later.
pub fn is_transient(message: &str, status: Option<u16>) -> bool {
    let c = Classified::new(message, status);
    if c.usage || c.statuses.iter().any(|&s| (400..500).contains(&s) && s != 429) || c.long_wait() {
        return false;
    }
    if c.rate {
        return c.wait.is_some();
    }
    c.statuses.iter().any(|s| PASSING_STATUS.contains(s)) || PASSING.iter().any(|w| c.lower.contains(w))
}

/// Whether a failure reports a limit: the account's usage, the provider's rate limit, or a long wait.
pub fn is_limit(message: &str, status: Option<u16>) -> bool {
    let c = Classified::new(message, status);
    c.usage || c.rate || c.long_wait()
}

fn is_usage_limit(lower: &str, wait: Option<Duration>) -> bool {
    let daily = lower.contains("perday")
        || lower.contains("per_day")
        || (lower.contains("per day")
            && ["quota", "limit", "exceeded", "resource_exhausted"].iter().any(|w| lower.contains(w)));
    if daily || HARD_ACCOUNT_LIMIT.iter().any(|w| has_word(lower, w)) {
        return true;
    }
    if wait.is_some() && ["rate_limit_exceeded", "perminute", "per_minute"].iter().any(|w| lower.contains(w))
    {
        return false;
    }
    SOFT_USAGE_LIMIT.iter().any(|w| has_word(lower, w))
}

fn has_word(lower: &str, words: &str) -> bool {
    lower
        .match_indices(words)
        .any(|(at, _)| !lower[..at].chars().next_back().is_some_and(char::is_alphanumeric))
}

fn statuses(lower: &str) -> Vec<u16> {
    let mut found = Vec::new();
    for marker in ["status code", "status", "api error", "http/1.1", "http/2"] {
        for (at, _) in lower.match_indices(marker) {
            let rest = lower[at + marker.len()..].trim_start_matches([' ', ':', '"', '=']);
            if rest.bytes().take_while(u8::is_ascii_digit).count() == 3
                && let Ok(s) = rest[..3].parse::<u16>()
                && (100..600).contains(&s)
            {
                found.push(s);
            }
        }
    }
    found
}

/// How long a `message` says to wait before trying again, when stated in numbers and units.
pub fn retry_after(message: &str) -> Option<Duration> {
    longest_wait(message).map(|w| w.wait)
}

struct Wait<'m> {
    at: usize,
    marker: &'static str,
    wait: Duration,
    words: &'m str,
}
impl Wait<'_> {
    fn quoted(&self) -> String {
        format!("{} {}", self.marker.trim_end(), self.words)
    }
}

fn longest_wait(message: &str) -> Option<Wait<'_>> {
    let (lower, mut longest) = (message.to_ascii_lowercase(), None::<Wait<'_>>);
    for marker in WAIT_MARKERS {
        for (at, _) in lower.match_indices(marker) {
            let start = at + marker.len();
            let mut end = start + clause_len(&message[start..], true);
            while message[end..].starts_with(',') {
                let next_end = end + 1 + clause_len(&message[end + 1..], true);
                match read_wait(&lower[end + 1..next_end], false) {
                    Some((_, rest)) if rest.trim().is_empty() => end = next_end,
                    _ => break,
                }
            }
            let Some((wait, _)) = read_wait(&lower[start..end], marker == "retry-after:") else { continue };
            if longest.as_ref().is_none_or(|l| wait > l.wait || (wait == l.wait && at < l.at)) {
                longest = Some(Wait { at, marker, wait, words: message[start..end].trim() });
            }
        }
    }
    longest
}

fn clause_len(rest: &str, commas: bool) -> usize {
    for (i, c) in rest.char_indices() {
        match c {
            '·' | '∙' | '|' | '\n' => return i,
            ',' | ';' if commas => return i,
            '.' if rest[i + 1..].chars().next().is_none_or(char::is_whitespace) => {
                let before = rest[..i].to_ascii_lowercase();
                let abbrev = ["a.m", "p.m"].iter().any(|t| {
                    before
                        .strip_suffix(t)
                        .is_some_and(|b| b.chars().next_back().is_none_or(|c| !c.is_alphanumeric()))
                });
                if !abbrev {
                    return i;
                }
                if rest[i + 1..].trim_start().chars().next().is_none_or(char::is_uppercase) {
                    return i + 1;
                }
            }
            _ => {}
        }
    }
    rest.len()
}

fn read_wait(clause: &str, bare: bool) -> Option<(Duration, &str)> {
    let (mut rest, mut total, mut read) = (clause, 0.0, false);
    for _ in 0..6 {
        let mut next = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        if read && let Some(after) = next.strip_prefix("and ") {
            next = after.trim_start();
        }
        let digits = next.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(next.len());
        let Ok(amount) = next[..digits].trim_end_matches('.').parse::<f64>() else { break };
        let after = next[digits..].trim_start();
        let letters = after.find(|c: char| !c.is_ascii_alphabetic()).unwrap_or(after.len());
        let millis = match &after[..letters] {
            "ms" | "msec" | "millisecond" | "milliseconds" => 1.0,
            "s" | "sec" | "secs" | "second" | "seconds" => 1e3,
            "m" | "min" | "mins" | "minute" | "minutes" => 60e3,
            "h" | "hr" | "hrs" | "hour" | "hours" => 3600e3,
            "" if bare && !read => {
                (total, read, rest) = (amount * 1e3, true, after);
                break;
            }
            _ => break,
        };
        (total, read, rest) = (total + amount * millis, true, &after[letters..]);
    }
    (read && total.is_finite() && total < 1e12).then(|| (Duration::from_millis(total.round() as u64), rest))
}

/// When a limit that `message` reports passes, in the CLI's own words.
pub fn reset_time(message: &str) -> Option<String> {
    stated_reset(message, true)
}

fn stated_reset(message: &str, waits: bool) -> Option<String> {
    let lower = message.to_ascii_lowercase();
    for marker in ["resets ", "try again at "] {
        if let Some(at) = lower.find(marker) {
            let rest = &message[at + marker.len()..];
            let when = rest[..clause_len(rest, false)].trim();
            if !when.is_empty() {
                return Some(format!("{marker}{when}"));
            }
        }
    }
    if waits && let Some(wait) = longest_wait(message) {
        return Some(wait.quoted());
    }
    let secs: u64 = message.rsplit_once('|')?.1.trim().parse().ok().filter(|&s| s > 1_000_000_000)?;
    Some(format!("resets at {}", crate::util::rfc3339(secs as f64)))
}

/// The hint of a run that ended on a limit ([`is_limit`]).
pub fn limit_hint(message: &str, status: Option<u16>) -> String {
    let c = Classified::new(message, status);
    let (what, then) = match (c.usage, c.long_wait(), c.rate, c.wait.is_some()) {
        (true, _, _, _) => ("the account's usage limit was reached", "start again once it resets"),
        (false, true, _, _) | (false, false, false, true) => {
            ("the provider asked for a long wait", "start again later")
        }
        (false, false, true, _) => ("the provider's rate limit was reached", "start again in a little while"),
        _ => ("the CLI reported a limit", "start again once it has passed"),
    };
    let fewer = if c.usage { "" } else { " with fewer calls in flight (`parallel`)" };
    let when = match c.wait {
        _ if c.usage => stated_reset(message, false),
        Some(wait) => Some(wait.quoted()),
        None => reset_time(message),
    };
    match when {
        Some(when) => format!("{what} ({when}): start again then{fewer}, or use another agent"),
        None => format!("{what}: {then}{fewer}, or use another agent"),
    }
}

/// The hint every agent gives for a limit ([`limit_hint`]) or a passing fault ([`BUSY`]); `None` otherwise.
pub fn fault_hint(message: &str, status: Option<u16>) -> Option<String> {
    if is_limit(message, status) {
        Some(limit_hint(message, status))
    } else if is_transient(message, status) {
        Some(BUSY.into())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: &str = "You exceeded your current quota, please check your plan and billing details.";
    const RE: &str = "Request failed: RESOURCE_EXHAUSTED:";

    #[test]
    fn passing_faults_and_statuses() {
        for p in [
            r#"API Error: 529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            r#"API Error: 500 {"type":"error","error":{"type":"api_error","message":"Internal server error"}}"#,
            "Repeated 529 Overloaded errors",
            "API Error: Connection error.",
            "API Error: terminated",
            "API Error: connect ETIMEDOUT 160.79.104.10:443",
            "API Error: connect ECONNREFUSED 127.0.0.1:443",
            "Opus is experiencing high load, please use /model to switch to Sonnet",
            "exceeded retry limit, last status: 503 Service Unavailable",
            "stream disconnected before completion: error sending request for url",
            "stream disconnected before completion: Transport error: connection reset by peer",
            "stream disconnected before completion: unexpected status 502 Bad Gateway",
            "We're currently experiencing high demand, which may cause temporary errors.",
            "unexpected status 502 Bad Gateway",
            r#"{"status":504,"message":"upstream"}"#,
            "Rate limit reached for gpt-6.2-sol on tokens per min (TPM). Please try again in 1.5s.",
            "429 Too Many Requests: retry after 20 seconds",
            "Rate limit reached. Please try again in 59s.",
            "RESOURCE_EXHAUSTED: Please try again in 15s.",
        ] {
            assert!(is_transient(p, None), "{p}");
        }
        for s in [
            "RATE_LIMIT_EXCEEDED: Quota exceeded for requests per minute: retry after 15s".into(),
            format!("RATE_LIMIT_EXCEEDED: {Q}: retry after 15s"),
            format!("{Q}: GenerateRequestsPerMinutePerProjectPerModel: retry after 15s"),
        ] {
            assert!(is_transient(&format!("{RE} {s}"), None), "{s}");
        }
        for n in [
            "You've hit your session limit · resets 3pm (Europe/Berlin)",
            "5-hour limit reached ∙ resets 3am",
            "Claude AI usage limit reached|1763481600",
            "You've hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), or try again at 3:04 PM.",
            "exceeded retry limit, last status: 429 Too Many Requests",
            "rate limit exceeded: 500 requests per minute",
            "Rate limit reached. Please try again in 20 minutes.",
            "Rate limit reached. Please try again in 1m30s.",
            "You exceeded your current quota. Please try again in 1.5s.",
            "RESOURCE_EXHAUSTED: You exceeded your current quota. Please try again in 15s.",
            "RESOURCE_EXHAUSTED: model capacity limit reached",
            "unexpected status 503 Service Unavailable; try again in 2 hours",
            "Invalid API key · Please run /login",
            "There's an issue with the selected model (nope). It may not exist or you may not have access to it.",
            "The 'gpt-5.5' model is not supported when using Codex with a ChatGPT account.",
            "the image is 15000 px wide",
            "stream disconnected before completion: Incorrect API key provided",
            "stream disconnected before completion: unexpected status 400 Bad Request: Invalid image",
            "API Error: 400 the request has at most 500 items",
            r#"API Error: 400 {"type":"error","error":{"type":"invalid_request_error","message":"Overloaded context"}}"#,
            "API Error: 400 the rate limit settings are invalid; try again in 20 seconds",
        ] {
            assert!(!is_transient(n, None), "{n}");
        }
        for s in [
            "RATE_LIMIT_EXCEEDED: Quota exceeded for requests per minute: retry after 120s".into(),
            format!("RATE_LIMIT_EXCEEDED: {Q}: GenerateRequestsPerDayPerProjectPerModel: retry after 15s"),
            "GenerateRequestsPerDayPerProject: retry after 15s".into(),
            format!("RATE_LIMIT_EXCEEDED: {Q}"),
        ] {
            assert!(!is_transient(&format!("{RE} {s}"), None), "{s}");
        }
        let t = "upstream failed after processing 503 tokens";
        assert!(!is_transient(t, None) && is_transient(t, Some(503)) && is_transient(t, Some(529)));
        assert!(!is_transient("API Error: 503 Service Unavailable", Some(400)));
        assert!(!is_transient(t, Some(429)) && is_limit(t, Some(429)));
        assert!(is_transient("Please try again in 2s.", Some(429)));
        assert_eq!((fault_hint(t, Some(503)).as_deref(), fault_hint(t, None)), (Some(BUSY), None));
    }

    #[test]
    fn waits_resets_and_hints() {
        for (m, w) in [
            ("Please try again in 1.5s.", Some(1500)),
            ("Please try again in 340ms", Some(340)),
            ("retry after 20 seconds", Some(20_000)),
            ("Try again in 2 hours 5 minutes. Thanks", Some(7_500_000)),
            ("Try again in 2 hours and 5 minutes.", Some(7_500_000)),
            ("try again in 1m30s", Some(90_000)),
            ("Please try again in 1m12.5s.", Some(72_500)),
            ("try again in 2h5m", Some(7_500_000)),
            ("try again in 20m0s.", Some(1_200_000)),
            ("retry-after: 20", Some(20_000)),
            ("Try again later.", None),
            ("try again at 3:04 PM", None),
            ("try again in a moment", None),
            ("Try again in 1s · Retry after 90 seconds", Some(90_000)),
            ("retry after 90 seconds · try again in 1s", Some(90_000)),
            ("try again in a moment · retry in 2s", Some(2000)),
            ("Retry-After: 90 · Try again in 1s", Some(90_000)),
            ("retry after 20", None),
            ("Try again in 2s, 90 seconds elapsed", Some(2000)),
            ("try again in 2s; 3 attempts so far", Some(2000)),
            ("Retry-After:30", Some(30_000)),
            ("Please try again in 1 minute, 30 seconds.", Some(90_000)),
            ("try again in 1 hour, 2 minutes, 3 seconds", Some(3_723_000)),
            ("429 Too Many Requests. Try again in 30 s, 45 s.", Some(75_000)),
            ("Retry-After: \t30", Some(30_000)),
        ] {
            assert_eq!(retry_after(m).map(|d| d.as_millis()), w, "{m}");
        }
        assert!(!is_transient("Rate limit reached. Try again in 1s · Retry after 90 seconds", None));
        assert!(!is_transient("429 Too Many Requests. Try again in 30 s, 45 s.", None));

        for (m, w) in [
            ("Session limit · resets 3pm (Europe/Berlin)", Some("resets 3pm (Europe/Berlin)")),
            ("5-hour limit reached ∙ resets 3am ∙ /upgrade", Some("resets 3am")),
            ("Usage limit. Upgrade to Pro, or try again at 3:04 PM.", Some("try again at 3:04 PM")),
            ("Usage limit. Try again in 2 hours 5 minutes. Thanks", Some("try again in 2 hours 5 minutes")),
            ("Rate limit reached. Please try again in 1.5s.", Some("try again in 1.5s")),
            ("Claude AI usage limit reached|1763481600", Some("resets at 2025-11-18T16:00:00Z")),
            ("Rate limit. Try again in 1s · Retry after 90 seconds", Some("retry after 90 seconds")),
            ("Usage limit. Try again at 3:04 p.m. Thanks", Some("try again at 3:04 p.m.")),
            ("Limit reached · resets 9 a.m. (UTC)", Some("resets 9 a.m. (UTC)")),
            ("Rate limit reached. Retry-After:30", Some("retry-after: 30")),
            ("Try again in 30 s. Contact support", Some("try again in 30 s")),
            ("Try again at 3 p.m. Contact support", Some("try again at 3 p.m.")),
            (
                "Retry after 90 seconds from 9 a.m. Contact support",
                Some("retry after 90 seconds from 9 a.m."),
            ),
            ("Retry after 90 seconds from 9 a.m. today", Some("retry after 90 seconds from 9 a.m. today")),
            ("You've hit your usage limit. Try again later.", None),
            ("rate limit exceeded", None),
        ] {
            assert_eq!(reset_time(m).as_deref(), w, "{m}");
        }

        let ut = |w: &str| {
            format!("the account's usage limit was reached ({w}): start again then, or use another agent")
        };
        let un = "the account's usage limit was reached: start again once it resets, or use another agent";
        let pl = |w: &str| {
            format!(
                "the provider asked for a long wait ({w}): start again then with fewer calls in flight (`parallel`), or use another agent"
            )
        };
        let pr = |w: &str| {
            format!(
                "the provider's rate limit was reached ({w}): start again then with fewer calls in flight (`parallel`), or use another agent"
            )
        };
        for (m, w) in [
            ("Session limit · resets 3pm (Europe/Berlin)", ut("resets 3pm (Europe/Berlin)")),
            ("5-hour limit reached ∙ resets 3am", ut("resets 3am")),
            ("Rate limit reached for gpt-6.2-sol. Please try again in 1.5s.", pr("try again in 1.5s")),
            ("You've hit your usage limit. Try again later.", un.into()),
            ("Weekly usage limit. Retry-After:30 | 1763481600", ut("resets at 2025-11-18T16:00:00Z")),
            ("Weekly usage limit reached. Retry-After:30", un.into()),
            ("Weekly usage limit. Resets 3pm. Try again in 90 seconds.", ut("resets 3pm")),
        ] {
            assert_eq!(limit_hint(m, None), w, "{m}");
        }
        assert!(
            limit_hint("rate limit exceeded", None)
                .starts_with("the provider's rate limit was reached: start again")
        );
        for (m, s, w) in [
            ("status 503 Service Unavailable; try again in 2 hours", None, pl("try again in 2 hours")),
            ("429 Too Many Requests; try again in 1m30s", None, pl("try again in 1m30s")),
            ("Rate limit reached. Please try again in 1m30s.", None, pl("try again in 1m30s")),
            ("Rate limit. Try again in 1 minute, 30 seconds.", None, pl("try again in 1 minute, 30 seconds")),
            ("Retry-After: 90 · Try again in 1s", Some(429), pl("retry-after: 90")),
            ("Rate limit. Try again in 2s, 90 seconds elapsed", None, pr("try again in 2s")),
            ("API Error: 529 Overloaded", None, BUSY.into()),
        ] {
            assert_eq!(fault_hint(m, s).as_deref(), Some(w.as_str()), "{m}");
        }
        for (m, s, needle) in [
            ("slow down; try again in 1m30s", Some(429), "long wait"),
            ("Try again in 1s · Retry after 90 seconds", Some(429), "(retry after 90 seconds)"),
            ("Rate limit reached. Please try again in 1.5s.", None, "rate limit"),
            ("You have reached your spending cap", None, "usage limit"),
        ] {
            assert!(fault_hint(m, s).unwrap().contains(needle), "{m}");
        }
        assert!(fault_hint("There's an issue with the selected model", None).is_none());
        assert!(fault_hint("Your organization has been suspended", None).is_none());
    }
}
