//! `X-Request-Id`: one id per request, on the response and on every log line about the request (docs/API.md).

use axum::extract::Request;
use axum::http::{HeaderName, HeaderValue};
use axum::middleware::Next;
use axum::response::Response;

/// The header that carries the id, in both directions.
pub(crate) const HEADER: HeaderName = HeaderName::from_static("x-request-id");

/// Longest id that is taken over from a caller.
const MAX_LEN: usize = 128;

/// Keeps the caller's id, or makes one, and answers with it. The request carries it too, for the layers inside this one.
pub(crate) async fn assign(mut req: Request, next: Next) -> Response {
    let id =
        req.headers().get(HEADER).filter(|id| acceptable(id.as_bytes())).cloned().unwrap_or_else(generate);
    req.headers_mut().insert(HEADER, id.clone());
    let mut res = next.run(req).await;
    res.headers_mut().insert(HEADER, id);
    res
}

/// Visible ASCII of a bounded length: anything else could break up a log line or fill the log.
fn acceptable(id: &[u8]) -> bool {
    (1..=MAX_LEN).contains(&id.len()) && id.iter().all(u8::is_ascii_graphic)
}

/// 128 random bits as 32 hex digits.
fn generate() -> HeaderValue {
    let mut bytes = [0u8; 16];
    if getrandom::fill(&mut bytes).is_err() {
        // An id only has to tell requests apart, so a machine without randomness still answers them.
        let nanos =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        bytes = nanos.to_be_bytes();
    }
    HeaderValue::from_str(&format!("{:032x}", u128::from_be_bytes(bytes))).expect("hex digits")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_visible_ascii_of_a_bounded_length_is_taken_over() {
        for ok in ["a", "0b9d6f6c-7f2b-4a53-9c1e-2f1d1b3c4d5e", "trace:1/2;x=\"y\"", &"x".repeat(MAX_LEN)] {
            assert!(acceptable(ok.as_bytes()), "{ok}");
        }
        for bad in ["", "two words", "tab\there", "caf\u{e9}", "line\nbreak", &"x".repeat(MAX_LEN + 1)] {
            assert!(!acceptable(bad.as_bytes()), "{bad:?}");
        }
    }

    #[test]
    fn generated_ids_are_unique_and_acceptable() {
        let ids: std::collections::HashSet<_> = (0..100).map(|_| generate()).collect();
        assert_eq!(ids.len(), 100);
        assert!(ids.iter().all(|id| id.len() == 32 && acceptable(id.as_bytes())));
    }
}
