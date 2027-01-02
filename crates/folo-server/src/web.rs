//! Embedded FOLO Studio assets (`embed-web`) and Vite cache-control / ETag helpers.

use std::path::Path;

use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use tokio::io::AsyncReadExt;

/// One embedded file of the built web app.
#[derive(Debug)]
pub struct EmbeddedFile {
    /// Path relative to the dist folder, `/`-separated.
    pub path: &'static str,
    /// File contents.
    pub bytes: &'static [u8],
    /// Weak ETag derived from the contents (`W/"..."`).
    pub etag: &'static str,
}

#[cfg(feature = "embed-web")]
static FILES: &[EmbeddedFile] = include!(concat!(env!("OUT_DIR"), "/web_files.rs"));

/// The embedded web app (sorted by path), or `None` when built without `embed-web`.
pub fn embedded() -> Option<&'static [EmbeddedFile]> {
    #[cfg(feature = "embed-web")]
    return Some(FILES);
    #[cfg(not(feature = "embed-web"))]
    None
}

/// Relative paths of the `folo-wasm` bundle inside a Studio dist folder.
pub const FOLO_WASM_FILES: [&str; 2] = ["folo-wasm/folo_wasm.js", "folo-wasm/folo_wasm_bg.wasm"];

crate::util::delegate_methods! {
    /// Whether `files` (sorted by path) include `folo-wasm`.
    pub fn has_folo_wasm(files: &[EmbeddedFile]) -> bool => FOLO_WASM_FILES.iter().all(|p| find(files, p).is_some());
    /// Whether `dir` includes `folo-wasm`.
    pub fn dir_has_folo_wasm(dir: &Path) -> bool => FOLO_WASM_FILES.iter().all(|p| dir.join(p).is_file());
    pub(crate) fn cache_control(path: &str) -> &'static str => if path.starts_with("assets/") && !path.get(path.len().saturating_sub(4)..).is_some_and(|e| e.eq_ignore_ascii_case(".map")) { "public, max-age=31536000, immutable" } else { "no-cache" };
    fn is_quoted_tag(t: &[u8]) -> bool => t.len() >= 2 && t.starts_with(b"\"") && t.ends_with(b"\"");
    fn opaque_tag(t: &[u8]) -> &[u8] => t.strip_prefix(b"W/").unwrap_or(t);
    fn trim_http_ws(s: &[u8]) -> &[u8] => { let mut s = s; while let Some((&b, r)) = s.split_first() { if matches!(b, b' ' | b'\t') { s = r; } else { break; } } while let Some((&b, r)) = s.split_last() { if matches!(b, b' ' | b'\t') { s = r; } else { break; } } s };
}

pub(crate) fn content_type(path: &str) -> &'static str {
    match path.rsplit_once('.').map_or("", |(_, e)| e).to_ascii_lowercase().as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json",
        "webmanifest" => "application/manifest+json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "avif" => "image/avif",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        "wasm" => "application/wasm",
        "txt" => "text/plain; charset=utf-8",
        "xml" => "application/xml",
        _ => "application/octet-stream",
    }
}

/// Prefix of `index.html` scanned to detect a Vite build.
pub const VITE_HEAD_BYTES: usize = 64 * 1024;

pub(crate) fn hashed_name(path: &str) -> bool {
    let Some(file) = path.strip_prefix("assets/") else { return false };
    let Some((stem, ext)) = file.rsplit_once('.') else { return false };
    if file.contains('/') || ext.is_empty() || !stem.is_ascii() || stem.len() < 10 {
        return false;
    }
    let (name, hash) = stem.split_at(stem.len() - 8);
    name.ends_with('-') && hash.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

fn is_vite_page(html: &str) -> bool {
    html.split("<script").skip(1).any(|rest| {
        let Some((tag, _)) = rest.split_once('>') else { return false };
        let src = tag.split_once(r#"src=""#).and_then(|(_, s)| s.split_once('"')).map(|(s, _)| s);
        tag.contains(r#"type="module""#)
            && src.is_some_and(|s| hashed_name(s.trim_start_matches("./").trim_start_matches('/')))
    })
}

pub(crate) async fn dir_is_vite_build(dir: &Path) -> bool {
    let Ok(file) = tokio::fs::File::open(dir.join("index.html")).await else { return false };
    let mut head = Vec::new();
    file.take(VITE_HEAD_BYTES as u64).read_to_end(&mut head).await.is_ok()
        && is_vite_page(&String::from_utf8_lossy(&head))
}

fn etag_list(raw: &[u8]) -> Vec<&[u8]> {
    let (mut out, mut start, mut in_quotes) = (Vec::new(), 0, false);
    for (i, &b) in raw.iter().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b',' if !in_quotes => {
                let item = trim_http_ws(&raw[start..i]);
                if !item.is_empty() {
                    out.push(item);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = trim_http_ws(&raw[start..]);
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

pub(crate) fn if_none_match(headers: &HeaderMap, etag: &str) -> Option<bool> {
    let target = opaque_tag(trim_http_ws(etag.as_bytes()));
    let mut values = headers.get_all(header::IF_NONE_MATCH).iter().peekable();
    values.peek()?;
    Some(values.any(|v| {
        let raw = trim_http_ws(v.as_bytes());
        raw == b"*"
            || etag_list(raw).into_iter().any(|t| {
                let o = opaque_tag(t);
                is_quoted_tag(o) && o == target
            })
    }))
}

pub(crate) fn if_match(headers: &HeaderMap, etag: &str) -> bool {
    let target = trim_http_ws(etag.as_bytes());
    let mut values = headers.get_all(header::IF_MATCH).iter().peekable();
    if values.peek().is_none() {
        return true;
    }
    let strong = is_quoted_tag(target);
    values.any(|v| {
        let raw = trim_http_ws(v.as_bytes());
        raw == b"*" || (strong && etag_list(raw).into_iter().any(|t| is_quoted_tag(t) && t == target))
    })
}

fn find<'a>(files: &'a [EmbeddedFile], path: &str) -> Option<&'a EmbeddedFile> {
    files.binary_search_by(|f| f.path.cmp(path)).ok().map(|i| &files[i])
}

pub(crate) fn respond(
    files: &'static [EmbeddedFile],
    method: &Method,
    uri: &Uri,
    headers: &HeaderMap,
) -> Response {
    if method != Method::GET && method != Method::HEAD {
        return (StatusCode::METHOD_NOT_ALLOWED, [(header::ALLOW, "GET, HEAD")]).into_response();
    }
    let rel = uri.path().trim_start_matches('/');
    let rel = if rel.is_empty() || rel.ends_with('/') { format!("{rel}index.html") } else { rel.to_string() };
    let Some(file) = find(files, &rel).or_else(|| find(files, "index.html")) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let common = [
        (header::ETAG, HeaderValue::from_static(file.etag)),
        (header::CACHE_CONTROL, HeaderValue::from_static(cache_control(file.path))),
        (header::VARY, HeaderValue::from_static("accept-encoding")),
    ];
    if if_none_match(headers, file.etag) == Some(true) {
        return (StatusCode::NOT_MODIFIED, common).into_response();
    }
    (StatusCode::OK, common, [(header::CONTENT_TYPE, content_type(file.path))], file.bytes).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    static FILES: &[EmbeddedFile] = &[
        EmbeddedFile { path: "assets/app-1a2b.js", bytes: b"console.log(1)", etag: "W/\"a1\"" },
        EmbeddedFile { path: "favicon.svg", bytes: b"<svg/>", etag: "W/\"f1\"" },
        EmbeddedFile { path: "index.html", bytes: b"<!doctype html>Studio", etag: "W/\"i1\"" },
    ];

    fn get(path: &str, headers: &[(header::HeaderName, &str)]) -> Response {
        let mut h = HeaderMap::new();
        for (k, v) in headers {
            h.insert(k, HeaderValue::from_str(v).unwrap());
        }
        respond(FILES, &Method::GET, &path.parse().unwrap(), &h)
    }

    async fn body(res: Response) -> Vec<u8> {
        axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap().to_vec()
    }

    #[test]
    fn table_lookup_matches_a_sorted_slice() {
        assert!(FILES.windows(2).all(|w| w[0].path < w[1].path));
        assert_eq!(find(FILES, "favicon.svg").unwrap().etag, "W/\"f1\"");
        assert!(find(FILES, "missing").is_none());
    }

    #[tokio::test]
    async fn serves_files_spa_fallback_etag_head_and_methods() {
        let hdr = |r: &Response, k: header::HeaderName| r.headers()[k].to_str().unwrap().to_string();
        let res = get("/assets/app-1a2b.js?v=1", &[]);
        assert_eq!(
            (
                res.status(),
                hdr(&res, header::CONTENT_TYPE),
                hdr(&res, header::CACHE_CONTROL),
                hdr(&res, header::VARY)
            ),
            (
                StatusCode::OK,
                "text/javascript; charset=utf-8".into(),
                "public, max-age=31536000, immutable".into(),
                "accept-encoding".into()
            )
        );
        assert_eq!(body(res).await, b"console.log(1)");

        let res = get("/", &[]);
        assert_eq!(
            (hdr(&res, header::CONTENT_TYPE), hdr(&res, header::CACHE_CONTROL), hdr(&res, header::ETAG)),
            ("text/html; charset=utf-8".into(), "no-cache".into(), "W/\"i1\"".into())
        );
        assert_eq!(body(res).await, b"<!doctype html>Studio");

        let res = get("/runs/run_1a01", &[]);
        assert_eq!((res.status(), body(res).await), (StatusCode::OK, b"<!doctype html>Studio".to_vec()));

        for tag in ["\"x\", W/\"f1\"", "\"f1\"", "*"] {
            assert_eq!(
                get("/favicon.svg", &[(header::IF_NONE_MATCH, tag)]).status(),
                StatusCode::NOT_MODIFIED
            );
        }
        let res = get("/favicon.svg", &[(header::IF_NONE_MATCH, "W/\"f1\"")]);
        assert_eq!(
            (res.status(), hdr(&res, header::ETAG), hdr(&res, header::VARY)),
            (StatusCode::NOT_MODIFIED, "W/\"f1\"".into(), "accept-encoding".into())
        );
        assert!(body(res).await.is_empty());
        assert_eq!(get("/favicon.svg", &[(header::IF_NONE_MATCH, "\"old\"")]).status(), StatusCode::OK);

        let uri: Uri = "/favicon.svg".parse().unwrap();
        let res = respond(FILES, &Method::HEAD, &uri, &HeaderMap::new());
        assert_eq!((res.status(), hdr(&res, header::CONTENT_TYPE)), (StatusCode::OK, "image/svg+xml".into()));
        assert_eq!(body(res).await, b"<svg/>");

        let res = respond(FILES, &Method::POST, &uri, &HeaderMap::new());
        assert_eq!(
            (res.status(), hdr(&res, header::ALLOW)),
            (StatusCode::METHOD_NOT_ALLOWED, "GET, HEAD".into())
        );
    }

    #[test]
    fn etag_matching_respects_quotes_wildcards_and_non_ascii() {
        let h_with = |name, val: &[u8]| {
            let mut h = HeaderMap::new();
            h.insert(name, HeaderValue::from_bytes(val).unwrap());
            h
        };
        assert_eq!(if_none_match(&h_with(header::IF_NONE_MATCH, b"\"old,*,tag\""), "\"f1\""), Some(false));
        assert_eq!(
            if_none_match(&h_with(header::IF_NONE_MATCH, b"\"non-\xff-ascii\", \"f1\""), "\"f1\""),
            Some(true)
        );
        assert_eq!(if_none_match(&h_with(header::IF_NONE_MATCH, b"W/W/\"f1\""), "\"f1\""), Some(false));
        assert!(!if_match(&h_with(header::IF_MATCH, b"W/\"f1\""), "\"f1\""));
        assert!(if_match(&h_with(header::IF_MATCH, b"\"a,b\", \"f1\""), "\"f1\""));
        assert!(!if_match(&h_with(header::IF_MATCH, b"\"old,*,tag\""), "\"f1\""));
    }

    #[test]
    fn folo_wasm_presence() {
        assert!(!has_folo_wasm(FILES));
        let with: &[EmbeddedFile] = &[
            EmbeddedFile { path: "folo-wasm/folo_wasm.js", bytes: b"", etag: "W/\"j\"" },
            EmbeddedFile { path: "folo-wasm/folo_wasm_bg.wasm", bytes: b"", etag: "W/\"w\"" },
            EmbeddedFile { path: "index.html", bytes: b"", etag: "W/\"i\"" },
        ];
        assert!(has_folo_wasm(with) && !has_folo_wasm(&with[1..]));
        let dir = TestDir::new("web-wasm");
        std::fs::create_dir_all(dir.join("folo-wasm")).unwrap();
        assert!(!dir_has_folo_wasm(&dir));
        std::fs::write(dir.join(FOLO_WASM_FILES[0]), b"").unwrap();
        assert!(!dir_has_folo_wasm(&dir));
        std::fs::write(dir.join(FOLO_WASM_FILES[1]), b"").unwrap();
        assert!(dir_has_folo_wasm(&dir));
    }

    #[test]
    fn vite_hashed_names_pages_and_content_types() {
        for p in ["assets/index-xjBsy1zZ.js", "assets/a-b-1a2b3c4d.css", "assets/app-Ab_c-123.woff2"] {
            assert!(hashed_name(p), "{p}");
        }
        for p in [
            "index.html",
            "assets/app.js",
            "assets/logo.svg",
            "assets/app-1a2b3c4.js",
            "assets/app1a2b3c4d.js",
            "assets/x/app-1a2b3c4d.js",
            "assets/app-1a2b3c4d",
            "assets/app-1a2b3c4d.js.map",
        ] {
            assert!(!hashed_name(p), "{p}");
        }
        for page in [
            r#"<script type="module" crossorigin src="/assets/app-1a2b3c4d.js"></script>"#,
            r#"<script src="./assets/app-1a2b3c4d.js" type="module"></script>"#,
        ] {
            assert!(is_vite_page(page), "{page}");
        }
        for page in [
            r#"<script src="/assets/app-1a2b3c4d.js"></script>"#,
            r#"<script type="module" src="/assets/app.js"></script>"#,
            r#"<script type="module">import "/assets/app-1a2b3c4d.js"</script>"#,
            r#"<script type="module" src="/assets/app-1a2b3c4d.js""#,
            r#"<script type="module" src="/assets/app-1a2b3c4d.js"#,
        ] {
            assert!(!is_vite_page(page), "{page}");
        }
        assert_eq!(content_type("a/b.WOFF2"), "font/woff2");
        assert_eq!(content_type("x.css"), "text/css; charset=utf-8");
        assert_eq!(content_type("noext"), "application/octet-stream");
    }

    #[cfg(feature = "embed-web")]
    #[test]
    fn embedded_build_has_an_index() {
        let files = embedded().unwrap();
        assert!(find(files, "index.html").is_some() && files.windows(2).all(|w| w[0].path < w[1].path));
    }
}
