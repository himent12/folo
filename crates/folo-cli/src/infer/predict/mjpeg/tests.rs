//! Unit tests for HTTP/MJPEG URL redaction, `Content-Type` parsing, and incremental framing.

use std::io::{Cursor, Read};

use folo_data::{Image, ImageFormat};

use crate::output::ExitCode;

use super::parser::MjpegParser;
use super::{
    HttpStreamKind, MjpegSource, extract_url_secrets, parse_content_type, redact_image_url, redact_url,
    redact_urls_in_text, url_file_name, url_has_video_ext, url_image_name,
};

struct SlowReader {
    data: Vec<u8>,
    pos: usize,
    step: usize,
}

impl Read for SlowReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let n = out.len().min(self.step).min(self.data.len() - self.pos);
        out[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn sample_jpeg(rgb: [u8; 3]) -> Vec<u8> {
    folo_data::encode(&Image::new(16, 12, rgb), ImageFormat::Jpeg(90)).unwrap()
}

#[test]
fn redact_url_strips_userinfo_and_sensitive_query_tokens() {
    assert_eq!(redact_url("http://127.0.0.1:8080/cam.mjpeg"), "http://127.0.0.1:8080/cam.mjpeg");
    assert_eq!(
        redact_url("http://admin:s3cr@t@192.168.1.5:8080/video?fps=30&pwd=secret&token=tok_1#frag"),
        "http://***@192.168.1.5:8080/video?fps=30&pwd=***&token=***#frag"
    );
    assert_eq!(
        redact_url("http://192.168.1.5/live?access%5Ftoken=tok1&%70%77%64=pw2&fps=15"),
        "http://192.168.1.5/live?access%5Ftoken=***&%70%77%64=***&fps=15"
    );
    assert_eq!(redact_url("https://user@example.com/live"), "https://***@example.com/live");
    let err = MjpegSource::connect("http://admin:topsecret@/live").err().unwrap();
    assert_eq!((err.exit, err.code.as_str()), (ExitCode::Runtime, "stream_error"));
    assert!(!err.message.contains("topsecret"), "credentials leaked: {}", err.message);

    // Multi-line stderr and standalone `key=value` tokens must both be redacted cleanly.
    let multi = "https://a.example/p.m3u8?v=1\nhttps://u2:pw2@b.example/seg.ts?token=tok2: Connection refused\nauth failed password=pw3";
    let clean = redact_urls_in_text(multi);
    for secret in ["pw2", "tok2", "pw3"] {
        assert!(!clean.contains(secret), "leaked `{secret}` in: {clean}");
    }
    assert!(clean.contains("https://***@b.example/seg.ts?token=***: Connection refused"), "{clean}");
    assert!(clean.contains("password=***"), "{clean}");

    let secrets = extract_url_secrets("rtsp://cam:s3cr%40t@10.0.0.1/live?token=tok_xyz&fps=30");
    assert!(secrets.iter().any(|s| s == "s3cr%40t") && secrets.iter().any(|s| s == "s3cr@t"));
    assert!(secrets.iter().any(|s| s == "tok_xyz") && !secrets.iter().any(|s| s == "30"));

    // Hostname TLDs like `.mov` must not be mistaken for video file extensions.
    assert!(!url_has_video_ext("https://example.mov"));
    assert!(!url_has_video_ext("https://example.mov?id=1"));
    assert!(url_has_video_ext("https://cdn.example.com/clips/game.mp4?sig=abc"));
}

#[test]
fn parse_content_type_handles_quoted_prefixed_and_invalid_headers() {
    for (raw, want) in [
        ("multipart/x-mixed-replace; boundary=frame", HttpStreamKind::Multipart { boundary: "frame".into() }),
        (
            "Multipart/X-Mixed-Replace; comment=\"a;boundary=wrong\"; Boundary=\"--my;bound\"",
            HttpStreamKind::Multipart { boundary: "--my;bound".into() },
        ),
        ("image/jpeg", HttpStreamKind::SingleImage),
        ("video/mp4", HttpStreamKind::Video),
        ("application/vnd.apple.mpegurl", HttpStreamKind::Video),
    ] {
        assert_eq!(parse_content_type(raw).unwrap(), want, "{raw}");
    }
    for bad in [
        "image/",
        "video/",
        "multipart/x-mixed-replace; boundary=\"unterminated",
        "multipart/x-mixed-replace",
        "text/html; charset=utf-8",
        "",
    ] {
        assert!(parse_content_type(bad).is_err(), "{bad}");
    }
}

#[test]
fn snapshot_with_maximum_limit_still_reads_the_image() {
    use super::{FrameSource, MjpegInner, RawFrameData};
    let mut src = MjpegSource {
        safe_url: "http://cam/snapshot".into(),
        inner: MjpegInner::SingleImage {
            reader: Some(Box::new(Cursor::new(b"image"))),
            max_frame_bytes: usize::MAX,
        },
        source_frame: 0,
        started: std::time::Instant::now(),
    };
    let frame = src.next_frame(Vec::new()).unwrap().unwrap();
    assert!(matches!(frame.data, RawFrameData::Encoded(bytes) if bytes == b"image"));
    assert!(src.next_frame(Vec::new()).unwrap().is_none());
}

#[test]
fn parser_decodes_content_length_and_boundary_delimited_streams_across_tiny_chunks() {
    let j1 = sample_jpeg([200, 10, 10]);
    let j2 = sample_jpeg([10, 200, 10]);
    let mut wire = Vec::new();
    wire.extend_from_slice(b"preamble text\r\n");
    // Part 1: Content-Length framed.
    wire.extend_from_slice(
        format!("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", j1.len()).as_bytes(),
    );
    wire.extend_from_slice(&j1);
    wire.extend_from_slice(b"\r\n");
    // Part 2: boundary-delimited without Content-Length, ending in closing boundary `--frame--`.
    wire.extend_from_slice(b"--frame  \r\nContent-Type: image/jpeg\r\n\r\n");
    wire.extend_from_slice(&j2);
    wire.extend_from_slice(b"\r\n--frame--\r\n");

    // Use 7-byte chunks to force delimiters and headers to split across read calls.
    let reader = SlowReader { data: wire, pos: 0, step: 7 };
    let mut p = MjpegParser::new(reader, "frame", 1024 * 1024, "http://test/mjpeg".into());
    assert_eq!(p.next_frame_bytes().unwrap(), Some(j1));
    assert_eq!(p.next_frame_bytes().unwrap(), Some(j2));
    assert_eq!(p.next_frame_bytes().unwrap(), None);
}

#[test]
fn parser_handles_prefixed_boundary_header_limits_lwsp_and_errors() {
    let j1 = sample_jpeg([40, 80, 120]);
    let mk_cur = |bytes: &[u8], b: &str, max| {
        MjpegParser::new(Cursor::new(bytes.to_vec()), b, max, "http://cam/mjpeg".into())
    };
    let mut wire = b"--cam\r\nContent-Type: image/jpeg\r\n\r\n".to_vec();
    wire.extend_from_slice(&j1);
    wire.extend_from_slice(b"\r\n--cam--\r\n");

    // Header declared `boundary=--cam`, body sends `--cam`.
    let mut p = mk_cur(&wire, "--cam", 1024 * 1024);
    assert_eq!((p.next_frame_bytes().unwrap(), p.next_frame_bytes().unwrap()), (Some(j1.clone()), None));

    // Exercise limits, truncation, the wrong boundary and invalid Content-Length values.
    for (input, boundary, max, code, needle) in [
        (wire.as_slice(), "--cam", 32, "payload_too_large", ""),
        (b"--cam\r\nContent-Length: 999999\r\n\r\nabc".as_slice(), "cam", 64, "payload_too_large", ""),
        (b"--cam\r\nContent-Length: 100\r\n\r\nshort".as_slice(), "cam", 1024, "stream_error", "truncated"),
        (
            b"--other\r\nContent-Type: image/jpeg\r\n\r\nabc\r\n--other--\r\n".as_slice(),
            "frame",
            1024,
            "stream_error",
            "",
        ),
        (b"--cam\r\nContent-Length: +10\r\n\r\n0123456789".as_slice(), "cam", 1024, "stream_error", ""),
        (
            b"--cam\r\nContent-Length: 999999999999999999999999999\r\n\r\nabc".as_slice(),
            "cam",
            1024,
            "payload_too_large",
            "",
        ),
    ] {
        let err = mk_cur(input, boundary, max).next_frame_bytes().unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Runtime, code));
        assert!(err.message.contains(needle), "{}", err.message);
    }

    // False-positive boundary prefix inside binary data does not terminate the frame or loop.
    let fake_payload = b"hello\n--camNOTABOUNDARY\n--cam\x0c\n--cam--\r\r\nworld";
    let mut tricky = b"--cam\r\n\r\n".to_vec();
    tricky.extend_from_slice(fake_payload);
    tricky.extend_from_slice(b"\r\n--cam--");
    let mut p_fp = MjpegParser::new(
        SlowReader { data: tricky, pos: 0, step: 5 },
        "cam",
        1024,
        "http://cam/mjpeg".into(),
    );
    assert_eq!(
        (p_fp.next_frame_bytes().unwrap(), p_fp.next_frame_bytes().unwrap()),
        (Some(fake_payload.to_vec()), None)
    );

    // Long trailing LWSP split before `\n` (64+ bytes) must neither split payloads nor desync next part headers.
    let spaces = " ".repeat(64);
    let fp_body = format!("head\n--cam{spaces}NOTBOUNDARY\ntail");
    let mut long_fp = b"--cam\r\n\r\n".to_vec();
    long_fp.extend_from_slice(fp_body.as_bytes());
    long_fp.extend_from_slice(format!("\r\n--cam{spaces}\r\nContent-Type: image/jpeg\r\n\r\n").as_bytes());
    long_fp.extend_from_slice(&j1);
    long_fp.extend_from_slice(b"\r\n--cam--\r\n");
    let mut p_lwsp = MjpegParser::new(
        SlowReader { data: long_fp, pos: 0, step: 71 },
        "cam",
        1024 * 1024,
        "http://cam/mjpeg".into(),
    );
    assert_eq!(
        (
            p_lwsp.next_frame_bytes().unwrap(),
            p_lwsp.next_frame_bytes().unwrap(),
            p_lwsp.next_frame_bytes().unwrap()
        ),
        (Some(fp_body.into_bytes()), Some(j1.clone()), None)
    );

    // Non-image keepalive parts are skipped cleanly.
    let mut mixed = b"--cam\r\nContent-Type: text/plain\r\nContent-Length: 4\r\n\r\nping\r\n".to_vec();
    mixed.extend_from_slice(
        format!("--cam\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", j1.len()).as_bytes(),
    );
    mixed.extend_from_slice(&j1);
    mixed.extend_from_slice(b"\r\n--cam--\r\n");
    let mut p_mix = mk_cur(&mixed, "cam", 1024 * 1024);
    assert_eq!((p_mix.next_frame_bytes().unwrap(), p_mix.next_frame_bytes().unwrap()), (Some(j1), None));
}

#[test]
fn url_file_name_decodes_the_last_path_segment_only() {
    for (url, want) in [
        ("http://h/a/b%20c+d.jpg?x=/e.png#f/g", Some("b c+d.jpg")),
        // Decoded separators stay in the name, so its user has to make it safe.
        ("http://h/%2e%2e%2Fup.jpg", Some("../up.jpg")),
        ("http://h/dir/", Some("")),
        ("http://h", None),
        ("http://h?q=/a.jpg", None),
    ] {
        assert_eq!(url_file_name(url).as_deref(), want, "{url}");
    }
}

#[test]
fn signed_links_and_fragments_are_redacted() {
    let signed = "https://h/a.jpg?X-Amz-Credential=AKIA&X-Amz-Security-Token=T1&x-goog-signature=S1&w=9#access_token=F1&page=2";
    assert_eq!(
        redact_url(signed),
        "https://h/a.jpg?X-Amz-Credential=***&X-Amz-Security-Token=***&x-goog-signature=***&w=9#access_token=***&page=2"
    );
    assert_eq!(extract_url_secrets(signed), ["AKIA", "S1", "T1"]);
    // An image link shows only the names of its parameters.
    for (url, want) in [
        (signed, "https://h/a.jpg?X-Amz-Credential=***&X-Amz-Security-Token=***&x-goog-signature=***&w=***"),
        ("https://u:p@h/a.jpg?bare&&k=#f", "https://***@h/a.jpg?***&&k=***"),
        ("https://h/a.jpg#secret", "https://h/a.jpg"),
        ("https://h/a.jpg", "https://h/a.jpg"),
    ] {
        assert_eq!(redact_image_url(url), want);
    }
}

#[test]
fn url_image_name_needs_a_stem_and_an_image_extension() {
    let split = |stem: &str, ext: &str| Some((stem.to_string(), ext.to_string()));
    for (url, want) in [
        ("http://h/a.b.JPG?x=1", split("a.b", "JPG")),
        ("http://h/...x.png", split("...x", "png")),
        ("http://h/%2e%2e%2Fup.webp", split("../up", "webp")),
        ("http://h/.jpg", None),
        ("http://h/a.jpg%2F", None),
        ("http://h/a.jpg%2F.", None),
        ("http://h/a.mjpeg", None),
        ("http://h/jpg", None),
    ] {
        assert_eq!(url_image_name(url), want, "{url}");
    }
}
