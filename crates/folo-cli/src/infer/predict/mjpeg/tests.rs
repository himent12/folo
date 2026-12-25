//! Unit tests for HTTP/MJPEG URL redaction, `Content-Type` parsing, and incremental framing.

use std::io::{Cursor, Read};

use folo_data::{Image, ImageFormat};

use crate::output::ExitCode;

use super::parser::MjpegParser;
use super::{
    HttpStreamKind, MjpegSource, extract_url_secrets, parse_content_type, redact_url, redact_urls_in_text,
    url_has_video_ext,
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
    assert_eq!(
        parse_content_type("multipart/x-mixed-replace; boundary=frame").unwrap(),
        HttpStreamKind::Multipart { boundary: "frame".into() }
    );
    assert_eq!(
        parse_content_type(
            "Multipart/X-Mixed-Replace; comment=\"a;boundary=wrong\"; Boundary=\"--my;bound\""
        )
        .unwrap(),
        HttpStreamKind::Multipart { boundary: "--my;bound".into() }
    );
    assert_eq!(parse_content_type("image/jpeg").unwrap(), HttpStreamKind::SingleImage);
    assert_eq!(parse_content_type("video/mp4").unwrap(), HttpStreamKind::Video);
    assert_eq!(parse_content_type("application/vnd.apple.mpegurl").unwrap(), HttpStreamKind::Video);
    assert!(parse_content_type("image/").is_err());
    assert!(parse_content_type("video/").is_err());
    assert!(parse_content_type("multipart/x-mixed-replace; boundary=\"unterminated").is_err());
    assert!(parse_content_type("multipart/x-mixed-replace").is_err());
    assert!(parse_content_type("text/html; charset=utf-8").is_err());
    assert!(parse_content_type("").is_err());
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
    let mut wire = Vec::new();
    wire.extend_from_slice(b"--cam\r\nContent-Type: image/jpeg\r\n\r\n");
    wire.extend_from_slice(&j1);
    wire.extend_from_slice(b"\r\n--cam--\r\n");

    // Header declared `boundary=--cam`, body sends `--cam`.
    let mut p = MjpegParser::new(Cursor::new(wire.clone()), "--cam", 1024 * 1024, "http://cam/mjpeg".into());
    assert_eq!(p.next_frame_bytes().unwrap(), Some(j1.clone()));
    assert_eq!(p.next_frame_bytes().unwrap(), None);

    // Enforce tight frame size limit (boundary-delimited).
    let mut p_small = MjpegParser::new(Cursor::new(wire), "--cam", 32, "http://cam/mjpeg".into());
    let err = p_small.next_frame_bytes().unwrap_err();
    assert_eq!((err.exit, err.code.as_str()), (ExitCode::Runtime, "payload_too_large"));

    // Enforce tight frame size limit via Content-Length before reading body.
    let cl_wire = b"--cam\r\nContent-Length: 999999\r\n\r\nabc";
    let mut p_cl = MjpegParser::new(Cursor::new(cl_wire), "cam", 64, "http://cam/mjpeg".into());
    let err = p_cl.next_frame_bytes().unwrap_err();
    assert_eq!((err.exit, err.code.as_str()), (ExitCode::Runtime, "payload_too_large"));

    // Truncated Content-Length frame before EOF.
    let trunc = b"--cam\r\nContent-Length: 100\r\n\r\nshort";
    let mut p_tr = MjpegParser::new(Cursor::new(trunc), "cam", 1024, "http://cam/mjpeg".into());
    let err = p_tr.next_frame_bytes().unwrap_err();
    assert_eq!((err.exit, err.code.as_str()), (ExitCode::Runtime, "stream_error"));
    assert!(err.message.contains("truncated"), "{}", err.message);

    // False-positive boundary prefix inside binary data does not terminate the frame or loop.
    let mut tricky = Vec::new();
    tricky.extend_from_slice(b"--cam\r\n\r\n");
    let fake_payload = b"hello\n--camNOTABOUNDARY\nworld";
    tricky.extend_from_slice(fake_payload);
    tricky.extend_from_slice(b"\r\n--cam--");
    let mut p_fp = MjpegParser::new(
        SlowReader { data: tricky, pos: 0, step: 5 },
        "cam",
        1024,
        "http://cam/mjpeg".into(),
    );
    assert_eq!(p_fp.next_frame_bytes().unwrap(), Some(fake_payload.to_vec()));
    assert_eq!(p_fp.next_frame_bytes().unwrap(), None);

    // Long trailing LWSP split before `\n` (64+ bytes) must neither split payloads nor desync next part headers.
    let spaces = " ".repeat(64);
    let mut long_fp = Vec::new();
    long_fp.extend_from_slice(b"--cam\r\n\r\n");
    let fp_body = format!("head\n--cam{spaces}NOTBOUNDARY\ntail");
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
    assert_eq!(p_lwsp.next_frame_bytes().unwrap(), Some(fp_body.into_bytes()));
    assert_eq!(p_lwsp.next_frame_bytes().unwrap(), Some(j1.clone()));
    assert_eq!(p_lwsp.next_frame_bytes().unwrap(), None);

    // Wrong boundary in a non-empty multipart body fails with `stream_error` instead of clean EOF.
    let wrong_bound = b"--other\r\nContent-Type: image/jpeg\r\n\r\nabc\r\n--other--\r\n";
    let mut p_wrong = MjpegParser::new(Cursor::new(wrong_bound), "frame", 1024, "http://cam/mjpeg".into());
    let err = p_wrong.next_frame_bytes().unwrap_err();
    assert_eq!((err.exit, err.code.as_str()), (ExitCode::Runtime, "stream_error"));

    // Non-image keepalive parts are skipped cleanly; conflicting or `+` Content-Length fails with `stream_error`.
    let mut mixed = Vec::new();
    mixed.extend_from_slice(b"--cam\r\nContent-Type: text/plain\r\nContent-Length: 4\r\n\r\nping\r\n");
    mixed.extend_from_slice(
        format!("--cam\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", j1.len()).as_bytes(),
    );
    mixed.extend_from_slice(&j1);
    mixed.extend_from_slice(b"\r\n--cam--\r\n");
    let mut p_mix = MjpegParser::new(Cursor::new(mixed), "cam", 1024 * 1024, "http://cam/mjpeg".into());
    assert_eq!(p_mix.next_frame_bytes().unwrap(), Some(j1));
    assert_eq!(p_mix.next_frame_bytes().unwrap(), None);

    let plus_cl = b"--cam\r\nContent-Length: +10\r\n\r\n0123456789";
    let err = MjpegParser::new(Cursor::new(plus_cl), "cam", 1024, "http://cam/mjpeg".into())
        .next_frame_bytes()
        .unwrap_err();
    assert_eq!(err.code.as_str(), "stream_error");

    let huge_cl = b"--cam\r\nContent-Length: 999999999999999999999999999\r\n\r\nabc";
    let err = MjpegParser::new(Cursor::new(huge_cl), "cam", 1024, "http://cam/mjpeg".into())
        .next_frame_bytes()
        .unwrap_err();
    assert_eq!(err.code.as_str(), "payload_too_large");
}
