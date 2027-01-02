//! End-to-end CLI tests for `folo serve --tls-cert / --tls-key` (`FOLO_TLS_CERT` / `FOLO_TLS_KEY`) and
//! `folo mcp --tls-ca` (`FOLO_TLS_CA`).

mod common;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use common::{
    Cli, DEFAULT_TIMEOUT, assert_described_args, assert_match, assert_mcp_mode, mcp_folo_info, read_json,
    run_cmd_json, s, spawn_serve, vs,
};
use serde_json::{Value, json};

const SECRET: &str = "cli-tls-token-0123456789";

fn tls(tag: &str) -> Cli {
    Cli::new(tag).clean().env("FOLO_GPU_BACKEND", "webgpu")
}

fn tls_at(dir: &Path) -> Cli {
    Cli::at(dir).clean().env("FOLO_GPU_BACKEND", "webgpu")
}

fn write_cert(dir: &Path, stem: &str, sans: &[&str]) -> (PathBuf, PathBuf, String) {
    let params = rcgen::CertificateParams::new(sans.iter().map(|s| (*s).into()).collect::<Vec<_>>()).unwrap();
    let key = rcgen::KeyPair::generate().unwrap();
    let (cert_pem, key_pem) = (params.self_signed(&key).unwrap().pem(), key.serialize_pem());
    let (cp, kp) = (dir.join(format!("{stem}.pem")), dir.join(format!("{stem}.key")));
    std::fs::write(&cp, &cert_pem).unwrap();
    std::fs::write(&kp, &key_pem).unwrap();
    (cp, kp, cert_pem)
}

#[test]
fn serve_tls_serves_https_with_token_and_mcp_proxy() {
    let t = tls("cli-serve-tls");
    let (cert_p, key_p, _) = write_cert(&t, "srv", &["localhost", "127.0.0.1"]);

    let cmd = tls_at(&t)
        .env("FOLO_TLS_CERT", s(&cert_p))
        .env("FOLO_TLS_KEY", s(&key_p))
        .env("FOLO_TOKEN", SECRET)
        .cmd("serve --mock --port 0", true);
    let served = spawn_serve(cmd, DEFAULT_TIMEOUT, true);
    let api = format!("{}/api", served.url);
    assert_match(&served.listening, json!({"tls": true, "token": true, "api": api}));
    assert!(served.url.starts_with("https://127.0.0.1:"));
    let line = served
        .stderr
        .as_ref()
        .unwrap()
        .find_line_within(Duration::from_secs(10), |l| l.contains("TLS:") && l.contains("enabled"));
    assert!(line.contains("enabled"));

    let (t5, t15) = (Duration::from_secs(5), Duration::from_secs(15));
    let client = folo_client::Client::with_tls_ca_file(&served.url, t5, t15, &cert_p).unwrap();
    assert_eq!(client.get::<Value>("/health").unwrap()["status"], "ok");
    let unauth = client.get::<Value>("/system").unwrap_err();
    assert_eq!((unauth.status.map(|s| s.as_u16()), unauth.code()), (Some(401), "unauthorized"));
    let authed = client.token(SECRET);
    assert!(authed.get::<Value>("/system").unwrap()["cpu"]["threads"].as_u64().unwrap() >= 1);

    let mut plain = TcpStream::connect(served.url.trim_start_matches("https://")).unwrap();
    plain.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let _ = plain.write_all(b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    let mut buf = Vec::new();
    let _ = plain.read_to_end(&mut buf);
    assert!(!buf.starts_with(b"HTTP/1.1 200") && authed.get::<Value>("/health").unwrap()["status"] == "ok");

    let mcp = t.cmd(&format!("mcp --server {} --token {SECRET} --tls-ca @srv.pem", served.url), false);
    let info = mcp_folo_info(mcp, DEFAULT_TIMEOUT);
    assert_mcp_mode(&info, "proxy");
    assert!(info.contains("https://127.0.0.1:"));
}

#[test]
fn serve_tls_rejects_unpaired_missing_malformed_and_mismatched_files_upfront() {
    let t = tls("cli-serve-tls-errors");
    let (cert_p, key_a_p, cert_a) = write_cert(&t, "a", &["localhost"]);
    let _ = write_cert(&t, "b", &["localhost"]);
    std::fs::write(t.join("bad.pem"), "not valid pem data").unwrap();
    std::fs::write(
        t.join("bad-chain.pem"),
        format!("{cert_a}\n-----BEGIN CERTIFICATE-----\nAA==\n-----END CERTIFICATE-----\n"),
    )
    .unwrap();

    for (extra, want_exit, want_code, needle) in [
        ("--tls-cert @a.pem", 2, "usage", Some("--tls-key")),
        ("--tls-key @a.key", 2, "usage", Some("--tls-cert")),
        ("--tls-cert @does-not-exist.pem --tls-key @a.key", 3, "path_not_found", None),
        ("--tls-cert @a.pem --tls-key @does-not-exist.pem", 3, "path_not_found", None),
        ("--tls-cert @bad.pem --tls-key @a.key", 1, "serve_failed", None),
        ("--tls-cert @a.pem --tls-key @bad.pem", 1, "serve_failed", None),
        ("--tls-cert @a.pem --tls-key @b.key", 1, "serve_failed", Some("do not match")),
        ("--tls-cert @bad-chain.pem --tls-key @a.key", 1, "serve_failed", None),
    ] {
        let e = t.err(want_exit, want_code, &format!("serve --mock --port 0 {extra}"));
        assert!(needle.is_none_or(|m| vs(&e["message"]).contains(m)), "{e}");
    }
    tls_at(&t).env("FOLO_TLS_CERT", s(&cert_p)).usage("serve --mock --port 0");
    let (code, recs, _) =
        run_cmd_json(t.cmd("serve --mock --port 0", true).args(["--tls-cert", "", "--tls-key", s(&key_a_p)]));
    assert_eq!((code, recs.last().unwrap()["error"]["code"].as_str()), (2, Some("usage")));

    for (ca, want) in [("@does-not-exist.pem", 3), ("@bad.pem", 2)] {
        let (code, stdout, _) = t.run_raw(&format!("mcp --server https://127.0.0.1:1 --tls-ca {ca}"));
        assert!(code == want && stdout.is_empty());
    }

    let serve_desc = t.one("describe serve");
    assert_described_args(
        &serve_desc,
        &[
            (
                "tls_cert",
                json!({"long": "--tls-cert", "env": "FOLO_TLS_CERT", "type": "path", "requires": ["--tls-key"]}),
            ),
            (
                "tls_key",
                json!({"long": "--tls-key", "env": "FOLO_TLS_KEY", "type": "path", "requires": ["--tls-cert"]}),
            ),
        ],
    );
    assert_eq!(common::described_arg(&serve_desc, "port")["bounds"], json!({"minimum": 0, "maximum": 65535}));

    let sentinel = "CLISECRETKEYBYTES987654321";
    std::fs::write(
        t.join("mangled-key.pem"),
        format!("-----BEGIN PRIVATE KEY-----{sentinel}-----END PRIVATE KEY-----"),
    )
    .unwrap();
    let (code, stdout, stderr) =
        t.run_raw("serve --mock --json --port 0 --tls-cert @a.pem --tls-key @mangled-key.pem");
    assert!(code == 1 && !stdout.contains(sentinel) && !stderr.contains(sentinel));
    assert!(!stdout.contains("67, 76, 73, 83") && !stderr.contains("67, 76, 73, 83"));

    std::fs::write(
        t.join("bad-ca-der.pem"),
        "-----BEGIN CERTIFICATE-----\nAA==\n-----END CERTIFICATE-----\n",
    )
    .unwrap();
    for bad_ca in ["@bad.pem", "@bad-ca-der.pem"] {
        let (code, stdout, _) = t.run_raw(&format!("mcp --data-dir @fresh-mcp-data --tls-ca {bad_ca}"));
        assert!(code == 2 && stdout.is_empty() && !t.join("fresh-mcp-data/serve.lock").exists());
    }
}

#[test]
fn serve_tls_preserves_dns_host_for_dns_only_cert_and_mcp_auto_proxy() {
    let t = tls("cli-serve-tls-dns");
    let (cert_p, _, _) = write_cert(&t, "dns", &["localhost"]);

    let cmd = t
        .cmd("serve --host localhost --port 0 --data-dir @data --tls-cert @dns.pem --tls-key @dns.key", true);
    let served = spawn_serve(cmd, DEFAULT_TIMEOUT, false);
    assert!(served.url.starts_with("https://localhost:"));
    assert_eq!(read_json::<Value>(&t.join("data/serve.json"))["url"], served.url);
    let t5 = Duration::from_secs(5);
    let client = folo_client::Client::with_tls_ca_file(&served.url, t5, DEFAULT_TIMEOUT, &cert_p).unwrap();
    assert!(client.get::<Value>("/system").unwrap()["data_dir"].is_string());

    let info = mcp_folo_info(t.cmd("mcp --data-dir @data --tls-ca @dns.pem", false), DEFAULT_TIMEOUT);
    assert_mcp_mode(&info, "proxy");
    assert!(info.contains("https://localhost:"));

    std::fs::write(t.join("not-a-ca.pem"), "not pem").unwrap();
    let (code, stdout, _) = t.run_raw("mcp --data-dir @data --tls-ca @not-a-ca.pem");
    assert!(code == 2 && stdout.is_empty());

    let bind = vs(&served.listening["bind"]);
    tls_at(&t).env("FOLO_TLS_CA", s(&cert_p)).err_msg(
        1,
        "cloud_unavailable",
        "does not match the hostname or IP in the URL",
        &format!("cloud connect remote --data-dir @control-dns-mismatch --set url=https://{bind}"),
    );
}

#[test]
fn serve_tls_works_with_bench_label_and_cloud_remote() {
    let t = tls("cli-serve-tls-clients");
    let (cert_p, _, _) = write_cert(&t, "self", &["127.0.0.1"]);
    let (other_p, _, _) = write_cert(&t, "other", &["127.0.0.1"]);
    std::fs::write(t.join("bad-ca.pem"), "not valid pem").unwrap();
    let miss_p = t.join("missing-ca.pem");
    let (cs, os, ms) = (s(&cert_p), s(&other_p), s(&miss_p));

    let cmd = t.cmd(
        &format!("serve --data-dir @worker-data --port 0 --device cpu --token {SECRET} --tls-cert @self.pem --tls-key @self.key"),
        true,
    );
    let served = spawn_serve(cmd, DEFAULT_TIMEOUT, false);
    assert!(served.url.starts_with("https://127.0.0.1:"));
    let (https_url, http_url) = (served.url.as_str(), served.url.replacen("https://", "http://", 1));
    let authed = tls_at(&t).env("FOLO_TOKEN", SECRET).env("FOLO_TLS_CA", cs);

    for (sub, field) in [("bench list", "benchmarks"), ("label jobs", "jobs")] {
        assert_eq!(
            t.one(&format!("{sub} --server {https_url} --token {SECRET} --tls-ca @self.pem"))[field],
            json!([])
        );
        assert_eq!(authed.one(&format!("{sub} --data-dir @worker-data"))[field], json!([]));
        t.errs(&[
            (2, "usage", &format!("{sub} --data-dir @worker-data --tls-ca @bad-ca.pem")),
            (3, "path_not_found", &format!("{sub} --data-dir @worker-data --tls-ca @missing-ca.pem")),
        ]);
    }

    let connect_spec = |url: &str, extra: &str| {
        format!(
            "cloud connect remote --data-dir @control-data --set url={url} --secret token=env:FOLO_TOKEN {extra}"
        )
    };
    for (target, ca, exit, want_code, needle) in [
        (https_url, None, 1, "cloud_unavailable", "FOLO_TLS_CA=<ca.pem>"),
        (https_url, Some(os), 1, "cloud_unavailable", "not trusted by FOLO_TLS_CA"),
        (https_url, Some(ms), 2, "invalid_body", "FOLO_TLS_CA"),
        (&http_url, None, 1, "cloud_unavailable", "use https:// instead of http://"),
    ] {
        let mut c = tls_at(&t).env("FOLO_TOKEN", SECRET);
        if let Some(p) = ca {
            c = c.env("FOLO_TLS_CA", p);
        }
        c.err_msg(exit, want_code, needle, &connect_spec(target, ""));
    }

    let conn = authed.one(&connect_spec(https_url, "--name tls-worker"));
    assert_eq!(conn["status"], "ok");
    let id = vs(&conn["id"]);
    let with_ca = tls_at(&t).env("FOLO_TLS_CA", cs);
    assert_eq!(with_ca.one(&format!("cloud check {id} --data-dir @control-data"))["status"], "ok");
    assert_eq!(with_ca.one(&format!("cloud offers {id} --data-dir @control-data"))["id"], "cpu");
}
