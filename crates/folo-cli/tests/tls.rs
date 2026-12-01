//! End-to-end CLI tests for `folo serve --tls-cert / --tls-key` (`FOLO_TLS_CERT` / `FOLO_TLS_KEY`) and
//! `folo mcp --tls-ca` (`FOLO_TLS_CA`).

mod common;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use common::{
    DEFAULT_TIMEOUT, assert_match, assert_mcp_mode, folo_cmd_clean, mcp_folo_info, run_cmd, s, spawn_serve,
    varr, vs,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};

const SECRET: &str = "cli-tls-token-0123456789";

fn tls_cmd() -> Command {
    let mut c = folo_cmd_clean();
    c.env("FOLO_GPU_BACKEND", "webgpu");
    c
}

fn write_cert(dir: &Path, stem: &str, sans: &[&str]) -> (PathBuf, PathBuf, String) {
    let sans: Vec<String> = sans.iter().map(|s| (*s).into()).collect();
    let params = rcgen::CertificateParams::new(sans).unwrap();
    let key = rcgen::KeyPair::generate().unwrap();
    let (cert_pem, key_pem) = (params.self_signed(&key).unwrap().pem(), key.serialize_pem());
    let (cp, kp) = (dir.join(format!("{stem}.pem")), dir.join(format!("{stem}.key")));
    std::fs::write(&cp, &cert_pem).unwrap();
    std::fs::write(&kp, &key_pem).unwrap();
    (cp, kp, cert_pem)
}

fn run_json(args: &[&str], env: &[(&str, &str)]) -> (i32, Value) {
    let (code, stdout, stderr) = run_cmd(tls_cmd().args(args).envs(env.iter().copied()).stdin(Stdio::null()));
    let last = stdout
        .lines()
        .last()
        .and_then(|l| serde_json::from_str(l).ok())
        .unwrap_or_else(|| panic!("{args:?}: expected JSON, got stdout={stdout:?} stderr={stderr}"));
    (code, last)
}

#[test]
fn serve_tls_serves_https_with_token_and_mcp_proxy() {
    let dir = TestDir::new("cli-serve-tls");
    let (cert_p, key_p, _) = write_cert(&dir, "srv", &["localhost", "127.0.0.1"]);

    let mut cmd = tls_cmd();
    cmd.args(["serve", "--mock", "--port", "0", "--json"]);
    cmd.env("FOLO_TLS_CERT", &cert_p).env("FOLO_TLS_KEY", &key_p).env("FOLO_TOKEN", SECRET);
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

    let mut mcp = tls_cmd();
    mcp.args(["mcp", "--server", &served.url, "--token", SECRET, "--tls-ca", s(&cert_p)]);
    let info = mcp_folo_info(mcp, DEFAULT_TIMEOUT);
    assert_mcp_mode(&info, "proxy");
    assert!(info.contains("https://127.0.0.1:"));
}

#[test]
fn serve_tls_rejects_unpaired_missing_malformed_and_mismatched_files_upfront() {
    let dir = TestDir::new("cli-serve-tls-errors");
    let (cert_p, key_a_p, cert_a) = write_cert(&dir, "a", &["localhost"]);
    let (_, key_b_p, _) = write_cert(&dir, "b", &["localhost"]);
    let (bad_p, miss_p, chain_p) =
        (dir.join("bad.pem"), dir.join("does-not-exist.pem"), dir.join("bad-chain.pem"));
    std::fs::write(&bad_p, "not valid pem data").unwrap();
    let bad_chain = format!("{cert_a}\n-----BEGIN CERTIFICATE-----\nAA==\n-----END CERTIFICATE-----\n");
    std::fs::write(&chain_p, bad_chain).unwrap();
    let (cs, ka, kb, bs, ms, bc) = (s(&cert_p), s(&key_a_p), s(&key_b_p), s(&bad_p), s(&miss_p), s(&chain_p));

    for (extra, env, want_exit, want_code, needle) in [
        (&["--tls-cert", cs][..], &[][..], 2, "usage", Some("--tls-key")),
        (&["--tls-key", ka], &[], 2, "usage", Some("--tls-cert")),
        (&[], &[("FOLO_TLS_CERT", cs)], 2, "usage", None),
        (&["--tls-cert", "", "--tls-key", ka], &[], 2, "usage", None),
        (&["--tls-cert", ms, "--tls-key", ka], &[], 3, "path_not_found", None),
        (&["--tls-cert", cs, "--tls-key", ms], &[], 3, "path_not_found", None),
        (&["--tls-cert", bs, "--tls-key", ka], &[], 1, "serve_failed", None),
        (&["--tls-cert", cs, "--tls-key", bs], &[], 1, "serve_failed", None),
        (&["--tls-cert", cs, "--tls-key", kb], &[], 1, "serve_failed", Some("do not match")),
        (&["--tls-cert", bc, "--tls-key", ka], &[], 1, "serve_failed", None),
    ] {
        let a = [&["serve", "--mock", "--json", "--port", "0"][..], extra].concat();
        let (code, v) = run_json(&a, env);
        assert_eq!((code, v["error"]["code"].as_str()), (want_exit, Some(want_code)), "{extra:?}: {v}");
        assert!(needle.is_none_or(|m| vs(&v["error"]["message"]).contains(m)));
    }

    for (ca, want) in [(ms, 3), (bs, 2)] {
        let mut c = tls_cmd();
        c.args(["mcp", "--server", "https://127.0.0.1:1", "--tls-ca", ca]).stdin(Stdio::null());
        let (code, stdout, _) = run_cmd(&mut c);
        assert!(code == want && stdout.is_empty());
    }

    let (code, v) = run_json(&["describe", "serve", "--json"], &[]);
    let find = |n: &str| varr(&v["args"]).iter().find(|a| a["name"] == n).unwrap();
    assert_eq!(code, 0);
    let tc = json!({"long": "--tls-cert", "env": "FOLO_TLS_CERT", "type": "path", "requires": ["--tls-key"]});
    let tk = json!({"long": "--tls-key", "env": "FOLO_TLS_KEY", "type": "path", "requires": ["--tls-cert"]});
    assert_match(find("tls_cert"), tc);
    assert_match(find("tls_key"), tk);
    assert_eq!(find("port")["bounds"], json!({"minimum": 0, "maximum": 65535}));

    let (sentinel, mangled) = ("CLISECRETKEYBYTES987654321", dir.join("mangled-key.pem"));
    std::fs::write(&mangled, format!("-----BEGIN PRIVATE KEY-----{sentinel}-----END PRIVATE KEY-----"))
        .unwrap();
    let mut c = tls_cmd();
    c.args(["serve", "--mock", "--json", "--port", "0", "--tls-cert", cs, "--tls-key", s(&mangled)]);
    let (code, stdout, stderr) = run_cmd(c.stdin(Stdio::null()));
    assert!(code == 1 && !stdout.contains(sentinel) && !stderr.contains(sentinel));
    assert!(!stdout.contains("67, 76, 73, 83") && !stderr.contains("67, 76, 73, 83"));

    let (bad_ca_der, fresh) = (dir.join("bad-ca-der.pem"), dir.join("fresh-mcp-data"));
    std::fs::write(&bad_ca_der, "-----BEGIN CERTIFICATE-----\nAA==\n-----END CERTIFICATE-----\n").unwrap();
    for bad_ca in [bs, s(&bad_ca_der)] {
        let mut c = tls_cmd();
        c.args(["mcp", "--data-dir", s(&fresh), "--tls-ca", bad_ca]).stdin(Stdio::null());
        let (code, stdout, _) = run_cmd(&mut c);
        assert!(code == 2 && stdout.is_empty() && !fresh.join("serve.lock").exists());
    }
}

#[test]
fn serve_tls_preserves_dns_host_for_dns_only_cert_and_mcp_auto_proxy() {
    let dir = TestDir::new("cli-serve-tls-dns");
    let data = dir.join("data");
    let (cert_p, key_p, _) = write_cert(&dir, "dns", &["localhost"]);

    let mut cmd = tls_cmd();
    cmd.args(["serve", "--host", "localhost", "--port", "0", "--json", "--data-dir", s(&data)]);
    cmd.args(["--tls-cert", s(&cert_p), "--tls-key", s(&key_p)]);
    let served = spawn_serve(cmd, DEFAULT_TIMEOUT, false);
    assert!(served.url.starts_with("https://localhost:"));
    let sj: Value = serde_json::from_slice(&std::fs::read(data.join("serve.json")).unwrap()).unwrap();
    assert_eq!(sj["url"], served.url);
    let t5 = Duration::from_secs(5);
    let client = folo_client::Client::with_tls_ca_file(&served.url, t5, DEFAULT_TIMEOUT, &cert_p).unwrap();
    assert!(client.get::<Value>("/system").unwrap()["data_dir"].is_string());

    let mut mcp = tls_cmd();
    mcp.args(["mcp", "--data-dir", s(&data), "--tls-ca", s(&cert_p)]);
    let info = mcp_folo_info(mcp, DEFAULT_TIMEOUT);
    assert_mcp_mode(&info, "proxy");
    assert!(info.contains("https://localhost:"));

    let bad_ca = dir.join("not-a-ca.pem");
    std::fs::write(&bad_ca, "not pem").unwrap();
    let mut c = tls_cmd();
    c.args(["mcp", "--data-dir", s(&data), "--tls-ca", s(&bad_ca)]).stdin(Stdio::null());
    let (code, stdout, _) = run_cmd(&mut c);
    assert!(code == 2 && stdout.is_empty());

    let bind_url = format!("url=https://{}", vs(&served.listening["bind"]));
    let ctrl = dir.join("control-dns-mismatch");
    let a = ["cloud", "connect", "remote", "--data-dir", s(&ctrl), "--set", &bind_url, "--json"];
    let (code, v) = run_json(&a, &[("FOLO_TLS_CA", s(&cert_p))]);
    assert!(code == 1 && v["error"]["code"] == "cloud_unavailable");
    assert!(vs(&v["error"]["message"]).contains("does not match the hostname or IP in the URL"));
}

#[test]
fn serve_tls_works_with_bench_label_and_cloud_remote() {
    let dir = TestDir::new("cli-serve-tls-clients");
    let (worker, control) = (dir.join("worker-data"), dir.join("control-data"));
    let (cert_p, key_p, _) = write_cert(&dir, "self", &["127.0.0.1"]);
    let (other_p, _, _) = write_cert(&dir, "other", &["127.0.0.1"]);
    let (bad_p, miss_p) = (dir.join("bad-ca.pem"), dir.join("missing-ca.pem"));
    std::fs::write(&bad_p, "not valid pem").unwrap();
    let (cs, os, bs, ms, ws, ctrl) =
        (s(&cert_p), s(&other_p), s(&bad_p), s(&miss_p), s(&worker), s(&control));

    let mut cmd = tls_cmd();
    cmd.args(["serve", "--data-dir", ws, "--port", "0", "--device", "cpu", "--token", SECRET, "--json"]);
    cmd.args(["--tls-cert", cs, "--tls-key", s(&key_p)]);
    let served = spawn_serve(cmd, DEFAULT_TIMEOUT, false);
    assert!(served.url.starts_with("https://127.0.0.1:"));
    let (https_url, http_url) = (served.url.as_str(), served.url.replacen("https://", "http://", 1));
    let run_ok = |args: &[&str], env: &[(&str, &str)]| -> Value {
        let (code, v) = run_json(args, env);
        assert_eq!(code, 0, "{args:?}: {v}");
        v
    };

    for (sub, field) in [(&["bench", "list"][..], "benchmarks"), (&["label", "jobs"], "jobs")] {
        let a = [sub[0], sub[1], "--server", https_url, "--token", SECRET, "--tls-ca", cs, "--json"];
        assert_eq!(run_ok(&a, &[])[field], json!([]));
        let env = [("FOLO_TOKEN", SECRET), ("FOLO_TLS_CA", cs)];
        assert_eq!(run_ok(&[sub[0], sub[1], "--data-dir", ws, "--json"], &env)[field], json!([]));
        for (ca, exit, want) in [(bs, 2, "usage"), (ms, 3, "path_not_found")] {
            let (code, v) = run_json(&[sub[0], sub[1], "--data-dir", ws, "--tls-ca", ca, "--json"], &[]);
            assert_eq!((code, v["error"]["code"].as_str()), (exit, Some(want)));
        }
    }

    let connect = |url: &str, extra: &[&str], env: &[(&str, &str)]| {
        let set_url = format!("url={url}");
        let base = [
            "cloud",
            "connect",
            "remote",
            "--data-dir",
            ctrl,
            "--set",
            &set_url,
            "--secret",
            "token=env:FOLO_TOKEN",
            "--json",
        ];
        run_json(&[&base[..], extra].concat(), env)
    };
    for (target, env, exit, want_code, needle) in [
        (https_url, &[("FOLO_TOKEN", SECRET)][..], 1, "cloud_unavailable", "FOLO_TLS_CA=<ca.pem>"),
        (
            https_url,
            &[("FOLO_TOKEN", SECRET), ("FOLO_TLS_CA", os)],
            1,
            "cloud_unavailable",
            "not trusted by FOLO_TLS_CA",
        ),
        (https_url, &[("FOLO_TOKEN", SECRET), ("FOLO_TLS_CA", ms)], 2, "invalid_body", "FOLO_TLS_CA"),
        (&http_url, &[("FOLO_TOKEN", SECRET)], 1, "cloud_unavailable", "use https:// instead of http://"),
    ] {
        let (code, v) = connect(target, &[], env);
        assert!(
            code == exit && v["error"]["code"] == want_code && vs(&v["error"]["message"]).contains(needle),
            "{v}"
        );
    }

    let env = [("FOLO_TOKEN", SECRET), ("FOLO_TLS_CA", cs)];
    let (code, conn) = connect(https_url, &["--name", "tls-worker"], &env);
    assert!(code == 0 && conn["status"] == "ok", "{conn}");
    let id = vs(&conn["id"]);
    let ca_env = [("FOLO_TLS_CA", cs)];
    assert_eq!(run_ok(&["cloud", "check", id, "--data-dir", ctrl, "--json"], &ca_env)["status"], "ok");
    assert_eq!(run_ok(&["cloud", "offers", id, "--data-dir", ctrl, "--json"], &ca_env)["id"], "cpu");
}
