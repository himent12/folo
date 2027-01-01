//! `folo cloud` with `--json` on a data dir and no server of its own: providers, connecting a `remote` server
//! with token from env/stdin, check & offers, instances from the ledger, termination, and CLI secret guards.

mod common;

use std::io::{Read, Write};
use std::path::Path;
use std::process::Stdio;

use common::{
    DEFAULT_TIMEOUT, assert_match, folo_cmd, json_lines, run_cmd, run_cmd_json, s, spawn_serve, vs, vstr,
    write_files,
};
use folo_test_support::{ChildGuard, TestDir};
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use serde_json::{Value, json};

const TOKEN: &str = "cli-remote-token-0123456789";

fn cloud(home: &Path, args: &[&str], env: &[(&str, &str)], stdin: &str) -> (i32, Vec<Value>, String) {
    let mut c = folo_cmd();
    c.arg("cloud").args(args).args(["--json", "--data-dir", s(home)]).envs(env.iter().copied());
    let mut child: ChildGuard =
        c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap().into();
    let drain = |mut r: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut buf = String::new();
            r.read_to_string(&mut buf).unwrap();
            buf
        })
    };
    let out_t = drain(Box::new(child.stdout.take().unwrap()));
    let err_t = drain(Box::new(child.stderr.take().unwrap()));
    child.stdin.take().unwrap().write_all(stdin.as_bytes()).unwrap();
    let status = child.wait().unwrap();
    let (stdout, stderr) = (out_t.join().unwrap(), err_t.join().unwrap());
    (status.code().unwrap(), json_lines(&stdout), stderr)
}

fn failure(home: &Path, args: &[&str], exit: i32) -> String {
    let (code, records, _) = cloud(home, args, &[], "");
    assert_eq!(code, exit, "{args:?}: {records:?}");
    vstr(&records.last().unwrap()["error"]["code"])
}

#[test]
fn connections_offers_and_instances_from_the_command_line() {
    let root = TestDir::new("cli-cloud");
    let home = root.join("home");
    let (code, providers, _) = cloud(&home, &["providers"], &[], "");
    let ids: Vec<&str> = providers.iter().map(|p| vs(&p["id"])).collect();
    assert_eq!((code, ids), (0, vec!["runpod", "colab", "gcp", "remote"]));

    for (args, exit, want) in [
        (&["connect", "runpod", "--secret", "api_key=rpa_LITERAL"][..], 2, "usage"),
        (&["connect", "runpod", "--set", "api_key=rpa_LITERAL"], 2, "usage"),
        (&["connect", "runpod", "--secret", "api_key=env:FOLO_CLI_TEST_UNSET"], 2, "usage"),
        (&["connect", "runpod"], 2, "invalid_body"),
        (&["connect", "nope"], 3, "provider_not_found"),
    ] {
        assert_eq!(failure(&home, args, exit), want, "{args:?}");
    }
    assert!(!home.join("cloud/connections.json").exists(), "nothing stored");

    let mut srv = folo_cmd();
    srv.args(["serve", "--port", "0", "--json", "--token", TOKEN, "--data-dir", s(&root.join("server"))]);
    srv.env("RUST_LOG", "warn").env("FOLO_GPU_ADAPTER", "folo-cli-tests-no-such-adapter");
    let served = spawn_serve(srv, DEFAULT_TIMEOUT, false);

    let set_url = format!("url={}", served.url);
    let a = [
        "connect",
        "remote",
        "--set",
        &set_url,
        "--secret",
        "token=env:FOLO_CLI_TEST_TOKEN",
        "--name",
        "box",
    ];
    let (code, made, err) = cloud(&home, &a, &[("FOLO_CLI_TEST_TOKEN", TOKEN)], "");
    assert_eq!(code, 0, "{err}");
    let exp = json!({"name": "box", "status": "ok", "values": {"url": served.url, "token": "••••6789"}});
    assert_match(&made[0], exp);
    let id = vstr(&made[0]["id"]);

    let stdin_a = ["connect", "remote", "--set", &set_url, "--secret", "token=-"];
    let (code, rec, _) = cloud(&home, &stdin_a, &[], "nope\n");
    assert_eq!((code, rec[0]["error"]["code"].as_str()), (1, Some("cloud_auth_failed")));
    let (code, rec, _) = cloud(&home, &stdin_a, &[], &format!("{TOKEN}\n"));
    assert_eq!((code, rec[0]["name"].as_str()), (0, Some("Remote FOLO server")));
    let second = vstr(&rec[0]["id"]);

    let (_, list, human) = cloud(&home, &["connections"], &[], "");
    assert!(list.len() == 2 && !human.contains(TOKEN));
    let (code, checked, _) = cloud(&home, &["check", &id], &[], "");
    assert_eq!((code, checked[0]["status"].as_str()), (0, Some("ok")));
    let (code, offers, _) = cloud(&home, &["offers", &id], &[], "");
    assert_eq!((code, offers.len(), offers[0]["id"].as_str()), (0, 1, Some("cpu")));
    assert_eq!(failure(&home, &["offers", "cc_none"], 3), "connection_not_found");
    let (code, gone, _) = cloud(&home, &["disconnect", &second], &[], "");
    assert_eq!((code, &gone[0]), (0, &json!({"event": "disconnected", "id": second})));

    // Instances come from the ledger; terminating one that is gone answers its record without the provider.
    let (code, none, _) = cloud(&home, &["instances"], &[], "");
    assert_eq!((code, none.len()), (0, 0));
    assert_eq!(failure(&home, &["terminate", "ci_none"], 3), "instance_not_found");
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let record = json!({
        "id": "ci_0001", "connection_id": id, "provider": "runpod", "provider_ref": "pod1",
        "name": "folo-run_1-abcd", "run_id": "run_1",
        "offer": {"id": "o", "gpu": "RTX 4090", "price_per_hour": 0.69},
        "status": "terminated", "created": rfc3339(now - 7200), "ended": rfc3339(now - 3600)
    });
    write_files(&home, &[("cloud/instances/ci_0001.json", record.to_string().as_bytes())]);
    let (_, listed, _) = cloud(&home, &["instances"], &[], "");
    assert_eq!((listed[0]["id"].as_str(), listed[0]["cost_usd"].as_f64()), (Some("ci_0001"), Some(0.69)));
    let (code, ended, _) = cloud(&home, &["terminate", "ci_0001"], &[], "");
    assert_eq!((code, ended[0]["status"].as_str()), (0, Some("terminated")));

    assert!(std::fs::read_to_string(home.join("cloud/connections.json")).unwrap().contains(TOKEN));
    let (_, shown, _) = run_cmd(folo_cmd().args(["cloud", "connections", "--data-dir", s(&home)]));
    assert!(shown.starts_with("ID ") && shown.contains("box") && !shown.contains(TOKEN), "{shown}");
}

#[test]
fn a_cloud_run_refuses_v2_weights_without_suggesting_their_own_name() {
    let root = TestDir::new("cli-cloud-v2-weights");
    let cache = root.join("weights");
    std::fs::create_dir_all(&cache).unwrap();
    // A published name does not say which architecture its file has.
    let cfg = FoloV2Config::new("n", 2).unwrap();
    let mut m = FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(3)).unwrap();
    m.set_classes(vec!["cat".into(), "dog".into()]).unwrap();
    folo_nn::io::save_weights(cache.join("folo-n.folo"), &m.metadata().unwrap(), &m).unwrap();

    let mut c = folo_cmd();
    c.env("FOLO_WEIGHTS_DIR", &cache).args(["train", "--json", "--data", "none", "--cloud", "cc_none"]);
    let (code, records, stderr) =
        run_cmd_json(c.args(["--weights", "folo-n", "--data-dir", s(&root.join("home"))]));
    assert_eq!(code, 2, "{stderr}");
    let e = &records.last().unwrap()["error"];
    assert!(
        e["code"] == "invalid_config" && vs(&e["message"]).contains("`--weights folo-n` uses folo2-n"),
        "{e}"
    );
    let hint = vs(&e["hint"]);
    assert!(
        hint.contains("v1 architecture") && hint.contains("omit `--cloud`") && !hint.contains("folo-"),
        "{e}"
    );
}

/// Unix seconds as the ledger writes times (`YYYY-MM-DDTHH:MM:SSZ`, UTC).
fn rfc3339(secs: i64) -> String {
    let (days, tod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", tod / 3600, (tod / 60) % 60, tod % 60)
}
