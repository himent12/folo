//! `folo cloud` with `--json` on a data dir and no server of its own: providers, connecting a `remote` server
//! with token from env/stdin, check & offers, instances from the ledger, termination, and CLI secret guards.

mod common;

use common::{
    Cli, DEFAULT_TIMEOUT, JsonPipe, assert_match, s, save_tiny_v2_model, spawn_serve, vs, vstr, write_files,
};
use serde_json::{Value, json};

const TOKEN: &str = "cli-remote-token-0123456789";

fn cloud_stdin(t: &Cli, spec: &str, stdin: &str, expect_exit: i32) -> Value {
    let mut cmd = t.cmd(spec, true);
    let mut pipe = JsonPipe::start(&mut cmd);
    pipe.send(stdin.as_bytes());
    pipe.eof();
    let rec = pipe.next();
    pipe.finish(expect_exit);
    rec
}

#[test]
fn connections_offers_and_instances_from_the_command_line() {
    let t = Cli::new("cli-cloud").prefix("cloud").suffix("--data-dir @home");
    let ids: Vec<String> = t.lines("providers").iter().map(|p| vstr(&p["id"])).collect();
    assert_eq!(ids, ["runpod", "colab", "gcp", "remote"]);

    t.errs(&[
        (2, "usage", "connect runpod --secret api_key=rpa_LITERAL"),
        (2, "usage", "connect runpod --set api_key=rpa_LITERAL"),
        (2, "usage", "connect runpod --secret api_key=env:FOLO_CLI_TEST_UNSET"),
        (2, "invalid_body", "connect runpod"),
        (3, "provider_not_found", "connect nope"),
    ]);
    assert!(!t.join("home/cloud/connections.json").exists(), "nothing stored");

    let srv = Cli::at(&*t)
        .env("RUST_LOG", "warn")
        .env("FOLO_GPU_ADAPTER", "folo-cli-tests-no-such-adapter")
        .cmd(&format!("serve --port 0 --token {TOKEN} --data-dir @server"), true);
    let served = spawn_serve(srv, DEFAULT_TIMEOUT, false);

    let made = Cli::at(&*t).prefix("cloud").suffix("--data-dir @home").env("FOLO_CLI_TEST_TOKEN", TOKEN).one(
        &format!("connect remote --set url={} --secret token=env:FOLO_CLI_TEST_TOKEN --name box", served.url),
    );
    assert_match(
        &made,
        json!({"name": "box", "status": "ok", "values": {"url": served.url, "token": "••••6789"}}),
    );
    let id = vstr(&made["id"]);

    let stdin_spec = format!("connect remote --set url={} --secret token=-", served.url);
    let bad = cloud_stdin(&t, &stdin_spec, "nope\n", 1);
    assert_eq!(bad["error"]["code"], "cloud_auth_failed");
    let ok = cloud_stdin(&t, &stdin_spec, &format!("{TOKEN}\n"), 0);
    assert_eq!(ok["name"], "Remote FOLO server");
    let second = vstr(&ok["id"]);

    let (list, human) = t.both("connections");
    assert!(list.len() == 2 && !human.contains(TOKEN));
    assert_eq!(t.one(&format!("check {id}"))["status"], "ok");
    let offers = t.lines(&format!("offers {id}"));
    assert_eq!((offers.len(), offers[0]["id"].as_str()), (1, Some("cpu")));
    t.err(3, "connection_not_found", "offers cc_none");
    assert_eq!(t.one(&format!("disconnect {second}")), json!({"event": "disconnected", "id": second}));

    // Instances come from the ledger; terminating one that is gone answers its record without the provider.
    assert!(t.lines("instances").is_empty());
    t.err(3, "instance_not_found", "terminate ci_none");
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let record = json!({
        "id": "ci_0001", "connection_id": id, "provider": "runpod", "provider_ref": "pod1",
        "name": "folo-run_1-abcd", "run_id": "run_1",
        "offer": {"id": "o", "gpu": "RTX 4090", "price_per_hour": 0.69},
        "status": "terminated", "created": rfc3339(now - 7200), "ended": rfc3339(now - 3600)
    });
    write_files(&t.join("home"), &[("cloud/instances/ci_0001.json", record.to_string().as_bytes())]);
    let listed = t.one("instances");
    assert_eq!((listed["id"].as_str(), listed["cost_usd"].as_f64()), (Some("ci_0001"), Some(0.69)));
    assert_eq!(t.one("terminate ci_0001")["status"], "terminated");

    assert!(std::fs::read_to_string(t.join("home/cloud/connections.json")).unwrap().contains(TOKEN));
    let shown = t.text("connections");
    assert!(shown.starts_with("ID ") && shown.contains("box") && !shown.contains(TOKEN), "{shown}");
}

#[test]
fn a_cloud_run_refuses_v2_weights_without_suggesting_their_own_name() {
    let t = Cli::new("cli-cloud-v2-weights");
    let cache = t.join("weights");
    std::fs::create_dir_all(&cache).unwrap();
    // A published name does not say which architecture its file has.
    save_tiny_v2_model(&cache.join("folo-n.folo"), &["cat", "dog"], 64, 3);

    let e = Cli::at(&*t).env("FOLO_WEIGHTS_DIR", s(&cache)).err_msg(
        2,
        "invalid_config",
        "`--weights folo-n` uses folo2-n",
        "train --data none --cloud cc_none --weights folo-n --data-dir @home",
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
