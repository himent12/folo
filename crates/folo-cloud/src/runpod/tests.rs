//! Unit tests of the RunPod provider against the scripted HTTP server of `crate::fixture`.

use super::*;
use folo_api::CloudAvailability;

use crate::bootstrap;
use crate::fixture::{Answer, Fixture, assert_error as check_err, bash_syntax, escaped, values as kv};
use crate::{InstanceState, LaunchSpec, Provider, Values, WORKER_BASE_URL_FIELD, WORKER_PORT};

const KEY: &str = "rpa_TESTKEY0123456789abcdef";
const TOKEN: &str = "worker-token-0123456789";
const NO_PODS: &str = r#"{"pods":[],"pagination":{"nextCursor":null,"hasNextPage":false}}"#;
const EMPTY_GPUS: &str = r#"{"gpus":[]}"#;

fn values() -> Values {
    kv(&[(API_KEY, KEY)])
}

fn runpod(f: &Fixture) -> RunPod {
    RunPod::with_urls(&f.url("/v2"), &f.url("/graphql"), &format!("{}/proxy/{{id}}-{{port}}", f.base()))
}

fn spec(offer_id: &str) -> LaunchSpec {
    LaunchSpec {
        name: "folo-run_7d1e-4c1a".into(),
        offer_id: offer_id.into(),
        disk_gb: 40,
        token: TOKEN.into(),
        lifetime_s: 3600,
        worker_base_url: "https://github.com/himent12/folo/releases/download/v0.1.0".into(),
    }
}

fn problem(status: u16, detail: &str) -> Answer {
    Answer::json(
        status,
        serde_json::json!({ "title": "Error", "status": status, "detail": detail }).to_string(),
    )
}

fn pod_page(pods: &[(&str, &str, &str)], cursor: Option<&str>) -> Answer {
    let list: Vec<_> =
        pods.iter().map(|(id, name, st)| serde_json::json!({"id": id, "name": name, "status": st})).collect();
    Answer::json(200, serde_json::json!({"pods": list, "pagination": {"nextCursor": cursor}}).to_string())
}

fn catalog_fixture(secure: Answer, community: Answer) -> Fixture {
    Fixture::serve_concurrent(move |r| {
        if r.path.contains("cloud=SECURE") {
            secure.clone()
        } else if r.path.contains("cloud=COMMUNITY") {
            community.clone()
        } else {
            Answer::json(599, r#"{"detail":"unexpected"}"#)
        }
    })
}

fn assert_key_only_in_headers(f: &Fixture) {
    let want = format!("Bearer {KEY}");
    for r in f.requests() {
        assert!(!r.path.contains(KEY) && r.header("authorization") == Some(want.as_str()), "{}", r.path);
    }
}

fn assert_error(e: &Error, kind: ErrorKind, part: &str) {
    check_err(e, kind, part, &[KEY, TOKEN]);
}

#[test]
fn info_check_download_probes_and_fallbacks() {
    let info = RunPod::new().info();
    assert_eq!((info.id.as_str(), info.provisions, info.self_terminates), ("runpod", true, true));
    assert_eq!(info.fields.len(), 2);

    let f = Fixture::serve(vec![
        Answer::json(200, NO_PODS),
        Answer::json(200, r#"{"data":{"myself":{"email":"you@example.com","clientBalance":"42.17"}}}"#),
    ]);
    assert_eq!(
        runpod(&f).check(&values()).unwrap(),
        Account { label: Some("you@example.com".into()), balance_usd: Some(42.17), note: None }
    );
    assert_key_only_in_headers(&f);

    let pods = || Answer::json(200, NO_PODS);
    let me = || Answer::json(200, r#"{"data":{"myself":{"email":"you@example.com","clientBalance":5}}}"#);
    let f = Fixture::serve(vec![pods(), me(), Answer::json(200, "ok"), Answer::json(404, "{}")]);
    let v = kv(&[(API_KEY, KEY), (WORKER_BASE_URL_FIELD, &f.url("/mirror"))]);
    let note = RunPod { probe: true, ..runpod(&f) }.check(&v).unwrap().note.expect("note");
    assert!(note.starts_with("Instances cannot install FOLO: ") && note.contains("answers 404"));
    assert!(f.requests()[2..].iter().all(|r| r.header("authorization").is_none()));

    for (status, part) in [(401, "RunPod rejected this API key"), (403, "cannot manage pods")] {
        let f = Fixture::serve(vec![problem(status, "no")]);
        assert_error(&runpod(&f).check(&values()).unwrap_err(), ErrorKind::Auth, part);
    }
    for gql in [
        problem(503, "down"),
        Answer::json(200, r#"{"data":{"myself":{"email":"u@e","clientBalance":"NaN"}}}"#),
    ] {
        let f = Fixture::serve(vec![pods(), gql]);
        assert_eq!(runpod(&f).check(&values()).unwrap().balance_usd, None);
    }
    let f = Fixture::serve(Vec::new());
    for (v, part) in [
        (Values::default(), "api_key"),
        (kv(&[(API_KEY, "rpa_a b")]), "api_key"),
        (kv(&[(API_KEY, KEY), (WORKER_BASE_URL_FIELD, "ftp://m")]), "worker_base_url"),
    ] {
        assert_error(&runpod(&f).check(&v).unwrap_err(), ErrorKind::Invalid, part);
    }
    assert!(f.requests().is_empty());
}

#[test]
fn offers_merge_concurrently_and_propagate_failures() {
    let secure = r#"{"gpus":[
        {"id":"NVIDIA GeForce RTX 4090","name":"RTX 4090","manufacturer":"NVIDIA","memory":24,"secure":true,"community":true,"price":{"secure":0.69,"community":0.34},"availability":"HIGH"},
        {"id":"NVIDIA A100 80GB PCIe","name":"A100 PCIe","manufacturer":"NVIDIA","memory":"80","secure":true,"community":false,"price":{"secure":"1.64"},"availability":"LOW"},
        {"id":"AMD MI300X","name":"MI300X","manufacturer":"AMD","memory":192,"secure":true,"price":{"secure":2.49}},
        {"id":"NVIDIA H100","name":"H100","manufacturer":"NVIDIA","memory":80,"secure":true,"price":{"secure":2.99}}]}"#;
    let community = r#"{"gpus":[
        {"id":"NVIDIA GeForce RTX 4090","name":"RTX 4090","manufacturer":"NVIDIA","memory":24,"secure":true,"community":true,"price":{"secure":0.69,"community":0.34},"availability":"MEDIUM"},
        {"id":"NVIDIA L4","name":"L4","manufacturer":"NVIDIA","memory":24,"secure":false,"community":true,"price":{"community":0.29},"availability":"NONE"}]}"#;
    let f = catalog_fixture(Answer::json(200, secure), Answer::json(200, community));
    let offers = runpod(&f).offers(&values()).unwrap();
    let shown: Vec<_> =
        offers.iter().map(|o| (o.id.as_str(), o.price_per_hour.unwrap(), o.availability)).collect();
    assert_eq!(
        shown,
        [
            ("NVIDIA L4@community", 0.29, CloudAvailability::None),
            ("NVIDIA GeForce RTX 4090@community", 0.34, CloudAvailability::Medium),
            ("NVIDIA GeForce RTX 4090@secure", 0.69, CloudAvailability::High),
            ("NVIDIA A100 80GB PCIe@secure", 1.64, CloudAvailability::Low),
            ("NVIDIA H100@secure", 2.99, CloudAvailability::Unknown),
        ]
    );
    assert_eq!((offers[2].vram_bytes, offers[3].vram_bytes), (24 << 30, 80 << 30));
    assert_key_only_in_headers(&f);

    for (s, c, kind, part) in [
        (problem(401, "no"), problem(401, "no"), ErrorKind::Auth, "rejected"),
        (Answer::json(200, EMPTY_GPUS), problem(500, "boom"), ErrorKind::Unavailable, "500: boom"),
    ] {
        assert_error(&runpod(&catalog_fixture(s, c)).offers(&values()).unwrap_err(), kind, part);
    }

    // Secure and Community catalogs overlap in flight.
    use std::sync::{Arc, Condvar, Mutex};
    let sync = Arc::new((Mutex::new((0usize, false, false)), Condvar::new()));
    let sync_srv = sync.clone();
    let f = Fixture::serve_concurrent(move |r| {
        let (lock, cv) = &*sync_srv;
        let mut s = lock.lock().unwrap();
        s.0 += 1;
        if s.0 >= 2 {
            s.1 = true;
            cv.notify_all();
        }
        let (mut s, wait) =
            cv.wait_timeout_while(s, std::time::Duration::from_secs(5), |s| !s.1 && !s.2).unwrap();
        if wait.timed_out() {
            s.2 = true;
            cv.notify_all();
        }
        drop(s);
        let (sec, com, p) = if r.path.contains("SECURE") {
            (true, false, r#"{"secure":0.5}"#)
        } else {
            (false, true, r#"{"community":0.29}"#)
        };
        Answer::json(
            200,
            format!(
                r#"{{"gpus":[{{"id":"NVIDIA L4","name":"L4","manufacturer":"NVIDIA","memory":24,"secure":{sec},"community":{com},"price":{p},"availability":"HIGH"}}]}}"#
            ),
        )
    });
    let offers = runpod(&f).offers(&values()).unwrap();
    let s = sync.0.lock().unwrap();
    assert!(s.1 && !s.2 && offers.len() == 2);
}

#[test]
fn launch_payload_download_gate_and_refusals() {
    let f = Fixture::serve(vec![Answer::json(201, r#"{"id":"abc123xyz","status":"PROVISIONING"}"#)]);
    let sp = spec("NVIDIA GeForce RTX 4090@community");
    assert_eq!(runpod(&f).launch(&values(), &sp).unwrap(), "abc123xyz");
    let body = f.requests()[0].json();
    let keys: Vec<&str> = body.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(keys, ["name", "image", "gpu", "cloud", "disk", "ports", "env", "entrypoint", "cmd"]);
    assert_eq!(body["gpu"], serde_json::json!({ "id": "NVIDIA GeForce RTX 4090", "count": 1 }));
    assert_eq!(body["env"], serde_json::json!({ "FOLO_TOKEN": TOKEN, "NVIDIA_DRIVER_CAPABILITIES": "all" }));
    let script = bootstrap::script(&bootstrap::Spec {
        base_url: &sp.worker_base_url,
        port: WORKER_PORT,
        lifetime_s: 3600,
        terminate: SELF_TERMINATE,
    })
    .unwrap();
    assert_eq!(body["cmd"], serde_json::json!([script]));
    if let Some(res) = bash_syntax(&script) {
        assert_eq!(res, Ok(()));
    }
    assert_key_only_in_headers(&f);

    let f = Fixture::serve(vec![Answer::json(404, "{}")]);
    let e = RunPod { probe: true, ..runpod(&f) }
        .launch(&values(), &LaunchSpec { worker_base_url: f.url("/v9"), ..spec("NVIDIA L4@secure") })
        .unwrap_err();
    assert_eq!((e.kind, e.code(), f.requests().len()), (ErrorKind::NoWorker, "cloud_boot_failed", 1));
    let f = Fixture::serve(Vec::new());
    let dev = "https://github.com/himent12/folo/releases/download/v0.2.0-dev";
    let e = RunPod { probe: true, ..runpod(&f) }
        .launch(&values(), &LaunchSpec { worker_base_url: dev.into(), ..spec("NVIDIA L4@secure") })
        .unwrap_err();
    assert_eq!((e.kind, f.requests().len()), (ErrorKind::NoWorker, 0), "no pod is asked for");

    let f = Fixture::serve(Vec::new());
    for offer in ["NVIDIA L4", "NVIDIA L4@spot", "@secure"] {
        assert_error(
            &runpod(&f).launch(&values(), &spec(offer)).unwrap_err(),
            ErrorKind::NoOffer,
            "has no offer",
        );
    }
    for (bad, part) in [
        (LaunchSpec { token: String::new(), ..spec("NVIDIA L4@secure") }, "token"),
        (LaunchSpec { disk_gb: 0, ..spec("NVIDIA L4@secure") }, "disk"),
        (
            LaunchSpec { worker_base_url: "mirror.example".into(), ..spec("NVIDIA L4@secure") },
            "worker_base_url",
        ),
    ] {
        assert_error(&runpod(&f).launch(&values(), &bad).unwrap_err(), ErrorKind::Invalid, part);
    }
    assert!(f.requests().is_empty());

    let busy = problem(429, "slow").header("Retry-After", "0");
    for (answers, kind, part) in [
        (
            vec![Answer::json(201, r#"{"status":"PROVISIONING"}"#)],
            ErrorKind::Unavailable,
            "did not answer with its id",
        ),
        (vec![problem(400, "no instances available")], ErrorKind::Refused, "no instances available"),
        (vec![problem(401, "invalid")], ErrorKind::Auth, "rejected this API key"),
        (vec![problem(402, "low")], ErrorKind::Refused, "balance is too low"),
        (vec![problem(403, "no pool")], ErrorKind::Refused, "no pool"),
        (vec![problem(404, "missing")], ErrorKind::NoOffer, "`NVIDIA L4`"),
        (
            vec![Answer::json(422, r#"{"detail":"bad","errors":["$: bogus"]}"#)],
            ErrorKind::Unavailable,
            "bad ($: bogus)",
        ),
        (vec![problem(500, "internal")], ErrorKind::Unavailable, "500: internal"),
        (vec![busy.clone(), busy.clone(), busy], ErrorKind::Unavailable, "rate limiting"),
    ] {
        let f = Fixture::serve(answers);
        assert_error(&runpod(&f).launch(&values(), &spec("NVIDIA L4@secure")).unwrap_err(), kind, part);
    }
}

#[test]
fn state_find_terminate_and_secret_scrubbing() {
    let pod = |s: &str| Answer::json(200, format!(r#"{{"id":"abc123xyz","status":"{s}"}}"#));
    let f = Fixture::serve(vec![
        pod("PROVISIONING"),
        pod("STARTING"),
        pod("RUNNING"),
        pod("EXITED"),
        pod("ERROR"),
        pod("TERMINATED"),
        problem(404, "gone"),
        pod("PAUSED"),
    ]);
    let p = runpod(&f);
    for want in [
        InstanceState::Starting,
        InstanceState::Starting,
        InstanceState::running(format!("{}/proxy/abc123xyz-7878", f.base())),
        InstanceState::Stopped,
        InstanceState::Stopped,
        InstanceState::Gone,
        InstanceState::Gone,
    ] {
        assert_eq!(p.state(&values(), "abc123xyz").unwrap(), want);
    }
    assert_error(&p.state(&values(), "abc123xyz").unwrap_err(), ErrorKind::Unavailable, "`PAUSED`");
    assert_error(&p.state(&values(), "../pods").unwrap_err(), ErrorKind::Invalid, "pod id");

    let f = Fixture::serve(vec![pod("RUNNING")]);
    assert_eq!(
        RunPod::with_urls(&f.url("/v2"), &f.url("/graphql"), PROXY_URL)
            .state(&values(), "abc123xyz")
            .unwrap(),
        InstanceState::running("https://abc123xyz-7878.proxy.runpod.net")
    );

    // find pagination, dedup, invalid id, repeated cursor.
    let f = Fixture::serve(vec![
        pod_page(&[("a1", "folo-x", "RUNNING"), ("b2", "folo-y", "RUNNING")], Some("c 2")),
        pod_page(
            &[("a1", "folo-x", "RUNNING"), ("c3", "folo-x", "TERMINATED"), ("d4", "folo-x", "EXITED")],
            None,
        ),
    ]);
    assert_eq!(runpod(&f).find(&values(), "folo-x").unwrap(), ["a1", "d4"]);
    assert_eq!(f.requests()[1].path, "/v2/pods?limit=100&cursor=c%202");

    let f = Fixture::serve(vec![pod_page(&[("../bad", "folo-x", "RUNNING")], None)]);
    assert_error(&runpod(&f).find(&values(), "folo-x").unwrap_err(), ErrorKind::Unavailable, "invalid id");

    let f = Fixture::serve(vec![
        pod_page(&[("a1", "folo-x", "RUNNING")], Some("c1")),
        pod_page(&[("b2", "folo-x", "RUNNING")], Some("c1")),
    ]);
    assert_error(
        &runpod(&f).find(&values(), "folo-x").unwrap_err(),
        ErrorKind::Unavailable,
        "repeated pagination cursor",
    );

    // terminate: 204, 404, 500.
    let f = Fixture::serve(vec![Answer::empty(204), problem(404, "gone"), problem(500, "oops")]);
    let p = runpod(&f);
    p.terminate(&values(), "abc123xyz").unwrap();
    p.terminate(&values(), "abc123xyz").unwrap();
    assert_error(&p.terminate(&values(), "abc123xyz").unwrap_err(), ErrorKind::Unavailable, "500");

    // Identifiers containing secrets stay intact; error/display text scrubs raw & \uXXXX spellings.
    let f = Fixture::serve(vec![
        Answer::json(201, format!(r#"{{"id":"p{KEY}","status":"PROVISIONING"}}"#)),
        pod_page(&[(&format!("p{KEY}"), "folo-x", "RUNNING")], None),
        Answer::empty(204),
    ]);
    let p = runpod(&f);
    assert_eq!(p.launch(&values(), &spec("NVIDIA L4@secure")).unwrap(), format!("p{KEY}"));
    let ids = p.find(&values(), "folo-x").unwrap();
    p.terminate(&values(), &ids[0]).unwrap();
    assert_eq!(f.requests()[2].path, format!("/v2/pods/p{KEY}"));

    let ekey = escaped(KEY);
    // Catalog echoes escaped key in GPU display name (must be scrubbed) while GPU id carries KEY intact for launch.
    let raw_gpu_id = format!("gpu-{KEY}");
    let sec = format!(
        r#"{{"gpus":[{{"id":"{raw_gpu_id}","name":"RTX {ekey}","manufacturer":"NVIDIA","memory":24,"secure":true,"community":false,"price":{{"secure":0.4}},"availability":"HIGH"}}]}}"#
    );
    let f = Fixture::serve_concurrent(move |r| {
        if r.path.contains("cloud=SECURE") {
            Answer::json(200, sec.clone())
        } else if r.path.contains("cloud=COMMUNITY") {
            Answer::json(200, EMPTY_GPUS)
        } else {
            Answer::json(201, r#"{"id":"pod-raw-gpu","status":"PROVISIONING"}"#)
        }
    });
    let p = runpod(&f);
    let offers = p.offers(&values()).unwrap();
    assert_eq!(offers.len(), 1);
    assert!(!offers[0].gpu.contains(KEY) && offers[0].id == format!("{raw_gpu_id}@secure"));
    p.launch(&values(), &spec(&offers[0].id)).unwrap();
    let launch_req = f.requests().into_iter().find(|r| r.method == "POST").unwrap();
    assert_eq!(launch_req.json()["gpu"]["id"], raw_gpu_id);

    let f = Fixture::serve(vec![Answer::json(200, format!(r#"{{"id":"abc","status":"{ekey}"}}"#))]);
    assert_error(&runpod(&f).state(&values(), "abc").unwrap_err(), ErrorKind::Unavailable, "a status");
    let f = Fixture::serve(vec![
        Answer::json(200, NO_PODS),
        Answer::json(200, format!(r#"{{"data":{{"myself":{{"email":"{ekey}"}}}}}}"#)),
    ]);
    assert!(!runpod(&f).check(&values()).unwrap().label.unwrap().contains(KEY));

    for (key, token) in [(KEY.to_string(), TOKEN.to_string()), (escaped(KEY), escaped(TOKEN))] {
        let f = Fixture::serve(vec![
            Answer::json(400, format!(r#"{{"detail":"bad key {key} and token {token}"}}"#)),
            Answer::json(
                422,
                format!(r#"{{"detail":"bad {key}","errors":[{{"value":{{"FOLO_TOKEN":"{token}"}}}}]}}"#),
            ),
        ]);
        let p = runpod(&f);
        assert_error(
            &p.launch(&values(), &spec("NVIDIA L4@secure")).unwrap_err(),
            ErrorKind::Refused,
            "bad key [redacted] and token [redacted]",
        );
        let e = p.launch(&values(), &spec("NVIDIA L4@secure")).unwrap_err();
        assert_error(&e, ErrorKind::Unavailable, "bad [redacted]");
        assert!(e.message.contains(r#""FOLO_TOKEN":"[redacted]""#));
    }
    let f = Fixture::serve(vec![Answer::json(
        422,
        format!(r#"{{"detail":"x","errors":["{}{TOKEN}"]}}"#, "a".repeat(290)),
    )]);
    assert!(
        !runpod(&f).launch(&values(), &spec("NVIDIA L4@secure")).unwrap_err().message.contains(&TOKEN[..8])
    );
}

#[test]
fn blackwell_gpus_parse_with_accurate_vram_and_launch_payload() {
    let secure = r#"{"gpus":[
        {"id":"NVIDIA RTX PRO 6000 Blackwell Server Edition","name":"RTX PRO 6000 Blackwell","manufacturer":"NVIDIA","memory":96,"secure":true,"community":false,"price":{"secure":1.89},"availability":"HIGH"},
        {"id":"NVIDIA B200","name":"B200","manufacturer":"NVIDIA","memory":"180","secure":true,"community":false,"price":{"secure":"4.99"},"availability":"MEDIUM"},
        {"id":"NVIDIA GeForce RTX 5090","name":"RTX 5090","manufacturer":"NVIDIA","memory":32,"secure":true,"community":true,"price":{"secure":0.89,"community":0.69},"availability":"HIGH"}
    ]}"#;
    let community = r#"{"gpus":[
        {"id":"NVIDIA GeForce RTX 5090","name":"RTX 5090","manufacturer":"NVIDIA","memory":32,"secure":true,"community":true,"price":{"secure":0.89,"community":0.69},"availability":"HIGH"}
    ]}"#;
    let f = catalog_fixture(Answer::json(200, secure), Answer::json(200, community));
    let offers = runpod(&f).offers(&values()).unwrap();
    let summary: Vec<_> = offers
        .iter()
        .map(|o| (o.id.as_str(), o.gpu.as_str(), o.vram_bytes, o.price_per_hour.unwrap(), o.availability))
        .collect();
    assert_eq!(
        summary,
        [
            ("NVIDIA GeForce RTX 5090@community", "RTX 5090", 32 << 30, 0.69, CloudAvailability::High),
            ("NVIDIA GeForce RTX 5090@secure", "RTX 5090", 32 << 30, 0.89, CloudAvailability::High),
            (
                "NVIDIA RTX PRO 6000 Blackwell Server Edition@secure",
                "RTX PRO 6000 Blackwell",
                96 << 30,
                1.89,
                CloudAvailability::High,
            ),
            ("NVIDIA B200@secure", "B200", 180 << 30, 4.99, CloudAvailability::Medium),
        ]
    );

    let f2 = Fixture::serve(vec![
        Answer::json(201, r#"{"id":"pod-rtx-pro-6000","status":"PROVISIONING"}"#),
        Answer::json(201, r#"{"id":"pod-b200","status":"PROVISIONING"}"#),
    ]);
    let rp = runpod(&f2);
    assert_eq!(
        rp.launch(&values(), &spec("NVIDIA RTX PRO 6000 Blackwell Server Edition@secure")).unwrap(),
        "pod-rtx-pro-6000"
    );
    assert_eq!(rp.launch(&values(), &spec("NVIDIA B200@secure")).unwrap(), "pod-b200");
    let reqs = f2.requests();
    assert_eq!(
        reqs[0].json()["gpu"],
        serde_json::json!({"id": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "count": 1})
    );
    assert_eq!(reqs[0].json()["cloud"], "SECURE");
    assert_eq!(reqs[1].json()["gpu"], serde_json::json!({"id": "NVIDIA B200", "count": 1}));
    assert_eq!(reqs[1].json()["cloud"], "SECURE");
}
