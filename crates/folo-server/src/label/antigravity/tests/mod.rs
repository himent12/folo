//! Unit and fake-subprocess tests for the Antigravity ACP labeling driver.

mod subprocess;

use std::io::{BufReader, Cursor, ErrorKind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use base64::Engine;
use folo_api::{LabelEffort, LabelModel, LabelUsage};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::acp::{CANCEL_GRACE, DriveOutcome, StdoutLine, drive_acp_inner};
use super::process::{MAX_STDERR_BYTES, acp_command, read_bounded_line, read_stdout_loop};
use super::protocol::{
    LABEL_AGENT_NAME, LABEL_CLI_DIR, find_effort_option, find_model_option, parse_config_options,
    prepare_isolation, resolve_effort_value, resolve_executable, resolve_model_and_effort, rpc_failure,
};
use super::{Antigravity, fallback_models, parse_models};
use crate::label::agent::{
    Agent, AgentError, AgentRequest, BUSY, DoneSignal, Failure, Piped, join_bounded, test_req,
};

const NEON: &str = "gemini-4-neon";
const FLASH: &str = "gemini-3.8-flash";
const NEON_LOW: &str = "gemini-4-neon-low";
const NEON_HIGH: &str = "gemini-4-neon-high";
const NEON_XH: &str = "gemini-4-neon-xhigh";
const BOTH: &[&str] = &[NEON, FLASH];
const FLASH_NOT_NEON: &str = "selected model `gemini-3.8-flash` instead of requested `gemini-4-neon`";

fn opt(id: &str, cur: &str, vals: &[&str]) -> Value {
    let options: Vec<Value> = vals.iter().map(|v| json!({ "value": v })).collect();
    json!({ "id": id, "category": id, "currentValue": cur, "options": options })
}
fn rpc(id: Option<u64>, r: Value) -> StdoutLine {
    StdoutLine::Line(json!({ "jsonrpc": "2.0", "id": id, "result": r }).to_string())
}
fn upd(u: Value) -> StdoutLine {
    let p = json!({ "jsonrpc": "2.0", "method": "session/update", "params": { "update": u } });
    StdoutLine::Line(p.to_string())
}
fn cfg_upd(opts: &[Value]) -> StdoutLine {
    upd(json!({ "sessionUpdate": "config_option_update", "configOptions": opts }))
}
fn usage_upd(i: u64, o: u64) -> StdoutLine {
    upd(json!({ "sessionUpdate": "usage_update", "inputTokens": i, "outputTokens": o }))
}
fn init_ok(id: Option<u64>, append: bool, close: bool) -> StdoutLine {
    let mut caps = json!({ "promptCapabilities": { "image": true } });
    if close {
        caps["sessionCapabilities"] = json!({ "close": {} });
    }
    if append {
        caps["_meta"] = json!({ "antigravity": { "systemPrompt": { "append": true } } });
    }
    rpc(id, json!({ "protocolVersion": 1, "agentCapabilities": caps }))
}
fn sess(opts: &[Value]) -> Value {
    json!({ "sessionId": "s1", "configOptions": opts })
}
fn end_prompt(tx: &mpsc::Sender<StdoutLine>, id: Option<u64>) {
    let c = json!({ "sessionUpdate": "agent_message_chunk", "content": { "type": "text", "text": "{\"images\":[]}" } });
    let _ = tx.send(upd(c));
    let _ = tx.send(rpc(id, json!({ "stopReason": "end_turn" })));
}

fn drive_ex(
    req: &AgentRequest<'_>,
    work: &Path,
    session: Option<Value>,
    stderr: &dyn Fn() -> String,
    exited: &mut dyn FnMut() -> bool,
    mut on_msg: impl FnMut(&str, Option<u64>, &Value, &mpsc::Sender<StdoutLine>),
) -> DriveOutcome {
    let (tx, rx) = mpsc::channel::<StdoutLine>();
    let mut send = |msg: &Value| {
        let (m, id) = (msg["method"].as_str().unwrap_or(""), msg.get("id").and_then(Value::as_u64));
        if let Some(s) = &session {
            if m == "initialize" {
                let _ = tx.send(init_ok(id, false, false));
            } else if m == "session/new" {
                let _ = tx.send(rpc(id, s.clone()));
            }
        }
        on_msg(m, id, msg, &tx);
        true
    };
    let (to, gr) = (Duration::from_secs(5), Duration::from_millis(200));
    drive_acp_inner(req, work, to, gr, &mut send, &rx, stderr, exited)
}

fn drive(
    req: &AgentRequest<'_>,
    work: &Path,
    session: Value,
    on_msg: impl FnMut(&str, Option<u64>, &Value, &mpsc::Sender<StdoutLine>),
) -> DriveOutcome {
    drive_ex(req, work, Some(session), &String::new, &mut || false, on_msg)
}

fn assert_err(
    res: &Result<crate::label::AgentReply, AgentError>,
    needle: &str,
    unavail: bool,
) -> Option<Failure> {
    match (res, unavail) {
        (Err(AgentError::Unavailable(m)), true) => {
            assert!(m.contains(needle), "expected `{needle}` in `{m}`");
            None
        }
        (Err(AgentError::Failed(f)), false) => {
            assert!(f.message.contains(needle), "expected `{needle}` in `{}`", f.message);
            Some(f.clone())
        }
        _ => panic!("expected unavail={unavail}({needle}), got {res:?}"),
    }
}

fn u_io(i: u64, o: u64) -> LabelUsage {
    LabelUsage { calls: 1, input_tokens: i, output_tokens: o, ..Default::default() }
}

#[test]
fn agy_models_and_option_resolution() {
    let out = "\n2026-11-22T10:20:30Z WARNING catalog is stale\nsign-in required\n\
        \x1b[36mgemini-4-neon-xhigh\x1b[0m          Gemini 4 Neon (XHigh)\n\
        gemini-4-neon-high           Gemini 4 Neon (High)\n\
        gemini-4-neon-low            Gemini 4 Neon (Low)\n\
        gemini-4-hydrogen-high       Gemini 4 Hydrogen (High)\n\
        gemini-3.8-flash-medium      Gemini 3.8 Flash (Medium)\n\
        gemini-pro-orchestrator      Gemini Pro Orchestrator\n\
        gemini-4-carbon              Gemini 4 Carbon\n";
    let want: Vec<LabelModel> = [
        (NEON, "Gemini 4 Neon"),
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
        (FLASH, "Gemini 3.8 Flash"),
        ("gemini-4-carbon", "Gemini 4 Carbon"),
    ]
    .map(|(id, label)| LabelModel { id: id.into(), label: label.into(), fast: false })
    .to_vec();
    assert_eq!(parse_models(out), want);
    assert!(parse_models("Error: Authentication required\nPlease sign in.\nRun `agy` to authenticate.\n2026-11-22T10:20:30Z WARNING catalog is stale\nsign-in required\n").is_empty());
    assert!(fallback_models().iter().any(|m| m.id == NEON && m.label == "Gemini 4 Neon"));

    let agy = Antigravity::new();
    for (m, e, want) in [
        (NEON, None, LabelEffort::Low),
        (NEON_XH, None, LabelEffort::High),
        ("gemini-4-neon-medium", Some(LabelEffort::Medium), LabelEffort::Medium),
    ] {
        assert_eq!(agy.resolve_request(Some(m.into()), e), Ok((Some(m.into()), want)));
    }
    let conflict = agy.resolve_request(Some(NEON_XH.into()), Some(LabelEffort::Low)).unwrap_err();
    assert!(conflict.contains("conflicts") && conflict.contains(NEON));

    let grouped: Value = serde_json::from_str(r#"[{"id":"model","category":"model","currentValue":"gemini-3.8-flash","options":[{"group":"g4","name":"G4","options":[{"value":"gemini-4-neon","name":"Gemini 4 Neon"},{"value":"gemini-4-neon-xhigh","name":"Gemini 4 Neon (XHigh)"},{"value":"gemini-4-hydrogen","name":"Gemini 4 Hydrogen"}]},{"value":"gemini-3.8-flash","name":"Gemini 3.8 Flash"}]},{"id":"thought_level","category":"thought_level","currentValue":"high","options":[{"value":"medium"},{"value":"high"},{"value":"xhigh"}]}]"#).unwrap();
    let cfg = parse_config_options(Some(&grouped));
    let (mdl, eff) = (find_model_option(&cfg).unwrap(), find_effort_option(&cfg).unwrap());
    for (req_m, want) in [
        (NEON, (Some(NEON), "low")),
        (NEON_XH, (Some(NEON_XH), "xhigh")),
        ("gemini-4-hydrogen-xhigh", (Some("gemini-4-hydrogen"), "xhigh")),
    ] {
        let (m, e) = resolve_model_and_effort(Some(req_m), LabelEffort::Low, Some(mdl), true);
        assert_eq!((m.as_deref(), e.as_str()), want);
    }
    let both = parse_config_options(Some(&json!([opt("model", NEON, &[NEON, NEON_HIGH])])));
    let (m, e) = resolve_model_and_effort(Some(NEON), LabelEffort::High, Some(&both[0]), false);
    assert_eq!((m.as_deref(), e.as_str()), (Some(NEON_HIGH), "high"));
    assert!(resolve_effort_value("low", eff).is_err() && resolve_effort_value("max", eff).is_err());
    assert_eq!(resolve_effort_value("xhigh", eff).as_deref(), Ok("xhigh"));
    let min = parse_config_options(Some(&json!([opt("thought_level", "minimal", &["minimal", "medium"])])));
    assert_eq!(resolve_effort_value("low", &min[0]).as_deref(), Ok("minimal"));
}

#[test]
fn acp_round_trip_merges_usage_denies_tools_and_verifies_snapshots() {
    let dir = TestDir::new("label-agy-acp");
    let work = dir.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let (schema, cancel) = (json!({ "type": "object" }), AtomicBool::new(false));
    let imgs = vec![vec![0xff, 0xd8, 1, 2], vec![0xff, 0xd8, 3, 4]];
    let req = test_req(dir.path(), &imgs, Some(NEON_XH), LabelEffort::Low, &schema, &cancel);
    let (mut sent, mut mode, mut model, mut effort) = (Vec::new(), "auto", FLASH, "low");
    let snap = |mo, md, ef| {
        json!([
            opt("mode", mo, &["auto", "default"]),
            opt("model", md, &[NEON, NEON_XH, FLASH]),
            opt("thought_level", ef, &["low", "xhigh"])
        ])
    };
    let reply = drive_ex(&req, &work, None, &String::new, &mut || false, |m, id, msg, tx| {
        sent.push(msg.clone());
        match m {
            "initialize" => { let _ = tx.send(init_ok(id, true, true)); }
            "session/new" => { let _ = tx.send(rpc(id, json!({ "sessionId": "s1", "configOptions": snap(mode, model, effort) }))); }
            "session/set_config_option" => {
                match (msg["params"]["configId"].as_str(), msg["params"]["value"].as_str()) {
                    (Some("mode"), Some("default")) => mode = "default",
                    (Some("model"), Some(v)) if v == NEON_XH => (model, effort) = (NEON_XH, "xhigh"),
                    _ => {}
                }
                let _ = tx.send(rpc(id, json!({ "configOptions": snap(mode, model, effort) })));
            }
            "session/prompt" => {
                for l in [
                    StdoutLine::Line(r#"{"jsonrpc":"2.0","id":99,"method":"session/request_permission","params":{"sessionId":"s1","options":[{"optionId":"allow","kind":"allow_once"},{"optionId":"deny","kind":"reject_once"}]}}"#.into()),
                    StdoutLine::Line(r#"{"jsonrpc":"2.0","id":100,"method":"fs/read_text_file","params":{"path":"/etc/passwd"}}"#.into()),
                    upd(json!({ "sessionUpdate": "agent_thought_chunk", "content": { "type": "text", "text": "thinking..." } })),
                    upd(json!({ "sessionUpdate": "agent_message_chunk", "content": { "type": "text", "text": "{\"images\":[" } })),
                    upd(json!({ "sessionUpdate": "agent_message_chunk", "content": { "type": "text", "text": "{\"image\":1,\"boxes\":[]}]}" } })),
                    upd(json!({ "sessionUpdate": "usage_update", "used": 9999, "size": 1000000, "inputTokens": 1200, "outputTokens": 85, "thoughtTokens": 40, "totalTokens": 1325, "cost": { "amount": 0.0042, "currency": "USD" }, "usage": { "inputTokens": 7777 }, "_meta": { "cost": { "amount": 9.99, "currency": "USD" } } })),
                    rpc(id, json!({ "stopReason": "end_turn", "usage": { "cachedReadTokens": 300 } })),
                ] { let _ = tx.send(l); }
            }
            _ => {}
        }
    })
    .result
    .unwrap();

    let u = LabelUsage {
        calls: 1,
        input_tokens: 1200,
        cached_input_tokens: 300,
        output_tokens: 125,
        cost_usd: Some(0.0042),
    };
    assert_eq!((reply.text.as_str(), reply.usage), (r#"{"images":[{"image":1,"boxes":[]}]}"#, u));
    let sets: Vec<_> = sent
        .iter()
        .filter(|m| m["method"] == "session/set_config_option")
        .map(|m| (m["params"]["configId"].as_str().unwrap(), m["params"]["value"].as_str().unwrap()))
        .collect();
    assert_eq!(sets, [("mode", "default"), ("model", NEON_XH)]);
    let find = |p: fn(&Value) -> bool| sent.iter().find(|m| p(m)).unwrap();
    assert!(
        Path::new(find(|m| m["method"] == "session/new")["params"]["cwd"].as_str().unwrap()).is_absolute()
    );
    let blocks = find(|m| m["method"] == "session/prompt")["params"]["prompt"].as_array().unwrap();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&imgs[0]);
    assert_eq!((blocks.len(), blocks[2]["data"].as_str().unwrap()), (5, b64.as_str()));
    assert_eq!(
        find(|m| m.get("id") == Some(&json!(99)))["result"]["outcome"],
        json!({ "outcome": "selected", "optionId": "deny" })
    );
    assert_eq!(find(|m| m.get("id") == Some(&json!(100)))["error"]["code"], -32601);
}

#[test]
fn fail_closed_handshake_mode_config_drift_and_policy_invariants() {
    let dir = TestDir::new("label-agy-invariants");
    let work = dir.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let (schema, cancel, imgs) =
        (json!({ "type": "object" }), AtomicBool::new(false), vec![vec![0xff, 0xd8, 0xff, 0xd9]]);
    let req = test_req(dir.path(), &[], None, LabelEffort::Low, &schema, &cancel);
    let img_req = test_req(dir.path(), &imgs, None, LabelEffort::Low, &schema, &cancel);
    let low_n = test_req(dir.path(), &[], Some(NEON), LabelEffort::Low, &schema, &cancel);
    let high_n = test_req(dir.path(), &[], Some(NEON), LabelEffort::High, &schema, &cancel);
    let low_enc = test_req(dir.path(), &[], Some(NEON_LOW), LabelEffort::Low, &schema, &cancel);
    let low = opt("thought_level", "low", &["low"]);
    let cfg_res = |v: &[Value]| json!({ "configOptions": v });

    for (r, ver, needle) in [(&req, 2u64, "protocol version"), (&img_req, 1, "inline image")] {
        let out = drive_ex(r, &work, None, &String::new, &mut || false, |m, id, _, tx| {
            if m == "initialize" {
                let _ = tx.send(rpc(id, json!({ "protocolVersion": ver })));
            }
        });
        assert_err(&out.result, needle, true);
    }

    let (m_fl, m_ne) = (opt("model", FLASH, &[NEON]), opt("model", NEON, &[NEON]));
    let (m_nb, m_fb) = (opt("model", NEON, BOTH), opt("model", FLASH, BOTH));
    let (e_lo, e_hi) =
        (opt("thought_level", "low", &["low", "high"]), opt("thought_level", "high", &["low", "high"]));
    let (mo_def, mo_auto) =
        (opt("mode", "default", &["default", "auto"]), opt("mode", "auto", &["default", "auto"]));
    let leg = json!({ "sessionId": "s1", "models": { "currentModelId": FLASH, "availableModels": [{ "modelId": FLASH }, { "modelId": NEON }] }, "configOptions": [e_lo.clone()] });

    for (s, resp, r, needle, unavail) in [
        (
            sess(std::slice::from_ref(&m_fl)),
            Some(json!({})),
            &low_n,
            "did not return updated `configOptions`",
            false,
        ),
        (
            sess(&[mo_def.clone(), m_fl.clone()]),
            Some(cfg_res(&[mo_auto.clone(), m_ne.clone()])),
            &low_n,
            "non-restricted mode `auto`",
            true,
        ),
        (
            sess(&[m_nb.clone(), e_lo.clone()]),
            Some(cfg_res(&[m_fb.clone(), e_hi.clone()])),
            &high_n,
            FLASH_NOT_NEON,
            false,
        ),
        (
            sess(&[opt("mode", "untrusted-custom", &["untrusted-custom"])]),
            None,
            &req,
            "offers no restricted mode",
            true,
        ),
        (leg.clone(), Some(cfg_res(&[m_fb.clone(), e_hi.clone()])), &high_n, FLASH_NOT_NEON, false),
        (
            sess(&[m_fl, e_hi.clone()]),
            Some(cfg_res(&[m_ne])),
            &low_n,
            "omitted reasoning effort `low`",
            false,
        ),
        (
            sess(&[mo_auto, m_nb.clone(), low.clone()]),
            Some(cfg_res(&[mo_def, m_fb.clone(), low.clone()])),
            &req,
            FLASH_NOT_NEON,
            false,
        ),
    ] {
        let mut saw_prompt = false;
        let out = drive(r, &work, s, |m, id, _, tx| match m {
            "session/set_config_option" => {
                if let Some(v) = &resp {
                    let _ = tx.send(rpc(id, v.clone()));
                }
            }
            "session/set_model" => {
                let _ = tx.send(rpc(id, json!({})));
            }
            "session/prompt" => saw_prompt = true,
            _ => {}
        });
        assert!(!saw_prompt);
        assert_err(&out.result, needle, unavail);
    }

    let (neon_cfg, flash_cfg) = ([m_nb.clone(), low.clone()], [m_fb.clone(), low.clone()]);
    let mode_auto = upd(json!({ "sessionUpdate": "current_mode_update", "currentModeId": "auto" }));
    let (e_mh, e_mm) = (
        opt("thought_level", "high", &["medium", "high"]),
        opt("thought_level", "medium", &["medium", "high"]),
    );
    let low_s = sess(std::slice::from_ref(&low));
    for (s, r, notif, expect, used) in [
        (
            low_s.clone(),
            &req,
            upd(json!({ "sessionUpdate": "tool_call", "title": "read_file" })),
            "invoke a tool",
            Some(u_io(321, 11)),
        ),
        (low_s.clone(), &req, mode_auto.clone(), "non-restricted mode `auto`", Some(u_io(321, 11))),
        (
            low_s.clone(),
            &req,
            cfg_upd(&[opt("mode", "auto", &["auto"])]),
            "non-restricted mode `auto`",
            Some(u_io(321, 11)),
        ),
        (
            sess(&[opt("mode", "default", &["default"]), low.clone()]),
            &req,
            cfg_upd(&[]),
            "omitted `mode`",
            None,
        ),
        (sess(&[m_nb, e_mh]), &high_n, cfg_upd(&[m_fb, e_mm]), FLASH_NOT_NEON, Some(u_io(200, 10))),
        (sess(&neon_cfg), &req, cfg_upd(&flash_cfg), FLASH_NOT_NEON, None),
    ] {
        let mut saw_cancel = false;
        let out = drive(r, &work, s, |m, _, _, tx| match m {
            "session/prompt" => {
                if let Some(u) = used {
                    let _ = tx.send(usage_upd(u.input_tokens, u.output_tokens));
                }
                let _ = tx.send(notif.clone());
            }
            "session/cancel" => saw_cancel = true,
            _ => {}
        });
        let f = assert_err(&out.result, expect, false).unwrap();
        assert!(out.kill_immediately && saw_cancel && !f.is_transient());
        if let Some(u) = used {
            assert_eq!(f.used, u);
        }
    }

    for after_ack in [false, true] {
        let s = json!({ "sessionId": "s1", "modes": { "currentModeId": "auto", "availableModes": [{ "id": "default" }, { "id": "auto" }] }, "configOptions": [&low] });
        let mut saw_prompt = false;
        let out = drive(&req, &work, s, |m, id, _, tx| match m {
            "session/set_mode" => {
                if !after_ack {
                    let _ = tx.send(mode_auto.clone());
                }
                let _ = tx.send(rpc(id, json!({})));
                if after_ack {
                    let _ = tx.send(mode_auto.clone());
                }
            }
            "session/prompt" => saw_prompt = true,
            _ => {}
        });
        assert!(!saw_prompt);
        assert_err(&out.result, "non-restricted mode `auto`", !after_ack);
    }
    for mode in [0u8, 1, 2] {
        let mut saw_set = false;
        let out = drive(&low_n, &work, leg.clone(), |m, id, _, tx| match m {
            "session/set_model" => {
                if mode == 1 {
                    let _ = tx.send(cfg_upd(std::slice::from_ref(&e_lo)));
                }
                let _ = tx.send(rpc(id, json!({})));
                if mode == 2 {
                    let _ = tx.send(cfg_upd(std::slice::from_ref(&e_lo)));
                }
            }
            "session/set_config_option" => {
                saw_set = true;
                let _ = tx.send(rpc(id, cfg_res(std::slice::from_ref(&e_hi))));
            }
            _ => {}
        });
        assert!(saw_set);
        assert_err(&out.result, "selected effort `high` instead of requested `low`", false);
    }
    let out = drive(&req, &work, low_s.clone(), |m, _, _, tx| match m {
        "session/new" => {
            let _ = tx.send(cfg_upd(&neon_cfg));
        }
        "session/prompt" => {
            let _ = tx.send(cfg_upd(&flash_cfg));
        }
        _ => {}
    });
    assert!(out.kill_immediately);
    assert_err(&out.result, FLASH_NOT_NEON, false);

    let ok = drive(&low_enc, &work, sess(&[opt("model", NEON_LOW, &[NEON_LOW])]), |m, id, _, tx| {
        if m == "session/prompt" {
            end_prompt(tx, id);
        }
    });
    assert_eq!(ok.result.unwrap().text, r#"{"images":[]}"#);

    for (via_upd, vals) in [(false, &[NEON_LOW, NEON_HIGH][..]), (true, &[NEON, NEON_HIGH][..])] {
        let mut picked = None;
        let s = if via_upd { json!({ "sessionId": "s1" }) } else { sess(&[opt("model", vals[0], vals)]) };
        let out = drive(&high_n, &work, s, |m, id, msg, tx| match m {
            "session/new" if via_upd => {
                let _ = tx.send(cfg_upd(&[opt("model", vals[0], vals)]));
            }
            "session/set_config_option" => {
                picked = msg["params"]["value"].as_str().map(str::to_string);
                let _ = tx.send(rpc(id, cfg_res(&[opt("model", picked.as_deref().unwrap_or(""), vals)])));
            }
            "session/prompt" => end_prompt(tx, id),
            _ => {}
        });
        assert_eq!(
            (out.result.unwrap().text.as_str(), picked.as_deref()),
            (r#"{"images":[]}"#, Some(NEON_HIGH))
        );
    }

    let mut saw_prompt = false;
    let out = drive(&req, &work, low_s, |m, _, _, tx| match m {
        "session/new" => (0..300).for_each(|_| {
            let _ = tx.send(StdoutLine::Line("noise-line".into()));
        }),
        "session/prompt" => saw_prompt = true,
        _ => {}
    });
    assert!(out.kill_immediately && !saw_prompt);
    assert_err(&out.result, "flooded stdout", false);
}

#[test]
fn usage_cancel_parent_exit_hints_isolation_and_stdio_framing() {
    let dir = TestDir::new("label-agy-misc");
    let work = dir.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let (schema, cancel) = (json!({ "type": "object" }), AtomicBool::new(false));
    let req = test_req(dir.path(), &[], None, LabelEffort::Low, &schema, &cancel);
    let low_s = sess(&[opt("thought_level", "low", &["low"])]);

    let out = drive(&req, &work, low_s.clone(), |m, id, _, tx| {
        if m == "session/prompt" {
            let _ = tx.send(upd(json!({ "sessionUpdate": "usage_update", "used": 1400, "size": 1000000 })));
            end_prompt(tx, id);
        }
    });
    assert_eq!(out.result.unwrap().usage, LabelUsage { calls: 1, ..Default::default() });

    let (tx, rx) = mpsc::channel::<StdoutLine>();
    let mut tx_opt = Some(tx);
    let mut send = |msg: &Value| {
        let (id, Some(tx)) = (msg.get("id").and_then(Value::as_u64), tx_opt.as_ref()) else { return false };
        match msg["method"].as_str() {
            Some("initialize") => {
                let _ = tx.send(init_ok(id, false, false));
            }
            Some("session/new") => {
                let _ = tx.send(rpc(id, low_s.clone()));
            }
            Some("session/prompt") => {
                let _ = tx.send(usage_upd(777, 12));
                tx_opt.take();
            }
            _ => {}
        }
        true
    };
    let err = drive_acp_inner(
        &req,
        &work,
        Duration::from_secs(5),
        CANCEL_GRACE,
        &mut send,
        &rx,
        &String::new,
        &mut || false,
    )
    .result
    .unwrap_err();
    assert_eq!(
        err,
        AgentError::Failed(Failure { used: u_io(777, 12), ..Failure::new("`agy` exited before replying") })
    );

    let (c_flag, mut pid) = (Arc::new(AtomicBool::new(false)), 0u64);
    let req_c = test_req(dir.path(), &[], None, LabelEffort::Low, &schema, &c_flag);
    let out = drive(&req_c, &work, low_s.clone(), |m, id, _, tx| match m {
        "session/prompt" => {
            pid = id.unwrap();
            c_flag.store(true, Ordering::Relaxed);
        }
        "session/cancel" => {
            let _ = tx.send(rpc(
                Some(pid),
                json!({ "stopReason": "cancelled", "usage": { "inputTokens": 450, "outputTokens": 25 } }),
            ));
        }
        _ => {}
    });
    assert!(out.kill_immediately && out.result == Err(AgentError::Cancelled(u_io(450, 25))));

    let (c_pre, mut saw_prompt) = (AtomicBool::new(false), false);
    let req_pre = test_req(dir.path(), &[], None, LabelEffort::Low, &schema, &c_pre);
    let out = drive(&req_pre, &work, low_s.clone(), |m, _, _, _| match m {
        "session/new" => c_pre.store(true, Ordering::Relaxed),
        "session/prompt" => saw_prompt = true,
        _ => {}
    });
    assert!(out.kill_immediately && !saw_prompt && matches!(out.result, Err(AgentError::Cancelled(_))));

    let (exited, mut spammer, t0) = (AtomicBool::new(false), None, Instant::now());
    let out = drive_ex(
        &req,
        &work,
        Some(low_s.clone()),
        &|| "helper spam crash".into(),
        &mut || exited.load(Ordering::Relaxed),
        |m, _, _, tx| {
            if m == "session/prompt" {
                exited.store(true, Ordering::Relaxed);
                let tx = tx.clone();
                spammer = Some(std::thread::spawn(move || {
                    let stop = Instant::now() + Duration::from_secs(2);
                    while Instant::now() < stop && tx.send(StdoutLine::Line("helper-noise".into())).is_ok() {
                        std::thread::yield_now();
                    }
                }));
            }
        },
    );
    if let Some(h) = spammer {
        let _ = h.join();
    }
    assert!(out.kill_immediately && t0.elapsed() < Duration::from_secs(3));
    assert_err(&out.result, "helper spam crash", false);

    let rpc_err: Value = serde_json::from_str(r#"{"code":-32000,"message":"Request failed","data":{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Quota exceeded for requests per minute","details":[{"reason":"RATE_LIMIT_EXCEEDED","retryDelay":"15s"}]}}}"#).unwrap();
    let f = rpc_failure(&rpc_err, LabelUsage::default());
    assert!(f.status == Some(429) && f.is_transient());
    let agy = Antigravity::new();
    for (msg, needle) in [
        ("Authentication required", "agy acp --login"),
        (f.message.as_str(), "provider's rate limit"),
        ("RESOURCE_EXHAUSTED: You exceeded your current quota.", "usage limit"),
        ("API Error: 503 Service Unavailable", BUSY),
        ("unknown model foo", "pick another model"),
        ("`agy` printed no reply", "`agy -p hi`"),
    ] {
        assert!(agy.hint(msg).unwrap().contains(needle), "{msg}");
    }
    let (tail, (go_tx, go_rx)) = (Piped::new(MAX_STDERR_BYTES), mpsc::channel::<()>());
    let t = tail.clone();
    let w = std::thread::spawn(move || {
        go_rx.recv().unwrap();
        t.push(&vec![b'a'; MAX_STDERR_BYTES + 100]);
        t.push(b"\nAuthentication required\n");
        t.done.mark();
    });
    go_tx.send(()).unwrap();
    let text = tail.drain_text(Duration::from_secs(5));
    w.join().unwrap();
    assert!(text.len() == MAX_STDERR_BYTES && text.ends_with("Authentication required\n"));
    assert!(
        resolve_executable(Path::new("agy")) == Path::new("agy")
            && resolve_executable(Path::new("./bin/agy")).is_absolute()
    );
    let home = dir.join("user-home");
    let iso = prepare_isolation(dir.path(), Some(&home)).unwrap();
    let md = std::fs::read_to_string(iso.work.join(".agents/agents").join(LABEL_AGENT_NAME).join("agent.md"))
        .unwrap();
    assert!(md.contains("inheritMcp: false") && md.contains("inheritCustomizations: false"));
    let cfg_path = home.join(".gemini/antigravity-cli").join(LABEL_CLI_DIR).join("settings.json");
    let s: Value = serde_json::from_str(&std::fs::read_to_string(cfg_path).unwrap()).unwrap();
    assert!(
        s["toolPermission"] == "strict"
            && s["allowNonWorkspaceAccess"] == false
            && s["permissions"]["deny"].as_array().unwrap().contains(&json!("read_file(*)"))
    );
    let cmd = acp_command(Path::new("./bin/agy"), &iso);
    let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
    assert!(
        args.windows(2).any(|w| w == ["--agent", LABEL_AGENT_NAME])
            && args.windows(2).any(|w| w == ["--cli_dir_name", LABEL_CLI_DIR])
    );
    assert!(args.iter().any(|a| a == "--sandbox") && Path::new(cmd.get_program()).is_absolute());

    let mut r1 = BufReader::with_capacity(3, Cursor::new(b"ab\ncd\r\n\n\r\nef".as_slice()));
    for w in [Some("ab"), Some("cd"), Some(""), Some(""), Some("ef"), None] {
        assert_eq!(read_bounded_line(&mut r1, 4).unwrap().as_deref(), w);
    }
    let mut r2 = BufReader::with_capacity(5, Cursor::new(b"abcd\r\nok".as_slice()));
    for w in [Some("abcd"), Some("ok"), None] {
        assert_eq!(read_bounded_line(&mut r2, 4).unwrap().as_deref(), w);
    }
    for (cap, data, max) in [
        (5, b"abcd\r".as_slice(), 4),
        (3, b"abcdefgh\n".as_slice(), 4),
        (32, b"abcde\n".as_slice(), 4),
        (16, b"\xff\xfe\n".as_slice(), 16),
    ] {
        let mut r = BufReader::with_capacity(cap, Cursor::new(data));
        assert_eq!(read_bounded_line(&mut r, max).unwrap_err().kind(), ErrorKind::InvalidData);
    }
    for wait_first in [false, true] {
        let (sig, (tx1, rx1)) = (Arc::new(DoneSignal::new()), mpsc::channel::<()>());
        let d = sig.clone();
        let h = std::thread::spawn(move || {
            let _ = rx1.recv();
            d.mark();
        });
        if wait_first {
            assert!(!sig.wait_timeout(Duration::from_millis(15)));
        }
        let t1 = Instant::now();
        tx1.send(()).unwrap();
        assert!(join_bounded(h, &sig, Duration::from_secs(5)) && t1.elapsed() < Duration::from_secs(2));
    }

    let out = drive_ex(
        &req,
        &work,
        Some(low_s.clone()),
        &|| "unrelated stderr".into(),
        &mut || false,
        |m, _, _, tx| {
            if m == "session/prompt" {
                let StdoutLine::Line(u) = usage_upd(410, 19) else { unreachable!() };
                let stream = format!("{u}\n{}\n", "x".repeat(u.len() + 64));
                read_stdout_loop(
                    BufReader::new(Cursor::new(stream.into_bytes())),
                    u.len() + 16,
                    None,
                    &AtomicBool::new(false),
                    tx,
                );
            }
        },
    );
    let f = assert_err(&out.result, "stdout framing error", false).unwrap();
    assert!(
        out.kill_immediately
            && f.message.contains("exceeded")
            && !f.is_transient()
            && f.used == u_io(410, 19)
            && agy.hint(&f.message).is_none()
    );

    for with_exit in [false, true] {
        let (exited, mut saw_prompt) = (AtomicBool::new(false), false);
        let out = drive_ex(
            &req,
            &work,
            Some(low_s.clone()),
            &|| "broken pipe".into(),
            &mut || exited.load(Ordering::Relaxed),
            |m, _, _, tx| match m {
                "session/new" => {
                    if with_exit {
                        let _ = tx.send(usage_upd(222, 11));
                    }
                    let _ = tx.send(StdoutLine::Error("`agy acp` stdout framing error: too big".into()));
                    if with_exit {
                        exited.store(true, Ordering::Relaxed);
                    }
                }
                "session/prompt" => saw_prompt = true,
                _ => {}
            },
        );
        assert!(out.kill_immediately && !saw_prompt);
        let f = assert_err(&out.result, "stdout framing error", false).unwrap();
        if with_exit {
            assert_eq!(f.used, u_io(222, 11));
        }
    }
}
