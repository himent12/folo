//! Unit tests for the Codex labeling agent, catalog filtering, and JSON event parsing.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use folo_api::{LabelEffort, LabelModel, LabelUsage};
use folo_test_support::TestDir;
use serde_json::Value;

use super::catalog::{Catalog, catalog_conflict, config_conflict, lean_catalog};
use super::parse::{parse, usage_of};
use super::{Codex, Files, command, toml_string, with_lean_fallback};
use crate::label::agent::{Agent, AgentError, AgentRequest, BUSY, output};

const SUCCESS: &str = r#"{"type":"thread.started","thread_id":"01a1c20c"}
{"type":"item.completed","item":{"id":"item_0","type":"error","message":"Codex is ignoring 1 unrecognized configuration setting."}}
{"type":"turn.started"}
{"type":"item.completed","item":{"id":"item_1","type":"agent_message","text":"{\"images\":[{\"image\":1,\"boxes\":[]}]}"}}
{"type":"turn.completed","usage":{"input_tokens":8993,"cached_input_tokens":4096,"cache_write_input_tokens":0,"output_tokens":287,"reasoning_output_tokens":150}}"#;

fn catalog_json() -> String {
    let fast = r#"[{"id":"priority","name":"Fast","description":"2x speed"}]"#;
    format!(
        r#"{{"models":[{{"slug":"b","display_name":"B","visibility":"list","input_modalities":["text","image"],"priority":2,"service_tiers":{fast}}},{{"slug":"hidden","display_name":"H","visibility":"hide","input_modalities":["text","image"],"priority":0,"service_tiers":{fast}}},{{"slug":"text","display_name":"T","visibility":"list","input_modalities":["text"],"priority":1,"service_tiers":[]}},{{"slug":"a","visibility":"list","input_modalities":["image"],"priority":1,"tool_mode":"code_mode_only"}}]}}"#
    )
}

#[test]
fn parsing_retries_failures_and_hints() {
    let reply = parse(&output(SUCCESS, "Reading prompt from stdin...\n", true)).unwrap();
    let want_u = LabelUsage {
        calls: 1,
        input_tokens: 8993,
        cached_input_tokens: 4096,
        output_tokens: 287,
        cost_usd: None,
    };
    assert_eq!((reply.text.as_str(), reply.usage), (r#"{"images":[{"image":1,"boxes":[]}]}"#, want_u));

    let retried =
        "{\"type\":\"turn.started\"}\n{\"type\":\"error\",\"message\":\"stream disconnected; retrying 1/5\"}";
    assert!(parse(&output(&SUCCESS.replacen("{\"type\":\"turn.started\"}", retried, 1), "", true)).is_ok());

    let codex = Codex::new();
    let unauth = "{\"type\":\"thread.started\",\"thread_id\":\"t\"}\n{\"type\":\"error\",\"message\":\"unexpected status 401 Unauthorized\"}\n{\"type\":\"turn.failed\",\"error\":{\"message\":\"unexpected status 401 Unauthorized: sign in again\"}}";
    assert_eq!(
        parse(&output(unauth, "", false)).unwrap_err(),
        AgentError::failed("unexpected status 401 Unauthorized: sign in again")
    );
    assert_eq!(
        parse(&output("", "Error: Unknown feature flag: nope\n", false)).unwrap_err(),
        AgentError::failed("Error: Unknown feature flag: nope")
    );
    let AgentError::Unavailable(msg) = parse(&output("", "", true)).unwrap_err() else { panic!() };
    assert!(codex.hint(&msg).unwrap().contains("`codex exec hi`"));

    let no_msg = SUCCESS.lines().filter(|l| !l.contains("agent_message")).collect::<Vec<_>>().join("\n");
    let AgentError::Failed(f) = parse(&output(&no_msg, "", true)).unwrap_err() else { panic!() };
    assert!(
        (f.message.as_str(), f.used.input_tokens) == ("`codex` printed no reply", 8993)
            && codex.hint(&f.message).unwrap().contains("`codex exec hi`")
    );
    assert_eq!(
        (usage_of(&no_msg).map(|u| u.output_tokens), usage_of("{\"type\":\"turn.started\"}")),
        (Some(287), None)
    );

    for (msg, needle) in [
        ("unexpected status 401 Unauthorized", "codex login"),
        (
            "You've hit your usage limit. Upgrade to Pro, or try again at 3:04 PM.",
            "usage limit was reached (try again at 3:04 PM): start again then",
        ),
        ("exceeded retry limit, last status: 503 Service Unavailable", BUSY),
        (
            "Rate limit reached for gpt-6.2-sol. Please try again in 30s.",
            "the provider's rate limit was reached (try again in 30s)",
        ),
        (
            "Rate limit reached for gpt-6.2-sol. Please try again in 20m0s.",
            "the provider asked for a long wait (try again in 20m0s)",
        ),
    ] {
        assert!(codex.hint(msg).unwrap().contains(needle), "{msg}");
    }
}

#[test]
fn the_command_attaches_the_images_and_switches_the_tools_off() {
    let dir = TestDir::new("label-codex-command");
    let (schema, cancel) = (serde_json::json!({ "type": "object" }), AtomicBool::new(false));
    let imgs = [vec![1], vec![2, 2]];
    let mut req = crate::label::agent::test_req(
        dir.path(),
        &imgs,
        Some("gpt-6-luna"),
        LabelEffort::Low,
        &schema,
        &cancel,
    );
    req.fast = true;
    let files = Files::write(&req, Some(r#"{"models":[]}"#)).unwrap();
    assert_eq!(std::fs::read_to_string(&files.instructions).unwrap(), "label things");
    assert_eq!(std::fs::read(&files.images[1]).unwrap(), [2, 2]);
    assert_eq!(std::fs::read_to_string(files.catalog.as_ref().unwrap()).unwrap(), r#"{"models":[]}"#);
    assert_eq!(std::fs::read_dir(&files.work).unwrap().count(), 0);

    let args: Vec<String> = command(Path::new("codex"), &req, &files)
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert_eq!((args[0].as_str(), args.last().map(String::as_str)), ("exec", Some("-")));
    for flag in ["--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config"] {
        assert!(args.iter().any(|a| a == flag));
    }
    let vals = |f: &str| args.windows(2).filter(|w| w[0] == f).map(|w| w[1].as_str()).collect::<Vec<_>>();
    assert_eq!(
        (vals("--sandbox"), vals("--model"), vals("--image").len()),
        (vec!["read-only"], vec!["gpt-6-luna"], 2)
    );
    assert!(vals("--image")[0].ends_with("1.jpg"));
    let cfg = vals("-c");
    for key in [
        "model_reasoning_effort='low'",
        "features.shell_tool=false",
        "web_search='disabled'",
        "skills.include_instructions=false",
        "agents.enabled=false",
        "service_tier='priority'",
    ] {
        assert!(cfg.contains(&key));
    }
    let instructions = cfg.iter().find(|c| c.starts_with("model_instructions_file='")).unwrap();
    assert!(instructions.ends_with("instructions.md'") && !instructions.contains('\\'), "{instructions}");
    let catalog = cfg.iter().find(|c| c.starts_with("model_catalog_json='")).unwrap();
    assert!(catalog.ends_with("models.json'"), "{catalog}");
    assert!(args.iter().all(|a| !a.contains('"') && !a.contains('\n')));
    assert_eq!(
        (toml_string("D:/data/x.md").as_str(), toml_string(r#"C:/O'Brien/a "b".md"#).as_str()),
        ("'D:/data/x.md'", r#""C:/O'Brien/a \"b\".md""#)
    );

    let dir2 = TestDir::new("label-codex-command-plain");
    let req2 = AgentRequest { fast: false, scratch: dir2.path(), ..req };
    let files2 = Files::write(&req2, None).unwrap();
    let args2: Vec<String> = command(Path::new("codex"), &req2, &files2)
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert!(!args2.iter().any(|a| a.starts_with("model_catalog_json") || a.starts_with("service_tier")));
}

#[test]
fn catalog_lean_stripping_fast_tier_conflicts_and_refusal() {
    let raw = r#"{"models":[{"slug":"a","tool_mode":"code_mode_only","experimental_supported_tools":["clock"],"apply_patch_tool_type":"freeform","base_instructions":"x","priority":1},{"slug":"old","priority":2}],"etag":"e"}"#;
    let lean: Value = serde_json::from_str(&lean_catalog(raw).unwrap()).unwrap();
    assert_eq!(
        lean,
        serde_json::json!({"models":[{"slug":"a","tool_mode":"direct","experimental_supported_tools":[],"apply_patch_tool_type":null,"base_instructions":"x","priority":1},{"slug":"old","priority":2}],"etag":"e"})
    );
    assert_eq!((lean_catalog("not json"), lean_catalog(r#"{"data":[]}"#)), (None, None));

    let json = catalog_json();
    let cat = Catalog::read(&json, None);
    let want = [
        LabelModel { id: "a".into(), label: "a".into(), fast: false },
        LabelModel { id: "b".into(), label: "B".into(), fast: true },
    ];
    assert!(
        cat.models == want
            && cat.default.as_deref() == Some("text")
            && cat.read
            && cat.lean.is_some()
            && cat.no_lean.is_none()
    );
    let unread = Catalog::read("not json", None);
    assert!(
        unread.models.is_empty()
            && unread.lean.is_none()
            && !unread.read
            && unread.no_lean.unwrap().contains("7800 more input tokens")
    );
    assert!(
        Catalog::read("{}", None).models.is_empty()
            && !Catalog::read("{}", None).read
            && Catalog::read(r#"{"models":[]}"#, None).read
    );

    assert_eq!((cat.check_fast(Some("b")), cat.check_fast(Some("hidden"))), (Ok(()), Ok(())));
    assert_eq!(
        cat.check_fast(Some("text")).unwrap_err(),
        "Codex's model catalog lists no faster service tier for text"
    );
    assert!(cat.check_fast(Some("missing")).is_err() && cat.check_fast(None).is_err());
    assert_eq!(
        Catalog::read(&json.replace(r#""priority":2"#, r#""priority":0"#), None).check_fast(None),
        Ok(())
    );
    assert!(Catalog::default().check_fast(None).unwrap_err().contains("could not be read"));

    for (cfg, want) in [
        (
            "model_auto_compact_token_limit = 400000\n# profile = \"x\"\n\n[profiles.fast]\nmodel_catalog_json = \"x\"\n",
            None,
        ),
        ("openai_base_url = \"https://proxy\"\n[x]\n", Some("sets `openai_base_url`")),
        ("  profile=\"work\"", Some("sets `profile`")),
        ("'model_catalog_json' = 'x.json'", Some("sets `model_catalog_json`")),
        ("\"chatgpt_base_url\" = \"x\"", Some("sets `chatgpt_base_url`")),
        ("profile = ", Some("cannot be read as TOML")),
        ("", None),
    ] {
        assert_eq!(catalog_conflict(cfg).as_deref(), want, "{cfg}");
    }
    let conflicted = Catalog::read(&json, Some("sets `profile`"));
    assert!(
        conflicted.lean.is_none()
            && conflicted.models.len() == 2
            && conflicted.models.iter().all(|m| !m.fast)
    );
    assert!(conflicted.no_lean.as_deref().unwrap().starts_with("Codex's config.toml sets `profile`"));
    let why = conflicted.check_fast(Some("b")).unwrap_err();
    assert!(why.contains("sets `profile`") && why.contains("cannot tell which models offer Fast"));

    let dir = TestDir::new("label-codex-config");
    let path = dir.path().join("config.toml");
    assert_eq!(config_conflict(&path), None);
    std::fs::write(&path, "model = \"x\"\n").unwrap();
    assert_eq!(config_conflict(&path), None);
    std::fs::write(&path, "profile = \"work\"\n").unwrap();
    assert_eq!(config_conflict(&path).as_deref(), Some("sets `profile`"));
    std::fs::write(&path, b"profile = \"\xff\xfe\"\n").unwrap();
    assert!(config_conflict(&path).unwrap().starts_with("cannot be read ("));
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    let cfg_c = config_conflict(&path);
    assert!(cfg_c.as_deref().unwrap().starts_with("cannot be read ("));
    let c = Catalog::read(&json, cfg_c.as_deref());
    assert!(c.lean.is_none() && c.check_fast(Some("b")).is_err());

    let refusal = || {
        output(
            "",
            "Error: failed to parse model_catalog_json path `x` as JSON: missing field `slug`\n",
            false,
        )
    };
    let (mut seen, mut refused) = (Vec::new(), false);
    let out = with_lean_fallback(
        Some("{}"),
        || refused = true,
        |c| {
            seen.push(c.is_some());
            Ok(if c.is_some() { refusal() } else { output(SUCCESS, "", true) })
        },
    )
    .unwrap();
    assert!(parse(&out).is_ok() && seen == [true, false] && refused);

    let started = output(
        "{\"type\":\"thread.started\",\"thread_id\":\"t\"}\n{\"type\":\"turn.failed\",\"error\":{\"message\":\"model_catalog_json says no\"}}",
        "",
        false,
    );
    let (mut calls, mut refused) = (0, false);
    let out = with_lean_fallback(
        Some("{}"),
        || refused = true,
        |_| {
            calls += 1;
            Ok(started.clone())
        },
    )
    .unwrap();
    assert!(parse(&out).is_err() && calls == 1 && !refused);

    let mut calls = 0;
    let _ = with_lean_fallback(
        None,
        || {},
        |_| {
            calls += 1;
            Ok(refusal())
        },
    );
    assert_eq!(calls, 1);

    let codex = Codex::new();
    let snap = |v: &str| Catalog { version: v.into(), ..Catalog::read(&json, None) };
    codex.cli.remember("codex", "0.169.0");
    let _ = codex.catalog.get(|| snap("0.169.0"));
    codex.refuse(&snap("0.169.0"));
    assert!(codex.refused(&snap("0.169.0")) && codex.catalog.get(|| snap("0.170.0")).version == "0.170.0");
    codex.cli.remember("codex", "0.170.0");
    codex.refuse(&snap("0.169.0"));
    assert!(
        codex.cli.version().as_deref() == Some("0.170.0")
            && codex.catalog.get(|| snap("0.171.0")).version == "0.170.0"
            && !codex.refused(&snap("0.170.0"))
    );
    codex.refuse(&snap("0.170.0"));
    codex.refuse(&snap("0.169.0"));
    assert!(
        codex.refused(&snap("0.170.0"))
            && codex.refused(&snap("0.169.0"))
            && !codex.refused(&snap("0.171.0"))
    );
}
