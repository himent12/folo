//! The `folo` command-line tool (`docs/CLI.md`): parses args, dispatches subcommands, and initializes caches.

mod bench;
mod cloud;
mod coco;
mod dataset;
mod describe;
mod doctor;
mod draw;
mod engine;
mod infer;
mod label;
mod mcp;
mod omni;
mod output;
mod output_file;
mod quantize;
mod serve;
mod serve_lock;
mod train;
mod weights;
mod world;

use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

use clap::CommandFactory;
use folo_cli::cli;

use cli::{Cli, Command};
use output::{CliError, ExitCode, Out};

fn main() -> std::process::ExitCode {
    let cli = match parse() {
        Ok(cli) => cli,
        Err(e) => {
            let args: Vec<_> = std::env::args_os().collect();
            let json = args.iter().skip(1).any(|a| a == "--json") && !names_mcp(&args);
            return usage_error(Out { json }, &args, e);
        }
    };
    let out = Out { json: cli.json && !matches!(cli.command, Command::Mcp(_)) };
    init_caches();
    let result = run(cli, out);
    folo_gpu::save_pipeline_caches();
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            out.error(&e);
            std::process::ExitCode::from(e.exit as u8)
        }
    }
}

fn parse() -> Result<Cli, clap::Error> {
    use clap::FromArgMatches;
    let matches = Cli::command().try_get_matches()?;
    let mut cli = Cli::from_arg_matches(&matches)?;
    if let (Command::Train(t), Some(("train", m))) = (&mut cli.command, matches.subcommand()) {
        t.explicit = m
            .ids()
            .filter(|id| m.value_source(id.as_str()) == Some(clap::parser::ValueSource::CommandLine))
            .map(|id| id.to_string())
            .collect();
    } else if let (
        Command::World(cli::WorldArgs { command: cli::WorldCommand::Train(t) }),
        Some(("world", wm)),
    ) = (&mut cli.command, matches.subcommand())
        && let Some(("train", m)) = wm.subcommand()
    {
        t.explicit = m
            .ids()
            .filter(|id| m.value_source(id.as_str()) == Some(clap::parser::ValueSource::CommandLine))
            .map(|id| id.to_string())
            .collect();
    } else if let (Command::Omni(cli::OmniArgs { command: cli::OmniCommand::Train(t) }), Some(("omni", om))) =
        (&mut cli.command, matches.subcommand())
        && let Some(("train", m)) = om.subcommand()
    {
        t.explicit = m
            .ids()
            .filter(|id| m.value_source(id.as_str()) == Some(clap::parser::ValueSource::CommandLine))
            .map(|id| id.to_string())
            .collect();
    } else if let (Command::Omni(cli::OmniArgs { command: cli::OmniCommand::RlTrain(t) }), Some(("omni", om))) =
        (&mut cli.command, matches.subcommand())
        && let Some(("rl-train", m)) = om.subcommand()
    {
        t.explicit = m
            .ids()
            .filter(|id| m.value_source(id.as_str()) == Some(clap::parser::ValueSource::CommandLine))
            .map(|id| id.to_string())
            .collect();
    }
    Ok(cli)
}

fn names_mcp(args: &[OsString]) -> bool {
    subcommand_token(&Cli::command(), args).is_some_and(|t| t == "mcp")
}

fn subcommand_token<'a>(root: &clap::Command, args: &'a [OsString]) -> Option<&'a OsStr> {
    let rest = args.get(1..)?;
    next_subcommand_index(root, rest).map(|i| rest[i].as_os_str())
}

fn next_subcommand_index(cmd: &clap::Command, args: &[OsString]) -> Option<usize> {
    let takes_value = |arg: Option<&clap::Arg>| arg.is_some_and(|a| a.get_action().takes_values());
    let mut i = 0;
    while i < args.len() {
        let s = args[i].to_string_lossy();
        let wants_next = if s == "--" {
            return None;
        } else if let Some(long) = s.strip_prefix("--") {
            !long.contains('=') && takes_value(cmd.get_arguments().find(|a| a.get_long() == Some(long)))
        } else if let Some(shorts) = s.strip_prefix('-').filter(|s| !s.is_empty()) {
            let mut chars = shorts.chars();
            loop {
                match chars.next() {
                    None => break false,
                    Some(c) if takes_value(cmd.get_arguments().find(|a| a.get_short() == Some(c))) => {
                        break chars.as_str().is_empty();
                    }
                    Some(_) => {}
                }
            }
        } else {
            return Some(i);
        };
        i += 1;
        if wants_next
            && args.get(i).is_some_and(|n| n.as_os_str() == "-" || !n.to_string_lossy().starts_with('-'))
        {
            i += 1;
        }
    }
    None
}

fn visible_subcommand<'a>(cmd: &'a clap::Command, name: &str) -> Option<&'a clap::Command> {
    cmd.get_subcommands().find(|c| !c.is_hide_set() && c.get_name() == name)
}

fn command_path_from_usage(root: &clap::Command, usage: &str) -> Vec<String> {
    let line = usage.lines().next().unwrap_or("");
    let rest = line.trim().strip_prefix("Usage:").unwrap_or(line).trim();
    let (mut cmd, mut path) = (root, Vec::new());
    for token in rest.split_whitespace().skip(1) {
        let Some(sub) = visible_subcommand(cmd, token) else { break };
        path.push(sub.get_name().to_string());
        cmd = sub;
    }
    path
}

fn subcommand_path(root: &clap::Command, args: &[OsString]) -> Vec<String> {
    let (mut cmd, mut rest, mut path) = (root, args.get(1..).unwrap_or(&[]), Vec::new());
    while let Some(idx) = next_subcommand_index(cmd, rest) {
        let Some(sub) = rest[idx].to_str().and_then(|n| visible_subcommand(cmd, n)) else { break };
        path.push(sub.get_name().to_string());
        cmd = sub;
        rest = &rest[idx + 1..];
    }
    path
}

fn usage_cli_error(root: &clap::Command, args: &[OsString], e: &clap::Error) -> CliError {
    use clap::error::{ContextKind, ContextValue};
    let rendered = e.render().to_string();
    let message: Vec<&str> = rendered.lines().map(str::trim).take_while(|l| !l.is_empty()).collect();
    let message = match message.join(" ").trim_start_matches("error: ") {
        "" => "invalid usage".to_string(),
        m => m.to_string(),
    };

    let mut tips = Vec::new();
    let mut push_tip = |tip: String| {
        if !tip.is_empty() && !tips.contains(&tip) {
            tips.push(tip);
        }
    };
    let mut usage_line: Option<String> = None;
    for (kind, value) in e.context() {
        match (kind, value) {
            (
                ContextKind::SuggestedArg | ContextKind::SuggestedSubcommand | ContextKind::SuggestedValue,
                ContextValue::String(s),
            ) => push_tip(format!("did you mean `{s}`?")),
            (
                ContextKind::SuggestedArg | ContextKind::SuggestedSubcommand | ContextKind::SuggestedValue,
                ContextValue::Strings(vs),
            ) if !vs.is_empty() => {
                let joined = vs.iter().map(|s| format!("`{s}`")).collect::<Vec<_>>().join(", ");
                push_tip(format!("did you mean {joined}?"));
            }
            (ContextKind::Suggested, ContextValue::StyledStrs(vs)) => {
                for s in vs {
                    push_tip(s.to_string().trim().to_string());
                }
            }
            (ContextKind::Usage, ContextValue::StyledStr(u)) => usage_line = Some(u.to_string()),
            _ => {}
        }
    }

    let path = match usage_line.as_deref() {
        Some(u) => command_path_from_usage(root, u),
        None => subcommand_path(root, args),
    };
    let help = if path.is_empty() {
        "run `folo --help` or `folo describe --json`".to_string()
    } else {
        let joined = path.join(" ");
        format!("run `folo {joined} --help` or `folo describe {joined} --json`")
    };
    let hint = if tips.is_empty() { help } else { format!("{}; {help}", tips.join("; ")) };
    CliError::new(ExitCode::Usage, "usage", message).hint(hint)
}

fn usage_error(out: Out, args: &[OsString], e: clap::Error) -> std::process::ExitCode {
    use clap::error::ErrorKind;
    if matches!(e.kind(), ErrorKind::DisplayHelp | ErrorKind::DisplayVersion) {
        let _ = e.print();
        return std::process::ExitCode::SUCCESS;
    }
    if out.json {
        out.record(&usage_cli_error(&Cli::command(), args, &e).to_json());
    }
    eprint!("{}", e.render());
    std::process::ExitCode::from(ExitCode::Usage as u8)
}

fn run(cli: Cli, out: Out) -> Result<(), CliError> {
    match cli.command {
        Command::Serve(args) => serve::serve(args, out),
        Command::Describe(args) => {
            let surface = describe::describe(&Cli::command(), &args.command, !args.no_mcp_tools)?;
            if out.json {
                out.record(&surface);
            } else {
                println!("{}", serde_json::to_string_pretty(&surface).expect("JSON value serializes"));
            }
            Ok(())
        }
        Command::Doctor(args) => doctor::doctor(args, out),
        Command::Train(args) => train::train(args, out),
        Command::Stop(args) => train::request_stop(&args.run_dir, out),
        Command::Val(args) => infer::val(args, out),
        Command::Predict(args) => infer::predict(args, out),
        Command::Export(args) => infer::export(args, out),
        Command::Quantize(args) => quantize::quantize(args, out),
        Command::Bench(cmd) => bench::run(cmd, out),
        Command::Dataset(cmd) => dataset::run(cmd, out),
        Command::Weights(cmd) => weights::run(cmd, out),
        Command::Cloud(cmd) => cloud::run(cmd, out),
        Command::Label(cmd) => label::run(cmd, out),
        Command::World(args) => world::run(args.command, out),
        Command::Omni(args) => omni::run(args.command, out),
        Command::Mcp(args) => mcp::mcp(args),
    }
}

fn init_caches() {
    if std::env::var_os("FOLO_NO_CACHE").is_some_and(|v| !v.is_empty() && v != "0") {
        return;
    }
    let dir = match std::env::var_os("FOLO_CACHE_DIR") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => folo_api::weights::home_dir().join("cache"),
    };
    folo_gpu::set_pipeline_cache_dir(Some(dir.join("gpu")));
    folo_data::set_scan_cache_dir(Some(dir.join("scan")));
}

/// `$FOLO_HOME`, else `~/.folo`, else `./.folo`.
pub(crate) fn default_data_dir() -> PathBuf {
    folo_api::weights::home_dir()
}

/// `--data-dir` (else [`default_data_dir`]), refused when it exists and is not a folder.
pub(crate) fn data_dir(given: Option<PathBuf>) -> Result<PathBuf, CliError> {
    let dir = given.unwrap_or_else(default_data_dir);
    if dir.exists() && !dir.is_dir() {
        return Err(CliError::new(
            ExitCode::Usage,
            "usage",
            format!("--data-dir {} is not a folder", folo_api::json::path(&dir)),
        )
        .hint("pass a folder (it is created when it does not exist)"));
    }
    Ok(std::path::absolute(&dir).unwrap_or(dir))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use clap::Parser;
    use serde_json::{Value, json};

    use super::*;

    fn find_cmd<'a>(node: &'a Value, path: &str) -> Option<&'a Value> {
        if node["path"].as_str() == Some(path) {
            return Some(node);
        }
        node.get("commands")
            .or_else(|| node.get("subcommands"))?
            .as_array()?
            .iter()
            .find_map(|c| find_cmd(c, path))
    }

    fn find_arg<'a>(cmd: &'a Value, name: &str) -> &'a Value {
        cmd["args"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["name"] == name)
            .unwrap_or_else(|| panic!("{name} missing on {}", cmd["path"]))
    }

    fn describe_path(path: &[&str]) -> Value {
        let p: Vec<String> = path.iter().map(|s| (*s).to_string()).collect();
        describe::describe(&Cli::command(), &p, false).unwrap()
    }

    fn described_pair(
        root: &clap::Command,
        all: &Value,
        cmd_path: &str,
        arg_id: &str,
    ) -> (Value, Value, Value) {
        let sub_path: Vec<String> = cmd_path.split_whitespace().skip(1).map(ToString::to_string).collect();
        let scoped = describe::describe(root, &sub_path, false)
            .unwrap_or_else(|e| panic!("{cmd_path} missing from clap tree: {e:?}"));
        let from_all =
            find_cmd(all, cmd_path).unwrap_or_else(|| panic!("{cmd_path} missing from describe_all"));
        let a_scoped = find_arg(&scoped, arg_id).clone();
        let a_all = find_arg(from_all, arg_id).clone();
        (scoped, a_scoped, a_all)
    }

    #[test]
    fn clap_tree_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn names_mcp_reads_the_first_subcommand_token() {
        let names = |root: &clap::Command, line: &str| {
            let args: Vec<OsString> = line.split(' ').map(OsString::from).collect();
            subcommand_token(root, &args).is_some_and(|t| t == "mcp")
        };
        for (line, want) in [
            ("folo mcp --json --extra", true),
            ("folo --json mcp --extra", true),
            ("folo --json --json mcp", true),
            ("folo --json=true mcp --json", true),
            ("folo --bogus mcp --json", true),
            ("folo -x mcp --json", true),
            ("folo --json -- mcp", false),
            ("folo --json", false),
            ("folo mcpp --json", false),
            ("folo predict mcp --json --bad", false),
            ("folo predict --conf mcp --json", false),
            ("folo - mcp --json", false),
        ] {
            assert_eq!(names(&Cli::command(), line), want, "{line}");
        }
        let root = Cli::command().arg(clap::Arg::new("dir").long("dir").short('d'));
        for (line, want) in [
            ("folo --dir x mcp --json", true),
            ("folo --dir=x mcp --json", true),
            ("folo -dx mcp --json", true),
            ("folo -d x mcp --json", true),
            ("folo --dir --json mcp", true),
            ("folo -d --json mcp", true),
            ("folo --dir mcp --json", false),
            ("folo -d mcp --json", false),
            ("folo --dir - mcp --json", true),
        ] {
            assert_eq!(names(&root, line), want, "{line}");
        }
        let not_unicode = |prefix: &str| -> OsString {
            #[cfg(windows)]
            {
                use std::os::windows::ffi::OsStringExt;
                OsString::from_wide(&prefix.encode_utf16().chain([0xD800]).collect::<Vec<_>>())
            }
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStringExt;
                OsString::from_vec([prefix.as_bytes(), &[0xFF]].concat())
            }
        };
        for (first, want) in [("--x", true), ("-x", true), ("x", false)] {
            let args = ["folo".into(), not_unicode(first), "mcp".into(), "--json".into()];
            assert_eq!(subcommand_token(&Cli::command(), &args).is_some_and(|t| t == "mcp"), want, "{first}");
        }
    }

    #[test]
    fn train_defaults_match_the_api() {
        let Command::Train(t) = Cli::try_parse_from(["folo", "train", "--data", "d"]).unwrap().command else {
            panic!()
        };
        let c: folo_server::api::TrainConfig = serde_json::from_str(r#"{"dataset_id":"d"}"#).unwrap();
        assert_eq!(t.model, c.arch.as_str());
        assert_eq!(
            (t.epochs, t.batch.fixed_or_default(), t.imgsz, t.seed),
            (c.epochs, c.batch, c.imgsz, c.seed)
        );
        assert!(!t.batch.is_auto());
        assert_eq!((t.device.as_str(), t.lr0), (c.device.as_str(), c.lr0));
        let a = c.augment;
        assert_eq!(
            (t.mosaic, t.mixup, t.fliplr, t.scale, t.translate),
            (a.mosaic, a.mixup, a.fliplr, a.scale, a.translate)
        );
        assert_eq!((t.hsv.as_slice(), t.close_mosaic), (a.hsv.as_slice(), a.close_mosaic));
    }

    #[test]
    fn help_states_the_computed_defaults() {
        let d = describe_path(&[]);
        for cmd in ["folo train", "folo val"] {
            let h = find_arg(find_cmd(&d, cmd).unwrap(), "workers")["help"].as_str().unwrap();
            assert!(h.contains("min(cores, 16)"), "{cmd}: {h}");
        }
        let output = find_arg(find_cmd(&d, "folo export").unwrap(), "output")["help"].as_str().unwrap();
        for name in
            ["-f16.folo", "-fused.folo", "-weights.folo", ".onnx", "-decoded.onnx", "-decoded-f16.onnx"]
        {
            assert!(output.contains(name), "{name}: {output}");
        }
    }

    #[test]
    fn describe_covers_every_command() {
        let d = describe::describe(&Cli::command(), &[], true).unwrap();
        let names: Vec<&str> =
            d["commands"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap()).collect();
        for want in [
            "serve", "describe", "doctor", "train", "stop", "val", "predict", "export", "quantize", "bench",
            "dataset", "world", "omni", "mcp",
        ] {
            assert!(names.contains(&want), "{want} missing from {names:?}");
        }
        assert_eq!(d["global_args"][0]["long"], "--json");
        let serve = find_cmd(&d, "folo serve").unwrap();
        assert_eq!(
            (&find_arg(serve, "port")["type"], &find_arg(serve, "port")["default"]),
            (&json!("integer"), &json!("7878"))
        );
        assert_eq!(find_arg(serve, "mock")["type"], "boolean");
        let synth = find_cmd(&d, "folo dataset synth").unwrap();
        assert_eq!(find_arg(synth, "classes")["default"], json!(["circle", "square", "triangle"]));
        let opt = find_arg(find_cmd(&d, "folo train").unwrap(), "optimizer");
        assert_eq!(opt["type"], "enum");
        assert_eq!(opt["possible_values"].as_array().unwrap().len(), 4);
        assert!(opt["possible_values"].to_string().contains("musgd"), "{}", opt["possible_values"]);
    }

    #[test]
    fn usage_cli_error_preserves_suggestions_and_scopes_help() {
        let hint_of = |argv: &[&str]| {
            let args: Vec<OsString> = argv.iter().map(OsString::from).collect();
            let err = Cli::command().try_get_matches_from(&args).unwrap_err();
            usage_cli_error(&Cli::command(), &args, &err).hint.unwrap()
        };
        for (argv, must, forbid) in [
            (
                &["folo", "train", "--batc", "2", "--json"][..],
                &["`--batch`", "`folo train --help`", "`folo describe train --json`"][..],
                &[][..],
            ),
            (
                &["folo", "dataset", "stat", "--json"],
                &["`stats`", "`folo dataset --help`", "`folo describe dataset --json`"],
                &[],
            ),
            (
                &["folo", "train", "--data", "d", "--optimizer", "adam", "--json"],
                &["`adamw`", "`folo train --help`"],
                &[],
            ),
            (&["folo", "trani", "--json"], &["`train`", "`folo --help`"], &[]),
            (&["folo", "--jso", "train", "--json"], &["`--json`", "`folo --help`"], &["folo train"]),
        ] {
            let h = hint_of(argv);
            for s in must {
                assert!(h.contains(s), "{argv:?}: {h}");
            }
            for s in forbid {
                assert!(!h.contains(s), "{argv:?}: {h}");
            }
        }
        for (argv, exact) in [
            (
                &["folo", "dataset", "stats", "--json"][..],
                "run `folo dataset stats --help` or `folo describe dataset stats --json`",
            ),
            (
                &["folo", "--bogus", "dataset", "stats", "--json"],
                "run `folo --help` or `folo describe --json`",
            ),
            (&["folo", "dataset", "--json"], "run `folo dataset --help` or `folo describe dataset --json`"),
        ] {
            assert_eq!(hint_of(argv), exact, "{argv:?}");
        }
    }

    #[test]
    fn server_flag_advertises_folo_server_env_everywhere() {
        fn check_cmd(cmd: &clap::Command, found: &mut Vec<String>, prefix: &str) {
            let path = if prefix.is_empty() {
                cmd.get_name().to_string()
            } else {
                format!("{prefix} {}", cmd.get_name())
            };
            let (mut has_server, mut has_tls_ca) = (false, false);
            for arg in cmd.get_arguments() {
                if arg.get_long() == Some("server") {
                    assert_eq!(arg.get_env().and_then(|e| e.to_str()), Some("FOLO_SERVER"), "{path}");
                    has_server = true;
                }
                if arg.get_long() == Some("tls-ca") {
                    assert_eq!(arg.get_env().and_then(|e| e.to_str()), Some("FOLO_TLS_CA"), "{path}");
                    has_tls_ca = true;
                }
            }
            if has_server {
                assert!(has_tls_ca, "{path} exposes --server without --tls-ca");
                found.push(path.clone());
            }
            for sub in cmd.get_subcommands() {
                check_cmd(sub, found, &path);
            }
        }
        let mut found = Vec::new();
        check_cmd(&Cli::command(), &mut found, "");
        for want in ["folo mcp", "folo train", "folo bench catalog", "folo bench compare", "folo label jobs"]
        {
            assert!(found.contains(&want.to_string()), "{found:?}");
        }
        assert_eq!(found.len(), 23, "{found:?}");
        for argv in [
            &["folo", "mcp", "--server", ""][..],
            &["folo", "train", "--data", "d", "--cloud", "cc_1", "--server", ""],
            &["folo", "bench", "catalog", "--server", ""],
            &["folo", "bench", "compare", "bn_1", "be_1", "be_2", "--server", ""],
            &["folo", "label", "jobs", "--server", ""],
        ] {
            assert!(Cli::try_parse_from(argv).is_err(), "{argv:?} must fail");
        }
    }

    #[test]
    fn describe_surfaces_aliases_env_conflicts_and_groups() {
        let train = describe_path(&["train"]);
        assert_eq!(find_arg(&train, "model")["aliases"], json!(["--arch"]));
        assert_eq!(find_arg(&train, "model")["conflicts_with"], json!(["--weights"]));
        assert_eq!(find_arg(&train, "weights")["conflicts_with"], json!(["--model"]));
        let o2o = find_arg(&train, "head")["possible_values"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["value"] == "o2o")
            .unwrap();
        assert_eq!(o2o["aliases"], json!(["end2end"]));
        assert_eq!(
            train["groups"],
            json!([{ "name": "input", "required": true, "exclusive": false, "args": ["--data", "--resume"] }])
        );

        let val = describe_path(&["val"]);
        assert_eq!(find_arg(&val, "half")["conflicts_with"], json!(["--precision"]));
        assert_eq!(find_arg(&val, "precision")["conflicts_with"], json!(["--half"]));
        assert_eq!(val["groups"], json!([]));

        let serve = describe_path(&["serve"]);
        for (name, env, req) in
            [("tls_cert", "FOLO_TLS_CERT", "--tls-key"), ("tls_key", "FOLO_TLS_KEY", "--tls-cert")]
        {
            let a = find_arg(&serve, name);
            assert_eq!((&a["type"], &a["env"], &a["requires"]), (&json!("path"), &json!(env), &json!([req])));
        }
        assert_eq!(find_arg(&serve, "host")["requires"], json!([]));
        assert_eq!(find_arg(&serve, "port")["bounds"], json!({ "minimum": 0, "maximum": 65535 }));
        assert!(find_arg(&serve, "port")["help"].as_str().unwrap().contains("[0..=65535]"));

        let mcp = describe_path(&["mcp"]);
        assert_eq!(
            (&find_arg(&mcp, "server")["env"], &find_arg(&mcp, "server")["conflicts_with"]),
            (&json!("FOLO_SERVER"), &json!(["--mock"]))
        );
        assert_eq!(
            (
                &find_arg(&mcp, "tls_ca")["type"],
                &find_arg(&mcp, "tls_ca")["env"],
                &find_arg(&mcp, "tls_ca")["conflicts_with"]
            ),
            (&json!("path"), &json!("FOLO_TLS_CA"), &json!(["--mock"]))
        );
        assert_eq!(find_arg(&mcp, "mock")["conflicts_with"], json!(["--server", "--tls-ca"]));

        let bcreate = describe_path(&["bench", "create"]);
        assert_eq!(
            bcreate["groups"],
            json!([{ "name": "source", "required": true, "exclusive": true, "args": ["--dataset", "--data", "--label-job", "--generated"] }])
        );
        for (name, conflicts) in [
            ("dataset", json!(["--data", "--generated", "--label-job"])),
            ("data", json!(["--dataset", "--generated", "--label-job"])),
            ("label_job", json!(["--data", "--dataset", "--generated", "--split"])),
            ("generated", json!(["--data", "--dataset", "--label-job", "--split"])),
            ("split", json!(["--generated", "--label-job"])),
        ] {
            assert_eq!(find_arg(&bcreate, name)["conflicts_with"], conflicts, "{name}");
        }
        assert_eq!(find_arg(&bcreate, "generated")["aliases"], json!(["--synthetic"]));

        let dcheck = describe_path(&["dataset", "check"]);
        let warning = find_arg(&dcheck, "min_severity")["possible_values"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["value"] == "warning")
            .unwrap();
        assert_eq!(warning["aliases"], json!(["warn"]));

        assert_eq!(find_arg(&describe_path(&["label", "set"]), "expect")["required"], json!(true));

        let export = describe_path(&["export"]);
        assert_eq!(find_arg(&export, "batch")["conflicts_with"], json!(["--dynamic", "--dynamic-batch"]));
        assert_eq!(find_arg(&export, "dynamic")["conflicts_with"], json!(["--batch"]));
        assert_eq!(find_arg(&export, "dynamic_batch")["conflicts_with"], json!(["--batch"]));

        let synthetic =
            clap::Command::new("root").subcommand(clap::Command::new("check").visible_alias("verify").arg(
                clap::Arg::new("fast").long("fast").visible_short_alias('f').action(clap::ArgAction::SetTrue),
            ));
        let via_alias = describe::describe(&synthetic, &["verify".into()], false).unwrap();
        assert_eq!((&via_alias["name"], &via_alias["aliases"]), (&json!("check"), &json!(["verify"])));
        assert_eq!(
            (&find_arg(&via_alias, "fast")["aliases"], &find_arg(&via_alias, "fast")["bounds"]),
            (&json!(["-f"]), &json!(null))
        );
    }

    #[test]
    fn describe_exposes_numeric_bounds_for_validated_args() {
        let unit = json!({ "minimum": 0.0, "maximum": 1.0 });
        let pos = json!({ "minimum": 1 });
        let infer_imgsz = json!({ "minimum": 32, "maximum": 8192, "multiple_of": 32 });
        type BoundCase<'a> = (&'a [&'a str], &'a [(&'a str, Value)]);
        let cases: &[BoundCase<'_>] = &[
            (
                &["predict"],
                &[
                    ("conf", unit.clone()),
                    ("iou", unit.clone()),
                    ("fusion_iou", unit.clone()),
                    ("max_det", pos.clone()),
                    ("imgsz", infer_imgsz.clone()),
                    ("model", Value::Null),
                    ("half", Value::Null),
                ],
            ),
            (
                &["val"],
                &[
                    ("conf", unit.clone()),
                    ("iou", unit.clone()),
                    ("fusion_iou", unit.clone()),
                    ("max_det", pos.clone()),
                    ("batch", pos.clone()),
                    ("imgsz", json!({ "minimum": 32, "multiple_of": 32 })),
                ],
            ),
            (
                &["export"],
                &[("imgsz", infer_imgsz.clone()), ("batch", pos.clone()), ("max_det", pos.clone())],
            ),
            (
                &["train"],
                &[
                    ("epochs", json!({ "minimum": 1, "maximum": 10_000 })),
                    ("auto_batch_target", json!({ "minimum": 0.25, "maximum": 0.95 })),
                    ("imgsz", json!({ "minimum": 64, "maximum": 4096, "multiple_of": 32 })),
                    ("lr0", json!({ "exclusive_minimum": 0.0, "exclusive_maximum": 10.0 })),
                    ("lrf", json!({ "exclusive_minimum": 0.0, "maximum": 1.0 })),
                    ("scale", json!({ "minimum": 0.0, "exclusive_maximum": 1.0 })),
                    ("mosaic", unit.clone()),
                    ("warmup_epochs", json!({ "minimum": 0.0 })),
                    ("max_preempt_retries", json!({ "minimum": 0, "maximum": 20 })),
                    ("max_hours", json!({ "minimum": 0.25, "maximum": 720.0 })),
                    ("disk_gb", json!({ "minimum": 10, "maximum": 4096 })),
                ],
            ),
            (
                &["quantize"],
                &[
                    ("tail", json!({ "exclusive_minimum": 0.0, "exclusive_maximum": 0.5 })),
                    ("imgsz", infer_imgsz),
                    ("images", pos.clone()),
                    ("batch", pos),
                    ("max_f32_macs", unit),
                ],
            ),
            (
                &["bench", "create"],
                &[
                    ("images", json!({ "minimum": 1, "maximum": 5000 })),
                    ("imgsz", json!({ "minimum": 32, "maximum": 4096 })),
                    ("max_images", json!({ "minimum": 1, "maximum": 5000 })),
                    ("seed", json!({ "minimum": 0, "maximum": 9_007_199_254_740_991u64 })),
                ],
            ),
        ];
        for (path, checks) in cases {
            let cmd = describe_path(path);
            for (name, want) in *checks {
                assert_eq!(find_arg(&cmd, name)["bounds"], *want, "{path:?} {name}");
            }
        }
        for (path, arg_name, needle) in [
            (&["predict"][..], "conf", "[0..=1]"),
            (&["predict"], "imgsz", "[32..=8192, multiple of 32]"),
            (&["val"], "imgsz", "[>= 32, multiple of 32]"),
            (&["bench", "create"], "seed", "[0..=9007199254740991]"),
        ] {
            let h = find_arg(&describe_path(path), arg_name)["help"].as_str().unwrap().to_string();
            assert!(h.contains(needle), "{path:?} {arg_name}: {h}");
        }

        let bench_compare = describe_path(&["bench", "compare"]);
        assert_eq!(find_arg(&bench_compare, "min_delta")["requires"], json!(["--fail-on-regression"]));
        assert_eq!(find_arg(&bench_compare, "min_delta")["default"], json!("0.0"));

        let train = describe_path(&["train"]);
        for (name, def) in [
            ("batch", "16"),
            ("max_preempt_retries", "3"),
            ("max_hours", "12"),
            ("auto_batch_target", "0.80"),
        ] {
            assert_eq!(find_arg(&train, name)["default"], json!(def), "{name}");
        }
        for flag in ["max_preempt_retries", "server", "data_dir", "token", "tls_ca"] {
            assert_eq!(find_arg(&train, flag)["requires"], json!(["--cloud"]), "{flag}");
        }
    }

    #[test]
    fn arg_bounds_table_matches_clap_tree_and_defaults() {
        let root = Cli::command();
        let all = describe::describe(&root, &[], false).unwrap();
        let mut seen = BTreeSet::new();
        for &(cmd_path, arg_id, b) in cli::bounds::ARG_BOUNDS {
            assert!(seen.insert((cmd_path, arg_id)), "duplicate ARG_BOUNDS entry for {cmd_path} {arg_id}");
            let (_, a_scoped, a_all) = described_pair(&root, &all, cmd_path, arg_id);
            assert_eq!(a_scoped["bounds"], b.to_json(), "{cmd_path} {arg_id}");
            assert_eq!(a_scoped["bounds"], a_all["bounds"], "{cmd_path} {arg_id}");
            assert!(!a_scoped["bounds"].as_object().unwrap().is_empty(), "{cmd_path} {arg_id}");
            let ty = a_scoped["type"].as_str().unwrap();
            assert!(matches!(ty, "integer" | "number"), "{cmd_path} {arg_id}: unexpected type {ty}");
            for bound in [b.min, b.max].into_iter().flatten() {
                assert!(
                    matches!(
                        (ty, bound),
                        ("integer", cli::bounds::BoundValue::Int(_))
                            | ("number", cli::bounds::BoundValue::Float(_))
                    ),
                    "{cmd_path} {arg_id}: bound {bound:?} does not match clap type {ty}"
                );
            }
            if ty == "number" {
                assert!(b.multiple_of.is_none(), "{cmd_path} {arg_id}: float arg should not set multiple_of");
            }
            let defaults: Vec<&str> = match &a_scoped["default"] {
                Value::String(s) => vec![s.as_str()],
                Value::Array(arr) => arr.iter().map(|v| v.as_str().unwrap()).collect(),
                Value::Null => vec![],
                other => panic!("{cmd_path} {arg_id}: unexpected default {other}"),
            };
            for d in defaults {
                if ty == "integer" {
                    assert!(
                        b.contains_u64(d.parse().unwrap()),
                        "{cmd_path} {arg_id} default {d} outside {b:?}"
                    );
                } else {
                    assert!(
                        b.contains_f64(d.parse().unwrap()),
                        "{cmd_path} {arg_id} default {d} outside {b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn arg_requires_table_matches_clap_tree_and_parser() {
        fn clear_envs(cmd: clap::Command) -> clap::Command {
            cmd.mut_args(|a| a.env(None::<&str>)).mut_subcommands(clear_envs)
        }
        let root = Cli::command();
        let all = describe::describe(&root, &[], false).unwrap();
        let mut seen = BTreeSet::new();

        for (is_clap_enforced, table) in
            [(true, cli::bounds::ARG_REQUIRES), (false, cli::bounds::ARG_CLI_REQUIRES)]
        {
            for &(cmd_path, arg_id, req_ids) in table {
                assert!(seen.insert((cmd_path, arg_id)), "duplicate requires entry for {cmd_path} {arg_id}");
                assert!(!req_ids.is_empty(), "{cmd_path} {arg_id} has empty requires list");
                let (scoped, a_scoped, a_all) = described_pair(&root, &all, cmd_path, arg_id);
                assert_eq!(a_scoped["requires"], a_all["requires"], "{cmd_path} {arg_id}");
                let expected: BTreeSet<String> = req_ids
                    .iter()
                    .map(|req| {
                        assert_ne!(*req, arg_id, "{cmd_path} {arg_id} must not require itself");
                        find_arg(&scoped, req)["long"].as_str().unwrap().to_string()
                    })
                    .collect();
                let actual: BTreeSet<String> = a_scoped["requires"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect();
                assert_eq!(actual, expected, "{cmd_path} {arg_id}");

                if is_clap_enforced {
                    let mut argv: Vec<String> =
                        cmd_path.split_whitespace().map(ToString::to_string).collect();
                    argv.push(a_scoped["long"].as_str().unwrap().to_string());
                    match a_scoped["type"].as_str().unwrap_or("") {
                        "boolean" => {}
                        "integer" => argv.push("1".into()),
                        "number" => argv.push("0.2".into()),
                        "enum" => argv
                            .push(a_scoped["possible_values"][0]["value"].as_str().unwrap_or("dummy").into()),
                        _ => argv.push("dummy".into()),
                    }
                    let err = clear_envs(Cli::command()).try_get_matches_from(&argv).unwrap_err();
                    assert_eq!(
                        err.kind(),
                        clap::error::ErrorKind::MissingRequiredArgument,
                        "{argv:?}: {err}"
                    );
                    let rendered = err.render().to_string();
                    for peer in &expected {
                        assert!(rendered.contains(peer), "{argv:?}: expected {peer} in {rendered}");
                    }
                }
            }
        }

        let mut eff_seen = BTreeSet::new();
        for &(cmd_path, arg_id, val) in cli::bounds::ARG_EFFECTIVE_DEFAULTS {
            assert!(
                eff_seen.insert((cmd_path, arg_id)),
                "duplicate ARG_EFFECTIVE_DEFAULTS for {cmd_path} {arg_id}"
            );
            let (_, a_scoped, a_all) = described_pair(&root, &all, cmd_path, arg_id);
            assert_eq!(a_scoped["default"], json!(val), "{cmd_path} {arg_id}");
            assert_eq!(a_scoped["default"], a_all["default"], "{cmd_path} {arg_id}");
        }
    }
}
