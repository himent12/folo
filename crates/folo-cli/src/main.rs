//! The `folo` command-line tool (`docs/CLI.md`): parses args, dispatches subcommands, and initializes caches.

// Keep error construction on the failing path, including formatting dynamic flag values.
macro_rules! invalid_if {
    ($c:expr, $fmt:literal $(, $a:expr)* $(,)?; hint: $h:expr) => {
        if $c {
            return Err($crate::output::invalid_config(format!($fmt $(, $a)*)).hint($h));
        }
    };
    ($c:expr, $msg:expr; hint: $h:expr) => {
        if $c {
            return Err($crate::output::invalid_config($msg).hint($h));
        }
    };
    ($c:expr, $($m:tt)+) => {
        if $c {
            return Err($crate::output::invalid_config(format!($($m)+)));
        }
    };
}
macro_rules! usage_if {
    ($c:expr, $fmt:literal $(, $a:expr)* $(,)?; hint: $h:expr) => {
        if $c {
            return Err($crate::output::usage_err(format!($fmt $(, $a)*)).hint($h));
        }
    };
    ($c:expr, $msg:expr; hint: $h:expr) => {
        if $c {
            return Err($crate::output::usage_err($msg).hint($h));
        }
    };
    ($c:expr, $($m:tt)+) => {
        if $c {
            return Err($crate::output::usage_err(format!($($m)+)));
        }
    };
}
macro_rules! bail_if {
    ($cond:expr, $err:expr $(,)?) => {
        if $cond {
            return Err($err);
        }
    };
}
macro_rules! json_set {
    ($rec:expr $(,)?) => {};
    ($rec:expr, $k:literal : $v:expr $(, $($rest:tt)*)?) => {
        $rec[$k] = serde_json::json!($v);
        json_set!($rec $(, $($rest)*)?);
    };
    ($rec:expr, if let $p:pat = $e:expr => $k:literal : $v:expr $(, $($rest:tt)*)?) => {
        if let $p = $e { $rec[$k] = serde_json::json!($v); }
        json_set!($rec $(, $($rest)*)?);
    };
    ($rec:expr, if $c:expr => $k:literal : $v:expr $(, $($rest:tt)*)?) => {
        if $c { $rec[$k] = serde_json::json!($v); }
        json_set!($rec $(, $($rest)*)?);
    };
}

/// Generate thin forwarding or compact-bodied functions/methods without repetitive formatting overhead.
macro_rules! delegate_methods {
    () => {};
    (@gen [$($head:tt)*] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $($head)* < $($g)* > ($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $($head)* < $($g)* > > ($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] $t:tt $($rest:tt)*) => {
        delegate_methods!(@gen [$($head)*] [$($g)* $t] $($rest)*);
    };
    ($(#[$m:meta])* $vis:vis const fn $name:ident < $($rest:tt)*) => { delegate_methods!(@gen [$(#[$m])* $vis const fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis async fn $name:ident < $($rest:tt)*) => { delegate_methods!(@gen [$(#[$m])* $vis async fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => { delegate_methods!(@gen [$(#[$m])* $vis fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis async fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis async fn $name($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
}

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
mod rl;
mod serve;
mod serve_lock;
mod task;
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
    let code = match run(cli, out) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            out.error(&e);
            std::process::ExitCode::from(e.exit as u8)
        }
    };
    // Last, because it waits for the driver.
    folo_gpu::save_pipeline_caches();
    code
}

delegate_methods! {
    /// Returns clap argument IDs explicitly provided on the command line.
    pub(crate) fn explicit_args(m: &clap::ArgMatches) -> Vec<String> {
        m.ids().filter(|id| m.value_source(id.as_str()) == Some(clap::parser::ValueSource::CommandLine)).map(|id| id.to_string()).collect()
    }
    fn names_mcp(args: &[OsString]) -> bool { subcommand_token(&Cli::command(), args).is_some_and(|t| t == "mcp") }
    fn subcommand_token<'a>(root: &clap::Command, args: &'a [OsString]) -> Option<&'a OsStr> { let rest = args.get(1..)?; next_subcommand_index(root, rest).map(|i| rest[i].as_os_str()) }
    fn visible_subcommand<'a>(cmd: &'a clap::Command, name: &str) -> Option<&'a clap::Command> { cmd.get_subcommands().find(|c| !c.is_hide_set() && c.get_name() == name) }
    /// `$FOLO_CACHE_DIR`, else `cache` in [`default_data_dir`]. `None` when `FOLO_NO_CACHE` is set.
    pub(crate) fn cache_dir() -> Option<PathBuf> {
        if std::env::var_os("FOLO_NO_CACHE").is_some_and(|v| !v.is_empty() && v != "0") { return None; }
        Some(match std::env::var_os("FOLO_CACHE_DIR") { Some(d) if !d.is_empty() => PathBuf::from(d), _ => folo_api::weights::home_dir().join("cache") })
    }
    fn init_caches() {
        if let Some(memory) = folo_data::memory_limit() { folo_core::cpu::fit_buffer_cache(memory); }
        if let Some(dir) = cache_dir() { folo_gpu::set_pipeline_cache_dir(Some(dir.join("gpu"))); folo_data::set_scan_cache_dir(Some(dir.join("scan"))); }
    }
    /// `$FOLO_HOME`, else `~/.folo`, else `./.folo`.
    pub(crate) fn default_data_dir() -> PathBuf { folo_api::weights::home_dir() }
    /// `--data-dir` (else [`default_data_dir`]), refused when it exists and is not a folder.
    pub(crate) fn data_dir(given: Option<PathBuf>) -> Result<PathBuf, CliError> {
        let dir = given.unwrap_or_else(default_data_dir);
        usage_if!(dir.exists() && !dir.is_dir(), format!("--data-dir {} is not a folder", folo_api::json::path(&dir)); hint: "pass a folder (it is created when it does not exist)");
        Ok(std::path::absolute(&dir).unwrap_or(dir))
    }
}

fn parse() -> Result<Cli, clap::Error> {
    use clap::FromArgMatches;
    let matches = Cli::command().try_get_matches()?;
    let mut cli = Cli::from_arg_matches(&matches)?;
    let set_nested = |target: &mut Vec<String>, outer: &clap::ArgMatches, sub: &str| {
        if let Some((name, m)) = outer.subcommand()
            && name == sub
        {
            *target = explicit_args(m);
        }
    };
    match (&mut cli.command, matches.subcommand()) {
        (Command::Train(t), Some(("train", m))) => t.explicit = explicit_args(m),
        (Command::Val(v), Some(("val", m))) => v.explicit = explicit_args(m),
        (Command::Predict(p), Some(("predict", m))) => p.explicit = explicit_args(m),
        (Command::World(cli::WorldArgs { command: cli::WorldCommand::Train(t) }), Some(("world", m))) => {
            set_nested(&mut t.explicit, m, "train")
        }
        (Command::Omni(cli::OmniArgs { command: cli::OmniCommand::Train(t) }), Some(("omni", m))) => {
            set_nested(&mut t.explicit, m, "train")
        }
        (Command::Omni(cli::OmniArgs { command: cli::OmniCommand::RlTrain(t) }), Some(("omni", m))) => {
            set_nested(&mut t.explicit, m, "rl-train")
        }
        _ => {}
    }
    Ok(cli)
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
    use clap::error::{ContextKind as CK, ContextValue as CV};
    let rendered = e.render().to_string();
    let msg: Vec<&str> = rendered.lines().map(str::trim).take_while(|l| !l.is_empty()).collect();
    let message = match msg.join(" ").trim_start_matches("error: ") {
        "" => "invalid usage".into(),
        m => m.to_string(),
    };
    let (mut tips, mut usage_line) = (Vec::new(), None::<String>);
    let mut push_tip = |tip: String| {
        if !tip.is_empty() && !tips.contains(&tip) {
            tips.push(tip);
        }
    };
    for (kind, value) in e.context() {
        match (kind, value) {
            (CK::SuggestedArg | CK::SuggestedSubcommand | CK::SuggestedValue, CV::String(s)) => {
                push_tip(format!("did you mean `{s}`?"));
            }
            (CK::SuggestedArg | CK::SuggestedSubcommand | CK::SuggestedValue, CV::Strings(vs))
                if !vs.is_empty() =>
            {
                let joined = vs.iter().map(|s| format!("`{s}`")).collect::<Vec<_>>().join(", ");
                push_tip(format!("did you mean {joined}?"));
            }
            (CK::Suggested, CV::StyledStrs(vs)) => {
                for s in vs {
                    push_tip(s.to_string().trim().to_string());
                }
            }
            (CK::Usage, CV::StyledStr(u)) => usage_line = Some(u.to_string()),
            _ => {}
        }
    }
    let path = usage_line
        .as_deref()
        .map_or_else(|| subcommand_path(root, args), |u| command_path_from_usage(root, u));
    let help = if path.is_empty() {
        "run `folo --help` or `folo describe --json`".into()
    } else {
        let j = path.join(" ");
        format!("run `folo {j} --help` or `folo describe {j} --json`")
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
            let surface = match args.command.as_slice() {
                // No command has a published name (`describe_covers_every_command`).
                [name] if name.to_ascii_lowercase().ends_with(".folo") || weights::find(name).is_some() => {
                    weights::inspect(&weights::resolve(name.as_ref())?)?
                }
                _ => describe::describe(&Cli::command(), &args.command, !args.no_mcp_tools)?,
            };
            if out.json {
                out.record_value(surface);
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
        Command::Profile(args) => infer::profile(args, out),
        Command::Export(args) => infer::export(args, out),
        Command::Quantize(args) => quantize::quantize(args, out),
        Command::Bench(cmd) => bench::run(cmd, out),
        Command::Dataset(cmd) => dataset::run(cmd, out),
        Command::Weights(cmd) => weights::run(cmd, out),
        Command::Cloud(cmd) => cloud::run(cmd, out),
        Command::Label(cmd) => label::run(cmd, out),
        Command::World(args) => world::run(args.command, out),
        Command::Omni(args) => omni::run(args.command, out),
        Command::Rl(args) => rl::run(args, out),
        Command::Mcp(args) => mcp::mcp(args),
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    use crate::output::{CliError, ExitCode};
    use std::path::Path;

    delegate_methods! {
        /// Writes bytes to `p`, panicking on failure.
        pub(crate) fn wr(p: impl AsRef<Path>, data: impl AsRef<[u8]>) { std::fs::write(p, data).unwrap(); }
        /// Converts a slice of string slices to owned `String`s.
        pub(crate) fn strs(xs: &[&str]) -> Vec<String> { xs.iter().map(|s| (*s).to_string()).collect() }
        /// Asserts exit code, error code, and optional message substring on a `CliError`.
        #[track_caller] pub(crate) fn assert_err(err: &CliError, exit: ExitCode, code: &str, needle: &str) {
            assert_eq!((err.exit, err.code.as_str()), (exit, code), "{}", err.message);
            if !needle.is_empty() { assert!(err.message.contains(needle), "want `{needle}` in `{}`", err.message); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use serde_json::{Value, json};
    use std::collections::BTreeSet;

    delegate_methods! {
        fn find_cmd<'a>(node: &'a Value, path: &str) -> Option<&'a Value> {
            if node["path"].as_str() == Some(path) { return Some(node); }
            node.get("commands").or_else(|| node.get("subcommands"))?.as_array()?.iter().find_map(|c| find_cmd(c, path))
        }
        fn find_arg<'a>(cmd: &'a Value, name: &str) -> &'a Value {
            cmd["args"].as_array().unwrap().iter().find(|a| a["name"] == name).unwrap_or_else(|| panic!("{name} missing on {}", cmd["path"]))
        }
        fn describe_path(path: &[&str]) -> Value {
            describe::describe(&Cli::command(), &path.iter().map(|s| (*s).into()).collect::<Vec<_>>(), false).unwrap()
        }
        fn described_pair(root: &clap::Command, all: &Value, cmd_path: &str, arg_id: &str) -> (Value, Value, Value) {
            let sub_path: Vec<String> = cmd_path.split_whitespace().skip(1).map(Into::into).collect();
            let scoped = describe::describe(root, &sub_path, false).unwrap_or_else(|e| panic!("{cmd_path} missing: {e:?}"));
            let from_all = find_cmd(all, cmd_path).unwrap_or_else(|| panic!("{cmd_path} missing from describe_all"));
            (scoped.clone(), find_arg(&scoped, arg_id).clone(), find_arg(from_all, arg_id).clone())
        }
    }

    #[test]
    fn clap_tree_and_defaults_and_help() {
        Cli::command().debug_assert();
        let Command::Train(t) = Cli::try_parse_from(["folo", "train", "--data", "d"]).unwrap().command else {
            panic!()
        };
        let c: folo_server::api::TrainConfig = serde_json::from_str(r#"{"dataset_id":"d"}"#).unwrap();
        let a = c.augment;
        assert!(!t.batch.is_auto());
        assert_eq!(
            (
                t.model.as_str(),
                t.recipe,
                t.epochs,
                t.batch.fixed_or_default(),
                t.imgsz,
                t.seed,
                t.device.as_str(),
                t.lr0
            ),
            (
                c.arch.as_str(),
                crate::cli::RecipeArg::Standard,
                c.epochs,
                c.batch,
                c.imgsz,
                c.seed,
                c.device.as_str(),
                c.lr0
            )
        );
        assert_eq!(
            (t.mosaic, t.mixup, t.fliplr, t.scale, t.translate, t.hsv.as_slice(), t.close_mosaic),
            (a.mosaic, a.mixup, a.fliplr, a.scale, a.translate, a.hsv.as_slice(), a.close_mosaic)
        );

        let d = describe::describe(&Cli::command(), &[], true).unwrap();
        for cmd in ["folo train", "folo val"] {
            assert!(
                find_arg(find_cmd(&d, cmd).unwrap(), "workers")["help"]
                    .as_str()
                    .unwrap()
                    .contains("min(cores, 16)"),
                "{cmd}"
            );
        }
        let output = find_arg(find_cmd(&d, "folo export").unwrap(), "output")["help"].as_str().unwrap();
        for name in
            ["-f16.folo", "-fused.folo", "-weights.folo", ".onnx", "-decoded.onnx", "-decoded-f16.onnx"]
        {
            assert!(output.contains(name), "{name}: {output}");
        }
        let names: Vec<&str> =
            d["commands"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap()).collect();
        for want in [
            "serve", "describe", "doctor", "train", "stop", "val", "predict", "profile", "export",
            "quantize", "bench", "dataset", "world", "omni", "rl", "mcp",
        ] {
            assert!(names.contains(&want), "{want} missing from {names:?}");
        }
        assert!(names.iter().all(|n| weights::find(n).is_none()), "`folo describe` could mean a model");
        assert_eq!(d["global_args"][0]["long"], "--json");
        let serve = find_cmd(&d, "folo serve").unwrap();
        assert_eq!(
            (
                &find_arg(serve, "port")["type"],
                &find_arg(serve, "port")["default"],
                &find_arg(serve, "mock")["type"]
            ),
            (&json!("integer"), &json!("7878"), &json!("boolean"))
        );
        assert_eq!(
            find_arg(find_cmd(&d, "folo dataset synth").unwrap(), "classes")["default"],
            json!(["circle", "square", "triangle"])
        );
        let opt = find_arg(find_cmd(&d, "folo train").unwrap(), "optimizer");
        assert!(
            opt["type"] == "enum"
                && opt["possible_values"].as_array().unwrap().len() == 4
                && opt["possible_values"].to_string().contains("musgd")
        );
        let recipe = find_arg(find_cmd(&d, "folo train").unwrap(), "recipe");
        assert_eq!(
            (
                &recipe["type"],
                &recipe["default"],
                recipe["possible_values"].as_array().unwrap().len(),
                &recipe["conflicts_with"]
            ),
            (&json!("enum"), &json!("standard"), 4, &json!(["--cloud", "--resume"]))
        );
    }

    #[test]
    fn names_mcp_reads_the_first_subcommand_token() {
        let names = |root: &clap::Command, line: &str| {
            subcommand_token(root, &line.split(' ').map(OsString::from).collect::<Vec<_>>())
                .is_some_and(|t| t == "mcp")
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
    fn usage_cli_error_preserves_suggestions_and_scopes_help() {
        let hint_of = |line: &str| {
            let args: Vec<OsString> = line.split_whitespace().map(OsString::from).collect();
            let err = Cli::command().try_get_matches_from(&args).unwrap_err();
            usage_cli_error(&Cli::command(), &args, &err).hint.unwrap()
        };
        for (line, must, forbid) in [
            (
                "folo train --batc 2 --json",
                &["`--batch`", "`folo train --help`", "`folo describe train --json`"][..],
                &[][..],
            ),
            (
                "folo dataset stat --json",
                &["`stats`", "`folo dataset --help`", "`folo describe dataset --json`"],
                &[],
            ),
            ("folo train --data d --optimizer adam --json", &["`adamw`", "`folo train --help`"], &[]),
            ("folo trani --json", &["`train`", "`folo --help`"], &[]),
            ("folo --jso train --json", &["`--json`", "`folo --help`"], &["folo train"]),
        ] {
            let h = hint_of(line);
            assert!(
                must.iter().all(|s| h.contains(s)) && forbid.iter().all(|s| !h.contains(s)),
                "{line}: {h}"
            );
        }
        for (line, exact) in [
            (
                "folo dataset stats --json",
                "run `folo dataset stats --help` or `folo describe dataset stats --json`",
            ),
            ("folo --bogus dataset stats --json", "run `folo --help` or `folo describe --json`"),
            ("folo dataset --json", "run `folo dataset --help` or `folo describe dataset --json`"),
        ] {
            assert_eq!(hint_of(line), exact, "{line}");
        }
    }

    #[test]
    fn server_flag_advertises_folo_server_env_everywhere() {
        fn check_cmd(cmd: &clap::Command, found: &mut Vec<String>, prefix: &str) {
            let path = if prefix.is_empty() {
                cmd.get_name().into()
            } else {
                format!("{prefix} {}", cmd.get_name())
            };
            let (mut has_server, mut has_tls_ca) = (false, false);
            for arg in cmd.get_arguments() {
                let env = arg.get_env().and_then(|e| e.to_str());
                if arg.get_long() == Some("server") {
                    assert_eq!(env, Some("FOLO_SERVER"), "{path}");
                    has_server = true;
                }
                if arg.get_long() == Some("tls-ca") {
                    assert_eq!(env, Some("FOLO_TLS_CA"), "{path}");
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
        for want in [
            "folo mcp",
            "folo train",
            "folo bench catalog",
            "folo bench compare",
            "folo label jobs",
            "folo rl",
        ] {
            assert!(found.iter().any(|s| s == want), "{found:?}");
        }
        assert_eq!(found.len(), 24, "{found:?}");
        for argv in [
            &["folo", "mcp", "--server", ""][..],
            &["folo", "train", "--data", "d", "--cloud", "cc_1", "--server", ""],
            &["folo", "bench", "catalog", "--server", ""],
            &["folo", "bench", "compare", "bn_1", "be_1", "be_2", "--server", ""],
            &["folo", "label", "jobs", "--server", ""],
            &["folo", "rl", "agents", "--server", ""],
        ] {
            assert!(Cli::try_parse_from(argv).is_err(), "{argv:?} must fail");
        }
    }

    #[test]
    fn describe_surfaces_aliases_env_conflicts_groups_and_bounds() {
        let find_pv = |cmd: &Value, arg: &str, val: &str| {
            find_arg(cmd, arg)["possible_values"]
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["value"] == val)
                .unwrap()
                .clone()
        };
        type Case<'a> = (&'a [&'a str], &'a [(&'a str, &'a str, Value)]);
        let cases: &[Case<'_>] = &[
            (
                &["train"],
                &[
                    ("model", "aliases", json!(["--arch"])),
                    ("model", "conflicts_with", json!(["--weights"])),
                    ("weights", "conflicts_with", json!(["--model"])),
                    ("batch", "default", json!("16")),
                    ("epochs", "bounds", json!({ "minimum": 1, "maximum": 10_000 })),
                    ("lr0", "bounds", json!({ "exclusive_minimum": 0.0, "exclusive_maximum": 10.0 })),
                ],
            ),
            (
                &["val"],
                &[
                    ("half", "conflicts_with", json!(["--precision"])),
                    ("precision", "conflicts_with", json!(["--half"])),
                ],
            ),
            (
                &["serve"],
                &[
                    ("tls_cert", "type", json!("path")),
                    ("tls_cert", "env", json!("FOLO_TLS_CERT")),
                    ("tls_cert", "requires", json!(["--tls-key"])),
                    ("tls_key", "type", json!("path")),
                    ("tls_key", "env", json!("FOLO_TLS_KEY")),
                    ("tls_key", "requires", json!(["--tls-cert"])),
                    ("host", "requires", json!([])),
                    ("port", "bounds", json!({ "minimum": 0, "maximum": 65535 })),
                ],
            ),
            (
                &["mcp"],
                &[
                    ("server", "env", json!("FOLO_SERVER")),
                    ("server", "conflicts_with", json!(["--mock"])),
                    ("tls_ca", "type", json!("path")),
                    ("tls_ca", "env", json!("FOLO_TLS_CA")),
                    ("tls_ca", "conflicts_with", json!(["--mock"])),
                    ("mock", "conflicts_with", json!(["--server", "--tls-ca"])),
                ],
            ),
            (
                &["bench", "create"],
                &[
                    ("dataset", "conflicts_with", json!(["--data", "--generated", "--label-job"])),
                    ("data", "conflicts_with", json!(["--dataset", "--generated", "--label-job"])),
                    ("label_job", "conflicts_with", json!(["--data", "--dataset", "--generated", "--split"])),
                    ("generated", "conflicts_with", json!(["--data", "--dataset", "--label-job", "--split"])),
                    ("split", "conflicts_with", json!(["--generated", "--label-job"])),
                    ("generated", "aliases", json!(["--synthetic"])),
                    ("seed", "bounds", json!({ "minimum": 0, "maximum": 9_007_199_254_740_991u64 })),
                ],
            ),
            (
                &["bench", "compare"],
                &[
                    ("min_delta", "default", json!("0.0")),
                    ("min_delta", "requires", json!(["--fail-on-regression"])),
                ],
            ),
            (&["label", "set"], &[("expect", "required", json!(true))]),
            (
                &["export"],
                &[
                    ("batch", "conflicts_with", json!(["--dynamic", "--dynamic-batch"])),
                    ("dynamic", "conflicts_with", json!(["--batch", "--frame"])),
                    ("dynamic_batch", "conflicts_with", json!(["--batch"])),
                    ("dynamic_hw", "conflicts_with", json!(["--frame"])),
                    ("frame", "conflicts_with", json!(["--dynamic", "--dynamic-hw"])),
                ],
            ),
            (
                &["predict"],
                &[
                    ("model", "bounds", Value::Null),
                    ("half", "bounds", Value::Null),
                    ("conf", "bounds", json!({ "minimum": 0.0, "maximum": 1.0 })),
                    ("imgsz", "bounds", json!({ "minimum": 32, "maximum": 8192, "multiple_of": 32 })),
                ],
            ),
            (
                &["quantize"],
                &[("tail", "bounds", json!({ "exclusive_minimum": 0.0, "exclusive_maximum": 0.5 }))],
            ),
        ];
        for &(path, checks) in cases {
            let cmd = describe_path(path);
            for (arg, field, want) in checks {
                assert_eq!(find_arg(&cmd, arg)[*field], *want, "{path:?} {arg}.{field}");
            }
        }
        assert_eq!(find_pv(&describe_path(&["train"]), "head", "o2o")["aliases"], json!(["end2end"]));
        assert_eq!(
            find_pv(&describe_path(&["dataset", "check"]), "min_severity", "warning")["aliases"],
            json!(["warn"])
        );
        for (path, groups) in [
            (
                &["train"][..],
                json!([{ "name": "input", "required": true, "exclusive": false, "args": ["--data", "--resume"] }]),
            ),
            (&["val"], json!([])),
            (
                &["bench", "create"],
                json!([{
                    "name": "source", "required": true, "exclusive": true,
                    "args": ["--dataset", "--data", "--label-job", "--generated"],
                }]),
            ),
        ] {
            assert_eq!(describe_path(path)["groups"], groups, "{path:?}");
        }
        let synthetic =
            clap::Command::new("root").subcommand(clap::Command::new("check").visible_alias("verify").arg(
                clap::Arg::new("fast").long("fast").visible_short_alias('f').action(clap::ArgAction::SetTrue),
            ));
        let via_alias = describe::describe(&synthetic, &["verify".into()], false).unwrap();
        assert_eq!((&via_alias["name"], &via_alias["aliases"]), (&json!("check"), &json!(["verify"])));
        assert_eq!(
            (&find_arg(&via_alias, "fast")["aliases"], &find_arg(&via_alias, "fast")["bounds"]),
            (&json!(["-f"]), &Value::Null)
        );
        for (path, arg_name, needle) in [
            (&["serve"][..], "port", "[0..=65535]"),
            (&["predict"], "conf", "[0..=1]"),
            (&["predict"], "imgsz", "[32..=8192, multiple of 32]"),
            (&["val"], "imgsz", "[>= 32, multiple of 32]"),
            (&["bench", "create"], "seed", "[0..=9007199254740991]"),
        ] {
            assert!(
                find_arg(&describe_path(path), arg_name)["help"].as_str().unwrap().contains(needle),
                "{path:?} {arg_name}"
            );
        }
    }

    #[test]
    fn arg_bounds_and_requires_tables_match_clap_tree_and_defaults() {
        let root = Cli::command();
        let all = describe::describe(&root, &[], false).unwrap();
        let mut seen = BTreeSet::new();
        for &(cmd_path, arg_id, b) in cli::bounds::ARG_BOUNDS {
            assert!(seen.insert((cmd_path, arg_id)), "duplicate ARG_BOUNDS {cmd_path} {arg_id}");
            let (_, a_scoped, a_all) = described_pair(&root, &all, cmd_path, arg_id);
            assert_eq!(
                (&a_scoped["bounds"], &a_scoped["bounds"]),
                (&b.to_json(), &a_all["bounds"]),
                "{cmd_path} {arg_id}"
            );
            assert!(!a_scoped["bounds"].as_object().unwrap().is_empty(), "{cmd_path} {arg_id}");
            let ty = a_scoped["type"].as_str().unwrap();
            assert!(matches!(ty, "integer" | "number"), "{cmd_path} {arg_id}: {ty}");
            for bound in [b.min, b.max].into_iter().flatten() {
                assert!(
                    matches!(
                        (ty, bound),
                        ("integer", cli::bounds::BoundValue::Int(_))
                            | ("number", cli::bounds::BoundValue::Float(_))
                    ),
                    "{cmd_path} {arg_id}: {bound:?} vs {ty}"
                );
            }
            assert!(ty != "number" || b.multiple_of.is_none(), "{cmd_path} {arg_id}: float multiple_of");
            let defaults: Vec<&str> = match &a_scoped["default"] {
                Value::String(s) => vec![s.as_str()],
                Value::Array(arr) => arr.iter().map(|v| v.as_str().unwrap()).collect(),
                Value::Null => vec![],
                other => panic!("{cmd_path} {arg_id}: unexpected default {other}"),
            };
            for d in defaults {
                let ok = if ty == "integer" {
                    b.contains_u64(d.parse().unwrap())
                } else {
                    b.contains_f64(d.parse().unwrap())
                };
                assert!(ok, "{cmd_path} {arg_id} default {d} outside {b:?}");
            }
        }
        fn clear_envs(cmd: clap::Command) -> clap::Command {
            cmd.mut_args(|a| a.env(None::<&str>)).mut_subcommands(clear_envs)
        }
        type ReqTable<'a> = (bool, &'a [(&'a str, &'a str, &'a [&'a str])]);
        let check_reqs = |field: &str, min_len: usize, tables: &[ReqTable<'_>]| {
            let mut seen = BTreeSet::new();
            for &(is_clap_enforced, table) in tables {
                for &(cmd_path, arg_id, req_ids) in table {
                    assert!(
                        seen.insert((cmd_path, arg_id)) && req_ids.len() >= min_len,
                        "{field} {cmd_path} {arg_id}"
                    );
                    let (scoped, a_scoped, a_all) = described_pair(&root, &all, cmd_path, arg_id);
                    assert_eq!(a_scoped[field], a_all[field], "{cmd_path} {arg_id}");
                    let expected: BTreeSet<&str> = req_ids
                        .iter()
                        .map(|&req| {
                            assert_ne!(req, arg_id);
                            find_arg(&scoped, req)["long"].as_str().unwrap()
                        })
                        .collect();
                    let actual: BTreeSet<&str> =
                        a_scoped[field].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
                    assert_eq!(actual, expected, "{cmd_path} {arg_id}");
                    if is_clap_enforced {
                        let mut argv: Vec<String> = cmd_path.split_whitespace().map(str::to_string).collect();
                        argv.push(a_scoped["long"].as_str().unwrap().into());
                        match a_scoped["type"].as_str().unwrap_or("") {
                            "boolean" => {}
                            "integer" => argv.push("1".into()),
                            "number" => argv.push("0.2".into()),
                            "enum" => argv.push(
                                a_scoped["possible_values"][0]["value"].as_str().unwrap_or("dummy").into(),
                            ),
                            _ => argv.push("dummy".into()),
                        }
                        let err = clear_envs(Cli::command()).try_get_matches_from(&argv).unwrap_err();
                        assert_eq!(
                            err.kind(),
                            clap::error::ErrorKind::MissingRequiredArgument,
                            "{argv:?}: {err}"
                        );
                        let rendered = err.render().to_string();
                        assert!(expected.iter().all(|p| rendered.contains(p)), "{argv:?}: {rendered}");
                    }
                }
            }
        };
        check_reqs(
            "requires",
            1,
            &[(true, cli::bounds::ARG_REQUIRES), (false, cli::bounds::ARG_CLI_REQUIRES)],
        );
        check_reqs("requires_any", 2, &[(true, cli::bounds::ARG_REQUIRES_ANY)]);
        let mut eff_seen = BTreeSet::new();
        for &(cmd_path, arg_id, val) in cli::bounds::ARG_EFFECTIVE_DEFAULTS {
            assert!(
                eff_seen.insert((cmd_path, arg_id)),
                "duplicate ARG_EFFECTIVE_DEFAULTS {cmd_path} {arg_id}"
            );
            let (_, a_scoped, a_all) = described_pair(&root, &all, cmd_path, arg_id);
            assert_eq!(
                (&a_scoped["default"], &a_scoped["default"]),
                (&json!(val), &a_all["default"]),
                "{cmd_path} {arg_id}"
            );
        }
    }
}
