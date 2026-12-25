//! `folo describe`: the CLI surface as JSON, generated from clap's command tree.

use std::any::TypeId;
use std::collections::BTreeSet;
use std::path::PathBuf;

use clap::{Arg, ArgAction, ArgGroup, Command};
use serde_json::{Value, json};

use crate::output::{CliError, ExitCode, error_shape};

fn value_type(arg: &Arg) -> &'static str {
    if matches!(arg.get_action(), ArgAction::SetTrue | ArgAction::SetFalse) {
        return "boolean";
    }
    if matches!(arg.get_action(), ArgAction::Count) {
        return "count";
    }
    if arg.get_action().takes_values() && !arg.get_possible_values().is_empty() {
        return "enum";
    }
    let t = arg.get_value_parser().type_id();
    let is = |id: TypeId| t == id;
    if is(TypeId::of::<PathBuf>()) {
        "path"
    } else if is(TypeId::of::<bool>()) {
        "boolean"
    } else if [
        TypeId::of::<u8>(),
        TypeId::of::<u16>(),
        TypeId::of::<u32>(),
        TypeId::of::<u64>(),
        TypeId::of::<usize>(),
        TypeId::of::<i32>(),
        TypeId::of::<i64>(),
    ]
    .into_iter()
    .any(is)
    {
        "integer"
    } else if is(TypeId::of::<f32>()) || is(TypeId::of::<f64>()) {
        "number"
    } else {
        "string"
    }
}

fn styled(s: Option<&clap::builder::StyledStr>) -> Value {
    s.map_or(Value::Null, |s| Value::String(s.to_string()))
}

fn arg_label(arg: &Arg) -> String {
    if let Some(long) = arg.get_long() {
        format!("--{long}")
    } else if let Some(short) = arg.get_short() {
        format!("-{short}")
    } else {
        arg.get_id().as_str().to_string()
    }
}

fn visible_arg<'a>(cmd: &'a Command, id: &clap::Id) -> Option<&'a Arg> {
    cmd.get_arguments().find(|a| a.get_id() == id && !a.is_hide_set())
}

fn arg_conflicts(cmd: &Command, arg: &Arg) -> Vec<String> {
    let mut out = BTreeSet::new();
    let self_id = arg.get_id();
    let mut add = |other: &Arg| {
        if !other.is_hide_set() && other.get_id() != self_id {
            out.insert(arg_label(other));
        }
    };
    cmd.get_arg_conflicts_with(arg).into_iter().for_each(&mut add);
    for other in cmd.get_arguments() {
        if cmd.get_arg_conflicts_with(other).iter().any(|c| c.get_id() == self_id) {
            add(other);
        }
    }
    for group in
        cmd.get_groups().filter(|g| !(*g).clone().is_multiple() && g.get_args().any(|id| id == self_id))
    {
        for other in group.get_args().filter_map(|id| visible_arg(cmd, id)) {
            add(other);
        }
    }
    out.into_iter().collect()
}

fn arg_requires(cmd: &Command, cmd_path: &str, arg: &Arg) -> Vec<String> {
    let self_id = arg.get_id();
    crate::cli::bounds::required_args(cmd_path, self_id.as_str())
        .iter()
        .filter_map(|&req_id| {
            cmd.get_arguments()
                .find(|a| a.get_id() == req_id && !a.is_hide_set() && a.get_id() != self_id)
                .map(arg_label)
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn arg_requires_any(cmd: &Command, cmd_path: &str, arg: &Arg) -> Vec<String> {
    let self_id = arg.get_id();
    crate::cli::bounds::required_any_args(cmd_path, self_id.as_str())
        .iter()
        .filter_map(|&req_id| {
            cmd.get_arguments()
                .find(|a| a.get_id() == req_id && !a.is_hide_set() && a.get_id() != self_id)
                .map(arg_label)
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn describe_group(cmd: &Command, group: &ArgGroup) -> Value {
    let args: Vec<String> = group.get_args().filter_map(|id| visible_arg(cmd, id)).map(arg_label).collect();
    json!({
        "name": group.get_id().as_str(),
        "required": group.is_required_set(),
        "exclusive": !group.clone().is_multiple(),
        "args": args,
    })
}

fn describe_arg(cmd: &Command, cmd_path: &str, arg: &Arg) -> Value {
    let takes_values = arg.get_action().takes_values();
    let multiple = matches!(arg.get_action(), ArgAction::Append)
        || arg.get_num_args().is_some_and(|r| r.max_values() > 1);
    let defaults: Vec<String> = match arg.get_value_delimiter() {
        Some(delim) => arg
            .get_default_values()
            .iter()
            .flat_map(|v| v.to_string_lossy().split(delim).map(str::to_string).collect::<Vec<_>>())
            .collect(),
        None => arg.get_default_values().iter().map(|v| v.to_string_lossy().into_owned()).collect(),
    };
    let default = match (takes_values, defaults.len()) {
        (false, _) => Value::Bool(false),
        (true, 0) => crate::cli::bounds::effective_default(cmd_path, arg.get_id().as_str())
            .map_or(Value::Null, |d| Value::String(d.to_string())),
        (true, 1) if !multiple => Value::String(defaults[0].clone()),
        (true, _) => json!(defaults),
    };
    let possible: Vec<Value> = arg
        .get_possible_values()
        .iter()
        .filter(|p| takes_values && !p.is_hide_set())
        .map(|p| {
            let aliases: Vec<&str> = p.get_name_and_aliases().skip(1).collect();
            json!({ "value": p.get_name(), "aliases": aliases, "help": styled(p.get_help()) })
        })
        .collect();
    let mut aliases: Vec<String> =
        arg.get_visible_aliases().unwrap_or_default().into_iter().map(|a| format!("--{a}")).collect();
    aliases.extend(arg.get_visible_short_aliases().unwrap_or_default().into_iter().map(|s| format!("-{s}")));
    let bounds = crate::cli::bounds::for_arg(cmd_path, arg.get_id().as_str())
        .map_or(Value::Null, crate::cli::bounds::NumericBounds::to_json);
    let mut result = json!({
        "name": arg.get_id().as_str(),
        "long": arg.get_long().map(|l| format!("--{l}")),
        "short": arg.get_short().map(|s| format!("-{s}")),
        "aliases": aliases,
        "positional": arg.is_positional(),
        "type": value_type(arg),
        "value_name": arg.get_value_names().filter(|_| takes_values).and_then(|v| v.first()).map(|v| v.as_str().to_string()),
        "required": arg.is_required_set(),
        "multiple": multiple,
        "default": default,
        "possible_values": possible,
        "bounds": bounds,
        "env": arg.get_env().map(|e| e.to_string_lossy().into_owned()),
        "conflicts_with": arg_conflicts(cmd, arg),
        "requires": arg_requires(cmd, cmd_path, arg),
        "help": styled(arg.get_help()),
    });
    let req_any = arg_requires_any(cmd, cmd_path, arg);
    if !req_any.is_empty() {
        result["requires_any"] = json!(req_any);
    }
    // Clap exposes the unconditional default but not the predicate in default_value_if.
    if cmd_path == "folo val" && arg.get_id() == "batch" {
        result["when_present"] = json!({
            "--auto-size": {
                "default": "1",
                "bounds": crate::cli::bounds::NumericBounds::int_range(1, 1).to_json(),
            },
        });
    } else if cmd_path == "folo weights soup" && arg.get_id() == "imgsz" {
        result["when_present"] = json!({
            "--recalibrate-data": {
                "bounds": crate::cli::bounds::RECAL_IMGSZ.to_json(),
            },
        });
    }
    result
}

fn describe_command(cmd: &Command, path: &[&str], root_globals: &BTreeSet<&str>) -> Value {
    let mut path = path.to_vec();
    path.push(cmd.get_name());
    let cmd_path = path.join(" ");
    let aliases: Vec<&str> = cmd.get_visible_aliases().collect();
    let groups: Vec<Value> = cmd
        .get_groups()
        .filter(|g| g.is_required_set() || !(*g).clone().is_multiple())
        .map(|g| describe_group(cmd, g))
        .collect();
    let args: Vec<Value> = cmd
        .get_arguments()
        .filter(|a| !a.is_hide_set() && !root_globals.contains(a.get_id().as_str()))
        .map(|a| describe_arg(cmd, &cmd_path, a))
        .collect();
    let subs: Vec<Value> = cmd
        .get_subcommands()
        .filter(|c| !c.is_hide_set())
        .map(|c| describe_command(c, &path, root_globals))
        .collect();
    json!({
        "name": cmd.get_name(),
        "aliases": aliases,
        "path": cmd_path,
        "about": styled(cmd.get_about()),
        "groups": groups,
        "args": args,
        "subcommands": subs,
    })
}

/// The CLI surface: everything (`path` empty), or the command `path` names (e.g. `["dataset", "check"]`).
pub fn describe(root: &Command, path: &[String], mcp_tools: bool) -> Result<Value, CliError> {
    if path.is_empty() {
        let mut all = describe_all(root);
        if mcp_tools {
            all["mcp_tools"] = folo_mcp::describe_tools();
        }
        return Ok(all);
    }
    let root_globals: BTreeSet<&str> =
        root.get_arguments().filter(|a| a.is_global_set()).map(|a| a.get_id().as_str()).collect();
    let mut cmd = root;
    let mut names = vec![root.get_name()];
    for name in path {
        cmd = cmd
            .get_subcommands()
            .find(|c| {
                !c.is_hide_set() && (c.get_name() == name || c.get_visible_aliases().any(|a| a == name))
            })
            .ok_or_else(|| {
                let have: Vec<&str> =
                    cmd.get_subcommands().filter(|c| !c.is_hide_set()).map(Command::get_name).collect();
                CliError::new(
                    ExitCode::Usage,
                    "usage",
                    format!("`{} {name}` is not a command", names.join(" ")),
                )
                .hint(format!("`{}` has: {}", names.join(" "), have.join(", ")))
            })?;
        names.push(cmd.get_name());
    }
    names.pop();
    Ok(describe_command(cmd, &names, &root_globals))
}

fn architectures() -> Vec<Value> {
    type ScaleLookup = fn(&str) -> Option<(f64, f64, u32)>;
    const FAMILIES: [(&str, ScaleLookup); 2] =
        [("folo", folo_nn::io::scale_row), ("folo2", folo_nn::io::scale_row_v2)];
    let mut out = Vec::with_capacity(10);
    for (family, lookup) in FAMILIES {
        for scale in ["n", "s", "m", "l", "x"] {
            if let Some((depth, width, max_channels)) = lookup(scale) {
                out.push(json!({
                    "arch": format!("{family}-{scale}"),
                    "family": family,
                    "scale": scale,
                    "depth": depth,
                    "width": width,
                    "max_channels": max_channels,
                }));
            }
        }
    }
    out
}

fn describe_all(root: &Command) -> Value {
    let root_globals: BTreeSet<&str> =
        root.get_arguments().filter(|a| a.is_global_set()).map(|a| a.get_id().as_str()).collect();
    let globals: Vec<Value> = root
        .get_arguments()
        .filter(|a| a.is_global_set())
        .map(|a| describe_arg(root, root.get_name(), a))
        .collect();
    let commands: Vec<Value> = root
        .get_subcommands()
        .filter(|c| !c.is_hide_set())
        .map(|c| describe_command(c, &[root.get_name()], &root_globals))
        .collect();
    let mut out = json!({
        "name": root.get_name(),
        "version": env!("CARGO_PKG_VERSION"),
        "about": styled(root.get_about()),
        "architectures": architectures(),
        "global_args": globals,
        "conventions": {
            "json": "with --json, stdout carries one JSON object per line and human text goes to stderr",
            "error": error_shape(),
            "exit_codes": ExitCode::ALL.iter().map(|c| json!({ "code": *c as u8, "name": c.name(), "meaning": c.meaning() })).collect::<Vec<_>>(),
            "docs": "docs/CLI.md",
        },
        "commands": commands,
    });
    folo_api::json::clean_floats(&mut out);
    out
}
