//! `folo describe`: the CLI surface as JSON, generated from clap's command tree.

use std::any::TypeId;
use std::collections::BTreeSet;
use std::path::PathBuf;

use clap::{Arg, ArgAction, ArgGroup, Command};
use serde_json::{Value, json};

use crate::output::{CliError, ExitCode, error_shape};

fn value_type(arg: &Arg) -> &'static str {
    match arg.get_action() {
        ArgAction::SetTrue | ArgAction::SetFalse => return "boolean",
        ArgAction::Count => return "count",
        a if a.takes_values() && !arg.get_possible_values().is_empty() => return "enum",
        _ => {}
    }
    let t = arg.get_value_parser().type_id();
    if t == TypeId::of::<PathBuf>() {
        "path"
    } else if t == TypeId::of::<bool>() {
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
    .iter()
    .any(|id| t == *id)
    {
        "integer"
    } else if t == TypeId::of::<f32>() || t == TypeId::of::<f64>() {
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

/// What each argument of a command conflicts with, looked up once per command: clap answers one argument at a time.
struct Conflicts<'a> {
    cmd: &'a Command,
    declared: Vec<(&'a Arg, Vec<&'a Arg>)>,
    exclusive: Vec<&'a ArgGroup>,
}

impl<'a> Conflicts<'a> {
    fn new(cmd: &'a Command) -> Self {
        Self {
            cmd,
            declared: cmd.get_arguments().map(|a| (a, cmd.get_arg_conflicts_with(a))).collect(),
            exclusive: cmd.get_groups().filter(|g| !(*g).clone().is_multiple()).collect(),
        }
    }

    /// Labels of the visible arguments `arg` conflicts with, whichever side declares it, sorted.
    fn of(&self, arg: &Arg) -> Vec<String> {
        let mut out = BTreeSet::new();
        let self_id = arg.get_id();
        let mut add = |other: &Arg| {
            if !other.is_hide_set() && other.get_id() != self_id {
                out.insert(arg_label(other));
            }
        };
        for (other, conflicts) in &self.declared {
            if other.get_id() == self_id {
                conflicts.iter().for_each(|c| add(c));
            } else if conflicts.iter().any(|c| c.get_id() == self_id) {
                add(other);
            }
        }
        for group in self.exclusive.iter().filter(|g| g.get_args().any(|id| id == self_id)) {
            for other in group.get_args().filter_map(|id| visible_arg(self.cmd, id)) {
                add(other);
            }
        }
        out.into_iter().collect()
    }
}

fn resolve_arg_ids(cmd: &Command, arg: &Arg, ids: &[&str]) -> Vec<String> {
    let self_id = arg.get_id();
    ids.iter()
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
    json!({ "name": group.get_id().as_str(), "required": group.is_required_set(), "exclusive": !group.clone().is_multiple(), "args": args })
}

fn describe_arg(conflicts: &Conflicts, cmd_path: &str, arg: &Arg) -> Value {
    let cmd = conflicts.cmd;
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
        "name": arg.get_id().as_str(), "long": arg.get_long().map(|l| format!("--{l}")),
        "short": arg.get_short().map(|s| format!("-{s}")), "aliases": aliases, "positional": arg.is_positional(),
        "type": value_type(arg),
        "value_name": arg.get_value_names().filter(|_| takes_values).and_then(|v| v.first()).map(|v| v.as_str().to_string()),
        "required": arg.is_required_set(), "multiple": multiple, "default": default,
        "possible_values": possible, "bounds": bounds, "env": arg.get_env().map(|e| e.to_string_lossy().into_owned()),
        "conflicts_with": conflicts.of(arg),
        "requires": resolve_arg_ids(cmd, arg, crate::cli::bounds::required_args(cmd_path, arg.get_id().as_str())),
        "help": styled(arg.get_help()),
    });
    let req_any =
        resolve_arg_ids(cmd, arg, crate::cli::bounds::required_any_args(cmd_path, arg.get_id().as_str()));
    if !req_any.is_empty() {
        result["requires_any"] = json!(req_any);
    }
    // Clap exposes the unconditional default but not the predicate in default_value_if.
    if cmd_path == "folo val" && arg.get_id() == "batch" {
        result["when_present"] = json!({
            "--auto-size": { "default": "1", "bounds": crate::cli::bounds::NumericBounds::int_range(1, 1).to_json() },
        });
    } else if cmd_path == "folo weights soup" && arg.get_id() == "imgsz" {
        result["when_present"] =
            json!({ "--recalibrate-data": { "bounds": crate::cli::bounds::RECAL_IMGSZ.to_json() } });
    } else if cmd_path == "folo weights condense" && arg.get_id() == "sparse_k" {
        result["when_present"] = json!({
            "--sparse-layers>=1": { "bounds": crate::cli::bounds::CONDENSE_SPARSE_K_ACTIVE.to_json() },
        });
    } else if cmd_path == "folo weights condense" && arg.get_id() == "sparse_layers" {
        result["when_present"] = json!({
            "--sparse-k=0": { "bounds": crate::cli::bounds::NumericBounds::int_range(0, 0).to_json() },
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
    let conflicts = Conflicts::new(cmd);
    let args: Vec<Value> = cmd
        .get_arguments()
        .filter(|a| !a.is_hide_set() && !root_globals.contains(a.get_id().as_str()))
        .map(|a| describe_arg(&conflicts, &cmd_path, a))
        .collect();
    let subs: Vec<Value> = cmd
        .get_subcommands()
        .filter(|c| !c.is_hide_set())
        .map(|c| describe_command(c, &path, root_globals))
        .collect();
    json!({ "name": cmd.get_name(), "aliases": aliases, "path": cmd_path, "about": styled(cmd.get_about()), "groups": groups, "args": args, "subcommands": subs })
}

fn root_globals(root: &Command) -> BTreeSet<&str> {
    root.get_arguments().filter(|a| a.is_global_set()).map(|a| a.get_id().as_str()).collect()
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
    let globals = root_globals(root);
    let (mut cmd, mut names) = (root, vec![root.get_name()]);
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
    Ok(describe_command(cmd, &names, &globals))
}

fn architectures() -> Vec<Value> {
    type ScaleLookup = fn(&str) -> Option<(f64, f64, u32)>;
    const FAMILIES: [(&str, ScaleLookup); 2] =
        [("folo", folo_nn::io::scale_row), ("folo2", folo_nn::io::scale_row_v2)];
    FAMILIES
        .into_iter()
        .flat_map(|(family, lookup)| {
            ["n", "s", "m", "l", "x"].into_iter().filter_map(move |scale| {
                let (depth, width, max_channels) = lookup(scale)?;
                Some(json!({
                    "arch": format!("{family}-{scale}"), "family": family, "scale": scale,
                    "depth": depth, "width": width, "max_channels": max_channels,
                }))
            })
        })
        .collect()
}

fn describe_all(root: &Command) -> Value {
    let rg = root_globals(root);
    let conflicts = Conflicts::new(root);
    let globals: Vec<Value> = root
        .get_arguments()
        .filter(|a| a.is_global_set())
        .map(|a| describe_arg(&conflicts, root.get_name(), a))
        .collect();
    let commands: Vec<Value> = root
        .get_subcommands()
        .filter(|c| !c.is_hide_set())
        .map(|c| describe_command(c, &[root.get_name()], &rg))
        .collect();
    let mut out = json!({
        "name": root.get_name(), "version": env!("CARGO_PKG_VERSION"), "about": styled(root.get_about()),
        "architectures": architectures(), "global_args": globals,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conflicts_come_from_both_sides_and_exclusive_groups() {
        let flag = |name: &'static str| Arg::new(name).long(name).action(ArgAction::SetTrue);
        let cmd = Command::new("t")
            .args([
                flag("a").conflicts_with_all(["c", "hidden"]),
                flag("b"),
                flag("c"),
                flag("d"),
                flag("free"),
                flag("hidden").hide(true),
            ])
            .group(ArgGroup::new("one_of").args(["b", "c"]))
            .group(ArgGroup::new("any_of").args(["c", "d"]).multiple(true));
        let conflicts = Conflicts::new(&cmd);
        let of = |id: &str| conflicts.of(cmd.get_arguments().find(|a| a.get_id() == id).unwrap());
        assert_eq!(of("a"), ["--c"]);
        assert_eq!(of("b"), ["--c"]);
        assert_eq!(of("c"), ["--a", "--b"]);
        assert_eq!(of("d"), [""; 0]);
        assert_eq!(of("free"), [""; 0]);
    }
}
