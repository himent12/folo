//! The tools' input and output schemas: generated from the Rust types with schemars, then shrunk for
//! `tools/list` (docs/MCP.md "Schemas"). Callers memoize the resulting `JsonObject` in `OnceLock`.

use rmcp::handler::server::common::{schema_for_input, schema_for_output};
use rmcp::model::JsonObject;
use schemars::JsonSchema;
use serde_json::{Value, json};

use crate::types::*;

pub(super) fn input<T: JsonSchema + 'static>() -> JsonObject {
    let mut s = (*schema_for_input::<T>().expect("tool inputs are objects")).clone();
    compact(&mut s, false);
    close_objects(&mut s);
    s.entry("additionalProperties").or_insert(Value::Bool(false)); // `{}` has no `properties`
    s
}

/// Removes empty defaults and unwraps nullable optional types (`["T", "null"]` or `anyOf: [T, {type: "null"}]`).
fn simplify_optional_prop(p: &mut JsonObject) {
    let empty = |v: &Value| match v {
        Value::Null | Value::Bool(false) => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    };
    if p.get("default").is_some_and(empty) {
        p.remove("default");
    }
    if let Some(Value::Array(types)) = p.get("type")
        && let [t, Value::String(null)] = &types[..]
        && null == "null"
    {
        let t = t.clone();
        p.insert("type".into(), t);
    }
    if let Some(Value::Array(any)) = p.get("anyOf")
        && let [t, n] = &any[..]
        && n == &json!({ "type": "null" })
        && let Some(t) = t.as_object()
    {
        let t = t.clone();
        p.remove("anyOf");
        p.extend(t);
    }
}

/// [`input`] of a labeling tool, shrunk further: a `oneOf` of string constants becomes an `enum`, the `$defs`
/// lose their descriptions (the field's own description says what the values mean), as output schemas do, empty
/// defaults (`null`, `false`, `""`, `[]`, `{}`) and `null` in the types of optional fields go (a field that is
/// not `required` is left out; `null` is still accepted), and `job_id` / `image_id` lose their descriptions.
pub(super) fn terse_input<T: JsonSchema + 'static>() -> JsonObject {
    let mut s = input::<T>();
    s.remove("description");
    s.remove("title");
    if let Some(Value::Object(defs)) = s.get_mut("$defs") {
        for d in defs.values_mut().filter_map(Value::as_object_mut) {
            d.remove("description");
            const_enum(d);
        }
    }
    if let Some(Value::Object(props)) = s.get_mut("properties") {
        for (name, p) in props.iter_mut() {
            let Some(p) = p.as_object_mut() else { continue };
            if name == "job_id" || name == "image_id" {
                p.remove("description");
            }
            simplify_optional_prop(p);
        }
    }
    s
}

/// [`output`] of a labeling tool, without descriptions or `required` lists: docs/MCP.md documents the fields,
/// whose names say what they are, and a result always has them all (`null` when absent).
pub(super) fn terse_output<T: JsonSchema + 'static>() -> JsonObject {
    fn strip(v: &mut Value) {
        match v {
            Value::Object(o) => {
                o.remove("description");
                o.remove("title");
                o.remove("required");
                for (k, child) in o.iter_mut() {
                    if !matches!(k.as_str(), "enum" | "const" | "examples") {
                        strip(child);
                    }
                }
            }
            Value::Array(a) => a.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut v = Value::Object(output::<T>());
    strip(&mut v);
    let Value::Object(s) = v else { unreachable!("an object stays an object") };
    s
}

/// Writes a `oneOf` of string constants (a Rust enum with documented variants) as an `enum`.
fn const_enum(o: &mut JsonObject) {
    let consts: Option<Vec<Value>> = o
        .get("oneOf")
        .and_then(Value::as_array)
        .and_then(|a| a.iter().map(|b| b.get("const").filter(|c| c.is_string()).cloned()).collect());
    if let Some(values) = consts {
        o.remove("oneOf");
        o.insert("type".into(), json!("string"));
        o.insert("enum".into(), Value::Array(values));
    }
}

/// Marks every object schema with `properties` (the root and the `$defs`) `additionalProperties: false`: tools
/// reject arguments they do not know ([`unknown_argument`]) instead of silently ignoring a typo.
///
/// [`unknown_argument`]: super::arguments::unknown_argument
fn close_objects(s: &mut JsonObject) {
    if s.contains_key("properties") && !s.contains_key("additionalProperties") {
        s.insert("additionalProperties".into(), Value::Bool(false));
    }
    for v in s.values_mut() {
        match v {
            Value::Object(o) => close_objects(o),
            Value::Array(a) => a.iter_mut().filter_map(Value::as_object_mut).for_each(close_objects),
            _ => {}
        }
    }
}

/// `train`'s input: TrainConfig plus `resume_run_id`, where `dataset_id` is required unless `resume_run_id` is
/// given (a resume may leave every other field out). `name` says the server's limit (`maxLength`).
pub(super) fn train_input() -> JsonObject {
    let mut s = input::<TrainArgs>();
    if let Some(Value::Object(arch_def)) = s.get_mut("$defs").and_then(|d| d.get_mut("Arch")) {
        arch_def.remove("oneOf");
        arch_def.insert("type".into(), json!("string"));
        arch_def.insert(
            "enum".into(),
            json!([
                "folo-n", "folo-s", "folo-m", "folo-l", "folo-x", "folo2-n", "folo2-s", "folo2-m", "folo2-l",
                "folo2-x"
            ]),
        );
    }
    if let Some(Value::Object(name)) = s.get_mut("properties").and_then(|p| p.get_mut("name")) {
        name.insert("maxLength".into(), json!(folo_server::store::MAX_RUN_NAME_CHARS));
    }
    if let Some(Value::Object(batch)) = s.get_mut("properties").and_then(|p| p.get_mut("batch")) {
        let desc = batch.get("description").cloned();
        batch.clear();
        if let Some(d) = desc {
            batch.insert("description".into(), d);
        }
        batch.insert("default".into(), json!(16));
        batch.insert(
            "anyOf".into(),
            json!([
                { "type": "integer", "minimum": 1, "maximum": 1024 },
                { "type": "string", "const": "auto" }
            ]),
        );
    }
    if let Some(Value::Array(required)) = s.get_mut("required") {
        required.retain(|r| r != "dataset_id");
        if required.is_empty() {
            s.remove("required");
        }
    }
    let resume =
        json!({ "required": ["resume_run_id"], "properties": { "resume_run_id": { "type": "string" } } });
    s.insert("anyOf".into(), json!([{ "required": ["dataset_id"] }, resume]));
    s
}

/// `create_benchmark`'s input: enforces mutually exclusive source selection (`dataset_id` | `label_job_id` |
/// `generated`), forbids `split` outside `dataset_id`, and bounds `generated.classes` to 1..=8 unique strings.
pub(super) fn create_benchmark_input() -> JsonObject {
    let mut s = terse_input::<CreateBenchmarkArgs>();
    if let Some(props) = s
        .get_mut("$defs")
        .and_then(|d| d.get_mut("GeneratedBenchSourceArgs"))
        .and_then(|g| g.get_mut("properties"))
        .and_then(Value::as_object_mut)
    {
        for p in props.values_mut().filter_map(Value::as_object_mut) {
            simplify_optional_prop(p);
        }
        if let Some(classes) = props.get_mut("classes").and_then(Value::as_object_mut) {
            classes.insert("minItems".into(), json!(1));
            classes.insert("maxItems".into(), json!(8));
            classes.insert("uniqueItems".into(), json!(true));
        }
    }
    s.insert(
        "oneOf".into(),
        json!([
            { "required": ["dataset_id"] },
            { "required": ["label_job_id"] },
            { "required": ["generated"] }
        ]),
    );
    s.insert("dependentRequired".into(), json!({ "split": ["dataset_id"] }));
    s
}

/// `world_synth`'s input: enforces exactly one operation branch (`env` + `name` synthetic generation vs
/// `path` folder registration) and rejects options belonging to the other branch.
pub(super) fn world_synth_input() -> JsonObject {
    let mut s = terse_input::<WorldSynthArgs>();
    s.insert(
        "oneOf".into(),
        json!([
            { "required": ["env", "name"], "not": { "required": ["path"] } },
            { "required": ["path"], "not": { "required": ["env"] } }
        ]),
    );
    s.insert(
        "dependentRequired".into(),
        json!({
            "format": ["path"],
            "episodes": ["env"],
            "steps": ["env"],
            "resolution": ["env"],
            "val_fraction": ["env"],
            "seed": ["env"]
        }),
    );
    s
}

/// `world_train`'s input: enforces exactly one operation branch (`dataset_id` start vs `stop_run_id` stop)
/// and binds training/wait options to `dataset_id`.
pub(super) fn world_train_input() -> JsonObject {
    let mut s = terse_input::<WorldTrainArgs>();
    s.insert("oneOf".into(), json!([{ "required": ["dataset_id"] }, { "required": ["stop_run_id"] }]));
    s.insert(
        "dependentRequired".into(),
        json!({
            "name": ["dataset_id"],
            "arch": ["dataset_id"],
            "epochs": ["dataset_id"],
            "batch": ["dataset_id"],
            "imgsz": ["dataset_id"],
            "width": ["dataset_id"],
            "height": ["dataset_id"],
            "context_frames": ["dataset_id"],
            "rollout_horizon": ["dataset_id"],
            "denoise_steps": ["dataset_id"],
            "solver": ["dataset_id"],
            "lr0": ["dataset_id"],
            "optimizer": ["dataset_id"],
            "device": ["dataset_id"],
            "amp": ["dataset_id"],
            "seed": ["dataset_id"],
            "predict_reward": ["dataset_id"],
            "predict_done": ["dataset_id"],
            "memory_channels": ["dataset_id"],
            "bptt_steps": ["dataset_id"],
            "self_forcing_prob": ["dataset_id"],
            "terminal_oversample": ["dataset_id"],
            "cache_ram": ["dataset_id"],
            "flip_augment": ["dataset_id"],
            "vae_id": ["dataset_id"],
            "compute": ["dataset_id"],
            "wait": ["dataset_id"],
            "wait_seconds": ["dataset_id"]
        }),
    );
    s
}

/// `world_session_open`'s input: enforces exactly one operation branch (`model_id` + `init` open vs
/// `run_id` + `init` checkpoint open vs `reset_session_id` reset vs `close_session_id` close) and
/// rejects branch-incompatible fields.
pub(super) fn world_session_open_input() -> JsonObject {
    let mut s = terse_input::<WorldSessionOpenArgs>();
    if let Some(ckpt) =
        s.get_mut("properties").and_then(|p| p.get_mut("checkpoint")).and_then(Value::as_object_mut)
    {
        ckpt.insert("enum".into(), json!(["best", "last"]));
    }
    s.insert(
        "oneOf".into(),
        json!([
            {
                "required": ["model_id", "init"],
                "not": {
                    "anyOf": [
                        { "required": ["run_id"] },
                        { "required": ["checkpoint"] },
                        { "required": ["reset_session_id"] },
                        { "required": ["close_session_id"] }
                    ]
                }
            },
            {
                "required": ["run_id", "init"],
                "not": {
                    "anyOf": [
                        { "required": ["model_id"] },
                        { "required": ["reset_session_id"] },
                        { "required": ["close_session_id"] }
                    ]
                }
            },
            {
                "required": ["reset_session_id"],
                "not": {
                    "anyOf": [
                        { "required": ["model_id"] },
                        { "required": ["run_id"] },
                        { "required": ["checkpoint"] },
                        { "required": ["close_session_id"] },
                        { "required": ["denoise_steps"] },
                        { "required": ["solver"] }
                    ]
                }
            },
            {
                "required": ["close_session_id"],
                "not": {
                    "anyOf": [
                        { "required": ["model_id"] },
                        { "required": ["run_id"] },
                        { "required": ["checkpoint"] },
                        { "required": ["reset_session_id"] },
                        { "required": ["init"] },
                        { "required": ["denoise_steps"] },
                        { "required": ["solver"] },
                        { "required": ["seed"] },
                        { "required": ["include_image"] }
                    ]
                }
            }
        ]),
    );
    s
}

pub(super) fn output<T: JsonSchema + 'static>() -> JsonObject {
    let mut s = (*schema_for_output::<T>()).clone();
    compact(&mut s, true);
    s
}

/// [`output`] of a shared `folo-api` type (`Run`, `Dataset`, ...): its fields lose their descriptions at the root
/// too, as they do in `$defs`; docs/API.md documents them.
pub(super) fn api_output<T: JsonSchema + 'static>() -> JsonObject {
    let mut s = output::<T>();
    if let Some(Value::Object(props)) = s.get_mut("properties") {
        for p in props.values_mut().filter_map(Value::as_object_mut) {
            p.remove("description");
        }
    }
    s
}

/// Shrinks a generated schema for `tools/list` (docs/MCP.md "Schemas"), keeping what validates. Everywhere: no
/// `$schema`, no numeric `format` (`uint32`, `float`: `integer` / `number` say enough), no `minimum: 0` from
/// unsigned types, and defaults without f32 noise. Output schemas also drop defaults and the descriptions inside
/// shared `$defs` types (the root's fields keep theirs; docs/API.md documents the shared types), and write a
/// `oneOf` of string constants as an `enum`.
fn compact(s: &mut JsonObject, output: bool) {
    /// `v` is a schema, or (`names`) a map from names to schemas (`properties`, `$defs`).
    fn walk(v: &mut Value, output: bool, in_defs: bool, names: bool) {
        match v {
            Value::Object(o) if names => o.values_mut().for_each(|c| walk(c, output, in_defs, false)),
            Value::Object(o) => {
                if o.get("format").and_then(Value::as_str).is_some()
                    && o.get("type") != Some(&json!("string"))
                {
                    o.remove("format");
                }
                // Also of an `Option` of one (`"type": ["integer", "null"]`).
                let integer = match o.get("type") {
                    Some(Value::String(t)) => t == "integer",
                    Some(Value::Array(ts)) => ts.contains(&json!("integer")),
                    _ => false,
                };
                if integer && o.get("minimum") == Some(&json!(0)) {
                    o.remove("minimum");
                }
                if output {
                    o.remove("default");
                    if in_defs {
                        o.remove("description");
                    }
                    const_enum(o);
                }
                for (k, child) in o.iter_mut() {
                    let defs = k == "$defs" || k == "definitions";
                    let names = defs || k == "properties" || k == "patternProperties";
                    // `default`, `enum` and `const` hold values, not schemas.
                    if !matches!(k.as_str(), "default" | "enum" | "const" | "examples") {
                        walk(child, output, in_defs || defs, names);
                    }
                }
            }
            Value::Array(a) => a.iter_mut().for_each(|c| walk(c, output, in_defs, false)),
            _ => {}
        }
    }
    s.remove("$schema");
    let mut v = Value::Object(std::mem::take(s));
    walk(&mut v, output, false, false);
    folo_api::json::clean_floats(&mut v);
    if let Value::Object(o) = v {
        *s = o;
    }
}
