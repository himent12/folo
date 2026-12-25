//! `folo://` resources (docs/MCP.md "Resources"): URIs, listings, templates, and JSON snapshots.

use std::fmt;

use folo_client::encode;
use folo_server::Store;
use folo_server::store::{MetricsQuery, RunOptions, parse_arch_override};
use rmcp::model::{Resource, ResourceTemplate};
use serde_json::{Value, json};

use crate::errors::Error;

/// `resources/list` page size.
pub const PAGE: usize = 100;
/// Long side of `folo://datasets/{id}/images/{image_id}` without `?size`.
pub const DEFAULT_IMAGE_SIZE: u32 = 512;
/// `?size` range of an image resource.
pub const IMAGE_SIZES: std::ops::RangeInclusive<u32> = 16..=2048;
/// Cell size of `folo://runs/{id}/samples/{epoch}` without `?tile`.
pub const DEFAULT_TILE: u32 = 160;
/// `?tile` range of a sample grid.
pub const TILES: std::ops::RangeInclusive<u32> = 64..=512;
/// The `TrainConfig` fields an estimate URI takes.
pub const ESTIMATE_PARAMS: [&str; 6] = ["arch", "epochs", "batch", "imgsz", "device", "amp"];

const DOCS: &[(&str, &str)] = &[
    ("ARCHITECTURE", include_str!("../../../docs/ARCHITECTURE.md")),
    ("API", include_str!("../../../docs/API.md")),
    ("CLI", include_str!("../../../docs/CLI.md")),
    ("MODEL", include_str!("../../../docs/MODEL.md")),
    ("FORMAT", include_str!("../../../docs/FORMAT.md")),
    ("METRICS", include_str!("../../../docs/METRICS.md")),
    ("MCP", include_str!("../../../docs/MCP.md")),
    ("AGENT_COOKBOOK", include_str!("../../../docs/AGENT_COOKBOOK.md")),
];

/// The size an image resource is read at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageSize {
    /// The original file (`?size=original`).
    Original,
    /// A JPEG whose long side is at most this (`?size=<px>`, clamped to [`IMAGE_SIZES`]).
    Max(u32),
}

impl Default for ImageSize {
    fn default() -> Self {
        ImageSize::Max(DEFAULT_IMAGE_SIZE)
    }
}

impl ImageSize {
    /// The `thumb` argument of [`Store::image`].
    pub fn thumb(self) -> Option<u32> {
        match self {
            ImageSize::Original => None,
            ImageSize::Max(px) => Some(px),
        }
    }
}

/// A parsed `folo://` URI. Ids are percent-decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FoloUri {
    Dataset(String),
    Image(String, String, ImageSize),
    Run(String),
    Metrics(String),
    Epochs(String),
    Samples(String, u32, u32),
    Predictions(String),
    Doc(String),
    Throughput,
    Estimate(String, Vec<(String, String)>),
    WorldEnvs,
    WorldDatasets,
    WorldRuns,
    WorldRun(String),
    WorldModels,
    WorldSessionFrame(String, String),
}

fn decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        if b[i] == b'%' {
            let hex = std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    let s = String::from_utf8(out).ok()?;
    (!s.is_empty()).then_some(s)
}

impl FoloUri {
    /// Parses a `folo://` URI; returns `None` for any unrecognized form or query parameter.
    pub fn parse(uri: &str) -> Option<FoloUri> {
        let rest = uri.strip_prefix("folo://")?;
        let (path, query) = rest.split_once('?').map_or((rest, None), |(p, q)| (p, Some(q)));
        let param = |key: &str| match query {
            None => Some(None),
            Some(q) => match q.split_once('=') {
                Some((k, v)) if k == key && !v.is_empty() && !v.contains('&') => Some(Some(v)),
                _ => None,
            },
        };
        let parts: Vec<&str> = path.split('/').collect();
        if let ["estimate", id] = parts.as_slice() {
            let mut fields = Vec::new();
            for kv in query.unwrap_or("").split('&').filter(|kv| !kv.is_empty()) {
                let (k, v) = kv.split_once('=')?;
                if !ESTIMATE_PARAMS.contains(&k) || fields.iter().any(|(f, _)| f == k) {
                    return None;
                }
                fields.push((k.to_string(), decode(v)?));
            }
            return Some(FoloUri::Estimate(decode(id)?, fields));
        }
        Some(match parts.as_slice() {
            ["datasets", id, "images", image] => {
                let size = match param("size")? {
                    None => ImageSize::default(),
                    Some("original") => ImageSize::Original,
                    Some(px) => ImageSize::Max(
                        px.parse::<u32>().ok()?.clamp(*IMAGE_SIZES.start(), *IMAGE_SIZES.end()),
                    ),
                };
                FoloUri::Image(decode(id)?, decode(image)?, size)
            }
            ["runs", id, "samples", epoch] => {
                let tile = match param("tile")? {
                    None => DEFAULT_TILE,
                    Some(px) => px.parse::<u32>().ok()?.clamp(*TILES.start(), *TILES.end()),
                };
                FoloUri::Samples(decode(id)?, epoch.parse().ok()?, tile)
            }
            _ if query.is_some() => return None,
            ["datasets", id] => FoloUri::Dataset(decode(id)?),
            ["runs", id] => FoloUri::Run(decode(id)?),
            ["runs", id, "metrics"] => FoloUri::Metrics(decode(id)?),
            ["runs", id, "epochs"] => FoloUri::Epochs(decode(id)?),
            ["predictions", id] => FoloUri::Predictions(decode(id)?),
            ["docs", name] => {
                let name = decode(name)?;
                is_valid_doc_name(&name).then_some(FoloUri::Doc(name))?
            }
            ["system", "throughput"] => FoloUri::Throughput,
            ["world", "envs"] => FoloUri::WorldEnvs,
            ["world", "datasets"] => FoloUri::WorldDatasets,
            ["world", "runs"] => FoloUri::WorldRuns,
            ["world", "runs", id] => FoloUri::WorldRun(decode(id)?),
            ["world", "models"] => FoloUri::WorldModels,
            ["world", "sessions", id, "frame", key] => FoloUri::WorldSessionFrame(decode(id)?, decode(key)?),
            _ => return None,
        })
    }

    /// Run snapshots and metric (or epoch) histories can be subscribed to.
    pub fn subscribable(&self) -> bool {
        matches!(self, FoloUri::Run(_) | FoloUri::Metrics(_) | FoloUri::Epochs(_))
    }
}

impl fmt::Display for FoloUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FoloUri::Dataset(id) => write!(f, "folo://datasets/{}", encode(id)),
            FoloUri::Image(id, image, size) => {
                write!(f, "folo://datasets/{}/images/{}", encode(id), encode(image))?;
                match size {
                    s if *s == ImageSize::default() => Ok(()),
                    ImageSize::Original => write!(f, "?size=original"),
                    ImageSize::Max(px) => write!(f, "?size={px}"),
                }
            }
            FoloUri::Run(id) => write!(f, "folo://runs/{}", encode(id)),
            FoloUri::Metrics(id) => write!(f, "folo://runs/{}/metrics", encode(id)),
            FoloUri::Epochs(id) => write!(f, "folo://runs/{}/epochs", encode(id)),
            FoloUri::Samples(id, e, tile) => {
                write!(f, "folo://runs/{}/samples/{e}", encode(id))?;
                if *tile != DEFAULT_TILE { write!(f, "?tile={tile}") } else { Ok(()) }
            }
            FoloUri::Predictions(id) => write!(f, "folo://predictions/{}", encode(id)),
            FoloUri::Doc(name) => write!(f, "folo://docs/{}", encode(name)),
            FoloUri::Throughput => write!(f, "folo://system/throughput"),
            FoloUri::Estimate(id, fields) => {
                write!(f, "folo://estimate/{}", encode(id))?;
                for (i, (k, v)) in fields.iter().enumerate() {
                    write!(f, "{}{k}={}", if i == 0 { '?' } else { '&' }, encode(v))?;
                }
                Ok(())
            }
            FoloUri::WorldEnvs => write!(f, "folo://world/envs"),
            FoloUri::WorldDatasets => write!(f, "folo://world/datasets"),
            FoloUri::WorldRuns => write!(f, "folo://world/runs"),
            FoloUri::WorldRun(id) => write!(f, "folo://world/runs/{}", encode(id)),
            FoloUri::WorldModels => write!(f, "folo://world/models"),
            FoloUri::WorldSessionFrame(id, key) => {
                write!(f, "folo://world/sessions/{}/frame/{}", encode(id), encode(key))
            }
        }
    }
}

fn is_valid_doc_name(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Allowlisted repository doc names served at `folo://docs/{name}`.
pub fn doc_names() -> impl Iterator<Item = &'static str> {
    DOCS.iter().map(|(n, _)| *n)
}

/// Embedded allowlisted repository doc by name; never touches the filesystem.
pub fn doc(name: &str) -> Option<&'static str> {
    is_valid_doc_name(name).then(|| DOCS.iter().find(|(n, _)| *n == name).map(|(_, t)| *t)).flatten()
}

fn doc_names_description() -> String {
    let names: Vec<&str> = doc_names().collect();
    match names.as_slice() {
        [] => String::new(),
        [only] => format!("{only}."),
        [init @ .., last] => format!("{} or {last}.", init.join(", ")),
    }
}

fn json_res(uri: FoloUri, name: impl Into<String>, desc: impl Into<String>) -> Resource {
    Resource::new(uri.to_string(), name).with_description(desc).with_mime_type("application/json")
}

/// Every concrete resource: datasets (filtered by `keep`), runs + metrics + epochs, throughput, and docs.
pub fn list(store: &dyn Store, keep: &dyn Fn(&str) -> bool) -> Result<Vec<Resource>, Error> {
    let mut out = Vec::new();
    for d in store.list_datasets()?.into_iter().filter(|d| keep(&d.id)) {
        out.push(json_res(
            FoloUri::Dataset(d.id.clone()),
            format!("dataset {}", d.name),
            format!("{} with stats; {} classes", d.id, d.classes.len()),
        ));
    }
    for r in store.list_runs()? {
        out.push(json_res(
            FoloUri::Run(r.id.clone()),
            format!("run {}", r.name),
            format!("{}: status and progress (subscribable)", r.id),
        ));
        out.push(json_res(
            FoloUri::Metrics(r.id.clone()),
            format!("metrics of {}", r.name),
            format!("{}: full step and epoch history (subscribable)", r.id),
        ));
        out.push(json_res(
            FoloUri::Epochs(r.id.clone()),
            format!("epochs of {}", r.name),
            format!("{}: epoch history only, no steps (subscribable)", r.id),
        ));
    }
    out.push(json_res(
        FoloUri::Throughput,
        "throughput",
        "measured training and inference speed on this server, with docs/BENCHMARKS.md reference rows",
    ));
    if let Ok(worlds) = store.worlds() {
        out.push(json_res(
            FoloUri::WorldEnvs,
            "world envs",
            "built-in world simulation environments (arena, breakout, drive)",
        ));
        out.push(json_res(FoloUri::WorldDatasets, "world datasets", "registered world episode datasets"));
        out.push(json_res(FoloUri::WorldRuns, "world runs", "world model training runs"));
        out.push(json_res(FoloUri::WorldModels, "world models", "trained world models"));
        if let Ok(runs) = worlds.list_runs() {
            for r in runs {
                out.push(json_res(
                    FoloUri::WorldRun(r.id.clone()),
                    format!("world run {}", r.name),
                    format!("{}: world run status and metrics", r.id),
                ));
            }
        }
    }
    for (name, text) in DOCS {
        out.push(
            Resource::new(FoloUri::Doc((*name).to_string()).to_string(), format!("docs/{name}.md"))
                .with_description(format!("the FOLO {name} documentation"))
                .with_mime_type("text/markdown")
                .with_size(text.len() as u64),
        );
    }
    Ok(out)
}

/// The resource templates.
pub fn templates() -> Vec<ResourceTemplate> {
    let docs_desc = doc_names_description();
    [
        ("folo://datasets/{id}", "dataset", "A dataset with statistics.", "application/json"),
        (
            "folo://datasets/{id}/images/{image_id}{?size}",
            "dataset image",
            "The image as a JPEG whose long side is at most 512 px (`?size=16..2048`), or the original file \
             (`?size=original`, JPEG / PNG), for looking at it.",
            "image/jpeg",
        ),
        (
            "folo://runs/{id}",
            "run",
            "{ run, last_step, last_epoch, revision }; subscribable (at most one update per second).",
            "application/json",
        ),
        ("folo://runs/{id}/metrics", "run metrics", "Full step and epoch history; subscribable.", "application/json"),
        (
            "folo://runs/{id}/epochs",
            "run epochs",
            "{ epochs, last_step }: the epoch history without per-step records (about 1 KB per epoch); subscribable.",
            "application/json",
        ),
        (
            "folo://runs/{id}/samples/{epoch}{?tile}",
            "validation samples",
            "Validation samples of an epoch as an annotated JPEG grid (truth white, predictions in class colours), \
             4 cells of 160 px per row (`?tile=64..512`).",
            "image/jpeg",
        ),
        ("folo://predictions/{batch_id}", "batch predictions", "Per-image boxes of a predict_batch call.", "application/json"),
        (
            "folo://system/throughput",
            "throughput",
            "The GET /api/system/throughput table: training img/s per (device, arch, imgsz, batch, amp) and predict \
             latency, each row `measured` on this server or a docs/BENCHMARKS.md `reference`.",
            "application/json",
        ),
        (
            "folo://estimate/{dataset_id}{?arch,epochs,batch,imgsz,device,amp}",
            "run estimate",
            "How long a training run would take (POST /api/runs/estimate; TrainConfig defaults for what is left \
             out): est_epoch_s, est_total_s with a range, est_peak_vram_bytes, source and confidence.",
            "application/json",
        ),
        ("folo://docs/{name}", "docs", docs_desc.as_str(), "text/markdown"),
        (
            "folo://world/envs",
            "world envs",
            "Built-in simulation environments (arena, breakout, drive) and their action spaces.",
            "application/json",
        ),
        ("folo://world/datasets", "world datasets", "Registered world episode datasets.", "application/json"),
        ("folo://world/runs", "world runs", "World model training runs.", "application/json"),
        (
            "folo://world/runs/{id}",
            "world run",
            "{ run, metrics, metrics_total, metrics_truncated }: one world training run with its tail-capped step and epoch history.",
            "application/json",
        ),
        ("folo://world/models", "world models", "Trained world models.", "application/json"),
        (
            "folo://world/sessions/{id}/frame/{key}",
            "world session frame",
            "Cached PNG frame produced by an interactive world session (open, step, reset, or rollout).",
            "image/png",
        ),
    ]
    .into_iter()
    .map(|(uri, name, desc, mime)| ResourceTemplate::new(uri, name).with_description(desc).with_mime_type(mime))
    .collect()
}

/// Builds a `(TrainConfig, RunOptions)` pair from `folo://estimate/{dataset_id}?...` query pairs,
/// preserving `folo2-*` architecture overrides in [`RunOptions::arch`].
pub fn estimate_config(
    dataset_id: &str,
    fields: &[(String, String)],
) -> Result<(folo_api::TrainConfig, RunOptions), Error> {
    let mut o = serde_json::Map::new();
    let mut arch_override = None;
    o.insert("dataset_id".into(), json!(dataset_id));
    for (k, v) in fields {
        if k == "arch" {
            let (api_arch, ov) = parse_arch_override(v).map_err(|e| {
                crate::errors::invalid_arguments(format!("invalid estimate query: {}", e.body.message))
            })?;
            o.insert(k.clone(), json!(api_arch.as_str()));
            arch_override = ov;
            continue;
        }
        let value = match k.as_str() {
            "epochs" | "batch" | "imgsz" => v.parse::<u32>().map(|n| json!(n)).ok(),
            "amp" => v.parse::<bool>().map(|b| json!(b)).ok(),
            _ => Some(json!(v)),
        }
        .ok_or_else(|| crate::errors::invalid_arguments(format!("{k}: `{v}` is not a valid value")))?;
        o.insert(k.clone(), value);
    }
    let cfg = serde_json::from_value(Value::Object(o))
        .map_err(|e| crate::errors::invalid_arguments(format!("invalid estimate query: {e}")))?;
    Ok((cfg, RunOptions { arch: arch_override, ..Default::default() }))
}

/// `{ run, last_step, last_epoch }` of `folo://runs/{id}` (caller adds `revision`).
pub fn run_snapshot(store: &dyn Store, id: &str) -> Result<Value, Error> {
    let run = store.get_run(id)?;
    let m = store.run_metrics(id, &MetricsQuery::every(u64::MAX))?;
    Ok(json!({ "run": run, "last_step": m.steps.last(), "last_epoch": m.epochs.last() }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uris_and_docs_allowlist_roundtrip_and_reject_invalid() {
        for u in [
            FoloUri::Dataset("ds_1".into()),
            FoloUri::Image("ds_1".into(), "train/0 1".into(), ImageSize::default()),
            FoloUri::Image("ds_1".into(), "a".into(), ImageSize::Original),
            FoloUri::Image("ds_1".into(), "a".into(), ImageSize::Max(64)),
            FoloUri::Run("run_1".into()),
            FoloUri::Metrics("run_1".into()),
            FoloUri::Epochs("run_1".into()),
            FoloUri::Samples("run_1".into(), 3, DEFAULT_TILE),
            FoloUri::Samples("run_1".into(), 3, 256),
            FoloUri::Predictions("pb_1".into()),
            FoloUri::Doc("API".into()),
            FoloUri::Throughput,
            FoloUri::Estimate("ds_1".into(), vec![]),
            FoloUri::Estimate(
                "ds 1".into(),
                vec![("arch".into(), "folo-s".into()), ("amp".into(), "true".into())],
            ),
            FoloUri::Estimate("ds_1".into(), vec![("arch".into(), "folo2-s".into())]),
            FoloUri::WorldEnvs,
            FoloUri::WorldDatasets,
            FoloUri::WorldRuns,
            FoloUri::WorldRun("wrun_1".into()),
            FoloUri::WorldModels,
            FoloUri::WorldSessionFrame("ws_1".into(), "3".into()),
        ] {
            assert_eq!(FoloUri::parse(&u.to_string()), Some(u));
        }
        let img = |q: &str| FoloUri::parse(&format!("folo://datasets/d/images/i{q}"));
        assert_eq!(img(""), Some(FoloUri::Image("d".into(), "i".into(), ImageSize::Max(512))));
        assert_eq!(img("?size=9999"), Some(FoloUri::Image("d".into(), "i".into(), ImageSize::Max(2048))));
        assert_eq!(img("?size=original"), Some(FoloUri::Image("d".into(), "i".into(), ImageSize::Original)));
        assert_eq!(
            FoloUri::parse("folo://runs/r/samples/2?tile=8"),
            Some(FoloUri::Samples("r".into(), 2, 64))
        );
        assert_eq!(
            FoloUri::parse("folo://estimate/ds_1?epochs=50&device=gpu%3A0"),
            Some(FoloUri::Estimate(
                "ds_1".into(),
                vec![("epochs".into(), "50".into()), ("device".into(), "gpu:0".into())]
            ))
        );
        for bad in [
            "folo://datasets/d/images/i?size=",
            "folo://datasets/d/images/i?size=big",
            "folo://datasets/d/images/i?thumb=64",
            "folo://datasets/d/images/i?size=64&x=1",
            "folo://datasets/d/images/i?",
            "folo://runs/x/samples/nope",
            "folo://runs/r?tile=8",
            "folo://nothing",
            "file:///etc/passwd",
            "folo://estimate/ds_1?lr0=0.1",
            "folo://estimate/ds_1?epochs=1&epochs=2",
            "folo://estimate/ds_1?epochs",
            "folo://estimate/ds_1?arch=",
            "folo://docs/..",
            "folo://docs/.",
            "folo://docs/..%2FAGENTS",
            "folo://docs/..%2F..%2FCargo.toml",
            "folo://docs/..%5CCargo.toml",
            "folo://docs/API%2F..",
            "folo://docs/API%00",
            "folo://docs/a/b",
            "folo://docs/API.md",
            "folo://docs/API?raw=1",
        ] {
            assert_eq!(FoloUri::parse(bad), None, "{bad}");
        }

        let (c, opts) =
            estimate_config("ds_1", &[("epochs".into(), "5".into()), ("amp".into(), "true".into())]).unwrap();
        assert_eq!((c.dataset_id.as_str(), c.epochs, c.amp, c.batch, opts.arch), ("ds_1", 5, true, 16, None));
        let (c2, opts2) =
            estimate_config("ds_1", &[("arch".into(), "folo2-s".into()), ("epochs".into(), "2".into())])
                .unwrap();
        assert_eq!((c2.arch, c2.epochs, opts2.arch.as_deref()), (folo_api::Arch::S, 2, Some("folo2-s")));
        assert!(estimate_config("ds_1", &[("epochs".into(), "many".into())]).is_err());
        assert!(estimate_config("ds_1", &[("arch".into(), "folo-q".into())]).is_err());
        assert!(estimate_config("ds_1", &[("arch".into(), "folo2-q".into())]).is_err());

        let desc = templates()
            .into_iter()
            .find(|t| t.uri_template == "folo://docs/{name}")
            .unwrap()
            .description
            .unwrap_or_default();
        for name in doc_names() {
            assert!(doc(name).is_some_and(|t| !t.is_empty()) && desc.contains(name), "{name}");
            assert_eq!(FoloUri::parse(&format!("folo://docs/{name}")), Some(FoloUri::Doc(name.into())));
        }
        assert!(doc("MCP").unwrap().contains("folo mcp") && doc("AGENT_COOKBOOK").is_some());
        assert_eq!(FoloUri::parse("folo://docs/NO_SUCH_DOC"), Some(FoloUri::Doc("NO_SUCH_DOC".into())));
        for bad in ["NO_SUCH_DOC", "..", ".", "../Cargo.toml", "..\\Cargo.toml", "API.md", "API\0", "a/b", ""]
        {
            assert_eq!(doc(bad), None, "{bad:?}");
        }
    }
}
