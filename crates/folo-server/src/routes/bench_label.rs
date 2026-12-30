//! `/api/label` and `/api/bench`: agent labeling jobs and vision benchmarks with live SSE streams.

use std::convert::Infallible;
use std::sync::Arc;

use axum::Router;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use folo_api::{
    BenchEntry, BenchEntryImagePage, BenchEntryList, BenchList, BenchLoopList, BenchPredictions, CreateBench,
    CreateLabelJob, DesignBench, ImportLabelImages, LabelAgentList, LabelDatasetRequest, LabelEvent,
    LabelImageStatus, LabelJobList, ReviewLabelImages, RunLogs, StartBenchEntry, StartBenchLoop,
    StartLabeling, UpdateBench, UpdateLabelImage, UpdateLabelJob, UploadImageMeta,
};
use folo_bench::Condition;
use futures_util::Stream;
use serde::Deserialize;
use tokio::sync::broadcast;

use crate::AppState;
use crate::bench::{Benches, CreateGeneratedBench};
use crate::error::{ApiJson, ApiPath, ApiQuery, Error, Result};
use crate::label::Labeler;
use crate::store::{SseFrame, Store};

use super::{
    DEFAULT_LOG_LINES, LogsParams, MAX_LOG_LINES, MAX_UPLOAD_BYTES, Path1, Path2, St, bad_query, blocking,
    clamp_limit, clamp_thumb, created, deserialize_err, field_err, invalid_body, is_multipart, json,
    resync_sse_frames, serve_image, sse_response,
};

pub(super) fn routes() -> Router<AppState> {
    let e = "/bench/benchmarks/{id}/entries/{entry_id}";
    let l = "/bench/benchmarks/{id}/loops/{loop_id}";
    Router::new()
        .route("/label/agents", get(handler!(json | s | Ok(LabelAgentList { agents: s.labeler()?.agents() }))))
        .route(
            "/label/jobs",
            get(handler!(json | s | Ok(LabelJobList { jobs: s.labeler()?.list() })))
                .post(handler!(created |s, r: CreateLabelJob| s.labeler()?.create(r))),
        )
        .route(
            "/label/jobs/{id}",
            get(handler!(json | s, id | s.labeler()?.get(id)))
                .put(handler!(json |s, id, r: UpdateLabelJob| s.labeler()?.update(id, r)))
                .delete(handler!(no_content | s, id | s.labeler()?.delete(id))),
        )
        .route(
            "/label/jobs/{id}/images",
            get(label_images).post(add_label_images).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route(
            "/label/jobs/{id}/images/{image_id}",
            get(handler!(img |s, id, i, th| s.labeler()?.image(id, i, th)))
                .put(handler!(json |s, id, i, r: UpdateLabelImage| s.labeler()?.update_image(id, i, r)))
                .delete(handler!(no_content | s, id, i | s.labeler()?.delete_image(id, i))),
        )
        .route("/label/jobs/{id}/start", post(handler!(json |s, id, r: StartLabeling| s.labeler()?.start(id, r))))
        .route("/label/jobs/{id}/stop", post(handler!(json | s, id | s.labeler()?.stop(id))))
        .route("/label/jobs/{id}/review", post(handler!(json |s, id, r: ReviewLabelImages| s.labeler()?.review(id, &r))))
        .route("/label/jobs/{id}/events", get(label_events))
        .route(
            "/label/jobs/{id}/logs",
            get(handler!(json |s, id, ?p: LogsParams| Ok(RunLogs {
                lines: s.labeler()?.logs(id, p.limit.unwrap_or(DEFAULT_LOG_LINES).clamp(1, MAX_LOG_LINES))?,
                total: 0,
            }))),
        )
        .route("/label/jobs/{id}/dataset", post(handler!(created |s, id, r: LabelDatasetRequest| s.label_dataset(id, r))))
        .route("/label/jobs/{id}/dataset/preview", post(handler!(json |s, id, r: LabelDatasetRequest| s.labeler()?.preview_dataset(id, &r))))
        .route("/bench/catalog", get(handler!(json | s | Ok(s.benches()?.catalog()))))
        .route(
            "/bench/benchmarks",
            get(handler!(json | s | Ok(BenchList { benchmarks: s.benches()?.list() }))).post(create_bench),
        )
        .route(
            "/bench/benchmarks/{id}",
            get(handler!(json | s, id | s.benches()?.get(id)))
                .put(handler!(json |s, id, r: UpdateBench| s.benches()?.update(id, r)))
                .delete(handler!(no_content | s, id | s.benches()?.delete(id))),
        )
        .route("/bench/benchmarks/{id}/design", post(handler!(json |s, id, r: DesignBench| s.benches()?.design(s, id, r))))
        .route(
            "/bench/benchmarks/{id}/images",
            get(handler!(json |s, id, ?p: BenchImagesParams| {
                let variant = parse_variant(p.condition, p.severity)?;
                s.benches()?.images(id, p.offset, clamp_limit(p.limit), variant)
            })),
        )
        .route("/bench/benchmarks/{id}/images/{image_id}", get(bench_image))
        .route(
            "/bench/benchmarks/{id}/entries",
            get(handler!(json | s, id | Ok(BenchEntryList { entries: s.benches()?.entries(id)? })))
                .post(handler!(created |s, id, ?p: StartEntryParams, r: StartBenchEntry| s.benches()?.start_entry_with_id(s, id, r, p.entry_id)))
                .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route(
            e,
            get(handler!(json | s, id, eid | s.benches()?.entry(id, eid)))
                .delete(handler!(no_content | s, id, eid | s.benches()?.delete_entry(id, eid))),
        )
        .route(&format!("{e}/result"), get(handler!(json | s, id, eid | s.benches()?.result(id, eid))))
        .route(&format!("{e}/images"), get(handler!(json |s, id, eid, ?p: EntryImagesParams| entry_images(s, id, eid, p))))
        .route(&format!("{e}/stop"), post(handler!(json |s, id, eid, ?p: StopEntryParams| stop_entry(s, id, eid, p))))
        .route(
            &format!("{e}/predictions"),
            post(handler!(json |s, id, eid, r: BenchPredictions| s.benches()?.add_predictions(id, eid, r.predictions)))
                .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route(&format!("{e}/finish"), post(handler!(json | s, id, eid | s.benches()?.finish_open(id, eid))))
        .route(
            "/bench/benchmarks/{id}/loops",
            get(handler!(json | s, id | Ok(BenchLoopList { loops: s.benches()?.loops(id)? }))).post(start_loop),
        )
        .route(
            l,
            get(handler!(json | s, id, lid | s.benches()?.get_loop(id, lid)))
                .delete(handler!(no_content | s, id, lid | s.benches()?.delete_loop(id, lid))),
        )
        .route(&format!("{l}/stop"), post(handler!(json | s, id, lid | s.benches()?.stop_loop(id, lid))))
        .route("/bench/benchmarks/{id}/events", get(bench_events))
}

/// Maximum byte size of the multipart `meta` JSON field on `POST /api/label/jobs/{id}/images`.
const MAX_META_BYTES: usize = 4 * 1024 * 1024;
/// Maximum total proposed boxes permitted across all entries in one multipart `meta` upload.
const MAX_META_TOTAL_BOXES: usize = 50_000;

async fn add_label_images(State(st): St, ApiPath(id): Path1, req: Request) -> Result<Response> {
    let id = blocking(&st, move |s| s.labeler()?.get(&id).map(|_| id)).await?;
    if !is_multipart(&req) {
        let ApiJson(body) = ApiJson::<ImportLabelImages>::from_request(req, &st).await?;
        return json(&st, move |s| s.labeler()?.add_folder(&id, &body.path)).await;
    }
    let mut mp = Multipart::from_request(req, &st).await?;
    let mut uploads = Vec::new();
    let mut meta_bytes: Option<Vec<u8>> = None;
    while let Some(mut field) = mp.next_field().await.map_err(|e| Error::multipart("multipart", e))? {
        match field.name() {
            Some("image") => {
                let name = field.file_name().unwrap_or("image").to_string();
                let bytes = field.bytes().await.map_err(|e| Error::multipart("image", e))?.into();
                uploads.push(crate::label::Upload { name, bytes, boxes: None, provenance: None });
            }
            Some("meta") => {
                if meta_bytes.is_some() {
                    return Err(invalid_body("send at most one `meta` field"));
                }
                let mut buf = Vec::new();
                while let Some(chunk) = field.chunk().await.map_err(|e| Error::multipart("meta", e))? {
                    if buf.len().saturating_add(chunk.len()) > MAX_META_BYTES {
                        return Err(invalid_body(format!("meta exceeds the {MAX_META_BYTES}-byte limit")));
                    }
                    buf.extend_from_slice(&chunk);
                }
                meta_bytes = Some(buf);
            }
            _ => {}
        }
    }
    if uploads.is_empty() {
        return Err(field_err("image", "missing (send one `image` file part per image)"));
    }
    if let Some(raw_meta) = meta_bytes {
        let entries = tokio::task::spawn_blocking(move || parse_bounded_meta(&raw_meta))
            .await
            .map_err(|e| Error::internal(format!("meta parser task failed: {e}")))??;
        attach_upload_meta(&mut uploads, entries)?;
    }
    json(&st, move |s| s.labeler()?.add_uploads(&id, uploads)).await
}

/// Parses a JSON array of [`UploadImageMeta`] with streaming entry, per-image box, and total box
/// bounds so malformed or amplified payloads fail immediately before allocating unbounded structures.
fn parse_bounded_meta(bytes: &[u8]) -> Result<Vec<UploadImageMeta>> {
    use serde::de::{
        DeserializeSeed, Deserializer, Error as DeError, IgnoredAny, MapAccess, SeqAccess, Visitor,
    };

    struct BoundedBoxes<'a>(&'a mut usize);
    impl<'de> Visitor<'de> for BoundedBoxes<'_> {
        type Value = Vec<folo_api::BBox>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "a JSON array of at most {} boxes", crate::label::prompt::MAX_BOXES)
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error> {
            let cap = seq.size_hint().unwrap_or(0).min(crate::label::prompt::MAX_BOXES.min(*self.0));
            let mut out = Vec::with_capacity(cap);
            while let Some(b) = seq.next_element::<folo_api::BBox>()? {
                if out.len() >= crate::label::prompt::MAX_BOXES {
                    return Err(A::Error::custom(format!(
                        "an image takes at most {} boxes",
                        crate::label::prompt::MAX_BOXES
                    )));
                }
                if *self.0 == 0 {
                    return Err(A::Error::custom(format!(
                        "meta holds at most {MAX_META_TOTAL_BOXES} boxes in one upload"
                    )));
                }
                *self.0 -= 1;
                out.push(b);
            }
            Ok(out)
        }
    }

    struct OptBoxes<'a>(&'a mut usize);
    impl<'de> DeserializeSeed<'de> for OptBoxes<'_> {
        type Value = Option<Vec<folo_api::BBox>>;
        fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<Self::Value, D::Error> {
            de.deserialize_option(self)
        }
    }
    impl<'de> Visitor<'de> for OptBoxes<'_> {
        type Value = Option<Vec<folo_api::BBox>>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "null or a JSON array of boxes")
        }
        fn visit_none<E: DeError>(self) -> std::result::Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: DeError>(self) -> std::result::Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D: Deserializer<'de>>(self, de: D) -> std::result::Result<Self::Value, D::Error> {
            de.deserialize_seq(BoundedBoxes(self.0)).map(Some)
        }
        fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> std::result::Result<Self::Value, A::Error> {
            BoundedBoxes(self.0).visit_seq(seq).map(Some)
        }
    }

    struct EntrySeed<'a>(&'a mut usize);
    impl<'de> DeserializeSeed<'de> for EntrySeed<'_> {
        type Value = UploadImageMeta;
        fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<Self::Value, D::Error> {
            de.deserialize_map(self)
        }
    }
    impl<'de> Visitor<'de> for EntrySeed<'_> {
        type Value = UploadImageMeta;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an UploadImageMeta JSON object")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self::Value, A::Error> {
            let (mut file, mut provenance, mut boxes) = (None, None, None);
            while let Some(key) = map.next_key::<String>()? {
                match key.as_str() {
                    "file" if file.is_some() => return Err(A::Error::duplicate_field("file")),
                    "file" => file = Some(map.next_value()?),
                    "provenance" if provenance.is_some() => {
                        return Err(A::Error::duplicate_field("provenance"));
                    }
                    "provenance" => provenance = Some(map.next_value()?),
                    "boxes" if boxes.is_some() => return Err(A::Error::duplicate_field("boxes")),
                    "boxes" => boxes = Some(map.next_value_seed(OptBoxes(self.0))?),
                    _ => {
                        let _ = map.next_value::<IgnoredAny>()?;
                    }
                }
            }
            Ok(UploadImageMeta {
                file: file.flatten(),
                provenance: provenance.flatten(),
                boxes: boxes.flatten(),
            })
        }
    }

    struct MetaVec;
    impl<'de> Visitor<'de> for MetaVec {
        type Value = Vec<UploadImageMeta>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "a JSON array of at most {} UploadImageMeta entries", crate::label::MAX_IMAGES)
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error> {
            let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(crate::label::MAX_IMAGES));
            let mut remaining_boxes = MAX_META_TOTAL_BOXES;
            while let Some(entry) = seq.next_element_seed(EntrySeed(&mut remaining_boxes))? {
                if out.len() >= crate::label::MAX_IMAGES {
                    return Err(A::Error::custom(format!(
                        "meta holds at most {} entries",
                        crate::label::MAX_IMAGES
                    )));
                }
                out.push(entry);
            }
            Ok(out)
        }
    }

    let mut de = serde_json::Deserializer::from_slice(bytes);
    let parsed = Deserializer::deserialize_seq(&mut de, MetaVec)
        .map_err(|e| invalid_body(format!("invalid meta JSON: {e}")))?;
    de.end().map_err(|e| invalid_body(format!("invalid meta JSON: {e}")))?;
    Ok(parsed)
}

fn attach_upload_meta(uploads: &mut [crate::label::Upload], entries: Vec<UploadImageMeta>) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let named = entries.iter().filter(|m| m.file.is_some()).count();
    if named > 0 && named < entries.len() {
        return Err(invalid_body("meta entries must either all specify `file` or all omit `file`"));
    }
    if named == 0 {
        if entries.len() != uploads.len() {
            return Err(invalid_body(format!(
                "meta has {} entries for {} uploaded images (omit `file` only when counts match)",
                entries.len(),
                uploads.len()
            )));
        }
        for (u, m) in uploads.iter_mut().zip(entries) {
            u.boxes = m.boxes;
            u.provenance = m.provenance.map(|p| *p);
        }
        return Ok(());
    }
    let mut by_name = std::collections::HashMap::with_capacity(entries.len());
    for m in entries {
        let key = m.file.clone().unwrap_or_default();
        if key.trim().is_empty() {
            return Err(invalid_body("meta entry `file` must not be empty"));
        }
        if by_name.insert(key.clone(), m).is_some() {
            return Err(invalid_body(format!("duplicate meta entry for file '{key}'")));
        }
    }
    let mut matched_upload = vec![false; uploads.len()];
    let mut matched_keys = std::collections::HashSet::with_capacity(by_name.len());

    let mut run_pass = |key_of: fn(&str) -> &str, dup_err: fn(&str) -> String| -> Result<bool> {
        let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for (idx, u) in uploads.iter().enumerate() {
            if !matched_upload[idx] {
                *counts.entry(key_of(&u.name)).or_insert(0) += 1;
            }
        }
        let dups: std::collections::HashSet<String> =
            counts.into_iter().filter(|&(_, n)| n > 1).map(|(k, _)| k.to_string()).collect();
        for (idx, u) in uploads.iter_mut().enumerate() {
            if matched_upload[idx] {
                continue;
            }
            let key = key_of(&u.name).to_string();
            if by_name.contains_key(&key) && !matched_keys.contains(&key) {
                if dups.contains(&key) {
                    return Err(invalid_body(dup_err(&key)));
                }
                matched_keys.insert(key.clone());
                matched_upload[idx] = true;
                if let Some(m) = by_name.get(&key) {
                    u.boxes = m.boxes.clone();
                    u.provenance = m.provenance.as_deref().cloned();
                }
            }
        }
        Ok(matched_keys.len() < by_name.len())
    };

    // Pass 1: verbatim exact filename matches; Pass 2: unambiguous basename matches among leftovers.
    if run_pass(
        |name| name,
        |k| format!("multiple uploaded images share file name '{k}'; disambiguate or match positionally"),
    )? {
        run_pass(
            |name| name.rsplit(['/', '\\']).next().unwrap_or(name),
            |k| {
                format!(
                    "meta basename '{k}' matches multiple uploaded images; specify full filenames or match positionally"
                )
            },
        )?;
    }
    if matched_keys.len() != by_name.len() {
        let missing = by_name.keys().find(|k| !matched_keys.contains(*k)).expect("unmatched key");
        return Err(invalid_body(format!(
            "meta references '{missing}', which was not in the uploaded images"
        )));
    }
    Ok(())
}

#[derive(Deserialize)]
struct LabelImagesParams {
    status: Option<String>,
    reviewed: Option<bool>,
    ids: Option<String>,
    path: Option<String>,
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
}

async fn label_images(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<LabelImagesParams>,
) -> Result<Response> {
    let status = p
        .status
        .as_deref()
        .map(|s| {
            LabelImageStatus::parse(s).ok_or_else(|| {
                bad_query(format!("unknown image status '{s}'"))
                    .hint("status is one of pending, labeling, labeled, failed")
            })
        })
        .transpose()?;
    let ids =
        p.ids.map(|s| s.split(',').map(str::trim).filter(|i| !i.is_empty()).map(String::from).collect());
    let q = crate::label::LabelImageQuery {
        status,
        reviewed: p.reviewed,
        ids,
        path: p.path.map(std::path::PathBuf::from),
        offset: p.offset,
        limit: clamp_limit(p.limit),
    };
    json(&st, move |s| s.labeler()?.query(&id, &q)).await
}

fn snapshot_sse_frames(
    initial: SseFrame,
    rx: broadcast::Receiver<SseFrame>,
    prefix_on_lag: Option<SseFrame>,
    resync: impl Fn() -> Option<(SseFrame, broadcast::Receiver<SseFrame>)> + Send + 'static,
) -> impl Stream<Item = SseFrame> {
    resync_sse_frames(initial, rx, move |_, _, pending| {
        let (frame, new_rx) = resync()?;
        if let Some(pre) = &prefix_on_lag {
            pending.push_back(pre.clone());
        }
        pending.push_back(frame);
        Some(Some(new_rx))
    })
}

async fn label_events(
    State(st): St,
    ApiPath(id): Path1,
) -> Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>> {
    let (initial, rx, job) = blocking(&st, move |s| s.labeler()?.subscribe_sse(&id)).await?;
    Ok(sse_response(
        &st,
        snapshot_sse_frames(initial, rx, Some(SseFrame::label(&LabelEvent::Reload)), move || {
            Labeler::resync_sse(&job)
        }),
    ))
}

fn parse_variant(condition: Option<String>, severity: Option<String>) -> Result<Option<(Condition, u8)>> {
    match (condition.filter(|c| !c.trim().is_empty()), severity.filter(|s| !s.trim().is_empty())) {
        (None, None) => Ok(None),
        (Some(c), Some(s)) => {
            let cond = Condition::parse(c.trim()).ok_or_else(|| {
                bad_query(format!("unknown condition '{c}'"))
                    .hint("GET /api/bench/catalog lists the conditions")
            })?;
            let sev = s
                .trim()
                .parse::<u8>()
                .ok()
                .filter(|v| (1..=folo_api::BENCH_SEVERITIES).contains(v))
                .ok_or_else(|| {
                    bad_query(format!("severity must be in 1..={}, got '{s}'", folo_api::BENCH_SEVERITIES))
                })?;
            Ok(Some((cond, sev)))
        }
        _ => Err(bad_query("condition and severity go together: give both or neither")),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateGeneratedBody {
    name: String,
    #[serde(default)]
    description: String,
    source: GeneratedSourceBody,
    max_images: Option<u32>,
    seed: Option<u64>,
    plan: Option<folo_api::BenchPlan>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedSourceBody {
    kind: String,
    images: Option<u32>,
    classes: Option<Vec<String>>,
    imgsz: Option<u32>,
    seed: Option<u64>,
    #[serde(default)]
    vary_aspect: bool,
}

fn agree<T: Eq + std::fmt::Display>(
    a: Option<T>,
    b: Option<T>,
    names: (&str, &str, &str),
    default: T,
) -> Result<T> {
    match (a, b) {
        (Some(x), Some(y)) if x != y => Err(invalid_body(format!(
            "{} ({x}) and {} ({y}) disagree: give one or the same {}",
            names.0, names.1, names.2
        ))),
        (Some(v), _) | (_, Some(v)) => Ok(v),
        (None, None) => Ok(default),
    }
}

fn parse_generated_bench(body: serde_json::Value) -> Result<CreateGeneratedBench> {
    let raw: CreateGeneratedBody = serde_json::from_value(body).map_err(deserialize_err)?;
    debug_assert_eq!(raw.source.kind, "generated");
    Ok(CreateGeneratedBench {
        name: raw.name,
        description: raw.description,
        source: folo_bench::GeneratedSourceSpec {
            images: agree(
                raw.source.images,
                raw.max_images,
                ("source.images", "max_images", "count"),
                folo_bench::DEFAULT_IMAGES,
            )?,
            classes: raw
                .source
                .classes
                .unwrap_or_else(|| folo_bench::DEFAULT_CLASSES.iter().map(|&s| s.into()).collect()),
            imgsz: raw.source.imgsz.unwrap_or(folo_bench::DEFAULT_IMGSZ),
            seed: agree(raw.source.seed, raw.seed, ("source.seed", "seed", "seed"), 0)?,
            vary_aspect: raw.source.vary_aspect,
        },
        plan: raw.plan,
    })
}

async fn create_bench(State(st): St, ApiJson(body): ApiJson<serde_json::Value>) -> Result<Response> {
    if body.get("source").and_then(|s| s.get("kind")).and_then(serde_json::Value::as_str) == Some("generated")
    {
        let req = parse_generated_bench(body)?;
        created(&st, move |s| s.benches()?.create_generated(req)).await
    } else {
        let req: CreateBench = serde_json::from_value(body).map_err(deserialize_err)?;
        created(&st, move |s| s.benches()?.create(s, req)).await
    }
}

#[derive(Deserialize)]
struct BenchImagesParams {
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
    condition: Option<String>,
    severity: Option<String>,
}

#[derive(Deserialize)]
struct BenchImageParams {
    condition: Option<String>,
    severity: Option<String>,
    thumb: Option<u32>,
}

async fn bench_image(
    State(st): St,
    ApiPath((id, image_id)): Path2,
    ApiQuery(p): ApiQuery<BenchImageParams>,
    headers: HeaderMap,
) -> Result<Response> {
    let (v, thumb) = (parse_variant(p.condition, p.severity)?, clamp_thumb(p.thumb));
    serve_image(&st, &headers, move |s| s.benches()?.image(&id, &image_id, v, thumb)).await
}

#[derive(Deserialize)]
struct StartEntryParams {
    entry_id: Option<String>,
}

#[derive(Deserialize)]
struct EntryImagesParams {
    sort: Option<String>,
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
}

fn entry_images(
    s: &dyn Store,
    id: &str,
    entry_id: &str,
    p: EntryImagesParams,
) -> Result<BenchEntryImagePage> {
    let worst = match p.sort.as_deref().map(str::trim) {
        None | Some("") | Some("order") => false,
        Some("worst") => true,
        Some(other) => {
            return Err(bad_query(format!("unknown sort '{other}'")).hint("sort is order or worst"));
        }
    };
    s.benches()?.entry_images(id, entry_id, worst, p.offset, clamp_limit(p.limit))
}

#[derive(Deserialize)]
struct StopEntryParams {
    #[serde(default)]
    only_if_open: bool,
    #[serde(default)]
    delete: bool,
}

fn stop_entry(s: &dyn Store, id: &str, entry_id: &str, p: StopEntryParams) -> Result<BenchEntry> {
    if p.delete && !p.only_if_open {
        return Err(bad_query("delete=true requires only_if_open=true"));
    }
    match (p.only_if_open, p.delete) {
        (true, true) => s.benches()?.discard_open_entry(id, entry_id),
        (true, false) => s.benches()?.stop_open_entry(id, entry_id),
        (false, _) => s.benches()?.stop_entry(id, entry_id),
    }
}

async fn start_loop(
    State(st): St,
    ApiPath(id): Path1,
    ApiJson(req): ApiJson<StartBenchLoop>,
) -> Result<Response> {
    let weak = Arc::downgrade(&st.store);
    created(&st, move |s| s.benches()?.start_loop(s, weak, &id, req)).await
}

async fn bench_events(
    State(st): St,
    ApiPath(id): Path1,
) -> Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>> {
    let (initial, rx, slot) = blocking(&st, move |s| s.benches()?.subscribe(&id)).await?;
    Ok(sse_response(&st, snapshot_sse_frames(initial, rx, None, move || Benches::resync(&slot))))
}

#[cfg(test)]
mod tests {
    use folo_api::{
        Bench, BenchEvent, BenchPlan, BenchRemoved, BenchSource, LabelCounts, LabelJob, LabelJobStatus,
        LabelUsage, LogLevel, LogLine,
    };

    use super::*;
    use crate::routes::test_util::{assert_closed, assert_shared_sse, verify_sse_lag_resync};

    fn sample_job(name: &str, labeled: u64) -> LabelJob {
        LabelJob {
            id: "lb_1".into(),
            name: name.into(),
            classes: vec!["cat".into()],
            instructions: String::new(),
            created: "2026-01-01T00:00:00Z".into(),
            status: LabelJobStatus::Idle,
            counts: LabelCounts { images: 2, pending: 2 - labeled, labeled, failed: 0, boxes: labeled },
            run: None,
            usage: LabelUsage::default(),
            dataset_id: None,
            last_export: None,
        }
    }

    fn sample_bench(name: &str, entries: u64) -> Bench {
        Bench {
            id: "bn_1".into(),
            name: name.into(),
            description: String::new(),
            classes: vec!["cat".into()],
            created: "2026-01-01T00:00:00Z".into(),
            source: BenchSource::LabelJob { job_id: "lb_1".into() },
            source_name: "src".into(),
            images: 4,
            boxes: 8,
            class_boxes: vec![8],
            plan: BenchPlan::default(),
            seed: 1,
            fingerprint: "fp".into(),
            entries,
            best: None,
            active: false,
        }
    }

    #[tokio::test]
    async fn label_sse_lag_resyncs_to_live_tail_without_stale_buffered_frames() {
        let job = |n, l| SseFrame::label(&LabelEvent::Job(Box::new(sample_job(n, l))));
        let log = |m: &str| {
            SseFrame::label(&LabelEvent::Log(LogLine {
                t: "2026-01-01T00:00:00Z".into(),
                level: LogLevel::Info,
                message: m.into(),
            }))
        };
        let frames = verify_sse_lag_resync(
            2,
            job("before", 0),
            vec![job("mid-1", 1), job("mid-2", 1), log("stale-1"), job("stale-job", 1)],
            log("fresh"),
            |initial, rx, sub| {
                snapshot_sse_frames(initial, rx, Some(SseFrame::label(&LabelEvent::Reload)), move || {
                    Some((job("after", 2), sub.as_ref()?()?))
                })
            },
        )
        .await;
        assert_eq!(frames.iter().map(|f| f.event).collect::<Vec<_>>(), ["job", "reload", "job", "log"]);
        let resync: LabelJob = serde_json::from_str(&frames[2].data).unwrap();
        assert_eq!(
            (resync.name.as_str(), resync.counts.labeled, frames[3].data.contains("fresh")),
            ("after", 2, true)
        );
    }

    #[tokio::test]
    async fn labeler_subscribe_sse_shares_frames_and_closes_on_delete() {
        let dir = folo_test_support::TestDir::new("label-sse-shared");
        let labeler = Labeler::open(dir.path());
        let job = labeler
            .create(CreateLabelJob {
                name: "cats".into(),
                classes: vec!["cat".into()],
                instructions: String::new(),
                path: None,
            })
            .unwrap();
        let ((init, rx1, weak), (_, rx2, _)) =
            (labeler.subscribe_sse(&job.id).unwrap(), labeler.subscribe_sse(&job.id).unwrap());
        let (snap, rx3) = Labeler::resync_sse(&weak).expect("alive job resyncs");
        assert_eq!((init.event, snap.event), ("job", "job"));
        let mut rxs = [rx1, rx2, rx3];
        labeler
            .update(&job.id, UpdateLabelJob { name: Some("cats-v2".into()), ..Default::default() })
            .unwrap();
        assert_shared_sse(&mut rxs, "job", "cats-v2").await;
        labeler.delete(&job.id).unwrap();
        assert!(Labeler::resync_sse(&weak).is_none());
        assert_closed(rxs).await;
    }

    /// A job stays locked while it is saved. Requests that wait for it must leave the async workers to the others.
    #[test]
    fn requests_waiting_for_a_busy_job_hold_no_async_worker() {
        let dir = folo_test_support::TestDir::new("label-busy-job");
        let store = Arc::new(crate::RealStore::open(dir.path().to_path_buf()).device("cpu"));
        let labeler = store.labeler().unwrap();
        let req = serde_json::json!({ "name": "cats", "classes": ["cat"] });
        let id = labeler.create(serde_json::from_value(req).unwrap()).unwrap().id;
        let job = labeler.subscribe_sse(&id).unwrap().2.upgrade().unwrap();
        let app = crate::routes::api().with_state(AppState {
            store: store.clone(),
            probe: Arc::default(),
            system_ready: Arc::default(),
            shutdown: Arc::new(tokio::sync::watch::channel(false).0),
            web_wasm: false,
            swarm_worker: false,
        });
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();

        let busy = job.lock();
        let calls: Vec<_> = [
            ("GET", "/label/jobs".into(), 200),
            ("GET", format!("/label/jobs/{id}"), 200),
            ("GET", format!("/label/jobs/{id}/images"), 200),
            ("GET", format!("/label/jobs/{id}/events"), 200),
            ("POST", format!("/label/jobs/{id}/images"), 422),
        ]
        .into_iter()
        .map(|(method, path, status)| {
            let req = Request::builder().method(method).uri(&path).header("content-type", "application/json");
            let call =
                tower::ServiceExt::oneshot(app.clone(), req.body(axum::body::Body::from("{}")).unwrap());
            (path, status, rt.spawn(call))
        })
        .collect();
        // The only worker takes tasks in order, so it gets here only if no call above blocks it.
        rt.spawn(async move { tx.send(()) });
        let worker_is_free = rx.recv_timeout(std::time::Duration::from_secs(20)).is_ok();
        let all_wait = calls.iter().all(|(.., call)| !call.is_finished());
        drop(busy);
        assert!(worker_is_free, "a request waits for the job on the async worker");
        assert!(all_wait, "a request did not need the job: it tests nothing here");
        for (path, status, call) in calls {
            assert_eq!(rt.block_on(call).unwrap().unwrap().status(), status, "{path}");
        }
        store.shutdown();
    }

    #[tokio::test]
    async fn bench_sse_lag_resyncs_to_live_tail_without_stale_buffered_frames() {
        let bench = |n, e| SseFrame::bench(&BenchEvent::Bench(Box::new(sample_bench(n, e))));
        let rem = |id: &str| SseFrame::bench(&BenchEvent::Removed(BenchRemoved { id: id.into() }));
        let frames = verify_sse_lag_resync(
            2,
            bench("before", 0),
            vec![bench("mid", 1), rem("be_1"), rem("be_2"), bench("stale", 2)],
            rem("be_fresh"),
            |initial, rx, sub| {
                snapshot_sse_frames(initial, rx, None, move || Some((bench("after", 3), sub.as_ref()?()?)))
            },
        )
        .await;
        assert_eq!(frames.iter().map(|f| f.event).collect::<Vec<_>>(), ["bench", "bench", "removed"]);
        let resync: Bench = serde_json::from_str(&frames[1].data).unwrap();
        assert_eq!(
            (resync.name.as_str(), resync.entries, frames[2].data.contains("be_fresh")),
            ("after", 3, true)
        );
    }

    #[tokio::test]
    async fn benches_subscribe_shares_frames_and_closes_on_delete() {
        let dir = folo_test_support::TestDir::new("bench-sse-shared");
        let store = crate::RealStore::open(dir.path().to_path_buf()).device("cpu");
        let ds = store
            .create_synthetic(folo_api::SyntheticDataset {
                name: "bds".into(),
                images: 4,
                classes: vec!["cat".into()],
                imgsz: 64,
                seed: 1,
            })
            .unwrap();
        let benches = store.benches().unwrap();
        let bench = benches
            .create(
                &store,
                CreateBench {
                    name: "b1".into(),
                    description: String::new(),
                    source: BenchSource::Dataset { dataset_id: ds.id, split: Some(folo_api::Split::Val) },
                    max_images: Some(4),
                    seed: 1,
                    plan: None,
                },
            )
            .unwrap();
        let ((init, rx1, weak), (_, rx2, _)) =
            (benches.subscribe(&bench.id).unwrap(), benches.subscribe(&bench.id).unwrap());
        let (snap, rx3) = Benches::resync(&weak).expect("alive bench resyncs");
        assert_eq!((init.event, snap.event), ("bench", "bench"));
        let mut rxs = [rx1, rx2, rx3];
        benches
            .update(&bench.id, UpdateBench { name: Some("b2".into()), description: None, plan: None })
            .unwrap();
        assert_shared_sse(&mut rxs, "bench", "b2").await;
        benches.delete(&bench.id).unwrap();
        assert!(Benches::resync(&weak).is_none());
        assert_closed(rxs).await;
        store.shutdown();
    }
}
