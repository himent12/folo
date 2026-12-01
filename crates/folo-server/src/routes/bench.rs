//! The `/api/bench` handlers (docs/API.md, *Vision benchmarks*): glue between HTTP and [`Benches`].

use std::convert::Infallible;
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, State};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{
    BenchEntry, BenchEntryImagePage, BenchEntryList, BenchImagePage, BenchList, BenchLoopList,
    BenchPredictions, CreateBench, DesignBench, StartBenchEntry, StartBenchLoop, UpdateBench,
};
use folo_bench::Condition;
use futures_util::Stream;
use serde::Deserialize;
use tokio::sync::broadcast;

use crate::AppState;
use crate::bench::{Benches, CreateGeneratedBench};
use crate::error::{ApiJson, ApiPath, ApiQuery, Result};
use crate::routes::{
    MAX_UPLOAD_BYTES, Path1, Path2, St, bad_query, clamp_thumb, created, deserialize_err, invalid_body, json,
    page_limit, resync_sse_frames, serve_image, sse_response,
};
use crate::store::SseFrame;

/// The `/bench` routes, merged into the `/api` router.
pub fn routes() -> Router<AppState> {
    let e = "/bench/benchmarks/{id}/entries/{entry_id}";
    let l = "/bench/benchmarks/{id}/loops/{loop_id}";
    Router::new()
        .route("/bench/catalog", get(handler!(sync |s| Ok(s.benches()?.catalog()))))
        .route("/bench/benchmarks", get(handler!(sync |s| Ok(BenchList { benchmarks: s.benches()?.list() }))).post(create))
        .route(
            "/bench/benchmarks/{id}",
            get(handler!(sync |s, id| s.benches()?.get(id)))
                .put(handler!(json |s, id, r: UpdateBench| s.benches()?.update(id, r)))
                .delete(handler!(no_content |s, id| s.benches()?.delete(id))),
        )
        .route("/bench/benchmarks/{id}/design", post(handler!(json |s, id, r: DesignBench| s.benches()?.design(s, id, r))))
        .route("/bench/benchmarks/{id}/images", get(images))
        .route("/bench/benchmarks/{id}/images/{image_id}", get(image))
        .route(
            "/bench/benchmarks/{id}/entries",
            get(handler!(sync |s, id| Ok(BenchEntryList { entries: s.benches()?.entries(id)? })))
                .post(start_entry)
                .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route(
            e,
            get(handler!(sync |s, id, eid| s.benches()?.entry(id, eid)))
                .delete(handler!(no_content |s, id, eid| s.benches()?.delete_entry(id, eid))),
        )
        .route(&format!("{e}/result"), get(handler!(json |s, id, eid| s.benches()?.result(id, eid))))
        .route(&format!("{e}/images"), get(entry_images))
        .route(&format!("{e}/stop"), post(stop_entry))
        .route(
            &format!("{e}/predictions"),
            post(handler!(json |s, id, eid, r: BenchPredictions| s.benches()?.add_predictions(id, eid, r.predictions)))
                .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route(&format!("{e}/finish"), post(handler!(json |s, id, eid| s.benches()?.finish_open(id, eid))))
        .route(
            "/bench/benchmarks/{id}/loops",
            get(handler!(sync |s, id| Ok(BenchLoopList { loops: s.benches()?.loops(id)? }))).post(start_loop),
        )
        .route(
            l,
            get(handler!(sync |s, id, lid| s.benches()?.get_loop(id, lid)))
                .delete(handler!(no_content |s, id, lid| s.benches()?.delete_loop(id, lid))),
        )
        .route(&format!("{l}/stop"), post(handler!(json |s, id, lid| s.benches()?.stop_loop(id, lid))))
        .route("/bench/benchmarks/{id}/events", get(events))
}

fn variant(condition: Option<String>, severity: Option<String>) -> Result<Option<(Condition, u8)>> {
    let condition = condition.filter(|c| !c.trim().is_empty());
    let severity = severity.filter(|s| !s.trim().is_empty());
    match (condition, severity) {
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
    #[serde(default)]
    max_images: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    plan: Option<folo_api::BenchPlan>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedSourceBody {
    kind: String,
    #[serde(default)]
    images: Option<u32>,
    #[serde(default)]
    classes: Option<Vec<String>>,
    #[serde(default)]
    imgsz: Option<u32>,
    #[serde(default)]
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
    let images = agree(
        raw.source.images,
        raw.max_images,
        ("source.images", "max_images", "count"),
        folo_bench::DEFAULT_IMAGES,
    )?;
    let seed = agree(raw.source.seed, raw.seed, ("source.seed", "seed", "seed"), 0)?;
    let classes = raw
        .source
        .classes
        .unwrap_or_else(|| folo_bench::DEFAULT_CLASSES.iter().map(|s| (*s).into()).collect());
    Ok(CreateGeneratedBench {
        name: raw.name,
        description: raw.description,
        source: folo_bench::GeneratedSourceSpec {
            images,
            classes,
            imgsz: raw.source.imgsz.unwrap_or(folo_bench::DEFAULT_IMGSZ),
            seed,
            vary_aspect: raw.source.vary_aspect,
        },
        plan: raw.plan,
    })
}

async fn create(State(st): St, ApiJson(body): ApiJson<serde_json::Value>) -> Result<Response> {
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
struct ImagesParams {
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
    condition: Option<String>,
    severity: Option<String>,
}

async fn images(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<ImagesParams>,
) -> Result<Json<BenchImagePage>> {
    let v = variant(p.condition, p.severity)?;
    Ok(Json(st.store.benches()?.images(&id, p.offset, page_limit(p.limit), v)?))
}

#[derive(Deserialize)]
struct ImageParams {
    condition: Option<String>,
    severity: Option<String>,
    thumb: Option<u32>,
}

async fn image(
    State(st): St,
    ApiPath((id, image_id)): Path2,
    ApiQuery(p): ApiQuery<ImageParams>,
    headers: HeaderMap,
) -> Result<Response> {
    let (v, thumb) = (variant(p.condition, p.severity)?, clamp_thumb(p.thumb));
    serve_image(&st, &headers, move |s| s.benches()?.image(&id, &image_id, v, thumb)).await
}

#[derive(Deserialize)]
struct StartEntryParams {
    #[serde(default)]
    entry_id: Option<String>,
}

async fn start_entry(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<StartEntryParams>,
    ApiJson(req): ApiJson<StartBenchEntry>,
) -> Result<Response> {
    created(&st, move |s| s.benches()?.start_entry_with_id(s, &id, req, p.entry_id)).await
}

#[derive(Deserialize)]
struct EntryImagesParams {
    sort: Option<String>,
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
}

async fn entry_images(
    State(st): St,
    ApiPath((id, entry_id)): Path2,
    ApiQuery(p): ApiQuery<EntryImagesParams>,
) -> Result<Json<BenchEntryImagePage>> {
    let worst = match p.sort.as_deref().map(str::trim) {
        None | Some("") | Some("order") => false,
        Some("worst") => true,
        Some(other) => {
            return Err(bad_query(format!("unknown sort '{other}'")).hint("sort is order or worst"));
        }
    };
    let limit = page_limit(p.limit);
    json(&st, move |s| s.benches()?.entry_images(&id, &entry_id, worst, p.offset, limit)).await
}

#[derive(Deserialize)]
struct StopEntryParams {
    #[serde(default)]
    only_if_open: bool,
    #[serde(default)]
    delete: bool,
}

async fn stop_entry(
    State(st): St,
    ApiPath((id, entry_id)): Path2,
    ApiQuery(p): ApiQuery<StopEntryParams>,
) -> Result<Json<BenchEntry>> {
    if p.delete && !p.only_if_open {
        return Err(bad_query("delete=true requires only_if_open=true"));
    }
    json(&st, move |s| match (p.only_if_open, p.delete) {
        (true, true) => s.benches()?.discard_open_entry(&id, &entry_id),
        (true, false) => s.benches()?.stop_open_entry(&id, &entry_id),
        (false, _) => s.benches()?.stop_entry(&id, &entry_id),
    })
    .await
}

async fn start_loop(
    State(st): St,
    ApiPath(id): Path1,
    ApiJson(req): ApiJson<StartBenchLoop>,
) -> Result<Response> {
    let weak = Arc::downgrade(&st.store);
    created(&st, move |s| s.benches()?.start_loop(s, weak, &id, req)).await
}

fn bench_sse_frames(
    initial: SseFrame,
    rx: broadcast::Receiver<SseFrame>,
    resync: impl Fn() -> Option<(SseFrame, broadcast::Receiver<SseFrame>)> + Send + 'static,
) -> impl Stream<Item = SseFrame> {
    resync_sse_frames(initial, rx, move |_, _, pending| {
        let (frame, new_rx) = resync()?;
        pending.push_back(frame);
        Some(Some(new_rx))
    })
}

async fn events(
    State(st): St,
    ApiPath(id): Path1,
) -> Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>> {
    let (initial, rx, slot) = st.store.benches()?.subscribe(&id)?;
    Ok(sse_response(&st, bench_sse_frames(initial, rx, move || Benches::resync(&slot))))
}

#[cfg(test)]
mod tests {
    use crate::Store as _;
    use crate::routes::test_util::{assert_closed, assert_shared_sse, verify_sse_lag_resync};
    use folo_api::{Bench, BenchEvent, BenchPlan, BenchRemoved, BenchSource};

    use super::*;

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
    async fn bench_sse_lag_resyncs_to_live_tail_without_stale_buffered_frames() {
        let bench = |n, e| SseFrame::bench(&BenchEvent::Bench(Box::new(sample_bench(n, e))));
        let rem = |id: &str| SseFrame::bench(&BenchEvent::Removed(BenchRemoved { id: id.into() }));
        let frames = verify_sse_lag_resync(
            2,
            bench("before", 0),
            vec![bench("mid", 1), rem("be_1"), rem("be_2"), bench("stale", 2)],
            rem("be_fresh"),
            |initial, rx, sub| {
                bench_sse_frames(initial, rx, move || {
                    Some((
                        SseFrame::bench(&BenchEvent::Bench(Box::new(sample_bench("after", 3)))),
                        sub.as_ref()?()?,
                    ))
                })
            },
        )
        .await;
        assert_eq!(frames.iter().map(|f| f.event).collect::<Vec<_>>(), ["bench", "bench", "removed"]);
        let resync: Bench = serde_json::from_str(&frames[1].data).unwrap();
        assert_eq!((resync.name.as_str(), resync.entries), ("after", 3));
        assert!(frames[2].data.contains("be_fresh"));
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
        let (init, rx1, weak) = benches.subscribe(&bench.id).unwrap();
        let (_, rx2, _) = benches.subscribe(&bench.id).unwrap();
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
