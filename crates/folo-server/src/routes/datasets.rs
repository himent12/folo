//! `/api/datasets`: registering, listing and deleting datasets, their images and issues.

use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{DatasetList, ImagePage, IssuePage, RegisterDataset, Split, SyntheticDataset};
use serde::Deserialize;

use crate::AppState;
use crate::error::{ApiJson, ApiPath, ApiQuery, Result};
use crate::store::{ImageData, ImageQuery, IssueQuery, Store};

use super::{
    Path1, Path2, St, ThumbParams, bad_query, blocking, clamp_thumb, conditional_response, json, no_content,
    page_limit, sha256_etag,
};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/datasets",
            get(handler!(json | s | Ok(DatasetList { datasets: s.list_datasets()? }))).post(register_dataset),
        )
        .route("/datasets/synthetic", post(handler!(created |s, r: SyntheticDataset| s.create_synthetic(r))))
        .route("/datasets/{id}", get(handler!(json | s, id | s.get_dataset(id))).delete(delete_dataset))
        .route("/datasets/{id}/images", get(list_images))
        .route("/datasets/{id}/issues", get(list_issues))
        .route("/datasets/{id}/images/{image_id}", get(image))
}

const HEADER_DATASET_ROLLBACK: header::HeaderName =
    header::HeaderName::from_static("x-folo-dataset-rollback");

async fn register_dataset(State(st): St, ApiJson(req): ApiJson<RegisterDataset>) -> Result<Response> {
    let (ds, rollback) = blocking(&st, move |s| s.register_dataset_tracked(req)).await?;
    let mut res = (StatusCode::CREATED, Json(ds)).into_response();
    if let Some(token) = rollback
        && let Ok(val) = HeaderValue::from_str(&token)
    {
        res.headers_mut().insert(HEADER_DATASET_ROLLBACK, val);
    }
    Ok(res)
}

#[derive(Deserialize)]
struct DeleteParams {
    #[serde(default)]
    files: bool,
    rollback: Option<String>,
}

async fn delete_dataset(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<DeleteParams>,
) -> Result<StatusCode> {
    if p.files && p.rollback.is_some() {
        return Err(bad_query("files=true and rollback cannot be combined"));
    }
    if p.rollback.as_deref() == Some("") {
        return Err(bad_query("rollback token must not be empty"));
    }
    no_content(&st, move |s| match (p.files, p.rollback) {
        (true, _) => s.delete_dataset_files(&id),
        (false, Some(token)) => s.delete_dataset_if_unused(&id, &token),
        (false, None) => s.delete_dataset(&id),
    })
    .await
}

#[derive(Deserialize)]
struct ImagesParams {
    split: Option<Split>,
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
    class: Option<u32>,
}

async fn list_images(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<ImagesParams>,
) -> Result<Json<ImagePage>> {
    let q = ImageQuery { split: p.split, offset: p.offset, limit: page_limit(p.limit), class: p.class };
    json(&st, move |s| s.list_images(&id, &q)).await
}

#[derive(Deserialize)]
struct IssuesParams {
    kind: Option<String>,
    severity: Option<String>,
    #[serde(default)]
    offset: u64,
    limit: Option<u64>,
}

async fn list_issues(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<IssuesParams>,
) -> Result<Json<IssuePage>> {
    if let Some(k) = &p.kind
        && !folo_api::ISSUE_KINDS.contains(&k.as_str())
    {
        return Err(bad_query(format!("unknown issue kind '{k}'"))
            .hint(format!("kind is one of {}", folo_api::ISSUE_KINDS.join(", "))));
    }
    let severity = p
        .severity
        .as_deref()
        .map(|s| {
            folo_api::IssueSeverity::parse(s).ok_or_else(|| {
                bad_query(format!("unknown issue severity '{s}'"))
                    .hint("severity is one of error, warning, info")
            })
        })
        .transpose()?;
    let q = IssueQuery { kind: p.kind, severity, offset: p.offset, limit: page_limit(p.limit) };
    json(&st, move |s| s.list_issues(&id, &q)).await
}

async fn image(
    State(st): St,
    ApiPath((id, image_id)): Path2,
    ApiQuery(p): ApiQuery<ThumbParams>,
    headers: HeaderMap,
) -> Result<Response> {
    let thumb = clamp_thumb(p.thumb);
    serve_image(&st, &headers, move |s| s.image(&id, &image_id, thumb)).await
}

fn image_etag(img: &ImageData) -> String {
    sha256_etag(false, &[img.content_type.as_bytes(), &[0], &img.bytes])
}

/// Loads an image on the blocking pool, hashes it for a strong ETag there, and builds the conditional response.
pub(crate) async fn serve_image<F>(st: &AppState, headers: &HeaderMap, load: F) -> Result<Response>
where
    F: FnOnce(&dyn Store) -> Result<ImageData> + Send + 'static,
{
    let (img, etag) = blocking(st, move |s| {
        let img = load(s)?;
        let etag = image_etag(&img);
        Ok((img, etag))
    })
    .await?;
    let cache = if img.immutable { "public, max-age=31536000, immutable" } else { "no-cache" };
    Ok(conditional_response(headers, &etag, cache, false, img.content_type, img.bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(ct: &'static str, bytes: &[u8], immutable: bool) -> ImageData {
        ImageData { content_type: ct, bytes: bytes.to_vec(), immutable }
    }

    #[test]
    fn etag_is_strong_and_tracks_bytes_and_content_type() {
        let a = image_etag(&sample("image/jpeg", b"hello", false));
        assert!(a.starts_with('"') && a.ends_with('"') && !a.starts_with("W/") && a.len() == 34, "{a}");
        assert_eq!(a, image_etag(&sample("image/jpeg", b"hello", true)));
        assert_ne!(a, image_etag(&sample("image/jpeg", b"world", false)));
        assert_ne!(a, image_etag(&sample("image/png", b"hello", false)));
    }
}
