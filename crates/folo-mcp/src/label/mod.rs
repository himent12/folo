//! Agent labeling for the MCP tools and `folo label` (docs/MCP.md and docs/CLI.md, Labeling).

mod compact;
pub mod hints;
mod ops;
pub mod view;

use std::path::PathBuf;
use std::sync::Arc;

use folo_api::{
    CreateLabelJob, Dataset, ImportLabelImages, LabelAgent, LabelAgentList, LabelDatasetRequest, LabelImage,
    LabelImagePage, LabelImageStatus, LabelImagesAdded, LabelJob, LabelJobList, LabelReviewResult, LogLine,
    ReviewLabelImages, RunLogs, StartLabeling, UpdateLabelImage,
};
use folo_client::encode;
use folo_server::Store;
use folo_server::label::{LabelImageQuery, Labeler};
use folo_server::store::ImageData;

pub use compact::{VIEW_BOXES, frame, from_view, to_view, view_text};
pub use ops::{BoxEdit, CreateFailed, MAX_REVIEW, boxes_changed};

use crate::errors::Error;
use crate::proxy::{HttpStore, store_error};

/// Where labeling calls go. Cheap to clone.
#[derive(Clone)]
pub enum Labels {
    /// A store's labeler, in this process.
    Store(Arc<dyn Store>),
    /// A labeler alone, in this process (`folo label` on a data dir no server owns). Cannot register a dataset.
    Local(Arc<Labeler>),
    /// A running `folo serve`.
    Http(Arc<HttpStore>),
}

enum Via<'a> {
    Here(&'a Labeler),
    Http(&'a HttpStore),
}

macro_rules! label_dispatch {
    ($($vis:vis fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> Result<$ret:ty, Error> {
        here($l:ident) => $here:expr,
        http($h:ident) => $http:expr $(,)?
    })*) => {$(
        $vis fn $name(&self $(, $arg: $ty)*) -> Result<$ret, Error> {
            match self.via()? {
                Via::Here($l) => $here,
                Via::Http($h) => $http,
            }
        }
    )*};
}

impl Labels {
    fn via(&self) -> Result<Via<'_>, Error> {
        Ok(match self {
            Labels::Store(s) => Via::Here(s.labeler()?),
            Labels::Local(l) => Via::Here(l),
            Labels::Http(h) => Via::Http(h),
        })
    }

    /// Whether the calls go to a `folo serve` (which reads image files on its machine).
    pub fn is_remote(&self) -> bool {
        matches!(self, Labels::Http(_))
    }

    /// `POST /api/label/jobs/{id}/dataset`: writes and registers the dataset (not on [`Labels::Local`]).
    pub fn dataset(&self, id: &str, req: LabelDatasetRequest) -> Result<Dataset, Error> {
        match self {
            Labels::Store(s) => s.label_dataset(id, req),
            Labels::Local(_) => Err(Error::internal("a dataset is registered through a store")),
            Labels::Http(h) => h.post(&job_path(id, "/dataset")?, &req),
        }
    }

    label_dispatch! {
        pub fn agents(&self) -> Result<Vec<LabelAgent>, Error> {
            here(l) => Ok(l.agents()), http(h) => Ok(h.get::<LabelAgentList>("/label/agents")?.agents)
        }
        pub fn jobs(&self) -> Result<Vec<LabelJob>, Error> {
            here(l) => Ok(l.list()), http(h) => Ok(h.get::<LabelJobList>("/label/jobs")?.jobs)
        }
        pub fn job(&self, id: &str) -> Result<LabelJob, Error> {
            here(l) => l.get(id), http(h) => h.get(&job_path(id, "")?)
        }
        pub fn create(&self, req: CreateLabelJob) -> Result<LabelJob, Error> {
            here(l) => l.create(req), http(h) => h.post("/label/jobs", &req)
        }
        pub fn delete(&self, id: &str) -> Result<(), Error> {
            here(l) => l.delete(id), http(h) => h.delete_req(&job_path(id, "")?)
        }
        pub fn add_path(&self, id: &str, path: &str) -> Result<LabelImagesAdded, Error> {
            here(l) => l.add_folder(id, path),
            http(h) => h.post(&job_path(id, "/images")?, &ImportLabelImages { path: path.to_string() })
        }
        pub fn images(&self, id: &str, q: &LabelImageQuery) -> Result<LabelImagePage, Error> {
            here(l) => l.query(id, q),
            http(h) => {
                if q.path.is_some() && !h.has_feature(folo_api::FEATURE_LABEL_IMAGE_PATH)? {
                    return Err(Error::new(http::StatusCode::NOT_IMPLEMENTED, "not_implemented",
                        format!("the folo serve at {} is too old to find an image by its path", h.base())));
                }
                if (q.reviewed.is_some() || q.ids.is_some()) && !h.has_feature(folo_api::FEATURE_LABEL_IMAGE_FILTERS)? {
                    return filter_here(h, id, q);
                }
                let mut path = images_path(id, q.status, q.offset, q.limit)?;
                if let Some(r) = q.reviewed { path.push_str(&format!("&reviewed={r}")); }
                if let Some(ids) = &q.ids {
                    let encoded: Vec<String> = ids.iter().map(|i| encode(i)).collect();
                    path.push_str(&format!("&ids={}", encoded.join(",")));
                }
                if let Some(p) = &q.path { path.push_str(&format!("&path={}", encode(&wire_path(p)))); }
                h.get(&path)
            }
        }
        pub fn image(&self, id: &str, image_id: &str, thumb: u32) -> Result<ImageData, Error> {
            here(l) => l.image(id, image_id, Some(thumb)),
            http(h) => {
                let (_, bytes) = h.client().get_bytes(&format!("{}?thumb={thumb}", image_path(id, image_id)?)).map_err(store_error)?;
                Ok(ImageData { content_type: "image/jpeg", bytes, immutable: false })
            }
        }
        pub fn update_image(&self, id: &str, image_id: &str, req: UpdateLabelImage) -> Result<LabelImage, Error> {
            here(l) => l.update_image(id, image_id, req), http(h) => h.put_json(&image_path(id, image_id)?, &req)
        }
        pub fn review_batch(&self, id: &str, req: &ReviewLabelImages) -> Result<Option<LabelReviewResult>, Error> {
            here(l) => l.review(id, req).map(Some),
            http(h) => if h.has_feature(folo_api::FEATURE_LABEL_REVISIONS)? {
                h.post(&job_path(id, "/review")?, req).map(Some)
            } else {
                Ok(None)
            }
        }
        pub fn start(&self, id: &str, req: StartLabeling) -> Result<LabelJob, Error> {
            here(l) => l.start(id, req),
            http(h) => {
                if req.fast { fast_offered(&h.get::<LabelAgentList>("/label/agents")?.agents, &req)?; }
                h.post(&job_path(id, "/start")?, &req)
            }
        }
        pub fn stop(&self, id: &str) -> Result<LabelJob, Error> {
            here(l) => l.stop(id), http(h) => h.post_empty(&job_path(id, "/stop")?)
        }
        pub fn logs(&self, id: &str, limit: usize) -> Result<Vec<LogLine>, Error> {
            here(l) => l.logs(id, limit),
            http(h) => Ok(h.get::<RunLogs>(&format!("{}?limit={}", job_path(id, "/logs")?, limit.max(1)))?.lines)
        }
        pub fn files(&self, id: &str) -> Result<Option<Vec<PathBuf>>, Error> {
            here(l) => Ok(Some(l.job_images(id, false)?.images.into_iter().map(|i| i.path).collect())),
            http(_h) => Ok(None)
        }
    }
}

/// Normalizes an absolute path for wire transport (`/` separators, no `\\?\` unless stripping breaks absoluteness).
pub fn wire_path(p: &std::path::Path) -> String {
    let shown = folo_api::json::path(p);
    if std::path::Path::new(&shown).is_absolute() == p.is_absolute() {
        shown
    } else {
        p.to_string_lossy().into_owned()
    }
}

fn fast_offered(agents: &[LabelAgent], req: &StartLabeling) -> Result<(), Error> {
    let offered = agents.iter().find(|a| a.id == req.agent).is_some_and(|a| match req.model.as_deref() {
        Some(m) => a.models.iter().any(|x| x.id == m && x.fast),
        None => a.fast,
    });
    if offered {
        return Ok(());
    }
    let model = req.model.as_deref().map_or("its default model".to_string(), |m| format!("model {m}"));
    Err(crate::errors::invalid_arguments(format!(
        "this server or model has no Fast tier: the server lists none for {} with {model} (a server from before \
         the Fast tier would run at the standard one); start without fast",
        req.agent.display_name()
    )))
}

/// Whether `p` is an absolute path on POSIX or Windows (`/…`, `\\…`, `C:/…`, `C:\…`).
pub fn looks_absolute(p: &str) -> bool {
    let b = p.as_bytes();
    p.starts_with('/')
        || p.starts_with(r"\\")
        || (b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'/' || b[2] == b'\\'))
}

fn images_path(id: &str, status: Option<LabelImageStatus>, offset: u64, limit: u64) -> Result<String, Error> {
    let mut path = format!("{}?offset={offset}&limit={limit}", job_path(id, "/images")?);
    if let Some(s) = status {
        path.push_str(&format!("&status={}", s.as_str()));
    }
    Ok(path)
}

#[cfg(not(test))]
const FALLBACK_PAGE: u64 = 1000;
#[cfg(test)]
const FALLBACK_PAGE: u64 = 2;

fn filter_here(h: &HttpStore, id: &str, q: &LabelImageQuery) -> Result<LabelImagePage, Error> {
    let (mut read, mut total, mut found, mut images) = (0u64, 0u64, 0usize, Vec::new());
    loop {
        let page: LabelImagePage = h.get(&images_path(id, q.status, read, FALLBACK_PAGE)?)?;
        let n = page.images.len() as u64;
        read += n;
        for i in page.images {
            let keep = q.reviewed.is_none_or(|r| i.reviewed == r)
                && q.ids.as_ref().is_none_or(|ids| ids.contains(&i.id));
            if keep {
                if total >= q.offset && (images.len() as u64) < q.limit {
                    images.push(i);
                }
                total += 1;
                found += 1;
            }
        }
        if n < FALLBACK_PAGE || read >= page.total || q.ids.as_ref().is_some_and(|ids| found >= ids.len()) {
            break;
        }
    }
    Ok(LabelImagePage { total, images })
}

fn job_path(id: &str, rest: &str) -> Result<String, Error> {
    crate::proxy::check_segment("label_job", id)?;
    Ok(format!("/label/jobs/{}{rest}", encode(id)))
}

fn image_path(id: &str, image_id: &str) -> Result<String, Error> {
    let base = job_path(id, "")?;
    crate::proxy::check_segment("image", image_id)?;
    Ok(format!("{base}/images/{}", encode(image_id)))
}

#[cfg(test)]
mod tests {
    #[test]
    fn absolute_paths_of_either_os_are_recognised() {
        for p in ["/data/x", r"\\nas\x", "C:/x", r"d:\photos"] {
            assert!(super::looks_absolute(p), "{p}");
        }
        for p in ["photos", "./x", "C:x", r"\photos", ""] {
            assert!(!super::looks_absolute(p), "{p}");
        }
    }

    #[test]
    fn wire_paths_stay_absolute() {
        use std::path::Path;
        #[cfg(windows)]
        {
            let volume = r"\\?\Volume{0f1e2d3c-0000-0000-0000-000000000000}\photos";
            assert_eq!(super::wire_path(Path::new(volume)), volume);
            assert_eq!(super::wire_path(Path::new(r"\\?\C:\photos\a")), "C:/photos/a");
            assert_eq!(super::wire_path(Path::new(r"\\?\UNC\nas\x")), "//nas/x");
        }
        #[cfg(not(windows))]
        assert_eq!(super::wire_path(Path::new("/data/photos")), "/data/photos");
    }

    #[test]
    fn fast_needs_a_server_that_lists_it() {
        use folo_api::{LabelAgent, LabelAgentId, StartLabeling};
        let start = |model: Option<&str>| StartLabeling {
            agent: LabelAgentId::Codex,
            model: model.map(str::to_string),
            fast: true,
            ..serde_json::from_value(serde_json::json!({ "agent": "codex" })).unwrap()
        };
        let old: LabelAgent = serde_json::from_value(serde_json::json!({
            "id": "codex", "name": "Codex", "available": true, "version": "1", "default_model": "m",
            "default_effort": "medium", "models": [{ "id": "m", "label": "M" }]
        }))
        .unwrap();
        let e = super::fast_offered(std::slice::from_ref(&old), &start(None)).unwrap_err();
        assert!(e.body.code == "invalid_arguments" && e.body.message.contains("no Fast tier"), "{e:?}");
        assert!(super::fast_offered(std::slice::from_ref(&old), &start(Some("m"))).is_err());
        let mut new = old;
        (new.fast, new.models[0].fast) = (true, true);
        new.models.push(folo_api::LabelModel { id: "slow".into(), label: "Slow".into(), fast: false });
        assert!(super::fast_offered(std::slice::from_ref(&new), &start(None)).is_ok());
        assert!(super::fast_offered(std::slice::from_ref(&new), &start(Some("m"))).is_ok());
        assert!(super::fast_offered(std::slice::from_ref(&new), &start(Some("slow"))).is_err());
        assert!(super::fast_offered(&[], &start(None)).is_err());
    }
}
