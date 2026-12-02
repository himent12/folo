//! `/api/uploads` on the real store (part protocol, hostile archives, model uploads, fingerprints, expiry)
//! and `folo_client::transfer` against a live loopback server (lossy retries, stops, `Range` downloads).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::extract::Request as ExtractRequest;
use axum::http::{Method, Request, StatusCode, header};
use axum::middleware::Next;
use axum::response::IntoResponse;
use folo_client::Client;
use folo_client::transfer::{Control, PART_BYTES, TransferError, download, upload};
use folo_server::api::*;
use folo_server::{Options, RealStore, Server, Token};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::common::{
    Http, Live, dir_names, dir_names_opt, empty_req, put_bytes_req, req_h, save_model_at, tar_files,
    wait_async, write_shapes,
};

const TOKEN: &str = "worker-token";
const BACKOFF: Duration = Duration::from_millis(10);

struct Up {
    http: Http,
    home: PathBuf,
}

impl Up {
    fn open(home: PathBuf) -> Self {
        Self { http: Http::real_cpu(&home).0, home }
    }
    async fn start(&self, body: Value) -> Upload {
        let c: UploadCreated = self.http.created("/api/uploads", body).await;
        assert!(c.existing.is_none());
        c.upload.unwrap()
    }
    async fn existing(&self, body: Value) -> UploadCreated {
        self.http.post_ok("/api/uploads", body).await
    }
    async fn part(&self, id: &str, n: u32, data: &[u8]) -> Upload {
        self.http.put_bytes(&format!("/api/uploads/{id}/parts/{n}"), data.to_vec()).await
    }
    async fn parts(&self, id: &str, bytes: &[u8], size: usize, from: u32) -> Upload {
        let mut last = None;
        for (i, chunk) in bytes.chunks(size).enumerate() {
            last = Some(self.part(id, from + i as u32, chunk).await);
        }
        last.unwrap()
    }
    async fn get(&self, id: &str) -> Upload {
        self.http.get(&format!("/api/uploads/{id}")).await
    }
    async fn complete(&self, id: &str) -> Uploaded {
        self.http.post_empty_created(&format!("/api/uploads/{id}/complete")).await
    }
    async fn del(&self, id: &str) {
        self.http.del(&format!("/api/uploads/{id}")).await;
    }
    async fn err_part(&self, id: &str, n: u32, data: Vec<u8>, st: u16, code: &str) -> ApiError {
        self.http.err(put_bytes_req(&format!("/api/uploads/{id}/parts/{n}"), data), st, code).await
    }
    async fn err_complete(&self, id: &str, st: u16, code: &str) -> ApiError {
        self.http.err(empty_req("POST", &format!("/api/uploads/{id}/complete")), st, code).await
    }
    async fn upload_model(&self, name: &str, bytes: &[u8], part_size: usize) -> Model {
        self.upload_req(json!({ "kind": "model", "name": name }), bytes, part_size).await.model.unwrap()
    }
    async fn upload_req(&self, req: Value, bytes: &[u8], part_size: usize) -> Uploaded {
        let u = self.start(req).await;
        self.parts(&u.id, bytes, part_size, 0).await;
        self.complete(&u.id).await
    }
    async fn reject_ds_part(&self, name: &str, data: Vec<u8>) -> ApiError {
        let u = self.start(json!({ "kind": "dataset", "name": name })).await;
        let e = self.err_part(&u.id, 0, data, 422, "invalid_upload").await;
        self.http.err_get(&format!("/api/uploads/{}", u.id), 404, "upload_not_found").await;
        assert!(self.staging().is_empty(), "{name}");
        e
    }
    fn staging(&self) -> Vec<String> {
        dir_names_opt(&self.home.join("uploads"))
    }
}

fn packed_dataset(dir: &Path) -> Vec<u8> {
    let cfg = folo_data::synthetic::SyntheticConfig { images: 12, imgsz: 64, seed: 4, ..Default::default() };
    folo_data::synthetic::write_yolo(&cfg, dir, folo_data::ImageFormat::Jpeg(90)).unwrap();
    let mut bytes = Vec::new();
    folo_data::pack::pack(&folo_data::open(dir).unwrap(), &mut bytes).unwrap();
    bytes
}

fn model_bytes(dir: &Path) -> Vec<u8> {
    let p = dir.join("pets.folo");
    save_model_at(&p, "n", &["cat", "dog"], 320, 3);
    std::fs::read(p).unwrap()
}

fn hostile(name: &str, kind: tar::EntryType, link: Option<&str>) -> Vec<u8> {
    let mut h = tar::Header::new_gnu();
    h.as_mut_bytes()[..name.len()].copy_from_slice(name.as_bytes());
    h.set_entry_type(kind);
    h.set_mode(0o644);
    let data: &[u8] = if kind.is_file() { b"pwned" } else { b"" };
    h.set_size(data.len() as u64);
    if let Some(l) = link {
        h.set_link_name_literal(l).unwrap();
    }
    h.set_cksum();
    let mut out = h.as_bytes().to_vec();
    out.extend_from_slice(data);
    out.resize(out.len().div_ceil(512) * 512 + 1024, 0);
    out
}

fn live_router(home: &Path) -> Router {
    let store = RealStore::open(home.to_path_buf()).recheck_every(Duration::ZERO).device("cpu");
    Server::new(Arc::new(store), Options { token: Token::new(TOKEN), ..Options::default() }).router()
}

fn lossy(router: Router, lost: usize, unanswered: usize) -> Router {
    let puts = Arc::new(AtomicUsize::new(0));
    router.layer(axum::middleware::from_fn(move |req: ExtractRequest, next: Next| {
        let puts = puts.clone();
        async move {
            if req.method() != Method::PUT {
                return next.run(req).await;
            }
            let n = puts.fetch_add(1, Ordering::SeqCst);
            if n == lost {
                return (StatusCode::BAD_GATEWAY, "proxy: no upstream").into_response();
            }
            let res = next.run(req).await;
            if n == unanswered {
                return (StatusCode::BAD_GATEWAY, "proxy: upstream reset").into_response();
            }
            res
        }
    }))
}

fn never() -> bool {
    false
}

fn ctl<'a>(progress: &'a mut dyn FnMut(TransferProgress), stop: &'a dyn Fn() -> bool) -> Control<'a> {
    Control { progress, stop, backoff: BACKOFF }
}

fn dl(
    client: &Client,
    uri: &str,
    dest: &Path,
    mut on_p: impl FnMut(TransferProgress),
) -> Result<folo_client::transfer::Downloaded, TransferError> {
    download(client, uri, dest, &mut ctl(&mut on_p, &never))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_packed_dataset_uploaded_in_parts_registers_like_its_source() {
    let t = TestDir::new("uploads-dataset");
    let home = t.join("home");
    let bytes = packed_dataset(&t.join("src"));
    let up = Up::open(home.clone());
    let src: Dataset = up.http.created("/api/datasets", json!({ "path": t.join("src") })).await;

    let req =
        json!({ "kind": "dataset", "name": "Shapes Up!", "fingerprint": "fp-shapes", "bytes": bytes.len() });
    let u = up.start(req).await;
    assert_eq!((u.part, u.received_bytes, u.max_part_bytes), (0, 0, 32 << 20));
    assert!(u.id.starts_with("up_") && up.staging() == [u.id.clone()]);
    let size = bytes.len() / 3 + 1;
    let parts: Vec<&[u8]> = bytes.chunks(size).collect();
    up.part(&u.id, 0, parts[0]).await;
    let a1 = up.part(&u.id, 1, parts[1]).await;
    assert_eq!((a1.part, a1.received_bytes), (2, (2 * size) as u64));
    let retry = up.part(&u.id, 1, parts[1]).await;
    assert_eq!((retry.part, retry.received_bytes), (2, a1.received_bytes));
    let e = up.err_part(&u.id, 1, vec![0; 3], 409, "upload_conflict").await;
    assert!(e.hint.unwrap().contains("send part 2"));
    for n in [0, 3, 7] {
        up.err_part(&u.id, n, parts[2].to_vec(), 409, "upload_conflict").await;
    }
    assert_eq!(up.get(&u.id).await.part, 2);
    up.part(&u.id, 2, parts[2]).await;
    let done = up.complete(&u.id).await;
    let ds = done.dataset.unwrap();
    assert!(done.model.is_none() && ds.name == "Shapes Up!" && ds.path.ends_with("/datasets/shapes-up"));
    assert_eq!((&ds.classes, ds.splits, &ds.stats), (&src.classes, src.splits, &src.stats));
    assert!(up.staging().is_empty());
    up.http.err_get(&format!("/api/uploads/{}", u.id), 404, "upload_not_found").await;

    let shape = |p: ImagePage| {
        p.images.into_iter().map(|i| (i.split, i.width, i.height, i.boxes)).collect::<Vec<_>>()
    };
    assert_eq!(
        shape(up.http.ds_imgs(&src.id, "?limit=1000").await),
        shape(up.http.ds_imgs(&ds.id, "?limit=1000").await)
    );

    let again = json!({ "kind": "dataset", "name": "other name", "fingerprint": "fp-shapes" });
    let ex = up.existing(again.clone()).await;
    assert!(ex.upload.is_none() && ex.existing.unwrap().dataset.unwrap().id == ds.id);
    drop(up);
    let up = Up::open(home);
    assert_eq!(up.existing(again.clone()).await.existing.unwrap().dataset.unwrap().id, ds.id);
    up.start(json!({ "kind": "model", "name": "m", "fingerprint": "fp-shapes" })).await;
    up.http.del(&format!("/api/datasets/{}", ds.id)).await;
    let fresh = up.start(again).await;
    up.del(&fresh.id).await;
    up.http.err_del(&format!("/api/uploads/{}", fresh.id), 404, "upload_not_found").await;
    assert!(!up.staging().contains(&fresh.id));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stream_completed_inside_a_file_can_still_be_finished() {
    let t = TestDir::new("uploads-truncated");
    let bytes = packed_dataset(&t.join("src"));
    let up = Up::open(t.join("home"));
    let u = up.start(json!({ "kind": "dataset", "name": "cut" })).await;
    let mut sent = 0;
    for (cut, at) in
        [(1636, "inside images/train/0000000.jpg"), (bytes.len() - 1024, "after labels/val/0000001.txt")]
    {
        let part = up.get(&u.id).await.part;
        up.parts(&u.id, &bytes[sent..cut], 64 * 1024, part).await;
        sent = cut;
        let e = up.err_complete(&u.id, 409, "upload_conflict").await;
        assert!(e.message.contains(at), "{at}: {}", e.message);
        assert_eq!(up.get(&u.id).await.received_bytes, cut as u64);
    }
    let part = up.get(&u.id).await.part;
    up.parts(&u.id, &bytes[sent..], 64 * 1024, part).await;
    let splits = up.complete(&u.id).await.dataset.unwrap().splits;
    let [tr, va, _] = folo_data::open(t.join("src")).unwrap().split_sizes();
    assert_eq!((splits.train, splits.val), (tr as u64, va as u64));
}

#[tokio::test(flavor = "multi_thread")]
async fn hostile_archives_are_refused_and_leave_nothing() {
    let t = TestDir::new("uploads-hostile");
    let up = Up::open(t.join("home"));
    let outside = t.join("outside.txt");
    let abs = outside.to_string_lossy().replace('\\', "/");
    use tar::EntryType as ET;
    for (name, kind, link, why) in [
        ("../outside.txt", ET::Regular, None, "relative paths"),
        ("images/../../outside.txt", ET::Regular, None, "relative paths"),
        (abs.as_str(), ET::Regular, None, "relative paths"),
        ("/etc/folo-test", ET::Regular, None, "relative paths"),
        ("data.yaml:stream", ET::Regular, None, "relative paths"),
        ("link", ET::Symlink, Some("../outside.txt"), "symbolic link"),
        ("hard", ET::Link, Some("data.yaml"), "hard link"),
        ("fifo", ET::Fifo, None, "special file"),
        ("dev", ET::Char, None, "special file"),
    ] {
        let e = up.reject_ds_part("evil", hostile(name, kind, link)).await;
        assert!(e.message.contains(why), "{name}: {}", e.message);
    }
    assert!(!outside.exists() && !t.join("hard").exists());
    let noise: Vec<u8> = (0..2048u32).map(|i| (i * 7 + 3) as u8).collect();
    assert!(up.reject_ds_part("noise", noise).await.message.contains("not a readable tar archive"));
    assert!(dir_names_opt(&up.home.join("datasets")).is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn entries_that_would_overwrite_each_other_are_refused() {
    let t = TestDir::new("uploads-collide");
    let up = Up::open(t.join("home"));
    for (first, second) in [
        ("images/train/A.jpg", "images/train/a.jpg"),
        ("images/train/b.jpg", "images/train/b.jpg."),
        ("images/train/c.jpg", "images/train/c.jpg "),
        ("Images/train/d.jpg", "images/Train/D.JPG"),
        ("labels/train/e.txt", "labels/train./e.txt"),
    ] {
        let bytes = tar_files(&[("data.yaml", b"names: [x]\n"), (first, b"one"), (second, b"two")]);
        let e = up.reject_ds_part("collide", bytes).await;
        assert!(e.message.contains(first) && e.message.contains(second.trim_end()), "{}", e.message);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_and_a_folder_of_one_name_are_refused() {
    let t = TestDir::new("uploads-file-folder");
    let up = Up::open(t.join("home"));
    let (dir, file) = (tar::EntryType::Directory, tar::EntryType::Regular);
    for (entries, clash) in [
        ([("images/", dir), ("images", file)], "images"),
        ([("x", file), ("x/y.txt", file)], "x"),
        ([("labels/a.txt", file), ("labels/a.txt/b", dir)], "labels/a.txt"),
    ] {
        let mut b = tar::Builder::new(Vec::new());
        for (name, kind) in entries {
            let data: &[u8] = if kind.is_dir() { b"" } else { b"one" };
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(kind);
            h.set_size(data.len() as u64);
            h.set_mode(0o755);
            b.append_data(&mut h, name, data).unwrap();
        }
        let e = up.reject_ds_part("clash", b.into_inner().unwrap()).await;
        assert!(e.message.starts_with(&format!("{clash} is both a file and a folder")), "{}", e.message);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_archive_wrapping_the_dataset_in_a_folder_says_how_to_pack_it() {
    let t = TestDir::new("uploads-wrapped");
    let up = Up::open(t.join("home"));
    let bytes = tar_files(&[("my-set/data.yaml", b"names: [x]\n"), ("my-set/images/train/a.jpg", b"jpg")]);
    let u = up.start(json!({ "kind": "dataset", "name": "wrapped" })).await;
    up.part(&u.id, 0, &bytes).await;
    let e = up.err_complete(&u.id, 400, "unknown_format").await;
    let hint = e.hint.unwrap();
    assert!(
        e.message.contains("its folder 'my-set' holds one")
            && hint.contains("top level")
            && hint.contains("upload it again")
    );
    assert!(dir_names_opt(&up.home.join("datasets")).is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn models_upload_into_the_models_folder() {
    let t = TestDir::new("uploads-model");
    let up = Up::open(t.join("home"));
    let bytes = model_bytes(&t);
    let models = up.home.join("models");

    let m = up
        .upload_req(
            json!({ "kind": "model", "name": "pets n/v2", "fingerprint": "fp-model" }),
            &bytes,
            3 << 20,
        )
        .await
        .model
        .unwrap();
    assert_eq!((m.name.as_str(), m.source), ("pets_n_v2", Some(ModelSource::File)));
    assert!(m.classes == ["cat", "dog"] && std::fs::read(models.join("pets_n_v2.folo")).unwrap() == bytes);
    assert!(up.http.get::<ModelList>("/api/models").await.models.iter().any(|x| x.id == m.id));
    let ex = up.existing(json!({ "kind": "model", "name": "x", "fingerprint": "fp-model" })).await;
    assert_eq!(ex.existing.unwrap().model.unwrap().id, m.id);

    assert_eq!(up.upload_model("pets n/v2", &bytes, 32 << 20).await.name, "pets_n_v2-2");
    std::fs::write(models.join("pets_n_v2-3.folo"), b"someone else's").unwrap();
    assert_eq!(up.upload_model("pets n/v2", &bytes, 32 << 20).await.name, "pets_n_v2-4");
    assert_eq!(std::fs::read(models.join("pets_n_v2-3.folo")).unwrap(), b"someone else's");
    assert!(std::fs::read_dir(&models).unwrap().all(|e| e.unwrap().metadata().unwrap().len() > 0));
    std::fs::remove_file(models.join("pets_n_v2-3.folo")).unwrap();

    let u = up.start(json!({ "kind": "model", "name": "junk" })).await;
    up.parts(&u.id, b"definitely not safetensors", 1024, 0).await;
    let e = up.err_complete(&u.id, 422, "invalid_weights").await;
    assert!(e.message.contains("not a readable .folo file") && !models.join("junk.folo").exists());
    assert!(up.staging().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_a_long_name_uploads() {
    let t = TestDir::new("uploads-model-long");
    let up = Up::open(t.join("home"));
    let m = up.upload_model(&"pets".repeat(80), &model_bytes(&t), 32 << 20).await;
    assert!(m.name.starts_with("petspets") && m.name.len() < 255 && up.staging().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn bad_requests_expiry_and_leftovers() {
    let t = TestDir::new("uploads-misc");
    let home = t.join("home");
    std::fs::create_dir_all(home.join("uploads/up_dead")).unwrap();
    std::fs::write(home.join("uploads/up_dead/data.yaml"), "names: [a]").unwrap();
    let store = RealStore::open(home.clone())
        .recheck_every(Duration::ZERO)
        .device("cpu")
        .upload_idle(Duration::from_millis(300));
    let up = Up { http: Http::from_store(Arc::new(store)), home };
    assert!(up.staging().is_empty());

    up.http
        .err_posts(
            "/api/uploads",
            &[
                (json!({ "kind": "dataset", "name": "  " }), 400, "invalid_body", "name"),
                (json!({ "kind": "model", "name": "m", "format": "yolo" }), 400, "invalid_body", "format"),
                (
                    json!({ "kind": "model", "name": "m", "fingerprint": "f".repeat(129) }),
                    400,
                    "invalid_body",
                    "fingerprint",
                ),
                (json!({ "kind": "folder", "name": "x" }), 422, "invalid_body", ""),
            ],
        )
        .await;
    for (m, uri) in [
        ("GET", "/api/uploads/up_none"),
        ("POST", "/api/uploads/up_none/complete"),
        ("DELETE", "/api/uploads/up_none"),
    ] {
        up.http.err(empty_req(m, uri), 404, "upload_not_found").await;
    }
    up.err_part("up_none", 0, vec![1], 404, "upload_not_found").await;

    let u = up.start(json!({ "kind": "model", "name": "big" })).await;
    let e = up.err_part(&u.id, 0, vec![0; (32 << 20) + 1], 413, "payload_too_large").await;
    assert!(e.hint.unwrap().contains("max_part_bytes"));

    let u = up.start(json!({ "kind": "dataset", "name": "idle" })).await;
    assert!(up.staging().contains(&u.id));
    wait_async("upload expiry", Duration::from_secs(10), || async { up.staging().is_empty().then_some(()) })
        .await;
    up.http.err_get(&format!("/api/uploads/{}", u.id), 404, "upload_not_found").await;
}

#[tokio::test]
async fn the_mock_has_no_uploads() {
    let app = Http::mock_app();
    let e =
        app.err_post("/api/uploads", json!({ "kind": "dataset", "name": "x" }), 501, "not_implemented").await;
    assert!(e.hint.unwrap().contains("--mock"));
    let sys: SystemResponse = app.get("/api/system").await;
    assert!(sys.features.iter().any(|f| f == FEATURE_RUN_CURSORS));
    assert!(!sys.features.iter().any(|f| f == FEATURE_UPLOADS || f == FEATURE_RUN_CHECKPOINT));
}

#[tokio::test(flavor = "multi_thread")]
async fn entries_with_windows_unsafe_names_are_refused() {
    let t = TestDir::new("uploads-windows-unsafe");
    let up = Up::open(t.join("home"));
    for name in [
        "images/train/a?b.png",
        "images/train/a*b.png",
        "images/train/a<b.png",
        "images/train/a>b.png",
        "images/train/a\"b.png",
        "images/train/a|b.png",
        "images/train/Icon\r",
        "images/train/a\tb.png",
        "images/train/NUL",
        "images/train/nul.",
        "images/train/NUL ",
        "NUL/a.png",
        "NUL./a.png",
        "images/train/...",
        "images/train/   ",
        ".../a.png",
        "foo /a.png",
        "foo../a.png",
        "foo ./a.png",
    ] {
        let bytes = tar_files(&[("data.yaml", b"names: [x]\n"), (name, b"one")]);
        if cfg!(windows) {
            up.reject_ds_part("unsafe", bytes).await;
        } else {
            let u = up.start(json!({ "kind": "dataset", "name": "unsafe" })).await;
            up.part(&u.id, 0, &bytes).await;
            up.del(&u.id).await;
        }
    }

    let accepted = [
        "images/train/CON.png",
        "images/train/NUL.png",
        "images/train/aux/a.png",
        "images/train/CON",
        "images/train/aux .txt",
        "com1/a.png",
        "images/train/foo.",
        "images/train/bar ",
        "images/train/dir./a.png",
    ];
    let mut entries: Vec<(&str, &[u8])> = vec![("data.yaml", b"names: [x]\n")];
    entries.extend(accepted.iter().map(|&n| (n, &b"one"[..])));
    let u = up.start(json!({ "kind": "dataset", "name": "safe-names" })).await;
    up.part(&u.id, 0, &tar_files(&entries)).await;
    let stage = up.home.join("uploads").join(&u.id);
    for exp in [
        "images/train/CON.png",
        "images/train/NUL.png",
        "images/train/aux/a.png",
        "images/train/CON",
        "com1/a.png",
    ] {
        assert_eq!(std::fs::read(stage.join(exp)).unwrap(), b"one", "{exp}");
    }
    up.del(&u.id).await;
    assert!(up.staging().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn legacy_persisted_fingerprints_remain_reachable_on_create_upload() {
    let t = TestDir::new("uploads-legacy-fp");
    let home = t.join("home");
    save_model_at(&home.join("models/legacy.folo"), "n", &["cat", "dog"], 320, 3);
    let model_id = Up::open(home.clone()).http.get::<ModelList>("/api/models").await.models[0].id.clone();

    let fps = json!([
        { "kind": "model", "fingerprint": "   ", "id": model_id },
        { "kind": "model", "fingerprint": "legacy\nfp", "id": model_id }
    ]);
    std::fs::write(home.join("uploads.json"), fps.to_string()).unwrap();
    let up = Up::open(home);
    for fp in ["   ", "legacy\nfp"] {
        let res = up.existing(json!({ "kind": "model", "name": "retry", "fingerprint": fp })).await;
        assert_eq!(res.existing.unwrap().model.unwrap().id, model_id, "{fp:?}");
    }
    up.http
        .err_post(
            "/api/uploads",
            json!({ "kind": "model", "name": "new", "fingerprint": "\t" }),
            400,
            "invalid_body",
        )
        .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn upload_parts_require_octet_stream_media_type() {
    let t = TestDir::new("uploads-media-type");
    let up = Up::open(t.join("home"));
    let u = up.start(json!({ "kind": "model", "name": "media-type" })).await;
    let uri = format!("/api/uploads/{}/parts/0", u.id);

    for bad_req in [
        req_h("PUT", &uri, &[(header::CONTENT_TYPE, "text/plain")], b"x".to_vec()),
        req_h("PUT", &uri, &[], b"x".to_vec()),
        req_h(
            "PUT",
            &uri,
            &[(header::CONTENT_TYPE, "application/octet-stream; charset=\"binary")],
            b"x".to_vec(),
        ),
        Request::put(&uri)
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .header(header::CONTENT_TYPE, "text/plain")
            .body(axum::body::Body::from(b"x".to_vec()))
            .unwrap(),
    ] {
        up.http.err(bad_req, 415, "unsupported_media_type").await;
        let st = up.get(&u.id).await;
        assert_eq!((st.part, st.received_bytes), (0, 0));
    }

    let ct = "Application/Octet-Stream; charset=binary; name=\"a;b\"";
    let ok: Upload = up.http.ok(req_h("PUT", &uri, &[(header::CONTENT_TYPE, ct)], b"x".to_vec())).await;
    assert_eq!((ok.part, ok.received_bytes), (1, 1));
}

#[tokio::test(flavor = "multi_thread")]
async fn modified_uploaded_dataset_and_model_are_not_reused_by_fingerprint() {
    let t = TestDir::new("uploads-modified-no-reuse");
    let home = t.join("home");
    let up = Up {
        http: Http::from_store(Arc::new(RealStore::open(home.clone()).device("cpu"))),
        home: home.clone(),
    };

    let tar_bytes = packed_dataset(&t.join("src_ds"));
    let ds_req = json!({ "kind": "dataset", "name": "shapes", "fingerprint": "fp-ds-1" });
    let ds1 = up.upload_req(ds_req.clone(), &tar_bytes, 1 << 20).await.dataset.unwrap();
    assert_eq!(up.existing(ds_req.clone()).await.existing.unwrap().dataset.unwrap().id, ds1.id);

    let first_label =
        std::fs::read_dir(Path::new(&ds1.path).join("labels/train")).unwrap().next().unwrap().unwrap().path();
    std::fs::write(&first_label, "").unwrap();
    let ds2 = up.upload_req(ds_req.clone(), &tar_bytes, 1 << 20).await.dataset.unwrap();
    assert_ne!(ds2.id, ds1.id);
    assert_eq!(up.existing(ds_req).await.existing.unwrap().dataset.unwrap().id, ds2.id);

    let m_bytes = model_bytes(&t);
    let m_req = json!({ "kind": "model", "name": "pets", "fingerprint": "fp-mod-1" });
    let m1 = up.upload_req(m_req.clone(), &m_bytes, 3 << 20).await.model.unwrap();
    assert_eq!(up.existing(m_req.clone()).await.existing.unwrap().model.unwrap().id, m1.id);

    save_model_at(&home.join("models/pets.folo"), "n", &["cat", "dog"], 320, 99);
    let fresh: UploadCreated = up.http.created("/api/uploads", m_req).await;
    assert!(fresh.existing.is_none() && fresh.upload.is_some());
}

#[test]
fn uploads_survive_a_lost_request_and_a_lost_answer() {
    let t = TestDir::new("transfer-up");
    let (home, file) = (t.join("home"), t.join("pets.folo"));
    save_model_at(&file, "n", &["cat", "dog"], 640, 1);
    let bytes = std::fs::read(&file).unwrap();
    assert!(bytes.len() > 8 << 20 && bytes.len() < 16 << 20, "two parts: {}", bytes.len());
    let live = Live::start(lossy(live_router(&home), 0, 1));
    let client = live.client(TOKEN);

    let mut seen = Vec::new();
    let req = CreateUpload {
        kind: UploadKind::Model,
        name: "pets".into(),
        format: DatasetFormat::Auto,
        fingerprint: Some("sha-pets".into()),
        bytes: Some(bytes.len() as u64),
    };
    let mut on_p = |p: TransferProgress| seen.push(p);
    let model =
        upload(&client, &req, |w| w.write_all(&bytes), &mut ctl(&mut on_p, &never)).unwrap().model.unwrap();
    assert_eq!(std::fs::read(home.join("models/pets.folo")).unwrap(), bytes);
    let total = bytes.len() as u64;
    assert_eq!(
        seen,
        [(8 << 20, total), (total, total)].map(|(d, t)| TransferProgress { done_bytes: d, total_bytes: t })
    );
    assert!(dir_names_opt(&home.join("uploads")).is_empty());

    let mut no_send = |_: TransferProgress| panic!("nothing is sent");
    assert_eq!(
        upload(&client, &req, |_| panic!("not produced"), &mut ctl(&mut no_send, &never))
            .unwrap()
            .model
            .unwrap()
            .id,
        model.id
    );

    let mut noop = |_: TransferProgress| {};
    match upload(&Client::new(&live.url), &req, |_| panic!("not produced"), &mut ctl(&mut noop, &never)) {
        Err(TransferError::Failed(e)) => assert_eq!(e.code(), "unauthorized"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_dataset_stream_uploads_and_a_stopped_upload_leaves_nothing() {
    let t = TestDir::new("transfer-ds");
    let home = t.join("home");
    write_shapes(&t.join("src"), 10, 2);
    let ds = folo_data::open(t.join("src")).unwrap();
    let live = Live::start(live_router(&home));
    let client = live.client(TOKEN);

    let req = CreateUpload {
        kind: UploadKind::Dataset,
        name: "shapes".into(),
        format: DatasetFormat::Yolo,
        fingerprint: None,
        bytes: Some(folo_data::pack::packed_len(&ds).unwrap()),
    };
    let mut ctl = Control { progress: &mut |_| {}, stop: &never, backoff: BACKOFF };
    let pack = |w: &mut dyn Write| folo_data::pack::pack(&ds, w).map(|_| ()).map_err(std::io::Error::other);
    let done = upload(&client, &req, pack, &mut ctl).unwrap().dataset.unwrap();
    let [train, val, _] = ds.split_sizes();
    assert_eq!(
        (done.format, done.classes, done.splits.train, done.splits.val),
        (DatasetFormat::Yolo, ds.classes, train as u64, val as u64)
    );

    let parts = Arc::new(AtomicBool::new(false));
    let sent = parts.clone();
    let mut progress = move |_: TransferProgress| sent.store(true, Ordering::SeqCst);
    let stop = move || parts.load(Ordering::SeqCst);
    let mut ctl = Control { progress: &mut progress, stop: &stop, backoff: BACKOFF };
    let big = vec![7u8; (8 << 20) + 10];
    let model = CreateUpload {
        kind: UploadKind::Model,
        name: "big".into(),
        format: DatasetFormat::Auto,
        fingerprint: None,
        bytes: None,
    };
    assert!(matches!(upload(&client, &model, |w| w.write_all(&big), &mut ctl), Err(TransferError::Stopped)));
    assert!(dir_names_opt(&home.join("uploads")).is_empty());
}

#[test]
fn downloads_in_parts_start_over_when_the_file_is_replaced() {
    let t = TestDir::new("transfer-down");
    let home = t.join("home");
    let path = home.join("models/pets.folo");
    save_model_at(&path, "n", &["cat", "dog"], 640, 1);
    let live = Live::start(live_router(&home));
    let client = live.client(TOKEN);
    let uri = format!("/models/{}/weights", client.get::<ModelList>("/models").unwrap().models[0].id);
    let dest = t.join("out/pets.folo");
    std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
    let leftovers = || dir_names(dest.parent().unwrap()).len();

    let mut parts = 0;
    let first = dl(&client, &uri, &dest, |_| parts += 1).unwrap();
    let on_disk = std::fs::read(&path).unwrap();
    assert!(std::fs::read(&dest).unwrap() == on_disk && first.etag.starts_with('"'));
    assert_eq!((first.bytes, parts, leftovers()), (on_disk.len() as u64, 2, 1));

    let mut replaced = false;
    let second = dl(&client, &uri, &dest, |_| {
        if !std::mem::replace(&mut replaced, true) {
            save_model_at(&path, "n", &["cat", "dog"], 640, 2);
        }
    })
    .unwrap();
    let new = std::fs::read(&path).unwrap();
    assert!(
        new != on_disk
            && std::fs::read(&dest).unwrap() == new
            && second.etag != first.etag
            && leftovers() == 1
    );

    let (mut seed, mut seen) = (10, Vec::new());
    let racing = dl(&client, &uri, &dest, |p| {
        seen.push(p.done_bytes);
        if p.done_bytes < p.total_bytes {
            seed += 1;
            save_model_at(&path, "n", &["cat", "dog"], 640, seed);
        }
    })
    .unwrap();
    assert!(std::fs::read(&dest).unwrap() == std::fs::read(&path).unwrap() && leftovers() == 1);
    assert_eq!(seen, [PART_BYTES, racing.bytes]);

    save_model_at(&path, "s", &["cat", "dog"], 640, 3);
    let large = std::fs::read(&path).unwrap();
    assert!(large.len() as u64 > 3 * PART_BYTES);
    let mut seen = Vec::new();
    let third = dl(&client, &uri, &dest, |p| seen.push((p.done_bytes, p.total_bytes))).unwrap();
    let len = large.len() as u64;
    assert_eq!(seen, [(PART_BYTES, len), (len, len)]);
    assert!(third.bytes == len && std::fs::read(&dest).unwrap() == large && leftovers() == 1);

    let out = dest.parent().unwrap();
    std::fs::write(out.join(".pets.folo.4242.0.download"), b"half").unwrap();
    std::fs::write(out.join(".keep"), b"").unwrap();
    folo_client::transfer::remove_partial(out);
    assert!(out.join(".keep").exists() && dest.exists() && leftovers() == 2);
    std::fs::remove_file(out.join(".keep")).unwrap();
    folo_client::transfer::remove_partial(&t.join("no-such-dir"));

    let other = t.join("out/other.folo");
    assert!(matches!(
        download(&client, &uri, &other, &mut ctl(&mut |_| {}, &|| true)),
        Err(TransferError::Stopped)
    ));
    match dl(&client, "/models/m_none/weights", &other, |_| {}) {
        Err(TransferError::Failed(e)) => assert_eq!(e.code(), "model_not_found"),
        r => panic!("{r:?}"),
    }
    assert!(!other.exists() && leftovers() == 1);
}

#[test]
fn streaming_download_rewinds_partial_bytes_before_retrying() {
    let t = TestDir::new("transfer-stream-rewind");
    let part = PART_BYTES as usize;
    let payload: Vec<u8> = (0..(part + 128 * 1024)).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    let total = payload.len();

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let body = payload.clone();
    let server_thread = std::thread::spawn(move || {
        for (start, end, trunc) in [
            (0, part, None),
            (part, total, Some(64 * 1024)),
            (part, total, Some(16 * 1024)),
            (part, total, None),
        ] {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.read(&mut [0u8; 2048]);
            let slice = &body[start..end];
            let head = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{total}\r\nETag: \"v-stream\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                end - 1,
                slice.len(),
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(trunc.map_or(slice, |n| &slice[..n]));
            let _ = stream.flush();
        }
    });

    let dest = t.join("weights.folo");
    let got = dl(&Client::new(&format!("http://{addr}")), "/models/m_1/weights", &dest, |_| {}).unwrap();
    server_thread.join().unwrap();
    assert_eq!((got.bytes, got.etag.as_str()), (total as u64, "\"v-stream\""));
    assert_eq!(std::fs::read(&dest).unwrap(), payload);
}
