//! `/api/uploads` on the real store (part protocol, hostile archives, model uploads, fingerprints, expiry)
//! and `folo_client::transfer` against a live loopback server (lossy retries, stops, `Range` downloads).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::extract::Request as ExtractRequest;
use axum::http::{Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::IntoResponse;
use folo_client::Client;
use folo_client::transfer::{Control, PART_BYTES, TransferError, download, upload};
use folo_server::api::*;
use folo_server::{Options, RealStore, Server, Token};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::common::{
    Http, Live, dir_names_opt, empty_req, put_bytes_req, req_h, save_model_at, tar_files, wait_async,
    write_files, write_shapes,
};

const TOKEN: &str = "worker-token";
const BACKOFF: Duration = Duration::from_millis(10);

struct Up {
    http: Http,
    home: PathBuf,
}

impl Up {
    crate::test_fns! {
        fn open(home: PathBuf) -> Self => Self { http: Http::real_cpu(&home).0, home };
        fn staging(&self) -> Vec<String> => dir_names_opt(&self.home.join("uploads"));
        async fn start(&self, body: Value) -> Upload => { let c: UploadCreated = self.http.created("/api/uploads", body).await; assert!(c.existing.is_none()); c.upload.unwrap() };
        async fn existing(&self, body: Value) -> UploadCreated => self.http.post_ok("/api/uploads", body).await;
        async fn part(&self, id: &str, n: u32, data: &[u8]) -> Upload => self.http.put_bytes(&format!("/api/uploads/{id}/parts/{n}"), data.to_vec()).await;
        async fn get(&self, id: &str) -> Upload => self.http.get(&format!("/api/uploads/{id}")).await;
        async fn complete(&self, id: &str) -> Uploaded => self.http.post_empty_created(&format!("/api/uploads/{id}/complete")).await;
        async fn del(&self, id: &str) => self.http.del(&format!("/api/uploads/{id}")).await;
        async fn err_part(&self, id: &str, n: u32, data: Vec<u8>, st: u16, code: &str) -> ApiError => self.http.err(put_bytes_req(&format!("/api/uploads/{id}/parts/{n}"), data), st, code).await;
        async fn err_complete(&self, id: &str, st: u16, code: &str) -> ApiError => self.http.err(empty_req("POST", &format!("/api/uploads/{id}/complete")), st, code).await;
        async fn upload_req(&self, req: Value, bytes: &[u8], part_size: usize) -> Uploaded => { let u = self.start(req).await; self.parts(&u.id, bytes, part_size, 0).await; self.complete(&u.id).await };
    }
    async fn parts(&self, id: &str, bytes: &[u8], size: usize, from: u32) -> Upload {
        let mut last = None;
        for (i, chunk) in bytes.chunks(size).enumerate() {
            last = Some(self.part(id, from + i as u32, chunk).await);
        }
        last.unwrap()
    }
    async fn reject_ds_part(&self, name: &str, data: Vec<u8>) -> ApiError {
        let u = self.start(json!({ "kind": "dataset", "name": name })).await;
        let e = self.err_part(&u.id, 0, data, 422, "invalid_upload").await;
        self.http.err_get(&format!("/api/uploads/{}", u.id), 404, "upload_not_found").await;
        assert!(self.staging().is_empty(), "{name}");
        e
    }
}

fn packed_dataset(dir: &Path) -> Vec<u8> {
    let cfg = folo_data::synthetic::SyntheticConfig { images: 12, imgsz: 64, seed: 4, ..Default::default() };
    folo_data::synthetic::write_yolo(&cfg, dir, folo_data::ImageFormat::Jpeg(90)).unwrap();
    let mut bytes = Vec::new();
    folo_data::pack::pack(&folo_data::open(dir).unwrap(), &mut bytes).unwrap();
    bytes
}

crate::test_fns! {
    fn model_bytes(dir: &Path) -> Vec<u8> => { let p = dir.join("pets.folo"); save_model_at(&p, "n", &["cat", "dog"], 320, 3); std::fs::read(p).unwrap() };
    fn live_router(home: &Path) -> Router => Server::new(Arc::new(RealStore::open(home.to_path_buf()).recheck_every(Duration::ZERO).device("cpu")), Options { token: Token::new(TOKEN), ..Options::default() }).router();
    fn never() -> bool => false;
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
async fn dataset_and_model_uploads_parts_truncation_and_fingerprints() {
    let t = TestDir::new("uploads-ds-model");
    let home = t.join("home");
    let bytes = packed_dataset(&t.join("src"));
    let up = Up::open(home.clone());
    let src: Dataset = up.http.created("/api/datasets", json!({ "path": t.join("src") })).await;

    // Dataset multipart upload: idempotent retry, conflict on wrong part, completion, and fingerprint reuse.
    let u = up.start(json!({ "kind": "dataset", "name": "Shapes Up!", "fingerprint": "fp-shapes", "bytes": bytes.len() })).await;
    let size = bytes.len() / 3 + 1;
    let parts: Vec<&[u8]> = bytes.chunks(size).collect();
    up.part(&u.id, 0, parts[0]).await;
    let a1 = up.part(&u.id, 1, parts[1]).await;
    assert_eq!(up.part(&u.id, 1, parts[1]).await.received_bytes, a1.received_bytes);
    assert!(
        up.err_part(&u.id, 1, vec![0; 3], 409, "upload_conflict").await.hint.unwrap().contains("send part 2")
    );
    up.err_part(&u.id, 3, parts[2].to_vec(), 409, "upload_conflict").await;
    up.part(&u.id, 2, parts[2]).await;
    let ds = up.complete(&u.id).await.dataset.unwrap();
    assert_eq!((&ds.classes, ds.splits, &ds.stats), (&src.classes, src.splits, &src.stats));
    assert!(up.staging().is_empty());

    let again = json!({ "kind": "dataset", "name": "other", "fingerprint": "fp-shapes" });
    assert_eq!(up.existing(again.clone()).await.existing.unwrap().dataset.unwrap().id, ds.id);
    // Modifying uploaded dataset invalidates fingerprint reuse.
    let first_lbl =
        std::fs::read_dir(Path::new(&ds.path).join("labels/train")).unwrap().next().unwrap().unwrap().path();
    std::fs::write(&first_lbl, "").unwrap();
    let ds2 = up.upload_req(again.clone(), &bytes, 1 << 20).await.dataset.unwrap();
    assert_ne!(ds2.id, ds.id);
    up.http.ds_del(&ds2.id).await;
    let fresh = up.start(again).await;
    up.del(&fresh.id).await;
    up.http.err_del(&format!("/api/uploads/{}", fresh.id), 404, "upload_not_found").await;

    // Truncated stream completed mid-file returns 409 conflict and still finishes once remaining bytes arrive.
    let ut = up.start(json!({ "kind": "dataset", "name": "cut" })).await;
    up.parts(&ut.id, &bytes[..1636], 64 * 1024, 0).await;
    assert!(
        up.err_complete(&ut.id, 409, "upload_conflict")
            .await
            .message
            .contains("inside images/train/0000000.jpg")
    );
    let next_part = up.get(&ut.id).await.part;
    up.parts(&ut.id, &bytes[1636..], 64 * 1024, next_part).await;
    assert_eq!(up.complete(&ut.id).await.dataset.unwrap().splits, src.splits);

    // Model uploads: naming collision numbering, invalid weights 422, legacy/modified fingerprints.
    let mbytes = model_bytes(&t);
    let m = up
        .upload_req(
            json!({ "kind": "model", "name": "pets n/v2", "fingerprint": "fp-mod" }),
            &mbytes,
            3 << 20,
        )
        .await
        .model
        .unwrap();
    assert_eq!((m.name.as_str(), m.source), ("pets_n_v2", Some(ModelSource::File)));
    let ex =
        up.existing(json!({ "kind": "model", "name": "x", "fingerprint": "fp-mod" })).await.existing.unwrap();
    assert_eq!(ex.model.unwrap().id, m.id);
    let m2 = up
        .upload_req(json!({ "kind": "model", "name": "pets n/v2" }), &mbytes, 32 << 20)
        .await
        .model
        .unwrap();
    assert_eq!(m2.name, "pets_n_v2-2");
    save_model_at(&home.join("models/pets_n_v2.folo"), "n", &["cat", "dog"], 320, 99);
    let c: UploadCreated = up
        .http
        .created("/api/uploads", json!({ "kind": "model", "name": "x", "fingerprint": "fp-mod" }))
        .await;
    assert!(c.existing.is_none());

    let junk = up.start(json!({ "kind": "model", "name": "junk" })).await;
    up.parts(&junk.id, b"not safetensors", 1024, 0).await;
    up.err_complete(&junk.id, 422, "invalid_weights").await;
    up.http
        .err_post(
            "/api/uploads",
            json!({ "kind": "model", "name": "n", "fingerprint": "\t" }),
            400,
            "invalid_body",
        )
        .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn uploads_security_validation_media_type_expiry_and_mock() {
    let t = TestDir::new("uploads-sec-misc");
    let home = t.join("home");
    write_files(&home, &[("uploads/up_dead/data.yaml", "names: [a]")]);
    let store = RealStore::open(home.clone())
        .recheck_every(Duration::ZERO)
        .device("cpu")
        .upload_idle(Duration::from_millis(300));
    let up = Up { http: Http::from_store(Arc::new(store)), home };
    assert!(up.staging().is_empty());

    // Hostile tar entries, case collisions, file/dir clashes, and wrapped archive.
    use tar::EntryType as ET;
    for (name, kind, link, why) in [
        ("../outside.txt", ET::Regular, None, "relative paths"),
        ("link", ET::Symlink, Some("../outside.txt"), "symbolic link"),
        ("hard", ET::Link, Some("data.yaml"), "hard link"),
        ("fifo", ET::Fifo, None, "special file"),
    ] {
        assert!(up.reject_ds_part("evil", hostile(name, kind, link)).await.message.contains(why), "{name}");
    }
    assert!(up.reject_ds_part("noise", vec![7u8; 2048]).await.message.contains("not a readable tar archive"));
    let e = up
        .reject_ds_part(
            "collide",
            tar_files(&[
                ("data.yaml", b"names: [x]\n"),
                ("images/train/A.jpg", b"1"),
                ("images/train/a.jpg", b"2"),
            ]),
        )
        .await;
    assert!(e.message.contains("images/train/A.jpg"), "{}", e.message);
    let mut tb = tar::Builder::new(Vec::new());
    for (name, kind) in [("images/", ET::Directory), ("images", ET::Regular)] {
        let mut h = tar::Header::new_gnu();
        h.set_entry_type(kind);
        h.set_size(if kind.is_dir() { 0 } else { 1 });
        h.set_mode(0o755);
        tb.append_data(&mut h, name, if kind.is_dir() { &[][..] } else { &b"x"[..] }).unwrap();
    }
    assert!(
        up.reject_ds_part("clash", tb.into_inner().unwrap())
            .await
            .message
            .starts_with("images is both a file and a folder")
    );

    let wrapped = tar_files(&[("my-set/data.yaml", b"names: [x]\n"), ("my-set/images/train/a.jpg", b"jpg")]);
    let uw = up.start(json!({ "kind": "dataset", "name": "wrapped" })).await;
    up.part(&uw.id, 0, &wrapped).await;
    assert!(
        up.err_complete(&uw.id, 400, "unknown_format")
            .await
            .message
            .contains("its folder 'my-set' holds one")
    );

    // Media type 415 enforcement, bad requests, 404s, 413 part limit, and idle expiry.
    let um = up.start(json!({ "kind": "model", "name": "mt" })).await;
    let uri = format!("/api/uploads/{}/parts/0", um.id);
    up.http
        .err(
            req_h("PUT", &uri, &[(header::CONTENT_TYPE, "text/plain")], b"x".to_vec()),
            415,
            "unsupported_media_type",
        )
        .await;
    up.del(&um.id).await;

    up.http
        .err_posts(
            "/api/uploads",
            &[
                (json!({ "kind": "dataset", "name": "  " }), 400, "invalid_body", "name"),
                (json!({ "kind": "folder", "name": "x" }), 422, "invalid_body", ""),
            ],
        )
        .await;
    up.http.err_get("/api/uploads/up_none", 404, "upload_not_found").await;
    let ub = up.start(json!({ "kind": "model", "name": "big" })).await;
    assert!(
        up.err_part(&ub.id, 0, vec![0; (32 << 20) + 1], 413, "payload_too_large")
            .await
            .hint
            .unwrap()
            .contains("max_part_bytes")
    );
    up.del(&ub.id).await;

    let ui = up.start(json!({ "kind": "dataset", "name": "idle" })).await;
    wait_async("upload expiry", Duration::from_secs(10), || async { up.staging().is_empty().then_some(()) })
        .await;
    up.http.err_get(&format!("/api/uploads/{}", ui.id), 404, "upload_not_found").await;
}

#[test]
fn transfer_uploads_downloads_retries_stops_and_rewind() {
    let t = TestDir::new("transfer-e2e");
    let (home, file) = (t.join("home"), t.join("pets.folo"));
    save_model_at(&file, "n", &["cat", "dog"], 640, 1);
    let bytes = std::fs::read(&file).unwrap();
    let live = Live::start(lossy(live_router(&home), 0, 1));
    let client = live.client(TOKEN);

    // 1. Lossy model upload retries lost request + lost answer, reuses fingerprint, enforces token.
    let mk = |kind, name: &str, format, fp: Option<&str>, bytes| CreateUpload {
        kind,
        name: name.into(),
        format,
        fingerprint: fp.map(Into::into),
        bytes,
    };
    let mut seen = Vec::new();
    let req = mk(UploadKind::Model, "pets", DatasetFormat::Auto, Some("sha-pets"), Some(bytes.len() as u64));
    let mut on_p = |p: TransferProgress| seen.push(p);
    let model =
        upload(&client, &req, |w| w.write_all(&bytes), &mut ctl(&mut on_p, &never)).unwrap().model.unwrap();
    assert_eq!(std::fs::read(home.join("models/pets.folo")).unwrap(), bytes);
    let total = bytes.len() as u64;
    assert_eq!(
        seen,
        [(8 << 20, total), (total, total)].map(|(d, t)| TransferProgress { done_bytes: d, total_bytes: t })
    );
    assert_eq!(
        upload(&client, &req, |_| panic!("not produced"), &mut ctl(&mut |_| panic!(), &never))
            .unwrap()
            .model
            .unwrap()
            .id,
        model.id
    );
    assert!(
        matches!(upload(&Client::new(&live.url), &req, |_| panic!(), &mut ctl(&mut |_| {}, &never)), Err(TransferError::Failed(e)) if e.code() == "unauthorized")
    );

    // 2. Streaming dataset upload + stopped upload cleanup.
    write_shapes(&t.join("src"), 8, 2);
    let ds = folo_data::open(t.join("src")).unwrap();
    let ds_req = mk(
        UploadKind::Dataset,
        "shapes",
        DatasetFormat::Yolo,
        None,
        Some(folo_data::pack::packed_len(&ds).unwrap()),
    );
    let done = upload(
        &client,
        &ds_req,
        |w| folo_data::pack::pack(&ds, w).map(|_| ()).map_err(std::io::Error::other),
        &mut ctl(&mut |_| {}, &never),
    )
    .unwrap()
    .dataset
    .unwrap();
    assert_eq!(done.splits.train, ds.split_sizes()[0] as u64);

    let hit = Arc::new(AtomicBool::new(false));
    let hit2 = hit.clone();
    let mut on_part = move |_: TransferProgress| hit2.store(true, Ordering::SeqCst);
    let stop = move || hit.load(Ordering::SeqCst);
    let big_req = mk(UploadKind::Model, "big", DatasetFormat::Auto, None, None);
    assert!(matches!(
        upload(&client, &big_req, |w| w.write_all(&vec![7u8; (8 << 20) + 10]), &mut ctl(&mut on_part, &stop)),
        Err(TransferError::Stopped)
    ));
    assert!(dir_names_opt(&home.join("uploads")).is_empty());

    // 3. Parted download restarts on concurrent replacement, remove_partial, stop & 404.
    let uri = format!("/models/{}/weights", model.id);
    let dest = t.join("out/pets.folo");
    std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
    let first = dl(&client, &uri, &dest, |_| {}).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), bytes);
    let mut replaced = false;
    let second = dl(&client, &uri, &dest, |_| {
        if !std::mem::replace(&mut replaced, true) {
            save_model_at(&home.join("models/pets.folo"), "n", &["cat", "dog"], 640, 2);
        }
    })
    .unwrap();
    assert!(
        second.etag != first.etag
            && std::fs::read(&dest).unwrap() == std::fs::read(home.join("models/pets.folo")).unwrap()
    );
    assert!(
        matches!(dl(&client, "/models/m_none/weights", &t.join("out/x.folo"), |_| {}), Err(TransferError::Failed(e)) if e.code() == "model_not_found")
    );

    // 4. Streaming download rewinds partial bytes on truncated 206 responses before retrying.
    let part = PART_BYTES as usize;
    let payload: Vec<u8> = (0..(part + 128 * 1024)).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    let ptotal = payload.len();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let body = payload.clone();
    let srv = std::thread::spawn(move || {
        for (start, end, trunc) in [(0, part, None), (part, ptotal, Some(64 * 1024)), (part, ptotal, None)] {
            let (mut s, _) = listener.accept().unwrap();
            let _ = s.read(&mut [0u8; 2048]);
            let slice = &body[start..end];
            let head = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{ptotal}\r\nETag: \"v-stream\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                end - 1,
                slice.len()
            );
            let _ = s.write_all(head.as_bytes());
            let _ = s.write_all(trunc.map_or(slice, |n| &slice[..n]));
        }
    });
    let rdest = t.join("rewound.folo");
    let got = dl(&Client::new(&format!("http://{addr}")), "/models/m_1/weights", &rdest, |_| {}).unwrap();
    srv.join().unwrap();
    assert_eq!((got.bytes, std::fs::read(&rdest).unwrap()), (ptotal as u64, payload));
}
