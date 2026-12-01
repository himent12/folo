//! `folo_client::transfer` against a real server on a loopback port: uploads in parts through a proxy that loses
//! a request and an answer, fingerprints, stops, and downloads in `Range` parts, also of a file replaced mid-fetch.

mod common;

use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::extract::Request;
use axum::http::{Method, StatusCode};
use axum::middleware::Next;
use axum::response::IntoResponse;
use common::{save_model_at, write_shapes};
use folo_client::Client;
use folo_client::transfer::{Control, PART_BYTES, TransferError, download, upload};
use folo_server::api::*;
use folo_server::{Options, RealStore, Server, Token};
use folo_test_support::TestDir;

const TOKEN: &str = "worker-token";
const BACKOFF: Duration = Duration::from_millis(10);

struct Live {
    url: String,
    rt: Option<tokio::runtime::Runtime>,
}

impl Live {
    fn start(router: Router) -> Self {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        rt.spawn(async move { axum::serve(listener, router).await.unwrap() });
        Self { url, rt: Some(rt) }
    }
    fn client(&self) -> Client {
        Client::new(&self.url).token(TOKEN)
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
    }
}

fn server(home: &Path) -> Router {
    let store = RealStore::open(home.to_path_buf()).recheck_every(Duration::ZERO).device("cpu");
    Server::new(Arc::new(store), Options { token: Token::new(TOKEN), ..Options::default() }).router()
}

fn lossy(router: Router, lost: usize, unanswered: usize) -> Router {
    let puts = Arc::new(AtomicUsize::new(0));
    router.layer(axum::middleware::from_fn(move |req: Request, next: Next| {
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

fn staging(home: &Path) -> usize {
    std::fs::read_dir(home.join("uploads")).map_or(0, |rd| rd.count())
}

#[test]
fn uploads_survive_a_lost_request_and_a_lost_answer() {
    let t = TestDir::new("transfer-up");
    let (home, file) = (t.join("home"), t.join("pets.folo"));
    save_model_at(&file, "n", &["cat", "dog"], 640, 1);
    let bytes = std::fs::read(&file).unwrap();
    assert!(bytes.len() > 8 << 20 && bytes.len() < 16 << 20, "two parts: {}", bytes.len());
    let live = Live::start(lossy(server(&home), 0, 1));
    let client = live.client();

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
    assert_eq!(staging(&home), 0);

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
    let live = Live::start(server(&home));
    let client = live.client();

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
    assert_eq!(staging(&home), 0);
}

#[test]
fn downloads_in_parts_start_over_when_the_file_is_replaced() {
    let t = TestDir::new("transfer-down");
    let home = t.join("home");
    let path = home.join("models/pets.folo");
    save_model_at(&path, "n", &["cat", "dog"], 640, 1);
    let live = Live::start(server(&home));
    let client = live.client();
    let uri = format!("/models/{}/weights", client.get::<ModelList>("/models").unwrap().models[0].id);
    let dest = t.join("out/pets.folo");
    std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
    let leftovers = || std::fs::read_dir(dest.parent().unwrap()).unwrap().count();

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
