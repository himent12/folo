use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::http::StatusCode;
use folo_api::{CreateUpload, DatasetFormat, UploadKind};
use folo_test_support::TestDir;

use super::fingerprints::Fingerprints;
use super::pipe::{Finish, Pipe, UnpackGuard};
use super::{MAX_PART_BYTES, Uploads};

fn create_req(kind: UploadKind, name: &str) -> CreateUpload {
    CreateUpload { kind, name: name.into(), format: DatasetFormat::Auto, fingerprint: None, bytes: None }
}

fn raw_tar_entry(name: &str, data: &[u8]) -> Vec<u8> {
    let mut h = tar::Header::new_gnu();
    h.as_mut_bytes()[..name.len()].copy_from_slice(name.as_bytes());
    h.set_entry_type(tar::EntryType::Regular);
    h.set_mode(0o644);
    h.set_size(data.len() as u64);
    h.set_cksum();
    let mut out = h.as_bytes().to_vec();
    out.extend_from_slice(data);
    out.resize(out.len().div_ceil(512) * 512 + 1024, 0);
    out
}

fn staging_entries(data_dir: &Path) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(data_dir.join("uploads")) else { return Vec::new() };
    rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect()
}

#[test]
fn fingerprints_cache_reads_uploads_json_once() {
    let dir = TestDir::new("uploads-fp-cache");
    let uploads = Uploads::open(dir.path());
    assert_eq!(uploads.known(UploadKind::Model, "fp1"), None);
    assert_eq!(uploads.known.disk_reads.load(Ordering::Relaxed), 1);

    for (id, sha) in [("m_1", "sha-1"), ("m_2", "sha-2")] {
        uploads.remember(UploadKind::Model, "fp1", id, Some(sha.into()));
        let k = uploads.known(UploadKind::Model, "fp1").unwrap();
        assert_eq!((k.id.as_str(), k.content.as_deref()), (id, Some(sha)));
    }
    assert_eq!(uploads.known.disk_reads.load(Ordering::Relaxed), 1);
    uploads.shutdown();

    let reopened = Uploads::open(dir.path());
    let k = reopened.known(UploadKind::Model, "fp1").unwrap();
    assert_eq!((k.id.as_str(), k.content.as_deref()), ("m_2", Some("sha-2")));
    assert_eq!(reopened.known.disk_reads.load(Ordering::Relaxed), 1);
    reopened.shutdown();

    let bad = TestDir::new("uploads-fp-ioerr");
    std::fs::create_dir(bad.join("uploads.json")).unwrap();
    let fp = Fingerprints::new(bad.join("uploads.json"));
    assert_eq!((fp.find(UploadKind::Model, "fp1"), fp.find(UploadKind::Model, "fp1")), (None, None));
    assert_eq!(fp.disk_reads.load(Ordering::Relaxed), 2);
}

#[test]
fn open_cleans_leftover_sessions_and_stale_temp_files() {
    let dir = TestDir::new("uploads-open-cleanup");
    std::fs::create_dir_all(dir.join("uploads/up_leftover")).unwrap();
    std::fs::write(dir.join("uploads/up_leftover/partial.bin"), b"abc").unwrap();
    let (stale_tmp, backup_tmp, unrelated) =
        (dir.join(".uploads.json.99999.0.tmp"), dir.join(".uploads.json.backup.tmp"), dir.join("keep.txt"));
    for p in [&stale_tmp, &backup_tmp, &unrelated] {
        std::fs::write(p, b"x").unwrap();
    }

    let uploads = Uploads::open(dir.path());
    assert!(
        staging_entries(dir.path()).is_empty()
            && !stale_tmp.exists()
            && backup_tmp.exists()
            && unrelated.exists()
    );
    uploads.shutdown();
}

#[test]
fn upload_sweeper_wakes_and_shuts_down_promptly() {
    let dir = TestDir::new("uploads-sweeper-wake");
    let uploads = Uploads::open(dir.path());
    let t0 = Instant::now();
    uploads.shutdown();
    assert!(t0.elapsed() < Duration::from_secs(2) && uploads.sweeper_thread.lock().unwrap().is_none());
}

#[test]
fn put_over_max_part_bytes_returns_413_with_hint_and_preserves_session() {
    let dir = TestDir::new("uploads-size-limit");
    let uploads = Uploads::open(dir.path());
    let u = uploads.create(&create_req(UploadKind::Model, "weights")).unwrap();

    let err = uploads.put(&u.id, 0, Bytes::from(vec![0u8; MAX_PART_BYTES + 1])).unwrap_err();
    assert_eq!((err.status, err.body.code.as_str()), (StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large"));
    assert!(err.body.hint.as_deref().is_some_and(|h| h.contains("max_part_bytes")));

    let updated = uploads.put(&u.id, 0, Bytes::from_static(b"hello")).unwrap();
    assert_eq!((updated.part, updated.received_bytes), (1, 5));
    uploads.delete(&u.id).unwrap();
    assert!(staging_entries(dir.path()).is_empty());
    uploads.shutdown();
}

#[test]
fn path_traversal_and_midstream_failure_clean_staging_dir() {
    let dir = TestDir::new("uploads-traversal-cleanup");
    let uploads = Uploads::open(dir.path());

    for bad_name in [
        "../escape.txt",
        "a/../../escape.txt",
        "/etc/passwd",
        r"..\escape.txt",
        r"\escape.txt",
        r"a\..\escape.txt",
        "a:stream",
    ] {
        let u = uploads.create(&create_req(UploadKind::Dataset, "bad")).unwrap();
        let mut archive = raw_tar_entry("data.yaml", b"names: [cat]\n");
        archive.truncate(archive.len() - 1024);
        archive.extend_from_slice(&raw_tar_entry(bad_name, b"evil"));
        let err = uploads.put(&u.id, 0, Bytes::from(archive)).unwrap_err();
        assert_eq!(
            (err.status, err.body.code.as_str()),
            (StatusCode::UNPROCESSABLE_ENTITY, "invalid_upload"),
            "{bad_name}: {err}"
        );
        assert!(staging_entries(dir.path()).is_empty(), "{bad_name}");
        assert_eq!(uploads.get(&u.id).unwrap_err().status, StatusCode::NOT_FOUND);
    }

    let ok = uploads.create(&create_req(UploadKind::Dataset, "backslash-ok")).unwrap();
    uploads.put(&ok.id, 0, Bytes::from(raw_tar_entry(r"images/train/camera\left.jpg", b"jpg"))).unwrap();
    drop(uploads.finish(&ok.id).unwrap());
    assert!(staging_entries(dir.path()).is_empty());
    uploads.shutdown();
}

#[test]
fn aborted_mid_file_and_dropped_finished_clean_up_temp_files() {
    let dir = TestDir::new("uploads-abort-cleanup");
    let uploads = Uploads::open(dir.path());

    let u = uploads.create(&create_req(UploadKind::Dataset, "halfway")).unwrap();
    let mut header = tar::Header::new_gnu();
    header.set_path("images/train/a.jpg").unwrap();
    header.set_entry_type(tar::EntryType::Regular);
    header.set_mode(0o644);
    header.set_size(4096);
    header.set_cksum();
    let mut partial = header.as_bytes().to_vec();
    partial.extend_from_slice(&[0xAB; 256]);
    uploads.put(&u.id, 0, Bytes::from(partial)).unwrap();
    assert_eq!(staging_entries(dir.path()), vec![u.id.clone()]);
    uploads.delete(&u.id).unwrap();
    assert!(staging_entries(dir.path()).is_empty());

    let m = uploads.create(&create_req(UploadKind::Model, "aborted-model")).unwrap();
    uploads.put(&m.id, 0, Bytes::from_static(b"not-a-folo-file")).unwrap();
    let finished = uploads.finish(&m.id).unwrap();
    assert!(finished.file().exists());
    drop(finished);
    assert!(staging_entries(dir.path()).is_empty());
    uploads.shutdown();
}

#[test]
fn unpack_guard_prevents_pipe_deadlock_on_panic() {
    let pipe = Arc::new(Pipe::default());
    let wp = pipe.clone();
    let _ = std::thread::spawn(move || {
        let _guard = UnpackGuard::new(wp);
        panic!("simulated unpacker panic");
    })
    .join();
    assert_eq!(pipe.feed(Bytes::from_static(b"data")).unwrap_err().status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(matches!(pipe.finish(), Finish::Failed(err) if err.status == StatusCode::INTERNAL_SERVER_ERROR));
}

#[test]
fn check_rejects_bad_names_and_blank_or_control_fingerprints() {
    let dir = TestDir::new("uploads-check-validation");
    std::fs::write(
        dir.join("uploads.json"),
        serde_json::json!([
            { "kind": "model", "fingerprint": "fp", "id": "m_trimmed" },
            { "kind": "model", "fingerprint": " fp ", "id": "m_padded" }
        ])
        .to_string(),
    )
    .unwrap();
    let uploads = Uploads::open(dir.path());

    for bad_name in ["", "   ", "bad\nname", "bad\tname"] {
        let err = Uploads::check(&create_req(UploadKind::Model, bad_name)).unwrap_err();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));
    }
    let padded_overlong = format!(" {} ", "f".repeat(super::MAX_FINGERPRINT_CHARS - 1));
    for bad_fp in
        ["", "   ", "fp\n1", "fp\r1", &"f".repeat(super::MAX_FINGERPRINT_CHARS + 1), &padded_overlong]
    {
        let mut req = create_req(UploadKind::Model, "ok");
        req.fingerprint = Some(bad_fp.into());
        let err = Uploads::check(&req).unwrap_err();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));
    }

    let (trimmed, padded) =
        (uploads.known(UploadKind::Model, "fp").unwrap(), uploads.known(UploadKind::Model, " fp ").unwrap());
    assert_eq!((trimmed.id.as_str(), trimmed.content), ("m_trimmed", None));
    assert_eq!((padded.id.as_str(), padded.content), ("m_padded", None));

    let mut req = create_req(UploadKind::Model, "\tmodel\n");
    req.fingerprint = Some("  fp-exact  ".into());
    let u = uploads.create(&req).unwrap();
    let done = uploads.finish(&u.id).unwrap();
    assert_eq!((done.name(), done.fingerprint()), ("model", Some("  fp-exact  ")));
    drop(done);
    uploads.shutdown();
}
