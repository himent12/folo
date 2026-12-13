//! Unit tests for `RealStore`: tombstones, file deletion safety, caches, and rollback protection.

use std::path::Path;
use std::sync::{Arc, Barrier};
use std::time::Duration;

use folo_api::{Dataset, DatasetFormat, RegisterDataset, SyntheticDataset, TrainConfig};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::RealStore;
use crate::error::Error;
use crate::store::Store;

fn reg_req(path: &Path) -> RegisterDataset {
    RegisterDataset { name: None, path: path.to_string_lossy().into_owned(), format: DatasetFormat::Auto }
}

fn register(store: &RealStore, path: &Path) -> Dataset {
    store.register_dataset(reg_req(path)).unwrap()
}

fn synthetic(store: &RealStore, name: &str) -> Dataset {
    store
        .create_synthetic(
            serde_json::from_value::<SyntheticDataset>(json!({ "name": name, "images": 6, "imgsz": 64 }))
                .unwrap(),
        )
        .unwrap()
}

fn run_on(store: &RealStore, id: &str, name: &str) -> String {
    let e = store.entry(id).unwrap();
    let cfg: TrainConfig = serde_json::from_value(json!({ "dataset_id": id, "name": name })).unwrap();
    store
        .runs
        .register(cfg, store.dataset_ref(&e), None, None, 0, "cpu".into(), None)
        .unwrap()
        .id()
        .to_string()
}

fn write_synth_yolo(dir: &Path, seed: u64) {
    let cfg = folo_data::synthetic::SyntheticConfig { images: 4, imgsz: 64, seed, ..Default::default() };
    folo_data::synthetic::write_yolo(&cfg, dir, folo_data::ImageFormat::Png).unwrap();
}

fn write_single_yolo(data: &Path) {
    std::fs::create_dir_all(data.join("images/train")).unwrap();
    std::fs::create_dir_all(data.join("labels/train")).unwrap();
    image::RgbImage::from_pixel(32, 32, image::Rgb([100, 150, 200]))
        .save(data.join("images/train/a.png"))
        .unwrap();
    std::fs::write(data.join("labels/train/a.txt"), "0 0.5 0.5 0.4 0.4\n").unwrap();
}

fn assert_err(err: Error, status: u16, code: &str) -> Error {
    assert_eq!((err.status.as_u16(), err.body.code.as_str()), (status, code), "{err}");
    err
}

fn read_ids(path: &Path) -> Vec<String> {
    let v: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap_or_default()).unwrap_or_default();
    v.into_iter().map(|x| x["id"].as_str().unwrap().to_string()).collect()
}

fn dir_link(target: &Path, link: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        let win = |p: &Path| folo_data::paths::shown(p).replace('/', "\\");
        let out = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J", &win(link), &win(target)])
            .output()
            .map_err(|e| e.to_string())?;
        out.status
            .success()
            .then_some(())
            .ok_or_else(|| String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
    #[cfg(not(windows))]
    std::os::unix::fs::symlink(target, link).map_err(|e| e.to_string())
}

#[test]
fn sample_sets_of_one_name_are_numbered_also_when_generated_at_once() {
    let t = TestDir::new("real-synthetic-names");
    let store = Arc::new(RealStore::open(t.join("home")));
    let go = Arc::new(Barrier::new(2));
    let both: Vec<Dataset> = (0..2)
        .map(|_| {
            let (store, go) = (store.clone(), go.clone());
            std::thread::spawn(move || {
                go.wait();
                synthetic(&store, "Big Set")
            })
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| h.join().unwrap())
        .collect();
    let mut names: Vec<&str> = both.iter().map(|d| d.name.as_str()).collect();
    names.sort();
    assert_eq!(names, ["Big Set", "Big Set-2"]);
    assert_eq!(synthetic(&store, "big set").name, "big set-3");
    let second = both.iter().find(|d| d.name == "Big Set-2").unwrap();
    store.delete_dataset(&second.id).unwrap();
    let req = RegisterDataset {
        name: Some("Big Set".into()),
        path: second.path.clone(),
        format: DatasetFormat::Auto,
    };
    assert_eq!(store.register_dataset(req).unwrap().name, "Big Set");
}

#[test]
fn an_unregistered_dataset_gets_its_id_back_and_never_another_ones() {
    let t = TestDir::new("real-tombstones");
    let store = RealStore::open(t.join("home"));
    let (a, b) = (synthetic(&store, "a"), synthetic(&store, "b"));
    let (run_a, _) = (run_on(&store, &a.id, "on-a"), run_on(&store, &b.id, "on-b"));
    store.delete_dataset(&a.id).unwrap();
    store.delete_dataset(&b.id).unwrap();
    let via_dotdot = Path::new(&b.path).join("..").join(Path::new(&b.path).file_name().unwrap());
    assert_eq!(
        (register(&store, &via_dotdot).id, register(&store, Path::new(&a.path)).id),
        (b.id.clone(), a.id.clone())
    );

    store.delete_dataset(&a.id).unwrap();
    for i in 0..20 {
        let other = synthetic(&store, &format!("other-{i}"));
        assert_ne!(other.id, a.id);
        store.delete_dataset(&other.id).unwrap();
    }
    let tomb_ids = || {
        super::registry::read_registry(&store.data_dir)
            .unwrap()
            .tombstones
            .into_iter()
            .map(|t| t.id)
            .collect::<Vec<_>>()
    };
    assert_eq!(tomb_ids(), [a.id.as_str()]);
    store.runs.delete(&run_a).unwrap();
    store.delete_dataset(&b.id).unwrap();
    assert_eq!(tomb_ids(), [b.id.as_str()]);
}

#[test]
fn delete_dataset_files_guards_readers_runs_dynamic_edits_and_gone_datasets() {
    let t = TestDir::new("real-delete-guards");
    let store = RealStore::open(t.join("home"));
    let a = synthetic(&store, "a");
    let folder = Path::new(&a.path).to_path_buf();
    let yaml = std::fs::read_to_string(folder.join("data.yaml")).unwrap();

    // Another dataset pointing into `a`'s folder blocks deletion.
    let outside = t.join("elsewhere");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("data.yaml"), format!("path: '{}'\n{yaml}", a.path)).unwrap();
    let b = register(&store, &outside.join("data.yaml"));
    assert_ne!(a.id, b.id);
    assert_err(store.delete_dataset_files(&a.id).unwrap_err(), 409, "dataset_in_use");
    assert!(folder.join("images").is_dir() && store.entry(&a.id).is_ok());
    store.delete_dataset(&b.id).unwrap();

    // Active run blocks with `run_active`; stopped run on tombstoned dataset blocks with `dataset_in_use`.
    let run = run_on(&store, &a.id, "queued");
    store.delete_dataset(&a.id).unwrap();
    let again = register(&store, &folder.join("data.yaml"));
    assert_ne!(again.id, a.id);
    assert_err(store.delete_dataset_files(&again.id).unwrap_err(), 409, "run_active");
    store.runs.stop(&run).unwrap();
    assert_err(store.delete_dataset_files(&again.id).unwrap_err(), 409, "dataset_in_use");
    assert!(folder.join("images").is_dir());
    store.runs.delete(&run).unwrap();
    store.delete_dataset_files(&again.id).unwrap();
    assert!(!folder.exists());

    // Re-evaluating descriptions live on disk (dynamic edit + unrelated active run + gone dataset).
    let a2 = synthetic(&store, "a2");
    let yaml2 = std::fs::read_to_string(Path::new(&a2.path).join("data.yaml")).unwrap();
    let (c, d) = (t.join("c"), t.join("d"));
    write_synth_yolo(&c, 3);
    std::fs::create_dir_all(&d).unwrap();
    let points_to = |p: &Path| {
        std::fs::write(d.join("data.yaml"), format!("path: '{}'\n{yaml2}", p.display())).unwrap();
    };
    points_to(&c);
    let on_c = register(&store, &d.join("data.yaml"));
    points_to(Path::new(&a2.path));
    let e = assert_err(store.delete_dataset_files(&a2.id).unwrap_err(), 409, "dataset_in_use");
    assert!(e.body.message.contains(&on_c.name));
    points_to(&c);

    let run2 = run_on(&store, &on_c.id, "elsewhere");
    assert_err(store.delete_dataset_files(&a2.id).unwrap_err(), 409, "run_active");
    assert!(Path::new(&a2.path).join("images").is_dir() && store.entry(&a2.id).is_ok());
    store.runs.stop(&run2).unwrap();
    store.delete_dataset_files(&a2.id).unwrap();
    assert!(!Path::new(&a2.path).exists());

    // A dataset whose folder was moved away does not block deleting another dataset, and stopped run keeps tombstone.
    let a3 = synthetic(&store, "a3");
    let run3 = run_on(&store, &a3.id, "on-a3");
    store.runs.stop(&run3).unwrap();
    store.delete_dataset_files(&a3.id).unwrap();
    assert!(!Path::new(&a3.path).exists());
    let tombs: Vec<_> = super::registry::read_registry(&store.data_dir)
        .unwrap()
        .tombstones
        .into_iter()
        .map(|t| t.id)
        .collect();
    assert!(tombs.contains(&a3.id));

    let e_dir = t.join("e");
    write_synth_yolo(&e_dir, 4);
    let moved = register(&store, &e_dir);
    std::fs::rename(&e_dir, t.join("e-moved")).unwrap();
    let b3 = synthetic(&store, "b3");
    store.delete_dataset_files(&b3.id).unwrap();
    assert!(!Path::new(&b3.path).exists() && store.entry(&moved.id).is_ok());
}

#[test]
fn delete_dataset_files_guards_linked_and_unreadable_datasets() {
    let t = TestDir::new("real-delete-link-unchecked");
    let store = RealStore::open(t.join("home"));
    let a = synthetic(&store, "a");
    let folder = Path::new(&a.path).to_path_buf();

    // Unreadable / malformed other dataset refuses deletion.
    let c = t.join("c");
    write_synth_yolo(&c, 4);
    let yaml = c.join("data.yaml");
    let other = register(&store, &yaml);
    let refused = || {
        let e = assert_err(store.delete_dataset_files(&a.id).unwrap_err(), 409, "dataset_in_use");
        assert!(e.body.message.contains(&other.name) && e.body.message.contains("could not be checked"));
        assert!(folder.join("images").is_dir() && store.entry(&a.id).is_ok());
    };
    #[cfg(windows)]
    let good = std::fs::read_to_string(&yaml).unwrap();
    std::fs::write(&yaml, "train: [images/train\n").unwrap();
    refused();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        std::fs::write(&yaml, &good).unwrap();
        let held = std::fs::OpenOptions::new().read(true).share_mode(0).open(&yaml).unwrap();
        refused();
        drop(held);
    }
    store.delete_dataset(&other.id).unwrap();

    // Symlink / junction into `a/images` also blocks deletion.
    let b = t.join("b");
    std::fs::create_dir_all(b.join("labels")).unwrap();
    std::fs::copy(folder.join("data.yaml"), b.join("data.yaml")).unwrap();
    for split in std::fs::read_dir(folder.join("labels")).unwrap() {
        let split = split.unwrap().path();
        let to = b.join("labels").join(split.file_name().unwrap());
        std::fs::create_dir_all(&to).unwrap();
        for f in std::fs::read_dir(&split).unwrap() {
            let f = f.unwrap().path();
            std::fs::copy(&f, to.join(f.file_name().unwrap())).unwrap();
        }
    }
    if let Ok(()) = dir_link(&folder.join("images"), &b.join("images")) {
        let on_a = register(&store, &b.join("data.yaml"));
        assert!(on_a.splits.train > 0);
        let e = assert_err(store.delete_dataset_files(&a.id).unwrap_err(), 409, "dataset_in_use");
        assert!(
            e.body.message.contains(&on_a.name)
                && folder.join("images").is_dir()
                && store.entry(&a.id).is_ok()
        );
        store.delete_dataset(&on_a.id).unwrap();
    }
    store.delete_dataset_files(&a.id).unwrap();
    assert!(!folder.exists());
}

#[test]
fn files_lock_serializes_deletion_registration_and_run_admission() {
    let t = TestDir::new("real-files-lock");
    let store = Arc::new(RealStore::open(t.join("home")));
    let data = t.join("shapes");
    write_synth_yolo(&data, 5);

    // Registration and run creation wait while a deletion write lock is held.
    let lease = store.files.write().unwrap();
    let (s1, s2) = (store.clone(), store.clone());
    let registering = std::thread::spawn(move || register(&s1, &data).id);
    let creating = std::thread::spawn(move || {
        let cfg: TrainConfig = serde_json::from_value(json!({ "dataset_id": "ds_none" })).unwrap();
        s2.create_run(cfg).unwrap_err().body.code
    });
    std::thread::sleep(Duration::from_millis(200));
    assert!(!registering.is_finished() && !creating.is_finished());
    drop(lease);
    assert!(registering.join().unwrap().starts_with("ds_"));
    assert_eq!(creating.join().unwrap(), "dataset_not_found");

    // Unregistering waits while a run admission read lock is held.
    let a = synthetic(&store, "a");
    let admitting = store.files.read().unwrap();
    let e = store.entry(&a.id).unwrap();
    let started = Arc::new(Barrier::new(2));
    let (s, b, id) = (store.clone(), started.clone(), a.id.clone());
    let unregistering = std::thread::spawn(move || {
        b.wait();
        s.delete_dataset(&id).unwrap();
    });
    started.wait();
    std::thread::sleep(Duration::from_millis(200));
    assert!(!unregistering.is_finished());
    let cfg: TrainConfig = serde_json::from_value(json!({ "dataset_id": a.id, "name": "admitted" })).unwrap();
    store.runs.register(cfg, store.dataset_ref(&e), None, None, 0, "cpu".into(), None).unwrap();
    drop(admitting);
    unregistering.join().unwrap();
    assert!(store.entry(&a.id).is_err() && register(&store, Path::new(&a.path)).id == a.id);
}

#[test]
fn registry_format_migration_and_write_ordering() {
    use super::registry::{Gains, read_registry, write_with};
    let t = TestDir::new("real-registry-format");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_synth_yolo(&data, 9);
    std::fs::create_dir_all(&home).unwrap();
    let old = json!([{
        "id": "ds_main", "name": "shapes", "path": data, "format": "yolo", "created": "2026-11-01T00:00:00Z"
    }]);
    let (list_path, removed_path) = (home.join("datasets.json"), home.join("datasets.removed.json"));
    std::fs::write(&list_path, old.to_string()).unwrap();
    let ids = |s: &RealStore| s.list_datasets().unwrap().into_iter().map(|d| d.id).collect::<Vec<_>>();

    let store = RealStore::open(home.clone());
    assert_eq!(ids(&store), ["ds_main"]);
    let b = synthetic(&store, "b");
    run_on(&store, &b.id, "on-b");
    store.delete_dataset(&b.id).unwrap();
    let list_regs: Vec<super::Registration> =
        serde_json::from_str(&std::fs::read_to_string(&list_path).unwrap()).unwrap();
    assert_eq!(
        (list_regs.iter().map(|r| r.id.clone()).collect::<Vec<_>>(), read_ids(&removed_path)),
        (vec!["ds_main".into()], vec![b.id.clone()])
    );
    let removed: Value = serde_json::from_str(&std::fs::read_to_string(&removed_path).unwrap()).unwrap();
    drop(store);

    // Object-format migration writes tombstones before list so a failed list write preserves them.
    let object = json!({ "datasets": [], "tombstones": removed }).to_string();
    std::fs::write(&list_path, &object).unwrap();
    std::fs::remove_file(&removed_path).unwrap();
    let mut file = read_registry(&home).unwrap();
    file.datasets.push(
        serde_json::from_value(json!({
            "id": "ds_c", "name": "c", "path": t.join("c"), "format": "yolo", "created": "2026-11-11T00:00:00Z"
        }))
        .unwrap(),
    );
    let mut write = |p: &Path, bytes: &[u8]| {
        if p == list_path {
            Err(std::io::Error::other("refused"))
        } else {
            crate::index::write_atomic(p, bytes)
        }
    };
    write_with(&home, &file, Gains::Registration, &mut write).unwrap_err();
    assert_eq!(
        (read_ids(&removed_path), std::fs::read_to_string(&list_path).unwrap()),
        (vec![b.id.clone()], object)
    );

    // Reopen object-format registry with datasets + tombstones and verify split back to array + removed file.
    std::fs::remove_file(&removed_path).unwrap();
    std::fs::write(&list_path, json!({ "datasets": old, "tombstones": removed }).to_string()).unwrap();
    let store = RealStore::open(home);
    assert_eq!(ids(&store), ["ds_main"]);
    let c = synthetic(&store, "c");
    assert_eq!(
        (read_ids(&removed_path), read_ids(&list_path)),
        (vec![b.id.clone()], vec!["ds_main".into(), c.id])
    );
    assert_eq!(register(&store, Path::new(&b.path)).id, b.id);
    assert_eq!(std::fs::read_to_string(&removed_path).unwrap().trim(), "[]");
}

#[test]
fn a_damaged_run_checkpoint_is_warned_about_once() {
    use std::sync::Mutex;
    let t = TestDir::new("real-damaged-checkpoint");
    let store = RealStore::open(t.join("home"));
    let ds = synthetic(&store, "ckpt");
    let id = run_on(&store, &ds.id, "ckpt");
    let entry = store.runs.entries().into_iter().find(|e| e.id() == id).unwrap();
    let path = entry.dir().join("weights/best.folo");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"not weights").unwrap();
    assert!(store.stop_run(&id).unwrap().model_id.is_some());

    #[derive(Clone, Default)]
    struct Captured(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Captured {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let log = Captured::default();
    let sink = log.clone();
    let sub = tracing_subscriber::fmt().with_ansi(false).with_writer(move || sink.clone()).finish();
    let warnings = || {
        String::from_utf8_lossy(&log.0.lock().unwrap())
            .lines()
            .filter(|l| l.contains("skipping") && l.contains("best.folo"))
            .count()
    };
    tracing::subscriber::with_default(sub, || {
        for _ in 0..3 {
            assert!(store.list_models().unwrap().iter().all(|m| m.run_id.as_deref() != Some(id.as_str())));
        }
        assert_eq!(warnings(), 1);
        std::fs::write(&path, b"still not weights").unwrap();
        let _ = (store.list_models().unwrap(), store.list_models().unwrap());
        assert_eq!(warnings(), 2);
    });
    store.shutdown();
}

#[test]
fn layout_claim_generated_and_unread_registry_checks() {
    use folo_data::unfinished::MARKER;
    let t = TestDir::new("real-layout-claim-unread");
    assert_eq!(RealStore::check_layout(&t.join("fresh")), Ok(()));
    for name in ["runs", "label", "bench"] {
        let home = t.join(name);
        std::fs::create_dir_all(home.join("models")).unwrap();
        assert_eq!(RealStore::check_layout(&home), Ok(()));
        std::fs::write(home.join(name), b"junk").unwrap();
        assert!(RealStore::check_layout(&home).unwrap_err().contains(&format!("keeps the folder {name}/")));
    }
    for (name, theirs) in [("marked", MARKER), ("filled", "data.yaml")] {
        let dir = t.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(theirs), "theirs").unwrap();
        let e = assert_err(super::store::claim_generated(&dir).unwrap_err(), 409, "output_exists");
        assert!(
            e.body.message.contains("exists and is not an empty folder")
                && e.body.hint.is_some() == (theirs == MARKER)
        );
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(
            (left, std::fs::read_to_string(dir.join(theirs)).unwrap()),
            (vec![theirs.into()], "theirs".into())
        );
    }
    let broken = t.join("unread");
    std::fs::create_dir_all(&broken).unwrap();
    std::fs::write(broken.join("datasets.json"), "{broken json").unwrap();
    let store = RealStore::open(broken);
    assert_eq!(store.delete_dataset_files("ds_any").unwrap_err().body.code, "internal");
    store.shutdown();
}

#[test]
fn startup_rebuilds_stale_indexes_in_parallel_and_bumps_old_version() {
    let dir = TestDir::new("real-parallel-index");
    let home = dir.join("home");
    let store = RealStore::open(home.clone());
    let ids: Vec<String> = (0..4u64)
        .map(|i| {
            let ds_dir = dir.join(format!("ds-{i}"));
            let cfg = folo_data::synthetic::SyntheticConfig {
                images: 4,
                imgsz: 32,
                seed: 10 + i,
                ..Default::default()
            };
            folo_data::synthetic::write_yolo(&cfg, &ds_dir, folo_data::ImageFormat::Jpeg(80)).unwrap();
            store
                .register_dataset(RegisterDataset {
                    name: Some(format!("set-{i}")),
                    path: ds_dir.to_string_lossy().into_owned(),
                    format: DatasetFormat::Yolo,
                })
                .unwrap()
                .id
        })
        .collect();
    store.shutdown();
    drop(store);

    let cache_dir = home.join("cache/datasets");
    // Delete caches 0..3 and downgrade cache 3 to v7.
    for id in &ids[..3] {
        let _ = std::fs::remove_file(cache_dir.join(format!("{id}.json")));
    }
    let v7_path = cache_dir.join(format!("{}.json", ids[3]));
    let mut cached: Value = serde_json::from_str(&std::fs::read_to_string(&v7_path).unwrap()).unwrap();
    assert_eq!(cached["version"], crate::index::INDEX_VERSION);
    (cached["version"], cached["watched"]) = (json!(7), json!([]));
    std::fs::write(&v7_path, serde_json::to_vec(&cached).unwrap()).unwrap();

    let reopened = RealStore::open(home);
    for id in &ids {
        let ds = reopened.get_dataset(id).unwrap();
        assert_eq!(ds.splits.train + ds.splits.val + ds.splits.test, 4);
        assert!(cache_dir.join(format!("{id}.json")).is_file());
    }
    let rebuilt: Value = serde_json::from_str(&std::fs::read_to_string(&v7_path).unwrap()).unwrap();
    assert_eq!(rebuilt["version"], crate::index::INDEX_VERSION);
    assert!(!rebuilt["watched"].as_array().unwrap().is_empty());
    reopened.shutdown();
}

#[test]
fn registry_and_thumbnail_caches_serve_hits_and_invalidate() {
    let t = TestDir::new("real-caches");
    let home = t.join("home");
    let store = RealStore::open(home.clone());
    let (a, b) = (synthetic(&store, "alpha"), synthetic(&store, "beta"));
    let img = store
        .list_images(&b.id, &crate::store::ImageQuery { limit: 10, ..Default::default() })
        .unwrap()
        .images
        .remove(0);

    // Thumbnail hit from memory after removing disk cache, invalidation on edit, eviction on unregister.
    let first = store.image(&b.id, &img.id, Some(32)).unwrap();
    assert_eq!(store.thumbs.lock().unwrap().len(), 1);
    let _ = std::fs::remove_dir_all(store.thumbs_dir(&b.id));
    assert_eq!(store.image(&b.id, &img.id, Some(32)).unwrap().bytes, first.bytes);
    assert!(!store.thumbs_dir(&b.id).exists());
    image::RgbImage::from_pixel(64, 64, image::Rgb([10, 200, 30]))
        .save(Path::new(&b.path).join(&img.file))
        .unwrap();
    assert_ne!(store.image(&b.id, &img.id, Some(32)).unwrap().bytes, first.bytes);

    store.delete_dataset_files(&a.id).unwrap();
    store.delete_dataset(&b.id).unwrap();
    {
        let thumbs = store.thumbs.lock().unwrap();
        assert_eq!((thumbs.len(), thumbs.total_bytes()), (0, 0));
    }
    assert_eq!(store.registry.lock().unwrap().disk_reads, 0);

    // External edit to datasets.json invalidates registry cache; malformed JSON surfaces error.
    let external = json!([{
        "id": "ds_ext", "name": "external", "path": t.join("ext"), "format": "yolo", "created": "2026-11-25T00:00:00Z"
    }]);
    std::fs::write(home.join("datasets.json"), external.to_string()).unwrap();
    let loaded = store.read_registry_cached().unwrap();
    assert_eq!(
        (loaded.datasets.len(), loaded.datasets[0].id.as_str(), store.registry.lock().unwrap().disk_reads),
        (1, "ds_ext", 1)
    );
    assert_eq!(
        (
            store.read_registry_cached().unwrap().datasets[0].id.as_str(),
            store.registry.lock().unwrap().disk_reads
        ),
        ("ds_ext", 1)
    );
    std::fs::write(home.join("datasets.json"), "{broken json").unwrap();
    assert!(store.read_registry_cached().is_err() && store.registry.lock().unwrap().disk_reads == 2);
    store.shutdown();
}

#[test]
fn delete_dataset_if_unused_protects_shared_and_referenced_datasets() {
    let t = TestDir::new("real-delete-if-unused");
    let (home, data) = (t.join("home"), t.join("yolo"));
    write_single_yolo(&data);

    let store = RealStore::open(home.clone());
    let (ds1, tok1) = store.register_dataset_tracked(reg_req(&data)).unwrap();
    store.delete_dataset_if_unused(&ds1.id, &tok1.unwrap()).unwrap();
    assert!(store.list_datasets().unwrap().is_empty());

    let (ds2, tok2) = store.register_dataset_tracked(reg_req(&data)).unwrap();
    let (ds2_again, tok2_again) = store.register_dataset_tracked(reg_req(&data)).unwrap();
    assert!(tok2_again.is_none() && ds2_again.id == ds2.id);
    assert_eq!(
        store.delete_dataset_if_unused(&ds2.id, &tok2.unwrap()).unwrap_err().body.code,
        "dataset_in_use"
    );
    assert!(store.get_dataset(&ds2.id).is_ok());
    store.delete_dataset(&ds2.id).unwrap();

    // ABA rollback token mismatch protection.
    let (ds_aba, tok_old) = store.register_dataset_tracked(reg_req(&data)).unwrap();
    let tok_old = tok_old.unwrap();
    let run_id = run_on(&store, &ds_aba.id, "keep-tombstone");
    store.delete_dataset(&ds_aba.id).unwrap();
    let (ds_rep, tok_new) = store.register_dataset_tracked(reg_req(&data)).unwrap();
    let tok_new = tok_new.unwrap();
    assert!(ds_rep.id == ds_aba.id && tok_new != tok_old);
    store.delete_run(&run_id).unwrap();
    assert_eq!(store.delete_dataset_if_unused(&ds_aba.id, &tok_old).unwrap_err().body.code, "dataset_in_use");
    assert!(store.get_dataset(&ds_rep.id).is_ok());
    store.delete_dataset_if_unused(&ds_rep.id, &tok_new).unwrap();

    // Benchmark reference and post-restart token invalidation.
    let (ds3, tok3) = store.register_dataset_tracked(reg_req(&data)).unwrap();
    let tok3 = tok3.unwrap();
    let _bench = store
        .benches()
        .unwrap()
        .create(
            &store,
            folo_api::CreateBench {
                name: "b".into(),
                description: String::new(),
                source: folo_api::BenchSource::Dataset {
                    dataset_id: ds3.id.clone(),
                    split: Some(folo_api::Split::Train),
                },
                max_images: Some(1),
                seed: 0,
                plan: Some(folo_api::BenchPlan { conditions: vec![], rationale: None, designed_by: None }),
            },
        )
        .unwrap();
    assert_eq!(store.delete_dataset_if_unused(&ds3.id, &tok3).unwrap_err().body.code, "dataset_in_use");
    assert!(store.get_dataset(&ds3.id).is_ok());

    store.shutdown();
    drop(store);
    let reopened = RealStore::open(home);
    assert_eq!(reopened.delete_dataset_if_unused(&ds3.id, &tok3).unwrap_err().body.code, "dataset_in_use");
    reopened.shutdown();
}

#[cfg(unix)]
#[test]
fn register_dataset_resolves_symlink_before_dotdot() {
    let t = TestDir::new("real-register-symlink-dotdot");
    let (home, release) = (t.join("home"), t.join("releases/v7"));
    std::fs::create_dir_all(release.join("images/birds/train")).unwrap();
    std::fs::create_dir_all(release.join("meta")).unwrap();
    std::fs::create_dir_all(t.join("work")).unwrap();
    image::RgbImage::from_pixel(16, 16, image::Rgb([10, 20, 30]))
        .save(release.join("images/birds/train/a.png"))
        .unwrap();
    std::fs::write(release.join("images/birds/train/a.txt"), "0 0.5 0.5 0.4 0.4\n").unwrap();
    std::fs::write(release.join("meta/data.yaml"), "path: ../images/birds\ntrain: train\nnames: [bird]\n")
        .unwrap();
    std::os::unix::fs::symlink(release.join("meta"), t.join("work/current")).unwrap();
    let store = RealStore::open(home);
    assert_eq!(register(&store, &t.join("work/current/../meta/data.yaml")).splits.train, 1);
    store.shutdown();
}
