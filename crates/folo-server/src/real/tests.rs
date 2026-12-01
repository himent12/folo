//! Unit tests for `RealStore`: tombstones, file deletion safety, caches, and rollback protection.

use std::path::Path;
use std::sync::{Arc, Barrier};
use std::time::Duration;

use folo_api::{Dataset, DatasetFormat, RegisterDataset, SyntheticDataset, TrainConfig};
use folo_test_support::TestDir;

use super::RealStore;
use crate::store::Store;

fn register(store: &RealStore, path: &Path) -> Dataset {
    store
        .register_dataset(RegisterDataset {
            name: None,
            path: path.to_string_lossy().into_owned(),
            format: DatasetFormat::Auto,
        })
        .unwrap()
}

fn synthetic(store: &RealStore, name: &str) -> Dataset {
    let req: SyntheticDataset =
        serde_json::from_value(serde_json::json!({ "name": name, "images": 6, "imgsz": 64 })).unwrap();
    store.create_synthetic(req).unwrap()
}

fn run_on(store: &RealStore, id: &str, name: &str) -> String {
    let e = store.entry(id).unwrap();
    let config: TrainConfig =
        serde_json::from_value(serde_json::json!({ "dataset_id": id, "name": name })).unwrap();
    store
        .runs
        .register(config, store.dataset_ref(&e), None, None, 0, "cpu".into(), None)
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
    let path = |d: &Dataset| Path::new(&d.path).join("..").join(Path::new(&d.path).file_name().unwrap());
    assert_eq!(
        (register(&store, &path(&b)).id, register(&store, Path::new(&a.path)).id),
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
fn files_are_not_deleted_while_something_reads_them() {
    let t = TestDir::new("real-delete-readers");
    let store = RealStore::open(t.join("home"));
    let a = synthetic(&store, "a");
    let folder = Path::new(&a.path).to_path_buf();
    let yaml = std::fs::read_to_string(folder.join("data.yaml")).unwrap();
    let outside = t.join("elsewhere");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("data.yaml"), format!("path: '{}'\n{yaml}", a.path)).unwrap();
    let b = register(&store, &outside.join("data.yaml"));
    assert_ne!(a.id, b.id);
    let e = store.delete_dataset_files(&a.id).unwrap_err();
    assert_eq!((e.status.as_u16(), e.body.code.as_str()), (409, "dataset_in_use"));
    assert!(folder.join("images").is_dir() && store.entry(&a.id).is_ok());
    store.delete_dataset(&b.id).unwrap();

    let run = run_on(&store, &a.id, "queued");
    store.delete_dataset(&a.id).unwrap();
    let again = register(&store, &folder.join("data.yaml"));
    assert_ne!(again.id, a.id);
    let e = store.delete_dataset_files(&again.id).unwrap_err();
    assert_eq!((e.status.as_u16(), e.body.code.as_str()), (409, "run_active"));
    store.runs.stop(&run).unwrap();
    assert_eq!(store.delete_dataset_files(&again.id).unwrap_err().body.code, "dataset_in_use");
    assert!(folder.join("images").is_dir());
    store.runs.delete(&run).unwrap();
    store.delete_dataset_files(&again.id).unwrap();
    assert!(!folder.exists());
}

#[test]
fn files_are_judged_by_descriptions_as_they_read_now() {
    let t = TestDir::new("real-delete-changed");
    let store = RealStore::open(t.join("home"));
    let a = synthetic(&store, "a");
    let yaml = std::fs::read_to_string(Path::new(&a.path).join("data.yaml")).unwrap();
    let (c, b) = (t.join("c"), t.join("b"));
    write_synth_yolo(&c, 3);
    std::fs::create_dir_all(&b).unwrap();
    let points_to = |p: &Path| {
        std::fs::write(b.join("data.yaml"), format!("path: '{}'\n{yaml}", p.display())).unwrap();
    };
    points_to(&c);
    let on_c = register(&store, &b.join("data.yaml"));
    points_to(Path::new(&a.path));
    let e = store.delete_dataset_files(&a.id).unwrap_err();
    assert_eq!((e.status.as_u16(), e.body.code.as_str()), (409, "dataset_in_use"));
    assert!(e.body.message.contains(&on_c.name));
    points_to(&c);

    let run = run_on(&store, &on_c.id, "elsewhere");
    let e = store.delete_dataset_files(&a.id).unwrap_err();
    assert_eq!((e.status.as_u16(), e.body.code.as_str()), (409, "run_active"));
    assert!(Path::new(&a.path).join("images").is_dir() && store.entry(&a.id).is_ok());
    store.runs.stop(&run).unwrap();
    store.delete_dataset_files(&a.id).unwrap();
    assert!(!Path::new(&a.path).exists());
}

#[test]
fn files_are_kept_while_a_link_in_another_dataset_leads_into_them() {
    let t = TestDir::new("real-delete-link");
    let store = RealStore::open(t.join("home"));
    let a = synthetic(&store, "a");
    let folder = Path::new(&a.path).to_path_buf();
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
    if let Err(why) = dir_link(&folder.join("images"), &b.join("images")) {
        eprintln!("skipped: could not link a folder ({why})");
        return;
    }
    let on_a = register(&store, &b.join("data.yaml"));
    assert!(on_a.splits.train > 0);
    let e = store.delete_dataset_files(&a.id).unwrap_err();
    assert_eq!((e.status.as_u16(), e.body.code.as_str()), (409, "dataset_in_use"));
    assert!(
        e.body.message.contains(&on_a.name) && folder.join("images").is_dir() && store.entry(&a.id).is_ok()
    );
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
fn files_are_kept_while_another_dataset_cannot_be_checked() {
    let t = TestDir::new("real-delete-unchecked");
    let store = RealStore::open(t.join("home"));
    let a = synthetic(&store, "a");
    let c = t.join("c");
    write_synth_yolo(&c, 4);
    let yaml = c.join("data.yaml");
    let other = register(&store, &yaml);
    let refused = || {
        let e = store.delete_dataset_files(&a.id).unwrap_err();
        assert_eq!((e.status.as_u16(), e.body.code.as_str()), (409, "dataset_in_use"));
        assert!(e.body.message.contains(&other.name) && e.body.message.contains("could not be checked"));
        assert!(Path::new(&a.path).join("images").is_dir() && store.entry(&a.id).is_ok());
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
    store.delete_dataset_files(&a.id).unwrap();
    assert!(!Path::new(&a.path).exists());
}

#[test]
fn a_dataset_that_is_gone_does_not_keep_other_files() {
    let t = TestDir::new("real-delete-gone");
    let store = RealStore::open(t.join("home"));
    let a = synthetic(&store, "a");
    let run = run_on(&store, &a.id, "on-a");
    store.runs.stop(&run).unwrap();
    store.delete_dataset_files(&a.id).unwrap();
    assert!(!Path::new(&a.path).exists());
    let reg = super::registry::read_registry(&store.data_dir).unwrap();
    assert_eq!(reg.tombstones.iter().map(|t| t.id.as_str()).collect::<Vec<_>>(), [a.id.as_str()]);

    let c = t.join("c");
    write_synth_yolo(&c, 4);
    let moved = register(&store, &c);
    std::fs::rename(&c, t.join("c-moved")).unwrap();

    let b = synthetic(&store, "b");
    store.delete_dataset_files(&b.id).unwrap();
    assert!(!Path::new(&b.path).exists() && store.entry(&moved.id).is_ok());
}

#[test]
fn registering_and_creating_runs_wait_for_a_deletion() {
    let t = TestDir::new("real-delete-lease");
    let store = Arc::new(RealStore::open(t.join("home")));
    let data = t.join("shapes");
    write_synth_yolo(&data, 5);
    let lease = store.files.write().unwrap();
    let (s1, s2) = (store.clone(), store.clone());
    let registering = std::thread::spawn(move || register(&s1, &data).id);
    let creating = std::thread::spawn(move || {
        let cfg: TrainConfig =
            serde_json::from_value(serde_json::json!({ "dataset_id": "ds_none" })).unwrap();
        s2.create_run(cfg).unwrap_err().body.code
    });
    std::thread::sleep(Duration::from_millis(200));
    assert!(!registering.is_finished() && !creating.is_finished());
    drop(lease);
    assert!(registering.join().unwrap().starts_with("ds_"));
    assert_eq!(creating.join().unwrap(), "dataset_not_found");
}

#[test]
fn unregistering_waits_for_a_run_being_admitted() {
    let t = TestDir::new("real-unregister-admission");
    let store = Arc::new(RealStore::open(t.join("home")));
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
    let cfg: TrainConfig =
        serde_json::from_value(serde_json::json!({ "dataset_id": a.id, "name": "admitted" })).unwrap();
    store.runs.register(cfg, store.dataset_ref(&e), None, None, 0, "cpu".into(), None).unwrap();
    drop(admitting);
    unregistering.join().unwrap();
    assert!(store.entry(&a.id).is_err() && register(&store, Path::new(&a.path)).id == a.id);
}

#[test]
fn the_registry_stays_the_list_older_builds_read() {
    let t = TestDir::new("real-registry-format");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_synth_yolo(&data, 9);
    std::fs::create_dir_all(&home).unwrap();
    let old = serde_json::json!([{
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
    let as_older: Vec<super::Registration> =
        serde_json::from_str(&std::fs::read_to_string(&list_path).unwrap()).unwrap();
    assert_eq!(as_older.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["ds_main"]);
    let removed: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(&removed_path).unwrap()).unwrap();
    assert_eq!(removed.iter().map(|t| t["id"].as_str().unwrap()).collect::<Vec<_>>(), [b.id.as_str()]);
    drop(store);

    std::fs::remove_file(&removed_path).unwrap();
    std::fs::write(&list_path, serde_json::json!({ "datasets": old, "tombstones": removed }).to_string())
        .unwrap();
    let store = RealStore::open(home);
    assert_eq!(ids(&store), ["ds_main"]);
    assert_eq!(register(&store, Path::new(&b.path)).id, b.id);
    let as_older: Vec<super::Registration> =
        serde_json::from_str(&std::fs::read_to_string(&list_path).unwrap()).unwrap();
    assert_eq!(as_older.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["ds_main", b.id.as_str()]);
    assert_eq!(std::fs::read_to_string(&removed_path).unwrap().trim(), "[]");
}

#[test]
fn the_object_registrys_tombstones_are_saved_before_its_list() {
    use super::registry::{Gains, read_registry, write_with};
    let t = TestDir::new("real-registry-object");
    let home = t.join("home");
    let store = RealStore::open(home.clone());
    let b = synthetic(&store, "b");
    run_on(&store, &b.id, "on-b");
    store.delete_dataset(&b.id).unwrap();
    drop(store);
    let (list_path, removed_path) = (home.join("datasets.json"), home.join("datasets.removed.json"));
    let removed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&removed_path).unwrap()).unwrap();
    let object = serde_json::json!({ "datasets": [], "tombstones": removed }).to_string();
    let write_object = || {
        std::fs::write(&list_path, &object).unwrap();
        let _ = std::fs::remove_file(&removed_path);
    };
    let kept = || {
        let removed: Vec<serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(&removed_path).unwrap_or_default())
                .unwrap_or_default();
        removed.iter().map(|t| t["id"].as_str().unwrap().to_string()).collect::<Vec<_>>()
    };

    write_object();
    let mut file = read_registry(&home).unwrap();
    file.datasets.push(
        serde_json::from_value(serde_json::json!({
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
    assert_eq!((kept(), std::fs::read_to_string(&list_path).unwrap()), (vec![b.id.clone()], object.clone()));

    write_object();
    let store = RealStore::open(home);
    let c = synthetic(&store, "c");
    assert_eq!(kept(), [b.id.as_str()]);
    let list: Vec<super::Registration> =
        serde_json::from_str(&std::fs::read_to_string(&list_path).unwrap()).unwrap();
    assert_eq!(list.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), [c.id.as_str()]);
    assert_eq!(register(&store, Path::new(&b.path)).id, b.id);
}

#[test]
fn a_damaged_run_checkpoint_is_warned_about_once() {
    use std::sync::Mutex;
    let t = TestDir::new("real-damaged-checkpoint");
    let store = RealStore::open(t.join("home"));
    let ds = synthetic(&store, "ckpt");
    let id = run_on(&store, &ds.id, "ckpt");
    let entry = store.runs.entries().into_iter().find(|e| e.id() == id).unwrap();
    let weights = entry.dir().join("weights");
    std::fs::create_dir_all(&weights).unwrap();
    let path = weights.join("best.folo");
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
fn a_file_in_place_of_a_store_folder_is_said() {
    let t = TestDir::new("real-layout");
    assert_eq!(RealStore::check_layout(&t.join("fresh")), Ok(()));
    for name in ["runs", "label", "bench"] {
        let home = t.join(name);
        std::fs::create_dir_all(home.join("models")).unwrap();
        assert_eq!(RealStore::check_layout(&home), Ok(()));
        std::fs::write(home.join(name), b"junk").unwrap();
        assert!(RealStore::check_layout(&home).unwrap_err().contains(&format!("keeps the folder {name}/")));
    }
}

#[test]
fn a_sample_set_folder_another_writer_took_is_refused_and_kept() {
    use folo_data::unfinished::MARKER;
    let t = TestDir::new("real-generate-taken");
    for (name, theirs) in [("marked", MARKER), ("filled", "data.yaml")] {
        let dir = t.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(theirs), "theirs").unwrap();
        let e = super::store::claim_generated(&dir).unwrap_err();
        assert_eq!((e.status.as_u16(), e.body.code.as_str()), (409, "output_exists"), "{name}");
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
}

#[test]
fn startup_rebuilds_multiple_stale_dataset_indexes_in_parallel() {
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
    for id in &ids {
        let _ = std::fs::remove_file(cache_dir.join(format!("{id}.json")));
    }
    let reopened = RealStore::open(home);
    for id in &ids {
        let ds = reopened.get_dataset(id).unwrap();
        assert_eq!(ds.splits.train + ds.splits.val + ds.splits.test, 4);
        assert!(cache_dir.join(format!("{id}.json")).is_file());
    }
    reopened.shutdown();
}

#[test]
fn registry_cache_avoids_redundant_disk_reads_and_detects_external_edits() {
    let t = TestDir::new("real-registry-cache");
    let home = t.join("home");
    let store = RealStore::open(home.clone());
    let (a, b) = (synthetic(&store, "alpha"), synthetic(&store, "beta"));
    store.delete_dataset_files(&a.id).unwrap();
    store.delete_dataset(&b.id).unwrap();
    assert_eq!(store.registry.lock().unwrap().disk_reads, 0);

    let external = serde_json::json!([{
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
fn dataset_thumbnail_cache_serves_hits_invalidates_on_edit_and_evicts_on_unregister() {
    let t = TestDir::new("real-thumb-cache");
    let store = RealStore::open(t.join("home"));
    let ds = synthetic(&store, "thumbs");
    let img = &store
        .list_images(&ds.id, &crate::store::ImageQuery { limit: 10, ..Default::default() })
        .unwrap()
        .images[0];

    let first = store.image(&ds.id, &img.id, Some(32)).unwrap();
    assert_eq!(store.thumbs.lock().unwrap().len(), 1);
    let _ = std::fs::remove_dir_all(store.thumbs_dir(&ds.id));
    assert_eq!(store.image(&ds.id, &img.id, Some(32)).unwrap().bytes, first.bytes);
    assert!(!store.thumbs_dir(&ds.id).exists());

    image::RgbImage::from_pixel(64, 64, image::Rgb([10, 200, 30]))
        .save(Path::new(&ds.path).join(&img.file))
        .unwrap();
    assert_ne!(store.image(&ds.id, &img.id, Some(32)).unwrap().bytes, first.bytes);

    store.delete_dataset(&ds.id).unwrap();
    {
        let thumbs = store.thumbs.lock().unwrap();
        assert_eq!((thumbs.len(), thumbs.total_bytes()), (0, 0));
    }
    store.shutdown();
}

#[test]
fn delete_dataset_files_checks_registry_loaded_before_lookup() {
    let t = TestDir::new("real-delete-unread-registry");
    let home = t.join("home");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("datasets.json"), "{broken json").unwrap();
    let store = RealStore::open(home);
    assert_eq!(store.delete_dataset_files("ds_any").unwrap_err().body.code, "internal");
    store.shutdown();
}

#[test]
fn delete_dataset_if_unused_protects_shared_and_referenced_datasets() {
    let t = TestDir::new("real-delete-if-unused");
    let (home, data) = (t.join("home"), t.join("yolo"));
    write_single_yolo(&data);
    let req = || RegisterDataset {
        name: None,
        path: data.to_string_lossy().into_owned(),
        format: DatasetFormat::Auto,
    };

    let store = RealStore::open(home.clone());
    let (ds1, tok1) = store.register_dataset_tracked(req()).unwrap();
    store.delete_dataset_if_unused(&ds1.id, &tok1.unwrap()).unwrap();
    assert!(store.list_datasets().unwrap().is_empty());

    let (ds2, tok2) = store.register_dataset_tracked(req()).unwrap();
    let (ds2_again, tok2_again) = store.register_dataset_tracked(req()).unwrap();
    assert!(tok2_again.is_none() && ds2_again.id == ds2.id);
    assert_eq!(
        store.delete_dataset_if_unused(&ds2.id, &tok2.unwrap()).unwrap_err().body.code,
        "dataset_in_use"
    );
    assert!(store.get_dataset(&ds2.id).is_ok());
    store.delete_dataset(&ds2.id).unwrap();

    let (ds_aba, tok_old) = store.register_dataset_tracked(req()).unwrap();
    let tok_old = tok_old.unwrap();
    let run_id = run_on(&store, &ds_aba.id, "keep-tombstone");
    store.delete_dataset(&ds_aba.id).unwrap();
    let (ds_rep, tok_new) = store.register_dataset_tracked(req()).unwrap();
    let tok_new = tok_new.unwrap();
    assert!(ds_rep.id == ds_aba.id && tok_new != tok_old);
    store.delete_run(&run_id).unwrap();
    assert_eq!(store.delete_dataset_if_unused(&ds_aba.id, &tok_old).unwrap_err().body.code, "dataset_in_use");
    assert!(store.get_dataset(&ds_rep.id).is_ok());
    store.delete_dataset_if_unused(&ds_rep.id, &tok_new).unwrap();

    let (ds3, tok3) = store.register_dataset_tracked(req()).unwrap();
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

#[test]
fn stale_v7_index_cache_is_rebuilt_on_reopen() {
    let t = TestDir::new("real-index-version-bump");
    let (home, data) = (t.join("home"), t.join("yolo"));
    write_single_yolo(&data);

    let store = RealStore::open(home.clone());
    let ds = register(&store, &data);
    store.shutdown();
    drop(store);

    let cache_path = home.join("cache/datasets").join(format!("{}.json", ds.id));
    let mut cached: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&cache_path).unwrap()).unwrap();
    assert_eq!(cached["version"], crate::index::INDEX_VERSION);
    (cached["version"], cached["watched"]) = (serde_json::json!(7), serde_json::json!([]));
    std::fs::write(&cache_path, serde_json::to_vec(&cached).unwrap()).unwrap();

    let reopened = RealStore::open(home);
    assert_eq!(reopened.get_dataset(&ds.id).unwrap().splits.train, 1);
    let rebuilt: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&cache_path).unwrap()).unwrap();
    assert_eq!(rebuilt["version"], crate::index::INDEX_VERSION);
    assert!(!rebuilt["watched"].as_array().unwrap().is_empty());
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
