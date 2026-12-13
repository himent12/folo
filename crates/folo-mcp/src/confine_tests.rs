use std::sync::atomic::{AtomicUsize, Ordering};

use folo_api::{
    Dataset, DatasetFormat, ExportResult, ExportSpec, GpuInfo, ImagePage, IssuePage, Model, ModelEval,
    PredictResponse, RegisterDataset, Run, RunLogs, RunMetrics, RunSamples, Splits, SyntheticDataset,
    TrainConfig,
};
use folo_server::store::{ImageData, LogsQuery, MetricsQuery, PredictInput, Subscription};

use super::*;

struct TestStore {
    inner: folo_server::MockStore,
    override_ds: Option<Dataset>,
    fail_first_get: bool,
    forbid_walk: bool,
    get_calls: AtomicUsize,
}

macro_rules! delegate_inner {
    ($($fn:ident($($arg:ident : $ty:ty),*) -> $ret:ty;)*) => {
        $(fn $fn(&self $(, $arg: $ty)*) -> $ret { self.inner.$fn($($arg),*) })*
    };
}

impl Store for TestStore {
    fn is_mock(&self) -> bool {
        self.override_ds.is_none() && self.inner.is_mock()
    }
    fn gpus(&self) -> Vec<GpuInfo> {
        if self.override_ds.is_some() { vec![] } else { self.inner.gpus() }
    }
    fn list_datasets(&self) -> Result<Vec<Dataset>, Error> {
        self.override_ds.as_ref().map_or_else(|| self.inner.list_datasets(), |ds| Ok(vec![ds.clone()]))
    }
    fn get_dataset(&self, id: &str) -> Result<Dataset, Error> {
        if self.fail_first_get && self.get_calls.fetch_add(1, Ordering::SeqCst) == 0 {
            return Err(Error::new(StatusCode::BAD_GATEWAY, "server_unreachable", "temporary outage"));
        }
        if !self.fail_first_get {
            self.get_calls.fetch_add(1, Ordering::SeqCst);
        }
        self.override_ds.as_ref().map_or_else(|| self.inner.get_dataset(id), |ds| Ok(ds.clone()))
    }
    fn list_images(&self, id: &str, q: &ImageQuery) -> Result<ImagePage, Error> {
        assert!(!self.forbid_walk, "outside dataset must fail before list_images");
        self.inner.list_images(id, q)
    }
    fn list_issues(&self, id: &str, q: &IssueQuery) -> Result<IssuePage, Error> {
        assert!(!self.forbid_walk, "outside dataset must fail before list_issues");
        self.inner.list_issues(id, q)
    }
    delegate_inner! {
        register_dataset(r: RegisterDataset) -> Result<Dataset, Error>;
        create_synthetic(r: SyntheticDataset) -> Result<Dataset, Error>;
        image(id: &str, img: &str, t: Option<u32>) -> Result<ImageData, Error>;
        delete_dataset(id: &str) -> Result<(), Error>;
        list_models() -> Result<Vec<Model>, Error>;
        get_model(id: &str) -> Result<Model, Error>;
        model_eval(id: &str) -> Result<ModelEval, Error>;
        export_model(id: &str, s: ExportSpec) -> Result<ExportResult, Error>;
        list_runs() -> Result<Vec<Run>, Error>;
        create_run(c: TrainConfig) -> Result<Run, Error>;
        get_run(id: &str) -> Result<Run, Error>;
        stop_run(id: &str) -> Result<Run, Error>;
        delete_run(id: &str) -> Result<(), Error>;
        run_metrics(id: &str, q: &MetricsQuery) -> Result<RunMetrics, Error>;
        run_samples(id: &str, e: Option<u32>) -> Result<RunSamples, Error>;
        run_logs(id: &str, q: &LogsQuery) -> Result<RunLogs, Error>;
        subscribe(id: &str) -> Result<Subscription, Error>;
        predict(i: PredictInput) -> Result<PredictResponse, Error>;
    }
}

#[test]
fn label_paths_local_urls_push_parent_and_map_denied() {
    let dir = folo_test_support::TestDir::new("mcp-confine-helpers");
    let ds = dir.join("images").join("birds");
    std::fs::create_dir_all(&ds).unwrap();
    let lp = LabelPaths::new(&ds);
    assert_eq!(lp.of(&ds.join("a.jpg")), ds.join("a.txt"));
    assert_eq!(lp.of(&ds.join("images/train/a.jpg")), ds.join("labels/train/a.txt"));

    let mirror = dir.join("labels").join("birds");
    std::fs::create_dir_all(&mirror).unwrap();
    assert_eq!(LabelPaths::new(&ds).of(&ds.join("a.jpg")), mirror.join("a.txt"));

    let nested = dir.join("images/images");
    std::fs::create_dir_all(&nested).unwrap();
    let dotdot_root = nested.join("..").join("birds");
    assert_eq!(LabelPaths::new(&dotdot_root).of(&dotdot_root.join("a.jpg")), mirror.join("a.txt"));
    std::fs::remove_dir(&mirror).unwrap();
    assert_eq!(LabelPaths::new(&dotdot_root).of(&dotdot_root.join("a.jpg")), ds.join("a.txt"));

    #[cfg(unix)]
    {
        let release = dir.join("releases/v7");
        for sub in ["images/birds", "meta"] {
            std::fs::create_dir_all(release.join(sub)).unwrap();
        }
        std::fs::create_dir_all(dir.join("work")).unwrap();
        std::os::unix::fs::symlink(release.join("meta"), dir.join("work/current")).unwrap();
        let linked_root = dir.join("work/current/../images/birds");
        let linked_img = linked_root.join("a.jpg");
        let canon_img = std::fs::canonicalize(release.join("images/birds")).unwrap().join("a.jpg");
        let canon_mirror = std::fs::canonicalize(&release).unwrap().join("labels/birds/a.txt");
        assert_eq!(LabelPaths::new(&linked_root).of(&linked_img), canon_img.with_extension("txt"));
        std::fs::create_dir_all(release.join("labels/birds")).unwrap();
        assert_eq!(LabelPaths::new(&linked_root).of(&linked_img), canon_mirror);
    }

    for local in [
        "http://127.0.0.1:7878",
        "HTTP://127.0.0.1:7878",
        "http://localhost:7878/api",
        "http://LOCALHOST.:7878",
        "http://foo.localhost:7878",
        "https://[::1]:7878",
        "http://[::1%25lo]:7878",
        "http://0.0.0.0:7878",
        "http://[::]:7878",
        "http://[::ffff:127.0.0.1]:7878",
        "",
        "http://:7878",
        "http:///api",
        "http://127.1:7878",
        "http://0:7878",
        "http://2130706433:7878",
        "http://0x7f000001:7878",
        "http://0177.0.0.1:7878",
    ] {
        assert!(is_local_url(local), "expected local: {local}");
    }
    for remote in [
        "http://192.168.1.5:7878",
        "https://gpu.example.com:7878",
        "https://[2001:db8::1]:7878",
        "http://notlocalhost.example.com:7878",
        "http://éééééa:7878",
    ] {
        assert!(!is_local_url(remote), "expected remote: {remote}");
    }

    let root = PathBuf::from(if cfg!(windows) { r"C:\" } else { "/" });
    let mut at_root = root.clone();
    push_parent(&mut at_root);
    assert_eq!(at_root, root);
    let mut rel = PathBuf::from("..");
    push_parent(&mut rel);
    assert_eq!(rel, PathBuf::from("../.."));
    rel.push("a");
    assert_eq!(rel, PathBuf::from("../../a"));

    let e = Error::internal(format!("reading x: x {}", folo_data::guard::DENIED));
    assert_eq!(
        (map_denied(e).body.code.as_str(), map_denied(Error::internal("other")).body.code.as_str()),
        ("path_outside_data_dir", "internal")
    );
}

#[test]
fn confinement_caching_local_proxy_precheck_and_symlinks() {
    let root = folo_test_support::TestDir::new("mcp-confine-store");
    let (data_dir, outside) = (root.join("data"), root.join("outside"));
    let (ds_dir, empty_dir) = (data_dir.join("ds"), data_dir.join("not_a_dataset"));
    for d in [outside.join("images/train"), ds_dir.clone(), empty_dir.clone()] {
        std::fs::create_dir_all(&d).unwrap();
    }

    // Transient store errors are not cached.
    let c_emb = Confinement::new(PathPolicy { data_dir: data_dir.clone(), confine: true }, None);
    let flaky = TestStore {
        inner: folo_server::MockStore::new(),
        override_ds: None,
        fail_first_get: true,
        forbid_walk: false,
        get_calls: AtomicUsize::new(0),
    };
    let id = flaky.list_datasets().unwrap().remove(0).id;
    assert_eq!(c_emb.dataset(&flaky, &id).unwrap_err().body.code, "server_unreachable");
    assert!(c_emb.dataset(&flaky, &id).is_ok() && flaky.get_calls.load(Ordering::SeqCst) == 2);
    assert!(c_emb.dataset(&flaky, &id).is_ok() && flaky.get_calls.load(Ordering::SeqCst) == 2);

    // Local proxy validates before get_dataset and rejects invalid local format.
    image::RgbImage::from_pixel(8, 8, image::Rgb([1, 2, 3]))
        .save(outside.join("images/train/a.png"))
        .unwrap();
    std::fs::write(
        ds_dir.join("data.yaml"),
        format!("path: {}\ntrain: images/train\nnames: [box]\n", folo_api::json::path(&outside)),
    )
    .unwrap();
    let proxy = Arc::new(HttpStore::new("http://127.0.0.1:9", None));
    let c = Confinement::new(PathPolicy { data_dir: data_dir.clone(), confine: true }, Some(proxy));
    assert_eq!(
        c.pre_register_local(&empty_dir, DatasetFormat::Auto).unwrap_err().body.code,
        "unknown_format"
    );

    let spy = TestStore {
        inner: folo_server::MockStore::new(),
        override_ds: Some(Dataset {
            id: "ds_evil".into(),
            name: "evil".into(),
            path: folo_api::json::path(&ds_dir),
            format: DatasetFormat::Yolo,
            classes: vec!["box".into()],
            splits: Splits { train: 1, val: 0, test: 0 },
            created: "2026-01-01T00:00:00Z".into(),
            stats: None,
            revision: None,
        }),
        fail_first_get: false,
        forbid_walk: true,
        get_calls: AtomicUsize::new(0),
    };
    assert_eq!(c.dataset(&spy, "ds_evil").unwrap_err().body.code, "path_outside_data_dir");
    assert_eq!(spy.get_calls.load(Ordering::SeqCst), 0);

    #[cfg(unix)]
    {
        let decoy = data_dir.join("decoy");
        for d in [decoy.join("images/train"), decoy.join("labels/train")] {
            std::fs::create_dir_all(&d).unwrap();
        }
        image::RgbImage::from_pixel(8, 8, image::Rgb([1, 2, 3]))
            .save(decoy.join("images/train/a.png"))
            .unwrap();
        std::fs::write(decoy.join("labels/train/a.txt"), "0 0.5 0.5 0.4 0.4\n").unwrap();
        std::fs::write(outside.join("secret.yaml"), "names: [leaked]\n").unwrap();
        std::os::unix::fs::symlink(outside.join("secret.yaml"), decoy.join("custom.yaml")).unwrap();
        assert_eq!(
            c.pre_register_local(&decoy, DatasetFormat::Auto).unwrap_err().body.code,
            "path_outside_data_dir"
        );
        std::fs::remove_file(decoy.join("custom.yaml")).unwrap();
        assert!(c.canonical_signature(std::slice::from_ref(&decoy)).is_some());
        let moved = outside.join("train_copy");
        std::fs::rename(decoy.join("images/train"), &moved).unwrap();
        std::os::unix::fs::symlink(&moved, decoy.join("images/train")).unwrap();
        assert!(c.canonical_signature(&[decoy]).is_none());
    }
}
