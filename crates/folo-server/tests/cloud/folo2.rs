//! End-to-end FOLO v2 (`folo2-*`, frontier structural configs, and `folo.coco_fit` isolation)
//! across loopback `folo serve --token` remote workers and Colab swarms.

use std::path::Path;
use std::sync::atomic::Ordering;

use folo_nn::io::ModelFile;
use folo_server::Store;
use folo_server::api::*;
use folo_server::store::{FEATURE_FOLO2_ARCH, MetricsQuery, RunOptions};
use folo_vision::preset::{COCO_CLASSES, metadata_coco_fit};
use folo_vision::{FoloV2Config, FoloV2Model};
use serde_json::{Value, json};

use super::common::{Http, merge};
use super::harness::{Env, RemoteEnv, cloud_run, epochs, finished, log_of, phase, resume, run_of, until};

const REMOTE_TOKEN: &str = "folo2-remote-token-0123456789";

impl RemoteEnv {
    async fn start_v2(&self, http: &Http, epochs: u32, extra: Value) -> Run {
        let base = json!({
            "dataset_id": self.ds.id, "epochs": epochs, "batch": 4, "imgsz": 64,
            "augment": { "close_mosaic": 1 }, "compute": self.remote_compute()
        });
        http.created("/api/runs", merge(base, extra)).await
    }

    #[track_caller]
    fn assert_gated(&self, id: &str) {
        let done = finished(&self.store, id);
        assert_eq!(
            (done.status, done.error_code.as_deref(), done.cloud.as_ref().unwrap().ended_in),
            (RunStatus::Failed, Some("cloud_boot_failed"), Some(CloudPhase::Booting))
        );
        assert!(done.error.unwrap().contains(FEATURE_FOLO2_ARCH));
    }
}

async fn assert_v2_model(http: &Http, id: &str, arch: &str, expected: &ModelV2Config) {
    let model: Value = http.get(&format!("/api/models/{id}")).await;
    assert_eq!(model["arch_name"], arch, "{id}");
    assert_eq!(&serde_json::from_value::<ModelV2Config>(model["v2"].clone()).unwrap(), expected, "{id}");
}

fn write_v2_weights(path: &Path, cfg: FoloV2Config, classes: Vec<String>, imgsz: u32, coco_fit: bool) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut model = FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(19)).unwrap();
    model.set_classes(classes).unwrap();
    model.set_imgsz(imgsz);
    model.set_coco_fit(coco_fit);
    model.save(path).unwrap();
}

fn folo_s_frontier_config(nc: usize) -> FoloV2Config {
    FoloV2Config::new("s", nc)
        .unwrap()
        .with_plus(true)
        .with_iou_head(false)
        .with_spd_stem(true)
        .with_fullpad(true)
        .with_fdr_loops(1)
        .with_mhc_neck(true)
}

fn assert_weights_clean_v2(path: &Path, expected_arch: &str, expected_classes: &[&str]) {
    let file = ModelFile::open(path).unwrap();
    let meta = file.metadata();
    let want: Vec<String> = expected_classes.iter().map(|s| (*s).to_string()).collect();
    assert_eq!(
        (meta.arch.as_str(), meta.classes.as_slice(), metadata_coco_fit(meta)),
        (expected_arch, want.as_slice(), None)
    );
}

#[test]
fn remote_folo2_scratch_frontier_transfer_resume_and_capability_gating() {
    // 1. Worker lacking `folo2_arch` rejects scratch & transfer before uploading dataset or weights.
    let gated = RemoteEnv::open("cloud-folo2-no-cap", REMOTE_TOKEN, true);
    write_v2_weights(
        &gated.home.join("models/pub-s.folo"),
        folo_s_frontier_config(2),
        vec!["circle".into(), "square".into()],
        64,
        false,
    );
    let gid = gated.store.list_models().unwrap().into_iter().find(|m| m.name == "pub-s").unwrap().id;
    let sc = gated
        .store
        .create_run_with_options(
            gated.config(1, 2, None),
            RunOptions { arch: Some("folo2-n".into()), ..Default::default() },
        )
        .unwrap();
    gated.assert_gated(&sc.id);
    let tr = gated.store.create_run(gated.config(1, 2, Some(&gid))).unwrap();
    gated.assert_gated(&tr.id);
    assert!(
        gated.worker.list_datasets().unwrap().is_empty() && gated.worker.list_models().unwrap().is_empty()
    );

    // 2. Scratch `folo2-n` + `folo2-s` frontier COCO-tagged transfer, stop, gated resume & completion.
    let r = RemoteEnv::open("cloud-folo2-remote", REMOTE_TOKEN, false);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let http = Http::from_store(r.store.clone());
    let classes = ["circle", "square"];

    let srun = rt.block_on(r.start_v2(&http, 1, json!({ "name": "remote-v2n", "arch": "folo2-n" })));
    let sdone = finished(&r.store, &srun.id);
    assert_eq!(sdone.status, RunStatus::Completed, "{:?}", log_of(&r.store, &srun.id));
    rt.block_on(assert_v2_model(
        &http,
        sdone.model_id.as_deref().unwrap(),
        "folo2-n",
        &ModelV2Config::compact_default(),
    ));
    assert_weights_clean_v2(
        &r.home.join("runs").join(&srun.id).join("weights/best.folo"),
        "folo2-n",
        &classes,
    );

    let coco_classes: Vec<String> = COCO_CLASSES.iter().map(|s| (*s).to_string()).collect();
    write_v2_weights(
        &r.home.join("models/pub-folo-s.folo"),
        folo_s_frontier_config(80),
        coco_classes,
        64,
        true,
    );
    let exp_s =
        ModelV2Config { plus: true, fdr_loops: 1, mhc_neck: true, ..ModelV2Config::compact_default() };
    let sid = r.store.list_models().unwrap().into_iter().find(|m| m.name == "pub-folo-s").unwrap().id;
    r.worker.hold_runs_after_epochs(true);
    let trun = rt.block_on(r.start_v2(&http, 2, json!({ "weights": sid })));
    assert!(trun.name.contains("folo2-s"));
    until("ep1", || run_of(&r.store, &trun.id).best);
    r.store.stop_run(&trun.id).unwrap();
    assert_eq!(finished(&r.store, &trun.id).status, RunStatus::Stopped);
    r.worker.hold_runs_after_epochs(false);

    let wm_before = r.worker.list_models().unwrap().len();
    r.gates.no_folo2.store(true, Ordering::SeqCst);
    resume(&r.store, &trun.id, json!({}));
    r.assert_gated(&trun.id);
    assert_eq!(r.worker.list_models().unwrap().len(), wm_before);
    r.gates.no_folo2.store(false, Ordering::SeqCst);

    resume(&r.store, &trun.id, json!({}));
    let tdone = finished(&r.store, &trun.id);
    assert_eq!(
        (tdone.status, epochs(&r.store.run_metrics(&trun.id, &MetricsQuery::default()).unwrap())),
        (RunStatus::Completed, vec![1, 2])
    );
    rt.block_on(assert_v2_model(&http, tdone.model_id.as_deref().unwrap(), "folo2-s", &exp_s));
    assert_weights_clean_v2(
        &r.home.join("runs").join(&trun.id).join("weights/best.folo"),
        "folo2-s",
        &classes,
    );
}

#[test]
fn colab_swarm_supports_folo2_frontier_transfer_and_gates_on_worker_capability() {
    let gated = Env::new("cloud-swarm-folo2-gate");
    gated.cloud.swarm.store(true, Ordering::SeqCst);
    gated.cloud.gates.no_folo2.store(true, Ordering::SeqCst);
    let mut gcfg = cloud_run(&gated.ds, &gated.conn.id, 1);
    gcfg.compute.as_mut().unwrap().swarm_size = 2;
    let grun = gated
        .store
        .create_run_with_options(gcfg, RunOptions { arch: Some("folo2-n".into()), ..Default::default() })
        .unwrap();
    let gdone = gated.finish(&grun.id);
    assert_eq!(
        (gdone.status, gdone.error_code.as_deref(), phase(&gdone), gated.cloud.live()),
        (RunStatus::Failed, Some("cloud_boot_failed"), CloudPhase::Released, 0)
    );

    let e = Env::new("cloud-swarm-folo2-transfer");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    write_v2_weights(
        &e.home.join("models/swarm-folo-s.folo"),
        folo_s_frontier_config(4),
        ["a", "b", "c", "d"].map(String::from).to_vec(),
        64,
        true,
    );
    let src_id = e.store.list_models().unwrap().into_iter().find(|m| m.name == "swarm-folo-s").unwrap().id;
    let mut cfg = cloud_run(&e.ds, &e.conn.id, 1);
    cfg.weights = Some(src_id);
    cfg.compute.as_mut().unwrap().swarm_size = 2;
    let run = e.store.create_run(cfg).unwrap();
    let done = e.finish(&run.id);
    assert_eq!((done.status, phase(&done), e.cloud.live()), (RunStatus::Completed, CloudPhase::Released, 0));
    let expected_v2 =
        ModelV2Config { plus: true, fdr_loops: 1, mhc_neck: true, ..ModelV2Config::compact_default() };
    let (model, arch) = e.store.get_model_with_arch(done.model_id.as_deref().unwrap()).unwrap();
    assert_eq!((arch.as_str(), model.v2.as_ref()), ("folo2-s", Some(&expected_v2)));
    assert_weights_clean_v2(&e.weights(&run.id).join("best.folo"), "folo2-s", &["circle", "square"]);
    assert_eq!(
        ModelFile::open(e.weights(&run.id).join("last.folo")).unwrap().checkpoint().unwrap().train["swarm_size"],
        2
    );
}
