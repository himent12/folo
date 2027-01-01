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
            "dataset_id": self.ds.id,
            "epochs": epochs,
            "batch": 4,
            "imgsz": 64,
            "augment": { "close_mosaic": 1 },
            "compute": self.remote_compute()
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
        let err = done.error.unwrap();
        assert!(err.contains(FEATURE_FOLO2_ARCH) && err.contains("folo2"), "{err}");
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

fn assert_weights_clean_v2(
    path: &Path,
    expected_arch: &str,
    expected_classes: &[&str],
    expected_v2: &ModelV2Config,
) {
    let file = ModelFile::open(path).unwrap();
    let meta = file.metadata();
    assert_eq!(meta.arch, expected_arch, "{}", path.display());
    assert_eq!(meta.classes, expected_classes, "{}", path.display());
    assert_eq!(
        metadata_coco_fit(meta),
        None,
        "transferred/trained cloud checkpoint must never leak folo.coco_fit: {}",
        path.display()
    );
    let c = &meta.config;
    assert_eq!(
        &ModelV2Config {
            spec: c.spec,
            plus: c.plus.unwrap_or(false),
            iou_head: c.iou_head.unwrap_or(false),
            spd_stem: c.spd_stem.unwrap_or(true),
            fullpad: c.fullpad.unwrap_or(true),
            mal_bias_prior: c.mal_bias_prior.unwrap_or(false),
            fdr_loops: c.fdr_loops.unwrap_or(0),
            mhc_neck: c.mhc_neck.unwrap_or(false),
            wide_p5: c.wide_p5.unwrap_or(false),
            spatial_pe: c.spatial_pe.unwrap_or(false),
            area_attn: c.area_attn.unwrap_or(false),
            aifi_layers: c.aifi_layers.unwrap_or(0),
            fdr_cls_ctx: c.fdr_cls_ctx.unwrap_or(false),
            fdr_edge_sample: c.fdr_edge_sample.unwrap_or(false),
            vit_backbone: c.vit_backbone.clone(),
            convnext_backbone: c.convnext_backbone.clone(),
            sta_rich: c.sta_rich.unwrap_or(false),
            sparse_refine_k: c.sparse_refine_k.unwrap_or(0),
            sparse_refine_layers: c.sparse_refine_layers.unwrap_or(0),
            sparse_refine_iter: c.sparse_refine_iter.unwrap_or(false),
        },
        expected_v2,
        "{}",
        path.display()
    );
}

#[test]
fn remote_folo2_scratch_and_frontier_v2n_transfer_preserve_metadata() {
    let r = RemoteEnv::open("cloud-folo2-remote-n", REMOTE_TOKEN, false);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let http = Http::from_store(r.store.clone());
    let expected_classes = ["circle", "square"];

    // 1. Scratch `folo2-n` over loopback remote worker.
    let scratch = json!({ "name": "remote-v2n-scratch", "arch": "folo2-n" });
    let scratch_run = rt.block_on(r.start_v2(&http, 1, scratch));
    let scratch_done = finished(&r.store, &scratch_run.id);
    assert_eq!(scratch_done.status, RunStatus::Completed, "{:?}", log_of(&r.store, &scratch_run.id));
    let scratch_mid = scratch_done.model_id.expect("scratch folo2-n model_id");
    rt.block_on(assert_v2_model(&http, &scratch_mid, "folo2-n", &ModelV2Config::compact_default()));
    for file in ["best.folo", "last.folo"] {
        assert_weights_clean_v2(
            &r.home.join("runs").join(&scratch_run.id).join("weights").join(file),
            "folo2-n",
            &expected_classes,
            &ModelV2Config::compact_default(),
        );
    }

    // 2. Frontier v2 structural config (`wide_p5`, `spatial_pe`, `area_attn`, `aifi_layers`, `fdr_cls_ctx`, `iou_head`).
    let frontier_cfg = FoloV2Config::new("n", 3)
        .unwrap()
        .with_iou_head(true)
        .with_fdr_loops(1)
        .with_mhc_neck(true)
        .with_wide_p5(true)
        .with_spatial_pe(true)
        .with_area_attn(true)
        .with_aifi_layers(1)
        .with_fdr_cls_ctx(true)
        .with_fdr_edge_sample(true);
    let expected_frontier_v2 = ModelV2Config {
        iou_head: true,
        fdr_loops: 1,
        mhc_neck: true,
        wide_p5: true,
        spatial_pe: true,
        area_attn: true,
        aifi_layers: 1,
        fdr_cls_ctx: true,
        fdr_edge_sample: true,
        ..ModelV2Config::compact_default()
    };
    let src_front_path = r.home.join("models/frontier-v2n.folo");
    write_v2_weights(&src_front_path, frontier_cfg, ["a", "b", "c"].map(String::from).to_vec(), 64, true);
    let src_front_id = r
        .store
        .list_models()
        .unwrap()
        .into_iter()
        .find(|m| m.name == "frontier-v2n")
        .expect("frontier model")
        .id;
    let front_run = rt.block_on(r.start_v2(&http, 1, json!({ "weights": src_front_id })));
    let front_done = finished(&r.store, &front_run.id);
    assert_eq!(front_done.status, RunStatus::Completed, "{:?}", log_of(&r.store, &front_run.id));
    let front_mid = front_done.model_id.expect("frontier model_id");
    rt.block_on(assert_v2_model(&http, &front_mid, "folo2-n", &expected_frontier_v2));
    assert_weights_clean_v2(
        &r.home.join("runs").join(&front_run.id).join("weights/best.folo"),
        "folo2-n",
        &expected_classes,
        &expected_frontier_v2,
    );
}

#[test]
fn remote_folo2_s_frontier_transfer_resume_and_coco_fit_isolation() {
    let r = RemoteEnv::open("cloud-folo2-remote-s", REMOTE_TOKEN, false);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let http = Http::from_store(r.store.clone());
    let expected_classes = ["circle", "square"];

    // Transfer fine-tuning from a `folo2-s` (`plus=true, fdr_loops=1, mhc_neck=true, iou_head=false`)
    // COCO-tagged weights file (matching published `folo-s.folo`) without specifying `arch`,
    // plus stop after epoch 1 and remote resume to epoch 2.
    let coco_classes: Vec<String> = COCO_CLASSES.iter().map(|s| (*s).to_string()).collect();
    let src_s_path = r.home.join("models/published-folo-s.folo");
    write_v2_weights(&src_s_path, folo_s_frontier_config(80), coco_classes, 64, true);
    assert_eq!(metadata_coco_fit(ModelFile::open(&src_s_path).unwrap().metadata()), Some(true));
    let expected_s_v2 =
        ModelV2Config { plus: true, fdr_loops: 1, mhc_neck: true, ..ModelV2Config::compact_default() };
    let src_s_id = r
        .store
        .list_models()
        .unwrap()
        .into_iter()
        .find(|m| m.name == "published-folo-s")
        .expect("seeded folo2-s model")
        .id;
    rt.block_on(assert_v2_model(&http, &src_s_id, "folo2-s", &expected_s_v2));

    r.worker.hold_runs_after_epochs(true);
    let transfer_run = rt.block_on(r.start_v2(&http, 2, json!({ "weights": src_s_id })));
    assert!(transfer_run.name.contains("folo2-s"), "{}", transfer_run.name);
    until("epoch 1 synced for folo2-s resume", || run_of(&r.store, &transfer_run.id).best);
    r.store.stop_run(&transfer_run.id).unwrap();
    assert_eq!(finished(&r.store, &transfer_run.id).status, RunStatus::Stopped);
    r.worker.hold_runs_after_epochs(false);

    // Resuming onto a worker lacking FEATURE_FOLO2_ARCH fails in Booting before uploading last.folo.
    let worker_models_before_resume = r.worker.list_models().unwrap().len();
    r.gates.no_folo2.store(true, Ordering::SeqCst);
    resume(&r.store, &transfer_run.id, json!({}));
    let gated_resume = finished(&r.store, &transfer_run.id);
    assert_eq!(gated_resume.status, RunStatus::Failed);
    assert_eq!(gated_resume.error_code.as_deref(), Some("cloud_boot_failed"));
    assert!(
        gated_resume.error.as_deref().is_some_and(|e| e.contains(FEATURE_FOLO2_ARCH)),
        "{:?}",
        gated_resume.error
    );
    assert_eq!(
        r.worker.list_models().unwrap().len(),
        worker_models_before_resume,
        "checkpoint last.folo must not upload when worker lacks folo2_arch"
    );
    r.gates.no_folo2.store(false, Ordering::SeqCst);

    resume(&r.store, &transfer_run.id, json!({}));
    let transfer_done = finished(&r.store, &transfer_run.id);
    assert_eq!(transfer_done.status, RunStatus::Completed, "{:?}", log_of(&r.store, &transfer_run.id));
    assert_eq!(epochs(&r.store.run_metrics(&transfer_run.id, &MetricsQuery::default()).unwrap()), [1, 2]);
    let transfer_mid = transfer_done.model_id.expect("transfer folo2-s model_id");
    for mid in [transfer_mid.clone(), format!("{transfer_mid}-last")] {
        rt.block_on(assert_v2_model(&http, &mid, "folo2-s", &expected_s_v2));
    }
    for file in ["best.folo", "last.folo"] {
        assert_weights_clean_v2(
            &r.home.join("runs").join(&transfer_run.id).join("weights").join(file),
            "folo2-s",
            &expected_classes,
            &expected_s_v2,
        );
    }
}

#[test]
fn remote_worker_lacking_folo2_arch_rejects_scratch_and_transfer_before_uploading() {
    let r = RemoteEnv::open("cloud-folo2-no-cap", REMOTE_TOKEN, true);
    let src_s_path = r.home.join("models/published-folo-s.folo");
    write_v2_weights(
        &src_s_path,
        folo_s_frontier_config(2),
        vec!["circle".into(), "square".into()],
        64,
        false,
    );
    let src_s_id =
        r.store.list_models().unwrap().into_iter().find(|m| m.name == "published-folo-s").unwrap().id;

    let scratch_cfg: TrainConfig = serde_json::from_value(json!({
        "dataset_id": r.ds.id, "epochs": 1, "batch": 2, "imgsz": 64,
        "compute": r.remote_compute()
    }))
    .unwrap();
    let scratch = r
        .store
        .create_run_with_options(
            scratch_cfg,
            RunOptions { arch: Some("folo2-n".into()), ..Default::default() },
        )
        .unwrap();
    r.assert_gated(&scratch.id);

    let transfer_cfg: TrainConfig = serde_json::from_value(json!({
        "dataset_id": r.ds.id, "weights": src_s_id, "epochs": 1, "batch": 2, "imgsz": 64,
        "compute": r.remote_compute()
    }))
    .unwrap();
    let transfer = r.store.create_run(transfer_cfg).unwrap();
    r.assert_gated(&transfer.id);
    assert!(
        r.worker.list_datasets().unwrap().is_empty() && r.worker.list_models().unwrap().is_empty(),
        "capability gating must fail before uploading dataset or weights"
    );
}

#[test]
fn colab_swarm_supports_folo2_frontier_transfer_and_gates_on_worker_capability() {
    // 1. Worker missing `folo2_arch` fails in Booting and releases every allocated worker.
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
    assert!(gdone.error.as_deref().unwrap_or("").contains(FEATURE_FOLO2_ARCH), "{:?}", gdone.error);
    assert!(gated.instances().iter().all(|i| !i.status.is_alive()));

    // 2. 2-worker Colab swarm transfer from `folo2-s` (`plus=true, fdr_loops=1, mhc_neck=true`, `coco_fit=true`).
    let e = Env::new("cloud-swarm-folo2-transfer");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    let src_path = e.home.join("models/swarm-folo-s.folo");
    write_v2_weights(
        &src_path,
        folo_s_frontier_config(4),
        ["a", "b", "c", "d"].map(String::from).to_vec(),
        64,
        true,
    );
    let src_id = e.store.list_models().unwrap().into_iter().find(|m| m.name == "swarm-folo-s").unwrap().id;
    let mut cfg = cloud_run(&e.ds, &e.conn.id, 1);
    cfg.weights = Some(src_id);
    cfg.compute.as_mut().unwrap().swarm_size = 2;
    let est = e.store.estimate_run(cfg.clone()).unwrap();
    assert!(est.est_total_s > 0.0);

    let run = e.store.create_run(cfg).unwrap();
    let done = e.finish(&run.id);
    assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &run.id));
    assert_eq!((phase(&done), e.cloud.live()), (CloudPhase::Released, 0));
    assert!(e.logged(&run.id, "averaged 2 workers"));

    let expected_v2 =
        ModelV2Config { plus: true, fdr_loops: 1, mhc_neck: true, ..ModelV2Config::compact_default() };
    let mid = done.model_id.expect("swarm folo2-s model_id");
    let (model, arch_name) = e.store.get_model_with_arch(&mid).unwrap();
    assert_eq!((arch_name.as_str(), model.v2.as_ref()), ("folo2-s", Some(&expected_v2)));
    for file in ["best.folo", "last.folo"] {
        assert_weights_clean_v2(
            &e.weights(&run.id).join(file),
            "folo2-s",
            &["circle", "square"],
            &expected_v2,
        );
    }
    let last = ModelFile::open(e.weights(&run.id).join("last.folo")).unwrap();
    assert_eq!(last.checkpoint().unwrap().train["swarm_size"], 2);
}
