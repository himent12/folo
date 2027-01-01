//! V1's attention stage (`psa_p5`), class branch (`light_cls`) and nested `C3k` stages (`deep_stages`) as settings of
//! FOLO v2: exact sizes, config and file round trips, gradients, fused outputs, the memory estimate, ONNX export and
//! the GPU forward plan.

use folo_nn::Forward;
use folo_nn::io::{ModelFile, Purpose};
use folo_test_support::TestDir;
use folo_vision::export::onnx::OnnxOptions;
use folo_vision::model::blocks::{C3k2, Init};
use folo_vision::model::quant;
use folo_vision::train::{AutoBatchRequest, estimate_training_footprint};
use folo_vision::{TrainConfig, Trainer};

use crate::*;

fn variants(nc: usize) -> [(&'static str, FoloV2Config, usize); 7] {
    let (a, b) = (v2_cfg("n", nc).with_psa_p5(true), v2_cfg("n", nc).with_light_cls(80));
    [
        ("attention", a.clone(), 2_062_288),
        ("class branch", b.clone(), 1_910_080),
        ("both", a.with_light_cls(80), 1_991_376),
        ("deep stages", v2_cfg("n", nc).with_deep_stages(1), 1_786_656),
        ("deep stages, two blocks", v2_cfg("n", nc).with_deep_stages(2), 1_960_352),
        ("class branch, deep stages", b.clone().with_deep_stages(2), 1_889_440),
        ("class branch, wide", b.with_wide_p5(true), 2_234_752),
    ]
}

/// Gives the FullPAD gates, which start at zero, and the class outputs, which start tiny, values that let the scene
/// vector change the scores.
fn open_gates(m: &FoloV2Model, seed: u64) {
    let mut rng = CoreRng::seed(seed);
    let gates = [&m.neck.pad_p3, &m.neck.pad_p4].into_iter().flatten().map(|pad| (&pad.proj.weight, 4.0));
    for (w, lim) in gates.chain(m.head.levels.iter().map(|l| (&l.cls_branch.out.weight, 0.5))) {
        folo_nn::init::copy_(w, &unif(&mut rng, w.shape().clone(), lim)).unwrap();
    }
}

#[test]
fn v1_blocks_in_v2_sizes_config_and_footprint() {
    let base = v2_cfg("n", 80);
    let text = serde_json::to_string(&base).unwrap()
        + &serde_json::to_string(&base.to_model_config().unwrap()).unwrap();
    for key in ["psa_p5", "light_cls", "deep_stages"] {
        assert!(!text.contains(key), "the default `{key}` must stay out of the files");
    }
    for (label, cfg, want) in variants(80) {
        let m = v2_model(cfg.clone(), Some(7));
        let mc = cfg.to_model_config().unwrap();
        assert_eq!(FoloV2Config::from_model_config(&mc).unwrap(), cfg, "{label}");
        let tcfg = TrainConfig { imgsz: 640, ..TrainConfig::for_arch("folo2-n") };
        let req = AutoBatchRequest::from_train_config(&tcfg, 80, 16, None, None, None)
            .unwrap()
            .with_model_config(mc);
        assert_eq!(estimate_training_footprint(&req).unwrap().model_params, m.num_parameters(), "{label}");
        assert_eq!(v2_fused(cfg).num_parameters(), want, "{label}");
    }
    assert!(v2_cfg("n", 80).with_psa_p5(true).with_spatial_pe(true).validate().is_err());
    assert!(v2_cfg("n", 80).with_light_cls(8).validate().is_err());
    assert!(v2_cfg("n", 80).with_deep_stages(5).validate().is_err());
}

#[test]
fn v1_blocks_in_v2_gradients_fuse_files_and_onnx() {
    let dir = TestDir::new("v2-v1-blocks");
    let x = rand_img_tensor(2, 64, 96, 105);
    for (i, (label, cfg, _)) in variants(2).into_iter().enumerate() {
        let mut m = v2_model(cfg.with_head(HeadMode::O2o), Some(303 + i as u64));
        m.train();
        let out = m.forward(&x).unwrap();
        let o2o_cls = mean_sq(&out.o2o.as_ref().unwrap().1);
        let loss = mean_sq(&out.box_raw).add(&mean_sq(&out.cls_raw)).unwrap().add(&o2o_cls).unwrap();
        let grads = loss.backward().unwrap();
        for (name, p) in m.named_parameters() {
            if name.contains(".psa.") || name.contains(".cls.") || name.contains(".block") {
                let g = f32s(grads.get(&p).unwrap_or_else(|| panic!("{label}: no gradient for `{name}`")));
                assert!(
                    g.iter().all(|v| v.is_finite()) && g.iter().any(|&v| v != 0.0),
                    "{label}: gradient of `{name}`"
                );
            }
        }

        randomize_bn_params(&m, 304, (0.75, 1.35), (-0.15, 0.15));
        m.eval();
        // The FullPAD gates start at zero and would hide the scene vector.
        let closed = run_v2_both_heads(&m, &x);
        open_gates(&m, 305);
        let h0 = run_v2_both_heads(&m, &x);
        let moved = max_abs_diff(&f32s(&closed.0.cls_raw), &f32s(&h0.0.cls_raw));
        assert!(
            !m.config().psa_p5 || moved > 1e-2,
            "{label}: the scene vector moves the scores by only {moved}"
        );
        let path = dir.path().join(format!("{i}.folo"));
        m.save(&path).unwrap();
        let (again, report) =
            FoloV2Model::from_file(&ModelFile::open(&path).unwrap(), Purpose::Training).unwrap();
        assert!(report.skipped.is_empty() && report.missing.is_empty() && again.config() == m.config());
        m.fuse().unwrap();
        let h1 = run_v2_both_heads(&m, &x);
        assert_v2_heads_close(&h0, &h1, 1e-4, label);

        m.set_head_mode(HeadMode::O2m).unwrap();
        let opts = OnnxOptions::new(64);
        let exported = m.to_onnx(&opts).unwrap();
        let x = rand_img_tensor(1, 64, 64, 511);
        if let Some(py) = onnx_python() {
            let mut cases = Vec::new();
            let name = format!("v{i}");
            crate::onnx::push_case(&mut cases, &dir, &name, &exported, &opts, &[x], |_, x| {
                let _g = no_grad();
                crate::onnx::ref_v2(&m.forward(x).unwrap(), false, opts.max_det, &dir, &name)
            });
            crate::onnx::run_onnx_check(&py, &dir, cases);
        }
    }

    let mut m = v2_model(v2_cfg("n", 2).with_psa_p5(true), Some(1));
    m.fuse().unwrap();
    m.eval();
    let x = rand_img_tensor(1, 64, 64, 2);
    let err = quant::calibrate_v2(&m, || [Ok(x.clone())].into_iter(), quant::Method::MinMax).unwrap_err();
    assert!(err.to_string().contains("psa_p5"), "{err}");
}

#[test]
fn v1_blocks_in_v2_train_from_the_settings() {
    let ds_cfg = shapes_cfg(4, 2, 64, 12, &["circle", "square"]);
    let tcfg = TrainConfig {
        v2_psa_p5: Some(true),
        v2_light_cls: Some(80),
        v2_deep_stages: Some(2),
        ..tiny_v2(1, 2)
    };
    let dir = TestDir::new("v2-v1-blocks-train");
    let mut trainer = Trainer::new(tcfg, synth_train_data(&ds_cfg), train_opts(Some(&dir)).0).unwrap();
    assert_eq!(trainer.run().unwrap().status, folo_api::RunStatus::Completed);
    let mc = ModelFile::open(dir.join("weights/last.folo")).unwrap().metadata().config.clone();
    assert_eq!((mc.psa_p5, mc.light_cls, mc.deep_stages), (Some(true), Some(80), Some(2)));
}

/// With one nested block, stage 4 is V1's `C3k2`: the same tensor names, and the same output from the same weights.
#[test]
fn v1_blocks_in_v2_deep_stage_is_v1s_c3k2() {
    let m = v2_model(v2_cfg("n", 4).with_deep_stages(1), Some(11));
    let (stage, mut rng) = (&m.backbone.as_cnn().unwrap().stage4, CoreRng::seed(12));
    let v1 = C3k2::new(128, 128, 1, true, 0.5, &mut Init::new(&mut rng));
    let ours = stage.named_tensors();
    for t in v1.named_tensors() {
        let same = ours.iter().find(|o| o.name == t.name).unwrap_or_else(|| panic!("no `{}`", t.name));
        folo_nn::init::copy_(&t.tensor, &same.tensor).unwrap();
    }
    assert_eq!(ours.len(), v1.named_tensors().len());
    m.eval();
    v1.eval();
    let x = unif(&mut CoreRng::seed(13), [1, 128, 12, 10], 1.0);
    assert_eq!(f32s(&stage.forward(&x).unwrap()), f32s(&v1.forward(&x).unwrap()));
}

#[test]
fn v1_blocks_in_v2_cpu_vs_gpu() {
    let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
    if ctx.summary().device_type == "Cpu" {
        return;
    }
    let Ok(dev) = folo_gpu::init() else { return };
    let x = rand_img_tensor(2, 64, 96, 603);
    let xg = x.to_device(dev).unwrap();
    for (label, cfg, _) in variants(4) {
        let (cpu, mut gpu) = (v2_model(cfg.clone(), Some(601)), v2_model(cfg, Some(601)));
        open_gates(&cpu, 602);
        open_gates(&gpu, 602);
        gpu.to_device(dev).unwrap();
        cpu.train();
        gpu.train();
        let loss =
            |o: &folo_vision::model::v2::HeadOutputV2| mean_sq(&o.box_raw).add(&mean_sq(&o.cls_raw)).unwrap();
        let (a, b) = (cpu.forward(&x).unwrap(), gpu.forward(&xg).unwrap());
        let (ga, gb) = (loss(&a).backward().unwrap(), loss(&b).backward().unwrap());
        for ((name, p), (_, q)) in cpu.named_parameters().into_iter().zip(gpu.named_parameters()) {
            let [u, v] = [ga.get(&p).map(f32s), gb.get(&q).map(f32_host)]
                .map(|g| g.unwrap_or_else(|| panic!("{label}: no gradient for `{name}`")));
            assert!(v.iter().any(|&v| v != 0.0), "{label}: the gradient of `{name}` is zero");
            let d = max_abs_diff(&u, &v);
            assert!(d < 5e-3, "{label}: gradient of `{name}` differs by {d}");
        }

        randomize_bn_params(&cpu, 604, (0.8, 1.2), (-0.1, 0.1));
        let mut cpu = cpu;
        cpu.fuse().unwrap();
        cpu.eval();
        let mut gpu = cpu.fused_eval_clone().unwrap();
        gpu.to_device(dev).unwrap();
        gpu.set_forward_plans(true);
        let _g = no_grad();
        let want = cpu.forward(&x).unwrap();
        for _ in 0..3 {
            let got = gpu.forward(&xg).unwrap();
            for (u, v) in [(&want.box_raw, &got.box_raw), (&want.cls_raw, &got.cls_raw)] {
                let d = max_abs_diff(&f32s(u), &f32_host(v));
                assert!(d < 2e-3, "{label}: fused outputs differ by {d}");
            }
        }
    }
}
