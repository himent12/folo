//! GPU parity, zero-sync, and non-finite rollback tests comparing `run_pipelined_step` directly
//! against `run_standard_step` across all FOLO v2 auxiliary loss, VFM, and teacher distillation terms.

use std::path::Path;
use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::synthetic::SyntheticConfig;
use folo_data::{AugmentConfig, Dataset, ImageFormat, Split};
use folo_nn::{Module, RunningStats};
use folo_test_support::TestDir;

use super::super::distill_step::{VfmBatchTargets, VfmStepInputs, project_vfm_scales};
use super::step::StepInputs;
use crate::boxes::Xyxy;
use crate::loss::{DistillConfig, ImageTargets, LossConfig};
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::model::{DetectorOutput, HeadMode};
use crate::train::{TrainConfig, TrainData, TrainOptions, Trainer};

fn gpu_ctx() -> Option<(folo_core::Device, folo_gpu::GpuContext)> {
    folo_gpu::request_tensor_cores();
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    let dev = folo_gpu::init().ok()?;
    Some((dev, ctx))
}

fn write_yolo_and_vfm_fixture(dir: &Path, imgsz: u32) -> (TrainData, String) {
    let ds_dir = dir.join("ds");
    let synth_cfg = SyntheticConfig {
        images: 6,
        classes: vec!["circle".into(), "square".into()],
        imgsz,
        seed: 41,
        min_objects: 2,
        max_objects: 4,
        empty_fraction: 0.0,
        val_fraction: 1.0 / 3.0,
        ..SyntheticConfig::default()
    };
    folo_data::synthetic::write_yolo(&synth_cfg, &ds_dir, ImageFormat::Png).unwrap();
    let loaded = folo_data::open(&ds_dir).unwrap();
    let train_split = Arc::new(loaded.split(Split::Train).clone());
    let val_split = Arc::new(loaded.split(Split::Val).clone());
    let data = TrainData { train: train_split.clone(), val: val_split, classes: loaded.classes.clone() };

    let vfm_dir = dir.join("vfm");
    std::fs::create_dir_all(&vfm_dir).unwrap();
    let files: Vec<String> = (0..train_split.len())
        .map(|i| train_split.image_path(i).unwrap().file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let (gh, gw, ch) = (4usize, 4usize, 12usize);
    let rec_bytes = 4 + gh * gw * ch;
    let scale = 1.0f32 / 64.0;
    let mut bin = Vec::with_capacity(files.len() * rec_bytes);
    for (slot, _) in files.iter().enumerate() {
        bin.extend_from_slice(&scale.to_le_bytes());
        for i in 0..gh * gw * ch {
            let v = (((slot + 1) * 13 + i * 19) % 97) as f32 / 97.0 - 0.5;
            bin.push(((v / scale).round().clamp(-127.0, 127.0) as i8) as u8);
        }
    }
    let meta = serde_json::json!({
        "version": 1, "model": "dinov2-test", "license": "Apache-2.0",
        "grid_h": gh, "grid_w": gw, "channels": ch, "dtype": "i8", "layout": "hwc",
        "count": files.len(), "record_bytes": rec_bytes, "files": files,
    });
    std::fs::write(vfm_dir.join("meta.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    std::fs::write(vfm_dir.join("features.bin"), bin).unwrap();
    (data, vfm_dir.to_string_lossy().into_owned())
}

fn make_teacher_v2_iou(path: &Path) {
    let mut tcfg = FoloV2Config::new("n", 2).unwrap();
    tcfg.iou_head = true;
    tcfg.fdr_loops = 1;
    let mut m = FoloV2Model::with_rng(tcfg, &mut Rng::seed(99)).unwrap();
    m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    m.save(path).unwrap();
}

fn full_v2_cfg(teacher_path: &Path, vfm_dir: &str, head: HeadMode, amp: bool) -> TrainConfig {
    let mut d = DistillConfig::new(teacher_path.to_string_lossy());
    d.cls_gain = 0.5;
    d.dfl_gain = 1.5;
    d.temperature = 2.0;
    d.bckd_gamma = 1.0;
    d.gt_verify = true;
    d.cross_kd_gain = 0.7;
    d.cwd_gain = 0.6;
    d.cwd_temperature = 3.0;
    d.vfm_dir = Some(vfm_dir.into());
    d.vfm_gain = 0.8;
    d.vfm_p4_gain = 0.4;
    d.iou_gain = 0.5;
    TrainConfig {
        arch: "folo2-n".into(),
        epochs: 2,
        batch: 2,
        nbs: 2,
        imgsz: 64,
        device: "gpu:0".into(),
        amp,
        head,
        workers: 0,
        seed: 17,
        augment: AugmentConfig::none(),
        v2_iou_head: Some(true),
        v2_fdr_loops: Some(2),
        iou_loss_gain: 1.0,
        aux_head_gain: 0.3,
        loss: LossConfig { golsd_weight: 0.5, golsd_temp: 2.0, ..LossConfig::default() },
        distill: Some(d),
        ..TrainConfig::default()
    }
}

fn sample_targets() -> Vec<ImageTargets> {
    vec![
        ImageTargets {
            boxes: vec![Xyxy::new(6.0, 6.0, 34.0, 38.0), Xyxy::new(24.0, 20.0, 58.0, 56.0)],
            labels: vec![0, 1],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(10.0, 12.0, 48.0, 52.0)], labels: vec![1], weights: None },
    ]
}

fn all_trainable_params(t: &Trainer) -> Vec<(String, Tensor)> {
    let mut ps = t.model.named_parameters();
    if let Some(aux) = &t.aux_head {
        ps.extend(aux.named_parameters());
    }
    if let Some(ad) = &t.distill_adapters {
        ps.extend(ad.named_parameters());
    }
    ps
}

fn run_one_mode(
    trainer: &Trainer,
    ctx: &folo_gpu::GpuContext,
    x: &Tensor,
    targets: &[ImageTargets],
    vfm_p5_tm: &(Tensor, Tensor),
    vfm_p4_tm: &(Tensor, Tensor),
    pipelined: bool,
) -> (super::step::StepOutcome, u64) {
    trainer.model.train();
    if let Some(aux) = &trainer.aux_head {
        aux.train();
    }
    let mut snapshot = RunningStats::capture_training(&trainer.model).unwrap();
    if let Some(aux) = &trainer.aux_head {
        snapshot.extend_training(aux).unwrap();
    }
    let loss_cfg = trainer.epoch_loss_cfg(0);
    let o2o_cfg = loss_cfg.o2o_branch(trainer.cfg.o2o_keeps_tal);
    let need_kd_asg = trainer.teacher.is_some()
        && trainer.cfg.distill.as_ref().is_some_and(|d| d.bckd_gamma > 0.0 || d.gt_verify);
    let teacher_batch = trainer.teacher.as_ref().map(|t| t.batch(x).unwrap());
    let v2 = trainer.model.as_v2().unwrap();
    let aux_head = trainer.aux_head.as_ref().unwrap();
    let (v2_out, s_pyr, vp, cross_in, aux_raw) = {
        let _amp = trainer.scaler.is_some().then(folo_core::autocast);
        let taps = v2.forward_training_taps(x, true).unwrap();
        let aux_raw = aux_head
            .forward([&taps.backbone_taps[0], &taps.backbone_taps[1], &taps.backbone_taps[2]])
            .unwrap();
        let cross_in = match (taps.cross_features, &trainer.distill_adapters) {
            (Some(cf), Some(ad)) if ad.has_cross_kd() => Some(ad.project_cross_features(&cf).unwrap()),
            (cf, _) => cf,
        };
        let s_pyr =
            Some(trainer.distill_adapters.as_ref().unwrap().project_pyramid(&taps.neck_pyramid).unwrap());
        let vp =
            project_vfm_scales(trainer.distill_adapters.as_ref(), &taps.neck_pyramid, true, true).unwrap();
        (taps.output, s_pyr, vp, cross_in, aux_raw)
    };
    let cross_out = trainer.teacher.as_ref().zip(cross_in).map(|(t, ci)| t.cross_forward(&ci).unwrap());
    let det_out = DetectorOutput::from_v2(v2_out);
    let (box_raw, cls_raw) = (
        det_out.head.box_raw.to_dtype(DType::F32).unwrap(),
        det_out.head.cls_raw.to_dtype(DType::F32).unwrap(),
    );
    let aux_head_out =
        Some((aux_raw.0.to_dtype(DType::F32).unwrap(), aux_raw.1.to_dtype(DType::F32).unwrap()));
    let inp = StepInputs {
        e: 0,
        n: 2,
        box_raw,
        cls_raw,
        iou_raw: det_out.iou_raw,
        aux_box_raw: det_out.aux_box_raw,
        aux_head_out,
        out: det_out.head,
        targets,
        loss_cfg: &loss_cfg,
        o2o_cfg: &o2o_cfg,
        snapshot: &snapshot,
    };
    let vfm_inputs = VfmStepInputs::zip(
        vp,
        VfmBatchTargets {
            p5: Some((vfm_p5_tm.0.clone(), vfm_p5_tm.1.clone())),
            p4: Some((vfm_p4_tm.0.clone(), vfm_p4_tm.1.clone())),
        },
    );

    ctx.sync().unwrap();
    let ws0 = ctx.work_stats();
    let out = if pipelined {
        trainer
            .run_pipelined_step(ctx, inp, teacher_batch, s_pyr, vfm_inputs, cross_out, need_kd_asg)
            .unwrap()
    } else {
        trainer
            .run_standard_step(Some(ctx), inp, teacher_batch, s_pyr, vfm_inputs, cross_out, need_kd_asg)
            .unwrap()
    };
    let ws1 = ctx.work_stats();
    let waits = (ws1.spin_waits + ws1.blocked_waits) - (ws0.spin_waits + ws0.blocked_waits);
    // Restore BN snapshot so back-to-back runs see identical state.
    snapshot.restore().unwrap();
    (out, waits)
}

#[test]
fn gpu_pipelined_step_matches_standard_across_full_v2_vfm_distill_and_rolls_back_nonfinite() {
    let Some((dev, ctx)) = gpu_ctx() else { return };
    let dir = TestDir::new("pipelined-v2-parity");
    let (data, vfm_dir) = write_yolo_and_vfm_fixture(dir.path(), 64);
    let teacher_path = dir.join("teacher.folo");
    make_teacher_v2_iou(&teacher_path);

    let targets = sample_targets();
    let mut rng = Rng::seed(2026);
    let x_f32 = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let vfm_p5 = (
        Tensor::randn([2, 12, 2, 2], 0.0, 1.0, &mut rng).to_device(dev).unwrap(),
        Tensor::full_with([2, 1, 2, 2], 1.0, DType::F32, dev).unwrap(),
    );
    let vfm_p4 = (
        Tensor::randn([2, 12, 4, 4], 0.0, 1.0, &mut rng).to_device(dev).unwrap(),
        Tensor::full_with([2, 1, 4, 4], 1.0, DType::F32, dev).unwrap(),
    );

    let has_tc = ctx.caps().coop_f16 && ctx.caps().shader_f16;
    let modes: Vec<(HeadMode, bool)> = if has_tc {
        vec![(HeadMode::O2m, false), (HeadMode::O2o, false), (HeadMode::O2m, true)]
    } else {
        vec![(HeadMode::O2m, false), (HeadMode::O2o, false)]
    };

    for (head, amp) in modes {
        let cfg = full_v2_cfg(&teacher_path, &vfm_dir, head, amp);
        let trainer = Trainer::new(cfg, data.clone(), TrainOptions::default()).unwrap();
        let x_in = if amp { x_f32.to_dtype(DType::F16).unwrap() } else { x_f32.clone() };

        // Warmup pipeline cache before counting waits.
        let (std_out, std_waits) = run_one_mode(&trainer, &ctx, &x_in, &targets, &vfm_p5, &vfm_p4, false);
        let (pipe_out, pipe_waits) = run_one_mode(&trainer, &ctx, &x_in, &targets, &vfm_p5, &vfm_p4, true);

        assert!(std_out.finite && pipe_out.finite, "head={head:?} amp={amp}: expected finite");
        assert!(
            pipe_waits <= 1 && std_waits >= 4,
            "head={head:?} amp={amp}: expected pipelined waits <= 1 (got {pipe_waits}) << standard (got {std_waits})"
        );

        let tol = if amp { 2e-3 } else { 2e-4 };
        for (name, a, b) in [
            ("box", pipe_out.items.box_, std_out.items.box_),
            ("cls", pipe_out.items.cls, std_out.items.cls),
            ("dfl", pipe_out.items.dfl, std_out.items.dfl),
        ] {
            assert!((a - b).abs() <= tol + 1e-3 * b.abs(), "{head:?} amp={amp} {name}: {a} vs {b}");
        }
        let (pk, sk) = (pipe_out.kd.unwrap(), std_out.kd.unwrap());
        let (pdet, sdet) = (pk.detector.unwrap(), sk.detector.unwrap());
        for (name, a, b) in [
            ("kd.cls", pdet.0, sdet.0),
            ("kd.dfl", pdet.1, sdet.1),
            ("kd.cwd", pk.cwd.unwrap(), sk.cwd.unwrap()),
            ("kd.vfm", pk.vfm.unwrap(), sk.vfm.unwrap()),
            ("kd.vfm_p4", pk.vfm_p4.unwrap(), sk.vfm_p4.unwrap()),
            ("kd.iou", pk.iou.unwrap(), sk.iou.unwrap()),
        ] {
            assert!((a - b).abs() <= tol + 1e-3 * b.abs(), "{head:?} amp={amp} {name}: {a} vs {b}");
        }

        let (pg, sg) = (pipe_out.grads.unwrap(), std_out.grads.unwrap());
        let scale_inv = trainer.scaler.as_ref().map_or(1.0f32, |s| s.inv_scale());
        for (pname, p) in all_trainable_params(&trainer) {
            let gp = pg.get(&p).unwrap_or_else(|| panic!("pipelined missing grad for {pname}"));
            let gs = sg.get(&p).unwrap_or_else(|| panic!("standard missing grad for {pname}"));
            let vp: Vec<f32> = gp.to_vec::<f32>().unwrap().into_iter().map(|v| v * scale_inv).collect();
            let vs: Vec<f32> = gs.to_vec::<f32>().unwrap().into_iter().map(|v| v * scale_inv).collect();
            let max_ref = vs.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-3);
            let max_diff = vp.iter().zip(&vs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                max_diff <= (if amp { 5e-3 } else { 2e-3 }) * max_ref + 1e-4,
                "{head:?} amp={amp} param {pname}: max_diff={max_diff} (max_ref={max_ref})"
            );
        }
    }

    // Non-finite rollback safety in run_pipelined_step across IoU, GO-LSD, VFM, and O2M poisoning!
    let trainer = Trainer::new(
        full_v2_cfg(&teacher_path, &vfm_dir, HeadMode::O2m, false),
        data.clone(),
        TrainOptions::default(),
    )
    .unwrap();
    for poison in ["iou", "golsd", "vfm", "o2m"] {
        trainer.model.train();
        trainer.aux_head.as_ref().unwrap().train();
        let mut snapshot = RunningStats::capture_training(&trainer.model).unwrap();
        snapshot.extend_training(trainer.aux_head.as_ref().unwrap()).unwrap();
        let bn_before: Vec<Vec<f32>> =
            trainer.model.named_buffers().into_iter().map(|(_, b)| b.to_vec::<f32>().unwrap()).collect();

        let loss_cfg = trainer.epoch_loss_cfg(0);
        let o2o_cfg = loss_cfg.o2o_branch(false);
        let teacher_batch = trainer.teacher.as_ref().map(|t| t.batch(&x_f32).unwrap());
        let v2 = trainer.model.as_v2().unwrap();
        let taps = v2.forward_training_taps(&x_f32, true).unwrap();
        let aux_raw = trainer
            .aux_head
            .as_ref()
            .unwrap()
            .forward([&taps.backbone_taps[0], &taps.backbone_taps[1], &taps.backbone_taps[2]])
            .unwrap();
        let s_pyr =
            Some(trainer.distill_adapters.as_ref().unwrap().project_pyramid(&taps.neck_pyramid).unwrap());
        let vp =
            project_vfm_scales(trainer.distill_adapters.as_ref(), &taps.neck_pyramid, true, true).unwrap();
        let cross_out =
            taps.cross_features.map(|cf| trainer.teacher.as_ref().unwrap().cross_forward(&cf).unwrap());
        let det_out = DetectorOutput::from_v2(taps.output);
        let nan_scalar = Tensor::scalar(f32::NAN).to_device(dev).unwrap();
        let mut box_raw = det_out.head.box_raw.to_dtype(DType::F32).unwrap();
        let cls_raw = det_out.head.cls_raw.to_dtype(DType::F32).unwrap();
        let mut iou_raw = det_out.iou_raw;
        let mut aux_box_raw = det_out.aux_box_raw;
        let mut vfm_p5_p = vfm_p5.0.clone();
        match poison {
            "iou" => iou_raw = iou_raw.map(|t| t.add(&nan_scalar).unwrap()),
            "golsd" => aux_box_raw[0] = aux_box_raw[0].add(&nan_scalar).unwrap(),
            "vfm" => {
                let _g = no_grad();
                vfm_p5_p = vfm_p5_p.add(&nan_scalar).unwrap();
            }
            "o2m" => box_raw = box_raw.add(&nan_scalar).unwrap(),
            _ => unreachable!(),
        }
        let inp = StepInputs {
            e: 0,
            n: 2,
            box_raw,
            cls_raw,
            iou_raw,
            aux_box_raw,
            aux_head_out: Some((
                aux_raw.0.to_dtype(DType::F32).unwrap(),
                aux_raw.1.to_dtype(DType::F32).unwrap(),
            )),
            out: det_out.head,
            targets: &targets,
            loss_cfg: &loss_cfg,
            o2o_cfg: &o2o_cfg,
            snapshot: &snapshot,
        };
        let vfm_inputs = VfmStepInputs::zip(
            vp,
            VfmBatchTargets {
                p5: Some((vfm_p5_p, vfm_p5.1.clone())),
                p4: Some((vfm_p4.0.clone(), vfm_p4.1.clone())),
            },
        );
        let step =
            trainer.run_pipelined_step(&ctx, inp, teacher_batch, s_pyr, vfm_inputs, cross_out, true).unwrap();
        assert!(!step.finite && step.grads.is_none(), "poison={poison}: must mark non-finite & drop grads");
        snapshot.restore().unwrap();
        let bn_after: Vec<Vec<f32>> =
            trainer.model.named_buffers().into_iter().map(|(_, b)| b.to_vec::<f32>().unwrap()).collect();
        assert_eq!(bn_before, bn_after, "poison={poison}: BN running stats must roll back cleanly");
    }

    // End-to-end 1-epoch Trainer::run() smoke + precompile registry check.
    let mut cfg = full_v2_cfg(&teacher_path, &vfm_dir, HeadMode::O2m, false);
    cfg.epochs = 1;
    let mut e2e = Trainer::new(cfg, data, TrainOptions::default()).unwrap();
    let summary = e2e.run().unwrap();
    assert_eq!(summary.epochs_completed, 1);
    assert!(summary.epochs[0].train_loss.total.is_finite());
    assert!(
        ctx.kernels_without_registry().is_empty(),
        "unregistered kernels: {:?}",
        ctx.kernels_without_registry()
    );
}

#[test]
#[ignore = "manual paired RTX 4080 SUPER end-to-end folo2-s training step benchmark"]
fn bench_folo2s_pipelined_vs_standard_step() {
    use std::time::Instant;

    folo_gpu::request_tensor_cores();
    let Some((dev, ctx)) = gpu_ctx() else { return };
    let amp = ctx.caps().coop_f16 && ctx.caps().shader_f16;
    let dir = TestDir::new("bench-folo2s-step");
    let (data, vfm_dir) = write_yolo_and_vfm_fixture(dir.path(), 64);

    let teacher_path = dir.join("teacher_s.folo");
    {
        let mut tcfg = FoloV2Config::new("s", 80).unwrap();
        tcfg.iou_head = true;
        tcfg.fdr_loops = 1;
        let mut m = FoloV2Model::with_rng(tcfg, &mut Rng::seed(77)).unwrap();
        let classes: Vec<String> = (0..80).map(|i| format!("c{i}")).collect();
        m.set_classes(classes).unwrap();
        m.save(&teacher_path).unwrap();
    }
    let classes80: Vec<String> = (0..80).map(|i| format!("c{i}")).collect();
    let data80 = TrainData { classes: classes80, ..data };

    let batch = 16usize;
    let imgsz = 640usize;
    let mut rng = Rng::seed(2026);
    let x_f32 = Tensor::rand_uniform([batch, 3, imgsz, imgsz], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let x_in = if amp { x_f32.to_dtype(DType::F16).unwrap() } else { x_f32 };
    let mut targets = Vec::with_capacity(batch);
    for img in 0..batch {
        let mut boxes = Vec::with_capacity(5);
        let mut labels = Vec::with_capacity(5);
        for g in 0..5 {
            let cx = ((img * 41 + g * 107) % (imgsz - 120) + 60) as f32;
            let cy = ((img * 59 + g * 89) % (imgsz - 120) + 60) as f32;
            let hw = 40.0 + ((img + g) % 4) as f32 * 20.0;
            boxes.push(Xyxy::new(cx - hw, cy - hw, cx + hw, cy + hw));
            labels.push(((img * 5 + g) % 80) as u32);
        }
        targets.push(ImageTargets { boxes, labels, weights: None });
    }
    let vfm_p5 = (
        Tensor::randn([batch, 12, imgsz / 32, imgsz / 32], 0.0, 1.0, &mut rng).to_device(dev).unwrap(),
        Tensor::full_with([batch, 1, imgsz / 32, imgsz / 32], 1.0, DType::F32, dev).unwrap(),
    );
    let vfm_p4 = (
        Tensor::randn([batch, 12, imgsz / 16, imgsz / 16], 0.0, 1.0, &mut rng).to_device(dev).unwrap(),
        Tensor::full_with([batch, 1, imgsz / 16, imgsz / 16], 1.0, DType::F32, dev).unwrap(),
    );

    println!(
        "\n=== End-to-End folo2-s 640p B={batch} (amp={amp}, tc={}) on {} ===",
        ctx.tensor_cores(),
        ctx.summary().name
    );
    println!(
        "{:<44} {:>8} {:>8} {:>7} {:>8} {:>8} {:>6} {:>6}",
        "config", "std_ms", "pipe_ms", "speedup", "std_ips", "pipe_ips", "std_wt", "pip_wt"
    );

    for with_teacher in [false, true] {
        let mut d = if with_teacher {
            let mut dc = DistillConfig::new(teacher_path.to_string_lossy());
            dc.cls_gain = 0.5;
            dc.dfl_gain = 1.5;
            dc.temperature = 4.0;
            dc.bckd_gamma = 1.0;
            dc.gt_verify = true;
            dc.cross_kd_gain = 0.5;
            dc.cwd_gain = 0.5;
            dc.iou_gain = 0.5;
            dc
        } else {
            DistillConfig::new_vfm_dual(vfm_dir.clone(), 1.0, 0.5)
        };
        d.vfm_dir = Some(vfm_dir.clone());
        d.vfm_gain = 1.0;
        d.vfm_p4_gain = 0.5;
        let cfg = TrainConfig {
            arch: "folo2-s".into(),
            epochs: 2,
            batch,
            nbs: batch,
            imgsz: imgsz as u32,
            device: "gpu:0".into(),
            amp,
            head: HeadMode::O2m,
            workers: 0,
            seed: 19,
            augment: AugmentConfig::none(),
            v2_iou_head: Some(true),
            v2_fdr_loops: Some(2),
            iou_loss_gain: 1.0,
            aux_head_gain: 0.3,
            loss: LossConfig { golsd_weight: 0.5, golsd_temp: 2.0, ..LossConfig::default() },
            distill: Some(d),
            ..TrainConfig::default()
        };
        let trainer = Trainer::new(cfg, data80.clone(), TrainOptions::default()).unwrap();
        let run_step = |pipelined: bool| -> (f64, u64) {
            trainer.model.train();
            trainer.aux_head.as_ref().unwrap().train();
            let mut snapshot = RunningStats::capture_training(&trainer.model).unwrap();
            snapshot.extend_training(trainer.aux_head.as_ref().unwrap()).unwrap();
            let loss_cfg = trainer.epoch_loss_cfg(0);
            let o2o_cfg = loss_cfg.o2o_branch(false);
            let need_kd_asg = with_teacher;
            ctx.sync().unwrap();
            let ws0 = ctx.work_stats();
            let t0 = Instant::now();
            let teacher_batch = trainer.teacher.as_ref().map(|t| t.batch(&x_in).unwrap());
            let v2 = trainer.model.as_v2().unwrap();
            let aux_head = trainer.aux_head.as_ref().unwrap();
            let (v2_out, s_pyr, vp, cross_in, aux_raw) = {
                let _amp = trainer.scaler.is_some().then(folo_core::autocast);
                let taps = v2.forward_training_taps(&x_in, with_teacher).unwrap();
                let aux_raw = aux_head
                    .forward([&taps.backbone_taps[0], &taps.backbone_taps[1], &taps.backbone_taps[2]])
                    .unwrap();
                let cross_in = match (taps.cross_features, &trainer.distill_adapters) {
                    (Some(cf), Some(ad)) if ad.has_cross_kd() => {
                        Some(ad.project_cross_features(&cf).unwrap())
                    }
                    (cf, _) => cf,
                };
                let s_pyr = with_teacher.then(|| {
                    trainer.distill_adapters.as_ref().unwrap().project_pyramid(&taps.neck_pyramid).unwrap()
                });
                let vp =
                    project_vfm_scales(trainer.distill_adapters.as_ref(), &taps.neck_pyramid, true, true)
                        .unwrap();
                (taps.output, s_pyr, vp, cross_in, aux_raw)
            };
            let cross_out =
                trainer.teacher.as_ref().zip(cross_in).map(|(t, ci)| t.cross_forward(&ci).unwrap());
            let det_out = DetectorOutput::from_v2(v2_out);
            let (box_raw, cls_raw) = (
                det_out.head.box_raw.to_dtype(DType::F32).unwrap(),
                det_out.head.cls_raw.to_dtype(DType::F32).unwrap(),
            );
            let aux_head_out =
                Some((aux_raw.0.to_dtype(DType::F32).unwrap(), aux_raw.1.to_dtype(DType::F32).unwrap()));
            let inp = StepInputs {
                e: 0,
                n: batch,
                box_raw,
                cls_raw,
                iou_raw: det_out.iou_raw,
                aux_box_raw: det_out.aux_box_raw,
                aux_head_out,
                out: det_out.head,
                targets: &targets,
                loss_cfg: &loss_cfg,
                o2o_cfg: &o2o_cfg,
                snapshot: &snapshot,
            };
            let vfm_inputs = VfmStepInputs::zip(
                vp,
                VfmBatchTargets {
                    p5: Some((vfm_p5.0.clone(), vfm_p5.1.clone())),
                    p4: Some((vfm_p4.0.clone(), vfm_p4.1.clone())),
                },
            );
            let out = if pipelined {
                trainer
                    .run_pipelined_step(&ctx, inp, teacher_batch, s_pyr, vfm_inputs, cross_out, need_kd_asg)
                    .unwrap()
            } else {
                trainer
                    .run_standard_step(
                        Some(&ctx),
                        inp,
                        teacher_batch,
                        s_pyr,
                        vfm_inputs,
                        cross_out,
                        need_kd_asg,
                    )
                    .unwrap()
            };
            assert!(out.finite);
            drop(out);
            ctx.sync().unwrap();
            let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
            let ws1 = ctx.work_stats();
            let waits = (ws1.spin_waits + ws1.blocked_waits) - (ws0.spin_waits + ws0.blocked_waits);
            snapshot.restore().unwrap();
            (dt_ms, waits.saturating_sub(1))
        };

        // Warmup both paths.
        let _ = run_step(false);
        let _ = run_step(true);
        let (mut std_t, mut pip_t) = (Vec::new(), Vec::new());
        let (mut std_w, mut pip_w) = (0u64, 0u64);
        for round in 0..5 {
            for j in 0..2 {
                let is_pipe = (round + j) % 2 == 1;
                let (ms, w) = run_step(is_pipe);
                if is_pipe {
                    pip_t.push(ms);
                    pip_w = w;
                } else {
                    std_t.push(ms);
                    std_w = w;
                }
            }
        }
        std_t.sort_by(f64::total_cmp);
        pip_t.sort_by(f64::total_cmp);
        let (s_med, p_med) = (std_t[2], pip_t[2]);
        let label = if with_teacher {
            "iou+fdr2+golsd+vfm+aux+teacher(full)"
        } else {
            "iou+fdr2+golsd+vfm(P5+P4)+aux"
        };
        println!(
            "{label:<44} {:>8.2} {:>8.2} {:>6.2}x {:>8.1} {:>8.1} {:>6} {:>6}",
            s_med,
            p_med,
            s_med / p_med,
            batch as f64 * 1e3 / s_med,
            batch as f64 * 1e3 / p_med,
            std_w,
            pip_w,
        );
    }
}
