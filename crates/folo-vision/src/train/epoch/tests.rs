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

use super::super::distill_step::{
    StagedVfm, VfmBatchTargets, VfmStepInputs, load_vfm_batch_targets, project_vfm_scales, stage_vfm,
    vfm_scales,
};
use super::step::StepInputs;
use crate::boxes::Xyxy;
use crate::loss::{ClsLossKind, DistillConfig, ImageTargets, LossConfig};
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::model::{DetectorOutput, HeadMode};
use crate::test_util::test_gpu_context;
use crate::train::{TrainConfig, TrainData, TrainOptions, Trainer};

#[test]
fn distill_scaled_preserves_the_recipe_and_scales_each_teacher_term_once() {
    let mut d = DistillConfig {
        teacher: "first.folo,second.folo".into(),
        teacher_weights: Some(vec![1.0, 3.0]),
        cls_gain: 2.0,
        dfl_gain: 3.0,
        cross_kd_gain: 0.5,
        cwd_gain: 0.75,
        iou_gain: 0.25,
        bckd_gamma: 1.5,
        background_cls_scale: 0.5,
        gt_verify: true,
        vfm_p3_gain: 0.25,
        vfm_rel_gain: 2.0,
        ..DistillConfig::new_vfm_dual("features", 1.0, 0.5)
    };
    let old = serde_json::to_value(&d).unwrap();
    assert!(old.get("close_scale").is_none() && old.get("anneal").is_none());
    assert_eq!(serde_json::from_value::<DistillConfig>(old).unwrap(), d);
    assert_eq!(super::epoch_distill_cfg(&d, 1, 2, 1), Some(d.clone()));
    d.close_scale = 0.25;
    let reduced = DistillConfig {
        cls_gain: 0.5,
        dfl_gain: 0.75,
        cwd_gain: 0.1875,
        iou_gain: 0.0625,
        vfm_gain: 0.25,
        vfm_p4_gain: 0.125,
        vfm_p3_gain: 0.0625,
        vfm_rel_gain: 0.5,
        ..d.clone()
    };
    assert_eq!(d.scaled(0.25), reduced);
    assert_eq!(super::epoch_distill_cfg(&d, 0, 2, 1), Some(d.clone()));
    for _ in 0..2 {
        assert_eq!(super::epoch_distill_cfg(&d, 1, 2, 1).as_ref(), Some(&reduced));
    }
    for anneal in [crate::DistillAnneal::Linear, crate::DistillAnneal::Cosine] {
        let recipe = DistillConfig { anneal, close_scale: 0.0, ..d.clone() };
        let mid = super::epoch_distill_cfg(&recipe, 1, 3, 1).unwrap();
        assert_eq!((mid.vfm_p3_gain, mid.vfm_rel_gain), (0.125, 1.0));
        assert_eq!(mid.cross_kd_gain, recipe.cross_kd_gain);
        assert!(super::epoch_distill_cfg(&recipe, 2, 3, 1).is_none());
    }
    let mut bank = DistillConfig::new_vfm("features", 0.5);
    bank.close_scale = 0.0;
    assert!(super::epoch_distill_cfg(&bank, 1, 2, 1).is_none());
    assert_eq!(super::epoch_distill_cfg(&bank, 0, 2, 1), Some(bank));
    for invalid in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
        d.close_scale = invalid;
        assert!(d.validate().unwrap_err().contains("distill.close_scale"));
    }
}

#[test]
fn epoch_targets_use_nchw_canvas_and_keep_scores() {
    let targets =
        super::batch_targets([1, 3, 64, 96], &[[0., 1., 0.5, 0.5, 0.5, 0.5]], Some(&[0.2])).unwrap();
    assert_eq!(targets[0].boxes, [Xyxy::new(24., 16., 72., 48.)]);
    assert_eq!(targets[0].weights.as_deref(), Some(&[0.2][..]));
}

#[test]
fn annealing_reaches_the_floor_at_closure_or_the_last_epoch() {
    use crate::DistillAnneal::{Cosine, Linear, None};
    for close_scale in [0.0, 0.25] {
        for (anneal, quarter) in [(Linear, 0.75), (Cosine, 0.8535534)] {
            let d = DistillConfig { close_scale, anneal, ..DistillConfig::new("teacher") };
            for (epochs, closing) in [(6, 2), (5, 0)] {
                let scales = [1.0, quarter, 0.5, 1.0 - quarter, 0.0, 0.0];
                for e in 0..epochs {
                    let scale = super::distill_scale(&d, e, epochs, closing);
                    let want = close_scale + (1.0 - close_scale) * scales[e as usize];
                    assert!((scale - want).abs() < 1e-6, "{anneal:?} epoch {e}");
                    let kd = super::epoch_distill_cfg(&d, e, epochs, closing);
                    assert_eq!(kd.map(|x| x.cls_gain), (scale != 0.0).then_some(d.cls_gain * scale));
                }
            }
            assert_eq!(super::distill_scale(&d, 0, 1, 0), 1.0);
            assert_eq!(super::distill_scale(&d, 0, 1, 1), close_scale);
            assert_eq!(super::distill_scale(&d, 0, 1, u32::MAX), close_scale);
            assert_eq!(super::distill_scale(&d, u32::MAX, 0, 0), close_scale);
            assert_eq!(super::distill_scale(&d, 1, 2, 0), close_scale);
            assert_eq!(super::distill_scale(&d, 1, 2, 1), close_scale);
            let flat = DistillConfig { anneal: None, ..d };
            assert_eq!(super::distill_scale(&flat, 3, 6, 2), 1.0);
            assert_eq!(super::distill_scale(&flat, 4, 6, 2), close_scale);
            assert_eq!(super::distill_scale(&flat, 5, 6, 0), 1.0);
        }
    }
}

fn wait_count(ctx: &folo_gpu::GpuContext) -> u64 {
    let ws = ctx.work_stats();
    ws.spin_waits + ws.blocked_waits
}

fn vfm_pair(batch: usize, side: usize, dev: folo_core::Device, rng: &mut Rng) -> (Tensor, Tensor) {
    (
        Tensor::randn([batch, 12, side, side], 0.0, 1.0, rng).to_device(dev).unwrap(),
        Tensor::full_with([batch, 1, side, side], 1.0, DType::F32, dev).unwrap(),
    )
}

fn base_v2_train_cfg(
    arch: &str,
    batch: usize,
    imgsz: u32,
    head: HeadMode,
    amp: bool,
    seed: u64,
    d: DistillConfig,
) -> TrainConfig {
    TrainConfig {
        arch: arch.into(),
        epochs: 2,
        batch,
        nbs: batch,
        imgsz,
        device: "gpu:0".into(),
        amp,
        head,
        workers: 0,
        seed,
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

fn make_teacher(path: &Path, scale: &str, classes: Vec<String>, seed: u64) {
    let cfg = FoloV2Config::new(scale, classes.len()).unwrap().with_iou_head(true).with_fdr_loops(1);
    let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap();
    m.set_classes(classes).unwrap();
    m.save(path).unwrap();
}

fn full_v2_cfg(teacher_path: &Path, vfm_dir: &str, head: HeadMode, amp: bool) -> TrainConfig {
    let mut d = DistillConfig::new(teacher_path.to_string_lossy());
    (d.cls_gain, d.dfl_gain, d.temperature, d.bckd_gamma, d.gt_verify) = (0.5, 1.5, 2.0, 1.0, true);
    (d.cross_kd_gain, d.cwd_gain, d.cwd_temperature, d.iou_gain) = (0.7, 0.6, 3.0, 0.5);
    (d.vfm_dir, d.vfm_gain, d.vfm_p4_gain) = (Some(vfm_dir.into()), 0.8, 0.4);
    (d.vfm_p3_gain, d.vfm_rel_gain) = (0.2, 0.6);
    base_v2_train_cfg("folo2-n", 2, 64, head, amp, 17, d)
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

/// Consuming the graph frees it node by node, so a second walk must fail while the gradients of the first stay
/// exactly those of a backward that keeps it, with and without a loss scale.
#[test]
fn step_backward_consumes_its_graph_and_keeps_every_gradient_bit() {
    let mut rng = Rng::seed(5);
    let model = FoloV2Model::with_rng(FoloV2Config::new("n", 2).unwrap(), &mut rng).unwrap();
    model.train();
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng);
    let targets = sample_targets();
    let total = || {
        let out = DetectorOutput::from_v2(model.forward(&x).unwrap()).head;
        let cfg = LossConfig::default();
        crate::loss::detection_loss(&out.box_raw, &out.cls_raw, &out.anchors, &targets, &cfg).unwrap().total
    };
    let bits = |g: &Tensor| g.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
    for scaler in [None, Some(folo_nn::GradScaler::with_options(1024.0, 2.0, 0.5, 2000).unwrap())] {
        let scale = scaler.as_ref().map_or(1.0, |s| s.scale() as f32);
        let kept = total().mul_scalar(scale).unwrap().backward().unwrap();
        let root = total();
        let consumed = super::step::backward_with_scaler(root.clone(), scaler.as_ref()).unwrap();
        for (name, p) in model.named_parameters() {
            assert_eq!(kept.get(&p).map(bits), consumed.get(&p).map(bits), "scale {scale}: {name}");
        }
        assert!(!consumed.is_empty() && consumed.len() == kept.len());
        assert!(matches!(root.backward(), Err(folo_core::Error::Autograd(_))), "the graph is still alive");
    }
}

/// Frees a test context's buffer pool when the test ends.
struct ReleaseGuard(folo_gpu::GpuContext);
impl Drop for ReleaseGuard {
    fn drop(&mut self) {
        let _ = self.0.release_memory();
    }
}

struct StepBatch<'a> {
    x: &'a Tensor,
    targets: &'a [ImageTargets],
    p5: &'a (Tensor, Tensor),
    p4: &'a (Tensor, Tensor),
    p3: Option<&'a (Tensor, Tensor)>,
}

// Capture training state before either timing window. The benchmark includes
// the forward pass, while parity only counts waits inside the step itself.
struct StepFixture<'a> {
    trainer: &'a Trainer,
    ctx: &'a folo_gpu::GpuContext,
    distill: Option<&'a DistillConfig>,
    snapshot: RunningStats,
    loss_cfg: LossConfig,
    o2o_cfg: LossConfig,
}

impl<'a> StepFixture<'a> {
    fn new(trainer: &'a Trainer, ctx: &'a folo_gpu::GpuContext, keeps_tal: bool) -> Self {
        trainer.model.train();
        let aux = trainer.aux_head.as_ref().unwrap();
        aux.train();
        let mut snapshot = RunningStats::capture_training(&trainer.model).unwrap();
        snapshot.extend_training(aux).unwrap();
        let loss_cfg = trainer.epoch_loss_cfg(0);
        let o2o_cfg = loss_cfg.o2o_branch(keeps_tal);
        Self { trainer, ctx, distill: trainer.cfg.distill.as_ref(), snapshot, loss_cfg, o2o_cfg }
    }

    fn run<T>(
        &self,
        batch: &StepBatch<'_>,
        pipelined: bool,
        poison: Option<&str>,
        before_step: impl FnOnce() -> T,
    ) -> (super::step::StepOutcome, T) {
        let (trainer, ctx, x) = (self.trainer, self.ctx, batch.x);
        let with_teacher = trainer.teacher.is_some();
        let need_kd_asg = with_teacher && self.distill.is_some_and(DistillConfig::needs_assignment);
        let teacher_batch = trainer.teacher.as_ref().map(|t| t.batch(x).unwrap());
        let v2 = trainer.model.as_v2().unwrap();
        let aux_head = trainer.aux_head.as_ref().unwrap();
        let (v2_out, s_pyr, vp, cross_in, aux_raw) = {
            let _amp = trainer.scaler.is_some().then(folo_core::autocast);
            let taps = v2.forward_training_taps(x, with_teacher).unwrap();
            let aux_raw = aux_head
                .forward([&taps.backbone_taps[0], &taps.backbone_taps[1], &taps.backbone_taps[2]])
                .unwrap();
            let cross_in = match (taps.cross_features, &trainer.distill_adapters) {
                (Some(cf), Some(ad)) if ad.has_cross_kd() => Some(ad.project_cross_features(&cf).unwrap()),
                (cf, _) => cf,
            };
            let s_pyr = with_teacher.then(|| {
                trainer.distill_adapters.as_ref().unwrap().project_pyramid(&taps.neck_pyramid).unwrap()
            });
            let vp = project_vfm_scales(trainer.distill_adapters.as_ref(), &taps.neck_pyramid, self.distill)
                .unwrap();
            (taps.output, s_pyr, vp, cross_in, aux_raw)
        };
        let cross_out = trainer.teacher.as_ref().zip(cross_in).map(|(t, ci)| t.cross_forward(&ci).unwrap());
        let det_out = DetectorOutput::from_v2(v2_out);
        let heads = |b, c, shared| crate::loss::loss_head_inputs(b, c, &self.loss_cfg, shared).unwrap();
        let (box_raw, cls_raw) =
            heads(&det_out.head.box_raw, &det_out.head.cls_raw, trainer.teacher.is_some());
        let aux_head_out = Some(heads(&aux_raw.0, &aux_raw.1, false));
        let mut inp = StepInputs {
            e: 0,
            n: batch.targets.len(),
            box_raw,
            cls_raw,
            iou_raw: det_out.iou_raw,
            aux_box_raw: det_out.aux_box_raw,
            aux_head_out,
            sparse_aux: Vec::new(),
            sparse_cdn_loss: None,
            out: det_out.head,
            targets: batch.targets,
            loss_cfg: &self.loss_cfg,
            distill: self.distill,
            o2o_cfg: &self.o2o_cfg,
            snapshot: &self.snapshot,
        };
        let mut p5 = batch.p5.clone();
        if let Some(term) = poison {
            let nan = Tensor::scalar(f32::NAN).to_device(x.device()).unwrap();
            match term {
                "iou" => inp.iou_raw = Some(inp.iou_raw.unwrap().add(&nan).unwrap()),
                "golsd" => inp.aux_box_raw[0] = inp.aux_box_raw[0].add(&nan).unwrap(),
                "vfm" => {
                    let _g = no_grad();
                    p5.0 = p5.0.add(&nan).unwrap();
                }
                "o2m" => inp.box_raw = inp.box_raw.add(&nan).unwrap(),
                _ => panic!("unknown term {term}"),
            }
        }
        let vfm_inputs = VfmStepInputs {
            preds: vp,
            targets: VfmBatchTargets { p5: Some(p5), p4: Some(batch.p4.clone()), p3: batch.p3.cloned() },
        };
        let start = before_step();
        let out = if pipelined {
            assert!(inp.can_pipe(trainer.device, teacher_batch.as_ref(), cross_out.as_ref()));
            trainer
                .run_pipelined_step(ctx, inp, teacher_batch, s_pyr, vfm_inputs, cross_out, need_kd_asg)
                .unwrap()
        } else {
            trainer
                .run_standard_step(Some(ctx), inp, teacher_batch, s_pyr, vfm_inputs, cross_out, need_kd_asg)
                .unwrap()
        };
        (out, start)
    }
}

/// The feeder stages the targets of exactly the scales the losses read, those above the staging budget stay on the
/// host, and either way the device gets the loader's bits.
#[test]
fn gpu_epoch_source_stages_the_vfm_targets_its_losses_read() {
    let Ok(ctx) = folo_gpu::GpuContext::new() else { return };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return;
    }
    let dev = folo_core::Device::Gpu(26);
    folo_gpu::register(ctx.clone(), dev).unwrap();
    let _release_guard = ReleaseGuard(ctx.clone());
    assert_eq!(vfm_scales(None), [false; 3]);
    let dir = TestDir::new("epoch-source-vfm");
    let (data, bank) = write_yolo_and_vfm_fixture(dir.path(), 64);
    let p3_rel =
        DistillConfig { vfm_p3_gain: 0.25, vfm_rel_gain: 0.75, ..DistillConfig::new_vfm(&bank, 0.0) };
    for (d, scales) in
        [(DistillConfig::new_vfm_dual(&bank, 1.0, 0.5), [true, true, false]), (p3_rel, [true, false, true])]
    {
        let cfg = TrainConfig {
            device: dev.to_string(),
            ..base_v2_train_cfg("folo2-n", 2, 64, HeadMode::O2m, false, 17, d.clone())
        };
        let trainer = Trainer::new(cfg, data.clone(), TrainOptions::default()).unwrap();
        let mut fed = trainer.start_epoch(0).unwrap();
        for host in trainer.loader.epoch(0) {
            let (mut batch, pixels, staged) = fed.next().unwrap().unwrap();
            assert!(pixels.is_some());
            assert_eq!(staged.each_ref().map(Option::is_some), scales);
            let load = |b: &mut folo_data::Batch, s, dev| {
                load_vfm_batch_targets(b, s, Some(&d), dev).map(|t| {
                    [t.p5, t.p4, t.p3].map(|pair| {
                        pair.map(|(t, m)| [t, m].map(|x| (x.dims().to_vec(), x.to_vec::<f32>().unwrap())))
                    })
                })
            };
            let got = load(&mut batch, staged, dev).unwrap();
            assert_eq!(got.each_ref().map(Option::is_some), scales);
            let host = host.unwrap();
            assert_eq!(got, load(&mut host.clone(), StagedVfm::default(), folo_core::Device::Cpu).unwrap());
            let err = load(&mut batch, StagedVfm::default(), dev).unwrap_err();
            assert!(err.to_string().contains("missing vfm_target"), "{err}");

            // 25 KiB hold the 24 KiB of pixels and the P5 target (a 512 B buffer), but not P4 (1.5 KiB) or P3 (6 KiB).
            let mut tight = host.clone();
            let part = stage_vfm(&ctx, &mut tight, scales, 25 << 10).unwrap();
            assert_eq!(part.each_ref().map(Option::is_some), [true, false, false]);
            assert_eq!(got, load(&mut tight, part, dev).unwrap());

            let staged = stage_vfm(&ctx, &mut host.clone(), scales, u64::MAX).unwrap();
            let err = load(&mut host.clone(), staged, folo_core::Device::Gpu(27)).unwrap_err();
            assert!(err.to_string().contains("no GPU context for gpu:27"), "{err}");
            let mut wrong = host;
            let staged = stage_vfm(&ctx, &mut wrong, scales, u64::MAX).unwrap();
            wrong.vfm_shape = wrong.vfm_shape.map(|[b, c, h, w]| [b, c + 1, h, w]);
            let err = load(&mut wrong, staged, dev).unwrap_err();
            assert!(err.to_string().contains("staged VFM buffer holds"), "{err}");
        }
        assert!(fed.next().is_none());
    }
}

#[test]
fn gpu_pipelined_step_matches_standard_across_full_v2_vfm_distill_and_rolls_back_nonfinite() {
    // Wait counts cover a whole context. Keep unrelated tests' downloads out of this measurement
    // and request tensor cores independently of whoever initialized the shared context first.
    let options = folo_gpu::GpuOptions { tensor_cores: Some(true), ..folo_gpu::GpuOptions::from_env() };
    let Ok(ctx) = folo_gpu::GpuContext::with_options(&options) else { return };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return;
    }
    let dev = folo_core::Device::Gpu(21);
    folo_gpu::register(ctx.clone(), dev).unwrap();
    let _release_guard = ReleaseGuard(ctx.clone());
    let dir = TestDir::new("pipelined-v2-parity");
    let (data, vfm_dir) = write_yolo_and_vfm_fixture(dir.path(), 64);
    let teacher_path = dir.join("teacher.folo");
    make_teacher(&teacher_path, "n", vec!["circle".into(), "square".into()], 99);

    let targets = sample_targets();
    let mut rng = Rng::seed(2026);
    let x_f32 = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let vfm_p3 = vfm_pair(2, 8, dev, &mut rng);
    let (vfm_p5, vfm_p4) = (vfm_pair(2, 2, dev, &mut rng), vfm_pair(2, 4, dev, &mut rng));

    let mut modes =
        vec![(HeadMode::O2m, false, false), (HeadMode::O2o, false, false), (HeadMode::O2m, false, true)];
    if ctx.caps().coop_f16 && ctx.caps().shader_f16 {
        modes.push((HeadMode::O2m, true, false));
    }

    for (head, amp, closed) in modes {
        let mut cfg = full_v2_cfg(&teacher_path, &vfm_dir, head, amp);
        cfg.device = dev.to_string();
        cfg.multi_scale = 0.25;
        cfg.loss.pseudo_weight_gamma = 1.5;
        cfg.loss.pseudo_ignore_below = 0.3;
        if closed {
            cfg.loss.cls_loss = ClsLossKind::Qfl;
        } else if head == HeadMode::O2o {
            cfg.loss.cls_loss = ClsLossKind::Vfl;
        } else {
            cfg.loss.mal_gamma = 1.5;
        }
        let mut targets = sample_targets();
        targets[0].weights = Some(vec![1., 0.2]);
        targets[1].weights = Some(vec![0.65]);
        let d = cfg.distill.as_mut().unwrap();
        d.close_scale = 0.25;
        if closed {
            d.background_cls_scale = 0.25;
        }
        let scheduled = super::epoch_distill_cfg(d, u32::from(closed), 2, 1).unwrap();
        // Independent reference for the closed-window losses and every parameter gradient.
        // The CrossKD multiplier stays at 0.7 because it uses the reduced class and DFL gains.
        let mut explicit = d.clone();
        if closed {
            (explicit.cls_gain, explicit.dfl_gain) = (0.125, 0.375);
            (explicit.cwd_gain, explicit.iou_gain) = (0.15, 0.125);
            (explicit.vfm_gain, explicit.vfm_p4_gain) = (0.2, 0.1);
            (explicit.vfm_p3_gain, explicit.vfm_rel_gain) = (0.05, 0.15);
        }
        let mut trainer = Trainer::new(cfg, data.clone(), TrainOptions::default()).unwrap();
        if amp {
            // This one-step fixture never runs the optimizer's dynamic backoff. At the default
            // initial scale (65536) both paths overflow on T4 before gradients can be compared.
            trainer.scaler = Some(folo_nn::GradScaler::with_options(1024.0, 2.0, 0.5, 2000).unwrap());
        }
        let x_in = if amp { x_f32.to_dtype(DType::F16).unwrap() } else { x_f32.clone() };

        let batch = StepBatch { x: &x_in, targets: &targets, p5: &vfm_p5, p4: &vfm_p4, p3: Some(&vfm_p3) };
        let run_step = |pipelined: bool, poison: Option<&str>| {
            let mut fixture = StepFixture::new(&trainer, &ctx, trainer.cfg.o2o_keeps_tal);
            fixture.distill = Some(if pipelined { &scheduled } else { &explicit });
            let (out, (w0, held)) = fixture.run(&batch, pipelined, poison, || {
                ctx.sync().unwrap();
                ctx.reset_peak_memory();
                (wait_count(&ctx), ctx.peak_memory().live_bytes)
            });
            let waits = wait_count(&ctx) - w0;
            // `held` is the whole forward graph. A step that kept it until backward ends would peak above
            // it by at least every parameter gradient, so staying below proves activations are handed back.
            let peak = ctx.peak_memory().peak_live_bytes;
            let grads = out.grads.as_ref().expect("finite step");
            let grad_bytes: u64 = all_trainable_params(&trainer)
                .iter()
                .filter_map(|(_, p)| grads.get(p))
                .map(|g| folo_gpu::pool::size_class(4 * g.numel() as u64))
                .sum();
            assert!(
                peak < held + grad_bytes,
                "pipelined={pipelined}: peak {peak} B with {held} B of graph and {grad_bytes} B of gradients"
            );
            fixture.snapshot.restore().unwrap();
            (out, waits)
        };
        let ((std_out, std_waits), (pipe_out, pipe_waits)) = (run_step(false, None), run_step(true, None));
        assert!(std_out.finite && pipe_out.finite, "head={head:?} amp={amp}: expected finite");
        assert!(pipe_waits <= 1 && std_waits >= 4, "head={head:?} amp={amp}: {pipe_waits} vs {std_waits}");

        let tol = if amp { 2e-3 } else { 2e-4 };
        let ((pk, sk), (pdet, sdet)) = {
            let (pk, sk) = (pipe_out.kd.unwrap(), std_out.kd.unwrap());
            let dets = (pk.detector.unwrap(), sk.detector.unwrap());
            ((pk, sk), dets)
        };
        for (name, a, b) in [
            ("box", pipe_out.items.box_, std_out.items.box_),
            ("cls", pipe_out.items.cls, std_out.items.cls),
            ("dfl", pipe_out.items.dfl, std_out.items.dfl),
            ("kd.cls", pdet.0, sdet.0),
            ("kd.dfl", pdet.1, sdet.1),
            ("kd.cwd", pk.cwd.unwrap(), sk.cwd.unwrap()),
            ("kd.vfm", pk.vfm.unwrap(), sk.vfm.unwrap()),
            ("kd.vfm_p4", pk.vfm_p4.unwrap(), sk.vfm_p4.unwrap()),
            ("kd.vfm_p3", pk.vfm_p3.unwrap(), sk.vfm_p3.unwrap()),
            ("kd.vfm_rel", pk.vfm_rel.unwrap(), sk.vfm_rel.unwrap()),
            ("kd.iou", pk.iou.unwrap(), sk.iou.unwrap()),
        ] {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= tol + 1e-3 * b.abs(),
                "{head:?} amp={amp} closed={closed} {name}: {a} vs {b}"
            );
        }

        let (pg, sg) = (pipe_out.grads.unwrap(), std_out.grads.unwrap());
        let scale_inv = trainer.scaler.as_ref().map_or(1.0f32, |s| s.inv_scale());
        for (pname, p) in all_trainable_params(&trainer) {
            let scaled = |g: Option<&Tensor>, tag| -> Vec<f32> {
                g.unwrap_or_else(|| panic!("{tag} missing grad for {pname}"))
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(|v| v * scale_inv)
                    .collect()
            };
            let (vp, vs) = (scaled(pg.get(&p), "pipelined"), scaled(sg.get(&p), "standard"));
            assert!(
                vp.iter().chain(&vs).all(|v| v.is_finite()),
                "{head:?} amp={amp} closed={closed} param {pname}: non-finite gradient"
            );
            let max_ref = vs.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-3);
            let max_diff = vp.iter().zip(&vs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                max_diff <= (if amp { 5e-3 } else { 2e-3 }) * max_ref + 1e-4,
                "{head:?} amp={amp} closed={closed} param {pname}: max_diff={max_diff} (max_ref={max_ref})"
            );
        }
    }

    // Non-finite rollback safety in run_pipelined_step across IoU, GO-LSD, VFM, and O2M poisoning!
    let mut cfg = full_v2_cfg(&teacher_path, &vfm_dir, HeadMode::O2m, false);
    cfg.device = dev.to_string();
    let trainer = Trainer::new(cfg.clone(), data.clone(), TrainOptions::default()).unwrap();
    let batch = StepBatch { x: &x_f32, targets: &targets, p5: &vfm_p5, p4: &vfm_p4, p3: Some(&vfm_p3) };
    let buffers = || {
        trainer.model.named_buffers().into_iter().map(|(_, b)| b.to_vec::<f32>().unwrap()).collect::<Vec<_>>()
    };
    for (poison, pipelined) in
        [("iou", true), ("iou", false), ("golsd", true), ("golsd", false), ("vfm", true), ("o2m", true)]
    {
        let fixture = StepFixture::new(&trainer, &ctx, false);
        let before = buffers();
        let (step, ()) = fixture.run(&batch, pipelined, Some(poison), || {});
        assert!(
            !step.finite && step.grads.is_none(),
            "poison={poison} pipelined={pipelined}: must mark non-finite & drop grads"
        );
        fixture.snapshot.restore().unwrap();
        assert_eq!(
            before,
            buffers(),
            "poison={poison} pipelined={pipelined}: BN running stats must roll back cleanly"
        );
    }

    // End-to-end 1-epoch Trainer::run() smoke + precompile registry check.
    let mut e2e = Trainer::new(TrainConfig { epochs: 1, ..cfg }, data, TrainOptions::default()).unwrap();
    let summary = e2e.run().unwrap();
    assert!(summary.epochs_completed == 1 && summary.epochs[0].train_loss.total.is_finite());
    assert!(ctx.kernels_without_registry().is_empty(), "unregistered: {:?}", ctx.kernels_without_registry());
}

#[test]
fn gpu_pipelined_step_matches_standard_for_sparse_aux_and_cdn_with_rollback() {
    let options = folo_gpu::GpuOptions { tensor_cores: Some(true), ..folo_gpu::GpuOptions::from_env() };
    let Ok(ctx) = folo_gpu::GpuContext::with_options(&options) else { return };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return;
    }
    let dev = folo_core::Device::Gpu(22);
    folo_gpu::register(ctx.clone(), dev).unwrap();
    let _release_guard = ReleaseGuard(ctx.clone());
    let dir = TestDir::new("pipelined-sparse-cdn-parity");
    let (data, _) = write_yolo_and_vfm_fixture(dir.path(), 64);
    let targets = sample_targets();
    let mut rng = Rng::seed(2028);
    let x_f32 = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng).to_device(dev).unwrap();

    let mut cfg = TrainConfig {
        arch: "folo2-n".into(),
        epochs: 2,
        batch: 2,
        nbs: 2,
        imgsz: 64,
        device: dev.to_string(),
        amp: false,
        head: HeadMode::O2o,
        workers: 0,
        seed: 31,
        augment: AugmentConfig::none(),
        v2_iou_head: Some(true),
        v2_sparse_refine_k: Some(32),
        v2_sparse_refine_layers: Some(2),
        iou_loss_gain: 1.0,
        sparse_aux_gain: 0.5,
        sparse_cdn_gain: 0.75,
        sparse_cdn_groups: 3,
        ..TrainConfig::default()
    };
    cfg.loss.cls_loss = ClsLossKind::Vfl;
    let trainer = Trainer::new(cfg, data, TrainOptions::default()).unwrap();
    trainer.model.train();
    let snapshot = RunningStats::capture_training(&trainer.model).unwrap();
    let loss_cfg = trainer.epoch_loss_cfg(0);
    let o2o_cfg = loss_cfg.o2o_branch(trainer.cfg.o2o_keeps_tal);
    let sparse_ctx = crate::model::v2::SparseTrainContext {
        want_aux_layers: true,
        cdn: Some(crate::model::v2::SparseCdnInput {
            targets: &targets,
            cdn_cfg: crate::model::v2::CdnConfig::with_groups(3),
            loss_cfg: &loss_cfg,
            iou_loss_gain: 1.0,
            cdn_gain: 0.75,
            seed: 99,
        }),
    };

    let run_one = |pipelined: bool, poison: Option<&str>| {
        let pass = trainer.model.forward_sparse_train(&x_f32, false, false, false, &sparse_ctx).unwrap();
        let det_out = pass.output;
        let (box_raw, cls_raw) = (
            det_out.head.box_raw.to_dtype(DType::F32).unwrap(),
            det_out.head.cls_raw.to_dtype(DType::F32).unwrap(),
        );
        let mut inp = StepInputs {
            e: 0,
            n: targets.len(),
            box_raw,
            cls_raw,
            iou_raw: det_out.iou_raw,
            aux_box_raw: det_out.aux_box_raw,
            aux_head_out: None,
            sparse_aux: pass.sparse.aux_layers,
            sparse_cdn_loss: pass.sparse.cdn_loss,
            out: det_out.head,
            targets: &targets,
            loss_cfg: &loss_cfg,
            distill: None,
            o2o_cfg: &o2o_cfg,
            snapshot: &snapshot,
        };
        if let Some(term) = poison {
            let nan = Tensor::scalar(f32::NAN).to_device(dev).unwrap();
            match term {
                "sparse_aux" => inp.sparse_aux[0].0 = inp.sparse_aux[0].0.add(&nan).unwrap(),
                "sparse_cdn" => inp.sparse_cdn_loss = Some(inp.sparse_cdn_loss.unwrap().add(&nan).unwrap()),
                _ => panic!("unknown poison {term}"),
            }
        }
        let vfm = VfmStepInputs {
            preds: super::super::distill_step::VfmStepPreds::default(),
            targets: VfmBatchTargets { p5: None, p4: None, p3: None },
        };
        ctx.sync().unwrap();
        let w0 = wait_count(&ctx);
        let step = if pipelined {
            assert!(inp.can_pipe(trainer.device, None, None));
            trainer.run_pipelined_step(&ctx, inp, None, None, vfm, None, false).unwrap()
        } else {
            trainer.run_standard_step(Some(&ctx), inp, None, None, vfm, None, false).unwrap()
        };
        let waits = wait_count(&ctx) - w0;
        (step, waits)
    };

    let (std_out, std_waits) = run_one(false, None);
    snapshot.restore().unwrap();
    let (pipe_out, pipe_waits) = run_one(true, None);
    snapshot.restore().unwrap();
    assert!(std_out.finite && pipe_out.finite);
    assert!(
        pipe_waits <= 1 && std_waits >= 2,
        "sparse aux+cdn pipelined step added synchronous readbacks: pipe={pipe_waits} vs std={std_waits}"
    );
    assert!((pipe_out.items.total() - std_out.items.total()).abs() < 2e-4);
    let (pg, sg) = (pipe_out.grads.unwrap(), std_out.grads.unwrap());
    for (name, p) in trainer.model.named_parameters() {
        let vp = pg.get(&p).unwrap().to_vec::<f32>().unwrap();
        let vs = sg.get(&p).unwrap().to_vec::<f32>().unwrap();
        assert!(vp.iter().chain(&vs).all(|v| v.is_finite()), "param {name}: non-finite gradient");
        let max_ref = vs.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-3);
        let max_diff = vp.iter().zip(&vs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff <= 2e-3 * max_ref + 1e-4, "param {name}: diff={max_diff}");
    }

    // Poisoning sparse_aux or sparse_cdn must mark non-finite, drop grads, and restore BN stats.
    let before: Vec<_> =
        trainer.model.named_buffers().into_iter().map(|(_, b)| b.to_vec::<f32>().unwrap()).collect();
    for (poison, pipelined) in
        [("sparse_aux", true), ("sparse_aux", false), ("sparse_cdn", true), ("sparse_cdn", false)]
    {
        let (step, _) = run_one(pipelined, Some(poison));
        assert!(!step.finite && step.grads.is_none(), "poison={poison} pipe={pipelined}");
        snapshot.restore().unwrap();
        let after: Vec<_> =
            trainer.model.named_buffers().into_iter().map(|(_, b)| b.to_vec::<f32>().unwrap()).collect();
        assert_eq!(before, after, "BN rollback poison={poison} pipe={pipelined}");
    }
}

#[test]
fn gpu_standard_aux_losses_match_host_assignment_with_distinct_refinement_steps() {
    use crate::loss::{RunTerms, TrainingAssignment, assign_batch_device, detection_loss_for_distill_in_run};
    use crate::test_util::assert_tensors_close;

    let Some((dev, _)) = test_gpu_context() else { return };
    let anchors = crate::decode::make_anchors(64, 64, &[8, 16, 32], 0.5);
    let mut rng = Rng::seed(317);
    let mut logits = |ch| {
        Tensor::randn([2, ch, anchors.len()], 0.0, 0.7, &mut rng).to_device(dev).unwrap().requires_grad_()
    };
    let cfg = LossConfig { reg_max: 4, golsd_weight: 0.7, golsd_temp: 2.0, ..LossConfig::default() };
    let (bx, cls, iou) = (logits(16), logits(2), logits(1));
    // At initialization the FDR steps can be identical. Exercise nonzero gradients for both here.
    let early = vec![logits(16), logits(16)];
    let targets = sample_targets();
    let (loss, device) =
        detection_loss_for_distill_in_run(&bx, &cls, &anchors, &targets, &cfg, true, RunTerms::default())
            .unwrap();
    let device = device.unwrap();
    assert!(matches!(device, TrainingAssignment::Device { .. }));
    assert!(loss.target_score_sum > 1.0);
    let host = TrainingAssignment::Host(assign_batch_device(&bx, &cls, &anchors, &targets, &cfg).unwrap());
    let inputs = StepInputs {
        e: 0,
        n: targets.len(),
        box_raw: bx.clone(),
        cls_raw: cls.clone(),
        iou_raw: Some(iou.clone()),
        aux_box_raw: early,
        aux_head_out: None,
        sparse_aux: Vec::new(),
        sparse_cdn_loss: None,
        out: crate::model::HeadOutput {
            box_raw: bx,
            cls_raw: cls,
            mode: HeadMode::O2m,
            o2o: None,
            anchors,
            reg_max: cfg.reg_max,
            num_classes: 2,
        },
        targets: &targets,
        loss_cfg: &cfg,
        distill: None,
        o2o_cfg: &cfg,
        snapshot: &RunningStats::capture(&folo_nn::Identity).unwrap(),
    };
    let fused = inputs.standard_aux_loss(&device, 1.25).unwrap().unwrap();
    let reference = inputs.standard_aux_loss(&host, 1.25).unwrap().unwrap();
    assert_tensors_close(&fused, &reference, 1e-4, "IoU quality + GO-LSD");
    let (got, want) = (fused.backward().unwrap(), reference.backward().unwrap());
    assert!(got.get(&inputs.box_raw).is_none() && got.get(&inputs.cls_raw).is_none());
    for leaf in std::iter::once(&iou).chain(&inputs.aux_box_raw) {
        let grad = got.get(leaf).unwrap();
        assert!(grad.to_vec::<f32>().unwrap().iter().any(|v| v.abs() > 1e-6));
        assert_tensors_close(grad, want.get(leaf).unwrap(), 3e-5, "auxiliary gradient");
    }
}

#[test]
#[ignore = "manual paired RTX 4080 SUPER end-to-end folo2-s training step benchmark"]
fn bench_folo2s_pipelined_vs_standard_step() {
    use std::time::Instant;

    folo_gpu::request_tensor_cores();
    let Some((dev, ctx)) = test_gpu_context() else { return };
    let amp = ctx.caps().coop_f16 && ctx.caps().shader_f16;
    let dir = TestDir::new("bench-folo2s-step");
    let (data, vfm_dir) = write_yolo_and_vfm_fixture(dir.path(), 64);

    let teacher_path = dir.join("teacher_s.folo");
    let classes80: Vec<String> = (0..80).map(|i| format!("c{i}")).collect();
    make_teacher(&teacher_path, "s", classes80.clone(), 77);
    let data80 = TrainData { classes: classes80, ..data };

    let (batch, imgsz, mut rng) = (16usize, 640usize, Rng::seed(2026));
    let x_f32 = Tensor::rand_uniform([batch, 3, imgsz, imgsz], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let x_in = if amp { x_f32.to_dtype(DType::F16).unwrap() } else { x_f32 };
    let targets: Vec<_> = (0..batch)
        .map(|img| ImageTargets {
            boxes: (0..5)
                .map(|g| {
                    let cx = ((img * 41 + g * 107) % (imgsz - 120) + 60) as f32;
                    let cy = ((img * 59 + g * 89) % (imgsz - 120) + 60) as f32;
                    let hw = 40.0 + ((img + g) % 4) as f32 * 20.0;
                    Xyxy::new(cx - hw, cy - hw, cx + hw, cy + hw)
                })
                .collect(),
            labels: (0..5).map(|g| ((img * 5 + g) % 80) as u32).collect(),
            weights: None,
        })
        .collect();
    let (vfm_p5, vfm_p4) =
        (vfm_pair(batch, imgsz / 32, dev, &mut rng), vfm_pair(batch, imgsz / 16, dev, &mut rng));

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
            (dc.cls_gain, dc.dfl_gain, dc.temperature, dc.bckd_gamma, dc.gt_verify) =
                (0.5, 1.5, 4.0, 1.0, true);
            (dc.cross_kd_gain, dc.cwd_gain, dc.iou_gain) = (0.5, 0.5, 0.5);
            dc
        } else {
            DistillConfig::new_vfm_dual(vfm_dir.clone(), 1.0, 0.5)
        };
        (d.vfm_dir, d.vfm_gain, d.vfm_p4_gain) = (Some(vfm_dir.clone()), 1.0, 0.5);
        let cfg = base_v2_train_cfg("folo2-s", batch, imgsz as u32, HeadMode::O2m, amp, 19, d);
        let trainer = Trainer::new(cfg, data80.clone(), TrainOptions::default()).unwrap();
        let inputs = StepBatch { x: &x_in, targets: &targets, p5: &vfm_p5, p4: &vfm_p4, p3: None };
        let run_step = |pipelined: bool| -> (f64, u64) {
            let fixture = StepFixture::new(&trainer, &ctx, false);
            ctx.sync().unwrap();
            let (w0, t0) = (wait_count(&ctx), Instant::now());
            let (out, ()) = fixture.run(&inputs, pipelined, None, || {});
            assert!(out.finite);
            drop(out);
            ctx.sync().unwrap();
            let (dt_ms, waits) = (t0.elapsed().as_secs_f64() * 1e3, wait_count(&ctx) - w0);
            fixture.snapshot.restore().unwrap();
            (dt_ms, waits.saturating_sub(1))
        };

        let _ = (run_step(false), run_step(true));
        let (mut std_t, mut pip_t, mut std_w, mut pip_w) = (Vec::new(), Vec::new(), 0u64, 0u64);
        for round in 0..10 {
            let is_pipe = ((round / 2) + (round % 2)) % 2 == 1;
            let (ms, w) = run_step(is_pipe);
            let (ts, ws) = if is_pipe { (&mut pip_t, &mut pip_w) } else { (&mut std_t, &mut std_w) };
            ts.push(ms);
            *ws = w;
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
