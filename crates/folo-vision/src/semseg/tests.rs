use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::dataset::semseg::{SemSegSample, SyntheticSemSeg, collate};
use folo_data::synthetic::SyntheticConfig;
use folo_data::{DataError, Letterbox, LetterboxOptions, Split};
use folo_nn::Module;
use folo_nn::io::{FoloFile, ModelConfig, Purpose};
use folo_test_support::TestDir;

use super::loss::tests::sample;
use super::*;
use crate::model::v2::FoloV2Config;
use crate::model::{Detector, HeadMode};
use crate::task_head::encoder;
use crate::task_head::tests::{assert_same, configs, random_images, randomize};
use crate::test_util::{f32v, test_gpu, test_gpu_context};

fn random_model(cfg: &ModelConfig, seed: u64) -> FoloSemSegModel {
    let model = FoloSemSegModel::new(cfg, &mut Rng::seed(seed)).unwrap();
    randomize(&model, seed + 1);
    model.eval();
    model
}

#[test]
fn bilinear_upsampling_matches_its_definition() {
    for dims in [[2, 3, 3, 5], [1, 2, 1, 4], [1, 1, 6, 1], [1, 1, 1, 1]] {
        let [_, _, h, w] = dims;
        let x = random_images(dims, 1);
        let y = upsample_bilinear2x(&x).unwrap();
        assert_eq!(y.dims(), [dims[0], dims[1], 2 * h, 2 * w]);
        let (x, y) = (f32v(&x), f32v(&y));
        for (plane, up) in x.chunks_exact(h * w).zip(y.chunks_exact(4 * h * w)) {
            for (i, got) in up.iter().enumerate() {
                let want = sample(plane, [h, w], 2, [i / (2 * w), i % (2 * w)]);
                assert!((f64::from(*got) - want).abs() < 1e-6, "{dims:?} at {i}: {got}, not {want}");
            }
        }
    }
    for dims in [&[3, 4][..], &[1, 1, 0, 4], &[1, 1, 4, 0]] {
        assert!(upsample_bilinear2x(&Tensor::zeros(dims)).is_err(), "{dims:?}");
    }
}

/// The encoder repeats what the detectors do before their heads, so this keeps the two together.
#[test]
fn the_pyramid_is_the_detectors() {
    let v2 = || FoloV2Config::new("n", 2).unwrap();
    let variants = [
        v2().with_area_attn(true).with_aifi_layers(2).with_mhc_neck(true),
        v2().with_fullpad(false),
        v2().with_vit_backbone(Some("vit_t".into())),
        v2().with_convnext_backbone(Some("convnext_t".into())),
    ];
    let variants = variants.map(|c| c.to_model_config().unwrap());
    let x = random_images([1, 3, 64, 96], 2);
    let _g = no_grad();
    for cfg in configs(2).iter().chain(&variants) {
        let det = Detector::from_model_config(cfg, &mut Rng::seed(3)).unwrap();
        randomize(&det, 4);
        det.eval();
        let got = encoder::pyramid(&det, &x).unwrap();
        let (_, want) = det.forward_head_with_pyramid(&x, HeadMode::O2m).unwrap();
        let levels = encoder::levels(&det);
        assert_eq!((levels[0].1, levels.len(), got.len()), if det.is_v2() { (4, 4, 4) } else { (8, 3, 3) });
        for ((c, stride), t) in levels.iter().zip(&got) {
            let stride = *stride as usize;
            assert_eq!(t.dims(), [1, *c, 64 / stride, 96 / stride], "{} at stride {stride}", det.arch());
        }
        for (got, want) in got[got.len() - 3..].iter().zip(&want) {
            assert_same(got, want, 1e-5, &det.arch());
        }
    }
}

#[test]
fn logits_have_the_size_of_the_finest_level_and_survive_fusing() {
    for (cfg, stride) in configs(3).iter().zip([8, 4]) {
        let mut model = random_model(cfg, 1);
        assert_eq!((model.num_classes(), model.ignore_index(), model.stride()), (3, 255, stride));
        let names: Vec<_> = model.named_tensors().into_iter().map(|t| t.name).collect();
        for name in [
            "backbone.stem.",
            "neck.",
            "decoder.lateral0.conv.weight",
            "decoder.fuse.bn.weight",
            "decoder.out.bias",
        ] {
            assert!(names.iter().any(|n| n.starts_with(name)), "{name}");
        }
        assert!(!names.iter().any(|n| n.starts_with("head.")), "the detection head is not part of the model");
        let x = random_images([2, 3, 64, 96], 3);
        let _g = no_grad();
        let out = model.forward(&x).unwrap();
        let stride = stride as usize;
        assert_eq!(out.dims(), [2, 3, 64 / stride, 96 / stride]);
        let images = [Image::new(90, 60, [90; 3]), Image::new(50, 70, [30; 3])];
        let before = model.predict(&images, 64).unwrap();
        assert_eq!(before.iter().map(|m| (m.width(), m.height())).collect::<Vec<_>>(), [(90, 60), (50, 70)]);

        model.fuse().unwrap();
        assert!(model.is_fused() && !model.is_training());
        assert!(model.named_tensors().iter().all(|t| !t.name.contains(".bn.")));
        assert_same(&model.forward(&x).unwrap(), &out, 1e-4, "logits");
        // Each image has its own mask.
        for (image, both) in images.iter().zip(model.predict(&images, 64).unwrap()) {
            let alone = model.predict(std::slice::from_ref(image), 64).unwrap();
            let same = alone[0].data().iter().zip(both.data()).filter(|(a, b)| a == b).count();
            assert!(same * 100 >= both.data().len() * 99, "{same} of {} pixels", both.data().len());
        }
        assert!(model.predict(&[], 64).unwrap().is_empty());
        assert!(model.predict(&images, 65).is_err());
        let cut_off = Image { width: 64, height: 64, data: vec![0; 2] };
        assert!(model.predict(&[cut_off], 64).is_err());
        for dims in [&[1, 4, 64, 64][..], &[1, 3, 64, 60], &[1, 3, 0, 64], &[3, 64, 64]] {
            assert!(model.forward(&Tensor::zeros(dims)).is_err(), "{dims:?}");
        }
        let e = FoloSemSegModel::from_detector(model.detector, 255, &mut Rng::seed(0)).err().unwrap();
        assert!(e.to_string().contains("not fused"), "{e}");
    }
    let detector = Detector::from_model_config(&configs(3)[0], &mut Rng::seed(0)).unwrap();
    let e = FoloSemSegModel::from_detector(detector, 2, &mut Rng::seed(0)).err().unwrap();
    assert!(e.to_string().contains("one of the 3 classes"), "{e}");
}

#[test]
fn files_give_back_a_v1_model() {
    check_files(&configs(2)[0]);
}

#[test]
fn files_give_back_a_v2_model() {
    check_files(&configs(2)[1]);
}

fn check_files(cfg: &ModelConfig) {
    let dir = TestDir::new("vision-semseg");
    let (x, path) = (random_images([1, 3, 64, 64], 4), dir.join("semseg.folo"));
    let mut rng = Rng::seed(6);
    let mut detector = Detector::from_model_config(cfg, &mut rng).unwrap();
    detector.set_classes(vec!["road".into(), "sky".into()]).unwrap();
    detector.set_imgsz(64);
    let mut model = FoloSemSegModel::from_detector(detector, 7, &mut rng).unwrap();
    randomize(&model, 7);
    model.eval();
    for (fuse, half) in [(false, false), (true, false), (true, true)] {
        if fuse && !model.is_fused() {
            model.fuse().unwrap();
        }
        if half {
            model.to_dtype(DType::F16).unwrap();
        }
        model.save(&path).unwrap();
        let file = FoloFile::open(&path).unwrap();
        assert_eq!(file.task().as_str(), "semseg");
        let meta = file.as_custom_metadata().unwrap();
        assert_eq!((meta.family.as_str(), meta.spec), ("folo-semseg", 1));
        let config: serde_json::Value = meta.parse_config().unwrap();
        assert_eq!(config["arch"], model.detector.arch());
        assert_eq!(meta.arch, format!("{}-semseg", model.detector.arch()));
        assert_eq!((&config["classes"][1], &config["imgsz"]), (&"sky".into(), &64.into()));
        assert_eq!(config["ignore_index"], 7);
        let back = FoloSemSegModel::open(&path).unwrap();
        assert_eq!((back.is_fused(), back.ignore_index(), back.dtype()), (fuse, 7, DType::F32));
        assert_eq!((back.detector.classes(), back.detector.imgsz()), (model.detector.classes(), 64));
        for (a, b) in back.named_tensors().iter().zip(model.named_tensors()) {
            assert_eq!((&a.name, f32v(&a.tensor)), (&b.name, f32v(&b.tensor)));
        }
        if !half {
            let _g = no_grad();
            assert_eq!(f32v(&back.forward(&x).unwrap()), f32v(&model.forward(&x).unwrap()));
        }
        assert_eq!(FoloSemSegModel::from_file(&file, Purpose::Training).is_err(), fuse);
        let e = crate::segment::FoloSegmentModel::open(&path).err().unwrap().to_string();
        assert!(e.contains("`semseg`"), "{e}");
        assert!(Detector::open(&path).is_err());
    }
}

/// Compares the classes of random scores with a plain reading of them, pixel by pixel, and returns the scores. All
/// images share one input.
fn check_class_masks(boxes: &[Letterbox]) -> Tensor {
    let [nc, lw, lh] = [5, boxes[0].out[0] as usize / 4, boxes[0].out[1] as usize / 4];
    let logits = random_images([boxes.len(), nc, lh, lw], 5);
    let found = class_masks(&logits, boxes).unwrap();
    let values = f32v(&logits);
    for (n, (lb, mask)) in boxes.iter().zip(&found).enumerate() {
        let [w, h] = lb.orig;
        assert_eq!((mask.width(), mask.height()), (w as usize, h as usize));
        let at = |c: usize, v: usize, u: usize| values[((n * nc + c) * lh + v) * lw + u];
        for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (x, y))) {
            // Four input pixels per logit.
            let place = |i: u32, axis: usize, n: usize| {
                let v = ((i as f32 + 0.5) * lb.ratio[axis] + lb.pad[axis]) / 4.0 - 0.5;
                let v = v.clamp(0.0, n as f32 - 1.0);
                (v as usize, (v as usize + 1).min(n - 1), v.fract())
            };
            let ((u0, u1, s), (v0, v1, t)) = (place(x, 0, lw), place(y, 1, lh));
            let score = |c: usize| {
                (at(c, v0, u0) * (1.0 - s) + at(c, v0, u1) * s) * (1.0 - t)
                    + (at(c, v1, u0) * (1.0 - s) + at(c, v1, u1) * s) * t
            };
            let best = (0..nc).map(score).fold(f32::NEG_INFINITY, f32::max);
            let got = mask.get(x as usize, y as usize);
            assert!(best - score(usize::from(got)) < 1e-5, "image {n} at {x},{y}: class {got}");
        }
    }
    logits
}

#[test]
fn class_masks_match_a_pixel_by_pixel_reference() {
    // Without the padding that a tall or wide image does not need.
    for (sizes, out) in
        [([[33, 101], [20, 64], [32, 131]], [32, 96]), ([[101, 33], [64, 20], [131, 32]], [96, 32])]
    {
        let boxes = sizes.map(|[w, h]| InputSize::rect(96).letterbox(w, h));
        assert_eq!(boxes.map(|lb| lb.out), [out; 3]);
        check_class_masks(&boxes);
    }
    let sizes = [[60, 40], [31, 77], [200, 90], [7, 5]];
    let boxes = sizes.map(|[w, h]| Letterbox::compute(w, h, 96, 64, &LetterboxOptions::default()));
    let logits = check_class_masks(&boxes);
    // The first of equal classes.
    let flat = Tensor::zeros([1, 3, 2, 2]);
    assert!(class_masks(&flat, &boxes[..1]).unwrap()[0].data().iter().all(|c| *c == 0));
    for (logits, boxes) in [
        (&logits, &boxes[..3]),
        (&Tensor::zeros([1, 0, 4, 4]), &boxes[..1]),
        (&Tensor::zeros([1, 257, 1, 1]), &boxes[..1]),
        (&Tensor::zeros([1, 3, 4, 0]), &boxes[..1]),
        (&Tensor::zeros([3, 4, 4]), &boxes[..3]),
    ] {
        assert!(class_masks(logits, boxes).unwrap_err().to_string().contains("class_masks"));
    }
    let good = boxes[0];
    for bad in [
        Letterbox { out: [0, 64], ..good },
        Letterbox { ratio: [1.0, f32::NAN], ..good },
        Letterbox { ratio: [0.0, 1.0], ..good },
        Letterbox { pad: [f32::INFINITY, 0.0], ..good },
    ] {
        let e = class_masks(&Tensor::zeros([1, 3, 4, 4]), &[bad]).unwrap_err().to_string();
        assert!(e.contains("places no image"), "{e}");
    }
}

#[test]
fn a_gpu_predicts_what_the_cpu_does() {
    let Some((device, ctx)) = test_gpu_context() else { return };
    let x = random_images([2, 3, 64, 96], 9);
    for cfg in &configs(2) {
        let mut model = random_model(cfg, 10);
        model.fuse().unwrap();
        let _g = no_grad();
        let want = model.forward(&x).unwrap();
        let mut types = vec![(DType::F32, 1e-3)];
        if ctx.caps().shader_f16 {
            types.push((DType::F16, 3e-2));
        }
        for (dtype, tol) in types {
            model.to_device(Device::Cpu).unwrap();
            model.to_dtype(dtype).unwrap();
            model.to_device(device).unwrap();
            let got = model.forward(&x.to_device(device).unwrap().to_dtype(dtype).unwrap()).unwrap();
            assert_same(&got, &want, tol, &format!("{} in {dtype}", model.detector.arch()));
            assert_eq!(model.predict(&[Image::new(90, 60, [90; 3])], 64).unwrap().len(), 1);
        }
    }
}

fn data(images: usize, imgsz: u32) -> SyntheticSemSeg {
    let cfg = SyntheticConfig {
        images,
        imgsz,
        classes: vec!["circle".into(), "square".into()],
        val_fraction: 0.0,
        min_objects: 2,
        max_objects: 3,
        empty_fraction: 0.0,
        small_fraction: 0.0,
        edge_fraction: 0.0,
        vary_aspect: false,
        ..Default::default()
    };
    SyntheticSemSeg::new(cfg, Split::Train).unwrap()
}

fn batch(data: &dyn SemSegDataset, indices: &[usize]) -> folo_data::dataset::semseg::SemSegBatch {
    collate(indices.iter().map(|i| data.get(*i).unwrap()).collect(), 64, data.ignore_index()).unwrap()
}

/// The loss reaches every weight, with the same gradients on a GPU.
fn check_training_loss(cfg: &ModelConfig) {
    let mut model = FoloSemSegModel::new(cfg, &mut Rng::seed(8)).unwrap();
    model.train();
    let batch = batch(&data(2, 64), &[0, 1]);
    let images = Tensor::from_vec(batch.images, batch.shape).unwrap();
    let run = |model: &FoloSemSegModel, images: &Tensor| {
        let logits = model.forward(images).unwrap();
        let (loss, items) = semseg_loss(&logits, &batch.masks, 255, &SemSegLossConfig::default()).unwrap();
        let grads = loss.backward().unwrap();
        let read = |(name, p): (String, Tensor)| {
            let grad = grads.get(&p).unwrap_or_else(|| panic!("{name} has no gradient"));
            (name, f32v(grad))
        };
        (items, model.named_parameters().into_iter().map(read).collect::<Vec<_>>())
    };
    let (items, want) = run(&model, &images);
    assert!(items.ce > 0.5 && items.dice > 0.3, "{items:?}");
    let still: Vec<_> = want.iter().filter(|(_, g)| g.iter().all(|v| *v == 0.0)).map(|(n, _)| n).collect();
    assert!(still.is_empty(), "no gradient reaches {still:?}");
    assert!(want.iter().all(|(_, g)| g.iter().all(|v| v.is_finite())));

    let Some((device, _)) = test_gpu_context() else { return };
    model.to_device(device).unwrap();
    let (on_gpu, got) = run(&model, &images.to_device(device).unwrap());
    assert!((on_gpu.total() - items.total()).abs() < 1e-3 * items.total(), "{on_gpu:?}, not {items:?}");
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    // A bias before a norm has no effect: its gradient is the rounding error of a sum that should be zero.
    let noise = 1e-6 * norm(&mut want.iter().flat_map(|(_, g)| g).copied());
    for ((name, got), (_, want)) in got.iter().zip(&want) {
        let off = norm(&mut got.iter().zip(want).map(|(a, b)| a - b));
        let size = norm(&mut want.iter().copied());
        assert!(off <= 0.02 * size + noise, "{name}: gradient off by {off} of {size}");
    }
}

#[test]
fn training_loss_reaches_every_v1_weight_on_cpu_and_gpu() {
    check_training_loss(&configs(3)[0]);
}

#[test]
fn training_loss_reaches_every_v2_weight_on_cpu_and_gpu() {
    check_training_loss(&configs(3)[1]);
}

/// Trains a v2 model on `data` and returns it with the mean loss of the first and the last epoch.
fn overfit(data: &SyntheticSemSeg, epochs: usize) -> (FoloSemSegModel, [f32; 2]) {
    // The batch statistics must keep up with this few steps.
    let config = ModelConfig { bn_momentum: 0.5, ..configs(3)[1].clone() };
    let cfg = TaskTrainConfig {
        epochs,
        batch: 4,
        nbs: 4,
        imgsz: 64,
        adamw: true,
        lr0: 0.01,
        lrf: 0.1,
        momentum: 0.9,
        warmup_epochs: 2.0,
        warmup_bias_lr: 0.01,
        flip_lr: 0.0,
        ..Default::default()
    };
    let model = FoloSemSegModel::new(&config, &mut Rng::seed(1)).unwrap();
    let mut trainer = SemSegTrainer::new(model, SemSegLossConfig::default(), cfg, data.len()).unwrap();
    let mut losses = Vec::new();
    trainer
        .fit(data, None, |e, _, _| {
            losses.push(e.loss.total());
            Ok(true)
        })
        .unwrap();
    (trainer.into_model().unwrap(), [losses[0], losses[epochs - 1]])
}

#[test]
fn a_few_images_are_learned_quickly() {
    let data = data(4, 64);
    let (model, [first, last]) = overfit(&data, 20);
    assert!(!model.is_training());
    // Background everywhere would be 0.3.
    let miou = model.validate(&data, 64, 4).unwrap().miou;
    assert!(last < 0.4 * first && miou > 0.6, "loss {first} -> {last}, mIoU {miou}");
}

/// `cargo test --release -p folo-vision --lib -- --ignored semseg::tests::overfit`.
#[test]
#[ignore = "trains for 300 steps"]
fn overfit_finds_every_region() {
    let data = data(4, 64);
    let (model, _) = overfit(&data, 300);
    let report = model.validate(&data, 64, 4).unwrap();
    // Logits of 16x16 pixels cannot follow every outline.
    assert!(report.miou > 0.93 && report.pixel_accuracy > 0.98, "{report:?}");
}

/// Two images in any order.
struct Repeated {
    samples: Vec<SemSegSample>,
    /// `None` for an image that cannot be read.
    order: Vec<Option<usize>>,
    classes: Vec<String>,
    ignore: u8,
}

impl Repeated {
    fn new(order: &[Option<usize>]) -> Self {
        let data = data(2, 64);
        let samples = (0..2).map(|i| data.get(i).unwrap()).collect();
        Repeated { samples, order: order.to_vec(), classes: data.class_names().to_vec(), ignore: 255 }
    }
}

impl SemSegDataset for Repeated {
    fn len(&self) -> usize {
        self.order.len()
    }
    fn get(&self, index: usize) -> folo_data::Result<SemSegSample> {
        self.order[index].map(|i| self.samples[i].clone()).ok_or_else(|| DataError::Config("damaged".into()))
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
    fn ignore_index(&self) -> u8 {
        self.ignore
    }
}

fn trainer(cfg: TaskTrainConfig, images: usize) -> SemSegTrainer {
    let model = FoloSemSegModel::new(&configs(3)[0], &mut Rng::seed(5)).unwrap();
    SemSegTrainer::new(model, SemSegLossConfig::default(), cfg, images).unwrap()
}

fn weights(model: &FoloSemSegModel) -> Vec<f32> {
    model.parameters().iter().flat_map(f32v).collect()
}

/// The running statistics of the norms.
fn statistics(model: &FoloSemSegModel) -> Vec<f32> {
    model.named_buffers().iter().flat_map(|(_, t)| f32v(t)).collect()
}

#[test]
fn a_step_is_the_mean_over_its_images() {
    let sgd = |batch, nbs| TaskTrainConfig {
        batch,
        nbs,
        imgsz: 64,
        epochs: 1,
        warmup_epochs: 0.0,
        // Clipping would make gradients of different lengths the same.
        clip_grad_norm: 0.0,
        // Enough to move the weights as much as the gradient does.
        weight_decay: 100.0,
        ema: false,
        // Dice and the batch statistics are the same for copies of an image, so only the number of images differs.
        ..Default::default()
    };
    let data = data(2, 64);
    let start = weights(trainer(sgd(1, 1), 1).model());
    let run = |cfg: TaskTrainConfig, images: usize| {
        let mut trainer = trainer(cfg.clone(), images);
        for i in 0..images / cfg.batch {
            assert_eq!(trainer.steps(), 0, "batch {i}");
            trainer.step(batch(&data, &vec![0; cfg.batch])).unwrap();
        }
        assert_eq!(trainer.steps(), 1);
        weights(trainer.model()).iter().zip(&start).map(|(a, b)| a - b).collect::<Vec<_>>()
    };
    let one = run(sgd(1, 1), 1);
    let size = one.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(size > 1e-4, "the weights moved by {size}");
    for (cfg, images) in [(sgd(4, 4), 4), (sgd(1, 3), 3), (sgd(4, 2), 4), (sgd(3, 4), 3)] {
        let off = run(cfg, images).iter().zip(&one).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(off < 0.01 * size, "{images} images: {off} of {size}");
    }
}

#[test]
fn a_refused_batch_does_not_shrink_the_next_step() {
    let data = data(1, 64);
    let cfg = TaskTrainConfig {
        batch: 1,
        nbs: 1,
        imgsz: 64,
        epochs: 1,
        warmup_epochs: 0.0,
        clip_grad_norm: 0.0,
        ema: false,
        ..Default::default()
    };
    let new = trainer(cfg.clone(), 1);
    let (start, norms) = (weights(new.model()), statistics(new.model()));
    let run = |refuse: bool| {
        let mut trainer = trainer(cfg.clone(), 1);
        if refuse {
            // Its loss is fine, but has no gradient.
            let _g = no_grad();
            assert!(trainer.step(batch(&data, &[0, 0, 0])).is_err());
            assert_eq!((trainer.steps(), weights(trainer.model()) == start), (0, true));
            assert!(statistics(trainer.model()) == norms);
        }
        trainer.step(batch(&data, &[0])).unwrap();
        weights(trainer.model()).iter().zip(&start).map(|(a, b)| a - b).collect::<Vec<_>>()
    };
    let (plain, after) = (run(false), run(true));
    let size = plain.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let off = plain.iter().zip(&after).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(size > 1e-4 && off < 0.01 * size, "off by {off} of {size}");
}

#[test]
fn a_diverged_run_stops_with_the_weights_it_had() {
    let data = data(2, 64);
    let cfg = TaskTrainConfig { batch: 1, nbs: 2, imgsz: 64, ema: false, ..Default::default() };
    let mut trainer = trainer(cfg, 2);
    let (before, norms) = (weights(trainer.model()), statistics(trainer.model()));
    trainer.step(batch(&data, &[0])).unwrap();
    let mut bad = batch(&data, &[1]);
    bad.images[100] = f32::NAN;
    let e = trainer.step(bad).unwrap_err().to_string();
    assert!(e.contains("the loss is not finite") && trainer.steps() == 0, "{e}");
    assert!(statistics(trainer.model()) == norms);
    // The first batch went with it, and the next step starts over.
    trainer.update().unwrap();
    assert_eq!((trainer.steps(), weights(trainer.model()) == before), (0, true));
    trainer.step(batch(&data, &[0])).unwrap();
    assert_eq!(trainer.steps(), 0);
    trainer.update().unwrap();
    assert_eq!((trainer.steps(), weights(trainer.model()) == before), (1, false));
    // The model still works: the bad batch did not stay in the statistics of its norms.
    let model = trainer.into_model().unwrap();
    let images = Tensor::from_vec(batch(&data, &[1]).images, [1, 3, 64, 64]).unwrap();
    assert!(f32v(&model.forward(&images).unwrap()).iter().all(|v| v.is_finite()));
}

#[test]
fn a_batch_that_overflows_a_norm_is_refused() {
    let data = data(1, 64);
    let good = batch(&data, &[0]);
    let mut bad = good.clone();
    bad.images[100] = 1e25;
    let new = |device| {
        let mut model = FoloSemSegModel::new(&configs(3)[0], &mut Rng::seed(5)).unwrap();
        model.to_device(device).unwrap();
        model
    };
    let finite = |model: &FoloSemSegModel| statistics(model).iter().all(|v| v.is_finite());
    for device in [Some(Device::Cpu), test_gpu()].into_iter().flatten() {
        // The loss alone does not show it: dividing by an infinite deviation gives zeros.
        let model = new(device);
        model.train();
        let images = Tensor::from_vec(bad.images.clone(), bad.shape).unwrap().to_device(device).unwrap();
        let logits = model.forward(&images).unwrap();
        let items = semseg_loss(&logits, &bad.masks, bad.ignore_index, &Default::default()).unwrap().1;
        assert!(items.total().is_finite() && !finite(&model), "{device:?}: {items:?}");

        for ema in [false, true] {
            let cfg = TaskTrainConfig { batch: 1, nbs: 2, imgsz: 64, ema, ..Default::default() };
            let mut trainer = SemSegTrainer::new(new(device), Default::default(), cfg, 2).unwrap();
            let before = statistics(trainer.model());
            trainer.step(good.clone()).unwrap();
            let e = trainer.step(bad.clone()).unwrap_err().to_string();
            assert!(e.contains("running statistics") && trainer.steps() == 0, "{e}");
            assert!(statistics(trainer.model()) == before);
            trainer.step(good.clone()).unwrap();
            assert_eq!(trainer.steps(), 0, "the first batch went with the bad one");
            trainer.step(good.clone()).unwrap();
            assert_eq!(trainer.steps(), 1);
            assert!(finite(trainer.model()) && finite(&trainer.into_model().unwrap()), "{device:?}, {ema}");
        }
    }
}

#[test]
fn a_run_averages_reports_and_skips_what_it_cannot_read() {
    let train = Repeated::new(&[Some(0), None, Some(1)]);
    let cfg = TaskTrainConfig { epochs: 40, batch: 2, nbs: 4, imgsz: 64, ..Default::default() };
    let run = |ema: bool| {
        let mut trainer = trainer(TaskTrainConfig { ema, ..cfg.clone() }, 3);
        let mut epochs = 0;
        trainer
            .fit(&train, Some(&train), |e, model, report| {
                let report = report.unwrap();
                assert_eq!((e.epoch, report.num_images, report.unreadable.len()), (epochs, 2, 1));
                assert_eq!((report.unreadable[0].index, report.num_pixels), (1, 2 * 64 * 64));
                assert!(e.loss.ce > 0.0 && e.loss.dice > 0.0 && e.loss.total().is_finite() && e.lr >= 0.0);
                // The model is ready to use and to save, whichever weights it has.
                assert_eq!((model.detector.classes(), model.detector.imgsz()), (train.class_names(), 64));
                assert_eq!(model.predict(&[Image::new(64, 64, [9; 3])], 64).unwrap().len(), 1);
                epochs += 1;
                Ok(epochs < 2)
            })
            .unwrap();
        // Two batches make one step. The run ends when the callback says so.
        assert_eq!((epochs, trainer.steps()), (2, 2));
        assert_eq!(trainer.unreadable().keys().collect::<Vec<_>>(), [&1]);
        let current = weights(trainer.model());
        assert_eq!(weights(&trainer.into_model().unwrap()), current);
        current
    };
    let (averaged, last) = (run(true), run(false));
    assert!(averaged != last, "the average is not the last weights");
    assert!(averaged == run(true), "a run is reproducible");
}

/// Otherwise every pixel would get class 0, and the report would look like that of a bad model.
#[test]
fn damaged_weights_are_an_error_and_not_class_0() {
    let data = data(1, 64);
    let model = random_model(&configs(3)[0], 7);
    let images = [data.get(0).unwrap().image];
    model.predict(&images, 64).unwrap();
    model.validate(&data, 64, 1).unwrap();
    {
        let _g = no_grad();
        let weight = &model.decoder.out.weight;
        let mut values = f32v(weight);
        values[0] = f32::NAN;
        weight.copy_from(&Tensor::from_vec(values, weight.dims()).unwrap()).unwrap();
    }
    for e in [model.predict(&images, 64).unwrap_err(), model.validate(&data, 64, 1).unwrap_err()] {
        assert!(e.to_string().ends_with("its weights are damaged, or too large for f32"), "{e}");
    }
}

#[test]
fn datasets_that_do_not_fit_are_refused() {
    let good = Repeated::new(&[Some(0)]);
    let changed = |f: &dyn Fn(&mut Repeated)| {
        let mut data = Repeated::new(&[Some(0)]);
        f(&mut data);
        data
    };
    let fewer = changed(&|d| drop(d.classes.pop()));
    let ignore = changed(&|d| d.ignore = 9);
    let empty = changed(&|d| d.order.clear());
    let stray = changed(&|d| d.samples[0].mask = ClassMask::new(64, 64, 3));
    let renamed = changed(&|d| d.classes.reverse());
    let damaged = changed(&|d| d.order = vec![None]);
    let model = random_model(&configs(3)[0], 5);
    for (data, want) in [
        (&fewer, "has 2 classes"),
        (&ignore, "ignores the value 9"),
        (&empty, "no images"),
        (&damaged, "damaged"),
        (&stray, "not one of the 3 classes"),
    ] {
        let e = model.validate(data, 64, 1).unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
    }
    let cfg = TaskTrainConfig { epochs: 1, batch: 1, nbs: 1, imgsz: 64, ..Default::default() };
    for (train, val, want) in [
        (&fewer, None, "has 2 classes"),
        (&good, Some(&ignore), "ignores the value 9"),
        (&good, Some(&renamed), "class names"),
        (&good, Some(&empty), "no images"),
        (&stray, None, "value 3"),
        (&Repeated::new(&[Some(0), Some(1)]), None, "made for 1 images"),
    ] {
        let mut trainer = trainer(cfg.clone(), 1);
        let val = val.map(|v| v as &dyn SemSegDataset);
        let e = trainer.fit(train, val, |_, _, _| Ok(true)).unwrap_err().to_string();
        assert!(e.contains(want) && trainer.steps() == 0, "{e}");
    }
    let gain = SemSegLossConfig { dice_gain: -1.0, ..Default::default() };
    let e = SemSegTrainer::new(random_model(&configs(3)[0], 5), gain, cfg.clone(), 1).err().unwrap();
    assert!(e.to_string().contains("dice_gain"), "{e}");
    let new = |model, cfg, images| {
        SemSegTrainer::new(model, SemSegLossConfig::default(), cfg, images).err().unwrap().to_string()
    };
    assert!(new(random_model(&configs(3)[0], 5), cfg.clone(), 0).contains("no images"));
    let odd = TaskTrainConfig { imgsz: 60, ..cfg.clone() };
    assert!(new(random_model(&configs(3)[0], 5), odd, 1).contains("60"));
    let mut fused = model;
    fused.fuse().unwrap();
    assert!(new(fused, cfg, 1).contains("fused"));
}

fn mask(width: usize, data: &[u8]) -> ClassMask {
    ClassMask::from_raw(width, data.len() / width, data.to_vec()).unwrap()
}

#[test]
fn evaluation_matches_values_by_hand() {
    // Class 3 is in neither mask, class 2 only in the prediction. One pixel is ignored.
    let truth = mask(4, &[0, 0, 0, 1, 1, 1, 0, 255]);
    let found = mask(4, &[0, 0, 1, 1, 1, 2, 0, 2]);
    let mut eval = SemSegEvaluator::new(4, 255).unwrap();
    eval.add_image(&found, &truth).unwrap();
    let r = eval.compute();
    assert_eq!((r.num_images, r.num_pixels), (1, 7));
    assert_eq!(r.confusion, [3, 1, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    let per_class: Vec<_> = r.per_class.iter().map(|c| (c.class, c.pixels, c.iou, c.accuracy)).collect();
    let third = Some(2.0 / 3.0);
    assert_eq!(
        per_class,
        [
            (0, 4, Some(0.75), Some(0.75)),
            (1, 3, Some(0.5), third),
            (2, 0, Some(0.0), None),
            (3, 0, None, None)
        ]
    );
    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} is not {b}");
    close(r.miou, 1.25 / 3.0);
    close(r.fw_iou, (4.0 * 0.75 + 3.0 * 0.5) / 7.0);
    close(r.pixel_accuracy, 5.0 / 7.0);
    close(r.mean_accuracy, (0.75 + 2.0 / 3.0) / 2.0);

    // Bad masks count nothing, not even their good pixels.
    for (found, truth) in [
        (mask(4, &[0; 4]), mask(2, &[0; 4])),
        (mask(4, &[0, 0, 0, 4]), mask(4, &[0; 4])),
        (mask(4, &[0, 0, 0, 255]), mask(4, &[0; 4])),
        (mask(4, &[0; 4]), mask(4, &[0, 4, 0, 0])),
    ] {
        assert!(eval.add_image(&found, &truth).is_err());
    }
    assert_eq!(eval.compute(), r);
    eval.add_image(&mask(4, &[1; 4]), &mask(4, &[255; 4])).unwrap();
    assert_eq!(eval.compute(), SemSegReport { num_images: 2, ..r });

    let nothing = SemSegEvaluator::new(2, 255).unwrap().compute();
    assert_eq!(
        (nothing.miou, nothing.fw_iou, nothing.pixel_accuracy, nothing.mean_accuracy),
        (0.0, 0.0, 0.0, 0.0)
    );
    assert!(SemSegEvaluator::new(0, 255).is_err() && SemSegEvaluator::new(256, 255).is_err());
    assert!(SemSegEvaluator::new(255, 255).is_ok() && SemSegEvaluator::new(3, 2).is_err());
}

#[test]
fn evaluation_counts_large_masks_like_a_plain_loop() {
    // Longer than one task, with runs, single pixels, an odd length and another ignore index.
    let (w, h, nc, ignore) = (701, 397, 6, 9);
    let mut rng = Rng::seed(3);
    let noise = f32v(&Tensor::rand_uniform([2, w * h], 0.0, 1.0, &mut rng));
    let make = |noise: &[f32], values: &[u8]| {
        let mut value = 0;
        let next = |v: &f32| {
            if *v < 0.1 {
                value = values[(v * 10.0 * values.len() as f32) as usize];
            }
            value
        };
        noise.iter().map(next).collect::<Vec<_>>()
    };
    let truth = make(&noise[..w * h], &[0, 1, 2, 3, 4, 5, ignore]);
    let found = make(&noise[w * h..], &[0, 1, 2, 3, 5]);
    let mut want = vec![0u64; nc * nc];
    for (t, p) in truth.iter().zip(&found).filter(|(t, _)| **t != ignore) {
        want[usize::from(*t) * nc + usize::from(*p)] += 1;
    }
    let mut eval = SemSegEvaluator::new(nc, ignore).unwrap();
    let (found, truth) = (mask(w, &found), mask(w, &truth));
    eval.add_image(&found, &truth).unwrap();
    assert_eq!(eval.compute().confusion, want);
    eval.add_image(&found, &truth).unwrap();
    let twice = eval.compute();
    assert!(twice.confusion.iter().zip(&want).all(|(a, b)| *a == 2 * b) && twice.num_images == 2);
}
