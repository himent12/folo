//! Fit a compact Nano box tower to the original Nano detector's per-anchor distributions.
//! The frozen tower and its replacement see the same pyramid from one backbone evaluation.
//! Run with an unfused FOLO-n checkpoint and an image training split on an F16-capable GPU.

use std::sync::Arc;

use folo_core::{DType, Tensor, no_grad};
use folo_data::{DataLoader, Dataset, LoaderConfig, OpenOptions, Split};
use folo_nn::io::ModelFile;
use folo_nn::optim::{AdamW, Optimizer, ParamGroup};
use folo_nn::{Forward, Module};
use folo_vision::loss::distill::{DistillConfig, distill_loss_fused};
use folo_vision::model::FoloModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if !(4..=6).contains(&args.len()) {
        return Err("usage: compact_box WEIGHTS DATA DESTINATION [BATCH] [MAX_STEPS]".into());
    }
    let batch: usize = args.get(4).map_or(Ok(16), |v| v.parse())?;
    let limit: usize = args.get(5).map_or(Ok(usize::MAX), |v| v.parse())?;
    if batch == 0 || limit == 0 || std::path::Path::new(&args[3]).exists() {
        return Err("use a new output path and positive batch and step counts".into());
    }
    let file = ModelFile::open(&args[1])?;
    let meta = file.metadata();
    let mut cfg = meta.config.clone();
    if cfg.is_v2() || cfg.scale != "n" || cfg.has_o2o() || cfg.compact_box || meta.fused {
        return Err("expected unfused FOLO-n weights with the original one-to-many head".into());
    }
    let data = folo_data::open_splits(&args[2], &OpenOptions::default(), &[Split::Train])?;
    let part = Arc::new(data.split(Split::Train).clone());
    let steps = limit.min(part.len() / batch);
    if steps == 0 {
        return Err("training split is smaller than one batch".into());
    }
    folo_gpu::init()?;
    let device = folo_vision::train::resolve_device("gpu:0")?;
    let teacher = FoloModel::from_file_for_inference(&file, device, DType::F16)?;
    let loader = DataLoader::new(
        part,
        LoaderConfig {
            shuffle: true,
            workers: folo_vision::train::default_workers(),
            u8_images: true,
            ..LoaderConfig::val(batch, teacher.imgsz())
        },
    )?;
    cfg.compact_box = true;
    let mut student = FoloModel::new(cfg)?;
    student.set_classes(teacher.classes().to_vec())?;
    student.set_imgsz(teacher.imgsz());
    let transfer = student.transfer_from_with_ema(&file, true)?;
    if student
        .named_tensors()
        .iter()
        .any(|t| !t.name.starts_with("head.box.") && !transfer.loaded.contains(&t.name))
    {
        return Err("incomplete backbone, neck or classification weights".into());
    }
    student.to_device(device)?;
    student.train();
    let params = student.named_parameters().into_iter().filter(|(n, _)| n.starts_with("head.box.")).collect();
    let mut opt = AdamW::new(vec![ParamGroup::new("box", params).lr(0.003).momentum(0.9)])?;
    let kd = DistillConfig { cls_gain: 0., dfl_gain: 1., temperature: 1.5, ..DistillConfig::new(&args[1]) };
    let start = std::time::Instant::now();
    let mut sum = 0.;
    let mut count = 0;
    for (i, b) in loader.epoch(0).take(steps).enumerate() {
        let b = b?;
        let mut levels = Vec::new();
        let out = {
            let _guard = no_grad();
            let x = Tensor::from_vec(b.images_u8, b.shape)?
                .to_device(device)?
                .to_dtype(DType::F16)?
                .div_scalar(255.)?;
            teacher.forward_traced(&x, &mut |layer, t| {
                if matches!(layer, 16 | 19 | 22) {
                    levels.push(t.clone());
                }
            })?
        };
        let mut boxes = Vec::new();
        for (level, x) in student.head.levels.iter().zip(levels) {
            boxes.push(level.box_branch.forward(&x.to_dtype(DType::F32)?)?.flatten(2, 3)?);
        }
        let logits = Tensor::cat(&boxes, 2)?;
        let cls = out.cls_raw.to_dtype(DType::F32)?;
        let loss = distill_loss_fused(&logits, &cls, &out.box_raw, &out.cls_raw, batch as f32 * 20., &kd)?;
        if !loss.is_finite() {
            return Err(format!("nonfinite distillation loss on batch {i}").into());
        }
        let progress = i as f64 / steps as f64;
        opt.groups_mut()[0].lr = 0.00005 + 0.001475 * (1. + (std::f64::consts::PI * progress).cos());
        opt.step(&loss.total.backward()?)?;
        sum += loss.dfl;
        count += 1;
        if i == 0 || (i + 1) % 200 == 0 || i + 1 == steps {
            eprintln!(
                "{}/{} steps, mean DFL loss {:.6}, {:.1} s",
                i + 1,
                steps,
                sum / count as f32,
                start.elapsed().as_secs_f64()
            );
            sum = 0.;
            count = 0;
        }
    }
    student.save(&args[3])?;
    eprintln!("saved {} parameters to {}", student.num_parameters(), args[3]);
    Ok(())
}
