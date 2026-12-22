//! Resident worker for `bench/baselines/matched_predict.py` (see its README).
//! Send the decoded pixels once so both runtimes see identical photographs.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use folo_core::Device;
use folo_core::backend::synchronize;
use folo_gpu::GpuContext;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::predict::{Precision, PredictConfig, Predictor};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Setup {
    weights: PathBuf,
    images: Vec<PathBuf>,
    cpu: bool,
    fp16: bool,
}

#[derive(Deserialize)]
struct Round {
    model: String,
    edges: bool,
    start: usize,
    count: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = io::stdin().lock().lines();
    let mut out = io::stdout().lock();
    let setup: Setup = serde_json::from_str(&input.next().ok_or("missing setup")??)?;
    let device = if setup.cpu { Device::Cpu } else { folo_gpu::init()? };
    let ctx = (!setup.cpu).then(GpuContext::shared).transpose()?;
    if let Some(ctx) = &ctx {
        if ctx.set_tensor_cores(setup.fp16) != setup.fp16 {
            return Err(format!("tensor core request failed: {}", ctx.tensor_cores_status()).into());
        }
    } else if setup.fp16 {
        return Err("the CPU comparison requires FP32".into());
    }
    let precision = if setup.fp16 { Precision::F16 } else { Precision::F32 };
    let load = |name| {
        let cfg = PredictConfig {
            imgsz: 640,
            rect: false,
            conf: 0.25,
            iou: 0.78,
            max_det: 300,
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflRank,
            ..Default::default()
        };
        Predictor::open_on(setup.weights.join(name), cfg, device, precision)
    };
    let nano = load("folo-n.folo")?;
    let small = load("folo-s.folo")?;
    if nano.precision() != precision || small.precision() != precision {
        return Err("requested precision unavailable".into());
    }
    let mut images = Vec::new();
    for path in setup.images {
        images.push(folo_data::decode(&std::fs::read(path)?)?);
    }
    let gpu = ctx.as_ref().map(|ctx| {
        let info = ctx.summary();
        json!({
            "adapter": info.name, "backend": info.backend, "driver": info.driver_info,
            "tensor_cores": ctx.tensor_cores(), "tensor_cores_status": ctx.tensor_cores_status(),
        })
    });
    let header = json!({
        "gpu": gpu, "rayon_threads": rayon::current_num_threads(),
        "shapes": images.iter().map(|im| [im.height, im.width, 3]).collect::<Vec<_>>(),
    });
    writeln!(out, "{header}")?;
    for image in &images {
        out.write_all(&image.data)?;
    }
    out.flush()?;

    for line in input {
        let round: Round = serde_json::from_str(&line?)?;
        let model = match round.model.as_str() {
            "folo-n" => &nano,
            "folo-s" => &small,
            _ => return Err("unknown detector".into()),
        };
        if round.start >= images.len() || round.count == 0 || round.count > images.len() {
            return Err("invalid image range".into());
        }
        let mut samples = Vec::with_capacity(round.count);
        let mut boxes = 0;
        synchronize(device)?;
        for image in images.iter().cycle().skip(round.start).take(round.count) {
            let start = Instant::now();
            let result =
                if round.edges { model.predict_refined_edges(image)? } else { model.predict(image)? };
            synchronize(device)?;
            samples.push(start.elapsed().as_nanos());
            boxes += result.detections.len();
        }
        if ctx.as_ref().is_some_and(|ctx| ctx.tensor_cores() != setup.fp16) {
            return Err("tensor core setting changed during measurement".into());
        }
        let reply = json!({"ns": samples, "boxes": boxes});
        writeln!(out, "{reply}")?;
        out.flush()?;
    }
    Ok(())
}
