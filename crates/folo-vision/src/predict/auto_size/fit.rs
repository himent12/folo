//! Calibration export for bench/sizing/fit.py. Never linked into prediction.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use folo_core::{DType, Device, Tensor};
use folo_data::{Letterbox, read_image};
use folo_nn::io::ModelFile;
use sha2::{Digest, Sha256};

use super::{AutoSize, Detector, features};
use crate::NmsConfig;
use crate::fusion::{BoxFusion, ScoreRule};

type Export = Result<(), Box<dyn std::error::Error>>;

fn measurements(folder: &Path, images: &Path) -> Export {
    let mut out = BufWriter::new(File::create(folder.join("measurements.f32"))?);
    for name in fs::read_to_string(folder.join("names.txt"))?.lines() {
        let image = read_image(&images.join(name))?;
        for value in features(&image) {
            out.write_all(&value.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

// Nano development scores used the dense CPU head, one image per forward,
// with empty clipped boxes discarded before COCO matching.
fn nano(model: &Detector, root: &Path, categories: &[u32], side: u32) -> Export {
    let cfg = NmsConfig {
        iou: 0.78,
        max_det: 300,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        ..NmsConfig::val()
    };
    let dest = root.join("outputs").join(format!("folo-n-{side}-edges-f32.json"));
    let mut out = BufWriter::new(File::create(&dest)?);
    write!(out, "[")?;
    let mut separator = "";
    let s = side as usize;
    for name in fs::read_to_string(root.join("names.txt"))?.lines() {
        let id = name.trim_end_matches(".jpg").parse::<u32>()?;
        let img = read_image(&root.join("val2017").join(name))?;
        let lb = Letterbox::compute(img.width, img.height, side, side, &Default::default());
        let mut input = vec![0.; 3 * s * s];
        lb.apply_planar_f32(&img, 114, 1., &mut input);
        let x = Tensor::from_vec(input, [1, 3, s, s])?.div_scalar(255.)?;
        let mut detections = model.forward(&x)?.detections(&cfg, 0.5)?;
        crate::edges::refine_batch(&[&img], &[lb], &mut detections, None, None);
        for d in &detections[0] {
            let [x, y, r, b] = lb.unmap_xyxy(d.bbox.to_array());
            let (w, h) = (r - x, b - y);
            if w > 0. && h > 0. {
                let class = categories[d.class as usize];
                let score = d.score;
                write!(
                    out,
                    "{separator}{{\"image_id\":{id},\"category_id\":{class},\"score\":{score},\"bbox\":[{x},{y},{w},{h}]}}"
                )?;
                separator = ",";
            }
        }
    }
    write!(out, "]")?;
    out.flush()?;
    eprintln!("wrote {}", dest.display());
    Ok(())
}

#[test]
#[ignore = "offline calibration with COCO train2017 and the published Nano checkpoint"]
fn export_auto_size() -> Export {
    let root = PathBuf::from(std::env::var("FOLO_SIZING_WORK")?);
    let images = PathBuf::from(std::env::var("FOLO_TRAIN2017")?);
    let bytes = fs::read(std::env::var("FOLO_SIZING_NANO")?)?;
    let sha: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(sha, "73b7c21f36fa60ce7c5c2ca5b4f499dcd2e4d398db707c22a8a957bb7ba0d385");
    let file = ModelFile::from_bytes(bytes)?;
    let _guard = folo_core::no_grad();
    let model = Detector::from_file_for_inference(&file, Device::Cpu, DType::F32)?;
    let categories = fs::read_to_string(root.join("categories.txt"))?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    assert_eq!(categories.len(), 80);
    let dev = root.join("dev");
    measurements(&root.join("fit"), &images)?;
    measurements(&dev, &images)?;
    for side in AutoSize::Nano.sizes() {
        nano(&model, &dev, &categories, side)?;
    }
    Ok(())
}
