//! Manual fitting data for bench/fusion/train_pyramid.py. Never compiled
//! into inference binaries. Replay one list of training images at a time.

use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_core::{DType, Device, Tensor};
use folo_data::{DataLoader, Dataset, FileDataset, ImageMeta, LoaderConfig, OpenOptions, Split};
use folo_nn::io::ModelFile;
use rayon::prelude::*;
use serde::Deserialize;

use super::{Detection, Scene, Xyxy, features::Input};
use crate::decode::{dfl_entropy, side_precisions};
use crate::fusion::{BoxFusion, ScoreRule};
use crate::model::{FoloModel, HeadMode, HeadOutput};
use crate::nms::{DflInputs, NmsConfig, non_max_suppression_rows_with_inputs};

const SIDES: [u32; 4] = [576, 640, 832, 1152];
type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Annotation {
    image_id: u64,
    category_id: u32,
    bbox: [f64; 4],
    iscrowd: u32,
}

#[derive(Deserialize)]
struct Category {
    id: u32,
}

#[derive(Deserialize)]
struct Labels {
    categories: Vec<Category>,
    annotations: Vec<Annotation>,
}

fn training_labels(data: &Path) -> Fallible<HashMap<u64, Vec<Annotation>>> {
    let bytes = std::fs::read(data.join("annotations/instances_train2017.json"))?;
    let mut labels: Labels = serde_json::from_slice(&bytes)?;
    labels.categories.sort_by_key(|x| x.id);
    let mut result = HashMap::<u64, Vec<_>>::new();
    for mut a in labels.annotations {
        a.category_id = labels.categories.binary_search_by_key(&a.category_id, |c| c.id).unwrap() as u32;
        result.entry(a.image_id).or_default().push(a);
    }
    Ok(result)
}

struct Frame {
    id: u64,
    size: [u32; 2],
    views: [Vec<Detection>; 4],
}

fn decode(head: &HeadOutput, meta: &[ImageMeta], side: u32, mirror: bool) -> Fallible<Vec<Vec<Detection>>> {
    let nms = NmsConfig {
        iou: 0.78,
        max_det: 1000,
        fusion: BoxFusion::Sebf,
        fusion_iou: 0.75,
        score: ScoreRule::DflRank,
        ..NmsConfig::val()
    };
    assert_eq!((head.num_classes, head.reg_max), (80, 16));
    let count = head.num_anchors();
    let strides: Vec<_> = head
        .anchors
        .levels
        .iter()
        .flat_map(|l| std::iter::repeat_n(l.stride as f32, l.width * l.height))
        .collect();
    let rows = head.decoded_on_device()?.to_vec::<f32>()?;
    let raw = head.box_raw.to_device(Device::Cpu)?.to_vec::<f32>()?;
    Ok(meta
        .par_iter()
        .enumerate()
        .map(|(i, m)| {
            let image = &rows[i * 84 * count..(i + 1) * 84 * count];
            let mut entropy = vec![0.; count];
            let mut precision = vec![[0.; 4]; count];
            for (j, anchor) in image.as_chunks::<84>().0.iter().enumerate() {
                if !anchor[4..].iter().any(|&s| s > nms.conf) {
                    continue;
                }
                let logits: [f32; 64] = std::array::from_fn(|t| raw[(64 * i + t) * count + j]);
                entropy[j] = dfl_entropy(&logits, 16);
                precision[j] = side_precisions(&logits, 16, strides[j]);
            }
            let aux = DflInputs {
                precision: Some(&precision),
                entropy: Some(&entropy),
                strides: Some(&strides),
                ..Default::default()
            };
            let mut dets = non_max_suppression_rows_with_inputs(image, aux, 80, &nms);
            for d in &mut dets {
                let mut b = d.bbox;
                if mirror {
                    b = Xyxy::new(side as f32 - b.x2, b.y1, side as f32 - b.x1, b.y2);
                }
                d.bbox = crate::val::unmap_box(m, &b);
            }
            dets
        })
        .collect())
}

fn frames(model: &FoloModel, data: &FileDataset, names: &HashSet<String>) -> Fallible<Vec<Frame>> {
    let entries = data
        .entries()
        .iter()
        .filter(|e| names.contains(e.image.file_name().unwrap().to_str().unwrap()))
        .cloned()
        .collect();
    let part = FileDataset::new(Split::Train, data.class_names().to_vec(), entries);
    assert_eq!(part.len(), names.len());
    let mut records = part
        .entries()
        .iter()
        .map(|e| Frame {
            id: e.image.file_stem().unwrap().to_str().unwrap().parse().unwrap(),
            size: [0; 2],
            views: Default::default(),
        })
        .collect::<Vec<_>>();
    let ds: Arc<dyn Dataset> = Arc::new(part);
    for (v, side) in SIDES.into_iter().enumerate() {
        let loader = DataLoader::new(
            ds.clone(),
            LoaderConfig {
                workers: crate::train::default_workers(),
                u8_images: true,
                ..LoaderConfig::val(if v == 3 { 6 } else { 16 }, side)
            },
        )?;
        let mut seen = vec![false; records.len()];
        for batch in loader.epoch(0) {
            let mut b = batch?;
            let mirror = v % 2 == 1;
            if mirror {
                for row in b.images_u8.chunks_exact_mut(side as usize) {
                    row.reverse();
                }
            }
            // Match the frozen candidate_dump preprocessing, including the floating-point conversion.
            let x = Tensor::from_vec(std::mem::take(&mut b.images_u8), b.shape)?
                .to_device(model.device())?
                .to_dtype(DType::F32)?
                .div_scalar(255.)?;
            let head = {
                let _guard = folo_core::no_grad();
                model.forward_head(&x, HeadMode::O2m)?
            };
            let predictions = decode(&head, &b.meta, side, mirror)?;
            for (m, dets) in b.meta.iter().zip(predictions) {
                let r = &mut records[m.index];
                assert!(!std::mem::replace(&mut seen[m.index], true));
                if v == 0 {
                    r.size = m.orig_size;
                } else {
                    assert_eq!(r.size, m.orig_size);
                }
                r.views[v] = dets;
            }
        }
        assert!(seen.into_iter().all(|s| s));
    }
    Ok(records)
}

// Assign each non-crowd truth at most once per threshold. If no truth
// is available at 0.50, ignore proposals with at least half crowd coverage.
fn target(d: Detection, truth: &[Annotation], taken: &mut [[bool; 10]]) -> [f32; 7] {
    let mut best = [0.; 10];
    let mut choices = [None; 10];
    let mut crowd = false;
    let [a, b, c, e] = d.bbox.to_array().map(f64::from);
    let area = (c - a) * (e - b);
    for (i, t) in truth.iter().enumerate() {
        if t.category_id != d.class {
            continue;
        }
        let [x, y, w, h] = t.bbox;
        let inter = ((x + w).min(c) - x.max(a)).max(0.) * ((y + h).min(e) - y.max(b)).max(0.);
        if t.iscrowd != 0 {
            crowd |= inter >= 0.5 * area;
            continue;
        }
        let iou = inter / (area + w * h - inter).max(1e-10);
        for k in 0..10 {
            if !taken[i][k] && iou >= 0.5 + 0.05 * k as f64 && iou >= best[k] {
                best[k] = iou;
                choices[k] = Some(i);
            }
        }
    }
    let mut mask = 0u16;
    for (k, choice) in choices.iter().enumerate() {
        if let Some(i) = choice {
            taken[*i][k] = true;
            mask |= 1 << k;
        }
    }
    let mut row = [0.; 7];
    row[0] = f32::from(mask);
    row[1] = best[0] as f32;
    row[2] = if crowd && choices[0].is_none() { 0. } else { 1. };
    if let Some(i) = choices[0] {
        let [x, y, w, h] = truth[i].bbox.map(|f| f as f32);
        let m = d.bbox;
        row[3..].copy_from_slice(&[
            (m.x1 - x) / m.width(),
            (m.y1 - y) / m.height(),
            (x + w - m.x2) / m.width(),
            (y + h - m.y2) / m.height(),
        ]);
    }
    row
}

fn write_input(w: &mut impl Write, index: usize, labels: [f32; 7], input: Input) -> std::io::Result<()> {
    let views =
        input.views.into_iter().flat_map(|v| [v.score, v.agreement, v.rank].into_iter().chain(v.delta));
    for x in [index as f32]
        .into_iter()
        .chain(labels)
        .chain([input.prior])
        .chain(input.lengths)
        .chain(views)
        .chain([input.rank, input.best])
        .chain(input.border)
        .chain(input.competition)
    {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn export(w: &mut impl Write, index: usize, r: &Frame, truth: &[Annotation]) -> std::io::Result<()> {
    let views = r.views.each_ref().map(|v| v.as_slice());
    let mut groups = Vec::new();
    let out = super::super::collect(views, SIDES, r.size, |i, g| groups.push((i, g)));
    let scene = Scene::new(&out, &groups, r.size, SIDES);
    let mut taken = vec![[false; 10]; truth.len()];
    for (i, p) in scene.proposals.iter().enumerate() {
        let labels = target(p.d, truth, &mut taken);
        if let Some(input) = scene.input(i, views) {
            write_input(w, index, labels, input)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "manual pyramid fit needs a GPU, the COCO training images and the reference checkpoint"]
fn export_pyramid_training_rows() -> Fallible<()> {
    let dir = PathBuf::from(std::env::var_os("FOLO_PYRAMID_DIR").ok_or("set FOLO_PYRAMID_DIR")?);
    let data = PathBuf::from(std::env::var_os("FOLO_PYRAMID_DATA").ok_or("set FOLO_PYRAMID_DATA")?);
    let weights = PathBuf::from(std::env::var_os("FOLO_PYRAMID_MODEL").ok_or("set FOLO_PYRAMID_MODEL")?);
    folo_gpu::init()?;
    let device = crate::train::resolve_device("gpu:0")?;
    let model = FoloModel::from_file_for_inference(&ModelFile::open(weights)?, device, DType::F32)?;
    let ds = folo_data::open_splits(&data, &OpenOptions::default(), &[Split::Train])?;
    let gt = training_labels(&data)?;
    let only =
        std::env::var_os("FOLO_PYRAMID_SHARD").map(|v| v.to_string_lossy().parse::<usize>()).transpose()?;
    assert!(only.is_none_or(|v| v < 4), "FOLO_PYRAMID_SHARD must be 0, 1, 2, or 3");
    let mut seen = HashSet::new();
    for shard in 0..4 {
        let list = std::fs::read_to_string(dir.join(format!("views-{shard}.txt")))?;
        let names = list.lines().map(str::to_owned).collect::<HashSet<_>>();
        assert_eq!(names.len(), 4096);
        assert!(names.iter().all(|s| seen.insert(s.clone())));
        if only.is_some_and(|n| n != shard) {
            continue;
        }
        let rows = frames(&model, ds.split(Split::Train), &names)?;
        let mut out = BufWriter::new(std::fs::File::create_new(dir.join(format!("rows-{shard}.bin")))?);
        for (i, r) in rows.iter().enumerate() {
            let truth = gt.get(&r.id).map_or(&[][..], Vec::as_slice);
            export(&mut out, i, r, truth)?;
        }
        out.flush()?;
    }
    Ok(())
}
