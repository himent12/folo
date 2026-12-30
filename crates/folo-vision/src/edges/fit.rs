//! Offline COCO training export for bench/fusion/train_edges.py.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;

use super::{Canvas, Detection, FLOOR, LIMIT, Xyxy, features, good, normal};
use crate::boxes::box_iou;
use crate::fusion::{BoxFusion, LoadedRankTable, ScoreRule};
use crate::model::Detector;
use crate::nms::NmsConfig;
use folo_core::{DType, Tensor};
use folo_data::{DataLoader, FileDataset, ImageEntry, ImageMeta, LoaderConfig, Split};
use folo_nn::io::ModelFile;

// Class, original COCO xywh, crowd flag.
type Annotation = (u32, [f64; 4], bool);
const THRESHOLDS: [f32; 10] = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95];

fn export(
    f: &mut impl Write,
    id: u32,
    truth: &[Annotation],
    detections: &[Detection],
    pixels: &[u8],
    meta: &ImageMeta,
) -> std::io::Result<()> {
    let canvas = Canvas::planar(pixels, 640, meta);
    let mut taken = vec![0u16; truth.len()];
    let mut matches = Vec::new();
    for (i, d) in detections.iter().take(LIMIT).enumerate() {
        let b = Xyxy::from_array(meta.unmap_xyxy(d.bbox.to_array()));
        if b.area() <= 0. {
            continue;
        }
        matches.clear();
        let mut crowd = false;
        let mut best = 0.;
        let mut target = b;
        for (k, &(class, [x, y, w, h], is_crowd)) in truth.iter().enumerate() {
            if class != d.class {
                continue;
            }
            let gt = Xyxy::new(x as f32, y as f32, (x + w) as f32, (y + h) as f32);
            if is_crowd {
                crowd |= b.intersection(&gt) >= 0.5 * b.area();
                continue;
            }
            let iou = box_iou(&b, &gt);
            if iou > best {
                best = iou;
                target = gt;
            }
            if iou >= 0.50 {
                matches.push((iou, k));
            }
        }
        // Each non-crowd object supplies at most one true positive per IoU
        // threshold. Exclude crowd overlaps without a 0.50 match.
        matches.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut hits = 0u16;
        for &(iou, k) in &matches {
            let active = (1u16 << THRESHOLDS.partition_point(|&x| x <= iou)) - 1;
            let bits = active & !taken[k] & !hits;
            hits |= bits;
            taken[k] |= bits;
        }
        if best < 0.45 || (crowd && hits & 1 == 0) || d.score < FLOOR || !good(d.bbox) {
            continue;
        }
        let xy = d.bbox.to_array();
        for (side, row) in features(&canvas, d, i).into_iter().enumerate() {
            let a = side % 2;
            let sign = if side < 2 { -1. } else { 1. };
            let delta = sign * (target.to_array()[side] * meta.ratio[a] + meta.pad[a] - xy[side]);
            let header = [
                id as f32,
                i as f32,
                d.class as f32,
                d.score,
                side as f32,
                best,
                delta / normal(xy[a + 2] - xy[a]),
                hits.count_ones() as f32 / 10.,
            ];
            for v in header.into_iter().chain(row) {
                f.write_all(&v.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

fn load_edge_export_rank_table(
    path: Option<&str>,
    iou_alpha: f32,
    has_iou_head: bool,
) -> Result<Option<Arc<LoadedRankTable>>, Box<dyn std::error::Error>> {
    let Some(path) = path.map(str::trim).filter(|p| !p.is_empty()) else {
        return Ok(None);
    };
    let table = LoadedRankTable::from_file(path)?;
    if table.is_iou_aware() {
        if iou_alpha != 0.0 {
            return Err(format!(
                "FOLO_EDGE_RANK_TABLE `{path}` is a 27-feature IoU table and requires FOLO_EDGE_IOU_ALPHA == 0.0, got {iou_alpha}"
            )
            .into());
        }
        if !has_iou_head {
            return Err(format!(
                "FOLO_EDGE_RANK_TABLE `{path}` is a 27-feature IoU table and requires a FOLO v2 model with an iou_head"
            )
            .into());
        }
    }
    Ok(Some(Arc::new(table)))
}

#[test]
fn edge_export_rank_table_validates_27_feature_iou_alpha_and_head() {
    let dir = folo_test_support::TestDir::new("edge-export-rank-table");
    let table27 = LoadedRankTable::Iou(Box::new(crate::fusion::RankTable {
        center: [0.0; 27],
        gain: [1.0; 27],
        bias: [0.0; 12],
        output: [0.0; 12],
        linear: [0.0; 27],
        shift: 0.0,
        input: [[0.0; 12]; 27],
    }));
    let path = dir.join("rank27.json");
    std::fs::write(&path, table27.to_json_string().unwrap()).unwrap();
    let p = path.to_str().unwrap();

    assert!(load_edge_export_rank_table(None, 0.5, false).unwrap().is_none());
    assert!(load_edge_export_rank_table(Some("   "), 0.5, false).unwrap().is_none());
    assert!(load_edge_export_rank_table(Some(p), 0.5, true).is_err());
    assert!(load_edge_export_rank_table(Some(p), 0.0, false).is_err());
    let loaded = load_edge_export_rank_table(Some(p), 0.0, true).unwrap().unwrap();
    assert_eq!(*loaded, table27);
}

#[test]
#[ignore = "manual training export requires COCO train2017, a GPU and a detector"]
fn export_rgb_edge_rows() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(std::env::var("FOLO_EDGE_DIR")?);
    let images = PathBuf::from(std::env::var("FOLO_EDGE_IMAGES")?);
    let truth: BTreeMap<u32, Vec<Annotation>> =
        serde_json::from_slice(&std::fs::read(root.join("truth.json"))?)?;
    let _guard = folo_core::no_grad();
    let device = folo_gpu::init()?;
    let model = Detector::from_file_for_inference(
        &ModelFile::open(std::env::var("FOLO_EDGE_MODEL")?)?,
        device,
        DType::F16,
    )?;
    assert_eq!(model.classes().len(), 80);
    let ids: Vec<_> = truth.keys().copied().collect();
    let entries = ids
        .iter()
        .map(|id| ImageEntry {
            image: images.join(format!("{id:012}.jpg")),
            label: None,
            size: None,
            boxes: vec![],
            weights: None,
        })
        .collect();
    let part = FileDataset::new(Split::Train, model.classes().to_vec(), entries);
    let batch_size: usize = std::env::var("FOLO_EDGE_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let iou_alpha: f32 =
        std::env::var("FOLO_EDGE_IOU_ALPHA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let iou_rank_blend: f32 =
        std::env::var("FOLO_EDGE_IOU_RANK_BLEND").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let rank_table_env = std::env::var("FOLO_EDGE_RANK_TABLE").ok();
    let rank_table = load_edge_export_rank_table(rank_table_env.as_deref(), iou_alpha, model.has_iou_head())?;
    let loader = DataLoader::new(
        Arc::new(part),
        LoaderConfig { workers: 2, u8_images: true, ..LoaderConfig::val(batch_size, 640) },
    )?;
    let cfg = NmsConfig {
        max_det: 300,
        iou: 0.78,
        score: ScoreRule::DflRank,
        fusion: BoxFusion::Sebf,
        iou_rank_blend,
        rank_table,
        ..NmsConfig::val()
    };
    let mut out = BufWriter::with_capacity(1 << 20, File::create_new(root.join("edges.f32"))?);
    let mut index = 0;
    for batch in loader.epoch(0) {
        let b = batch?;
        // Preserve the capture's explicit F16 division and row order.
        let x = Tensor::from_vec(b.images_u8.clone(), b.shape)?
            .to_device(device)?
            .to_dtype(DType::F16)?
            .div_scalar(255.)?;
        let dets = model.forward(&x)?.detections(&cfg, iou_alpha)?;
        assert_eq!(dets.len(), b.meta.len());
        let (images, tail) = b.images_u8.as_chunks::<{ 3 * 640 * 640 }>();
        assert!(tail.is_empty());
        assert_eq!(images.len(), b.meta.len());
        for ((m, ds), p) in b.meta.iter().zip(&dets).zip(images) {
            assert_eq!(m.index, index, "replaced or reordered training image");
            let id = ids[index];
            export(&mut out, id, &truth[&id], ds, p, m)?;
            index += 1;
        }
    }
    assert_eq!(index, ids.len());
    out.flush()?;
    Ok(())
}
