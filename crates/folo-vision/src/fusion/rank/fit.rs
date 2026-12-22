//! Offline replay of an unaugmented COCO candidate_dump for the DFL-Rank trainer.
//! This manual exporter is compiled only in native tests. See docs/notes/rank-decoder.md.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use folo_data::ImageMeta;
use serde::Deserialize;

use super::{FULL, RankInput, Sources};
use crate::boxes::{Xyxy, box_iou};
use crate::decode::{dfl_entropy, side_precisions};
use crate::fusion::{Members, dfl_loop_scores, fuse_boxes_sebf, resolve_owners};
use crate::nms::batched_nms;

#[derive(Deserialize)]
struct Image {
    file: String,
    orig: [u32; 2],
    ratio: [f32; 2],
    pad: [f32; 2],
    anchor_start: usize,
    anchors: usize,
    pair_start: usize,
    pairs: usize,
}

#[derive(Deserialize)]
struct GroundTruth {
    images: Vec<ImageId>,
    categories: Vec<Category>,
    annotations: Vec<Annotation>,
}

#[derive(Deserialize)]
struct ImageId {
    id: u64,
}

#[derive(Deserialize)]
struct Category {
    id: u32,
}

#[derive(Deserialize)]
struct Annotation {
    image_id: u64,
    category_id: u32,
    bbox: [f64; 4],
    iscrowd: u32,
}

struct Truth {
    class: u32,
    bbox: Xyxy,
    crowd: bool,
}

const THRESHOLDS: [f32; 10] = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95];

// An affine transform followed by floor can round e.g. 0.65 below its own bin.
fn hit_mask(iou: f32) -> u16 {
    (1u16 << THRESHOLDS.partition_point(|&t| t <= iou)) - 1
}

#[test]
fn every_iou_includes_its_own_threshold_and_excludes_the_next_float_below() {
    for (i, &t) in THRESHOLDS.iter().enumerate() {
        assert_eq!(hit_mask(t), (2 << i) - 1);
        assert_eq!(hit_mask(t.next_down()), (1 << i) - 1);
    }
    assert_eq!(hit_mask(1.), 1023);
}

// Match in frozen loop order, independently at each of .50, .55, ..., .95.
// Bit t of taken[g] records whether ground truth g is occupied at threshold t.
fn targets(input: &RankInput<'_>, p: &[f32], meta: &ImageMeta, truth: &[Truth]) -> Vec<Option<[f32; 3]>> {
    let mut taken = vec![0u16; truth.len()];
    let mut result = vec![None; p.len()];
    let mut order: Vec<_> = (0..p.len()).filter(|&j| p[j] >= FULL).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    let mut matches = Vec::new();
    for i in order {
        let class = input.classes[input.kept[i]];
        let b = Xyxy::from_array(meta.unmap_xyxy(input.fused[i].to_array()));
        let mut crowd = 0f32;
        matches.clear();
        for (j, g) in truth.iter().enumerate().filter(|(_, g)| g.class == class) {
            if g.crowd {
                crowd = crowd.max(b.intersection(&g.bbox) / b.area().max(1e-5));
            } else {
                let iou = box_iou(&b, &g.bbox);
                if iou >= 0.5 {
                    matches.push((iou, j));
                }
            }
        }
        matches.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut hit = 0u16;
        for &(iou, j) in &matches {
            let available = hit_mask(iou) & !taken[j] & !hit;
            hit |= available;
            taken[j] |= available;
        }
        if crowd < 0.5 || hit & 1 != 0 {
            result[i] = Some([(hit & 1) as f32, ((hit >> 5) & 1) as f32, hit.count_ones() as f32 * 0.1]);
        }
    }
    result
}

struct Candidate {
    // candidate_dump writes pairs in (anchor, class) order.
    order: usize,
    bbox: Xyxy,
    class: u32,
    score: f32,
    stride: f32,
    entropy: f32,
    precision: [f32; 4],
}

fn candidates(anchors: &[u8], pairs: &[u8], single: bool) -> Vec<Candidate> {
    let word = |buf: &[u8], i: usize| u32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap());
    let mut rows = Vec::new();
    let mut previous = None;
    for (order, pair) in pairs.as_chunks::<12>().0.iter().enumerate() {
        let local = word(pair, 0) as usize;
        let a = &anchors[local * 76 * 4..];
        let f = |i| f32::from_bits(word(a, i));
        let score = f32::from_bits(word(pair, 2));
        if score <= (if single { 0.10 } else { 0.001 })
            || (single && (score < f(1) || previous == Some(local)))
        {
            continue;
        }
        previous = Some(local);
        let stride = match word(a, 0) {
            0..6400 => 8.,
            6400..8000 => 16.,
            8000..8400 => 32.,
            _ => panic!("expected 640px candidate_dump anchors"),
        };
        let logits: [f32; 64] = std::array::from_fn(|i| f(i + 12));
        rows.push(Candidate {
            order,
            bbox: Xyxy::from_array(std::array::from_fn(|i| f(i + 4))),
            class: word(pair, 1),
            score,
            stride,
            entropy: dfl_entropy(&logits, 16),
            precision: side_precisions(&logits, 16, stride),
        });
    }
    cap(&mut rows, 30_000);
    rows
}

// Match nms::cap_candidates, including tie breaking and order after truncation.
fn cap(rows: &mut Vec<Candidate>, limit: usize) {
    if rows.len() > limit {
        rows.select_nth_unstable_by(limit, |a, b| b.score.total_cmp(&a.score).then(a.order.cmp(&b.order)));
        rows.truncate(limit);
        rows.sort_unstable_by_key(|r| r.order);
    }
}

#[test]
fn capped_rows_keep_the_earliest_tie_and_restore_anchor_order() {
    let mut rows: Vec<_> = [0.3, 0.2, 0.3, 0.8]
        .into_iter()
        .enumerate()
        .map(|(order, score)| Candidate {
            order,
            score,
            class: 0,
            bbox: Xyxy::new(0., 0., 1., 1.),
            stride: 8.,
            entropy: 0.,
            precision: [1.; 4],
        })
        .collect();
    cap(&mut rows, 2);
    assert_eq!(rows.iter().map(|r| r.order).collect::<Vec<_>>(), [0, 3]);
}

fn export_image(
    out: &mut impl Write,
    rows: &[Candidate],
    meta: &ImageMeta,
    truth: &[Truth],
) -> std::io::Result<()> {
    const IOU: f32 = 0.78;
    let boxes: Vec<_> = rows.iter().map(|a| a.bbox).collect();
    let scores: Vec<_> = rows.iter().map(|a| a.score).collect();
    let classes: Vec<_> = rows.iter().map(|a| a.class).collect();
    let kept = batched_nms(&boxes, &scores, &classes, IOU, 1000, false);
    let owners = resolve_owners("rank fit", &kept, &boxes, &scores, &classes, false, None, IOU, true);
    let members = Members::new(&kept, &classes, false, &owners);
    let precision = |i: usize| rows[i].precision;
    let entropy = |i: usize| rows[i].entropy;
    let stride = |i: usize| rows[i].stride;
    let fused =
        fuse_boxes_sebf(&kept, &boxes, &scores, &classes, false, 0.75, Some(&owners), IOU, Some(&precision));
    let p = dfl_loop_scores(
        &kept,
        &boxes,
        &fused,
        &scores,
        &classes,
        Some(&owners),
        IOU,
        Some(&entropy),
        Some(&stride),
    );
    let senders = Sources::select(&fused, &p, &kept, &classes);
    let input = RankInput {
        kept: &kept,
        boxes: &boxes,
        fused: &fused,
        scores: &scores,
        classes: &classes,
        members: &members,
        entropy: &entropy,
        stride: &stride,
    };
    for (i, label) in targets(&input, &p, meta, truth).into_iter().enumerate() {
        if let Some(y) = label
            && let Some(x) = input.features(i, p[i], &senders)
        {
            for value in y.into_iter().chain(x) {
                out.write_all(&value.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "manual DFL-Rank training export needs COCO training annotations and a 640px candidate_dump"]
fn export_rank_training_rows() -> Result<(), Box<dyn std::error::Error>> {
    let dump = PathBuf::from(std::env::var("FOLO_RANK_DUMP")?);
    let annotations = std::env::var("FOLO_RANK_TRUTH")?;
    let destination = std::env::var("FOLO_RANK_ROWS")?;
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dump.join("dump.json"))?)?;
    assert_eq!(cfg["imgsz"], 640);
    assert_eq!(cfg["reg_max"], 16);
    assert_eq!(cfg["anchor_words"], 76);
    assert!(cfg["aug"].is_null());
    assert_eq!(cfg["conf"].as_f64().unwrap() as f32, 0.001);
    let mut data: GroundTruth = serde_json::from_slice(&std::fs::read(annotations)?)?;
    data.categories.sort_by_key(|c| c.id);
    let mut gt: HashMap<u64, Vec<Truth>> = data.images.into_iter().map(|im| (im.id, Vec::new())).collect();
    for a in data.annotations {
        let class = data.categories.iter().position(|c| c.id == a.category_id).unwrap() as u32;
        let [x, y, w, h] = a.bbox.map(|v| v as f32);
        gt.get_mut(&a.image_id).expect("unknown annotation image").push(Truth {
            class,
            bbox: Xyxy::new(x, y, x + w, y + h),
            crowd: a.iscrowd != 0,
        });
    }

    // Dataset order can differ between a list-filtered full COCO dataset and a
    // standalone subset. Assign the same row numbers before the seeded sampler.
    let mut images = std::fs::read_to_string(dump.join("images.jsonl"))?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Image>, _>>()?;
    images.sort_by(|a, b| a.file.cmp(&b.file));
    assert_eq!(cfg["images"], images.len());
    assert!(images.windows(2).all(|pair| pair[0].file != pair[1].file));
    let mut anchors = File::open(dump.join("anchors.bin"))?;
    let mut pairs = File::open(dump.join("pairs.bin"))?;
    let mut out = BufWriter::new(File::create_new(destination)?);
    // Dense val-style rows first, then the single-label prediction distribution.
    // Stream a single image at a time so the dump can exceed available RAM.
    for single in [false, true] {
        let (mut ab, mut pb) = (Vec::new(), Vec::new());
        for (index, r) in images.iter().enumerate() {
            anchors.seek(SeekFrom::Start(r.anchor_start as u64 * 76 * 4))?;
            pairs.seek(SeekFrom::Start(r.pair_start as u64 * 12))?;
            ab.resize(r.anchors * 76 * 4, 0);
            pb.resize(r.pairs * 12, 0);
            anchors.read_exact(&mut ab)?;
            pairs.read_exact(&mut pb)?;
            let meta = ImageMeta { index, orig_size: r.orig, ratio: r.ratio, pad: r.pad };
            let id: u64 = r.file.split('.').next().unwrap().parse()?;
            let truth = gt.get(&id).expect("candidate image missing from training annotations");
            export_image(&mut out, &candidates(&ab, &pb, single), &meta, truth)?;
        }
    }
    out.flush()?;
    Ok(())
}
