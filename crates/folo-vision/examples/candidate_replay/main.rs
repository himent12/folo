//! Replay one unaugmented candidate_dump through validation's multi-label NMS on CPU.
//! SEBF and DFL-Rank are on by default and can each be turned off to measure its effect.
//! See docs/notes/rank-decoder.md for a paired comparison on held-out images.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use folo_data::Letterbox;
use folo_vision::decode::{dist2bbox, side_precision, softmax_moments_and_entropy};
use folo_vision::edges::{EdgeRefineOptions, refine_planar_f32_boxes_with_options};
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::nms::{DflInputs, non_max_suppression_pairs_with_inputs};
use folo_vision::{Detection, LoadedEdgeTable, LoadedRankTable, NmsConfig, Xyxy};
use serde::Deserialize;

#[cfg(test)]
mod tests;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "candidate_replay --dump DIR --annotations INSTANCES.json --out NEW.json
  [--conf 0.001] [--iou 0.78] [--max-det 300]
  [--fusion sebf [--fusion-iou 0.75] | --fusion none]
  [--score dfl-rank [--rank-table FILE] [--iou-rank-blend 0] | --score none]
  [--refine-edges [--edge-table FILE]]";

struct Options {
    dump: PathBuf,
    annotations: PathBuf,
    out: PathBuf,
    nms: NmsConfig,
    refine_edges: bool,
    edge_table: Option<LoadedEdgeTable>,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Options> {
    let mut nms = NmsConfig {
        iou: folo_vision::preset::RANK_IOU,
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        ..NmsConfig::val()
    };
    let (mut dump, mut annotations, mut out) = (None, None, None);
    let (mut refine_edges, mut edge_table) = (false, None);
    let mut seen = HashSet::new();
    while let Some(key) = args.next() {
        if !seen.insert(key.clone()) {
            return Err(format!("duplicate option {key}").into());
        }
        let mut value =
            || args.next().filter(|s| !s.starts_with("--")).ok_or_else(|| format!("missing value for {key}"));
        match key.as_str() {
            "--dump" => dump = Some(value()?.into()),
            "--annotations" => annotations = Some(value()?.into()),
            "--out" => out = Some(value()?.into()),
            "--conf" => nms.conf = value()?.parse()?,
            "--iou" => nms.iou = value()?.parse()?,
            "--fusion" => {
                nms.fusion = match value()?.as_str() {
                    "none" => BoxFusion::None,
                    "sebf" => BoxFusion::Sebf,
                    other => return Err(format!("--fusion must be none or sebf, got {other}").into()),
                }
            }
            "--score" => {
                nms.score = match value()?.as_str() {
                    "none" => ScoreRule::None,
                    "dfl-rank" => ScoreRule::DflRank,
                    other => return Err(format!("--score must be none or dfl-rank, got {other}").into()),
                }
            }
            "--fusion-iou" => nms.fusion_iou = value()?.parse()?,
            "--max-det" => nms.max_det = value()?.parse()?,
            "--iou-rank-blend" => nms.iou_rank_blend = value()?.parse()?,
            "--rank-table" => nms.rank_table = Some(LoadedRankTable::from_file(value()?)?.into()),
            "--refine-edges" => refine_edges = true,
            "--edge-table" => edge_table = Some(LoadedEdgeTable::from_json_file(value()?)?),
            _ => return Err(format!("unknown option {key}\n{USAGE}").into()),
        }
    }
    if ![nms.conf, nms.iou, nms.fusion_iou, nms.iou_rank_blend].into_iter().all(unit) || nms.max_det == 0 {
        return Err("thresholds and blend must be in [0, 1] and --max-det must be positive".into());
    }
    // NMS ignores the settings of a step that is off. Refuse them, so no run looks like it used them.
    if nms.fusion == BoxFusion::None && seen.contains("--fusion-iou") {
        return Err("--fusion-iou requires --fusion sebf".into());
    }
    if nms.score == ScoreRule::None && (nms.rank_table.is_some() || nms.iou_rank_blend > 0.0) {
        return Err("--rank-table and --iou-rank-blend require --score dfl-rank".into());
    }
    if edge_table.is_some() && !refine_edges {
        return Err("--edge-table requires --refine-edges".into());
    }
    Ok(Options {
        dump: dump.ok_or(USAGE)?,
        annotations: annotations.ok_or(USAGE)?,
        out: out.ok_or(USAGE)?,
        nms,
        refine_edges,
        edge_table,
    })
}

fn unit(x: f32) -> bool {
    (0.0..=1.0).contains(&x)
}

#[derive(Deserialize)]
struct Header {
    imgsz: u32,
    reg_max: usize,
    anchor_words: usize,
    num_classes: usize,
    classes: Vec<String>,
    conf: f32,
    // Before IoU-aware dumps both fields were absent and the two spare words were zero.
    iou_alpha: Option<f32>,
    has_iou_head: Option<bool>,
    dfl_margin: Option<u32>,
    #[serde(default)]
    input: bool,
    aug: Option<u64>,
    images: usize,
    anchor_records: usize,
    pair_records: usize,
    levels: [Level; 3],
}

#[derive(Deserialize)]
struct Level {
    stride: u32,
    start: usize,
    height: usize,
    width: usize,
}

impl Header {
    fn validate(&self, opts: &Options) -> Result<()> {
        if self.aug.is_some() || !(32..=8192).contains(&self.imgsz) || !self.imgsz.is_multiple_of(32) {
            return Err("expected an unaugmented square dump, side 32..=8192 in steps of 32".into());
        }
        if self.images == 0
            || self.num_classes == 0
            || self.classes.len() != self.num_classes
            || self.reg_max < 2
            || self.reg_max.checked_mul(4).and_then(|n| n.checked_add(12)) != Some(self.anchor_words)
            || !unit(self.conf)
            || self.has_iou_head.is_some() != self.iou_alpha.is_some()
            || !unit(self.iou_alpha.unwrap_or_default())
            || self.dfl_margin.is_some_and(|margin| margin > 4)
        {
            return Err("invalid candidate_dump header".into());
        }
        let mut start = 0;
        for (l, stride) in self.levels.iter().zip([8, 16, 32]) {
            let side = (self.imgsz / stride) as usize;
            if (l.stride, l.start, l.width, l.height) != (stride, start, side, side) {
                return Err("invalid candidate_dump anchor grid".into());
            }
            start += side * side;
        }
        if self.conf > opts.nms.candidate_conf() {
            return Err(format!("--conf is below the dump's candidate floor {}", self.conf).into());
        }
        if opts.nms.wants_iou_logits() && (self.has_iou_head != Some(true) || self.iou_alpha != Some(0.0)) {
            return Err("IoU ranking requires an IoU head and a dump with --iou-alpha 0".into());
        }
        if opts.refine_edges && !self.input {
            return Err("--refine-edges requires a dump made with --input".into());
        }
        Ok(())
    }
}

// Older dumps lack dfl_margin. A single margin in 0..=4 must explain every anchor in
// the split, including boxes too narrow to take the full inset. Saved boxes still drive
// NMS. Only the consistency check tolerates device softmax rounding (0.01 input pixel).
struct Margins([bool; 5]);

impl Margins {
    fn new(known: Option<u32>) -> Self {
        Self(std::array::from_fn(|i| known.is_none_or(|m| m == i as u32)))
    }

    fn consistent(&mut self, raw: Xyxy, saved: Xyxy) -> bool {
        for (margin, possible) in self.0.iter_mut().enumerate() {
            if *possible {
                *possible = raw
                    .remove_dfl_margin(margin as u32)
                    .to_array()
                    .into_iter()
                    .zip(saved.to_array())
                    .all(|(x, y)| (x - y).abs() <= 0.01);
            }
        }
        self.0.contains(&true)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Image {
    index: usize,
    file: String,
    orig: [u32; 2],
    ratio: [f32; 2],
    pad: [f32; 2],
    anchor_start: usize,
    anchors: usize,
    pair_start: usize,
    pairs: usize,
}

// Deserialize only the split's identity and dimensions. Targets never enter postprocessing.
#[derive(Deserialize)]
struct Split {
    images: Vec<CocoImage>,
    categories: Vec<Category>,
}

#[derive(Deserialize)]
struct CocoImage {
    id: i64,
    file_name: String,
    width: u32,
    height: u32,
}

#[derive(Deserialize)]
struct Category {
    id: i64,
    name: String,
}

fn index_split(path: &Path, h: &Header) -> Result<(HashMap<String, CocoImage>, Vec<i64>)> {
    let split: Split = serde_json::from_slice(&fs::read(path)?)?;
    if split.images.len() != h.images || split.categories.len() != h.num_classes {
        return Err("provide the exact dump split and all model categories".into());
    }
    let mut images = HashMap::new();
    let mut ids = HashSet::new();
    for im in split.images {
        let file = im.file_name.rsplit(['/', '\\']).next().unwrap_or_default();
        if im.id < 0 || !ids.insert(im.id) || file.is_empty() || images.insert(file.to_owned(), im).is_some()
        {
            return Err("invalid or duplicate COCO image ID or basename".into());
        }
    }
    let mut by_name = HashMap::new();
    ids.clear();
    for c in split.categories {
        if c.id < 0 || !ids.insert(c.id) || c.name.trim().is_empty() || by_name.insert(c.name, c.id).is_some()
        {
            return Err("invalid or duplicate COCO category ID or name".into());
        }
    }
    let mut categories = Vec::new();
    for name in &h.classes {
        categories.push(by_name.remove(name).ok_or_else(|| format!("missing or duplicate class {name:?}"))?);
    }
    Ok((images, categories))
}

fn records(dir: &Path, name: &str, count: usize, bytes: usize) -> Result<BufReader<File>> {
    let file = File::open(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
    if (count as u64).checked_mul(bytes as u64) != Some(file.metadata()?.len()) {
        return Err(format!("{name} size disagrees with dump.json").into());
    }
    Ok(BufReader::new(file))
}

fn words<const N: usize>(r: &mut impl Read) -> Result<[u32; N]> {
    let mut bytes = [[0; 4]; N];
    r.read_exact(bytes.as_flattened_mut())?;
    Ok(bytes.map(u32::from_le_bytes))
}

fn detect(
    h: &Header,
    im: &Image,
    lb: &Letterbox,
    anchors: &mut impl Read,
    pairs: &mut impl Read,
    nms: &NmsConfig,
    margins: &mut Margins,
) -> Result<Vec<Detection>> {
    let mut boxes = Vec::new();
    let mut best = Vec::new();
    let mut iou = Vec::new();
    let mut strides = Vec::new();
    let mut precision = Vec::new();
    let mut entropy = Vec::new();
    let mut bins = Vec::new();
    let mut previous = None;
    for _ in 0..im.anchors {
        let [id, score, z, reserved, x1, y1, x2, y2, a, b, c, d] = words(anchors)?;
        let level = h
            .levels
            .iter()
            .find(|l| (id as usize) < l.start + l.width * l.height)
            .ok_or("anchor outside grid")?;
        let stride = level.stride as f32;
        let bbox = Xyxy::from_array([x1, y1, x2, y2].map(f32::from_bits));
        let (score, z) = (f32::from_bits(score), f32::from_bits(z));
        if previous >= Some(id)
            || reserved != 0
            || !unit(score)
            || score <= h.conf
            || !z.is_finite()
            || (h.has_iou_head != Some(true) && z != 0.0)
            || !bbox.to_array().into_iter().all(f32::is_finite)
            || bbox.x1 > bbox.x2
            || bbox.y1 > bbox.y2
            || lb.unmap_xyxy(bbox.to_array()) != [a, b, c, d].map(f32::from_bits)
        {
            return Err(format!("invalid anchor {id} or inconsistent original box").into());
        }
        previous = Some(id);
        boxes.push(bbox);
        best.push(score);
        iou.push(z);
        strides.push(stride);
        let mut p = [0.; 4];
        let mut sum = 0.;
        let mut distances = [0.; 4];
        for (side, distance) in p.iter_mut().zip(&mut distances) {
            bins.clear();
            for _ in 0..h.reg_max {
                let [bits] = words(anchors)?;
                let v = f32::from_bits(bits);
                if !v.is_finite() {
                    return Err("non-finite DFL logit".into());
                }
                bins.push(v);
            }
            let (mean, var, ent) = softmax_moments_and_entropy(&bins);
            *distance = mean;
            *side = side_precision(mean, var, stride);
            sum += ent;
        }
        let local = id as usize - level.start;
        let center = [(local % level.width) as f32 + 0.5, (local / level.width) as f32 + 0.5];
        let raw = dist2bbox(distances, center).scale(stride, stride);
        if !margins.consistent(raw, bbox) {
            return Err(format!("anchor {id} does not match its DFL logits and saved box").into());
        }
        precision.push(p);
        entropy.push(sum * 0.25);
    }

    let mut candidates = Vec::new();
    let mut maxima = vec![0f32; boxes.len()];
    let mut previous = None;
    for _ in 0..im.pairs {
        let [local, class, bits] = words(pairs)?;
        let score = f32::from_bits(bits);
        let max = maxima.get_mut(local as usize).ok_or("pair references missing anchor")?;
        if previous >= Some((local, class))
            || class as usize >= h.num_classes
            || !unit(score)
            || score <= h.conf
        {
            return Err("invalid or out-of-order candidate pair".into());
        }
        *max = max.max(score);
        previous = Some((local, class));
        candidates.push((local, class, score));
    }
    if maxima != best {
        return Err("pair scores disagree with anchor maxima".into());
    }
    let inputs = DflInputs {
        precision: Some(&precision),
        entropy: Some(&entropy),
        strides: Some(&strides),
        iou_logits: h.has_iou_head.unwrap_or_default().then_some(&iou),
        ..Default::default()
    };
    Ok(non_max_suppression_pairs_with_inputs(candidates, |i| boxes[i as usize], inputs, nms))
}

fn replay(opts: &Options, mut out: impl Write) -> Result<()> {
    let dir = &opts.dump;
    let h: Header = serde_json::from_slice(&fs::read(dir.join("dump.json"))?)?;
    h.validate(opts)?;
    let (mut images, categories) = index_split(&opts.annotations, &h)?;
    let side = h.imgsz as usize;
    let canvas = 3 * side * side;
    let mut anchors = records(
        dir,
        "anchors.bin",
        h.anchor_records,
        h.anchor_words.checked_mul(4).ok_or("anchor size overflow")?,
    )?;
    let mut pairs = records(dir, "pairs.bin", h.pair_records, 12)?;
    let mut input = h.input.then(|| records(dir, "input.bin", h.images, canvas)).transpose()?;
    let (mut bytes, mut pixels) = (Vec::new(), Vec::new());
    let (mut a, mut p) = (0usize, 0usize);
    let mut margins = Margins::new(h.dfl_margin);
    let mut sep = "";
    out.write_all(b"[")?;
    let lines = BufReader::new(File::open(dir.join("images.jsonl"))?).lines();
    for (index, line) in lines.enumerate() {
        let im: Image =
            serde_json::from_str(&line?).map_err(|e| format!("images.jsonl line {}: {e}", index + 1))?;
        let coco =
            images.remove(&im.file).ok_or_else(|| format!("unknown or repeated image {:?}", im.file))?;
        if im.index != index
            || im.orig.contains(&0)
            || im.orig != [coco.width, coco.height]
            || (im.anchor_start, im.pair_start) != (a, p)
            || im.anchors > h.anchor_records - a
            || im.pairs > h.pair_records - p
        {
            return Err(format!("invalid image dimensions, index or record range for {}", im.file).into());
        }
        a += im.anchors;
        p += im.pairs;
        let [w, height] = im.orig;
        let lb = Letterbox::compute(w, height, h.imgsz, h.imgsz, &Default::default());
        if (lb.ratio, lb.pad) != (im.ratio, im.pad) {
            return Err(format!("invalid letterbox geometry for {}", im.file).into());
        }
        let mut dets = detect(&h, &im, &lb, &mut anchors, &mut pairs, &opts.nms, &mut margins)
            .map_err(|e| format!("{}: {e}", im.file))?;
        if opts.refine_edges {
            bytes.resize(canvas, 0);
            input.as_mut().ok_or("missing input.bin")?.read_exact(&mut bytes)?;
            pixels.clear();
            pixels.extend(bytes.iter().map(|&v| f32::from(v) * (1.0 / 255.0)));
            let options = EdgeRefineOptions { table: opts.edge_table.as_ref(), ..Default::default() };
            refine_planar_f32_boxes_with_options(&pixels, side, side, &lb, &mut dets, options)?;
        }
        for d in dets {
            // Match folo val --save-json, including f64 subtraction and zero-area clipped boxes.
            let [x, y, x2, y2] = lb.unmap_xyxy(d.bbox.to_array()).map(f64::from);
            if !unit(d.score) || !d.bbox.to_array().into_iter().all(f32::is_finite) || x2 < x || y2 < y {
                return Err(format!("invalid detection for {}", im.file).into());
            }
            write!(
                out,
                "{sep}\n{{\"image_id\":{},\"category_id\":{},\"bbox\":[{x},{y},{},{}],\"score\":{}}}",
                coco.id,
                categories[d.class as usize],
                x2 - x,
                y2 - y,
                f64::from(d.score)
            )?;
            sep = ",";
        }
    }
    if !images.is_empty() || (a, p) != (h.anchor_records, h.pair_records) {
        return Err("incomplete images.jsonl or unclaimed records".into());
    }
    out.write_all(b"\n]\n")?;
    out.flush()?;
    Ok(())
}

fn run(opts: &Options) -> Result<()> {
    // Exclusive creation also protects inputs reached through aliases or hard links.
    let file =
        File::create_new(&opts.out).map_err(|e| format!("cannot create {}: {e}", opts.out.display()))?;
    let result = replay(opts, BufWriter::new(file));
    if result.is_err() {
        let _ = fs::remove_file(&opts.out);
    }
    result
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    run(&parse(args)?)
}
