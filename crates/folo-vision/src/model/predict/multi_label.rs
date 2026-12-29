//! Multi-label O2m CPU decode. Keep candidate pairs or rows in anchor order so the ordinary
//! NMS path still owns per-class thresholds, candidate caps and tie breaking.

use folo_core::{DType, Tensor};
use folo_nn::Result;
use rayon::prelude::*;

use super::{CPU_DECODE_BLOCK, HeadMode, HeadOutput, dfl_box};
use crate::boxes::Xyxy;
use crate::decode::sigmoid;
use crate::nms::{Detection, DflInputs, NmsConfig, nms_sorted_pairs, non_max_suppression_with_inputs};

/// One image's compacted rows, including only the DFL statistics needed by NMS.
pub(crate) struct MultiLabelRows {
    boxes: Vec<Xyxy>,
    scores: Scores,
    precision: Option<Vec<[f32; 4]>>,
    bin_precision: Option<Vec<[f32; 4]>>,
    entropy: Option<Vec<f32>>,
    strides: Option<Vec<f32>>,
}

impl MultiLabelRows {
    pub(crate) fn finish(self, nc: usize, nms: &NmsConfig) -> Vec<Detection> {
        let dfl = DflInputs {
            precision: self.precision.as_deref(),
            bin_precision: self.bin_precision.as_deref(),
            entropy: self.entropy.as_deref(),
            strides: self.strides.as_deref(),
            iou_logits: None,
        };
        match self.scores {
            Scores::Rows(scores) => non_max_suppression_with_inputs(&self.boxes, &scores, dfl, nc, nms),
            Scores::Pairs(pairs) => nms_sorted_pairs(pairs, |i| self.boxes[i as usize], dfl, nms),
        }
    }
}

/// A conservative rejection test only. sigmoid(x) <= exp(x), so log(conf)
/// is a lower bound even for scores rounded to 1. Leave slack for exp/log
/// rounding and keep all rows for zero, subnormal or invalid thresholds.
fn logit_floor(nms: &NmsConfig) -> f32 {
    let conf = nms.candidate_conf();
    if conf >= f32::MIN_POSITIVE { conf.min(0.5).ln() - 1e-3 } else { f32::NEG_INFINITY }
}

// Take the read lock inside each image task. The two maps may share storage.
// Do all work under the lock serially, including any gather for a strided view:
// a Rayon join here could run a pending writer on the thread that holds the lock.
fn with_image<T>(raw: &Tensor, i: usize, f: impl FnOnce(&[f32]) -> T) -> Result<T> {
    let (_, channels, a) = raw.dims3()?;
    raw.with_view(|v| {
        let data = v.storage.as_cpu("multi_label")?.as_f32("multi_label")?;
        let strides = v.layout.strides();
        let base = v.layout.offset() + i * strides[0];
        if strides[1] == a && strides[2] == 1 {
            return Ok(f(&data[base..base + channels * a]));
        }
        let mut image = Vec::with_capacity(channels * a);
        for c in 0..channels {
            let row = base + c * strides[1];
            image.extend((0..a).map(|j| data[row + j * strides[2]]));
        }
        Ok(f(&image))
    })
}

enum Scores {
    Rows(Vec<f32>),
    Pairs(Vec<(u32, u32, f32)>),
}

// Up to eight classes fit in one byte per anchor. Enumerate set bits
// from low to high to emit anchor/class order directly, without sorting.
fn masked_pairs(cls: &[f32], a: usize, floor: f32) -> Option<(Vec<usize>, Scores)> {
    let mut indices = Vec::new();
    let mut pairs = Vec::new();
    for start in (0..a).step_by(CPU_DECODE_BLOCK) {
        let end = (start + CPU_DECODE_BLOCK).min(a);
        let mut masks = [0u8; CPU_DECODE_BLOCK];
        for (c, row) in cls.chunks_exact(a).enumerate() {
            let bit = 1u8 << c;
            for (mask, &x) in masks.iter_mut().zip(&row[start..end]) {
                *mask |= if x >= floor { bit } else { 0 };
            }
        }
        for (g, group) in masks.chunks(16).enumerate() {
            if group == [0; 16] {
                continue;
            }
            for (i, &mask) in group.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                let j = start + g * 16 + i;
                let index = indices.len() as u32;
                indices.push(j);
                let mut bits = mask;
                while bits != 0 {
                    let c = bits.trailing_zeros();
                    pairs.push((index, c, cls[c as usize * a + j]));
                    bits &= bits - 1;
                }
            }
            // Without sorting, only bound scratch space on dense heads.
            if pairs.len() > cls.len() / 8 {
                return None;
            }
        }
    }
    // Avoid repeated sigmoid work if the row decoder takes over.
    for (_, _, logit) in &mut pairs {
        *logit = sigmoid(*logit);
    }
    Some((indices, Scores::Pairs(pairs)))
}

// Scan contiguous class channels. A fixed-width, non-short-circuit reduction
// lets LLVM reject a whole group with vector comparisons. Recheck each lane
// in a hit group, keeping the usual scalar sigmoid for exact score bits.
fn score_pairs(cls: &[f32], a: usize, floor: f32) -> Option<(Vec<usize>, Scores)> {
    if a == 0 || !floor.is_finite() || a > u32::MAX as usize || cls.len() / a > u32::MAX as usize {
        return None;
    }
    if cls.len() / a <= u8::BITS as usize {
        return masked_pairs(cls, a, floor);
    }
    let mut pairs = Vec::new();
    // Sorting is useful only for sparse outputs. Bound the scratch space
    // and switch to the row scan before sorting if the image is dense.
    let limit = cls.len() / 32;
    for (c, row) in cls.chunks_exact(a).enumerate() {
        let (groups, tail) = row.as_chunks::<16>();
        let mut collect = |start: usize, logits: &[f32]| {
            for (i, &x) in logits.iter().enumerate() {
                if x >= floor {
                    pairs.push(((start + i) as u32, c as u32, x));
                }
            }
            pairs.len() <= limit
        };
        for (i, group) in groups.iter().enumerate() {
            if group.iter().fold(false, |hit, &x| hit | (x >= floor)) && !collect(i * 16, group) {
                return None;
            }
        }
        if !collect(groups.len() * 16, tail) {
            return None;
        }
    }

    // One DFL decode per surviving anchor, shared by all its classes.
    // Compact indices preserve the original order for caps and score ties.
    pairs.sort_unstable_by_key(|&(j, c, _)| (j, c));
    let mut indices = Vec::new();
    for group in pairs.chunk_by_mut(|p, q| p.0 == q.0) {
        let index = indices.len() as u32;
        indices.push(group[0].0 as usize);
        for p in group {
            p.0 = index;
            p.2 = sigmoid(p.2);
        }
    }
    Some((indices, Scores::Pairs(pairs)))
}

fn score_rows(cls: &[f32], a: usize, nc: usize, floor: f32) -> (Vec<usize>, Vec<f32>) {
    let mut indices = Vec::new();
    for start in (0..a).step_by(CPU_DECODE_BLOCK) {
        let end = (start + CPU_DECODE_BLOCK).min(a);
        let mut active = [false; CPU_DECODE_BLOCK];
        for row in cls.chunks_exact(a) {
            for (keep, &logit) in active.iter_mut().zip(&row[start..end]) {
                *keep |= logit >= floor;
            }
        }
        indices.extend((start..end).filter(|&j| active[j - start]));
    }
    let mut scores = vec![0.0; indices.len() * nc];
    for (row, &j) in scores.chunks_exact_mut(nc).zip(&indices) {
        for (score, channel) in row.iter_mut().zip(cls.chunks_exact(a)) {
            *score = sigmoid(channel[j]);
        }
    }
    (indices, scores)
}

impl HeadOutput {
    /// Compact an O2m batch without IoU fusion before NMS. Prediction and
    /// validation both use this, the latter finishing rows on its post worker.
    pub(crate) fn multi_label_on_cpu(&self, nms: &NmsConfig) -> Result<Option<Vec<MultiLabelRows>>> {
        if !nms.multi_label
            || self.mode != HeadMode::O2m
            || !self.box_raw.device().is_cpu()
            || !self.cls_raw.device().is_cpu()
            || self.box_raw.dtype() != DType::F32
            || self.cls_raw.dtype() != DType::F32
        {
            return Ok(None);
        }
        let (b, box_channels, sites) = self.box_raw.dims3()?;
        let (a, nc, rm) = (self.num_anchors(), self.num_classes, self.reg_max);
        if a == 0
            || nc == 0
            || rm == 0
            || self.anchors.strides.len() != a
            || rm.checked_mul(4) != Some(box_channels)
            || sites != a
            || self.cls_raw.dims() != [b, nc, a]
        {
            return Ok(None);
        }
        let wants = self.dfl_wants(nms);
        let strides = self.wants_strides(nms);
        let floor = logit_floor(nms);
        // Without a rejection floor or DFL statistics there is no work to save.
        // Keep the full decoder's parallelism across anchors for a dense image.
        if floor == f32::NEG_INFINITY && !wants.any_stats() && !strides {
            return Ok(None);
        }
        let anchors = &self.anchors;
        let images = (0..b)
            .into_par_iter()
            .map(|i| {
                let (indices, scores) = with_image(&self.cls_raw, i, |cl| {
                    score_pairs(cl, a, floor).unwrap_or_else(|| {
                        let (indices, scores) = score_rows(cl, a, nc, floor);
                        (indices, Scores::Rows(scores))
                    })
                })?;
                with_image(&self.box_raw, i, |rg| {
                    let n = indices.len();
                    let mut out = MultiLabelRows {
                        boxes: Vec::with_capacity(n),
                        scores,
                        precision: wants.side.then(|| Vec::with_capacity(n)),
                        bin_precision: wants.bin.then(|| Vec::with_capacity(n)),
                        entropy: wants.ent.then(|| Vec::with_capacity(n)),
                        strides: strides.then(|| Vec::with_capacity(n)),
                    };
                    let mut bins = vec![0.; rm];
                    for j in indices {
                        let st = anchors.strides[j];
                        let (bbox, p, bp, h) =
                            dfl_box(&mut bins, |k| rg[k * a + j], anchors.points[j], st, wants);
                        out.boxes.push(bbox.remove_dfl_margin(anchors.dfl_margin));
                        out.precision.iter_mut().zip(p).for_each(|(v, x)| v.push(x));
                        out.bin_precision.iter_mut().zip(bp).for_each(|(v, x)| v.push(x));
                        out.entropy.iter_mut().zip(h).for_each(|(v, x)| v.push(x));
                        if let Some(s) = &mut out.strides {
                            s.push(st);
                        }
                    }
                    out
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(images))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::make_anchors;
    use crate::fusion::{BoxFusion, ScoreRule};
    use crate::nms::{NmsKind, postprocess_with_inputs};

    fn head(rm: usize) -> HeadOutput {
        let mut anchors = make_anchors(256, 256, &[8, 16, 32], 0.5);
        anchors.dfl_margin = 4;
        let (a, nc, b) = (anchors.len(), 3, 2);
        let channels = 4 * rm + nc;
        let mut data = vec![-30.0f32; b * channels * a];
        for image in data.chunks_exact_mut(channels * a) {
            for (i, v) in image[..4 * rm * a].iter_mut().enumerate() {
                *v = (i * 23 % 79) as f32 * 0.125 - 4.0;
            }
        }
        // Shared, non-contiguous channel views. The second image has no
        // candidates at ordinary thresholds. Cross the block and level boundary.
        data[2] = f32::NAN;
        let cls = &mut data[4 * rm * a..channels * a];
        for j in [2, 5, 6, 7, 1023, 1024, 1025, a - 1] {
            cls[j] = if j == 5 { f32::NAN } else { 1.0 };
            cls[a + j] = 1.0;
            cls[2 * a + j] = -2.0;
        }
        cls[2] = f32::INFINITY;
        cls[2 * a + 11] = 0.0;
        let t = Tensor::from_vec(data, [b, channels, a]).unwrap();
        HeadOutput {
            box_raw: t.narrow(1, 0, 4 * rm).unwrap(),
            cls_raw: t.narrow(1, 4 * rm, nc).unwrap(),
            mode: HeadMode::O2m,
            o2o: None,
            anchors,
            num_classes: nc,
            reg_max: rm,
        }
    }

    fn bits(d: &[Detection]) -> Vec<(u32, u32, [u32; 4])> {
        d.iter().map(|x| (x.class, x.score.to_bits(), x.bbox.to_array().map(f32::to_bits))).collect()
    }

    #[test]
    fn compact_rows_match_full_decode_and_auxiliary_pass_bitwise() {
        for rm in [5, 16] {
            let head = head(rm);
            let decoded = head.decode_images().unwrap();
            let val = NmsConfig { max_candidates: 13, ..NmsConfig::val() };
            let calibrated = NmsConfig {
                conf: 0.5,
                conf_inclusive: true,
                fusion: BoxFusion::Sebf,
                score: ScoreRule::DflRank,
                ..val.clone()
            };
            let rows = head.multi_label_on_cpu(&calibrated).unwrap().unwrap();
            assert_eq!(rows[0].boxes.len(), 9); // one box per active anchor, including the invalid box
            assert!(rows[1].boxes.is_empty());
            assert_eq!(rows[0].strides.as_deref().unwrap(), [8., 8., 8., 8., 8., 8., 16., 16., 32.]);
            for nms in [
                val.clone(),
                NmsConfig { fusion: BoxFusion::Dfl, score: ScoreRule::DflConsensus, ..val.clone() },
                NmsConfig { nms_kind: NmsKind::MatrixLinear, classes: Some(vec![1, 2]), ..val.clone() },
                NmsConfig { conf: 0.0, ..val.clone() },
                NmsConfig { conf: 1.0, ..val },
                calibrated.clone(),
                NmsConfig { nms_kind: NmsKind::Diou, agnostic: true, ..calibrated }
                    .with_per_class_conf([(1, sigmoid(1.0)), (2, sigmoid(-2.0))].into()),
            ] {
                let aux = head.dfl_aux_for(&nms).unwrap();
                let got = head.detections(&nms).unwrap();
                assert_eq!(got.len(), decoded.len());
                for (i, (boxes, scores)) in decoded.iter().enumerate() {
                    let expected = postprocess_with_inputs(boxes, scores, aux.inputs(i), 3, &nms, head.mode);
                    assert_eq!(bits(&got[i]), bits(&expected), "image {i}, {rm} bins, {nms:?}");
                }
            }
        }
    }

    #[test]
    fn sparse_pairs_keep_tail_anchors_class_order_and_ties_at_the_cap() {
        let mut h = head(5);
        let (a, nc) = (1031, 80);
        h.anchors.points.truncate(a);
        h.anchors.strides.truncate(a);
        h.box_raw = h.box_raw.narrow(0, 0, 1).unwrap().narrow(2, 0, a).unwrap();
        let mut cls = vec![-30.; a * nc];
        for j in [15, 16, 1023, 1024, a - 1] {
            for c in [0, 31, 32, 79] {
                cls[c * a + j] = 0.;
            }
        }
        cls[79 * a + 16] = f32::NAN;
        cls[32 * a + a - 1] = f32::INFINITY;
        h.num_classes = nc;
        h.cls_raw = Tensor::from_vec(cls, [1, nc, a]).unwrap();
        let nms = NmsConfig {
            conf: 0.6,
            conf_inclusive: true,
            max_candidates: 8,
            classes: Some(vec![79, 32, 31]),
            ..NmsConfig::val()
        }
        .with_per_class_conf([(31, 0.5), (32, 0.5), (79, 0.5)].into());
        let mut images = h.multi_label_on_cpu(&nms).unwrap().unwrap();
        let rows = images.pop().unwrap();
        assert_eq!(rows.boxes.len(), 5);
        assert!(matches!(&rows.scores, Scores::Pairs(p) if p.len() == 19));
        let (boxes, scores) = h.decode_images().unwrap().pop().unwrap();
        let expected = crate::nms::non_max_suppression(&boxes, &scores, nc, &nms);
        assert_eq!(bits(&rows.finish(nc, &nms)), bits(&expected));
    }

    #[test]
    fn sparse_scans_keep_floor_boundaries_and_class_bits() {
        let a = CPU_DECODE_BLOCK + 7;
        let nms = NmsConfig { conf: f32::MIN_POSITIVE, ..NmsConfig::val() };
        let floor = logit_floor(&nms);
        for nc in [1, 4, 8, 9, 80] {
            let mut cls = vec![f32::NEG_INFINITY; a * nc];
            for c in 0..nc {
                for (j, x) in [(15, floor.next_down()), (16, floor), (a - 1, -87.)] {
                    cls[c * a + j] = x;
                }
            }
            let (indices, Scores::Pairs(pairs)) = score_pairs(&cls, a, floor).unwrap() else {
                panic!("expected sparse scores");
            };
            let (rows, dense) = score_rows(&cls, a, nc, floor);
            assert_eq!(indices, [16, a - 1]);
            assert_eq!(indices, rows);
            assert_eq!(pairs.len(), 2 * nc);
            for (k, &(i, c, score)) in pairs.iter().enumerate() {
                assert_eq!((i as usize, c as usize), (k / nc, k % nc));
                assert_eq!(score.to_bits(), dense[k].to_bits());
            }

            let limit = cls.len() / if nc <= 8 { 8 } else { 32 };
            cls.fill(f32::NEG_INFINITY);
            cls[..limit].fill(floor);
            assert!(score_pairs(&cls, a, floor).is_some());
            cls[a * nc - 1] = floor; // overflow in the last channel’s tail
            assert!(score_pairs(&cls, a, floor).is_none());
        }
    }

    #[test]
    fn dense_scores_fall_back_without_dropping_pairs() {
        let mut h = head(5);
        let a = h.num_anchors();
        h.cls_raw = Tensor::full([2, 3, a], 1.0f32);
        let val = NmsConfig { max_candidates: 47, ..NmsConfig::val() };
        let rank = NmsConfig { fusion: BoxFusion::Sebf, score: ScoreRule::DflRank, ..val.clone() };
        let decoded = h.decode_images().unwrap();
        for nms in [val, rank.clone(), NmsConfig { conf: 0., ..rank }] {
            let rows = h.multi_label_on_cpu(&nms).unwrap().unwrap();
            let aux = h.dfl_aux_for(&nms).unwrap();
            for (i, row) in rows.into_iter().enumerate() {
                assert!(matches!(&row.scores, Scores::Rows(s) if s.len() == a * 3));
                let (boxes, scores) = &decoded[i];
                let expected = postprocess_with_inputs(boxes, scores, aux.inputs(i), 3, &nms, h.mode);
                assert_eq!(bits(&row.finish(3, &nms)), bits(&expected));
            }
        }
    }

    #[test]
    fn prefilter_keeps_inclusive_boundaries_and_lower_class_thresholds() {
        let logits = [f32::NEG_INFINITY, -88.0, -7.1, -1.0, 0.0, 16.8, f32::INFINITY];
        for &x in &logits {
            let conf = sigmoid(x);
            let nms = NmsConfig { conf: 1.0, conf_inclusive: true, ..NmsConfig::val() }
                .with_per_class_conf([(1, conf)].into());
            let (idx, scores) = score_rows(&[f32::NAN, x], 1, 2, logit_floor(&nms));
            assert_eq!(idx, [0]);
            assert_eq!(scores[1].to_bits(), conf.to_bits());
        }
        let strict = NmsConfig { conf: f32::MIN_POSITIVE, conf_inclusive: false, ..NmsConfig::val() };
        let (idx, _) = score_rows(&[-88.0, -87.0], 2, 1, logit_floor(&strict));
        assert_eq!(idx, [1]);

        let nms =
            NmsConfig { conf: 0.8, score: ScoreRule::DflRank, conf_inclusive: true, ..NmsConfig::val() };
        let (idx, _) = score_rows(&[-30.0, -2.0, -30.0], 3, 1, logit_floor(&nms));
        assert_eq!(idx, [1]); // calibrated pre-NMS floor of 0.10
        let mut cls = [-30.; 3 * 16];
        cls[3 * 15 + 1] = -2.;
        let (idx, scores) = score_pairs(&cls, 3, logit_floor(&nms)).unwrap();
        assert_eq!(idx, [1]);
        assert!(matches!(scores, Scores::Pairs(p) if p == [(0, 15, sigmoid(-2.))]));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_pending_writer_can_run_between_image_tasks() {
        let mut h = head(5);
        let storage = Tensor::full([3, 3, h.num_anchors()], -30.0f32);
        h.cls_raw = storage.narrow(0, 0, 2).unwrap();
        let other = storage.narrow(0, 2, 1).unwrap();
        // FIFO scheduling exposes any join under a read guard: the older writer
        // runs on that same worker before the nested reader's remaining tasks.
        let pool = crate::test_util::breadth_first_pool(1);
        let (tx, rx) = std::sync::mpsc::channel();
        pool.spawn(move || {
            let (detections, ()) = rayon::join(
                || h.detections(&NmsConfig::val()).unwrap(),
                || other.update_f32(|values| values.fill(1.)).unwrap(),
            );
            tx.send(detections).unwrap();
        });
        let detections = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("blocked tensor writer");
        assert_eq!(detections.len(), 2);
        assert!(detections.iter().all(Vec::is_empty));
    }

    #[test]
    fn scalar_box_map_is_a_shape_error() {
        let mut h = head(5);
        h.box_raw = Tensor::scalar(0.0f32);
        assert!(h.detections(&NmsConfig::val()).is_err());
    }

    #[test]
    fn strided_anchors_match_the_dense_reference() {
        let mut h = head(5);
        let nms = NmsConfig::val();
        let expected = h.detections(&nms).unwrap();
        // Keep the same logical values with a non-unit stride between anchors.
        for t in [&mut h.cls_raw, &mut h.box_raw] {
            *t = t.transpose(1, 2).unwrap().contiguous().unwrap().transpose(1, 2).unwrap();
        }
        let actual = h.multi_label_on_cpu(&nms).unwrap().unwrap();
        for (rows, reference) in actual.into_iter().zip(&expected) {
            assert_eq!(bits(&rows.finish(h.num_classes, &nms)), bits(reference));
        }
        let all = NmsConfig { conf: 0.0, ..nms };
        assert!(h.multi_label_on_cpu(&all).unwrap().is_none());
    }

    #[test]
    fn topk_and_half_precision_keep_full_decode() {
        let mut head = head(5);
        let nms = NmsConfig::val();
        head.mode = HeadMode::O2o;
        assert!(head.multi_label_on_cpu(&nms).unwrap().is_none());
        head.mode = HeadMode::O2m;
        head.box_raw = head.box_raw.to_dtype(DType::F16).unwrap();
        assert!(head.multi_label_on_cpu(&nms).unwrap().is_none());
    }
}
