//! Multi-label O2m CPU decode. Keep whole score rows in anchor order so the ordinary
//! NMS path still owns per-class thresholds, candidate caps and tie breaking.

use folo_core::DType;
use folo_nn::Result;
use rayon::prelude::*;

use super::{CPU_DECODE_BLOCK, HeadMode, HeadOutput, dfl_box};
use crate::boxes::Xyxy;
use crate::decode::sigmoid;
use crate::nms::{Detection, DflInputs, NmsConfig, non_max_suppression_with_inputs};

/// One image's compacted rows, including only the DFL statistics needed by NMS.
pub(crate) struct MultiLabelRows {
    boxes: Vec<Xyxy>,
    scores: Vec<f32>,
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
        non_max_suppression_with_inputs(&self.boxes, &self.scores, dfl, nc, nms)
    }
}

/// A conservative rejection test only. sigmoid(x) <= exp(x), so log(conf)
/// is a lower bound even for scores rounded to 1. Leave slack for exp/log
/// rounding and keep all rows for zero, subnormal or invalid thresholds.
fn logit_floor(nms: &NmsConfig) -> f32 {
    let conf = nms.candidate_conf();
    if conf >= f32::MIN_POSITIVE { conf.min(0.5).ln() - 1e-3 } else { f32::NEG_INFINITY }
}

fn score_rows(cls: &[f32], a: usize, nc: usize, floor: f32) -> (Vec<usize>, Vec<f32>) {
    let indices: Vec<_> = (0..a.div_ceil(CPU_DECODE_BLOCK))
        .into_par_iter()
        .flat_map_iter(|block| {
            let start = block * CPU_DECODE_BLOCK;
            let end = (start + CPU_DECODE_BLOCK).min(a);
            let mut active = [false; CPU_DECODE_BLOCK];
            for row in cls.chunks_exact(a) {
                for (keep, &logit) in active.iter_mut().zip(&row[start..end]) {
                    *keep |= logit >= floor;
                }
            }
            (start..end).filter(move |&j| active[j - start])
        })
        .collect();
    let mut scores = vec![0.0; indices.len() * nc];
    scores.par_chunks_mut(nc).zip(&indices).with_min_len(64).for_each(|(row, &j)| {
        for (score, channel) in row.iter_mut().zip(cls.chunks_exact(a)) {
            *score = sigmoid(channel[j]);
        }
    });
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
        let (b, a, nc, rm) = (self.batch(), self.num_anchors(), self.num_classes, self.reg_max);
        if a == 0
            || nc == 0
            || rm == 0
            || self.anchors.strides.len() != a
            || self.box_raw.dims() != [b, 4 * rm, a]
            || self.cls_raw.dims() != [b, nc, a]
        {
            return Ok(None);
        }
        let floor = logit_floor(nms);
        // Borrow separately even when the tensors are views of the same storage.
        let rows = self.cls_raw.with_f32_slice(|cls| {
            cls.par_chunks_exact(nc * a).map(|cl| score_rows(cl, a, nc, floor)).collect::<Vec<_>>()
        })?;
        let wants = self.dfl_wants(nms);
        let strides = self.wants_strides(nms);
        let anchors = &self.anchors;
        let images = self.box_raw.with_f32_slice(|reg| {
            reg.par_chunks_exact(4 * rm * a)
                .zip(rows)
                .map(|(rg, (indices, scores))| {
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
                .collect()
        })?;
        Ok(Some(images))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::make_anchors;
    use crate::fusion::{BoxFusion, ScoreRule};
    use crate::nms::{NmsKind, postprocess_with_inputs};
    use folo_core::Tensor;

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
        let nms =
            NmsConfig { conf: 0.8, score: ScoreRule::DflRank, conf_inclusive: true, ..NmsConfig::val() };
        let (idx, _) = score_rows(&[-30.0, -2.0, -30.0], 3, 1, logit_floor(&nms));
        assert_eq!(idx, [1]); // calibrated pre-NMS floor of 0.10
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
