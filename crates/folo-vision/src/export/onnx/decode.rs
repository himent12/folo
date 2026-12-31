//! `--decode` in the ONNX graph: anchor grid, DFL decode (with optional v2 `iou_out`), and `o2o` top-k.

use super::graph::{Graph, ints};
use super::proto::{AttrValue, DataType};
use super::{HeadNames, OnnxOptions};
use crate::decode::Anchors;
use crate::model::head::LEVELS;

/// Anchor centres in cells, `[2, A]`, once [`Graph::decode`] added them.
pub(super) const ANCHORS: &str = "decode.anchors";
/// Anchor strides, `[1, A]`, once [`Graph::decode`] added them.
pub(super) const STRIDES: &str = "decode.strides";

impl Graph {
    /// Anchor centres `[2, A]` in grid units and strides `[1, A]`: constants for a fixed input size, computed from the
    /// feature shapes for a dynamic one.
    pub(super) fn anchors(
        &mut self,
        strides: &[u32],
        anchors: Option<&Anchors>,
        feats: &[String; 3],
    ) -> (String, String) {
        if let Some(an) = anchors {
            let mut pts: Vec<f32> = an.points.iter().map(|p| p[0]).collect();
            pts.extend(an.points.iter().map(|p| p[1]));
            return (
                self.f32_init(ANCHORS, &[2, an.len()], &pts),
                self.f32_init(STRIDES, &[1, an.len()], &an.strides),
            );
        }
        let (zero, one) = (self.i64_const(&[0], true), self.i64_const(&[1], true));
        let (two, four) = (self.i64_const(&[2], false), self.i64_const(&[4], false));
        let half = self.f32_init("decode.half", &[], &[0.5]);
        let (mut pts, mut strides_out) = (vec![], vec![]);
        for ((x, name), &s) in feats.iter().zip(LEVELS).zip(strides) {
            let p = format!("decode.{name}");
            let shape = self.op("Shape", &format!("{p}.shape"), &[x]);
            let hw = self.op("Slice", &format!("{p}.hw"), &[&shape, &two, &four]);
            let [h, w] = [2i64, 3].map(|i| {
                let idx = self.i64_const(&[i], true);
                self.node("Gather", &format!("{p}.dim{i}"), &[&shape, &idx], &[("axis", AttrValue::Int(0))])
            });
            let mut centres = |len: &str, axis: &str| {
                let r = self.op("Range", &format!("{p}.range_{axis}"), &[&zero, len, &one]);
                let r = self.cast(&format!("{p}.range_{axis}_f"), &r, DataType::Float);
                self.add(&format!("{p}.centres_{axis}"), &r, &half)
            };
            let (cx, cy) = (centres(&w, "x"), centres(&h, "y"));
            let (cx, cy) = (
                self.unsqueeze(&format!("{p}.cx_row"), &cx, 0),
                self.unsqueeze(&format!("{p}.cy_col"), &cy, 1),
            );
            let (gx, gy) = (
                self.op("Expand", &format!("{p}.grid_x"), &[&cx, &hw]),
                self.op("Expand", &format!("{p}.grid_y"), &[&cy, &hw]),
            );
            let (gx, gy) = (
                self.reshape(&format!("{p}.flat_x"), &gx, &[1, -1]),
                self.reshape(&format!("{p}.flat_y"), &gy, &[1, -1]),
            );
            pts.push(self.concat(&format!("{p}.points"), &[&gx, &gy], 0));
            let sv = self.f32_init(&format!("{p}.stride"), &[1, 1], &[s as f32]);
            let n = self.op("Shape", &format!("{p}.count"), &[&gx]);
            strides_out.push(self.op("Expand", &format!("{p}.strides"), &[&sv, &n]));
        }
        (self.concat(ANCHORS, &pts, 1), self.concat(STRIDES, &strides_out, 1))
    }

    /// The DFL expectation of each side, `[B, 4, A]` in grid units and `F32`.
    pub(super) fn distances(&mut self, reg_max: usize, boxes: &str) -> String {
        let box_in = self.cast_if_half("decode.box_f32", boxes, DataType::Float);
        let logits = self.reshape("decode.dfl_logits", &box_in, &[0, 4, reg_max as i64, -1]);
        let prob = self.softmax("decode.dfl_softmax", &logits, 2);
        let bins: Vec<f32> = (0..reg_max).map(|i| i as f32).collect();
        let proj = self.f32_init("decode.dfl_bins", &[1, 1, reg_max, 1], &bins);
        let weighted = self.mul("decode.dfl_weighted", &prob, &proj);
        self.reduce_sum("decode.dfl_dist", &weighted, &[2], false)
    }

    pub(super) fn decode(
        &mut self,
        cfg: &crate::model::ModelConfig,
        reg_max: usize,
        anchors: Option<&Anchors>,
        feats: &[String; 3],
        head: &HeadNames,
        f32_output: bool,
    ) -> String {
        let half = self.is_half();
        let dist = self.distances(reg_max, &head.boxes);
        let [lt, rb] = self.split_n("decode.ltrb", &dist, &[2, 2], 1);
        let (points, strides) = self.anchors(&cfg.strides, anchors, feats);
        let x1y1 = self.sub("decode.x1y1_cells", &points, &lt);
        let x2y2 = self.add("decode.x2y2_cells", &points, &rb);
        let x1y1 = self.mul("decode.x1y1", &x1y1, &strides);
        let x2y2 = self.mul("decode.x2y2", &x2y2, &strides);
        let margin = cfg.dfl_margin;
        let (x1y1, x2y2) = if margin > 0 {
            let half = self.f32_init("decode.margin.half", &[], &[0.5]);
            let zero = self.f32_init("decode.margin.zero", &[], &[0.]);
            let limit = self.f32_init("decode.margin.limit", &[], &[margin as f32]);
            let size = self.sub("decode.margin.size", &x2y2, &x1y1);
            let room = self.sub("decode.margin.room", &size, &half);
            let radius = self.mul("decode.margin.radius", &room, &half);
            let delta = self.op("Clip", "decode.margin.inset", &[&radius, &zero, &limit]);
            (self.add("decode.margin.lo", &x1y1, &delta), self.sub("decode.margin.hi", &x2y2, &delta))
        } else {
            (x1y1, x2y2)
        };
        let mut boxes = self.concat("decode.boxes", &[&x1y1, &x2y2], 1);

        let widen = half && (head.iou.is_some() || f32_output);
        let cls_in = self.cast_if(widen, "decode.cls_f32", &head.classes, DataType::Float);
        let mut scores = self.op("Sigmoid", "decode.scores", &[&cls_in]);
        if let Some(iou_logits) = &head.iou {
            let iou_in = self.cast_if(widen, "decode.iou_logits_f32", iou_logits, DataType::Float);
            let p_iou = self.op("Sigmoid", "decode.iou_scores", &[&iou_in]);
            let prod = self.mul("decode.iou_prod", &scores, &p_iou);
            scores = self.op("Sqrt", "decode.iou_fused", &[&prod]);
        }
        if half && !f32_output {
            boxes = self.cast("decode.boxes_f16", &boxes, DataType::Float16);
            scores = self.cast_if(widen, "decode.scores_f16", &scores, DataType::Float16);
        }
        self.concat("decode.channels", &[&boxes, &scores], 1)
    }

    /// The NMS-free output `detections: [B, K, n_box + 2]` from `[B, n_box + nc, A]`: box, score, class.
    pub(super) fn topk(&mut self, all: &str, n_box: usize, nc: usize, opts: &OnnxOptions) {
        let dets = self.transpose("e2e.anchor_major", all, &[0, 2, 1]);
        let [_, scores] = self.split_n("e2e.split_anchors", &dets, &[n_box as i64, nc as i64], 2);
        let best = self.node(
            "ReduceMax",
            "e2e.best_score",
            &[&scores],
            &[("axes", ints(&[2])), ("keepdims", AttrValue::Int(0))],
        );
        let max_det = self.i64_const(&[opts.max_det as i64], false);
        let shape = self.op("Shape", "e2e.best_shape", &[&best]);
        let (one, two) = (self.i64_const(&[1], false), self.i64_const(&[2], false));
        let count = self.op("Slice", "e2e.anchor_count", &[&shape, &one, &two]);
        let k = self.op("Min", "e2e.k", &[&count, &max_det]);

        let top = |g: &mut Self, name: &str, x: &str| -> [String; 2] {
            let a = &[
                ("axis", AttrValue::Int(-1)),
                ("largest", AttrValue::Int(1)),
                ("sorted", AttrValue::Int(1)),
            ];
            g.node_n("TopK", name, &[x, &k], a)
        };
        let gather = |g: &mut Self, name: &str, data: &str, idx: &str| -> String {
            let idx = g.unsqueeze(&format!("{name}.index"), idx, 2);
            g.node("GatherND", name, &[data, &idx], &[("batch_dims", AttrValue::Int(1))])
        };
        let [_, anchors] = top(self, "e2e.top_anchors", &best);
        let sel = gather(self, "e2e.selected", &dets, &anchors);
        let [sel_boxes, sel_scores] = self.split_n("e2e.split_selected", &sel, &[n_box as i64, nc as i64], 2);
        let flat = self.reshape("e2e.pairs", &sel_scores, &[0, -1]);
        let [score, pair] = top(self, "e2e.top_pairs", &flat);
        let ncs = self.i64_const(&[nc as i64], true);
        let slot = self.op("Div", "e2e.pair_anchor", &[&pair, &ncs]);
        let class = self.op("Mod", "e2e.pair_class", &[&pair, &ncs]);
        let class = self.cast("e2e.class_f32", &class, DataType::Float);
        let boxes = gather(self, "e2e.boxes", &sel_boxes, &slot);
        let score = self.unsqueeze("e2e.score_col", &score, 2);
        let class = self.unsqueeze("e2e.class_col", &class, 2);
        self.concat("detections", &[&boxes, &score, &class], 2);
    }
}
