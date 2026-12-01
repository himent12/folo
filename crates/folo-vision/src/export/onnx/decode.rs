//! `--decode` in the ONNX graph: anchor grid, DFL decode (with optional v2 `iou_out`), and `o2o` top-k.

use super::graph::{Graph, attrs, ints};
use super::proto::{AttrValue, DataType};
use super::{DynamicAxes, OnnxOptions};
use crate::Result;
use crate::decode::make_anchors;
use crate::model::head::LEVELS;

impl Graph {
    fn anchors(
        &mut self,
        strides: &[u32; 3],
        opts: &OnnxOptions,
        axes: DynamicAxes,
        feats: &[String; 3],
    ) -> (String, String) {
        if !axes.hw {
            let an = make_anchors(opts.height, opts.width, strides, 0.5);
            let mut pts: Vec<f32> = an.points.iter().map(|p| p[0]).collect();
            pts.extend(an.points.iter().map(|p| p[1]));
            return (
                self.f32_init("decode.anchors", &[2, an.len()], &pts),
                self.f32_init("decode.strides", &[1, an.len()], &an.strides),
            );
        }
        let (zero, one) = (self.i64_const(&[0], true), self.i64_const(&[1], true));
        let (two, four) = (self.i64_const(&[2], false), self.i64_const(&[4], false));
        let half = self.f32_init("decode.half", &[], &[0.5]);
        let (mut pts, mut strides_out) = (vec![], vec![]);
        for ((x, name), &s) in feats.iter().zip(LEVELS).zip(strides) {
            let p = format!("decode.{name}");
            let shape = self.node("Shape", &format!("{p}.shape"), &[x], vec![]);
            let hw = self.node("Slice", &format!("{p}.hw"), &[&shape, &two, &four], vec![]);
            let [h, w] = [2i64, 3].map(|i| {
                let idx = self.i64_const(&[i], true);
                self.node(
                    "Gather",
                    &format!("{p}.dim{i}"),
                    &[&shape, &idx],
                    attrs([("axis", AttrValue::Int(0))]),
                )
            });
            let mut centres = |len: &str, axis: &str| {
                let r = self.node("Range", &format!("{p}.range_{axis}"), &[&zero, len, &one], vec![]);
                let r = self.cast(&format!("{p}.range_{axis}_f"), &r, DataType::Float);
                self.add(&format!("{p}.centres_{axis}"), &r, &half)
            };
            let (cx, cy) = (centres(&w, "x"), centres(&h, "y"));
            let (ax0, ax1) = (self.i64_const(&[0], false), self.i64_const(&[1], false));
            let cx = self.node("Unsqueeze", &format!("{p}.cx_row"), &[&cx, &ax0], vec![]);
            let cy = self.node("Unsqueeze", &format!("{p}.cy_col"), &[&cy, &ax1], vec![]);
            let gx = self.node("Expand", &format!("{p}.grid_x"), &[&cx, &hw], vec![]);
            let gy = self.node("Expand", &format!("{p}.grid_y"), &[&cy, &hw], vec![]);
            let gx = self.reshape(&format!("{p}.flat_x"), &gx, &[1, -1]);
            let gy = self.reshape(&format!("{p}.flat_y"), &gy, &[1, -1]);
            pts.push(self.concat(&format!("{p}.points"), &[&gx, &gy], 0));
            let sv = self.f32_init(&format!("{p}.stride"), &[1, 1], &[s as f32]);
            let n = self.node("Shape", &format!("{p}.count"), &[&gx], vec![]);
            strides_out.push(self.node("Expand", &format!("{p}.strides"), &[&sv, &n], vec![]));
        }
        let (pr, sr): (Vec<&str>, Vec<&str>) =
            (pts.iter().map(String::as_str).collect(), strides_out.iter().map(String::as_str).collect());
        (self.concat("decode.anchors", &pr, 1), self.concat("decode.strides", &sr, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode(
        &mut self,
        strides: &[u32; 3],
        reg_max: usize,
        opts: &OnnxOptions,
        axes: DynamicAxes,
        feats: &[String; 3],
        box_raw: &str,
        cls_raw: &str,
        iou_raw: Option<&str>,
        f32_output: bool,
    ) -> Result<String> {
        let half = self.elem == DataType::Float16;
        let box_in = self.cast_if(half, "decode.box_f32", box_raw, DataType::Float);
        let logits = self.reshape("decode.dfl_logits", &box_in, &[0, 4, reg_max as i64, -1]);
        let prob =
            self.node("Softmax", "decode.dfl_softmax", &[&logits], attrs([("axis", AttrValue::Int(2))]));
        let bins: Vec<f32> = (0..reg_max).map(|i| i as f32).collect();
        let proj = self.f32_init("decode.dfl_bins", &[1, 1, reg_max, 1], &bins);
        let weighted = self.mul("decode.dfl_weighted", &prob, &proj);
        let axis = self.i64_const(&[2], false);
        let dist = self.node(
            "ReduceSum",
            "decode.dfl_dist",
            &[&weighted, &axis],
            attrs([("keepdims", AttrValue::Int(0))]),
        );
        let [lt, rb]: [String; 2] =
            self.split("decode.ltrb", &dist, &[2, 2], 1).try_into().expect("two halves");
        let (points, strides) = self.anchors(strides, opts, axes, feats);
        let x1y1 = self.sub("decode.x1y1_cells", &points, &lt);
        let x2y2 = self.add("decode.x2y2_cells", &points, &rb);
        let x1y1 = self.mul("decode.x1y1", &x1y1, &strides);
        let x2y2 = self.mul("decode.x2y2", &x2y2, &strides);
        let mut boxes = self.concat("decode.boxes", &[&x1y1, &x2y2], 1);

        let widen_scores = half && (iou_raw.is_some() || f32_output);
        let cls_in = self.cast_if(widen_scores, "decode.cls_f32", cls_raw, DataType::Float);
        let mut scores = self.node("Sigmoid", "decode.scores", &[&cls_in], vec![]);
        if let Some(iou_logits) = iou_raw {
            let iou_in = self.cast_if(widen_scores, "decode.iou_logits_f32", iou_logits, DataType::Float);
            let p_iou = self.node("Sigmoid", "decode.iou_scores", &[&iou_in], vec![]);
            let prod = self.mul("decode.iou_prod", &scores, &p_iou);
            scores = self.node("Sqrt", "decode.iou_fused", &[&prod], vec![]);
        }
        if half && !f32_output {
            boxes = self.cast("decode.boxes_f16", &boxes, DataType::Float16);
            scores = self.cast_if(widen_scores, "decode.scores_f16", &scores, DataType::Float16);
        }
        Ok(self.concat("decode.channels", &[&boxes, &scores], 1))
    }

    pub(super) fn topk(&mut self, all: &str, nc: usize, opts: &OnnxOptions, already_f32: bool) {
        let half = self.elem == DataType::Float16;
        let dets = self.transpose("e2e.anchor_major", all, &[0, 2, 1]);
        let dets = self.cast_if(half && !already_f32, "e2e.f32", &dets, DataType::Float);
        let [_, scores]: [String; 2] =
            self.split("e2e.split_anchors", &dets, &[4, nc as i64], 2).try_into().expect("two parts");
        let best = self.node(
            "ReduceMax",
            "e2e.best_score",
            &[&scores],
            attrs([("axes", ints(&[2])), ("keepdims", AttrValue::Int(0))]),
        );
        let max_det = self.i64_const(&[opts.max_det as i64], false);
        let shape = self.node("Shape", "e2e.best_shape", &[&best], vec![]);
        let (one, two) = (self.i64_const(&[1], false), self.i64_const(&[2], false));
        let count = self.node("Slice", "e2e.anchor_count", &[&shape, &one, &two], vec![]);
        let k = self.node("Min", "e2e.k", &[&count, &max_det], vec![]);

        let top = |g: &mut Self, name: &str, x: &str| -> [String; 2] {
            let a = attrs([
                ("axis", AttrValue::Int(-1)),
                ("largest", AttrValue::Int(1)),
                ("sorted", AttrValue::Int(1)),
            ]);
            g.node_n("TopK", name, &[x, &k], a, 2).try_into().expect("values and indices")
        };
        let gather = |g: &mut Self, name: &str, data: &str, idx: &str| -> String {
            let ax = g.i64_const(&[2], false);
            let idx = g.node("Unsqueeze", &format!("{name}.index"), &[idx, &ax], vec![]);
            g.node("GatherND", name, &[data, &idx], attrs([("batch_dims", AttrValue::Int(1))]))
        };
        let [_, anchors] = top(self, "e2e.top_anchors", &best);
        let sel = gather(self, "e2e.selected", &dets, &anchors);
        let [sel_boxes, sel_scores]: [String; 2] =
            self.split("e2e.split_selected", &sel, &[4, nc as i64], 2).try_into().expect("two parts");
        let flat = self.reshape("e2e.pairs", &sel_scores, &[0, -1]);
        let [score, pair] = top(self, "e2e.top_pairs", &flat);
        let ncs = self.i64_const(&[nc as i64], true);
        let slot = self.node("Div", "e2e.pair_anchor", &[&pair, &ncs], vec![]);
        let class = self.node("Mod", "e2e.pair_class", &[&pair, &ncs], vec![]);
        let class = self.cast("e2e.class_f32", &class, DataType::Float);
        let boxes = gather(self, "e2e.boxes", &sel_boxes, &slot);
        let ax = self.i64_const(&[2], false);
        let score = self.node("Unsqueeze", "e2e.score_col", &[&score, &ax], vec![]);
        let class = self.node("Unsqueeze", "e2e.class_col", &[&class, &ax], vec![]);
        self.concat("detections", &[&boxes, &score, &class], 2);
    }
}
