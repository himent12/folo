//! Playground Model A/B Visual Compare: state, default Model B selection, delta summaries,
//! and structured JSON export payloads.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use folo_ui::{Bounds, Pixels};

use super::box_class_name;
use crate::api::{Model, PredictResponse, ScoredBox, Timing};
use crate::store::Load;

/// Active inspection tab in the Playground side rail while Compare A/B is enabled.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CompareSideTab {
    #[default]
    Summary,
    ModelA,
    ModelB,
}

/// Per-class presence bucket in Compare A/B when both models have fresh predictions.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareClassStatus {
    Both,
    OnlyA,
    OnlyB,
}

impl CompareClassStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Both => "Both",
            Self::OnlyA => "Only A",
            Self::OnlyB => "Only B",
        }
    }
}

/// Filter over the Compare A/B per-class diff table (`All`, `Both`, `Only A`, `Only B`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CompareClassFilter {
    #[default]
    All,
    Both,
    OnlyA,
    OnlyB,
}

/// Completed prediction request parameters so stale cached results are never reused or exported.
#[derive(Clone, Debug, PartialEq)]
pub struct PlayPredMeta {
    pub image_gen: u64,
    pub model_id: String,
    pub iou_bits: u32,
    pub target: Option<crate::local::Target>,
    pub floor: f32,
    pub per_class_conf: BTreeMap<u32, f32>,
}

impl PlayPredMeta {
    /// True when this completed prediction is still valid for the current Playground parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn matches_current(
        &self,
        image_gen: u64,
        model_id: &str,
        iou: f32,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        e2e: bool,
    ) -> bool {
        self.image_gen == image_gen
            && self.model_id == model_id
            && self.target == target
            && (e2e || self.iou_bits == iou.to_bits())
            && super::thresholds::thresholds_match(&self.per_class_conf, self.floor, conf, per_class)
    }
}

/// All Model B and comparison state held by `FoloApp` for Playground A/B compare.
pub struct PlayCompareState {
    pub enabled: bool,
    pub pred_a_meta: Option<PlayPredMeta>,
    pub model_b: Option<String>,
    pub model_b_run: Option<String>,
    pub model_b_gone: Option<String>,
    pub pred_b: Load<PredictResponse>,
    pub pred_b_pending: bool,
    pub pred_b_dim: bool,
    pub pred_b_for: Option<(u64, String)>,
    pub pred_b_meta: Option<PlayPredMeta>,
    pub pred_b_seq: u64,
    pub fetched_floor_b: f32,
    pub fetched_per_class_b: BTreeMap<u32, f32>,
    pub line_b: Arc<AtomicU64>,
    pub side_tab: CompareSideTab,
    pub class_filter: CompareClassFilter,
    pub hover_b: Option<usize>,
    pub hover_b_from_stage: bool,
    pub view_b: Rc<Cell<Option<Bounds<Pixels>>>>,
}

impl Default for PlayCompareState {
    fn default() -> Self {
        Self {
            enabled: false,
            pred_a_meta: None,
            model_b: None,
            model_b_run: None,
            model_b_gone: None,
            pred_b: Load::Idle,
            pred_b_pending: false,
            pred_b_dim: false,
            pred_b_for: None,
            pred_b_meta: None,
            pred_b_seq: 0,
            fetched_floor_b: 0.05,
            fetched_per_class_b: BTreeMap::new(),
            line_b: Arc::new(AtomicU64::new(0)),
            side_tab: CompareSideTab::Summary,
            class_filter: CompareClassFilter::All,
            hover_b: None,
            hover_b_from_stage: false,
            view_b: Rc::new(Cell::new(None)),
        }
    }
}

impl PlayCompareState {
    /// Resets transient prediction and hover state when switching backend sources.
    pub fn reset_for_backend(&mut self) {
        let (pred_b_seq, line_b, view_b) =
            (self.pred_b_seq + 1, Arc::clone(&self.line_b), Rc::clone(&self.view_b));
        let _ = crate::local::Ticket::take(&line_b);
        *self = Self { pred_b_seq, line_b, view_b, ..Self::default() };
    }

    pub fn clear_hover(&mut self) {
        (self.hover_b, self.hover_b_from_stage) = (None, false);
    }
}

/// Per-class detection comparison row matched by class name.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct CompareClassRow {
    pub name: String,
    #[serde(skip)]
    pub color_class: u32,
    pub count_a: Option<usize>,
    pub count_b: Option<usize>,
    pub delta: Option<isize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<CompareClassStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_score_a: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_score_b: Option<f32>,
}

/// Concise A vs B comparison summary: counts, latencies, speedup, and shared/unique classes.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct CompareSummary {
    pub count_a: Option<usize>,
    pub count_b: Option<usize>,
    pub count_delta: Option<isize>,
    pub latency_a_ms: Option<f64>,
    pub latency_b_ms: Option<f64>,
    pub latency_delta_ms: Option<f64>,
    pub cold_a: Option<bool>,
    pub cold_b: Option<bool>,
    pub speedup_ratio: Option<f64>,
    pub shared_classes: Vec<String>,
    pub only_a_classes: Vec<String>,
    pub only_b_classes: Vec<String>,
    pub classes: Vec<CompareClassRow>,
}

impl CompareSummary {
    /// Returns class rows matching `filter`.
    pub fn filtered_classes(&self, filter: CompareClassFilter) -> Vec<&CompareClassRow> {
        let want = match filter {
            CompareClassFilter::All => return self.classes.iter().collect(),
            CompareClassFilter::Both => CompareClassStatus::Both,
            CompareClassFilter::OnlyA => CompareClassStatus::OnlyA,
            CompareClassFilter::OnlyB => CompareClassStatus::OnlyB,
        };
        self.classes.iter().filter(|r| r.status == Some(want)).collect()
    }
}

/// Picks a sensible default Model B for `model_a`: prefers another model with the same class
/// list, then any other distinct model, falling back to `model_a` in single-model workspaces.
pub fn pick_default_model_b<'a>(model_a: Option<&Model>, models: &'a [Model]) -> Option<&'a Model> {
    let Some(a) = model_a else { return models.get(1).or_else(|| models.first()) };
    models
        .iter()
        .find(|m| m.id != a.id && m.classes == a.classes)
        .or_else(|| models.iter().find(|m| m.id != a.id))
        .or_else(|| models.iter().find(|m| m.id == a.id))
        .or_else(|| models.first())
}

/// Summarizes detection count delta, latency A vs B, and shared/unique class breakdowns.
pub fn summarize_comparison(
    boxes_a: Option<&[&ScoredBox]>,
    boxes_b: Option<&[&ScoredBox]>,
    pred_a: Option<&PredictResponse>,
    pred_b: Option<&PredictResponse>,
) -> CompareSummary {
    let (has_a, has_b) = (pred_a.is_some() && boxes_a.is_some(), pred_b.is_some() && boxes_b.is_some());
    #[derive(Default)]
    struct SideAcc {
        count: usize,
        sum: f64,
        fin: usize,
    }
    let mut by_name: BTreeMap<String, (u32, [SideAcc; 2])> = BTreeMap::new();
    for (side, boxes) in [(0, boxes_a.filter(|_| has_a)), (1, boxes_b.filter(|_| has_b))] {
        for b in boxes.into_iter().flatten() {
            let acc = &mut by_name
                .entry(box_class_name(b).into_owned())
                .or_insert_with(|| (b.class, Default::default()))
                .1[side];
            acc.count += 1;
            if b.score.is_finite() {
                acc.sum += f64::from(b.score);
                acc.fin += 1;
            }
        }
    }

    let (mut shared_classes, mut only_a_classes, mut only_b_classes) = (Vec::new(), Vec::new(), Vec::new());
    let mut classes: Vec<CompareClassRow> = by_name
        .into_iter()
        .map(|(name, (color_class, [a, b]))| {
            let status = (has_a && has_b)
                .then(|| match (a.count > 0, b.count > 0) {
                    (true, true) => {
                        shared_classes.push(name.clone());
                        Some(CompareClassStatus::Both)
                    }
                    (true, false) => {
                        only_a_classes.push(name.clone());
                        Some(CompareClassStatus::OnlyA)
                    }
                    (false, true) => {
                        only_b_classes.push(name.clone());
                        Some(CompareClassStatus::OnlyB)
                    }
                    (false, false) => None,
                })
                .flatten();
            CompareClassRow {
                name,
                color_class,
                count_a: has_a.then_some(a.count),
                count_b: has_b.then_some(b.count),
                delta: (has_a && has_b).then_some(b.count as isize - a.count as isize),
                status,
                mean_score_a: (has_a && a.fin > 0).then(|| (a.sum / a.fin as f64) as f32),
                mean_score_b: (has_b && b.fin > 0).then(|| (b.sum / b.fin as f64) as f32),
            }
        })
        .collect();
    classes.sort_by(|x, y| {
        y.delta
            .map_or(-1, isize::abs)
            .cmp(&x.delta.map_or(-1, isize::abs))
            .then_with(|| {
                (y.count_a.unwrap_or(0) + y.count_b.unwrap_or(0))
                    .cmp(&(x.count_a.unwrap_or(0) + x.count_b.unwrap_or(0)))
            })
            .then_with(|| x.name.cmp(&y.name))
    });

    let (count_a, count_b) = (
        boxes_a.filter(|_| has_a).map(<[&ScoredBox]>::len),
        boxes_b.filter(|_| has_b).map(<[&ScoredBox]>::len),
    );
    let latency_a_ms = pred_a.map(|p| p.timing.total_ms).filter(|v| v.is_finite());
    let latency_b_ms = pred_b.map(|p| p.timing.total_ms).filter(|v| v.is_finite());
    let (cold_a, cold_b) = (pred_a.map(|p| p.cold), pred_b.map(|p| p.cold));
    let any_cold = cold_a.unwrap_or(false) || cold_b.unwrap_or(false);
    CompareSummary {
        count_a,
        count_b,
        count_delta: count_a.zip(count_b).map(|(a, b)| b as isize - a as isize),
        latency_a_ms,
        latency_b_ms,
        latency_delta_ms: latency_a_ms.zip(latency_b_ms).map(|(a, b)| b - a),
        cold_a,
        cold_b,
        speedup_ratio: (!any_cold)
            .then(|| latency_a_ms.zip(latency_b_ms).filter(|&(a, b)| a > 0.0 && b > 0.0).map(|(a, b)| a / b))
            .flatten(),
        shared_classes,
        only_a_classes,
        only_b_classes,
        classes,
    }
}

/// Formats a signed integer delta (`+3`, `-2`, `0`, or `—` when unavailable).
pub fn format_signed_delta(delta: Option<isize>) -> String {
    match delta {
        None => "—".into(),
        Some(d) if d > 0 => format!("+{d}"),
        Some(d) => d.to_string(),
    }
}

/// Formats latency comparison between Model A and Model B.
pub fn format_latency_comparison(summary: &CompareSummary) -> String {
    let Some(delta) = summary.latency_delta_ms else { return "—".into() };
    match (summary.cold_a.unwrap_or(false), summary.cold_b.unwrap_or(false)) {
        (true, true) => return "Warm-up (A & B)".into(),
        (true, false) => return "Warm-up (A)".into(),
        (false, true) => return "Warm-up (B)".into(),
        (false, false) => {}
    }
    if delta.abs() < 0.05 {
        return "Same latency".into();
    }
    let diff = format!("{}{:.1} ms", if delta > 0.0 { "+" } else { "-" }, delta.abs());
    match summary.speedup_ratio {
        Some(r) if r >= 1.15 => format!("{diff} · B {r:.1}× faster"),
        Some(r) if r <= 1.0 / 1.15 => format!("{diff} · A {:.1}× faster", 1.0 / r),
        _ => diff,
    }
}

/// Two-line Compare PNG pane caption: model identity (`title`) and count/timing (`meta`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComparePaneCaption {
    pub title: String,
    pub meta: String,
}

impl ComparePaneCaption {
    /// Formats as a single-line caption when header width permits.
    pub fn single_line(&self) -> String {
        format!("{} · {}", self.title, self.meta)
    }
}

/// Structured title and metric caption lines for Compare PNG export headers.
pub fn compare_pane_caption_parts(
    side: &str,
    model_name: &str,
    count: Option<usize>,
    total_ms: Option<f64>,
    cold: bool,
) -> ComparePaneCaption {
    let meta = match count {
        None => "unavailable".into(),
        Some(n) => {
            let det = if n == 1 { "1 box".into() } else { format!("{n} boxes") };
            match total_ms.filter(|ms| ms.is_finite()) {
                Some(ms) if cold => format!("{det} · {ms:.1} ms (cold)"),
                Some(ms) => format!("{det} · {ms:.1} ms"),
                None => det,
            }
        }
    };
    ComparePaneCaption { title: format!("{side} · {model_name}"), meta }
}

/// Side payload for structured Compare JSON export.
pub struct CompareSideExport<'a> {
    pub model: &'a str,
    pub model_id: &'a str,
    pub iou: Option<f32>,
    pub per_class_conf: Option<&'a BTreeMap<u32, f32>>,
    pub pred: &'a PredictResponse,
    pub boxes: &'a [&'a ScoredBox],
}

/// Formats Compare A/B predictions and delta summary as pretty-printed JSON.
#[allow(clippy::too_many_arguments)]
pub fn compare_detections_json(
    image: &str,
    image_size: (u32, u32),
    conf: f32,
    per_class_conf: Option<&BTreeMap<u32, f32>>,
    iou: Option<f32>,
    class_filter: Option<u32>,
    summary: &CompareSummary,
    a: Option<&CompareSideExport<'_>>,
    b: Option<&CompareSideExport<'_>>,
) -> anyhow::Result<String> {
    #[derive(serde::Serialize)]
    struct ImageDims {
        width: u32,
        height: u32,
    }
    #[derive(serde::Serialize)]
    struct ClassDiffCounts {
        both: usize,
        only_a: usize,
        only_b: usize,
    }
    #[derive(serde::Serialize)]
    struct SummaryExport<'a> {
        #[serde(flatten)]
        summary: &'a CompareSummary,
        #[serde(skip_serializing_if = "Option::is_none")]
        class_diff: Option<ClassDiffCounts>,
    }
    #[derive(serde::Serialize)]
    struct SideJson<'a> {
        model: &'a str,
        model_id: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        iou: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        per_class_conf: Option<&'a BTreeMap<u32, f32>>,
        device: &'a str,
        cold: bool,
        timing: &'a Timing,
        detections: &'a [&'a ScoredBox],
    }
    #[derive(serde::Serialize)]
    struct CompareExport<'a> {
        mode: &'static str,
        image: &'a str,
        image_size: ImageDims,
        conf: f32,
        #[serde(skip_serializing_if = "Option::is_none")]
        per_class_conf: Option<&'a BTreeMap<u32, f32>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        iou: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        class_filter: Option<u32>,
        comparison: SummaryExport<'a>,
        a: Option<SideJson<'a>>,
        b: Option<SideJson<'a>>,
    }
    fn to_side<'a>(s: &CompareSideExport<'a>) -> SideJson<'a> {
        SideJson {
            model: s.model,
            model_id: s.model_id,
            iou: s.iou,
            per_class_conf: s.per_class_conf.filter(|m| !m.is_empty()),
            device: &s.pred.device,
            cold: s.pred.cold,
            timing: &s.pred.timing,
            detections: s.boxes,
        }
    }

    Ok(serde_json::to_string_pretty(&CompareExport {
        mode: "compare",
        image,
        image_size: ImageDims { width: image_size.0, height: image_size.1 },
        conf,
        per_class_conf: per_class_conf.filter(|m| !m.is_empty()),
        iou,
        class_filter,
        comparison: SummaryExport {
            summary,
            class_diff: (summary.count_a.is_some() && summary.count_b.is_some()).then_some(ClassDiffCounts {
                both: summary.shared_classes.len(),
                only_a: summary.only_a_classes.len(),
                only_b: summary.only_b_classes.len(),
            }),
        },
        a: a.map(to_side),
        b: b.map(to_side),
    })?)
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{fake_pred, open_compare_sample, sbox};
    use super::*;
    use crate::api::Backend;
    use crate::app::tests::drive;

    fn fake_model(id: &str, name: &str, classes: &[&str]) -> Model {
        let mut m = crate::api::mock::MockBackend::new(4200, true).models().unwrap().remove(0);
        (m.id, m.name) = (id.into(), name.into());
        m.classes = classes.iter().map(|s| (*s).into()).collect();
        m
    }

    #[allow(clippy::too_many_arguments)]
    fn export_json(
        img: &str,
        iou: Option<f32>,
        iou_a: Option<f32>,
        iou_b: Option<f32>,
        s: &CompareSummary,
        pa: &PredictResponse,
        ra: &[&ScoredBox],
        pb: &PredictResponse,
        rb: &[&ScoredBox],
    ) -> serde_json::Value {
        let mk = |model, model_id, iou, pred, boxes| CompareSideExport {
            model,
            model_id,
            iou,
            per_class_conf: None,
            pred,
            boxes,
        };
        let (sa, sb) = (mk("shapes-n", "m_a", iou_a, pa, ra), mk("shapes-s", "m_b", iou_b, pb, rb));
        serde_json::from_str(
            &compare_detections_json(img, (640, 480), 0.25, None, iou, None, s, Some(&sa), Some(&sb))
                .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn default_model_b_summary_class_diff_cold_start_and_json_export() {
        let (a, b, c) = (
            fake_model("m_a", "shapes-n", &["circle", "square"]),
            fake_model("m_b", "coco-n", &["person"]),
            fake_model("m_c", "shapes-s", &["circle", "square"]),
        );
        assert_eq!(
            pick_default_model_b(Some(&a), &[a.clone(), b.clone(), c]).map(|m| m.id.as_str()),
            Some("m_c")
        );
        assert_eq!(pick_default_model_b(Some(&a), &[a.clone(), b]).map(|m| m.id.as_str()), Some("m_b"));
        assert_eq!(
            pick_default_model_b(Some(&a), std::slice::from_ref(&a)).map(|m| m.id.as_str()),
            Some("m_a")
        );

        let ba = vec![sbox(0, "circle", 0.90), sbox(1, "square", 0.80)];
        let bb = vec![sbox(0, "circle", 0.95), sbox(0, "circle", 0.85), sbox(2, "triangle", 0.70)];
        let (pa, pb) = (fake_pred("m_a", 20.0, ba.clone()), fake_pred("m_b", 10.0, bb.clone()));
        let (ra, rb): (Vec<_>, Vec<_>) = (ba.iter().collect(), bb.iter().collect());
        let s = summarize_comparison(Some(&ra), Some(&rb), Some(&pa), Some(&pb));
        assert_eq!((s.count_a, s.count_b, s.count_delta), (Some(2), Some(3), Some(1)));
        assert_eq!(
            (format_signed_delta(s.count_delta).as_str(), format_latency_comparison(&s).as_str()),
            ("+1", "-10.0 ms · B 2.0× faster")
        );
        assert_eq!(
            (&s.shared_classes, &s.only_a_classes, &s.only_b_classes),
            (&vec!["circle".into()], &vec!["square".into()], &vec!["triangle".into()])
        );
        assert_eq!(s.filtered_classes(CompareClassFilter::All).len(), 3);
        for (f, name, st) in [
            (CompareClassFilter::Both, "circle", CompareClassStatus::Both),
            (CompareClassFilter::OnlyA, "square", CompareClassStatus::OnlyA),
            (CompareClassFilter::OnlyB, "triangle", CompareClassStatus::OnlyB),
        ] {
            let rows = s.filtered_classes(f);
            assert!(rows.len() == 1 && rows[0].name == name && rows[0].status == Some(st));
        }
        let both = s.filtered_classes(CompareClassFilter::Both)[0];
        assert!(
            (both.mean_score_a.unwrap() - 0.90).abs() < 1e-4
                && (both.mean_score_b.unwrap() - 0.90).abs() < 1e-4
        );

        let p = summarize_comparison(Some(&ra), None, Some(&pa), None);
        assert_eq!((p.count_a, p.count_b, p.count_delta), (Some(2), None, None));
        assert_eq!(
            (
                format_signed_delta(p.count_delta).as_str(),
                format_latency_comparison(&p).as_str(),
                p.shared_classes.is_empty()
            ),
            ("—", "—", true)
        );

        let v = export_json("shapes / val_001.png", Some(0.7), Some(0.7), None, &s, &pa, &ra, &pb, &rb);
        assert!(
            v["mode"] == "compare"
                && v["comparison"]["count_delta"] == 1
                && v["comparison"]["shared_classes"][0] == "circle"
                && v["comparison"]["only_b_classes"][0] == "triangle"
                && v["comparison"]["class_diff"]["both"] == 1
                && v["comparison"]["class_diff"]["only_a"] == 1
                && v["comparison"]["class_diff"]["only_b"] == 1
                && v["a"]["model"] == "shapes-n"
                && v["a"]["cold"] == false
                && v["a"].get("iou").is_some()
                && v["b"]["model"] == "shapes-s"
                && v["b"]["cold"] == false
                && v["b"].get("iou").is_none()
        );
        let rows = v["comparison"]["classes"].as_array().unwrap();
        for (name, st) in [("circle", "both"), ("square", "only_a"), ("triangle", "only_b")] {
            assert!(rows.iter().any(|r| r["name"] == name && r["status"] == st));
        }

        let (mut pa_c, mut pb_c) = (fake_pred("m_a", 2.0, ba.clone()), fake_pred("m_b", 0.1, bb.clone()));
        for (ca, cb, want) in
            [(true, false, "Warm-up (A)"), (true, true, "Warm-up (A & B)"), (false, true, "Warm-up (B)")]
        {
            (pa_c.cold, pb_c.cold) = (ca, cb);
            let sc = summarize_comparison(Some(&ra), Some(&rb), Some(&pa_c), Some(&pb_c));
            assert_eq!(
                (sc.cold_a, sc.cold_b, sc.speedup_ratio, format_latency_comparison(&sc).as_str()),
                (Some(ca), Some(cb), None, want)
            );
        }
        pa_c.cold = true;
        pb_c.cold = false;
        let sc = summarize_comparison(Some(&ra), Some(&rb), Some(&pa_c), Some(&pb_c));
        let cap = compare_pane_caption_parts("A", "shapes-n", Some(1), Some(2.0), true);
        assert_eq!((cap.title.as_str(), cap.meta.as_str()), ("A · shapes-n", "1 box · 2.0 ms (cold)"));
        let vc = export_json("val_001.png", None, None, None, &sc, &pa_c, &ra, &pb_c, &rb);
        assert!(
            vc["comparison"]["cold_a"] == true
                && vc["comparison"]["cold_b"] == false
                && vc["comparison"]["speedup_ratio"].is_null()
                && vc["a"]["cold"] == true
                && vc["b"]["cold"] == false
        );
    }

    #[test]
    fn playground_compare_renders_class_diff_filters_exports_and_ignores_stale_side() {
        let (mut app, window) = open_compare_sample(true);
        let dir = folo_test_support::TestDir::new("desktop-play-cmp-diff-ui");
        drive(&mut app, window, |this, _, cx| {
            let mid_a = this.play_shown_model().map(|m| m.id.clone()).unwrap_or_else(|| "m_a".into());
            let mid_b = this.play_shown_model_b().map(|m| m.id.clone()).unwrap_or_else(|| "m_b".into());
            this.play_pred =
                Load::Ready(fake_pred(&mid_a, 11.0, vec![sbox(0, "circle", 0.91), sbox(1, "square", 0.82)]));
            this.play_compare.pred_b =
                Load::Ready(fake_pred(&mid_b, 8.5, vec![sbox(0, "circle", 0.94), sbox(2, "triangle", 0.77)]));
            cx.notify();
        });
        app.frame(window.into());
        drive(&mut app, window, |this, _, _| {
            let keys: Vec<String> = this.focus.borrow().keys().map(|k| k.to_string()).collect();
            for expected in [
                "play-cmp-cls-all",
                "play-cmp-cls-both",
                "play-cmp-cls-a",
                "play-cmp-cls-b",
                "play-export-json",
                "play-copy-json",
            ] {
                assert!(keys.iter().any(|k| k == expected), "missing {expected} in {keys:?}");
            }
        });
        let out = dir.path().join("compare-ab.json");
        app.platform().answer_prompts(Some(vec![out.clone()]));
        drive(&mut app, window, |this, _, cx| this.export_play_json(cx));
        app.run_until_idle();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert!(
            v["mode"] == "compare"
                && v["comparison"]["class_diff"]["both"] == 1
                && v["comparison"]["class_diff"]["only_a"] == 1
                && v["comparison"]["class_diff"]["only_b"] == 1
        );
        drive(&mut app, window, |this, _, _| {
            assert!(this.toasts.iter().any(|t| t.title == "Exported A/B compare JSON"))
        });

        let (mut app2, window2) = open_compare_sample(false);
        drive(&mut app2, window2, |this, _, cx| {
            let (mid_a, mid_b) =
                (this.play_model.clone().unwrap(), this.play_compare.model_b.clone().unwrap());
            let image_gen = this.play_compare.pred_a_meta.as_ref().expect("pred_a_meta").image_gen;
            let (iou_bits, floor) =
                (this.play_iou.to_bits(), this.play_conf.min(crate::app::PLAY_CONF_FLOOR));
            let mk_meta = |model_id, target| {
                Some(PlayPredMeta {
                    image_gen,
                    model_id,
                    iou_bits,
                    target,
                    floor,
                    per_class_conf: BTreeMap::new(),
                })
            };
            (this.play_pred_pending, this.play_compare.pred_b_pending) = (false, false);
            this.play_pred = Load::Ready(fake_pred(&mid_a, 9.0, vec![sbox(0, "circle", 0.91)]));
            this.play_compare.pred_a_meta = mk_meta(mid_a, this.play_target);
            let stale = Some(crate::local::Target::Cpu);
            assert_ne!(stale, this.play_target);
            this.play_compare.pred_b = Load::Ready(fake_pred(&mid_b, 12.0, vec![sbox(1, "square", 0.88)]));
            this.play_compare.pred_b_meta = mk_meta(mid_b, stale);
            this.focus.borrow_mut().clear();
            cx.notify();
        });
        app2.frame(window2.into());
        drive(&mut app2, window2, |this, _, _| {
            assert!(this.pred_a_is_fresh() && !this.pred_b_is_fresh());
            assert!(!this.focus.borrow().keys().any(|k| k.as_ref() == "play-cmp-cls-both"));
        });
    }
}
