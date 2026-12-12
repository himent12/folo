//! Pure data helpers and deterministic RFC 4180 CSV + GFM Markdown exporters for side-by-side
//! model comparison (`Route::ModelCompare`).

use std::collections::HashMap;

use crate::api::{Head, Model, ModelEval};
use crate::arch::ModelArch;
use crate::screens::models::groups::{eval_set, eval_set_with_report, group_models};
use crate::screens::models::{class_name, fmt_pair};
use crate::store::Store;
use crate::ui::push_csv_safe_text;

/// Maximum number of models compared side by side.
pub const MODEL_COMPARE_MAX: usize = 4;

/// `(label, extractor, decimals, highlight_best, directional_delta)` for a summary metric row.
pub(super) type SummaryMetric = (&'static str, fn(&Model) -> Option<f32>, usize, bool, bool);

/// Summary metric rows shared by Model Compare UI, CSV export, and Markdown export.
pub(super) const SUMMARY_METRICS: [SummaryMetric; 5] = [
    ("mAP50-95", |m| m.metrics.as_ref().map(|x| x.map50_95), 3, true, true),
    ("mAP50", |m| m.metrics.as_ref().map(|x| x.map50), 3, true, true),
    ("Precision", |m| m.metrics.as_ref().map(|x| x.precision), 3, false, true),
    ("Recall", |m| m.metrics.as_ref().map(|x| x.recall), 3, false, true),
    (
        "Best F1 conf",
        |m| m.metrics.as_ref().and_then(|x| crate::ui::operating_conf(x.best_f1_conf, x.precision, x.recall)),
        2,
        false,
        false,
    ),
];

/// State owned by `FoloApp` for side-by-side model comparison (`Route::ModelCompare`).
#[derive(Clone, Debug, Default)]
pub struct ModelCompareState {
    /// Ordered model ids being compared (slot 0 is the Baseline).
    pub ids: Vec<String>,
}

/// Picks up to 2 sensible default models to compare.
pub fn default_compare_models(store: &Store, models: &[Model], seed: Option<&str>) -> Vec<String> {
    if models.is_empty() {
        return Vec::new();
    }
    let score = |m: &Model| m.metrics.as_ref().map_or(-1.0_f32, |x| x.map50_95);
    if let Some(first) = seed.and_then(|sid| models.iter().find(|m| m.id == sid)) {
        let first_set = eval_set(store, first).key;
        let mut peers: Vec<&Model> = models.iter().filter(|m| m.id != first.id).collect();
        peers.sort_by(|a, b| {
            (eval_set(store, b).key == first_set)
                .cmp(&(eval_set(store, a).key == first_set))
                .then(score(b).total_cmp(&score(a)))
        });
        let mut out = vec![first.id.clone()];
        if let Some(second) = peers.first() {
            out.push(second.id.clone());
        }
        return out;
    }
    let groups = group_models(store, models, Some(("map", true)));
    if let Some(g) = groups.iter().find(|g| g.set.ranked && g.rows.len() >= 2) {
        return g.rows.iter().take(2).map(|m| m.id.clone()).collect();
    }
    let mut ranked: Vec<&Model> = models.iter().collect();
    ranked.sort_by(|a, b| score(b).total_cmp(&score(a)));
    ranked.into_iter().take(2).map(|m| m.id.clone()).collect()
}

/// Drops deleted or duplicate ids, caps at [`MODEL_COMPARE_MAX`], and backfills up to 2 models.
pub fn reconcile_compare_models(ids: &mut Vec<String>, store: &Store, models: &[Model]) {
    let mut seen = std::collections::HashSet::new();
    ids.retain(|id| models.iter().any(|m| m.id == *id) && seen.insert(id.clone()));
    ids.truncate(MODEL_COMPARE_MAX);
    if ids.len() < 2 && models.len() >= 2 {
        let seed = ids.first().map(String::as_str);
        for candidate in default_compare_models(store, models, seed) {
            if ids.len() >= 2 {
                break;
            }
            if !ids.contains(&candidate) {
                ids.push(candidate);
            }
        }
    }
}

/// Whether all compared models share the same ranked evaluation dataset and split, preferring each
/// loaded [`ModelEval`]'s recorded `dataset_id` + `split` provenance when present.
pub fn same_eval_set_with_evals(store: &Store, models: &[&Model], evals: &[Option<&ModelEval>]) -> bool {
    let Some(first) = models.first() else { return true };
    let base = eval_set_with_report(store, first, evals.first().copied().flatten());
    base.ranked
        && models[1..].iter().enumerate().all(|(i, m)| {
            let set = eval_set_with_report(store, m, evals.get(i + 1).copied().flatten());
            set.ranked && set.key == base.key
        })
}

/// One aligned per-class row across all compared models.
#[derive(Clone, Debug, PartialEq)]
pub struct PerClassDeltaRow {
    pub name: String,
    pub cells: Vec<Option<(f32, f32)>>,
    pub deltas_50_95: Vec<Option<f32>>,
    pub deltas_50: Vec<Option<f32>>,
}

/// Aligns per-class AP metrics across `models` by class name.
pub fn build_per_class_rows(models: &[&Model], evals: &[Option<&ModelEval>]) -> Vec<PerClassDeltaRow> {
    let mut class_order: Vec<String> = Vec::new();
    let mut per_model: Vec<HashMap<String, (f32, f32)>> = Vec::with_capacity(models.len());
    for (m, ev) in models.iter().zip(evals.iter()) {
        let mut map = HashMap::new();
        if let Some(ev) = ev {
            for c in &ev.per_class {
                let name = class_name(&m.classes, c.class as usize);
                if !class_order.contains(&name) {
                    class_order.push(name.clone());
                }
                map.insert(name, (c.map50_95, c.map50));
            }
        }
        per_model.push(map);
    }
    class_order
        .into_iter()
        .map(|name| {
            let cells: Vec<Option<(f32, f32)>> = per_model.iter().map(|m| m.get(&name).copied()).collect();
            let base = cells.first().copied().flatten();
            let deltas = |pick: fn((f32, f32)) -> f32| {
                cells
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (i > 0).then(|| Some(pick((*c)?) - pick(base?))).flatten())
                    .collect()
            };
            PerClassDeltaRow { name, deltas_50_95: deltas(|p| p.0), deltas_50: deltas(|p| p.1), cells }
        })
        .collect()
}

fn fmt_signed(delta: f32, d: usize) -> String {
    if !delta.is_finite() {
        return String::new();
    }
    let eps = if d == 2 { 0.005 } else { 0.0005 };
    if delta.abs() < eps {
        if d == 2 { "0.00".into() } else { "0.000".into() }
    } else if delta > 0.0 {
        format!("+{delta:.d$}")
    } else {
        format!("{delta:.d$}")
    }
}

/// Formats a signed 3-decimal delta (`+0.042`, `-0.018`, `0.000`).
pub fn fmt_signed_delta(delta: f32) -> String {
    fmt_signed(delta, 3)
}

/// Formats a signed 2-decimal delta (`+0.04`, `-0.02`, `0.00`).
pub fn fmt_signed_delta2(delta: f32) -> String {
    fmt_signed(delta, 2)
}

fn fmt_metric_cells(vals: &[Option<f32>], d: usize, missing: &str) -> Vec<String> {
    let base = vals.first().copied().flatten().filter(|x| x.is_finite());
    let mut out = Vec::with_capacity(vals.len() * 2);
    for (i, &v) in vals.iter().enumerate() {
        let v = v.filter(|x| x.is_finite());
        out.push(v.map_or_else(|| missing.into(), |x| format!("{x:.d$}")));
        if i > 0 {
            out.push(v.zip(base).map_or_else(|| missing.into(), |(a, b)| fmt_signed(a - b, d)));
        }
    }
    out
}

fn interleave_blank(vals: impl IntoIterator<Item = String>, gap: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (i, v) in vals.into_iter().enumerate() {
        out.push(v);
        if i > 0 {
            out.push(gap.into());
        }
    }
    out
}

fn compare_header(lead: &[&str], models: &[&Model], delta_sfx: &str) -> Vec<String> {
    let mut hdr: Vec<String> = lead.iter().map(|&s| s.into()).collect();
    for (i, m) in models.iter().enumerate() {
        if i == 0 {
            hdr.push(format!("{} (baseline)", m.name));
        } else {
            hdr.push(m.name.clone());
            hdr.push(format!("{} {delta_sfx}", m.name));
        }
    }
    hdr
}

fn slug_part(raw: &str, max_chars: usize) -> String {
    let (mut slug, mut prev_dash) = (String::new(), false);
    for ch in raw.chars().map(|c| c.to_ascii_lowercase()) {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= max_chars {
            break;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() { "model".into() } else { slug }
}

/// Suggested filename for a model comparison export (`<m0>-vs-<m1>-compare.<ext>`).
pub fn model_compare_filename(models: &[&Model], ext: &str) -> String {
    match models {
        [] => format!("models-compare.{ext}"),
        [a] => format!("{}-compare.{ext}", slug_part(&a.name, 40)),
        [a, b] => format!("{}-vs-{}-compare.{ext}", slug_part(&a.name, 28), slug_part(&b.name, 28)),
        [a, b, rest @ ..] => {
            format!(
                "{}-vs-{}-plus-{}-compare.{ext}",
                slug_part(&a.name, 24),
                slug_part(&b.name, 24),
                rest.len()
            )
        }
    }
}

fn head_label(h: Head) -> &'static str {
    if h == Head::O2o { "end-to-end (o2o)" } else { "NMS (o2m)" }
}

fn csv_row(out: &mut String, cols: &[String], numeric_from: usize) {
    for (i, col) in cols.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if i >= numeric_from { out.push_str(col) } else { push_csv_safe_text(out, col) }
    }
    out.push_str("\r\n");
}

/// Escapes Markdown syntax characters and collapses newlines so arbitrary model, dataset, or class
/// names render literally in GitHub-Flavored Markdown prose and tables.
pub fn escape_md_cell(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\r' | '\n' => out.push(' '),
            '\\' | '|' | '[' | ']' | '(' | ')' | '`' | '*' | '_' | '<' | '>' | '~' | '!' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

fn md_row(out: &mut String, cols: &[String]) {
    out.push('|');
    for col in cols {
        out.push(' ');
        out.push_str(&escape_md_cell(col));
        out.push_str(" |");
    }
    out.push('\n');
}

fn md_table_head(out: &mut String, lead: &str, models: &[&Model]) {
    let hdr = compare_header(&[lead], models, "Δ");
    md_row(out, &hdr);
    out.push('|');
    for i in 0..hdr.len() {
        out.push_str(if i == 0 { " --- |" } else { " ---: |" });
    }
    out.push('\n');
}

fn build_compare_report(
    md: bool,
    models: &[&Model],
    archs: &[ModelArch],
    eval_sets: &[String],
    evals: &[Option<&ModelEval>],
    same_set: bool,
) -> String {
    let mut out = String::new();
    if models.is_empty() {
        return out;
    }
    let (missing, col_count) = if md {
        out.push_str("# Model comparison\n\nComparing ");
        let names: Vec<String> = models
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let esc = escape_md_cell(&m.name);
                if i == 0 { format!("**{esc}** (baseline)") } else { esc }
            })
            .collect();
        out.push_str(&names.join(" vs "));
        out.push('\n');
        if !same_set && models.len() > 1 {
            out.push_str("\n> Note: These models were evaluated on different datasets or unranked splits; compare accuracy metrics with caution.\n");
        }
        out.push_str("\n## Summary metrics\n\n");
        md_table_head(&mut out, "Metric", models);
        ("—", 0)
    } else {
        let header = compare_header(&["section", "metric"], models, "delta vs baseline");
        csv_row(&mut out, &header, usize::MAX);
        ("", header.len())
    };

    let push_text = |out: &mut String, metric: &str, vals: Vec<String>| {
        let mut row: Vec<String> =
            if md { vec![metric.into()] } else { vec!["summary".into(), metric.into()] };
        row.extend(interleave_blank(vals, missing));
        if md { md_row(out, &row) } else { csv_row(out, &row, usize::MAX) }
    };
    let push_metric = |out: &mut String, section: &str, metric: &str, vals: Vec<Option<f32>>, d: usize| {
        let mut row: Vec<String> = if md { vec![metric.into()] } else { vec![section.into(), metric.into()] };
        row.extend(fmt_metric_cells(&vals, d, missing));
        if md { md_row(out, &row) } else { csv_row(out, &row, 2) }
    };

    for (label, vals) in [
        ("Architecture", archs.iter().map(|a| a.as_str().into()).collect()),
        ("Family", archs.iter().map(|a| a.family.label().into()).collect()),
        ("Evaluation set", eval_sets.to_vec()),
    ] {
        push_text(&mut out, label, vals);
    }
    if !md && !same_set && models.len() > 1 {
        let mut caveat = vec![
            "summary".into(),
            "Evaluation caveat".into(),
            "Models were evaluated on different datasets or unranked splits; compare deltas with caution."
                .into(),
        ];
        caveat.resize(col_count, String::new());
        csv_row(&mut out, &caveat, usize::MAX);
    }
    type SpecRow = (&'static str, &'static str, fn(&Model) -> String, fn(&Model) -> String);
    let specs: [SpecRow; 5] = [
        ("Input size", "Input size (px)", |m| format!("{} px", m.imgsz), |m| m.imgsz.to_string()),
        ("Head", "Head", |m| head_label(m.head).into(), |m| head_label(m.head).into()),
        ("Parameters", "Parameters", |m| fmt_pair(crate::ui::count_si(m.params)), |m| m.params.to_string()),
        ("Compute", "GFLOPs", |m| format!("{:.1} GFLOPs", m.flops_g), |m| format!("{:.2}", m.flops_g)),
        ("File size", "File size (bytes)", |m| fmt_pair(crate::ui::bytes(m.bytes)), |m| m.bytes.to_string()),
    ];
    for (md_lbl, csv_lbl, md_f, csv_f) in specs {
        let (lbl, f) = if md { (md_lbl, md_f) } else { (csv_lbl, csv_f) };
        push_text(&mut out, lbl, models.iter().map(|m| f(m)).collect());
    }
    for (label, extract, d, _, _) in SUMMARY_METRICS {
        push_metric(&mut out, "summary", label, models.iter().map(|m| extract(m)).collect(), d);
    }
    let per_class = build_per_class_rows(models, evals);
    if !per_class.is_empty() {
        for (section, heading, pick) in [
            (
                "per_class_ap50_95",
                "\n## Per-class AP50-95\n\n",
                (|p: (f32, f32)| p.0) as fn((f32, f32)) -> f32,
            ),
            ("per_class_ap50", "\n## Per-class AP50\n\n", |p| p.1),
        ] {
            if md {
                out.push_str(heading);
                md_table_head(&mut out, "Class", models);
            }
            for row in &per_class {
                push_metric(&mut out, section, &row.name, row.cells.iter().map(|c| c.map(pick)).collect(), 3);
            }
        }
    }
    out
}

/// Builds an RFC 4180 CRLF CSV comparing `models` side by side (summary metrics + per-class AP
/// deltas vs baseline slot 0). Every row has identical column count and formula-injection protection.
pub fn build_model_compare_csv(
    models: &[&Model],
    archs: &[ModelArch],
    eval_sets: &[String],
    evals: &[Option<&ModelEval>],
    same_set: bool,
) -> String {
    build_compare_report(false, models, archs, eval_sets, evals, same_set)
}

/// Builds a GitHub-Flavored Markdown comparison report (summary metrics table + per-class AP50-95
/// and AP50 delta tables vs baseline slot 0).
pub fn build_model_compare_markdown(
    models: &[&Model],
    archs: &[ModelArch],
    eval_sets: &[String],
    evals: &[Option<&ModelEval>],
    same_set: bool,
) -> String {
    build_compare_report(true, models, archs, eval_sets, evals, same_set)
}
