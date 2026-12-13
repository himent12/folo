//! One aligned table for the UI, CSV and Markdown. Stored scores and the server's current
//! per-class evaluation can describe different datasets, especially for imported weights.

use std::collections::{HashMap, HashSet};

use crate::api::{Model, ModelEval, Split};
use crate::screens::models::groups::{eval_set, eval_set_with_report};
use crate::store::Store;

use super::ModelCompareState;
use super::data::same_eval_set_with_evals;
use super::evaluation::Evaluation;

/// A class can be absent in the evaluated split even when it occurs in the dictionary.
#[derive(Debug, PartialEq)]
pub(super) struct ClassRow {
    pub name: String,
    pub cells: Vec<Option<(f32, f32)>>,
}

pub(super) struct Comparison {
    pub saved: Vec<String>,
    pub current: Vec<String>,
    pub comparable: Vec<bool>,
    pub rows: Vec<ClassRow>,
    pub warnings: Vec<&'static str>,
}

fn verified_pair(a: &Evaluation, b: &Evaluation) -> bool {
    let (x, y) = (&a.report, &b.report);
    a.revision.as_deref().is_some_and(|v| !v.trim().is_empty())
        && a.revision == b.revision
        && x.dataset_id.as_deref().is_some_and(|id| !id.trim().is_empty())
        && x.dataset_id == y.dataset_id
        && x.split.is_some()
        && x.split == y.split
        && x.images == y.images
}

fn evaluated_on(e: &ModelEval) -> String {
    let name = e
        .dataset_name
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or(e.dataset_id.as_deref())
        .unwrap_or("Unknown dataset");
    let split = e.split.map_or("unknown split", |s| s.as_str());
    format!("{name} · {split} · {}", crate::ui::plural(e.images as usize, "image"))
}

fn align(models: &[&Model], reports: &[Option<&ModelEval>]) -> (Vec<ClassRow>, bool) {
    let mut ambiguous = false;
    let mut names = Vec::new();
    let mut seen = HashSet::new();
    let mut maps = Vec::new();
    for (m, ev) in models.iter().zip(reports) {
        let mut cells = HashMap::new();
        let mut counts = HashMap::new();
        // Count the whole dictionary. The server omits classes without ground truth.
        for name in &m.classes {
            *counts.entry(name.as_str()).or_insert(0usize) += 1;
        }
        if let Some(ev) = ev {
            for c in &ev.per_class {
                let Some(name) =
                    m.classes.get(c.class as usize).map(String::as_str).filter(|n| !n.trim().is_empty())
                else {
                    ambiguous = true;
                    continue;
                };
                if seen.insert(name) {
                    names.push(name);
                }
                let value = if counts.get(name) == Some(&1) && !cells.contains_key(name) {
                    Some((c.map50_95, c.map50))
                } else {
                    ambiguous = true;
                    None
                };
                cells.insert(name, value);
            }
        }
        maps.push(cells);
    }
    let rows = names
        .into_iter()
        .map(|name| ClassRow {
            name: name.to_string(),
            cells: maps.iter().map(|m| m.get(name).copied().flatten()).collect(),
        })
        .collect();
    (rows, ambiguous)
}

impl Comparison {
    pub fn new(store: &Store, state: &ModelCompareState, models: &[&Model]) -> Self {
        let reads: Vec<_> = models.iter().map(|m| state.reply(&m.id)).collect();
        let evals: Vec<_> = reads.iter().map(|r| r.and_then(|read| read.ready())).collect();
        let mut table = Self::from_evaluations(store, models, &evals);
        for (i, reply) in reads.into_iter().enumerate() {
            if let Some(error) = reply.and_then(|r| r.error()) {
                table.current[i] = match error.code.as_str() {
                    "no_matching_dataset" => "No matching dataset",
                    "model_not_found" => "Model unavailable",
                    _ => "Evaluation failed",
                }
                .into();
            }
        }
        if models.iter().any(|m| state.reply(&m.id).is_some_and(|r| r.error().is_some())) {
            table.warnings.push("Some evaluations are unavailable. Retry a model to fill in its scores.");
        }
        table
    }

    pub fn from_evaluations(store: &Store, models: &[&Model], evals: &[Option<&Evaluation>]) -> Self {
        let reports: Vec<_> = evals.iter().map(|e| e.map(|x| &x.report)).collect();
        let base = evals.first().copied().flatten();
        let comparable: Vec<_> = evals
            .iter()
            .enumerate()
            .map(|(i, e)| i == 0 || base.zip(*e).is_some_and(|(a, b)| verified_pair(a, b)))
            .collect();
        let saved: Vec<_> = models.iter().map(|m| eval_set(store, m)).collect();
        let current = reports.iter().map(|e| e.map_or_else(|| "Evaluating…".into(), evaluated_on)).collect();
        let (rows, ambiguous) = align(models, &reports);
        let mut warnings = Vec::new();
        if saved.iter().any(|s| !s.ranked || s.key != saved[0].key)
            || !same_eval_set_with_evals(store, models, &reports)
        {
            warnings.push("Saved scores may cover different datasets or splits. Compare them with care.");
        }
        if models.iter().zip(&saved).zip(&reports).any(|((m, set), report)| {
            set.ranked && report.is_some() && set.key != eval_set_with_report(store, m, *report).key
        }) {
            warnings.push("A current evaluation differs from the split suggested by the dataset today.");
        }
        if saved.iter().any(|s| s.ranked && s.key.ends_with(":train"))
            || reports.iter().flatten().any(|r| r.split == Some(Split::Train) || r.split_fallback.is_some())
        {
            warnings.push("Training scores measure fit on images the model trained on.");
        }
        if base.is_some() && reports.iter().zip(&comparable).any(|(r, ok)| r.is_some() && !*ok) {
            warnings.push("Per-class differences require the same dataset revision, split and image count.");
        }
        if ambiguous {
            warnings.push("Missing or duplicate class names prevent some AP comparisons.");
        }
        // Runs retain the original dataset name but not the split counts at training time.
        // Current split counts can help choose a pair, never establish historical provenance.
        let saved = saved
            .into_iter()
            .zip(models)
            .map(|(set, m)| {
                if !set.ranked {
                    return set.label;
                }
                let run = m.run_id.as_deref().and_then(|id| store.run(id));
                let name = run.map_or_else(
                    || "Unknown dataset".into(),
                    |r| {
                        r.dataset
                            .as_ref()
                            .map(|ds| ds.name.clone())
                            .unwrap_or_else(|| store.run_dataset_name(r))
                    },
                );
                format!("{name} · split unverified")
            })
            .collect();
        Self { saved, current, comparable, rows, warnings }
    }
}
