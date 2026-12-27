//! The human output of `folo label` (stdout, or stderr with `--json`).

use folo_api::{LabelJobStatus, LabelOutcome};
use folo_mcp::types::{
    LabelAgentsResult, LabelImageSummary, LabelImagesAddedResult, LabelJobSummary, LabelStatusResult,
    ReviewLabelImagesResult,
};

use crate::output::Out;

pub(super) fn status_name(s: LabelJobStatus) -> &'static str {
    match s {
        LabelJobStatus::Idle => "idle",
        LabelJobStatus::Running => "running",
        LabelJobStatus::Stopping => "stopping",
    }
}

/// Print the installed agent and its model defaults or an installation hint.
#[allow(clippy::too_many_arguments)]
pub(crate) fn print_agent_row(
    id: &str,
    available: bool,
    version: Option<&str>,
    default_model: Option<&str>,
    default_effort: &str,
    models: &[&str],
    hint: Option<&str>,
    out: Out,
) {
    if available {
        let (ver, model) = (version.unwrap_or("installed"), default_model.unwrap_or("its own"));
        out.human(format!(
            "{id:<12} {ver} (default {model} at {default_effort} effort; models: {})",
            models.join(", ")
        ));
    } else {
        let hint = hint.map(|h| format!(": {h}")).unwrap_or_default();
        out.human(format!("{id:<12} not installed{hint}"));
    }
}

pub(super) fn agents(r: &LabelAgentsResult, out: Out) {
    for a in &r.agents {
        let models: Vec<&str> = a.models.iter().map(String::as_str).collect();
        print_agent_row(
            a.id.as_str(),
            a.available,
            a.version.as_deref(),
            a.default_model.as_deref(),
            a.default_effort.as_str(),
            &models,
            a.hint.as_deref(),
            out,
        );
    }
}

pub(super) fn jobs(jobs: &[LabelJobSummary], out: Out) {
    if jobs.is_empty() {
        out.human("no labeling jobs; `folo label create` makes one");
        return;
    }
    out.human(format!("{:<10} {:<8} {:>7} {:>7} {:>6}  name", "id", "status", "images", "labeled", "failed"));
    for j in jobs {
        let (st, c) = (status_name(j.status), &j.counts);
        out.human(format!(
            "{:<10} {st:<8} {:>7} {:>7} {:>6}  {}",
            j.id, c.images, c.labeled, c.failed, j.name
        ));
    }
}

pub(super) fn added(r: &LabelImagesAddedResult, out: Out) {
    out.human(format!(
        "{}: added {} images ({} skipped); the job has {}",
        r.job_id, r.added, r.skipped, r.images
    ));
    for s in &r.skipped_first {
        out.human(format!("  skipped {}: {}", s.file, s.reason));
    }
}

pub(super) fn started(r: &folo_api::LabelJob, out: Out) {
    match &r.run {
        Some(run) => {
            let (ag, m, eff) = (
                run.agent.display_name(),
                run.model.as_deref().unwrap_or("its default model"),
                run.effort.as_str(),
            );
            out.human(format!("{}: {ag} ({m}, {eff} effort) labels {} images", r.id, run.total));
        }
        None => out.human(format!("{}: {}", r.id, status_name(r.status))),
    }
}

pub(super) fn status(r: &LabelStatusResult, out: Out) {
    let (c, st, rev) = (&r.counts, status_name(r.status), r.reviewed.map_or("?".into(), |n| n.to_string()));
    out.human(format!(
        "{} ({}) {st}: {} images, {} labeled ({rev} reviewed), {} pending, {} failed, {} boxes",
        r.id, r.name, c.images, c.labeled, c.pending, c.failed, c.boxes
    ));
    out.human(format!("classes: {}", r.classes.join(", ")));
    if let Some(run) = &r.run {
        let outcome = match run.outcome {
            None => "running",
            Some(LabelOutcome::Completed) => "completed",
            Some(LabelOutcome::Stopped) => "stopped",
            Some(LabelOutcome::Failed) => "failed (see the log)",
        };
        let (ag, m) = (run.agent.display_name(), run.model.as_deref().unwrap_or("default model"));
        out.human(format!(
            "last run: {ag} ({m}), {}/{} labeled, {} failed, {outcome}",
            run.done, run.total, run.failed
        ));
    }
    let u = &r.usage;
    let cost = u.cost_usd.map(|c| format!(", ${c:.3} reported")).unwrap_or_default();
    out.human(format!(
        "tokens: {} in ({} cached), {} out over {} calls{cost}",
        u.input_tokens, u.cached_input_tokens, u.output_tokens, u.calls
    ));
    if let Some(d) = &r.dataset_id {
        out.human(format!("dataset: {d}"));
    }
    for l in r.log.iter().flatten() {
        out.human(format!("  {l}"));
    }
}

pub(super) fn images(items: &[LabelImageSummary], total: u64, offset: u64, out: Out) {
    out.human(format!("{:<6} {:<9} {:>5} {:<7} {:<8} file", "id", "status", "boxes", "source", "reviewed"));
    for i in items {
        let src = match i.source {
            Some(folo_api::LabelSource::Agent) => "agent",
            Some(folo_api::LabelSource::Manual) => "manual",
            Some(folo_api::LabelSource::Model) => "model",
            None => "-",
        };
        let rev = if i.reviewed { "yes" } else { "no" };
        let err = i.error.as_deref().map(|e| format!("  ({e})")).unwrap_or_default();
        out.human(format!(
            "{:<6} {:<9} {:>5} {src:<7} {rev:<8} {}{err}",
            i.id,
            i.status.as_str(),
            i.num_boxes,
            i.file
        ));
        if let (Some(boxes), Some([w, h])) = (&i.boxes, i.size) {
            out.human(format!("         {w}x{h} px view, revision {}", i.revision.as_deref().unwrap_or("-")));
            for (n, b) in boxes.iter().enumerate() {
                out.human(format!("         {} class {} {},{},{},{}", n + 1, b[0], b[1], b[2], b[3], b[4]));
            }
        }
    }
    let shown = items.len() as u64;
    let from = if shown == 0 { offset } else { offset + 1 };
    let more =
        if offset + shown < total { format!("; next: --offset {}", offset + shown) } else { String::new() };
    out.human(format!("{from}-{} of {total}{more}", offset + shown));
}

pub(super) fn reviewed(r: &ReviewLabelImagesResult, reviewed: bool, out: Out) {
    let left = r.to_review.map(|n| format!("; {n} left to review")).unwrap_or_default();
    let failed = if r.failed_total > 0 { format!(", {} failed", r.failed_total) } else { String::new() };
    let word = if reviewed { "reviewed" } else { "not reviewed" };
    out.human(format!("marked {} {word}{failed}{left}", r.updated));
    for f in &r.failed {
        out.human(format!("  {}: {} ({})", f.id, f.message, f.code));
    }
}
