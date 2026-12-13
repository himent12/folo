//! Human-readable output for `folo rl` (stdout normally, stderr with `--json`).

use folo_api::{
    GenerateRlEnvsResponse, LabelAgent, RlBaseModel, RlEnv, RlPolicy, RlRun, RlTransferSummary,
    WorldActionSpace,
};

use crate::output::Out;

pub(super) fn agents(agents: &[LabelAgent], out: Out) {
    for a in agents {
        let id = a.id.as_str();
        if a.available {
            let ver = a.version.as_deref().unwrap_or("installed");
            let model = a.default_model.as_deref().unwrap_or("its own");
            let models: Vec<&str> = a.models.iter().map(|m| m.id.as_str()).collect();
            out.human(format!(
                "{id:<12} {ver} (default {model} at {} effort; models: {})",
                a.default_effort.as_str(),
                models.join(", ")
            ));
        } else {
            let hint = a.hint.as_deref().map(|h| format!(": {h}")).unwrap_or_default();
            out.human(format!("{id:<12} not installed{hint}"));
        }
    }
}

pub(super) fn base_models(models: &[RlBaseModel], out: Out) {
    if models.is_empty() {
        out.human("no RL base models yet; register one with `folo rl register <model.folo>`");
        return;
    }
    out.human(format!(
        "{:<18} {:<8} {:<14} {:<9} {:<6} {:>8}  name",
        "id", "kind", "arch", "res", "direct", "size"
    ));
    for m in models {
        let res = format!("{}x{}", m.resolution[0], m.resolution[1]);
        let direct = if m.ready_for_direct_rl { "yes" } else { "adapt" };
        out.human(format!(
            "{:<18} {:<8} {:<14} {:<9} {:<6} {:>8}  {}",
            m.id,
            m.kind.as_str(),
            m.arch,
            res,
            direct,
            fmt_bytes(m.size_bytes),
            m.name
        ));
    }
}

pub(super) fn registered(m: &RlBaseModel, out: Out) {
    let classes = if m.classes.is_empty() { "none".to_string() } else { m.classes.join(", ") };
    let direct = if m.ready_for_direct_rl { "direct RL" } else { "transfers into Omni-RL" };
    out.human(format!(
        "registered {} ({}, {}, {}x{}, {}; classes: {classes})",
        m.id,
        m.name,
        m.kind.as_str(),
        m.resolution[0],
        m.resolution[1],
        direct
    ));
}

pub(super) fn envs(envs: &[RlEnv], out: Out) {
    if envs.is_empty() {
        out.human("no matching RL environments; generate some with `folo rl generate`");
        return;
    }
    out.human(format!(
        "{:<22} {:<8} {:<11} {:<9} {:>5} {:<11}  name",
        "id", "source", "difficulty", "res", "steps", "actions"
    ));
    for e in envs {
        let res = format!("{}x{}", e.resolution[0], e.resolution[1]);
        out.human(format!(
            "{:<22} {:<8} {:<11} {:<9} {:>5} {:<11}  {}",
            e.id,
            e.source.as_str(),
            e.difficulty.as_str(),
            res,
            e.max_steps,
            fmt_action_space(&e.action_space),
            e.name
        ));
    }
}

pub(super) fn generated(resp: &GenerateRlEnvsResponse, out: Out) {
    out.human(format!("generated {} RL environments:", resp.envs.len()));
    if let Some(rationale) = resp.rationale.as_deref().filter(|s| !s.is_empty()) {
        out.human(format!("curriculum: {rationale}"));
    }
    for e in &resp.envs {
        let why = e.rationale.as_deref().map(|r| format!(" — {r}")).unwrap_or_default();
        out.human(format!("  {:<16} [{:<11}] {}{why}", e.id, e.difficulty.as_str(), e.name));
    }
    let u = &resp.usage;
    let cost = u.cost_usd.map(|c| format!(", ${c:.4}")).unwrap_or_default();
    out.human(format!(
        "tokens: {} in ({} cached), {} out over {} calls{cost}",
        u.input_tokens, u.cached_input_tokens, u.output_tokens, u.calls
    ));
}

pub(super) fn run_started(run: &RlRun, out: Out) {
    out.human(format!(
        "rl run {} '{}' ({}) — base {} on {} env(s), {} iterations ({})",
        run.id,
        run.name,
        run.status.as_str(),
        run.base_model_id,
        run.env_ids.len(),
        run.total_iterations,
        run.config.preset.as_str()
    ));
}

pub(super) fn transfer(t: &RlTransferSummary, out: Out) {
    let note = t.note.as_deref().map(|n| format!(" ({n})")).unwrap_or_default();
    out.human(format!(
        "transfer: {}/{} tensors loaded from {}{note}",
        t.loaded_tensors, t.total_tensors, t.source_task
    ));
}

pub(super) fn run_progress(run: &RlRun, out: Out) {
    let detail = run.phase_detail.as_deref().map(|d| format!(" — {d}")).unwrap_or_default();
    let ret = run.mean_return.map(|r| format!(" | return {r:.3}")).unwrap_or_default();
    let best = run.best_return.map(|r| format!(" (best {r:.3})")).unwrap_or_default();
    out.human(format!(
        "  [{}] iter {}/{}{ret}{best}{detail}",
        run.phase.as_str(),
        run.iteration,
        run.total_iterations
    ));
}

pub(super) fn run_finished(run: &RlRun, out: Out) {
    let ret = run.mean_return.map(|r| format!("{r:.3}")).unwrap_or_else(|| "-".into());
    let best = run.best_return.map(|r| format!("{r:.3}")).unwrap_or_else(|| "-".into());
    out.human(format!(
        "rl run {} {}: iter {}/{}, mean return {ret}, best return {best}",
        run.id,
        run.status.as_str(),
        run.iteration,
        run.total_iterations
    ));
    if let Some(t) = &run.transfer {
        transfer(t, out);
    }
    if !run.env_scores.is_empty() {
        out.human("per-environment returns:");
        for s in &run.env_scores {
            out.human(format!(
                "  {:<22} {:>8.3} ({} eps)  {}",
                s.env_id, s.mean_return, s.episodes, s.env_name
            ));
        }
    }
    if let Some(policy_id) = &run.policy_id {
        out.human(format!("policy: {policy_id}"));
    }
    if let Some(err) = &run.error {
        out.human(format!("error: {err}"));
    }
}

pub(super) fn runs(runs: &[RlRun], out: Out) {
    if runs.is_empty() {
        out.human("no RL runs yet; start one with `folo rl train`");
        return;
    }
    out.human(format!(
        "{:<12} {:<8} {:<19} {:>7} {:>8} {:<12}  name",
        "id", "status", "phase", "iter", "return", "policy"
    ));
    for r in runs {
        let iter = format!("{}/{}", r.iteration, r.total_iterations);
        let ret = r.mean_return.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into());
        let pol = r.policy_id.as_deref().unwrap_or("-");
        out.human(format!(
            "{:<12} {:<8} {:<19} {:>7} {:>8} {:<12}  {}",
            r.id,
            r.status.as_str(),
            r.phase.as_str(),
            iter,
            ret,
            pol,
            r.name
        ));
    }
}

pub(super) fn policies(policies: &[RlPolicy], out: Out) {
    if policies.is_empty() {
        out.human("no RL policies yet; train one with `folo rl train`");
        return;
    }
    out.human(format!("{:<12} {:<18} {:>4} {:>8} {:>8}  name", "id", "base", "envs", "return", "size"));
    for p in policies {
        let ret = p.mean_return.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into());
        out.human(format!(
            "{:<12} {:<18} {:>4} {:>8} {:>8}  {}",
            p.id,
            p.base_model_id,
            p.env_ids.len(),
            ret,
            fmt_bytes(p.size_bytes),
            p.name
        ));
    }
}

fn fmt_action_space(space: &WorldActionSpace) -> String {
    match space {
        WorldActionSpace::Discrete { names } => format!("disc({})", names.len()),
        WorldActionSpace::Continuous { dim, .. } => format!("cont({dim})"),
        WorldActionSpace::Unknown => "unknown".into(),
    }
}

fn fmt_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}
