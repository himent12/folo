//! Human-readable output for `folo rl` (stdout normally, stderr with `--json`).

use folo_api::{
    GenerateRlEnvsResponse, LabelAgent, RlBaseModel, RlEnv, RlPolicy, RlRun, RlTransferSummary,
    WorldActionSpace,
};

use crate::output::Out;

pub(super) fn agents(agents: &[LabelAgent], out: Out) {
    for a in agents {
        let models: Vec<&str> = a.models.iter().map(|m| m.id.as_str()).collect();
        crate::label::print::print_agent_row(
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

fn fmt_opt3(v: Option<f32>) -> String {
    v.map_or_else(|| "-".into(), |x| format!("{x:.3}"))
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
        let (res, kind, sz) =
            (format!("{}x{}", m.resolution[0], m.resolution[1]), m.kind.as_str(), fmt_bytes(m.size_bytes));
        let direct = if m.ready_for_direct_rl { "yes" } else { "adapt" };
        out.human(format!("{:<18} {kind:<8} {:<14} {res:<9} {direct:<6} {sz:>8}  {}", m.id, m.arch, m.name));
    }
}

pub(super) fn registered(m: &RlBaseModel, out: Out) {
    let classes = if m.classes.is_empty() { "none".to_string() } else { m.classes.join(", ") };
    let direct = if m.ready_for_direct_rl { "direct RL" } else { "transfers into Omni-RL" };
    let (k, [w, h]) = (m.kind.as_str(), m.resolution);
    out.human(format!("registered {} ({}, {k}, {w}x{h}, {direct}; classes: {classes})", m.id, m.name));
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
        let (src, diff) = (e.source.as_str(), e.difficulty.as_str());
        let (res, act) =
            (format!("{}x{}", e.resolution[0], e.resolution[1]), fmt_action_space(&e.action_space));
        out.human(format!(
            "{:<22} {src:<8} {diff:<11} {res:<9} {:>5} {act:<11}  {}",
            e.id, e.max_steps, e.name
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
    let (st, n, it, pr) =
        (run.status.as_str(), run.env_ids.len(), run.total_iterations, run.config.preset.as_str());
    out.human(format!(
        "rl run {} '{}' ({st}) — base {} on {n} env(s), {it} iterations ({pr})",
        run.id, run.name, run.base_model_id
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
    let (ret, best, st) = (fmt_opt3(run.mean_return), fmt_opt3(run.best_return), run.status.as_str());
    out.human(format!(
        "rl run {} {st}: iter {}/{}, mean return {ret}, best return {best}",
        run.id, run.iteration, run.total_iterations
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
        let (st, ph, iter) =
            (r.status.as_str(), r.phase.as_str(), format!("{}/{}", r.iteration, r.total_iterations));
        let (ret, pol) = (fmt_opt3(r.mean_return), r.policy_id.as_deref().unwrap_or("-"));
        out.human(format!("{:<12} {st:<8} {ph:<19} {iter:>7} {ret:>8} {pol:<12}  {}", r.id, r.name));
    }
}

pub(super) fn policies(policies: &[RlPolicy], out: Out) {
    if policies.is_empty() {
        out.human("no RL policies yet; train one with `folo rl train`");
        return;
    }
    out.human(format!("{:<12} {:<18} {:>4} {:>8} {:>8}  name", "id", "base", "envs", "return", "size"));
    for p in policies {
        let (n, ret, sz) = (p.env_ids.len(), fmt_opt3(p.mean_return), fmt_bytes(p.size_bytes));
        out.human(format!("{:<12} {:<18} {n:>4} {ret:>8} {sz:>8}  {}", p.id, p.base_model_id, p.name));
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
    let b = bytes as f64;
    for (unit, scale) in [("GB", 1024.0 * 1024.0 * 1024.0), ("MB", 1024.0 * 1024.0), ("KB", 1024.0)] {
        if b >= scale {
            return format!("{:.1} {unit}", b / scale);
        }
    }
    format!("{bytes} B")
}
