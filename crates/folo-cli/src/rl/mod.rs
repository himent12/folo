//! `folo rl`: reinforcement learning base models, coding-agent environment generation,
//! multi-environment RL training, runs, and trained policies (`/api/rl/*`).

mod print;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_api::{
    GenerateRlEnvsRequest, GenerateRlEnvsResponse, LabelAgent, LabelAgentList, RegisterRlBaseModel,
    RlBaseModel, RlBaseModelList, RlEnv, RlEnvList, RlPolicy, RlPolicyList, RlRun, RlRunConfig, RlRunList,
    RlRunStatus, json,
};
use folo_client::{Client, encode};
use folo_server::rl::RlEnvFilter;
use folo_server::{RealStore, Store};
use serde_json::json;

use crate::bench::{
    ResolvedStore, cli_store_error, map_api_body_error, record_event, resolve_store, rt_err, usage_err,
};
use crate::cli::*;
use crate::output::{CliError, Out};
use crate::serve_lock::ServeLock;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
const POLL_HERE: Duration = Duration::from_millis(100);
const POLL_SERVER: Duration = Duration::from_millis(250);

/// Dispatches `folo rl <subcommand>`.
pub fn run(args: RlArgs, out: Out) -> Result<(), CliError> {
    let conn = Conn { data_dir: args.data_dir, server: args.server, token: args.token, tls_ca: args.tls_ca };
    match args.command {
        RlCommand::Agents => {
            let agents = open(&conn, None)?.list_agents()?;
            out.record(&LabelAgentList { agents: agents.clone() });
            print::agents(&agents, out);
        }
        RlCommand::BaseModels => {
            let models = open(&conn, None)?.list_base_models()?;
            out.record(&RlBaseModelList { models: models.clone() });
            print::base_models(&models, out);
        }
        RlCommand::Register(a) => {
            let backend = open(&conn, None)?;
            let remote = backend.is_remote();
            let path = normalize_path(&a.path, remote)?;
            let vae_path = a.vae.as_deref().map(|p| normalize_path(p, remote)).transpose()?;
            let req = RegisterRlBaseModel { name: a.name, path, vae_path };
            let model = backend.register_base_model(req)?;
            out.record(&model);
            print::registered(&model, out);
        }
        RlCommand::Envs(a) => {
            let filter = RlEnvFilter {
                source: a.source.map(Into::into),
                base_model_id: a.base.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string),
                difficulty: a.difficulty.map(Into::into),
            };
            let envs = open(&conn, None)?.list_envs(&filter)?;
            out.record(&RlEnvList { envs: envs.clone() });
            print::envs(&envs, out);
        }
        RlCommand::Generate(a) => generate(&conn, a, out)?,
        RlCommand::Train(a) => train(&conn, a, out)?,
        RlCommand::Runs => {
            let runs = open(&conn, None)?.list_runs()?;
            out.record(&RlRunList { runs: runs.clone() });
            print::runs(&runs, out);
        }
        RlCommand::Stop(a) => {
            let run = open(&conn, None)?.stop_run(&a.id)?;
            out.record(&run);
            out.human(format!("{}: {} ({})", run.id, run.status.as_str(), run.name));
        }
        RlCommand::Policies => {
            let policies = open(&conn, None)?.list_policies()?;
            out.record(&RlPolicyList { policies: policies.clone() });
            print::policies(&policies, out);
        }
    }
    Ok(())
}

struct Conn {
    data_dir: Option<PathBuf>,
    server: Option<String>,
    token: Option<String>,
    tls_ca: Option<PathBuf>,
}

enum RlBackend {
    Http { client: Client },
    Local { store: Box<RealStore>, _lock: ServeLock, data_dir: PathBuf },
}

impl Drop for RlBackend {
    fn drop(&mut self) {
        if let Self::Local { store, .. } = self {
            store.shutdown();
        }
    }
}

impl RlBackend {
    fn is_remote(&self) -> bool {
        matches!(self, Self::Http { .. })
    }

    fn local_data_dir(&self) -> Option<&Path> {
        match self {
            Self::Local { data_dir, .. } => Some(data_dir),
            Self::Http { .. } => None,
        }
    }

    fn call<T>(
        &self,
        http: impl FnOnce(&Client) -> folo_client::Result<T>,
        local: impl FnOnce(&RealStore, &dyn folo_server::rl::RlStore) -> folo_server::error::Result<T>,
    ) -> Result<T, CliError> {
        self.call_with((), |c, ()| http(c), |s, rl, ()| local(s, rl))
    }

    fn call_with<R, T>(
        &self,
        req: R,
        http: impl FnOnce(&Client, R) -> folo_client::Result<T>,
        local: impl FnOnce(&RealStore, &dyn folo_server::rl::RlStore, R) -> folo_server::error::Result<T>,
    ) -> Result<T, CliError> {
        match self {
            Self::Http { client } => http(client, req).map_err(client_error),
            Self::Local { store, .. } => {
                let rl = store.rl().map_err(store_error)?;
                local(store.as_ref(), rl, req).map_err(store_error)
            }
        }
    }

    fn list_agents(&self) -> Result<Vec<LabelAgent>, CliError> {
        self.call(|c| Ok(c.get::<LabelAgentList>("/rl/agents")?.agents), |s, rl| rl.list_agents(s))
    }

    fn list_base_models(&self) -> Result<Vec<RlBaseModel>, CliError> {
        self.call(|c| Ok(c.get::<RlBaseModelList>("/rl/base-models")?.models), |s, rl| rl.list_base_models(s))
    }

    fn register_base_model(&self, req: RegisterRlBaseModel) -> Result<RlBaseModel, CliError> {
        self.call_with(req, |c, r| c.post("/rl/base-models", &r), |_, rl, r| rl.register_base_model(r))
    }

    fn list_envs(&self, filter: &RlEnvFilter) -> Result<Vec<RlEnv>, CliError> {
        self.call(
            |c| {
                let mut params = Vec::new();
                if let Some(src) = filter.source {
                    params.push(format!("source={}", encode(src.as_str())));
                }
                if let Some(ref base) = filter.base_model_id {
                    params.push(format!("base_model_id={}", encode(base)));
                }
                if let Some(diff) = filter.difficulty {
                    params.push(format!("difficulty={}", encode(diff.as_str())));
                }
                let path = if params.is_empty() {
                    "/rl/envs".to_string()
                } else {
                    format!("/rl/envs?{}", params.join("&"))
                };
                Ok(c.get::<RlEnvList>(&path)?.envs)
            },
            |_, rl| rl.list_envs(filter),
        )
    }

    fn get_env(&self, id: &str) -> Result<RlEnv, CliError> {
        self.call(|c| c.get(&format!("/rl/envs/{}", encode(id))), |_, rl| rl.get_env(id))
    }

    fn generate_envs(&self, req: GenerateRlEnvsRequest) -> Result<GenerateRlEnvsResponse, CliError> {
        self.call_with(req, |c, r| c.post("/rl/envs/generate", &r), |s, rl, r| rl.generate_envs(s, r))
    }

    fn list_runs(&self) -> Result<Vec<RlRun>, CliError> {
        self.call(|c| Ok(c.get::<RlRunList>("/rl/runs")?.runs), |_, rl| rl.list_runs())
    }

    fn create_run(&self, config: RlRunConfig) -> Result<RlRun, CliError> {
        self.call_with(config, |c, r| c.post("/rl/runs", &r), |s, rl, r| rl.create_run(s, r))
    }

    fn get_run(&self, id: &str) -> Result<RlRun, CliError> {
        self.call(|c| c.get(&format!("/rl/runs/{}", encode(id))), |_, rl| rl.get_run(id))
    }

    fn stop_run(&self, id: &str) -> Result<RlRun, CliError> {
        self.call(|c| c.post_empty(&format!("/rl/runs/{}/stop", encode(id))), |_, rl| rl.stop_run(id))
    }

    fn list_policies(&self) -> Result<Vec<RlPolicy>, CliError> {
        self.call(|c| Ok(c.get::<RlPolicyList>("/rl/policies")?.policies), |_, rl| rl.list_policies())
    }
}

fn open(conn: &Conn, device: Option<&str>) -> Result<RlBackend, CliError> {
    match resolve_store(
        conn.server.as_deref(),
        conn.data_dir.clone(),
        conn.token.as_deref(),
        conn.tls_ca.as_deref(),
        Some("see `folo rl --help`"),
    )? {
        ResolvedStore::Http { url, tls_ca, .. } => {
            let mut client = match &tls_ca {
                Some(ca) => Client::with_tls_ca(&url, CONNECT_TIMEOUT, REQUEST_TIMEOUT, ca),
                None => Client::with_timeouts(&url, CONNECT_TIMEOUT, REQUEST_TIMEOUT),
            };
            if let Some(tok) = conn.token.as_deref() {
                client = client.token(tok);
            }
            Ok(RlBackend::Http { client })
        }
        ResolvedStore::Local { data_dir, lock } => {
            let dev = device
                .map(str::to_string)
                .or_else(|| std::env::var("FOLO_DEVICE").ok())
                .unwrap_or_else(|| "auto".into());
            let store = Box::new(
                RealStore::open(data_dir.clone())
                    .device(dev)
                    .published_weights(folo_api::weights::cache_dir()),
            );
            Ok(RlBackend::Local { store, _lock: lock, data_dir })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gen_envs_req(
    agent: AgentArg,
    model: Option<String>,
    effort: Option<EffortArg>,
    fast: bool,
    base_model_id: String,
    goal: String,
    count: u32,
    spread: RlSpreadArg,
    action_space: Option<folo_api::WorldActionSpace>,
) -> GenerateRlEnvsRequest {
    GenerateRlEnvsRequest {
        agent: agent.into(),
        model,
        effort: effort.map(Into::into),
        fast: fast.then_some(true),
        base_model_id,
        goal,
        count,
        difficulty_spread: Some(spread.as_str().to_string()),
        resolution: None,
        action_space,
    }
}

fn generate(conn: &Conn, a: RlGenerateArgs, out: Out) -> Result<(), CliError> {
    if !bounds::RL_ENV_COUNT.contains_u64(u64::from(a.count)) {
        return Err(usage(format!("--count must be in 1..=12, got {}", a.count)));
    }
    let backend = open(conn, None)?;
    let base_model_id = resolve_base_model(&backend, &a.base)?;
    let req =
        gen_envs_req(a.agent, a.model, a.effort, a.fast, base_model_id, a.goal, a.count, a.spread, None);
    let resp = backend.generate_envs(req)?;
    out.record(&resp);
    print::generated(&resp, out);
    Ok(())
}

fn train(conn: &Conn, a: RlTrainArgs, out: Out) -> Result<(), CliError> {
    validate_train_args(&a)?;
    let backend = open(conn, Some(&a.device))?;
    let in_process = !backend.is_remote();
    let want_wait = if a.no_wait { false } else { a.wait.unwrap_or(true) };
    if in_process && !want_wait {
        return Err(usage(
            "--no-wait / --wait=false requires a running `folo serve` (--server or owning --data-dir)",
        )
        .hint("omit --no-wait to run in this process, or start `folo serve` and pass --server <URL>"));
    }

    let base_model_id = resolve_base_model(&backend, &a.base)?;
    let mut env_ids: Vec<String> =
        a.envs.into_iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();

    if let Some(agent) = a.agent {
        let action_space = match env_ids.first() {
            Some(first_env_id) => Some(backend.get_env(first_env_id)?.action_space),
            None => None,
        };
        let req = gen_envs_req(
            agent,
            a.agent_model,
            a.effort,
            a.fast,
            base_model_id.clone(),
            a.goal.unwrap_or_default(),
            a.generate_envs.unwrap_or(4),
            a.spread.unwrap_or_default(),
            action_space,
        );
        let generated = backend.generate_envs(req)?;
        record_event(&generated, "generated_envs", out);
        print::generated(&generated, out);
        for env in &generated.envs {
            if !env_ids.contains(&env.id) {
                env_ids.push(env.id.clone());
            }
        }
    }

    if env_ids.is_empty() {
        return Err(usage("pass at least one --envs ID or pass --agent to generate environments first"));
    }

    let config = RlRunConfig {
        name: a.name,
        base_model_id,
        env_ids,
        preset: a.preset.into(),
        iterations: a.iterations,
        episodes_per_env: a.episodes_per_env,
        dyna_rounds: a.dyna_rounds,
        horizon: a.horizon,
        batch_size: a.batch_size,
        adapt_epochs: a.adapt_epochs,
        device: a.device,
        amp: a.amp,
        ranked: a.ranked,
        seed: a.seed,
        objectives: Vec::new(),
    };

    let stop = Arc::new(AtomicBool::new(false));
    if in_process {
        crate::train::watch_interrupt(
            stop.clone(),
            "stopping the RL training run (interrupt again to abort)…",
        );
    }

    let run = backend.create_run(config)?;
    if !want_wait {
        out.record(&run);
        print::run_started(&run, out);
        return Ok(());
    }

    record_event(&run, "started", out);
    print::run_started(&run, out);
    if let Some(dir) = backend.local_data_dir() {
        out.human(format!(
            "no folo serve owns {}: RL training runs in this process until it finishes (Ctrl+C stops it)",
            json::path(dir)
        ));
    }

    let poll = if in_process { POLL_HERE } else { POLL_SERVER };
    let mut asked_stop = false;
    let mut printed_transfer = false;
    let mut last_key = None;
    let final_run = loop {
        if stop.load(Ordering::Relaxed) && !asked_stop {
            asked_stop = true;
            let _ = backend.stop_run(&run.id);
        }
        let current = backend.get_run(&run.id)?;
        if !printed_transfer && let Some(t) = &current.transfer {
            print::transfer(t, out);
            printed_transfer = true;
        }
        let key = (
            current.status,
            current.phase,
            current.phase_detail.clone(),
            current.iteration,
            current.mean_return.map(f32::to_bits),
            current.env_scores.len(),
        );
        if last_key.as_ref() != Some(&key) {
            if !current.status.is_terminal() {
                out.record(&json!({
                    "event": "progress",
                    "run_id": current.id,
                    "status": current.status,
                    "phase": current.phase,
                    "phase_detail": current.phase_detail,
                    "iteration": current.iteration,
                    "total_iterations": current.total_iterations,
                    "mean_return": current.mean_return,
                    "best_return": current.best_return,
                    "transfer": current.transfer,
                    "env_scores": current.env_scores,
                }));
                print::run_progress(&current, out);
            }
            last_key = Some(key);
        }
        if current.status.is_terminal() {
            break current;
        }
        std::thread::sleep(poll);
    };

    record_event(&final_run, "finished", out);
    print::run_finished(&final_run, out);
    if final_run.status == RlRunStatus::Failed {
        return Err(rt_err(
            "training_failed",
            final_run.error.unwrap_or_else(|| "RL training run failed".into()),
        ));
    }
    Ok(())
}

fn validate_train_args(a: &RlTrainArgs) -> Result<(), CliError> {
    if a.envs.iter().all(|s| s.trim().is_empty()) && a.agent.is_none() {
        return Err(usage("pass at least one --envs ID or pass --agent to generate environments first"));
    }
    if let Some(n) = a.generate_envs
        && !bounds::RL_ENV_COUNT.contains_u64(u64::from(n))
    {
        return Err(usage(format!("--generate-envs must be in 1..=12, got {n}")));
    }
    let checks: &[(&str, u64, bounds::NumericBounds, &str)] = &[
        ("--iterations", u64::from(a.iterations), bounds::TRAIN_EPOCHS, "1..=10000"),
        ("--episodes-per-env", u64::from(a.episodes_per_env), bounds::RL_EPISODES_PER_ENV, "1..=500"),
        ("--dyna-rounds", u64::from(a.dyna_rounds), bounds::RL_DYNA_ROUNDS, "1..=100"),
        ("--horizon", u64::from(a.horizon), bounds::RL_HORIZON, "1..=64"),
        ("--batch-size", u64::from(a.batch_size), bounds::RL_BATCH_SIZE, "1..=512"),
        ("--adapt-epochs", u64::from(a.adapt_epochs), bounds::RL_ADAPT_EPOCHS, "0..=100"),
    ];
    for &(flag, val, b, range) in checks {
        if !b.contains_u64(val) {
            return Err(usage(format!("{flag} must be in {range}, got {val}")));
        }
    }
    let gpu_ord = a.device.strip_prefix("gpu:").and_then(|n| n.parse::<u32>().ok());
    if !a.device.is_empty() && a.device != "auto" && a.device != "cpu" && gpu_ord.is_none() {
        return Err(usage(format!("--device must be `auto`, `cpu`, or `gpu:<n>`, got `{}`", a.device)));
    }
    Ok(())
}

fn resolve_base_model(backend: &RlBackend, base: &str) -> Result<String, CliError> {
    let trimmed = base.trim();
    if trimmed.is_empty() {
        return Err(usage("--base must not be empty"));
    }
    let p = Path::new(trimmed);
    if p.is_file() && p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("folo")) {
        let path = normalize_path(p, backend.is_remote())?;
        let reg = backend.register_base_model(RegisterRlBaseModel { name: None, path, vae_path: None })?;
        return Ok(reg.id);
    }
    Ok(trimmed.to_string())
}

fn normalize_path(path: &Path, remote: bool) -> Result<String, CliError> {
    let raw = path.to_string_lossy().to_string();
    Ok(crate::label::paths(&[raw], remote)?.remove(0))
}

fn store_error(e: folo_server::error::Error) -> CliError {
    cli_store_error(e, "see `folo rl --help`")
}

fn client_error(e: folo_client::Error) -> CliError {
    map_api_body_error(e.error.code, e.error.message, e.error.hint, "see `folo rl --help`")
}

fn usage(message: impl Into<String>) -> CliError {
    usage_err(message).hint("see `folo rl --help`")
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::output::ExitCode;

    #[test]
    fn generate_and_train_validate_bounds_upfront_without_network_io() {
        let parse = |args: &[&str]| {
            let mut argv = vec!["folo", "rl"];
            argv.extend_from_slice(args);
            argv.extend_from_slice(&["--server", "http://127.0.0.1:9"]);
            let Command::Rl(cmd) = Cli::try_parse_from(argv).unwrap().command else { panic!() };
            cmd
        };
        let out = Out { json: true };
        for bad in ["0", "13"] {
            let err =
                run(parse(&["generate", "--agent", "codex", "--base", "omni:om_1", "--count", bad]), out)
                    .unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"));
            assert!(err.message.contains("--count"), "{}", err.message);
        }
        let err = run(parse(&["train", "--base", "omni:om_1"]), out).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"));
        for (flag, bad) in [
            ("--iterations", "0"),
            ("--episodes-per-env", "0"),
            ("--dyna-rounds", "0"),
            ("--horizon", "0"),
            ("--batch-size", "0"),
            ("--adapt-epochs", "101"),
            ("--device", "tpu:0"),
        ] {
            let err =
                run(parse(&["train", "--base", "omni:om_1", "--envs", "builtin:arena", flag, bad]), out)
                    .unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"), "{flag}={bad}");
            assert!(err.message.contains(flag), "{}", err.message);
        }
        for bad in ["0", "13"] {
            let err = run(
                parse(&["train", "--base", "omni:om_1", "--agent", "codex", "--generate-envs", bad]),
                out,
            )
            .unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"));
            assert!(err.message.contains("--generate-envs"), "{}", err.message);
        }
    }
}
