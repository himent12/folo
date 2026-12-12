//! `/api/health` and `/api/system`: health, system info, the throughput table and benchmark probes.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use folo_api::{API_VERSION, Health, SystemInfo, SystemResponse};
use tokio::sync::watch;

use crate::AppState;
use crate::error::{Error, Result};

use super::St;

pub(super) async fn health(State(st): St) -> Json<Health> {
    Json(Health {
        status: "ok".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        api: API_VERSION.into(),
        mock: st.store.is_mock(),
        features: features(&st),
    })
}

/// The features both `/api/health` and `/api/system` report. Cheap: no hardware probe.
fn features(st: &AppState) -> Vec<String> {
    let always = [
        folo_api::FEATURE_EXPORT_ONNX_SWITCHES,
        folo_api::FEATURE_QUEUE_CONTROL,
        folo_api::FEATURE_WEIGHTS_ONNX,
        folo_api::FEATURE_THROUGHPUT,
        folo_api::FEATURE_RUN_ESTIMATE,
        folo_api::FEATURE_BENCHMARK,
        folo_api::FEATURE_RUN_CLI,
        crate::store::FEATURE_PREDICT_OPTIONS,
        crate::store::FEATURE_VAL_DIAGNOSTICS,
        crate::store::FEATURE_EXPORT_DYNAMIC_AXES,
        crate::store::FEATURE_TRAIN_AUTO_BATCH,
        crate::store::FEATURE_FOLO2_ARCH,
        crate::store::FEATURE_THRESHOLD_CALIBRATION,
        crate::store::FEATURE_TRAIN_SCHEDULE_OVERRIDES,
    ];
    let (labeling, benches) = (st.store.labeler().is_ok(), st.store.benches().is_ok());
    let optional = [
        (st.swarm_worker, crate::swarm::PROTOCOL),
        (st.web_wasm, folo_api::FEATURE_WEB_WASM),
        (labeling, folo_api::FEATURE_AGENT_LABELING),
        (labeling, folo_api::FEATURE_LABEL_IMAGE_FILTERS),
        (labeling, folo_api::FEATURE_LABEL_REVISIONS),
        (labeling, folo_api::FEATURE_LABEL_IMAGE_PATH),
        (benches, folo_api::FEATURE_VISION_BENCH),
        (benches, crate::store::FEATURE_BENCH_UPLOAD_SAFE),
        (benches, crate::store::FEATURE_BENCH_GENERATED_SOURCE),
    ];
    always
        .iter()
        .chain(st.store.features())
        .copied()
        .chain(optional.into_iter().filter(|(on, _)| *on).map(|(_, f)| f))
        .map(str::to_string)
        .collect()
}

#[derive(Debug, serde::Serialize)]
pub(super) struct SystemWithSimd {
    #[serde(flatten)]
    base: SystemResponse,
    cpu_simd: crate::system::CpuSimd,
}

pub(super) async fn system(State(st): St) -> Result<Json<SystemWithSimd>> {
    let prepare = st.clone();
    st.system_ready.ready(move || prepare_system(prepare)).await?;
    let (probe, store) = (st.probe.clone(), st.store.clone());
    // `gpus` comes after the device (`capabilities`), which it puts first.
    let ((cpu, memory), capabilities, gpu_pool, gpus) = tokio::task::spawn_blocking(move || {
        (probe.sample(), store.capabilities(), store.gpu_pool(), store.gpus())
    })
    .await
    .map_err(|e| Error::internal(format!("task failed: {e}")))?;
    Ok(Json(SystemWithSimd {
        base: SystemResponse {
            system: SystemInfo { cpu, memory, gpus },
            data_dir: st.store.data_dir().map(folo_api::json::path),
            features: features(&st),
            capabilities,
            gpu_pool,
        },
        cpu_simd: crate::system::cpu_simd(),
    }))
}

/// Runs the slow parts of the first `/api/system` side by side on the blocking pool.
async fn prepare_system(st: AppState) -> Result<()> {
    let (s1, s2, probe) = (st.store.clone(), st.store.clone(), st.probe.clone());
    let (d, a, c) = tokio::join!(
        tokio::task::spawn_blocking(move || drop(s1.capabilities())),
        tokio::task::spawn_blocking(move || s2.prepare_gpus()),
        tokio::task::spawn_blocking(move || probe.warm_up()),
    );
    d.and(a).and(c).map_err(|e| Error::internal(format!("task failed: {e}")))
}

/// `/api/system`'s one-time preparation, owned by the server so client disconnects never cancel it and concurrent
/// requests share one run. Failed runs retry on the next request; successful runs never repeat.
#[derive(Default)]
pub(crate) struct Preparation {
    state: std::sync::Mutex<Prepared>,
    #[cfg(test)]
    waiters: std::sync::atomic::AtomicUsize,
}

#[derive(Default)]
enum Prepared {
    #[default]
    Not,
    Running(watch::Receiver<Option<Result<()>>>),
    Done,
}

impl Preparation {
    /// Waits until preparation succeeds, starting it with `start` when idle.
    pub(crate) async fn ready<F>(self: &Arc<Self>, start: impl FnOnce() -> F) -> Result<()>
    where
        F: Future<Output = Result<()>> + Send + 'static,
    {
        let mut result = {
            let mut prepared = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match &*prepared {
                Prepared::Done => return Ok(()),
                Prepared::Running(r) if r.has_changed().is_ok() => r.clone(),
                _ => {
                    let (tx, rx) = watch::channel(None);
                    let (run, this) = (start(), self.clone());
                    tokio::spawn(async move {
                        let outcome = run.await;
                        *this.state.lock().unwrap_or_else(|e| e.into_inner()) =
                            if outcome.is_ok() { Prepared::Done } else { Prepared::Not };
                        tx.send_replace(Some(outcome));
                    });
                    *prepared = Prepared::Running(rx.clone());
                    rx
                }
            }
        };
        #[cfg(test)]
        self.waiters.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let outcome = result
            .wait_for(Option::is_some)
            .await
            .map_err(|_| Error::internal("the system preparation stopped without a result"))?;
        outcome.clone().unwrap_or(Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    const WAIT_LIMIT: Duration = Duration::from_secs(60);

    fn state() -> AppState {
        AppState {
            store: Arc::new(crate::MockStore::new()),
            probe: Arc::new(crate::system::SystemProbe::default()),
            system_ready: Arc::default(),
            shutdown: Arc::new(watch::channel(false).0),
            web_wasm: false,
            swarm_worker: false,
        }
    }

    async fn wait_until(counter: &AtomicUsize, n: usize, label: &str) {
        let t = std::time::Instant::now();
        while counter.load(Ordering::SeqCst) < n {
            assert!(t.elapsed() < WAIT_LIMIT, "{label} did not reach {n}");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    #[test]
    fn first_calls_share_one_preparation_and_hold_no_blocking_thread_while_waiting() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let st = state();
        rt.block_on(async {
            let gate = st.probe.gate.close();
            let burst: Vec<_> = (0..16).map(|_| tokio::spawn(system(State(st.clone())))).collect();
            wait_until(&st.probe.warm_ups, 1, "warm-ups").await;
            wait_until(&st.system_ready.waiters, 16, "waiters").await;
            assert!(burst.iter().all(|c| !c.is_finished()), "a call answered before preparation ended");
            drop(gate);
            for call in burst {
                let Json(r) = tokio::time::timeout(WAIT_LIMIT, call).await.unwrap().unwrap().unwrap();
                assert!(r.base.system.cpu.threads >= 1 && r.base.capabilities.is_some());
                assert!(!r.cpu_simd.int8_kernel.is_empty());
            }
            assert_eq!(st.probe.warm_ups.load(Ordering::SeqCst), 1);
            for _ in 0..3 {
                assert!(system(State(st.clone())).await.is_ok());
            }
            assert_eq!(st.probe.warm_ups.load(Ordering::SeqCst), 1, "prepared once");
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_cancelled_first_call_leaves_its_preparation_to_the_next() {
        let st = state();
        let gate = st.probe.gate.close();
        let first = tokio::spawn(system(State(st.clone())));
        wait_until(&st.probe.warm_ups, 1, "warm-ups").await;
        wait_until(&st.system_ready.waiters, 1, "waiters").await;
        first.abort();
        assert!(first.await.unwrap_err().is_cancelled());
        let second = tokio::spawn(system(State(st.clone())));
        wait_until(&st.system_ready.waiters, 2, "waiters").await;
        assert_eq!(st.probe.warm_ups.load(Ordering::SeqCst), 1, "a second preparation started");
        drop(gate);
        let Json(r) = tokio::time::timeout(WAIT_LIMIT, second).await.unwrap().unwrap().unwrap();
        assert!(r.base.system.cpu.threads >= 1 && r.base.capabilities.is_some());
        assert!(!r.cpu_simd.int8_kernel.is_empty());
        assert_eq!(st.probe.warm_ups.load(Ordering::SeqCst), 1, "prepared once");
    }

    #[tokio::test]
    async fn a_failed_preparation_is_run_again_and_a_successful_one_is_not() {
        let prep = Arc::new(Preparation::default());
        let runs = Arc::new(AtomicUsize::new(0));
        let run = |ok: bool| {
            let runs = runs.clone();
            move || async move {
                runs.fetch_add(1, Ordering::SeqCst);
                tokio::task::yield_now().await;
                if ok { Ok(()) } else { Err(Error::internal("failed on purpose")) }
            }
        };
        let (a, b) = tokio::join!(prep.ready(run(false)), prep.ready(run(true)));
        assert!(a.is_err() && b.is_err(), "both waited for the one run, which failed");
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert!(prep.ready(run(true)).await.is_ok());
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        assert!(prep.ready(run(false)).await.is_ok(), "done: not run again");
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }
}
