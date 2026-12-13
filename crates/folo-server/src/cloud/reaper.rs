//! Instance termination and background reaper: retries unconfirmed terminations, reaps orphaned/superseded
//! instances, watches never-found launches ([`LISTED_WITHIN`]), and prunes expired records.

use std::path::Path;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use folo_api::{CloudInstance, CloudInstanceStatus};
use folo_cloud::InstanceState;

use super::ledger::Paces;
use super::{Core, files};
use crate::error::Result;
use crate::util::{parse_rfc3339, unix_now};

pub(crate) const LISTED_WITHIN: Duration = Duration::from_secs(5 * 60);

fn active_instance_id(run_dir: &Path) -> Option<String> {
    if let Some(id) = super::state::Private::load(run_dir).instance_id {
        return Some(id);
    }
    let bytes = std::fs::read(run_dir.join("run.json")).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    v.pointer("/run/cloud/instance_id")?.as_str().map(str::to_string)
}

fn recent(created: &str, now: f64) -> bool {
    parse_rfc3339(created).is_some_and(|t| t <= now && now - t < LISTED_WITHIN.as_secs_f64())
}

impl Core {
    pub(crate) fn terminate_once(&self, id: &str) -> Result<CloudInstance> {
        let rec = self.ledger.get(id)?;
        if !rec.status.is_alive() {
            return Ok(rec);
        }
        let rec = self.ledger.update(id, |i| {
            if i.status.is_alive() {
                i.status = CloudInstanceStatus::Terminating;
            }
        })?;
        let now = unix_now();
        let res = self.connected(&rec.connection_id).map_err(|e| e.body.message).and_then(|c| {
            let vals = c.connection.values();
            let refs = match &rec.provider_ref {
                Some(r) => vec![r.clone()],
                None => c.provider.find(&vals, &rec.name).map_err(|e| e.message)?,
            };
            if refs.is_empty() && rec.provider_ref.is_none() {
                return if recent(&rec.created, now) {
                    Err(format!(
                        "{} lists no instance named {} yet; looking again",
                        c.provider.info().name,
                        rec.name
                    ))
                } else {
                    Ok(None)
                };
            }
            // A state probe is only for refining the estimated end time. Colab's
            // proxy may stall through the entire shutdown window. Its DELETE is
            // idempotent and accepts a missing runtime, so send it immediately.
            let gone = !c.provider.supports_swarm()
                && refs.iter().all(|r| matches!(c.provider.state(&vals, r), Ok(InstanceState::Gone)));
            refs.iter().try_for_each(|r| c.provider.terminate(&vals, r)).map_err(|e| e.message)?;
            Ok(Some(gone))
        });
        match res {
            Ok(Some(gone)) => {
                tracing::info!(instance = %id, "terminated the cloud instance");
                self.ledger.terminated(id, gone)
            }
            Ok(None) => {
                tracing::info!(instance = %id, name = %rec.name, "the provider never listed the instance");
                self.ledger.unseen(id, now)
            }
            Err(msg) => {
                tracing::warn!(instance = %id, "terminating the cloud instance failed (retried): {msg}");
                self.ledger.update(id, |i| i.error = Some(msg))
            }
        }
    }

    pub(crate) fn terminate_within(&self, id: &str, wait: Duration) -> Result<CloudInstance> {
        let (t0, mut pause) = (Instant::now(), self.tuning.poll);
        loop {
            let rec = self.terminate_once(id)?;
            if !rec.status.is_alive()
                || self.halt.is_on()
                || t0.elapsed() >= wait
                || self.halt.pause(pause.min(wait.saturating_sub(t0.elapsed())))
            {
                return Ok(rec);
            }
            pause = (pause * 2).min(self.tuning.poll_max);
        }
    }

    pub(crate) fn sweep(&self) {
        if self.halt.is_on() {
            return;
        }
        for rec in self.ledger.list() {
            if self.halt.is_on() {
                return;
            }
            if !rec.status.is_alive() {
                self.look_for_unseen(&rec);
                continue;
            }
            let run_dir = rec.run_id.as_deref().map(|r| self.run_dir(r));
            match run_dir.as_deref().map(files::try_lock_run).transpose() {
                Ok(Some(None)) => {
                    let active =
                        run_dir.as_deref().and_then(active_instance_id).as_deref() == Some(rec.id.as_str());
                    if active || rec.status != CloudInstanceStatus::Terminating {
                        continue;
                    }
                }
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    tracing::warn!(instance = %rec.id, "checking who follows its run: {e}");
                    continue;
                }
                _ => {}
            }
            if let Err(e) = self.terminate_once(&rec.id) {
                tracing::warn!(instance = %rec.id, "terminating it: {}", e.body.message);
            }
        }
    }

    fn look_for_unseen(&self, rec: &CloudInstance) {
        let paces = Paces { fast: self.tuning.unseen_every, slow: self.tuning.unseen_late_every };
        let at = unix_now();
        match self.ledger.due(&rec.id, at, paces) {
            Ok(true) => {}
            Ok(false) => return,
            Err(e) => {
                tracing::warn!(instance = %rec.id, "looking for it: {}", e.body.message);
                return;
            }
        }
        let found = self
            .connected(&rec.connection_id)
            .map_err(|e| e.body.message)
            .and_then(|c| c.provider.find(&c.connection.values(), &rec.name).map_err(|e| e.message));
        self.answered(rec, at, found);
    }

    fn answered(&self, rec: &CloudInstance, at: f64, found: std::result::Result<Vec<String>, String>) {
        let id = &rec.id;
        let looked = match found {
            Ok(refs) if refs.is_empty() => self.ledger.looked(id, at, Ok(())),
            Ok(refs) => {
                tracing::warn!(instance = %id, "the provider lists the instance {} ({}) after all, though it never confirmed its launch: terminating it", rec.name, refs.join(", "));
                let one = (refs.len() == 1).then(|| refs[0].clone());
                match self.ledger.reopen(id, one) {
                    Err(e) if e.body.code == "instance_not_found" => {
                        self.terminate_unrecorded(rec, &refs);
                        return;
                    }
                    reopened => reopened.and_then(|_| self.terminate_once(id)),
                }
            }
            Err(msg) => self.ledger.looked(
                id,
                at,
                Err(format!("looking for the instance, which its provider never listed: {msg}; check the provider's console")),
            ),
        };
        if let Err(e) = looked {
            tracing::warn!(instance = %id, "looking for it: {}", e.body.message);
        }
    }

    fn terminate_unrecorded(&self, rec: &CloudInstance, refs: &[String]) {
        let res = self.connected(&rec.connection_id).map_err(|e| e.body.message).and_then(|c| {
            let vals = c.connection.values();
            refs.iter().try_for_each(|r| c.provider.terminate(&vals, r)).map_err(|e| e.message)
        });
        match res {
            Ok(()) => {
                tracing::warn!(instance = %rec.id, "terminated {} ({}) after its record went", rec.name, refs.join(", "))
            }
            Err(e) => {
                tracing::error!(instance = %rec.id, "could not terminate {} ({}), whose record went: {e}; terminate it in the provider's console", rec.name, refs.join(", "))
            }
        }
    }
}

pub(crate) fn spawn(core: std::sync::Arc<Core>) -> std::io::Result<JoinHandle<()>> {
    std::thread::Builder::new().name("folo-cloud-reaper".into()).spawn(move || {
        loop {
            core.sweep();
            if core.halt.pause(core.tuning.reaper_every) {
                return;
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{connect_test, test_offer, test_provider_info};
    use super::*;
    use crate::cloud::{Cloud, KEEP_ENDED, Tuning};
    use crate::util::rfc3339;
    use folo_api::{CloudOffer, CloudProvider};
    use folo_cloud::{Account, Provider, Values};
    use std::sync::{Arc, Mutex};

    type TermFn = Box<dyn Fn(&str) -> folo_cloud::Result<()> + Send + Sync>;

    struct TestProvider(&'static str, TermFn);
    impl Provider for TestProvider {
        fn info(&self) -> CloudProvider {
            test_provider_info(self.0, self.0)
        }
        fn check(&self, _: &Values) -> folo_cloud::Result<Account> {
            Ok(Account::default())
        }
        fn offers(&self, _: &Values) -> folo_cloud::Result<Vec<CloudOffer>> {
            Ok(vec![])
        }
        fn state(&self, _: &Values, _: &str) -> folo_cloud::Result<InstanceState> {
            Ok(InstanceState::running("http://w"))
        }
        fn find(&self, _: &Values, _: &str) -> folo_cloud::Result<Vec<String>> {
            Ok(vec![])
        }
        fn terminate(&self, _: &Values, r: &str) -> folo_cloud::Result<()> {
            (self.1)(r)
        }
    }

    #[test]
    fn a_look_that_found_the_instance_wins_over_an_empty_answer_that_ended_the_watch() {
        let dir = folo_test_support::TestDir::new("cloud-reaper-found-late");
        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        let l2 = log.clone();
        let prov = Arc::new(TestProvider(
            "rec",
            Box::new(move |r| {
                l2.lock().unwrap().push(r.into());
                Ok(())
            }),
        ));
        let cloud = Cloud::with(&dir, vec![prov], Tuning::default());
        let conn = connect_test(&cloud, "rec");
        let (core, offer) = (&cloud.core, test_offer(Some(3.6)));
        let paces = Paces { fast: Duration::from_secs(600), slow: Duration::from_secs(3600) };
        let overlap = |run: &str, age: f64, pod: &str| {
            let now = unix_now().floor();
            let i = core.ledger.create(&conn.id, "rec", run, &offer, None, None).unwrap();
            core.ledger.update(&i.id, |i| i.created = rfc3339(now - age)).unwrap();
            let i = core.ledger.unseen(&i.id, now).unwrap();
            let end = now.max(now - age + KEEP_ENDED.as_secs_f64());
            assert!(core.ledger.due(&i.id, end, paces).unwrap());
            core.answered(&i, end, Ok(vec![]));
            core.ledger.list();
            core.answered(&i, end - 1.0, Ok(vec![pod.into()]));
            i.id
        };
        let id = overlap("run_1", 3600.0, "pod-1");
        let i = core.ledger.get(&id).unwrap();
        assert_eq!(log.lock().unwrap().as_slice(), ["pod-1"]);
        assert_eq!((i.status, i.provider_ref.as_deref()), (CloudInstanceStatus::Terminated, Some("pod-1")));
        assert!(i.cost_usd.unwrap() >= 3.6 - 1e-3);
        overlap("run_2", 8.0 * 86_400.0, "pod-2");
        assert_eq!(*log.lock().unwrap(), ["pod-1", "pod-2"]);
    }

    #[test]
    fn recent_is_bounded_whatever_the_record_says() {
        let now = 1_800_000_000.0;
        for (s, want) in [
            (rfc3339(now - 240.0), true),
            (rfc3339(now - 360.0), false),
            ("yesterday".into(), false),
            (rfc3339(now + 60.0), false),
            (rfc3339(now), true),
        ] {
            assert_eq!(recent(&s, now), want);
        }
    }

    #[test]
    fn terminate_within_and_sweep_exit_promptly_on_halt() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dir = folo_test_support::TestDir::new("cloud-reaper-halt");
        let (tx, rx) = std::sync::mpsc::channel();
        let (calls, first) = (Arc::new(AtomicUsize::new(0)), Mutex::new(Some(tx)));
        let c2 = calls.clone();
        let prov = Arc::new(TestProvider(
            "fail",
            Box::new(move |_| {
                c2.fetch_add(1, Ordering::SeqCst);
                if let Some(tx) = first.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                Err(folo_cloud::Error::new(folo_cloud::ErrorKind::Unavailable, "provider busy"))
            }),
        ));
        let tuning = Tuning {
            poll: Duration::from_secs(5),
            poll_max: Duration::from_secs(10),
            release_wait: Duration::from_secs(10),
            ..Tuning::default()
        };
        let cloud = Cloud::with(&dir, vec![prov], tuning);
        let conn = connect_test(&cloud, "fail");
        let inst =
            cloud.core.ledger.create(&conn.id, "fail", "run_1", &test_offer(None), None, None).unwrap();
        cloud.core.ledger.update(&inst.id, |i| i.provider_ref = Some("pod-1".into())).unwrap();

        let (core, id, t0) = (cloud.core.clone(), inst.id.clone(), Instant::now());
        let h = std::thread::spawn(move || core.terminate_within(&id, Duration::from_secs(10)));
        rx.recv_timeout(Duration::from_secs(2)).expect("terminate_once invoked");
        cloud.core.halt.set();
        let rec = h.join().unwrap().unwrap();
        assert!(t0.elapsed() < Duration::from_secs(2) && rec.status == CloudInstanceStatus::Terminating);
        let before = calls.load(Ordering::SeqCst);
        cloud.core.sweep();
        assert_eq!(calls.load(Ordering::SeqCst), before);
    }
}
