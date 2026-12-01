//! Whole runs, resumes, stops before training, and refused and lost launches.

use std::sync::atomic::Ordering;

use folo_cloud::ErrorKind;
use folo_server::Store;
use folo_server::api::*;
use folo_server::store::MetricsQuery;
use serde_json::json;

use super::harness::{
    Call, Env, Fault, epochs, finished, log_of, logged, phase, record, resume, run_of, steps, until,
};

#[test]
fn a_cloud_run_trains_on_an_instance_mirrors_it_and_releases_it() {
    let e = Env::new("cloud-run");
    assert_eq!((e.conn.account.as_deref(), e.conn.balance_usd), (Some("tester@example.com"), Some(12.5)));

    e.cloud.hold(Call::Launch);
    let run = e.start(2);
    assert_eq!((run.status, run.queue_position), (RunStatus::Queued, None));
    let c = run.cloud.clone().unwrap();
    assert_eq!(
        (c.phase, c.provider.as_str(), c.offer.id.as_str()),
        (CloudPhase::Provisioning, "test", "cpu@test")
    );
    let events = record(&e.store, &run.id);
    e.cloud.release(Call::Launch);
    let done = finished(&e.store, &run.id);
    let events = events.join().unwrap();
    assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &run.id));

    let (mut phases, mut running_at) = (Vec::new(), None);
    for ev in &events {
        match ev {
            RunEvent::Cloud(c) if phases.last() != Some(&c.phase) => phases.push(c.phase),
            RunEvent::Status(s) if s.status == RunStatus::Running => running_at = Some(phases.clone()),
            _ => {}
        }
    }
    assert_eq!(
        (phases, running_at.unwrap().last().copied()),
        (CloudPhase::ALL.to_vec(), Some(CloudPhase::Training))
    );
    let c = done.cloud.clone().unwrap();
    assert_eq!((c.phase, c.ended_in), (CloudPhase::Released, Some(CloudPhase::Collecting)));
    assert!(c.instance_id.is_some() && c.deadline.is_some() && c.synced.is_some() && c.cost_usd.is_some());

    // Worker ran locally on its device; metrics, logs, and samples match.
    let worker = e.cloud.worker(0);
    let w = worker.list_runs().unwrap().remove(0);
    assert!(w.config.compute.is_none() && w.config.device == "auto" && w.name.contains(&run.id));
    assert_eq!(
        (done.device.as_str(), done.steps_per_epoch, &done.resolved),
        (w.device.as_str(), w.steps_per_epoch, &w.resolved)
    );
    let all = MetricsQuery::default();
    let (local, remote) =
        (e.store.run_metrics(&run.id, &all).unwrap(), worker.run_metrics(&w.id, &all).unwrap());
    assert_eq!((steps(&local), epochs(&local), &local), ((1..=4).collect::<Vec<_>>(), vec![1, 2], &remote));
    let here = log_of(&e.store, &run.id);
    let mut rest = here.iter();
    for line in log_of(&worker, &w.id) {
        assert!(rest.any(|l| *l == line), "missing worker line: {}", line.message);
    }
    for part in ["launching Test GPU at Test cloud", "uploading the dataset tiny", "copied weights/last.folo"]
    {
        assert!(here.iter().any(|l| l.message.contains(part)), "no `{part}`");
    }
    assert!(here.iter().any(|l| l.message.starts_with("terminated the instance; it cost about $")));
    for ep in [1, 2] {
        let (a, b) =
            (e.store.run_samples(&run.id, Some(ep)).unwrap(), worker.run_samples(&w.id, Some(ep)).unwrap());
        assert_eq!(a.samples.len(), b.samples.len());
        for (x, y) in a.samples.iter().zip(&b.samples) {
            assert_eq!(
                (&x.image_id, &x.truth, &x.pred, &x.dataset_id),
                (&y.image_id, &y.truth, &y.pred, &e.ds.id)
            );
            e.store.image(&e.ds.id, &x.image_id, None).unwrap();
        }
    }

    let model = done.model_id.clone().unwrap();
    for id in [model.clone(), format!("{model}-last")] {
        assert_eq!(e.store.get_model(&id).unwrap().run_id.as_deref(), Some(run.id.as_str()));
    }
    let weights = e.weights(&run.id);
    until("only two weights files", || {
        let mut names: Vec<String> = std::fs::read_dir(&weights)
            .unwrap()
            .map(|x| x.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        (names == ["best.folo", "last.folo"]).then_some(())
    });
    assert_eq!((e.cloud.live(), e.cloud.calls(Call::Terminate)), (0, 1));
    let instances = e.store.cloud_instances().unwrap();
    assert_eq!(instances.len(), 1);
    let i = &instances[0];
    assert_eq!(
        (i.status, i.run_id.as_deref(), i.provider_ref.as_deref()),
        (CloudInstanceStatus::Terminated, Some(run.id.as_str()), Some("pod-1"))
    );
    assert!(i.cost_usd.is_some() && i.ended.is_some() && i.name.starts_with(&format!("folo-{}-", run.id)));
}

#[test]
fn a_lost_or_stopped_run_resumes_on_a_new_instance_and_then_here() {
    let e = Env::tuning("cloud-resume", |t| t.max_preemption_retries = 0);
    e.cloud.hold_epochs(true);
    let run = e.start(3);
    e.wait_synced(&run.id);
    e.cloud.kill(0);
    let lost = finished(&e.store, &run.id);
    assert_eq!(
        (lost.status, lost.error_code.as_deref(), e.cloud.live()),
        (RunStatus::Failed, Some("cloud_instance_lost"), 0)
    );
    assert!(e.weights(&run.id).join("last.folo").is_file());

    // Resume on a new instance, stop after epoch 2.
    let resumed = resume(&e.store, &run.id, json!({}));
    assert_eq!((resumed.status, phase(&resumed)), (RunStatus::Queued, CloudPhase::Provisioning));
    until("epoch 2 here", || {
        Some(run_of(&e.store, &run.id)).filter(|r| {
            r.best.is_some()
                && r.epoch >= 2
                && e.store.run_metrics(&run.id, &MetricsQuery::default()).unwrap().epochs.len() == 2
        })
    });
    e.store.stop_run(&run.id).unwrap();
    let again = finished(&e.store, &run.id);
    assert_eq!(
        (again.status, again.epoch, phase(&again), e.store.cloud_instances().unwrap().len()),
        (RunStatus::Stopped, 2, CloudPhase::Released, 2)
    );
    assert!(logged(&e.store, &run.id, "uploading the checkpoint weights/last.folo"));

    // Resume locally (`compute: null`).
    e.cloud.hold_epochs(false);
    let here = resume(&e.store, &run.id, json!({ "compute": null }));
    assert!(here.config.compute.is_none() && here.cloud.is_none());
    let done = finished(&e.store, &run.id);
    assert_eq!((done.status, done.epoch, e.cloud.live()), (RunStatus::Completed, 3, 0));
    let m = e.store.run_metrics(&run.id, &MetricsQuery::default()).unwrap();
    assert_eq!((steps(&m), epochs(&m)), ((1..=6).collect::<Vec<_>>(), vec![1, 2, 3]));
}

#[test]
fn a_stop_before_training_releases_at_once() {
    let e = Env::new("cloud-early-stop");
    let stopped = |phase_now: CloudPhase, hold: &dyn Fn(), go: &dyn Fn()| {
        hold();
        let run = e.start(2);
        until(&format!("{phase_now:?}"), || {
            (phase(&run_of(&e.store, &run.id)) == phase_now
                && (phase_now != CloudPhase::Provisioning || e.cloud.calls(Call::Launch) > 0))
                .then_some(())
        });
        assert_eq!(e.store.stop_run(&run.id).unwrap().status, RunStatus::Stopping);
        go();
        let done = finished(&e.store, &run.id);
        assert_eq!((done.status, done.model_id.as_deref(), e.cloud.live()), (RunStatus::Stopped, None, 0));
        assert!(logged(&e.store, &run.id, "stopped before the worker trained"));
    };
    stopped(CloudPhase::Provisioning, &|| e.cloud.hold(Call::Launch), &|| e.cloud.release(Call::Launch));
    stopped(CloudPhase::Booting, &|| e.cloud.hold(Call::State), &|| e.cloud.release(Call::State));
    let g = e.cloud.gates.clone();
    stopped(CloudPhase::Syncing, &|| g.uploads.store(true, Ordering::SeqCst), &|| {
        g.uploads.store(false, Ordering::SeqCst)
    });
    let all = e.store.cloud_instances().unwrap();
    assert!(all.len() == 3 && all.iter().all(|i| i.status == CloudInstanceStatus::Terminated));
}

#[test]
fn refused_and_lost_launches() {
    let e = Env::new("cloud-launch");

    e.cloud.fail(Call::Launch, Fault::Fail(ErrorKind::Refused), 1);
    let done = finished(&e.store, &e.start(1).id);
    assert_eq!((done.status, done.error_code.as_deref()), (RunStatus::Failed, Some("cloud_refused")));
    assert!(done.cloud.unwrap().instance_id.is_none() && e.store.cloud_instances().unwrap().is_empty());

    e.cloud.fail(Call::Launch, Fault::LostAnswer, 1);
    let r2 = e.start(1);
    let done = finished(&e.store, &r2.id);
    assert_eq!((done.status, e.cloud.calls(Call::Launch), e.cloud.live()), (RunStatus::Completed, 2, 0));
    assert!(logged(&e.store, &r2.id, "but the instance exists; using it"));

    e.cloud.fail(Call::Launch, Fault::LostAnswer, 1);
    e.cloud.fail(Call::Find, Fault::Fail(ErrorKind::Unavailable), 1);
    assert_eq!(finished(&e.store, &e.start(1).id).error_code.as_deref(), Some("cloud_unavailable"));
    until("lost launch released", || (e.cloud.live() == 0).then_some(()));
}

#[test]
fn a_lost_launch_that_the_provider_lists_late_is_still_terminated() {
    let e = Env::new("cloud-late-listing");
    e.cloud.fail(Call::Launch, Fault::LostAnswer, 1);
    e.cloud.fail(Call::Find, Fault::Hidden, usize::MAX);
    assert_eq!(finished(&e.store, &e.start(1).id).error_code.as_deref(), Some("cloud_unavailable"));
    assert_eq!(e.cloud.live(), 1);
    let all = e.store.cloud_instances().unwrap();
    assert_eq!((all.len(), all[0].status), (1, CloudInstanceStatus::Terminating));
    e.cloud.clear(Call::Find);
    let i = until("instance terminated", || {
        e.store.cloud_instances().unwrap().into_iter().find(|i| i.status == CloudInstanceStatus::Terminated)
    });
    assert_eq!((e.cloud.live(), i.error), (0, None));
}
