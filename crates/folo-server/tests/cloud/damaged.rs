//! Damaged checkpoints: none costs a machine, none replaces an earlier good copy, and a lost `best.folo` alone does not
//! lose a finished run.

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use folo_server::Store;
use folo_server::api::*;
use serde_json::json;

use super::common::dir_names_opt;
use super::harness::{Call, Damage, Env, cloud_run, log_of, phase, resume, until};

#[test]
fn a_damaged_checkpoint_is_refused_before_anything_is_rented() {
    let e = Env::tuning("cloud-damaged-resume", |t| t.max_preemption_retries = 0);
    let run = e.start_synced(2);
    e.cloud.kill(0);
    e.assert_lost(&run.id, 1, "");
    let last = e.weights(&run.id).join("last.folo");
    let good = std::fs::read(&last).unwrap();
    let half = good.len() / 2;
    let mut zeros = good.clone();
    zeros[half..].fill(0);

    let before = (e.run(&run.id), e.metrics(&run.id));
    let unreadable = "weights/last.folo is damaged";
    let cases: [(&[u8], &str); 3] = [
        (&good[..half], unreadable),
        (&[], unreadable),
        (&zeros, "weights/last.folo does not match its checksum"),
    ];
    for (damaged, why) in cases {
        std::fs::write(&last, damaged).unwrap();
        let err = e.store.resume_run(&run.id, &Default::default()).unwrap_err();
        assert_eq!((err.status.as_u16(), err.body.code.as_str()), (422, "invalid_weights"));
        assert!(err.body.message.contains(why), "{}", err.body.message);
        assert!(err.body.hint.unwrap().contains("start a new run"));
        assert_eq!((e.run(&run.id), e.metrics(&run.id)), before);
    }
    assert_eq!((e.cloud.calls(Call::Launch), e.instances().len()), (1, 1));
}

#[test]
fn a_lost_machine_is_not_replaced_for_a_damaged_checkpoint() {
    let e = Env::new("cloud-damaged-replacement");
    let run = e.start_synced(2);
    let last = e.weights(&run.id).join("last.folo");
    let good = std::fs::read(&last).unwrap();
    std::fs::write(&last, &good[..good.len() / 2]).unwrap();
    e.cloud.kill(0);
    let lost = e.assert_lost(&run.id, 1, "no incomplete weights/last.folo is available to auto-resume from");
    assert!(lost.error.unwrap().contains("weights/last.folo is damaged"));
    assert_eq!(lost.epoch, 1);
}

fn zero_second_half(part: &mut [u8]) {
    let half = part.len() / 2;
    part[half..].fill(0);
}

/// The step counters are the first tensors. With zeros there, the file is refused before its checksum is compared.
fn zero_step_counters(part: &mut [u8]) {
    if part.get(8..).is_some_and(|p| p.starts_with(br#"{"__metadata__""#)) {
        let data = 8 + u64::from_le_bytes(part[..8].try_into().unwrap()) as usize;
        part[data..data + 16].fill(0);
    }
}

#[test]
fn a_damaged_copy_never_replaces_the_last_good_checkpoint() {
    let e = Env::new("cloud-damaged-copy");
    let damage = |how: Option<Damage>| *e.cloud.gates.damage.lock().unwrap() = how;
    damage(Some(zero_second_half));
    e.cloud.hold_epochs(true);
    let run = e.start(3);
    let weights = e.weights(&run.id);
    let last = weights.join("last.folo");
    let told = || {
        let said = "copying weights/last.folo (retried later): the copy arrived damaged";
        log_of(&e.store, &run.id).iter().filter(|l| l.message.contains(said)).count()
    };
    until("the first copy", || (told() == 1 || last.exists()).then_some(()));
    assert!(!last.exists() && e.run(&run.id).cloud.unwrap().synced.is_none());

    damage(None);
    e.store.stop_run(&run.id).unwrap();
    assert_eq!(e.finish(&run.id).status, RunStatus::Stopped);
    let good = std::fs::read(&last).unwrap();

    // While the worker trains, and then again at the end of the run.
    damage(Some(zero_step_counters));
    resume(&e.store, &run.id, json!({}));
    until("the second damaged copy", || (told() == 2).then_some(()));
    assert!(std::fs::read(&last).unwrap() == good);
    e.store.stop_run(&run.id).unwrap();
    let failed = e.finish(&run.id);
    assert_eq!((failed.status, failed.error_code.as_deref()), (RunStatus::Failed, Some("cloud_sync_failed")));
    let error = failed.error.unwrap();
    assert!(error.contains("copying weights/last.folo: the copy arrived damaged"), "{error}");
    assert_eq!((e.cloud.calls(Call::Launch), e.cloud.live()), (2, 0));
    assert!(std::fs::read(&last).unwrap() == good);
    let mut kept = dir_names_opt(&weights);
    kept.sort();
    assert_eq!(kept, ["best.folo", "last.folo"]);
}

/// Every `best.folo` from a worker arrives damaged, and `last.folo` intact.
pub(super) fn damage_best(e: &Env) {
    e.cloud.gates.best_only.store(true, Ordering::SeqCst);
    *e.cloud.gates.damage.lock().unwrap() = Some(zero_second_half);
}

/// A finished run of 2 epochs whose `last.folo` is here, and whose `best.folo` is not sent before `weights` opens.
fn held_at_best(e: &Env) -> String {
    let gates = &e.cloud.gates;
    gates.best_only.store(true, Ordering::SeqCst);
    gates.weights.store(true, Ordering::SeqCst);
    let id = e.start(2).id;
    until("the copy of best.folo", || (gates.weights_held.load(Ordering::SeqCst) > 0).then_some(()));
    id
}

fn open_weights(e: &Env) {
    e.cloud.gates.weights.store(false, Ordering::SeqCst);
}

fn worker_weights(e: &Env) -> PathBuf {
    let run = e.cloud.worker(0).list_runs().unwrap().remove(0).id;
    e.dir.join("workers/pod-1/runs").join(run).join("weights")
}

fn last_epoch(e: &Env, id: &str) -> u64 {
    let last = folo_vision::train::open_checkpoint(&e.weights(id).join("last.folo")).unwrap();
    last.checkpoint().unwrap().epoch
}

/// The run has a model although `best.folo` was lost, and its log says why it is `last.folo`.
pub(super) fn assert_last_is_the_model(e: &Env, id: &str, lost: &str) -> (Run, Model) {
    let run = e.finish(id);
    assert_eq!((run.status, &run.error, &run.error_code), (RunStatus::Completed, &None, &None));
    assert_eq!(dir_names_opt(&e.weights(id)), ["last.folo"]);
    assert_eq!(last_epoch(e, id), u64::from(run.epoch));
    let model = e.store.get_model(run.model_id.as_deref().unwrap()).unwrap();
    assert!(model.id.ends_with("-last"));
    let warned: Vec<_> = log_of(&e.store, id).into_iter().filter(|l| l.level == LogLevel::Warn).collect();
    let said = &warned.iter().find(|l| l.message.starts_with("copying weights/best.folo: ")).unwrap().message;
    assert!(said.contains(lost), "{said}");
    assert!(said.contains(&format!("its model is weights/last.folo from its last epoch, {}", run.epoch)));
    assert_eq!(e.cloud.live(), 0);
    (run, model)
}

fn assert_sync_failed(e: &Env, id: &str, why: &[&str]) {
    let run = e.finish(id);
    assert_eq!((run.status, run.error_code.as_deref()), (RunStatus::Failed, Some("cloud_sync_failed")));
    assert!(run.error.as_deref().unwrap().starts_with(&why.join("; ")), "{:?}", run.error);
    assert_eq!(e.cloud.live(), 0);
}

const BEST_DAMAGED: &str = "copying weights/best.folo: the copy arrived damaged";
const BEST_GONE: &str = "copying weights/best.folo: the worker no longer offers it";

#[test]
fn a_finished_run_that_loses_only_its_best_weights_keeps_its_last_ones() {
    let e = Env::new("cloud-damaged-best");
    damage_best(&e);
    // It ends early, because no epoch of this tiny run improves on the first one.
    let config = TrainConfig { patience: Some(1), ..cloud_run(&e.ds, &e.conn.id, 4) };
    let id = e.store.create_run(config).unwrap().id;
    let (run, model) = assert_last_is_the_model(&e, &id, "the copy arrived damaged");
    assert_eq!((run.epoch, run.epochs, run.best.unwrap().epoch), (2, 4, 1));
    assert!(model.metrics.is_some());
    assert!(e.logged(&id, "The best epoch was 1, so the lost weights may have been better"));
}

#[test]
fn a_machine_lost_during_the_copy_of_the_best_weights_does_not_lose_the_run() {
    let e = Env::new("cloud-lost-best");
    let id = held_at_best(&e);
    e.cloud.kill(0);
    open_weights(&e);
    assert_last_is_the_model(&e, &id, "");
    assert_eq!(e.cloud.calls(Call::Launch), 1);
}

#[test]
fn best_weights_that_vanish_on_the_worker_are_lost_too() {
    let e = Env::new("cloud-vanished-best");
    let id = held_at_best(&e);
    std::fs::remove_file(worker_weights(&e).join("best.folo")).unwrap();
    open_weights(&e);
    assert_last_is_the_model(&e, &id, "the worker no longer offers it");
}

#[test]
fn a_stopped_run_that_loses_its_best_weights_fails() {
    let e = Env::new("cloud-stopped-best");
    let id = e.start_synced(2).id;
    damage_best(&e);
    e.store.stop_run(&id).unwrap();
    assert_sync_failed(&e, &id, &[BEST_DAMAGED]);
    assert_eq!((last_epoch(&e, &id), e.run(&id).model_id), (1, None));
}

#[test]
fn a_lost_best_beside_an_older_best_fails_the_run() {
    for damaged in [true, false] {
        let e = Env::new("cloud-older-best");
        let id = held_at_best(&e);
        // As after a resume, with the best weights of the part before it.
        let (last, older) = (e.weights(&id).join("last.folo"), e.weights(&id).join("best.folo"));
        std::fs::copy(&last, &older).unwrap();
        if damaged {
            damage_best(&e);
        } else {
            std::fs::remove_file(worker_weights(&e).join("best.folo")).unwrap();
        }
        open_weights(&e);
        assert_sync_failed(&e, &id, &[if damaged { BEST_DAMAGED } else { BEST_GONE }]);
        assert!(std::fs::read(&older).unwrap() == std::fs::read(&last).unwrap());
        assert_eq!(last_epoch(&e, &id), 2);
    }
}

#[test]
fn a_finished_run_whose_weights_all_vanish_fails_beside_an_earlier_checkpoint() {
    let e = Env::new("cloud-vanished-weights");
    let id = e.start_synced(2).id;
    e.cloud.gates.weights.store(true, Ordering::SeqCst);
    e.cloud.hold_epochs(false);
    until("the collection", || (phase(&e.run(&id)) == CloudPhase::Collecting).then_some(()));
    for file in ["last.folo", "best.folo"] {
        std::fs::remove_file(worker_weights(&e).join(file)).unwrap();
    }
    open_weights(&e);
    assert_sync_failed(&e, &id, &[&BEST_GONE.replace("best", "last"), BEST_GONE]);
    assert_eq!(last_epoch(&e, &id), 1);
}
