//! Damaged checkpoints: none costs a machine, none replaces an earlier good copy, and a lost `best.folo` alone does not
//! lose a finished run.

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use folo_server::Store;
use folo_server::api::*;
use serde_json::json;

use super::common::dir_names_opt;
use super::harness::{Call, Damage, Env, cloud_run, log_of, phase, resume, until};

fn zero_second_half(part: &mut [u8]) {
    let half = part.len() / 2;
    part[half..].fill(0);
}

fn zero_step_counters(part: &mut [u8]) {
    if part.get(8..).is_some_and(|p| p.starts_with(br#"{"__metadata__""#)) {
        let data = 8 + u64::from_le_bytes(part[..8].try_into().unwrap()) as usize;
        part[data..data + 16].fill(0);
    }
}

/// Every `best.folo` from a worker arrives damaged, and `last.folo` intact.
pub(super) fn damage_best(e: &Env) {
    e.cloud.gates.best_only.store(true, Ordering::SeqCst);
    *e.cloud.gates.damage.lock().unwrap() = Some(zero_second_half);
}

fn held_at_best(e: &Env) -> String {
    let g = &e.cloud.gates;
    g.best_only.store(true, Ordering::SeqCst);
    g.weights.store(true, Ordering::SeqCst);
    let id = e.start(2).id;
    until("copy best.folo", || (g.weights_held.load(Ordering::SeqCst) > 0).then_some(()));
    id
}

fn worker_weights(e: &Env) -> PathBuf {
    let run = e.cloud.worker(0).list_runs().unwrap().remove(0).id;
    e.dir.join("workers/pod-1/runs").join(run).join("weights")
}

fn last_epoch(e: &Env, id: &str) -> u64 {
    folo_vision::train::open_checkpoint(&e.weights(id).join("last.folo")).unwrap().checkpoint().unwrap().epoch
}

/// The run has a model although `best.folo` was lost, and its log says why it is `last.folo`.
pub(super) fn assert_last_is_the_model(e: &Env, id: &str, lost: &str) -> (Run, Model) {
    let run = e.finish(id);
    assert_eq!(
        (run.status, &run.error, &run.error_code, e.cloud.live()),
        (RunStatus::Completed, &None, &None, 0)
    );
    assert_eq!(
        (dir_names_opt(&e.weights(id)), last_epoch(e, id)),
        (vec!["last.folo".into()], u64::from(run.epoch))
    );
    let model = e.store.get_model(run.model_id.as_deref().unwrap()).unwrap();
    assert!(model.id.ends_with("-last"));
    let warned = log_of(&e.store, id)
        .into_iter()
        .find(|l| l.level == LogLevel::Warn && l.message.starts_with("copying weights/best.folo: "))
        .unwrap()
        .message;
    assert!(
        warned.contains(lost)
            && warned.contains(&format!("its model is weights/last.folo from its last epoch, {}", run.epoch)),
        "{warned}"
    );
    (run, model)
}

fn assert_sync_failed(e: &Env, id: &str, why: &[&str]) {
    let run = e.finish(id);
    assert_eq!(
        (run.status, run.error_code.as_deref(), e.cloud.live()),
        (RunStatus::Failed, Some("cloud_sync_failed"), 0)
    );
    assert!(run.error.as_deref().unwrap().starts_with(&why.join("; ")), "{:?}", run.error);
}

const BEST_DAMAGED: &str = "copying weights/best.folo: the copy arrived damaged";
const BEST_GONE: &str = "copying weights/best.folo: the worker no longer offers it";

#[test]
fn damaged_checkpoint_refusals_and_copy_protection() {
    // 1. Truncated/empty/bad-checksum last.folo is refused before launching; damaged checkpoint blocks auto-replace.
    let e = Env::tuning("cloud-damaged-resume", |t| t.max_preemption_retries = 0);
    let run = e.start_synced(2);
    e.cloud.kill(0);
    e.assert_lost(&run.id, 1, "");
    let last = e.weights(&run.id).join("last.folo");
    let good = std::fs::read(&last).unwrap();
    let half = good.len() / 2;
    let mut zeros = good.clone();
    zeros[half..].fill(0);
    for (damaged, why) in [(&good[..half], "is damaged"), (&zeros[..], "does not match its checksum")] {
        std::fs::write(&last, damaged).unwrap();
        let err = e.store.resume_run(&run.id, &Default::default()).unwrap_err();
        assert!(
            err.status.as_u16() == 422
                && err.body.code == "invalid_weights"
                && err.body.message.contains(why)
        );
    }
    assert_eq!(e.cloud.calls(Call::Launch), 1);

    let er = Env::new("cloud-damaged-replacement");
    let rr = er.start_synced(2);
    let rlast = er.weights(&rr.id).join("last.folo");
    let rgood = std::fs::read(&rlast).unwrap();
    std::fs::write(&rlast, &rgood[..rgood.len() / 2]).unwrap();
    er.cloud.kill(0);
    assert!(
        er.assert_lost(&rr.id, 1, "no incomplete weights/last.folo").error.unwrap().contains("is damaged")
    );

    // 2. Damaged incoming copies never overwrite the last good checkpoint.
    let ec = Env::new("cloud-damaged-copy");
    let damage = |how: Option<Damage>| *ec.cloud.gates.damage.lock().unwrap() = how;
    damage(Some(zero_second_half));
    ec.cloud.hold_epochs(true);
    let rc = ec.start(3);
    let clast = ec.weights(&rc.id).join("last.folo");
    let told = || {
        log_of(&ec.store, &rc.id).iter().filter(|l| l.message.contains("the copy arrived damaged")).count()
    };
    until("first damaged copy", || (told() == 1 || clast.exists()).then_some(()));
    assert!(!clast.exists());
    damage(None);
    ec.store.stop_run(&rc.id).unwrap();
    assert_eq!(ec.finish(&rc.id).status, RunStatus::Stopped);
    let cgood = std::fs::read(&clast).unwrap();

    damage(Some(zero_step_counters));
    resume(&ec.store, &rc.id, json!({}));
    until("second damaged copy", || (told() == 2).then_some(()));
    ec.store.stop_run(&rc.id).unwrap();
    assert_sync_failed(&ec, &rc.id, &["copying weights/last.folo: the copy arrived damaged"]);
    assert_eq!(std::fs::read(&clast).unwrap(), cgood);
}

#[test]
fn lost_or_damaged_best_weights_fallback_and_sync_failures() {
    // 1. Finished run losing only best.folo (damaged / lost machine / vanished) falls back to last.folo.
    let e = Env::new("cloud-damaged-best");
    damage_best(&e);
    let id =
        e.store.create_run(TrainConfig { patience: Some(1), ..cloud_run(&e.ds, &e.conn.id, 4) }).unwrap().id;
    let (run, model) = assert_last_is_the_model(&e, &id, "the copy arrived damaged");
    assert!((run.epoch, run.best.unwrap().epoch) == (2, 1) && model.metrics.is_some());

    let e3 = Env::new("cloud-vanished-best");
    let id3 = held_at_best(&e3);
    std::fs::remove_file(worker_weights(&e3).join("best.folo")).unwrap();
    e3.cloud.gates.weights.store(false, Ordering::SeqCst);
    assert_last_is_the_model(&e3, &id3, "the worker no longer offers it");

    // 2. Stopped run losing best, older-best conflict, and all-vanished weights fail with cloud_sync_failed.
    let e4 = Env::new("cloud-stopped-best");
    let id4 = e4.start_synced(2).id;
    damage_best(&e4);
    e4.store.stop_run(&id4).unwrap();
    assert_sync_failed(&e4, &id4, &[BEST_DAMAGED]);

    let e5 = Env::new("cloud-older-best");
    let id5 = held_at_best(&e5);
    std::fs::copy(e5.weights(&id5).join("last.folo"), e5.weights(&id5).join("best.folo")).unwrap();
    damage_best(&e5);
    e5.cloud.gates.weights.store(false, Ordering::SeqCst);
    assert_sync_failed(&e5, &id5, &[BEST_DAMAGED]);

    let e6 = Env::new("cloud-vanished-all");
    let id6 = e6.start_synced(2).id;
    e6.cloud.gates.weights.store(true, Ordering::SeqCst);
    e6.cloud.hold_epochs(false);
    until("collecting", || (phase(&e6.run(&id6)) == CloudPhase::Collecting).then_some(()));
    for f in ["last.folo", "best.folo"] {
        std::fs::remove_file(worker_weights(&e6).join(f)).unwrap();
    }
    e6.cloud.gates.weights.store(false, Ordering::SeqCst);
    assert_sync_failed(&e6, &id6, &[&BEST_GONE.replace("best", "last"), BEST_GONE]);
}
