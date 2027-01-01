//! Damaged checkpoints: none costs a machine, and none replaces an earlier good copy.

use folo_server::Store;
use folo_server::api::*;
use serde_json::json;

use super::common::dir_names_opt;
use super::harness::{Call, Damage, Env, log_of, resume, until};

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
