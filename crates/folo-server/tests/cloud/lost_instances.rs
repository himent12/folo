//! Instances whose launch's answer was lost: listed late, never listed, and the watchdog.

use std::path::Path;
use std::time::Duration;

use folo_server::api::*;
use folo_server::{RealStore, Store};
use serde_json::json;

use super::harness::{Call, Env, connect, offer, rfc3339, unix_now, until};

const WATCHDOG_AFTER_DEADLINE: f64 =
    900.0 + (folo_cloud::bootstrap::GRACE_S + folo_cloud::bootstrap::TERMINATE_TRIES_S) as f64;

fn lost_launch(home: &Path, conn: &str, id: &str, name: &str, age: f64, deadline_in: f64) {
    let now = unix_now();
    let i = json!({ "id": id, "connection_id": conn, "provider": "test", "provider_ref": null, "name": name,
                    "run_id": null, "offer": offer("cpu@test", CloudAvailability::High), "status": "launching",
                    "created": rfc3339(now - age), "deadline": rfc3339(now + deadline_in) });
    let dir = home.join("cloud/instances");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("{id}.json")), i.to_string()).unwrap();
}

fn instance(store: &RealStore, id: &str) -> Option<CloudInstance> {
    store.cloud_instances().unwrap().into_iter().find(|i| i.id == id)
}

#[test]
fn instances_listed_after_the_wait_are_still_terminated() {
    let e = Env::tuning("cloud-listed-late", |t| t.unseen_every = Duration::from_millis(100));
    let cases = [
        ("ci_four", 240.0, 3600.0),
        ("ci_six", 360.0, 3600.0),
        ("ci_hours", 7200.0, 3600.0),
        ("ci_last", 7200.0, 30.0 - WATCHDOG_AFTER_DEADLINE),
    ];
    for (id, age, deadline_in) in cases {
        let name = format!("folo-run_late-{id}");
        e.cloud.hide(&name, true);
        e.cloud.launch_raw(&name, 3600);
        lost_launch(&e.home, &e.conn.id, id, &name, age, deadline_in);
    }
    let ended = until("records looked at", || {
        let all = e.store.cloud_instances().unwrap();
        let alive = |id: &str| all.iter().find(|i| i.id == id).map(|i| i.status.is_alive());
        (alive("ci_four") == Some(true)
            && ["ci_six", "ci_hours", "ci_last"].iter().all(|i| alive(i) != Some(true)))
        .then_some(all)
    });
    assert_eq!(e.cloud.live(), 4);

    for (id, ..) in cases {
        e.cloud.hide(&format!("folo-run_late-{id}"), false);
    }
    until("every instance terminated", || (e.cloud.live() == 0).then_some(()));
    for (id, age, _) in cases {
        let i = until(id, || instance(&e.store, id).filter(|i| i.status == CloudInstanceStatus::Terminated));
        assert!(i.cost_usd.unwrap() >= age / 3600.0 * 0.36 - 1e-3 && i.error.is_none(), "{id}: {i:?}");
    }
    for i in ended.iter().filter(|i| i.id != "ci_four") {
        assert_eq!((i.ended.as_ref(), i.cost_usd), (Some(&i.created), Some(0.0)), "{i:?}");
    }
}

#[test]
fn an_instance_never_listed_ends_at_no_cost_and_is_still_looked_for_after_its_watchdog_is_due() {
    let e = Env::tuning("cloud-never-listed", |t| t.unseen_every = Duration::from_millis(100));
    let (kept, removed) = (&e.conn, connect(&e.store));
    lost_launch(&e.home, &kept.id, "ci_kept", "folo-run_never-a", 360.0, -1.0 - WATCHDOG_AFTER_DEADLINE);
    lost_launch(&e.home, &removed.id, "ci_gone", "folo-run_never-b", 360.0, 3600.0);
    for id in ["ci_kept", "ci_gone"] {
        let i = until(id, || instance(&e.store, id).filter(|i| !i.status.is_alive()));
        assert_eq!(
            (i.status, i.ended.as_ref(), i.cost_usd),
            (CloudInstanceStatus::Terminated, Some(&i.created), Some(0.0))
        );
    }
    e.store.disconnect_cloud(&removed.id).unwrap();
    let gone = until("failed look", || instance(&e.store, "ci_gone").filter(|i| i.error.is_some()));
    let msg = gone.error.unwrap();
    assert!(
        msg.contains("never listed")
            && msg.contains(&removed.id)
            && gone.status == CloudInstanceStatus::Terminated
    );
    until("looked for again", || (e.cloud.calls_with(Call::Find, "folo-run_never-a") >= 2).then_some(()));
    assert!(
        std::fs::read_to_string(e.home.join("cloud/instances/ci_kept.json"))
            .unwrap()
            .contains("unseen_until")
    );
    let kept_i = instance(&e.store, "ci_kept").unwrap();
    assert_eq!(
        (kept_i.status, kept_i.cost_usd, kept_i.error),
        (CloudInstanceStatus::Terminated, Some(0.0), None)
    );
    e.store.disconnect_cloud(&kept.id).unwrap();
}

#[test]
fn a_failed_look_for_a_never_found_instance_is_made_again_at_the_next_sweep() {
    let e = Env::new("cloud-look-failed");
    let name = "folo-run_flaky-a1b2";
    e.cloud.script_find(name, &[2], &[]);
    lost_launch(&e.home, &e.conn.id, "ci_flaky", name, 360.0, 3600.0);
    until("third look", || (e.cloud.calls_with(Call::Find, name) >= 3).then_some(()));
    let i = until("error cleared", || instance(&e.store, "ci_flaky").filter(|i| i.error.is_none()));
    assert_eq!((i.status, i.cost_usd), (CloudInstanceStatus::Terminated, Some(0.0)));
}

#[test]
fn an_instance_listed_after_its_watchdog_was_due_is_still_found_and_terminated() {
    let e = Env::new("cloud-listed-later");
    let name = "folo-run_later-a1b2";
    e.cloud.launch_raw(name, 3600);
    e.cloud.script_find(name, &[], &[1]);
    lost_launch(&e.home, &e.conn.id, "ci_later", name, 7200.0, -60.0 - WATCHDOG_AFTER_DEADLINE);
    until("instance terminated", || (e.cloud.live() == 0).then_some(()));
    let i = until("record", || {
        instance(&e.store, "ci_later").filter(|i| i.status == CloudInstanceStatus::Terminated)
    });
    assert!(i.cost_usd.unwrap() >= 2.0 * 0.36 - 1e-3, "{i:?}");
}

#[test]
fn the_watch_ends_only_with_a_last_look_that_succeeds() {
    let e = Env::new("cloud-last-look");
    let name = "folo-run_old-a1b2";
    e.cloud.script_find(name, &[2], &[]);
    lost_launch(&e.home, &e.conn.id, "ci_old", name, 8.0 * 86_400.0, -8.0 * 86_400.0);
    until("record pruned", || instance(&e.store, "ci_old").is_none().then_some(()));
    assert_eq!(e.cloud.calls_with(Call::Find, name), 3);
}
