//! Instance ledger (`cloud/instances/<id>.json`): one atomic record per launched instance, written under `cloud/.lock`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use folo_api::{CloudInstance, CloudInstanceStatus, CloudOffer};
use serde::{Deserialize, Serialize};

use super::files;
use crate::error::{Error, Result};
use crate::util::{fnv1a, parse_rfc3339, rfc3339, unique_id, unix_now};

/// Retention period for ended instance records.
pub const KEEP_ENDED: Duration = Duration::from_secs(7 * 24 * 3600);
const LOOK_HELD_S: f64 = 5.0 * 60.0;
const STARTS_WITHIN_S: f64 = 15.0 * 60.0;
const OWN_WATCHDOG_S: f64 =
    (folo_cloud::bootstrap::GRACE_S + folo_cloud::bootstrap::TERMINATE_TRIES_S) as f64;

fn ts(s: &Option<String>) -> Option<f64> {
    s.as_deref().and_then(parse_rfc3339)
}

pub(crate) struct Ledger {
    dir: PathBuf,
    lock: PathBuf,
    self_terminating: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct Record {
    #[serde(flatten)]
    instance: CloudInstance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    booted: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lifetime_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unseen_until: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    looked: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    looking: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    never_found: bool,
}

fn watch_until(r: &Record) -> Option<f64> {
    let by_life = parse_rfc3339(&r.instance.created).zip(r.lifetime_s).map(|(c, l)| c + l.max(0.0));
    let end = by_life.into_iter().chain(ts(&r.instance.deadline)).reduce(f64::max)?;
    Some(end + STARTS_WITHIN_S + OWN_WATCHDOG_S)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Watch {
    Over,
    Wait,
    Look,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Paces {
    pub fast: Duration,
    pub slow: Duration,
}

pub(crate) fn watch(due: Option<f64>, until: f64, looked: Option<f64>, now: f64, paces: Paces) -> Watch {
    if looked.is_some_and(|l| l >= until) {
        return Watch::Over;
    }
    if now >= until {
        return Watch::Look;
    }
    let every = if due.is_some_and(|d| now < d) { paces.fast } else { paces.slow };
    if looked.is_some_and(|l| l <= now && now - l < every.as_secs_f64()) { Watch::Wait } else { Watch::Look }
}

pub(crate) fn not_found(id: &str) -> Error {
    Error::not_found("instance", id)
        .hint("GET /api/cloud/instances (`folo cloud instances`, MCP cloud_instances) lists them")
}

pub(crate) fn cost(instance: &CloudInstance, now: f64, last: Option<f64>) -> Option<f64> {
    let (price, start) = (instance.offer.price_per_hour?, parse_rfc3339(&instance.created)?);
    let end = ts(&instance.ended).unwrap_or_else(|| last.map_or(now, |l| now.min(l)));
    Some(((end - start).max(0.0) / 3600.0 * price * 1e4).round() / 1e4)
}

fn is_expired(r: &Record, now: f64) -> bool {
    !r.instance.status.is_alive()
        && r.unseen_until.is_none()
        && ts(&r.instance.ended).is_some_and(|t| now - t > KEEP_ENDED.as_secs_f64())
}

fn remove_record_file(path: &Path, id: &str) {
    if let Err(e) = std::fs::remove_file(path)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!("removing the ledger record {id}: {e}");
    }
}

impl Ledger {
    pub fn new(cloud_dir: &Path, lock: PathBuf, self_terminating: Vec<String>) -> Ledger {
        Ledger { dir: cloud_dir.join("instances"), lock, self_terminating }
    }

    fn last(&self, r: &Record) -> Option<f64> {
        self.self_terminating
            .contains(&r.instance.provider)
            .then(|| Some(ts(&r.booted)? + r.lifetime_s?.max(0.0) + OWN_WATCHDOG_S))
            .flatten()
    }

    fn shown(&self, r: Record, now: f64) -> CloudInstance {
        let last = self.last(&r);
        let mut i = r.instance;
        i.cost_usd = cost(&i, now, last);
        i
    }

    fn path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn read(&self, id: &str) -> Result<Record> {
        let path = self.path(id);
        let bytes = std::fs::read(&path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => not_found(id),
            _ => Error::io(format!("reading {}: {e}", path.display())),
        })?;
        serde_json::from_slice(&bytes)
            .map_err(|e| Error::internal(format!("{} is malformed: {e}", path.display())))
    }

    fn write(&self, r: &Record) -> Result<()> {
        files::write_json_private(&self.path(&r.instance.id), r)
    }

    fn edit<T>(&self, id: &str, f: impl FnOnce(&mut Record) -> (bool, T)) -> Result<T> {
        let _lock = files::lock_io(&self.lock)?;
        let mut r = self.read(id)?;
        let (dirty, out) = f(&mut r);
        if dirty {
            self.write(&r)?;
        }
        Ok(out)
    }

    pub fn create(
        &self,
        connection_id: &str,
        provider: &str,
        run_id: &str,
        offer: &CloudOffer,
        deadline: Option<String>,
        lifetime: Option<Duration>,
    ) -> Result<CloudInstance> {
        let nonce = files::random_hex(2).map_err(|e| Error::internal(e.to_string()))?;
        let _lock = files::lock_io(&self.lock)?;
        std::fs::create_dir_all(&self.dir)
            .map_err(|e| Error::io(format!("creating {}: {e}", self.dir.display())))?;
        let id =
            unique_id("ci", fnv1a(run_id.as_bytes()) ^ unix_now().to_bits(), |id| self.path(id).exists());
        let record = Record {
            instance: CloudInstance {
                id,
                connection_id: connection_id.into(),
                provider: provider.into(),
                provider_ref: None,
                name: format!("folo-{run_id}-{nonce}"),
                run_id: Some(run_id.into()),
                offer: offer.clone(),
                status: CloudInstanceStatus::Launching,
                created: rfc3339(unix_now()),
                ended: None,
                deadline,
                cost_usd: None,
                error: None,
            },
            booted: None,
            lifetime_s: lifetime.map(|l| l.as_secs_f64()),
            unseen_until: None,
            looked: None,
            looking: None,
            never_found: false,
        };
        self.write(&record)?;
        Ok(record.instance)
    }

    pub fn get(&self, id: &str) -> Result<CloudInstance> {
        Ok(self.shown(self.read(id)?, unix_now()))
    }
    pub fn update(&self, id: &str, change: impl FnOnce(&mut CloudInstance)) -> Result<CloudInstance> {
        self.change(id, |r| change(&mut r.instance))
    }

    /// Atomically claim the first release request. A false result means the caller
    /// must not attribute an existing termination to its own cleanup.
    pub fn begin_release(&self, id: &str) -> Result<bool> {
        self.edit(id, |r| {
            if !r.instance.status.is_alive() || r.instance.status == CloudInstanceStatus::Terminating {
                return (false, false);
            }
            r.instance.status = CloudInstanceStatus::Terminating;
            r.instance.cost_usd = cost(&r.instance, unix_now(), self.last(r));
            (true, true)
        })
    }

    pub fn terminated(&self, id: &str, was_gone: bool) -> Result<CloudInstance> {
        let now = unix_now();
        self.change(id, |r| {
            (r.instance.status, r.instance.error) = (CloudInstanceStatus::Terminated, None);
            if r.instance.ended.is_none() {
                let end = self.last(r).filter(|_| was_gone).map_or(now, |l| now.min(l));
                r.instance.ended = Some(rfc3339(end));
            }
        })
    }

    pub fn booted(&self, id: &str) -> Result<CloudInstance> {
        self.booted_at(id, unix_now())
    }
    fn booted_at(&self, id: &str, at: f64) -> Result<CloudInstance> {
        self.change(id, |r| {
            r.booted.get_or_insert_with(|| rfc3339(at));
        })
    }

    pub fn unseen(&self, id: &str, now: f64) -> Result<CloudInstance> {
        self.change(id, |r| {
            (r.instance.status, r.instance.error) = (CloudInstanceStatus::Terminated, None);
            r.instance.ended = Some(r.instance.created.clone()).filter(|c| parse_rfc3339(c).is_some());
            let kept = parse_rfc3339(&r.instance.created).unwrap_or(now) + KEEP_ENDED.as_secs_f64();
            r.unseen_until = Some(rfc3339(watch_until(r).map_or(kept, |w| w.max(kept))));
            (r.looked, r.looking, r.never_found) = (None, None, true);
        })
    }

    pub fn due(&self, id: &str, now: f64, paces: Paces) -> Result<bool> {
        if self.read(id)?.unseen_until.is_none() {
            return Ok(false);
        }
        self.edit(id, |r| {
            let Some(until) = ts(&r.unseen_until) else { return (false, false) };
            if ts(&r.looking).is_some_and(|t| (now - t).abs() < LOOK_HELD_S) {
                return (false, false);
            }
            match watch(watch_until(r), until, ts(&r.looked), now, paces) {
                Watch::Wait => (false, false),
                Watch::Over => {
                    (r.unseen_until, r.looked, r.looking) = (None, None, None);
                    (true, false)
                }
                Watch::Look => {
                    r.looking = Some(rfc3339(now));
                    (true, true)
                }
            }
        })
    }

    pub fn looked(
        &self,
        id: &str,
        at: f64,
        outcome: std::result::Result<(), String>,
    ) -> Result<CloudInstance> {
        self.change(id, |r| {
            r.looking = None;
            match outcome {
                Ok(()) => {
                    (r.instance.error, r.looked) = (None, Some(rfc3339(at)));
                    if ts(&r.unseen_until).is_some_and(|u| at >= u) {
                        (r.unseen_until, r.looked) = (None, None);
                    }
                }
                Err(why) => r.instance.error = Some(why),
            }
        })
    }

    pub fn reopen(&self, id: &str, provider_ref: Option<String>) -> Result<CloudInstance> {
        self.change(id, |r| {
            if r.instance.status == CloudInstanceStatus::Terminated
                && r.instance.provider_ref.is_none()
                && (r.never_found || r.unseen_until.is_some())
            {
                (r.instance.status, r.instance.ended, r.instance.provider_ref) =
                    (CloudInstanceStatus::Terminating, None, provider_ref);
            }
        })
    }

    fn change(&self, id: &str, change: impl FnOnce(&mut Record)) -> Result<CloudInstance> {
        self.edit(id, |r| {
            change(r);
            let now = unix_now();
            if r.instance.status.is_alive() {
                (r.unseen_until, r.looked, r.looking, r.never_found) = (None, None, None, false);
            } else if r.instance.ended.is_none() {
                r.instance.ended = Some(rfc3339(now));
            }
            r.instance.cost_usd = cost(&r.instance, now, self.last(r));
            (true, r.instance.clone())
        })
    }

    pub fn remove(&self, id: &str) {
        let _lock = files::lock(&self.lock);
        remove_record_file(&self.path(id), id);
    }

    fn prune_if_expired(&self, id: &str, now: f64) -> Option<CloudInstance> {
        let Ok(_lock) = files::lock(&self.lock) else {
            return self.read(id).ok().map(|r| self.shown(r, now));
        };
        let r = self.read(id).ok()?;
        if is_expired(&r, now) {
            remove_record_file(&self.path(id), id);
            None
        } else {
            Some(self.shown(r, now))
        }
    }

    pub fn list(&self) -> Vec<CloudInstance> {
        self.list_inner(true)
    }
    pub fn list_without_pruning(&self) -> Vec<CloudInstance> {
        self.list_inner(false)
    }

    fn list_inner(&self, prune: bool) -> Vec<CloudInstance> {
        let Ok(entries) = std::fs::read_dir(&self.dir) else { return Vec::new() };
        let (now, mut out) = (unix_now(), Vec::new());
        for path in entries.flatten().map(|e| e.path()) {
            let Some(id) = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".json"))
                .filter(|id| !id.starts_with('.'))
            else {
                continue;
            };
            match self.read(id) {
                Ok(r) if is_expired(&r, now) => {
                    if prune && let Some(inst) = self.prune_if_expired(id, now) {
                        out.push(inst);
                    }
                }
                Ok(r) => out.push(self.shown(r, now)),
                Err(e) => tracing::warn!("skipping {}: {}", path.display(), e.body.message),
            }
        }
        out.sort_by(|a, b| {
            (b.status.is_alive(), &b.created, &b.id).cmp(&(a.status.is_alive(), &a.created, &a.id))
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::test_offer as offer;
    use super::*;
    use CloudInstanceStatus as St;
    use folo_test_support::TestDir;

    const PACES: Paces = Paces { fast: Duration::from_secs(600), slow: Duration::from_secs(3600) };

    fn mk_ledger(dir: &TestDir, self_term: Vec<String>) -> Ledger {
        let c = dir.join("cloud");
        Ledger::new(&c, c.join(".lock"), self_term)
    }

    fn mk(
        l: &Ledger,
        prov: &str,
        run: &str,
        price: Option<f64>,
        dl: Option<String>,
        life: Option<u64>,
    ) -> CloudInstance {
        l.create("cc_1", prov, run, &offer(price), dl, life.map(Duration::from_secs)).unwrap()
    }

    #[test]
    fn records_follow_their_instance_and_old_ones_go() {
        let dir = TestDir::new("cloud-ledger");
        let l = mk_ledger(&dir, vec![]);
        let a = mk(&l, "p", "run_1", Some(3.6), None, None);
        assert!(a.name.starts_with("folo-run_1-") && a.name.len() == "folo-run_1-".len() + 4);
        assert_eq!((a.status, a.provider_ref.as_deref()), (St::Launching, None));
        let b = mk(&l, "p", "run_2", None, None, None);
        let ended =
            l.update(&b.id, |i| (i.provider_ref, i.status) = (Some("r".into()), St::Terminated)).unwrap();
        assert!(ended.ended.is_some() && ended.cost_usd.is_none());
        assert_eq!(l.get(&b.id).unwrap().provider_ref.as_deref(), Some("r"));
        assert_eq!(l.list().into_iter().map(|i| i.id).collect::<Vec<_>>(), [a.id.clone(), b.id.clone()]);
        assert_eq!(l.get("ci_none").unwrap_err().body.code, "instance_not_found");

        let mut hr = l.get(&a.id).unwrap();
        (hr.created, hr.ended) = (rfc3339(1000.0), Some(rfc3339(4600.0)));
        assert_eq!(cost(&hr, 0.0, None), Some(3.6));

        let old = rfc3339(unix_now() - KEEP_ENDED.as_secs_f64() - 60.0);
        l.update(&b.id, |i| i.ended = Some(old)).unwrap();
        assert!(l.list().len() == 1 && l.get(&b.id).unwrap_err().body.code == "instance_not_found");
    }

    #[test]
    fn an_instance_nobody_saw_end_is_counted_to_when_it_should_have_terminated_itself() {
        let dir = TestDir::new("cloud-ledger-last");
        let (now, created) = (unix_now().floor(), unix_now().floor() - 36_000.0);
        let forgotten = |l: &Ledger, st: St, life: Option<u64>| {
            let i = mk(l, "arming", "run_1", Some(3.6), Some(rfc3339(created + 3_600.0)), life);
            l.update(&i.id, |i| (i.created, i.status) = (rfc3339(created), st)).unwrap()
        };
        let usd = |s: f64| Some((s / 3600.0 * 3.6 * 1e4).round() / 1e4);
        let ten_h = |i: &CloudInstance| i.cost_usd.unwrap() >= 35.99;
        let ended_now = |i: &CloudInstance| (now - 1.0..=unix_now() + 1.0).contains(&ts(&i.ended).unwrap());

        let l = mk_ledger(&dir, vec!["arming".into()]);
        let alive = forgotten(&l, St::Running, Some(3_600));
        assert!(ten_h(&alive));
        let alive = l.booted_at(&alive.id, created + 240.0).unwrap();
        let should = 240.0 + 3_600.0 + OWN_WATCHDOG_S;
        let c3 = (alive.cost_usd, l.list()[0].cost_usd, l.booted(&alive.id).unwrap().cost_usd);
        assert_eq!(c3, (usd(should), usd(should), usd(should)));

        l.update(&alive.id, |i| i.status = St::Terminating).unwrap();
        let gone = l.terminated(&alive.id, true).unwrap();
        assert_eq!(
            (gone.status, ts(&gone.ended), gone.cost_usd),
            (St::Terminated, Some(created + should), usd(should))
        );
        let file = std::fs::read_to_string(l.path(&alive.id)).unwrap();
        assert!(file.contains(r#""booted""#) && file.contains(r#""lifetime_s": 3600.0"#));
        let shown = serde_json::to_string(&gone).unwrap();
        assert!(!shown.contains("booted") && !shown.contains("lifetime_s"));

        let there = forgotten(&l, St::Running, Some(3_600));
        l.booted_at(&there.id, created + 240.0).unwrap();
        let there = l.terminated(&there.id, false).unwrap();
        assert!(ended_now(&there) && ten_h(&there));
        let early = mk(&l, "arming", "run_2", None, None, Some(3_600));
        l.booted(&early.id).unwrap();
        assert!(ended_now(&l.terminated(&early.id, true).unwrap()));
        let lost = forgotten(&l, St::Running, Some(3_600));
        l.booted_at(&lost.id, created + 240.0).unwrap();
        assert!(ended_now(&l.update(&lost.id, |i| i.status = St::Lost).unwrap()));

        let silent = forgotten(&l, St::Starting, Some(3_600));
        assert!(ten_h(&silent) && ten_h(&l.terminated(&silent.id, true).unwrap()));
        let no_life = forgotten(&l, St::Running, None);
        assert!(ten_h(&l.booted_at(&no_life.id, created + 240.0).unwrap()));
        let other = TestDir::new("cloud-ledger-unarmed");
        let unarmed = mk_ledger(&other, vec![]);
        let u = forgotten(&unarmed, St::Running, Some(3_600));
        assert!(ten_h(&unarmed.booted_at(&u.id, created + 240.0).unwrap()));
    }

    #[test]
    fn an_instance_never_found_is_watched_at_two_paces_and_looked_for_once_more_at_the_end() {
        let (due_t, until) = (Some(2000.0), 10_000.0);
        for (d, l, t, want) in [
            (due_t, None, 0.0, Watch::Look),
            (due_t, Some(0.0), 599.0, Watch::Wait),
            (due_t, Some(0.0), 600.0, Watch::Look),
            (due_t, Some(2000.0), 2600.0, Watch::Wait),
            (due_t, Some(2000.0), 5600.0, Watch::Look),
            (None, Some(0.0), 1800.0, Watch::Wait),
            (None, Some(0.0), 3600.0, Watch::Look),
            (due_t, Some(9_900.0), 10_000.0, Watch::Look),
            (due_t, Some(10_000.0), 10_030.0, Watch::Over),
            (due_t, Some(100.0), 1e12, Watch::Look),
            (due_t, Some(500.0), 100.0, Watch::Look),
        ] {
            assert_eq!(watch(d, until, l, t, PACES), want);
        }

        let dir = TestDir::new("cloud-ledger-unseen");
        let (l, now) = (mk_ledger(&dir, vec![]), unix_now().floor());
        let rec = |id: &str| l.read(id).unwrap();
        let kept = |id: &str| parse_rfc3339(&rec(id).instance.created).unwrap() + KEEP_ENDED.as_secs_f64();
        let until_of = |id: &str| ts(&rec(id).unseen_until);
        let is_due = |id: &str, t: f64| l.due(id, t, PACES).unwrap();
        let ok = |id: &str, t: f64| l.looked(id, t, Ok(())).unwrap();

        let i = mk(&l, "p", "run_1", Some(3.6), Some(rfc3339(now + 100.0)), None);
        assert_eq!(watch_until(&rec(&i.id)), Some(now + 100.0 + STARTS_WITHIN_S + OWN_WATCHDOG_S));
        let j = mk(&l, "p", "run_2", Some(3.6), Some(rfc3339(now + 100.0)), Some(500));
        let created = parse_rfc3339(&rec(&j.id).instance.created).unwrap();
        assert!((now..=unix_now()).contains(&created));
        assert_eq!(watch_until(&rec(&j.id)), Some(created + 500.0 + STARTS_WITHIN_S + OWN_WATCHDOG_S));
        let none = mk(&l, "p", "run_3", Some(3.6), None, None);
        assert_eq!(watch_until(&rec(&none.id)), None);

        let u = l.unseen(&i.id, now).unwrap();
        assert_eq!((u.status, u.ended.as_ref(), u.cost_usd), (St::Terminated, Some(&u.created), Some(0.0)));
        assert_eq!(until_of(&i.id), Some(kept(&i.id)));
        l.unseen(&none.id, now).unwrap();
        assert_eq!(until_of(&none.id), Some(kept(&none.id)));
        let shown = serde_json::to_string(&l.get(&i.id).unwrap()).unwrap();
        assert!(!shown.contains("unseen_until") && !shown.contains("look"));

        assert!(is_due(&i.id, now) && !is_due(&i.id, now));
        assert_eq!(
            l.looked(&i.id, now, Err("no answer".into())).unwrap().error.as_deref(),
            Some("no answer")
        );
        assert!(is_due(&i.id, now + 30.0) && ok(&i.id, now + 30.0).error.is_none());
        assert!(!is_due(&i.id, now + 60.0) && is_due(&i.id, now + 630.0));
        ok(&i.id, now + 630.0);

        assert!(is_due(&none.id, now));
        ok(&none.id, now);
        assert!(!is_due(&none.id, now + 1800.0) && is_due(&none.id, now + 3600.0));
        ok(&none.id, now + 3600.0);

        let end = kept(&i.id);
        assert!(is_due(&i.id, end));
        l.looked(&i.id, end, Err("no answer".into())).unwrap();
        assert_eq!(until_of(&i.id), Some(end));
        assert!(is_due(&i.id, end + 30.0));
        ok(&i.id, end + 30.0);
        assert!(until_of(&i.id).is_none() && !is_due(&i.id, end + 3600.0));

        l.unseen(&j.id, now).unwrap();
        let r = l.reopen(&j.id, Some("pod-9".into())).unwrap();
        assert_eq!(
            (r.status, r.ended, r.provider_ref.as_deref(), until_of(&j.id)),
            (St::Terminating, None, Some("pod-9"), None)
        );

        let k = mk(&l, "p", "run_4", None, None, None);
        let old = rfc3339(now - KEEP_ENDED.as_secs_f64() - 86_400.0);
        l.update(&k.id, |i| i.created = old).unwrap();
        l.unseen(&k.id, now).unwrap();
        assert!(l.list().iter().any(|i| i.id == k.id) && is_due(&k.id, now));
        ok(&k.id, now);
        assert!(!l.list().iter().any(|i| i.id == k.id));
    }

    #[test]
    fn a_clock_that_steps_back_neither_lets_two_looks_overlap_nor_loses_a_found_instance() {
        let dir = TestDir::new("cloud-ledger-step-back");
        let (l, now) = (mk_ledger(&dir, vec![]), unix_now().floor());
        let i = mk(&l, "p", "run_1", Some(3.6), None, None);
        l.unseen(&i.id, now).unwrap();
        assert!(l.due(&i.id, now, PACES).unwrap() && !l.due(&i.id, now - 1.0, PACES).unwrap());
        l.looked(&i.id, now, Ok(())).unwrap();

        let end = ts(&l.read(&i.id).unwrap().unseen_until).unwrap();
        assert!(l.due(&i.id, end, PACES).unwrap());
        l.looked(&i.id, end, Ok(())).unwrap();
        assert_eq!(l.read(&i.id).unwrap().unseen_until, None);
        let f = l.reopen(&i.id, Some("pod-1".into())).unwrap();
        assert_eq!((f.status, f.ended, f.provider_ref.as_deref()), (St::Terminating, None, Some("pod-1")));

        let j = mk(&l, "p", "run_2", Some(3.6), None, None);
        l.terminated(&j.id, false).unwrap();
        assert_eq!(l.reopen(&j.id, Some("pod-2".into())).unwrap().status, St::Terminated);
        let k = mk(&l, "p", "run_3", Some(3.6), None, None);
        l.unseen(&k.id, now).unwrap();
        l.reopen(&k.id, Some("pod-3".into())).unwrap();
        l.terminated(&k.id, false).unwrap();
        assert_eq!(l.reopen(&k.id, None).unwrap().status, St::Terminated);
    }

    #[test]
    fn records_of_before_the_ledger_kept_more_than_the_instance_still_read() {
        let dir = TestDir::new("cloud-ledger-old");
        let l = mk_ledger(&dir, vec!["p".into()]);
        let i = mk(&l, "p", "run_1", Some(1.0), None, None);
        let path = l.path(&i.id);
        std::fs::write(&path, serde_json::to_vec_pretty(&i).unwrap()).unwrap();
        assert_eq!((l.get(&i.id).unwrap().id, l.list().len()), (i.id.clone(), 1));
        l.booted(&i.id).unwrap();
        assert_eq!(serde_json::from_slice::<CloudInstance>(&std::fs::read(&path).unwrap()).unwrap().id, i.id);
    }

    #[test]
    fn prune_if_expired_preserves_reopened_instance_and_removes_expired_one() {
        let dir = TestDir::new("cloud-ledger-prune-toctou");
        let (l, now) = (mk_ledger(&dir, vec![]), unix_now().floor());
        let i = mk(&l, "p", "run_1", Some(1.0), None, None);
        let old = rfc3339(now - KEEP_ENDED.as_secs_f64() - 86_400.0);
        l.update(&i.id, |x| x.created = old).unwrap();
        l.unseen(&i.id, now).unwrap();
        assert!(l.due(&i.id, now, PACES).unwrap());
        l.looked(&i.id, now, Ok(())).unwrap();
        l.reopen(&i.id, Some("pod-1".into())).unwrap();
        let kept = l.prune_if_expired(&i.id, now).expect("reopened record must not be pruned");
        let got = (kept.status, kept.provider_ref.as_deref(), l.get(&i.id).unwrap().status);
        assert_eq!(got, (St::Terminating, Some("pod-1"), St::Terminating));

        let j = mk(&l, "p", "run_2", Some(1.0), None, None);
        let exp = rfc3339(now - KEEP_ENDED.as_secs_f64() - 60.0);
        l.update(&j.id, |x| (x.status, x.ended) = (St::Terminated, Some(exp))).unwrap();
        assert!(l.prune_if_expired(&j.id, now).is_none() && l.get(&j.id).is_err());
    }
}
