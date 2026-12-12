//! Training loop: polling/mirroring the worker run, handling stop/deadline/preemption, and updating instance cost.

use std::time::Instant;

use folo_api::{CloudInstanceStatus, Run};
use folo_client::{Client, encode};
use folo_cloud::InstanceState;

use crate::cloud::state::Outcome;
use crate::util::{rfc3339, unix_now};

use super::{ATTEMPTS, COST_EVERY, Exec, Halt, failed};

impl Exec {
    pub(super) fn train(&mut self, client: &Client) -> std::result::Result<Outcome, Halt> {
        let run_id = self.private.run_id.clone().expect("a training cloud run has a worker run");
        let t = self.core.tuning.clone();
        let (mut stop_requested_at, mut stop_acked, mut stop_warned, mut time_up) =
            (None, false, false, false);
        let (mut wait, mut unreachable, mut gone) = (t.poll, None::<Instant>, None::<Instant>);
        let (mut answered, mut cost_at) = (false, Instant::now());
        let mut watch = super::swarm::Supervision::new(t.swarm_check_every);
        let mut swarm_halt = None;
        let end = loop {
            self.reap_copy();
            if self.core.halt.is_on() {
                return Err(Halt::LetGo);
            }
            if self.instance_ended() {
                return Err(self.lost_by_hand());
            }
            let stopping = self.is_stopping();
            if stop_requested_at.is_none() && !stopping && !self.past_deadline() {
                swarm_halt = self.supervise_swarm(&mut watch);
            }
            if stop_requested_at.is_none() && (stopping || self.past_deadline() || swarm_halt.is_some()) {
                time_up = !stopping && swarm_halt.is_none();
                if time_up {
                    self.warn(format!("the time limit of {} is up; stopping the worker's run", self.hours()));
                }
                stop_requested_at = Some(Instant::now());
            }
            if let Some(requested_at) = stop_requested_at {
                let stop_deadline = requested_at + t.lost_grace;
                if Instant::now() >= stop_deadline {
                    if unreachable.is_some_and(|u| u.elapsed() >= t.lost_grace / 2) {
                        return Err(failed(
                            "cloud_instance_lost",
                            "the worker stopped answering before the run could be stopped and collected; the \
                             weights copied so far stay (resume the run to continue from them)",
                        ));
                    }
                    if let Ok(Some(end)) = self.mirror(client, &run_id) {
                        self.clear_unanswered();
                        break Some(end);
                    }
                    self.warn("the worker's run did not stop in time; collecting what it has");
                    break None;
                }
                if !stop_acked {
                    let attempts = if stop_warned { 1 } else { ATTEMPTS };
                    stop_acked = self.try_stop(client, &run_id, attempts, stop_deadline, &mut stop_warned)?;
                }
            }
            let mirrored = self.mirror(client, &run_id);
            if mirrored.is_ok() {
                self.clear_unanswered();
            }
            match mirrored {
                Ok(Some(end)) => break Some(end),
                Ok(None) => {
                    if unreachable.is_some() {
                        self.info("the worker answers again");
                    }
                    if !std::mem::replace(&mut answered, true)
                        && let Some(id) = &self.private.instance_id
                    {
                        let _ = self.core.ledger.booted(id);
                    }
                    (wait, unreachable, gone) = (t.poll, None, None);
                    if let Some(req_at) = stop_requested_at
                        && !stop_acked
                        && Instant::now() < req_at + t.lost_grace
                    {
                        stop_acked =
                            self.try_stop(client, &run_id, 1, req_at + t.lost_grace, &mut stop_warned)?;
                    }
                }
                Err(e) if e.code() == "run_not_found" => {
                    let msg = "the worker no longer has the run (its server restarted or was replaced)";
                    return Err(self.preempt_or_lost(stop_requested_at.is_none(), msg.into(), msg.into()));
                }
                Err(e) => {
                    if unreachable.is_none() {
                        let now = rfc3339(unix_now());
                        self.entry.update_cloud(|c| {
                            c.unanswered_since.get_or_insert(now);
                        });
                        self.warn(format!(
                            "the worker did not answer ({e}); the run goes on there, asking again"
                        ));
                    }
                    let since = *unreachable.get_or_insert_with(Instant::now);
                    wait = (wait * 2).min(t.poll_max);
                    let lost = match self.instance_state() {
                        Some(state) => {
                            if state.is_lost() {
                                gone.get_or_insert_with(Instant::now);
                            } else {
                                gone = None;
                            }
                            gone.is_some_and(|g| g.elapsed() >= t.lost_grace)
                        }
                        None => self.private.instance_id.is_none() && since.elapsed() >= t.lost_grace,
                    };
                    if lost {
                        let base = format!("the worker stopped answering ({e}) and its instance is gone");
                        return Err(self.preempt_or_lost(
                            stop_requested_at.is_none(),
                            base.clone(),
                            format!("{base}; the weights copied so far stay (resume the run to continue from them)"),
                        ));
                    }
                }
            }
            if cost_at.elapsed() >= COST_EVERY {
                if let Some(cost) = self.cost() {
                    self.entry.update_cloud(|c| c.cost_usd = Some(cost));
                }
                cost_at = Instant::now();
            }
            self.wait(wait)?;
        };
        let outcome = self.collect(client, &run_id, end, time_up)?;
        if outcome.status != folo_api::RunStatus::Completed
            && let Some(halt) = swarm_halt
        {
            return Err(halt);
        }
        if outcome.status == folo_api::RunStatus::Failed && self.follower_lost()? {
            let msg = "a Colab swarm worker disappeared";
            return Err(self.preempt_or_lost(stop_requested_at.is_none(), msg.into(), msg.into()));
        }
        Ok(outcome)
    }

    pub(super) fn instance_state(&self) -> Option<InstanceState> {
        let provider_ref = self.core.ledger.get(self.private.instance_id.as_ref()?).ok()?.provider_ref?;
        self.c.provider.state(&self.c.connection.values(), &provider_ref).ok()
    }

    pub(super) fn instance_ended(&self) -> bool {
        self.private.instance_id.iter().chain(&self.private.swarm_instances).any(|id| {
            self.core.ledger.get(id).is_ok_and(|i| {
                matches!(
                    i.status,
                    CloudInstanceStatus::Terminating
                        | CloudInstanceStatus::Terminated
                        | CloudInstanceStatus::Lost
                )
            })
        })
    }

    pub(super) fn lost_by_hand(&self) -> Halt {
        failed(
            "cloud_instance_lost",
            "the instance was terminated by hand before the run ended; the weights copied so far stay (resume the \
             run to continue from them)",
        )
    }

    fn try_stop(
        &self,
        client: &Client,
        run_id: &str,
        attempts: u32,
        deadline: Instant,
        warned: &mut bool,
    ) -> std::result::Result<bool, Halt> {
        for attempt in 1..=attempts {
            match client.post_empty::<Run>(&format!("/runs/{}/stop", encode(run_id))) {
                Ok(_) => return Ok(true),
                Err(e) if e.code() == "run_not_active" => return Ok(true),
                Err(e) => {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if e.is_transient() && attempt < attempts && !rem.is_zero() {
                        self.wait(self.core.tuning.poll.min(rem))?;
                        continue;
                    }
                    if !std::mem::replace(warned, true) {
                        self.warn(format!("asking the worker to stop the run: {e}"));
                    }
                    return Ok(false);
                }
            }
        }
        *warned = true;
        Ok(false)
    }
}
