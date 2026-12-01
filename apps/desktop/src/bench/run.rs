//! Contestants: which models and coding agents can run on a benchmark, running one, and stopping an entry.

use folo_ui::Context;

use super::merge::upsert_entry;
use super::state::Contender;
use crate::api::*;
use crate::app::FoloApp;
use crate::store::{Load, better_model};
use crate::ui::Tone;

fn class_key(s: &str) -> String {
    s.trim().to_lowercase()
}

/// A model can run on a benchmark when it knows at least one of its classes (case-insensitive).
pub fn model_fits(model: &[String], bench: &[String]) -> bool {
    model.iter().any(|m| bench.iter().any(|b| class_key(b) == class_key(m)))
}

/// A model can teach a loop on a benchmark when its classes match in the same order.
pub fn model_teaches(model: &[String], bench: &[String]) -> bool {
    model.len() == bench.len() && model.iter().zip(bench).all(|(m, b)| class_key(m) == class_key(b))
}

impl FoloApp {
    /// The server runs coding agents (`agent_labeling`).
    pub fn agents_on(&self) -> bool {
        self.store.features.iter().any(|f| f == FEATURE_AGENT_LABELING)
    }

    /// Loads the server's coding agents and labeling jobs, once each.
    pub fn ensure_agents(&mut self, cx: &mut Context<Self>) {
        if !self.agents_on() {
            return;
        }
        if self.bench.agents.needs_fetch() {
            self.bench.agents = Load::Loading;
            self.fetch(cx, |api| api.label_agents(), |this, r, _| this.bench.agents = r.into());
        }
        if self.bench.jobs.needs_fetch() {
            self.bench.jobs = Load::Loading;
            self.fetch(cx, |api| api.label_jobs(), |this, r, _| this.bench.jobs = r.into());
        }
    }

    /// The agents installed on the server's machine.
    pub fn bench_agents(&self) -> Vec<LabelAgent> {
        self.bench
            .agents
            .ready()
            .map(|l| l.iter().filter(|a| a.available).cloned().collect())
            .unwrap_or_default()
    }

    /// Runs the picked contestant on a benchmark.
    pub fn run_bench_model(&mut self, bench: &str, cx: &mut Context<Self>) {
        let Some(b) = self.bench_by_id(bench).cloned() else { return };
        let Some(who) = self.bench_run_model(&b) else { return };
        if self.bench.starting {
            return;
        }
        self.bench.starting = true;
        let contestant = match who {
            Contender::Model(model_id) => BenchContestantSpec::Model { model_id },
            Contender::Agent(agent) => BenchContestantSpec::Agent { agent, model: None, effort: None },
        };
        let req = StartBenchEntry { contestant, name: None, max_images: None, conditions: None };
        let (a, b, since) = (bench.to_string(), bench.to_string(), self.bench.ev_seq);
        self.fetch(
            cx,
            move |api| api.start_bench_entry(&a, &req),
            move |this, r, cx| {
                this.bench.starting = false;
                match r {
                    Ok(e) => {
                        let name = e.name.clone();
                        this.apply_entry(&b, e, since);
                        this.toast(
                            Tone::Info,
                            format!("{name} started"),
                            Some("It appears on the leaderboard as it runs.".into()),
                            cx,
                        );
                        this.refresh_benches(cx);
                    }
                    Err(e) => {
                        this.toast(Tone::Danger, "Couldn't start the entry", Some(e.message.into()), cx)
                    }
                }
            },
        );
    }

    /// Who Run would start on `b`: the picked contestant while valid, else the best model or first agent.
    pub fn bench_run_model(&self, b: &Bench) -> Option<Contender> {
        let options = self.bench_contenders(b);
        self.bench
            .run_model
            .as_ref()
            .filter(|c| options.contains(c))
            .cloned()
            .or_else(|| options.into_iter().next())
    }

    /// Everyone the leaderboard of `b` can run: fitting models (same-dataset first, best first), then agents.
    pub fn bench_contenders(&self, b: &Bench) -> Vec<Contender> {
        let dataset = match &b.source {
            _ if super::create::is_generated_source(&b.source) => None,
            BenchSource::Dataset { dataset_id, .. } => Some(dataset_id.as_str()),
            BenchSource::LabelJob { .. } => None,
        };
        let mut models: Vec<&Model> = self
            .store
            .models
            .ready()
            .into_iter()
            .flatten()
            .filter(|m| model_fits(&m.classes, &b.classes))
            .collect();
        let elsewhere = |m: &Model| dataset.is_none_or(|d| self.store.model_dataset(m) != Some(d));
        models.sort_by(|a, b| elsewhere(a).cmp(&elsewhere(b)).then_with(|| better_model(a, b)));
        models
            .into_iter()
            .map(|m| Contender::Model(m.id.clone()))
            .chain(self.bench_agents().into_iter().map(|a| Contender::Agent(a.id)))
            .collect()
    }

    /// Applies an entry the server answered with, unless a newer stream event arrived since `since`.
    pub fn apply_entry(&mut self, bench: &str, e: BenchEntry, since: u64) {
        if self.bench.touched.get(&e.id).is_some_and(|&s| s > since) {
            return;
        }
        self.touch(&e.id);
        if let Some(list) = self.bench.entries.get_mut(bench).and_then(|l| l.ready_mut()) {
            upsert_entry(list, e);
        }
    }

    pub(super) fn stop_bench_item<T: Send + 'static>(
        &mut self,
        bench: &str,
        id: &str,
        err_title: &'static str,
        req: impl FnOnce(&dyn Backend, &str, &str) -> ApiResult<T> + Send + 'static,
        apply: fn(&mut Self, &str, T, u64),
        cx: &mut Context<Self>,
    ) {
        if !self.bench.busy.insert(id.to_string()) {
            return;
        }
        let (a, i1, b, i2, since) =
            (bench.to_string(), id.to_string(), bench.to_string(), id.to_string(), self.bench.ev_seq);
        self.fetch(
            cx,
            move |api| req(api, &a, &i1),
            move |this, r, cx| {
                this.bench.busy.remove(&i2);
                match r {
                    Ok(item) => apply(this, &b, item, since),
                    Err(e) => this.toast(Tone::Danger, err_title, Some(e.message.into()), cx),
                }
            },
        );
        cx.notify();
    }

    /// Stops a queued or running entry.
    pub fn stop_bench_entry(&mut self, bench: &str, entry: &str, cx: &mut Context<Self>) {
        self.stop_bench_item(
            bench,
            entry,
            "Couldn't stop the entry",
            |api, b, e| api.stop_bench_entry(b, e),
            Self::apply_entry,
            cx,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_match_as_the_server_matches_them() {
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let bench = names(&["Person", "car", "dog"]);
        assert!(model_fits(&names(&["cat", " person "]), &bench));
        assert!(!model_fits(&names(&["circle", "square"]), &bench));
        assert!(model_teaches(&names(&["person", "Car", "dog"]), &bench));
        assert!(!model_teaches(&names(&["car", "person", "dog"]), &bench));
        assert!(!model_teaches(&names(&["person", "car"]), &bench));
    }
}
