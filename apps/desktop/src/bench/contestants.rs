//! Contestants, improvement loops, and deletion: matching models/agents, running/stopping entries
//! and loops, and confirming benchmark/entry/loop deletion.

use folo_ui::Context;

use super::forms::{SourceChoice, SourceId, SourcePick, is_generated_source};
use super::sync::{route_bench, upsert_entry, upsert_loop};
use super::{Contender, LOOP_EPOCHS, LOOP_GENERATIONS, NewLoopForm};
use crate::api::*;
use crate::app::{FoloApp, Route};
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

/// Whether `picked`'s loop pool overlaps the source frozen into benchmark `b`.
pub fn loop_pool_overlaps(b: &Bench, picked: &SourcePick) -> bool {
    !is_generated_source(&b.source)
        && match (picked, &b.source) {
            (SourcePick::Dataset { id, .. }, BenchSource::Dataset { dataset_id, split }) => {
                id == dataset_id && split.unwrap_or(Split::Val) == Split::Train
            }
            (SourcePick::Job { id, .. }, BenchSource::LabelJob { job_id }) => id == job_id,
            _ => false,
        }
}

/// Whether `picked` comes from the same source frozen into `b` and has no more pool images than `b`.
pub fn loop_pool_likely_empty(b: &Bench, picked: &SourcePick) -> bool {
    loop_pool_overlaps(b, picked) && picked.pool_images() <= b.images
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
            BenchSource::Dataset { dataset_id, .. } if !is_generated_source(&b.source) => {
                Some(dataset_id.as_str())
            }
            _ => None,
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

    fn apply_bench_item<T>(
        &mut self,
        id: &str,
        since: u64,
        item: T,
        map: fn(&mut super::BenchState) -> &mut std::collections::HashMap<String, Load<Vec<T>>>,
        bench: &str,
        upsert: fn(&mut Vec<T>, T),
    ) {
        if self.bench.touched.get(id).is_some_and(|&s| s > since) {
            return;
        }
        self.touch(id);
        if let Some(list) = map(&mut self.bench).get_mut(bench).and_then(|l| l.ready_mut()) {
            upsert(list, item);
        }
    }

    /// Applies an entry the server answered with, unless a newer stream event arrived since `since`.
    pub fn apply_entry(&mut self, bench: &str, e: BenchEntry, since: u64) {
        let id = e.id.clone();
        self.apply_bench_item(&id, since, e, |s| &mut s.entries, bench, upsert_entry);
    }

    /// Applies a loop the server answered with, unless a newer stream event arrived since `since`.
    pub fn apply_loop(&mut self, bench: &str, l: BenchLoop, since: u64) {
        let id = l.id.clone();
        self.apply_bench_item(&id, since, l, |s| &mut s.loops, bench, upsert_loop);
    }

    fn stop_bench_item<T: Send + 'static>(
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

    /// Stops a running loop.
    pub fn stop_bench_loop(&mut self, bench: &str, id: &str, cx: &mut Context<Self>) {
        self.stop_bench_item(
            bench,
            id,
            "Couldn't stop the loop",
            |api, b, l| api.stop_bench_loop(b, l),
            Self::apply_loop,
            cx,
        );
    }

    /// The New loop form's teacher was deleted while the form was open.
    pub fn loop_teacher_deleted(&self) -> bool {
        self.bench
            .new_loop
            .as_ref()
            .and_then(|f| f.teacher.as_ref())
            .is_some_and(|id| self.store.models.ready().is_some_and(|l| !l.iter().any(|m| m.id == *id)))
    }

    /// The models that can teach a loop on `b` (its classes, in its order), newest first.
    pub fn bench_teachers(&self, b: &Bench) -> Vec<Model> {
        self.store
            .models
            .ready()
            .into_iter()
            .flatten()
            .filter(|m| model_teaches(&m.classes, &b.classes))
            .cloned()
            .collect()
    }

    /// Opens the New loop form for the benchmark on screen.
    pub fn open_new_loop(&mut self, cx: &mut Context<Self>) {
        self.ensure_agents(cx);
        let Some(bench) = route_bench(&self.route).map(str::to_string) else { return };
        let b = self.bench_by_id(&bench).cloned();
        let teachers = b.as_ref().map(|b| self.bench_teachers(b)).unwrap_or_default();
        let best = self.bench.entries.get(&bench).and_then(|l| l.ready()).and_then(|l| {
            l.iter().filter(|e| e.status == BenchEntryStatus::Done).find_map(|e| match &e.contestant {
                BenchContestant::Model { model_id, .. } if teachers.iter().any(|m| &m.id == model_id) => {
                    Some(model_id.clone())
                }
                _ => None,
            })
        });
        let sources = self.bench_sources();
        let usable =
            |s: &SourcePick| s.pool_images() > 0 && b.as_ref().is_none_or(|b| !loop_pool_likely_empty(b, s));
        let own = b.as_ref().and_then(|b| match &b.source {
            BenchSource::Dataset { dataset_id, .. } if !is_generated_source(&b.source) => {
                Some(SourceId::Dataset(dataset_id.clone()))
            }
            _ => None,
        });
        let pool = own
            .filter(|own| sources.iter().any(|s| s.id() == *own && usable(s)))
            .or_else(|| sources.iter().find(|s| usable(s)).map(SourcePick::id))
            .or_else(|| sources.first().map(SourcePick::id));
        self.bench.form_seq += 1;
        self.bench.new_loop = Some(NewLoopForm {
            bench,
            seq: self.bench.form_seq,
            teacher: best.or_else(|| teachers.first().map(|m| m.id.clone())),
            pool,
            generations: 0,
            epochs: 1,
            submitting: false,
            error: None,
        });
        cx.notify();
    }

    /// Starts the loop the New loop form describes.
    pub fn submit_new_loop(&mut self, bench: &str, cx: &mut Context<Self>) {
        let sources = self.bench_sources();
        let choice = self.source_choice(&sources, self.bench.new_loop.as_ref().and_then(|f| f.pool.as_ref()));
        let teacher_gone = self.loop_teacher_deleted();
        let Some(f) = self.bench.new_loop.as_mut().filter(|f| !f.submitting) else { return };
        let req = (|| -> Result<StartBenchLoop, &'static str> {
            let teacher = match f.teacher.clone() {
                Some(_) if teacher_gone => return Err("Its teacher was deleted: pick another"),
                Some(t) => t,
                None => return Err("Pick a teacher: a model of this server"),
            };
            let pool = match choice {
                SourceChoice::At(i) => &sources[i],
                SourceChoice::Missing => {
                    return Err("Add a dataset or labeling job first: the teacher labels its images");
                }
                SourceChoice::Deleted => return Err("Its pool was deleted: pick another"),
            };
            if pool.pool_images() == 0 {
                return Err("That pool has no images: pick another");
            }
            Ok(StartBenchLoop {
                name: None,
                teacher,
                pool: pool.source(Split::Train),
                generations: Some(LOOP_GENERATIONS[f.generations]),
                min_confidence: None,
                student: BenchStudent { epochs: Some(LOOP_EPOCHS[f.epochs]), ..BenchStudent::default() },
            })
        })();
        let req = match req {
            Ok(req) => req,
            Err(why) => {
                f.error = Some(ApiError::new("invalid_body", why));
                cx.notify();
                return;
            }
        };
        f.submitting = true;
        f.error = None;
        let (seq, a, b, since) = (f.seq, bench.to_string(), bench.to_string(), self.bench.ev_seq);
        self.fetch(
            cx,
            move |api| api.start_bench_loop(&a, &req),
            move |this, r, cx| {
                let mine = |f: &NewLoopForm| f.seq == seq && f.bench == b;
                match r {
                    Ok(l) => {
                        this.bench.new_loop.take_if(|f| mine(f));
                        let name = l.name.clone();
                        this.apply_loop(&b, l, since);
                        this.toast(
                            Tone::Info,
                            format!("{name} started"),
                            Some(
                                "Its generations appear on its benchmark's Loops tab as they finish.".into(),
                            ),
                            cx,
                        );
                        this.refresh_benches(cx);
                    }
                    Err(e) => match this.bench.new_loop.as_mut().filter(|f| mine(f)) {
                        Some(f) => {
                            f.submitting = false;
                            f.error = Some(e);
                        }
                        None => {
                            this.toast(Tone::Danger, "Couldn't start the loop", Some(e.message.into()), cx)
                        }
                    },
                }
            },
        );
        cx.notify();
    }

    /// Deletes what [`BenchState::confirm_delete`] names: an entry or loop of a benchmark, or the
    /// benchmark itself (which then closes).
    ///
    /// [`BenchState::confirm_delete`]: super::BenchState::confirm_delete
    pub fn confirm_bench_delete(&mut self, cx: &mut Context<Self>) {
        let Some((bench, item)) = self.bench.confirm_delete.take() else { return };
        let key = item.clone().unwrap_or_else(|| bench.clone());
        if !self.bench.busy.insert(key.clone()) {
            return;
        }
        let is_loop = item.as_deref().is_some_and(|id| self.has_bench_loop(&bench, id));
        let (b, i) = (bench.clone(), item.clone());
        self.fetch(
            cx,
            move |api| match &i {
                None => api.delete_bench(&b),
                Some(id) if is_loop => api.delete_bench_loop(&b, id),
                Some(id) => api.delete_bench_entry(&b, id),
            },
            move |this, r, cx| {
                this.bench.busy.remove(&key);
                match (r, &item) {
                    (Ok(()), None) => {
                        this.forget(&bench);
                        let s = &mut this.bench;
                        if let Some(list) = s.list.ready_mut() {
                            list.retain(|x| x.id != bench);
                        }
                        s.entries.remove(&bench);
                        s.loops.remove(&bench);
                        s.previews.remove(&bench);
                        s.compare.remove(&bench);
                        s.results.retain(|(b, _), _| *b != bench);
                        s.entry_images.retain(|(b, _), _| *b != bench);
                        s.expanded_errors.retain(|(b, _)| *b != bench);
                        s.plan_preview_sev.retain(|(b, _), _| *b != bench);
                        s.pinned_entry.take_if(|(b, _)| *b == bench);
                        s.selected_entry_image.take_if(|(b, _, _)| *b == bench);
                        s.design.take_if(|d| d.bench == bench);
                        s.new_loop.take_if(|f| f.bench == bench);
                        s.external.take_if(|f| f.bench == bench);
                        if route_bench(&this.route) == Some(bench.as_str()) {
                            this.route_pending = Some(Route::Benches);
                        }
                        this.toast(Tone::Info, "Benchmark deleted", None, cx);
                    }
                    (Ok(()), Some(id)) => {
                        this.forget(id);
                        this.remove_bench_item(&bench, id);
                        let pair = (bench.clone(), id.clone());
                        let s = &mut this.bench;
                        s.results.remove(&pair);
                        s.entry_images.remove(&pair);
                        s.expanded_errors.remove(&pair);
                        s.pinned_entry.take_if(|(b, e)| *b == bench && e == id);
                        s.selected_entry_image.take_if(|(b, e, _)| *b == bench && e == id);
                        if matches!(&this.route, Route::BenchEntry(b, e) if *b == bench && e == id) {
                            this.route_pending = Some(Route::Bench(bench.clone()));
                        }
                        this.refresh_benches(cx);
                    }
                    (Err(e), _) => this.toast(Tone::Danger, "Couldn't delete it", Some(e.message.into()), cx),
                }
            },
        );
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::tests::{drive, open};
    use crate::bench::BenchTab;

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

    #[test]
    fn loop_default_pools_avoid_frozen_sources_and_keep_usable_pools() {
        let (mut app, window) = open();
        drive(&mut app, window, |this, _, cx| {
            this.ensure_benches(cx);
            this.ensure_agents(cx);
        });
        app.run_until_idle();
        app.frame(window.into());

        let open_loop = |this: &mut FoloApp,
                         id: &str,
                         source,
                         images: Option<u64>,
                         cx: &mut folo_ui::Context<FoloApp>| {
            let mut b = this.bench.list.ready().unwrap()[0].clone();
            (b.id, b.source) = (id.into(), source);
            if let Some(n) = images {
                b.images = n;
            }
            this.bench.list.ready_mut().unwrap().push(b);
            this.route = Route::Bench(id.into());
            this.open_new_loop(cx);
            this.bench.new_loop.as_ref().unwrap().pool.clone()
        };

        let benches = drive(&mut app, window, |this, _, _| this.bench.list.ready().unwrap().clone());
        for b in benches {
            let BenchSource::Dataset { dataset_id, .. } = &b.source else { continue };
            drive(&mut app, window, |this, _, cx| {
                this.route = Route::Bench(b.id.clone());
                this.open_new_loop(cx);
                assert_eq!(
                    this.bench.new_loop.as_ref().unwrap().pool,
                    Some(SourceId::Dataset(dataset_id.clone())),
                    "{}",
                    b.name
                );
            });
        }

        let ds0_id = drive(&mut app, window, |this, _, cx| {
            let sources = this.bench_sources();
            let job = sources.iter().map(SourcePick::id).find(|id| matches!(id, SourceId::Job(_)));
            let Some(SourceId::Job(job_id)) = job.clone() else { panic!("a demo job with labeled images") };
            let pool = open_loop(this, "bn_job", BenchSource::LabelJob { job_id }, None, cx);
            assert_ne!(pool, job);
            assert_eq!(pool, sources.first().map(SourcePick::id));

            let ds0 = this.store.datasets.ready().unwrap()[0].clone();
            let pool = open_loop(
                this,
                "bn_train_full",
                BenchSource::Dataset { dataset_id: ds0.id.clone(), split: Some(Split::Train) },
                Some(ds0.splits.train),
                cx,
            );
            assert_ne!(pool, Some(SourceId::Dataset(ds0.id.clone())));
            this.bench.new_loop.as_mut().unwrap().pool = Some(SourceId::Dataset(ds0.id.clone()));
            ds0.id
        });
        drive(&mut app, window, |this, _, cx| {
            this.bench.tab = BenchTab::Loops;
            this.focus.borrow_mut().clear();
            cx.notify();
        });
        app.frame(window.into());
        drive(&mut app, window, |this, _, _| {
            assert!(this.focus.borrow().contains_key("bench-loop-start"));
            let b = this.bench_by_id("bn_train_full").unwrap();
            let mut pick = this
                .bench_sources()
                .into_iter()
                .find(|s| s.id() == SourceId::Dataset(ds0_id.clone()))
                .unwrap();
            assert!(loop_pool_likely_empty(b, &pick));
            if let SourcePick::Dataset { splits, .. } = &mut pick {
                splits.train += 10;
            }
            assert!(!loop_pool_likely_empty(b, &pick));

            let mut jb = b.clone();
            (jb.source, jb.images) = (BenchSource::LabelJob { job_id: "lb_partial".into() }, 10);
            let job_pick = |name: &str, images| SourcePick::Job {
                id: "lb_partial".into(),
                name: name.into(),
                labeled: 10,
                images,
            };
            assert!(!loop_pool_likely_empty(&jb, &job_pick("partial", 15)));
            assert!(loop_pool_likely_empty(&jb, &job_pick("full", 10)));
        });
    }
}
