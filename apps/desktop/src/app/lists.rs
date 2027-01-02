//! Ticketed dataset/model/run list fetching, lazy `folo2-*` arch probing, and deletion cleanup.

use folo_ui::Context;

use crate::api::*;
use crate::arch::ModelArch;
use crate::store::*;

use super::connection::drop_textures;
use super::{Cx, FoloApp};

#[derive(Debug, PartialEq)]
enum ArchProbe {
    Model(String),
    RunCli(String),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum List {
    Datasets,
    Models,
    Runs,
}

#[derive(Default)]
pub struct ListTickets {
    seq: u64,
    installed: [u64; 3],
    changed: [u64; 3],
    model_reports: std::collections::HashMap<String, u64>,
    arch_probes: std::collections::HashMap<(bool, String), u64>,
    detail_installed: std::collections::HashMap<String, u64>,
    detail_in_flight: std::collections::HashMap<String, u64>,
    in_flight: [Vec<u64>; 3],
    retrying: [u64; 3],
}

impl ListTickets {
    crate::impl_fns! {
        pub fn ask(&mut self) -> u64 => { self.seq += 1; self.seq };
        pub fn list_installed(&self, list: List) -> u64 => self.installed[list as usize];
        /// Evaluation and calibration share a ticket for the current version of a checkpoint.
        pub(super) fn model_report_ticket(&mut self, id: &str) -> u64 => if let Some(&t) = self.model_reports.get(id) { t } else { let t = self.ask(); self.model_reports.insert(id.into(), t); t };
        /// Whether a result still belongs to the checkpoint in the model list.
        pub(super) fn model_report_current(&self, id: &str, ticket: u64) -> bool => self.model_reports.get(id) == Some(&ticket);
        /// Starts an architecture probe ticket for a model (`is_run = false`) or run (`is_run = true`).
        pub(super) fn start_arch_probe(&mut self, is_run: bool, id: &str) -> u64 => { let t = self.ask(); self.arch_probes.insert((is_run, id.to_string()), t); t };
        /// Consumes an architecture probe ticket if it is still the active probe for `(is_run, id)`.
        pub(super) fn finish_arch_probe(&mut self, is_run: bool, id: &str, ticket: u64) -> bool => { let k = (is_run, id.to_string()); if self.arch_probes.get(&k) == Some(&ticket) { self.arch_probes.remove(&k); true } else { false } };
        pub(super) fn forget_arch_probe(&mut self, is_run: bool, id: &str) => { self.arch_probes.remove(&(is_run, id.to_string())); };
        pub fn start_detail(&mut self, id: &str) -> u64 => { let t = self.ask(); self.detail_in_flight.insert(id.to_string(), t); t };
        pub fn detail_in_flight_older_than(&self, id: &str, list_ticket: u64) -> bool => self.detail_in_flight.get(id).is_some_and(|&t| t < list_ticket);
        pub fn finish_detail(&mut self, id: &str, ticket: Option<u64>) => if ticket.is_none_or(|t| self.detail_in_flight.get(id) == Some(&t)) { self.detail_in_flight.remove(id); };
        pub fn note_detail(&mut self, id: &str, ticket: u64) => { self.finish_detail(id, Some(ticket)); let e = self.detail_installed.entry(id.to_string()).or_insert(0); *e = (*e).max(ticket); };
        pub fn detail_ticket(&self, id: &str) -> u64 => self.detail_installed.get(id).copied().unwrap_or(0);
        pub fn forget_detail(&mut self, id: &str) => { self.detail_installed.remove(id); self.detail_in_flight.remove(id); };
        pub fn start(&mut self, list: List) -> u64 => { let t = self.ask(); self.in_flight[list as usize].push(t); t };
        pub fn refresh_if_idle(&mut self, list: List) -> Option<u64> => { let i = list as usize; (self.retrying[i] == 0 && !self.pending(list)).then(|| self.start(list)) };
        /// Whether an answer that would still count is under way.
        fn pending(&self, list: List) -> bool => self.in_flight[list as usize].iter().any(|&t| self.current(list, t));
        pub fn current(&self, list: List, ticket: u64) -> bool => ticket > self.installed[list as usize] && ticket > self.changed[list as usize];
        pub fn installed(&mut self, list: List, ticket: u64) => self.installed[list as usize] = ticket;
        pub fn changed(&mut self, list: List) => self.changed[list as usize] = self.seq;
        pub fn retry(&mut self, list: List) -> Option<u64> => (self.retrying[list as usize] == 0).then(|| { let t = self.start(list); self.retrying[list as usize] = t; t });
        pub fn answered(&mut self, list: List, ticket: u64) => { if self.retrying[list as usize] == ticket { self.retrying[list as usize] = 0; } self.in_flight[list as usize].retain(|&t| t != ticket); };
    }
    pub fn restart(&mut self, list: List) {
        self.changed(list);
        self.in_flight[list as usize].clear();
        self.retrying[list as usize] = 0;
        if list == List::Models {
            self.model_reports.clear();
            self.arch_probes.retain(|(is_run, _), _| *is_run);
        }
        if list == List::Runs {
            self.arch_probes.retain(|(is_run, _), _| !*is_run);
        }
        if list == List::Datasets {
            self.detail_installed.clear();
            self.detail_in_flight.clear();
        }
    }
}

crate::impl_fns! {
    fn copy_dataset_summary(dst: &mut Dataset, src: &Dataset) => { (dst.name, dst.path, dst.format, dst.classes, dst.splits) = (src.name.clone(), src.path.clone(), src.format, src.classes.clone(), src.splits); };
    fn load_state<T>(l: &Load<T>) -> (bool, bool, bool) => (l.needs_fetch(), l.ready().is_some(), l.error().is_some());
}

macro_rules! list_slot_mut {
    ($self:expr, $list:expr, |$s:ident| $body:expr) => {
        match $list {
            List::Datasets => {
                let $s = &mut $self.store.datasets;
                $body
            }
            List::Models => {
                let $s = &mut $self.store.models;
                $body
            }
            List::Runs => {
                let $s = &mut $self.store.runs;
                $body
            }
        }
    };
}

impl FoloApp {
    crate::impl_fns! {
        /// Returns `(needs_fetch, ready, failed)` for `list`.
        pub(super) fn list_state(&self, list: List) -> (bool, bool, bool) => match list { List::Datasets => load_state(&self.store.datasets), List::Models => load_state(&self.store.models), List::Runs => load_state(&self.store.runs) };
        pub(super) fn set_list_idle(&mut self, list: List) => list_slot_mut!(self, list, |s| *s = Load::Idle);
        pub(super) fn set_list_loading(&mut self, list: List) => list_slot_mut!(self, list, |s| *s = Load::Loading);
        pub(super) fn fetch_list(&mut self, list: List, cx: &mut Cx<'_>) => if !self.hold_loading { let t = self.list_tickets.start(list); self.fetch_list_as(list, t, cx); };
        pub(super) fn refresh_list_if_idle(&mut self, list: List, cx: &mut Cx<'_>) => if !self.hold_loading && self.list_state(list).1 && let Some(t) = self.list_tickets.refresh_if_idle(list) { self.fetch_list_as(list, t, cx); };
        pub(super) fn retry_list(&mut self, list: List, cx: &mut Cx<'_>) => if !self.hold_loading && let Some(t) = self.list_tickets.retry(list) { self.fetch_list_as(list, t, cx); };
        pub fn restart_lists(&mut self) => for list in [List::Datasets, List::Models, List::Runs] { self.list_tickets.restart(list); };
        pub(super) fn changed_here(&mut self, list: List, cx: &mut Cx<'_>) => { self.list_tickets.changed(list); let (needs_fetch, _, failed) = self.list_state(list); if !needs_fetch && !failed { self.fetch_list(list, cx); } };
        pub(crate) fn effective_dataset<'a>(&'a self, d: &'a Dataset) -> &'a Dataset => self.store.dataset.get(&d.id).and_then(|l| l.ready()).unwrap_or(d);
        pub(super) fn sync_dataset_summary(&mut self, fresh: &Dataset) => if let Some(item) = self.store.datasets.ready_mut().and_then(|l| l.iter_mut().find(|d| d.id == fresh.id)) { copy_dataset_summary(item, fresh); };
    }

    fn take_list_answer<T>(&mut self, list: List, ticket: u64, r: ApiResult<T>) -> Option<T> {
        let loaded = self.list_state(list).1;
        self.list_tickets.answered(list, ticket);
        if !self.list_tickets.current(list, ticket) {
            return None;
        }
        match r {
            Ok(v) => {
                self.list_tickets.installed(list, ticket);
                Some(v)
            }
            Err(e) => {
                if !loaded {
                    list_slot_mut!(self, list, |s| *s = Load::Failed(e));
                }
                None
            }
        }
    }

    fn fetch_list_with<T: Send + 'static>(
        &mut self,
        list: List,
        ticket: u64,
        cx: &mut Context<Self>,
        call: impl FnOnce(&dyn Backend) -> ApiResult<T> + Send + 'static,
        install: impl FnOnce(&mut Self, T, &mut Context<Self>) + 'static,
    ) {
        self.fetch(cx, call, move |this, r, cx| {
            if let Some(v) = this.take_list_answer(list, ticket, r) {
                install(this, v, cx);
            }
        });
    }

    fn fetch_list_as(&mut self, list: List, ticket: u64, cx: &mut Cx<'_>) {
        match list {
            List::Datasets => self.fetch_list_with(
                list,
                ticket,
                cx,
                |a| a.datasets(),
                move |this, l, cx| this.install_datasets(l, ticket, cx),
            ),
            List::Models => self.fetch_list_with(list, ticket, cx, |a| a.models(), Self::install_models),
            List::Runs => self.fetch_list_with(list, ticket, cx, |a| a.runs(), Self::install_runs),
        }
    }

    pub(super) fn invalidate_or_recheck_dataset(&mut self, id: &str, drop_record: bool, cx: &mut Cx<'_>) {
        if self.inspecting(id) {
            self.ds_recheck.insert(id.to_string());
        } else {
            self.ds_recheck.remove(id);
            self.forget_dataset_contents(id, cx);
            if drop_record {
                self.store.dataset.remove(id);
            }
        }
    }

    pub(super) fn install_datasets(&mut self, mut list: Vec<Dataset>, ticket: u64, cx: &mut Cx<'_>) {
        for d in &mut list {
            if self.list_tickets.detail_ticket(&d.id) > ticket
                && let Some(newer) = self.store.dataset.get(&d.id).and_then(|l| l.ready())
            {
                copy_dataset_summary(d, newer);
            }
        }
        if self.store.datasets.ready() != Some(&list) {
            let changed_ids: Vec<String> = self
                .store
                .datasets
                .ready()
                .into_iter()
                .flat_map(|old| {
                    list.iter().filter_map(|d| {
                        (self.list_tickets.detail_ticket(&d.id) <= ticket)
                            .then(|| old.iter().find(|x| x.id == d.id))
                            .flatten()
                            .filter(|prev| dataset_summary_changed(prev, d))
                            .map(|_| d.id.clone())
                    })
                })
                .collect();
            let gone = gone_from(self.store.datasets.ready(), &list, |d| (&d.id, &d.name));
            self.removed_elsewhere(List::Datasets, gone, cx);
            for d in &list {
                self.deleted.remove(&d.id);
            }
            self.store.datasets = Load::Ready(list);
            for id in changed_ids {
                if self.list_tickets.detail_in_flight_older_than(&id, ticket) {
                    self.ds_reads.remove(&id);
                    self.list_tickets.finish_detail(&id, None);
                    if self.store.dataset.get(&id).is_some_and(|l| l.is_loading()) {
                        self.store.dataset.remove(&id);
                        self.invalidate_or_recheck_dataset(&id, false, cx);
                    } else if self.store.dataset.contains_key(&id) {
                        self.ds_recheck.insert(id);
                    }
                } else if !self.store.dataset.contains_key(&id)
                    && (self.store.images.contains_key(&id) || self.store.previews.contains_key(&id))
                {
                    self.invalidate_or_recheck_dataset(&id, false, cx);
                } else if self.store.dataset.get(&id).is_some_and(|l| l.error().is_some()) {
                    self.ds_recheck.insert(id);
                }
            }
            self.close_menus();
        }
        let stale_cached: Vec<String> = self
            .store
            .datasets
            .ready()
            .into_iter()
            .flatten()
            .filter_map(|summary| {
                (self.list_tickets.detail_ticket(&summary.id) < ticket)
                    .then(|| self.store.dataset.get(&summary.id).and_then(|l| l.ready()))
                    .flatten()
                    .filter(|cached| dataset_summary_changed(cached, summary))
                    .map(|_| summary.id.clone())
            })
            .collect();
        for id in stale_cached {
            self.invalidate_or_recheck_dataset(&id, true, cx);
        }
    }

    fn evict_model_arch(&mut self, id: &str, prev_run: Option<&str>, next_run: Option<&str>) {
        self.store.model_archs.remove(id);
        self.store.probed_model_archs.remove(id);
        self.store.probing_model_archs.remove(id);
        self.list_tickets.forget_arch_probe(false, id);
        self.store.api.forget_model_arch(id, prev_run);
        if next_run != prev_run {
            self.store.api.forget_model_arch(id, next_run);
        }
        for rid in [prev_run, next_run].into_iter().flatten() {
            self.store.run_archs.remove(rid);
            self.store.probed_run_archs.remove(rid);
            self.store.probing_run_archs.remove(rid);
            self.list_tickets.forget_arch_probe(true, rid);
        }
    }

    fn install_models(&mut self, mut models: Vec<Model>, cx: &mut Cx<'_>) {
        models.sort_by(|a, b| b.created.cmp(&a.created));
        if self.store.models.ready() != Some(&models) {
            let gone = gone_from(self.store.models.ready(), &models, |m| (&m.id, &m.name));
            self.removed_elsewhere(List::Models, gone, cx);
            for m in &models {
                self.deleted.remove(&m.id);
            }
            // A resumed run or an overwritten file can publish new weights under the same id.
            // Drop cached reports and ignore outstanding reads for that checkpoint.
            let old = self.store.models.ready();
            let unchanged = |id: &str| {
                old.and_then(|list| list.iter().find(|m| m.id == id)).is_some_and(|m| models.contains(m))
            };
            let prev_evals = self.store.evals.len();
            self.store.evals.retain(|id, _| unchanged(id));
            if self.store.evals.len() != prev_evals {
                self.model_eval_cache.clear();
            }
            self.store.calibrations.retain(|id, _| unchanged(id));
            self.list_tickets.model_reports.retain(|id, _| unchanged(id));
            if let Some(prev_models) = old {
                let stale_models: Vec<(String, Option<String>, Option<String>)> = prev_models
                    .iter()
                    .filter(|prev| !models.contains(prev))
                    .map(|prev| {
                        let next_run = models.iter().find(|m| m.id == prev.id).and_then(|m| m.run_id.clone());
                        (prev.id.clone(), prev.run_id.clone(), next_run)
                    })
                    .collect();
                let new_ids: Vec<String> = models
                    .iter()
                    .filter(|m| !prev_models.iter().any(|p| p.id == m.id))
                    .map(|m| m.id.clone())
                    .collect();
                for (id, prev_run, next_run) in stale_models {
                    self.evict_model_arch(&id, prev_run.as_deref(), next_run.as_deref());
                }
                for id in new_ids {
                    if !self.store.model_archs.contains_key(&id) {
                        self.store.probed_model_archs.remove(&id);
                    }
                }
            }
            let replaced_a = self
                .play_shown_model()
                .filter(|prev| models.iter().any(|m| m.id == prev.id && m != *prev))
                .map(|prev| prev.classes.clone());
            let replaced_b = self
                .play_shown_model_b()
                .is_some_and(|prev| models.iter().any(|m| m.id == prev.id && m != prev));
            self.store.sync_known_archs();
            self.store.models = Load::Ready(models);
            if replaced_b {
                self.refresh_play_checkpoint_b(replaced_a.is_none(), cx);
            }
            if let Some(classes) = replaced_a {
                self.refresh_play_checkpoint(classes, cx);
            }
            self.close_menus();
        } else {
            self.store.sync_known_archs();
        }
        self.probe_missing_model_archs(cx);
        self.reconcile_play_model(cx);
    }

    fn can_probe_arch(&self) -> bool {
        !self.hold_loading && self.server_mode != super::ServerMode::Mock && self.store.supports_folo2()
    }

    fn is_permanent_probe_error(err: &ApiError) -> bool {
        matches!(err.status, Some(400 | 404 | 405 | 410))
            || matches!(
                err.code.as_str(),
                "not_found"
                    | "model_not_found"
                    | "run_not_found"
                    | "invalid_config"
                    | "bad_request"
                    | "not_supported"
                    | "method_not_allowed"
                    | "gone"
            )
    }

    fn finish_arch_probe(
        &mut self,
        is_run: bool,
        probe_gen: u64,
        ticket: u64,
        id: String,
        r: ApiResult<Option<ModelArch>>,
        cx: &mut Cx<'_>,
    ) {
        if self.store.arch_probe_gen != probe_gen || !self.list_tickets.finish_arch_probe(is_run, &id, ticket)
        {
            return;
        }
        let (probing, probed) = if is_run {
            (&mut self.store.probing_run_archs, &mut self.store.probed_run_archs)
        } else {
            (&mut self.store.probing_model_archs, &mut self.store.probed_model_archs)
        };
        probing.remove(&id);
        match r {
            Ok(arch) => {
                probed.insert(id.clone());
                if let Some(a) = arch {
                    if is_run { self.store.note_run_arch(&id, a) } else { self.store.note_model_arch(&id, a) }
                }
                self.sync_new_run_arch_after_probe(cx);
            }
            Err(e) => {
                if Self::is_permanent_probe_error(&e) {
                    probed.insert(id);
                }
                cx.notify();
            }
        }
    }

    fn needs_model_arch_probe(&self, id: &str) -> bool {
        let t = id.trim();
        !t.is_empty()
            && !t.contains(['/', '\\'])
            && !t.ends_with(".folo")
            && !self.store.model_archs.contains_key(id)
            && !self.store.probed_model_archs.contains(id)
            && !self.store.probing_model_archs.contains(id)
    }

    pub(super) fn probe_model_arch(&mut self, id: &str, cx: &mut Cx<'_>) {
        if !self.can_probe_arch() || !self.needs_model_arch_probe(id) {
            return;
        }
        self.store.probing_model_archs.insert(id.to_string());
        let ticket = self.list_tickets.start_arch_probe(false, id);
        let (probe_gen, id, mid) = (self.store.arch_probe_gen, id.to_string(), id.to_string());
        self.fetch(
            cx,
            move |api| api.model_arch(&mid).map(|o| o.as_deref().and_then(ModelArch::parse)),
            move |this, r, cx| this.finish_arch_probe(false, probe_gen, ticket, id, r, cx),
        );
    }

    pub(super) fn probe_missing_model_archs(&mut self, cx: &mut Cx<'_>) {
        if !self.can_probe_arch() {
            return;
        }
        let ids: Vec<String> = self
            .store
            .models
            .ready()
            .into_iter()
            .flatten()
            .filter(|m| self.needs_model_arch_probe(&m.id))
            .map(|m| m.id.clone())
            .collect();
        for id in ids {
            self.probe_model_arch(&id, cx);
        }
    }

    pub(super) fn probe_run_arch(&mut self, id: &str, cx: &mut Cx<'_>) {
        if !self.can_probe_arch() || self.store.run_archs.contains_key(id) {
            return;
        }
        let Some(run) = self.store.run(id) else { return };
        let mut probes = Vec::new();
        self.collect_run_probes(run, &mut probes);
        self.start_run_probes(probes, cx);
    }

    pub(super) fn probe_missing_run_archs(&mut self, cx: &mut Cx<'_>) {
        if !self.can_probe_arch() {
            return;
        }
        // Walk the snapshot once. Only pending requests need owned ids across the borrow.
        let mut probes = Vec::new();
        for run in self.store.runs.ready().into_iter().flatten() {
            if self.store.run_archs.contains_key(&run.id)
                || run.config.weights.as_deref().is_some_and(|id| self.store.model_archs.contains_key(id))
            {
                continue;
            }
            self.collect_run_probes(run, &mut probes);
        }
        self.start_run_probes(probes, cx);
    }

    fn collect_run_probes(&self, run: &Run, probes: &mut Vec<ArchProbe>) {
        if let Some(id) = &run.model_id {
            if self.store.model_archs.contains_key(id) {
                return;
            }
            if self.needs_model_arch_probe(id) {
                probes.push(ArchProbe::Model(id.clone()));
            }
        }
        if let Some(id) = &run.config.weights {
            if self.needs_model_arch_probe(id) {
                probes.push(ArchProbe::Model(id.clone()));
            }
        } else if self.store.supports_run_cli()
            && !self.store.probed_run_archs.contains(&run.id)
            && !self.store.probing_run_archs.contains(&run.id)
        {
            probes.push(ArchProbe::RunCli(run.id.clone()));
        }
    }

    fn start_run_probes(&mut self, probes: Vec<ArchProbe>, cx: &mut Cx<'_>) {
        for probe in probes {
            let rid = match probe {
                ArchProbe::Model(id) => {
                    self.probe_model_arch(&id, cx);
                    continue;
                }
                ArchProbe::RunCli(id) => id,
            };
            if !self.store.probing_run_archs.insert(rid.clone()) {
                continue;
            }
            let ticket = self.list_tickets.start_arch_probe(true, &rid);
            let (probe_gen, key) = (self.store.arch_probe_gen, rid.clone());
            self.fetch(
                cx,
                move |api| api.run_cli(&rid).map(|c| ModelArch::from_cli_argv(&c.argv)),
                move |this, r, cx| this.finish_arch_probe(true, probe_gen, ticket, key, r, cx),
            );
        }
    }

    fn install_runs(&mut self, mut runs: Vec<Run>, cx: &mut Cx<'_>) {
        self.store.sync_known_archs();
        let gone = gone_from(self.store.runs.ready(), &runs, |r| (&r.id, &r.name));
        self.removed_elsewhere(List::Runs, gone, cx);
        for r in &runs {
            self.deleted.remove(&r.id);
        }
        runs.sort_by(|a, b| b.created.cmp(&a.created));
        self.store.runs = Load::Ready(runs);
        self.store.sync_run_list();
        self.probe_missing_run_archs(cx);
        self.subscribe_active(cx);
        self.settle_lost_streams(cx);
    }

    pub(super) fn reset_run_stream(&mut self, id: &str) {
        self.subscriptions.remove(id);
        *self.sub_attempt.entry(id.to_string()).or_default() += 1;
        self.subscribing.remove(id);
        self.stream_lost.remove(id);
        self.provisioning.remove(id);
        self.history_retry.remove(id);
    }

    pub(super) fn purge_run_cache(&mut self, id: &str) {
        self.reset_run_stream(id);
        self.store.run_data.remove(id);
        self.store.samples.remove(id);
        self.store.logs.remove(id);
        self.forget_history(id);
    }

    pub(super) fn clear_dataset_data_caches(
        &mut self,
        id: &str,
    ) -> Vec<std::sync::Arc<folo_ui::RenderImage>> {
        self.store.images.remove(id);
        self.images_more.remove(id);
        self.failed_pages.remove(id);
        self.store.previews.remove(id);
        self.store.issues.remove(id);
        self.issue_reads.remove(id);
        (*self.ds_filter_cache.borrow_mut(), *self.ds_split_counts.borrow_mut()) = (None, None);
        self.store.images_px.forget_dataset(id)
    }

    pub(super) fn purge_dataset_cache(&mut self, id: &str, cx: &mut Cx<'_>) {
        self.ds_recheck.remove(id);
        self.ds_reads.remove(id);
        self.list_tickets.forget_detail(id);
        self.clear_scroll_anchor_for(id);
        if self.inspector.as_ref().is_some_and(|i| i.dataset == id) {
            self.take_inspector(cx);
            (self.inspector_return, self.restore_pending) = (None, true);
        }
        self.store.dataset.remove(id);
        let textures = self.clear_dataset_data_caches(id);
        drop_textures(textures, cx);
    }

    /// Takes what left `list` on the server out of the app. A request under way may have read the list before that,
    /// whichever was asked first, and would bring it back: its answer is dropped and the list is asked for again.
    fn removed_elsewhere(&mut self, list: List, gone: Vec<(String, String)>, cx: &mut Cx<'_>) {
        if !gone.is_empty() && self.list_tickets.pending(list) {
            self.changed_here(list, cx);
        }
        for (id, name) in gone {
            self.deleted.insert(id.clone(), name);
            self.purge_run_cache(&id);
            self.purge_dataset_cache(&id, cx);
            self.store.evals.remove(&id);
            self.model_eval_cache.clear();
            self.store.calibrations.remove(&id);
            if let Some((name, list)) = super::navigation::deleted_route(&self.deleted, &self.route) {
                self.toast(
                    crate::ui::Tone::Neutral,
                    super::navigation::gone_title(&name, &self.route),
                    None,
                    cx,
                );
                self.route_pending = Some(list);
            }
        }
    }
}

pub(super) fn dataset_summary_changed(a: &Dataset, b: &Dataset) -> bool {
    a.name != b.name
        || a.path != b.path
        || a.format != b.format
        || a.classes != b.classes
        || a.splits != b.splits
        || (a.revision.is_some() && b.revision.is_some() && a.revision != b.revision)
}

fn gone_from<T>(
    old: Option<&Vec<T>>,
    new: &[T],
    key: impl Fn(&T) -> (&String, &String),
) -> Vec<(String, String)> {
    let old = old.map(Vec::as_slice).unwrap_or_default();
    // For small lists the simple scan is cheaper than allocating an index.
    let current = (old.len().min(new.len()) >= 32)
        .then(|| new.iter().map(|row| key(row).0.as_str()).collect::<std::collections::HashSet<_>>());
    old.iter()
        .map(&key)
        .filter(|(id, _)| match &current {
            Some(ids) => !ids.contains(id.as_str()),
            None => !new.iter().any(|n| key(n).0 == *id),
        })
        .map(|(id, name)| (id.clone(), name.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ArchProbe, Cx, FoloApp, List, ListTickets, gone_from};
    use crate::app::Route;
    use crate::app::test_helpers::AppHarness;

    #[test]
    fn refresh_keeps_deletions_in_old_order_and_ignores_renames() {
        for n in [5, 128] {
            let old: Vec<_> = (0..n).map(|i| (format!("id-{i}"), format!("old-{i}"))).collect();
            let new: Vec<_> = (0..=n)
                .rev()
                .filter(|&i| !matches!(i, 1 | 3))
                .map(|i| (format!("id-{i}"), format!("new-{i}")))
                .collect();
            assert_eq!(
                gone_from(Some(&old), &new, |r| (&r.0, &r.1)),
                [("id-1".into(), "old-1".into()), ("id-3".into(), "old-3".into())]
            );
        }
    }

    #[test]
    fn run_probes_keep_model_and_cli_fallbacks_without_repeating_known_work() {
        let mut h = crate::app::test_helpers::AppHarness::settled();
        h.upd(|app| {
            let mut run = app.run_list()[0].clone();
            run.id = "probe-run".into();
            run.model_id = Some("output".into());
            run.config.weights = None;
            app.store.features = vec!["run_cli".into()];
            let mut probes = Vec::new();
            app.collect_run_probes(&run, &mut probes);
            assert_eq!(probes, [ArchProbe::Model("output".into()), ArchProbe::RunCli(run.id.clone())]);

            probes.clear();
            app.store.probing_model_archs.insert("output".into());
            app.store.probed_run_archs.insert(run.id.clone());
            app.collect_run_probes(&run, &mut probes);
            run.config.weights = Some("weights/best.folo".into());
            app.collect_run_probes(&run, &mut probes);
            assert!(probes.is_empty());

            run.config.weights = Some("source".into());
            app.collect_run_probes(&run, &mut probes);
            assert_eq!(probes, [ArchProbe::Model("source".into())]);
        });
    }

    #[test]
    fn an_answer_counts_only_while_nothing_newer_stands() {
        let mut t = ListTickets::default();
        let (a, b) = (t.ask(), t.ask());
        assert!(t.current(List::Datasets, b));
        t.installed(List::Datasets, b);
        assert!(!t.current(List::Datasets, a));
        let c = t.ask();
        t.changed(List::Datasets);
        assert!(!t.current(List::Datasets, c) && t.current(List::Models, c));
        let d = t.ask();
        assert!(t.current(List::Datasets, d));
    }

    #[test]
    fn refresh_if_idle_deduplicates_concurrent_refreshes() {
        let mut t = ListTickets::default();
        let first = t.refresh_if_idle(List::Datasets).expect("first refresh starts");
        assert!(t.refresh_if_idle(List::Datasets).is_none());
        assert!(t.refresh_if_idle(List::Models).is_some());
        t.answered(List::Datasets, first);
        assert!(t.refresh_if_idle(List::Datasets).is_some());
    }

    /// The id of a model file comes from its path, so a file moved away and back returns with the same id.
    #[test]
    fn models_and_runs_that_come_back_open_again() {
        let mut h = AppHarness::open();
        let (id, other) = h.stage_play_image();
        let (all, title) = h
            .read(|t| (t.model_list().to_vec(), format!("{} was deleted", t.store.model(&id).unwrap().name)));
        let without: Vec<_> = all.iter().filter(|m| m.id != id).cloned().collect();
        let page = Route::Model(id.clone());
        h.nav(page.clone());

        // What the poll every 5 s installs once the file is gone.
        h.act_settle(|t, cx| t.install_models(without, cx));
        h.check(|t| t.route == Route::Models && t.toast_count(&title) >= 1);
        h.check(|t| !t.play_model_is(&id) && t.play_ready());
        let used = h.read(|t| t.play_model.clone());
        assert!(used.is_some());
        h.mutate(|t| t.toasts.clear());

        // The file is back: the selection stays, and the model can be opened and chosen like any other.
        h.act_settle(|t, cx| t.install_models(all, cx));
        h.check(|t| t.has_model(&id) && t.play_model == used);
        h.nav(page.clone());
        h.assert_route(page.clone());
        h.nav(Route::Model(other));
        h.back();
        h.assert_route(page);
        h.check(|t| t.toast_count(&title) == 0);
        h.pick_play_model(&id);
        h.check(|t| t.play_model_is(&id) && t.play_ready());

        // A run returns when the server was started with another data folder in between.
        let all = h.read(|t| t.run_list().to_vec());
        let page = Route::Run(all.iter().find(|r| !r.status.is_active()).unwrap().id.clone());
        h.nav(page.clone());
        h.act_settle(|t, cx| t.install_runs(Vec::new(), cx));
        h.assert_route(Route::Runs);
        h.act_settle(|t, cx| t.install_runs(all, cx));
        h.nav(page.clone());
        h.assert_route(page);
    }

    /// Two requests overlap while something disappears. The newer one was answered before that but arrives last.
    #[test]
    fn a_late_answer_does_not_bring_back_what_has_left() {
        for list in [List::Datasets, List::Models, List::Runs] {
            let mut h = AppHarness::open();
            let (datasets, models, runs) =
                h.read(|t| (t.ds_list().to_vec(), t.model_list().to_vec(), t.run_list().to_vec()));
            let (id, page) = match list {
                List::Datasets => (datasets[0].id.clone(), Route::Dataset as fn(String) -> Route),
                List::Models => (models[0].id.clone(), Route::Model as _),
                List::Runs => (runs[0].id.clone(), Route::Run as _),
            };
            let page = page(id.clone());
            // The server's answer to a request: every row, or none.
            let answer = |t: &mut FoloApp, ticket: u64, all: bool, cx: &mut Cx<'_>| {
                macro_rules! deliver {
                    ($rows:expr, |$v:ident| $install:expr) => {{
                        let rows = if all { $rows.clone() } else { Vec::new() };
                        if let Some($v) = t.take_list_answer(list, ticket, Ok(rows)) {
                            $install;
                        }
                    }};
                }
                match list {
                    List::Datasets => deliver!(datasets, |v| t.install_datasets(v, ticket, cx)),
                    List::Models => deliver!(models, |v| t.install_models(v, cx)),
                    List::Runs => deliver!(runs, |v| t.install_runs(v, cx)),
                }
            };
            let waiting = |t: &FoloApp| t.list_tickets.in_flight[list as usize].len();
            let gone = |t: &FoloApp| t.deleted.get(&id).is_some() && t.list_state(list).1;

            h.act_settle(|t, cx| {
                assert_eq!(waiting(t), 0);
                let alone = t.list_tickets.start(list);
                answer(t, alone, false, cx);
                assert!(gone(t) && waiting(t) == 0, "nothing overlaps, so nothing is asked again");
                let next = t.list_tickets.start(list);
                answer(t, next, true, cx);
                assert!(!gone(t));

                let (older, newer) = (t.list_tickets.start(list), t.list_tickets.start(list));
                answer(t, older, false, cx);
                assert!(gone(t) && waiting(t) == 2, "one new request, however many rows are gone");
                answer(t, newer, true, cx);
                assert!(gone(t) && waiting(t) == 1, "the late answer is dropped");
            });
            // The new request finds it there again.
            h.check(|t| !gone(t) && waiting(t) == 0);
            h.nav(page.clone());
            h.assert_route(page);
        }
    }
}
