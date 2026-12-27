//! The data source: switching between demo and folo serve, connecting/spawning, and reconnect recovery.

use std::sync::Arc;

use folo_ui::Context;

use crate::api::*;
use crate::store::*;
use crate::ui::*;

use super::{FoloApp, ServerMode, set_input};

const RECOVER_WAIT_MAX: u32 = 30;

fn unreachable<T>(l: &Load<T>) -> bool {
    l.error().is_some_and(|e| e.code == "server_unreachable")
}

fn clear_if_unreachable(err: &mut Option<ApiError>) {
    if err.as_ref().is_some_and(|e| e.code == "server_unreachable") {
        *err = None;
    }
}

fn reset_if_unreachable<T>(load: &mut Load<T>) {
    if unreachable(load) {
        *load = Load::Idle;
    }
}

fn forget_unreachable<K, T>(loads: &mut std::collections::HashMap<K, Load<T>>) {
    loads.retain(|_, l| !unreachable(l));
}

pub(super) fn drop_textures(textures: Vec<Arc<folo_ui::RenderImage>>, cx: &mut Context<FoloApp>) {
    if !textures.is_empty() {
        cx.defer(move |cx| {
            for img in textures {
                cx.drop_image(img, None);
            }
        });
    }
}

pub(super) fn same_server(a: &str, b: &str) -> bool {
    use crate::api::http::is_loopback;
    let base = |u: &str| crate::api::http::HttpBackend::new(u).base().to_ascii_lowercase();
    let port = |u: &str| {
        let b = base(u);
        let auth = b.split_once("://").map_or(b.as_str(), |(_, r)| r).split('/').next().unwrap_or("");
        auth.rsplit_once(':')
            .filter(|(_, p)| !p.contains(']'))
            .map(|(_, p)| p.to_string())
            .unwrap_or_else(|| if b.starts_with("https://") { "443".into() } else { "80".into() })
    };
    base(a) == base(b) || (is_loopback(a) && is_loopback(b) && port(a) == port(b))
}

pub(super) fn same_dir(a: &str, b: &str) -> bool {
    let norm = |p: &str| {
        let p = p.replace('\\', "/").trim_end_matches('/').to_string();
        if cfg!(windows) { p.to_lowercase() } else { p }
    };
    norm(a) == norm(b)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reason {
    Launch,
    Typed,
    Recover,
}

#[derive(Clone, Copy)]
pub struct Connector {
    pub probe: fn(&str) -> crate::api::http::Probe,
    pub start: fn(std::time::Duration) -> Result<crate::api::http::Spawned, String>,
    pub backend: fn(&str) -> Arc<dyn Backend>,
}

impl Default for Connector {
    fn default() -> Self {
        use crate::api::http::{HttpBackend, probe, spawn_server};
        Self { probe, start: spawn_server, backend: |url| Arc::new(HttpBackend::new(url)) }
    }
}

/// Returns `raw` trimmed if it is a valid server address without embedded URL credentials.
pub(crate) fn persistable_server_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !crate::api::http::address_ok(trimmed) {
        return None;
    }
    let after_scheme = trimmed.split_once("://").map_or(trimmed, |(_, rest)| rest);
    let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    (!authority.contains('@')).then(|| trimmed.to_string())
}

impl FoloApp {
    /// Swaps the data source; everything reloads from the new backend.
    pub fn set_backend(&mut self, api: Arc<dyn Backend>, mode: ServerMode, cx: &mut Context<Self>) {
        self.backend_gen += 1;
        self.register = None;
        (self.throughput, self.bench_busy, self.bench_note) = (Load::Idle, false, None);
        (self.nr_estimate, self.nr_estimate_last, self.new_run_draft, self.new_run_last) =
            (None, None, None, None);
        self.nr_estimate_gen += 1;
        self.deleted.clear();
        crate::local::forget_all();
        if !api.local_inference() {
            self.play_target = None;
        }
        self.clear_world(cx);
        self.clear_rl(cx);
        self.store.api = api;
        self.store.clear_arch_caches();
        self.store.sync_known_archs();
        self.server_mode = mode;
        self.clear_bench();
        self.clear_label();
        self.run_compare.clear();
        self.subscriptions.clear();
        self.subscribing.clear();
        self.stream_lost.clear();
        self.history_retry.clear();
        self.store.clear_pending();
        self.system_out = false;
        self.ds_reads.clear();
        self.ds_recheck.clear();
        self.issue_reads.clear();
        self.play_loading = None;
        self.play_open_seq += 1;
        (*self.ds_filter_cache.borrow_mut(), *self.ds_split_counts.borrow_mut()) = (None, None);
        (
            self.ds_class,
            self.ds_empty_of,
            self.ds_format_filter,
            self.ds_img_dataset,
            self.ds_scroll_anchor,
        ) = (None, None, None, None, None);
        self.ds_img_query.clear();
        self.ds_img_sort = crate::screens::datasets::ImageSort::Default;
        self.reset_run_filters(super::RunFilter::All, cx);
        (self.models_family_filter, self.models_arch_filter, self.class_table_sort) = (None, None, None);
        self.model_compare = Default::default();
        self.model_eval_cache.clear();
        self.model_classes_expanded.clear();
        self.exporting.clear();
        self.forward_history.clear();
        self.menu_typeahead.clear();
        self.log_filter = super::LogFilter::All;
        self.log_cache.clear();
        for input in [
            self.ds_search.clone(),
            self.ds_img_search.clone(),
            self.model_search.clone(),
            self.bench_search.clone(),
            self.label_search.clone(),
            self.log_search.clone(),
            self.play_thresh_json.clone(),
            self.play_thresh_filter.clone(),
            self.rl_goal_input.clone(),
        ] {
            set_input(&input, "", cx);
        }
        let mut textures = self.store.images_px.clear();
        self.store.image_queue.clear();
        textures.extend(self.play_image.take().map(|p| p.image));
        drop_textures(textures, cx);
        (
            self.connecting,
            self.hold_loading,
            self.local_url,
            self.connected_url,
            self.start_error,
            self.reached,
        ) = (None, false, None, None, None, false);
        self.store.gpu_util.clear();
        self.store.last_gpu_count = None;
        (self.play_pred, self.play_pred_pending, self.play_boxes, self.play_labels) =
            (Load::Idle, false, true, true);
        self.clear_play_hover();
        (self.play_model, self.play_model_run, self.play_model_gone, self.play_class) =
            (None, None, None, None);
        self.play_thresholds.reset_for_backend();
        self.play_inference = Default::default();
        self.play_iou_override = false;
        self.play_profile.reset_for_backend();
        let budget_input = self.play_profile_budget.clone();
        set_input(&budget_input, "33.3", cx);
        self.play_fetched_per_class.clear();
        self.play_thresh_import_seq += 1;
        self.play_compare.reset_for_backend();
        self.clear_play_batch();
        self.retry_all(cx);
    }

    pub(super) fn clear_unreachable_dialogs(&mut self) {
        reset_if_unreachable(&mut self.cloud.preemption);
        if matches!(&self.nr_estimate, Some((_, Load::Failed(e))) if e.code == "server_unreachable") {
            self.nr_estimate = None;
        }
        for e in [
            self.new_run.as_mut().map(|f| &mut f.error),
            self.synth.as_mut().map(|f| &mut f.error),
            self.register.as_mut().map(|f| &mut f.error),
            self.bench.new_bench.as_mut().map(|f| &mut f.error),
            self.bench.new_loop.as_mut().map(|f| &mut f.error),
            self.bench.design.as_mut().map(|f| &mut f.error),
            self.label.new_job.as_mut().map(|f| &mut f.error),
            self.label.add_folder.as_mut().map(|f| &mut f.error),
            self.label.export_ds.as_mut().map(|f| &mut f.error),
            Some(&mut self.label.start_error),
            Some(&mut self.label.review_error),
            Some(&mut self.world.session_error),
            Some(&mut self.world.rollout_error),
            self.world.synth_form.as_mut().map(|f| &mut f.error),
            self.world.new_run_form.as_mut().map(|f| &mut f.error),
            self.cloud.disconnect.as_mut().map(|c| &mut c.error),
            self.cloud.terminate.as_mut().map(|c| &mut c.error),
        ]
        .into_iter()
        .flatten()
        {
            clear_if_unreachable(e);
        }
        if let Some(f) = self.cloud.connect.as_mut()
            && matches!(&f.error, Some(crate::cloud::ConnectError::Dialog(e)) if e.code == "server_unreachable")
        {
            f.error = None;
        }
    }

    pub fn reconnected(&mut self, cx: &mut Context<Self>) {
        self.clear_unreachable_dialogs();
        if unreachable(&self.play_pred) {
            self.rerun_predict(cx);
        }
        if self.play_compare.enabled && unreachable(&self.play_compare.pred_b) {
            self.rerun_predict_b(cx);
        }
        self.reconnects += 1;
        self.model_compare.clear_reports();
        self.forget_unreachable_loads(cx);
        self.store.images_px.forget_failed();
        self.store.clear_arch_caches();
        self.store.sync_known_archs();
        self.refresh_lists(cx);
        cx.notify();
    }

    pub(super) fn forget_unreachable_loads(&mut self, cx: &mut Context<Self>) {
        let s = &mut self.store;
        forget_unreachable(&mut s.dataset);
        forget_unreachable(&mut s.images);
        forget_unreachable(&mut s.previews);
        forget_unreachable(&mut s.issues);
        forget_unreachable(&mut s.evals);
        self.model_compare.forget_unreachable();
        forget_unreachable(&mut s.calibrations);
        forget_unreachable(&mut s.run_data);
        forget_unreachable(&mut s.samples);
        s.samples_refresh_error.retain(|id, e| {
            if e.code != "server_unreachable" {
                return true;
            }
            if matches!(s.samples.get(id), Some(Load::Ready(_))) {
                s.samples_stale.insert(id.clone());
            }
            false
        });
        forget_unreachable(&mut s.logs);
        reset_if_unreachable(&mut self.throughput);
        reset_if_unreachable(&mut self.cloud.providers);
        reset_if_unreachable(&mut self.cloud.connections);
        reset_if_unreachable(&mut self.cloud.instances);
        forget_unreachable(&mut self.cloud.offers);
        let refresh_cloud =
            std::mem::take(&mut self.cloud.instances_failed) && self.cloud.instances.ready().is_some();
        let b = &mut self.bench;
        forget_unreachable(&mut b.entries);
        forget_unreachable(&mut b.loops);
        forget_unreachable(&mut b.results);
        forget_unreachable(&mut b.previews);
        b.entry_images.retain(|_, x| !unreachable(&x.page));
        for x in b.entry_images.values_mut() {
            clear_if_unreachable(&mut x.more_error);
        }
        if unreachable(&b.list) {
            b.list = Load::Idle;
        } else if b.list.ready().is_some() {
            b.list_stale = true;
        }
        reset_if_unreachable(&mut b.catalog);
        reset_if_unreachable(&mut b.agents);
        reset_if_unreachable(&mut b.jobs);
        let l = &mut self.label;
        forget_unreachable(&mut l.images);
        forget_unreachable(&mut l.logs);
        reset_if_unreachable(&mut l.jobs);
        reset_if_unreachable(&mut l.agents);
        self.forget_unreachable_world(cx);
        self.forget_unreachable_rl();
        if refresh_cloud && self.cloud_on() {
            self.refresh_instances(cx);
        }
        if self.cloud_on() && self.new_run.as_ref().and_then(|f| f.run_on.as_ref()).is_some() {
            self.sync_compute(cx);
        }
        let retry_pages: Vec<String> = self
            .failed_pages
            .iter()
            .filter(|(_, f)| f.error.code == "server_unreachable" && !f.error.is_bad_address())
            .map(|(id, _)| id.clone())
            .collect();
        for id in retry_pages {
            self.retry_failed_image_page(&id, cx);
        }
    }

    fn install_http_backend(
        &mut self,
        url: &str,
        connector: Connector,
        is_local: bool,
        cx: &mut Context<Self>,
    ) {
        self.set_backend((connector.backend)(url), ServerMode::Local, cx);
        if is_local {
            self.local_url = Some(url.to_string());
        }
        self.connected_url = Some(url.to_string());
    }

    /// Connects to a running `folo serve`, optionally spawning or finding the local server.
    pub fn autoconnect(&mut self, url: String, spawn: bool, why: Reason, cx: &mut Context<Self>) {
        use crate::api::http::{Probe, Spawned};
        let connector = self.connector;
        self.hold_loading = why != Reason::Recover;
        // The user can switch servers during a manual refresh. Invalidate that
        // probe before the new connection is established, not just at install.
        self.store.system_check_requested = false;
        if why != Reason::Recover {
            self.system_seq += 1;
            self.system_out = false;
            if self.store.system.is_loading() {
                self.store.system = Load::Idle;
            }
            self.recovered();
        }
        self.connecting = Some(format!("Connecting to {}", url.trim_start_matches("http://")).into());
        self.connect_seq += 1;
        let seq = self.connect_seq;
        cx.spawn(async move |this, cx| {
            let current = |this: &Self| this.connect_seq == seq;
            let probe = url.clone();
            let found = cx.background_executor().spawn(async move { (connector.probe)(&probe) }).await;
            folo_ui::trace_point(match found {
                Probe::Folo => "probe-found",
                Probe::Answered => "probe-answered",
                Probe::Nothing => "probe-none",
            });
            if found == Probe::Folo {
                this.update(cx, |this, cx| {
                    if !current(this) {
                        return;
                    }
                    if why == Reason::Recover {
                        this.connecting = None;
                        this.recovered();
                        return cx.notify();
                    }
                    this.install_http_backend(&url, connector, false, cx);
                })
                .ok();
                return;
            }
            let mut spawn_err = None;
            if spawn && !(why == Reason::Typed && found == Probe::Answered) {
                let go_on = this
                    .update(cx, |this, cx| {
                        if current(this) {
                            this.connecting = Some("Starting folo serve…".into());
                            cx.notify();
                        }
                        current(this)
                    })
                    .unwrap_or(false);
                if !go_on {
                    return;
                }
                let started = cx
                    .background_executor()
                    .spawn(async move { (connector.start)(std::time::Duration::from_secs(15)) })
                    .await;
                folo_ui::trace_point(match &started {
                    Ok(Spawned::Started(_)) => "server-started",
                    Ok(Spawned::Running(_)) => "server-in-use",
                    Err(_) => "server-failed",
                });
                match started {
                    Ok(spawned) => {
                        this.update(cx, |this, cx| {
                            if !current(this) {
                                return;
                            }
                            let (local, started) = match spawned {
                                Spawned::Started(proc_) => {
                                    let local = proc_.url.clone();
                                    this.server_proc = Some(proc_);
                                    (local, true)
                                }
                                Spawned::Running(local) => (local, false),
                            };
                            this.recovered();
                            if why == Reason::Recover && !started && same_server(&local, &url) {
                                this.connecting = None;
                                return cx.notify();
                            }
                            set_input(&this.server_url.clone(), local.clone(), cx);
                            this.install_http_backend(&local, connector, true, cx);
                            this.said_where(why, &url, &local, started, cx);
                        })
                        .ok();
                        return;
                    }
                    Err(e) => spawn_err = Some(e),
                }
            }
            this.update(cx, |this, cx| {
                if !current(this) {
                    return;
                }
                let mut say = true;
                if why == Reason::Recover {
                    this.connecting = None;
                    this.recover_tries += 1;
                    this.recover_wait = (1u32 << this.recover_tries.min(5)).min(RECOVER_WAIT_MAX);
                    say = this.recover_tries == 1;
                } else {
                    this.install_http_backend(&url, connector, false, cx);
                }
                if let Some(e) = &spawn_err {
                    this.start_error = Some(e.clone().into());
                }
                if let Some(e) = spawn_err.filter(|_| say) {
                    this.toast(
                        Tone::Danger,
                        "Couldn't start folo serve",
                        Some(format!("{e}. Start one yourself, or pick Built-in demo in Settings.").into()),
                        cx,
                    );
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
        cx.notify();
    }

    fn said_where(&mut self, why: Reason, asked: &str, local: &str, started: bool, cx: &mut Context<Self>) {
        let host = |u: &str| u.trim().trim_start_matches("http://").trim_end_matches('/').to_string();
        let (title, body) = match why {
            Reason::Launch => return,
            Reason::Typed if host(asked) == host(local) => return,
            Reason::Typed => (
                format!("Nothing answered at {}", host(asked)),
                format!(
                    "Connected to the folo serve {} at {} instead.",
                    if started { "FOLO started" } else { "already serving this data" },
                    host(local)
                ),
            ),
            Reason::Recover => (
                "folo serve stopped".to_string(),
                if started {
                    format!("FOLO started it again at {}.", host(local))
                } else {
                    format!("Connected to the folo serve now serving this data, at {}.", host(local))
                },
            ),
        };
        self.toast(Tone::Info, title, Some(body.into()), cx);
    }

    pub fn connection_lost(&mut self, cx: &mut Context<Self>) {
        if self.server_mode != ServerMode::Local || !self.spawn_server || self.connecting.is_some() {
            return;
        }
        let Some(url) = self.local_url.clone() else { return };
        if self.recover_wait > 0 {
            self.recover_wait -= 1;
            return;
        }
        self.autoconnect(url, true, Reason::Recover, cx);
    }

    pub(super) fn note_data_dir(&mut self, dir: Option<&str>) {
        let Some(dir) = dir else { return };
        if self.local_url.is_some() {
            match &self.local_dir {
                None => self.local_dir = Some(dir.to_string()),
                Some(ours) if !same_dir(ours, dir) => self.local_url = None,
                Some(_) => {}
            }
        } else if self.server_mode == ServerMode::Local
            && self.local_dir.as_deref().is_some_and(|ours| same_dir(ours, dir))
            && self.connected_url.as_deref().is_some_and(crate::api::http::is_loopback)
        {
            self.local_url = self.connected_url.clone();
        }
    }

    pub(super) fn recovered(&mut self) {
        (self.recover_tries, self.recover_wait) = (0, 0);
    }

    pub fn connect_server(&mut self, cx: &mut Context<Self>) {
        let url = self.server_url.read(cx).text().to_string();
        if let Some(saveable) = persistable_server_url(&url) {
            self.saved_server_url = Some(saveable);
        }
        self.switch_source(ServerMode::Local, cx);
    }

    pub fn switch_source(&mut self, mode: ServerMode, cx: &mut Context<Self>) {
        match mode {
            ServerMode::Mock => {
                self.connect_seq += 1;
                self.set_backend(
                    Arc::new(crate::api::mock::MockBackend::new(4180, false)),
                    ServerMode::Mock,
                    cx,
                );
            }
            ServerMode::Local => {
                let url = self.server_url.read(cx).text().to_string();
                let spawn = self.spawn_server
                    && crate::api::http::address_ok(&url)
                    && crate::api::http::is_loopback(&url);
                self.autoconnect(url, spawn, Reason::Typed, cx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::AppHarness;
    use super::persistable_server_url;
    use crate::api::{ApiError, BenchEntryImagePage};
    use crate::bench::{EntryImages, ImageSort};
    use crate::cloud::{Confirm, ConnectError, ConnectForm};
    use crate::input::TextInput;
    use crate::store::Load;
    use folo_ui::AppContext;

    fn unreachable_err() -> ApiError {
        ApiError::new("server_unreachable", "Could not reach folo serve")
    }
    fn server_err() -> ApiError {
        ApiError { status: Some(500), code: "internal".into(), message: "Internal error".into(), hint: None }
    }
    fn mk_connect(
        submitting: bool,
        error: Option<ConnectError>,
        cx: &mut folo_ui::Context<crate::app::FoloApp>,
    ) -> ConnectForm {
        ConnectForm {
            id: 1,
            provider: 0,
            fields: Vec::new(),
            name: cx.new(|cx| TextInput::new("", cx)),
            show_command: false,
            submitting,
            error,
        }
    }

    #[test]
    fn persistable_url_reconnected_reset_and_late_fetch_cleanup() {
        assert_eq!(persistable_server_url(" http://10.0.0.5:7878 "), Some("http://10.0.0.5:7878".into()));
        assert_eq!(
            persistable_server_url("https://folo.internal/api"),
            Some("https://folo.internal/api".into())
        );
        for bad in
            ["https://user:secret@host:7878", "http://token@127.0.0.1:7878", "http://127.0.0.1:99999", "   "]
        {
            assert_eq!(persistable_server_url(bad), None, "{bad}");
        }

        let mut h = AppHarness::open();
        let mk_entry = |page, more_error, seq| EntryImages {
            sort: ImageSort::Worst,
            page,
            more: false,
            more_error,
            seq,
        };
        h.act_settle(|this, cx| {
            #[cfg(windows)]
            {
                let confirm = |id: &str| Some(Confirm { id: id.into(), busy: false, error: None });
                this.cloud.disconnect = confirm("c1");
                let c1 = this.control_scope();
                this.cloud.disconnect = confirm("c2");
                assert_ne!(this.control_scope(), c1);
                (this.cloud.disconnect, this.cloud.terminate) = (None, confirm("i1"));
                let i1 = this.control_scope();
                this.cloud.terminate = confirm("i2");
                assert_ne!(this.control_scope(), i1);
            }
            (
                this.throughput,
                this.cloud.providers,
                this.cloud.connections,
                this.cloud.instances,
                this.bench.jobs,
            ) = (
                Load::Failed(unreachable_err()),
                Load::Failed(unreachable_err()),
                Load::Failed(unreachable_err()),
                Load::Failed(unreachable_err()),
                Load::Failed(unreachable_err()),
            );
            this.cloud.offers.insert("c_unreach".into(), Load::Failed(unreachable_err()));
            this.cloud.offers.insert("c_other".into(), Load::Failed(server_err()));
            this.cloud.connect = Some(mk_connect(false, Some(ConnectError::Dialog(unreachable_err())), cx));
            this.cloud.disconnect =
                Some(Confirm { id: "c1".into(), busy: false, error: Some(unreachable_err()) });
            this.cloud.terminate = Some(Confirm { id: "i1".into(), busy: false, error: Some(server_err()) });
            this.bench.previews.insert("b_unreach".into(), Load::Failed(unreachable_err()));
            this.bench.previews.insert("b_other".into(), Load::Failed(server_err()));
            this.bench
                .entry_images
                .insert(("b1".into(), "e_fail".into()), mk_entry(Load::Failed(unreachable_err()), None, 1));
            this.bench.entry_images.insert(
                ("b1".into(), "e_more".into()),
                mk_entry(
                    Load::Ready(BenchEntryImagePage { images: Vec::new(), total: 10, conf: None }),
                    Some(unreachable_err()),
                    2,
                ),
            );
            this.reconnected(cx);
            assert!(
                matches!(this.throughput, Load::Idle)
                    && matches!(this.cloud.providers, Load::Idle)
                    && matches!(this.cloud.connections, Load::Idle)
                    && matches!(this.cloud.instances, Load::Idle)
                    && matches!(this.bench.jobs, Load::Idle)
            );
            assert!(
                !this.cloud.offers.contains_key("c_unreach")
                    && this.cloud.offers.contains_key("c_other")
                    && !this.bench.previews.contains_key("b_unreach")
                    && this.bench.previews.contains_key("b_other")
            );
            assert!(
                this.cloud.connect.as_ref().unwrap().error.is_none()
                    && this.cloud.disconnect.as_ref().unwrap().error.is_none()
                    && this.cloud.terminate.as_ref().unwrap().error.is_some()
            );
            assert!(
                !this.bench.entry_images.contains_key(&("b1".into(), "e_fail".into()))
                    && this
                        .bench
                        .entry_images
                        .get(&("b1".into(), "e_more".into()))
                        .unwrap()
                        .more_error
                        .is_none()
            );

            (this.cloud.instances, this.cloud.instances_failed) = (Load::Ready(Vec::new()), true);
            this.reconnected(cx);
        });
        h.read(|t| assert!(!t.cloud.instances_failed && t.cloud.instances.ready().is_some()));

        h.act_settle(|this, cx| {
            this.cloud.disconnect = Some(Confirm { id: "c1".into(), busy: true, error: None });
            this.cloud.connect = Some(mk_connect(true, None, cx));
            this.fetch(
                cx,
                |_| Err::<(), ApiError>(unreachable_err()),
                |this, r, _| {
                    if let Err(e) = r {
                        if let Some(d) = this.cloud.disconnect.as_mut() {
                            (d.busy, d.error) = (false, Some(e.clone()));
                        }
                        if let Some(c) = this.cloud.connect.as_mut() {
                            (c.submitting, c.error) = (false, Some(ConnectError::Dialog(e)));
                        }
                    }
                },
            );
            this.reconnected(cx);
        });
        h.read(|t| {
            let (d, c) = (t.cloud.disconnect.as_ref().unwrap(), t.cloud.connect.as_ref().unwrap());
            assert!(!d.busy && d.error.is_none() && !c.submitting && c.error.is_none());
        });
    }
}
