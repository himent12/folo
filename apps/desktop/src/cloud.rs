//! Cloud compute state, actions, and shared rules for Settings › Cloud, New run, and cloud runs.
//!
//! Credentials live only in the Connect dialog's masked inputs, are sent once, and are never logged,
//! toasted, or copied.

use std::collections::{HashMap, HashSet};

use folo_ui::{AppContext, Context, Entity, Focusable, Window};

use crate::api::*;
use crate::app::{FoloApp, Route};
use crate::input::TextInput;
use crate::store::Load;
use crate::ui::Tone;

/// Per-run recovery limits advertised by the server (docs/CLOUD.md).
pub const SPOT_RESUME: &str = "cloud_spot_resume";
pub const DEFAULT_RETRIES: u32 = 3;
pub const MAX_RETRIES: u32 = 20;

#[derive(Default)]
pub struct CloudState {
    pub providers: Load<Vec<CloudProvider>>,
    pub connections: Load<Vec<CloudConnection>>,
    pub instances: Load<Vec<CloudInstance>>,
    /// Keep just the visible cloud run. A replacement worker or a new phase can change its retry count.
    preemption_key: Option<(String, RunStatus, CloudPhase, Option<String>)>,
    preemption_seq: u64,
    pub preemption: Load<Option<RunPreemption>>,
    pub offers: HashMap<String, Load<CloudOfferList>>,
    pub checking: HashSet<String>,
    pub connect: Option<ConnectForm>,
    pub disconnect: Option<Confirm>,
    pub terminate: Option<Confirm>,
    pub connect_seq: u64,
    pub asked_for: HashSet<String>,
    pub instances_seq: u64,
    pub instances_shown: u64,
    pub instances_failed: bool,
    instances_pending: bool,
    /// Instance requested by a Run link, while Settings refreshes its ledger.
    pub reveal_instance: Option<String>,
}

pub struct ConnectForm {
    pub id: u64,
    pub provider: usize,
    pub fields: Vec<Entity<TextInput>>,
    pub name: Entity<TextInput>,
    /// The public Colab login example is expanded.
    pub show_command: bool,
    pub submitting: bool,
    pub error: Option<ConnectError>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConnectError {
    Field(usize, String),
    Dialog(ApiError),
}

pub struct Confirm {
    pub id: String,
    pub busy: bool,
    pub error: Option<ApiError>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ComputeField {
    RunOn,
    Gpu,
    StopAfter,
    Retries,
}

/// Preselected offer: cheapest startable offer meeting `need` VRAM, else cheapest startable with max VRAM.
pub fn pick_offer(offers: &[CloudOffer], need: Option<u64>) -> Option<&CloudOffer> {
    let open = || offers.iter().filter(|o| o.availability != CloudAvailability::None);
    let cheapest = |fits: &dyn Fn(&CloudOffer) -> bool| {
        open()
            .filter(|o| fits(o))
            .min_by(|a, b| a.price_per_hour.unwrap_or(0.).total_cmp(&b.price_per_hour.unwrap_or(0.)))
    };
    let Some(need) = need else { return cheapest(&|_| true) };
    cheapest(&|o| o.vram_bytes >= need).or_else(|| {
        let most = open().map(|o| o.vram_bytes).max()?;
        cheapest(&|o| o.vram_bytes == most)
    })
}

/// GPU menu order: startable offers first, out-of-stock offers after.
pub fn menu_order(offers: &[CloudOffer]) -> Vec<&CloudOffer> {
    let none = |o: &&CloudOffer| o.availability == CloudAvailability::None;
    offers.iter().filter(|o| !none(o)).chain(offers.iter().filter(none)).collect()
}

/// Default `max_hours` from the high end of the estimate (`ceil(high * 1.5 + 0.5h)`, clamped `[1, MAX]`).
pub fn default_max_hours(est_high_s: Option<f64>) -> f32 {
    match est_high_s {
        Some(s) => ((s / 3600. * 1.5 + 0.5).ceil().max(1.) as f32).min(folo_api::MAX_MAX_HOURS),
        None => folo_api::DEFAULT_MAX_HOURS,
    }
}

/// Parse user-typed hours (`0.25..=720`, optional trailing `h`).
pub fn parse_hours(s: &str) -> Option<f32> {
    s.trim()
        .trim_end_matches('h')
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|h| (folo_api::MIN_MAX_HOURS..=folo_api::MAX_MAX_HOURS).contains(h))
}

pub fn form_compute(
    cloud: bool,
    run_on: Option<&str>,
    offer: Option<&str>,
    max_hours: f32,
) -> Option<Compute> {
    let (connection_id, offer_id) = (run_on?, offer?);
    cloud.then(|| Compute {
        connection_id: connection_id.into(),
        offer_id: offer_id.into(),
        max_hours,
        disk_gb: None,
        swarm_size: 1,
    })
}

pub fn field_named(fields: &[CloudField], message: &str) -> Option<usize> {
    let m = message.to_lowercase();
    fields.iter().position(|f| m.contains(&f.key.to_lowercase()) || m.contains(&f.label.to_lowercase()))
}

pub fn compute_error_field(e: &ApiError) -> Option<ComputeField> {
    match e.code.as_str() {
        "offer_not_found" | "cloud_refused" => Some(ComputeField::Gpu),
        "connection_not_found" => Some(ComputeField::RunOn),
        "invalid_config" if e.message.contains("max_hours") => Some(ComputeField::StopAfter),
        "invalid_config" if e.message.contains("max_preempt_retries") => Some(ComputeField::Retries),
        _ => None,
    }
}

pub fn connect_error(provider: &CloudProvider, e: ApiError) -> ConnectError {
    match (e.code.as_str(), provider.fields.iter().position(|f| f.secret)) {
        ("cloud_auth_failed", Some(i)) => {
            let label = &provider.fields[i].label;
            let what = if label.to_lowercase().ends_with("key") { "key".into() } else { in_sentence(label) };
            ConnectError::Field(i, format!("{} rejected this {what}.", provider.name))
        }
        ("invalid_body", _) => field_named(&provider.fields, &e.message)
            .map_or(ConnectError::Dialog(e.clone()), |i| ConnectError::Field(i, e.message)),
        _ => ConnectError::Dialog(e),
    }
}

/// Lowercase a leading capitalized word while preserving initialisms ("API key", "token").
pub fn in_sentence(label: &str) -> String {
    let mut chars = label.chars();
    match (chars.next(), chars.next()) {
        (Some(a), Some(b)) if a.is_uppercase() && b.is_lowercase() => {
            a.to_lowercase().chain(label.chars().skip(1)).collect()
        }
        _ => label.to_string(),
    }
}

fn released_id(c: &RunCloud) -> Option<&String> {
    c.instance_id.as_ref().filter(|_| c.phase == CloudPhase::Released)
}

fn reset_if_failed<T>(load: &mut Load<T>) {
    if load.error().is_some() {
        *load = Load::Idle;
    }
}

impl FoloApp {
    pub fn cloud_on(&self) -> bool {
        self.store.features.iter().any(|f| f == folo_api::FEATURE_CLOUD)
    }

    pub fn cloud_provisions(&self, c: &CloudConnection) -> bool {
        self.cloud.providers.ready().is_some_and(|ps| ps.iter().any(|p| p.id == c.provider && p.provisions))
    }

    /// Use the same gate when rendering the field and creating the run. Zero is an explicit opt-out.
    pub fn preemption_retries(&self) -> Option<u32> {
        let form = self.new_run.as_ref()?;
        let connection = self.connection(form.run_on.as_deref()?)?;
        (self.cloud_on()
            && self.store.features.iter().any(|f| f == SPOT_RESUME)
            && self.cloud_provisions(connection))
        .then_some(form.preempt_retries)
    }

    /// List and SSE summaries omit the configured retry budget. Refresh from detail on transitions.
    pub fn ensure_run_preemption(&mut self, r: &Run, cx: &mut Context<Self>) {
        let Some(c) = &r.cloud else { return };
        if c.provider == "remote" || !self.store.features.iter().any(|f| f == SPOT_RESUME) {
            return;
        }
        let key = (r.id.clone(), r.status, c.phase, c.instance_id.clone());
        if self.cloud.preemption_key.as_ref() == Some(&key) && !self.cloud.preemption.needs_fetch() {
            return;
        }
        let id = r.id.clone();
        self.cloud.preemption_key = Some(key);
        self.cloud.preemption_seq += 1;
        let seq = self.cloud.preemption_seq;
        self.cloud.preemption = Load::Loading;
        self.fetch(
            cx,
            move |api| api.run_preemption(&id),
            move |this, result, _| {
                if this.cloud.preemption_seq == seq {
                    this.cloud.preemption = result.into();
                }
            },
        );
    }

    pub fn colab_swarm_available(&self) -> bool {
        self.cloud_on()
            && self.store.features.iter().any(|f| f == folo_api::FEATURE_COLAB_SWARM)
            && self
                .new_run
                .as_ref()
                .and_then(|f| f.run_on.as_deref())
                .and_then(|id| self.connection(id))
                .is_some_and(|c| c.provider == "colab")
    }

    pub fn colab_swarm_size(&self) -> u32 {
        self.new_run.as_ref().filter(|_| self.colab_swarm_available()).map_or(1, |f| f.swarm_size)
    }

    pub fn ensure_cloud(&mut self, cx: &mut Context<Self>) {
        if !self.cloud_on() {
            return;
        }
        if self.cloud.providers.needs_fetch() {
            self.cloud.providers = Load::Loading;
            self.fetch(cx, |api| api.cloud_providers(), |this, r, _| this.cloud.providers = r.into());
        }
        if self.cloud.connections.needs_fetch() {
            self.load_connections(cx);
        }
        if self.cloud.instances.needs_fetch() {
            self.cloud.instances = Load::Loading;
            self.refresh_instances(cx);
        }
    }

    pub fn load_connections(&mut self, cx: &mut Context<Self>) {
        self.cloud.connections = Load::Loading;
        self.fetch(cx, |api| api.cloud_connections(), |this, r, _| this.cloud.connections = r.into());
    }

    pub fn retry_cloud(&mut self, cx: &mut Context<Self>) {
        reset_if_failed(&mut self.cloud.providers);
        reset_if_failed(&mut self.cloud.connections);
        reset_if_failed(&mut self.cloud.instances);
        let refresh_failed =
            std::mem::take(&mut self.cloud.instances_failed) && self.cloud.instances.ready().is_some();
        self.ensure_cloud(cx);
        if refresh_failed && self.cloud_on() {
            self.refresh_instances(cx);
        }
        cx.notify();
    }

    /// An empty ledger can gain an unconfirmed charge from another client between polls.
    /// Keep Overview current without queueing requests behind a slow server.
    pub(crate) fn poll_cloud_status(&mut self, retry_background: bool, cx: &mut Context<Self>) {
        if self.hold_loading || self.store.unreachable() || !self.cloud_on() {
            return;
        }
        if !self.cloud.instances_pending
            && (self.route == Route::Overview
                || self.instance_alive()
                || self.instances_missing()
                || (retry_background && self.cloud.instances.error().is_some()))
        {
            self.refresh_instances(cx);
        }
        if matches!(self.route, Route::Run(_)) && self.cloud.preemption.error().is_some() {
            self.cloud.preemption = Load::Idle;
            cx.notify();
        }
    }

    pub fn refresh_instances(&mut self, cx: &mut Context<Self>) {
        let covered = self.run_instance_ids();
        self.cloud.instances_pending = true;
        self.cloud.instances_seq += 1;
        let seq = self.cloud.instances_seq;
        self.fetch(
            cx,
            |api| api.cloud_instances(),
            move |this, r, _| {
                if seq == this.cloud.instances_seq {
                    this.cloud.instances_pending = false;
                }
                if seq <= this.cloud.instances_shown {
                    return;
                }
                match r {
                    Ok(list) => {
                        (
                            this.cloud.instances,
                            this.cloud.instances_shown,
                            this.cloud.asked_for,
                            this.cloud.instances_failed,
                        ) = (Load::Ready(list), seq, covered.into_iter().collect(), false);
                    }
                    Err(e) => {
                        this.cloud.instances_failed = true;
                        if this.cloud.instances.ready().is_none() {
                            this.cloud.instances = Load::Failed(e);
                        }
                    }
                }
            },
        );
    }

    fn run_instance_ids(&self) -> Vec<String> {
        self.store
            .runs
            .ready()
            .into_iter()
            .flatten()
            .filter_map(|r| r.cloud.as_ref()?.instance_id.clone())
            .chain(
                self.world
                    .runs
                    .ready()
                    .into_iter()
                    .flat_map(|l| l.runs.iter())
                    .filter_map(|r| r.cloud.as_ref()?.instance_id.clone()),
            )
            .collect()
    }

    pub fn reload_cloud(&mut self) {
        if !self.cloud.connections.is_loading() {
            self.cloud.connections = Load::Idle;
        }
        if !self.cloud.instances.is_loading() {
            self.cloud.instances = Load::Idle;
        }
    }

    pub fn clear_cloud(&mut self) {
        let (connect_seq, reads) = (self.cloud.connect_seq, self.cloud.instances_seq);
        self.cloud =
            CloudState { connect_seq, instances_seq: reads, instances_shown: reads, ..Default::default() };
    }

    pub fn instance_alive(&self) -> bool {
        self.cloud.instances.ready().is_some_and(|l| l.iter().any(|i| i.status.is_alive()))
    }

    pub fn instances_missing(&self) -> bool {
        let Some(list) = self.cloud.instances.ready() else { return false };
        self.run_instance_ids()
            .iter()
            .any(|id| !list.iter().any(|i| &i.id == id) && !self.cloud.asked_for.contains(id))
    }

    pub fn released_instance(&self, c: &RunCloud) -> Option<&CloudInstance> {
        let id = released_id(c)?;
        self.cloud.instances.ready()?.iter().find(|i| &i.id == id)
    }

    pub fn released_instance_unverified(&self, c: &RunCloud) -> bool {
        let Some(id) = released_id(c) else { return false };
        self.cloud
            .instances
            .ready()
            .is_none_or(|list| !list.iter().any(|i| &i.id == id) && !self.cloud.asked_for.contains(id))
    }

    pub fn released_instance_unknown(&self, c: &RunCloud) -> bool {
        self.released_instance_unverified(c)
            && (self.cloud.instances_failed || self.cloud.instances.error().is_some())
    }

    pub fn ensure_offers(&mut self, connection: &str, refresh: bool, cx: &mut Context<Self>) {
        if !refresh && self.cloud.offers.get(connection).is_some_and(|l| !l.needs_fetch()) {
            return;
        }
        self.cloud.offers.insert(connection.to_string(), Load::Loading);
        let (a, b) = (connection.to_string(), connection.to_string());
        self.fetch(
            cx,
            move |api| api.cloud_offers(&a, refresh),
            move |this, r, cx| {
                this.cloud.offers.insert(b, r.into());
                this.sync_compute(cx);
                this.world_sync_compute(cx);
            },
        );
    }

    pub fn sync_compute(&mut self, cx: &mut Context<Self>) {
        let Some(conn) = self.new_run.as_ref().and_then(|f| f.run_on.clone()).filter(|_| self.cloud_on())
        else {
            return;
        };
        if self
            .cloud
            .connections
            .ready()
            .is_some_and(|l| !l.iter().any(|c| c.id == conn && c.status == CloudConnectionStatus::Ok))
        {
            return self.compute_falls_back("Its cloud connection is gone or not working");
        }
        self.ensure_offers(&conn, false, cx);
        let offers = self.cloud.offers.get(&conn).and_then(|l| l.ready()).map(|l| l.offers.clone());
        let need = self.nr_estimate_last.as_ref().and_then(|e| e.est_peak_vram_bytes);
        let high = match &self.nr_estimate {
            Some((_, Load::Ready(e))) if e.device == "cloud" => Some(e.est_total_s_high),
            _ => None,
        };
        let Some(f) = self.new_run.as_mut() else { return };
        if let Some(offers) = &offers {
            let startable =
                |id: &str| offers.iter().any(|o| o.id == id && o.availability != CloudAvailability::None);
            match f.want_offer.take() {
                Some(want) if startable(&want) => f.offer = Some(want),
                Some(_) => return self.compute_falls_back("Its GPU isn't offered right now"),
                None => {}
            }
            if f.offer.as_deref().is_none_or(|id| !offers.iter().any(|o| o.id == id)) {
                f.offer = pick_offer(offers, need).map(|o| o.id.clone());
            }
        }
        let hours = default_max_hours(high);
        if !f.hours_edited && hours != f.max_hours {
            f.max_hours = hours;
            f.hours_input.clone().update(cx, |i, cx| i.set_text(crate::ui::hours_value(hours), cx));
        }
    }

    fn compute_falls_back(&mut self, why: &str) {
        if let Some(f) = self.new_run.as_mut() {
            (f.run_on, f.offer, f.want_offer) = (None, None, None);
            f.swarm_size = 1;
            f.note = Some(format!("{why}: this run trains on this machine. Run on picks another."));
        }
    }

    pub fn provider_name(&self, id: &str) -> String {
        self.cloud
            .providers
            .ready()
            .and_then(|ps| ps.iter().find(|p| p.id == id))
            .map_or(id.into(), |p| p.name.clone())
    }

    pub fn connection(&self, id: &str) -> Option<&CloudConnection> {
        self.cloud.connections.ready()?.iter().find(|c| c.id == id)
    }

    pub fn cloud_device(&self, r: &Run, c: &RunCloud) -> String {
        let width = r.config.compute.as_ref().map_or(1, |v| v.swarm_size);
        let dev = if width > 1 || r.device.is_empty() || r.device.starts_with(&format!("{} at ", c.offer.gpu))
        {
            &c.offer.gpu
        } else {
            &r.device
        };
        let count = if width > 1 { format!("{width} × ") } else { String::new() };
        format!("{} · {count}{}", self.provider_name(&c.provider), crate::ui::device_label(dev))
    }

    pub fn check_connection(&mut self, id: String, cx: &mut Context<Self>) {
        if !self.cloud.checking.insert(id.clone()) {
            return;
        }
        cx.notify();
        let key = id.clone();
        self.fetch(
            cx,
            move |api| api.check_cloud(&id),
            move |this, r, cx| {
                this.cloud.checking.remove(&key);
                match r {
                    Ok(c) => {
                        if let Some(slot) = this
                            .cloud
                            .connections
                            .ready_mut()
                            .and_then(|l| l.iter_mut().find(|x| x.id == c.id))
                        {
                            *slot = c;
                        }
                        this.cloud.offers.remove(&key);
                    }
                    Err(e) => {
                        this.toast(Tone::Danger, "Couldn't check the connection", Some(e.message.into()), cx)
                    }
                }
            },
        );
    }

    pub fn open_connect(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.modal_open() || self.cloud.providers.ready().is_none_or(|p| p.is_empty()) {
            return;
        }
        self.remember_focus(window, cx);
        self.cloud.connect_seq += 1;
        let name = cx.new(|cx| TextInput::new("", cx));
        self.cloud.connect = Some(ConnectForm {
            id: self.cloud.connect_seq,
            provider: 0,
            fields: Vec::new(),
            name,
            show_command: false,
            submitting: false,
            error: None,
        });
        self.set_connect_provider(0, cx);
        if let Some(first) = self.cloud.connect.as_ref().and_then(|f| f.fields.first()) {
            window.focus(&first.read(cx).focus_handle(cx));
        }
        cx.notify();
    }

    pub fn set_connect_provider(&mut self, i: usize, cx: &mut Context<Self>) {
        if self.cloud.connect.as_ref().is_some_and(|f| f.submitting) {
            return;
        }
        let Some(p) = self.cloud.providers.ready().and_then(|ps| ps.get(i)).cloned() else { return };
        let fields = p
            .fields
            .iter()
            .map(|f| {
                cx.new(|cx| {
                    let input = TextInput::new(f.placeholder.clone().unwrap_or_default(), cx);
                    if f.secret { input.masked() } else { input }
                })
            })
            .collect();
        let name = cx.new(|cx| TextInput::new(p.name.clone(), cx));
        if let Some(form) = self.cloud.connect.as_mut() {
            form.show_command = false;
            (form.provider, form.fields, form.name, form.error) = (i, fields, name, None);
        }
        cx.notify();
    }

    pub fn close_connect(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.cloud.connect = None;
        self.restore_focus(window);
        cx.notify();
    }

    pub fn submit_connect(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(provider) =
            self.cloud.connect.as_ref().and_then(|f| self.cloud.providers.ready()?.get(f.provider)).cloned()
        else {
            return;
        };
        let Some(form) = self.cloud.connect.as_mut().filter(|f| !f.submitting) else { return };
        let values: Vec<String> = form.fields.iter().map(|i| i.read(cx).text().trim().to_string()).collect();
        if let Some(i) = provider.fields.iter().zip(&values).position(|(f, v)| f.required && v.is_empty()) {
            form.error = Some(ConnectError::Field(i, format!("{} is required.", provider.fields[i].label)));
            window.focus(&form.fields[i].read(cx).focus_handle(cx));
            return cx.notify();
        }
        let req = ConnectCloud {
            provider: provider.id.clone(),
            name: form.name.read(cx).text().trim().to_string(),
            values: provider
                .fields
                .iter()
                .zip(values)
                .filter(|(_, v)| !v.is_empty())
                .map(|(f, v)| (f.key.clone(), v))
                .collect(),
        };
        (form.submitting, form.error) = (true, None);
        let (form_id, submitted_provider) = (form.id, form.provider);
        cx.notify();
        self.fetch(
            cx,
            move |api| api.connect_cloud(&req),
            move |this, r, cx| {
                let Some(form) = this
                    .cloud
                    .connect
                    .as_mut()
                    .filter(|f| f.id == form_id && f.provider == submitted_provider)
                else {
                    return;
                };
                match r {
                    Ok(c) => {
                        (this.cloud.connect, this.restore_pending) = (None, true);
                        this.toast(Tone::Success, format!("Connected {}", c.name), None, cx);
                        if let Some(list) = this.cloud.connections.ready_mut() {
                            list.push(c);
                        } else {
                            this.load_connections(cx);
                        }
                    }
                    Err(e) => (form.submitting, form.error) = (false, Some(connect_error(&provider, e))),
                }
            },
        );
    }

    fn ask_confirm(
        &mut self,
        slot: fn(&mut CloudState) -> &mut Option<Confirm>,
        id: String,
        cancel_key: &'static str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.remember_focus(window, cx);
        *slot(&mut self.cloud) = Some(Confirm { id, busy: false, error: None });
        window.focus(&self.fh(cancel_key, cx));
        cx.notify();
    }

    fn run_confirm<T: Send + 'static>(
        &mut self,
        slot: fn(&mut CloudState) -> &mut Option<Confirm>,
        cx: &mut Context<Self>,
        call: impl FnOnce(&dyn Backend, &str) -> ApiResult<T> + Send + 'static,
        on_ok: impl FnOnce(&mut Self, &str, T, &mut Context<Self>) + 'static,
    ) {
        let Some(c) = slot(&mut self.cloud).as_mut().filter(|c| !c.busy) else { return };
        (c.busy, c.error) = (true, None);
        let (id, call_id) = (c.id.clone(), c.id.clone());
        cx.notify();
        self.fetch(
            cx,
            move |api| call(api, &call_id),
            move |this, r, cx| match r {
                Ok(val) => {
                    if slot(&mut this.cloud).as_ref().is_some_and(|c| c.id == id) {
                        *slot(&mut this.cloud) = None;
                        this.restore_pending = true;
                    }
                    on_ok(this, &id, val, cx);
                }
                Err(e) => {
                    if let Some(c) = slot(&mut this.cloud).as_mut().filter(|c| c.id == id) {
                        (c.busy, c.error) = (false, Some(e));
                    } else {
                        this.toast(Tone::Danger, e.message, e.hint.map(Into::into), cx);
                    }
                }
            },
        );
    }

    pub fn ask_disconnect(&mut self, id: String, window: &mut Window, cx: &mut Context<Self>) {
        self.ask_confirm(|c| &mut c.disconnect, id, "cd-cancel", window, cx);
    }

    pub fn disconnect(&mut self, cx: &mut Context<Self>) {
        let name = self
            .cloud
            .disconnect
            .as_ref()
            .map(|c| self.connection(&c.id).map_or(c.id.clone(), |x| x.name.clone()))
            .unwrap_or_default();
        self.run_confirm(
            |c| &mut c.disconnect,
            cx,
            |api, id| api.disconnect_cloud(id),
            move |this, id, (), cx| {
                if let Some(list) = this.cloud.connections.ready_mut() {
                    list.retain(|c| c.id != id);
                }
                this.cloud.offers.remove(id);
                this.toast(Tone::Neutral, format!("Disconnected {name}"), None, cx);
            },
        );
    }

    pub fn ask_terminate(&mut self, id: String, window: &mut Window, cx: &mut Context<Self>) {
        self.ask_confirm(|c| &mut c.terminate, id, "ct-cancel", window, cx);
    }

    pub fn terminate(&mut self, cx: &mut Context<Self>) {
        self.run_confirm(
            |c| &mut c.terminate,
            cx,
            |api, id| api.terminate_instance(id),
            |this, _, inst, cx| {
                let verb = if inst.status.is_alive() { "Terminating" } else { "Terminated" };
                let title =
                    format!("{verb} the {} at {}", inst.offer.gpu, this.provider_name(&inst.provider));
                if let Some(slot) =
                    this.cloud.instances.ready_mut().and_then(|l| l.iter_mut().find(|i| i.id == inst.id))
                {
                    *slot = inst;
                }
                this.toast(Tone::Neutral, title, None, cx);
                this.refresh_runs(cx);
            },
        );
    }

    pub fn close_confirm(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        (self.cloud.disconnect, self.cloud.terminate) = (None, None);
        self.restore_focus(window);
        cx.notify();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseState {
    Done,
    Now,
    Next,
    Failed,
    Skipped,
}

/// Phase progression for a cloud run panel, matching Studio's `phaseStates`.
pub fn phase_states(c: &RunCloud, r: &Run, unconfirmed: bool) -> Vec<(CloudPhase, PhaseState)> {
    if c.phase == CloudPhase::Unknown {
        return vec![(CloudPhase::Unknown, PhaseState::Now)];
    }
    if c.phase != CloudPhase::Released {
        return CloudPhase::ALL
            .iter()
            .map(|&p| {
                (
                    p,
                    match p.cmp(&c.phase) {
                        std::cmp::Ordering::Less => PhaseState::Done,
                        std::cmp::Ordering::Equal => PhaseState::Now,
                        std::cmp::Ordering::Greater => PhaseState::Next,
                    },
                )
            })
            .collect();
    }
    let failed = r.status == RunStatus::Failed;
    let collected = c.ended_in == Some(CloudPhase::Collecting)
        && failed
        && !matches!(r.error_code.as_deref(), Some("cloud_sync_failed" | "cloud_instance_lost"));
    let ended = if collected { Some(CloudPhase::Training) } else { c.ended_in };
    let end_state = if failed {
        PhaseState::Failed
    } else if r.status == RunStatus::Stopped && ended < Some(CloudPhase::Training) {
        PhaseState::Skipped
    } else {
        PhaseState::Done
    };
    CloudPhase::ALL
        .iter()
        .map(|&p| {
            (
                p,
                match ended {
                    _ if unconfirmed && p == CloudPhase::Releasing => PhaseState::Now,
                    _ if unconfirmed && p == CloudPhase::Released => PhaseState::Next,
                    None => PhaseState::Done,
                    _ if p >= CloudPhase::Releasing => PhaseState::Done,
                    Some(e) if p < e => PhaseState::Done,
                    _ if collected && p == CloudPhase::Collecting => PhaseState::Done,
                    Some(e) if p == e => end_state,
                    _ => PhaseState::Skipped,
                },
            )
        })
        .collect()
}

pub fn panel_warning(
    c: &RunCloud,
    unconfirmed: bool,
    unknown: bool,
    now: i64,
) -> Option<(&'static str, String, bool)> {
    if let Some(since) = c.unanswered_since.as_deref().and_then(time::parse) {
        Some((
            "icons/wifi-off.svg",
            format!(
                "The worker has not answered since {}. FOLO keeps asking; the run may still be training or waiting there.",
                time::local_deadline(since, now)
            ),
            false,
        ))
    } else if unconfirmed {
        Some((
            "icons/triangle-alert.svg",
            "Termination not confirmed: the instance may still be billed.".into(),
            true,
        ))
    } else if unknown {
        Some(("icons/triangle-alert.svg", "Could not check that the instance is terminated.".into(), true))
    } else {
        None
    }
}

pub fn panel_cost(c: &RunCloud, instance: Option<&CloudInstance>, unknown: bool) -> String {
    if c.provider == "colab" {
        return "Compute units".into();
    }
    let released = c.phase == CloudPhase::Released && !unknown;
    match instance {
        Some(i) => match i.cost_usd {
            None => "not billed".into(),
            Some(usd) if i.status.is_alive() => format!("{} so far", crate::ui::fmt_cost(usd)),
            Some(usd) => crate::ui::fmt_cost(usd),
        },
        None => match (c.cost_usd, c.offer.price_per_hour) {
            (_, None) => "not billed".into(),
            (Some(usd), _) if released => crate::ui::fmt_cost(usd),
            (Some(usd), _) => format!("{} so far", crate::ui::fmt_cost(usd)),
            (None, Some(_)) => "—".into(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offer(id: &str, vram_gib: u64, price: Option<f64>, availability: CloudAvailability) -> CloudOffer {
        CloudOffer {
            id: id.into(),
            gpu: id.into(),
            gpu_count: 1,
            vram_bytes: vram_gib << 30,
            price_per_hour: price,
            region: None,
            detail: None,
            availability,
        }
    }

    #[test]
    fn offer_selection_ordering_hours_compute_and_error_mapping() {
        use CloudAvailability as A;
        let offers = [
            offer("4090-community", 24, Some(0.34), A::None),
            offer("a4000", 16, Some(0.17), A::High),
            offer("4090", 24, Some(0.69), A::High),
            offer("3090", 24, Some(0.22), A::Low),
            offer("a100", 80, Some(1.64), A::Medium),
        ];
        let pick = |need| pick_offer(&offers, need).map(|o| o.id.as_str());
        assert_eq!(
            (pick(None), pick(Some(20 << 30)), pick(Some(40 << 30)), pick(Some(200 << 30))),
            (Some("a4000"), Some("3090"), Some("a100"), Some("a100"))
        );
        assert_eq!(
            pick_offer(&[offer("own", 16, None, A::Unknown), offer("4090", 24, Some(0.69), A::High)], None)
                .map(|o| o.id.as_str()),
            Some("own")
        );
        assert!(pick_offer(&[offer("x", 24, Some(1.), A::None)], None).is_none());
        assert_eq!(
            menu_order(&offers).iter().map(|o| o.id.as_str()).collect::<Vec<_>>(),
            ["a4000", "4090", "3090", "a100", "4090-community"]
        );

        assert_eq!(
            (
                default_max_hours(None),
                default_max_hours(Some(1800.)),
                default_max_hours(Some(60.)),
                default_max_hours(Some(1e7))
            ),
            (12., 2., 1., 720.)
        );
        assert_eq!((parse_hours("0.5h"), parse_hours("0.1"), parse_hours("721")), (Some(0.5), None, None));
        assert!(
            form_compute(true, Some("cc_1"), Some("o_1"), 8.).is_some()
                && form_compute(false, Some("cc_1"), Some("o_1"), 8.).is_none()
                && form_compute(true, None, Some("o_1"), 8.).is_none()
        );

        let api = crate::api::mock::MockBackend::new(0, true);
        let runpod = api.cloud_providers().unwrap().into_iter().find(|p| p.id == "runpod").unwrap();
        let req = |key: &str| ConnectCloud {
            provider: "runpod".into(),
            name: String::new(),
            values: [("api_key".into(), key.into())].into(),
        };
        assert_eq!(
            connect_error(&runpod, api.connect_cloud(&req("rpa_bad_1234")).unwrap_err()),
            ConnectError::Field(0, "RunPod rejected this key.".into())
        );
        assert!(matches!(
            connect_error(&runpod, api.connect_cloud(&req(" ")).unwrap_err()),
            ConnectError::Field(0, _)
        ));
        assert!(matches!(
            connect_error(&runpod, ApiError::new("cloud_unavailable", "down")),
            ConnectError::Dialog(_)
        ));

        for (code, msg, want) in [
            ("offer_not_found", "gone", Some(ComputeField::Gpu)),
            ("cloud_refused", "no capacity", Some(ComputeField::Gpu)),
            ("connection_not_found", "gone", Some(ComputeField::RunOn)),
            ("invalid_config", "max_hours must be from 0.25 to 720", Some(ComputeField::StopAfter)),
            ("invalid_config", "max_preempt_retries must be in 0..=20", Some(ComputeField::Retries)),
            ("invalid_config", "epochs must be 1..=10000", None),
        ] {
            assert_eq!(compute_error_field(&ApiError::new(code, msg)), want);
        }
        let fields = [
            CloudField {
                key: "url".into(),
                label: "Server URL".into(),
                secret: false,
                required: true,
                placeholder: None,
                help: None,
            },
            CloudField {
                key: "token".into(),
                label: "Token".into(),
                secret: true,
                required: true,
                placeholder: None,
                help: None,
            },
        ];
        assert_eq!(
            (
                field_named(&fields, "Token is missing"),
                field_named(&fields, "url: bad"),
                field_named(&fields, "other")
            ),
            (Some(1), Some(0), None)
        );
        assert_eq!((in_sentence("Token").as_str(), in_sentence("API key").as_str()), ("token", "API key"));
    }
}
