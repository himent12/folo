//! Connection-scoped RL Lab controls. A late poll can never overwrite a cancellation or new result.

use std::sync::Arc;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use folo_ui::{Context, Entity, RenderImage, Subscription, Window};

use crate::api::*;
use crate::app::{FoloApp, Route, text_input};
use crate::input::{InputEvent, TextInput};
use crate::store::world_frame_image;

use super::WorldTab;

pub(crate) const METRICS: [&str; 5] =
    ["Imagined return", "Actor loss", "Critic loss", "Entropy", "World loss"];
pub(crate) const BUDGETS: [u32; 4] = [4, 8, 16, 32];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pending {
    Start(WorldRlConfig),
    Poll,
    Cancel,
}

pub(crate) struct Lab {
    pub environment: WorldRlEnvironment,
    pub seed: Option<Entity<TextInput>>,
    seed_listener: Option<Subscription>,
    pub budget: usize,
    pub current: Option<Arc<WorldRlExperiment>>,
    pub example: bool,
    pub frames: Vec<Arc<RenderImage>>,
    pub distinct_actions: usize,
    pub index: usize,
    pub playing: bool,
    pub metric: usize,
    pub error: Option<ApiError>,
    sequence: u64,
    pending: Option<Pending>,
    // Retain the recovery ID across outages. A read can resume an admitted run without a second POST.
    recovery: Option<(String, WorldRlConfig)>,
}

impl Default for Lab {
    fn default() -> Self {
        Self {
            environment: WorldRlEnvironment::Arena,
            seed: None,
            seed_listener: None,
            budget: 1,
            current: None,
            example: true,
            frames: Vec::new(),
            distinct_actions: 0,
            index: 0,
            playing: false,
            metric: 0,
            error: None,
            sequence: 0,
            pending: None,
            recovery: None,
        }
    }
}

impl Lab {
    pub fn running(&self) -> bool {
        self.current.as_ref().is_some_and(|r| !self.example && !r.phase.is_terminal())
    }

    fn tracked(&self) -> Option<(&str, WorldRlConfig)> {
        if let Some((id, config)) = &self.recovery {
            return Some((id.as_str(), *config));
        }
        self.current.as_ref().map(|r| (r.id.as_str(), r.config))
    }

    pub fn recovering(&self) -> bool {
        self.recovery.is_some() && !matches!(self.pending, Some(Pending::Start(_)))
    }

    pub fn busy(&self) -> bool {
        matches!(self.pending, Some(Pending::Start(_))) || self.running() || self.recovering()
    }

    pub fn stopping(&self) -> bool {
        self.pending == Some(Pending::Cancel)
            || self.current.as_ref().is_some_and(|r| r.phase == WorldRlPhase::Cancelling)
    }

    pub fn seed_value(&self, cx: &folo_ui::App) -> Option<u32> {
        let raw = self.seed.as_ref()?.read(cx).text();
        if raw.len() > 10 || !raw.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        raw.parse().ok()
    }

    pub fn seek(&mut self, index: usize) {
        self.playing = false;
        self.index = index.min(self.frames.len().saturating_sub(1));
    }

    /// Advance to the next nonzero reward, wrapping once and skipping this step.
    pub fn next_reward(&self) -> Option<usize> {
        let replay = &self.current.as_ref()?.report.as_ref()?.replay;
        (1..replay.len()).map(|offset| (self.index + offset) % replay.len()).find(|&i| replay[i].reward != 0.)
    }

    pub fn toggle_play(&mut self) {
        if self.frames.len() < 2 {
            return;
        }
        if self.index + 1 >= self.frames.len() {
            self.index = 0;
        }
        self.playing = !self.playing;
    }

    fn install(&mut self, data: Snapshot, example: bool, cx: &mut Context<FoloApp>) {
        for image in self.frames.drain(..) {
            cx.drop_image(image, None);
        }
        self.frames = data.frames;
        self.distinct_actions = data.run.report.as_ref().map_or(0, |r| {
            r.replay.iter().map(|frame| &frame.action).collect::<std::collections::BTreeSet<_>>().len()
        });
        self.current = Some(Arc::new(data.run));
        self.example = example;
        self.seek(0);
    }
}

struct Snapshot {
    run: WorldRlExperiment,
    frames: Vec<Arc<RenderImage>>,
}

fn invalid() -> ApiError {
    ApiError::new("invalid_response", "The server returned an invalid RL Lab experiment.")
}

impl Snapshot {
    // Decode once per completed experiment, off the render thread for server responses.
    fn decode(run: WorldRlExperiment) -> ApiResult<Self> {
        if run.phase == WorldRlPhase::Unknown {
            return Err(ApiError::new(
                "invalid_response",
                "This server uses a newer RL Lab protocol. Update Desktop.",
            ));
        }
        if run.id.is_empty()
            || (run.phase == WorldRlPhase::Failed) != run.error.is_some()
            || (run.phase == WorldRlPhase::Completed) != run.report.is_some()
            || !(0.0..=1.0).contains(&run.progress)
            || !(1..=folo_api::WORLD_RL_MAX_ITERATIONS).contains(&run.config.iterations)
            || run.world_losses.len() > 128
            || run.world_losses.iter().any(|v| !v.is_finite())
            || run.curve.len() > run.config.iterations as usize
            || run.curve.iter().enumerate().any(|(i, p)| {
                p.iteration as usize != i + 1
                    || [p.actor_loss, p.critic_loss, p.imagined_return, p.entropy]
                        .iter()
                        .any(|v| !v.is_finite())
            })
        {
            return Err(invalid());
        }
        let mut frames = Vec::new();
        if let Some(report) = &run.report {
            if run.curve.len() != run.config.iterations as usize
                || run.world_losses.len() != report.world_steps as usize
                || [
                    report.actor_steps,
                    report.critic_steps,
                    report.world_steps,
                    report.episodes,
                    report.max_steps,
                ]
                .contains(&0)
                || [report.random_return, report.baseline_return, report.trained_return]
                    .iter()
                    .any(|v| !v.is_finite())
                || report.replay.is_empty()
                || report.replay.len() > 64.min(report.max_steps as usize)
            {
                return Err(invalid());
            }
            for (i, frame) in report.replay.iter().enumerate() {
                if frame.done != (i + 1 == report.replay.len())
                    || !frame.reward.is_finite()
                    || frame.png_base64.len() > 64 * 1024
                {
                    return Err(invalid());
                }
                let bytes = STANDARD.decode(&frame.png_base64).map_err(|_| invalid())?;
                let (w, h) =
                    image::ImageReader::with_format(std::io::Cursor::new(&bytes), image::ImageFormat::Png)
                        .into_dimensions()
                        .map_err(|_| invalid())?;
                if !(1..=256).contains(&w) || !(1..=256).contains(&h) {
                    return Err(invalid());
                }
                frames.push(world_frame_image(ImageData::Encoded(bytes)).ok_or_else(invalid)?);
            }
        }
        Ok(Self { run, frames })
    }
}

impl FoloApp {
    pub(crate) fn open_rl_lab(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        if self.label_route_has_renderable_dirty_draft() {
            self.label.editor.pending_switch = Some(crate::label::PendingImageSwitch::RlLab);
            return cx.notify();
        }
        self.navigate(Route::World, w, cx);
        self.world_set_tab(WorldTab::Rl, cx);
    }

    pub(crate) fn rl_available(&self) -> bool {
        self.store.features.iter().any(|f| f == FEATURE_WORLD_RL)
    }

    pub(crate) fn ensure_rl_lab(&mut self, cx: &mut Context<Self>) {
        if self.world.rl.seed.is_none() {
            let input = text_input("Seed", "42", cx);
            self.world.rl.seed_listener =
                Some(cx.subscribe(&input, |_, _, InputEvent::Changed(_), cx| cx.notify()));
            self.world.rl.seed = Some(input);
        }
        if self.world.rl.current.is_none() && self.world.rl.pending.is_none() {
            let sample = include_str!("../../../../design/rl-example.json");
            if let Ok(snapshot) =
                serde_json::from_str(sample).map_err(|_| invalid()).and_then(Snapshot::decode)
            {
                self.world.rl.install(snapshot, true, cx);
            }
        }
    }

    pub(crate) fn rl_start(&mut self, cx: &mut Context<Self>) {
        if !self.rl_available() || self.hold_loading || self.world.rl.busy() {
            return;
        }
        let lab = &self.world.rl;
        let Some(seed) = lab.seed_value(cx) else { return };
        let config = WorldRlConfig { environment: lab.environment, iterations: BUDGETS[lab.budget], seed };
        let mut bytes = [0; 16];
        if getrandom::fill(&mut bytes).is_err() {
            self.world.rl.error =
                Some(ApiError::new("invalid_request", "Could not create an experiment ID."));
            cx.notify();
            return;
        }
        let id = format!("{:032x}", u128::from_be_bytes(bytes));
        self.world.rl.recovery = Some((id.clone(), config));
        self.rl_request(Pending::Start(config), move |api| api.start_world_rl(config, &id), cx);
    }

    pub(crate) fn rl_cancel(&mut self, cx: &mut Context<Self>) {
        if !self.rl_available() || self.hold_loading || !self.world.rl.running() || self.world.rl.stopping() {
            return;
        }
        let Some(id) = self.world.rl.current.as_ref().map(|r| r.id.clone()) else { return };
        self.rl_request(Pending::Cancel, move |api| api.cancel_world_rl(&id), cx);
    }

    pub(crate) fn rl_poll(&mut self, cx: &mut Context<Self>) {
        if !self.rl_available()
            || self.hold_loading
            || !(self.world.rl.running() || self.world.rl.recovering())
            || self.world.rl.pending.is_some()
        {
            return;
        }
        let Some((id, _)) = self.world.rl.tracked() else { return };
        let id = id.to_owned();
        self.rl_request(Pending::Poll, move |api| api.world_rl(&id), cx);
    }

    fn rl_request(
        &mut self,
        kind: Pending,
        request: impl FnOnce(&dyn Backend) -> ApiResult<WorldRlExperiment> + Send + 'static,
        cx: &mut Context<Self>,
    ) {
        let epoch = self.world.epoch;
        let lab = &mut self.world.rl;
        lab.sequence += 1;
        let sequence = lab.sequence;
        let (expected_id, expected_config) = match kind {
            Pending::Start(config) => (None, config),
            Pending::Poll | Pending::Cancel => {
                let Some((id, config)) = lab.tracked() else { return };
                (Some(id.to_owned()), config)
            }
        };
        lab.pending = Some(kind);
        lab.error = None;
        self.fetch(
            cx,
            move |api| {
                let run = request(api)?;
                if run.config != expected_config || expected_id.is_some_and(|id| id != run.id) {
                    return Err(invalid());
                }
                Snapshot::decode(run)
            },
            move |this, response, cx| {
                if this.world.epoch != epoch || this.world.rl.sequence != sequence {
                    return;
                }
                let lab = &mut this.world.rl;
                lab.pending = None;
                match response {
                    Ok(data) => {
                        lab.recovery = None;
                        lab.install(data, false, cx);
                    }
                    Err(mut e) => {
                        if e.code != "server_unreachable" && lab.recovery.take().is_some() {
                            if e.status == Some(404) && kind == Pending::Poll {
                                e.message =
                                    "Could not confirm the start. Older servers may still be training."
                                        .into();
                            }
                        } else if e.status == Some(404) {
                            lab.current = None;
                        }
                        lab.error = Some(e);
                    }
                }
            },
        );
        if kind != Pending::Poll {
            cx.notify();
        }
    }

    pub(super) fn rl_tick(&mut self, tick: u64, cx: &mut Context<Self>) -> bool {
        if self.route != Route::World || self.world.tab != WorldTab::Rl {
            self.world.rl.playing = false;
            return false;
        }
        // A lost read (or lost cancellation response) must not stall the session if
        // the network recovers between connection probes. Only repeat a GET.
        let due = match &self.world.rl.error {
            None => tick.is_multiple_of(5),
            Some(e) => e.code == "server_unreachable" && tick.is_multiple_of(30) && !self.store.unreachable(),
        };
        if due {
            self.rl_poll(cx);
        }
        let lab = &mut self.world.rl;
        if lab.playing && tick.is_multiple_of(2) {
            lab.index = (lab.index + 1).min(lab.frames.len().saturating_sub(1));
            lab.playing = lab.index + 1 < lab.frames.len();
            return true;
        }
        false
    }

    pub(crate) fn rl_export(&mut self, cx: &mut Context<Self>) {
        let Some(run) = self.world.rl.current.as_ref().filter(|r| r.report.is_some()) else { return };
        let filename = format!("folo-rl-{}-{}.json", run.config.environment.as_str(), run.config.seed);
        let built =
            serde_json::to_string_pretty(run.as_ref()).map(|text| (text, filename, "RL experiment".into()));
        self.save_text_export(built.map_err(Into::into), "Exported RL experiment", "Export failed", cx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_incomplete_or_mismatched_results_before_display() {
        let recorded = || {
            serde_json::from_str::<WorldRlExperiment>(include_str!("../../../../design/rl-example.json"))
                .unwrap()
        };
        let mut run = recorded();
        run.error = Some("stale error".into());
        assert!(Snapshot::decode(run).is_err());
        let mut run = recorded();
        run.report = None;
        assert!(Snapshot::decode(run).is_err());
        let mut run = recorded();
        run.curve[0].iteration = 0;
        assert!(Snapshot::decode(run).is_err());
        let mut run = recorded();
        run.world_losses.pop();
        assert!(Snapshot::decode(run).is_err());
        let mut run = recorded();
        run.report.as_mut().unwrap().replay.pop();
        assert!(Snapshot::decode(run).is_err());
        let mut run = recorded();
        run.report.as_mut().unwrap().replay.clear();
        assert!(Snapshot::decode(run).is_err());
        let mut run = recorded();
        run.report.as_mut().unwrap().replay[0].done = true;
        assert!(Snapshot::decode(run).is_err());
        let mut run = recorded();
        run.report.as_mut().unwrap().replay[0].reward = f32::INFINITY;
        assert!(Snapshot::decode(run).is_err());
    }
}
