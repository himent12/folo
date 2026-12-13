//! One bounded episode page, one detail and one decoded frame. A drag can only queue the newest
//! position behind an in-flight frame. Switching episode, page or dataset invalidates all old replies.

use std::sync::Arc;

use folo_ui::{Context, RenderImage};

use super::WorldTab;
use crate::api::{ApiError, WorldEpisodeDetail, WorldEpisodePage};
use crate::app::FoloApp;
use crate::store::{Load, world_frame_image};

pub(crate) const PAGE_SIZE: u64 = 40;

#[derive(Default)]
pub(crate) struct Inspector {
    pub dataset: String,
    pub offset: u64,
    pub page: Load<WorldEpisodePage>,
    pub selected: usize,
    pub detail: Load<WorldEpisodeDetail>,
    pub index: u32,
    pub frame: Load<Arc<RenderImage>>,
    sequence: u64,
}

impl Inspector {
    /// Fold the recorded rewards once when detail arrives, even if the list lacks a total.
    pub(crate) fn set_detail(&mut self, detail: Load<WorldEpisodeDetail>) {
        if let Some(ep) = detail.ready()
            && let Some(summary) = self.page.ready_mut().and_then(|p| p.episodes.get_mut(self.selected))
            && ep.id == summary.id
        {
            summary.frames = ep.frames;
            if let Some(rewards) = &ep.rewards
                && rewards.len() + 1 == ep.frames as usize
            {
                let total = rewards.iter().map(|&r| f64::from(r)).sum::<f64>() as f32;
                summary.total_reward = total.is_finite().then_some(total);
            }
        }
        self.detail = detail;
    }

    pub fn last(&self) -> u32 {
        self.detail.ready().map_or(0, |ep| ep.frames.saturating_sub(1))
    }

    fn release(&mut self, cx: &mut Context<FoloApp>) {
        if let Load::Ready(img) = std::mem::take(&mut self.frame) {
            cx.drop_image(img, None);
        }
    }

    fn reset(&mut self, cx: &mut Context<FoloApp>) {
        self.release(cx);
        *self = Self { sequence: self.sequence + 1, ..Self::default() };
    }
}

impl FoloApp {
    pub(super) fn clear_world_episodes(&mut self, cx: &mut Context<Self>) {
        self.world.inspector.reset(cx);
    }

    pub(crate) fn ensure_world_episodes(&mut self, dataset: &str, cx: &mut Context<Self>) {
        if !self.world_on() || self.hold_loading || self.world.tab != WorldTab::Datasets {
            return;
        }
        let state = &self.world.inspector;
        if state.dataset != dataset {
            self.world_episode_page(0, cx);
        } else if state.page.needs_fetch() {
            self.world_episode_page(state.offset, cx);
        } else if state.page.ready().is_some_and(|p| !p.episodes.is_empty()) && state.detail.needs_fetch() {
            self.world_select_episode(state.selected, cx);
        } else if state.detail.ready().is_some() && state.frame.needs_fetch() {
            self.world_seek_frame(state.index, cx);
        }
    }

    pub(crate) fn world_episode_page(&mut self, offset: u64, cx: &mut Context<Self>) {
        let Some(id) = self.world.selected_dataset_id.clone() else { return };
        let state = &mut self.world.inspector;
        state.reset(cx);
        state.dataset = id.clone();
        state.offset = offset;
        state.page = Load::Loading;
        let (epoch, seq) = (self.world.epoch, state.sequence);
        self.fetch(
            cx,
            move |api| api.world_episodes(&id, None, offset, PAGE_SIZE),
            move |app, result, cx| {
                let state = &mut app.world.inspector;
                if app.world.epoch != epoch || state.sequence != seq {
                    return;
                }
                state.page = result.into();
                if let Some(page) = state.page.ready() {
                    if page.episodes.is_empty() && offset != 0 {
                        // A dataset can shrink between page requests.
                        app.world_episode_page(0, cx);
                    } else if !page.episodes.is_empty() {
                        app.world_select_episode(0, cx);
                    }
                }
            },
        );
        cx.notify();
    }

    pub(crate) fn world_select_episode(&mut self, index: usize, cx: &mut Context<Self>) {
        let state = &mut self.world.inspector;
        let Some(ep) = state.page.ready().and_then(|p| p.episodes.get(index)) else { return };
        let (dataset, id) = (state.dataset.clone(), ep.id.clone());
        state.release(cx);
        state.selected = index;
        state.index = 0;
        state.detail = Load::Loading;
        state.sequence += 1;
        let (epoch, seq) = (self.world.epoch, state.sequence);
        self.fetch(
            cx,
            move |api| {
                let detail = api.world_episode(&dataset, &id)?;
                if detail.dataset_id != dataset || detail.id != id || detail.frames == 0 {
                    return Err(ApiError::new("bad_response", "The server returned an invalid episode."));
                }
                Ok(detail)
            },
            move |app, result, cx| {
                if app.world.epoch != epoch || app.world.inspector.sequence != seq {
                    return;
                }
                app.world.inspector.set_detail(result.into());
                app.world_seek_frame(0, cx);
            },
        );
        cx.notify();
    }

    pub(crate) fn world_seek_frame(&mut self, index: u32, cx: &mut Context<Self>) {
        let state = &mut self.world.inspector;
        let Some(detail) = state.detail.ready() else { return };
        let index = index.min(state.last());
        if state.index == index && state.frame.ready().is_some() {
            return;
        }
        state.index = index;
        cx.notify();
        if matches!(state.frame, Load::Loading) {
            return;
        }
        let (dataset, id) = (detail.dataset_id.clone(), detail.id.clone());
        state.release(cx);
        state.frame = Load::Loading;
        let (epoch, seq) = (self.world.epoch, state.sequence);
        self.fetch(
            cx,
            move |api| {
                let raw = api.world_episode_frame(&dataset, &id, index)?;
                world_frame_image(raw)
                    .ok_or_else(|| ApiError::new("bad_response", "Could not decode the episode frame."))
            },
            move |app, result, cx| {
                let state = &mut app.world.inspector;
                if app.world.epoch != epoch || state.sequence != seq {
                    return;
                }
                if index != state.index {
                    state.frame = Load::Idle;
                    let target = state.index;
                    app.world_seek_frame(target, cx);
                } else {
                    state.frame = result.into();
                }
            },
        );
    }
}
