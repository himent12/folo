//! Screenshot fixture for a later page and a non-zero World episode transition.

use crate::api::{ApiError, SyntheticWorldDataset};
use crate::app::{FoloApp, ServerMode};
use crate::store::{Load, world_frame_image};
use crate::world::EPISODE_PAGE_SIZE;

pub(super) fn preload(app: &mut FoloApp, fail_frame: bool) {
    if !matches!(app.server_mode, ServerMode::Mock) {
        return;
    }
    let api = &app.store.api;
    let Ok(dataset) = api.world_create_synthetic_dataset(&SyntheticWorldDataset {
        name: "Arena recordings".into(),
        env: "arena".into(),
        episodes: 47,
        steps: 24,
        resolution: 64,
        val_fraction: 0.2,
        seed: 42,
    }) else {
        return;
    };
    let offset = EPISODE_PAGE_SIZE;
    let Ok(page) = api.world_episodes(&dataset.id, None, offset, EPISODE_PAGE_SIZE) else { return };
    let Some(ep) = page.episodes.last() else { return };
    let Ok(detail) = api.world_episode(&dataset.id, &ep.id) else { return };
    let index = detail.frames / 2;
    let frame = if fail_frame {
        Load::Failed(ApiError::new("bad_response", "Could not load this frame."))
    } else {
        let Some(img) = api.world_episode_frame(&dataset.id, &ep.id, index).ok().and_then(world_frame_image)
        else {
            return;
        };
        Load::Ready(img)
    };
    app.world.datasets = api.world_datasets().into();
    app.world.selected_dataset_id = Some(dataset.id.clone());
    let state = &mut app.world.inspector;
    state.dataset = dataset.id;
    state.offset = offset;
    state.selected = page.episodes.len() - 1;
    state.page = Load::Ready(page);
    state.set_detail(Load::Ready(detail));
    state.index = index;
    state.frame = frame;
}
