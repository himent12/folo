//! Episode page navigation, late replies while scrubbing and retry of the current frame.

use std::sync::{Arc, atomic::Ordering};

use super::{CallGate, open_world_spy};
use crate::api::{ApiError, Backend, SyntheticWorldDataset};
use crate::store::Load;
use crate::world::WorldTab;

/// Manual comparison of the mounted inspector with a page and detail read directly over HTTP.
#[test]
#[ignore = "requires an isolated server with more than 40 recorded episodes"]
fn real_server_world_episodes() {
    use crate::api::http::HttpBackend;
    use crate::app::Route;
    use crate::app::test_helpers::AppHarness;
    use crate::theme::Mode;

    let url = std::env::var("FOLO_EPISODE_TEST_SERVER").expect("set FOLO_EPISODE_TEST_SERVER");
    let api = Arc::new(HttpBackend::new(&url));
    let id = api
        .world_datasets()
        .unwrap()
        .datasets
        .into_iter()
        .find(|d| d.splits.train + d.splits.val > 40)
        .expect("a second page")
        .id;
    let page = api.world_episodes(&id, None, 40, 40).unwrap();
    let last = page.episodes.last().unwrap();
    let expected = api.world_episode(&id, &last.id).unwrap();
    let mut h = AppHarness::open_live(api, 1280., 900., Mode::Dark);
    h.nav(Route::World);
    h.act_settle(|t, cx| t.world_set_tab(WorldTab::Datasets, cx));
    h.act_settle(|t, cx| t.world_select_dataset(id, cx));
    h.activate_settle("world-ep-page-next");
    h.act_settle(|t, cx| t.world_select_episode(page.episodes.len() - 1, cx));
    h.focus("world-ep-frame");
    h.press_settle("end");
    h.check(|t| {
        let s = &t.world.inspector;
        s.offset == 40
            && s.detail.ready() == Some(&expected)
            && s.index + 1 == expected.frames
            && s.frame.ready().is_some()
    });
    h.capture_live("episodes-last");
    h.press_settle("home");
    h.check(|t| t.world.inspector.index == 0 && t.world.inspector.frame.ready().is_some());
    h.activate_settle("world-ep-page-prev");
    h.check(|t| t.world.inspector.offset == 0 && t.world.inspector.frame.ready().is_some());
}

#[test]
fn world_episode_paging_selects_detail_and_includes_the_last_transition() {
    let (api, mut h) = open_world_spy(true, WorldTab::Datasets);
    let dataset = api
        .world_create_synthetic_dataset(&SyntheticWorldDataset {
            name: "long-list".into(),
            env: "arena".into(),
            episodes: 47,
            steps: 16,
            resolution: 32,
            val_fraction: 0.2,
            seed: 9,
        })
        .unwrap();
    h.act_settle(|t, cx| {
        let id = dataset.id.clone();
        t.world.datasets.ready_mut().unwrap().datasets.push(dataset);
        t.world_select_dataset(id, cx);
    });
    h.activate_settle("world-ep-page-next");
    h.check(|t| {
        let s = &t.world.inspector;
        s.offset == 40 && s.selected == 0 && s.page.ready().unwrap().episodes.len() == 7
    });
    h.act_settle(|t, cx| t.world_select_episode(6, cx));
    h.act_settle(|t, cx| t.world_seek_frame(u32::MAX, cx));
    h.check(|t| {
        let s = &t.world.inspector;
        let detail = s.detail.ready().unwrap();
        detail.id == s.page.ready().unwrap().episodes[6].id
            && s.page.ready().unwrap().episodes[6].total_reward
                == detail.rewards.as_ref().map(|rs| rs.iter().sum::<f32>())
            && s.index == detail.frames - 1
            && s.index as usize == detail.actions.len()
            && s.frame.ready().is_some()
    });
    h.act_settle(|t, cx| {
        t.world.inspector.frame = Load::Failed(ApiError::new("server_unreachable", "Disconnected"));
        t.forget_unreachable_world(cx);
    });
    h.check_eq(
        |t| {
            let s = &t.world.inspector;
            (s.offset, s.selected, s.index == s.last(), s.frame.ready().is_some())
        },
        (40, 6, true, true),
    );
    h.act_settle(|t, cx| {
        t.world.inspector.detail = Load::Failed(ApiError::new("server_unreachable", "Disconnected"));
        t.forget_unreachable_world(cx);
    });
    h.check_eq(
        |t| {
            let s = &t.world.inspector;
            (s.offset, s.selected, s.index, s.frame.ready().is_some())
        },
        (40, 6, 0, true),
    );
    // A persistent failure on the second page must not trap a one-dataset workspace.
    let fail_page = |t: &mut crate::app::FoloApp| {
        t.world.inspector.page = Load::Failed(ApiError::new("internal", "Page unavailable"));
    };
    h.mutate_settle(fail_page);
    h.assert_mounted(&["world-ep-page-prev", "world-ep-retry"]);
    h.activate_settle("world-ep-retry");
    h.check(|t| t.world.inspector.offset == 40 && t.world.inspector.page.ready().is_some());
    h.mutate_settle(fail_page);
    h.activate_settle("world-ep-page-prev");
    h.check(|t| {
        let s = &t.world.inspector;
        s.offset == 0 && s.selected == 0 && s.index == 0 && s.frame.ready().is_some()
    });
}

#[test]
fn world_episode_scrub_coalesces_requests_and_retries_without_changing_position() {
    let (api, mut h) = open_world_spy(true, WorldTab::Datasets);
    h.check(|t| t.world.inspector.frame.ready().is_some() && t.world.inspector.last() >= 4);
    api.frame_requests.lock().unwrap().clear();
    let (gate, entered, release) = CallGate::pair();
    *api.episode_gate.lock().unwrap() = Some(gate);
    h.step_cx(1, |t, cx| t.world_seek_frame(1, cx));
    entered.recv().unwrap();
    h.step_cx(1, |t, cx| {
        for i in 2..=4 {
            t.world_seek_frame(i, cx);
        }
    });
    assert!(h.upd(|t| t.world.inspector.frame.ready().is_none()));
    release.send(()).unwrap();
    h.settle();
    h.check(|t| t.world.inspector.frame.ready().is_some() && t.world.inspector.index == 4);
    assert_eq!(api.frame_requests.lock().unwrap().iter().map(|r| r.1).collect::<Vec<_>>(), [1, 4]);
    api.fail_next_episode_frame.store(true, Ordering::SeqCst);
    h.activate_settle("world-ep-prev");
    h.check(|t| matches!(t.world.inspector.frame, Load::Failed(_)) && t.world.inspector.index == 3);
    h.activate_settle("world-ep-frame-retry");
    h.check(|t| t.world.inspector.frame.ready().is_some() && t.world.inspector.index == 3);
}

#[test]
fn world_episode_late_image_cannot_replace_a_different_dataset() {
    let (api, mut h) = open_world_spy(true, WorldTab::Datasets);
    h.check(|t| t.world.inspector.dataset == "wds_arena" && t.world.inspector.last() > 0);
    let (gate, entered, release) = CallGate::pair();
    *api.episode_gate.lock().unwrap() = Some(gate);
    h.step_cx(1, |t, cx| t.world_seek_frame(1, cx));
    entered.recv().unwrap();
    h.step_cx(1, |t, cx| t.world_select_dataset("wds_breakout".into(), cx));
    let current = h.upd(|t| t.world.inspector.frame.ready().unwrap().clone());
    release.send(()).unwrap();
    h.settle();
    h.check(|t| {
        let s = &t.world.inspector;
        s.detail.ready().unwrap().dataset_id == "wds_breakout"
            && s.index == 0
            && Arc::ptr_eq(&current, s.frame.ready().unwrap())
    });
}
