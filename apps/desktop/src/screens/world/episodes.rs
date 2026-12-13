//! A paged episode selector, image, transport and transition readout for the Datasets tab.

use folo_ui::{AnyElement, Context, Div, IntoElement, ParentElement, SharedString, Styled, Window, div, px};

use crate::api::*;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::screens::kit::*;
use crate::screens::{image_canvas, loading_rows};
use crate::store::Load;
use crate::theme::{Theme, radius, ty};
use crate::ui::*;
use crate::viz::Fit;
use crate::world::EPISODE_PAGE_SIZE;

fn action_label(space: &WorldActionSpace, action: &WorldAction) -> String {
    match action {
        WorldAction::Discrete(i) => {
            if let WorldActionSpace::Discrete { names } = space
                && let Some(name) = names.get(*i as usize)
            {
                return name.replace('_', " ");
            }
            format!("Action {i}")
        }
        WorldAction::Continuous(values) => values
            .iter()
            .enumerate()
            .map(|(i, v)| {
                if let WorldActionSpace::Continuous { names, .. } = space
                    && let Some(name) = names.get(i)
                {
                    return format!("{name} {v:.2}");
                }
                format!("{v:.2}")
            })
            .collect::<Vec<_>>()
            .join(" · "),
    }
}

fn fact(t: &Theme, label: &'static str, value: String) -> Div {
    vstack(4.)
        .min_w_0()
        .flex_1()
        .child(sm(t.text_secondary, label))
        .child(text(ty::MD, t.text_primary).med().wrap().child(value))
}

impl FoloApp {
    pub(super) fn world_episode_panel(
        &self,
        t: &Theme,
        w: &Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let id = self.world.selected_dataset_id.as_ref()?;
        let ds = self.world.datasets.ready()?.datasets.iter().find(|d| &d.id == id)?;
        let state = &self.world.inspector;
        if &state.dataset != id {
            return None;
        }
        let offset = state.offset;
        let previous_page = |ui: &mut ScreenUi<'_, '_, '_, '_>| {
            ui.opt(
                "world-ep-page-prev",
                "Previous page",
                Btn::Secondary,
                Some("icons/chevron-left.svg"),
                (offset == 0).then_some("First page"),
                move |app, _, cx| app.world_episode_page(offset.saturating_sub(EPISODE_PAGE_SIZE), cx),
            )
        };
        let header = panel_header(t, "Episode inspector")
            .child(sm(t.text_secondary, ds.name.clone()).min_w_0().flex_1().ellipsis())
            .child(sm_tnum(
                t.text_secondary,
                format!("{} train · {} val · {:.0} fps", int(ds.splits.train), int(ds.splits.val), ds.fps),
            ));
        let panel = panel_col(t).child(header);
        let body = match &state.page {
            Load::Idle | Load::Loading => loading_rows(t, "world-ep-load", 3),
            Load::Failed(e) => {
                let mut ui = self.kit(w, cx);
                let mut row = hwrap(8.).p(px(16.)).child(sm(t.danger_text, e.message.clone()).wrap());
                if offset > 0 {
                    row = row.child(previous_page(&mut ui));
                }
                row.child(ui.retry("world-ep-retry", move |app, _, cx| app.world_episode_page(offset, cx)))
            }
            Load::Ready(page) if page.episodes.is_empty() => {
                div().p(px(16.)).child(sm(t.text_secondary, "No episodes recorded."))
            }
            Load::Ready(page) => {
                let mut ui = self.kit(w, cx);
                let opts: SelOpts = page
                    .episodes
                    .iter()
                    .map(|ep| {
                        (
                            SharedString::from(ep.id.clone()),
                            Some(SharedString::from(format!("{} · {} frames", ep.split.label(), ep.frames))),
                        )
                    })
                    .collect();
                let current = &page.episodes[state.selected];
                let picker = ui.select(
                    "world-ep-select",
                    current.id.clone().into(),
                    opts,
                    state.selected,
                    |app, i, cx| app.world_select_episode(i, cx),
                );
                let mut controls = hwrap(12.).child(div().grow().min_w(px(192.)).child(picker));
                if page.total > EPISODE_PAGE_SIZE {
                    let end = offset + page.episodes.len() as u64;
                    let previous = previous_page(&mut ui);
                    let next = ui.opt(
                        "world-ep-page-next",
                        "Next page",
                        Btn::Secondary,
                        Some("icons/chevron-right.svg"),
                        (end >= page.total).then_some("Last page"),
                        move |app, _, cx| app.world_episode_page(end, cx),
                    );
                    controls = controls.child(
                        hstack(8.)
                            .child(previous)
                            .child(sm_tnum(
                                t.text_secondary,
                                format!("{}–{} / {}", int(offset + 1), int(end), int(page.total)),
                            ))
                            .child(next),
                    );
                }
                let content = match &state.detail {
                    Load::Idle | Load::Loading => loading_rows(t, "world-ep-detail-load", 3),
                    Load::Failed(e) => hwrap(8.).child(sm(t.danger_text, e.message.clone()).wrap()).child(
                        ui.retry("world-ep-detail-retry", |app, _, cx| {
                            app.world_select_episode(app.world.inspector.selected, cx)
                        }),
                    ),
                    Load::Ready(ep) => self.episode_content(t, ds, ep, w, cx),
                };
                vstack(16.).p(px(16.)).child(controls).child(content)
            }
        };
        Some(panel.child(body).into_any_element())
    }

    fn episode_content(
        &self,
        t: &Theme,
        ds: &WorldDataset,
        ep: &WorldEpisodeDetail,
        w: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let state = &self.world.inspector;
        let (index, last) = (state.index, state.last());
        let stage = match &state.frame {
            Load::Ready(img) => {
                // The episode's resolution describes the longer side only.
                let size = img.size(0);
                let dimensions = (size.width.0 as f32, size.height.0 as f32);
                image_canvas(t, Some(img.clone()), dimensions, vec![], Fit::Contain, false, false)
            }
            Load::Failed(e) => vstack(8.)
                .p(px(12.))
                .items_center()
                .child(sm(t.danger_text, e.message.clone()).wrap())
                .child(self.kit(w, cx).retry("world-ep-frame-retry", |app, _, cx| {
                    app.world_seek_frame(app.world.inspector.index, cx)
                }))
                .into_any_element(),
            Load::Idle | Load::Loading => sm(t.text_tertiary, "Loading frame…").into_any_element(),
        };
        let stage = div()
            .size(px(192.))
            .flex_none()
            .rounded(px(radius::MD))
            .overflow_hidden()
            .bg(t.bg_inset)
            .flex()
            .items_center()
            .justify_center()
            .child(stage);
        let slider =
            (last > 0).then(|| self.slider("world-ep-frame", index as f32, 0., last as f32, 1., w, cx));
        let mut ui = self.kit(w, cx);
        let prev = ui.opt(
            "world-ep-prev",
            "Previous frame",
            Btn::Secondary,
            Some("icons/chevron-left.svg"),
            (index == 0).then_some("First frame"),
            |app, _, cx| app.world_seek_frame(app.world.inspector.index.saturating_sub(1), cx),
        );
        let next = ui.opt(
            "world-ep-next",
            "Next frame",
            Btn::Secondary,
            Some("icons/chevron-right.svg"),
            (index == last).then_some("Last frame"),
            |app, _, cx| app.world_seek_frame(app.world.inspector.index + 1, cx),
        );
        let summary = &state.page.ready().unwrap().episodes[state.selected];
        let mut meta = hwrap(8.)
            .child(badge(t, ep.split.label(), Tone::Neutral))
            .child(sm(t.text_secondary, format!("{} frames", int(ep.frames as u64))));
        if let Some(total) = summary.total_reward {
            meta = meta.child(sm_tnum(t.text_secondary, format!("Return {total:+.2}")));
        }
        let transition = index.checked_sub(1).map(|i| i as usize);
        let action = transition.and_then(|i| ep.actions.get(i)).map_or_else(
            || if index == 0 { "Initial frame".into() } else { "—".into() },
            |a| action_label(&ds.action_space, a),
        );
        let reward = transition.and_then(|i| ep.rewards.as_ref()?.get(i));
        let done = transition.and_then(|i| ep.dones.as_ref()?.get(i));
        let facts = hstack(20.)
            .items_start()
            .child(fact(t, "Action", action))
            .child(fact(t, "Reward", reward.map_or_else(|| "—".into(), |x| format!("{x:.3}"))))
            .child(fact(
                t,
                "Done",
                match done {
                    Some(true) => "Yes",
                    Some(false) => "No",
                    None => "—",
                }
                .into(),
            ));
        let controls = hstack(8.).child(prev).child(div().grow().children(slider)).child(next);
        let details = vstack(12.)
            .grow()
            .min_w(px(368.))
            .child(meta)
            .child(sm_tnum(t.text_secondary, format!("Frame {index} / {last}")))
            .child(controls)
            .child(facts);
        hwrap(24.).child(stage).child(details)
    }
}
