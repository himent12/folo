//! The datasets strip and its cards, and the panels' quiet links ("All datasets →").

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{ClickBgExt, ScreenDivExt, hstack, row, sm, tip0, vstack};
use crate::api::{Label, SplitsExt};
use crate::app::{FoloApp, Route, act};
use crate::screens::cell2;
use crate::theme::{radius, theme};
use crate::ui::*;

impl FoloApp {
    pub(super) fn dataset_strip(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let all = self.view_all("ov-ds-all", "All datasets", Route::Datasets, window, cx);
        let datasets = self.store.datasets.ready().cloned().unwrap_or_default();
        let cards: Vec<AnyElement> =
            datasets.iter().take(3).map(|d| self.dataset_card(d, window, cx)).collect();
        let failed = self.store.datasets.error().cloned().map(|e| {
            let retry = self.kit(window, cx).pri(
                "ov-ds-retry",
                "Retry",
                Some("icons/refresh-cw.svg"),
                |this, _, cx| this.retry_all(cx),
            );
            let hint = e.hint.clone().unwrap_or_else(|| format!("Error code {}", e.code));
            empty_state(&t, "icons/circle-alert.svg", &e.message, &hint, Tone::Danger).child(retry)
        });
        panel(&t)
            .flex()
            .flex_col()
            .child(panel_header(&t, "Datasets").child(all))
            .map(|d| {
                if let Some(failed) = failed {
                    d.child(failed)
                } else if cards.is_empty() && self.store.datasets.ready().is_some() {
                    d.child(empty_state(
                        &t,
                        "icons/images.svg",
                        "No datasets registered",
                        "Datasets you add or generate show up here with a preview of their images.",
                        Tone::Neutral,
                    ))
                } else if cards.is_empty() {
                    d.child(row(16.).p(px(16.)).children(
                        (0..3).map(|i| div().flex_1().h(px(196.)).child(skeleton(&t, format!("ov-ds-{i}")))),
                    ))
                } else {
                    let n = cards.len();
                    let slot = || div().flex_grow().flex_basis(px(0.)).min_w_0();
                    d.child(
                        row(16.)
                            .p(px(16.))
                            .children(cards.into_iter().map(|c| slot().flex().child(c).into_any_element()))
                            .children((n..3).map(|_| slot())),
                    )
                }
            })
            .into_any_element()
    }

    /// Dataset card: a 2×2 mosaic of its first images, name and counts, and its class balance along
    /// the bottom edge.
    pub fn dataset_card(
        &mut self,
        d: &crate::api::Dataset,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        self.ensure_dataset_card(d, cx);
        let metas = self.card_images(&d.id, 4);
        let tiles: Vec<AnyElement> = (0..4)
            .map(|i| match metas.get(i) {
                Some(m) => {
                    let tile = self.tile(&d.id, m, true, false, crate::viz::Fit::Cover, false, cx);
                    div().flex_1().h_full().overflow_hidden().child(tile).into_any_element()
                }
                None => div().flex_1().h_full().bg(t.bg_raised).into_any_element(),
            })
            .collect();
        let mut it = tiles.into_iter();
        let row1: Vec<AnyElement> = it.by_ref().take(2).collect();
        let row2: Vec<AnyElement> = it.collect();
        let id = d.id.clone();
        let key = format!("ds-card-{}", d.id);
        let view = self.effective_dataset(d).clone();
        let counts = view.stats.as_ref().map(|s| s.class_counts.clone());
        let (badge_label, badge_tone, problem) = self.dataset_card_badge(&view);
        let mut full = format!(
            "{} · {} · {}",
            view.name,
            counted(view.splits.total(), "image", "images"),
            counts.as_deref().map_or_else(|| view.classes.join(", "), |c| balance_text(&view.classes, c))
        );
        if let Some(why) = &problem {
            full = format!("{full} · {badge_label}: {why}");
        }
        let focused = self.ring(&self.fh(key.clone(), cx), window);
        let card = div()
            .id(SharedString::from(key.clone()))
            .tooltip(tip0(full.clone()))
            .when(focused, |d| d.child(crate::controls::focus_tip(&t, full.clone(), 196.)))
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .rounded(px(radius::LG))
            .bg(t.bg_panel)
            .border_1()
            .border_color(t.line_default)
            .overflow_hidden()
            .cursor_pointer()
            .hover(|s| s.border_color(t.line_strong))
            .active(|s| s.bg(crate::theme::over(t.bg_panel, t.bg_active)))
            .child(
                vstack(1.)
                    .h(px(136.))
                    .bg(t.bg_inset)
                    .child(row(1.).flex_1().children(row1))
                    .child(row(1.).flex_1().children(row2)),
            )
            .child(
                hstack(8.)
                    .p(px(12.))
                    .justify_between()
                    .rule_t(&t)
                    .child(cell2(&t, view.name.clone(), card_facts(&view, self.dataset_unreadable(&d.id))))
                    .child(badge(&t, badge_label, badge_tone)),
            )
            .child(class_strip(&t, counts.as_deref()));
        self.kit(window, cx).bind_any(card, &key, radius::LG, move |this, w, cx| {
            this.navigate(Route::Dataset(id.clone()), w, cx)
        })
    }

    /// A dataset card's badge: its format, or what is wrong with it when its own read failed.
    pub(crate) fn dataset_card_badge(&self, d: &crate::api::Dataset) -> (&'static str, Tone, Option<String>) {
        let failed = self.store.dataset.get(&d.id).and_then(|l| l.error());
        match failed.and_then(|e| dataset_problem(e).map(|label| (label, e.message.clone()))) {
            Some((label, why)) => (label, Tone::Warning, Some(why)),
            None => (d.format.label(), Tone::Neutral, None),
        }
    }

    /// The server can't read this listed dataset itself now.
    pub(crate) fn dataset_unreadable(&self, id: &str) -> bool {
        self.store.dataset.get(id).and_then(|l| l.error()).is_some_and(|e| dataset_problem(e).is_some())
    }

    /// A panel header's quiet link to where it leads ("All runs →").
    pub fn quiet_link(
        &self,
        key: &str,
        label: &'static str,
        window: &Window,
        cx: &mut Context<Self>,
        action: crate::app::Action,
    ) -> AnyElement {
        let t = theme(cx);
        let group = SharedString::from(format!("{key}-link"));
        let el = hstack(4.)
            .id(SharedString::from(key.to_string()))
            .group(group.clone())
            .px(px(6.))
            .mr(px(-6.))
            .h(px(28.))
            .rounded(px(radius::SM))
            .click_bg(&t)
            .child(
                sm(t.text_secondary, label)
                    .med()
                    .nw()
                    .group_hover(group.clone(), |s| s.text_color(t.text_primary)),
            )
            .child(
                icon("icons/arrow-right.svg", 12., t.text_secondary)
                    .group_hover(group, |s| s.text_color(t.text_primary)),
            );
        self.bind(el, key, radius::SM, window, cx, action).into_any_element()
    }

    /// The quiet link from a panel to the list it previews ("All datasets →").
    pub fn view_all(
        &self,
        key: &str,
        label: &'static str,
        route: Route,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.quiet_link(key, label, window, cx, act(move |this, w, cx| this.navigate(route.clone(), w, cx)))
    }
}

/// A card's counts, "24 images · 3 classes".
pub(crate) fn card_facts(d: &crate::api::Dataset, last_known: bool) -> String {
    format!(
        "{}{} · {}",
        counted(d.splits.total(), "image", "images"),
        if last_known { " (last known)" } else { "" },
        counted(d.classes.len() as u64, "class", "classes")
    )
}

/// What a failed read of a listed dataset means for its card, in Studio's words.
pub(crate) fn dataset_problem(e: &crate::api::ApiError) -> Option<&'static str> {
    match e.code.as_str() {
        "path_not_found" => Some("Folder missing"),
        "server_unreachable" | "unauthorized" | "http_error" | "bad_response" | "not_supported"
        | "dataset_not_found" | "internal" => None,
        _ => Some("Can't read"),
    }
}

fn class_strip(t: &crate::theme::Theme, counts: Option<&[u64]>) -> folo_ui::Div {
    let strip = div().h(px(STRIP_H)).w_full().flex().gap(px(1.)).bg(t.bg_active);
    match counts.filter(|c| c.iter().any(|&n| n > 0)) {
        None => strip,
        Some(c) => {
            strip.bg(t.bg_panel).children(c.iter().enumerate().filter(|(_, n)| **n > 0).map(|(i, &n)| {
                let mut d = div().h_full().flex_basis(px(0.)).min_w(px(1.)).bg(t.class(i as u32));
                d.style().flex_grow = Some(n as f32);
                d
            }))
        }
    }
}

const STRIP_H: f32 = 4.;

/// The breakdown in words: classes largest first, the first ten and the rest summed.
pub(crate) fn balance_text(classes: &[String], counts: &[u64]) -> String {
    let mut ranked: Vec<(usize, u64)> = counts.iter().copied().enumerate().filter(|(_, n)| *n > 0).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    if ranked.is_empty() {
        return "no boxes yet".to_string();
    }
    let name = |i: usize| classes.get(i).cloned().unwrap_or_else(|| format!("class {i}"));
    let mut parts: Vec<String> =
        ranked.iter().take(10).map(|&(i, n)| format!("{} {}", name(i), int(n))).collect();
    let rest = &ranked[ranked.len().min(10)..];
    if !rest.is_empty() {
        parts.push(format!("{} more classes {}", rest.len(), int(rest.iter().map(|r| r.1).sum())));
    }
    parts.join(" · ")
}

#[cfg(test)]
mod tests {
    use super::{balance_text, dataset_problem};
    use crate::api::ApiError;

    #[test]
    fn an_unreadable_dataset_is_named_on_its_card() {
        let e = |code: &str| ApiError::new(code, "x");
        assert_eq!(dataset_problem(&e("invalid_dataset")), Some("Can't read"));
        assert_eq!(dataset_problem(&e("unknown_format")), Some("Can't read"));
        assert_eq!(dataset_problem(&e("path_not_found")), Some("Folder missing"));
        assert_eq!(dataset_problem(&e("server_unreachable")), None);
        assert_eq!(dataset_problem(&e("unauthorized")), None);
    }

    #[test]
    fn the_balance_reads_largest_first_and_sums_past_ten() {
        let names: Vec<String> = ["circle", "square", "star"].iter().map(|s| s.to_string()).collect();
        assert_eq!(balance_text(&names, &[10, 1200, 0]), "square 1,200 · circle 10");
        let many: Vec<String> = (0..12).map(|i| format!("c{i}")).collect();
        let counts: Vec<u64> = (0..12).map(|i| 100 - i).collect();
        assert!(balance_text(&many, &counts).ends_with("· 2 more classes 179"));
        assert_eq!(balance_text(&names, &[0, 0, 0]), "no boxes yet");
    }
}
