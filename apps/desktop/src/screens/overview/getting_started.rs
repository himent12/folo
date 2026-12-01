//! First run: what FOLO needs, in order, with the next step as the one primary action.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, FontWeight, IntoElement, ParentElement, Styled, Window, div, px};

use super::{ScreenDivExt, hstack, row, sm, vstack, w_fix};
use crate::app::{FoloApp, Route, ServerMode};
use crate::theme::{radius, theme, ty};
use crate::ui::*;

impl FoloApp {
    /// First run: what FOLO needs, in order, with the next step as the one primary action.
    pub(super) fn getting_started(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let mut ui = self.kit(window, cx);
        let add = ui
            .pri("gs-add", "Add dataset", Some("icons/plus.svg"), |this, w, cx| {
                this.navigate(Route::Datasets, w, cx);
                this.add_dataset_folder(cx);
            })
            .into_any_element();
        let synth = ui
            .sec("gs-synth", "Generate synthetic", Some("icons/zap.svg"), |this, w, cx| {
                this.navigate(Route::Datasets, w, cx);
                this.open_synth(w, cx);
            })
            .into_any_element();
        let step_cards = [
            ("1", "Add a dataset", "A YOLO or COCO folder.", true),
            ("2", "Train a model", "Watch loss and mAP live.", false),
            ("3", "Try it", "Open any image in the Playground.", false),
        ]
        .into_iter()
        .map(|(n, title, body, active)| {
            div().flex().flex_1().flex_basis(px(0.)).min_w_0().child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .gap(px(14.))
                    .p(px(16.))
                    .rounded(px(radius::LG))
                    .border_1()
                    .border_color(if active { t.line_strong } else { t.line_subtle })
                    .when(active, |d| d.bg(t.bg_raised))
                    .child(
                        div()
                            .size(px(24.))
                            .flex_none()
                            .rounded_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .bg(if active { t.accent_fill() } else { t.bg_active })
                            .child(
                                sm(if active { t.on_accent_fill() } else { t.text_tertiary }, n)
                                    .font_weight(FontWeight::SEMIBOLD),
                            ),
                    )
                    .child(
                        vstack(2.)
                            .grow()
                            .child(
                                text(ty::BASE, if active { t.text_primary } else { t.text_secondary })
                                    .med()
                                    .child(title),
                            )
                            .child(rich(&t, ty::SM, t.text_tertiary, body).text_left()),
                    ),
            )
        });
        let steps = panel(&t)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(20.))
            .child(
                hstack(14.).child(crate::app::logo(&t, 32.)).child(
                    vstack(2.)
                        .child(text(ty::LG, t.text_primary).child("Get started with FOLO"))
                        .child(sm(t.text_secondary, "Three steps from images to a model you can run.")),
                ),
            )
            .child(row(12.).children(step_cards))
            .child(row(8.).child(add).child(synth));

        const CMDS: [&str; 3] =
            ["folo serve", "folo dataset synth shapes --images 1000", "folo train --data shapes --epochs 50"];
        let mut cmd = |i: usize, what: &'static str| {
            let c = CMDS[i];
            let copy = self
                .kit(window, cx)
                .ico(&format!("gs-copy-{i}"), "icons/copy.svg", "Copy command", move |this, _, cx| {
                    cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(c.to_string()));
                    this.toast(Tone::Neutral, "Copied", Some(format!("`{c}`").into()), cx);
                })
                .into_any_element();
            hstack(16.)
                .child(
                    w_fix(420.)
                        .flex()
                        .items_center()
                        .gap(px(4.))
                        .pl(px(10.))
                        .pr(px(2.))
                        .py(px(2.))
                        .rounded(px(radius::SM))
                        .bg(t.bg_inset)
                        .child(sm(t.text_primary, c).font_family(crate::theme::MONO).grow().ellipsis())
                        .child(copy),
                )
                .child(sm(t.text_tertiary, what))
        };
        let connected = self.server_mode != ServerMode::Mock && self.store.health.ready().is_some();
        let terminal = panel(&t)
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(text(ty::BASE, t.text_primary).med().child("Or from a terminal"))
            .when(!connected, |d| d.child(cmd(0, "start it, then Connect in Settings")))
            .child(cmd(1, "makes ./shapes in the terminal's folder; then Add dataset → choose it"))
            .child(div().pt(px(6.)).child(caption(&t, "Independent CLI training")))
            .child(cmd(2, "trains here in the terminal; this run won't appear in Desktop"));
        vstack(16.).max_w(px(1040.)).child(steps).child(terminal).into_any_element()
    }
}
