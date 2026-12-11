//! First run: what FOLO needs, in order, with the next step as the one primary action.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, FontWeight, IntoElement, ParentElement, Styled, Window, px};

use super::{ScreenDivExt, hstack, row, sm, vstack};
use crate::app::{FoloApp, Route, ServerMode};
use crate::theme::{radius, size, theme, ty};
use crate::ui::*;

const SERVE: &str = "folo serve";

impl FoloApp {
    /// First run: what FOLO needs, in order, with the next step as the one primary action.
    pub(super) fn getting_started(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let mut ui = self.kit(window, cx);
        let add = ui.pri("gs-add", "Add dataset", Some("icons/plus.svg"), |this, w, cx| {
            this.navigate(Route::Datasets, w, cx);
            this.add_dataset_folder(cx);
        });
        let synth = ui.sec("gs-synth", "Generate synthetic", Some("icons/zap.svg"), |this, w, cx| {
            this.navigate(Route::Datasets, w, cx);
            this.open_synth(w, cx);
        });
        let steps = [
            ("icons/images.svg", "Add a dataset", "Choose a YOLO or COCO folder, or generate sample shapes."),
            ("icons/activity.svg", "Train a model", "Start a run and follow loss and mAP as it trains."),
            (
                "icons/scan-eye.svg",
                "Test predictions",
                "Open an image in Playground to see what the model detects.",
            ),
        ];
        let guide = panel(&t)
            .overflow_hidden()
            .child(
                hstack(16.).p(px(24.)).child(crate::app::logo(&t, 40.)).child(
                    vstack(4.).child(text(ty::XL, t.text_primary).child("Get started with FOLO")).child(
                        text(ty::BASE, t.text_secondary)
                            .child("Train your first detector with your own images or a synthetic dataset."),
                    ),
                ),
            )
            .child(row(0.).rule_t(&t).rule_b(&t).children(steps.into_iter().enumerate().map(
                |(i, (glyph, title, detail))| {
                    let ink = if i == 0 { t.accent_text } else { t.text_secondary };
                    vstack(8.)
                        .grow()
                        .p(px(20.))
                        .when(i == 0, |d| d.bg(t.bg_selected))
                        .when(i > 0, |d| d.rule_l(&t))
                        .child(
                            hstack(8.)
                                .child(icon(glyph, 16., ink))
                                .child(sm(ink, format!("Step {}", i + 1)).med()),
                        )
                        .child(
                            vstack(4.)
                                .child(
                                    text(ty::MD, t.text_primary)
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .child(title),
                                )
                                .child(text(ty::BASE, t.text_secondary).child(detail)),
                        )
                },
            )))
            .child(
                row(8.)
                    .pad_xy(20., 16.)
                    .child(add.h(px(size::CONTROL_LG)))
                    .child(synth.h(px(size::CONTROL_LG))),
            );

        let connected = self.server_mode != ServerMode::Mock && self.store.health.ready().is_some();
        let terminal = panel(&t)
            .child(panel_header(&t, "From a terminal"))
            .when(!connected, |d| {
                d.child(
                    self.command_row(
                        "gs-copy-0",
                        SERVE,
                        "Start the server, then connect in Settings.",
                        window,
                        cx,
                    )
                    .rule_b(&t),
                )
            })
            .child(self.command_row(
                "gs-copy-1",
                "folo dataset synth shapes --images 1000",
                "Create a shapes folder in the current directory, then choose it with Add dataset.",
                window,
                cx,
            ))
            .child(
                self.command_row(
                    "gs-copy-2",
                    "folo train --data shapes --epochs 50",
                    "Train in this terminal. This run won’t appear in Desktop.",
                    window,
                    cx,
                )
                .rule_t(&t),
            );
        vstack(16.).max_w(px(1040.)).mx_auto().w_full().child(guide).child(terminal).into_any_element()
    }

    pub(super) fn server_help(&self, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        panel(&t)
            .child(panel_header(&t, "Start a local server"))
            .child(self.command_row(
                "gs-copy-0", SERVE,
                "Run this in a terminal on this computer. Use Connection settings to check the server address.",
                window,
                cx,
            ))
            .into_any_element()
    }

    fn command_row(
        &self,
        key: &'static str,
        command: &'static str,
        help: &'static str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> folo_ui::Div {
        let t = theme(cx);
        let copy = self.kit(window, cx).ico(key, "icons/copy.svg", "Copy command", move |this, _, cx| {
            cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(command.to_string()));
            this.toast(Tone::Neutral, "Copied", Some(format!("`{command}`").into()), cx);
        });
        hstack(16.)
            .pad_xy(16., 12.)
            .child(
                hstack(8.)
                    .w(px(388.))
                    .flex_none()
                    .pl(px(12.))
                    .pr(px(4.))
                    .py(px(4.))
                    .rounded(px(radius::MD))
                    .bg(t.bg_inset)
                    .border_1()
                    .border_color(t.line_subtle)
                    .child(sm(t.text_primary, command).font_family(crate::theme::MONO).grow().ellipsis())
                    .child(copy),
            )
            .child(text(ty::BASE, t.text_secondary).grow().child(help))
    }
}

#[cfg(test)]
mod tests {
    use crate::app::test_helpers::{AppHarness, down_err};
    use crate::store::Load;

    #[test]
    fn setup_and_connection_recovery_offer_the_right_commands() {
        let mut h = AppHarness::open_empty();
        h.settle();
        h.activate("gs-copy-1");
        assert_eq!(h.clipboard(), "folo dataset synth shapes --images 1000");
        h.notify_settle(|app, _| {
            app.store.health = Load::Failed(down_err());
            app.store.runs = Load::Failed(down_err());
        });
        assert!(h.is_mounted("ov-retry-settings"));
        assert!(!h.is_mounted("gs-copy-1"));
        h.activate("gs-copy-0");
        assert_eq!(h.clipboard(), "folo serve");
        h.notify_settle(|app, _| {
            app.store.runs = Load::Failed(crate::api::ApiError::new("unauthorized", "Token required"));
        });
        assert!(!h.is_mounted("gs-copy-0"));
    }
}
