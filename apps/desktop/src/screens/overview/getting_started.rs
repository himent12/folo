//! First run: what FOLO needs, in order, with the next step as the one primary action.

use std::sync::LazyLock;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, FontWeight, IntoElement, ParentElement, Styled, Window, div, px};

use super::{ScreenDivExt, hstack, row, sm, vstack};
use crate::api::{BBox, ImageData};
use crate::app::{FoloApp, Route, ServerMode};
use crate::screens::image_canvas;
use crate::store::{ImgKey, ImgKind, ImgSlot};
use crate::theme::{radius, size, theme, ty};
use crate::ui::*;
use crate::viz::{DrawBox, Fit};

const SERVE: &str = "folo serve";

const PHOTO: &[u8] = include_bytes!("../../../../../design/fasteners.webp");
#[derive(serde::Deserialize)]
struct Example {
    width: u32,
    height: u32,
    classes: Vec<String>,
    boxes: Vec<BBox>,
}
static EXAMPLE: LazyLock<Example> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../../design/fasteners.json"))
        .expect("checked example annotations")
});

impl FoloApp {
    /// A known local example, decoded once by the same background image queue as the dataset browser.
    fn guide_photo(&mut self, width: f32, cx: &mut Context<Self>) -> Option<AnyElement> {
        let key = ImgKey {
            dataset: "example:fasteners".into(),
            image: "fasteners.webp".into(),
            kind: ImgKind::Full,
        };
        let image = match self.store.images_px.get(&key) {
            Some(ImgSlot::Ready(img)) => Some(img.clone()),
            Some(ImgSlot::Failed) => return None,
            Some(ImgSlot::Loading) => None,
            None => {
                if !self.hold_loading && self.store.images_px.begin(&key) {
                    self.load_cached_image(key, |_| Ok(ImageData::Encoded(PHOTO.to_vec())), cx);
                }
                None
            }
        };
        let t = theme(cx);
        let content = match image {
            Some(img) => {
                let boxes = if self.show_example_boxes {
                    EXAMPLE
                        .boxes
                        .iter()
                        .map(|b| DrawBox {
                            label: EXAMPLE.classes.get(b.class as usize).cloned().map(Into::into),
                            ..DrawBox::new(b.class, b.x1, b.y1, b.x2, b.y2)
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                image_canvas(
                    &t,
                    Some(img),
                    (EXAMPLE.width as f32, EXAMPLE.height as f32),
                    boxes,
                    Fit::Contain,
                    true,
                    true,
                )
            }
            None => skeleton(&t, "gs-example-photo").into_any_element(),
        };
        Some(
            div()
                .w_full()
                .h(px(width * EXAMPLE.height as f32 / EXAMPLE.width as f32))
                .flex_none()
                .rounded(px(radius::LG))
                .overflow_hidden()
                .bg(t.bg_inset)
                .child(content)
                .into_any_element(),
        )
    }

    /// First run: keep the example and the next step together at every window size.
    pub(super) fn getting_started(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let width = self.content_width(window).min(1040.);
        let photo_width = (width * 0.46).floor();
        let photo = self.guide_photo(photo_width, cx);
        let visible = self.show_example_boxes;
        let mut ui = self.kit(window, cx);
        let add = ui.pri("gs-add", "Add dataset", Some("icons/plus.svg"), |this, w, cx| {
            this.navigate(Route::Datasets, w, cx);
            this.add_dataset_folder(w, cx);
        });
        let synth = ui.sec("gs-synth", "Generate sample set", Some("icons/zap.svg"), |this, w, cx| {
            this.navigate(Route::Datasets, w, cx);
            this.open_synth(w, cx);
        });
        let step = |index: u8, title: &'static str, detail: &'static str| {
            let start = index == 1;
            row(12.)
                .flex_none()
                .child(
                    div()
                        .size(px(28.))
                        .flex_none()
                        .flex()
                        .items_center()
                        .justify_center()
                        .rounded(px(14.))
                        .border_1()
                        .border_color(if start { t.bg_selected } else { t.line_default })
                        .when(start, |d| d.bg(t.bg_selected))
                        .child(
                            sm(if start { t.accent_text } else { t.text_secondary }, index.to_string()).med(),
                        ),
                )
                .child(
                    vstack(4.)
                        .grow()
                        .child(text(ty::MD, t.text_primary).font_weight(FontWeight::SEMIBOLD).child(title))
                        .child(text(ty::BASE, t.text_secondary).wrap().child(detail)),
                )
        };
        let steps = vstack(20.)
            .grow()
            .child(
                text(ty::XL, t.text_primary)
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Train your first detector"),
            )
            .child(
                vstack(12.)
                    .child(step(
                        1,
                        "Add a dataset",
                        "Choose a YOLO or COCO folder, or start with labeled shapes.",
                    ))
                    .child(
                        row(8.)
                            .pl(px(40.))
                            .flex_none()
                            .child(add.h(px(size::CONTROL_LG)))
                            .child(synth.h(px(size::CONTROL_LG))),
                    ),
            )
            .child(step(
                2,
                "Train a model",
                "Pick a model size and follow the validation scores as it learns.",
            ))
            .child(step(
                3,
                "Inspect predictions",
                "Try a new image in the Playground and adjust the confidence threshold.",
            ));
        let example = photo.map(|photo| {
            let toggle = ui.switch("gs-example-boxes", visible, |this, _, cx| {
                this.show_example_boxes = !this.show_example_boxes;
                cx.notify();
            });
            vstack(8.).w(px(photo_width)).flex_none().child(photo).child(
                hstack(8.)
                    .child(sm(t.text_tertiary, "Example annotations").grow())
                    .child(sm(t.text_secondary, "Show boxes"))
                    .child(toggle),
            )
        });
        let guide = panel(&t).flex_none().child(hstack(24.).p(px(24.)).child(steps).children(example));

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
        vstack(16.).w(px(width)).mx_auto().child(guide).child(terminal.flex_none()).into_any_element()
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
        h.activate("gs-example-boxes");
        h.check(|app| !app.show_example_boxes);
        h.activate("gs-example-boxes");
        h.check(|app| app.show_example_boxes);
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
