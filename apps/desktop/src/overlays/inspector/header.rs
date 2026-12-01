//! Top header bar of the image inspector: stepping, box/label toggles, Playground jump, zoom, close.

use folo_ui::{
    AnyElement, Context, IntoElement, ParentElement, StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::app::{FoloApp, Route, act};
use crate::controls::Btn;
use crate::theme::{Theme, ty};
use crate::ui::*;

use super::super::hstack;

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inspector_header(
        &mut self,
        t: &Theme,
        ds_id: &str,
        img_id: &str,
        sample_run: Option<&str>,
        counter: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let insp = self.inspector.as_ref().unwrap();
        let (zoom, show_boxes, show_labels) = (insp.zoom, insp.boxes, insp.labels);
        let prev = self.icon_button(
            "insp-prev",
            "icons/chevron-left.svg",
            "Previous (←)",
            window,
            cx,
            act(|this, _, cx| this.step_inspector(-1, cx)),
        );
        let next = self.icon_button(
            "insp-next",
            "icons/chevron-right.svg",
            "Next (→)",
            window,
            cx,
            act(|this, _, cx| this.step_inspector(1, cx)),
        );
        let close = self.icon_button(
            "insp-close",
            "icons/x.svg",
            "Close (Esc)",
            window,
            cx,
            act(|this, w, cx| this.close_inspector(w, cx)),
        );
        let boxes_toggle = self
            .chip(
                "insp-boxes-toggle",
                "Boxes",
                show_boxes,
                None,
                None,
                window,
                cx,
                act(|this, _, cx| this.toggle_inspector_boxes(cx)),
            )
            .tooltip(crate::controls::tip("Toggle bounding boxes", Some("B")));
        let labels_tip = if show_boxes { "Toggle label chips" } else { "Show boxes and label chips" };
        let labels_toggle = self
            .chip(
                "insp-labels-toggle",
                "Labels",
                show_boxes && show_labels,
                None,
                None,
                window,
                cx,
                act(|this, _, cx| this.toggle_inspector_labels(cx)),
            )
            .tooltip(crate::controls::tip(labels_tip, Some("L")));
        let pg_label =
            if window.viewport_size().width < px(1060.) { "Playground" } else { "Try in Playground" };
        let pg_blocked = self.open_image_blocked();
        let (pg_ds, pg_img) = (ds_id.to_string(), img_id.to_string());
        let sample_model = sample_run.and_then(|run| self.store.run(run)).and_then(|r| r.model_id.clone());
        let mut playground_btn = self.action_button(
            "insp-playground",
            pg_label,
            Btn::Secondary,
            Some("icons/scan-eye.svg"),
            pg_blocked,
            window,
            cx,
            act(move |this, w, cx| {
                if let Some(mid) = sample_model.as_deref()
                    && this.store.model(mid).is_some()
                {
                    this.pick_play_model(mid.to_string(), cx);
                }
                this.close_inspector(w, cx);
                this.navigate(Route::Playground, w, cx);
                this.play_dataset_image(&pg_ds, &pg_img, cx);
            }),
        );
        if pg_blocked.is_none() {
            playground_btn =
                playground_btn.tooltip(crate::controls::tip("Run a model on this image in Playground", None));
        }
        if zoom <= 1.0 && self.fh("insp-fit", cx).is_focused(window) {
            self.focus_key("insp-zoom-in", window, cx);
        }
        let zoom_ctrls = hstack(2.)
            .child(self.icon_button(
                "insp-zoom-out",
                "icons/zoom-out.svg",
                "Zoom out",
                window,
                cx,
                act(|this, _, cx| this.zoom_by(1.0 / 1.4, cx)),
            ))
            .child(self.zoom_readout(
                "insp-fit",
                zoom,
                window,
                cx,
                act(|this, _, cx| {
                    this.reset_inspector_view(false);
                    cx.notify();
                }),
            ))
            .child(self.icon_button(
                "insp-zoom-in",
                "icons/zoom-in.svg",
                "Zoom in",
                window,
                cx,
                act(|this, _, cx| this.zoom_by(1.4, cx)),
            ));
        let sep = || div().w(px(1.)).h(px(16.)).bg(t.line_subtle);
        hstack(8.)
            .h(px(48.))
            .flex_none()
            .px(px(12.))
            .bg(t.bg_overlay)
            .border_b_1()
            .border_color(t.line_subtle)
            .child(prev)
            .child(next)
            .child(text(ty::SM, t.text_secondary).tnum().whitespace_nowrap().child(counter))
            .child(div().flex_1())
            .child(boxes_toggle)
            .child(labels_toggle)
            .child(sep())
            .child(playground_btn)
            .child(sep())
            .child(zoom_ctrls)
            .child(sep())
            .child(close)
            .into_any_element()
    }
}
