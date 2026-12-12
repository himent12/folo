//! Thumbnail filmstrip beneath the Agent Labeling review stage.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::hstack;
use crate::api::{LabelImage, LabelImageStatus, LabelSource};
use crate::app::FoloApp;
use crate::controls::{focus_tip, tip};
use crate::store::ImgKind;
use crate::theme::{Theme, alpha, radius};
use crate::ui::ui_ext::LayoutExt;
use crate::ui::{Tone, icon};
use crate::viz::{DrawBox, Fit};

/// Shared by the active frame header and the thumbnail's keyboard and pointer descriptions.
pub(super) fn review_status(active: &LabelImage) -> (&'static str, Tone) {
    match (active.status, active.reviewed, active.source) {
        (LabelImageStatus::Labeled, true, Some(LabelSource::Manual)) => ("Edited · Reviewed", Tone::Success),
        (LabelImageStatus::Labeled, true, _) => ("Reviewed", Tone::Success),
        (LabelImageStatus::Labeled, false, _) => ("To review", Tone::Accent),
        (LabelImageStatus::Labeling, _, _) => ("Labeling…", Tone::Accent),
        (LabelImageStatus::Pending, _, _) => ("Pending", Tone::Neutral),
        (LabelImageStatus::Failed, _, _) => ("Failed", Tone::Danger),
    }
}

fn review_mark(t: &Theme, im: &LabelImage, tone: Tone) -> AnyElement {
    let (_, ink, _) = tone.colors(t);
    let mark = match (im.status, im.reviewed) {
        (LabelImageStatus::Labeled, true) => icon("icons/status-check.svg", 9., ink).into_any_element(),
        (LabelImageStatus::Labeled, false) => {
            div().size(px(8.)).rounded_full().border_2().border_color(ink).into_any_element()
        }
        (LabelImageStatus::Failed, _) => icon("icons/status-cross.svg", 9., ink).into_any_element(),
        (LabelImageStatus::Labeling, _) => icon("icons/clock.svg", 11., ink).into_any_element(),
        (LabelImageStatus::Pending, _) => div().size(px(5.)).rounded_full().bg(ink).into_any_element(),
    };
    div()
        .absolute()
        .top(px(2.))
        .right(px(2.))
        .size(px(16.))
        .rounded_full()
        .center()
        .bg(t.bg_panel)
        .child(mark)
        .into_any_element()
}

/// Computes how many 72 px thumbnails (with 6 px gaps) fit inside `review_w` without clipping.
pub(crate) fn filmstrip_max_tiles(review_w: f32) -> usize {
    let inner = (review_w - 30.).max(0.);
    (((inner + 6.) / 78.).floor() as usize).clamp(3, 12)
}

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn label_filmstrip(
        &mut self,
        t: &Theme,
        job_id: &str,
        shown: &[LabelImage],
        active_id: &str,
        review_w: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let cur = shown.iter().position(|im| im.id == active_id).unwrap_or(0);
        let max_tiles = filmstrip_max_tiles(review_w);
        let tile_h = if window.viewport_size().height < px(700.) { 36. } else { 54. };
        let start = cur.saturating_sub(max_tiles / 2).min(shown.len().saturating_sub(max_tiles));
        let end = (start + max_tiles).min(shown.len());
        let tiles: Vec<AnyElement> = shown[start..end]
            .iter()
            .map(|im| {
                let thumb = self.label_image_px(job_id, &im.id, ImgKind::Thumb, cx);
                let dims = (im.width.max(1) as f32, im.height.max(1) as f32);
                let boxes: Vec<DrawBox> =
                    im.boxes.iter().map(|b| DrawBox::new(b.class, b.x1, b.y1, b.x2, b.y2)).collect();
                let (status, tone) = review_status(im);
                let description = format!("{} · {status}", im.file);
                let target_id = im.id.clone();
                let key = format!("label-thumb-{}", im.id);
                let focused = self.ring(&self.fh(key.clone(), cx), window);
                let el = div()
                    .id(SharedString::from(key.clone()))
                    .w(px(72.))
                    .h(px(tile_h))
                    .flex_none()
                    .relative()
                    .rounded(px(radius::SM))
                    .overflow_hidden()
                    .cursor_pointer()
                    .border_2()
                    .border_color(if im.id == active_id { t.accent_solid } else { alpha(t.line_subtle, 0.8) })
                    .child(crate::screens::image_canvas(t, thumb, dims, boxes, Fit::Cover, false, false))
                    .child(review_mark(t, im, tone))
                    .tooltip(tip(description.clone(), None))
                    .when(focused, |el| el.child(focus_tip(t, description, tile_h)));
                self.kit(window, cx).bind_any(el, &key, radius::SM, move |this, _, cx| {
                    this.request_select_label_image(target_id.clone(), cx)
                })
            })
            .collect();
        hstack(6.).overflow_hidden().children(tiles).into_any_element()
    }
}
