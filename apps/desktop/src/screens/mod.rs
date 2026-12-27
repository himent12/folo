//! One module per screen, each an `impl FoloApp` block returning the page element.

pub mod bench;
pub mod datasets;
mod first_step;
pub(crate) mod kit;
pub mod label;
pub mod models;
pub mod overview;
pub mod playground;
pub mod rl;
pub mod runs;
pub mod settings;
pub mod world;

use std::sync::Arc;

use crate::screens::kit::prelude::*;
use folo_ui::{RenderImage, canvas};

use crate::api::{ApiError, ImageInfo};
use crate::app::FoloApp;
use crate::store::ImgKind;
use crate::theme::{Theme, size, theme, ty};
use crate::ui::*;
use crate::viz::{DrawBox, Fit, paint_image_with_boxes};

pub use first_step::FirstStep;
pub(crate) use overview::dataset_problem;

/// What a dataset tile whose image failed says (Studio's words).
pub const TILE_UNAVAILABLE: &str = "Image unavailable";

/// Title, one line of context, and actions on the right.
pub fn page_header(
    t: &Theme,
    title: impl Into<SharedString>,
    subtitle: impl IntoElement,
    actions: Vec<AnyElement>,
) -> Div {
    let title: SharedString = title.into();
    detail_header(t, text(ty::X2XL, t.text_primary).min_w_0().ellipsis().child(title), subtitle, actions)
}

/// The page header with any title row (a name plus badges): every page shares its geometry, and the
/// actions sit centred on the title line whatever the subtitle below holds.
pub fn detail_header(
    t: &Theme,
    title: impl IntoElement,
    subtitle: impl IntoElement,
    actions: Vec<AnyElement>,
) -> Div {
    div()
        .min_w_0()
        .flex()
        .items_start()
        .justify_between()
        .gap(px(16.))
        .pb(px(4.))
        .child(
            div()
                .col()
                .flex_1()
                .gap(px(4.))
                .min_w_0()
                .child(div().h(px(ty::X2XL.line)).w_full().row().min_w_0().child(title))
                .child(div().text_color(t.text_secondary).step(ty::BASE).min_w_0().child(subtitle)),
        )
        .child(
            div()
                .ml_auto()
                .min_h(px(ty::X2XL.line))
                .min_w_0()
                .row()
                .flex_wrap()
                .justify_end()
                .gap(px(8.))
                .children(actions),
        )
}

impl FoloApp {
    /// A dataset image painted with optional boxes, at a fixed tile size. `labels` puts class chips
    /// on the boxes; catalogue previews leave them off (a montage of chips reads as a label wall).
    #[allow(clippy::too_many_arguments)]
    pub fn tile(
        &mut self,
        dataset: &str,
        meta: &ImageInfo,
        boxes: bool,
        labels: bool,
        fit: Fit,
        reveal: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.tile_with_classes(dataset, meta, None, boxes, labels, fit, reveal, cx)
    }

    /// Same as [`Self::tile`], reusing a pre-interned slice of class names when provided so visible
    /// grid tiles clone `SharedString` handles instead of allocating per box.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tile_with_classes(
        &mut self,
        dataset: &str,
        meta: &ImageInfo,
        shared_classes: Option<&[SharedString]>,
        boxes: bool,
        labels: bool,
        fit: Fit,
        reveal: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let img = self.image(dataset, &meta.id, ImgKind::Thumb, cx);
        let dims = (meta.width as f32, meta.height as f32);
        // On a dataset page with a class filter, the other classes drop to 30 % (the selection rule),
        // so the filter shows inside each tile.
        let focus = self
            .class_filter(dataset)
            .filter(|_| matches!(&self.route, crate::app::Route::Dataset(d) if d == dataset));
        let draw: Vec<DrawBox> = if boxes {
            let fallback = if shared_classes.is_none() {
                self.store.dataset_summary(dataset).map(|d| d.classes.as_slice()).unwrap_or_default()
            } else {
                &[]
            };
            // Filtered, a tile at rest names one match: the largest the painter can label (it tries
            // them largest first), so every tile reads the same way; hovered or focused, all of them.
            let one = !reveal;
            meta.boxes
                .iter()
                .map(|b| {
                    let label = match shared_classes {
                        Some(classes) => classes.get(b.class as usize).cloned(),
                        None => fallback.get(b.class as usize).map(|n| SharedString::from(n.clone())),
                    };
                    DrawBox {
                        dim: focus.is_some_and(|c| c != b.class),
                        one_of: one && focus == Some(b.class),
                        label,
                        ..DrawBox::new(b.class, b.x1, b.y1, b.x2, b.y2)
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let unavailable = img.is_none() && self.thumb_unavailable(dataset, &meta.id);
        // Class names on the boxes (14 px chips in small views; none on boxes under 20 px), so a
        // class never has to be matched by colour alone.
        let painted = image_canvas(&t, img, dims, draw, fit, labels, reveal);
        if !unavailable {
            return painted;
        }
        // Failed, not loading (d1-datasets, x4-soak): said on the tile, as Studio's DatasetImage
        // does. Its Retry is the inspector's, a press of the tile (Enter or a click) away; the tile
        // itself is one focus stop that opens it, so no second control is nested in it.
        unavailable_over(&t, painted, true)
    }

    /// A dataset tile's thumbnail failed (it waits for its next automatic retry, or for a Retry by
    /// hand once those are spent): the tile says "Image unavailable" instead of looking as if it
    /// still loads.
    pub(crate) fn thumb_unavailable(&self, dataset: &str, image: &str) -> bool {
        self.image_failed(dataset, image, ImgKind::Thumb)
    }

    /// A centred error panel with retry.
    pub fn error_panel(
        &self,
        e: &ApiError,
        retry_key: &str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.error_panel_for(None, e, retry_key, window, cx)
    }

    /// Give a failed section its own title while retaining the connection diagnosis.
    fn error_panel_for(
        &self,
        title: Option<&str>,
        e: &ApiError,
        retry_key: &str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        // The address answered, but not as folo serve: the health check says so, and what a page's
        // own call got back (a web page, another answer) would only say it couldn't read it.
        let e = match self.store.health.error() {
            Some(h) if h.code == "not_folo" => h,
            _ => e,
        };
        let hint = match &self.start_error {
            // Nothing answers because the local server didn't start: why, not "start it yourself" alone.
            Some(why) if e.code == "server_unreachable" => {
                format!(
                    "Couldn't start folo serve: {why}. Start one yourself, or switch to the built-in demo in Settings."
                )
            }
            _ => e.hint.clone().unwrap_or_else(|| format!("Error code {}", e.code)),
        };
        let retry = self
            .kit(window, cx)
            .pri(retry_key, "Retry", "icons/refresh-cw.svg", |this, _, cx| this.retry_all(cx));
        let settings = self.kit(window, cx).sec(
            &format!("{retry_key}-settings"),
            "Connection settings",
            "icons/settings.svg",
            |this, w, cx| this.navigate(crate::app::Route::Settings, w, cx),
        );
        let hint = match title {
            None => hint,
            Some(_) if e.hint.is_none() && self.start_error.is_none() => e.message.clone(),
            Some(_) => format!("{}\n{hint}", e.message),
        };
        panel(&t)
            .child(
                toned_empty_state(&t, "icons/plug.svg", title.unwrap_or(&e.message), &hint, Tone::Danger)
                    .py(px(48.))
                    .child(
                        div()
                            .flex_gap(8.)
                            .mt(px(4.))
                            .pair(settings.h(px(size::CONTROL_LG)), retry.h(px(size::CONTROL_LG))),
                    ),
            )
            .into_any_element()
    }

    pub fn retry_all(&mut self, cx: &mut Context<Self>) {
        use crate::store::Load;
        *self.ds_filter_cache.borrow_mut() = None;
        *self.ds_split_counts.borrow_mut() = None;
        // A list's answer still out (the refresh's) would undo the request asked for now.
        self.restart_lists();
        // A `/system` answer still out is not waited for: the next one is asked now, and that
        // older one dropped when it lands (`fetch_system`), also before the next is asked.
        self.system_out = false;
        self.system_seq += 1;
        let s = &mut self.store;
        s.health = Load::Idle;
        s.system = Load::Idle;
        s.system_latency = None;
        s.system_check_requested = false;
        s.capabilities = None;
        s.data_dir = None;
        s.features.clear();
        s.datasets = Load::Idle;
        s.models = Load::Idle;
        s.runs = Load::Idle;
        s.dataset.clear();
        s.images.clear();
        s.previews.clear();
        s.evals.clear();
        self.model_eval_cache.clear();
        self.model_compare.clear_reports();
        s.calibrations.clear();
        // Per-dataset issue counts too: ids repeat across servers, and a fetch dropped by a
        // backend switch would otherwise stay Loading.
        s.issues.clear();
        s.run_data.clear();
        s.samples.clear();
        s.samples_stale.clear();
        s.samples_refreshing.clear();
        s.samples_refresh_error.clear();
        s.logs.clear();
        s.clear_arch_caches();
        s.sync_known_archs();
        self.log_cache.clear();
        // Images that failed are asked for again (their few automatic retries may be spent).
        s.images_px.forget_failed();
        self.images_more.clear();
        self.failed_pages.clear();
        self.ds_scroll_anchor = None;
        // The throughput table reloads too (a probe in flight keeps its own state), and the cloud.
        self.throughput = Load::Idle;
        self.clear_cloud();
        self.clear_bench();
        self.clear_label();
        self.clear_world(cx);
        self.clear_rl(cx);
        self.run_compare.clear();
        cx.notify();
    }
}

/// A painted image whose pixels failed to load, marked so over its placeholder: an image glyph and,
/// with `words` (a tile tall enough), "Image unavailable". Without the mark it reads as loading.
pub fn unavailable_over(t: &Theme, painted: AnyElement, words: bool) -> AnyElement {
    div().size_full().relative().pair(painted, unavailable_mark(t, words)).into_any_element()
}

/// The mark of [`unavailable_over`] alone, laid over its positioned parent: for a frame whose size
/// comes from an aspect ratio, where a full-size wrapper inside it would have no height.
pub fn unavailable_mark(t: &Theme, words: bool) -> Div {
    div()
        .absolute()
        .inset_0()
        .col()
        .items_center()
        .justify_center()
        .gap(px(4.))
        .px(px(6.))
        .child(icon("icons/image.svg", 16., t.text_tertiary))
        .child_if(words, || xs(t.text_tertiary, TILE_UNAVAILABLE).text_center())
}

/// Paint an image with boxes filling its parent.
pub fn image_canvas(
    t: &Theme,
    img: Option<Arc<RenderImage>>,
    dims: (f32, f32),
    boxes: Vec<DrawBox>,
    fit: Fit,
    labels: bool,
    reveal: bool,
) -> AnyElement {
    let t = *t;
    canvas(
        |_, _, _| (),
        move |b, _, window, cx| {
            paint_image_with_boxes(
                &t,
                window,
                cx,
                b,
                img.as_ref(),
                dims,
                &boxes,
                fit,
                1.0,
                (0., 0.),
                labels,
                reveal,
                0.,
            );
        },
    )
    .size_full()
    .into_any_element()
}

/// Shimmering placeholder blocks shaped like a panel of rows.
pub fn loading_rows(t: &Theme, id: &str, rows: usize) -> Div {
    // Shaped like the tables they stand in for: 36 px rows on hairlines, a name at the left and a
    // right-aligned number (no leading icon, which no table has).
    div().col().children((0..rows).map(|i| {
        div()
            .h(px(36.))
            .px(px(16.))
            .flex_gap(16.)
            .items_center()
            .border_b_1()
            .border_color(t.line_subtle)
            .child(
                // Relative widths so placeholders fit any panel.
                div()
                    .h(px(10.))
                    .w(folo_ui::relative(0.3 + (i % 3) as f32 * 0.08))
                    .min_w_0()
                    .child(skeleton(t, format!("{id}-b{i}"))),
            )
            .child(div().flex_1())
            .child(div().h(px(10.)).w_fix(48.).child(skeleton(t, format!("{id}-c{i}"))))
    }))
}

/// A two-line table cell: primary text over a tertiary detail.
pub fn cell2(t: &Theme, primary: impl Into<SharedString>, secondary: impl Into<SharedString>) -> Div {
    // It takes the row's remaining width (basis 0), so its ellipses cut only where the row ends,
    // not at the text's own minimum.
    div()
        .flex_1()
        .flex_basis(px(0.))
        .col()
        .min_w_0()
        .child(text(ty::BASE, t.text_primary).med().ellipsis().child(primary.into()))
        .child(sm(t.text_tertiary, secondary.into()).ellipsis())
}

/// Table header cell (design §2 Tables: the head row in `sm` secondary ink).
pub fn th(t: &Theme, label: &str) -> Div {
    sm(t.text_secondary, label.to_string()).med().nw()
}
