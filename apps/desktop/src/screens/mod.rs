//! One module per screen, each an `impl FoloApp` block returning the page element.

pub mod bench;
pub mod datasets;
mod first_step;
pub mod label;
pub mod models;
pub mod overview;
pub mod playground;
pub mod rl;
pub mod runs;
pub mod settings;
pub mod world;

use std::sync::Arc;

use folo_ui::{
    AnyElement, Context, Div, IntoElement, ParentElement, RenderImage, SharedString, Styled, Window, canvas,
    div, px,
};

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
                empty_state(&t, "icons/plug.svg", title.unwrap_or(&e.message), &hint, Tone::Danger)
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
        .child_if(words, || text(ty::XS, t.text_tertiary).text_center().child(TILE_UNAVAILABLE))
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
        .child(text(ty::SM, t.text_tertiary).ellipsis().child(secondary.into()))
}

/// Table header cell (design §2 Tables: the head row in `sm` secondary ink).
pub fn th(t: &Theme, label: &str) -> Div {
    text(ty::SM, t.text_secondary).med().whitespace_nowrap().child(label.to_string())
}

/// Shared zero-wrapper layout, text, sorting, and control-builder helpers used across screens.
pub(crate) mod kit {
    use std::cmp::Ordering;
    use std::fmt::Display;
    use std::rc::Rc;

    use folo_ui::prelude::FluentBuilder;
    use folo_ui::{
        AnyElement, AnyView, Context, Div, Entity, Focusable, Hsla, InteractiveElement, IntoElement,
        ParentElement, SharedString, Stateful, StatefulInteractiveElement, Styled, Window, div, px,
    };

    use crate::app::{FoloApp, act};
    use crate::controls::Btn;
    use crate::theme::{Theme, radius, size, space, ty};
    use crate::ui::{ChildExt, Ellipsis, LayoutExt, StyledExt, Tone, empty_state, panel, text};

    pub trait Str: Into<SharedString> {}
    impl<T: Into<SharedString>> Str for T {}
    pub trait AppFn: Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static {}
    impl<F: Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static> AppFn for F {}
    pub trait IdxFn: Fn(&mut FoloApp, usize, &mut Context<FoloApp>) + 'static {}
    impl<F: Fn(&mut FoloApp, usize, &mut Context<FoloApp>) + 'static> IdxFn for F {}

    fn on_index(f: impl IdxFn) -> crate::controls::OnSelect {
        Rc::new(move |app, i, _, cx| f(app, i, cx))
    }

    pub type S = Stateful<Div>;
    pub type Opt = Option<&'static str>;
    pub type SelOpts = Vec<(SharedString, Option<SharedString>)>;
    type Cx<'b> = Context<'b, FoloApp>;

    pub trait ClickBgExt: StatefulInteractiveElement + Styled {
        fn click_bg(self, t: &Theme) -> Self {
            self.cursor_pointer().hover(|s| s.bg(t.bg_hover)).active(|s| s.bg(t.bg_active))
        }
    }
    impl<T: StatefulInteractiveElement + Styled> ClickBgExt for T {}

    pub fn col() -> Div {
        div().col()
    }
    pub fn row(g: f32) -> Div {
        div().flex_gap(g)
    }
    pub fn vstack(g: f32) -> Div {
        col().gap(px(g))
    }
    pub fn hstack(g: f32) -> Div {
        div().row().gap(px(g))
    }
    pub fn hwrap(g: f32) -> Div {
        hstack(g).flex_wrap()
    }
    pub fn w_fix(w: f32) -> Div {
        div().w_fix(w)
    }
    /// Right-aligned tabular numbers in a fixed column.
    pub fn tnum_cell(width: f32, color: Hsla, value: impl Str) -> Div {
        crate::ui::right_cell(width, sm_tnum(color, value))
    }

    pub fn panel_col(t: &Theme) -> Div {
        panel(t).col().overflow_hidden()
    }
    /// Stacked label and control used by the World and RL forms.
    pub fn form_field(t: &Theme, label: &'static str, control: impl IntoElement) -> Div {
        vstack(space::S_1).pair(text(ty::SM, t.text_secondary).med().child(label), control)
    }

    /// Dense header or data row aligned with inset, rounded rows.
    pub fn dense_table_row(t: &Theme, gap: f32) -> Div {
        hstack(gap).h(px(size::ROW_DENSE)).mx(px(space::S_1)).px(px(space::S_3)).rule_b(t)
    }

    /// Selected rows keep their highlight on hover and press.
    pub fn selectable_row(t: &Theme, gap: f32, key: String, selected: bool) -> S {
        let row = hstack(gap)
            .id(SharedString::from(key))
            .h(px(size::ROW))
            .mx(px(space::S_1))
            .px(px(space::S_3))
            .rounded(px(radius::MD));
        if selected { row.bg(t.bg_selected).cursor_pointer() } else { row.click_bg(t) }
    }

    /// Reserve a minimum width for actions without clipping their labels.
    pub fn action_cell(min_width: f32, actions: impl IntoElement) -> Div {
        div().min_w(px(min_width)).flex_none().flex().justify_end().child(actions)
    }

    pub fn hover_bg<E: StatefulInteractiveElement + Styled>(t: &Theme, el: E) -> E {
        el.rounded(px(radius::SM)).click_bg(t)
    }
    pub fn dot(c: Hsla) -> Div {
        dot_px(6., c)
    }
    pub fn dot_px(sz: f32, c: Hsla) -> Div {
        div().size(px(sz)).flex_none().rounded_full().bg(c)
    }
    pub fn sm(c: Hsla, s: impl Str) -> Div {
        text(ty::SM, c).child(s.into())
    }
    pub fn sm_tnum(c: Hsla, s: impl Str) -> Div {
        text(ty::SM, c).tnum().child(s.into())
    }
    pub fn sm_wrap(c: Hsla, s: impl Str) -> Div {
        text(ty::SM, c).whitespace_normal().child(s.into())
    }
    pub fn ell_sm(c: Hsla, s: impl Str) -> Div {
        text(ty::SM, c).min_w_0().ellipsis().child(s.into())
    }
    pub fn mono_sm(c: Hsla, s: impl Str) -> Div {
        text(ty::SM, c).mono().child(s.into())
    }
    pub fn xs(c: Hsla, s: impl Str) -> Div {
        text(ty::XS, c).child(s.into())
    }
    pub fn xs_tnum(c: Hsla, s: impl Str) -> Div {
        text(ty::XS, c).tnum().child(s.into())
    }
    pub fn tip(
        s: impl Str,
        key: Option<&'static str>,
    ) -> impl Fn(&mut Window, &mut folo_ui::App) -> AnyView + 'static {
        crate::controls::tip(s, key)
    }
    pub fn tip0(s: impl Str) -> impl Fn(&mut Window, &mut folo_ui::App) -> AnyView + 'static {
        crate::controls::tip(s, None)
    }
    pub fn empty_panel(
        t: &Theme,
        ic: &'static str,
        title: &str,
        body: &str,
        tone: Tone,
        action: Option<AnyElement>,
    ) -> AnyElement {
        panel(t).child(empty_state(t, ic, title, body, tone).children(action)).into_any_element()
    }
    pub fn text_box(
        t: &Theme,
        app: &FoloApp,
        input: Entity<crate::input::TextInput>,
        mono: bool,
        h: f32,
        window: &Window,
        cx: &Context<FoloApp>,
    ) -> Div {
        let fh = input.read(cx).focus_handle(cx);
        let ring = app.ring(&fh, window);
        let focus_fh = fh.clone();
        div()
            .relative()
            .h(px(h))
            .px(px(10.))
            .row()
            .rounded(px(radius::MD))
            .bg(t.bg_raised)
            .border_1()
            .border_color(if fh.is_focused(window) { t.accent_line } else { t.line_control })
            .cursor_text()
            .on_mouse_down(
                folo_ui::MouseButton::Left,
                cx.listener(move |_, _: &folo_ui::MouseDownEvent, w, cx| {
                    w.focus(&focus_fh);
                    w.prevent_default();
                    cx.notify();
                }),
            )
            .when(mono, |d| d.mono())
            .text_size(px(ty::SM.size))
            .when(ring, |d| d.child(crate::app::focus_ring(t, radius::MD)))
            .child(input)
    }
    pub fn sync_disabled_focus(app: &FoloApp, key: &'static str, dis: bool, w: &mut Window, cx: &mut Cx<'_>) {
        let dis_key = format!("{key}-disabled");
        if dis && app.fh(key, cx).is_focused(w) {
            w.focus(&app.fh(dis_key, cx));
        } else if !dis && app.fh(&dis_key, cx).is_focused(w) {
            w.focus(&app.fh(key, cx));
        }
    }
    pub fn passing_anchor(app: &FoloApp, key: &str, active: bool, cx: &mut Cx<'_>) -> Option<Div> {
        app.passing_stop(key, active, cx).filter(|_| !active).map(|fh| div().track_focus(&fh))
    }
    pub fn nbsp_count(label: &str, count: impl Display) -> String {
        format!("{label}\u{a0}{count}")
    }
    pub fn class_name(classes: &[String], c: usize) -> String {
        classes.get(c).cloned().unwrap_or_else(|| format!("class {c}"))
    }
    /// Compares optional values so `None` always sorts last in both ascending and descending order.
    pub fn cmp_opt<T>(
        a: Option<T>,
        b: Option<T>,
        desc: bool,
        cmp: impl FnOnce(&T, &T) -> Ordering,
    ) -> Ordering {
        match (a, b) {
            (Some(av), Some(bv)) if desc => cmp(&bv, &av),
            (Some(av), Some(bv)) => cmp(&av, &bv),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        }
    }
    pub fn cmp_opt_f32(a: Option<f32>, b: Option<f32>, desc: bool) -> Ordering {
        cmp_opt(a.filter(|v| v.is_finite()), b.filter(|v| v.is_finite()), desc, f32::total_cmp)
    }
    pub fn cmp_opt_f64(a: Option<f64>, b: Option<f64>, desc: bool) -> Ordering {
        cmp_opt(a.filter(|v| v.is_finite()), b.filter(|v| v.is_finite()), desc, f64::total_cmp)
    }

    /// Keyboard navigation in display order. Share one snapshot across the rendered list,
    /// including across group headings. A lone row has no navigation targets.
    pub(crate) struct RowKeys {
        prefix: &'static str,
        ids: Option<Rc<[String]>>,
    }

    impl RowKeys {
        /// Read the ids once, after the caller has sorted and filtered the displayed rows.
        pub fn new<'a>(prefix: &'static str, ids: impl Iterator<Item = &'a String>) -> Self {
            let mut ids = ids.peekable();
            let first = ids.next();
            let ids = ids.peek().is_some().then(|| first.into_iter().chain(ids).cloned().collect());
            Self { prefix, ids }
        }

        /// Only consume navigation keys that have a destination.
        pub fn at(
            &self,
            index: usize,
        ) -> impl Fn(&mut FoloApp, &folo_ui::KeyDownEvent, &mut Window, &mut Cx<'_>) + use<> {
            let (prefix, ids) = (self.prefix, self.ids.clone());
            move |app, event, window, cx| {
                let Some(ids) = &ids else { return };
                let m = &event.keystroke.modifiers;
                if m.control || m.alt || m.platform || m.shift {
                    return;
                }
                let next = match event.keystroke.key.as_str() {
                    "down" => index + 1,
                    "up" if index > 0 => index - 1,
                    "home" if index > 0 => 0,
                    "end" if index + 1 < ids.len() => ids.len() - 1,
                    _ => return,
                };
                if let Some(id) = ids.get(next) {
                    app.focus_key_and_reveal(&format!("{prefix}-{id}"), window, cx);
                    cx.stop_propagation();
                }
            }
        }
    }

    /// Bind a screen's controls to the same app, window and rendering context.
    pub struct ScreenUi<'a, 'w, 'c, 'b> {
        pub app: &'a FoloApp,
        pub w: &'w Window,
        pub cx: &'c mut Cx<'b>,
    }

    impl ScreenUi<'_, '_, '_, '_> {
        pub fn btn(&mut self, k: &str, l: impl Str, kind: Btn, ic: impl Into<Opt>, f: impl AppFn) -> S {
            self.app.button(k, l, kind, ic.into(), self.w, self.cx, act(f))
        }
        pub fn sec(&mut self, k: &str, l: impl Str, ic: impl Into<Opt>, f: impl AppFn) -> S {
            self.btn(k, l, Btn::Secondary, ic, f)
        }
        pub fn sec_tip(
            &mut self,
            k: &str,
            l: impl Str,
            ic: impl Into<Opt>,
            msg: impl Str,
            f: impl AppFn,
        ) -> S {
            self.sec(k, l, ic, f).tooltip(tip0(msg))
        }
        pub fn pri(&mut self, k: &str, l: impl Str, ic: impl Into<Opt>, f: impl AppFn) -> S {
            self.btn(k, l, Btn::Primary, ic, f)
        }
        pub fn plain(&mut self, k: &str, l: impl Str, f: impl AppFn) -> S {
            self.sec(k, l, None, f)
        }
        pub fn retry(&mut self, k: &str, f: impl AppFn) -> S {
            self.sec(k, "Retry", "icons/refresh-cw.svg", f)
        }
        pub fn dis(&mut self, k: &str, l: impl Str, kind: Btn, ic: impl Into<Opt>, why: &'static str) -> S {
            self.app.button_disabled(k, l, kind, ic.into(), why, self.w, self.cx)
        }
        pub fn opt(
            &mut self,
            k: &str,
            l: impl Str,
            kind: Btn,
            ic: impl Into<Opt>,
            off: Opt,
            f: impl AppFn,
        ) -> S {
            match off {
                Some(why) => self.dis(k, l, kind, ic, why),
                None => self.btn(k, l, kind, ic, f),
            }
        }
        pub fn opt_tip(
            &mut self,
            k: &str,
            l: impl Str,
            kind: Btn,
            ic: impl Into<Opt>,
            off: Opt,
            h: (impl Str, Opt),
            f: impl AppFn,
        ) -> S {
            match off {
                Some(why) => self.dis(k, l, kind, ic, why),
                None => self.btn(k, l, kind, ic, f).tooltip(tip(h.0, h.1)),
            }
        }
        pub fn ico(&mut self, k: &str, ic: &'static str, hint: &'static str, f: impl AppFn) -> S {
            self.app.icon_button(k, ic, hint, self.w, self.cx, act(f))
        }
        pub fn seg(&mut self, k: &str, items: &[&str], sel: usize, f: impl IdxFn) -> S {
            self.seg_with(k, items, sel, &[], f)
        }
        /// The disabled reasons follow the same order as the segment labels.
        pub fn seg_with(
            &mut self,
            k: &str,
            items: &[&str],
            sel: usize,
            off: &[Option<SharedString>],
            f: impl IdxFn,
        ) -> S {
            self.app.segmented(k, items, sel, false, off, self.w, self.cx, on_index(f))
        }
        /// Stretch segments across the field.
        pub fn seg_fill(
            &mut self,
            k: &str,
            items: &[&str],
            sel: usize,
            off: &[Option<SharedString>],
            f: impl IdxFn,
        ) -> S {
            self.app.segmented(k, items, sel, true, off, self.w, self.cx, on_index(f))
        }
        /// Tabs with a page-local index handler.
        pub fn tabs(
            &mut self,
            key: &str,
            tabs: Vec<crate::controls::Tab>,
            selected: usize,
            f: impl IdxFn,
        ) -> Div {
            self.app.tabs(key, tabs, selected, self.w, self.cx, on_index(f))
        }
        pub fn seg_bool(
            &mut self,
            k: &str,
            opts: [&str; 2],
            first: bool,
            f: impl Fn(&mut FoloApp, bool) + 'static,
        ) -> S {
            self.seg(k, &opts, usize::from(!first), move |this, i, cx| {
                f(this, i == 0);
                cx.notify();
            })
        }
        pub fn seg_nums(&mut self, k: &str, v: &[u32], suf: &str, i: usize, f: impl IdxFn) -> S {
            let labels: Vec<String> = v.iter().map(|n| format!("{n}{suf}")).collect();
            let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
            self.seg(k, &refs, i, f)
        }
        pub fn enum_seg<T: Copy + PartialEq + 'static>(
            &mut self,
            k: &str,
            all: &'static [T],
            labels: &[&str],
            cur: T,
            f: impl Fn(&mut FoloApp, T) + 'static,
        ) -> S {
            let sel = all.iter().position(|v| *v == cur).unwrap_or(0);
            self.seg(k, labels, sel, move |this, i, cx| {
                f(this, all[i.min(all.len() - 1)]);
                cx.notify();
            })
        }
        /// Keep the labels and corresponding values in the same order without temporary vectors.
        pub fn count_seg<T: Copy + PartialEq + 'static, N: Display, const LEN: usize>(
            &mut self,
            key: &str,
            items: [(T, &str, N); LEN],
            current: T,
            set: impl Fn(&mut FoloApp, T, &mut Context<FoloApp>) + 'static,
        ) -> S {
            let labels = items.each_ref().map(|(_, name, count)| nbsp_count(name, count));
            let values = items.map(|(value, _, _)| value);
            let selected = values.iter().position(|&v| v == current).unwrap_or(0);
            self.seg(key, &labels.each_ref().map(String::as_str), selected, move |app, i, cx| {
                set(app, values[i], cx)
            })
        }
        pub fn select(
            &mut self,
            k: &'static str,
            cur: SharedString,
            o: SelOpts,
            sel: usize,
            f: impl IdxFn,
        ) -> AnyElement {
            self.app.select(k, cur, o, sel, self.w, self.cx, on_index(f))
        }
        pub fn sel_with(
            &mut self,
            k: &'static str,
            l: SharedString,
            opts: SelOpts,
            cur: usize,
            off: &[Option<SharedString>],
            f: impl IdxFn,
        ) -> AnyElement {
            self.app.select_full(k, l, opts, cur, off, &[], false, self.w, self.cx, on_index(f))
        }
        /// Compact menu with optional class colors beside its rows.
        pub fn compact_select(
            &mut self,
            key: &'static str,
            label: SharedString,
            options: SelOpts,
            selected: usize,
            classes: &[Option<u32>],
            f: impl IdxFn,
        ) -> AnyElement {
            self.app.select_full(
                key,
                label,
                options,
                selected,
                &[],
                classes,
                true,
                self.w,
                self.cx,
                on_index(f),
            )
        }
        pub fn switch(&mut self, k: &'static str, on: bool, f: impl AppFn) -> S {
            self.app.switch(k, on, self.w, self.cx, act(f))
        }
        pub fn chip(
            &mut self,
            k: &str,
            l: impl Str,
            on: bool,
            dot: Option<u32>,
            n: Option<u64>,
            f: impl AppFn,
        ) -> S {
            self.app.chip(k, l, on, dot, n, self.w, self.cx, act(f))
        }
        /// Text-only chip with its selected state supplied by the screen.
        pub fn toggle_chip(&mut self, k: &str, l: impl Str, on: bool, f: impl AppFn) -> S {
            self.chip(k, l, on, None, None, f)
        }
        pub fn chip_tip(&mut self, k: &str, l: impl Str, on: bool, msg: impl Str, f: impl AppFn) -> S {
            self.toggle_chip(k, l, on, f).tooltip(tip0(msg))
        }
        pub fn bind(&mut self, el: S, k: &str, rad: f32, f: impl AppFn) -> S {
            self.app.bind(el, k, rad, self.w, self.cx, act(f))
        }
        pub fn bind_sm(&mut self, el: S, k: &str, f: impl AppFn) -> S {
            self.bind(el, k, radius::SM, f)
        }
        pub fn bind_any(&mut self, el: S, k: &str, rad: f32, f: impl AppFn) -> AnyElement {
            self.bind(el, k, rad, f).into_any_element()
        }
        pub fn copy_btn(&mut self, k: &str, l: &'static str, txt: String, toast: &'static str) -> S {
            self.sec(k, l, "icons/copy.svg", move |this, _, cx| {
                cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(txt.clone()));
                this.toast(Tone::Neutral, toast, None, cx);
            })
        }
        pub fn failed_row(&mut self, t: &Theme, msg: impl Str, k: &str, f: impl AppFn) -> AnyElement {
            let retry = self.retry(k, f);
            hstack(16.)
                .p(px(16.))
                .justify_between()
                .child(sm_wrap(t.danger_text, msg).grow())
                .child(retry)
                .into_any_element()
        }
    }

    /// Counts how many optional columns (each plus 16px gap) fit alongside `base` + `reserve`.
    pub fn fit_prefix(content: f32, base: &[f32], opt: &[f32], reserve: f32) -> usize {
        let mut used: f32 = base.iter().map(|w| w + 16.).sum();
        let mut n = 0;
        for &w in opt {
            if used + w + 16. + reserve > content {
                break;
            }
            used += w + 16.;
            n += 1;
        }
        n
    }

    /// Total fixed width of `base` columns plus enabled `opt` columns (each with 16px gap).
    pub fn fixed_cols_width(base: &[f32], opt: &[(bool, f32)]) -> f32 {
        base.iter().map(|w| w + 16.).sum::<f32>()
            + opt.iter().filter(|(on, _)| *on).map(|(_, w)| w + 16.).sum::<f32>()
    }

    impl FoloApp {
        pub(crate) fn kit<'a, 'w, 'c, 'b>(
            &'a self,
            w: &'w Window,
            cx: &'c mut Cx<'b>,
        ) -> ScreenUi<'a, 'w, 'c, 'b> {
            ScreenUi { app: self, w, cx }
        }

        pub(crate) fn unsupported_frame(
            &self,
            t: &Theme,
            title: &'static str,
            key: &'static str,
            heading: &'static str,
            body_text: &'static str,
            window: &Window,
            cx: &mut Cx<'_>,
        ) -> AnyElement {
            let header = super::page_header(t, title, "Not available on this server", vec![]);
            let settings = self
                .kit(window, cx)
                .sec(key, "Connection settings", "icons/settings.svg", |this, w, cx| {
                    this.navigate(crate::app::Route::Settings, w, cx)
                })
                .into_any_element();
            let body = empty_panel(t, "icons/lock.svg", heading, body_text, Tone::Neutral, Some(settings));
            self.page_frame(t, header, body, cx)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{fit_prefix, fixed_cols_width};

        #[test]
        fn fit_prefix_and_fixed_cols_width_respect_breakpoints() {
            let base = [100., 80.];
            let opt = [60., 70., 90.];
            let base_w = fixed_cols_width(&base, &[]);
            assert_eq!(base_w, 212.);
            assert_eq!(fit_prefix(base_w + 100., &base, &opt, 100.), 0);
            assert_eq!(fit_prefix(base_w + 176., &base, &opt, 100.), 1);
            assert_eq!(fit_prefix(base_w + 262., &base, &opt, 100.), 2);
            assert_eq!(fit_prefix(base_w + 368., &base, &opt, 100.), 3);
            assert_eq!(
                fixed_cols_width(&base, &[(true, 60.), (false, 70.), (true, 90.)]),
                base_w + 76. + 106.
            );
        }
    }
}
