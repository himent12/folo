//! Stateless building blocks: type, surfaces, badges, metrics, progress, motion, and scroll chrome.

mod elements;
mod format;
mod scroll;

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_ui::{
    Animation, AnimationExt, AnyElement, Div, IntoElement, ParentElement, SharedString, Styled, div,
};

pub use elements::{
    Ellipsis, KPI_HEADLINE, KPI_UNIT, KPI_VALUE, StatusKind, StyledExt, Tone, badge, badge_icon,
    baseline_lift, best_legend, caption, chart_section, class_swatch, detail_line, dot, duration_metric,
    e2e_tag, empty_state, icon, inline_link, kbd, kpi_label, kpi_note, kv, legend_value, line_swatch,
    meta_row, metric, metric_pair, overline, panel, panel_header, path_text, progress, rich,
    run_progress_cell, select_bar, shortcut, skeleton, stat_at, stat_sized, status_badge, status_badge_of,
    status_cell, status_dot, status_label, status_mark, swatch, text, toned_empty_state, vline,
};
pub use format::{
    bytes, cloud_wait_title, contains_query, count_si, counted, device_label, display_path, escape_md_cell,
    f3, fmt_aug, fmt_conf, fmt_cost, fmt_cost_range, fmt_ema_window, fmt_hours, fmt_lr, fmt_price, fmt_scale,
    fmt_score, fmt_score_on, fmt_transfer, gpu_label, hours_value, int, latency_text, lr_sci, may_overflow,
    model_storage, offer_line, offer_summary, operating_conf, plural, pr_caption, push_csv_safe_text,
    queue_text, queue_wait_text, sci, score_delta, share_spare, short_gpu, split_label, transfer_frac,
    waiting_text,
};
pub use scroll::{ThumbGeo, paint_thumb, scroll_edges};

pub(crate) mod ui_ext {
    use crate::theme::Theme;
    use folo_ui::{FontWeight, Hsla, Styled, px};

    macro_rules! ext_methods {
        ($(fn $name:ident($self:ident $(, $arg:ident : $ty:ty)*) => $body:expr;)*) => {
            $(fn $name($self $(, $arg: $ty)*) -> Self { $body })*
        };
    }

    pub(crate) trait LayoutExt: Styled + Sized {
        ext_methods! {
            fn row(self) => self.flex().items_center();
            fn col(self) => self.flex().flex_col();
            fn center(self) => self.row().justify_center();
            fn inset_fill(self) => self.absolute().top_0().left_0().size_full();
            fn pad(self, p: f32) => self.p(px(p));
            fn pad_xy(self, x: f32, y: f32) => self.px(px(x)).py(px(y));
            fn rule_b(self, t: &Theme) => self.border_b_1().border_color(t.line_subtle);
            fn rule_t(self, t: &Theme) => self.border_t_1().border_color(t.line_subtle);
            fn rule_l(self, t: &Theme) => self.border_l_1().border_color(t.line_subtle);
            fn grow(self) => self.flex_1().min_w_0();
            fn full_min0(self) => self.w_full().min_w_0();
            fn w_fix(self, w: f32) => self.w(px(w)).flex_none();
            fn med(self) => self.font_weight(FontWeight::MEDIUM);
            fn semi(self) => self.font_weight(FontWeight::SEMIBOLD);
            fn rad(self, r: f32) => self.rounded(px(r));
            fn border_col(self, c: Hsla) => self.border_1().border_color(c);
            fn mono(self) => self.font_family(crate::theme::MONO);
            fn nw(self) => self.whitespace_nowrap();
            fn wrap(self) => self.whitespace_normal();
            fn row_end(self) => self.row().justify_end();
            fn row_between(self, gap: f32) => self.row().justify_between().gap(px(gap));
            fn wrap_gaps(self, h: f32, v: f32) => self.row().flex_wrap().gap_x(px(h)).gap_y(px(v));
            fn wrap_between(self, gap: f32) => self.flex().flex_wrap().items_center().justify_between().gap(px(gap));
            fn surface_box(self, bg: Hsla, border: Hsla, r: f32) => self.rad(r).bg(bg).border_col(border);
            fn flex_gap(self, gap: f32) => self.flex().gap(px(gap));
            fn top_row(self, gap: f32) => self.flex().items_start().gap(px(gap));
            fn bottom_row(self, gap: f32) => self.flex().items_end().gap(px(gap));
            fn grow_from(self, min_w: f32) => self.flex_1().min_w(px(min_w));
            fn overlay_box(self, t: &Theme, r: f32) => self.surface_box(t.bg_overlay, t.line_default, r);
        }
    }

    impl<T: Styled> LayoutExt for T {}
}

pub(crate) use ui_ext::LayoutExt;

/// Add siblings to an existing layout, preserving their types, order and parent.
pub(crate) trait ChildExt: ParentElement + Sized {
    /// Two children, such as a label and a control, without an intermediate container.
    fn pair(self, first: impl IntoElement, second: impl IntoElement) -> Self {
        self.child(first).child(second)
    }

    /// Three children in order without an intermediate container.
    fn trio(self, a: impl IntoElement, b: impl IntoElement, c: impl IntoElement) -> Self {
        self.child(a).child(b).child(c)
    }

    /// Build a child only when it is visible. Hidden controls must not register focus stops.
    fn child_if<E: IntoElement>(self, show: bool, build: impl FnOnce() -> E) -> Self {
        if show { self.child(build()) } else { self }
    }

    /// Add a child only when its data is present.
    fn child_some<T, E: IntoElement>(self, value: Option<T>, build: impl FnOnce(T) -> E) -> Self {
        match value {
            Some(value) => self.child(build(value)),
            None => self,
        }
    }
}

impl<T: ParentElement> ChildExt for T {}

/// Shorthand for erasing any element into [`AnyElement`].
pub(crate) trait AnyExt: IntoElement {
    fn any(self) -> AnyElement {
        self.into_any_element()
    }
}

impl<T: IntoElement> AnyExt for T {}

crate::impl_fns! {
    /// A fixed-width cell that cannot shrink.
    pub(crate) fn fixed_cell(width: f32, child: impl IntoElement) -> Div => div().w_fix(width).child(child);
    /// A fixed-width cell with content aligned to the right.
    pub(crate) fn right_cell(width: f32, child: impl IntoElement) -> Div => div().w_fix(width).flex().justify_end().child(child);
    /// A cell that shares free space and can shrink to zero.
    pub(crate) fn flex_cell(child: impl IntoElement) -> Div => div().grow().child(child);
    /// Keep a child at its intrinsic width in a flex row.
    pub(crate) fn unshrunk(child: impl IntoElement) -> Div => div().flex_none().child(child);
    /// Pin [`reduce_motion`] on the current test thread so parallel tests cannot race it.
    #[cfg(test)] pub(crate) fn override_reduce_motion_for_test(on: bool) -> ReduceMotionGuard => ReduceMotionGuard(TEST_REDUCE_MOTION.with(|c| c.replace(Some(on))), std::marker::PhantomData);
    pub fn set_reduce_motion(on: bool) => REDUCE_MOTION.store(on, Ordering::Relaxed);
}

static REDUCE_MOTION: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    static TEST_REDUCE_MOTION: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
#[must_use]
pub(crate) struct ReduceMotionGuard(Option<bool>, std::marker::PhantomData<*const ()>);

#[cfg(test)]
impl Drop for ReduceMotionGuard {
    fn drop(&mut self) {
        TEST_REDUCE_MOTION.with(|c| c.set(self.0));
    }
}

/// Whether the OS prefers reduced motion (deterministic `false` in unit tests).
pub fn os_prefers_reduced_motion() -> bool {
    #[cfg(all(windows, not(test)))]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            SPI_GETCLIENTAREAANIMATION, SystemParametersInfoW,
        };
        let mut on: i32 = 1;
        // SAFETY: SPI_GETCLIENTAREAANIMATION writes one BOOL into the pointed-to value.
        unsafe {
            SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, (&mut on as *mut i32).cast(), 0) != 0
                && on == 0
        }
    }
    #[cfg(not(all(windows, not(test))))]
    false
}

pub fn reduce_motion() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_REDUCE_MOTION.with(|c| c.get()) {
        return v;
    }
    REDUCE_MOTION.load(Ordering::Relaxed)
}

/// Fade an overlay in over 160 ms (instant under Reduce motion).
pub fn appear<E: IntoElement + Styled + 'static>(el: E, id: &str) -> AnyElement {
    if reduce_motion() {
        return el.into_any_element();
    }
    el.with_opacity_animation(
        SharedString::from(id.to_string()),
        Animation::new(Duration::from_millis(160)).with_easing(folo_ui::ease_out_quint()),
        |p| p,
    )
    .into_any_element()
}

#[cfg(test)]
pub(super) fn open_headless<V: folo_ui::Render + 'static>(
    scale: f32,
    fonts: bool,
    make: impl FnOnce(&mut folo_ui::Context<V>) -> V,
) -> (folo_ui::HeadlessApp, folo_ui::AnyWindowHandle, folo_ui::Entity<V>) {
    use folo_ui::{
        AppContext, Bounds, HeadlessApp, HeadlessOptions, TextBackend, WindowBounds, WindowOptions, point,
        px, size,
    };
    let window_size = size(px(200.), px(120.));
    let mut app = HeadlessApp::new(HeadlessOptions {
        size: window_size,
        scale_factor: scale,
        text: TextBackend::Native,
    });
    let mut view = None;
    let window = app.update(|cx| {
        if fonts {
            cx.text_system()
                .add_fonts(crate::FONTS.iter().map(|f| std::borrow::Cow::Borrowed(*f)).collect())
                .expect("bundled fonts load");
        }
        cx.set_global(crate::theme::Theme::new(crate::theme::Mode::Dark));
        let opts = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(Bounds::new(point(px(0.), px(0.)), window_size))),
            ..Default::default()
        };
        cx.open_window(opts, |_, cx| {
            let e = cx.new(make);
            view = Some(e.clone());
            e
        })
        .expect("open window")
        .into()
    });
    (app, window, view.expect("the view"))
}

#[cfg(test)]
mod motion_tests {
    use std::time::Duration;

    use folo_ui::{
        Animation, AnimationExt, AnyElement, AppContext, Context, HeadlessApp, IntoElement, ParentElement,
        Render, SharedString, Styled, Window, div, px,
    };

    use super::ui_ext::LayoutExt;
    use crate::theme::radius;

    struct View {
        old: bool,
    }

    impl Render for View {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let t = crate::theme::theme(cx);
            let panel =
                div().p(px(12.)).bg(t.bg_raised).border_1().border_color(t.line_subtle).child("Appearing");
            let (dot, panel, skeleton): (AnyElement, AnyElement, AnyElement) = if self.old {
                (
                    div()
                        .size(px(9.))
                        .flex_none()
                        .rounded_full()
                        .bg(t.accent_solid)
                        .with_animation(
                            folo_ui::ElementId::Name("breathe-run".into()),
                            Animation::new(Duration::from_millis(2400)).repeat(),
                            |d, p| d.opacity(0.7 + 0.3 * (p * std::f32::consts::TAU).cos()),
                        )
                        .into_any_element(),
                    panel
                        .with_animation(
                            SharedString::from("in"),
                            Animation::new(Duration::from_millis(160)).with_easing(folo_ui::ease_out_quint()),
                            |d, p| d.opacity(p),
                        )
                        .into_any_element(),
                    div()
                        .size_full()
                        .rounded(px(radius::SM))
                        .bg(t.bg_active)
                        .with_animation(
                            folo_ui::ElementId::Name("skel-s".into()),
                            Animation::new(Duration::from_millis(1400)).repeat(),
                            |d, p| d.opacity(0.55 + 0.45 * ((p * std::f32::consts::TAU).sin() * 0.5 + 0.5)),
                        )
                        .into_any_element(),
                )
            } else {
                (
                    super::dot(t.accent_solid, 9., true, "run"),
                    super::appear(panel, "in"),
                    super::skeleton(&t, "s"),
                )
            };
            div()
                .size_full()
                .p(px(10.))
                .col()
                .gap(px(8.))
                .bg(t.bg_app)
                .text_color(t.text_primary)
                .child(dot)
                .child(panel)
                .child(div().w(px(80.)).h(px(20.)).child(skeleton))
        }
    }

    #[test]
    fn the_app_s_opacity_animations_look_as_they_did() {
        let _reduce_motion = super::override_reduce_motion_for_test(false);
        let (mut old, old_window, _) = super::open_headless(1.5, true, |_| View { old: true });
        let (mut new, new_window, _) = super::open_headless(1.5, true, |_| View { old: false });
        let mut shown = old.frame(old_window).clone();
        assert!(new.frame(new_window) == &shown);
        let frame_num = |app: &mut HeadlessApp| {
            app.update(|cx| cx.update_window(new_window, |_, w, _| w.last_frame_times().frame)).unwrap()
        };
        let mut redraws = 0;
        for step in 1..=120 {
            old.advance_clock(Duration::from_millis(23));
            new.advance_clock(Duration::from_millis(23));
            let expected = old.frame(old_window).clone();
            assert!(!new.is_dirty(new_window));
            let before = frame_num(&mut new);
            let frame = new.frame(new_window).clone();
            if frame_num(&mut new) != before {
                shown = expected;
                redraws += 1;
            }
            assert!(frame == shown, "frame at {} ms", step * 23);
        }
        assert!(redraws > 60, "{redraws} redraws");
    }
}
