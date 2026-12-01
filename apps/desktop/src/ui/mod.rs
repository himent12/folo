//! Stateless building blocks: type, surfaces, badges, metrics, progress, placeholders.

mod cloud;
mod format;
mod legend;
mod metric;
mod motion;
#[cfg(test)]
mod motion_tests;
mod scroll;
#[cfg(test)]
mod scroll_tests;
mod status;
mod surface;
mod text;

pub use cloud::{
    cloud_wait_title, fmt_cost, fmt_cost_range, fmt_hours, fmt_price, fmt_transfer, hours_value, offer_line,
    offer_summary, transfer_frac,
};
pub use format::{
    bytes, count_si, counted, device_label, display_path, f3, fmt_aug, fmt_conf, fmt_ema_window, fmt_lr,
    fmt_scale, fmt_score, fmt_score_on, gpu_label, int, latency_text, lr_sci, may_overflow, model_storage,
    operating_conf, plural, pr_caption, push_csv_safe_text, queue_text, queue_wait_text, sci, score_delta,
    share_spare, short_gpu, split_label, waiting_text,
};
pub use legend::{best_legend, class_swatch, legend_value, line_swatch, swatch};
pub use metric::{
    KPI_HEADLINE, KPI_UNIT, KPI_VALUE, baseline_lift, detail_line, duration_metric, kpi_label, kpi_note, kv,
    metric, metric_pair, stat_at, stat_sized,
};
#[cfg(test)]
pub(crate) use motion::override_reduce_motion_for_test;
pub use motion::{appear, os_prefers_reduced_motion, reduce_motion, set_reduce_motion};
pub use scroll::{ThumbGeo, paint_thumb, scroll_edges};
pub use status::{
    StatusKind, Tone, badge, badge_icon, dot, e2e_tag, run_progress_cell, status_badge, status_badge_of,
    status_cell, status_dot, status_label, status_mark,
};
pub use surface::{chart_section, empty_state, panel, panel_header, progress, select_bar, skeleton, vline};
pub use text::{
    Ellipsis, StyledExt, caption, icon, inline_link, kbd, meta_row, overline, path_text, rich, shortcut, text,
};

pub(crate) mod ui_ext {
    use crate::theme::Theme;
    use folo_ui::{Styled, px};

    pub(crate) trait LayoutExt: Styled + Sized {
        fn row(self) -> Self {
            self.flex().items_center()
        }
        fn col(self) -> Self {
            self.flex().flex_col()
        }
        fn center(self) -> Self {
            self.flex().items_center().justify_center()
        }
        fn inset_fill(self) -> Self {
            self.absolute().top_0().left_0().size_full()
        }
        fn overlay_box(self, t: &Theme, r: f32) -> Self {
            self.rounded(px(r)).bg(t.bg_overlay).border_1().border_color(t.line_default)
        }
    }

    impl<T: Styled> LayoutExt for T {}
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
