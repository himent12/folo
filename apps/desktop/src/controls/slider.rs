//! Horizontal range sliders with mouse drag and keyboard arrow/Home/End control.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    Context, Div, InteractiveElement, KeyDownEvent, MouseButton, MouseDownEvent, ParentElement, Stateful,
    Styled, Window, canvas, div, px, relative,
};

use super::focus::has_cmd_mods;
use crate::app::{Drag, FoloApp, focus_ring};
use crate::theme::theme;

impl FoloApp {
    /// Horizontal slider over `[min, max]` supporting click, drag, arrows (Shift ×10), Home, and End.
    #[allow(clippy::too_many_arguments)]
    pub fn slider(
        &self,
        key: &'static str,
        value: f32,
        min: f32,
        max: f32,
        step: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let t = theme(cx);
        let dragging = self.drag.as_ref().is_some_and(|d| d.id == key);
        let (min, max) = match self.slider_ranges.borrow().get(key) {
            Some(&r) if dragging => r,
            _ => (min, max),
        };
        self.slider_ranges.borrow_mut().insert(key, (min, max));
        let fh = self.fh(key, cx);
        let ring = self.ring(&fh, window);
        let span = max - min;
        let f = if span.is_finite() && span > 0.0 && value.is_finite() {
            ((value - min) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let store = self.slider_bounds.clone();
        let fill_color = t.accent_fill();
        div()
            .id(key)
            .track_focus(&fh)
            .relative()
            .w_full()
            .h(px(28.))
            .my(px(-4.))
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                    window.focus(&this.fh(key, cx));
                    this.drag = Some(Drag { id: key });
                    let b = this.slider_bounds.borrow().get(key).copied();
                    if let Some(b) = b
                        && b.size.width > px(0.)
                    {
                        this.set_slider(key, ((ev.position.x - b.left()) / b.size.width).clamp(0.0, 1.0), cx);
                    }
                    cx.notify();
                }),
            )
            .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, _, cx| {
                if has_cmd_mods(ev) || !span.is_finite() || span <= 0.0 {
                    return;
                }
                let s = step / span * if ev.keystroke.modifiers.shift { 10.0 } else { 1.0 };
                let next = match ev.keystroke.key.as_str() {
                    "left" | "down" => f - s,
                    "right" | "up" => f + s,
                    "home" => 0.0,
                    "end" => 1.0,
                    _ => return,
                };
                let prev_iou = this.play_iou;
                this.set_slider(key, next.clamp(0.0, 1.0), cx);
                if key == "play-iou" && (this.play_iou - prev_iou).abs() > f32::EPSILON {
                    this.on_play_iou_changed(cx);
                }
                cx.stop_propagation();
            }))
            .child(
                canvas(
                    move |b, _, _| {
                        store.borrow_mut().insert(key, b);
                    },
                    |_, _, _, _| {},
                )
                .absolute()
                .left(px(7.))
                .right(px(7.))
                .top_0()
                .bottom_0(),
            )
            .child(
                div()
                    .absolute()
                    .left_0()
                    .right_0()
                    .top(px(12.5))
                    .h(px(3.))
                    .rounded_full()
                    .bg(t.line_control)
                    .child(
                        div().absolute().left_0().top_0().h_full().w(px(8.)).rounded_l_full().bg(fill_color),
                    )
                    .child(
                        div()
                            .absolute()
                            .left(px(7.))
                            .right(px(7.))
                            .top_0()
                            .h_full()
                            .child(div().h_full().w(relative(f)).bg(fill_color)),
                    ),
            )
            .child(
                div().absolute().left(px(7.)).right(px(7.)).top_0().bottom_0().child(
                    div()
                        .absolute()
                        .left(relative(f))
                        .ml(px(-7.))
                        .top(px(7.))
                        .size(px(14.))
                        .rounded_full()
                        .bg(if dragging { fill_color } else { folo_ui::white() })
                        .border_2()
                        .border_color(fill_color)
                        .shadow(t.shadow_sm())
                        .hover(|s| {
                            s.shadow(t.shadow_md()).bg(crate::theme::over(folo_ui::white(), t.accent_muted))
                        })
                        .when(ring, |d| d.child(focus_ring(&t, 7.))),
                ),
            )
    }

    /// Map a slider fraction in `0..=1` to its quantized state value.
    pub fn set_slider(&mut self, key: &str, frac: f32, cx: &mut Context<Self>) {
        let q = |v: f32, step: f32| (v / step).round() * step;
        let range = self.slider_ranges.borrow().get(key).copied();
        let at = |lo: f32, hi: f32| {
            let (lo, hi) = range.unwrap_or((lo, hi));
            lo + frac * (hi - lo)
        };
        let snap = |v: f32, step: f32| if frac <= 0. || frac >= 1. { v } else { q(v, step) };
        let clamp_q = |(lo, hi, step): (f32, f32, f32)| q(at(lo, hi), step).clamp(lo, hi);
        match key {
            "play-conf" => self.set_play_conf(q(at(0.05, 0.95), 0.01).max(range.map_or(0.05, |r| r.0)), cx),
            "play-iou" => {
                let v = q(at(0.3, 0.95), 0.01);
                if (v - self.play_iou).abs() > 1e-4 {
                    self.play_iou = v;
                    self.cancel_play_batch();
                }
            }
            "sample-conf" => self.sample_conf = clamp_q(crate::screens::runs::SAMPLE_CONF),
            "model-cli-conf" => self.model_cli.predict_conf = clamp_q(crate::screens::models::MODEL_CLI_CONF),
            "model-cli-iou" => self.model_cli.predict_iou = clamp_q(crate::screens::models::MODEL_CLI_IOU),
            _ => {
                let set_txt =
                    |input: &folo_ui::Entity<crate::input::TextInput>, v: String, cx: &mut Context<Self>| {
                        input.clone().update(cx, |i, cx| i.set_text(v, cx));
                    };
                if let Some(f) = self.new_run.as_mut() {
                    match key {
                        "nr-epochs" => {
                            f.epochs = snap(at(10., 300.), 5.).round().clamp(1., 10_000.);
                            f.epochs_invalid = false;
                            set_txt(&f.epochs_input, format!("{:.0}", f.epochs), cx);
                            if let Some(v) = f.follow_epochs() {
                                set_txt(&f.close_input, v, cx);
                            } else if !f.close_auto {
                                let close = f.close_input.read(cx).text();
                                f.check_close(&close);
                            }
                        }
                        "nr-lr0" => {
                            f.lr0 = snap(at(0.001, 0.05), 0.001).clamp(1e-6, 9.9999);
                            set_txt(&f.lr_input, crate::app::format_lr(f.lr0), cx);
                        }
                        "nr-mosaic" => f.mosaic = q(at(0., 1.), 0.05),
                        "nr-mixup" => f.mixup = q(at(0., 0.5), 0.05),
                        "nr-fliplr" => f.fliplr = q(at(0., 1.), 0.05),
                        "nr-close" => {
                            f.close_auto = false;
                            f.close_mosaic = snap(at(0., 30.), 1.).round().max(0.);
                            let v = format!("{:.0}", f.close_mosaic);
                            set_txt(&f.close_input, v.clone(), cx);
                            f.check_close(&v);
                        }
                        "nr-scale" => f.scale = q(at(0., 0.9), 0.05),
                        _ => {}
                    }
                }
            }
        }
        cx.notify();
    }
}
