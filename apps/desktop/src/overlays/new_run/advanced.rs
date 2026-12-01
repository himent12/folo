//! The collapsed Advanced group of the New run dialog: end-to-end head, optimizer and learning
//! rate, mixed precision, and augmentation sliders.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    Context, Div, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::app::{FoloApp, act};
use crate::theme::{Theme, ty};
use crate::ui::*;

use super::super::{field_label, hstack, muted_box, two_col, vstack};
use super::{OPT_LABELS, nr_field, nr_typed};

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    fn nr_switch_row(
        &mut self,
        t: &Theme,
        key: &'static str,
        label_id: &'static str,
        title: &'static str,
        desc: Div,
        on: bool,
        disabled: bool,
        toggle: fn(&mut crate::app::NewRunForm),
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let switch = if disabled {
            self.switch_disabled(key, cx).into_any_element()
        } else {
            self.switch(
                key,
                on,
                window,
                cx,
                act(move |this, _, cx| {
                    if let Some(f) = this.new_run.as_mut() {
                        toggle(f);
                        cx.notify();
                    }
                }),
            )
            .into_any_element()
        };
        hstack(16.)
            .w(folo_ui::relative(0.5))
            .pr(px(8.))
            .justify_between()
            .child(
                vstack(2.)
                    .id(label_id)
                    .when(!disabled, |d| {
                        d.cursor_pointer().on_click(cx.listener(move |this, _, _, cx| {
                            if let Some(f) = this.new_run.as_mut() {
                                toggle(f);
                                cx.notify();
                            }
                        }))
                    })
                    .flex_1()
                    .min_w_0()
                    .child(field_label(t, title))
                    .child(desc),
            )
            .child(switch)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nr_advanced_section(
        &mut self,
        t: Theme,
        short: bool,
        ds: Option<&crate::api::Dataset>,
        model_arch: crate::arch::ModelArch,
        amp_why: Option<String>,
        is_cloud: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let f = self.new_run.as_ref().unwrap();
        let (e2e, opt, opt_unknown, lr0, lr_input, lr_bad, amp) = (
            f.e2e,
            f.optimizer,
            f.optimizer_unknown,
            f.lr0,
            f.lr_input.clone(),
            f.lr_invalid && f.optimizer != 0,
            f.amp,
        );
        let (epochs, batch_val, from_scratch) = (f.epochs, f.batch_value(), f.weights.is_none());
        let (mosaic, mixup, fliplr, scale) = (f.mosaic, f.mixup, f.fliplr, f.scale);
        let auto_pick = ds.filter(|_| opt == 0).map(|d| {
            let a = folo_nn::optim::auto_optimizer(
                d.splits.train as usize,
                batch_val as usize,
                64,
                epochs.round().max(1.) as usize,
                d.classes.len(),
            );
            let kind = match a.kind {
                folo_nn::optim::OptimKind::Sgd => "SGD",
                folo_nn::optim::OptimKind::AdamW => "AdamW",
                folo_nn::optim::OptimKind::MuSgd => "MuSGD",
            };
            let lr =
                if model_arch.is_v2() && from_scratch { folo_nn::optim::AUTO_V2_SCRATCH_LR0 } else { a.lr0 };
            (kind, crate::ui::fmt_lr(lr))
        });
        let opt_seg = self
            .segmented_fill(
                "nr-opt",
                &OPT_LABELS,
                if opt_unknown { OPT_LABELS.len() } else { opt },
                window,
                cx,
                Rc::new(|this, i, _, _| {
                    if let Some(f) = this.new_run.as_mut() {
                        f.pick_optimizer(i);
                    }
                }),
            )
            .into_any_element();
        let lr_control = if opt == 0 {
            vstack(8.)
                .child(field_label(&t, "Initial learning rate"))
                .child(muted_box(
                    &t,
                    crate::theme::size::CONTROL_MD,
                    8.,
                    crate::ui::sci(
                        ty::SM,
                        t.text_tertiary,
                        match &auto_pick {
                            Some((_, lr)) => format!("Auto · {lr}"),
                            None => "Auto".to_string(),
                        },
                    ),
                ))
                .into_any_element()
        } else {
            let lr_box = self.nr_number_box(&t, lr_input, lr_bad, window, cx);
            let lr_slider = self
                .slider("nr-lr0", lr0, 0.001f32.min(lr0), 0.05f32.max(lr0), 0.001, window, cx)
                .into_any_element();
            nr_typed(
                &t,
                "Initial learning rate",
                lr_box,
                lr_slider,
                lr_bad.then_some("Enter a number above 0 and below 10, e.g. 0.01 or 1e-3"),
            )
            .into_any_element()
        };
        let mut aug_row = |key: &'static str, name: &'static str, val: f32, max: f32, text_val: String| {
            let ctl = self.slider(key, val, 0., max, 0.05, window, cx).into_any_element();
            hstack(10.)
                .child(div().w(px(100.)).flex_none().child(field_label(&t, name)))
                .child(div().flex_1().min_w_0().child(ctl))
                .child(
                    div()
                        .w(px(44.))
                        .flex_none()
                        .flex()
                        .justify_end()
                        .child(text(ty::SM, t.text_primary).tnum().child(text_val)),
                )
        };
        let mosaic_row = aug_row("nr-mosaic", "Mosaic", mosaic, 1., crate::ui::fmt_aug(mosaic));
        let mixup_row = aug_row("nr-mixup", "Mixup", mixup, 0.5, crate::ui::fmt_aug(mixup));
        let flip_row = aug_row("nr-fliplr", "Horizontal flip", fliplr, 1., crate::ui::fmt_aug(fliplr));
        let scale_row = aug_row("nr-scale", "Scale jitter", scale, 0.9, crate::ui::fmt_scale(scale));
        let e2e_row = self.nr_switch_row(
            &t,
            "nr-e2e",
            "nr-e2e-label",
            "End-to-end (no NMS)",
            text(ty::SM, t.text_tertiary)
                .whitespace_normal()
                .child("Predicts boxes directly, with no NMS step"),
            e2e,
            false,
            |f| f.e2e = !f.e2e,
            window,
            cx,
        );
        let amp_off = amp_why.is_some();
        let amp_desc = match amp_why {
            Some(why) => text(ty::SM, t.text_tertiary).whitespace_normal().child(why),
            None if is_cloud => text(ty::SM, t.text_tertiary)
                .whitespace_normal()
                .child("Checked on the instance when it boots."),
            None if self.store.capabilities.is_some() => text(ty::SM, t.text_tertiary)
                .whitespace_normal()
                .child("f16 on this server's tensor cores: about 40% less GPU memory at 640 px. Not faster."),
            None => rich(
                &t,
                ty::SM,
                t.text_tertiary,
                "Trains in f16 on tensor cores; needs `folo serve --tensor-cores`",
            )
            .text_left(),
        };
        let amp_row = self.nr_switch_row(
            &t,
            "nr-amp",
            "nr-amp-label",
            "Mixed precision",
            amp_desc,
            amp && !amp_off,
            amp_off,
            |f| f.amp = !f.amp,
            window,
            cx,
        );
        let opt_help: SharedString = match (opt, &auto_pick) {
            _ if opt_unknown => "Unknown optimizer (from a newer FOLO): pick one".into(),
            (0, Some((kind, _))) => format!("Auto: {kind} for this run, at its own learning rate").into(),
            (0, None) => "Auto: MuSGD for every run, at its own learning rate".into(),
            (1, _) => "SGD with Nesterov momentum 0.937".into(),
            (2, _) => "AdamW with weight decay".into(),
            _ => "MuSGD: SGD plus a Muon update on conv weights".into(),
        };
        vstack(if short { 8. } else { 14. })
            .ml(px(6.))
            .pl(px(18.))
            .border_l_1()
            .border_color(t.line_subtle)
            .child(e2e_row)
            .child(two_col(
                nr_field(&t, "Optimizer", opt_seg, Some(opt_help)),
                vstack(8.).child(lr_control).when(!short && !lr_bad, |d| {
                    d.child(text(ty::SM, t.text_tertiary).child(if opt == 0 {
                        "Set by Auto; pick SGD or AdamW to choose your own"
                    } else {
                        "3-epoch warmup, then linear decay to 1%"
                    }))
                }),
            ))
            .child(amp_row)
            .child(text(ty::BASE, t.text_secondary).font_weight(FontWeight::MEDIUM).child("Augmentation"))
            .child(two_col(mosaic_row, mixup_row))
            .child(two_col(flip_row, scale_row))
    }
}
