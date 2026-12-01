//! A run's Config panel (one column of its settings) and its `folo train` command.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div};

use super::{RunDivExt, flex_panel, fmt_optimizer_name, head_label, hstack, mosaic_label, precision_label};
use crate::api::{Run, RunExt};
use crate::app::FoloApp;
use crate::theme::{theme, ty};
use crate::ui::*;

impl FoloApp {
    fn copy_run_cli(&mut self, id: String, cx: &mut Context<Self>) {
        let rid = id.clone();
        self.fetch(
            cx,
            move |api| api.run_cli(&id),
            move |this, r, cx| match r {
                Ok(c) => {
                    this.store.sync_known_archs();
                    if let Some(arch) = crate::arch::ModelArch::from_cli_argv(&c.argv) {
                        this.store.note_run_arch(&rid, arch);
                    }
                    cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(c.cli.clone()));
                    this.toast(
                        Tone::Neutral,
                        "Copied the training command",
                        Some("Paste it in a terminal on the server's machine.".into()),
                        cx,
                    );
                }
                Err(e) => this.toast(Tone::Danger, "Couldn't get the command", Some(e.message.into()), cx),
            },
        );
    }

    pub(super) fn config_panel(
        &self,
        r: &Run,
        ds_name: &str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let (c, a) = (&r.config, &r.config.augment);
        let mono_v = |s: String| sci(ty::SM, t.text_primary, s).into_any_element();
        let kv_col =
            |rows: Vec<(&str, AnyElement)>| div().col().children(rows.into_iter().map(|(k, v)| kv(&t, k, v)));
        let arch = self.store.run_arch(r);
        let arch_el = hstack(6.)
            .justify_end()
            .child(mono_v(arch.as_str().into()))
            .when(arch.is_v2(), |d| d.child(badge(&t, "v2", Tone::Accent)))
            .into_any_element();
        let weights = c.weights.as_deref().map_or("none".into(), |w| self.model_name_or_id(w));
        let lr0 = r.resolved.as_ref().map_or(c.lr0 as f64, |s| s.lr0);
        let close_n = r.close_mosaic_epochs();
        let close_mosaic = if a.mosaic <= 0. {
            "–".into()
        } else if close_n < a.close_mosaic {
            format!("last {close_n} epochs ({} capped at half)", a.close_mosaic)
        } else {
            format!("last {close_n} epochs")
        };

        let col1 = kv_col(vec![
            ("Dataset", mono_v(ds_name.into())),
            ("Architecture", arch_el),
            ("Pretrained weights", mono_v(weights)),
            ("Head", mono_v(head_label(c.head).into())),
            ("Seed", mono_v(c.seed.to_string())),
            ("Device", mono_v(c.device.clone())),
        ]);
        let mut col2 = vec![
            ("Epochs", mono_v(c.epochs.to_string())),
            ("Batch", mono_v(c.batch.to_string())),
            ("Image size", mono_v(format!("{} px", c.imgsz))),
            ("Precision", mono_v(precision_label(c.amp).into())),
            ("Optimizer", mono_v(format!("{} · lr0 {}", fmt_optimizer_name(r), fmt_lr(lr0)))),
        ];
        if let Some(w) = fmt_ema_window(r.resolved.as_ref().and_then(|s| s.ema_decay)) {
            col2.push(("EMA", mono_v(w)));
        }
        if let Some(m) = r.resolved.as_ref().and_then(|s| s.musgd) {
            col2.push(("MuSGD steps", mono_v(format!("muon {} · sgd {}", m.muon, m.sgd))));
        }
        let col3 = kv_col(vec![
            ("Mosaic", mono_v(mosaic_label(a.mosaic))),
            ("Close mosaic", mono_v(close_mosaic)),
            ("Mixup", mono_v(fmt_aug(a.mixup))),
            ("Horizontal flip", mono_v(fmt_aug(a.fliplr))),
            ("HSV (h / s / v)", mono_v(format!("{:.3} / {:.2} / {:.2}", a.hsv[0], a.hsv[1], a.hsv[2]))),
            ("Scale", mono_v(fmt_scale(a.scale))),
        ]);

        let copy_cli = self.store.features.iter().any(|f| f == "run_cli").then(|| {
            let rid = r.id.clone();
            self.ui_ctx(window, cx).sec_tip(
                "run-copy-cli",
                "Copy command",
                Some("icons/copy.svg"),
                "The folo train command for this run's settings, for a terminal on the server's machine",
                move |this, _, cx| this.copy_run_cli(rid.clone(), cx),
            )
        });
        flex_panel(&t)
            .child(
                panel_header(&t, "Config").child(
                    hstack(12.)
                        .child(
                            text(ty::SM, t.text_tertiary)
                                .font_family(crate::theme::MONO)
                                .min_w_0()
                                .ellipsis()
                                .child(r.id.clone()),
                        )
                        .children(copy_cli),
                ),
            )
            .child(div().col().pad_xy(16., 8.).child(col1).child(kv_col(col2)).child(col3))
            .into_any_element()
    }
}
