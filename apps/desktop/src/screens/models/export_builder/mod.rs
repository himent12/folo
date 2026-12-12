//! Interactive Export & Inference CLI Command Builder UI panel on the Model Detail screen.

pub(crate) mod command;
#[cfg(test)]
mod tests;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, InteractiveElement, IntoElement, ParentElement, Stateful, Styled, Window, div,
    px,
};

use super::{ModelDivExt, col, muted, muted_wrap, panel_col, row, sm_tnum, sm_wrap, wrap_between, wrap_row};
use crate::api::{Head, Model, Split};
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::theme::{Theme, radius, theme};
use crate::ui::*;

pub use command::{
    CliExportFormat, MODEL_CLI_CONF, MODEL_CLI_IOU, ModelCliMode, ModelCliState, PredictInt8Target,
    PredictPrecision, QuantF32MacBudget, QuantF32Policy, QuantMethod, ServerExportSupport,
    build_model_cli_with_arch, check_server_export_support, effective_predict_int8_target, predict_uses_iou,
};

const SPLITS: [Split; 3] = [Split::Val, Split::Train, Split::Test];
const SPLIT_LABELS: [&str; 3] = ["val", "train", "test"];
type ChipSpec = (&'static str, &'static str, bool, &'static str, fn(&mut ModelCliState));

fn labeled(t: &Theme, label: &'static str, ctl: impl IntoElement) -> Div {
    row(8.).child(muted(t, label)).child(ctl)
}

fn cli_chips(
    u: &mut super::ModelCtx<'_, '_, '_, '_>,
    specs: impl IntoIterator<Item = ChipSpec>,
) -> Vec<Stateful<Div>> {
    specs
        .into_iter()
        .map(|(k, lbl, on, tip_txt, f)| {
            u.chip_tip(k, lbl, on, tip_txt, move |t, _, cx| {
                f(&mut t.model_cli);
                cx.notify();
            })
        })
        .collect()
}

impl FoloApp {
    /// Interactive Export & Inference CLI Command Builder panel on the Model Detail screen.
    pub(super) fn export_cli_panel(
        &mut self,
        m: &Model,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let run_ds_path = m
            .run_id
            .as_deref()
            .and_then(|rid| self.store.run(rid))
            .and_then(|r| self.store.dataset_summary(&r.config.dataset_id))
            .map(|d| d.path.clone());
        let built =
            build_model_cli_with_arch(m, self.store.model_arch(m), run_ds_path.as_deref(), &self.model_cli);
        let mode_seg = self.mctx(window, cx).enum_seg(
            "model-cli-mode",
            &ModelCliMode::ALL,
            &ModelCliMode::LABELS,
            self.model_cli.mode,
            |this, mode| this.model_cli.mode = mode,
        );
        let controls = match self.model_cli.mode {
            ModelCliMode::Export => self.export_cli_export_controls(&t, m, window, cx),
            ModelCliMode::Validate => self.export_cli_validate_controls(&t, m, window, cx),
            ModelCliMode::Predict => self.export_cli_predict_controls(&t, m, window, cx),
        };

        let server_support = built
            .server_export
            .map(|opts| check_server_export_support(opts, &self.store.features, self.store.api.is_remote()));
        let can_server_export = matches!(server_support, Some(ServerExportSupport::Supported(_)));
        let server_unsupported_reason = match &server_support {
            Some(ServerExportSupport::Unsupported(msg)) => Some(*msg),
            _ => None,
        };
        let (copy_cmd, copy_note) = (built.command.clone(), built.quote_note.clone());
        let copy_title = match self.model_cli.mode {
            ModelCliMode::Export if self.model_cli.export_format == CliExportFormat::Int8Quantize => {
                "Copied quantize command"
            }
            ModelCliMode::Export => "Copied export command",
            ModelCliMode::Validate => "Copied validate command",
            ModelCliMode::Predict => "Copied predict command",
        };
        let copy_btn = self.mctx(window, cx).btn(
            "model-cli-copy",
            "Copy command",
            if can_server_export { Btn::Secondary } else { Btn::Primary },
            Some("icons/copy.svg"),
            move |this, _, cx| {
                cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(copy_cmd.clone()));
                this.toast(Tone::Success, copy_title, copy_note.clone().map(Into::into), cx);
            },
        );
        let is_busy_export = matches!(
            &server_support,
            Some(ServerExportSupport::Supported(opts)) if self.exporting.contains(&(m.id.clone(), opts.format))
        );
        let disabled_shown =
            is_busy_export || matches!(server_support, Some(ServerExportSupport::Unsupported(_)));
        let disabled_anchor = self
            .passing_stop("model-cli-server-export-disabled", disabled_shown, cx)
            .filter(|_| !disabled_shown);
        let server_btn = server_support.map(|sup| {
            let mut u = self.mctx(window, cx);
            let ic = Some("icons/download.svg");
            match sup {
                ServerExportSupport::Supported(_) if is_busy_export => u.dis(
                    "model-cli-server-export",
                    "Exporting…",
                    Btn::Primary,
                    ic,
                    "An export in this format is already running",
                ),
                ServerExportSupport::Supported(opts) => {
                    let mid = m.id.clone();
                    let label = if opts.format == "onnx" { "Export ONNX now" } else { "Export f16 now" };
                    u.btn("model-cli-server-export", label, Btn::Primary, ic, move |this, w, cx| {
                        this.export_model_with_options(mid.clone(), opts, cx);
                        if this.exporting.contains(&(mid.clone(), opts.format)) {
                            w.focus(&this.fh("model-cli-server-export-disabled", cx));
                        }
                    })
                }
                ServerExportSupport::Unsupported(reason) => {
                    u.dis("model-cli-server-export", "Export ONNX now", Btn::Secondary, ic, reason)
                }
            }
            .into_any_element()
        });
        let c = &self.model_cli;
        let header_badge = match c.mode {
            ModelCliMode::Export if c.export_format == CliExportFormat::Onnx => {
                Some(("opset 17".into(), Tone::Neutral))
            }
            ModelCliMode::Export if c.export_format == CliExportFormat::Int8Quantize => Some((
                match c.quant_f32_policy {
                    QuantF32Policy::Auto => format!("CPU int8 · {} f32", c.quant_f32_macs.label()),
                    QuantF32Policy::P5Tail => "CPU int8 · P5 f32".into(),
                    QuantF32Policy::None => "CPU int8 · full".into(),
                },
                Tone::Neutral,
            )),
            ModelCliMode::Validate if c.val_save_thresholds => Some(("thresholds".into(), Tone::Accent)),
            ModelCliMode::Predict if c.predict_use_thresholds => Some(("thresholds".into(), Tone::Accent)),
            ModelCliMode::Predict if c.predict_sahi => Some(("SAHI".into(), Tone::Accent)),
            ModelCliMode::Predict if c.predict_tta => Some(("TTA".into(), Tone::Accent)),
            _ => None,
        }
        .map(|(lbl, tone): (String, Tone)| badge(&t, lbl, tone));

        panel_col(&t)
            .child(panel_header(&t, "Export & CLI").child(row(8.).children(header_badge).child(mode_seg)))
            .child(
                col(12.)
                    .p(px(16.))
                    .child(controls)
                    .child(
                        div()
                            .pad_xy(12., 10.)
                            .surface_box(t.bg_inset, t.line_subtle, radius::MD)
                            .child(sm_wrap(t.text_primary, built.command).font_family(crate::theme::MONO)),
                    )
                    .child(
                        wrap_between(12.)
                            .child(
                                col(2.)
                                    .flex_1()
                                    .min_w(px(200.))
                                    .when_some(built.hint, |d, h| d.child(muted_wrap(&t, h)))
                                    .when_some(server_unsupported_reason, |d, r| {
                                        d.child(sm_wrap(t.warning_text, r))
                                    })
                                    .when_some(built.quote_note, |d, n| d.child(sm_wrap(t.warning_text, n))),
                            )
                            .child(
                                row(8.)
                                    .flex_none()
                                    .child(
                                        // Zero-gap wrapper keeps Tab order intact when the disabled trigger unmounts.
                                        div()
                                            .flex()
                                            .items_center()
                                            .child(copy_btn)
                                            .children(disabled_anchor.map(|fh| div().track_focus(&fh))),
                                    )
                                    .children(server_btn),
                            ),
                    ),
            )
            .into_any_element()
    }

    fn export_cli_quant_opts(
        &self,
        t: &Theme,
        prefix: &'static str,
        gap: f32,
        mark_target: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut u = self.mctx(window, cx);
        macro_rules! qseg {
            ($sfx:literal, $ty:ty, $field:ident) => {
                u.enum_seg(
                    &format!("{prefix}-{}", $sfx),
                    &<$ty>::ALL,
                    &<$ty>::LABELS,
                    self.model_cli.$field,
                    move |this, v| {
                        this.model_cli.$field = v;
                        if mark_target {
                            this.model_cli.predict_int8_target = Some(PredictInt8Target::QuantizedOutput);
                        }
                    },
                )
            };
        }
        let q_seg = qseg!("quant-method", QuantMethod, quant_method);
        let pol_seg = qseg!("quant-f32-policy", QuantF32Policy, quant_f32_policy);
        let macs_ctl = (self.model_cli.quant_f32_policy == QuantF32Policy::Auto).then(|| {
            labeled(t, "F32 MAC budget", qseg!("quant-f32-macs", QuantF32MacBudget, quant_f32_macs))
        });
        wrap_row(gap)
            .child(labeled(t, "Calibration", q_seg))
            .child(labeled(t, "Selective f32", pol_seg))
            .children(macs_ctl)
    }

    fn export_cli_export_controls(
        &self,
        t: &Theme,
        m: &Model,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let fmt_seg = self.mctx(window, cx).enum_seg(
            "model-cli-fmt",
            &CliExportFormat::ALL,
            &CliExportFormat::LABELS,
            self.model_cli.export_format,
            |this, v| this.model_cli.export_format = v,
        );
        let extra: Option<AnyElement> = match self.model_cli.export_format {
            CliExportFormat::Onnx => {
                let mut u = self.mctx(window, cx);
                let c = &self.model_cli;
                let base: [ChipSpec; 4] = [
                    (
                        "model-cli-dyn-batch",
                        "Dynamic batch",
                        c.onnx_dynamic_batch,
                        "Symbolic batch axis (--dynamic-batch; combines with Dynamic H×W into --dynamic)",
                        |s| s.onnx_dynamic_batch = !s.onnx_dynamic_batch,
                    ),
                    (
                        "model-cli-dyn-hw",
                        "Dynamic H×W",
                        c.onnx_dynamic_hw,
                        "Symbolic height and width axes (--dynamic-hw; multiples of 32)",
                        |s| s.onnx_dynamic_hw = !s.onnx_dynamic_hw,
                    ),
                    (
                        "model-cli-decode",
                        "Decoded outputs",
                        c.onnx_decode,
                        "Decode boxes and class scores inside the ONNX graph (--decode)",
                        |s| s.onnx_decode = !s.onnx_decode,
                    ),
                    (
                        "model-cli-half",
                        "FP16 (--half)",
                        c.onnx_half,
                        "Half-precision ONNX weights, inputs, and activations (--half)",
                        |s| s.onnx_half = !s.onnx_half,
                    ),
                ];
                let o2m = (m.head == Head::O2o).then_some((
                    "model-cli-head-o2m",
                    "Export o2m head",
                    c.onnx_head_o2m,
                    "Export this o2o model's one-to-many branch instead (--head o2m)",
                    (|s: &mut ModelCliState| s.onnx_head_o2m = !s.onnx_head_o2m) as fn(&mut ModelCliState),
                ));
                Some(wrap_row(6.).children(cli_chips(&mut u, base.into_iter().chain(o2m))).into_any_element())
            }
            CliExportFormat::Int8Quantize => {
                Some(self.export_cli_quant_opts(t, "model-cli", 12., true, window, cx).into_any_element())
            }
            _ => None,
        };
        wrap_between(10.)
            .child(row(8.).child(muted(t, "Format").med()).child(fmt_seg))
            .children(extra)
            .into_any_element()
    }

    fn export_cli_precision_controls(
        &self,
        t: &Theme,
        m: &Model,
        prec_key: &'static str,
        int8_prefix: &'static str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let prec_seg = self.mctx(window, cx).enum_seg(
            prec_key,
            &PredictPrecision::ALL,
            &PredictPrecision::LABELS,
            self.model_cli.predict_precision,
            |this, v| this.model_cli.predict_precision = v,
        );
        let int8_ctl = (self.model_cli.predict_precision == PredictPrecision::Int8).then(|| {
            let effective_target = effective_predict_int8_target(m, &self.model_cli);
            let t_seg = self.mctx(window, cx).enum_seg(
                &format!("{int8_prefix}-int8-target"),
                &PredictInt8Target::ALL,
                &PredictInt8Target::LABELS,
                effective_target,
                |this, v| this.model_cli.predict_int8_target = Some(v),
            );
            let quant_opts = (effective_target == PredictInt8Target::QuantizedOutput)
                .then(|| self.export_cli_quant_opts(t, int8_prefix, 10., false, window, cx));
            wrap_row(10.).child(labeled(t, "Checkpoint", t_seg)).children(quant_opts)
        });
        wrap_row(12.).child(labeled(t, "Precision", prec_seg)).children(int8_ctl)
    }

    fn export_cli_split_seg(
        &self,
        key: &'static str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        self.mctx(window, cx).enum_seg(key, &SPLITS, &SPLIT_LABELS, self.model_cli.val_split, |this, v| {
            this.model_cli.val_split = v
        })
    }

    fn export_cli_validate_controls(
        &self,
        t: &Theme,
        m: &Model,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let split_seg = self.export_cli_split_seg("model-cli-val-split", window, cx);
        let save_thresholds = self.mctx(window, cx).chip_tip(
            "model-cli-save-thresholds",
            "Save thresholds (--save-thresholds)",
            self.model_cli.val_save_thresholds,
            "Write calibrated per-class optimal F1 thresholds JSON for `folo predict --thresholds` and Playground",
            |this, _, cx| {
                this.model_cli.val_save_thresholds = !this.model_cli.val_save_thresholds;
                cx.notify();
            },
        );
        wrap_between(10.)
            .child(wrap_row(10.).child(labeled(t, "Split", split_seg)).child(save_thresholds))
            .child(self.export_cli_precision_controls(
                t,
                m,
                "model-cli-val-prec",
                "model-cli-val",
                window,
                cx,
            ))
            .into_any_element()
    }

    fn export_cli_predict_controls(
        &self,
        t: &Theme,
        m: &Model,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let chips = {
            let mut u = self.mctx(window, cx);
            let c = &self.model_cli;
            let specs: [ChipSpec; 4] = [
                (
                    "model-cli-sahi",
                    "SAHI (--tile 640)",
                    c.predict_sahi,
                    "SAHI tiled inference for small objects in high-res images (mutually exclusive with TTA)",
                    |s| {
                        s.predict_sahi = !s.predict_sahi;
                        if s.predict_sahi {
                            s.predict_tta = false;
                        }
                    },
                ),
                (
                    "model-cli-tta",
                    "TTA (--tta)",
                    c.predict_tta,
                    "Multi-scale + horizontal flip Test-Time Augmentation (mutually exclusive with SAHI)",
                    |s| {
                        s.predict_tta = !s.predict_tta;
                        if s.predict_tta {
                            s.predict_sahi = false;
                        }
                    },
                ),
                (
                    "model-cli-track",
                    "ByteTrack (--track)",
                    c.predict_track,
                    "Track objects across ordered images or folders with persistent IDs",
                    |s| s.predict_track = !s.predict_track,
                ),
                (
                    "model-cli-thresholds",
                    "Thresholds (--thresholds)",
                    c.predict_use_thresholds,
                    "Use per-class confidence thresholds JSON from `folo val --save-thresholds` (replaces --conf)",
                    |s| s.predict_use_thresholds = !s.predict_use_thresholds,
                ),
            ];
            cli_chips(&mut u, specs)
        };
        let prec_ctl =
            self.export_cli_precision_controls(t, m, "model-cli-prec", "model-cli-predict", window, cx);
        let slider_row = |key, label, val, (lo, hi, step), cx: &mut Context<Self>| {
            let s = self.slider(key, val, lo, hi, step, window, cx);
            row(8.)
                .child(muted(t, label))
                .child(div().w(px(100.)).child(s))
                .child(sm_tnum(t.text_primary, command::fmt_thresh(val)).w(px(30.)))
        };
        let conf_control: AnyElement = if self.model_cli.predict_use_thresholds {
            let s_seg = self.export_cli_split_seg("model-cli-predict-thr-split", window, cx);
            wrap_row(8.)
                .child(muted(t, "Calibration split"))
                .child(s_seg)
                .child(muted(t, "(replaces --conf)"))
                .into_any_element()
        } else {
            slider_row("model-cli-conf", "Confidence", self.model_cli.predict_conf, MODEL_CLI_CONF, cx)
                .into_any_element()
        };
        let iou_control = predict_uses_iou(m, &self.model_cli).then(|| {
            let label = if m.head == Head::O2o && self.model_cli.predict_tta { "Merge IoU" } else { "IoU" };
            slider_row("model-cli-iou", label, self.model_cli.predict_iou, MODEL_CLI_IOU, cx)
        });
        col(10.)
            .child(wrap_between(10.).child(wrap_row(6.).children(chips)).child(prec_ctl))
            .child(wrap_row(20.).child(conf_control).children(iou_control))
            .into_any_element()
    }
}
