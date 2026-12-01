//! Verified Dataset Curate & Export CLI Command Builder panel.

pub(crate) mod command;
#[cfg(test)]
mod tests;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{ScreenDivExt, ScreenUi, SelOpts, hstack, hwrap, sm, sync_disabled_focus, tip0, vstack};
use crate::api::{Dataset, Split};
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::theme::{radius, theme};
use crate::ui::*;

pub use command::{
    CocoImageMode, DHASH_PRESETS, DatasetCliMode, DatasetCliState, DatasetTargetFormat, FilterClassMode,
    build_dataset_cli, split_image_count,
};

const OPT_FORMATS: [Option<DatasetTargetFormat>; 4] =
    [None, Some(DatasetTargetFormat::Yolo), Some(DatasetTargetFormat::Coco), Some(DatasetTargetFormat::Voc)];
const SPLIT_CHOICES: [(Option<Split>, &str); 4] = [
    (None, "All splits"),
    (Some(Split::Train), "train"),
    (Some(Split::Val), "val"),
    (Some(Split::Test), "test"),
];

fn cli_chip(
    ui: &mut ScreenUi<'_, '_, '_, '_>,
    k: &str,
    l: impl Into<SharedString>,
    on: bool,
    f: impl Fn(&mut DatasetCliState) + 'static,
) -> AnyElement {
    ui.chip(k, l, on, None, None, move |this, _, cx| {
        f(&mut this.ds_cli);
        cx.notify();
    })
    .into_any_element()
}

fn tog_chip(
    ui: &mut ScreenUi<'_, '_, '_, '_>,
    k: &str,
    l: &'static str,
    on: bool,
    f: fn(&mut DatasetCliState) -> &mut bool,
) -> AnyElement {
    cli_chip(ui, k, l, on, move |s| {
        let b = f(s);
        *b = !*b;
    })
}

fn idx_chips(
    ui: &mut ScreenUi<'_, '_, '_, '_>,
    prefix: &str,
    labels: &[&'static str],
    cur: usize,
    set: fn(&mut DatasetCliState, usize),
) -> Vec<AnyElement> {
    labels
        .iter()
        .enumerate()
        .map(|(i, &l)| cli_chip(ui, &format!("{prefix}-{i}"), l, cur == i, move |s| set(s, i)))
        .collect()
}

fn fmt_chips(
    ui: &mut ScreenUi<'_, '_, '_, '_>,
    prefix: &str,
    cur: Option<DatasetTargetFormat>,
    set: fn(&mut DatasetCliState, Option<DatasetTargetFormat>),
) -> Vec<AnyElement> {
    OPT_FORMATS
        .into_iter()
        .enumerate()
        .map(|(i, fmt)| {
            cli_chip(
                ui,
                &format!("{prefix}-{i}"),
                fmt.map_or("Same", DatasetTargetFormat::label),
                cur == fmt,
                move |s| set(s, fmt),
            )
        })
        .collect()
}

impl FoloApp {
    pub(super) fn dataset_curate_cli_panel(
        &mut self,
        ds: &Dataset,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.ds_cli.sync_dataset(ds);
        let t = theme(cx);
        let built = build_dataset_cli(ds, &self.ds_cli);
        sync_disabled_focus(self, "ds-cli-copy", built.copy_blocked.is_some(), window, cx);

        let cli = self.ds_cli.clone();
        let mode_labels: Vec<&str> = DatasetCliMode::ALL.iter().map(|m| m.label()).collect();
        let mode_idx = DatasetCliMode::ALL.iter().position(|m| *m == cli.mode).unwrap_or(0);
        let mut ui = self.kit(window, cx);
        let mode_seg = ui.seg("ds-cli-mode", &mode_labels, mode_idx, |this, i, cx| {
            this.ds_cli.mode = DatasetCliMode::ALL[i.min(DatasetCliMode::ALL.len() - 1)];
            cx.notify();
        });

        let controls: AnyElement = match cli.mode {
            DatasetCliMode::Convert => hwrap(8.)
                .child(sm(t.text_tertiary, "Target format"))
                .children(DatasetTargetFormat::ALL.iter().map(|&fmt| {
                    cli_chip(
                        &mut ui,
                        &format!("ds-cli-conv-{}", fmt.cli_value()),
                        fmt.label(),
                        cli.convert_to == fmt,
                        move |s| s.convert_to = fmt,
                    )
                }))
                .into_any_element(),
            DatasetCliMode::Split => {
                let val_chips = idx_chips(
                    &mut ui,
                    "ds-cli-split-val",
                    &["10%", "20%", "30%"],
                    cli.split_val_idx,
                    |s, i| s.split_val_idx = i,
                );
                let test_chips = idx_chips(
                    &mut ui,
                    "ds-cli-split-test",
                    &["None", "10%", "20%"],
                    cli.split_test_idx,
                    |s, i| s.split_test_idx = i,
                );
                let to_chips = fmt_chips(&mut ui, "ds-cli-split-to", cli.split_to, |s, f| s.split_to = f);
                hwrap(12.)
                    .child(hstack(6.).child(sm(t.text_tertiary, "Val")).children(val_chips))
                    .child(hstack(6.).child(sm(t.text_tertiary, "Test")).children(test_chips))
                    .child(hstack(6.).child(sm(t.text_tertiary, "Format")).children(to_chips))
                    .into_any_element()
            }
            DatasetCliMode::Filter => {
                let split_chips: Vec<AnyElement> = SPLIT_CHOICES
                    .into_iter()
                    .enumerate()
                    .map(|(i, (sp, l))| {
                        cli_chip(
                            &mut ui,
                            &format!("ds-cli-flt-split-{i}"),
                            l,
                            cli.filter_split == sp,
                            move |s| s.filter_split = sp,
                        )
                    })
                    .collect();
                let drop_empty =
                    tog_chip(&mut ui, "ds-cli-flt-empty", "Drop empty images", cli.filter_drop_empty, |s| {
                        &mut s.filter_drop_empty
                    });
                let drop_tiny = tog_chip(
                    &mut ui,
                    "ds-cli-flt-tiny",
                    "Drop tiny boxes (<5%)",
                    cli.filter_drop_tiny,
                    |s| &mut s.filter_drop_tiny,
                );
                let class_row = (!ds.classes.is_empty()).then(|| {
                    let cls_mode = ui.seg(
                        "ds-cli-flt-clsmode",
                        &["Include", "Exclude"],
                        usize::from(cli.filter_class_mode == FilterClassMode::Exclude),
                        |this, i, cx| {
                            this.ds_cli.filter_class_mode =
                                if i == 1 { FilterClassMode::Exclude } else { FilterClassMode::Include };
                            cx.notify();
                        },
                    );
                    let mut opts: SelOpts = vec![("Any class".into(), None)];
                    opts.extend(ds.classes.iter().map(|c| (SharedString::from(c.clone()), None)));
                    let sel = cli.filter_class.map_or(0, |c| (c as usize) + 1).min(opts.len() - 1);
                    let cur = opts[sel].0.clone();
                    let cls_sel = ui.select("ds-cli-flt-class", cur, opts, sel, |this, i, cx| {
                        this.ds_cli.filter_class = i.checked_sub(1).map(|c| c as u32);
                        cx.notify();
                    });
                    hwrap(8.)
                        .child(sm(t.text_tertiary, "Class"))
                        .child(cls_mode)
                        .child(div().w(px(180.)).child(cls_sel))
                });
                let to_chips = fmt_chips(&mut ui, "ds-cli-flt-to", cli.filter_to, |s, f| s.filter_to = f);
                vstack(8.)
                    .child(hwrap(6.).children(split_chips).child(drop_empty).child(drop_tiny))
                    .children(class_row)
                    .child(hwrap(6.).child(sm(t.text_tertiary, "Format")).children(to_chips))
                    .into_any_element()
            }
            DatasetCliMode::DedupCheck => {
                let perceptual = tog_chip(
                    &mut ui,
                    "ds-cli-chk-perceptual",
                    "Perceptual dHash",
                    cli.check_perceptual,
                    |s| &mut s.check_perceptual,
                );
                let dry_run =
                    tog_chip(&mut ui, "ds-cli-chk-dryrun", "Fix dry-run", cli.check_fix_dry_run, |s| {
                        &mut s.check_fix_dry_run
                    });
                let dhash_group = cli.check_perceptual.then(|| {
                    let chips: Vec<AnyElement> = DHASH_PRESETS
                        .iter()
                        .enumerate()
                        .map(|(i, &bits)| {
                            cli_chip(
                                &mut ui,
                                &format!("ds-cli-chk-bits-{bits}"),
                                format!("{bits} bits"),
                                cli.check_dhash_idx == i,
                                move |s| s.check_dhash_idx = i,
                            )
                        })
                        .collect();
                    hstack(6.).child(sm(t.text_tertiary, "dHash max distance")).children(chips)
                });
                hwrap(8.).child(perceptual).children(dhash_group).child(dry_run).into_any_element()
            }
            DatasetCliMode::ExportCoco => {
                let split_chips: Vec<AnyElement> = SPLIT_CHOICES
                    .into_iter()
                    .enumerate()
                    .map(|(i, (sp, label))| {
                        if sp.is_some_and(|s| split_image_count(ds, s) == 0) {
                            return hstack(0.)
                                .id(SharedString::from(format!("ds-cli-coco-split-{i}-disabled")))
                                .h(px(26.))
                                .px(px(10.))
                                .rounded(px(radius::SM))
                                .border_1()
                                .border_color(t.line_subtle)
                                .opacity(0.45)
                                .tooltip(tip0(format!("No {label} images in this dataset")))
                                .child(sm(t.text_tertiary, label))
                                .into_any_element();
                        }
                        cli_chip(
                            &mut ui,
                            &format!("ds-cli-coco-split-{i}"),
                            label,
                            cli.export_coco_split == sp,
                            move |s| s.export_coco_split = sp,
                        )
                    })
                    .collect();
                let img_chips: Vec<AnyElement> = CocoImageMode::ALL
                    .iter()
                    .map(|&mode| {
                        cli_chip(
                            &mut ui,
                            &format!("ds-cli-coco-img-{}", mode.cli_value()),
                            mode.label(),
                            cli.export_coco_images == mode,
                            move |s| s.export_coco_images = mode,
                        )
                    })
                    .collect();
                let pretty =
                    tog_chip(&mut ui, "ds-cli-coco-pretty", "Pretty JSON", cli.export_coco_pretty, |s| {
                        &mut s.export_coco_pretty
                    });
                vstack(8.)
                    .child(hwrap(6.).child(sm(t.text_tertiary, "Split")).children(split_chips))
                    .child(hwrap(6.).child(sm(t.text_tertiary, "Images")).children(img_chips).child(pretty))
                    .into_any_element()
            }
        };

        let copy_cmd = built.command.clone();
        let copy_btn = ui.opt(
            "ds-cli-copy",
            "Copy command",
            Btn::Secondary,
            Some("icons/copy.svg"),
            built.copy_blocked,
            move |this, _, cx| {
                cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(copy_cmd.clone()));
                this.toast(Tone::Success, "Copied dataset CLI command", None, cx);
            },
        );
        panel(&t)
            .flex()
            .flex_col()
            .child(panel_header(&t, "Curate & export CLI").child(mode_seg))
            .child(
                vstack(10.)
                    .p(px(16.))
                    .child(controls)
                    .child(
                        div()
                            .pad_xy(12., 10.)
                            .rounded(px(radius::MD))
                            .bg(t.bg_inset)
                            .border_1()
                            .border_color(t.line_subtle)
                            .child(sm(t.text_primary, built.command).font_family(crate::theme::MONO).wrap()),
                    )
                    .child(
                        hwrap(10.)
                            .justify_between()
                            .child(
                                vstack(2.)
                                    .flex_1()
                                    .min_w(px(200.))
                                    .child(sm(t.text_tertiary, built.hint).wrap())
                                    .when_some(built.quote_note, |d, note| {
                                        d.child(sm(t.warning_text, note).wrap())
                                    }),
                            )
                            .child(div().flex_none().child(copy_btn)),
                    ),
            )
            .into_any_element()
    }
}
