//! Settings › Device throughput: the server's measured speeds and the reference figures.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{ScreenDivExt, col, dot, hstack, panel_col, row, sm, sm_tnum, tip0, vstack};
use crate::api::ThroughputSource;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::screens::th;
use crate::store::Load;
use crate::theme::theme;
use crate::ui::*;

impl FoloApp {
    pub(super) fn throughput_panel(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        if self.throughput.needs_fetch() {
            self.load_throughput(cx);
        }
        let now = self.store.api.now();
        let can_measure = self.store.features.iter().any(|f| f == "benchmark");
        let (table, system) = (self.throughput.ready().cloned(), self.store.system.ready().cloned());
        let current = |device: &str| -> Option<String> {
            if device == "cpu" {
                return system.as_ref().map(|s| s.cpu.name.clone());
            }
            let ordinal: u32 = device.strip_prefix("gpu:")?.parse().ok()?;
            system
                .as_ref()
                .and_then(|s| s.gpus.iter().find(|g| g.ordinal == ordinal).map(|g| g.name.clone()))
                .or_else(|| table.as_ref().filter(|tb| tb.device == device).map(|tb| tb.device_name.clone()))
        };
        let here = |device: &str, on: &str| current(device).is_some_and(|c| c == on);
        let (n_train, n_infer) = table.as_ref().map_or((0, 0), |tb| {
            let is_here = |src, dev: &str, on: &str| src == ThroughputSource::Measured && here(dev, on);
            (
                tb.training.iter().filter(|r| is_here(r.source, &r.device, &r.measured_on)).count(),
                tb.inference.iter().filter(|r| is_here(r.source, &r.device, &r.measured_on)).count(),
            )
        });
        let (device_name, infer) = (table.as_ref().map(|tb| tb.device_name.clone()), self.tp_view == 1);
        let cell = |w: f32, right: bool, el: folo_ui::Div| {
            el.w(px(w)).flex_none().nw().when(right, |d| d.text_right())
        };
        let row_box = || hstack(16.).h(px(36.)).px(px(16.)).rule_b(&t);
        let head = row_box()
            .child(cell(64., false, th(&t, "Device")))
            .child(cell(96., false, th(&t, "Architecture")))
            .child(cell(72., false, th(&t, "Image size")))
            .when(!infer, |d| d.child(cell(40., true, th(&t, "Batch"))))
            .child(cell(80., false, th(&t, "Precision")))
            .when(infer, |d| d.child(cell(72., true, th(&t, "Latency"))))
            .child(cell(72., true, th(&t, "img/s")))
            .child(th(&t, "Source").grow())
            .child(cell(72., true, th(&t, "Updated")));
        let source = |measured: bool, samples: u64, probes: u64, on: &str, device: &str| {
            if !measured {
                return "Reference · not measured here".to_string();
            }
            let n = |k: u64, one: &str, many: &str| format!("{} {}", int(k), if k == 1 { one } else { many });
            let what = if probes > 0 && probes == samples {
                n(probes, "probe", "probes")
            } else if probes > 0 {
                format!("{} · {}", n(samples, "sample", "samples"), n(probes, "probe", "probes"))
            } else {
                n(samples, "sample", "samples")
            };
            if here(device, on) {
                format!("Measured · {what}")
            } else {
                format!("Measured on {} · {what}", short_gpu(on))
            }
        };
        let mk_row = |key: String,
                      dev: &str,
                      arch: &'static str,
                      imgsz: u32,
                      batch: Option<u32>,
                      prec: &'static str,
                      lat: Option<f64>,
                      rate: f64,
                      samples: u64,
                      probes: u64,
                      on: &str,
                      src_kind: ThroughputSource,
                      note: Option<&str>,
                      updated: Option<&str>| {
            let measured = src_kind == ThroughputSource::Measured;
            let src = source(measured, samples, probes, on, dev);
            let ink = if measured { t.text_primary } else { t.text_secondary };
            let dev: SharedString =
                if dev == "cpu" { "CPU".into() } else { dev.replace("gpu:", "GPU ").into() };
            let upd: SharedString = updated
                .and_then(crate::api::time::parse)
                .map_or_else(|| "–".into(), |u| crate::api::time::ago(u, now).into());
            row_box()
                .id(SharedString::from(key))
                .tooltip(tip0(note.map_or_else(|| src.clone(), |n| format!("{src} · {n}"))))
                .child(cell(64., false, sm(t.text_secondary, dev)))
                .child(cell(96., false, sm(ink, arch)))
                .child(cell(72., false, sm_tnum(t.text_secondary, format!("{imgsz} px"))))
                .when_some(batch, |d, b| d.child(cell(40., true, sm_tnum(t.text_secondary, b.to_string()))))
                .child(cell(80., false, sm(t.text_secondary, prec)))
                .when_some(lat, |d, l| d.child(cell(72., true, sm_tnum(ink, format!("{l:.1} ms")))))
                .child(cell(72., true, sm_tnum(ink, int(rate.round() as u64))))
                .child(
                    hstack(6.)
                        .grow()
                        .child(dot(if measured { t.success_solid } else { t.text_disabled }))
                        .child(sm(if measured { t.text_secondary } else { t.text_tertiary }, src).ellipsis()),
                )
                .child(cell(72., true, sm_tnum(t.text_tertiary, upd)))
                .into_any_element()
        };
        let rows: Vec<AnyElement> = match &table {
            None => Vec::new(),
            Some(tb) if infer => tb
                .inference
                .iter()
                .enumerate()
                .filter(|(_, r)| self.tp_all || r.source == ThroughputSource::Measured)
                .map(|(i, r)| {
                    let p = if r.precision == crate::api::InferPrecision::F16 { "f16" } else { "f32" };
                    mk_row(
                        format!("tp-i-{i}"),
                        &r.device,
                        r.arch.as_str(),
                        r.imgsz,
                        None,
                        p,
                        Some(r.latency_ms),
                        r.imgs_per_s,
                        r.samples,
                        0,
                        &r.measured_on,
                        r.source,
                        r.note.as_deref(),
                        r.updated.as_deref(),
                    )
                })
                .collect(),
            Some(tb) => tb
                .training
                .iter()
                .enumerate()
                .filter(|(_, r)| self.tp_all || r.source == ThroughputSource::Measured)
                .map(|(i, r)| {
                    let p = if r.amp { "mixed (f16)" } else { "f32" };
                    mk_row(
                        format!("tp-t-{i}"),
                        &r.device,
                        r.arch.as_str(),
                        r.imgsz,
                        Some(r.batch),
                        p,
                        None,
                        r.imgs_per_s,
                        r.samples,
                        r.probes,
                        &r.measured_on,
                        r.source,
                        r.note.as_deref(),
                        r.updated.as_deref(),
                    )
                })
                .collect(),
        };
        let measured_n = if infer { n_infer } else { n_train };
        let err_msg = match &self.throughput {
            Load::Failed(e) => Some(format!("Couldn't load the table: {}", e.message)),
            _ => None,
        };
        let ready = self.throughput.ready().is_some();
        let mut ui = self.kit(window, cx);
        let measure = ui.opt_tip(
            "tp-measure",
            if self.bench_busy { "Measuring…" } else { "Measure now" },
            Btn::Secondary,
            Some("icons/timer.svg"),
            self.bench_busy.then_some("A probe is running: a few seconds of training, then predictions"),
            ("Trains folo-n at 320 px for about 4 s on synthetic images, then times predictions (about 8 s in all)", None),
            |this, _, cx| this.measure_now(cx),
        );
        let view_seg =
            ui.seg("tp-view", &["Training", "Inference"], self.tp_view, |this, i, _| this.tp_view = i);
        let all_seg =
            ui.seg("tp-all", &["Measured", "With reference"], usize::from(self.tp_all), |this, i, _| {
                this.tp_all = i == 1
            });
        let reload = ui.ico("tp-reload", "icons/refresh-cw.svg", "Reload the table", |this, _, cx| {
            this.load_throughput(cx)
        });
        let body = if let Some(msg) = err_msg {
            ui.failed_row(&t, msg, "tp-retry", |this, _, cx| this.load_throughput(cx))
        } else if ready && rows.is_empty() {
            div()
                .p(px(16.))
                .child(sm(
                    t.text_tertiary,
                    if can_measure {
                        "Nothing measured on this server yet: train a run, or Measure now. With reference shows FOLO's figures."
                    } else {
                        "Nothing measured on this server yet: train a run. With reference shows FOLO's figures."
                    },
                ))
                .into_any_element()
        } else if ready {
            col().child(head).children(rows).into_any_element()
        } else {
            vstack(8.)
                .p(px(16.))
                .children((0..3).map(|i| div().h(px(20.)).child(skeleton(&t, format!("tp-sk-{i}")))))
                .into_any_element()
        };
        panel_col(&t)
            .child(panel_header(&t, "Device throughput").child(hstack(12.).when_some(device_name, |d, n| d.child(sm(t.text_tertiary, short_gpu(&n)))).child(reload).when(can_measure, |d| d.child(measure))))
            .child(
                hstack(16.)
                    .pad_xy(16., 10.)
                    .justify_between()
                    .rule_b(&t)
                    .child(
                        sm(
                            t.text_tertiary,
                            format!(
                                "{} measured here (runs, predictions and probes); the rest are FOLO's reference figures, scaled. Estimates use measured rows first.",
                                match measured_n { 0 => "No rows".into(), 1 => "1 row".into(), n => format!("{n} rows") }
                            ),
                        )
                        .grow(),
                    )
                    .child(row(8.).flex_none().child(view_seg).child(all_seg)),
            )
            .when_some(self.bench_note.clone(), |d, (tone, msg)| {
                let (_, fg, dot_c) = tone.colors(&t);
                d.child(hstack(8.).pad_xy(16., 8.).rule_b(&t).child(dot(dot_c)).child(sm(fg, msg)))
            })
            .child(body)
            .into_any_element()
    }

    pub fn load_throughput(&mut self, cx: &mut Context<Self>) {
        self.throughput = Load::Loading;
        self.fetch(cx, |api| api.throughput(), |this, r, _| this.throughput = r.into());
    }

    fn measure_now(&mut self, cx: &mut Context<Self>) {
        if self.bench_busy {
            return;
        }
        self.bench_busy = true;
        self.bench_note = None;
        cx.notify();
        let req = crate::api::BenchmarkRequest::default();
        self.fetch(
            cx,
            move |api| api.benchmark(&req),
            |this, r, cx| {
                this.bench_busy = false;
                this.bench_note = Some(match r {
                    Ok(b) => (
                        Tone::Success,
                        format!(
                            "Measured {} at {} px: {} img/s training · {:.1} ms per prediction",
                            b.training.arch.as_str(),
                            b.training.imgsz,
                            int(b.train_imgs_per_s.round() as u64),
                            b.latency_ms
                        ),
                    ),
                    Err(e) if e.code == "run_active" => (
                        Tone::Warning,
                        "A run is queued or training: measure when the queue is empty.".into(),
                    ),
                    Err(e) => (Tone::Danger, format!("Couldn't measure: {}", e.message)),
                });
                this.load_throughput(cx);
            },
        );
    }
}
