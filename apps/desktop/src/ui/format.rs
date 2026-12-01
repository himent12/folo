//! Text and number formatting: queue places, confidences, paths, counts, sizes, rates, devices and CSV.

use std::cmp::Ordering;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{Div, Hsla, ParentElement, Styled, div, px};

use super::cloud::fmt_transfer;
use super::text::{StyledExt, text};
use crate::api::{GpuInfo, Model, Run, RunExt};
use crate::theme::{TypeStep, ty};

pub fn queue_text(position: Option<u32>) -> String {
    match position {
        Some(1) => "Next to start".into(),
        Some(n) => {
            let s = match (n % 10, n % 100) {
                (1, x) if x != 11 => "st",
                (2, x) if x != 12 => "nd",
                (3, x) if x != 13 => "rd",
                _ => "th",
            };
            format!("{n}{s} in queue")
        }
        None => "Waiting to start".into(),
    }
}

pub fn queue_wait_text(position: Option<u32>, ahead: Option<(&str, Option<f64>)>) -> String {
    let left = |eta: Option<f64>| {
        eta.map_or("time left not known".into(), |s| format!("{} left", crate::api::time::duration(s)))
    };
    match (position.filter(|p| *p > 1), ahead) {
        (Some(p), Some((name, eta))) => {
            format!("Starts after {name} ({}) and {}.", left(eta), plural(p as usize - 1, "queued run"))
        }
        (Some(p), None) => format!("Starts after {}.", plural(p as usize - 1, "queued run")),
        (None, Some((name, Some(eta)))) => {
            format!("Starts when {name} finishes, in about {}.", crate::api::time::duration(eta))
        }
        (None, Some((name, None))) => format!("Starts when {name} finishes."),
        (None, None) => "Starts as soon as the device is free.".into(),
    }
}

pub fn gpu_label(g: &GpuInfo) -> String {
    if g.memory_bytes > 0 {
        let (vram, unit) = bytes(g.memory_bytes);
        format!("{} · {vram} {unit} VRAM", short_gpu(&g.name))
    } else {
        short_gpu(&g.name)
    }
}

pub fn fmt_conf(c: f32) -> String {
    let three = format!("{c:.3}");
    if three.ends_with('0') { format!("{c:.2}") } else { three }
}

pub fn latency_text(ms: f64, simulated: bool) -> String {
    if simulated { format!("{ms:.1} ms simulated") } else { format!("{ms:.1} ms") }
}

pub fn waiting_text(r: &Run) -> String {
    match r.cloud_pending() {
        Some(c) => c.progress.as_ref().map_or("–".into(), fmt_transfer),
        None => queue_text(r.queue_position),
    }
}

pub fn with_article(name: &str) -> String {
    let an = name.chars().next().is_some_and(|c| "AEFHILMNORSXaeiou".contains(c));
    format!("{} {name}", if an { "an" } else { "a" })
}

pub fn model_storage(m: &Model) -> Option<String> {
    let p = m.precision?.as_str();
    Some(if m.fused == Some(true) { format!("{p}, fused") } else { p.into() })
}

pub fn split_label(dataset: &str, split: &str, images: Option<u64>) -> String {
    match images {
        Some(n) => format!("{dataset} · {split} · {}", counted(n, "image", "images")),
        None => format!("{dataset} · {split}"),
    }
}

pub fn pr_caption(conf: Option<f32>, split: &str, iou: bool) -> String {
    let mut s = "best F1".to_string();
    if let Some(c) = conf {
        s.push_str(&format!(" · conf {}", fmt_conf(c)));
    }
    if iou {
        s.push_str(" · IoU 0.50");
    }
    if !split.is_empty() {
        s.push_str(&format!(" · {split}"));
    }
    s
}

pub fn display_path(p: &str) -> String {
    if cfg!(windows) && !p.contains("://") { p.replace('/', "\\") } else { p.into() }
}

pub fn int(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub fn share_spare<const N: usize>(spare: f32, cols: [(f32, f32, f32); N]) -> [f32; N] {
    let weights: f32 = cols.iter().map(|c| c.1).sum();
    let share = if weights > 0. { spare.max(0.) / weights } else { 0. };
    cols.map(|(base, weight, cap)| (base + share * weight).min(cap.max(base)).floor())
}

pub fn may_overflow(s: &str, size: f32, width: f32) -> bool {
    let em: f32 = s
        .chars()
        .map(|c| match c {
            'W' | 'M' | 'm' | 'w' => 0.9,
            c if c.is_uppercase() => 0.7,
            'i' | 'l' | 'j' | 'I' | '.' | ',' | ':' | ';' | '\'' | '|' | '!' => 0.3,
            c if c.is_ascii() => 0.58,
            _ => 1.0,
        })
        .sum();
    em * size > width
}

fn scale_units(n: u64, table: &[(f64, usize, &'static str)], base: &'static str) -> (String, &'static str) {
    let f = n as f64;
    for &(div, prec, unit) in table {
        if f >= div {
            return (format!("{:.prec$}", f / div), unit);
        }
    }
    (n.to_string(), base)
}

pub fn bytes(n: u64) -> (String, &'static str) {
    scale_units(n, &[(1024f64 * 1024. * 1024., 1, "GiB"), (1024. * 1024., 1, "MiB"), (1024., 0, "KiB")], "B")
}

pub fn count_si(n: u64) -> (String, &'static str) {
    scale_units(n, &[(1e9, 2, "B"), (1e6, 2, "M"), (1e3, 1, "K")], "")
}

pub fn fmt_lr(v: f64) -> String {
    let v = format!("{v:.6e}").parse::<f64>().unwrap_or(v);
    if v != 0. && v.abs() < 0.01 {
        return crate::charts::in_pow(v, v.abs().log10().floor() as i32);
    }
    format!("{v:.6}").trim_end_matches('0').trim_end_matches('.').into()
}

pub fn lr_sci(x: f64) -> String {
    if x == 0. || !x.is_finite() {
        return if x == 0. { "0".into() } else { "–".into() };
    }
    let mut e = x.abs().log10().floor() as i32;
    if (x / 10f64.powi(e) * 100.).round().abs() >= 1000. {
        e += 1;
    }
    crate::charts::in_pow(x, e)
}

pub fn sci(size: TypeStep, color: Hsla, s: String) -> Div {
    const SUP: &str = "⁻⁰¹²³⁴⁵⁶⁷⁸⁹";
    let plain = |s| text(size, color).tnum().whitespace_nowrap().child(s);
    let Some(head_end) = ["×10", "× 10"].iter().find_map(|p| s.find(p).map(|at| at + p.len())) else {
        return plain(s);
    };
    let exp_len: usize = s[head_end..].chars().take_while(|c| SUP.contains(*c)).map(char::len_utf8).sum();
    if exp_len == 0 {
        return plain(s);
    }
    let exp: String = s[head_end..head_end + exp_len]
        .chars()
        .map(|c| match c {
            '⁻' => '−',
            c => char::from_digit(SUP.chars().skip(1).position(|d| d == c).unwrap_or(0) as u32, 10)
                .unwrap_or('0'),
        })
        .collect();
    div()
        .flex()
        .items_start()
        .whitespace_nowrap()
        .child(text(size, color).tnum().child(s[..head_end].to_string()))
        .child(text(ty::XS, color).line_height(px(ty::XS.size)).tnum().child(exp))
        .when(head_end + exp_len < s.len(), |d| {
            d.child(text(size, color).tnum().child(s[head_end + exp_len..].to_string()))
        })
}

pub fn fmt_ema_window(decay: Option<f64>) -> Option<String> {
    let w = 1. / (1. - decay?);
    (w.is_finite() && w >= 1.).then(|| format!("window {w:.0} steps"))
}

pub fn fmt_aug(v: f32) -> String {
    format!("{v:.2}")
}

pub fn fmt_scale(v: f32) -> String {
    format!("±{v:.2}")
}

pub fn f3(v: f32) -> String {
    format!("{v:.3}")
}

pub fn fmt_score(v: f32) -> String {
    if !(v > 0. && v < 0.000_5) {
        return f3(v);
    }
    let s = fmt_score_on(v, v);
    if s.bytes().all(|c| c == b'0' || c == b'.') { "<0.00001".into() } else { s }
}

pub fn fmt_score_on(v: f32, top: f32) -> String {
    format!("{v:.d$}", d = score_decimals(top))
}

fn score_decimals(top: f32) -> usize {
    if top > 0. { ((-(top as f64).log10() - 1e-6).ceil() + 1.).clamp(3., 5.) as usize } else { 3 }
}

pub fn push_csv_field(out: &mut String, field: &str) {
    if field.contains([',', '"', '\n', '\r']) {
        out.push('"');
        out.push_str(&field.replace('"', "\"\""));
        out.push('"');
    } else {
        out.push_str(field);
    }
}

pub fn push_csv_safe_text(out: &mut String, field: &str) {
    let trig = ['=', '+', '-', '@'];
    if field.starts_with(['=', '+', '-', '@', '\t', '\r']) || field.trim_start().starts_with(trig) {
        push_csv_field(out, &format!("'{field}"));
    } else {
        push_csv_field(out, field);
    }
}

pub fn device_label(device: &str) -> String {
    match device.split_once(" (") {
        Some((name, rest)) => {
            let api = match rest.trim_end_matches(')') {
                "vulkan" => "Vulkan",
                "metal" => "Metal",
                "dx12" => "DirectX 12",
                "cuda" => "CUDA",
                other => other,
            };
            format!("{} · {api}", short_gpu(name))
        }
        None => short_gpu(device),
    }
}

pub fn short_gpu(name: &str) -> String {
    let mut n = name.trim();
    for p in ["NVIDIA GeForce ", "NVIDIA ", "AMD ", "Intel(R) "] {
        n = n.strip_prefix(p).unwrap_or(n);
    }
    n.into()
}

pub fn plural(n: usize, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}

pub fn counted(n: u64, one: &str, many: &str) -> String {
    format!("{} {}", int(n), if n == 1 { one } else { many })
}

pub fn score_delta(d: f32) -> (String, Ordering) {
    let shown = (d * 1000.).round() / 1000.;
    if shown == 0. {
        ("±0.000".into(), Ordering::Equal)
    } else if shown > 0. {
        (format!("+{shown:.3}"), Ordering::Greater)
    } else {
        (format!("{shown:.3}"), Ordering::Less)
    }
}

pub fn operating_conf(conf: Option<f32>, precision: f32, recall: f32) -> Option<f32> {
    conf.filter(|_| precision > 0. || recall > 0.)
}

#[cfg(test)]
mod path_tests {
    use super::display_path;

    #[test]
    fn urls_keep_slashes() {
        assert_eq!(display_path("mock://traffic-cams"), "mock://traffic-cams");
        if cfg!(windows) {
            assert_eq!(display_path("D:/data/shapes"), r"D:\data\shapes");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_runs_ema_reads_as_its_window_in_steps() {
        for (d, want) in [
            (Some(0.9999), Some("window 10000 steps")),
            (Some(0.9975), Some("window 400 steps")),
            (Some(1. - 1. / 350.), Some("window 350 steps")),
            (None, None),
            (Some(1.), None),
            (Some(f64::NAN), None),
        ] {
            assert_eq!(fmt_ema_window(d).as_deref(), want);
        }
    }

    #[test]
    fn a_split_label_counts_one_image_in_the_singular() {
        for (n, want) in [
            (Some(1), "shapes · val · 1 image"),
            (Some(1200), "shapes · val · 1,200 images"),
            (Some(0), "shapes · val · 0 images"),
            (None, "shapes · val"),
        ] {
            assert_eq!(split_label("shapes", "val", n), want);
        }
    }

    #[test]
    fn confidences_keep_a_meaningful_third_decimal() {
        for (c, want) in [(0.31, "0.31"), (0.314, "0.314"), (0.024, "0.024"), (0.35, "0.35")] {
            assert_eq!(fmt_conf(c), want);
        }
    }

    #[test]
    fn a_score_above_zero_never_reads_as_zero() {
        for (v, want) in [
            (0.000_068, "0.00007"),
            (0.000_39, "0.00039"),
            (0.000_499, "0.00050"),
            (0.000_001, "<0.00001"),
            (0.000_5, "0.001"),
            (0.412, "0.412"),
            (0., "0.000"),
            (1., "1.000"),
        ] {
            assert_eq!(fmt_score(v), want);
        }
    }

    #[test]
    fn a_legend_score_takes_the_decimals_of_its_axis_top() {
        for (top, d) in [
            (1., 3),
            (0.5, 3),
            (0.05, 3),
            (0.01, 3),
            (0.005, 4),
            (0.001, 4),
            (0.000_42, 5),
            (0.000_1, 5),
            (0.000_094, 5),
            (0.000_01, 5),
            (0., 3),
        ] {
            assert_eq!(score_decimals(top), d, "{top}");
        }
        for (v, top, want) in [
            (0.000_07, 0.000_42, "0.00007"),
            (0.000_39, 0.000_42, "0.00039"),
            (0.000_51, 0.001, "0.0005"),
            (0.000_94, 0.001, "0.0009"),
            (0.000_07, 1., "0.000"),
            (0.5, 1., "0.500"),
            (0.000_094, crate::charts::domain::unit_top(0.000_094), "0.00009"),
        ] {
            assert_eq!(fmt_score_on(v, top), want);
        }
    }

    #[test]
    fn a_gpu_is_named_by_what_is_known() {
        let g = GpuInfo {
            ordinal: 0,
            name: "NVIDIA GeForce RTX 4080 SUPER".into(),
            backend: crate::api::GpuBackend::Vulkan,
            memory_bytes: 16 << 30,
            util: None,
        };
        assert_eq!(gpu_label(&g), "RTX 4080 SUPER · 16.0 GiB VRAM");
        assert_eq!(gpu_label(&GpuInfo { memory_bytes: 0, ..g }), "RTX 4080 SUPER");
    }

    #[test]
    fn learning_rates_read_as_studio_writes_them() {
        for (v, want) in [
            (1.43e-5, "1.43×10⁻⁵"),
            (0.0067, "6.70×10⁻³"),
            (0.009996, "1.00×10⁻²"),
            (0.01, "1.00×10⁻²"),
            (0., "0"),
        ] {
            assert_eq!(lr_sci(v), want);
        }
    }

    #[test]
    fn counts_scores_and_operating_points_read_right() {
        assert_eq!(
            (counted(1, "box", "boxes"), counted(1200, "box", "boxes"), counted(0, "result", "results")),
            ("1 box".into(), "1,200 boxes".into(), "0 results".into())
        );
        for (d, s, ord) in [
            (0.0004, "±0.000", Ordering::Equal),
            (-0.0004, "±0.000", Ordering::Equal),
            (0.012, "+0.012", Ordering::Greater),
            (-0.004, "-0.004", Ordering::Less),
        ] {
            assert_eq!(score_delta(d), (s.into(), ord));
        }
        assert_eq!(
            (operating_conf(Some(1.0), 0., 0.), operating_conf(Some(0.31), 0.5, 0.)),
            (None, Some(0.31))
        );
    }

    #[test]
    fn a_queued_run_says_what_it_waits_for() {
        for (pos, ahead, want) in [
            (Some(1), None, "Starts as soon as the device is free."),
            (
                Some(1),
                Some(("shapes-s-4", Some(1080.))),
                "Starts when shapes-s-4 finishes, in about 18m 00s.",
            ),
            (None, Some(("a", None)), "Starts when a finishes."),
            (Some(3), Some(("a", Some(90.))), "Starts after a (1m 30s left) and 2 queued runs."),
            (Some(2), None, "Starts after 1 queued run."),
        ] {
            assert_eq!(queue_wait_text(pos, ahead), want);
        }
    }

    #[test]
    fn queue_places_read_as_ordinals() {
        for (p, want) in [
            (Some(1), "Next to start"),
            (Some(2), "2nd in queue"),
            (Some(3), "3rd in queue"),
            (Some(11), "11th in queue"),
            (Some(22), "22nd in queue"),
            (None, "Waiting to start"),
        ] {
            assert_eq!(queue_text(p), want);
        }
    }

    #[test]
    fn overflow_is_by_width() {
        assert!(!may_overflow("hexagon", 12., 70.) && !may_overflow("triangle", 12., 70.));
        assert!(may_overflow("WWWWWWWW", 12., 70.) && may_overflow("construction vehicle", 12., 70.));
    }

    #[test]
    fn formats() {
        assert_eq!((int(4210), int(999), int(1_000_000)), ("4,210".into(), "999".into(), "1,000,000".into()));
        assert_eq!(
            (bytes(5_400_000), bytes(17_171_480_576)),
            (("5.1".into(), "MiB"), ("16.0".into(), "GiB"))
        );
        assert_eq!(count_si(2_630_000), ("2.63".into(), "M"));
    }
}

#[cfg(test)]
mod format_tests {
    use super::fmt_lr;

    #[test]
    fn rates_read_one_way() {
        for (v, want) in [
            (0.01, "0.01"),
            (0.0125, "0.0125"),
            (0.001111, "1.11×10⁻³"),
            (0.001, "1.00×10⁻³"),
            (1e-7, "1.00×10⁻⁷"),
            (0.01_f32 as f64, "0.01"),
            (0.001111_f32 as f64, "1.11×10⁻³"),
        ] {
            assert_eq!(fmt_lr(v), want);
        }
    }
}
