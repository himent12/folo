//! Text, number, and cloud formatting: queues, confidences, paths, counts, sizes, rates, devices, CSV, and offers.

use std::cmp::Ordering;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{Div, Hsla, ParentElement, Styled, div, px};

use super::elements::{StyledExt, text};
use crate::api::{CloudOffer, CloudPhase, GpuInfo, Label, Model, Run, RunCloud, RunExt, TransferProgress};
use crate::theme::{TypeStep, ty};

/// Match a list filter whose query has already been lowercased.
pub fn contains_query(text: &str, lower: &str) -> bool {
    // Class-heavy lists can visit thousands of short names per keystroke. Bound the
    // window scan to short ASCII fields and preserve Unicode lowercasing elsewhere.
    if text.len() <= 64 && text.is_ascii() {
        let q = lower.as_bytes();
        return q.is_empty() || text.as_bytes().windows(q.len()).any(|w| w.eq_ignore_ascii_case(q));
    }
    text.to_lowercase().contains(lower)
}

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

fn with_article(name: &str) -> String {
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

/// Escapes Markdown syntax characters and collapses newlines so arbitrary run, model, dataset or class
/// names render literally in GitHub-Flavored Markdown prose and tables.
pub fn escape_md_cell(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\r' | '\n' => out.push(' '),
            '\\' | '|' | '[' | ']' | '(' | ')' | '`' | '*' | '_' | '<' | '>' | '~' | '!' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

fn push_csv_field(out: &mut String, field: &str) {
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

/// Hourly price (`"$0.69/h"`, or `"—"` when unbilled).
pub fn fmt_price(per_hour: Option<f64>) -> String {
    per_hour.map_or_else(|| "—".to_string(), |p| format!("${p:.2}/h"))
}

/// Dollar amount (`"$0.42"`, `"<$0.01"` under a cent, whole dollars from `$100`).
pub fn fmt_cost(usd: f64) -> String {
    let usd = usd.max(0.);
    if usd > 0. && usd < 0.01 {
        "<$0.01".to_string()
    } else if usd >= 100. {
        format!("${}", int(usd.round() as u64))
    } else {
        format!("${usd:.2}")
    }
}

/// Cost range (`"$0.12–$0.93"`, collapsed when equal).
pub fn fmt_cost_range(lo: f64, hi: f64) -> String {
    let (lo, hi) = (fmt_cost(lo.min(hi)), fmt_cost(lo.max(hi)));
    if lo == hi { lo } else { format!("{lo}–{hi}") }
}

/// Hours without trailing zeros (`"12"`, `"0.5"`, `"0.25"`).
pub fn hours_value(h: f32) -> String {
    format!("{h:.2}").trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Hours with unit (`"12 h"`, `"0.5 h"`).
pub fn fmt_hours(h: f32) -> String {
    format!("{} h", hours_value(h))
}

fn format_offer(o: &CloudOffer, include_price: bool) -> String {
    let gpu = if o.gpu_count > 1 { format!("{}× {}", o.gpu_count, o.gpu) } else { o.gpu.clone() };
    let mut parts = vec![gpu];
    if include_price {
        parts.push(fmt_price(o.price_per_hour));
    }
    if o.vram_bytes > 0 {
        let (v, u) = bytes(o.vram_bytes);
        parts.push(format!("{v} {u}"));
    }
    parts.extend(o.detail.clone());
    parts.join(" · ")
}

/// One-line offer description (`"RTX 4090 · 24.0 GiB · Secure Cloud"`).
pub fn offer_line(o: &CloudOffer) -> String {
    format_offer(o, false)
}

/// Closed-select offer summary with price right after GPU so narrow fields never clip the price.
pub fn offer_summary(o: &CloudOffer) -> String {
    format_offer(o, true)
}

/// Transfer progress (`"1.1 of 4.5 GiB"` or `"300.0 MiB"` when total is unknown).
pub fn fmt_transfer(p: &TransferProgress) -> String {
    let (done, done_u) = bytes(p.done_bytes);
    if p.total_bytes == 0 {
        return format!("{done} {done_u}");
    }
    let (total, total_u) = bytes(p.total_bytes);
    if done_u == total_u {
        format!("{done} of {total} {total_u}")
    } else {
        format!("{done} {done_u} of {total} {total_u}")
    }
}

/// Fraction of a transfer completed when `total_bytes > 0`.
pub fn transfer_frac(p: &TransferProgress) -> Option<f32> {
    (p.total_bytes > 0).then(|| (p.done_bytes as f64 / p.total_bytes as f64).clamp(0., 1.) as f32)
}

fn phase_text(c: &RunCloud) -> String {
    match c.progress.as_ref().and_then(transfer_frac) {
        Some(f) => format!("{} · {:.0}%", c.phase.label(), f * 100.),
        None => c.phase.label().to_string(),
    }
}

/// Sentence-case title while a cloud run is starting up.
pub fn cloud_wait_title(c: &RunCloud, provider: &str) -> String {
    match c.phase {
        CloudPhase::Provisioning => format!("Provisioning {} at {provider}", with_article(&c.offer.gpu)),
        CloudPhase::Booting => "Booting the instance".to_string(),
        _ => phase_text(c),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, CloudAvailability, RunStatus};
    use crate::ui::status_label;

    #[test]
    fn list_matching_agrees_with_lowercase_substring_search() {
        for text in [
            "",
            "Run_012-AX",
            "AMBER",
            "café-CAT",
            "İmage-猫",
            "ΟΣ",
            "Kelvin",
            &"A".repeat(64),
            &"A".repeat(65),
        ] {
            for query in ["", "a", "N_012", "ax", "ber", "CAFÉ", "İM", "猫", "ΟΣ", "k", "z", &"a".repeat(65)]
            {
                let lower = query.to_lowercase();
                assert_eq!(
                    contains_query(text, &lower),
                    text.to_lowercase().contains(&lower),
                    "{text:?} / {query:?}"
                );
            }
        }
    }

    fn offer(gpu: &str, vram: u64, detail: Option<&str>) -> CloudOffer {
        CloudOffer {
            id: "o".into(),
            gpu: gpu.into(),
            gpu_count: 1,
            vram_bytes: vram,
            price_per_hour: Some(0.69),
            region: None,
            detail: detail.map(Into::into),
            availability: CloudAvailability::High,
        }
    }

    #[test]
    fn formatting_edge_cases_for_scores_lr_queue_money_and_cloud_phases() {
        for (d, want) in
            [(Some(0.9999), Some("window 10000 steps")), (Some(1.), None), (Some(f64::NAN), None)]
        {
            assert_eq!(fmt_ema_window(d).as_deref(), want);
        }
        for (v, want) in [(0.000_068, "0.00007"), (0.000_001, "<0.00001"), (0.000_5, "0.001"), (0., "0.000")]
        {
            assert_eq!(fmt_score(v), want);
        }
        for (v, top, want) in
            [(0.000_07, 0.000_42, "0.00007"), (0.000_51, 0.001, "0.0005"), (0.000_07, 1., "0.000")]
        {
            assert_eq!(fmt_score_on(v, top), want);
        }
        for (v, want) in
            [(0.01, "0.01"), (0.001111, "1.11×10⁻³"), (1e-7, "1.00×10⁻⁷"), (0.01_f32 as f64, "0.01")]
        {
            assert_eq!(fmt_lr(v), want);
        }
        assert_eq!((lr_sci(0.009996).as_str(), lr_sci(0.).as_str()), ("1.00×10⁻²", "0"));
        for (d, s, ord) in [
            (0.0004, "±0.000", Ordering::Equal),
            (0.012, "+0.012", Ordering::Greater),
            (-0.004, "-0.004", Ordering::Less),
        ] {
            assert_eq!(score_delta(d), (s.into(), ord));
        }
        assert_eq!(
            (operating_conf(Some(1.0), 0., 0.), operating_conf(Some(0.31), 0.5, 0.)),
            (None, Some(0.31))
        );
        for (p, want) in [
            (Some(1), "Next to start"),
            (Some(2), "2nd in queue"),
            (Some(11), "11th in queue"),
            (Some(22), "22nd in queue"),
            (None, "Waiting to start"),
        ] {
            assert_eq!(queue_text(p), want);
        }
        assert_eq!(
            queue_wait_text(Some(3), Some(("a", Some(90.)))),
            "Starts after a (1m 30s left) and 2 queued runs."
        );
        assert!(!may_overflow("triangle", 12., 70.) && may_overflow("WWWWWWWW", 12., 70.));

        for (v, want) in [(0.004, "<$0.01"), (99.994, "$99.99"), (1280.4, "$1,280"), (-1.0, "$0.00")] {
            assert_eq!(fmt_cost(v), want);
        }
        assert_eq!(
            (fmt_cost_range(0.93, 0.12).as_str(), fmt_cost_range(0.001, 0.004).as_str()),
            ("$0.12–$0.93", "<$0.01")
        );
        assert_eq!(offer_line(&CloudOffer { gpu_count: 2, ..offer("A100", 0, None) }), "2× A100");
        assert_eq!((with_article("RTX 4090").as_str(), with_article("T4").as_str()), ("an RTX 4090", "a T4"));

        let gib = 1u64 << 30;
        assert_eq!(
            fmt_transfer(&TransferProgress { done_bytes: 300 << 20, total_bytes: 2 * gib }),
            "300.0 MiB of 2.0 GiB"
        );
        assert_eq!(fmt_transfer(&TransferProgress { done_bytes: 300 << 20, total_bytes: 0 }), "300.0 MiB");

        let api = crate::api::mock::MockBackend::with_cloud_runs(0, true);
        let mut r = api.run("run_c1d0").unwrap();
        assert_eq!(
            (r.status, status_label(&r), waiting_text(&r).as_str()),
            (RunStatus::Queued, "Uploading data", "1.2 of 4.8 GiB")
        );
        for (phase, label, wait) in [
            (CloudPhase::Provisioning, "Provisioning", "–"),
            (CloudPhase::Booting, "Booting", "–"),
            (CloudPhase::Training, "Queued", "Waiting to start"),
            (CloudPhase::Unknown, "Queued", "Waiting to start"),
        ] {
            if let Some(c) = r.cloud.as_mut() {
                (c.phase, c.progress) = (phase, None);
            }
            assert_eq!((status_label(&r), waiting_text(&r).as_str()), (label, wait));
        }
        r.status = RunStatus::Stopping;
        assert_eq!(status_label(&r), "Stopping");
    }
}
