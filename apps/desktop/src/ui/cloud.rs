//! Cloud compute formatting: prices, costs, hours, offers, transfers and phases.

use super::format::{bytes, int, with_article};
use crate::api::{CloudOffer, CloudPhase, Label, RunCloud, TransferProgress};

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

fn offer_gpu(o: &CloudOffer) -> String {
    if o.gpu_count > 1 { format!("{}× {}", o.gpu_count, o.gpu) } else { o.gpu.clone() }
}

fn push_offer_meta(parts: &mut Vec<String>, o: &CloudOffer) {
    if o.vram_bytes > 0 {
        let (v, u) = bytes(o.vram_bytes);
        parts.push(format!("{v} {u}"));
    }
    parts.extend(o.detail.clone());
}

/// One-line offer description (`"RTX 4090 · 24.0 GiB · Secure Cloud"`).
pub fn offer_line(o: &CloudOffer) -> String {
    let mut parts = vec![offer_gpu(o)];
    push_offer_meta(&mut parts, o);
    parts.join(" · ")
}

/// Closed-select offer summary with price right after GPU so narrow fields never clip the price.
pub fn offer_summary(o: &CloudOffer) -> String {
    let mut parts = vec![offer_gpu(o), fmt_price(o.price_per_hour)];
    push_offer_meta(&mut parts, o);
    parts.join(" · ")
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

/// Short cloud phase label with optional transfer percentage (`"Uploading data · 25%"`).
pub fn phase_text(c: &RunCloud) -> String {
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
mod cloud_format_tests {
    use super::*;
    use crate::api::{Backend, CloudAvailability, Run, RunStatus};
    use crate::ui::format::waiting_text;
    use crate::ui::status::{StatusKind, Tone, status_label};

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
    fn a_chosen_offer_names_its_price_before_its_details() {
        let o = offer("RTX A4000", 16 << 30, Some("Community Cloud"));
        assert_eq!(offer_summary(&o), "RTX A4000 · $0.69/h · 16.0 GiB · Community Cloud");
        assert_eq!(offer_summary(&offer("RTX 4090", 0, None)), "RTX 4090 · $0.69/h");
    }

    #[test]
    fn money_reads_one_way() {
        assert_eq!(
            (fmt_price(Some(0.69)), fmt_price(Some(2.5)), fmt_price(None)),
            ("$0.69/h".into(), "$2.50/h".into(), "—".into())
        );
        for (v, want) in [
            (0.42, "$0.42"),
            (0.0, "$0.00"),
            (0.004, "<$0.01"),
            (99.994, "$99.99"),
            (1280.4, "$1,280"),
            (-1.0, "$0.00"),
        ] {
            assert_eq!(fmt_cost(v), want);
        }
        assert_eq!(fmt_cost_range(0.12, 0.93), "$0.12–$0.93");
        assert_eq!(fmt_cost_range(0.93, 0.12), "$0.12–$0.93");
        assert_eq!(fmt_cost_range(0.001, 0.004), "<$0.01");
    }

    #[test]
    fn hours_and_offers() {
        assert_eq!(
            (fmt_hours(12.0), fmt_hours(0.5), fmt_hours(0.25)),
            ("12 h".into(), "0.5 h".into(), "0.25 h".into())
        );
        assert_eq!(hours_value(720.0), "720");
        assert_eq!(
            offer_line(&offer("RTX 4090", 25_769_803_776, Some("Secure Cloud"))),
            "RTX 4090 · 24.0 GiB · Secure Cloud"
        );
        assert_eq!(offer_line(&offer("RTX 4080 SUPER", 0, None)), "RTX 4080 SUPER");
        assert_eq!(offer_line(&CloudOffer { gpu_count: 2, ..offer("A100", 0, None) }), "2× A100");
        assert_eq!(
            (with_article("RTX 4090"), with_article("H100 SXM"), with_article("T4")),
            ("an RTX 4090".into(), "an H100 SXM".into(), "a T4".into())
        );
    }

    #[test]
    fn phases_and_transfers() {
        let gib = 1u64 << 30;
        assert_eq!(
            fmt_transfer(&TransferProgress { done_bytes: gib + gib / 5, total_bytes: 4 * gib + gib * 4 / 5 }),
            "1.2 of 4.8 GiB"
        );
        assert_eq!(
            fmt_transfer(&TransferProgress { done_bytes: 300 << 20, total_bytes: 2 * gib }),
            "300.0 MiB of 2.0 GiB"
        );
        assert_eq!(fmt_transfer(&TransferProgress { done_bytes: 300 << 20, total_bytes: 0 }), "300.0 MiB");
        let mut c = RunCloud {
            connection_id: "cc".into(),
            provider: "runpod".into(),
            offer: offer("RTX 4090", 0, None),
            instance_id: None,
            phase: CloudPhase::Provisioning,
            progress: None,
            max_hours: 12.,
            deadline: None,
            cost_usd: None,
            synced: None,
            ended_in: None,
            unanswered_since: None,
        };
        assert_eq!(cloud_wait_title(&c, "RunPod"), "Provisioning an RTX 4090 at RunPod");
        c.phase = CloudPhase::Booting;
        assert_eq!(cloud_wait_title(&c, "RunPod"), "Booting the instance");
        c.phase = CloudPhase::Syncing;
        c.progress = Some(TransferProgress { done_bytes: 1, total_bytes: 4 });
        assert_eq!(cloud_wait_title(&c, "RunPod"), "Uploading data · 25%");
        c.progress = Some(TransferProgress { done_bytes: 1, total_bytes: 0 });
        assert_eq!(phase_text(&c), "Uploading data");
    }

    #[test]
    fn a_cloud_run_handing_over_reads_its_phase_not_queued() {
        let api = crate::api::mock::MockBackend::with_cloud_runs(0, true);
        let mut r = api.run("run_c1d0").unwrap();
        assert_eq!(r.status, RunStatus::Queued);
        assert_eq!((status_label(&r), waiting_text(&r).as_str()), ("Uploading data", "1.2 of 4.8 GiB"));
        let phase = |r: &mut Run, p: CloudPhase| {
            if let Some(c) = r.cloud.as_mut() {
                c.phase = p;
                c.progress = None;
            }
        };
        phase(&mut r, CloudPhase::Provisioning);
        assert_eq!((status_label(&r), waiting_text(&r).as_str()), ("Provisioning", "–"));
        phase(&mut r, CloudPhase::Booting);
        assert_eq!(status_label(&r), "Booting");
        assert_eq!(StatusKind::of_run(r.status).tone(), Tone::Neutral);
        for p in [CloudPhase::Training, CloudPhase::Unknown] {
            phase(&mut r, p);
            assert_eq!((status_label(&r), waiting_text(&r).as_str()), ("Queued", "Waiting to start"));
        }
        phase(&mut r, CloudPhase::Syncing);
        r.status = RunStatus::Stopping;
        assert_eq!(status_label(&r), "Stopping");
        let local = api.run("run_b7e2").unwrap();
        assert_eq!((status_label(&local), waiting_text(&local).as_str()), ("Queued", "Next to start"));
        assert_eq!(status_label(&api.run("run_c9f1").unwrap()), "Completed");
    }
}
