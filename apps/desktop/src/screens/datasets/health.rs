//! A dataset's health: what stands out in its statistics and in `folo dataset check`'s counts, most
//! severe first. The rules and thresholds match Studio (`routes/dataset/health.ts`).

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    InteractiveElement, IntoElement, ParentElement, SharedString, StatefulInteractiveElement, Styled, div, px,
};

use super::{ScreenDivExt, UNDERREPRESENTED_BOXES, fmt_share, hstack, sm, sm_tnum, tip0};
use crate::api::{Dataset, DatasetStats, Histogram, IssueCounts, SplitsExt};
use crate::theme::{Theme, ty};
use crate::ui::*;

/// How much a finding matters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Danger,
    Warning,
    Ok,
    Info,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    pub severity: Severity,
    pub short: String,
    pub detail: &'static str,
}

const IMBALANCE_WARN: f64 = 5.;
const TINY_SIZE: f64 = 0.05;
const TINY_WARN: f64 = 0.1;
const EMPTY_WARN: f64 = 0.1;

fn share_below(h: &Histogram, limit: f64) -> f64 {
    let (mut below, mut total) = (0u64, 0u64);
    for (i, &c) in h.counts.iter().enumerate() {
        total += c;
        if h.edges.get(i + 1).is_some_and(|&e| e <= limit + 1e-12) {
            below += c;
        }
    }
    if total == 0 { 0. } else { below as f64 / total as f64 }
}

/// What `stats.broken_labels` counts and costs (docs/API.md).
pub const BROKEN_LABELS_DETAIL: &str = "These labels could not be parsed, so training leaves them out (a broken label file leaves out its whole image). Fix or delete them.";

/// The findings, most severe first; one `Ok` when nothing is a danger or a warning.
pub fn health_checks(d: &Dataset, s: &DatasetStats, counts: Option<&IssueCounts>) -> Vec<Finding> {
    let mut out = Vec::new();
    let images = d.splits.total();
    let mut push = |severity, short: String, detail| out.push(Finding { severity, short, detail });
    if s.broken_labels > 0 {
        push(
            Severity::Danger,
            counted(s.broken_labels, "broken label", "broken labels"),
            BROKEN_LABELS_DETAIL,
        );
        let kind = |k: &str| counts.and_then(|c| c.by_kind.get(k).copied()).unwrap_or(0);
        let other = kind("corrupt_image") + kind("missing_image");
        if other > 0 {
            push(
                Severity::Danger,
                counted(other, "unreadable image", "unreadable images"),
                "Images that cannot be read are left out of training. Fix or remove them.",
            );
        }
    } else if let Some(c) = counts.filter(|c| c.error > 0) {
        push(
            Severity::Danger,
            counted(c.error, "file error", "file errors"),
            "Images that cannot be read and labels that cannot be parsed are left out of training.",
        );
    }
    if let Some(c) = counts.filter(|c| c.warning > 0) {
        push(
            Severity::Warning,
            counted(c.warning, "check warning", "check warnings"),
            "Training still uses these files: boxes past the image edge, duplicate labels or images.",
        );
    }
    let missing = (0..d.classes.len()).filter(|&i| s.class_counts.get(i).copied().unwrap_or(0) == 0).count();
    if missing > 0 {
        push(
            Severity::Danger,
            format!("{} without boxes", counted(missing as u64, "class", "classes")),
            "The model can never learn a class it has not seen. Label some examples or remove the class.",
        );
    }
    let present: Vec<u64> = s.class_counts.iter().copied().filter(|&c| c > 0).collect();
    if present.len() >= 2 {
        let (hi, lo) = (*present.iter().max().unwrap_or(&1), *present.iter().min().unwrap_or(&1));
        let ratio = (hi as f64 / lo as f64 * 10.).round() / 10.;
        if ratio > IMBALANCE_WARN {
            push(
                Severity::Warning,
                format!("{ratio:.1}× class imbalance"),
                "Rare classes usually score lower; add examples or oversample them.",
            );
        }
    }
    let few = present.iter().filter(|&&c| c < UNDERREPRESENTED_BOXES).count();
    if few > 0 {
        push(
            Severity::Warning,
            format!("{} under {UNDERREPRESENTED_BOXES} boxes", counted(few as u64, "class", "classes")),
            "Aim for a few hundred boxes per class or more.",
        );
    }
    let tiny = share_below(&s.box_size_hist, TINY_SIZE);
    if tiny > TINY_WARN {
        push(
            Severity::Warning,
            format!("{} tiny boxes", fmt_share(tiny)),
            "They are under 5% of the image side (about 32 px at 640). Train at a larger image size or tile large images.",
        );
    }
    if d.splits.val == 0 {
        push(
            Severity::Warning,
            "no validation split".into(),
            "Training and evaluation use the training split instead. Move 10–20% of the images into a val split.",
        );
    }
    let notes = counts.map_or(0, |c| c.info);
    if images > 0 && s.empty_images > 0 {
        let e = s.empty_images as f64 / images as f64;
        push(
            if e > EMPTY_WARN { Severity::Warning } else { Severity::Info },
            format!("{} ({})", counted(s.empty_images, "empty image", "empty images"), fmt_share(e)),
            if e > EMPTY_WARN {
                "Background images reduce false positives, but above ~10% they slow learning. Check that labels were not lost."
            } else {
                "Images without boxes act as background examples and reduce false positives. Up to ~10% is healthy."
            },
        );
    } else if notes > 0 {
        push(
            Severity::Info,
            counted(notes, "check note", "check notes"),
            "Images without boxes: background examples.",
        );
    }
    if images > 0 && images < 200 {
        push(
            Severity::Info,
            format!("only {}", counted(images, "image", "images")),
            "Expect overfitting; keep augmentation on and start from pretrained weights.",
        );
    }
    if !out.iter().any(|f| matches!(f.severity, Severity::Danger | Severity::Warning)) {
        out.insert(
            0,
            Finding {
                severity: Severity::Ok,
                short: "no problems found".into(),
                detail: "Labels parse, every class is represented and the class balance is within 5×.",
            },
        );
    }
    out.sort_by_key(|f| f.severity);
    out
}

pub fn finding_count(items: &[Finding]) -> usize {
    items.iter().filter(|f| f.severity != Severity::Ok).count()
}

fn words_w(s: &str) -> f32 {
    let mut w = 0.;
    while may_overflow(s, ty::SM.size, w) {
        w += 4.;
    }
    w
}

pub fn findings_that_fit(items: &[Finding], width: f32) -> usize {
    let mut room = width - 32. - 64. - 72.;
    let mut n = 0;
    for f in items {
        let need = 14. + 6. + words_w(&f.short) + 16.;
        if need > room {
            break;
        }
        room -= need;
        n += 1;
    }
    if n + 1 == items.len() && 14. + 6. + words_w(&items[n].short) <= room + 72. {
        n += 1;
    }
    n
}

pub fn health_line(t: &Theme, items: &[Finding], width: f32) -> folo_ui::Div {
    let shown = findings_that_fit(items, width);
    let rest: Vec<&str> = items[shown..].iter().map(|f| f.short.as_str()).collect();
    panel(t)
        .h(px(40.))
        .px(px(16.))
        .flex()
        .items_center()
        .gap(px(16.))
        .overflow_hidden()
        .child(text(ty::BASE, t.text_primary).med().flex_none().child("Health"))
        .children(items[..shown].iter().enumerate().map(|(i, f)| {
            let (mark, color, ink) = match f.severity {
                Severity::Danger => ("icons/circle-alert.svg", t.danger_solid, t.text_primary),
                Severity::Warning => ("icons/triangle-alert.svg", t.warning_solid, t.text_primary),
                Severity::Ok => ("icons/circle-check.svg", t.success_solid, t.text_secondary),
                Severity::Info => ("icons/info.svg", t.text_tertiary, t.text_secondary),
            };
            hstack(6.)
                .id(SharedString::from(format!("ds-health-{i}")))
                .flex_none()
                .tooltip(tip0(f.detail))
                .child(icon(mark, 14., color))
                .child(sm_tnum(ink, f.short.clone()).nw().when(f.severity == Severity::Danger, |d| d.med()))
                .into_any_element()
        }))
        .when(!rest.is_empty(), |d| {
            d.child(
                div()
                    .id("ds-health-more")
                    .flex_none()
                    .tooltip(tip0(rest.join(" · ")))
                    .child(sm(t.text_tertiary, format!("+{} more", rest.len())).nw()),
            )
        })
}

pub fn findings_text(items: &[Finding]) -> String {
    items.iter().map(|f| format!("{}: {}", f.short, f.detail)).collect::<Vec<_>>().join(" · ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, mock::MockBackend};

    fn hist(edges: &[f64], counts: &[u64]) -> Histogram {
        Histogram { edges: edges.to_vec(), counts: counts.to_vec() }
    }

    #[test]
    fn findings_are_counted_as_studio_counts_them() {
        let api = MockBackend::new(4200, true);
        let mut d = api.dataset("ds_3b91").unwrap();
        let mut s = d.stats.clone().unwrap();
        s.broken_labels = 3;
        s.class_counts = vec![1000, 900, 100, 0, 950];
        s.box_size_hist = hist(&[0., 0.02, 0.05, 1.], &[30, 10, 60]);
        s.empty_images = 40;
        let counts = IssueCounts { error: 3, warning: 2, info: 0, by_kind: Default::default() };
        let items = health_checks(&d, &s, Some(&counts));
        let shorts: Vec<&str> = items.iter().map(|f| f.short.as_str()).collect();
        assert_eq!(items[0].short, "3 broken labels");
        assert!(
            shorts.contains(&"2 check warnings") && shorts.contains(&"1 class without boxes"),
            "{shorts:?}"
        );
        assert!(
            shorts.contains(&"10.0× class imbalance") && shorts.contains(&"40% tiny boxes"),
            "{shorts:?}"
        );
        assert!(items.windows(2).all(|w| w[0].severity <= w[1].severity));
        assert_eq!(finding_count(&items), items.len());

        let fit = findings_that_fit(&items, 560.);
        assert!(fit >= 1 && fit < items.len(), "{fit} of {}", items.len());
        assert_eq!(findings_that_fit(&items, 4000.), items.len());

        d.splits.val = d.splits.val.max(1);
        let clean = DatasetStats {
            broken_labels: 0,
            empty_images: 0,
            class_counts: vec![500; d.classes.len()],
            box_size_hist: hist(&[0., 0.05, 1.], &[0, 100]),
            ..s
        };
        let items = health_checks(&d, &clean, None);
        assert_eq!(items[0].severity, Severity::Ok);
        assert_eq!(finding_count(&items), items.iter().filter(|f| f.severity == Severity::Info).count());
        let mut five = clean;
        five.class_counts = vec![500, 100];
        assert!(!health_checks(&d, &five, None).iter().any(|f| f.short.contains("imbalance")));
    }

    #[test]
    fn a_small_dataset_is_counted_in_the_singular_at_one() {
        let api = MockBackend::new(4200, true);
        let mut d = api.dataset("ds_3b91").unwrap();
        let s = d.stats.clone().unwrap();
        let small = |d: &Dataset| {
            health_checks(d, &s, None).into_iter().map(|f| f.short).find(|s| s.starts_with("only "))
        };
        for (train, val, said) in [(1, 0, Some("only 1 image")), (1, 1, Some("only 2 images")), (0, 0, None)]
        {
            (d.splits.train, d.splits.val, d.splits.test) = (train, val, 0);
            assert_eq!(small(&d).as_deref(), said, "{train} + {val}");
        }
    }
}
