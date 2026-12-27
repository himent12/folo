//! The confusion matrix's one luminance ramp and its rankings, as Studio draws them
//! (`web/src/lib/charts/confusionInk.ts`, `web/src/routes/model/ConfusionPanel.tsx`, `web/src/routes/model/helpers.ts`).
//!
//! A cell is shaded by its share of the row: ink (`text.primary`) mixed into the panel in oklab, so
//! the steps are perceptually even. Small shares are where a matrix's story is, so the ramp's floor is
//! stepped: under 1 %, 1–5 % and 5–10 % each get a step of their own, and from 10 % it runs evenly to
//! the end. A cell with no objects is the panel itself, edged by the hairline grid. The diagonal is
//! told apart by its place, not a hue. Labels are pure white or black, whichever reads better (the
//! near-black text ink falls just short of 4.5:1 on the ramp's middle in dark mode).

use folo_ui::{Hsla, Rgba};

use crate::theme::{Mode, Theme};

/// Where the floor steps start, as shares of the row: under 1 %, then 1 %, 5 % and the even ramp from
/// 10 %.
pub const FLOOR: [f32; 3] = [0.01, 0.05, 0.1];

/// Ink share mixed into the panel: one per floor step, then from `from` at 10 % evenly to `end` at
/// 100 %. Light starts lower: on white a heavier first step turns a matrix of 1–4 % confusions into a
/// grey chequerboard, while on dark the step must clear a near-black panel.
struct Ramp {
    steps: [f32; 3],
    from: f32,
    end: f32,
}

const DARK: Ramp = Ramp { steps: [0.2, 0.3, 0.4], from: 0.48, end: 0.94 };
const LIGHT: Ramp = Ramp { steps: [0.12, 0.2, 0.28], from: 0.36, end: 0.94 };

/// Where a cell of share `v` sits on the ramp, as the ink share mixed into the panel; 0 when empty.
pub fn ramp_share(v: f32, mode: Mode) -> f32 {
    if v.is_nan() || v <= 0. {
        return 0.;
    }
    let r = if mode == Mode::Dark { &DARK } else { &LIGHT };
    if v < FLOOR[0] {
        r.steps[0]
    } else if v < FLOOR[1] {
        r.steps[1]
    } else if v < FLOOR[2] {
        r.steps[2]
    } else {
        r.from + (v.min(1.) - FLOOR[2]) / (1. - FLOOR[2]) * (r.end - r.from)
    }
}

/// Precomputed oklab endpoints for [`cell_fill`] so painting a matrix grid converts
/// `t.text_primary` and `t.bg_panel` once per frame instead of once per cell.
#[derive(Clone, Copy)]
pub(super) struct CellRamp {
    mode: Mode,
    bg_panel: Hsla,
    ink_ok: [f32; 3],
    bg_ok: [f32; 3],
}

impl CellRamp {
    pub(super) fn new(t: &Theme) -> Self {
        Self {
            mode: t.mode,
            bg_panel: t.bg_panel,
            ink_ok: oklab(t.text_primary.into()),
            bg_ok: oklab(t.bg_panel.into()),
        }
    }

    pub(super) fn fill(self, v: f32) -> Hsla {
        let s = ramp_share(v, self.mode);
        if s <= 0. {
            self.bg_panel
        } else {
            let m = [0, 1, 2].map(|i| self.ink_ok[i] * s + self.bg_ok[i] * (1. - s));
            let mut out = from_oklab(m);
            out.a = 1.;
            out.into()
        }
    }
}

/// A cell's fill at share `v`: ink mixed into the panel; the panel itself when empty.
pub fn cell_fill(t: &Theme, v: f32) -> Hsla {
    let s = ramp_share(v, t.mode);
    if s <= 0. { t.bg_panel } else { mix_oklab(t.text_primary, t.bg_panel, s) }
}

/// A cell label's ink on `fill`: pure white or pure black, whichever contrasts more.
pub fn label_ink(fill: Hsla) -> Hsla {
    let l = luminance(fill);
    if (1.05) / (l + 0.05) >= (l + 0.05) / 0.05 { folo_ui::white() } else { folo_ui::black() }
}

fn luminance(c: Hsla) -> f32 {
    let c: Rgba = c.into();
    0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b)
}

const PCT_LABELS: [&str; 101] = [
    "0%", "1%", "2%", "3%", "4%", "5%", "6%", "7%", "8%", "9%", "10%", "11%", "12%", "13%", "14%", "15%",
    "16%", "17%", "18%", "19%", "20%", "21%", "22%", "23%", "24%", "25%", "26%", "27%", "28%", "29%", "30%",
    "31%", "32%", "33%", "34%", "35%", "36%", "37%", "38%", "39%", "40%", "41%", "42%", "43%", "44%", "45%",
    "46%", "47%", "48%", "49%", "50%", "51%", "52%", "53%", "54%", "55%", "56%", "57%", "58%", "59%", "60%",
    "61%", "62%", "63%", "64%", "65%", "66%", "67%", "68%", "69%", "70%", "71%", "72%", "73%", "74%", "75%",
    "76%", "77%", "78%", "79%", "80%", "81%", "82%", "83%", "84%", "85%", "86%", "87%", "88%", "89%", "90%",
    "91%", "92%", "93%", "94%", "95%", "96%", "97%", "98%", "99%", "100%",
];

/// Zero-allocation cell label for a row share (`"<1%"`, `"1%"..="100%"`, or `""` when empty),
/// matching `format!("{}%", share_pct(v))` for every share in `0.0..=1.0`.
pub(super) fn share_pct_label(v: f32) -> &'static str {
    if v.is_nan() || v <= 0. {
        ""
    } else if v < 0.005 {
        "<1%"
    } else {
        PCT_LABELS[((v * 100.).round().clamp(1., 100.)) as usize]
    }
}

/// A share of the row as the matrix writes it, one rule everywhere (cells, readout, lists): whole
/// percentages, "<1" for a share above zero that rounds below 1, "" for none. No "%" sign.
pub fn share_pct(v: f32) -> String {
    if v.is_nan() || v <= 0. {
        String::new()
    } else if v < 0.005 {
        "<1".into()
    } else {
        format!("{}", (v * 100.).round().max(1.) as u32)
    }
}

/// `a` mixed into `b` at share `s` of `a`, in oklab (CSS `color-mix(in oklab, a s, b)`).
pub fn mix_oklab(a: Hsla, b: Hsla, s: f32) -> Hsla {
    let (x, y) = (oklab(a.into()), oklab(b.into()));
    let m = [0, 1, 2].map(|i| x[i] * s + y[i] * (1. - s));
    let mut out = from_oklab(m);
    out.a = 1.;
    out.into()
}

fn lin(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn gamma(v: f32) -> f32 {
    let v = v.clamp(0., 1.);
    if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1. / 2.4) - 0.055 }
}

fn oklab(c: Rgba) -> [f32; 3] {
    let (r, g, b) = (lin(c.r), lin(c.g), lin(c.b));
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

fn from_oklab([l, a, b]: [f32; 3]) -> Rgba {
    let l_ = (l + 0.396_337_78 * a + 0.215_803_76 * b).powi(3);
    let m_ = (l - 0.105_561_346 * a - 0.063_854_17 * b).powi(3);
    let s_ = (l - 0.089_484_18 * a - 1.291_485_5 * b).powi(3);
    Rgba {
        r: gamma(4.076_741_7 * l_ - 3.307_711_6 * m_ + 0.230_969_94 * s_),
        g: gamma(-1.268_438 * l_ + 2.609_757_4 * m_ - 0.341_319_38 * s_),
        b: gamma(-0.004_196_086_3 * l_ - 0.703_418_6 * m_ + 1.707_614_7 * s_),
        a: 1.,
    }
}

/// What a ranked line is: a true class taken for another, or missed (its objects matched nothing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Confused,
    Missed,
}

/// One line of the Most confused / Most missed lists.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub kind: Kind,
    /// True class (matrix row).
    pub r: usize,
    /// Predicted class (matrix column); the Missed column for a miss.
    pub c: usize,
    pub count: u32,
    /// The true class's objects (its row's sum).
    pub total: u32,
    /// count / total.
    pub v: f32,
}

/// Minimum ground-truth objects in a class row for it to appear in the ranked confusion lists.
pub(super) const MIN_ROW: u32 = 20;

/// How many lines each list shows.
pub const RANK_MAX: usize = 5;

/// Explanation shown in the confusion rail when no class qualifies for the ranked lists.
pub(super) fn empty_rank_summary(conf: &[Vec<u32>]) -> &'static str {
    if rank_confusions(conf, 1, 1).is_empty() {
        return "No confusions and no misses: every object was found as its own class.";
    }
    let k = conf.len().saturating_sub(1);
    if conf.iter().take(k).any(|r| r.iter().sum::<u32>() >= MIN_ROW) {
        "No class with 20 or more objects had errors; classes with fewer than 20 objects are shown in the matrix."
    } else {
        "Classes need at least 20 objects to rank here; see the matrix for per-class errors."
    }
}

/// The strongest confusions and misses of an (n+1)×(n+1) matrix (last row and column: no object /
/// missed), largest share of the true class first (ties: more objects first). Rows with fewer than
/// `min_row` objects are skipped, so one stray box can't top the list; the false-positive row is not
/// a true class and is left out.
pub fn rank_confusions(conf: &[Vec<u32>], limit: usize, min_row: u32) -> Vec<Entry> {
    let k = conf.len().saturating_sub(1);
    let mut out = Vec::new();
    for (r, row) in conf.iter().enumerate().take(k) {
        let total: u32 = row.iter().sum();
        if total < min_row {
            continue;
        }
        for (c, &count) in row.iter().enumerate().take(k + 1) {
            if c == r || count == 0 {
                continue;
            }
            let kind = if c == k { Kind::Missed } else { Kind::Confused };
            out.push(Entry { kind, r, c, count, total, v: count as f32 / total as f32 });
        }
    }
    out.sort_by(|a, b| b.v.total_cmp(&a.v).then(b.count.cmp(&a.count)));
    out.truncate(limit);
    out
}

/// The share of every true object the model missed (the Missed column over all class rows); None
/// without objects.
pub fn missed_overall(conf: &[Vec<u32>]) -> Option<f32> {
    let k = conf.len().checked_sub(1)?;
    let (mut total, mut miss) = (0u64, 0u64);
    for row in conf.iter().take(k) {
        total += row.iter().map(|&v| v as u64).sum::<u64>();
        miss += row.get(k).copied().unwrap_or(0) as u64;
    }
    (total > 0).then_some(miss as f32 / total as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contrast(a: Hsla, b: Hsla) -> f32 {
        let (x, y) = (luminance(a), luminance(b));
        (x.max(y) + 0.05) / (x.min(y) + 0.05)
    }

    #[test]
    fn confusion_ramp_contrast_oklab_and_ranking() {
        for (v, mode, want) in [
            (0., Mode::Dark, 0.),
            (0.004, Mode::Dark, 0.2),
            (0.07, Mode::Dark, 0.4),
            (0.004, Mode::Light, 0.12),
        ] {
            assert_eq!(ramp_share(v, mode), want);
        }
        assert!(
            (ramp_share(1., Mode::Dark) - 0.94).abs() < 1e-6
                && (ramp_share(1., Mode::Light) - 0.94).abs() < 1e-6
        );

        for t in [Theme::new(Mode::Dark), Theme::new(Mode::Light)] {
            assert_eq!(cell_fill(&t, 0.), t.bg_panel);
            let mut prev = contrast(cell_fill(&t, 0.), t.bg_panel);
            for i in 0..=1000 {
                let fill = cell_fill(&t, i as f32 / 1000.);
                assert!(contrast(label_ink(fill), fill) >= 4.5, "{:?} @ {:.1}%", t.mode, i as f32 / 10.);
                let d = contrast(fill, t.bg_panel);
                assert!(d >= prev - 1e-3, "{:?} @ {:.1}%", t.mode, i as f32 / 10.);
                prev = d;
            }
        }
        let t = Theme::new(Mode::Light);
        let (back, want): (Rgba, Rgba) = (from_oklab(oklab(t.text_primary.into())), t.text_primary.into());
        assert!(
            (back.r - want.r).abs() < 2e-3
                && (back.g - want.g).abs() < 2e-3
                && (back.b - want.b).abs() < 2e-3
        );
        for (v, want) in [(0., ""), (0.004, "<1"), (0.005, "1"), (0.126, "13"), (1., "100")] {
            assert_eq!(share_pct(v), want);
        }
        for v in [f32::NAN, -0.1, 0.0, 0.0001, 0.0049, 0.005, 0.01, 0.126, 0.5, 0.996, 1.0] {
            let want = {
                let s = share_pct(v);
                if s.is_empty() { String::new() } else { format!("{s}%") }
            };
            assert_eq!(share_pct_label(v), want, "share_pct_label({v})");
        }
        for t in [Theme::new(Mode::Dark), Theme::new(Mode::Light)] {
            let ramp = CellRamp::new(&t);
            for v in [f32::NAN, -0.5, 0.0, 0.004, 0.01, 0.05, 0.099, 0.1, 0.35, 0.72, 1.0] {
                assert_eq!(ramp.fill(v), cell_fill(&t, v), "{:?} @ {v}", t.mode);
            }
        }

        let conf = vec![vec![80, 10, 0, 10], vec![5, 30, 0, 15], vec![0, 5, 3, 2], vec![9, 9, 9, 0]];
        let all = rank_confusions(&conf, usize::MAX, 20);
        assert_eq!(
            all.iter().map(|e| (e.kind, e.r, e.c)).collect::<Vec<_>>(),
            [(Kind::Missed, 1, 3), (Kind::Confused, 0, 1), (Kind::Missed, 0, 3), (Kind::Confused, 1, 0)]
        );
        assert_eq!(
            (
                all[1].count,
                all[1].total,
                rank_confusions(&conf, 2, 20).len(),
                rank_confusions(&conf, usize::MAX, 1).len()
            ),
            (10, 100, 2, 6)
        );
        assert!(
            rank_confusions(&[vec![0]], 5, 20).is_empty()
                && (missed_overall(&conf).unwrap() - 27. / 160.).abs() < 1e-6
        );
    }
}
