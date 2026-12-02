//! Line end marks, best-epoch rings, and direct end labels (matches Studio's `endMarks.ts` / `endLabels.ts`).

use folo_ui::{App, Bounds, Hsla, PathBuilder, Pixels, Point, Window, fill, point, px, size};

use super::{LineChart, Series, paint_text, text_width};
use crate::theme::{Theme, ty};

pub const END_R: f32 = 3.;
pub const LIVE_GROW: f32 = 1.;
pub const BEST_R: f32 = 5.25;
pub const MERGE_PX: f32 = 2.;
pub const SLOT: f32 = 16.;
const MIN_PLOT: f32 = 240.;

/// How a series line ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum End {
    #[default]
    None,
    Live,
    Done,
    Stopped,
    Failed,
}

impl End {
    /// Trailing series in a live chart end in their own hue (`Done`) so only one lime dot shows.
    pub fn trailing(self) -> Self {
        if self == End::Live { End::Done } else { self }
    }
}

/// Keep at most one `End::Live` (the first); demote subsequent live ends to `End::Done`.
pub fn one_live(ends: impl IntoIterator<Item = End>) -> Vec<End> {
    let mut lime = false;
    ends.into_iter()
        .map(|e| if e == End::Live && std::mem::replace(&mut lime, true) { e.trailing() } else { e })
        .collect()
}

pub fn end_radius(end: End) -> f32 {
    if end == End::Live { END_R + LIVE_GROW } else { END_R }
}

/// Index of the nearest end mark `(x, y, radius)` within `MERGE_PX` edge-to-edge of `best`.
pub fn merged_end(best: (f32, f32), ends: &[(f32, f32, f32)]) -> Option<usize> {
    ends.iter()
        .enumerate()
        .filter_map(|(i, &(x, y, r))| {
            let k = (x - best.0).hypot(y - best.1) - BEST_R - r;
            (k < MERGE_PX).then_some((i, k))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

pub fn end_ink(t: &Theme, end: End, line: Hsla, ink: bool) -> Hsla {
    match end {
        End::Live => t.accent_fill(),
        End::Failed if ink => t.danger_text,
        _ => line,
    }
}

pub fn is_ink(t: &Theme, c: Hsla) -> bool {
    c == t.text_primary || c == t.text_secondary || c == t.text_tertiary
}

pub(super) fn disc(window: &mut Window, c: Point<Pixels>, r: f32, color: Hsla) {
    window.paint_quad(fill(Bounds::centered_at(c, size(px(2. * r), px(2. * r))), color).corner_radii(px(r)));
}

/// Paint a series end mark at `c` with a well-coloured halo.
pub fn paint_end(window: &mut Window, t: &Theme, c: Point<Pixels>, end: End, color: Hsla) {
    let r = end_radius(end);
    match end {
        End::None => {}
        End::Live | End::Done => {
            disc(window, c, r + 1.5, t.bg_inset);
            disc(window, c, r, color);
        }
        End::Stopped => {
            window
                .paint_quad(fill(Bounds::centered_at(c, size(px(2. * r + 3.), px(2. * r + 3.))), t.bg_inset));
            window.paint_quad(fill(Bounds::centered_at(c, size(px(2. * r), px(2. * r))), color));
        }
        End::Failed => {
            for (w, ink) in [(4.5, t.bg_inset), (2., color)] {
                for (a, b) in [((-r, -r), (r, r)), ((r, -r), (-r, r))] {
                    let mut p = PathBuilder::stroke(px(w));
                    p.move_to(point(c.x + px(a.0), c.y + px(a.1)));
                    p.line_to(point(c.x + px(b.0), c.y + px(b.1)));
                    if let Ok(path) = p.build() {
                        window.paint_path(path, ink);
                    }
                }
            }
        }
    }
}

/// Paint the hollow best-epoch ring standalone or encircling an end mark of radius `around`.
pub fn paint_best(window: &mut Window, t: &Theme, c: Point<Pixels>, around: Option<f32>) {
    let r = around.map_or(4.5, |r| r + 3.);
    let b = Bounds::centered_at(c, size(px(2. * r), px(2. * r)));
    let bg = if around.is_some() { folo_ui::transparent_black() } else { t.bg_inset };
    window.paint_quad(folo_ui::quad(b, px(r), bg, px(1.5), t.text_primary, folo_ui::BorderStyle::Solid));
}

/// Decide whether end labels are drawn and how wide a right gutter (px) they require.
pub(super) fn end_gutter(
    spec: &LineChart,
    window: &mut Window,
    x0: f32,
    x1: f32,
    plot_w: Pixels,
) -> (bool, Pixels) {
    let named: Vec<&Series> =
        spec.series.iter().filter(|s| s.end_label.is_some() && !s.points.is_empty()).collect();
    if !spec.end_labels || named.is_empty() {
        return (false, px(0.));
    }
    let w = named.iter().map(|s| text_width(window, &s.name, ty::SM.size)).fold(px(0.), Pixels::max);
    let now = named.iter().filter_map(|s| s.points.last()).map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let beside = (1. - ((now - x0) / (x1 - x0)).clamp(0., 1.)) * plot_w;
    if beside >= w + px(16.) {
        return (true, px(0.));
    }
    let gutter = w + px(10.);
    if plot_w - gutter < px(MIN_PLOT) { (false, px(0.)) } else { (true, gutter) }
}

pub(super) fn paint_end_names(
    window: &mut Window,
    cx: &mut App,
    t: &Theme,
    ends: &[(Point<Pixels>, &Series)],
    plot: Bounds<Pixels>,
    in_gutter: bool,
) {
    let named: Vec<_> = ends.iter().filter(|(_, s)| s.end_label.is_some()).collect();
    let ys: Vec<f32> = named.iter().map(|(c, _)| f32::from(c.y)).collect();
    let x = if in_gutter {
        plot.right() + px(6.)
    } else {
        named.iter().map(|(c, _)| c.x).fold(plot.left(), Pixels::max) + px(9.)
    };
    let (at, more) = stack(&ys, f32::from(plot.top()), f32::from(plot.bottom()));
    for ((_, s), y) in named.iter().zip(at) {
        if let (Some(y), Some(ink)) = (y, s.end_label) {
            paint_text(window, cx, &s.name, point(x, px(y - SLOT / 2.)), ink, ty::SM.size, false);
        }
    }
    if more > 0 && plot.size.height >= px(SLOT) {
        let y = f32::from(plot.bottom()) - SLOT;
        paint_text(
            window,
            cx,
            &format!("+{more} more"),
            point(x, px(y)),
            t.text_tertiary,
            ty::SM.size,
            false,
        );
    }
}

/// Lay out non-overlapping `SLOT`-spaced label centres inside `top..bottom`, folding overflow into `more`.
pub fn stack(ys: &[f32], top: f32, bottom: f32) -> (Vec<Option<f32>>, usize) {
    let cap =
        if bottom - top < SLOT { 0 } else { ((bottom - top - SLOT) / SLOT + 1e-4).floor() as usize + 1 };
    let mut order: Vec<usize> = (0..ys.len()).collect();
    order.sort_by(|&a, &b| ys[a].total_cmp(&ys[b]));
    let fold = ys.len() > cap;
    let kept = if fold { cap.saturating_sub(1) } else { ys.len() };
    let (lo, hi) = (top + SLOT / 2., bottom - SLOT / 2.);
    let mut at: Vec<f32> = order[..kept].iter().map(|&i| ys[i].clamp(lo, hi)).collect();
    for k in 1..at.len() {
        at[k] = at[k].max(at[k - 1] + SLOT);
    }
    if let Some(l) = at.last_mut() {
        *l = l.min(if fold { hi - SLOT } else { hi });
    }
    for k in (0..at.len().saturating_sub(1)).rev() {
        at[k] = at[k].min(at[k + 1] - SLOT);
    }
    let mut out = vec![None; ys.len()];
    for (k, &i) in order[..kept].iter().enumerate() {
        out[i] = Some(at[k]);
    }
    (out, if fold { ys.len() - kept } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::Mode;

    #[test]
    fn end_marks_best_merge_and_label_stacking() {
        let ends = [(100., 50., 4.), (300., 50., 3.)];
        let edge = BEST_R + 4. + MERGE_PX;
        assert_eq!(merged_end((82., 50.), &ends), None);
        assert_eq!(merged_end((100., 50.), &ends), Some(0));
        assert_eq!(merged_end((97., 50.), &ends), Some(0));
        assert_eq!(merged_end((100. - edge + 0.1, 50.), &ends), Some(0));
        assert_eq!(merged_end((100. - edge, 50.), &ends), None);
        assert_eq!(merged_end((299., 50.), &ends), Some(1));
        assert_eq!(merged_end((10., 10.), &ends), None);

        for t in [Theme::new(Mode::Dark), Theme::new(Mode::Light)] {
            let hue = t.chart_series[3];
            assert_eq!(end_ink(&t, End::Live, hue, false), t.accent_fill());
            assert_eq!(end_ink(&t, End::Live, t.text_primary, true), t.accent_fill());
            assert_eq!(end_ink(&t, End::Failed, t.text_primary, true), t.danger_text);
            assert_eq!(end_ink(&t, End::Failed, hue, false), hue);
            assert_eq!(end_ink(&t, End::Stopped, hue, false), hue);
            assert_eq!(end_ink(&t, End::Done, hue, false), hue);
            assert!(is_ink(&t, t.text_primary) && is_ink(&t, t.text_tertiary) && !is_ink(&t, hue));
        }
        assert_eq!((end_radius(End::Live), end_radius(End::Stopped)), (END_R + LIVE_GROW, END_R));

        {
            use End::*;
            assert_eq!(Live.trailing(), Done);
            assert!([None, Done, Stopped, Failed].into_iter().all(|e| e.trailing() == e));
            assert_eq!(one_live([Live, Live, Live]), vec![Live, Done, Done]);
            assert_eq!(one_live([None, Done, Live, Live]), vec![None, Done, Live, Done]);
            assert_eq!(
                (one_live([Stopped, Stopped]), one_live([Failed, Failed])),
                (vec![Stopped, Stopped], vec![Failed, Failed])
            );
        }

        assert_eq!(stack(&[40., 120.], 0., 200.), (vec![Some(40.), Some(120.)], 0));
        let (at, _) = stack(&[100., 101., 30.], 0., 200.);
        let (a, b) = (at[0].unwrap(), at[1].unwrap());
        assert!((b - a).abs() >= SLOT - 1e-4 && a <= 101. && b >= 100. && at[2] == Some(30.));
        let (clamped, _) = stack(&[195., 196., 197.], 0., 200.);
        assert!(clamped.iter().flatten().all(|&y| (SLOT / 2. ..=200. - SLOT / 2.).contains(&y)));
        assert_eq!(stack(&[-20.], 0., 200.).0, vec![Some(SLOT / 2.)]);
        let (folded, more) = stack(&[10., 20., 30., 40.], 0., 48.);
        assert_eq!((more, folded.iter().flatten().count(), folded[2], folded[3]), (2, 2, None, None));
        assert_eq!(stack(&[10.], 0., 8.), (vec![None], 1));
    }
}
