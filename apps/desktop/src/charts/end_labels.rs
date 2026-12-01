//! Direct series labels at line ends (matches Studio's `endLabels.ts`).

use folo_ui::{App, Bounds, Pixels, Point, Window, point, px};

use super::spec::{LineChart, Series};
use super::text::{paint_text, text_width};
use crate::theme::{Theme, ty};

pub const SLOT: f32 = 16.;
const MIN_PLOT: f32 = 240.;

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

    #[test]
    fn a_label_sits_at_its_lines_end_when_nothing_is_near() {
        assert_eq!(stack(&[40., 120.], 0., 200.), (vec![Some(40.), Some(120.)], 0));
    }

    #[test]
    fn two_lines_ending_together_get_neighbouring_slots_that_never_touch() {
        let (at, _) = stack(&[100., 101., 30.], 0., 200.);
        let (a, b) = (at[0].unwrap(), at[1].unwrap());
        assert!((b - a).abs() >= SLOT - 1e-4 && a <= 101. && b >= 100. && at[2] == Some(30.));
    }

    #[test]
    fn labels_stay_inside_the_plot() {
        let (at, _) = stack(&[195., 196., 197.], 0., 200.);
        assert!(at.iter().flatten().all(|&y| (SLOT / 2. ..=200. - SLOT / 2.).contains(&y)));
        assert_eq!(stack(&[-20.], 0., 200.).0, vec![Some(SLOT / 2.)]);
    }

    #[test]
    fn a_column_too_tall_folds_the_rest_into_one_more() {
        let (at, more) = stack(&[10., 20., 30., 40.], 0., 48.);
        assert_eq!((more, at.iter().flatten().count(), at[2], at[3]), (2, 2, None, None));
        assert_eq!(stack(&[10.], 0., 8.), (vec![None], 1));
    }
}
