//! Line end marks and best-epoch rings (matches Studio's `endMarks.ts`).

use folo_ui::{Bounds, Hsla, PathBuilder, Pixels, Point, Window, fill, point, px, size};

use crate::theme::Theme;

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
        .map(|e| {
            if e != End::Live {
                e
            } else if std::mem::replace(&mut lime, true) {
                e.trailing()
            } else {
                e
            }
        })
        .collect()
}

pub const END_R: f32 = 3.;
pub const LIVE_GROW: f32 = 1.;
pub const BEST_R: f32 = 5.25;
pub const MERGE_PX: f32 = 2.;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::Mode;

    #[test]
    fn a_best_ring_goes_around_an_end_mark_only_where_the_two_would_touch() {
        let ends = [(100., 50., 4.), (300., 50., 3.)];
        let edge = BEST_R + 4. + MERGE_PX;
        assert_eq!(merged_end((82., 50.), &ends), None);
        assert_eq!(merged_end((100., 50.), &ends), Some(0));
        assert_eq!(merged_end((97., 50.), &ends), Some(0));
        assert_eq!(merged_end((100. - edge + 0.1, 50.), &ends), Some(0));
        assert_eq!(merged_end((100. - edge, 50.), &ends), None);
        assert_eq!(merged_end((299., 50.), &ends), Some(1));
        assert_eq!(merged_end((10., 10.), &ends), None);
    }

    #[test]
    fn a_live_end_is_lime_a_failure_on_an_ink_line_danger_any_other_end_its_line() {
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
    }

    #[test]
    fn a_chart_has_one_lime_end_and_its_other_live_lines_end_in_their_hue() {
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
}
