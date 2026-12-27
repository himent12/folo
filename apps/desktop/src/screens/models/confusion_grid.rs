//! Confusion matrix cell-grid geometry, pointer hit-testing, and canvas painting.
//!
//! Renders the visible page in one canvas. Cell layout shares physical pixel
//! boundaries with pointer hit-testing and paints the fill, value and border
//! in the same order as the surrounding controls.

use std::sync::LazyLock;

use folo_ui::{
    App, Bounds, ContentMask, Font, FontFeatures, Hsla, Pixels, Point, SharedString, TextRun, Window, point,
    px, size,
};

use super::confusion::Page;
use super::confusion_ink::{CellRamp, label_ink, share_pct_label};
use super::eval_cache::PreparedEval;
use crate::api::ModelEval;
use crate::theme::{SANS, Theme, ty};
use crate::ui::int;

pub(super) const ROW_H: f32 = 32.;
pub(super) const ROW_GAP: f32 = 2.;
pub(super) const LAST_ROW_MT: f32 = 8.;
pub(super) const MISSED_ML: f32 = 6.;

static TNUM_FEATURES: LazyLock<FontFeatures> =
    LazyLock::new(|| FontFeatures(std::sync::Arc::new(vec![("tnum".into(), 1)])));

/// Top offset (logical px) of visible row `row_idx` inside the cells grid.
pub(super) fn cm_row_top(row_idx: usize, row_count: usize) -> f32 {
    row_idx as f32 * (ROW_H + ROW_GAP) + if row_idx + 1 == row_count { LAST_ROW_MT } else { 0. }
}

/// Total logical height of a `row_count`-row cells grid (including the gap above the FP row).
pub(super) fn cm_grid_height(row_count: usize) -> f32 {
    if row_count == 0 { 0. } else { cm_row_top(row_count - 1, row_count) + ROW_H }
}

/// Physical-pixel column slot geometry matching Taffy's `round_layout` + `layout_bounds`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ColSlotGeo {
    /// Unrounded absolute left edge in physical pixels (`cum_x0 + loc_x`).
    cum_x: f32,
    /// Unrounded width in physical pixels.
    unrounded_w: f32,
    /// Slot origin relative to the grid container in logical pixels (`(cum_x.round() - cum_x0.round()) / sf`).
    loc_x_px: Pixels,
    /// Final absolute left edge in physical pixels (`x0 + cum_x.round() - cum_x0.round()`).
    final_x: f32,
    /// Final width in physical pixels (`(cum_x + unrounded_w).round() - cum_x.round()`).
    final_w: f32,
}

/// Computes Taffy-matching physical-pixel column slots for `0..columns`.
/// Preserves the subpixel cumulative-x offset from the enclosing panel's `border_1()`.
pub(super) fn cm_column_slots(
    left_px: f32,
    width_px: f32,
    columns: usize,
    missed_w: Option<Pixels>,
    sf: f32,
) -> Vec<ColSlotGeo> {
    if columns == 0 {
        return Vec::new();
    }
    let x0 = left_px * sf;
    let cum_x0 = x0 + (sf - sf.round());
    let cum_x0_r = cum_x0.round();
    let (w, ml) = ((width_px * sf).max(0.0), MISSED_ML * sf);
    let mut slots = Vec::with_capacity(columns);
    let push_slot = |slots: &mut Vec<ColSlotGeo>, cum_x: f32, uw: f32, edge_lo: f32, edge_hi: f32| {
        let loc_r = edge_lo - cum_x0_r;
        let final_x = x0 + loc_r;
        let final_w = (edge_hi - edge_lo).max(0.0);
        slots.push(ColSlotGeo { cum_x, unrounded_w: uw, loc_x_px: px(loc_r / sf), final_x, final_w });
    };
    match missed_w {
        Some(mw) => {
            let mw_p = (f32::from(mw) * sf).max(0.0);
            let k = (columns - 1).max(1);
            let step = (w - ml - mw_p).max(0.0) / k as f32;
            let mut prev_edge = cum_x0_r;
            for j in 0..columns - 1 {
                let next_edge = (cum_x0 + (j + 1) as f32 * step).round();
                push_slot(&mut slots, cum_x0 + j as f32 * step, step, prev_edge, next_edge);
                prev_edge = next_edge;
            }
            let last_cum = cum_x0 + (w - mw_p).max(0.0);
            push_slot(&mut slots, last_cum, mw_p, last_cum.round(), (last_cum + mw_p).round());
        }
        None => {
            let step = (w - ml).max(0.0) / columns as f32;
            let mut prev_edge = cum_x0_r;
            for j in 0..columns - 1 {
                let next_edge = (cum_x0 + (j + 1) as f32 * step).round();
                push_slot(&mut slots, cum_x0 + j as f32 * step, step, prev_edge, next_edge);
                prev_edge = next_edge;
            }
            let last_cum = cum_x0 + (columns - 1) as f32 * step + ml;
            push_slot(&mut slots, last_cum, step, last_cum.round(), (last_cum + step).round());
        }
    }
    slots
}

/// Maps a window pointer position inside the cells canvas to the `(actual_row, pred_col)` matrix index.
pub(super) fn cm_hit_test(
    bounds: Bounds<Pixels>,
    pos: Point<Pixels>,
    row_page: Page,
    col_page: Page,
    missed_w: Option<Pixels>,
    sf: f32,
) -> Option<(usize, usize)> {
    if !bounds.contains(&pos) {
        return None;
    }
    let row_count = row_page.end() - row_page.start + 1;
    let rel_y = f32::from(pos.y - bounds.top());
    let row_idx = (0..row_count).find(|&i| {
        let top = cm_row_top(i, row_count);
        rel_y >= top && rel_y < top + ROW_H
    })?;
    let columns = col_page.end() - col_page.start + 1;
    let slots =
        cm_column_slots(f32::from(bounds.left()), f32::from(bounds.size.width), columns, missed_w, sf);
    let px_x = f32::from(pos.x) * sf;
    let col_idx = slots.iter().position(|s| px_x >= s.final_x && px_x < s.final_x + s.final_w)?;
    let r = if row_idx + 1 == row_count { row_page.classes } else { row_page.start + row_idx };
    let c = if col_idx + 1 == columns { col_page.classes } else { col_page.start + col_idx };
    Some((r, c))
}

/// Parameters for painting the visible page of confusion matrix cells.
pub(super) struct GridPaint<'a> {
    pub bounds: Bounds<Pixels>,
    pub theme: &'a Theme,
    pub ev: &'a ModelEval,
    pub prepared: &'a PreparedEval,
    pub row_page: Page,
    pub col_page: Page,
    pub missed_w: Option<Pixels>,
    pub cell_px: Pixels,
    pub norm: bool,
    pub sel: Option<(usize, usize)>,
}

/// Paints every visible confusion matrix cell (background fill, centred value label, and border bands).
pub(super) fn paint_cells_grid(p: GridPaint<'_>, window: &mut Window, cx: &mut App) {
    let n = p.ev.confusion.len();
    let row_count = p.row_page.end() - p.row_page.start + 1;
    let columns = p.col_page.end() - p.col_page.start + 1;
    let sf = window.scale_factor();
    let slots =
        cm_column_slots(f32::from(p.bounds.left()), f32::from(p.bounds.size.width), columns, p.missed_w, sf);
    let ramp = CellRamp::new(p.theme);
    let pad_x_u = f32::from(p.cell_px) * sf;
    let pad_y_u = 1.0 * sf;
    let inner_h_u = (ROW_H * sf - 2.0 * pad_y_u).max(0.0);
    let lh_u = ty::SM.line * sf;
    let font = Font { features: TNUM_FEATURES.clone(), ..folo_ui::font(SANS) };
    let row_sums = &p.prepared.cm_row_sums;
    let top_base_p = f32::from(p.bounds.top()) * sf;
    let pad_x_px = px(pad_x_u.round() / sf);
    let pad_y_px = px(pad_y_u.round() / sf);
    let cur_mask = window.content_mask().bounds;

    for (row_idx, r) in p.row_page.indices().enumerate() {
        let row_vals = &p.ev.confusion[r];
        let row_sum = row_sums[r].max(1) as f32;
        let row_loc_y = cm_row_top(row_idx, row_count) * sf;
        let cell_cum_y = top_base_p + row_loc_y + pad_y_u;
        let cell_final_h = ((cell_cum_y + inner_h_u).round() - cell_cum_y.round()).max(0.0);
        let cell_top = p.bounds.top() + px(row_loc_y.round() / sf) + pad_y_px;
        let cell_h = px(cell_final_h / sf);

        for (col_idx, c) in p.col_page.indices().enumerate() {
            let slot = slots[col_idx];
            let inner_w_u = (slot.unrounded_w - 2.0 * pad_x_u).max(0.0);
            let cell_cum_x = slot.cum_x + pad_x_u;
            let cell_final_w = ((cell_cum_x + inner_w_u).round() - cell_cum_x.round()).max(0.0);
            let cell_left = p.bounds.left() + slot.loc_x_px + pad_x_px;
            let cell_w = px(cell_final_w / sf);
            let cell_bounds = Bounds::new(point(cell_left, cell_top), size(cell_w, cell_h));
            let v = row_vals[c];
            let na = r == n - 1 && c == n - 1;
            let s_val = if na || v == 0 { 0.0 } else { v as f32 / row_sum };
            let fill = if na { folo_ui::transparent_black() } else { ramp.fill(s_val) };
            let (border_w, border_color) = if p.sel == Some((r, c)) {
                (px(2.), p.theme.text_primary)
            } else if v == 0 && !na {
                (px(1.), p.theme.line_subtle)
            } else {
                (px(0.), folo_ui::transparent_black())
            };

            // Match `Style::paint`: background quad first (with zero-alpha fill as border colour),
            // text second, four clipped border bands on top (with zero-alpha border colour as bg).
            if !na {
                window.paint_quad(folo_ui::quad(
                    cell_bounds,
                    px(3.),
                    fill,
                    px(0.),
                    Hsla { a: 0., ..fill },
                    folo_ui::BorderStyle::Solid,
                ));
            }
            if na || v != 0 {
                let label: SharedString = if na {
                    SharedString::new_static("–")
                } else if p.norm {
                    SharedString::new_static(share_pct_label(s_val))
                } else {
                    int(v as u64).into()
                };
                let ink = if na { p.theme.text_tertiary } else { label_ink(fill) };
                let bw_u = f32::from(border_w) * sf;
                let content_w_u = (inner_w_u - 2.0 * bw_u).max(0.0);
                let inner_w = px(content_w_u / sf);
                if inner_w > px(0.) {
                    let run = TextRun {
                        len: label.len(),
                        font: font.clone(),
                        color: ink,
                        background_color: None,
                        underline: None,
                        strikethrough: None,
                    };
                    let shaped = window.text_system().shape_line(
                        label.clone(),
                        px(ty::SM.size),
                        std::slice::from_ref(&run),
                        None,
                    );
                    let text_line = if shaped.width.ceil() <= inner_w {
                        let w = shaped.width.ceil();
                        Some((shaped, w))
                    } else {
                        crate::charts::elide_text(window, &label, ty::SM.size, inner_w).map(|elided| {
                            let erun = TextRun { len: elided.len(), ..run };
                            let s = window.text_system().shape_line(
                                elided.into(),
                                px(ty::SM.size),
                                &[erun],
                                None,
                            );
                            let w = s.width.ceil();
                            (s, w)
                        })
                    };
                    if let Some((line, text_w)) = text_line {
                        let tw_u = (f32::from(text_w) * sf).min(content_w_u);
                        let content_h_u = (inner_h_u - 2.0 * bw_u).max(0.0);
                        let tx = cell_left + px((bw_u + (content_w_u - tw_u) * 0.5).round() / sf);
                        let ty_px = cell_top + px((bw_u + (content_h_u - lh_u) * 0.5).round() / sf);
                        if text_w > inner_w {
                            let clip = Bounds::new(
                                point(cell_left + border_w, cell_top + border_w),
                                size(inner_w, (cell_h - border_w * 2.).max(px(0.))),
                            )
                            .intersect(&cur_mask);
                            if !clip.is_empty() {
                                window.with_content_mask(Some(ContentMask { bounds: clip }), |window| {
                                    let _ = line.paint(point(tx, ty_px), px(ty::SM.line), window, cx);
                                });
                            }
                        } else {
                            let _ = line.paint(point(tx, ty_px), px(ty::SM.line), window, cx);
                        }
                    }
                }
            }
            if border_w > px(0.) {
                let band = border_w.max(px(3.));
                let top =
                    Bounds::from_corners(cell_bounds.origin, cell_bounds.top_right() + point(px(0.), band));
                let bottom = Bounds::from_corners(
                    cell_bounds.bottom_left() - point(px(0.), band),
                    cell_bounds.bottom_right(),
                );
                let left = Bounds::from_corners(top.bottom_left(), bottom.origin + point(border_w, px(0.)));
                let right =
                    Bounds::from_corners(top.bottom_right() - point(border_w, px(0.)), bottom.top_right());
                let faded_bg = Hsla { a: 0., ..border_color };
                for side in [top, right, bottom, left] {
                    let clip = side.intersect(&cur_mask);
                    if !clip.is_empty() {
                        window.with_content_mask(Some(ContentMask { bounds: clip }), |window| {
                            window.paint_quad(folo_ui::quad(
                                cell_bounds,
                                px(3.),
                                faded_bg,
                                border_w,
                                border_color,
                                folo_ui::BorderStyle::Solid,
                            ));
                        });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_geometry_and_column_slots_match_expected_layout() {
        assert_eq!(cm_grid_height(0), 0.0);
        assert_eq!(cm_row_top(0, 4), 0.0);
        assert_eq!(cm_row_top(2, 4), 68.0);
        assert_eq!(cm_row_top(3, 4), 3.0 * 34.0 + LAST_ROW_MT);
        assert_eq!(cm_grid_height(4), 3.0 * 34.0 + LAST_ROW_MT + ROW_H);

        let slots = cm_column_slots(100.0, 606.0, 6, None, 1.0);
        assert_eq!(slots.len(), 6);
        assert_eq!((slots[0].final_x, slots[0].final_w), (100.0, 100.0));
        assert_eq!((slots[4].final_x, slots[4].final_w), (500.0, 100.0));
        assert_eq!((slots[5].final_x, slots[5].final_w), (606.0, 100.0));

        let with_missed = cm_column_slots(100.0, 406.0, 5, Some(px(80.0)), 1.5);
        assert_eq!(with_missed.len(), 5);
        assert_eq!(with_missed[4].final_w, 120.0);
        assert!(cm_column_slots(0.0, 100.0, 0, None, 1.0).is_empty());

        // Adjacent non-missed columns must tile seamlessly without 1-physical-pixel gaps
        // across fractional DPI scales (even when loc_x lands on .5 at sf = 1.5).
        for sf in [1.0, 1.25, 1.5, 2.0] {
            for (left, width, cols, missed) in [
                (100.0, 408.0, 5, Some(px(80.0))),
                (100.0, 406.0, 6, None),
                (101.0, 503.0, 7, Some(px(64.0))),
                (420.0, 514.0, 9, None),
            ] {
                let s = cm_column_slots(left, width, cols, missed, sf);
                for j in 0..cols.saturating_sub(2) {
                    assert_eq!(
                        s[j].final_x + s[j].final_w,
                        s[j + 1].final_x,
                        "gap between col {j} and {} at sf={sf} width={width}",
                        j + 1
                    );
                }
            }
        }
    }

    #[test]
    fn hit_test_handles_cells_gaps_missed_column_and_scale() {
        let row_page = Page::new(10, 4, 4); // rows 4, 5, 6, 7 + FP(10)
        let col_page = Page::new(10, 3, 3); // cols 3, 4, 5 + Missed(10)
        let bounds = Bounds::new(point(px(100.0), px(200.0)), size(px(306.0), px(cm_grid_height(5))));

        for sf in [1.0, 1.25, 1.5, 2.0] {
            // Outside bounds
            assert_eq!(cm_hit_test(bounds, point(px(99.0), px(210.0)), row_page, col_page, None, sf), None);
            // First cell (row 4, col 3)
            assert_eq!(
                cm_hit_test(bounds, point(px(120.0), px(210.0)), row_page, col_page, None, sf),
                Some((4, 3))
            );
            // Row gap between row 0 (0..32) and row 1 (34..66)
            assert_eq!(cm_hit_test(bounds, point(px(120.0), px(233.0)), row_page, col_page, None, sf), None);
            // Extra LAST_ROW_MT gap above FP row
            assert_eq!(
                cm_hit_test(
                    bounds,
                    point(px(120.0), px(200.0 + 4.0 * 34.0 + 3.0)),
                    row_page,
                    col_page,
                    None,
                    sf
                ),
                None
            );
            // FP row + Missed column (10, 10)
            let fp_y = 200.0 + cm_row_top(4, 5) + 10.0;
            assert_eq!(
                cm_hit_test(bounds, point(px(390.0), px(fp_y)), row_page, col_page, None, sf),
                Some((10, 10))
            );
            // Gap before Missed column (6px ML)
            assert_eq!(cm_hit_test(bounds, point(px(328.0), px(210.0)), row_page, col_page, None, sf), None);
            // Explicit missed_w column
            assert_eq!(
                cm_hit_test(bounds, point(px(390.0), px(210.0)), row_page, col_page, Some(px(60.0)), sf),
                Some((4, 10))
            );
        }
    }
}
