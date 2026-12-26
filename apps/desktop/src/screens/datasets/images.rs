//! The image browser: one toolbar (split, class, search, sort, count; Boxes, size, Fit / Fill)
//! and straight under it the virtualised grid of a dataset's images.

use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Bounds, Context, FocusHandle, InteractiveElement, IntoElement, KeyDownEvent, ParentElement,
    Pixels, Point, SharedString, StatefulInteractiveElement, Styled, Window, canvas, div, px, uniform_list,
};

use super::{col, hstack, row, sm, sm_tnum, tip0, w_fix};
use crate::api::{Dataset, ImageInfo, Split, SplitsExt};
use crate::app::{FoloApp, act};
use crate::theme::{radius, size as tsize, theme};
use crate::ui::*;

const GAP: f32 = 8.;
const TILE_SIZES: [f32; 3] = [120., 168., 240.];

/// The focused tile's identity, filtered position, and the layout used to render it.
pub(crate) struct GridFocus {
    dataset: SharedString,
    image_id: SharedString,
    handle: FocusHandle,
    index: usize,
    cols: usize,
    viewport: folo_ui::Size<Pixels>,
    width: Pixels,
}

impl FoloApp {
    pub(super) fn image_browser(
        &mut self,
        ds: &Dataset,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let id = ds.id.clone();
        if self.ds_img_dataset.as_deref() != Some(id.as_str()) {
            self.ds_img_dataset = Some(id.clone());
            self.ds_img_query.clear();
            self.ds_img_search.update(cx, |i, cx| i.set_text("", cx));
            self.ds_img_sort = super::ImageSort::Default;
        }
        let current_query = self.ds_img_search.read(cx).text().to_string();
        if self.ds_img_query != current_query {
            self.ds_img_query = current_query;
            self.ds_scroll_anchor = None;
        }
        let total = self.ready_images(&id).map_or(0, <[ImageInfo]>::len);
        let count = self.filtered_indices(&id).len();
        let splits = [
            (None, "All", ds.splits.total()),
            (Some(Split::Train), "Train", ds.splits.train),
            (Some(Split::Val), "Val", ds.splits.val),
            (Some(Split::Test), "Test", ds.splits.test),
        ];
        let labels: Vec<String> = splits.iter().map(|(_, s, n)| format!("{s}\u{a0}{}", int(*n))).collect();
        let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let usable = if ds.splits.test == 0 { &label_refs[..3] } else { &label_refs[..] };
        let sel = splits.iter().position(|(s, _, _)| *s == self.ds_split).unwrap_or(0);
        let counts = match self.ds_split {
            None => ds.stats.as_ref().map(|s| s.class_counts.clone()).unwrap_or_default(),
            Some(split) => self.split_class_counts(&ds.id, split, ds.classes.len()),
        };
        let mut options: super::SelOpts =
            vec![("All classes".into(), Some(counted(counts.iter().sum(), "box", "boxes").into()))];
        options.extend(
            ds.classes
                .iter()
                .enumerate()
                .map(|(i, n)| (n.clone().into(), Some(int(counts.get(i).copied().unwrap_or(0)).into()))),
        );
        let classes: Vec<Option<u32>> =
            std::iter::once(None).chain((0..ds.classes.len() as u32).map(Some)).collect();
        let current: SharedString =
            self.class_filter(&id).map_or("All classes".into(), |c| ds.classes[c as usize].clone().into());
        let narrow = window.viewport_size().width < px(1120.);
        let picker = w_fix(if narrow { 104. } else { 116. })
            .id("ds-class-pick")
            .tooltip(tip0("Show only images with a box of this class"))
            .child(self.kit(window, cx).compact_select(
                "ds-class",
                current,
                options,
                self.ds_class.as_ref().filter(|(of, _)| *of == id).map_or(0, |(_, c)| *c as usize + 1),
                &classes,
                {
                    let id = id.clone();
                    move |this, i, cx| {
                        match i.checked_sub(1) {
                            Some(c) => {
                                this.clear_empty_for(&id);
                                this.ds_class = Some((id.clone(), c as u32));
                            }
                            None => this.clear_class_for(&id),
                        }
                        this.reset_grid_scroll();
                        cx.notify();
                    }
                },
            ));
        let (total, of_word) = match self.ds_split {
            Some(Split::Train) => (ds.splits.train as usize, "train image"),
            Some(Split::Val) => (ds.splits.val as usize, "val image"),
            Some(Split::Test) => (ds.splits.test as usize, "test image"),
            None => (total, "image"),
        };
        let of = |n: usize| if n == 1 { of_word.to_string() } else { format!("{of_word}s") };
        let (loading, more, failed_page) = (
            self.store.images.get(&id).is_none_or(|l| l.is_loading()),
            self.images_pending(&id),
            self.failed_image_page(&id).cloned(),
        );
        let count_label = if loading {
            let n = if self.ds_split.is_none() { ds.splits.total() } else { total as u64 };
            Some(format!("Loading {} {}…", int(n), of(n as usize)))
        } else if more || failed_page.is_some() {
            let loaded = self.ready_images(&id).map_or(0, <[ImageInfo]>::len);
            let all = ds.splits.total();
            let noun = if all == 1 { "image" } else { "images" };
            Some(if more {
                format!("Loading… {} of {} {noun}", int(loaded as u64), int(all))
            } else {
                format!("{} of {} {noun} loaded", int(loaded as u64), int(all))
            })
        } else {
            (count != total).then(|| format!("{} of {} {}", int(count as u64), int(total as u64), of(total)))
        };
        let failed_banner = if let Some(failed) = failed_page.as_ref() {
            self.passing_stop("ds-page-retry", true, cx);
            let retry_id = id.clone();
            let msg = format!(
                "Couldn't load remaining images from offset {}: {}",
                int(failed.offset as u64),
                failed.error.message
            );
            let retry = self
                .kit(window, cx)
                .retry("ds-page-retry", move |this, _, cx| this.retry_failed_image_page(&retry_id, cx));
            Some(
                hstack(10.)
                    .mb(px(12.))
                    .pad_xy(12., 8.)
                    .surface_box(t.warning_muted, crate::theme::alpha(t.warning_solid, 0.35), radius::MD)
                    .child(icon("icons/circle-alert.svg", 14., t.warning_text))
                    .child(
                        div()
                            .id("ds-page-error")
                            .grow()
                            .tooltip(tip0(msg.clone()))
                            .child(sm(t.warning_text, msg).ellipsis()),
                    )
                    .child(retry)
                    .into_any_element(),
            )
        } else {
            self.passing_stop("ds-page-retry", false, cx).map(|fh| div().track_focus(&fh).into_any_element())
        };
        let img_search = self.search_field(
            "ds-img-search",
            self.ds_img_search.clone(),
            if narrow { 104. } else { 112. },
            window,
            cx,
        );
        let active_sort = self.img_sort(&id);
        let sort_opts: super::SelOpts =
            super::ImageSort::ALL.iter().map(|s| (s.label().into(), None)).collect();
        let sort_sel = super::ImageSort::ALL.iter().position(|s| *s == active_sort).unwrap_or(0);
        let filters_active = self.dataset_image_filters_active(&id);
        let reset_stop = self.passing_stop("ds-img-reset", filters_active, cx);
        let sort_ds = id.clone();
        let img_sort = hstack(0.)
            .flex_none()
            .child(fixed_cell(
                118.,
                self.kit(window, cx).compact_select(
                    "ds-img-sort",
                    active_sort.label().into(),
                    sort_opts,
                    sort_sel,
                    &[],
                    move |this, i, cx| {
                        this.ds_img_dataset = Some(sort_ds.clone());
                        this.ds_img_sort = super::ImageSort::ALL[i];
                        this.reset_grid_scroll();
                        cx.notify();
                    },
                ),
            ))
            .when(!filters_active, |d| d.children(reset_stop.map(|fh| div().track_focus(&fh))));
        let (empty_only, boxes_on, size_at, ds_fill) = (
            self.empty_only(&id),
            self.ds_boxes,
            TILE_SIZES.iter().position(|&w| w >= self.ds_tile).unwrap_or(1),
            self.ds_fill,
        );
        let (seg, empty_chip, reset_btn, boxes_switch, size_seg, fit_seg) = {
            let mut ui = self.kit(window, cx);
            let seg = ui.seg("ds-split", usable, sel, move |this, i, _| {
                this.ds_split = splits[i].0;
                this.reset_grid_scroll();
            });
            let empty_chip = empty_only.then(|| {
                ui.toggle_chip("ds-empty-chip", "Empty images ×", true, |this, w, cx| {
                    this.ds_empty_of = None;
                    this.ds_hover_tile = None;
                    this.ds_scroll_anchor = None;
                    let fh = this.fh("ds-class", cx);
                    w.focus(&fh);
                    cx.notify();
                })
            });
            let reset_btn = filters_active.then(|| {
                let reset_id = id.clone();
                ui.plain("ds-img-reset", "Reset", move |this, _, cx| {
                    this.reset_dataset_image_filters(&reset_id, cx)
                })
                .tooltip(tip0("Reset split, class, search and sort"))
                .into_any_element()
            });
            let boxes_switch = ui.switch("ds-boxes", boxes_on, |this, _, cx| {
                this.ds_boxes = !this.ds_boxes;
                cx.notify();
            });
            let size_seg = ui
                .seg("ds-size", &["S", "M", "L"], size_at, |this, i, cx| {
                    this.ds_tile = TILE_SIZES[i.min(2)];
                    this.ds_hover_tile = None;
                    cx.notify();
                })
                .tooltip(tip0("Thumbnail size"));
            let fit_seg = ui.seg("ds-fit", &["Fit", "Fill"], usize::from(ds_fill), |this, i, cx| {
                this.ds_fill = i == 1;
                cx.notify();
            });
            (seg, empty_chip, reset_btn, boxes_switch, size_seg, fit_seg)
        };
        let toolbar = div()
            .min_h(px(tsize::CONTROL_LG))
            .mb(px(12.))
            .wrap_gaps(6., 8.)
            .child(seg)
            .child_if(!empty_only, || picker)
            .children(empty_chip)
            .pair(img_search, img_sort)
            .children(reset_btn)
            .child_some(count_label, |l| {
                div()
                    .id("ds-count")
                    .min_w_0()
                    .tooltip(tip0(l.clone()))
                    .child(sm_tnum(t.text_tertiary, l).nw().ellipsis())
            })
            .child(
                hstack(6.)
                    .ml_auto()
                    .flex_none()
                    .child(hstack(6.).flex_none().pair(sm(t.text_secondary, "Boxes"), boxes_switch))
                    .child(size_seg)
                    .child(fit_seg),
            );
        let body = if loading || (more && count == 0) {
            div().flex_1().child(skeleton(&t, "grid")).into_any_element()
        } else if count == 0 {
            if !more
                && failed_page.is_none()
                && self.ds_scroll_anchor.as_ref().is_some_and(|a| a.dataset == id)
                && let Some(prev) = self.ds_scroll_anchor.take().and_then(|a| a.focus_from)
                && !self.any_overlay()
                && prev.is_focused(window)
            {
                self.verify_focus = None;
                window.focus(&self.root_focus);
            }
            let (ic, title, body, show_reset) = if ds.splits.total() == 0 {
                let broken = ds.stats.as_ref().is_some_and(|s| s.broken_labels > 0);
                (
                    "icons/image.svg",
                    "No usable images",
                    if broken {
                        "FOLO found no image it can read with its labels here. Broken labels above says what's wrong."
                    } else {
                        "FOLO found no image in this dataset's splits."
                    },
                    false,
                )
            } else {
                (
                    "icons/list-filter.svg",
                    "No images match",
                    "Try another split, class, or filename search.",
                    true,
                )
            };
            let empty_reset = show_reset.then(|| {
                let reset_id = id.clone();
                self.kit(window, cx).plain("ds-img-empty-reset", "Reset filters", move |this, w, cx| {
                    this.reset_dataset_image_filters(&reset_id, cx);
                    w.focus(&folo_ui::Focusable::focus_handle(this.ds_img_search.read(cx), cx));
                })
            });
            panel(&t)
                .flex_1()
                .center()
                .child(empty_state(&t, ic, title, body, Tone::Neutral).children(empty_reset))
                .into_any_element()
        } else {
            let cols = self.grid_cols();
            let width = f32::from(self.grid_width.get());
            let rows = count.div_ceil(cols);
            let cell_w = (width - GAP * (cols as f32 - 1.)) / cols as f32;
            let row_h = cell_w * 0.75 + GAP + 1.;
            self.try_restore_dataset_scroll_anchor(&id, cols, row_h, more, failed_page.is_some(), window, cx);
            let width_cell = self.grid_width.clone();
            let ds_id: SharedString = id.into();
            let class_names: Arc<[SharedString]> =
                ds.classes.iter().cloned().map(SharedString::from).collect();
            let fit = if self.ds_fill { crate::viz::Fit::Cover } else { crate::viz::Fit::Contain };
            let previous = self.grid_focus.take();
            // The viewport changes first, then the measured grid width reflows the rows.
            // Reveal on both passes (even after pointer interactions clear `self.kb`),
            // leaving wheel scrolling and explicit scroll requests alone.
            if let Some(prev) = &previous
                && prev.dataset == ds_id
                && (prev.viewport != window.viewport_size() || prev.width != self.grid_width.get())
                && prev.handle.is_focused(window)
                && window.is_focus_mounted(&prev.handle)
                && self.ds_scroll_anchor.is_none()
                && self.grid_scroll.0.borrow().deferred_scroll_to_item.is_none()
                && self
                    .filtered_image(&ds_id, prev.index)
                    .is_some_and(|image| prev.image_id.as_ref() == image.id.as_str())
            {
                let row = prev.index / cols;
                let strategy = if cols != prev.cols {
                    folo_ui::ScrollStrategy::Center
                } else {
                    let scroll_top = f32::from(-self.grid_scroll.0.borrow().base_handle.offset().y).max(0.);
                    if (row as f32) * row_h < scroll_top {
                        folo_ui::ScrollStrategy::Top
                    } else {
                        folo_ui::ScrollStrategy::Bottom
                    }
                };
                self.grid_scroll.scroll_to_item(row, strategy);
            }
            if self.kb
                && (previous.as_ref().is_some_and(|p| p.handle.is_focused(window))
                    || self
                        .focus
                        .borrow()
                        .iter()
                        .any(|(k, f)| k.starts_with("tile-") && f.is_focused(window)))
            {
                self.hint_keys("Arrows move between images · Enter opens one in the inspector");
            }
            let wheel_ds = ds_id.clone();
            let grid = uniform_list(
                "ds-grid",
                rows,
                cx.processor(move |this, range: std::ops::Range<usize>, window, cx| {
                    let (t, app, mouse_pos) = (theme(cx), cx.entity().downgrade(), window.mouse_position());
                    let (grid_bounds, scroll_y, item_h) = scroll_viewport(&this.grid_scroll, row_h, false);
                    let first = range.start * cols;
                    let visible: Vec<Option<(usize, ImageInfo)>> = {
                        let (indices, all_images) =
                            (this.filtered_indices(&ds_id), this.ready_images(&ds_id));
                        (first..range.end * cols)
                            .map(|i| {
                                let raw = *indices.get(i)?;
                                Some((raw, all_images?.get(raw)?.clone()))
                            })
                            .collect()
                    };
                    let mut out = Vec::with_capacity(range.len());
                    for r in range {
                        let mut line = row(GAP).h(px(row_h)).pb(px(GAP));
                        for c in 0..cols {
                            let idx = r * cols + c;
                            let Some((raw_idx, meta)) = visible.get(idx - first).and_then(|m| m.as_ref())
                            else {
                                line = line.child(w_fix(cell_w));
                                continue;
                            };
                            let raw_idx = *raw_idx;
                            let key = format!("tile-{}", meta.id);
                            let img_id = SharedString::from(meta.id.clone());
                            let handle = this.fh(key.clone(), cx);
                            let focused = handle.is_focused(window);
                            if focused {
                                this.grid_focus = Some(GridFocus {
                                    dataset: ds_id.clone(),
                                    image_id: img_id.clone(),
                                    handle,
                                    index: idx,
                                    cols,
                                    viewport: window.viewport_size(),
                                    width: px(width),
                                });
                            }
                            let hovered = is_hovered_tile(this.ds_hover_tile.as_deref(), &ds_id, &meta.id)
                                && tile_contains_point(
                                    grid_bounds,
                                    scroll_y,
                                    idx,
                                    cols,
                                    cell_w,
                                    item_h,
                                    mouse_pos,
                                );
                            let reveal = focused || hovered;
                            let tile_el = this.tile_with_classes(
                                &ds_id,
                                meta,
                                Some(&class_names),
                                this.ds_boxes,
                                true,
                                fit,
                                reveal,
                                cx,
                            );
                            let dsid = ds_id.clone();
                            let el = w_fix(cell_w)
                                .id(SharedString::from(key.clone()))
                                .tooltip({
                                    let (app, ds_id, img_id, class_names) =
                                        (app.clone(), ds_id.clone(), img_id.clone(), class_names.clone());
                                    move |w, cx| {
                                        let txt: SharedString = app
                                            .upgrade()
                                            .and_then(|e| {
                                                let imgs = e.read(cx).ready_images(&ds_id)?;
                                                let m = imgs
                                                    .get(raw_idx)
                                                    .filter(|m| m.id == img_id.as_ref())
                                                    .or_else(|| {
                                                        imgs.iter().find(|m| m.id == img_id.as_ref())
                                                    })?;
                                                Some(tile_tip(m, &class_names).into())
                                            })
                                            .unwrap_or_default();
                                        crate::controls::tip(txt, Some("Enter opens"))(w, cx)
                                    }
                                })
                                .child_if(focused && this.kb && !this.pointer_moved, || {
                                    crate::controls::focus_tip(&t, tile_tip(meta, &class_names), row_h - GAP)
                                })
                                .h_full()
                                .rounded(px(radius::MD))
                                .cursor_pointer()
                                .border_1()
                                .border_color(folo_ui::transparent_black())
                                .hover(|s| s.border_color(t.line_strong))
                                .active(|s| s.border_color(t.text_tertiary))
                                .on_hover({
                                    let (ds_id, mid) = (ds_id.clone(), img_id);
                                    cx.listener(move |this, h: &bool, _, cx| {
                                        if *h {
                                            this.ds_hover_tile = Some(format!("{ds_id}\0{idx}\0{mid}"));
                                            cx.notify();
                                        } else if is_hovered_tile(this.ds_hover_tile.as_deref(), &ds_id, &mid)
                                        {
                                            this.ds_hover_tile = None;
                                            cx.notify();
                                        }
                                    })
                                })
                                .child(
                                    div()
                                        .absolute()
                                        .inset_0()
                                        .rounded(px(radius::MD))
                                        .overflow_hidden()
                                        .bg(if this.ds_fill {
                                            t.bg_inset
                                        } else {
                                            crate::theme::over(t.bg_panel, t.bg_active)
                                        })
                                        .child(tile_el)
                                        .child_if(reveal, || tile_overlay(meta, &class_names)),
                                )
                                .on_key_down({
                                    let nav_ds = ds_id.clone();
                                    cx.listener(move |this, ev: &KeyDownEvent, w, cx| {
                                        let m = &ev.keystroke.modifiers;
                                        if m.control || m.alt || m.platform || m.shift {
                                            return;
                                        }
                                        let target = match ev.keystroke.key.as_str() {
                                            "left" => idx.checked_sub(1),
                                            "right" => Some(idx + 1),
                                            "up" => idx.checked_sub(cols),
                                            "down" => Some(idx + cols),
                                            "home" if idx > 0 => Some(0),
                                            "end" if idx + 1 < count => Some(count - 1),
                                            _ => return,
                                        };
                                        cx.stop_propagation();
                                        let Some(j) = target.filter(|&j| j < count) else { return };
                                        let Some(next) =
                                            this.filtered_image(&nav_ds, j).map(|m| m.id.clone())
                                        else {
                                            return;
                                        };
                                        this.ds_scroll_anchor = None;
                                        let strat = if j < idx {
                                            folo_ui::ScrollStrategy::Top
                                        } else {
                                            folo_ui::ScrollStrategy::Bottom
                                        };
                                        this.grid_scroll.scroll_to_item(j / cols, strat);
                                        this.kb = true;
                                        let fh = this.fh(format!("tile-{next}"), cx);
                                        w.focus(&fh);
                                        cx.notify();
                                    })
                                });
                            line = line.child(this.bind(
                                el,
                                &key,
                                radius::MD,
                                window,
                                cx,
                                act(move |this, w, cx| this.open_inspector(dsid.to_string(), idx, w, cx)),
                            ));
                        }
                        out.push(line.into_any_element());
                    }
                    out
                }),
            )
            .track_scroll(self.grid_scroll.clone())
            .on_scroll_wheel(cx.listener(move |this, _, _, cx| {
                this.ds_scroll_anchor = None;
                if this.close_menus() {
                    cx.notify();
                }
                let Some(hovered) = this.ds_hover_tile.as_deref() else { return };
                let Some((_, cached_idx, hover_img)) =
                    parse_hover_tile(hovered).filter(|(h, _, _)| *h == wheel_ds.as_ref())
                else {
                    this.ds_hover_tile = None;
                    cx.notify();
                    return;
                };
                let (grid_bounds, new_y, item_h) = scroll_viewport(&this.grid_scroll, row_h, true);
                let stays_mounted = {
                    let indices = this.filtered_indices(&wheel_ds);
                    this.ready_images(&wheel_ds)
                        .and_then(|imgs| {
                            indices
                                .get(cached_idx)
                                .filter(|&&raw| imgs.get(raw).is_some_and(|m| m.id == hover_img))
                                .map(|_| cached_idx)
                                .or_else(|| {
                                    indices
                                        .iter()
                                        .position(|&raw| imgs.get(raw).is_some_and(|m| m.id == hover_img))
                                })
                        })
                        .is_some_and(|idx| row_in_viewport(grid_bounds, new_y, idx / cols, item_h))
                };
                if !stays_mounted {
                    this.ds_hover_tile = None;
                }
                cx.notify();
            }))
            .flex_1();
            col()
                .relative()
                .flex_1()
                .min_h_0()
                .child(
                    canvas(
                        move |b, window, _| {
                            if b.size.width > px(0.)
                                && (f32::from(width_cell.get()) - f32::from(b.size.width)).abs() > 0.5
                            {
                                width_cell.set(b.size.width);
                                window.request_animation_frame();
                            }
                        },
                        |_, _, _, _| {},
                    )
                    .absolute()
                    .top_0()
                    .left_0()
                    .right_0()
                    .h(px(1.)),
                )
                .child(grid)
                .into_any_element()
        };
        col().flex_1().min_h_0().child(toolbar).children(failed_banner).child(body).into_any_element()
    }

    pub(crate) fn grid_cols(&self) -> usize {
        (((f32::from(self.grid_width.get()) + GAP) / (self.ds_tile + GAP)).floor() as usize).max(1)
    }
}

fn scroll_viewport(
    handle: &folo_ui::UniformListScrollHandle,
    row_h: f32,
    clamp: bool,
) -> (Bounds<Pixels>, Pixels, Pixels) {
    let s = handle.0.borrow();
    let h = &s.base_handle;
    let y = if clamp { h.offset().y.clamp(-h.max_offset().height, px(0.)) } else { h.offset().y };
    (h.bounds(), y, s.last_item_height.unwrap_or(px(row_h)))
}

fn tile_overlay(meta: &ImageInfo, class_names: &[SharedString]) -> folo_ui::Div {
    hstack(8.)
        .absolute()
        .bottom_0()
        .left_0()
        .right_0()
        .h(px(28.))
        .px(px(8.))
        .justify_between()
        .bg(folo_ui::linear_gradient(
            180.,
            folo_ui::linear_color_stop(folo_ui::hsla(0., 0., 0., 0.), 0.),
            folo_ui::linear_color_stop(folo_ui::hsla(0., 0., 0., 0.7), 1.),
        ))
        .pair(
            sm(folo_ui::white(), file_name(&meta.file).to_string()).mono().min_w_0().ellipsis(),
            sm_tnum(folo_ui::hsla(0., 0., 1., 0.75), tile_caption(meta, class_names)).ellipsis(),
        )
}

fn tile_class_counts(meta: &ImageInfo) -> Vec<(u32, usize)> {
    let mut counts: Vec<(u32, usize)> = Vec::new();
    for b in &meta.boxes {
        match counts.iter_mut().find(|(c, _)| *c == b.class) {
            Some((_, k)) => *k += 1,
            None => counts.push((b.class, 1)),
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    counts
}

fn format_tile_counts(meta: &ImageInfo, class_names: &[SharedString], cap: Option<usize>) -> String {
    let counts = tile_class_counts(meta);
    if counts.is_empty() {
        return "no boxes".into();
    }
    let take = cap.unwrap_or(counts.len());
    let mut parts: Vec<String> = counts
        .iter()
        .take(take)
        .map(|&(c, k)| match class_names.get(c as usize) {
            Some(name) => format!("{k} {name}"),
            None => format!("{k} class {c}"),
        })
        .collect();
    let rest: usize = counts.iter().skip(take).map(|(_, k)| k).sum();
    if rest > 0 {
        parts.push(format!("+{rest}"));
    }
    parts.join(" · ")
}

fn tile_caption(meta: &ImageInfo, class_names: &[SharedString]) -> String {
    format_tile_counts(meta, class_names, Some(2))
}

fn tile_tip(meta: &ImageInfo, class_names: &[SharedString]) -> String {
    format!("{} · {}", file_name(&meta.file), format_tile_counts(meta, class_names, None))
}

fn parse_hover_tile(value: &str) -> Option<(&str, usize, &str)> {
    let (ds_id, rest) = value.split_once('\0')?;
    let (idx, img_id) = rest.split_once('\0')?;
    Some((ds_id, idx.parse().ok()?, img_id))
}

fn is_hovered_tile(hover: Option<&str>, ds_id: &str, img_id: &str) -> bool {
    hover.and_then(parse_hover_tile).is_some_and(|(h_ds, _, h_id)| h_ds == ds_id && h_id == img_id)
}

fn row_in_viewport(grid_bounds: Bounds<Pixels>, scroll_y: Pixels, row: usize, item_h: Pixels) -> bool {
    if grid_bounds.is_empty() || item_h <= px(0.) {
        return false;
    }
    let first = (-scroll_y / item_h).floor().max(0.) as usize;
    let last = ((-scroll_y + grid_bounds.size.height) / item_h).ceil().max(0.) as usize;
    (first..last).contains(&row)
}

fn tile_contains_point(
    grid_bounds: Bounds<Pixels>,
    scroll_y: Pixels,
    idx: usize,
    cols: usize,
    cell_w: f32,
    item_h: Pixels,
    pos: Point<Pixels>,
) -> bool {
    if cols == 0 || grid_bounds.is_empty() || item_h <= px(0.) || !grid_bounds.contains(&pos) {
        return false;
    }
    let (r, c) = (idx / cols, idx % cols);
    let tile_h = (item_h - px(GAP)).max(px(0.));
    Bounds::new(
        folo_ui::point(
            grid_bounds.origin.x + px(c as f32 * (cell_w + GAP)),
            grid_bounds.origin.y + scroll_y + item_h * r as f32,
        ),
        folo_ui::size(px(cell_w), tile_h),
    )
    .contains(&pos)
}

pub(crate) fn file_name(file: &str) -> &str {
    file.rsplit(['/', '\\']).find(|s| !s.is_empty()).unwrap_or(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::BBox;

    #[test]
    fn tile_captions_hit_testing_and_deep_scroll_geometry() {
        for (p, want) in [
            ("images/train/000000014007.jpg", "000000014007.jpg"),
            (r"images\val\a b.png", "a b.png"),
            ("", ""),
        ] {
            assert_eq!(file_name(p), want);
        }
        let names: Vec<SharedString> = vec!["circle".into(), "square".into(), "triangle".into()];
        let mk = |file: &str, cls: &[u32]| ImageInfo {
            id: "0".into(),
            file: file.into(),
            split: Split::Train,
            width: 640,
            height: 480,
            boxes: cls.iter().map(|&c| BBox { class: c, x1: 0., y1: 0., x2: 10., y2: 10. }).collect(),
        };
        for (file, cls, cap, tip_want) in [
            ("images/train/empty.jpg", &[][..], "no boxes", "empty.jpg · no boxes"),
            (
                "images/train/two.jpg",
                &[2, 0, 2][..],
                "2 triangle · 1 circle",
                "two.jpg · 2 triangle · 1 circle",
            ),
            (
                "images/val/mix.jpg",
                &[2, 1, 1, 0, 5][..],
                "2 square · 1 circle · +2",
                "mix.jpg · 2 square · 1 circle · 1 triangle · 1 class 5",
            ),
        ] {
            let im = mk(file, cls);
            assert_eq!((tile_caption(&im, &names), tile_tip(&im, &names)), (cap.into(), tip_want.into()));
        }

        let grid = Bounds::new(folo_ui::point(px(20.), px(100.)), folo_ui::size(px(400.), px(300.)));
        let (cols, cell_w, item_h, cursor) = (2, 196., px(156.), folo_ui::point(px(100.), px(180.)));
        assert!(tile_contains_point(grid, px(0.), 0, cols, cell_w, item_h, cursor));
        assert!(tile_contains_point(grid, px(-30.), 0, cols, cell_w, item_h, cursor));
        assert!(!tile_contains_point(grid, px(-100.), 0, cols, cell_w, item_h, cursor));
        assert!(row_in_viewport(grid, px(-100.), 0, item_h) && !row_in_viewport(grid, px(-200.), 0, item_h));
        assert!(!tile_contains_point(
            grid,
            px(-30.),
            0,
            cols,
            cell_w,
            item_h,
            folo_ui::point(px(100.), px(80.))
        ));

        let deep = Bounds::new(folo_ui::point(px(20.), px(100.)), folo_ui::size(px(1000.), px(400.)));
        let (row, idx, h) = (750, 750 * 5 + 2, px(154.));
        assert!(tile_contains_point(
            deep,
            -(h * row as f32),
            idx,
            5,
            193.6,
            h,
            folo_ui::point(px(20. + 2. * (193.6 + GAP) + 50.), px(150.))
        ));
        assert!(row_in_viewport(deep, -(h * row as f32), row, h));
        assert_eq!(parse_hover_tile(&format!("ds1\0{idx}\0img-42")), Some(("ds1", idx, "img-42")));
    }
}
