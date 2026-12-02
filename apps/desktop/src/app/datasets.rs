//! Dataset record loading, label-issue counts, card previews, and paged image-list fetching with
//! bounded automatic retries for transient failures and on-demand Retry for persistent page errors.

use std::time::Duration;

use folo_ui::Context;

use crate::api::*;
use crate::store::*;

use super::connection::drop_textures;
use super::lists::{List, dataset_summary_changed};
use super::{DsTab, FoloApp, Route};

pub(crate) const IMAGE_PAGE: u32 = 10_000;
const IMAGE_PAGE_RETRY: Duration = Duration::from_secs(3);
pub(crate) const IMAGE_PAGE_MAX_RETRIES: u8 = 3;
pub(crate) const PREVIEW_PAGE: u32 = 32;

/// Later image page failure stored alongside loaded pages to surface an inline Retry action.
#[derive(Clone, Debug)]
pub struct FailedImagePage {
    pub offset: u32,
    pub error: ApiError,
}

/// Grid scroll anchor saved across external revision refreshes and restored when its batch arrives.
#[derive(Clone, Debug)]
pub struct DatasetScrollAnchor {
    pub dataset: String,
    pub file: String,
    pub split: Split,
    pub fallback_row: usize,
    pub intra_row: f32,
    pub strategy: Option<folo_ui::ScrollStrategy>,
    pub pending_recheck: bool,
    pub focus_from: Option<folo_ui::FocusHandle>,
}

/// Whether a failed image-list page is likely transient and worth bounded automatic backoff.
pub(crate) fn is_transient_page_error(error: &ApiError) -> bool {
    if (error.code == "server_unreachable" && !error.is_bad_address()) || error.code == "timeout" {
        return true;
    }
    let status = error.status.or_else(|| {
        (error.code == "http_error")
            .then(|| {
                error.message.strip_prefix("folo serve answered HTTP ").and_then(|s| s.parse::<u16>().ok())
            })
            .flatten()
    });
    matches!(status, Some(408 | 429 | 502 | 503 | 504))
}

fn is_dataset_error(e: &ApiError) -> bool {
    e.code == "dataset_not_found" || crate::screens::dataset_problem(e).is_some()
}

impl FoloApp {
    fn clear_pending_scroll_anchor(&mut self, id: &str, check_recheck: bool) {
        if (!check_recheck || !self.ds_recheck.contains(id))
            && self.ds_scroll_anchor.as_ref().is_some_and(|a| a.dataset == id && a.pending_recheck)
        {
            self.ds_scroll_anchor = None;
        }
    }

    fn clear_scroll_anchor_for(&mut self, id: &str) {
        if self.ds_scroll_anchor.as_ref().is_some_and(|a| a.dataset == id) {
            self.ds_scroll_anchor = None;
        }
    }

    fn is_images_aligned(&self, id: &str, offset: u32) -> bool {
        self.store.images.get(id).and_then(|l| l.ready()).is_some_and(|l| l.len() == offset as usize)
    }

    fn is_detail_superseded_by_list(&self, id: &str, order: u64, fresh: &Dataset) -> bool {
        order < self.list_tickets.list_installed(List::Datasets)
            && self.store.dataset_summary(id).is_some_and(|s| dataset_summary_changed(s, fresh))
    }

    fn install_dataset_detail(&mut self, id: String, order: u64, d: Dataset) {
        self.list_tickets.note_detail(&id, order);
        self.sync_dataset_summary(&d);
        self.store.dataset.insert(id, Load::Ready(d));
    }

    fn apply_grid_scroll(
        &self,
        row: usize,
        intra_row: f32,
        row_h: f32,
        strategy: Option<folo_ui::ScrollStrategy>,
    ) -> f32 {
        if let Some(strategy) = strategy {
            self.grid_scroll.scroll_to_item(row, strategy);
            (row + 1) as f32 * row_h
        } else {
            let target_y = row as f32 * row_h + intra_row.min((row_h - 1.).max(0.));
            let mut scroll = self.grid_scroll.0.borrow_mut();
            scroll.deferred_scroll_to_item = None;
            scroll.base_handle.set_offset(folo_ui::point(folo_ui::px(0.), -folo_ui::px(target_y)));
            target_y
        }
    }

    /// Ensures dataset `d`'s detail record and card preview images are loaded.
    pub fn ensure_dataset_card(&mut self, d: &Dataset, cx: &mut Context<Self>) {
        self.ensure_dataset_record(&d.id, cx);
        if self.store.images.contains_key(&d.id)
            || self.store.previews.get(&d.id).is_some_and(|l| !l.needs_fetch())
        {
            return;
        }
        self.store.previews.insert(d.id.clone(), Load::Loading);
        self.images_seq += 1;
        let ticket = self.images_seq;
        self.preview_reads.insert(d.id.clone(), ticket);
        let (a, b) = (d.id.clone(), d.id.clone());
        self.fetch(
            cx,
            move |api| {
                api.images(&a, &ImageQuery { limit: PREVIEW_PAGE, ..Default::default() }).map(|p| p.images)
            },
            move |this, r, _| {
                if this.preview_reads.get(&b) != Some(&ticket) {
                    return;
                }
                this.preview_reads.remove(&b);
                if this.store.previews.get(&b).is_some_and(|l| l.is_loading()) {
                    this.store.previews.insert(b, r.into());
                }
            },
        );
    }

    /// Returns up to `n` preview images for dataset `id`, prioritizing images with boxes.
    pub fn card_images(&self, id: &str, n: usize) -> Vec<ImageInfo> {
        let Some(v) = self
            .store
            .images
            .get(id)
            .and_then(|l| l.ready())
            .or_else(|| self.store.previews.get(id).and_then(|l| l.ready()))
        else {
            return Vec::new();
        };
        v.iter()
            .filter(|m| !m.boxes.is_empty())
            .chain(v.iter().filter(|m| m.boxes.is_empty()))
            .take(n)
            .cloned()
            .collect()
    }

    /// Fetches label-issue counts for dataset `id` once, dropping stale results if files changed.
    pub fn ensure_issues(&mut self, id: &str, cx: &mut Context<Self>) {
        if !self.store.issues.get(id).is_none_or(|l| l.needs_fetch()) {
            return;
        }
        self.store.issues.insert(id.to_string(), Load::Loading);
        self.issue_read_seq += 1;
        let ticket = self.issue_read_seq;
        self.issue_reads.insert(id.to_string(), ticket);
        let (a, b) = (id.to_string(), id.to_string());
        self.fetch(
            cx,
            move |api| api.dataset_issues(&a).map(|p| p.counts),
            move |this, r, _| {
                if this.issue_reads.get(&b) == Some(&ticket) {
                    this.issue_reads.remove(&b);
                    this.store.issues.insert(b, r.into());
                }
            },
        );
    }

    /// Ensures dataset `id`'s detail record and paged image list are loaded.
    pub fn ensure_dataset(&mut self, id: &str, cx: &mut Context<Self>) {
        self.ensure_dataset_record(id, cx);
        if self.store.images.get(id).is_none_or(|l| l.needs_fetch()) {
            self.failed_pages.remove(id);
            self.store.images.insert(id.to_string(), Load::Loading);
            self.images_seq += 1;
            self.images_more.insert(id.to_string(), self.images_seq);
            self.load_images_from(id.to_string(), self.images_seq, 0, 0, cx);
        }
    }

    fn fetch_dataset_record(&mut self, id: &str, in_place: bool, cx: &mut Context<Self>) {
        if !in_place {
            self.store.dataset.insert(id.to_string(), Load::Loading);
        }
        self.ds_read_seq += 1;
        let ticket = self.ds_read_seq;
        self.ds_reads.insert(id.to_string(), ticket);
        let order = self.list_tickets.start_detail(id);
        let (a, b) = (id.to_string(), id.to_string());
        self.fetch(
            cx,
            move |api| api.dataset(&a),
            move |this, r, cx| {
                this.list_tickets.finish_detail(&b, Some(order));
                if this.ds_reads.get(&b) != Some(&ticket) {
                    return;
                }
                this.ds_reads.remove(&b);
                if in_place && this.store.dataset.get(&b).is_none_or(|l| l.is_loading()) {
                    return;
                }
                if order < this.list_tickets.detail_ticket(&b) {
                    return this.clear_pending_scroll_anchor(&b, true);
                }
                match r {
                    Ok(d) => {
                        if this.is_detail_superseded_by_list(&b, order, &d) {
                            if in_place {
                                this.ds_recheck.insert(b);
                            } else {
                                this.store.dataset.remove(&b);
                                this.invalidate_or_recheck_dataset(&b, false, cx);
                            }
                            return;
                        }
                        if in_place {
                            let deferred =
                                this.failed_pages.get(&b).is_some_and(|f| f.error.code == "dataset_changed");
                            if this.store.dataset.get(&b).and_then(|l| l.ready()) != Some(&d) {
                                if this.inspecting(&b) {
                                    this.ds_recheck.insert(b);
                                    return;
                                }
                                this.forget_dataset_contents(&b, cx);
                            } else if deferred && !this.inspecting(&b) {
                                this.retry_failed_image_page(&b, cx);
                            } else {
                                this.clear_pending_scroll_anchor(&b, false);
                            }
                        } else {
                            this.clear_pending_scroll_anchor(&b, true);
                        }
                        this.install_dataset_detail(b, order, d);
                    }
                    Err(e) if is_dataset_error(&e) => {
                        if in_place {
                            if this.inspecting(&b) {
                                this.ds_recheck.insert(b);
                                return;
                            }
                            this.clear_scroll_anchor_for(&b);
                        } else {
                            this.clear_pending_scroll_anchor(&b, true);
                        }
                        this.list_tickets.note_detail(&b, order);
                        this.store.dataset.insert(b, Load::Failed(e));
                    }
                    Err(e) => {
                        this.clear_pending_scroll_anchor(&b, !in_place);
                        if !in_place {
                            this.store.dataset.insert(b, Load::Failed(e));
                        }
                    }
                }
            },
        );
    }

    /// Ensures dataset `id`'s detail record is loaded and handles deferred in-place rechecks.
    pub(crate) fn ensure_dataset_record(&mut self, id: &str, cx: &mut Context<Self>) {
        if matches!(self.store.dataset.get(id), Some(Load::Failed(e)) if e.code == "dataset_not_found")
            && self.store.dataset_summary(id).is_some()
        {
            self.store.dataset.remove(id);
            if self.store.images.get(id).is_some_and(|l| l.error().is_some()) {
                self.store.images.remove(id);
            }
            self.failed_pages.remove(id);
            if self.store.previews.get(id).is_some_and(|l| l.error().is_some()) {
                self.store.previews.remove(id);
            }
        }
        if !self.inspecting(id) && self.ds_recheck.contains(id) {
            if !self.store.dataset.contains_key(id) {
                self.ds_recheck.remove(id);
                self.forget_dataset_contents(id, cx);
            } else if self.store.dataset.get(id).is_some_and(|l| !l.is_loading()) {
                self.ds_recheck.remove(id);
                self.fetch_dataset_record(id, true, cx);
            }
        }
        if self.store.dataset.get(id).is_none_or(|l| l.needs_fetch())
            && !(self.inspecting(id) && self.ds_recheck.contains(id))
        {
            self.fetch_dataset_record(id, false, cx);
        }
    }

    fn cached_revisioned_dataset(&self, id: &str) -> Option<Dataset> {
        self.store.dataset.get(id).and_then(|l| l.ready()).filter(|c| c.revision.is_some()).cloned()
    }

    /// Drops cached images, previews, issues, decoded textures, and filters for dataset `id`.
    pub(crate) fn forget_dataset_contents(&mut self, id: &str, cx: &mut Context<Self>) {
        self.capture_dataset_scroll_anchor(id);
        let mut textures = self.clear_dataset_data_caches(id);
        textures.extend(self.forget_play_dataset(id, cx));
        drop_textures(textures, cx);
    }

    fn load_images_from(
        &mut self,
        id: String,
        generation: u64,
        offset: u32,
        attempt: u8,
        cx: &mut Context<Self>,
    ) {
        let a = id.clone();
        self.fetch(
            cx,
            move |api| api.images(&a, &ImageQuery { offset, limit: IMAGE_PAGE, ..Default::default() }),
            move |this, r, cx| {
                if this.images_more.get(&id) != Some(&generation) {
                    return;
                }
                let page = match r {
                    Ok(p) => p,
                    Err(e) if offset == 0 => {
                        this.images_more.remove(&id);
                        this.failed_pages.remove(&id);
                        this.clear_scroll_anchor_for(&id);
                        this.store.images.insert(id, Load::Failed(e));
                        return;
                    }
                    Err(e) => {
                        if !this.is_images_aligned(&id, offset) {
                            this.images_more.remove(&id);
                            this.failed_pages.remove(&id);
                            return;
                        }
                        if is_transient_page_error(&e) && attempt < IMAGE_PAGE_MAX_RETRIES {
                            return this.schedule_image_page_retry(id, generation, offset, attempt, cx);
                        }
                        this.images_more.remove(&id);
                        this.failed_pages.insert(id, FailedImagePage { offset, error: e });
                        return cx.notify();
                    }
                };
                let list = match this.store.images.get_mut(&id) {
                    Some(Load::Ready(l)) if l.len() == offset as usize => l,
                    Some(Load::Loading) if offset == 0 => {
                        this.store.images.insert(id.clone(), Load::Ready(Vec::new()));
                        this.store.images.get_mut(&id).and_then(|l| l.ready_mut()).expect("just set")
                    }
                    _ => {
                        this.images_more.remove(&id);
                        return;
                    }
                };
                let got = page.images.len() as u32;
                list.extend(page.images);
                let next = offset + got;
                this.failed_pages.remove(&id);
                *this.ds_filter_cache.borrow_mut() = None;
                *this.ds_split_counts.borrow_mut() = None;
                if got > 0 && u64::from(next) < page.total {
                    this.load_images_from(id, generation, next, 0, cx);
                } else {
                    this.images_more.remove(&id);
                }
                cx.notify();
            },
        );
    }

    fn schedule_image_page_retry(
        &mut self,
        id: String,
        generation: u64,
        offset: u32,
        attempt: u8,
        cx: &mut Context<Self>,
    ) {
        let (backend, wait) = (self.backend_gen, IMAGE_PAGE_RETRY * (1u32 << attempt));
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(wait).await;
            this.update(cx, |this, cx| {
                if this.images_more.get(&id) != Some(&generation) {
                    return;
                }
                if this.backend_gen != backend || !this.is_images_aligned(&id, offset) {
                    this.images_more.remove(&id);
                    return;
                }
                if let Some(cached) = this.cached_revisioned_dataset(&id) {
                    this.revalidate_and_load_images_from(id, generation, offset, attempt + 1, cached, cx);
                } else {
                    this.load_images_from(id, generation, offset, attempt + 1, cx);
                }
            })
            .ok();
        })
        .detach();
    }

    fn revalidate_and_load_images_from(
        &mut self,
        id: String,
        generation: u64,
        offset: u32,
        attempt: u8,
        cached: Dataset,
        cx: &mut Context<Self>,
    ) {
        let req_id = id.clone();
        let order = self.list_tickets.ask();
        self.fetch(
            cx,
            move |api| api.dataset(&req_id),
            move |this, r, cx| {
                if this.images_more.get(&id) != Some(&generation) {
                    return;
                }
                let still_aligned = this.is_images_aligned(&id, offset);
                let defer = this.inspecting(&id)
                    && !this.inspector.as_ref().is_some_and(|i| i.dataset == id && i.want.is_some());
                match r {
                    Ok(fresh) => {
                        let superseded = order < this.list_tickets.detail_ticket(&id)
                            || this.is_detail_superseded_by_list(&id, order, &fresh);
                        let unchanged = still_aligned
                            && fresh.revision.is_some()
                            && fresh.revision == cached.revision
                            && fresh == cached;
                        if unchanged && !superseded {
                            this.install_dataset_detail(id.clone(), order, fresh);
                            this.load_images_from(id, generation, offset, attempt, cx);
                        } else if defer {
                            this.images_more.remove(&id);
                            this.failed_pages.insert(
                                id.clone(),
                                FailedImagePage {
                                    offset,
                                    error: ApiError::new(
                                        "dataset_changed",
                                        "Dataset changed on disk while inspecting",
                                    ),
                                },
                            );
                            this.ds_recheck.insert(id);
                        } else {
                            this.ds_recheck.remove(&id);
                            this.forget_dataset_contents(&id, cx);
                            if superseded {
                                this.store.dataset.remove(&id);
                            } else {
                                this.install_dataset_detail(id.clone(), order, fresh);
                            }
                            this.ensure_dataset(&id, cx);
                        }
                    }
                    Err(e)
                        if still_aligned
                            && is_transient_page_error(&e)
                            && attempt < IMAGE_PAGE_MAX_RETRIES =>
                    {
                        this.schedule_image_page_retry(id, generation, offset, attempt, cx);
                    }
                    Err(e) => {
                        this.images_more.remove(&id);
                        if still_aligned {
                            this.failed_pages.insert(id, FailedImagePage { offset, error: e });
                        }
                    }
                }
                cx.notify();
            },
        );
    }

    pub fn failed_image_page(&self, id: &str) -> Option<&FailedImagePage> {
        self.failed_pages.get(id)
    }

    /// Clears a failed image page and resumes after revision revalidation (or reloads from 0).
    pub fn retry_failed_image_page(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(failed) = self.failed_pages.remove(id) else { return };
        if self.is_images_aligned(id, failed.offset)
            && let Some(cached) = self.cached_revisioned_dataset(id)
        {
            self.images_seq += 1;
            let generation = self.images_seq;
            self.images_more.insert(id.to_string(), generation);
            self.revalidate_and_load_images_from(id.to_string(), generation, failed.offset, 0, cached, cx);
        } else {
            self.forget_dataset_contents(id, cx);
            self.ensure_dataset(id, cx);
        }
        cx.notify();
    }

    pub(crate) fn inspecting(&self, id: &str) -> bool {
        self.inspector.as_ref().is_some_and(|i| i.dataset == id)
    }

    pub fn images_pending(&self, id: &str) -> bool {
        self.images_more.contains_key(id)
    }

    fn capture_dataset_scroll_anchor(&mut self, id: &str) {
        if !matches!(&self.route, Route::Dataset(cur) if cur == id) || self.ds_tab != DsTab::Images {
            return;
        }
        if let Some(existing) = self.ds_scroll_anchor.as_mut().filter(|a| a.dataset == id) {
            existing.pending_recheck = false;
            return;
        }
        let (deferred, scroll_y, item_h) = {
            let s = self.grid_scroll.0.borrow();
            (
                s.deferred_scroll_to_item,
                f32::from(-s.base_handle.offset().y).max(0.),
                s.last_item_height.map(f32::from),
            )
        };
        let (target_row, intra_row, strategy) = if let Some((row, strategy)) = deferred {
            if row == 0 && scroll_y <= 0. {
                return;
            }
            (row, 0., Some(strategy))
        } else {
            let Some(item_h) = item_h.filter(|&h| h > 0. && scroll_y > 0.) else { return };
            let row = (scroll_y / item_h).floor().max(0.) as usize;
            (row, (scroll_y - row as f32 * item_h).clamp(0., item_h), None)
        };
        let (cols, indices) = (self.grid_cols(), self.filtered_indices(id));
        let Some(all) = self.store.images.get(id).and_then(|l| l.ready()) else { return };
        let Some(meta) = indices.get(target_row * cols).or_else(|| indices.last()).and_then(|&i| all.get(i))
        else {
            return;
        };
        self.ds_scroll_anchor = Some(DatasetScrollAnchor {
            dataset: id.to_string(),
            file: meta.file.clone(),
            split: meta.split,
            fallback_row: target_row,
            intra_row,
            strategy,
            pending_recheck: false,
            focus_from: None,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_restore_dataset_scroll_anchor(
        &mut self,
        id: &str,
        cols: usize,
        row_h: f32,
        more: bool,
        has_failed_page: bool,
        window: &mut folo_ui::Window,
        cx: &mut Context<Self>,
    ) {
        let Some(anchor) =
            self.ds_scroll_anchor.as_ref().filter(|a| a.dataset == id && !a.pending_recheck).cloned()
        else {
            return;
        };
        let still_incomplete = more || has_failed_page;
        let indices = self.filtered_indices(id);
        let Some(all) = self.store.images.get(id).and_then(|l| l.ready()) else {
            if !still_incomplete {
                self.ds_scroll_anchor = None;
            }
            return;
        };
        let can_refocus = anchor.focus_from.as_ref().is_some_and(|prev| {
            !self.any_overlay() && (prev.is_focused(window) || self.root_focus.is_focused(window))
        });
        let found = indices.iter().enumerate().find_map(|(pos, &raw)| {
            let meta = all.get(raw)?;
            (meta.split == anchor.split && meta.file == anchor.file).then(|| (pos, meta.id.clone()))
        });
        let Some((pos, tile_id)) = found else {
            if !still_incomplete {
                let fallback_tile = (!indices.is_empty())
                    .then(|| {
                        let row = anchor.fallback_row.min(indices.len().div_ceil(cols) - 1);
                        if anchor.fallback_row > 0 || anchor.intra_row > 0. || anchor.strategy.is_some() {
                            self.apply_grid_scroll(row, anchor.intra_row, row_h, anchor.strategy);
                        }
                        all.get(indices[(row * cols).min(indices.len() - 1)]).map(|m| m.id.clone())
                    })
                    .flatten();
                if can_refocus {
                    if let Some(rep_id) = fallback_tile {
                        let fh = self.fh(format!("tile-{rep_id}"), cx);
                        window.focus(&fh);
                        self.verify_focus = Some(fh);
                    } else {
                        self.verify_focus = None;
                        window.focus(&self.root_focus);
                    }
                }
                self.ds_scroll_anchor = None;
            }
            return;
        };
        let row = pos / cols;
        let content_h = row_h * indices.len().div_ceil(cols) as f32;
        let viewport_h = f32::from(self.grid_scroll.0.borrow().base_handle.bounds().size.height);
        let default_sort = self.img_sort(id) == crate::screens::datasets::ImageSort::Default;
        let edge_y = self.apply_grid_scroll(row, anchor.intra_row, row_h, anchor.strategy);
        if !still_incomplete || (default_sort && viewport_h > 0. && edge_y + viewport_h <= content_h) {
            if can_refocus {
                window.focus(&self.fh(format!("tile-{tile_id}"), cx));
            }
            self.ds_scroll_anchor = None;
        }
    }
}
