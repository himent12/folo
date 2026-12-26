//! A dataset's page, and its images after the split and class filters.

use std::rc::Rc;

use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, StatefulInteractiveElement, Styled,
    Window, div, px,
};

use super::health::{finding_count, health_checks};
use super::images::file_name;
use super::{col, empty_panel, hstack, hwrap, path_contains_ci, row, sm, sm_tnum, tip0, vstack};
use crate::api::{ImageInfo, Label, Split, SplitsExt};
use crate::app::{DsTab, FoloApp};
use crate::controls::Tab;
use crate::screens::{detail_header, loading_rows, page_header};
use crate::store::Load;
use crate::theme::{theme, ty};
use crate::ui::*;

/// How a dataset's Images grid is ordered.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ImageSort {
    #[default]
    Default,
    NameAsc,
    NameDesc,
    MostBoxes,
    FewestBoxes,
}

impl ImageSort {
    pub const ALL: [Self; 5] =
        [Self::Default, Self::NameAsc, Self::NameDesc, Self::MostBoxes, Self::FewestBoxes];

    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Order",
            Self::NameAsc => "Name A–Z",
            Self::NameDesc => "Name Z–A",
            Self::MostBoxes => "Most boxes",
            Self::FewestBoxes => "Fewest boxes",
        }
    }
}

fn cmp_str_ci(a: &str, b: &str) -> std::cmp::Ordering {
    if a.is_ascii() && b.is_ascii() {
        a.bytes()
            .map(|c| c.to_ascii_lowercase())
            .cmp(b.bytes().map(|c| c.to_ascii_lowercase()))
            .then_with(|| a.cmp(b))
    } else {
        a.to_lowercase().cmp(&b.to_lowercase()).then_with(|| a.cmp(b))
    }
}

/// Cache key and result for filtered and sorted dataset image indices.
#[derive(Clone)]
pub struct DatasetFilterCache {
    dataset: String,
    split: Option<Split>,
    class: Option<u32>,
    empty_only: bool,
    query: String,
    sort: ImageSort,
    len: usize,
    ptr: usize,
    indices: Rc<Vec<usize>>,
}

/// Filters and sorts indices into `all` by split, class, empty-only, normalized filename/path query,
/// and `sort`.
pub fn filter_and_sort_images(
    all: &[ImageInfo],
    split: Option<Split>,
    class: Option<u32>,
    empty_only: bool,
    query: &str,
    sort: ImageSort,
) -> Vec<usize> {
    let q = query.trim().to_lowercase();
    let q_slash = q.contains('\\').then(|| q.replace('\\', "/"));
    let mut indices: Vec<usize> = all
        .iter()
        .enumerate()
        .filter(|(_, m)| split.is_none_or(|s| m.split == s))
        .filter(|(_, m)| class.is_none_or(|c| m.boxes.iter().any(|b| b.class == c)))
        .filter(|(_, m)| !empty_only || m.boxes.is_empty())
        .filter(|(_, m)| q.is_empty() || path_contains_ci(&m.file, &q, q_slash.as_deref()))
        .map(|(i, _)| i)
        .collect();
    if sort != ImageSort::Default {
        let cmp_name = |a: usize, b: usize| {
            cmp_str_ci(file_name(&all[a].file), file_name(&all[b].file))
                .then_with(|| all[a].file.cmp(&all[b].file))
                .then_with(|| a.cmp(&b))
        };
        indices.sort_by(|&a, &b| match sort {
            ImageSort::Default => a.cmp(&b),
            ImageSort::NameAsc => cmp_name(a, b),
            ImageSort::NameDesc => cmp_name(b, a),
            ImageSort::MostBoxes => all[b].boxes.len().cmp(&all[a].boxes.len()).then_with(|| cmp_name(a, b)),
            ImageSort::FewestBoxes => {
                all[a].boxes.len().cmp(&all[b].boxes.len()).then_with(|| cmp_name(a, b))
            }
        });
    }
    indices
}

impl FoloApp {
    fn dataset_problem_panel(
        &mut self,
        id: &str,
        label: &'static str,
        e: &crate::api::ApiError,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let (again, target) = (id.to_string(), crate::app::DeleteTarget::Dataset(id.to_string()));
        let mut ui = self.kit(window, cx);
        let retry = ui.pri("ds-problem-retry", "Retry", "icons/refresh-cw.svg", move |this, _, cx| {
            this.ds_recheck.insert(again.clone());
            cx.notify();
        });
        let remove =
            ui.sec("ds-problem-delete", "Remove from FOLO", "icons/trash-2.svg", move |this, w, cx| {
                this.ask_delete(target.clone(), w, cx)
            });
        let all = ui.plain("ds-problem-all", "All datasets", |this, w, cx| {
            this.navigate(crate::app::Route::Datasets, w, cx)
        });
        let hint = e
            .hint
            .as_deref()
            .unwrap_or("Put the folder back (or fix it) and retry, or remove the dataset from FOLO.");
        empty_panel(
            &t,
            "icons/circle-alert.svg",
            label,
            &format!("{} {hint}", e.message),
            Tone::Warning,
            Some(row(8.).child(all).child(remove).child(retry).into_any_element()),
        )
    }

    pub fn class_filter(&self, id: &str) -> Option<u32> {
        let (of, class) = self.ds_class.as_ref()?;
        let ds =
            self.store.dataset.get(id).and_then(|l| l.ready()).or_else(|| self.store.dataset_summary(id))?;
        (of == id && (*class as usize) < ds.classes.len()).then_some(*class)
    }

    pub fn empty_only(&self, id: &str) -> bool {
        self.ds_empty_of.as_deref() == Some(id)
    }

    pub fn img_query(&self, id: &str) -> &str {
        if self.ds_img_dataset.as_deref() == Some(id) { self.ds_img_query.as_str() } else { "" }
    }

    pub fn img_sort(&self, id: &str) -> ImageSort {
        if self.ds_img_dataset.as_deref() == Some(id) { self.ds_img_sort } else { ImageSort::Default }
    }

    pub fn dataset_image_filters_active(&self, id: &str) -> bool {
        self.ds_split.is_some()
            || self.class_filter(id).is_some()
            || self.empty_only(id)
            || !self.img_query(id).trim().is_empty()
            || self.img_sort(id) != ImageSort::Default
    }

    pub fn reset_dataset_image_filters(&mut self, id: &str, cx: &mut Context<Self>) {
        self.ds_split = None;
        self.clear_class_for(id);
        self.clear_empty_for(id);
        if self.ds_img_dataset.as_deref() == Some(id) {
            self.ds_img_query.clear();
            self.ds_img_search.update(cx, |i, cx| i.set_text("", cx));
            self.ds_img_sort = ImageSort::Default;
        }
        self.reset_grid_scroll();
        cx.notify();
    }

    pub fn filtered_indices(&self, id: &str) -> Rc<Vec<usize>> {
        let Some(all) = self.ready_images(id) else { return Rc::new(Vec::new()) };
        let (class, empty_only, query, sort, len, ptr) = (
            self.class_filter(id),
            self.empty_only(id),
            self.img_query(id),
            self.img_sort(id),
            all.len(),
            all.as_ptr() as usize,
        );
        if let Some(c) = self.ds_filter_cache.borrow().as_ref()
            && (c.dataset.as_str(), c.split, c.class, c.empty_only, c.query.as_str(), c.sort, c.len, c.ptr)
                == (id, self.ds_split, class, empty_only, query, sort, len, ptr)
        {
            return c.indices.clone();
        }
        let v = Rc::new(filter_and_sort_images(all, self.ds_split, class, empty_only, query, sort));
        *self.ds_filter_cache.borrow_mut() = Some(DatasetFilterCache {
            dataset: id.to_string(),
            split: self.ds_split,
            class,
            empty_only,
            query: query.to_string(),
            sort,
            len,
            ptr,
            indices: v.clone(),
        });
        v
    }

    pub fn split_class_counts(&self, id: &str, split: Split, classes: usize) -> Vec<u64> {
        let Some(all) = self.ready_images(id) else { return vec![0; classes] };
        let (len, ptr) = (all.len(), all.as_ptr() as usize);
        if let Some((k, v)) = self.ds_split_counts.borrow().as_ref()
            && (k.0.as_str(), k.1, k.2, k.3, k.4) == (id, split, len, ptr, classes)
        {
            return v.clone();
        }
        let mut v = vec![0u64; classes];
        for m in all.iter().filter(|m| m.split == split) {
            for b in &m.boxes {
                if let Some(c) = v.get_mut(b.class as usize) {
                    *c += 1;
                }
            }
        }
        *self.ds_split_counts.borrow_mut() = Some(((id.to_string(), split, len, ptr, classes), v.clone()));
        v
    }

    pub fn filtered_image(&self, id: &str, n: usize) -> Option<&ImageInfo> {
        self.ready_images(id)?.get(*self.filtered_indices(id).get(n)?)
    }

    pub fn dataset(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        self.ensure_dataset(id, cx);
        let ds = match self.store.dataset.get(id) {
            Some(Load::Ready(d)) => d.clone(),
            Some(Load::Failed(e)) => {
                let e = e.clone();
                let header = page_header(&t, "Dataset", "", vec![]);
                let err = if e.code == "dataset_not_found" {
                    let all = self
                        .kit(window, cx)
                        .plain("ds-missing-all", "All datasets", |this, w, cx| {
                            this.navigate(crate::app::Route::Datasets, w, cx)
                        })
                        .into_any_element();
                    empty_panel(
                        &t,
                        "icons/circle-alert.svg",
                        "Dataset not found",
                        "It may have been removed.",
                        Tone::Neutral,
                        Some(all),
                    )
                } else if let Some(label) = crate::screens::dataset_problem(&e) {
                    self.dataset_problem_panel(id, label, &e, window, cx)
                } else {
                    self.error_panel(&e, "ds-detail-retry", window, cx)
                };
                return self.page_frame(&t, header, err, cx);
            }
            _ => {
                let header = page_header(
                    &t,
                    self.store.dataset_summary(id).map_or_else(|| "Dataset".to_string(), |d| d.name.clone()),
                    "Loading…",
                    vec![],
                );
                return self.page_frame(&t, header, panel(&t).child(loading_rows(&t, "ds", 6)), cx);
            }
        };
        // Test disappears from the split picker on datasets without test images.
        if ds.splits.test == 0 && self.ds_split == Some(Split::Test) {
            // The inspector may have just returned focus to a Test tile that no longer exists.
            if self.ds_tab == DsTab::Images
                && !self.any_overlay()
                && let Some(anchor) = &self.ds_scroll_anchor
                && anchor.dataset == id
                && anchor.focus_from.as_ref().is_some_and(|fh| fh.is_focused(window))
            {
                self.focus_key("ds-split", window, cx);
            }
            self.ds_split = None;
            self.reset_grid_scroll();
        }
        let (did, target, path) =
            (ds.id.clone(), crate::app::DeleteTarget::Dataset(ds.id.clone()), ds.path.clone());
        let actions = {
            let mut ui = self.kit(window, cx);
            vec![
                ui.sec("ds-delete", "Remove from FOLO", Some("icons/trash-2.svg"), move |this, w, cx| {
                    this.ask_delete(target.clone(), w, cx)
                })
                .into_any_element(),
                ui.sec("ds-reveal", "Show in Explorer", Some("icons/folder-open.svg"), move |_, _, cx| {
                    cx.reveal_path(std::path::Path::new(&path))
                })
                .into_any_element(),
                ui.pri("ds-train", "Train on this dataset", Some("icons/play.svg"), move |this, w, cx| {
                    this.open_new_run(Some(&did), w, cx)
                })
                .into_any_element(),
            ]
        };
        let (short, narrow_vp) =
            (window.viewport_size().height < px(700.), window.viewport_size().width < px(1280.));
        let title = hstack(10.).full_min0().pair(
            div().id("ds-title").min_w_0().flex_shrink().tooltip(tip0(ds.name.clone())).child(
                text(ty::X2XL, t.text_primary)
                    .max_w(px(if narrow_vp { 300. } else { 560. }))
                    .ellipsis()
                    .child(ds.name.clone()),
            ),
            unshrunk(badge(&t, ds.format.label(), Tone::Neutral)),
        );
        let now = self.store.api.now();
        let mut facts: Vec<String> = if narrow_vp {
            Vec::new()
        } else {
            [("train", ds.splits.train), ("val", ds.splits.val), ("test", ds.splits.test)]
                .into_iter()
                .filter(|(_, n)| *n > 0)
                .map(|(s, n)| format!("{} {s}", int(n)))
                .collect()
        };
        facts.push(counted(ds.classes.len() as u64, "class", "classes"));
        if let Some(c) = crate::api::time::parse(&ds.created) {
            facts.push(format!("added {}", crate::api::time::ago(c, now)));
        }
        let disp_path = display_path(&ds.path);
        let meta = hstack(6.).min_w_0().pair(
            div().id("ds-path").min_w_0().flex_shrink().tooltip(tip0(disp_path.clone())).child(
                sm(t.text_secondary, disp_path)
                    .mono()
                    .max_w(px(if narrow_vp { 220. } else { 420. }))
                    .ellipsis(),
            ),
            sm_tnum(t.text_secondary, format!("· {}", facts.join(" · "))).flex_none().nw(),
        );
        let header = detail_header(&t, title, meta, actions);

        if ds.stats.is_some() {
            self.ensure_issues(&ds.id, cx);
        }
        let issues = self.store.issues.get(&ds.id).and_then(|l| l.ready()).cloned();
        let health = ds.stats.as_ref().map(|s| health_checks(&ds, s, issues.as_ref())).unwrap_or_default();
        let findings = finding_count(&health);
        let tabs = self.kit(window, cx).tabs(
            "ds-tab",
            vec![
                Tab::new("Images", Some(int(ds.splits.total()))),
                Tab::new(
                    "Statistics",
                    (findings > 0).then(|| format!("· {}", counted(findings as u64, "finding", "findings"))),
                ),
            ],
            usize::from(self.ds_tab == DsTab::Statistics),
            |this, i, _| {
                this.ds_tab = if i == 0 { DsTab::Images } else { DsTab::Statistics };
                this.ds_hover_tile = None;
            },
        );
        let quick_pills = self.dataset_balance_quick_pills(&ds, window, cx);
        let content = match self.ds_tab {
            DsTab::Images => self.image_browser(&ds, window, cx),
            DsTab::Statistics => self.dataset_stats(&ds, &health, window, cx),
        };
        vstack(if short { 12. } else { 16. })
            .size_full()
            .px(px(self.gutter()))
            .pt(px(if short { 16. } else { 20. }))
            .pb(px(if self.kb { 48. } else { 16. }))
            .child(header)
            .child(hwrap(12.).justify_between().child(tabs).children(quick_pills))
            .child(col().flex_1().min_h_0().child(content))
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::{ImageSort, filter_and_sort_images};
    use crate::api::{BBox, ImageInfo, Split};

    fn img(id: &str, file: &str, split: Split, boxes: usize) -> ImageInfo {
        ImageInfo {
            id: id.into(),
            file: file.into(),
            split,
            width: 640,
            height: 480,
            boxes: (0..boxes).map(|_| BBox { class: 0, x1: 0., y1: 0., x2: 10., y2: 10. }).collect(),
        }
    }

    #[test]
    fn filters_by_normalized_filename_and_sorts_dataset_images() {
        let all = vec![
            img("0", r"images\train\zeta.jpg", Split::Train, 2),
            img("1", "images/val/Alpha.jpg", Split::Val, 5),
            img("2", "images/train/mid.jpg", Split::Train, 0),
        ];
        for (q, sort, want) in [
            ("train/ZETA", ImageSort::Default, vec![0]),
            (r"val\alpha", ImageSort::Default, vec![1]),
            ("", ImageSort::Default, vec![0, 1, 2]),
            ("", ImageSort::NameAsc, vec![1, 2, 0]),
            ("", ImageSort::NameDesc, vec![0, 2, 1]),
            ("", ImageSort::MostBoxes, vec![1, 0, 2]),
            ("", ImageSort::FewestBoxes, vec![2, 0, 1]),
        ] {
            assert_eq!(filter_and_sort_images(&all, None, None, false, q, sort), want);
        }
    }
}
