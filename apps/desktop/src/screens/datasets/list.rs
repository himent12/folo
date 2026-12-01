//! The dataset index, format/search filtering, and class names summarised to fit.

use std::cmp::Ordering;

use folo_ui::{AnyElement, Context, Focusable, IntoElement, ParentElement, Styled, Window, div, px};

use super::{ScreenDivExt, empty_panel, hstack, path_contains_ci, row, sm_tnum, vstack};
use crate::api::{Dataset, DatasetFormat, Label, SplitsExt};
use crate::app::FoloApp;
use crate::screens::page_header;
use crate::theme::{size as tsize, theme};
use crate::ui::*;

/// How the Datasets index is ordered.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DatasetSort {
    #[default]
    Name,
    Images,
    Boxes,
    Classes,
}

impl DatasetSort {
    pub const ALL: [Self; 4] = [Self::Name, Self::Images, Self::Boxes, Self::Classes];

    pub fn label(self) -> &'static str {
        match self {
            Self::Name => "Name",
            Self::Images => "Images",
            Self::Boxes => "Boxes",
            Self::Classes => "Classes",
        }
    }

    /// Natural initial direction when picking a sort column: A–Z for Name, largest-first for counts.
    pub fn default_desc(self) -> bool {
        !matches!(self, Self::Name)
    }
}

/// Filters `list` by optional format and case-insensitive substring query across name, path
/// (normalizing `\` and `/`), format label, and id.
pub fn filter_datasets<'a>(
    list: &'a [Dataset],
    format: Option<DatasetFormat>,
    query: &str,
) -> Vec<&'a Dataset> {
    let q = query.trim().to_lowercase();
    let q_slash = q.contains('\\').then(|| q.replace('\\', "/"));
    list.iter()
        .filter(|d| format.is_none_or(|f| d.format == f))
        .filter(|d| {
            q.is_empty()
                || d.name.to_lowercase().contains(&q)
                || d.format.label().to_lowercase().contains(&q)
                || d.id.to_lowercase().contains(&q)
                || path_contains_ci(&d.path, &q, q_slash.as_deref())
        })
        .collect()
}

/// Sorts `list` by `sort` and `desc`. Missing/unscanned box counts always sort LAST in both
/// ascending and descending order; ties break alphabetically by name, then id.
pub fn sort_datasets(list: &mut [Dataset], sort: DatasetSort, desc: bool) {
    let dir = |o: Ordering| if desc { o.reverse() } else { o };
    let cmp_name = |a: &Dataset, b: &Dataset| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.id.cmp(&b.id))
    };
    list.sort_by(|a, b| {
        let primary = match sort {
            DatasetSort::Name => return dir(cmp_name(a, b)),
            DatasetSort::Images => dir(a.splits.total().cmp(&b.splits.total())),
            DatasetSort::Boxes => {
                match (a.stats.as_ref().map(|s| s.boxes), b.stats.as_ref().map(|s| s.boxes)) {
                    (Some(x), Some(y)) => dir(x.cmp(&y)),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => Ordering::Equal,
                }
            }
            DatasetSort::Classes => dir(a.classes.len().cmp(&b.classes.len())),
        };
        primary.then_with(|| cmp_name(a, b))
    });
}

impl FoloApp {
    /// The Datasets header's facts, "2 datasets · 1,240 images", excluding unreadable datasets.
    pub(crate) fn datasets_subtitle(&self, l: &[Dataset]) -> String {
        let images = l
            .iter()
            .filter(|d| !self.dataset_unreadable(&d.id))
            .map(|d| self.effective_dataset(d).splits.total())
            .sum();
        format!("{} · {}", plural(l.len(), "dataset"), counted(images, "image", "images"))
    }

    pub fn datasets(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let list = self.store.datasets.ready().cloned();
        let subtitle = match &list {
            Some(l) => self.datasets_subtitle(l),
            None if self.store.datasets.error().is_some() => "The dataset list didn't load".into(),
            None => "Loading…".into(),
        };
        let actions = {
            let mut ui = self.kit(window, cx);
            vec![
                ui.sec("ds-synth", "Generate synthetic", Some("icons/zap.svg"), |this, w, cx| {
                    this.open_synth(w, cx)
                })
                .into_any_element(),
                ui.pri("ds-add", "Add dataset", Some("icons/folder-open.svg"), |this, _, cx| {
                    this.add_dataset_folder(cx)
                })
                .into_any_element(),
            ]
        };
        let header = page_header(&t, "Datasets", subtitle, actions);
        if let Some(e) = self.store.datasets.error().cloned() {
            let err = self.error_panel(&e, "ds-retry", window, cx);
            return self.page_frame(&t, header, err, cx);
        }
        let body = match list {
            None => row(16.)
                .children((0..3).map(|i| div().flex_1().h(px(200.)).child(skeleton(&t, format!("dsc{i}")))))
                .into_any_element(),
            Some(l) if l.is_empty() => empty_panel(
                &t,
                "icons/images.svg",
                "No datasets yet",
                "Point FOLO at a YOLO or COCO folder, or generate a synthetic shapes dataset to try training end to end.",
                Tone::Neutral,
                None,
            ),
            Some(l) => {
                let effective: Vec<Dataset> = l.iter().map(|d| self.effective_dataset(d).clone()).collect();
                let total = effective.len();
                let formats =
                    [(None, "All"), (Some(DatasetFormat::Yolo), "YOLO"), (Some(DatasetFormat::Coco), "COCO")];
                let labels: Vec<String> = formats
                    .iter()
                    .map(|&(f, name)| {
                        format!(
                            "{name}\u{a0}{}",
                            effective.iter().filter(|d| f.is_none_or(|w| d.format == w)).count()
                        )
                    })
                    .collect();
                let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
                let sel = formats.iter().position(|(f, _)| *f == self.ds_format_filter).unwrap_or(0);
                let query = self.ds_search.read(cx).text().to_string();
                let mut filtered: Vec<Dataset> =
                    filter_datasets(&effective, self.ds_format_filter, &query).into_iter().cloned().collect();
                sort_datasets(&mut filtered, self.ds_sort, self.ds_sort_desc);
                let is_filtered = self.ds_format_filter.is_some() || !query.trim().is_empty();
                let sort_labels: Vec<&str> = DatasetSort::ALL.iter().map(|s| s.label()).collect();
                let sort_sel = DatasetSort::ALL.iter().position(|s| *s == self.ds_sort).unwrap_or(0);
                let search = self.search_field("ds-search", self.ds_search.clone(), 220., window, cx);
                let (seg, sort_seg, sort_dir) = {
                    let desc = self.ds_sort_desc;
                    let mut ui = self.kit(window, cx);
                    (
                        ui.seg("ds-format-filter", &label_refs, sel, move |this, i, cx| {
                            this.ds_format_filter = formats[i].0;
                            cx.notify();
                        }),
                        ui.seg("ds-sort", &sort_labels, sort_sel, |this, i, cx| {
                            let picked = DatasetSort::ALL[i];
                            if this.ds_sort == picked {
                                this.ds_sort_desc = !this.ds_sort_desc;
                            } else {
                                this.ds_sort = picked;
                                this.ds_sort_desc = picked.default_desc();
                            }
                            cx.notify();
                        }),
                        ui.ico(
                            "ds-sort-dir",
                            if desc { "icons/chevron-down.svg" } else { "icons/chevron-up.svg" },
                            if desc {
                                "Descending · click for ascending"
                            } else {
                                "Ascending · click for descending"
                            },
                            |this, _, cx| {
                                this.ds_sort_desc = !this.ds_sort_desc;
                                cx.notify();
                            },
                        ),
                    )
                };
                let mut toolbar = div()
                    .min_h(px(tsize::CONTROL_LG))
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap_x(px(12.))
                    .gap_y(px(8.))
                    .child(seg)
                    .child(hstack(4.).flex_none().child(sort_seg).child(sort_dir))
                    .child(div().flex_1());
                if is_filtered {
                    toolbar = toolbar.child(
                        sm_tnum(
                            t.text_tertiary,
                            format!("{} of {}", filtered.len(), plural(total, "dataset")),
                        )
                        .nw(),
                    );
                }
                toolbar = toolbar.child(search);

                let content = if filtered.is_empty() {
                    let clear = self
                        .kit(window, cx)
                        .sec("ds-filter-clear", "Clear filters", None, |this, w, cx| {
                            this.ds_format_filter = None;
                            this.ds_search.update(cx, |i, cx| i.set_text("", cx));
                            w.focus(&this.ds_search.read(cx).focus_handle(cx));
                            cx.notify();
                        })
                        .into_any_element();
                    empty_panel(
                        &t,
                        "icons/list-filter.svg",
                        "No datasets match",
                        "Try another format or clear the search filter.",
                        Tone::Neutral,
                        Some(clear),
                    )
                } else {
                    let per_row = card_columns(self.content_width(window));
                    let mut it = filtered.iter().map(|d| self.dataset_card(d, window, cx)).peekable();
                    let slot = || div().flex_grow().flex_basis(px(0.)).min_w_0();
                    let mut rows = Vec::new();
                    while it.peek().is_some() {
                        let mut r: Vec<AnyElement> = it
                            .by_ref()
                            .take(per_row)
                            .map(|c| slot().flex().child(c).into_any_element())
                            .collect();
                        r.resize_with(per_row, || slot().into_any_element());
                        rows.push(row(16.).children(r));
                    }
                    vstack(16.).children(rows).into_any_element()
                };
                vstack(16.).child(toolbar).child(content).into_any_element()
            }
        };
        self.page_frame(&t, header, body, cx)
    }
}

/// How many dataset cards share a row `width` px wide (at least 300 px wide with 16 px gaps).
pub fn card_columns(width: f32) -> usize {
    (((width + 16.) / (300. + 16.)).floor() as usize).max(1)
}

/// Class names that fit in about `budget` characters, then "+N" ("circle, square +3").
pub fn names_summary(names: &[String], budget: usize) -> String {
    let mut out = String::new();
    for (i, n) in names.iter().enumerate() {
        let sep = if out.is_empty() { "" } else { ", " };
        let rest = names.len() - i;
        let tail = if rest > 1 { 4 } else { 0 };
        if !out.is_empty() && out.len() + sep.len() + n.len() + tail > budget {
            return format!("{out} +{rest}");
        }
        out.push_str(sep);
        out.push_str(n);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{DatasetSort, card_columns, filter_datasets, names_summary, sort_datasets};
    use crate::api::{Dataset, DatasetFormat, DatasetStats, Histogram, Splits};

    fn sample_dataset(id: &str, name: &str, path: &str, format: DatasetFormat) -> Dataset {
        Dataset {
            id: id.into(),
            name: name.into(),
            path: path.into(),
            format,
            classes: vec!["a".into()],
            created: "2026-11-01T00:00:00Z".into(),
            splits: Splits { train: 10, val: 2, test: 0 },
            stats: None,
            revision: None,
        }
    }

    fn stats_with_boxes(boxes: u64) -> DatasetStats {
        DatasetStats {
            boxes,
            empty_images: 0,
            broken_labels: 0,
            class_counts: vec![boxes],
            box_size_hist: Histogram { edges: vec![0., 1.], counts: vec![boxes] },
            boxes_per_image_hist: Histogram { edges: vec![0., 1.], counts: vec![1] },
        }
    }

    #[test]
    fn cards_stay_at_least_300_wide() {
        assert_eq!([card_columns(872.), card_columns(1000.), card_columns(1392.)], [2, 3, 4]);
        assert_eq!(card_columns(200.), 1);
    }

    #[test]
    fn summaries_fit_whole_names() {
        let n: Vec<String> = ["circle", "square", "triangle", "star", "hexagon"].map(str::to_string).into();
        assert_eq!(names_summary(&n, 24), "circle, square +3");
        assert_eq!(names_summary(&n[..3], 30), "circle, square, triangle");
        assert_eq!(names_summary(&n[..1], 2), "circle");
    }

    #[test]
    fn filters_datasets_by_format_and_query() {
        let list = vec![
            sample_dataset("ds_1", "Shapes Hard", r"D:\data\shapes-hard", DatasetFormat::Yolo),
            sample_dataset("ds_2", "COCO Val", "D:/datasets/coco2017", DatasetFormat::Coco),
            sample_dataset("ds_3", "BCCD Cells", "/mnt/blood/bccd", DatasetFormat::Yolo),
        ];
        let ids = |fmt, q| filter_datasets(&list, fmt, q).iter().map(|d| d.id.as_str()).collect::<Vec<_>>();
        assert_eq!(ids(None, "").len(), 3);
        assert_eq!(ids(Some(DatasetFormat::Yolo), ""), vec!["ds_1", "ds_3"]);
        assert_eq!(ids(Some(DatasetFormat::Coco), ""), vec!["ds_2"]);
        assert_eq!(ids(None, "  BLOOD/BCCD "), vec!["ds_3"]);
        assert_eq!(ids(None, r"blood\bccd"), vec!["ds_3"]);
        assert_eq!(ids(None, "d:/data/shapes-hard"), vec!["ds_1"]);
        assert_eq!(ids(None, r"D:\datasets\coco2017"), vec!["ds_2"]);
        assert_eq!(ids(Some(DatasetFormat::Yolo), "shapes"), vec!["ds_1"]);
        assert!(ids(Some(DatasetFormat::Coco), "shapes").is_empty());
    }

    #[test]
    fn sorts_datasets_by_name_images_boxes_and_classes_with_missing_boxes_last() {
        let mut list = vec![
            Dataset {
                splits: Splits { train: 50, val: 10, test: 0 },
                classes: vec!["c1".into(), "c2".into()],
                stats: Some(stats_with_boxes(400)),
                ..sample_dataset("ds_a", "beta", "/a", DatasetFormat::Yolo)
            },
            Dataset {
                splits: Splits { train: 5, val: 5, test: 0 },
                classes: ["c1", "c2", "c3", "c4"].map(str::to_string).into(),
                stats: Some(stats_with_boxes(100)),
                ..sample_dataset("ds_b", "Alpha", "/b", DatasetFormat::Coco)
            },
            Dataset {
                splits: Splits { train: 100, val: 20, test: 5 },
                ..sample_dataset("ds_c", "Gamma", "/c", DatasetFormat::Yolo)
            },
        ];
        for (sort, desc, want) in [
            (DatasetSort::Name, false, ["ds_b", "ds_a", "ds_c"]),
            (DatasetSort::Name, true, ["ds_c", "ds_a", "ds_b"]),
            (DatasetSort::Images, true, ["ds_c", "ds_a", "ds_b"]),
            (DatasetSort::Images, false, ["ds_b", "ds_a", "ds_c"]),
            (DatasetSort::Boxes, true, ["ds_a", "ds_b", "ds_c"]),
            (DatasetSort::Boxes, false, ["ds_b", "ds_a", "ds_c"]),
            (DatasetSort::Classes, true, ["ds_b", "ds_a", "ds_c"]),
            (DatasetSort::Classes, false, ["ds_c", "ds_a", "ds_b"]),
        ] {
            sort_datasets(&mut list, sort, desc);
            let got: Vec<&str> = list.iter().map(|d| d.id.as_str()).collect();
            assert_eq!(got, want);
        }
    }
}
