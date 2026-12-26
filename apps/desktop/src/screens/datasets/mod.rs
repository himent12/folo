//! Datasets: the dataset index and a dataset's images (virtualised grid), statistics, health
//! report export, and verified curation CLI builder.

mod balance;
mod curate_cli;
mod detail;
mod health;
mod images;
mod list;
mod report;
mod stats;
mod strip;

use folo_ui::{Context, Window};

use crate::app::{DsTab, FoloApp};
pub(super) use crate::screens::overview::kit::*;

pub(crate) use curate_cli::DatasetCliState;
#[cfg(test)]
pub(crate) use curate_cli::{DatasetCliMode, DatasetTargetFormat};
pub(crate) use detail::{DatasetFilterCache, ImageSort};
pub(crate) use images::{GridFocus, file_name};
pub(crate) use list::DatasetSort;

pub(super) const UNDERREPRESENTED_BOXES: u64 = 100;

pub(super) fn fmt_share(frac: f64) -> String {
    let pct = frac * 100.0;
    if pct < 10.0 { format!("{pct:.1}%") } else { format!("{pct:.0}%") }
}

pub(super) fn path_contains_ci(haystack: &str, q: &str, q_slash: Option<&str>) -> bool {
    let h = haystack.to_lowercase();
    let q_norm = q_slash.unwrap_or(q);
    h.contains(q) || ((q_slash.is_some() || h.contains('\\')) && h.replace('\\', "/").contains(q_norm))
}

impl FoloApp {
    pub(super) fn ready_images(&self, id: &str) -> Option<&[crate::api::ImageInfo]> {
        self.store.images.get(id)?.ready().map(Vec::as_slice)
    }

    pub(super) fn clear_class_for(&mut self, id: &str) {
        if self.ds_class.as_ref().is_some_and(|(of, _)| of == id) {
            self.ds_class = None;
        }
    }

    pub(super) fn clear_empty_for(&mut self, id: &str) {
        if self.empty_only(id) {
            self.ds_empty_of = None;
        }
    }

    pub(super) fn reset_grid_scroll(&mut self) {
        self.ds_hover_tile = None;
        self.ds_scroll_anchor = None;
        self.grid_scroll.scroll_to_item(0, folo_ui::ScrollStrategy::Top);
    }

    pub(super) fn focus_images_tab(
        &mut self,
        focus_key: &'static str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.ds_tab = DsTab::Images;
        self.reset_grid_scroll();
        let fh = self.fh(focus_key, cx);
        window.focus(&fh);
        cx.notify();
    }
}
