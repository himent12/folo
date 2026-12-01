//! Dataset card image previews: loads only the first [`PREVIEW_PAGE`] records for card thumbnails
//! until the dataset detail page fetches the full image list.

use folo_ui::Context;

use super::FoloApp;
use crate::api::{Dataset, ImageInfo, ImageQuery};
use crate::store::Load;

pub(crate) const PREVIEW_PAGE: u32 = 32;

impl FoloApp {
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
}
