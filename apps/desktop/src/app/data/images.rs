//! Decoded image fetching, queue scheduling, and bounded per-image retry timers.

use std::sync::Arc;

use folo_ui::Context;

use crate::api::*;
use crate::store::*;

use super::super::FoloApp;

impl FoloApp {
    /// Returns a decoded image if cached, or queues its background fetch.
    pub fn image(
        &mut self,
        dataset: &str,
        image: &str,
        kind: ImgKind,
        cx: &mut Context<Self>,
    ) -> Option<Arc<folo_ui::RenderImage>> {
        let key = ImgKey { dataset: dataset.to_string(), image: image.to_string(), kind };
        match self.store.images_px.get(&key) {
            Some(ImgSlot::Ready(img)) => return Some(img.clone()),
            Some(_) => {
                self.store.image_queue.touch(&key);
                return None;
            }
            None => {}
        }
        if self.hold_loading || !self.store.images_px.begin(&key) {
            return None;
        }
        let thumb = (kind == ImgKind::Thumb).then_some(320);
        let (ds, im) = (key.dataset.clone(), key.image.clone());
        self.load_cached_image(key, move |api| api.image(&ds, &im, thumb), cx);
        None
    }

    /// True when `dataset`/`image` failed to load at `kind`.
    pub fn image_failed(&self, dataset: &str, image: &str, kind: ImgKind) -> bool {
        let key = ImgKey { dataset: dataset.to_string(), image: image.to_string(), kind };
        self.store.images_px.failed(&key)
    }

    /// Retries both full and thumbnail sizes of a failed image.
    pub fn retry_failed_image(&mut self, dataset: &str, image: &str, cx: &mut Context<Self>) {
        for kind in [ImgKind::Full, ImgKind::Thumb] {
            let key = ImgKey { dataset: dataset.to_string(), image: image.to_string(), kind };
            self.store.images_px.retry(&key);
        }
        cx.notify();
    }

    /// Queues an off-UI-thread image fetch and decode into `key` (already marked loading).
    pub fn load_cached_image(
        &mut self,
        key: ImgKey,
        call: impl FnOnce(&dyn Backend) -> ApiResult<ImageData> + Send + 'static,
        cx: &mut Context<Self>,
    ) {
        self.store.image_queue.push(key, Box::new(call));
        self.start_queued_images(cx);
    }

    fn start_queued_images(&mut self, cx: &mut Context<Self>) {
        loop {
            let store = &mut self.store;
            let Some((key, call)) =
                store.image_queue.start_next(|k| matches!(store.images_px.get(k), Some(ImgSlot::Loading)))
            else {
                return;
            };
            let api = self.store.api.clone();
            let generation = self.backend_gen;
            let attempt = self.store.images_px.attempt(&key);
            let max_side = (key.kind == ImgKind::Full).then_some(ImageCache::FULL_MAX_SIDE);
            cx.spawn(async move |this, cx| {
                let (img, err) = cx
                    .background_executor()
                    .spawn(async move {
                        match call(&*api) {
                            Ok(d) => (to_render_image_within(d, max_side), None),
                            Err(e) => (None, Some(e)),
                        }
                    })
                    .await;
                this.update(cx, |this, cx| {
                    if this.backend_gen != generation {
                        if let Some(img) = img {
                            cx.drop_image(img, None);
                        }
                        return;
                    }
                    this.store.image_queue.done();
                    if err.is_some_and(|e| e.code == "server_unreachable") && !this.store.unreachable() {
                        this.refresh_system(cx);
                        this.ensure_core(cx);
                    }
                    if attempt.is_some() && this.store.images_px.attempt(&key) == attempt {
                        let failed = img.is_none();
                        for e in this.store.images_px.finish(key.clone(), img) {
                            cx.drop_image(e, None);
                        }
                        if failed && let Some((wait, token)) = this.store.images_px.retry_delay(&key) {
                            this.retry_image(key, wait, token, cx);
                        }
                    } else if let Some(img) = img {
                        cx.drop_image(img, None);
                    }
                    this.start_queued_images(cx);
                    if this.store.image_queue.in_flight() == 0 {
                        static DONE: std::sync::atomic::AtomicBool =
                            std::sync::atomic::AtomicBool::new(false);
                        if !DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            folo_ui::trace_point("images-drained");
                            folo_ui::trace_at_next_frame("images-drained-frame");
                        }
                    }
                    cx.notify();
                })
                .ok();
            })
            .detach();
        }
    }

    fn retry_image(&mut self, key: ImgKey, wait: std::time::Duration, token: u64, cx: &mut Context<Self>) {
        let generation = self.backend_gen;
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(wait).await;
            this.update(cx, |this, cx| {
                if this.backend_gen == generation {
                    this.store.images_px.forget(&key, token);
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }
}
