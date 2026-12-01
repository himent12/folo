//! Decoded-image cache (`RenderImage`s keyed by dataset/image/size) and pixel conversion.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use folo_ui::RenderImage;

use crate::api::*;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ImgKind {
    Thumb,
    Full,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ImgKey {
    pub dataset: String,
    pub image: String,
    pub kind: ImgKind,
}

pub enum ImgSlot {
    Loading,
    Ready(Arc<RenderImage>),
    Failed,
}

/// Decoded images evicted oldest-first past count (`BUDGET`) and byte (`BYTE_BUDGET`) caps.
pub struct ImageCache {
    pub slots: HashMap<ImgKey, ImgSlot>,
    order: VecDeque<ImgKey>,
    bytes: usize,
    byte_budget: usize,
    failures: HashMap<ImgKey, Failure>,
    next_token: u64,
    loading: HashMap<ImgKey, u64>,
    next_attempt: u64,
}

#[derive(Clone, Copy, Default)]
struct Failure {
    count: u32,
    token: u64,
}

impl Default for ImageCache {
    fn default() -> Self {
        Self {
            slots: Default::default(),
            order: Default::default(),
            bytes: 0,
            byte_budget: Self::BYTE_BUDGET,
            failures: Default::default(),
            next_token: 0,
            loading: Default::default(),
            next_attempt: 0,
        }
    }
}

fn image_bytes(img: &RenderImage) -> usize {
    img.as_bytes(0).map_or(0, <[u8]>::len)
}

fn take_ready(s: ImgSlot) -> Option<Arc<RenderImage>> {
    if let ImgSlot::Ready(img) = s { Some(img) } else { None }
}

impl ImageCache {
    pub const BUDGET: usize = 600;
    pub const BYTE_BUDGET: usize = 768 << 20;
    pub const FULL_MAX_SIDE: u32 = 4096;
    pub const RETRIES: u32 = 3;

    #[cfg(test)]
    pub fn with_byte_budget(byte_budget: usize) -> Self {
        Self { byte_budget, ..Default::default() }
    }

    pub fn get(&self, k: &ImgKey) -> Option<&ImgSlot> {
        self.slots.get(k)
    }

    /// Mark `k` as loading; returns `false` if already present.
    pub fn begin(&mut self, k: &ImgKey) -> bool {
        if self.slots.contains_key(k) {
            return false;
        }
        self.slots.insert(k.clone(), ImgSlot::Loading);
        self.order.push_back(k.clone());
        self.loading.insert(k.clone(), self.next_attempt);
        self.next_attempt += 1;
        true
    }

    /// Current loading attempt token for `k` (`None` unless loading).
    pub fn attempt(&self, k: &ImgKey) -> Option<u64> {
        self.loading.get(k).copied()
    }

    /// Clear all slots and return decoded images to drop on the GPU.
    pub fn clear(&mut self) -> Vec<Arc<RenderImage>> {
        self.order.clear();
        self.failures.clear();
        self.loading.clear();
        self.bytes = 0;
        self.slots.drain().filter_map(|(_, s)| take_ready(s)).collect()
    }

    /// Evict all slots, attempts, and failure counts for `dataset`; returns freed images.
    pub fn forget_dataset(&mut self, dataset: &str) -> Vec<Arc<RenderImage>> {
        self.order.retain(|k| k.dataset != dataset);
        self.loading.retain(|k, _| k.dataset != dataset);
        self.failures.retain(|k, _| k.dataset != dataset);
        let gone: Vec<ImgKey> = self.slots.keys().filter(|k| k.dataset == dataset).cloned().collect();
        let freed: Vec<_> =
            gone.into_iter().filter_map(|k| self.slots.remove(&k).and_then(take_ready)).collect();
        self.bytes -= freed.iter().map(|img| image_bytes(img)).sum::<usize>();
        freed
    }

    /// Store a completed fetch; returns images evicted to stay within budget.
    pub fn finish(&mut self, k: ImgKey, img: Option<Arc<RenderImage>>) -> Vec<Arc<RenderImage>> {
        if !matches!(self.slots.get(&k), Some(ImgSlot::Loading)) {
            return img.into_iter().collect();
        }
        self.loading.remove(&k);
        self.bytes += img.as_deref().map_or(0, image_bytes);
        if img.is_some() {
            self.failures.remove(&k);
            let kind = match k.kind {
                ImgKind::Thumb => ImgKind::Full,
                ImgKind::Full => ImgKind::Thumb,
            };
            self.retry(&ImgKey { kind, ..k.clone() });
        } else {
            let f = self.failures.entry(k.clone()).or_default();
            f.count += 1;
            f.token = self.next_token;
            self.next_token += 1;
        }
        self.slots.insert(k.clone(), img.map_or(ImgSlot::Failed, ImgSlot::Ready));
        let mut evicted = Vec::new();
        // Keep `k` at its requested position in `order` while evicting oldest entries first.
        let mut kept = false;
        while self.order.len() + usize::from(kept) > Self::BUDGET
            || (self.bytes > self.byte_budget && self.order.len() + usize::from(kept) > 1)
        {
            let Some(old) = self.order.pop_front() else { break };
            if old == k {
                kept = true;
                continue;
            }
            self.failures.remove(&old);
            self.loading.remove(&old);
            if let Some(img) = self.slots.remove(&old).and_then(take_ready) {
                self.bytes -= image_bytes(&img);
                evicted.push(img);
            }
        }
        if kept {
            self.order.push_front(k);
        }
        evicted
    }

    /// Clear all failed slots and reset automatic retry counts.
    pub fn forget_failed(&mut self) {
        self.slots.retain(|_, s| !matches!(s, ImgSlot::Failed));
        self.order.retain(|k| self.slots.contains_key(k));
        self.failures.clear();
    }

    /// Exponential backoff (2s, 8s, 32s) and failure token for `k`, or `None` past [`Self::RETRIES`].
    pub fn retry_delay(&self, k: &ImgKey) -> Option<(Duration, u64)> {
        let f = self.failures.get(k).copied().unwrap_or_default();
        (1..=Self::RETRIES)
            .contains(&f.count)
            .then(|| (Duration::from_secs(2 << (2 * (f.count - 1))), f.token))
    }

    pub fn failed(&self, k: &ImgKey) -> bool {
        matches!(self.slots.get(k), Some(ImgSlot::Failed))
    }

    fn drop_failed_slot(&mut self, k: &ImgKey) {
        self.slots.remove(k);
        self.order.retain(|o| o != k);
    }

    /// Manual retry: drop failed slot and reset automatic retry budget.
    pub fn retry(&mut self, k: &ImgKey) {
        if self.failed(k) {
            self.drop_failed_slot(k);
        }
        self.failures.remove(k);
    }

    /// Timer-driven retry: drop failed slot if its latest failure still matches `token`.
    pub fn forget(&mut self, k: &ImgKey, token: u64) {
        if self.failed(k) && self.failures.get(k).is_some_and(|f| f.token == token) {
            self.drop_failed_slot(k);
            if self.failures.len() > Self::BUDGET {
                let slots = &self.slots;
                self.failures.retain(|o, _| o == k || slots.contains_key(o));
            }
        }
    }
}

/// Decode an encoded image applying JPEG EXIF orientation (matching `folo_data::decode`).
pub fn decode_upright(bytes: &[u8]) -> Option<image::RgbaImage> {
    let mut img = image::load_from_memory(bytes).ok()?;
    if let Some(o) = folo_data::jpeg_exif_orientation(bytes).and_then(image::metadata::Orientation::from_exif)
    {
        img.apply_orientation(o);
    }
    Some(img.to_rgba8())
}

/// Convert backend image data into a BGRA `RenderImage`.
pub fn to_render_image(data: ImageData) -> Option<Arc<RenderImage>> {
    to_render_image_within(data, None)
}

/// [`to_render_image`], downscaled proportionally so the long side is at most `max_side`.
pub fn to_render_image_within(data: ImageData, max_side: Option<u32>) -> Option<Arc<RenderImage>> {
    let mut img = match data {
        ImageData::Rgba { width, height, pixels } => image::RgbaImage::from_raw(width, height, pixels)?,
        ImageData::Encoded(bytes) => decode_upright(&bytes)?,
    };
    if let Some(m) = max_side {
        let (w, h) = img.dimensions();
        let long = w.max(h);
        if long > m {
            let side = |v: u32| (u64::from(v) * u64::from(m) / u64::from(long)).max(1) as u32;
            img = image::imageops::thumbnail(&img, side(w), side(h));
        }
    }
    let (w, h) = img.dimensions();
    let mut px = img.into_raw();
    for p in px.as_chunks_mut::<4>().0 {
        p.swap(0, 2);
    }
    Some(Arc::new(RenderImage::new(vec![image::Frame::new(image::RgbaImage::from_raw(w, h, px)?)])))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(dataset: &str, image: impl Into<String>, kind: ImgKind) -> ImgKey {
        ImgKey { dataset: dataset.into(), image: image.into(), kind }
    }

    fn thumb(i: impl Into<String>) -> ImgKey {
        key("d", i, ImgKind::Thumb)
    }

    fn render(w: u32, h: u32) -> Arc<RenderImage> {
        Arc::new(RenderImage::new(vec![image::Frame::new(image::RgbaImage::new(w, h))]))
    }

    fn put(c: &mut ImageCache, k: ImgKey, img: Option<Arc<RenderImage>>) -> Vec<Arc<RenderImage>> {
        assert!(c.begin(&k));
        c.finish(k, img)
    }

    #[test]
    fn image_cache_clear_forgets_slots_and_returns_images() {
        let mut c = ImageCache::default();
        put(&mut c, thumb("a"), Some(render(1, 1)));
        put(&mut c, thumb("b"), None);
        assert!(c.begin(&thumb("c")));
        assert_eq!(c.clear().len(), 1);
        assert!(c.get(&thumb("a")).is_none() && c.get(&thumb("b")).is_none());
        assert!(c.begin(&thumb("b")));
        assert_eq!(c.finish(thumb("c"), Some(render(1, 1))).len(), 1);
    }

    #[test]
    fn forgetting_a_dataset_keeps_the_others_and_drops_its_late_loads() {
        let mut c = ImageCache::default();
        let k = |d, i| key(d, i, ImgKind::Thumb);
        for (d, i) in [("ds", "a"), ("other", "a")] {
            put(&mut c, k(d, i), Some(render(1, 1)));
        }
        assert!(c.begin(&k("ds", "b")));
        assert_eq!(c.forget_dataset("ds").len(), 1);
        assert!(c.get(&k("ds", "a")).is_none() && c.get(&k("ds", "b")).is_none());
        assert!(matches!(c.get(&k("other", "a")), Some(ImgSlot::Ready(_))));
        assert_eq!(c.finish(k("ds", "b"), Some(render(1, 1))).len(), 1);
        assert!(c.begin(&k("ds", "a")));
    }

    #[test]
    fn forgetting_a_dataset_ends_its_bytes_attempts_and_failures() {
        let mut c = ImageCache::default();
        let k = |d, i| key(d, i, ImgKind::Thumb);
        let (mine, other) = (render(10, 10), render(20, 20));
        put(&mut c, k("ds", "a"), Some(mine));
        put(&mut c, k("other", "a"), Some(other.clone()));
        put(&mut c, k("ds", "b"), None);
        assert!(c.begin(&k("ds", "c")));
        assert_eq!(c.forget_dataset("ds").len(), 1);
        assert_eq!(c.bytes, image_bytes(&other));
        assert_eq!((c.attempt(&k("ds", "c")), c.loading.len()), (None, 0));
        put(&mut c, k("ds", "b"), None);
        assert_eq!(c.retry_delay(&k("ds", "b")).map(|(w, _)| w), Some(Duration::from_secs(2)));
    }

    #[test]
    fn cache_evicts_oldest_and_drops_late_completions() {
        let mut c = ImageCache::default();
        let k = |i: usize| thumb(i.to_string());
        for i in 0..=ImageCache::BUDGET {
            assert!(c.begin(&k(i)));
        }
        c.finish(k(ImageCache::BUDGET), None);
        assert!(c.get(&k(0)).is_none());
        c.finish(k(0), None);
        assert!(c.get(&k(0)).is_none());
        assert_eq!(c.slots.len(), ImageCache::BUDGET);
        put(&mut c, k(ImageCache::BUDGET + 1), None);
        assert!(c.get(&k(1)).is_none() && c.get(&k(2)).is_some());
        assert_eq!(c.slots.len(), ImageCache::BUDGET);
    }

    #[test]
    fn a_slot_evicted_and_asked_for_again_is_on_a_new_attempt() {
        let mut c = ImageCache::default();
        let k = |i: usize| thumb(i.to_string());
        assert!(c.begin(&k(0)));
        let old = c.attempt(&k(0)).expect("loading");
        for i in 1..=ImageCache::BUDGET {
            put(&mut c, k(i), None);
        }
        assert!(c.get(&k(0)).is_none() && c.attempt(&k(0)).is_none());
        assert!(c.begin(&k(0)));
        assert_ne!(old, c.attempt(&k(0)).expect("loading again"));
        c.finish(k(0), Some(render(1, 1)));
        assert_eq!((c.attempt(&k(0)), c.loading.len()), (None, 0));
        assert!(c.begin(&k(ImageCache::BUDGET + 1)));
        assert_eq!(c.loading.len(), 1);
        assert!(c.clear().len() == 1 && c.loading.is_empty());
    }

    #[test]
    fn big_images_are_held_within_a_byte_budget_keeping_the_newest() {
        let mut c = ImageCache::with_byte_budget(900);
        let k = |i: usize| key("d", i.to_string(), ImgKind::Full);
        for i in 0..5 {
            let evicted = put(&mut c, k(i), Some(render(10, 10)));
            assert_eq!(evicted.len(), usize::from(i >= 2), "image {i}");
            assert!(c.bytes <= 900);
        }
        assert!(c.get(&k(2)).is_none() && matches!(c.get(&k(4)), Some(ImgSlot::Ready(_))));
        assert_eq!(put(&mut c, k(9), Some(render(20, 20))).len(), 2);
        assert!(matches!(c.get(&k(9)), Some(ImgSlot::Ready(_))) && c.bytes == 1600);
        assert_eq!(put(&mut c, k(10), Some(render(10, 10))).len(), 1);
        assert_eq!(c.bytes, 400);
        assert_eq!(c.clear().len(), 1);
        assert_eq!(c.bytes, 0);
    }

    #[test]
    fn the_newest_asked_for_stays_whatever_order_the_loads_finish_in() {
        let mut c = ImageCache::with_byte_budget(5 * 400);
        let k = |i: usize| key("d", i.to_string(), ImgKind::Full);
        for i in 0..30 {
            assert!(c.begin(&k(i)));
        }
        for i in [1, 3, 5, 7, 29, 0, 2, 4, 6, 21] {
            c.finish(k(i), Some(render(10, 10)));
            assert!(c.bytes <= 5 * 400, "after {i}");
        }
        let ready: Vec<usize> =
            (0..30).filter(|&i| matches!(c.get(&k(i)), Some(ImgSlot::Ready(_)))).collect();
        assert_eq!(ready, [5, 6, 7, 21, 29]);
        let order: Vec<usize> = c.order.iter().map(|k| k.image.parse().unwrap()).collect();
        assert!(order.windows(2).all(|w| w[0] < w[1]), "{order:?}");
    }

    #[test]
    fn failures_are_forgotten_on_request_and_ready_images_kept() {
        let mut c = ImageCache::default();
        put(&mut c, thumb("ok"), Some(render(1, 1)));
        put(&mut c, thumb("down"), None);
        assert!(c.begin(&thumb("loading")));
        c.forget_failed();
        assert!(c.get(&thumb("down")).is_none());
        assert!(matches!(c.get(&thumb("ok")), Some(ImgSlot::Ready(_))));
        assert!(matches!(c.get(&thumb("loading")), Some(ImgSlot::Loading)));
        assert!(c.begin(&thumb("down")));
        assert_eq!(c.order.len(), 3);
    }

    #[test]
    fn a_retry_timer_set_for_an_older_failure_leaves_a_newer_one_alone() {
        let mut c = ImageCache::default();
        let k = key("d", "i", ImgKind::Full);
        let fail = |c: &mut ImageCache| {
            put(c, k.clone(), None);
            c.retry_delay(&k)
        };
        let (wait, old) = fail(&mut c).unwrap();
        assert_eq!(wait.as_secs(), 2);
        c.forget_failed();
        let (wait, new) = fail(&mut c).unwrap();
        assert_eq!(wait.as_secs(), 2);
        c.forget(&k, old);
        assert!(c.failed(&k));
        c.forget(&k, new);
        assert!(c.get(&k).is_none());
        let (_, second) = fail(&mut c).unwrap();
        c.forget(&k, second);
        let (_, third) = fail(&mut c).unwrap();
        c.forget(&k, third);
        assert!(fail(&mut c).is_none());
        for t in [old, new, second, third] {
            c.forget(&k, t);
        }
        assert!(c.failed(&k));
        c.retry(&k);
        assert!(c.get(&k).is_none());
        assert_eq!(fail(&mut c).unwrap().0.as_secs(), 2);
    }

    #[test]
    fn an_image_that_loads_at_one_size_has_its_other_size_asked_for_again() {
        let mut c = ImageCache::default();
        let (t, f) = (thumb("i"), key("d", "i", ImgKind::Full));
        for _ in 0..=ImageCache::RETRIES {
            c.drop_failed_slot(&t);
            put(&mut c, t.clone(), None);
        }
        assert!(c.retry_delay(&t).is_none());
        assert!(c.begin(&f));
        put(&mut c, thumb("j"), Some(render(1, 1)));
        assert!(c.failed(&t));
        c.finish(f.clone(), Some(render(1, 1)));
        assert!(c.get(&t).is_none());
        put(&mut c, t.clone(), None);
        assert_eq!(c.retry_delay(&t).unwrap().0.as_secs(), 2);
        assert!(matches!(c.get(&f), Some(ImgSlot::Ready(_))));
    }

    #[test]
    fn full_images_are_scaled_down_to_the_cap_keeping_their_aspect() {
        let data = || ImageData::Rgba { width: 9000, height: 30, pixels: vec![7; 9000 * 30 * 4] };
        let s = to_render_image_within(data(), Some(ImageCache::FULL_MAX_SIDE)).unwrap().size(0);
        assert_eq!((s.width.0, s.height.0), (4096, 13));
        let thin = ImageData::Rgba { width: 1, height: 20000, pixels: vec![7; 20000 * 4] };
        let s = to_render_image_within(thin, Some(4096)).unwrap().size(0);
        assert_eq!((s.width.0, s.height.0), (1, 4096));
        let s = to_render_image_within(data(), None).unwrap().size(0);
        assert_eq!((s.width.0, s.height.0), (9000, 30));
    }

    fn with_exif_orientation(jpeg: &[u8], orientation: u16) -> Vec<u8> {
        let mut seg = b"Exif\0\0II\x2A\x00\x08\x00\x00\x00".to_vec();
        for v in [1u16, 0x0112, 3] {
            seg.extend_from_slice(&v.to_le_bytes());
        }
        seg.extend_from_slice(&1u32.to_le_bytes());
        seg.extend_from_slice(&orientation.to_le_bytes());
        seg.extend_from_slice(&[0; 6]);
        let mut out = jpeg[..2].to_vec();
        out.extend_from_slice(&[0xFF, 0xE1]);
        out.extend_from_slice(&((seg.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&seg);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    #[test]
    fn an_exif_rotated_photo_is_shown_as_the_engine_sees_it() {
        let mut img = folo_data::Image::new(48, 32, [240, 20, 20]);
        img.fill_rect(24, 0, 24, 16, [20, 240, 20]);
        img.fill_rect(0, 16, 24, 16, [20, 20, 240]);
        img.fill_rect(24, 16, 24, 16, [240, 240, 20]);
        let jpeg = folo_data::encode(&img, folo_data::ImageFormat::Jpeg(95)).unwrap();
        for o in 1..=8u16 {
            let bytes = with_exif_orientation(&jpeg, o);
            let engine = folo_data::decode(&bytes).unwrap();
            let shown = decode_upright(&bytes).unwrap();
            assert_eq!(shown.dimensions(), (engine.width, engine.height), "orientation {o}");
            let rgb: Vec<u8> = shown.pixels().flat_map(|p| [p[0], p[1], p[2]]).collect();
            assert!(rgb == engine.data, "orientation {o}");
            let s = to_render_image(ImageData::Encoded(bytes)).unwrap().size(0);
            assert_eq!((s.width.0 as u32, s.height.0 as u32), (engine.width, engine.height));
        }
    }

    #[test]
    fn rgba_converts_to_bgra() {
        let img =
            to_render_image(ImageData::Rgba { width: 1, height: 1, pixels: vec![10, 20, 30, 255] }).unwrap();
        assert_eq!(img.as_bytes(0).unwrap(), &[30, 20, 10, 255]);
    }
}
