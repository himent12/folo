//! Decoded-image cache (`RenderImage`s), LIFO fetch queue, and pixel conversion.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use folo_ui::RenderImage;
use image::{DynamicImage, GenericImageView};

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

/// Bounded LIFO image fetch queue: runs up to [`LoadQueue::MAX_IN_FLIGHT`] newest requests first.
pub struct LoadQueue<T> {
    waiting: BTreeMap<u64, (ImgKey, T)>,
    asked: HashMap<ImgKey, u64>,
    seq: u64,
    in_flight: usize,
    #[cfg(test)]
    pub started: Vec<ImgKey>,
}

impl<T> Default for LoadQueue<T> {
    fn default() -> Self {
        Self {
            waiting: BTreeMap::new(),
            asked: HashMap::new(),
            seq: 0,
            in_flight: 0,
            #[cfg(test)]
            started: Vec::new(),
        }
    }
}

impl<T> LoadQueue<T> {
    pub const MAX_IN_FLIGHT: usize = 8;

    /// Queue `job` for `key` as newest, replacing any already waiting job for `key`.
    pub fn push(&mut self, key: ImgKey, job: T) {
        self.seq += 1;
        if let Some(old) = self.asked.insert(key.clone(), self.seq) {
            self.waiting.remove(&old);
        }
        self.waiting.insert(self.seq, (key, job));
    }

    /// Promote a waiting `key` to newest; ignores in-flight or absent keys.
    pub fn touch(&mut self, key: &ImgKey) {
        let Some(at) = self.asked.get_mut(key) else { return };
        if *at == self.seq {
            return;
        }
        let Some(entry) = self.waiting.remove(&*at) else { return };
        self.seq += 1;
        *at = self.seq;
        self.waiting.insert(self.seq, entry);
    }

    /// Pop and start the newest waiting job satisfying `wanted` while under [`Self::MAX_IN_FLIGHT`].
    pub fn start_next(&mut self, mut wanted: impl FnMut(&ImgKey) -> bool) -> Option<(ImgKey, T)> {
        if self.in_flight >= Self::MAX_IN_FLIGHT {
            return None;
        }
        while let Some((_, (key, job))) = self.waiting.pop_last() {
            self.asked.remove(&key);
            if wanted(&key) {
                self.in_flight += 1;
                #[cfg(test)]
                self.started.push(key.clone());
                return Some((key, job));
            }
        }
        None
    }

    crate::impl_fns! {
        pub fn done(&mut self) => self.in_flight = self.in_flight.saturating_sub(1);
        pub fn clear(&mut self) => { self.waiting.clear(); self.asked.clear(); self.in_flight = 0; };
        pub fn in_flight(&self) -> usize => self.in_flight;
        #[cfg(test)]
        pub fn waiting(&self) -> usize => self.waiting.len();
    }
}

crate::struct_defaults! {
/// Decoded images evicted oldest-first past count (`BUDGET`) and byte (`BYTE_BUDGET`) caps.
pub struct ImageCache {
    pub slots: HashMap<ImgKey, ImgSlot>,
    order: VecDeque<ImgKey>,
    bytes: usize,
    byte_budget: usize = Self::BYTE_BUDGET,
    failures: HashMap<ImgKey, Failure>,
    next_token: u64,
    loading: HashMap<ImgKey, u64>,
    next_attempt: u64,
}
}

#[derive(Clone, Copy, Default)]
struct Failure {
    count: u32,
    token: u64,
}

crate::impl_fns! {
    fn image_bytes(img: &RenderImage) -> usize => img.as_bytes(0).map_or(0, <[u8]>::len);
    fn take_ready(s: ImgSlot) -> Option<Arc<RenderImage>> => if let ImgSlot::Ready(img) = s { Some(img) } else { None };
    /// Convert backend image data into a BGRA `RenderImage`.
    pub fn to_render_image(data: ImageData) -> Option<Arc<RenderImage>> => to_render_image_within(data, None);
    fn decode_image(data: ImageData) -> Option<DynamicImage> => match data { ImageData::Rgba { width, height, pixels } => image::RgbaImage::from_raw(width, height, pixels).map(Into::into), ImageData::Encoded(bytes) => decode_upright(&bytes) };
    /// Decode an encoded image upright into a BGRA `RenderImage`, with its size.
    pub fn upright_render(bytes: &[u8]) -> Option<(Arc<RenderImage>, u32, u32)> => { let img = decode_upright(bytes)?; let (w, h) = img.dimensions(); Some((render_image(img)?, w, h)) };
}

impl ImageCache {
    pub const BUDGET: usize = 600;
    pub const BYTE_BUDGET: usize = 768 << 20;
    pub const FULL_MAX_SIDE: u32 = 4096;
    pub const RETRIES: u32 = 3;

    crate::impl_fns! {
        #[cfg(test)]
        pub fn with_byte_budget(byte_budget: usize) -> Self => Self { byte_budget, ..Default::default() };
        pub fn get(&self, k: &ImgKey) -> Option<&ImgSlot> => self.slots.get(k);
        /// Current loading attempt token for `k` (`None` unless loading).
        pub fn attempt(&self, k: &ImgKey) -> Option<u64> => self.loading.get(k).copied();
        /// Clear all failed slots and reset automatic retry counts.
        pub fn forget_failed(&mut self) => { self.slots.retain(|_, s| !matches!(s, ImgSlot::Failed)); self.order.retain(|k| self.slots.contains_key(k)); self.failures.clear(); };
        /// Exponential backoff (2s, 8s, 32s) and failure token for `k`, or `None` past [`Self::RETRIES`].
        pub fn retry_delay(&self, k: &ImgKey) -> Option<(Duration, u64)> => { let f = self.failures.get(k).copied().unwrap_or_default(); (1..=Self::RETRIES).contains(&f.count).then(|| (Duration::from_secs(2 << (2 * (f.count - 1))), f.token)) };
        pub fn failed(&self, k: &ImgKey) -> bool => matches!(self.slots.get(k), Some(ImgSlot::Failed));
        fn drop_failed_slot(&mut self, k: &ImgKey) => { self.slots.remove(k); self.order.retain(|o| o != k); };
        /// Manual retry: drop failed slot and reset automatic retry budget.
        pub fn retry(&mut self, k: &ImgKey) => { if self.failed(k) { self.drop_failed_slot(k); } self.failures.remove(k); };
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
            let kind = if k.kind == ImgKind::Thumb { ImgKind::Full } else { ImgKind::Thumb };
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

/// Decode an encoded image applying JPEG EXIF orientation (matching `folo_data::decode`), in the file's own pixel format.
pub fn decode_upright(bytes: &[u8]) -> Option<DynamicImage> {
    let mut img = image::load_from_memory(bytes).ok()?;
    if let Some(o) = folo_data::jpeg_exif_orientation(bytes).and_then(image::metadata::Orientation::from_exif)
    {
        img.apply_orientation(o);
    }
    Some(img)
}

/// Give low-resolution world pixels crisp edges through the renderer's linear sampler.
/// Integer expansion is limited to a 256 px texture and never alters the session data.
pub(crate) fn world_frame_image(data: ImageData) -> Option<Arc<RenderImage>> {
    let img = decode_image(data)?.into_rgba8();
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let scale = (256 / w.max(h)).min(8);
    let img = if scale > 1 {
        image::imageops::resize(&img, w * scale, h * scale, image::imageops::FilterType::Nearest)
    } else {
        img
    };
    render_image(img.into())
}

/// [`to_render_image`], downscaled proportionally so the long side is at most `max_side`.
pub fn to_render_image_within(data: ImageData, max_side: Option<u32>) -> Option<Arc<RenderImage>> {
    let mut img = decode_image(data)?;
    if let Some(m) = max_side {
        let (w, h) = img.dimensions();
        let long = w.max(h);
        if long > m {
            let side = |v: u32| (u64::from(v) * u64::from(m) / u64::from(long)).max(1) as u32;
            img = image::imageops::thumbnail(&img.into_rgba8(), side(w), side(h)).into();
        }
    }
    render_image(img)
}

fn render_image(img: DynamicImage) -> Option<Arc<RenderImage>> {
    let (w, h) = img.dimensions();
    let px = match img {
        // Most photos: fill the four channels in one pass, in place of a conversion and then a swap.
        DynamicImage::ImageRgb8(rgb) => {
            let px: Vec<[u8; 4]> =
                rgb.as_raw().as_chunks::<3>().0.iter().map(|&[r, g, b]| [b, g, r, 255]).collect();
            px.into_flattened()
        }
        img => {
            let mut px = img.into_rgba8().into_raw();
            for p in px.as_chunks_mut::<4>().0 {
                p.swap(0, 2);
            }
            px
        }
    };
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
    fn load_queue_and_cache_eviction_and_backoff() {
        let mut q = LoadQueue::default();
        for i in 0..20 {
            q.push(thumb(i.to_string()), i);
        }
        let started: Vec<usize> = std::iter::from_fn(|| q.start_next(|_| true).map(|(_, j)| j)).collect();
        assert_eq!(started, (12..20).rev().collect::<Vec<_>>());
        assert_eq!((q.in_flight(), q.waiting()), (LoadQueue::<usize>::MAX_IN_FLIGHT, 12));
        q.done();
        assert_eq!(q.start_next(|k| k.image.parse::<usize>().unwrap() % 2 == 0).map(|(_, j)| j), Some(10));
        assert_eq!(q.waiting(), 10);
        q.clear();
        assert_eq!((q.in_flight(), q.waiting(), q.start_next(|_| true)), (0, 0, None));

        for i in 0..10 {
            q.push(thumb(i.to_string()), i);
        }
        assert_eq!(q.start_next(|_| true).map(|(_, j)| j), Some(9));
        for i in [3, 9, 42] {
            q.touch(&thumb(i.to_string()));
        }
        q.push(thumb("5"), 50);
        assert_eq!(q.waiting(), 9);
        let rest: Vec<usize> =
            std::iter::from_fn(|| (q.done(), q.start_next(|_| true).map(|(_, j)| j)).1).collect();
        assert_eq!(rest, [50, 3, 8, 7, 6, 4, 2, 1, 0]);
        assert_eq!(q.started.iter().filter(|k| **k == thumb("9")).count(), 1);

        let mut c = ImageCache::default();
        put(&mut c, thumb("a"), Some(render(1, 1)));
        put(&mut c, thumb("b"), None);
        assert!(c.begin(&thumb("c")) && c.clear().len() == 1);
        assert!(c.get(&thumb("a")).is_none() && c.get(&thumb("b")).is_none() && c.begin(&thumb("b")));
        assert_eq!(c.finish(thumb("c"), Some(render(1, 1))).len(), 1);

        let (mut c, k) = (ImageCache::default(), |d, i| key(d, i, ImgKind::Thumb));
        let other = render(20, 20);
        put(&mut c, k("ds", "a"), Some(render(10, 10)));
        put(&mut c, k("other", "a"), Some(other.clone()));
        put(&mut c, k("ds", "b"), None);
        assert!(c.begin(&k("ds", "c")) && c.forget_dataset("ds").len() == 1);
        assert!(c.get(&k("ds", "a")).is_none() && matches!(c.get(&k("other", "a")), Some(ImgSlot::Ready(_))));
        assert_eq!((c.bytes, c.attempt(&k("ds", "c")), c.loading.len()), (image_bytes(&other), None, 0));
        assert_eq!(c.finish(k("ds", "c"), Some(render(1, 1))).len(), 1);
        assert!(c.begin(&k("ds", "a")));
        put(&mut c, k("ds", "b"), None);
        assert_eq!(c.retry_delay(&k("ds", "b")).map(|(w, _)| w), Some(Duration::from_secs(2)));

        let (mut c, idx) = (ImageCache::default(), |i: usize| thumb(i.to_string()));
        for i in 0..=ImageCache::BUDGET {
            assert!(c.begin(&idx(i)));
        }
        c.finish(idx(ImageCache::BUDGET), None);
        assert!(c.get(&idx(0)).is_none() && c.slots.len() == ImageCache::BUDGET);
        c.finish(idx(0), None);
        assert!(c.get(&idx(0)).is_none() && c.slots.len() == ImageCache::BUDGET);
        put(&mut c, idx(ImageCache::BUDGET + 1), None);
        assert!(c.get(&idx(1)).is_none() && c.get(&idx(2)).is_some() && c.slots.len() == ImageCache::BUDGET);

        let mut c = ImageCache::default();
        assert!(c.begin(&idx(0)));
        let old = c.attempt(&idx(0)).unwrap();
        for i in 1..=ImageCache::BUDGET {
            put(&mut c, idx(i), None);
        }
        assert!(c.get(&idx(0)).is_none() && c.attempt(&idx(0)).is_none());
        assert!(c.begin(&idx(0)) && old != c.attempt(&idx(0)).unwrap());
        c.finish(idx(0), Some(render(1, 1)));
        assert_eq!((c.attempt(&idx(0)), c.loading.len()), (None, 0));
        assert!(c.begin(&idx(ImageCache::BUDGET + 1)) && c.loading.len() == 1);
        assert!(c.clear().len() == 1 && c.loading.is_empty());

        let (mut bc, fk) =
            (ImageCache::with_byte_budget(900), |i: usize| key("d", i.to_string(), ImgKind::Full));
        for i in 0..5 {
            assert_eq!(put(&mut bc, fk(i), Some(render(10, 10))).len(), usize::from(i >= 2), "image {i}");
            assert!(bc.bytes <= 900);
        }
        assert!(bc.get(&fk(2)).is_none() && matches!(bc.get(&fk(4)), Some(ImgSlot::Ready(_))));
        assert_eq!(put(&mut bc, fk(9), Some(render(20, 20))).len(), 2);
        assert!(matches!(bc.get(&fk(9)), Some(ImgSlot::Ready(_))) && bc.bytes == 1600);
        assert_eq!(
            (put(&mut bc, fk(10), Some(render(10, 10))).len(), bc.bytes, bc.clear().len(), bc.bytes),
            (1, 400, 1, 0)
        );

        let mut ord = ImageCache::with_byte_budget(5 * 400);
        for i in 0..30 {
            assert!(ord.begin(&fk(i)));
        }
        for i in [1, 3, 5, 7, 29, 0, 2, 4, 6, 21] {
            ord.finish(fk(i), Some(render(10, 10)));
            assert!(ord.bytes <= 5 * 400, "after {i}");
        }
        assert_eq!(
            (0..30).filter(|&i| matches!(ord.get(&fk(i)), Some(ImgSlot::Ready(_)))).collect::<Vec<_>>(),
            [5, 6, 7, 21, 29]
        );
        let seq: Vec<usize> = ord.order.iter().map(|k| k.image.parse().unwrap()).collect();
        assert!(seq.windows(2).all(|w| w[0] < w[1]), "{seq:?}");

        let mut c = ImageCache::default();
        put(&mut c, thumb("ok"), Some(render(1, 1)));
        put(&mut c, thumb("down"), None);
        assert!(c.begin(&thumb("loading")));
        c.forget_failed();
        assert!(
            c.get(&thumb("down")).is_none()
                && matches!(c.get(&thumb("ok")), Some(ImgSlot::Ready(_)))
                && matches!(c.get(&thumb("loading")), Some(ImgSlot::Loading))
                && c.begin(&thumb("down"))
                && c.order.len() == 3
        );

        let (mut c, k) = (ImageCache::default(), key("d", "i", ImgKind::Full));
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
        let mut tokens = vec![old, new];
        for want_s in [8u64, 32] {
            let (w, tok) = fail(&mut c).unwrap();
            assert_eq!(w.as_secs(), want_s);
            c.forget(&k, tok);
            tokens.push(tok);
        }
        assert!(fail(&mut c).is_none());
        for t in tokens {
            c.forget(&k, t);
        }
        assert!(c.failed(&k));
        c.retry(&k);
        assert!(c.get(&k).is_none() && fail(&mut c).unwrap().0.as_secs() == 2);

        let (t, f, mut c) = (thumb("i"), key("d", "i", ImgKind::Full), ImageCache::default());
        for _ in 0..=ImageCache::RETRIES {
            c.drop_failed_slot(&t);
            put(&mut c, t.clone(), None);
        }
        assert!(c.retry_delay(&t).is_none() && c.begin(&f));
        put(&mut c, thumb("j"), Some(render(1, 1)));
        assert!(c.failed(&t));
        c.finish(f.clone(), Some(render(1, 1)));
        assert!(c.get(&t).is_none());
        put(&mut c, t.clone(), None);
        assert_eq!(c.retry_delay(&t).unwrap().0.as_secs(), 2);
        assert!(matches!(c.get(&f), Some(ImgSlot::Ready(_))));
    }

    #[test]
    fn world_frame_and_render_image_scaling_bgra_and_exif() {
        let img = world_frame_image(ImageData::Rgba {
            width: 2,
            height: 1,
            pixels: vec![255, 0, 0, 255, 0, 0, 255, 255],
        })
        .unwrap();
        assert_eq!((img.size(0).width.0, img.size(0).height.0), (16, 8));
        assert_eq!(&img.as_bytes(0).unwrap()[28..36], &[0, 0, 255, 255, 255, 0, 0, 255]);
        let large =
            world_frame_image(ImageData::Rgba { width: 384, height: 192, pixels: vec![0; 384 * 192 * 4] })
                .unwrap();
        assert_eq!(large.size(0).width.0, 384);

        let dims = |w, h, cap| {
            let s = to_render_image_within(
                ImageData::Rgba { width: w, height: h, pixels: vec![7; (w * h * 4) as usize] },
                cap,
            )
            .unwrap()
            .size(0);
            (s.width.0, s.height.0)
        };
        assert_eq!(
            (
                dims(9000, 30, Some(ImageCache::FULL_MAX_SIDE)),
                dims(1, 20000, Some(4096)),
                dims(9000, 30, None)
            ),
            ((4096, 13), (1, 4096), (9000, 30))
        );
        let bgra =
            to_render_image(ImageData::Rgba { width: 1, height: 1, pixels: vec![10, 20, 30, 255] }).unwrap();
        assert_eq!(bgra.as_bytes(0).unwrap(), &[30, 20, 10, 255]);

        let mut img = folo_data::Image::new(48, 32, [240, 20, 20]);
        for (x, y, c) in [(24, 0, [20, 240, 20]), (0, 16, [20, 20, 240]), (24, 16, [240, 240, 20])] {
            img.fill_rect(x, y, 24, 16, c);
        }
        let jpeg = folo_data::encode(&img, folo_data::ImageFormat::Jpeg(95)).unwrap();
        for o in 1..=8u16 {
            let mut seg = b"Exif\0\0II\x2A\x00\x08\x00\x00\x00".to_vec();
            for v in [1u16, 0x0112, 3] {
                seg.extend_from_slice(&v.to_le_bytes());
            }
            seg.extend_from_slice(&1u32.to_le_bytes());
            seg.extend_from_slice(&o.to_le_bytes());
            seg.extend_from_slice(&[0; 6]);
            let bytes = [
                &jpeg[..2],
                &[0xFF, 0xE1][..],
                &((seg.len() + 2) as u16).to_be_bytes()[..],
                &seg[..],
                &jpeg[2..],
            ]
            .concat();
            let (engine, shown) =
                (folo_data::decode(&bytes).unwrap(), decode_upright(&bytes).unwrap().into_rgba8());
            assert_eq!(shown.dimensions(), (engine.width, engine.height), "orientation {o}");
            let rgb: Vec<u8> = shown.pixels().flat_map(|p| [p[0], p[1], p[2]]).collect();
            assert!(rgb == engine.data, "orientation {o}");
            let s = to_render_image(ImageData::Encoded(bytes)).unwrap().size(0);
            assert_eq!((s.width.0 as u32, s.height.0 as u32), (engine.width, engine.height));
        }
    }

    #[test]
    fn every_pixel_format_shows_the_same_colors_in_bgra() {
        let rgba = image::RgbaImage::from_fn(9, 5, |x, y| {
            image::Rgba([x as u8 * 28, y as u8 * 50, 255 - x as u8 * 11, if x % 3 == 0 { 90 } else { 255 }])
        });
        let img = DynamicImage::from(rgba);
        for img in [
            img.to_rgb8().into(),
            img.to_luma8().into(),
            img.to_luma_alpha8().into(),
            img.to_rgb16().into(),
            img.to_rgba16().into(),
            img,
        ] {
            let mut png = std::io::Cursor::new(Vec::new());
            img.write_to(&mut png, image::ImageFormat::Png).unwrap();
            let want: Vec<u8> = img.to_rgba8().pixels().flat_map(|p| [p[2], p[1], p[0], p[3]]).collect();
            let (shown, w, h) = upright_render(png.get_ref()).unwrap();
            assert_eq!((w, h, shown.as_bytes(0).unwrap()), (9, 5, &want[..]), "{:?}", img.color());
            let shown = to_render_image(ImageData::Encoded(png.into_inner())).unwrap();
            assert_eq!(shown.as_bytes(0).unwrap(), &want[..]);
        }
        assert!(upright_render(b"not an image").is_none());
    }

    /// Time from encoded bytes to a drawable image. The hash checks that two revisions give the same pixels. Run it by
    /// hand, in release: `cargo test --release -p folo-desktop bench_decode_images -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_decode_images() {
        use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
        println!("{:<22} {:>9} {:>9}  pixels", "image", "p50", "p95");
        for (name, w, h, format, rgba) in [
            ("thumb 320x240 jpeg", 320, 240, ImageFormat::Jpeg, false),
            ("1920x1280 jpeg", 1920, 1280, ImageFormat::Jpeg, false),
            ("4000x3000 jpeg", 4000, 3000, ImageFormat::Jpeg, false),
            ("1920x1280 png", 1920, 1280, ImageFormat::Png, false),
            ("1920x1280 png + alpha", 1920, 1280, ImageFormat::Png, true),
        ] {
            let px = |x: u32, y: u32| {
                let n = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77);
                [
                    (x * 255 / w) as u8,
                    (y * 255 / h) as u8,
                    ((x / 16 + y / 16) * 9) as u8 ^ (n >> 29) as u8,
                    255,
                ]
            };
            let img = DynamicImage::from(RgbaImage::from_fn(w, h, |x, y| Rgba(px(x, y))));
            let img = if rgba { img } else { img.to_rgb8().into() };
            let mut bytes = std::io::Cursor::new(Vec::new());
            img.write_to(&mut bytes, format).unwrap();
            let bytes = bytes.into_inner();
            let (mut times, mut hash) = (Vec::new(), 0u64);
            for _ in 0..if w < 1000 { 400 } else { 24 } {
                let data = ImageData::Encoded(bytes.clone());
                let start = std::time::Instant::now();
                let shown = to_render_image_within(data, Some(ImageCache::FULL_MAX_SIDE)).unwrap();
                times.push(start.elapsed());
                hash = shown.as_bytes(0).unwrap().iter().fold(0xcbf2_9ce4_8422_2325, |h: u64, b| {
                    (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01B3)
                });
            }
            times.sort_unstable();
            let ms = |i: usize| times[times.len() * i / 100].as_secs_f64() * 1000.;
            println!("{name:<22} {:>8.3}m {:>8.3}m  {hash:016x}", ms(50), ms(95));
        }
    }
}
