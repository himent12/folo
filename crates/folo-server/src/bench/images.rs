//! Serving benchmark images, rendered stress variants, and thumbnails with bounded single-flight LRU caches.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use folo_bench::{Condition, conditions};
use image::RgbImage;

use super::state::{ImageRecord, Slot, lock};
use crate::error::{Error, Result};
use crate::index::{read_image_with, write_atomic};
use crate::store::ImageData;
use crate::util::{Flight, fnv1a};

const RENDER_CACHE_BYTES: usize = 64 << 20;
const DECODED_CACHE_BYTES: usize = 64 << 20;

fn decode_err(e: impl std::fmt::Display) -> Error {
    Error::new(StatusCode::UNPROCESSABLE_ENTITY, "image_decode_failed", e.to_string())
}

struct FlightLru<V> {
    state: Mutex<FlightLruState<V>>,
    max_bytes: usize,
    size_of: fn(&V) -> usize,
}

struct FlightLruState<V> {
    lru: VecDeque<(String, Arc<V>)>,
    in_flight: HashMap<String, Arc<Flight<Result<Arc<V>>>>>,
}

impl<V> FlightLru<V> {
    fn new(max_bytes: usize, size_of: fn(&V) -> usize) -> Self {
        Self {
            state: Mutex::new(FlightLruState { lru: VecDeque::new(), in_flight: HashMap::new() }),
            max_bytes,
            size_of,
        }
    }

    fn touch(lru: &mut VecDeque<(String, Arc<V>)>, key: &str) -> Option<Arc<V>> {
        let hit = lru.remove(lru.iter().position(|(k, _)| k == key)?).expect("found");
        let val = hit.1.clone();
        lru.push_front(hit);
        Some(val)
    }

    #[cfg(test)]
    fn get_cached(&self, key: &str) -> Option<Arc<V>> {
        Self::touch(&mut lock(&self.state).lru, key)
    }

    fn forget_prefix(&self, prefix: &str) {
        let mut st = lock(&self.state);
        st.lru.retain(|(k, _)| !k.starts_with(prefix));
        st.in_flight.retain(|k, _| !k.starts_with(prefix));
    }

    fn get_or_compute(&self, key: String, mut compute: impl FnMut() -> Result<Arc<V>>) -> Result<Arc<V>> {
        struct Abort<'a, V>(&'a FlightLru<V>, String, Arc<Flight<Result<Arc<V>>>>, bool);
        impl<V> Drop for Abort<'_, V> {
            fn drop(&mut self) {
                if !self.3 {
                    let mut st = lock(&self.0.state);
                    if st.in_flight.get(&self.1).is_some_and(|c| Arc::ptr_eq(c, &self.2)) {
                        st.in_flight.remove(&self.1);
                    }
                    drop(st);
                    self.2.abort();
                }
            }
        }
        loop {
            let mine = {
                let mut st = lock(&self.state);
                if let Some(val) = Self::touch(&mut st.lru, &key) {
                    return Ok(val);
                }
                if let Some(flight) = st.in_flight.get(&key).cloned() {
                    drop(st);
                    if let Some(res) = flight.wait() {
                        return res;
                    }
                    continue;
                }
                let flight = Flight::new();
                st.in_flight.insert(key.clone(), flight.clone());
                flight
            };
            let mut guard = Abort(self, key.clone(), mine.clone(), false);
            let result = compute();
            {
                let mut st = lock(&self.state);
                if st.in_flight.get(&key).is_some_and(|c| Arc::ptr_eq(c, &mine)) {
                    st.in_flight.remove(&key);
                    if let Ok(val) = &result {
                        st.lru.retain(|(k, _)| *k != key);
                        st.lru.push_front((key, val.clone()));
                        let mut total = 0usize;
                        let keep = st
                            .lru
                            .iter()
                            .take_while(|(_, v)| {
                                total = total.saturating_add((self.size_of)(v));
                                total <= self.max_bytes
                            })
                            .count()
                            .max(1);
                        st.lru.truncate(keep);
                    }
                }
            }
            mine.finish(result.clone());
            guard.3 = true;
            return result;
        }
    }
}

/// Bounded single-flight LRU caches for rendered stress variants and decoded base images.
pub struct Renders {
    variants: FlightLru<Vec<u8>>,
    decoded: FlightLru<RgbImage>,
}

impl Default for Renders {
    fn default() -> Self {
        Self {
            variants: FlightLru::new(RENDER_CACHE_BYTES, Vec::len),
            decoded: FlightLru::new(DECODED_CACHE_BYTES, |img| img.as_raw().len()),
        }
    }
}

impl Renders {
    pub fn forget(&self, bench: &str) {
        let prefix = format!("{bench}/");
        self.variants.forget_prefix(&prefix);
        self.decoded.forget_prefix(&prefix);
    }

    fn base_image(&self, slot: &Slot, im: &ImageRecord) -> Result<Arc<RgbImage>> {
        self.decoded.get_or_compute(format!("{}/{}", slot.id, im.id), || {
            let path = slot.image_path(im);
            let bytes = std::fs::read(&path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    Error::new(
                        StatusCode::NOT_FOUND,
                        "image_not_found",
                        format!("{} no longer exists", path.display()),
                    )
                } else {
                    Error::internal(format!("reading {}: {e}", path.display()))
                }
            })?;
            Ok(Arc::new(conditions::decode(&bytes).map_err(decode_err)?))
        })
    }

    pub fn render(
        &self,
        slot: &Slot,
        im: &ImageRecord,
        condition: Condition,
        severity: u8,
        seed: u64,
    ) -> Result<Arc<Vec<u8>>> {
        if !(1..=folo_api::BENCH_SEVERITIES).contains(&severity) {
            return Err(decode_err(format!(
                "severity must be 1..={}, got {severity}",
                folo_api::BENCH_SEVERITIES
            )));
        }
        self.variants.get_or_compute(format!("{}/{}/{}/{severity}", slot.id, im.id, condition.id()), || {
            let base = self.base_image(slot, im)?;
            let seed = conditions::variant_seed(seed, &im.id, condition, severity);
            let (out, _) =
                conditions::apply(condition, severity, &base, &im.boxes, seed).map_err(decode_err)?;
            Ok(Arc::new(conditions::encode_jpeg(&out).map_err(decode_err)?))
        })
    }
}

pub fn image(
    renders: &Renders,
    slot: &Slot,
    im: &ImageRecord,
    seed: u64,
    variant: Option<(Condition, u8)>,
    thumb: Option<u32>,
    thumbs: &Path,
) -> Result<ImageData> {
    let save = |file: &Path, bytes: &[u8]| {
        if !slot.lock().deleted
            && let Err(e) = write_atomic(file, bytes)
        {
            tracing::warn!("caching thumbnail {}: {e}", file.display());
        }
    };
    let Some((condition, severity)) = variant else {
        let data = read_image_with(&slot.image_path(im), thumb, thumb.map(|_| thumbs), save)?;
        return Ok(ImageData { immutable: true, ..data });
    };
    let Some(side) = thumb else {
        let jpeg = renders.render(slot, im, condition, severity, seed)?;
        return Ok(ImageData { content_type: "image/jpeg", bytes: jpeg.to_vec(), immutable: true });
    };
    let key = format!("{}|{}|{}|{severity}|{side}", slot.id, im.id, condition.id());
    let cached: PathBuf = thumbs.join(format!("v{:016x}.jpg", fnv1a(key.as_bytes())));
    if let Ok(bytes) = std::fs::read(&cached) {
        return Ok(ImageData { content_type: "image/jpeg", bytes, immutable: true });
    }
    let jpeg = renders.render(slot, im, condition, severity, seed)?;
    let img = folo_data::decode(&jpeg).map_err(|e| Error::internal(e.to_string()))?;
    let long = img.width.max(img.height);
    let img = if side < long {
        let scale = side as f64 / long as f64;
        folo_data::resize::resize(
            &img,
            ((img.width as f64 * scale).round() as u32).max(1),
            ((img.height as f64 * scale).round() as u32).max(1),
        )
    } else {
        img
    };
    let bytes = folo_data::encode(&img, folo_data::ImageFormat::Jpeg(85))
        .map_err(|e| Error::internal(e.to_string()))?;
    save(&cached, &bytes);
    Ok(ImageData { content_type: "image/jpeg", bytes, immutable: true })
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::*;

    fn wait_parked<V>(cache: &FlightLru<V>, key: &str) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if cache.state.lock().unwrap().in_flight.get(key).is_some_and(|f| f.waiters() >= 1) {
                return true;
            }
            std::thread::yield_now();
        }
        false
    }

    #[test]
    fn the_render_cache_is_bounded_and_most_recent_first() {
        let r = Renders::default();
        let big = Arc::new(vec![0u8; RENDER_CACHE_BYTES / 2 + 1]);
        r.variants.get_or_compute("a/1".into(), || Ok(big.clone())).unwrap();
        r.variants.get_or_compute("a/2".into(), || Ok(big.clone())).unwrap();
        assert!(r.variants.get_cached("a/1").is_none() && r.variants.get_cached("a/2").is_some());
        r.variants.get_or_compute("b/1".into(), || Ok(Arc::new(vec![1, 2, 3]))).unwrap();
        assert!(r.variants.get_cached("a/2").is_some() && r.variants.get_cached("b/1").is_some());
        r.decoded.get_or_compute("a/img1".into(), || Ok(Arc::new(RgbImage::new(4, 4)))).unwrap();
        r.decoded.get_or_compute("b/img1".into(), || Ok(Arc::new(RgbImage::new(4, 4)))).unwrap();
        r.forget("a");
        assert!(r.variants.get_cached("a/2").is_none() && r.variants.get_cached("b/1").is_some());
        assert!(r.decoded.get_cached("a/img1").is_none() && r.decoded.get_cached("b/img1").is_some());
        r.variants.get_or_compute("c/1".into(), || Ok(Arc::new(vec![0u8; RENDER_CACHE_BYTES + 1]))).unwrap();
        assert!(r.variants.get_cached("c/1").is_some() && r.variants.get_cached("b/1").is_none());
    }

    #[test]
    fn flight_lru_deduplicates_runs_distinct_keys_in_parallel_and_recovers() {
        let (cache, calls) = (FlightLru::new(1024, Vec::len), AtomicUsize::new(0));
        let run_pair =
            |key: &'static str, panic_leader: bool, fallback: u8| -> (Option<Arc<Vec<u8>>>, Arc<Vec<u8>>) {
                let (entered, release) = (Barrier::new(2), Barrier::new(2));
                std::thread::scope(|s| {
                    let h1 = s.spawn(|| {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            cache
                                .get_or_compute(key.into(), || {
                                    calls.fetch_add(1, Ordering::SeqCst);
                                    entered.wait();
                                    release.wait();
                                    if panic_leader {
                                        panic!("render boom");
                                    }
                                    Ok(Arc::new(vec![7u8; 4]))
                                })
                                .unwrap()
                        }))
                        .ok()
                    });
                    entered.wait();
                    let h2 = s.spawn(|| {
                        cache
                            .get_or_compute(key.into(), || {
                                calls.fetch_add(1, Ordering::SeqCst);
                                Ok(Arc::new(vec![fallback]))
                            })
                            .unwrap()
                    });
                    let parked = wait_parked(&cache, key);
                    release.wait();
                    let out = (h1.join().unwrap(), h2.join().unwrap());
                    assert!(parked, "waiter did not park for {key}");
                    out
                })
            };
        let (v1, v2) = run_pair("b1/i1/defocus/1", false, 9);
        assert!(calls.load(Ordering::SeqCst) == 1 && Arc::ptr_eq(&v1.unwrap(), &v2));
        let (v1, v2) = run_pair("b1/i1/panic/1", true, 42);
        assert!(v1.is_none() && *v2 == vec![42]);

        let both = crate::util::Rendezvous::new();
        std::thread::scope(|s| {
            for k in ["b1/i1/haze/1", "b1/i1/haze/2"] {
                let (c, b) = (&cache, &both);
                s.spawn(move || {
                    let mut met = false;
                    c.get_or_compute(k.into(), || {
                        met = b.arrive(Duration::from_secs(5));
                        Ok(Arc::new(vec![1]))
                    })
                    .unwrap();
                    assert!(met, "distinct render keys did not run concurrently");
                });
            }
        });

        let (entered, release) = (Barrier::new(2), Barrier::new(2));
        std::thread::scope(|s| {
            let h = s.spawn(|| {
                cache
                    .get_or_compute("b2/i1/blur/1".into(), || {
                        entered.wait();
                        release.wait();
                        Ok(Arc::new(vec![5]))
                    })
                    .unwrap()
            });
            entered.wait();
            cache.forget_prefix("b2/");
            release.wait();
            assert_eq!(*h.join().unwrap(), vec![5]);
        });
        assert!(cache.get_cached("b2/i1/blur/1").is_none());
    }

    #[test]
    fn decoded_base_cache_matches_conditions_render_byte_for_byte() {
        let mut rgb = RgbImage::new(32, 24);
        for (x, y, p) in rgb.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 7) as u8, (y * 10) as u8, ((x + y) * 3) as u8]);
        }
        let raw = conditions::encode_jpeg(&rgb).unwrap();
        let boxes = vec![folo_api::BBox { class: 0, x1: 2.0, y1: 3.0, x2: 20.0, y2: 18.0 }];
        let seed = conditions::variant_seed(42, "0", Condition::Defocus, 2);
        let expected = conditions::render(&raw, Condition::Defocus, 2, &boxes, seed).unwrap().jpeg;
        let (out, _) =
            conditions::apply(Condition::Defocus, 2, &conditions::decode(&raw).unwrap(), &boxes, seed)
                .unwrap();
        assert_eq!(conditions::encode_jpeg(&out).unwrap(), expected);
    }
}
