//! Thread-local LRU cache for [`PathBuilder::build`] keyed by exact input words, bounded in bytes.
//! Owner tag: `"style"`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use crate::{BuiltPath, PathData, Pixels, Point, ScaledPixels};

const BUDGET: usize = 8 << 20;
const LOW_WATER: usize = BUDGET / 4 * 3;
const MAX_ENTRY: usize = BUDGET / 8;
/// Maximum scratch key capacity kept across `PathBuilder::build` calls on a thread (64 KB).
pub(crate) const MAX_SCRATCH_WORDS: usize = 16_384;
const SLOT: usize = std::mem::size_of::<(u64, Entry)>() + 1;
const ARC_HEADER: usize = std::mem::size_of::<usize>() * 2;

fn table_bytes(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let slots = match n {
        0..4 => 4,
        4..8 => 8,
        _ => (n * 8 / 7).next_power_of_two(),
    };
    slots * SLOT + 16
}

crate::impl_fns! {
    fn entry_bytes(key_words: usize, points: usize) -> usize => key_words * std::mem::size_of::<u32>() + ARC_HEADER + points * std::mem::size_of::<Point<Pixels>>();
    fn scaled_bytes(points: usize) -> usize => ARC_HEADER + std::mem::size_of::<PathData>() + points * std::mem::size_of::<Point<ScaledPixels>>();
    fn build_scaled(path: &BuiltPath<Pixels>, scale_factor: f32) -> Arc<PathData> => Arc::new(PathData::from_triangles(path.triangles.iter().map(|p| p.scale(scale_factor)).collect()));
    fn hash(key: &[u32]) -> u64 => key.iter().fold(0u64, |h, &w| (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95));
    /// Device-pixel [`PathData`] for `path` at `scale_factor`, reusing the cached scaled entry when present.
    pub(crate) fn scaled_path_data(path: &BuiltPath<Pixels>, scale_factor: f32) -> Arc<PathData> => CACHE.try_with(|c| c.borrow_mut().cache.scaled_path_data(path, scale_factor)).unwrap_or_else(|_| build_scaled(path, scale_factor));
    #[cfg(test)] pub(crate) fn stats() -> (usize, usize, u64) => CACHE.with_borrow(|c| (c.cache.entries.len(), c.cache.bytes(), c.cache.hits));
    #[cfg(test)] pub(crate) fn clear() => CACHE.with_borrow_mut(|c| *c = ThreadPathCache::default());
}

struct Entry {
    key: Box<[u32]>,
    path: BuiltPath<Pixels>,
    scaled: Option<(u32, Arc<PathData>)>,
    last_used: u64,
}

impl Entry {
    crate::impl_fns! {
        fn base_bytes(&self) -> usize => entry_bytes(self.key.len(), self.path.triangles.len());
        fn scaled_bytes(&self) -> usize => self.scaled.as_ref().map_or(0, |(_, data)| scaled_bytes(data.triangles.capacity()));
        fn bytes(&self) -> usize => self.base_bytes() + self.scaled_bytes();
    }
}

#[derive(Default)]
pub(crate) struct PathCache {
    entries: HashMap<u64, Entry>,
    heap: usize,
    clock: u64,
    hits: u64,
    evictions: u64,
}

#[derive(Default)]
struct ThreadPathCache {
    cache: PathCache,
    key_scratch: Vec<u32>,
}

thread_local! {
    static CACHE: RefCell<ThreadPathCache> = RefCell::new(ThreadPathCache::default());
}

impl PathCache {
    fn bytes(&self) -> usize {
        self.heap + table_bytes(self.entries.capacity())
    }

    fn get(&mut self, key: &[u32]) -> Option<BuiltPath<Pixels>> {
        self.clock += 1;
        let entry = self.entries.get_mut(&hash(key)).filter(|e| *e.key == *key)?;
        entry.last_used = self.clock;
        self.hits += 1;
        Some(entry.path.clone())
    }

    fn insert_slice(&mut self, key: &[u32], path: &mut BuiltPath<Pixels>) {
        let bytes = entry_bytes(key.len(), path.triangles.len());
        if bytes + SLOT > MAX_ENTRY {
            return;
        }
        self.clock += 1;
        let h = hash(key);
        path.cache_hash = Some(h);
        let entry = Entry { key: Box::from(key), path: path.clone(), scaled: None, last_used: self.clock };
        if let Some(old) = self.entries.insert(h, entry) {
            self.heap -= old.bytes();
        }
        self.heap += bytes;
        if self.bytes() > BUDGET {
            self.evict();
        }
    }

    fn scaled_path_data(&mut self, path: &BuiltPath<Pixels>, scale_factor: f32) -> Arc<PathData> {
        let Some(h) = path.cache_hash else {
            return build_scaled(path, scale_factor);
        };
        let scale_bits = scale_factor.to_bits();
        let Some(entry) =
            self.entries.get_mut(&h).filter(|e| Arc::ptr_eq(&e.path.triangles, &path.triangles))
        else {
            return build_scaled(path, scale_factor);
        };
        self.clock += 1;
        entry.last_used = self.clock;
        if let Some((bits, data)) = &entry.scaled
            && *bits == scale_bits
        {
            return Arc::clone(data);
        }
        let data = build_scaled(path, scale_factor);
        let extra = scaled_bytes(data.triangles.capacity());
        if entry.base_bytes() + extra + SLOT > MAX_ENTRY {
            return data;
        }
        let old_extra = entry.scaled_bytes();
        entry.scaled = Some((scale_bits, Arc::clone(&data)));
        self.heap = self.heap - old_extra + extra;
        if self.bytes() > BUDGET {
            self.evict();
        }
        data
    }

    /// Drops oldest entries until heap + 1.25x table headroom fits in [`LOW_WATER`], then shrinks the table.
    fn evict(&mut self) {
        self.evictions += 1;
        let mut by_age: Vec<(u64, u64)> = self.entries.iter().map(|(&h, e)| (e.last_used, h)).collect();
        by_age.sort_unstable();
        let mut left = self.entries.len();
        for (_, h) in by_age {
            if self.heap + table_bytes(left + left / 4 + 1) <= LOW_WATER {
                break;
            }
            if let Some(old) = self.entries.remove(&h) {
                self.heap -= old.bytes();
                left -= 1;
            }
        }
        self.entries.shrink_to_fit();
    }
}

struct ScratchGuard(Vec<u32>);
impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if self.0.capacity() > MAX_SCRATCH_WORDS {
            self.0 = Vec::new();
            return;
        }
        let _ = CACHE.try_with(|c| {
            if let Ok(mut state) = c.try_borrow_mut()
                && self.0.capacity() > state.key_scratch.capacity()
            {
                state.key_scratch = std::mem::take(&mut self.0);
            }
        });
    }
}

/// Returns a cached [`BuiltPath`] for `write_key` or builds and inserts it; errors and TLS teardown bypass cache.
pub(crate) fn cached<E>(
    write_key: impl FnOnce(&mut Vec<u32>),
    build: impl FnOnce() -> Result<BuiltPath<Pixels>, E>,
) -> Result<BuiltPath<Pixels>, E> {
    let Ok(scratch) = CACHE.try_with(|c| std::mem::take(&mut c.borrow_mut().key_scratch)) else {
        return build();
    };
    let mut guard = ScratchGuard(scratch);
    guard.0.clear();
    write_key(&mut guard.0);
    if let Some(hit) = CACHE.try_with(|c| c.borrow_mut().cache.get(&guard.0)).ok().flatten() {
        return Ok(hit);
    }
    let mut path = build()?;
    let _ = CACHE.try_with(|c| c.borrow_mut().cache.insert_slice(&guard.0, &mut path));
    Ok(path)
}

/// Per-thread byte-counting allocator over `System` for unit tests.
#[cfg(test)]
pub(crate) mod counting {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static LIVE: Cell<isize> = const { Cell::new(0) };
        static PEAK: Cell<isize> = const { Cell::new(0) };
    }

    fn add(bytes: isize) {
        let _ = LIVE.try_with(|live| {
            live.set(live.get() + bytes);
            let _ = PEAK.try_with(|peak| peak.set(peak.get().max(live.get())));
        });
    }

    crate::impl_fns! {
        pub fn live() -> isize => LIVE.with(Cell::get);
        pub fn peak() -> isize => PEAK.with(Cell::get);
        pub fn reset_peak() => PEAK.with(|peak| peak.set(live()));
    }

    struct Counting;
    #[global_allocator]
    static ALLOC: Counting = Counting;

    fn track(p: *mut u8, size: usize) -> *mut u8 {
        if !p.is_null() {
            add(size as isize);
        }
        p
    }

    // SAFETY: forwards to `System` with identical arguments; thread locals are const-init with no destructors.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: caller upholds `GlobalAlloc::alloc`.
            track(unsafe { System.alloc(layout) }, layout.size())
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            // SAFETY: caller upholds `GlobalAlloc::alloc_zeroed`.
            track(unsafe { System.alloc_zeroed(layout) }, layout.size())
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            add(-(layout.size() as isize));
            // SAFETY: `ptr` came from `System` with `layout`.
            unsafe { System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            // SAFETY: caller upholds `GlobalAlloc::realloc`.
            let p = track(unsafe { System.realloc(ptr, layout, new_size) }, new_size);
            if !p.is_null() {
                add(-(layout.size() as isize));
            }
            p
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PathBuilder, point, px};

    fn chart_line(n: usize, wiggle: f32, width: f32, dashed: bool) -> PathBuilder {
        let mut b = PathBuilder::stroke(px(width));
        if dashed {
            b = b.dash_array(&[px(4.), px(3.)]);
        }
        b.move_to(point(px(0.), px(50.)));
        for i in 1..n {
            let x = i as f32 * 3.;
            b.line_to(point(px(x), px(50. + (x * 0.37).sin() * 20. + wiggle)));
        }
        b
    }

    fn triangles(i: u32, n: usize) -> BuiltPath<Pixels> {
        BuiltPath::new(vec![point(px(i as f32), px(0.)); 3 * n], Default::default())
    }

    fn measure_peak(f: impl FnOnce()) -> usize {
        let before = counting::live();
        counting::reset_peak();
        f();
        (counting::peak() - before) as usize
    }

    fn assert_alloc_matches(c: &PathCache, base: isize, ctx: &str) {
        let held = (counting::live() - base) as usize;
        assert!(
            held <= c.bytes() && c.bytes() <= BUDGET && c.bytes() - held <= 64,
            "{held}/{} ({ctx})",
            c.bytes()
        );
    }

    fn fill_near_budget(c: &mut PathCache, margin: usize, tris: usize) -> Vec<BuiltPath<Pixels>> {
        let mut kept = Vec::new();
        for i in 0u32.. {
            if c.bytes() + margin >= BUDGET {
                break;
            }
            let mut path = triangles(i, tris);
            c.insert_slice(&[i], &mut path);
            kept.push(path);
        }
        assert_eq!(c.evictions, 0);
        kept
    }

    fn assert_heap(c: &PathCache) {
        assert_eq!(c.heap, c.entries.values().map(Entry::bytes).sum::<usize>());
    }

    #[test]
    fn hits_differences_scaled_data_and_zero_alloc_scratch() {
        clear();
        let builder = chart_line(200, 0., 1.5, false);
        let fresh = builder.clone().build_uncached().unwrap();
        let first = builder.clone().build().unwrap();
        let (hits, b, mut again) = (stats().2, builder.clone(), None);
        let peak = measure_peak(|| again = Some(b.build().unwrap()));
        let again = again.unwrap();
        assert!(peak == 0 && stats().2 == hits + 1 && first == fresh && again == fresh);
        assert!(Arc::ptr_eq(&first.triangles, &again.triangles));

        // Scaled path data sharing, scale change, and triangle mutation invalidation.
        let (d1, d2) = (scaled_path_data(&first, 1.5), scaled_path_data(&again, 1.5));
        assert!(
            Arc::ptr_eq(&d1, &d2) && d1.geometry_hash() == crate::raster::path::compute_geometry_hash(&d1)
        );
        let d3 = scaled_path_data(&again, 2.0);
        assert!(!Arc::ptr_eq(&d1, &d3) && d3.triangles.len() == first.triangles.len());
        assert!(Arc::ptr_eq(&d3, &scaled_path_data(&first, 2.0)));
        let mut mutated = again;
        mutated.triangles = Arc::from([point(px(1.), px(2.)), point(px(3.), px(4.)), point(px(5.), px(6.))]);
        let dm = scaled_path_data(&mutated, 2.0);
        assert!(!Arc::ptr_eq(&d3, &dm) && dm.triangles.len() == 3);

        // Any input difference (including -0.0) misses cache.
        clear();
        let base = chart_line(120, 0., 1.5, false);
        let _ = base.clone().build().unwrap();
        let poly = |x0: f32| {
            let mut f = PathBuilder::fill();
            f.add_polygon(&[point(px(x0), px(0.)), point(px(9.), px(0.)), point(px(0.), px(9.))], true);
            f
        };
        let (mut closed, mut moved) = (base.clone(), base.clone());
        closed.close();
        moved.translate(point(px(0.5), px(0.)));
        for v in [
            chart_line(120, 0.001, 1.5, false),
            chart_line(121, 0., 1.5, false),
            chart_line(120, 0., 2.0, false),
            chart_line(120, 0., 1.5, true),
            closed,
            moved,
            poly(0.),
            poly(-0.),
        ] {
            let h = stats().2;
            let got = v.clone().build().unwrap();
            assert!(stats().2 == h && got == v.build_uncached().unwrap());
        }

        // Scratch cap trim and alternating large hits under cap allocate zero bytes.
        clear();
        let _ = chart_line(6000, 0., 1.5, false).build().unwrap();
        assert_eq!(CACHE.with_borrow(|c| c.key_scratch.capacity()), 0);
        let (small, large) = (chart_line(3_330, 0., 1.5, false), chart_line(4_000, 0., 1.5, false));
        let _ = (small.clone().build().unwrap(), large.clone().build().unwrap());
        let cap = CACHE.with_borrow(|c| c.key_scratch.capacity());
        assert!(cap > 0 && cap <= MAX_SCRATCH_WORDS);
        assert_eq!(
            measure_peak(|| {
                let _ = (small.build().unwrap(), large.build().unwrap());
            }),
            0
        );

        // Thread-local teardown builds uncached without panicking.
        struct BuildsOnDrop(std::sync::mpsc::Sender<(bool, bool)>);
        impl Drop for BuildsOnDrop {
            fn drop(&mut self) {
                let gone = CACHE.try_with(|_| ()).is_err();
                let ok = std::panic::catch_unwind(|| chart_line(50, 0., 1.5, false).build().is_ok());
                let _ = self.0.send((gone, ok.unwrap_or(false)));
            }
        }
        thread_local! { static LATE: RefCell<Option<BuildsOnDrop>> = const { RefCell::new(None) }; }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            LATE.with_borrow_mut(|l| *l = Some(BuildsOnDrop(tx)));
            let _ = chart_line(50, 0., 1.5, false).build().unwrap();
        })
        .join()
        .unwrap();
        assert_eq!(rx.recv().unwrap(), (true, true));
    }

    #[test]
    fn budget_eviction_max_entry_and_allocator_accounting() {
        // Exact entry accounting and oversized entry rejection.
        let mut c = PathCache::default();
        let mut key = Vec::with_capacity(100_000);
        key.extend([1, 2, 3]);
        let mut path = triangles(1, 1);
        c.insert_slice(&key, &mut path);
        let e = c.entries.values().next().unwrap();
        assert!(std::mem::size_of_val(&*e.key) == 12 && e.path.triangles.len() == 3);
        assert!(Arc::ptr_eq(&e.path.triangles, &path.triangles) && c.heap == e.bytes() && c.bytes() < 1000);
        let mut c = PathCache::default();
        let mut big = triangles(1, MAX_ENTRY / std::mem::size_of::<Point<Pixels>>());
        assert!(measure_peak(|| c.insert_slice(&[7], &mut big)) < 1024 && c.entries.is_empty());

        // Single-pass eviction of a large path into a full cache + small-path hysteresis.
        let mut c = PathCache::default();
        let count = fill_near_budget(&mut c, 4096, 100).len() as u32;
        let mut big = triangles(0, MAX_ENTRY / std::mem::size_of::<Point<Pixels>>() / 6);
        c.insert_slice(&[u32::MAX], &mut big);
        assert!(c.evictions == 1 && c.bytes() <= LOW_WATER);
        assert_heap(&c);
        assert!(c.get(&[u32::MAX]).is_some() && c.get(&[count - 1]).is_some() && c.get(&[0]).is_none());

        let (mut c, mut key, mut i) = (PathCache::default(), [0u32; 22], 0u32);
        assert_eq!(entry_bytes(22, 6), 136 + ARC_HEADER);
        while c.evictions == 0 {
            key[0] = i;
            c.insert_slice(&key, &mut triangles(i, 2));
            i += 1;
        }
        for _ in 0..3000 {
            key[0] = i;
            c.insert_slice(&key, &mut triangles(i, 2));
            i += 1;
            assert!(c.bytes() <= BUDGET);
        }
        assert!(c.evictions <= 3);

        // Scaled entry allocator accounting, MAX_ENTRY guard, and BUDGET eviction.
        let base = counting::live();
        let (mut c, mut p) = (PathCache::default(), triangles(1, 50));
        c.insert_slice(&[1], &mut p);
        let d1 = c.scaled_path_data(&p, 1.5);
        assert_heap(&c);
        let d2 = c.scaled_path_data(&p, 2.0);
        assert!(!Arc::ptr_eq(&d1, &d2));
        drop((d1, d2, p));
        assert_alloc_matches(&c, base, "scaled");
        drop(c);
        assert_eq!(counting::live(), base);

        let mut c = PathCache::default();
        let mut large = triangles(7, (MAX_ENTRY * 3 / 4) / (3 * std::mem::size_of::<Point<Pixels>>()));
        c.insert_slice(&[7], &mut large);
        let heap_before = c.heap;
        let _ = c.scaled_path_data(&large, 1.5);
        assert!(
            c.entries.len() == 1
                && c.entries.values().next().unwrap().scaled.is_none()
                && c.heap == heap_before
        );

        let mut c = PathCache::default();
        for path in &fill_near_budget(&mut c, 32_768, 500) {
            let _ = c.scaled_path_data(path, 1.5);
            assert!(c.bytes() <= BUDGET);
            assert_heap(&c);
        }
        assert!(c.evictions >= 1);

        // End-to-end TLS budget + 300k-entry allocator bound.
        clear();
        for i in 0..200 {
            let _ = chart_line(800, i as f32, 1.5, false).build().unwrap();
            assert!(stats().1 <= BUDGET);
        }
        let (entries, bytes, hits) = stats();
        assert!(entries < 200 && bytes > BUDGET / 2);
        let _ = chart_line(800, 199., 1.5, false).build().unwrap();
        assert_eq!(stats().2, hits + 1);
        let _ = chart_line(800, 0., 1.5, false).build().unwrap();
        assert_eq!(stats().2, hits + 1);

        let (base, mut c, mut most) = (counting::live(), PathCache::default(), 0);
        for i in 0..300_000 {
            let mut path = triangles(i, 1);
            c.insert_slice(&[i], &mut path);
            drop(path);
            assert_alloc_matches(&c, base, "loop");
            most = most.max((counting::live() - base) as usize);
        }
        assert!(c.evictions >= 2 && most > BUDGET / 2);
        drop(c);
        assert_eq!(counting::live(), base);
    }
}
