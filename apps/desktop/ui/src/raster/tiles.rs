//! 64x64 tile binning, occlusion cutting, tile-hash diffing, damage merging, and the renderer's
//! dedicated worker thread pool (`Pool`).

use super::items::{IRect, Item, finish, mix};
use crate::{Bounds, DevicePixels, point, size};
use std::{
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{Arc, Condvar, Mutex},
    thread::JoinHandle,
};

// ── Dedicated raster thread pool ────────────────────────────────────────────────────────────────────

type Job = dyn Fn() + Sync;

#[derive(Clone, Copy)]
struct JobPtr(*const Job);

// SAFETY: the pointee is `Sync`, and `Pool::run` keeps it alive until every worker finishes.
unsafe impl Send for JobPtr {}

#[derive(Default)]
struct PoolState {
    generation: u64,
    job: Option<JobPtr>,
    active: usize,
    panic: Option<Box<dyn std::any::Any + Send>>,
    shutdown: bool,
}

crate::impl_fns! {
    fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> => m.lock().unwrap_or_else(|e| e.into_inner());
    fn wait<'a, T>(cv: &Condvar, g: std::sync::MutexGuard<'a, T>) -> std::sync::MutexGuard<'a, T> => cv.wait(g).unwrap_or_else(|e| e.into_inner());
    fn tile_rect(t: usize, cols: i32, width: i32, height: i32) -> IRect => { let (tx, ty) = (t as i32 % cols, t as i32 / cols); IRect::new(tx * TILE, ty * TILE, ((tx + 1) * TILE).min(width), ((ty + 1) * TILE).min(height)) };
    fn reset_zero(v: &mut Vec<u32>, n: usize) => { v.clear(); v.resize(n, 0); };
}

#[derive(Default)]
struct Shared {
    state: Mutex<PoolState>,
    start: Condvar,
    done: Condvar,
}

/// Fixed set of parked worker threads running one job at a time.
pub(crate) struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    pub fn new(workers: usize) -> Self {
        let shared = Arc::new(Shared::default());
        let workers = (0..workers)
            .map(|i| {
                let shared = shared.clone();
                std::thread::Builder::new()
                    .name(format!("folo-ui-raster-{i}"))
                    .spawn(move || worker(&shared))
                    .expect("spawn a raster thread")
            })
            .collect();
        Self { shared, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    pub fn run<'a>(&self, job: &'a (dyn Fn() + Sync + 'a)) {
        let raw: *const (dyn Fn() + Sync + 'a) = job;
        // SAFETY: `run` waits until `active == 0` before returning, so workers cannot outlive `'a`.
        let ptr = JobPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn() + Sync + 'a), *const (dyn Fn() + Sync + 'static)>(raw)
        });
        {
            let mut s = lock(&self.shared.state);
            s.job = Some(ptr);
            s.active = self.workers.len();
            s.generation += 1;
        }
        self.shared.start.notify_all();
        let mine = catch_unwind(AssertUnwindSafe(job));
        let mut s = lock(&self.shared.state);
        while s.active > 0 {
            s = wait(&self.shared.done, s);
        }
        s.job = None;
        let theirs = s.panic.take();
        drop(s);
        if let Err(p) = mine {
            resume_unwind(p);
        }
        if let Some(p) = theirs {
            resume_unwind(p);
        }
    }
}

pub(crate) fn for_each<T: Send>(pool: Option<&Pool>, tasks: Vec<T>, f: &(dyn Fn(T) + Sync)) {
    match pool {
        Some(pool) if tasks.len() > 1 => {
            let queue = Mutex::new(tasks);
            pool.run(&|| loop {
                let Some(t) = lock(&queue).pop() else { break };
                f(t);
            });
        }
        _ => tasks.into_iter().for_each(f),
    }
}

fn worker(shared: &Shared) {
    let mut seen = 0;
    loop {
        let job = {
            let mut s = lock(&shared.state);
            while s.generation == seen && !s.shutdown {
                s = wait(&shared.start, s);
            }
            if s.shutdown {
                return;
            }
            seen = s.generation;
            s.job
        };
        let result = match job {
            // SAFETY: `Pool::run` keeps the job alive until `active` is decremented below.
            Some(JobPtr(p)) => catch_unwind(AssertUnwindSafe(|| unsafe { (*p)() })),
            None => Ok(()),
        };
        let mut s = lock(&shared.state);
        if let Err(p) = result {
            s.panic.get_or_insert(p);
        }
        s.active -= 1;
        if s.active == 0 {
            shared.done.notify_one();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        lock(&self.shared.state).shutdown = true;
        self.shared.start.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

// ── Tile grid, binning, diffing & damage merging ────────────────────────────────────────────────────

/// The tile edge in device pixels.
pub const TILE: i32 = 64;

/// Maximum drawable frame width/height in device pixels.
pub const MAX_SIDE: u32 = 1 << 21;

/// Maximum total tile-list entries (~1 GiB, well inside `u32`).
const MAX_ENTRIES: u64 = 1 << 28;

struct ListPtr(*mut u32);
// SAFETY: used only by `Tiles::bin_within`, whose threads write disjoint (tile, part) ranges.
unsafe impl Sync for ListPtr {}

#[inline]
fn count_items(counts: &mut [u32], items: &[Item], cols: usize) {
    for it in items {
        let [x0, y0, x1, y1] = it.tiles.map(|v| v as usize);
        for ty in y0..y1 {
            for c in &mut counts[ty * cols + x0..ty * cols + x1] {
                *c += 1;
            }
        }
    }
}

#[inline]
unsafe fn scatter_items(list: *mut u32, base: usize, cursor: &mut [u32], items: &[Item], cols: usize) {
    for (i, it) in items.iter().enumerate() {
        let [x0, y0, x1, y1] = it.tiles.map(|v| v as usize);
        for ty in y0..y1 {
            for c in &mut cursor[ty * cols + x0..ty * cols + x1] {
                // SAFETY: caller guarantees disjoint in-bounds slots per (tile, part).
                unsafe { list.add(*c as usize).write((base + i) as u32) };
                *c += 1;
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct Tiles {
    pub cols: i32,
    pub rows: i32,
    width: i32,
    height: i32,
    hashes: Vec<Option<u64>>,
    offsets: Vec<u32>,
    cursor: Vec<u32>,
    counts: Vec<u32>,
    list: Vec<u32>,
    start: Vec<u32>,
    occluded: Vec<bool>,
}

impl Tiles {
    pub fn resize(&mut self, width: u32, height: u32) -> bool {
        let (w, h) = (width as i32, height as i32);
        if w == self.width && h == self.height && !self.hashes.is_empty() {
            return false;
        }
        self.width = w;
        self.height = h;
        self.cols = (w + TILE - 1) / TILE;
        self.rows = (h + TILE - 1) / TILE;
        let n = (self.cols * self.rows) as usize;
        self.hashes = vec![None; n];
        self.start = vec![0; n];
        self.occluded = vec![false; n];
        true
    }

    crate::impl_fns! {
        pub(crate) fn invalidate(&mut self) => self.hashes.fill(None);
        pub(crate) fn len(&self) -> usize => (self.cols * self.rows) as usize;
        pub(crate) fn rect(&self, t: usize) -> IRect => tile_rect(t, self.cols, self.width, self.height);
        pub(crate) fn bin(&mut self, items: &[Item], parts: usize, pool: Option<&Pool>) -> usize => self.bin_within(items, parts, pool, MAX_ENTRIES);
        pub(crate) fn entries(&self, t: usize) -> (&[u32], bool) => (&self.list[self.start[t] as usize..self.offsets[t + 1] as usize], self.occluded[t]);
    }

    fn bin_within(&mut self, items: &[Item], parts: usize, pool: Option<&Pool>, limit: u64) -> usize {
        debug_assert!(limit <= u32::MAX as u64);
        let items = &items[..items.len().min(u32::MAX as usize)];
        let n = self.len();
        let cols = self.cols as usize;
        let parts = parts.clamp(1, items.len().max(1));
        let chunk = items.len().div_ceil(parts).max(1);

        reset_zero(&mut self.counts, parts * n);
        if parts == 1 {
            count_items(&mut self.counts[..n], items, cols);
        } else {
            let tasks: Vec<_> = self.counts.chunks_mut(n).zip(items.chunks(chunk)).collect();
            for_each(pool, tasks, &|(counts, items): (&mut [u32], &[Item])| count_items(counts, items, cols));
        }

        reset_zero(&mut self.offsets, n + 1);
        reset_zero(&mut self.cursor, parts * n);
        let mut run = 0u64;
        for t in 0..n {
            self.offsets[t] = run as u32;
            for p in 0..parts {
                self.cursor[p * n + t] = run as u32;
                run += self.counts[p * n + t] as u64;
            }
            if run > limit {
                let fit = fitting_items(items, limit).min(items.len().saturating_sub(1));
                return self.bin_within(&items[..fit], parts, pool, limit);
            }
        }
        self.offsets[n] = run as u32;
        reset_zero(&mut self.list, run as usize);

        if parts == 1 {
            // SAFETY: single thread, `cursor` ranges partition `0..self.list.len()`.
            unsafe { scatter_items(self.list.as_mut_ptr(), 0, &mut self.cursor[..n], items, cols) };
        } else {
            let list = ListPtr(self.list.as_mut_ptr());
            let tasks: Vec<_> = self
                .cursor
                .chunks_mut(n)
                .zip(items.chunks(chunk))
                .enumerate()
                .map(|(p, (c, it))| (p * chunk, c, it))
                .collect();
            for_each(pool, tasks, &|(base, cursor, items): (usize, &mut [u32], &[Item])| {
                let list = &list;
                // SAFETY: pass 1 counted exact disjoint (tile, part) ranges within `self.list`.
                unsafe { scatter_items(list.0, base, cursor, items, cols) };
            });
        }
        items.len()
    }

    pub fn diff(
        &mut self,
        items: &[Item],
        salt: u64,
        dirty: &mut Vec<u32>,
        parts: usize,
        pool: Option<&Pool>,
    ) {
        let n = self.len();
        let (cols, width, height) = (self.cols, self.width, self.height);
        let (offsets, list) = (&self.offsets, &self.list);
        let diff_slice = |first: usize,
                          hashes: &mut [Option<u64>],
                          start: &mut [u32],
                          occluded: &mut [bool],
                          out: &mut Vec<u32>| {
            for (j, ((hash, start), occ)) in
                hashes.iter_mut().zip(start.iter_mut()).zip(occluded.iter_mut()).enumerate()
            {
                let t = first + j;
                if diff_tile(t, cols, width, height, offsets, list, items, salt, hash, start, occ) {
                    out.push(t as u32);
                }
            }
        };
        if parts <= 1 || pool.is_none() {
            dirty.clear();
            diff_slice(0, &mut self.hashes, &mut self.start, &mut self.occluded, dirty);
            return;
        }
        let chunk = n.div_ceil(parts.max(1)).max(1);
        let found = Mutex::new(Vec::new());
        let tasks: Vec<_> = self
            .hashes
            .chunks_mut(chunk)
            .zip(self.start.chunks_mut(chunk))
            .zip(self.occluded.chunks_mut(chunk))
            .enumerate()
            .map(|(k, ((h, s), o))| (k * chunk, h, s, o))
            .collect();
        for_each(pool, tasks, &|(first, hashes, start, occluded)| {
            let mut mine = Vec::new();
            diff_slice(first, hashes, start, occluded, &mut mine);
            if !mine.is_empty() {
                lock(&found).push(mine);
            }
        });
        let mut found = found.into_inner().unwrap_or_else(|e| e.into_inner());
        found.sort_unstable_by_key(|v| v[0]);
        dirty.clear();
        for v in found {
            dirty.extend_from_slice(&v);
        }
    }

    /// Check the bounding rectangle of the animated items, in tile coordinates. Always redo the
    /// opaque cut from the full list, since fading a cover can expose items below it.
    pub fn diff_region(&mut self, items: &[Item], salt: u64, dirty: &mut Vec<u32>, region: IRect) {
        dirty.clear();
        for y in region.y0..region.y1 {
            for x in region.x0..region.x1 {
                let t = (y * self.cols + x) as usize;
                if diff_tile(
                    t,
                    self.cols,
                    self.width,
                    self.height,
                    &self.offsets,
                    &self.list,
                    items,
                    salt,
                    &mut self.hashes[t],
                    &mut self.start[t],
                    &mut self.occluded[t],
                ) {
                    dirty.push(t as u32);
                }
            }
        }
    }

    /// Merges ascending dirty tiles into rectangles: runs along rows, then matching spans down rows.
    pub fn damage(&self, dirty: &[u32]) -> Vec<Bounds<DevicePixels>> {
        let (mut done, mut open, mut next_open): (Vec<IRect>, Vec<IRect>, Vec<IRect>) = Default::default();
        let (mut i, mut ty) = (0, -1);
        while i < dirty.len() {
            let t = dirty[i] as i32;
            let row = t / self.cols;
            if row != ty {
                done.append(&mut open);
                if row != ty + 1 {
                    done.append(&mut next_open);
                } else {
                    std::mem::swap(&mut open, &mut next_open);
                }
                ty = row;
            }
            let mut j = i;
            while j + 1 < dirty.len()
                && dirty[j + 1] as i32 == dirty[j] as i32 + 1
                && dirty[j + 1] as i32 / self.cols == row
            {
                j += 1;
            }
            let (a, b) = (self.rect(t as usize), self.rect(dirty[j] as usize));
            let run = IRect::new(a.x0, a.y0, b.x1, a.y1);
            if let Some(k) = open.iter().position(|o| o.x0 == run.x0 && o.x1 == run.x1 && o.y1 == run.y0) {
                let mut o = open.swap_remove(k);
                o.y1 = run.y1;
                next_open.push(o);
            } else {
                next_open.push(run);
            }
            i = j + 1;
        }
        done.append(&mut open);
        done.append(&mut next_open);
        done.into_iter()
            .map(|r| {
                Bounds::new(
                    point(DevicePixels(r.x0), DevicePixels(r.y0)),
                    size(DevicePixels(r.width()), DevicePixels(r.height())),
                )
            })
            .collect()
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn diff_tile(
    t: usize,
    cols: i32,
    width: i32,
    height: i32,
    offsets: &[u32],
    list: &[u32],
    items: &[Item],
    salt: u64,
    hash: &mut Option<u64>,
    start: &mut u32,
    occ: &mut bool,
) -> bool {
    let rect = tile_rect(t, cols, width, height);
    let (b, e) = (offsets[t] as usize, offsets[t + 1] as usize);
    let (mut s, mut covered) = (b, false);
    for k in (b..e).rev() {
        if items[list[k] as usize].opaque.contains(&rect) {
            (s, covered) = (k, true);
            break;
        }
    }
    let mut h = mix(salt, covered as u64);
    for &i in &list[s..e] {
        h = mix(h, items[i as usize].sig);
    }
    let h = finish(h);
    *start = s as u32;
    *occ = covered;
    let changed = *hash != Some(h);
    if changed {
        *hash = Some(h);
    }
    changed
}

fn fitting_items(items: &[Item], limit: u64) -> usize {
    let mut total = 0u64;
    for (i, it) in items.iter().enumerate() {
        let [x0, y0, x1, y1] = it.tiles.map(u64::from);
        total += x1.saturating_sub(x0) * y1.saturating_sub(y0);
        if total > limit {
            return i;
        }
    }
    items.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    crate::impl_fns! { fn item(tiles: [u16; 4]) -> Item => Item { tiles, ..Item::default() }; }

    #[test]
    fn pool_for_each_binning_damage_and_parallel_diff() {
        let pool = Pool::new(3);
        for _ in 0..50 {
            let (next, sum) = (AtomicUsize::new(0), AtomicUsize::new(0));
            pool.run(&|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= 100 {
                    break;
                }
                sum.fetch_add(i, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 4950);
        }
        assert!(catch_unwind(AssertUnwindSafe(|| pool.run(&|| panic!("boom")))).is_err());
        let n = AtomicUsize::new(0);
        pool.run(&|| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), pool.threads());

        // for_each runs tasks concurrently even with a 1-worker pool.
        let p1 = Pool::new(1);
        let gate = (Mutex::new((0usize, false)), Condvar::new());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        for_each(Some(&p1), vec![0u8, 1], &|_| {
            let mut s = lock(&gate.0);
            s.0 += 1;
            if s.0 >= 2 {
                s.1 = true;
                gate.1.notify_all();
            } else {
                while !s.1 {
                    let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else { break };
                    let (g, wait) = gate.1.wait_timeout(s, rem).unwrap_or_else(|e| e.into_inner());
                    s = g;
                    if wait.timed_out() {
                        break;
                    }
                }
            }
            s.0 -= 1;
        });
        assert!(lock(&gate.0).1);

        // Binning limits, overflow protection, and fitting_items.
        let mut t = Tiles::default();
        t.resize(64 * 3, 64 * 2);
        let items = [item([0, 0, 3, 2]), item([0, 0, 0, 0]), item([0, 0, 3, 2]), item([0, 0, 3, 2])];
        fn slice(t: &Tiles, k: usize) -> &[u32] {
            &t.list[t.offsets[k] as usize..t.offsets[k + 1] as usize]
        }
        for parts in [1, 2, 4] {
            assert_eq!(t.bin_within(&items, parts, None, 15), 3);
            assert!(t.offsets[t.len()] == 12 && (0..t.len()).all(|k| slice(&t, k) == [0, 2]));
            assert_eq!(t.bin_within(&items, parts, None, 18), 4);
            assert!(t.list.len() == 18 && (0..t.len()).all(|k| slice(&t, k) == [0, 2, 3]));
        }
        assert!(t.bin_within(&items, 1, None, 5) == 0 && t.list.is_empty() && t.bin(&items, 2, None) == 4);
        let huge = vec![item([0, 0, 128, 128]); 262_144];
        assert!(
            fitting_items(&huge, u32::MAX as u64) == 262_143
                && fitting_items(&huge[..262_143], u32::MAX as u64) == 262_143
                && fitting_items(&huge, MAX_ENTRIES) == (MAX_ENTRIES / 16_384) as usize
        );

        // Damage rect merging and single-vs-parallel diff parity.
        t.resize(64 * 4, 64 * 3 + 10);
        let r: Vec<_> = t
            .damage(&[1, 2, 5, 6, 12])
            .iter()
            .map(|b| (b.origin.x.0, b.origin.y.0, b.size.width.0, b.size.height.0))
            .collect();
        assert!(
            r.len() == 2
                && r.contains(&(64, 0, 128, 128))
                && r.contains(&(0, 192, 64, 10))
                && t.damage(&[0, 8]).len() == 2
        );

        let pool2 = Pool::new(2);
        let items = [
            Item { tiles: [0, 0, 3, 2], opaque: IRect::new(0, 0, 64, 64), sig: 11, ..Item::default() },
            Item { tiles: [1, 0, 3, 2], opaque: IRect::EMPTY, sig: 29, ..Item::default() },
            Item { tiles: [2, 1, 3, 2], opaque: IRect::new(128, 64, 192, 128), sig: 47, ..Item::default() },
        ];
        let (mut s, mut p) = (Tiles::default(), Tiles::default());
        s.resize(192, 128);
        p.resize(192, 128);
        s.bin(&items, 1, None);
        p.bin(&items, 2, Some(&pool2));
        let diff_both =
            |s: &mut Tiles, p: &mut Tiles, items: &[Item], ds: &mut Vec<u32>, dp: &mut Vec<u32>| {
                s.diff(items, 7, ds, 1, None);
                p.diff(items, 7, dp, 2, Some(&pool2));
            };
        let (mut ds, mut dp) = (vec![99], vec![99]);
        diff_both(&mut s, &mut p, &items, &mut ds, &mut dp);
        assert!(ds == [0, 1, 2, 3, 4, 5] && ds == dp && (0..s.len()).all(|k| s.entries(k) == p.entries(k)));
        diff_both(&mut s, &mut p, &items, &mut ds, &mut dp);
        assert!(ds.is_empty() && dp.is_empty());
        let mut changed = items;
        changed[2].sig = 999;
        diff_both(&mut s, &mut p, &changed, &mut ds, &mut dp);
        assert!(ds == [5] && ds == dp);
    }
}
