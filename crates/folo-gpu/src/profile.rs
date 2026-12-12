//! Per-kernel GPU timestamp profiling (`FOLO_GPU_PROFILE=1`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// Environment variable enabling per-kernel timestamp profiling (`FOLO_GPU_PROFILE=1`).
pub const ENV_PROFILE: &str = "FOLO_GPU_PROFILE";
pub(crate) const MAX_TIMED: u32 = 2048;

static ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TAG: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Clears the thread's profile tag when dropped, if this scope set it.
pub struct Scope(bool);

impl Drop for Scope {
    fn drop(&mut self) {
        if self.0 {
            TAG.with(|t| *t.borrow_mut() = None);
        }
    }
}

/// Tags dispatches encoded on this thread until dropped (outermost scope wins; no-op unless profiling).
pub fn scope(label: impl FnOnce() -> String) -> Scope {
    if !ENABLED.load(Ordering::Relaxed) {
        return Scope(false);
    }
    TAG.with(|t| {
        let mut t = t.borrow_mut();
        if t.is_some() {
            return Scope(false);
        }
        *t = Some(label());
        Scope(true)
    })
}

/// One row of [`crate::GpuContext::profile_take`].
#[derive(Clone, Debug, PartialEq)]
pub struct ProfileRow {
    /// `tag/kernel` (or the kernel name alone).
    pub label: String,
    /// Commands timed under this label.
    pub count: u64,
    /// Total GPU time in milliseconds.
    pub ms: f64,
}

pub(crate) struct Profiler {
    pub set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    period: f64,
    labels: Vec<String>,
    totals: HashMap<String, (u64, f64)>,
}

impl Profiler {
    pub fn features() -> wgpu::Features {
        wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
    }

    pub fn supported(adapter: &wgpu::Adapter) -> bool {
        adapter.features().contains(Self::features())
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let bytes = 8 * 2 * MAX_TIMED as u64;
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        ENABLED.store(true, Ordering::Relaxed);
        Self {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("folo-gpu profile"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * MAX_TIMED,
            }),
            resolve: buffer(
                "folo-gpu profile resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            read: buffer(
                "folo-gpu profile read",
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ),
            period: queue.get_timestamp_period() as f64,
            labels: Vec::new(),
            totals: HashMap::new(),
        }
    }

    pub fn begin(&mut self, kernel: &str) -> u32 {
        let label = TAG.with(|t| match t.borrow().as_deref() {
            Some(tag) => format!("{tag}/{kernel}"),
            None => kernel.to_string(),
        });
        self.labels.push(label);
        2 * (self.labels.len() as u32 - 1)
    }

    /// Number of timestamp pairs waiting for collection in the current batch.
    pub fn pending(&self) -> u32 {
        self.labels.len() as u32
    }

    pub fn resolve(&self, enc: &mut wgpu::CommandEncoder) -> Option<u64> {
        let n = self.pending();
        if n == 0 {
            return None;
        }
        enc.resolve_query_set(&self.set, 0..2 * n, &self.resolve, 0);
        let bytes = 16 * n as u64;
        enc.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, bytes);
        Some(bytes)
    }

    pub fn collect(&mut self, bytes: u64, wait: impl FnOnce() -> bool) {
        let slice = self.read.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        if wait()
            && let Ok(view) = slice.get_mapped_range()
        {
            let ticks: Vec<u64> = view.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
            for (label, t) in self.labels.drain(..).zip(ticks.as_chunks::<2>().0) {
                let e = self.totals.entry(label).or_default();
                e.0 += 1;
                e.1 += t[1].saturating_sub(t[0]) as f64 * self.period * 1e-6;
            }
        }
        self.discard_pending();
        self.read.unmap();
    }

    /// Forget the outstanding timestamp slots when device loss prevents readback.
    pub fn discard_pending(&mut self) {
        self.labels.clear();
    }

    pub fn take(&mut self) -> Vec<ProfileRow> {
        let mut rows: Vec<_> =
            self.totals.drain().map(|(label, (count, ms))| ProfileRow { label, count, ms }).collect();
        rows.sort_by(|a, b| b.ms.total_cmp(&a.ms).then_with(|| a.label.cmp(&b.label)));
        rows
    }
}
