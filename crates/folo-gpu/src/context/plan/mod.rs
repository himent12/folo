//! Frozen dispatch lists and forward plans ([`Frozen`], [`Plan`]).

mod alias;

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use folo_core::{DType, Shape, TensorId};

use self::alias::{BufferSlot, LiveInterval, alias_internal_intervals};
use super::binds::{FxHashMap, FxMap, FxSet, id_of};
use super::{GpuContext, TracedKind, TracedOp};
use crate::error::{GpuError, Result};
use crate::lock_unpoison;
use crate::memory_budget::AllocationKind;
use crate::pipeline::UNIFORM_SLOT;
use crate::pool::Retired;

/// Plans a context keeps at most (LRU evicted).
pub const MAX_PLANS: usize = 32;
/// Default total bytes cached plans in one context may pin (LRU evicted; scales up on discrete GPUs).
pub const MAX_PLAN_BYTES: u64 = 1 << 30;
/// Default maximum bytes a single plan may pin (scales up on discrete GPUs).
pub const MAX_PLAN_BYTES_EACH: u64 = MAX_PLAN_BYTES / 4;

const MAX_PLAN_BYTES_CAP: u64 = 4 << 30;
const MAX_PLAN_BYTES_EACH_CAP: u64 = 1 << 30;
const DEFAULT_PLAN_FLUSH_EVERY: u32 = 512;
const DYNAMIC_BIND_CACHE_WAYS: usize = 8;

/// Computes `(max_total_bytes, max_each_bytes)` for cached forward plans given adapter `dedicated_bytes`
/// and whether the adapter is a discrete GPU (`wgpu::DeviceType::DiscreteGpu`).
/// Scales on discrete GPUs (`1..=4 GiB` total, `256 MiB..=1 GiB` per plan) while keeping the conservative
/// `(MAX_PLAN_BYTES, MAX_PLAN_BYTES_EACH)` caps on integrated GPUs, WebGPU, or unknown VRAM.
pub(crate) fn plan_byte_limits(dedicated_bytes: u64, is_discrete: bool) -> (u64, u64) {
    if !is_discrete || dedicated_bytes == 0 {
        return (MAX_PLAN_BYTES, MAX_PLAN_BYTES_EACH);
    }
    let total = (dedicated_bytes / 4).clamp(MAX_PLAN_BYTES, MAX_PLAN_BYTES_CAP);
    let each = (dedicated_bytes / 8).clamp(MAX_PLAN_BYTES_EACH, MAX_PLAN_BYTES_EACH_CAP).min(total);
    (total, each)
}

static RECORDING: AtomicUsize = AtomicUsize::new(0);
static NEXT_PLAN_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static REC: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

pub(crate) struct Recorder {
    ctx: usize,
    ops: Vec<TracedOp>,
    /// Pooled buffers taken during recording, keyed by `id_of(buf)`: sorted op indices where taken.
    /// Stores only IDs (never `wgpu::Buffer` handles) so unused buffers evicted from the pool are freed
    /// immediately; tracking each take's `ops.len()` splits pool-recycled uses of one buffer into distinct
    /// logical lifetimes for static liveness aliasing.
    taken: FxMap<Vec<usize>>,
    tainted: Option<&'static str>,
    epoch: u64,
}

pub(crate) struct RecordGuard(());

impl RecordGuard {
    pub(crate) fn finish(self) -> Recorder {
        let rec = REC.with(|r| r.borrow_mut().take()).expect("recording");
        RECORDING.fetch_sub(1, Ordering::Relaxed);
        std::mem::forget(self);
        rec
    }
}

impl Drop for RecordGuard {
    fn drop(&mut self) {
        if REC.with(|r| r.borrow_mut().take()).is_some() {
            RECORDING.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

fn with_recorder(ctx: &GpuContext, f: impl FnOnce(&mut Recorder)) {
    if RECORDING.load(Ordering::Relaxed) == 0 {
        return;
    }
    let key = ctx.key();
    REC.with(|r| {
        if let Some(rec) = r.borrow_mut().as_mut().filter(|rec| rec.ctx == key) {
            f(rec);
        }
    });
}

#[derive(Clone)]
enum Buf {
    Fixed(wgpu::Buffer, Option<wgpu::BufferSize>),
    Input(usize),
    Output(usize),
}

impl Buf {
    fn bind_size(&self) -> Option<wgpu::BufferSize> {
        match self {
            Self::Fixed(_, size) => *size,
            Self::Input(_) | Self::Output(_) => None,
        }
    }
}

enum Bind {
    Static(wgpu::BindGroup),
    Dynamic(usize),
}

enum Step {
    Dispatch { pipeline_id: u64, pipeline: wgpu::ComputePipeline, bind: Bind, offset: u32, groups: [u32; 3] },
    Copy { src: Buf, src_off: u64, dst: Buf, dst_off: u64, len: u64 },
    Clear { buf: Buf, bytes: u64 },
}

struct DynamicBind {
    layout: wgpu::BindGroupLayout,
    buffers: Vec<Buf>,
    /// Indices into `buffers` that are `Buf::Input(_)` or `Buf::Output(_)`.
    dyn_slots: Vec<usize>,
}

fn resolve_buf<'a>(
    buf: &'a Buf,
    inputs: &[&'a wgpu::Buffer],
    results: &[&'a wgpu::Buffer],
) -> &'a wgpu::Buffer {
    match buf {
        Buf::Fixed(b, _) => b,
        Buf::Input(k) => inputs[*k],
        Buf::Output(k) => results[*k],
    }
}

fn storage_binding<'a>(
    buffer: &'a wgpu::Buffer,
    size: Option<wgpu::BufferSize>,
) -> wgpu::BindingResource<'a> {
    match size {
        Some(size) if size.get() < buffer.size() => {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: Some(size) })
        }
        _ => buffer.as_entire_binding(),
    }
}

enum BufRole {
    Input(usize),
    External,
    Output(usize),
    Internal(usize),
}

/// Traced operations frozen for direct replay ([`GpuContext::freeze`], [`GpuContext::replay_frozen`]).
pub struct Frozen {
    steps: Vec<Step>,
    dynamic: Vec<DynamicBind>,
    uniform: Option<wgpu::Buffer>,
}

impl Frozen {
    /// Number of operations in the frozen list.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Whether the frozen list is empty.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

pub(crate) struct PlanOutput {
    pub dtype: DType,
    pub shape: Shape,
}

/// Fixed-cap N-way MRU bind-group cache for one dynamic step, avoiding `create_bind_group()` thrashing
/// when pooled input/output buffers rotate across replays.
#[derive(Default)]
struct DynamicBindCache {
    entries: Vec<(Vec<wgpu::Buffer>, Vec<u64>, Arc<wgpu::BindGroup>)>,
}

impl DynamicBindCache {
    fn clear(&mut self) {
        self.entries.clear();
    }

    fn retire(&mut self, ids: &FxSet) {
        self.entries.retain(|(_, entry_ids, _)| !entry_ids.iter().any(|id| ids.contains(id)));
    }
}

type LastBinds = Vec<DynamicBindCache>;
type BucketKey = (u64, wgpu::BufferUsages);

pub(crate) struct Plan {
    pub id: u64,
    frozen: Frozen,
    pub signature: Vec<u64>,
    pub input_min_sizes: Vec<u64>,
    pub output_sizes: Vec<u64>,
    pub results: Vec<PlanOutput>,
    pub state_ids: Vec<TensorId>,
    pub state_versions: Vec<u64>,
    pub verified_epoch: AtomicU64,
    /// Exclusive bytes pinned by this plan (aliased internal slots + uniform buffer).
    pub bytes: u64,
    pub epoch: u64,
    last: std::sync::Mutex<LastBinds>,
    _internal: Vec<wgpu::Buffer>,
}

pub(crate) struct PlanStore {
    entries: Vec<StoreEntry>,
    seen: FxSet,
    refused: FxSet,
    tick: u64,
    max_bytes: u64,
    max_bytes_each: u64,
}

impl Default for PlanStore {
    fn default() -> Self {
        Self::new(0, false)
    }
}

struct StoreEntry {
    owner: u64,
    key: u64,
    plan: Arc<Plan>,
    used: u64,
}

impl PlanStore {
    pub(crate) fn new(dedicated_bytes: u64, is_discrete: bool) -> Self {
        let (max_bytes, max_bytes_each) = plan_byte_limits(dedicated_bytes, is_discrete);
        Self {
            entries: Vec::new(),
            seen: FxSet::default(),
            refused: FxSet::default(),
            tick: 0,
            max_bytes,
            max_bytes_each,
        }
    }

    pub(crate) fn limits(&self) -> (u64, u64) {
        (self.max_bytes, self.max_bytes_each)
    }

    pub(crate) fn get(&mut self, owner: u64, key: u64) -> Option<Arc<Plan>> {
        self.tick += 1;
        let tick = self.tick;
        self.entries.iter_mut().find(|e| e.owner == owner && e.key == key).map(|e| {
            e.used = tick;
            e.plan.clone()
        })
    }

    pub(crate) fn second_sighting(&mut self, owner: u64, key: u64) -> bool {
        let k = id_of(&(owner, key));
        if self.refused.contains(&k) {
            return false;
        }
        if self.seen.remove(&k) {
            return true;
        }
        if self.seen.len() >= 1024 {
            self.seen.clear();
        }
        self.seen.insert(k);
        false
    }

    pub(crate) fn owner_len(&self, owner: u64) -> usize {
        self.entries.iter().filter(|e| e.owner == owner).count()
    }

    pub(crate) fn evict_owner_to(&mut self, owner: u64, max_plans: usize) -> Vec<Arc<Plan>> {
        let mut evicted = Vec::new();
        while self.owner_len(owner) > max_plans {
            let lru = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.owner == owner)
                .min_by_key(|(_, e)| e.used)
                .map(|(i, _)| i)
                .expect("owner has entries above cap");
            evicted.push(self.entries.swap_remove(lru).plan);
        }
        evicted
    }

    pub(crate) fn insert(
        &mut self,
        owner: u64,
        key: u64,
        plan: Plan,
        owner_cap: Option<usize>,
    ) -> (bool, Vec<Arc<Plan>>) {
        let mut evicted = Vec::new();
        if let Some(pos) = self.entries.iter().position(|e| e.owner == owner && e.key == key) {
            evicted.push(self.entries.swap_remove(pos).plan);
        }
        if owner_cap == Some(0) || plan.bytes > self.max_bytes_each || plan.bytes > self.max_bytes {
            return (false, evicted);
        }
        if let Some(cap) = owner_cap {
            evicted.extend(self.evict_owner_to(owner, cap.saturating_sub(1)));
        }
        while self.entries.len() >= MAX_PLANS || self.bytes() + plan.bytes > self.max_bytes {
            let lru = (0..self.entries.len()).min_by_key(|&i| self.entries[i].used).expect("not empty");
            evicted.push(self.entries.swap_remove(lru).plan);
        }
        self.tick += 1;
        self.entries.push(StoreEntry { owner, key, plan: Arc::new(plan), used: self.tick });
        (true, evicted)
    }

    pub(crate) fn snapshot(&self) -> Vec<Arc<Plan>> {
        self.entries.iter().map(|e| e.plan.clone()).collect()
    }

    pub(crate) fn refuse(&mut self, owner: u64, key: u64) {
        if self.refused.len() >= 1024 {
            self.refused.clear();
        }
        self.refused.insert(id_of(&(owner, key)));
    }

    pub(crate) fn remove(&mut self, owner: u64, key: u64) {
        self.entries.retain(|e| e.owner != owner || e.key != key);
    }

    pub(crate) fn remove_owner(&mut self, owner: u64) {
        self.entries.retain(|e| e.owner != owner);
    }

    pub(crate) fn drain(&mut self) -> (u64, Vec<Arc<Plan>>) {
        let bytes = self.bytes();
        let plans = self.entries.drain(..).map(|e| e.plan).collect();
        self.seen.clear();
        self.refused.clear();
        (bytes, plans)
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.plan.bytes).sum()
    }
}

impl GpuContext {
    fn key(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    pub(crate) fn record_begin(&self) -> Option<RecordGuard> {
        REC.with(|r| {
            let mut r = r.borrow_mut();
            if r.is_some() {
                return None;
            }
            *r = Some(Recorder {
                ctx: self.key(),
                ops: Vec::new(),
                taken: FxMap::default(),
                tainted: None,
                epoch: self.plan_epoch(),
            });
            RECORDING.fetch_add(1, Ordering::Relaxed);
            Some(RecordGuard(()))
        })
    }

    pub(crate) fn recording(&self) -> bool {
        let mut on = false;
        with_recorder(self, |_| on = true);
        on
    }

    pub(super) fn record_op(&self, op: TracedOp) {
        with_recorder(self, |rec| rec.ops.push(op));
    }

    pub(super) fn record_taken(&self, buf: &wgpu::Buffer) {
        with_recorder(self, |rec| {
            let id = id_of(buf);
            let op_idx = rec.ops.len();
            let takes = rec.taken.entry(id).or_default();
            if takes.last().copied() != Some(op_idx) {
                takes.push(op_idx);
            }
        });
    }

    pub(super) fn record_taint(&self, why: &'static str) {
        with_recorder(self, |rec| {
            rec.tainted.get_or_insert(why);
        });
    }

    pub(crate) fn plan_epoch(&self) -> u64 {
        self.inner.plan_epoch.load(Ordering::Relaxed)
    }

    pub(super) fn bump_plan_epoch(&self) {
        self.inner.plan_epoch.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn plans(&self) -> std::sync::MutexGuard<'_, PlanStore> {
        lock_unpoison(&self.inner.plans)
    }

    /// Whether forward plans are enabled for this context.
    pub fn forward_plans(&self) -> bool {
        self.inner.plans_on.load(Ordering::Relaxed)
    }

    /// Clears all stored plans and empties each drained plan's dynamic bind-group cache after
    /// dropping the `plans` lock so no lingering `Arc<Plan>` clone keeps dynamic binds alive.
    pub(super) fn clear_plans(&self) -> u64 {
        let (bytes, plans) = self.plans().drain();
        for plan in plans {
            for cache in lock_unpoison(&plan.last).iter_mut() {
                cache.clear();
            }
        }
        bytes
    }

    /// Enables or disables forward plans (disabling clears all stored plans).
    pub fn set_forward_plans(&self, on: bool) {
        self.inner.plans_on.store(on, Ordering::Relaxed);
        if !on {
            self.clear_plans();
        }
    }

    /// `(count, pinned_bytes)` of plans currently kept in this context.
    pub fn plan_stats(&self) -> (usize, u64) {
        let s = self.plans();
        (s.len(), s.bytes())
    }

    /// `(max_total_bytes, max_each_bytes)` forward-plan byte caps active for this context.
    pub fn plan_byte_limits(&self) -> (u64, u64) {
        self.plans().limits()
    }

    #[cfg(test)]
    pub(crate) fn plan_internal_buffers(&self) -> usize {
        self.plans().entries.iter().map(|e| e.plan._internal.len()).sum()
    }

    #[cfg(test)]
    pub(crate) fn plan_dynamic_bind_entries(&self) -> usize {
        let plans = self.plans().snapshot();
        plans.iter().map(|p| lock_unpoison(&p.last).iter().map(|c| c.entries.len()).sum::<usize>()).sum()
    }

    #[cfg(test)]
    pub(crate) fn plan_dynamic_bind_holds_id(&self, id: u64) -> bool {
        let plans = self.plans().snapshot();
        plans.iter().any(|p| {
            lock_unpoison(&p.last).iter().any(|c| c.entries.iter().any(|(_, ids, _)| ids.contains(&id)))
        })
    }

    /// Freezes traced operations into a [`Frozen`] list for [`GpuContext::replay_frozen`].
    pub fn freeze(&self, ops: &[TracedOp]) -> Result<Frozen> {
        self.freeze_mapped(ops, |_, b| Buf::Fixed(b.clone(), None))
    }

    fn uniform_bytes(&self, ops: &[TracedOp]) -> Result<u64> {
        let align = UNIFORM_SLOT.max(self.inner.caps.uniform_align as u64);
        let dispatches = ops.iter().filter(|o| matches!(o.kind, TracedKind::Dispatch { .. })).count() as u64;
        dispatches
            .checked_mul(align)
            .ok_or_else(|| GpuError::Limit("freeze: uniform buffer size overflow".into()))
    }

    fn freeze_mapped(&self, ops: &[TracedOp], map: impl Fn(usize, &wgpu::Buffer) -> Buf) -> Result<Frozen> {
        let align = UNIFORM_SLOT.max(self.inner.caps.uniform_align as u64);
        let size = self.uniform_bytes(ops)?;
        let uniform = if size > 0 {
            if size > self.inner.caps.max_buffer_size {
                return Err(GpuError::Limit(self.limit_diagnostic(size, AllocationKind::Buffer)));
            }
            if size > u32::MAX as u64 || usize::try_from(size).is_err() {
                return Err(GpuError::Limit(format!(
                    "freeze: uniform buffer of {size} bytes exceeds dynamic offset limit"
                )));
            }
            Some(self.try_create_buf_oom(
                "folo-gpu plan params",
                size,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                false,
            )?)
        } else {
            None
        };
        let mut bytes = vec![0u8; size as usize];
        let mut steps = Vec::with_capacity(ops.len());
        let mut dynamic = Vec::new();
        let mut slot = 0u64;
        for (op_idx, op) in ops.iter().enumerate() {
            steps.push(match &op.kind {
                TracedKind::Dispatch { kernel, buffers, params } => {
                    let u = uniform.as_ref().expect("a dispatch makes the buffer");
                    let mapped: Vec<Buf> = buffers.iter().map(|b| map(op_idx, b)).collect();
                    let all_fixed = mapped.iter().all(|b| matches!(b, Buf::Fixed(_, _)));
                    let bind = if all_fixed {
                        self.inner.stats.bind_groups.fetch_add(1, Ordering::Relaxed);
                        Bind::Static(super::binds::create_with(
                            &self.inner.device,
                            &kernel.layout,
                            u,
                            mapped.len(),
                            |i| match &mapped[i] {
                                Buf::Fixed(b, sz) => storage_binding(b, *sz),
                                _ => unreachable!(),
                            },
                        ))
                    } else {
                        let dyn_slots = mapped
                            .iter()
                            .enumerate()
                            .filter_map(|(i, b)| (!matches!(b, Buf::Fixed(_, _))).then_some(i))
                            .collect();
                        dynamic.push(DynamicBind {
                            layout: kernel.layout.clone(),
                            buffers: mapped,
                            dyn_slots,
                        });
                        Bind::Dynamic(dynamic.len() - 1)
                    };
                    bytes[slot as usize..(slot + UNIFORM_SLOT) as usize].copy_from_slice(params.bytes());
                    let offset = slot as u32;
                    slot += align;
                    Step::Dispatch {
                        pipeline_id: kernel.pipeline_id,
                        pipeline: kernel.pipeline.clone(),
                        bind,
                        offset,
                        groups: op.groups,
                    }
                }
                TracedKind::Copy { src, src_off, dst, dst_off, len } => Step::Copy {
                    src: map(op_idx, src),
                    src_off: *src_off,
                    dst: map(op_idx, dst),
                    dst_off: *dst_off,
                    len: *len,
                },
                TracedKind::Clear { buf, bytes } => Step::Clear { buf: map(op_idx, buf), bytes: *bytes },
            });
        }
        if let Some(u) = &uniform {
            let _write = self.device_use()?;
            self.inner.queue.write_buffer(u, 0, &bytes);
        }
        Ok(Frozen { steps, dynamic, uniform })
    }

    /// Retires evicted pool buffers from every cached plan's dynamic bind-group cache.
    /// Snapshots `Arc<Plan>` under `plans`, drops `plans`, then locks each `plan.last` leaf mutex
    /// independently so `plans` is never held across `plan.last` (and must never be called under `batch`).
    pub(super) fn retire_plan_dynamic_binds(&self, retired: &Retired) {
        if matches!(retired, Retired::None) {
            return;
        }
        let plans = self.plans().snapshot();
        for plan in plans {
            let mut caches = lock_unpoison(&plan.last);
            match retired {
                Retired::None => unreachable!(),
                Retired::All => caches.iter_mut().for_each(DynamicBindCache::clear),
                Retired::Some(ids) => caches.iter_mut().for_each(|c| c.retire(ids)),
            }
        }
    }

    /// Encodes a [`Frozen`] list into the open command batch.
    pub fn replay_frozen(&self, f: &Frozen) {
        let mut b = self.lock_for_submit();
        self.encode_steps(&mut b, f, &[], &[], None);
    }

    fn encode_steps<'a>(
        &'a self,
        b: &mut super::batch::LockedBatch<'a>,
        f: &Frozen,
        inputs: &[&wgpu::Buffer],
        results: &[&wgpu::Buffer],
        last: Option<&std::sync::Mutex<LastBinds>>,
    ) {
        let every = self.inner.flush_every.load(Ordering::Relaxed);
        let override_on = self.inner.flush_every_override.load(Ordering::Relaxed);
        let plan_every = if override_on { every } else { DEFAULT_PLAN_FLUSH_EVERY };
        // Keep the replay flush threshold local so `b.limit` (eager batching head-start) is never mutated.
        let mut replay_limit = if override_on { b.limit.min(plan_every) } else { plan_every };
        for step in &f.steps {
            match step {
                Step::Dispatch { pipeline_id, pipeline, bind, offset, groups } => {
                    let dyn_bg = match bind {
                        Bind::Static(_) => None,
                        Bind::Dynamic(i) => {
                            let d = &f.dynamic[*i];
                            let last_mutex = last.expect("dynamic bind requires plan cache");
                            let hit = {
                                let mut caches = lock_unpoison(last_mutex);
                                let cache = &mut caches[*i];
                                let hit_pos = cache.entries.iter().position(|(held, _, _)| {
                                    held.len() == d.dyn_slots.len()
                                        && held.iter().zip(&d.dyn_slots).all(|(h, &slot)| {
                                            h == resolve_buf(&d.buffers[slot], inputs, results)
                                        })
                                });
                                hit_pos.map(|pos| {
                                    if pos > 0 {
                                        cache.entries[..=pos].rotate_right(1);
                                    }
                                    cache.entries[0].2.clone()
                                })
                            };
                            let bg = if let Some(bg) = hit {
                                bg
                            } else {
                                let u = f.uniform.as_ref().expect("a dispatch makes the buffer");
                                let bg = Arc::new(super::binds::create_with(
                                    &self.inner.device,
                                    &d.layout,
                                    u,
                                    d.buffers.len(),
                                    |j| {
                                        storage_binding(
                                            resolve_buf(&d.buffers[j], inputs, results),
                                            d.buffers[j].bind_size(),
                                        )
                                    },
                                ));
                                self.inner.stats.bind_groups.fetch_add(1, Ordering::Relaxed);
                                let bufs: Vec<wgpu::Buffer> = d
                                    .dyn_slots
                                    .iter()
                                    .map(|&slot| resolve_buf(&d.buffers[slot], inputs, results).clone())
                                    .collect();
                                let entry_ids: Vec<u64> = bufs.iter().map(id_of).collect();
                                let mut caches = lock_unpoison(last_mutex);
                                let cache = &mut caches[*i];
                                if let Some(pos) = cache.entries.iter().position(|(held, _, _)| held == &bufs)
                                {
                                    if pos > 0 {
                                        cache.entries[..=pos].rotate_right(1);
                                    }
                                    cache.entries[0].2.clone()
                                } else {
                                    if cache.entries.len() == DYNAMIC_BIND_CACHE_WAYS {
                                        cache.entries.pop();
                                    }
                                    cache.entries.insert(0, (bufs, entry_ids, bg.clone()));
                                    bg
                                }
                            };
                            Some(bg)
                        }
                    };
                    let bind_ref: &wgpu::BindGroup = match bind {
                        Bind::Static(g) => g,
                        Bind::Dynamic(_) => dyn_bg.as_deref().expect("dynamic bind populated"),
                    };
                    self.prepare_pass(b, *pipeline_id, pipeline);
                    let pass = b.pass.as_mut().expect("pass");
                    pass.set_bind_group(0, bind_ref, &[*offset]);
                    pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                    self.inner.stats.dispatches.fetch_add(1, Ordering::Relaxed);
                }
                Step::Copy { src, src_off, dst, dst_off, len } => self.encoder(b).copy_buffer_to_buffer(
                    resolve_buf(src, inputs, results),
                    *src_off,
                    resolve_buf(dst, inputs, results),
                    *dst_off,
                    *len,
                ),
                Step::Clear { buf, bytes } => {
                    self.encoder(b).clear_buffer(resolve_buf(buf, inputs, results), 0, Some(*bytes))
                }
            }
            b.dispatches += 1;
            if b.dispatches >= replay_limit {
                if self.submit(b).is_none() {
                    break;
                }
                replay_limit = plan_every;
            }
        }
    }

    pub(crate) fn build_plan(
        &self,
        rec: Recorder,
        inputs: &[wgpu::Buffer],
        outputs: &[wgpu::Buffer],
        externals: &[wgpu::Buffer],
    ) -> std::result::Result<Plan, String> {
        if let Some(why) = rec.tainted {
            return Err(format!("the call made {why}"));
        }
        let ext: FxMap<&wgpu::Buffer> = externals.iter().map(|b| (id_of(b), b)).collect();
        let dummy = self.dummy();
        if inputs.iter().any(|inp| inp == dummy || ext.get(&id_of(inp)).is_some_and(|e| *e == inp)) {
            return Err("an input shares a buffer with a listed external tensor".into());
        }
        if externals.iter().any(|b| rec.taken.contains_key(&id_of(b))) {
            return Err("a listed external tensor was allocated during the call".into());
        }
        let classify = |buf: &wgpu::Buffer, id: u64, op_idx: usize| -> Option<BufRole> {
            if let Some(k) = inputs.iter().position(|inp| inp == buf) {
                return Some(BufRole::Input(k));
            }
            if buf == dummy || ext.get(&id).is_some_and(|e| *e == buf) {
                return Some(BufRole::External);
            }
            let takes = rec.taken.get(&id)?;
            let gen_idx = takes.partition_point(|&t| t <= op_idx).checked_sub(1)?;
            if gen_idx + 1 == takes.len()
                && let Some(k) = outputs.iter().position(|o| o == buf)
            {
                return Some(BufRole::Output(k));
            }
            Some(BufRole::Internal(gen_idx))
        };
        let mut seen_bufs: FxMap<wgpu::Buffer> = FxMap::default();
        let mut internal_by_gen: FxHashMap<(u64, usize), usize> = FxHashMap::default();
        let mut internal_bufs: Vec<wgpu::Buffer> = Vec::new();
        let mut intervals: Vec<LiveInterval> = Vec::new();
        let mut output_written = vec![false; outputs.len()];
        let mut input_min_sizes = vec![0u64; inputs.len()];
        let mut output_min_sizes = vec![0u64; outputs.len()];
        for (op_idx, op) in rec.ops.iter().enumerate() {
            let mut visit = |buf: &wgpu::Buffer, min_end: u64| -> std::result::Result<(), String> {
                let id = id_of(buf);
                if let Some(known) = seen_bufs.get(&id) {
                    if known != buf {
                        return Err("two buffers share an id".into());
                    }
                } else {
                    seen_bufs.insert(id, buf.clone());
                }
                match classify(buf, id, op_idx) {
                    Some(BufRole::Input(k)) => input_min_sizes[k] = input_min_sizes[k].max(min_end),
                    Some(BufRole::External) => {}
                    Some(BufRole::Output(k)) => {
                        output_written[k] = true;
                        output_min_sizes[k] = output_min_sizes[k].max(min_end);
                    }
                    Some(BufRole::Internal(gen_idx)) => {
                        if let Some(&idx) = internal_by_gen.get(&(id, gen_idx)) {
                            intervals[idx].last_use = op_idx;
                        } else {
                            let idx = internal_bufs.len();
                            internal_bufs.push(buf.clone());
                            intervals.push(LiveInterval {
                                size: buf.size(),
                                usage: buf.usage(),
                                first_use: op_idx,
                                last_use: op_idx,
                            });
                            internal_by_gen.insert((id, gen_idx), idx);
                        }
                    }
                    None => {
                        return Err(format!(
                            "{} reads a buffer from outside the call that is not listed",
                            op.name
                        ));
                    }
                }
                Ok(())
            };
            match &op.kind {
                TracedKind::Dispatch { buffers, .. } => {
                    for b in buffers {
                        visit(b, 0)?;
                    }
                }
                TracedKind::Copy { src, src_off, dst, dst_off, len } => {
                    visit(src, src_off.saturating_add(*len))?;
                    visit(dst, dst_off.saturating_add(*len))?;
                }
                TracedKind::Clear { buf, bytes } => visit(buf, *bytes)?,
            }
        }
        if let Some(k) = output_written.iter().position(|&w| !w) {
            return Err(format!("result {k} was not written by the call"));
        }
        let (slot_of, slots) = alias_internal_intervals(&intervals);
        let uniform_bytes = self.uniform_bytes(&rec.ops).map_err(|e| e.to_string())?;
        // Only internal aliased slots + the plan's uniform buffer are pinned across replays;
        // caller inputs are caller-owned and replay allocates fresh output buffers on each call.
        let pinned = slots.iter().map(|s| s.size).sum::<u64>().saturating_add(uniform_bytes);
        let max_each = self.plan_byte_limits().1;
        if pinned > max_each {
            return Err(format!("the plan would hold {pinned} bytes, more than {max_each}"));
        }
        let mut bucket_cands: FxHashMap<BucketKey, Vec<usize>> = FxHashMap::default();
        let mut seen_cand = FxSet::default();
        for (idx, buf) in internal_bufs.iter().enumerate() {
            if seen_cand.insert(id_of(buf)) {
                bucket_cands.entry((buf.size(), buf.usage())).or_default().push(idx);
            }
        }
        let adopted: Vec<Option<wgpu::Buffer>> = {
            let mut pool = self.pool();
            let mut tried = FxSet::default();
            let mut try_adopt = |member: usize, slot: &BufferSlot| -> Option<wgpu::Buffer> {
                let cand = &internal_bufs[member];
                (cand.size() == slot.size
                    && cand.usage() == slot.usage
                    && tried.insert(id_of(cand))
                    && pool.adopt(cand))
                .then(|| cand.clone())
            };
            slots
                .iter()
                .map(|slot| {
                    slot.members.iter().find_map(|&m| try_adopt(m, slot)).or_else(|| {
                        let cands = bucket_cands.get_mut(&(slot.size, slot.usage))?;
                        while let Some(m) = cands.pop() {
                            if let Some(buf) = try_adopt(m, slot) {
                                return Some(buf);
                            }
                        }
                        None
                    })
                })
                .collect()
        };
        // `pool` lock is dropped before OOM-scoped driver allocation (never call `release_memory`
        // inside `build_plan`, which would clear plans and bump `plan_epoch`).
        let mut internal = Vec::with_capacity(slots.len());
        for (slot, buf) in slots.iter().zip(adopted) {
            let b = match buf {
                Some(b) => b,
                None => self
                    .try_create_buf_oom("folo-gpu plan intermediate", slot.size, slot.usage, false)
                    .map_err(|e| e.to_string())?,
            };
            debug_assert!(b.size() >= slot.size && b.usage() == slot.usage);
            internal.push(b);
        }
        let frozen = self
            .freeze_mapped(&rec.ops, |op_idx, b| {
                let id = id_of(b);
                match classify(b, id, op_idx).expect("classified in first pass") {
                    BufRole::Input(k) => Buf::Input(k),
                    BufRole::External => Buf::Fixed(b.clone(), None),
                    BufRole::Output(k) => Buf::Output(k),
                    BufRole::Internal(gen_idx) => {
                        let idx = internal_by_gen[&(id, gen_idx)];
                        Buf::Fixed(internal[slot_of[idx]].clone(), wgpu::BufferSize::new(intervals[idx].size))
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let last =
            std::sync::Mutex::new((0..frozen.dynamic.len()).map(|_| DynamicBindCache::default()).collect());
        Ok(Plan {
            id: NEXT_PLAN_ID.fetch_add(1, Ordering::Relaxed),
            frozen,
            signature: Vec::new(),
            input_min_sizes,
            output_sizes: output_min_sizes,
            results: Vec::new(),
            state_ids: Vec::new(),
            state_versions: Vec::new(),
            verified_epoch: AtomicU64::new(0),
            bytes: pinned,
            epoch: rec.epoch,
            last,
            _internal: internal,
        })
    }

    pub(crate) fn replay_plan(&self, plan: &Plan, inputs: &[&wgpu::Buffer], results: &[&wgpu::Buffer]) {
        let mut b = self.lock_for_submit();
        self.encode_steps(&mut b, &plan.frozen, inputs, results, Some(&plan.last));
    }
}
