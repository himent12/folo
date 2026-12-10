//! Frozen dispatch lists and forward plans ([`Frozen`], [`Plan`]).

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use folo_core::{DType, Shape, TensorId};

use super::binds::{FxHashMap, FxMap, FxSet, id_of};
use super::{GpuContext, TracedKind, TracedOp};
use crate::error::{GpuError, Result};
use crate::lock_unpoison;
use crate::memory_budget::AllocationKind;
use crate::pipeline::UNIFORM_SLOT;

/// Plans a context keeps at most (LRU evicted).
pub const MAX_PLANS: usize = 8;
/// Total bytes cached plans in one context may pin (LRU evicted).
pub const MAX_PLAN_BYTES: u64 = 1 << 30;
/// Maximum bytes a single plan may pin.
pub const MAX_PLAN_BYTES_EACH: u64 = MAX_PLAN_BYTES / 4;

static RECORDING: AtomicUsize = AtomicUsize::new(0);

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
    Fixed(wgpu::Buffer),
    Input(usize),
    Output(usize),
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
}

fn resolve_buf<'a>(
    buf: &'a Buf,
    inputs: &[&'a wgpu::Buffer],
    results: &[&'a wgpu::Buffer],
) -> &'a wgpu::Buffer {
    match buf {
        Buf::Fixed(b) => b,
        Buf::Input(k) => inputs[*k],
        Buf::Output(k) => results[*k],
    }
}

fn create_dynamic_bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    buffers: &[Buf],
    inputs: &[&wgpu::Buffer],
    results: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    const INLINE_REFS: usize = 24;
    if buffers.is_empty() {
        return super::binds::create(device, layout, uniform, &[]);
    }
    if buffers.len() <= INLINE_REFS {
        let mut refs = [resolve_buf(&buffers[0], inputs, results); INLINE_REFS];
        for (slot, buf) in refs.iter_mut().zip(buffers.iter()).skip(1) {
            *slot = resolve_buf(buf, inputs, results);
        }
        super::binds::create(device, layout, uniform, &refs[..buffers.len()])
    } else {
        let refs: Vec<_> = buffers.iter().map(|buf| resolve_buf(buf, inputs, results)).collect();
        super::binds::create(device, layout, uniform, &refs)
    }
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

type LastBinds = Vec<Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>>;

pub(crate) struct Plan {
    frozen: Frozen,
    pub signature: Vec<u64>,
    pub output_sizes: Vec<u64>,
    pub results: Vec<PlanOutput>,
    pub state_ids: Vec<TensorId>,
    pub state_versions: Vec<u64>,
    pub verified_epoch: AtomicU64,
    pub bytes: u64,
    pub exclusive_bytes: u64,
    pub epoch: u64,
    last: std::sync::Mutex<LastBinds>,
    _internal: Vec<wgpu::Buffer>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LiveInterval {
    size: u64,
    usage: wgpu::BufferUsages,
    first_use: usize,
    last_use: usize,
}

#[derive(Debug, PartialEq, Eq)]
struct BufferSlot {
    size: u64,
    usage: wgpu::BufferUsages,
    members: Vec<usize>,
}

type BucketKey = (u64, wgpu::BufferUsages);
type SlotHeap = BinaryHeap<Reverse<(usize, usize)>>;

/// Assigns each internal buffer lifetime to a physical slot so two lifetimes share a slot only when they have the
/// exact same `(size, usage)` and strictly disjoint `[first_use, last_use]` op-index intervals (`a.last_use < b.first_use`).
///
/// Processing intervals in ascending `first_use` order and reusing the oldest-dead compatible slot produces the
/// exact minimum slot count per `(size, usage)` bucket while maximizing inter-use distance for GPU pipelining.
fn alias_internal_intervals(intervals: &[LiveInterval]) -> (Vec<usize>, Vec<BufferSlot>) {
    let mut order: Vec<usize> = (0..intervals.len()).collect();
    order.sort_by_key(|&i| (intervals[i].first_use, intervals[i].last_use, i));

    let mut slot_of = vec![0usize; intervals.len()];
    let mut slots: Vec<BufferSlot> = Vec::new();
    let mut buckets: FxHashMap<BucketKey, SlotHeap> = FxHashMap::default();

    for idx in order {
        let iv = intervals[idx];
        debug_assert!(iv.first_use <= iv.last_use);
        let bucket = buckets.entry((iv.size, iv.usage)).or_default();
        if let Some(&Reverse((last_use, slot_id))) = bucket.peek()
            && last_use < iv.first_use
        {
            bucket.pop();
            bucket.push(Reverse((iv.last_use, slot_id)));
            slot_of[idx] = slot_id;
            slots[slot_id].members.push(idx);
        } else {
            let slot_id = slots.len();
            slots.push(BufferSlot { size: iv.size, usage: iv.usage, members: vec![idx] });
            bucket.push(Reverse((iv.last_use, slot_id)));
            slot_of[idx] = slot_id;
        }
    }

    (slot_of, slots)
}

#[derive(Default)]
pub(crate) struct PlanStore {
    entries: Vec<StoreEntry>,
    seen: FxSet,
    refused: FxSet,
    tick: u64,
}

struct StoreEntry {
    owner: u64,
    key: u64,
    plan: Arc<Plan>,
    used: u64,
}

impl PlanStore {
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

    pub(crate) fn insert(&mut self, owner: u64, key: u64, plan: Plan) -> bool {
        self.remove(owner, key);
        if plan.bytes > MAX_PLAN_BYTES_EACH {
            return false;
        }
        while self.entries.len() >= MAX_PLANS || self.bytes() + plan.bytes > MAX_PLAN_BYTES {
            let lru = (0..self.entries.len()).min_by_key(|&i| self.entries[i].used).expect("not empty");
            self.entries.swap_remove(lru);
        }
        self.tick += 1;
        self.entries.push(StoreEntry { owner, key, plan: Arc::new(plan), used: self.tick });
        true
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

    pub(crate) fn clear(&mut self) -> u64 {
        let bytes = self.bytes();
        self.entries.clear();
        self.seen.clear();
        self.refused.clear();
        bytes
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.plan.bytes).sum()
    }

    pub(crate) fn exclusive_bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.plan.exclusive_bytes).sum()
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

    /// Enables or disables forward plans (disabling clears all stored plans).
    pub fn set_forward_plans(&self, on: bool) {
        self.inner.plans_on.store(on, Ordering::Relaxed);
        if !on {
            self.plans().clear();
        }
    }

    /// `(count, pinned_bytes)` of plans currently kept in this context.
    pub fn plan_stats(&self) -> (usize, u64) {
        let s = self.plans();
        (s.len(), s.bytes())
    }

    #[cfg(test)]
    pub(crate) fn plan_internal_buffers(&self) -> usize {
        self.plans().entries.iter().map(|e| e.plan._internal.len()).sum()
    }

    /// Freezes traced operations into a [`Frozen`] list for [`GpuContext::replay_frozen`].
    pub fn freeze(&self, ops: &[TracedOp]) -> Result<Frozen> {
        self.freeze_mapped(ops, |_, b| Buf::Fixed(b.clone()))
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
                    let fixed: Vec<&wgpu::Buffer> = mapped
                        .iter()
                        .filter_map(|b| match b {
                            Buf::Fixed(b) => Some(b),
                            _ => None,
                        })
                        .collect();
                    let bind = if fixed.len() == mapped.len() {
                        self.inner.stats.bind_groups.fetch_add(1, Ordering::Relaxed);
                        Bind::Static(super::binds::create(&self.inner.device, &kernel.layout, u, &fixed))
                    } else {
                        dynamic.push(DynamicBind { layout: kernel.layout.clone(), buffers: mapped });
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
            self.inner.queue.write_buffer(u, 0, &bytes);
        }
        Ok(Frozen { steps, dynamic, uniform })
    }

    /// Encodes a [`Frozen`] list into the open command batch.
    pub fn replay_frozen(&self, f: &Frozen) {
        let mut b = self.inner.batch.lock().expect("batch lock");
        self.encode_steps(&mut b, f, &[], &[], &mut []);
    }

    fn encode_steps(
        &self,
        b: &mut super::Batch,
        f: &Frozen,
        inputs: &[&wgpu::Buffer],
        results: &[&wgpu::Buffer],
        last: &mut [Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>],
    ) {
        let every = self.inner.flush_every.load(Ordering::Relaxed);
        let plan_every = if !self.inner.flush_every_override.load(Ordering::Relaxed) { 128 } else { every };
        for step in &f.steps {
            match step {
                Step::Dispatch { pipeline_id, pipeline, bind, offset, groups } => {
                    let bind: &wgpu::BindGroup = match bind {
                        Bind::Static(g) => g,
                        Bind::Dynamic(i) => {
                            let d = &f.dynamic[*i];
                            let hit = matches!(
                                &last[*i],
                                Some((held, _))
                                    if held.len() == d.buffers.len()
                                        && held
                                            .iter()
                                            .zip(&d.buffers)
                                            .all(|(h, buf)| h == resolve_buf(buf, inputs, results))
                            );
                            if !hit {
                                let u = f.uniform.as_ref().expect("a dispatch makes the buffer");
                                let g = create_dynamic_bind(
                                    &self.inner.device,
                                    &d.layout,
                                    u,
                                    &d.buffers,
                                    inputs,
                                    results,
                                );
                                self.inner.stats.bind_groups.fetch_add(1, Ordering::Relaxed);
                                let bufs = d
                                    .buffers
                                    .iter()
                                    .map(|buf| resolve_buf(buf, inputs, results).clone())
                                    .collect();
                                last[*i] = Some((bufs, g));
                            }
                            &last[*i].as_ref().expect("dynamic bind populated").1
                        }
                    };
                    self.prepare_pass(b, *pipeline_id, pipeline);
                    let pass = b.pass.as_mut().expect("pass");
                    pass.set_bind_group(0, bind, &[*offset]);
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
            if b.dispatches >= b.limit.min(plan_every) {
                self.submit(b);
                b.limit = plan_every;
            }
        }
        b.limit = b.limit.min(every);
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
        for inp in inputs {
            if inp == self.dummy() || ext.get(&id_of(inp)).is_some_and(|e| *e == inp) {
                return Err("an input shares a buffer with a listed external tensor".into());
            }
        }
        for b in externals {
            if rec.taken.contains_key(&id_of(b)) {
                return Err("a listed external tensor was allocated during the call".into());
            }
        }
        let mut seen_bufs: FxMap<wgpu::Buffer> = FxMap::default();
        let mut internal_by_gen: FxHashMap<(u64, usize), usize> = FxHashMap::default();
        let mut internal_bufs: Vec<wgpu::Buffer> = Vec::new();
        let mut intervals: Vec<LiveInterval> = Vec::new();
        let mut output_written = vec![false; outputs.len()];
        for (op_idx, op) in rec.ops.iter().enumerate() {
            let mut visit = |buf: &wgpu::Buffer| -> std::result::Result<(), String> {
                let id = id_of(buf);
                if let Some(known) = seen_bufs.get(&id) {
                    if known != buf {
                        return Err("two buffers share an id".into());
                    }
                } else {
                    seen_bufs.insert(id, buf.clone());
                }
                if inputs.iter().any(|inp| inp == buf)
                    || buf == self.dummy()
                    || ext.get(&id).is_some_and(|e| *e == buf)
                {
                    return Ok(());
                }
                let Some(takes) = rec.taken.get(&id) else {
                    return Err(format!(
                        "{} reads a buffer from outside the call that is not listed",
                        op.name
                    ));
                };
                let gen_count = takes.partition_point(|&t| t <= op_idx);
                if gen_count == 0 {
                    return Err(format!(
                        "{} reads a buffer from outside the call that is not listed",
                        op.name
                    ));
                }
                let gen_idx = gen_count - 1;
                if gen_idx + 1 == takes.len()
                    && let Some(k) = outputs.iter().position(|o| o == buf)
                {
                    output_written[k] = true;
                    return Ok(());
                }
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
                Ok(())
            };
            match &op.kind {
                TracedKind::Dispatch { buffers, .. } => {
                    for b in buffers {
                        visit(b)?;
                    }
                }
                TracedKind::Copy { src, dst, .. } => {
                    visit(src)?;
                    visit(dst)?;
                }
                TracedKind::Clear { buf, .. } => visit(buf)?,
            }
        }
        if let Some(k) = output_written.iter().position(|&w| !w) {
            return Err(format!("result {k} was not written by the call"));
        }
        let (slot_of, slots) = alias_internal_intervals(&intervals);
        let held = inputs.iter().map(wgpu::Buffer::size).sum::<u64>()
            + outputs.iter().map(wgpu::Buffer::size).sum::<u64>();
        let uniform_bytes = self.uniform_bytes(&rec.ops).map_err(|e| e.to_string())?;
        let exclusive_bytes = slots.iter().map(|s| s.size).sum::<u64>().saturating_add(uniform_bytes);
        let pinned = exclusive_bytes.saturating_add(held);
        if pinned > MAX_PLAN_BYTES_EACH {
            return Err(format!("the plan would hold {pinned} bytes, more than {MAX_PLAN_BYTES_EACH}"));
        }
        let mut bucket_cands: FxHashMap<BucketKey, Vec<usize>> = FxHashMap::default();
        let mut seen_cand = FxSet::default();
        for (idx, buf) in internal_bufs.iter().enumerate() {
            if seen_cand.insert(id_of(buf)) {
                bucket_cands.entry((buf.size(), buf.usage())).or_default().push(idx);
            }
        }
        let adopted: Vec<Option<wgpu::Buffer>> = {
            let mut pool = self.inner.pool.lock().expect("pool lock");
            let mut tried = FxSet::default();
            let mut try_adopt = |member: usize| -> Option<wgpu::Buffer> {
                let cand = &internal_bufs[member];
                if tried.insert(id_of(cand)) && pool.adopt(cand) { Some(cand.clone()) } else { None }
            };
            slots
                .iter()
                .map(|slot| {
                    for &member in &slot.members {
                        if let Some(buf) = try_adopt(member) {
                            return Some(buf);
                        }
                    }
                    if let Some(cands) = bucket_cands.get_mut(&(slot.size, slot.usage)) {
                        while let Some(member) = cands.pop() {
                            if let Some(buf) = try_adopt(member) {
                                return Some(buf);
                            }
                        }
                    }
                    None
                })
                .collect()
        };
        // `pool` lock is dropped before OOM-scoped driver allocation (never call `release_memory`
        // inside `build_plan`, which would clear plans and bump `plan_epoch`).
        let mut internal = Vec::with_capacity(slots.len());
        for (slot, buf) in slots.iter().zip(adopted) {
            match buf {
                Some(b) => internal.push(b),
                None => internal.push(
                    self.try_create_buf_oom("folo-gpu plan intermediate", slot.size, slot.usage, false)
                        .map_err(|e| e.to_string())?,
                ),
            }
        }
        let frozen = self
            .freeze_mapped(&rec.ops, |op_idx, b| {
                let id = id_of(b);
                if let Some(k) = inputs.iter().position(|inp| inp == b) {
                    Buf::Input(k)
                } else if b == self.dummy() || ext.get(&id).is_some_and(|e| *e == b) {
                    Buf::Fixed(b.clone())
                } else {
                    let takes = &rec.taken[&id];
                    let gen_idx = takes.partition_point(|&t| t <= op_idx) - 1;
                    if gen_idx + 1 == takes.len()
                        && let Some(k) = outputs.iter().position(|o| o == b)
                    {
                        Buf::Output(k)
                    } else {
                        let idx = internal_by_gen[&(id, gen_idx)];
                        Buf::Fixed(internal[slot_of[idx]].clone())
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let last = std::sync::Mutex::new((0..frozen.dynamic.len()).map(|_| None).collect());
        Ok(Plan {
            frozen,
            signature: Vec::new(),
            output_sizes: outputs.iter().map(wgpu::Buffer::size).collect(),
            results: Vec::new(),
            state_ids: Vec::new(),
            state_versions: Vec::new(),
            verified_epoch: AtomicU64::new(0),
            bytes: pinned,
            exclusive_bytes,
            epoch: rec.epoch,
            last,
            _internal: internal,
        })
    }

    pub(crate) fn replay_plan(&self, plan: &Plan, inputs: &[&wgpu::Buffer], results: &[&wgpu::Buffer]) {
        let mut b = self.inner.batch.lock().expect("batch lock");
        let mut last = lock_unpoison(&plan.last);
        self.encode_steps(&mut b, &plan.frozen, inputs, results, &mut last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RW: wgpu::BufferUsages =
        wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_SRC).union(wgpu::BufferUsages::COPY_DST);
    const STORAGE_DST: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST);

    fn iv(size: u64, usage: wgpu::BufferUsages, first_use: usize, last_use: usize) -> LiveInterval {
        LiveInterval { size, usage, first_use, last_use }
    }

    fn verify_slot_invariants(intervals: &[LiveInterval], slot_of: &[usize], slots: &[BufferSlot]) {
        assert_eq!(slot_of.len(), intervals.len());
        let mut seen = vec![false; intervals.len()];
        for (slot_id, slot) in slots.iter().enumerate() {
            assert!(!slot.members.is_empty());
            let mut prev_last: Option<usize> = None;
            for &idx in &slot.members {
                assert!(!seen[idx], "interval {idx} assigned twice");
                seen[idx] = true;
                assert_eq!(slot_of[idx], slot_id);
                let cur = intervals[idx];
                assert_eq!((cur.size, cur.usage), (slot.size, slot.usage));
                if let Some(prev) = prev_last {
                    assert!(
                        prev < cur.first_use,
                        "overlapping intervals in slot {slot_id}: prev_last={prev}, cur={cur:?}"
                    );
                }
                prev_last = Some(cur.last_use);
            }
        }
        assert!(seen.into_iter().all(|s| s));
    }

    #[test]
    fn alias_empty_and_sequential_chain_uses_two_slots() {
        let (slot_of, slots) = alias_internal_intervals(&[]);
        assert!(slot_of.is_empty() && slots.is_empty());

        // Producer-consumer chain: [0,1], [1,2], ..., [9,10].
        // Adjacent intervals share an op index and must not alias; alternating ones do.
        let chain: Vec<_> = (0..10).map(|i| iv(1024, RW, i, i + 1)).collect();
        let (slot_of, slots) = alias_internal_intervals(&chain);
        verify_slot_invariants(&chain, &slot_of, &slots);
        assert_eq!(slots.len(), 2);
        for i in 0..9 {
            assert_ne!(slot_of[i], slot_of[i + 1]);
        }
        for i in 0..8 {
            assert_eq!(slot_of[i], slot_of[i + 2]);
        }
    }

    #[test]
    fn alias_preserves_skip_connections_same_op_and_distinct_buckets() {
        // Long residual [0, 10] overlapping an inner chain [1,2]..[5,6], plus same-op point intervals
        // [5,5] & [5,5] and strictly disjoint different size / different usage intervals.
        let intervals = vec![
            iv(1024, RW, 0, 10),
            iv(1024, RW, 1, 2),
            iv(1024, RW, 2, 3),
            iv(1024, RW, 3, 4),
            iv(1024, RW, 4, 5),
            iv(1024, RW, 5, 5),
            iv(1024, RW, 5, 5),
            iv(2048, RW, 11, 12),
            iv(1024, STORAGE_DST, 13, 14),
        ];
        let (slot_of, slots) = alias_internal_intervals(&intervals);
        verify_slot_invariants(&intervals, &slot_of, &slots);
        // Residual [0,10] never shares with any inner interval; the two [5,5] never share with [4,5] or each other.
        for i in 1..7 {
            assert_ne!(slot_of[0], slot_of[i]);
        }
        assert_ne!(slot_of[4], slot_of[5]);
        assert_ne!(slot_of[4], slot_of[6]);
        assert_ne!(slot_of[5], slot_of[6]);
        // Distinct size (2048) and distinct usage (STORAGE_DST) get their own dedicated slots.
        assert_eq!(slots[slot_of[7]].members, vec![7]);
        assert_eq!(slots[slot_of[8]].members, vec![8]);
        // Peak live in (1024, RW) is 4 at op 5 ([0,10], [4,5], [5,5], [5,5]), plus 2 other buckets = 6 slots.
        assert_eq!(slots.len(), 6);
    }

    #[test]
    fn alias_prefers_oldest_dead_slot_and_handles_unsorted_inputs() {
        // Out-of-order inputs: slot A dies at op 1, slot B dies at op 3, interval C starts at op 5.
        // Oldest-dead selection must reuse slot A (last_use 1 < 3) for maximum GPU pipelining distance.
        let intervals = vec![
            iv(512, RW, 5, 6), // C (input idx 0)
            iv(512, RW, 0, 3), // B (input idx 1)
            iv(512, RW, 0, 1), // A (input idx 2)
        ];
        let (slot_of, slots) = alias_internal_intervals(&intervals);
        verify_slot_invariants(&intervals, &slot_of, &slots);
        assert_eq!(slots.len(), 2);
        assert_eq!(slot_of[0], slot_of[2]);
        assert_ne!(slot_of[0], slot_of[1]);
    }

    #[test]
    fn alias_matches_exact_chromatic_number_on_random_dags() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let sizes = [256u64, 512, 1024];
        let usages = [RW, STORAGE_DST];
        for _ in 0..64 {
            let n = 1 + (next() as usize % 32);
            let mut intervals = Vec::with_capacity(n);
            for _ in 0..n {
                let a = next() as usize % 20;
                let b = a + (next() as usize % 8);
                let size = sizes[next() as usize % sizes.len()];
                let usage = usages[next() as usize % usages.len()];
                intervals.push(iv(size, usage, a, b));
            }
            let (slot_of, slots) = alias_internal_intervals(&intervals);
            verify_slot_invariants(&intervals, &slot_of, &slots);

            // Exact optimality: per (size, usage) bucket, slot count must equal max simultaneous live count.
            for &size in &sizes {
                for &usage in &usages {
                    let bucket_slots = slots.iter().filter(|s| s.size == size && s.usage == usage).count();
                    let max_live = (0..28)
                        .map(|t| {
                            intervals
                                .iter()
                                .filter(|x| {
                                    x.size == size && x.usage == usage && x.first_use <= t && t <= x.last_use
                                })
                                .count()
                        })
                        .max()
                        .unwrap_or(0);
                    assert_eq!(bucket_slots, max_live);
                }
            }
        }
    }
}
