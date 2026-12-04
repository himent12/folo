//! Frozen dispatch lists and forward plans ([`Frozen`], [`Plan`]).

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use folo_core::{DType, Shape, TensorId};

use super::binds::{FxMap, FxSet, id_of};
use super::{GpuContext, TracedKind, TracedOp};
use crate::error::Result;
use crate::lock_unpoison;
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
    taken: FxSet,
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

enum Role {
    Keep,
    Input(usize),
    Output(usize),
    Internal(usize),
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
                taken: FxSet::default(),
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
            rec.taken.insert(id_of(buf));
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

    /// Freezes traced operations into a [`Frozen`] list for [`GpuContext::replay_frozen`].
    pub fn freeze(&self, ops: &[TracedOp]) -> Result<Frozen> {
        Ok(self.freeze_mapped(ops, |b| Buf::Fixed(b.clone())))
    }

    fn uniform_bytes(&self, ops: &[TracedOp]) -> u64 {
        let align = UNIFORM_SLOT.max(self.inner.caps.uniform_align as u64);
        ops.iter().filter(|o| matches!(o.kind, TracedKind::Dispatch { .. })).count() as u64 * align
    }

    fn freeze_mapped(&self, ops: &[TracedOp], map: impl Fn(&wgpu::Buffer) -> Buf) -> Frozen {
        let align = UNIFORM_SLOT.max(self.inner.caps.uniform_align as u64);
        let size = self.uniform_bytes(ops);
        let uniform = (size > 0).then(|| {
            self.create_buf(
                "folo-gpu plan params",
                size,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                false,
            )
        });
        let mut bytes = vec![0u8; size as usize];
        let mut steps = Vec::with_capacity(ops.len());
        let mut dynamic = Vec::new();
        let mut slot = 0u64;
        for op in ops {
            steps.push(match &op.kind {
                TracedKind::Dispatch { kernel, buffers, params } => {
                    let u = uniform.as_ref().expect("a dispatch makes the buffer");
                    let mapped: Vec<Buf> = buffers.iter().map(&map).collect();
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
                    src: map(src),
                    src_off: *src_off,
                    dst: map(dst),
                    dst_off: *dst_off,
                    len: *len,
                },
                TracedKind::Clear { buf, bytes } => Step::Clear { buf: map(buf), bytes: *bytes },
            });
        }
        if let Some(u) = &uniform {
            self.inner.queue.write_buffer(u, 0, &bytes);
        }
        Frozen { steps, dynamic, uniform }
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
        let mut roles: FxMap<(wgpu::Buffer, Role)> = FxMap::default();
        let mut internal = Vec::new();
        for op in &rec.ops {
            let mut visit = |buf: &wgpu::Buffer| -> std::result::Result<(), String> {
                let id = id_of(buf);
                if let Some((known, _)) = roles.get(&id) {
                    return if known == buf { Ok(()) } else { Err("two buffers share an id".into()) };
                }
                let role = if let Some(k) = inputs.iter().position(|inp| inp == buf) {
                    Role::Input(k)
                } else if buf == self.dummy() || ext.get(&id).is_some_and(|e| *e == buf) {
                    Role::Keep
                } else if !rec.taken.contains(&id) {
                    return Err(format!(
                        "{} reads a buffer from outside the call that is not listed",
                        op.name
                    ));
                } else if let Some(k) = outputs.iter().position(|o| o == buf) {
                    Role::Output(k)
                } else {
                    internal.push(buf.clone());
                    Role::Internal(internal.len() - 1)
                };
                roles.insert(id, (buf.clone(), role));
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
        if let Some(k) = (0..outputs.len())
            .find(|&k| !roles.values().any(|(_, r)| matches!(r, Role::Output(i) if *i == k)))
        {
            return Err(format!("result {k} was not written by the call"));
        }
        let held = inputs.iter().map(wgpu::Buffer::size).sum::<u64>()
            + outputs.iter().map(wgpu::Buffer::size).sum::<u64>();
        let exclusive_bytes =
            internal.iter().map(wgpu::Buffer::size).sum::<u64>() + self.uniform_bytes(&rec.ops);
        let pinned = exclusive_bytes + held;
        if pinned > MAX_PLAN_BYTES_EACH {
            return Err(format!("the plan would hold {pinned} bytes, more than {MAX_PLAN_BYTES_EACH}"));
        }
        let internal: Vec<wgpu::Buffer> = {
            let mut pool = self.inner.pool.lock().expect("pool lock");
            internal
                .into_iter()
                .map(|b| {
                    if pool.adopt(&b) {
                        return b;
                    }
                    self.create_buf("folo-gpu plan intermediate", b.size(), b.usage(), false)
                })
                .collect()
        };
        let frozen = self.freeze_mapped(&rec.ops, |b| match roles.get(&id_of(b)).map(|(_, r)| r) {
            Some(Role::Input(k)) => Buf::Input(*k),
            Some(Role::Output(k)) => Buf::Output(*k),
            Some(Role::Internal(k)) => Buf::Fixed(internal[*k].clone()),
            _ => Buf::Fixed(b.clone()),
        });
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
