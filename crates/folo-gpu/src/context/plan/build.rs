//! Turns a recorded call into a [`Plan`]: what each buffer is, which internal ones share memory, and the order.

use std::sync::atomic::{AtomicU64, Ordering};

use super::alias::{BufferSlot, LiveInterval, alias_internal_intervals};
use super::order::{Schedule, StepUses, Use, schedule};
use super::{Buf, DynamicBindCache, Frozen, NEXT_PLAN_ID, Plan, Recorder, Step};
use crate::context::binds::{FxHashMap, FxMap, FxSet, id_of};
use crate::context::{FIRST_DISPATCHES_PER_BATCH, GpuContext, TracedKind};
use crate::error::Result;
use crate::pipeline::Access;

type BucketKey = (u64, wgpu::BufferUsages);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum BufRole {
    Input(usize),
    External,
    Output(usize),
    Internal(usize),
}

/// The memory of the internal buffers, and the order of the steps if it is not the recorded one.
struct Layout {
    slot_of: Vec<usize>,
    slots: Vec<BufferSlot>,
    schedule: Option<Schedule>,
}

impl GpuContext {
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
        // What every step touches, for the order; an external tensor is told apart by its buffer's id.
        let mut step_uses: Vec<StepUses> = Vec::with_capacity(rec.ops.len());
        let mut resource_of: FxHashMap<(BufRole, u64), usize> = FxHashMap::default();
        let mut output_written = vec![false; outputs.len()];
        let mut input_min_sizes = vec![0u64; inputs.len()];
        let mut output_min_sizes = vec![0u64; outputs.len()];
        for (op_idx, op) in rec.ops.iter().enumerate() {
            let mut step =
                StepUses { dispatch: matches!(op.kind, TracedKind::Dispatch { .. }), ..Default::default() };
            let mut visit =
                |buf: &wgpu::Buffer, min_end: u64, writes: bool| -> std::result::Result<(), String> {
                    let id = id_of(buf);
                    if let Some(known) = seen_bufs.get(&id) {
                        if known != buf {
                            return Err("two buffers share an id".into());
                        }
                    } else {
                        seen_bufs.insert(id, buf.clone());
                    }
                    let role = classify(buf, id, op_idx);
                    let resource = match role {
                        Some(BufRole::External) if buf != dummy || writes => Some((BufRole::External, id)),
                        Some(BufRole::Internal(_)) => role.map(|r| (r, id)),
                        Some(BufRole::External) | None => None,
                        Some(role) => Some((role, 0)),
                    };
                    if let Some(key) = resource {
                        let next = resource_of.len();
                        step.uses.push(Use { res: *resource_of.entry(key).or_insert(next), writes });
                    }
                    match role {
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
                TracedKind::Dispatch { buffers, kernel, .. } => {
                    for (i, b) in buffers.iter().enumerate() {
                        visit(b, 0, kernel.storage.get(i) != Some(&Access::Read))?;
                    }
                }
                TracedKind::Copy { src, src_off, dst, dst_off, len } => {
                    visit(src, src_off.saturating_add(*len), false)?;
                    visit(dst, dst_off.saturating_add(*len), true)?;
                }
                TracedKind::Clear { buf, bytes } => visit(buf, *bytes, true)?,
            }
            step_uses.push(step);
        }
        if let Some(k) = output_written.iter().position(|&w| !w) {
            return Err(format!("result {k} was not written by the call"));
        }
        let uniform_bytes = self.uniform_bytes(&rec.ops).map_err(|e| e.to_string())?;
        // Only internal aliased slots + the plan's uniform buffer are pinned across replays;
        // caller inputs are caller-owned and replay allocates fresh output buffers on each call.
        let pinned_by =
            |slots: &[BufferSlot]| slots.iter().map(|s| s.size).sum::<u64>().saturating_add(uniform_bytes);
        let max_each = self.plan_byte_limits().1;
        let every = self.inner.flush_every.load(Ordering::Relaxed);
        let mut layouts = Vec::with_capacity(2);
        if self.plan_levels() {
            let schedule = schedule(&step_uses, resource_of.len(), FIRST_DISPATCHES_PER_BATCH, every);
            let mut lives = intervals.clone();
            for (&(id, gen_idx), &idx) in &internal_by_gen {
                let life = schedule.lifetimes[resource_of[&(BufRole::Internal(gen_idx), id)]];
                (lives[idx].first_use, lives[idx].last_use) = life;
            }
            let (slot_of, slots) = alias_internal_intervals(&lives);
            let mut buffer_of: Vec<usize> = (slots.len()..slots.len() + resource_of.len()).collect();
            for (&(id, gen_idx), &idx) in &internal_by_gen {
                buffer_of[resource_of[&(BufRole::Internal(gen_idx), id)]] = slot_of[idx];
            }
            let safe = schedule.check(&step_uses, &buffer_of);
            debug_assert_eq!(safe, Ok(()));
            if safe.is_ok() {
                layouts.push(Layout { slot_of, slots, schedule: Some(schedule) });
            }
        }
        let (slot_of, slots) = alias_internal_intervals(&intervals);
        layouts.push(Layout { slot_of, slots, schedule: None });
        // Side by side needs more memory. Without room for it, the plan keeps the recorded order.
        let (mut refusal, mut held) = (String::new(), Vec::new());
        let found = layouts.into_iter().find_map(|layout| {
            let pinned = pinned_by(&layout.slots);
            if pinned > max_each {
                refusal = format!("the plan would hold {pinned} bytes, more than {max_each}");
                return None;
            }
            let buffers = self
                .plan_buffers(&layout.slots, &internal_bufs, &mut held)
                .map_err(|e| refusal = e.to_string());
            Some((layout, pinned, buffers.ok()?))
        });
        let Some((Layout { slot_of, schedule, .. }, pinned, internal)) = found else { return Err(refusal) };
        let mut frozen = self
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
        if let Some(schedule) = schedule {
            let mut role_of = vec![(BufRole::External, 0); resource_of.len()];
            for (&key, &res) in &resource_of {
                role_of[res] = key;
            }
            let slot = |gen_idx: usize, id: u64| slot_of[internal_by_gen[&(id, gen_idx)]];
            let buf_of = |res: usize| match role_of[res] {
                (BufRole::Input(k), _) => Buf::Input(k),
                (BufRole::Output(k), _) => Buf::Output(k),
                (BufRole::External, id) => Buf::Fixed(seen_bufs[&id].clone(), None),
                (BufRole::Internal(gen_idx), id) => Buf::Fixed(internal[slot(gen_idx, id)].clone(), None),
            };
            let mut recorded: Vec<Option<Step>> = frozen.steps.into_iter().map(Some).collect();
            let mut steps = Vec::with_capacity(recorded.len() + 2 * schedule.levels.len());
            for level in &schedule.levels {
                for (p, &i) in schedule.order[level.start..level.end].iter().enumerate() {
                    if level.start + p == level.first_dispatch && !level.reads.is_empty() {
                        steps.push(Step::Reads(level.reads.iter().map(|&r| buf_of(r)).collect()));
                    }
                    steps.push(recorded[i].take().expect("every step has one place"));
                }
                if level.submit {
                    steps.push(Step::Submit);
                }
            }
            frozen = Frozen { steps, dynamic: frozen.dynamic, uniform: frozen.uniform, submits: Some(every) };
        }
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

    /// One buffer per slot: the recorded call's own where the pool or `held` still has them, else a new one. A failed
    /// try leaves what it took from the pool in `held` for the next one.
    fn plan_buffers(
        &self,
        slots: &[BufferSlot],
        internal_bufs: &[wgpu::Buffer],
        held: &mut Vec<wgpu::Buffer>,
    ) -> Result<Vec<wgpu::Buffer>> {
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
                    && (held.iter().position(|b| b == cand).map(|k| held.swap_remove(k)).is_some()
                        || pool.adopt(cand)))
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
        for (slot, buf) in slots.iter().zip(&adopted) {
            let b = match buf {
                Some(b) => b.clone(),
                None => match self.new_plan_buffer(slot) {
                    Ok(b) => b,
                    Err(e) => {
                        held.extend(adopted.into_iter().flatten());
                        return Err(e);
                    }
                },
            };
            debug_assert!(b.size() >= slot.size && b.usage() == slot.usage);
            internal.push(b);
        }
        Ok(internal)
    }

    fn new_plan_buffer(&self, slot: &BufferSlot) -> Result<wgpu::Buffer> {
        #[cfg(test)]
        if self.inner.fail_plan_buffer.swap(false, Ordering::Relaxed) {
            return Err(crate::error::GpuError::OutOfMemory("asked for by a test".into()));
        }
        self.try_create_buf_oom("folo-gpu plan intermediate", slot.size, slot.usage, false)
    }
}
