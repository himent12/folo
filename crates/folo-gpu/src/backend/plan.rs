//! [`ForwardPlans`]: records a pure GPU forward call on its second sighting per key and replays it directly.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use folo_core::{Device, Result, Tensor, autocast_dtype, is_grad_enabled};

use super::convert::{Core, elem};
use super::{context_for, contexts, dense_buffer, raw_tensor_buf, tensor_from_buffer};
use crate::context::{GpuContext, Plan, PlanOutput};
use crate::lock_unpoison;

static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

/// Calls its argument with each tensor a planned call reads besides its input ([`ForwardPlans::run`]).
pub type Tensors<'a> = dyn Fn(&mut dyn FnMut(&Tensor)) + 'a;

/// Recorded inference forward plans of one owner (a model).
///
/// Replays a pure `no_grad` non-autocast GPU call bit for bit when forward plans are enabled, all inputs are
/// dense and pairwise distinct (and disjoint from listed external tensors), the signature (`key`, per-input
/// dtype/size/dims, tensor-core switch) and context plan epoch match, and every listed external tensor retains
/// its recorded [`Tensor::id`] and [`Tensor::storage_version`].
pub struct ForwardPlans {
    id: u64,
    enabled: AtomicBool,
    max_plans: AtomicUsize,
    replays: AtomicU64,
    refusal: Mutex<Option<String>>,
}

impl Default for ForwardPlans {
    fn default() -> Self {
        Self::with_enabled(true)
    }
}

impl std::fmt::Debug for ForwardPlans {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForwardPlans").field("id", &self.id).finish()
    }
}

impl Drop for ForwardPlans {
    fn drop(&mut self) {
        self.forget();
    }
}

fn whole_buffer(t: &Tensor) -> Option<wgpu::Buffer> {
    dense_buffer(t).filter(|_| t.with_view(|v| v.storage.len()) == t.numel())
}

impl ForwardPlans {
    /// An owner with no plans, plans enabled.
    pub fn new() -> Self {
        Self::default()
    }

    /// An owner with no plans, enabled or disabled ([`ForwardPlans::set_enabled`]).
    pub fn with_enabled(on: bool) -> Self {
        Self {
            id: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
            enabled: AtomicBool::new(on),
            max_plans: AtomicUsize::new(usize::MAX),
            replays: AtomicU64::new(0),
            refusal: Mutex::new(None),
        }
    }

    fn eligible_many(&self, xs: &[&Tensor]) -> Option<(GpuContext, Device, Vec<wgpu::Buffer>)> {
        let dev = xs.first()?.device();
        if dev.is_cpu() || is_grad_enabled() || autocast_dtype().is_some() {
            return None;
        }
        if !xs.iter().all(|x| x.device() == dev) {
            return None;
        }
        let ctx = context_for(dev)?;
        if !ctx.forward_plans() || ctx.profiling() || ctx.tracing() || ctx.is_lost() {
            return None;
        }
        let inputs = xs.iter().map(|x| dense_buffer(x)).collect::<Option<Vec<_>>>()?;
        if (1..inputs.len()).any(|i| inputs[..i].contains(&inputs[i])) {
            return None;
        }
        Some((ctx, dev, inputs))
    }

    /// Turns this owner's plans on or off; turning them off drops existing plans.
    pub fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
        if !on {
            self.forget();
        }
    }

    /// Whether forward plan recording/replay is currently enabled for this owner.
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Sets an optional per-owner LRU cap on cached plans (`None` uses the context-wide [`crate::MAX_PLANS`]
    /// and byte caps). Immediately evicts excess LRU plans belonging to this owner when lowered.
    pub fn set_max_plans(&self, limit: Option<usize>) {
        self.max_plans.store(limit.unwrap_or(usize::MAX), Ordering::Relaxed);
        if let Some(cap) = limit {
            let ctxs: Vec<_> = lock_unpoison(contexts()).iter().map(|(_, c)| c.clone()).collect();
            for ctx in ctxs {
                let evicted = ctx.plans().evict_owner_to(self.id, cap);
                drop(evicted);
            }
        }
    }

    /// Active per-owner plan cap, or `None` when bounded only by the context-wide caps.
    pub fn max_plans(&self) -> Option<usize> {
        let v = self.max_plans.load(Ordering::Relaxed);
        (v != usize::MAX).then_some(v)
    }

    /// Calls answered from a plan so far.
    pub fn replays(&self) -> u64 {
        self.replays.load(Ordering::Relaxed)
    }

    fn forget(&self) {
        let ctxs: Vec<_> = lock_unpoison(contexts()).iter().map(|(_, c)| c.clone()).collect();
        for ctx in ctxs {
            ctx.plans().remove_owner(self.id);
        }
    }

    /// Why the last recording of this owner did not become a plan, if it did not.
    pub fn refusal(&self) -> Option<String> {
        lock_unpoison(&self.refusal).clone()
    }

    /// Runs `f(x)`, replaying a cached plan for `key` when valid or recording one on the second sighting.
    pub fn run<E: From<folo_core::Error>>(
        &self,
        key: &[u64],
        x: &Tensor,
        tensors: &Tensors<'_>,
        f: impl FnOnce(&Tensor) -> std::result::Result<Vec<Tensor>, E>,
    ) -> std::result::Result<Vec<Tensor>, E> {
        self.run_many(key, &[x], tensors, |xs| f(xs[0]))
    }

    /// Runs `f(xs)`, replaying a cached multi-input plan for `key` when valid or recording one on the second
    /// sighting.
    pub fn run_many<E: From<folo_core::Error>>(
        &self,
        key: &[u64],
        xs: &[&Tensor],
        tensors: &Tensors<'_>,
        f: impl FnOnce(&[&Tensor]) -> std::result::Result<Vec<Tensor>, E>,
    ) -> std::result::Result<Vec<Tensor>, E> {
        if !self.enabled.load(Ordering::Relaxed) || self.max_plans.load(Ordering::Relaxed) == 0 {
            return f(xs);
        }
        let Some((ctx, dev, inputs)) = self.eligible_many(xs) else { return f(xs) };
        if ctx.recording() {
            return f(xs);
        }
        const INLINE_SIG: usize = 24;
        let Some(input_bytes) =
            xs.iter().map(|x| elem(x.dtype()).buffer_bytes(x.numel()).ok()).collect::<Option<Vec<_>>>()
        else {
            return f(xs);
        };
        let total = 3 + key.len() + xs.iter().map(|x| 3 + x.dims().len()).sum::<usize>();
        let mut inline = [0u64; INLINE_SIG];
        let mut heap = if total > INLINE_SIG { vec![0u64; total] } else { Vec::new() };
        let dst: &mut [u64] = if total <= INLINE_SIG { &mut inline[..total] } else { &mut heap };
        write_sig(dst, key, ctx.tensor_cores(), xs, &input_bytes);
        let sig_slice: &[u64] = if total <= INLINE_SIG { &inline[..total] } else { &heap };
        let hash_key = crate::context::binds::id_of(&sig_slice);
        let cached = ctx.plans().get(self.id, hash_key);
        if let Some(plan) = cached {
            let (same_state, aliased_ext) = unchanged(&plan, xs, tensors);
            let valid =
                plan.signature.as_slice() == sig_slice && plan.epoch == ctx.plan_epoch() && same_state;
            if valid {
                let inputs_fit = inputs.len() == plan.input_min_sizes.len()
                    && inputs.iter().zip(&plan.input_min_sizes).all(|(b, &min)| b.size() >= min);
                if !aliased_ext && inputs_fit {
                    // Copy lightweight output specs and drop `Arc<Plan>` BEFORE allocating output buffers
                    // so OOM recovery (`release_memory()`) can reclaim this plan's internal slots and
                    // dynamic bind caches instead of finding our stack handle still pinning them.
                    let plan_id = plan.id;
                    let output_sizes = plan.output_sizes.clone();
                    drop(plan);
                    let bufs = output_sizes
                        .iter()
                        .map(|&n| ctx.alloc(n))
                        .collect::<std::result::Result<Vec<_>, _>>()
                        .core()?;
                    let plan = ctx.plans().get(self.id, hash_key);
                    if let Some(plan) = plan
                        && plan.id == plan_id
                        && plan.epoch == ctx.plan_epoch()
                        && matches!(unchanged(&plan, xs, tensors), (true, false))
                    {
                        self.replays.fetch_add(1, Ordering::Relaxed);
                        return Ok(replay(&ctx, &plan, dev, &inputs, bufs)?);
                    }
                    drop(bufs);
                    return f(xs);
                }
                return f(xs);
            }
            ctx.plans().remove(self.id, hash_key);
        }
        if !ctx.plans().second_sighting(self.id, hash_key) {
            return f(xs);
        }
        let Some(guard) = ctx.record_begin() else { return f(xs) };
        let out = f(xs);
        let rec = guard.finish();
        let out = out?;
        let plan = (|| {
            if out.is_empty() {
                return Err("the call returned no results".to_string());
            }
            let outputs: Vec<wgpu::Buffer> = out
                .iter()
                .map(|t| whole_buffer(t).ok_or("a result is not a whole dense GPU tensor"))
                .collect::<std::result::Result<_, _>>()?;
            if (1..outputs.len()).any(|i| outputs[..i].contains(&outputs[i])) {
                return Err("two results share a buffer".to_string());
            }
            let verified_epoch = folo_core::backend::storage_write_epoch();
            let (mut state_ids, mut state_versions, mut externals) = (Vec::new(), Vec::new(), Vec::new());
            tensors(&mut |t| {
                state_ids.push(t.id());
                state_versions.push(t.storage_version());
                externals.extend(raw_tensor_buf(t));
            });
            let mut plan = ctx.build_plan(rec, &inputs, &outputs, &externals)?;
            for (min_sz, &logical) in plan.input_min_sizes.iter_mut().zip(&input_bytes) {
                *min_sz = (*min_sz).max(logical);
            }
            for (out_sz, t) in plan.output_sizes.iter_mut().zip(&out) {
                let logical = elem(t.dtype()).buffer_bytes(t.numel()).map_err(|e| e.to_string())?;
                *out_sz = (*out_sz).max(logical);
            }
            plan.results =
                out.iter().map(|t| PlanOutput { dtype: t.dtype(), shape: t.shape().clone() }).collect();
            plan.state_ids = state_ids;
            plan.state_versions = state_versions;
            plan.verified_epoch = AtomicU64::new(verified_epoch);
            plan.signature = if heap.is_empty() { inline[..total].to_vec() } else { heap };
            Ok::<Plan, String>(plan)
        })();
        let (refusal, evicted) = match plan {
            Ok(plan) => {
                let mut plans = ctx.plans();
                if plan.epoch != ctx.plan_epoch() {
                    (None, Vec::new())
                } else {
                    let owner_cap = self.max_plans();
                    if owner_cap == Some(0) {
                        (None, Vec::new())
                    } else {
                        let max_each = plans.limits().1;
                        let (inserted, evicted) = plans.insert(self.id, hash_key, plan, owner_cap);
                        let refusal =
                            (!inserted).then(|| format!("the plan would hold more than {max_each} bytes"));
                        (refusal, evicted)
                    }
                }
            }
            Err(why) => (Some(why), Vec::new()),
        };
        drop(evicted);
        if refusal.is_some() {
            ctx.plans().refuse(self.id, hash_key);
        }
        *lock_unpoison(&self.refusal) = refusal;
        Ok(out)
    }
}

fn unchanged(plan: &Plan, xs: &[&Tensor], tensors: &Tensors<'_>) -> (bool, bool) {
    const INLINE_XS: usize = 8;
    let mut inline_ids = [0usize; INLINE_XS];
    let heap_ids: Vec<usize>;
    let x_ids: &[usize] = if xs.len() <= INLINE_XS {
        for (dst, x) in inline_ids.iter_mut().zip(xs) {
            *dst = x.storage_ptr_id();
        }
        &inline_ids[..xs.len()]
    } else {
        heap_ids = xs.iter().map(|x| x.storage_ptr_id()).collect();
        &heap_ids
    };
    let cur_epoch = folo_core::backend::storage_write_epoch();
    let check_ver = cur_epoch != plan.verified_epoch.load(Ordering::Acquire);
    let state_ids = plan.state_ids.as_slice();
    let state_versions = plan.state_versions.as_slice();
    let (mut i, mut same, mut aliased_ext) = (0usize, true, false);
    if x_ids.len() == 1 {
        let x0 = x_ids[0];
        if !check_ver {
            tensors(&mut |t| {
                aliased_ext |= t.storage_ptr_id() == x0;
                same &= state_ids.get(i).is_some_and(|&id| id == t.id());
                i += 1;
            });
        } else {
            tensors(&mut |t| {
                aliased_ext |= t.storage_ptr_id() == x0;
                same &= state_ids.get(i).is_some_and(|&id| id == t.id())
                    && state_versions.get(i).is_some_and(|&v| v == t.storage_version());
                i += 1;
            });
        }
    } else {
        tensors(&mut |t| {
            let sid = t.storage_ptr_id();
            if !aliased_ext && x_ids.contains(&sid) {
                aliased_ext = true;
            }
            same &= state_ids.get(i).is_some_and(|&id| id == t.id())
                && (!check_ver || state_versions.get(i).is_some_and(|&v| v == t.storage_version()));
            i += 1;
        });
    }
    let ok = same && i == state_ids.len();
    if ok && check_ver {
        plan.verified_epoch.store(cur_epoch, Ordering::Release);
    }
    (ok, aliased_ext)
}

fn write_sig(dst: &mut [u64], key: &[u64], tensor_cores: bool, xs: &[&Tensor], input_bytes: &[u64]) {
    let mut p = 0;
    dst[p] = key.len() as u64;
    p += 1;
    dst[p..p + key.len()].copy_from_slice(key);
    p += key.len();
    dst[p] = tensor_cores as u64;
    dst[p + 1] = xs.len() as u64;
    p += 2;
    for (x, &logical) in xs.iter().zip(input_bytes) {
        dst[p] = x.dtype() as u64;
        dst[p + 1] = logical;
        dst[p + 2] = x.dims().len() as u64;
        p += 3;
        for &d in x.dims() {
            dst[p] = d as u64;
            p += 1;
        }
    }
}

fn with_buf_refs<T, R>(
    items: &[T],
    as_buf: impl Fn(&T) -> &wgpu::Buffer,
    f: impl FnOnce(&[&wgpu::Buffer]) -> R,
) -> R {
    const INLINE: usize = 8;
    if items.is_empty() {
        return f(&[]);
    }
    if items.len() <= INLINE {
        let mut arr = [as_buf(&items[0]); INLINE];
        for (slot, item) in arr.iter_mut().zip(items).skip(1) {
            *slot = as_buf(item);
        }
        f(&arr[..items.len()])
    } else {
        let vec: Vec<&wgpu::Buffer> = items.iter().map(as_buf).collect();
        f(&vec)
    }
}

fn replay(
    ctx: &GpuContext,
    plan: &Plan,
    device: Device,
    inputs: &[wgpu::Buffer],
    bufs: Vec<crate::pool::GpuBuffer>,
) -> Result<Vec<Tensor>> {
    with_buf_refs(
        inputs,
        |b| b,
        |in_refs| with_buf_refs(&bufs, |b| b.raw(), |out_refs| ctx.replay_plan(plan, in_refs, out_refs)),
    );
    plan.results
        .iter()
        .zip(bufs)
        .map(|(r, buf)| tensor_from_buffer(device, r.dtype, r.shape.clone(), buf))
        .collect()
}
