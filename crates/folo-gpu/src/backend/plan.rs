//! [`ForwardPlans`]: records a pure GPU forward call on its second sighting per key and replays it directly.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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
        if !self.enabled.load(Ordering::Relaxed) {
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
        let mut heap = Vec::new();
        let sig_slice: &[u64] = if total <= INLINE_SIG {
            let mut p = 0;
            inline[p] = key.len() as u64;
            p += 1;
            inline[p..p + key.len()].copy_from_slice(key);
            p += key.len();
            inline[p] = ctx.tensor_cores() as u64;
            p += 1;
            inline[p] = xs.len() as u64;
            p += 1;
            for (x, &logical) in xs.iter().zip(&input_bytes) {
                inline[p] = x.dtype() as u64;
                inline[p + 1] = logical;
                inline[p + 2] = x.dims().len() as u64;
                p += 3;
                for &d in x.dims() {
                    inline[p] = d as u64;
                    p += 1;
                }
            }
            &inline[..total]
        } else {
            heap.reserve(total);
            heap.push(key.len() as u64);
            heap.extend_from_slice(key);
            heap.push(ctx.tensor_cores() as u64);
            heap.push(xs.len() as u64);
            for (x, &logical) in xs.iter().zip(&input_bytes) {
                heap.push(x.dtype() as u64);
                heap.push(logical);
                heap.push(x.dims().len() as u64);
                heap.extend(x.dims().iter().map(|&d| d as u64));
            }
            &heap
        };
        let hash_key = crate::context::binds::id_of(&sig_slice);
        let cached = ctx.plans().get(self.id, hash_key);
        if let Some(plan) = cached {
            let (same_state, aliased_ext) = unchanged(&plan, xs, tensors);
            let inputs_fit = inputs.len() == plan.input_min_sizes.len()
                && inputs.iter().zip(&plan.input_min_sizes).all(|(b, &min)| b.size() >= min);
            if !aliased_ext
                && inputs_fit
                && plan.signature.as_slice() == sig_slice
                && plan.epoch == ctx.plan_epoch()
                && same_state
            {
                self.replays.fetch_add(1, Ordering::Relaxed);
                return Ok(replay(&ctx, &plan, dev, &inputs)?);
            }
            if aliased_ext || !inputs_fit {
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
        let refusal = match plan {
            Ok(plan) => {
                let mut plans = ctx.plans();
                if plan.epoch != ctx.plan_epoch() {
                    None
                } else {
                    (!plans.insert(self.id, hash_key, plan)).then(|| {
                        format!("the plan would hold more than {} bytes", crate::MAX_PLAN_BYTES_EACH)
                    })
                }
            }
            Err(why) => Some(why),
        };
        if refusal.is_some() {
            ctx.plans().refuse(self.id, hash_key);
        }
        *lock_unpoison(&self.refusal) = refusal;
        Ok(out)
    }
}

fn unchanged(plan: &Plan, xs: &[&Tensor], tensors: &Tensors<'_>) -> (bool, bool) {
    let cur_epoch = folo_core::backend::storage_write_epoch();
    let check_ver = cur_epoch != plan.verified_epoch.load(Ordering::Acquire);
    let (mut i, mut same, mut aliased_ext) = (0, true, false);
    tensors(&mut |t| {
        if xs.iter().any(|x| x.same_storage(t)) {
            aliased_ext = true;
        }
        same &= plan.state_ids.get(i).is_some_and(|&id| id == t.id())
            && (!check_ver || plan.state_versions.get(i).is_some_and(|&v| v == t.storage_version()));
        i += 1;
    });
    let ok = same && i == plan.state_ids.len();
    if ok && check_ver {
        plan.verified_epoch.store(cur_epoch, Ordering::Release);
    }
    (ok, aliased_ext)
}

fn replay(ctx: &GpuContext, plan: &Plan, device: Device, inputs: &[wgpu::Buffer]) -> Result<Vec<Tensor>> {
    let bufs =
        plan.output_sizes.iter().map(|&n| ctx.alloc(n)).collect::<std::result::Result<Vec<_>, _>>().core()?;
    const INLINE: usize = 8;
    let in_vec: Vec<&wgpu::Buffer>;
    let mut in_arr = [&inputs[0]; INLINE];
    let in_refs: &[&wgpu::Buffer] = if inputs.len() <= INLINE {
        for (slot, b) in in_arr.iter_mut().zip(inputs).skip(1) {
            *slot = b;
        }
        &in_arr[..inputs.len()]
    } else {
        in_vec = inputs.iter().collect();
        &in_vec
    };
    if bufs.is_empty() {
        ctx.replay_plan(plan, in_refs, &[]);
    } else if bufs.len() <= INLINE {
        let mut refs = [bufs[0].raw(); INLINE];
        for (slot, b) in refs.iter_mut().zip(&bufs).skip(1) {
            *slot = b.raw();
        }
        ctx.replay_plan(plan, in_refs, &refs[..bufs.len()]);
    } else {
        let refs: Vec<&wgpu::Buffer> = bufs.iter().map(|b| b.raw()).collect();
        ctx.replay_plan(plan, in_refs, &refs);
    }
    plan.results
        .iter()
        .zip(bufs)
        .map(|(r, buf)| tensor_from_buffer(device, r.dtype, r.shape.clone(), buf))
        .collect()
}
