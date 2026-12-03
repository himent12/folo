//! Define-by-run reverse-mode autograd.

use std::cell::Cell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::marker::PhantomData;
use std::sync::Arc;

use smallvec::SmallVec;

use crate::ops::check_shape_eq;
use crate::storage::StorageCell;
use crate::tensor::TensorId;
use crate::{Error, Result, Tensor};

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// True unless a [`no_grad`] guard is alive on this thread.
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

/// RAII guard returned by [`no_grad`] or [`enable_grad`]; restores the previous grad mode when dropped (per-thread, `!Send`).
#[must_use = "grad mode is changed only while the guard is alive"]
pub struct NoGradGuard {
    prev: bool,
    _not_send: PhantomData<*const ()>,
}

/// Disable graph recording on this thread until the returned guard is dropped.
///
/// ```
/// use folo_core::{no_grad, Tensor};
/// let w = Tensor::ones([3]).requires_grad_();
/// let y = { let _g = no_grad(); (&w * 2.0).unwrap() };
/// assert!(!y.requires_grad());
/// ```
pub fn no_grad() -> NoGradGuard {
    grad_mode(false)
}

/// Enable graph recording on this thread until the returned guard is dropped.
pub fn enable_grad() -> NoGradGuard {
    grad_mode(true)
}

pub(crate) fn grad_mode(enabled: bool) -> NoGradGuard {
    NoGradGuard { prev: GRAD_ENABLED.with(|g| g.replace(enabled)), _not_send: PhantomData }
}

/// Run `f` with grad recording disabled.
pub fn with_no_grad<R>(f: impl FnOnce() -> R) -> R {
    let _g = no_grad();
    f()
}

/// Run `f` with grad recording enabled.
pub fn with_grad<R>(f: impl FnOnce() -> R) -> R {
    let _g = enable_grad();
    f()
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|g| g.set(self.prev));
    }
}

pub(crate) type BackwardFn = Box<dyn Fn(&Tensor) -> Result<SmallVec<[Option<Tensor>; 2]>> + Send + Sync>;

pub(crate) struct Node {
    pub op: &'static str,
    pub inputs: SmallVec<[Tensor; 2]>,
    pub versions: SmallVec<[u64; 2]>,
    pub saved: SmallVec<[(Arc<StorageCell>, u64); 1]>,
    pub backward: BackwardFn,
}

impl Node {
    pub fn into_inputs(self, stack: &mut Vec<Tensor>) {
        let Node { inputs, backward, .. } = self;
        drop(backward);
        stack.extend(inputs);
    }
}

/// Gradients from [`Tensor::backward`], keyed by tensor identity.
#[derive(Default)]
pub struct Grads(HashMap<TensorId, Tensor>);

macro_rules! grads_fns {
    ($($doc:literal pub fn $name:ident ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* })*) => {
        $(#[doc = $doc] pub fn $name ($($args)*) $(-> $ret)? { $($body)* })*
    };
}

impl Grads {
    grads_fns! {
        "Gradient of `t`, if reached." pub fn get(&self, t: &Tensor) -> Option<&Tensor> { self.0.get(&t.id()) }
        "Remove and return the gradient of `t`." pub fn remove(&mut self, t: &Tensor) -> Option<Tensor> { self.0.remove(&t.id()) }
        "Set the gradient of `t` (e.g. after clipping)." pub fn insert(&mut self, t: &Tensor, grad: Tensor) { self.0.insert(t.id(), grad); }
        "Number of tensors with a gradient." pub fn len(&self) -> usize { self.0.len() }
        "True if no gradient was produced." pub fn is_empty(&self) -> bool { self.0.is_empty() }
        "All `(id, gradient)` pairs, in arbitrary order." pub fn iter(&self) -> impl Iterator<Item = (TensorId, &Tensor)> { self.0.iter().map(|(&k, v)| (k, v)) }
    }
}

impl std::fmt::Debug for Grads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.0.iter().map(|(k, v)| (k, v.shape()))).finish()
    }
}

const NO_GRAD_SLOT: usize = usize::MAX;

struct Graph {
    nodes: Vec<Tensor>,
    child_slots: Vec<SmallVec<[usize; 2]>>,
    order: Vec<usize>,
}

fn topo_order(root: &Tensor) -> Graph {
    let (mut nodes, mut child_slots, mut order) = (vec![root.clone()], vec![SmallVec::new()], Vec::new());
    let mut ids = HashMap::from([(root.id(), 0usize)]);
    let mut stack = vec![(0usize, 0usize)];
    while let Some((u, i)) = stack.pop() {
        let Some((cid, req)) =
            nodes[u].node().and_then(|n| n.inputs.get(i)).map(|c| (c.id(), c.requires_grad()))
        else {
            order.push(u);
            continue;
        };
        stack.push((u, i + 1));
        let slot = if req {
            match ids.entry(cid) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => {
                    let idx = nodes.len();
                    let child = nodes[u].node().expect("node present").inputs[i].clone();
                    e.insert(idx);
                    nodes.push(child);
                    child_slots.push(SmallVec::new());
                    stack.push((idx, 0));
                    idx
                }
            }
        } else {
            NO_GRAD_SLOT
        };
        child_slots[u].push(slot);
    }
    Graph { nodes, child_slots, order }
}

fn accumulate(acc: Tensor, g: &Tensor) -> Result<Tensor> {
    if acc.device().is_cpu()
        && acc.dtype() == crate::DType::F32
        && acc.is_exclusive()
        && acc.is_contiguous()
        && !acc.same_storage(g)
        && acc.cell().read().len() == acc.numel()
    {
        acc.add_assign(g)?;
        return Ok(acc);
    }
    acc.add(g)
}

pub(crate) fn backward(root: &Tensor, seed: Tensor) -> Result<Grads> {
    if !root.requires_grad() {
        return Err(Error::Autograd("backward() on a tensor that does not require grad".into()));
    }
    check_shape_eq("backward", root.shape(), seed.shape())?;
    let _guard = no_grad();
    let graph = topo_order(root);
    let mut pending: Vec<Option<Tensor>> = vec![None; graph.nodes.len()];
    pending[0] = Some(seed);
    let mut out = Grads::default();
    for &u in graph.order.iter().rev() {
        let Some(g) = pending[u].take() else { continue };
        let t = &graph.nodes[u];
        let Some(node) = t.node() else {
            out.0.insert(t.id(), g);
            continue;
        };
        let recorded = node.inputs.iter().map(Tensor::cell).zip(node.versions.iter().copied());
        for (cell, v) in recorded.chain(node.saved.iter().map(|(c, v)| (c, *v))) {
            let cur = cell.version();
            if cur != v {
                return Err(Error::ModifiedInPlace { op: node.op, recorded: v, current: cur });
            }
        }
        let gins = (node.backward)(&g)?;
        if gins.len() != node.inputs.len() {
            return Err(Error::Autograd(format!(
                "backward of `{}` returned {} gradients for {} inputs",
                node.op,
                gins.len(),
                node.inputs.len()
            )));
        }
        for ((inp, &slot), gi) in node.inputs.iter().zip(&graph.child_slots[u]).zip(gins) {
            let Some(gi) = gi else { continue };
            if slot == NO_GRAD_SLOT || !inp.requires_grad() {
                continue;
            }
            if gi.shape() != inp.shape() || gi.dtype() != inp.dtype() || gi.device() != inp.device() {
                return Err(Error::Autograd(format!(
                    "backward of `{}` produced a gradient [{} {} {}] for an input [{} {} {}]",
                    node.op,
                    gi.shape(),
                    gi.dtype(),
                    gi.device(),
                    inp.shape(),
                    inp.dtype(),
                    inp.device()
                )));
            }
            pending[slot] = Some(match pending[slot].take() {
                Some(acc) => accumulate(acc, &gi)?,
                None => gi,
            });
        }
    }
    Ok(out)
}
