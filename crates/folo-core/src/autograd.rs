//! Define-by-run reverse-mode autograd.

use std::cell::Cell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, Weak};

use smallvec::SmallVec;

use crate::ops::check_shape_eq;
use crate::storage::StorageCell;
use crate::tensor::{TensorId, TensorInner};
use crate::{DType, Device, Error, Result, Shape, Tensor};

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
    static BN_SUPPRESSIONS: Cell<usize> = const { Cell::new(0) };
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

/// Whether `BatchNorm2d` updates its running statistics during training forward on this thread.
#[inline]
pub fn is_bn_stats_update_enabled() -> bool {
    BN_SUPPRESSIONS.get() == 0
}

/// Guard returned by [`no_bn_stats_update`]. Updates resume after the last guard is dropped.
#[must_use = "the guard immediately restores BN stats updates if dropped"]
pub struct NoBnStatsGuard {
    _not_send: PhantomData<*const ()>,
}

impl Drop for NoBnStatsGuard {
    fn drop(&mut self) {
        BN_SUPPRESSIONS.set(BN_SUPPRESSIONS.get() - 1);
    }
}

/// Suppress `BatchNorm2d` running-statistics updates on this thread while still using batch statistics in
/// training mode. Nesting-safe and panic-safe.
#[inline]
pub fn no_bn_stats_update() -> NoBnStatsGuard {
    BN_SUPPRESSIONS.set(BN_SUPPRESSIONS.get() + 1);
    NoBnStatsGuard { _not_send: PhantomData }
}

/// Thread-local forward modes captured before handing work to the CPU pool or splitting a head.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct ForwardModes {
    grad: bool,
    cast: Option<DType>,
    bn_suppressions: usize,
}

impl ForwardModes {
    /// Capture on the caller before Rayon can move the work to another thread.
    pub fn capture() -> Self {
        Self {
            grad: is_grad_enabled(),
            cast: crate::autocast_dtype(),
            bn_suppressions: BN_SUPPRESSIONS.get(),
        }
    }

    /// A worker may be partway through a different forward. Restore its modes even on unwind.
    pub fn run<R: Send>(self, f: impl FnOnce() -> R + Send) -> R {
        struct RestoreBn(usize);
        impl Drop for RestoreBn {
            fn drop(&mut self) {
                BN_SUPPRESSIONS.set(self.0);
            }
        }
        let _g = grad_mode(self.grad);
        let _c = crate::autocast::autocast_as(self.cast);
        let _bn = RestoreBn(BN_SUPPRESSIONS.replace(self.bn_suppressions));
        f()
    }
}

#[test]
fn worker_keeps_suspended_batch_norm_guards_separate() {
    // Simulate a worker picking up an independent forward while two replay guards are alive.
    let forward = ForwardModes::capture();
    let first = no_bn_stats_update();
    let second = no_bn_stats_update();
    assert!(forward.run(is_bn_stats_update_enabled));
    assert!(std::panic::catch_unwind(|| forward.run(|| panic!("interrupted forward"))).is_err());
    drop(first);
    assert!(!is_bn_stats_update_enabled());
    let replay = ForwardModes::capture();
    drop(second);
    assert!(is_bn_stats_update_enabled());
    assert!(!replay.run(is_bn_stats_update_enabled));
    assert!(is_bn_stats_update_enabled());
}

pub(crate) type BackwardFn = Box<dyn Fn(&Tensor) -> Result<SmallVec<[Option<Tensor>; 2]>> + Send + Sync>;

#[derive(Clone)]
pub(crate) enum EdgeTarget {
    /// Non-leaf tensor: always requires grad and continues through `Arc<Node>`.
    Node(Arc<Node>),
    /// Leaf tensor: holds a weak handle to observe live `set_requires_grad(false)` toggles and
    /// live `dtype`/`device` without pinning storage.
    ///
    /// Enabling `requires_grad` after forward (`initial_req == false`) never retroactively
    /// differentiates already-recorded ops (whose forward pass may have stripped dead captures),
    /// while disabling it on a live leaf suppresses gradient delivery. If a leaf with
    /// `initial_req == true` is disabled via `set_requires_grad(false)` and then dropped before
    /// `backward`, the weak handle can no longer be upgraded and falls back to `initial_req`.
    Leaf { inner: Weak<TensorInner>, initial_req: bool },
}

/// Storage-free graph edge recorded on a backward [`Node`]: retains topology and metadata
/// without pinning the input tensor's [`StorageCell`].
#[derive(Clone)]
pub(crate) struct GraphEdge {
    pub id: TensorId,
    pub shape: Shape,
    dtype: DType,
    device: Device,
    pub target: EdgeTarget,
}

impl GraphEdge {
    pub(crate) fn from_tensor(t: &Tensor) -> Self {
        let target = match t.node_arc() {
            Some(node) => EdgeTarget::Node(node),
            None => EdgeTarget::Leaf { inner: Arc::downgrade(&t.0), initial_req: t.requires_grad() },
        };
        GraphEdge { id: t.id(), shape: t.shape().clone(), dtype: t.dtype(), device: t.device(), target }
    }

    #[inline]
    pub(crate) fn is_leaf(&self) -> bool {
        matches!(self.target, EdgeTarget::Leaf { .. })
    }

    #[inline]
    pub(crate) fn node(&self) -> Option<&Arc<Node>> {
        match &self.target {
            EdgeTarget::Node(n) => Some(n),
            EdgeTarget::Leaf { .. } => None,
        }
    }

    #[inline]
    pub(crate) fn take_node(&mut self) -> Option<Arc<Node>> {
        match std::mem::replace(&mut self.target, EdgeTarget::Leaf { inner: Weak::new(), initial_req: false })
        {
            EdgeTarget::Node(n) => Some(n),
            other @ EdgeTarget::Leaf { .. } => {
                self.target = other;
                None
            }
        }
    }

    #[inline]
    pub(crate) fn requires_grad(&self) -> bool {
        match &self.target {
            EdgeTarget::Node(_) => true,
            EdgeTarget::Leaf { inner, initial_req } => {
                *initial_req && inner.upgrade().is_none_or(|t| t.requires_grad_live())
            }
        }
    }

    #[inline]
    pub(crate) fn dtype(&self) -> DType {
        match &self.target {
            EdgeTarget::Node(_) => self.dtype,
            EdgeTarget::Leaf { inner, .. } => inner.upgrade().map_or(self.dtype, |t| t.dtype()),
        }
    }

    #[inline]
    pub(crate) fn device(&self) -> Device {
        match &self.target {
            EdgeTarget::Node(_) => self.device,
            EdgeTarget::Leaf { inner, .. } => inner.upgrade().map_or(self.device, |t| t.device()),
        }
    }
}

pub(crate) struct BackwardState {
    pub saved: SmallVec<[(Arc<StorageCell>, u64); 2]>,
    pub backward: BackwardFn,
}

pub(crate) struct Node {
    pub op: &'static str,
    pub inputs: SmallVec<[GraphEdge; 2]>,
    pub state: RwLock<Option<BackwardState>>,
    consumed: AtomicBool,
}

impl Node {
    pub(crate) fn new(
        op: &'static str,
        inputs: SmallVec<[GraphEdge; 2]>,
        saved: SmallVec<[(Arc<StorageCell>, u64); 2]>,
        backward: BackwardFn,
    ) -> Self {
        Node {
            op,
            inputs,
            state: RwLock::new(Some(BackwardState { saved, backward })),
            consumed: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(crate) fn is_consumed(&self) -> bool {
        self.consumed.load(Ordering::Acquire)
    }

    pub(crate) fn take_state(&self) -> Result<BackwardState> {
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        let state = guard.take().ok_or_else(|| consumed_err(self.op))?;
        self.consumed.store(true, Ordering::Release);
        Ok(state)
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        fn drain_node(n: &mut Node, stack: &mut Vec<Arc<Node>>) {
            for edge in n.inputs.drain(..) {
                if let EdgeTarget::Node(child) = edge.target {
                    stack.push(child);
                }
            }
            // Drop `state` after moving child `Arc<Node>`s onto `stack` so any non-detached `Tensor`
            // captured by a backward closure decrements its child `Arc<Node>` without recursing.
            let _ = n.state.get_mut().unwrap_or_else(|e| e.into_inner()).take();
        }
        let mut stack = Vec::new();
        drain_node(self, &mut stack);
        while let Some(arc) = stack.pop() {
            if let Some(mut n) = Arc::into_inner(arc) {
                drain_node(&mut n, &mut stack);
            }
        }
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
    nodes: Vec<GraphEdge>,
    child_slots: Vec<SmallVec<[usize; 2]>>,
    order: Vec<usize>,
}

fn topo_order(root: &Tensor) -> Graph {
    let (mut nodes, mut child_slots, mut order) =
        (vec![GraphEdge::from_tensor(root)], vec![SmallVec::new()], Vec::new());
    let mut ids = HashMap::from([(root.id(), 0usize)]);
    let mut stack = vec![(0usize, 0usize)];
    while let Some((u, i)) = stack.pop() {
        let Some((cid, req)) =
            nodes[u].node().and_then(|n| n.inputs.get(i)).map(|c| (c.id, c.requires_grad()))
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

fn consumed_err(op: &'static str) -> Error {
    Error::Autograd(format!("backward of `{op}`: graph node was already consumed by backward_consuming()"))
}

fn check_saved_versions(op: &'static str, saved: &[(Arc<StorageCell>, u64)]) -> Result<()> {
    for (cell, v) in saved {
        let cur = cell.version();
        if cur != *v {
            return Err(Error::ModifiedInPlace { op, recorded: *v, current: cur });
        }
    }
    Ok(())
}

fn prepare_backward(op: &'static str, root: &Tensor, seed: &Tensor) -> Result<Graph> {
    if !root.requires_grad() {
        return Err(Error::Autograd(format!("{op}() on a tensor that does not require grad")));
    }
    check_shape_eq(op, root.shape(), seed.shape())?;
    Ok(topo_order(root))
}

pub(crate) fn backward(root: &Tensor, seed: Tensor) -> Result<Grads> {
    let _guard = no_grad();
    run_backward(prepare_backward("backward", root, &seed)?, seed, false)
}

pub(crate) fn backward_consuming(root: Tensor, seed: Tensor) -> Result<Grads> {
    let _guard = no_grad();
    let graph = prepare_backward("backward_consuming", &root, &seed)?;
    drop(root);
    run_backward(graph, seed, true)
}

fn run_backward(mut graph: Graph, seed: Tensor, consuming: bool) -> Result<Grads> {
    for &u in graph.order.iter().rev() {
        if let Some(node) = graph.nodes[u].node()
            && node.is_consumed()
        {
            return Err(consumed_err(node.op));
        }
    }
    let mut pending: Vec<Option<Tensor>> = vec![None; graph.nodes.len()];
    pending[0] = Some(seed);
    let mut out = Grads::default();
    for &u in graph.order.iter().rev() {
        let Some(g) = pending[u].take() else {
            if consuming {
                let _ = graph.nodes[u].take_node();
            }
            continue;
        };
        let owned_node;
        let node_opt: Option<&Node> = if consuming {
            owned_node = graph.nodes[u].take_node();
            owned_node.as_deref()
        } else {
            graph.nodes[u].node().map(Arc::as_ref)
        };
        let Some(node) = node_opt else {
            out.0.insert(graph.nodes[u].id, g);
            continue;
        };
        let gins = if consuming {
            let BackwardState { saved, backward } = node.take_state()?;
            check_saved_versions(node.op, &saved)?;
            drop(saved);
            let gins = backward(&g)?;
            drop(backward);
            gins
        } else {
            let guard = node.state.read().unwrap_or_else(|e| e.into_inner());
            let state = guard.as_ref().ok_or_else(|| consumed_err(node.op))?;
            check_saved_versions(node.op, &state.saved)?;
            (state.backward)(&g)?
        };
        drop(g);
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
            let (inp_dtype, inp_device) = (inp.dtype(), inp.device());
            if gi.shape() != &inp.shape || gi.dtype() != inp_dtype || gi.device() != inp_device {
                return Err(Error::Autograd(format!(
                    "backward of `{}` produced a gradient [{} {} {}] for an input [{} {} {}]",
                    node.op,
                    gi.shape(),
                    gi.dtype(),
                    gi.device(),
                    inp.shape,
                    inp_dtype,
                    inp_device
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
