//! Define-by-run reverse-mode autograd.

use std::cell::Cell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasherDefault, Hasher};
use std::marker::PhantomData;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering};

use smallvec::SmallVec;

use crate::closure::BackwardFn;
use crate::ops::check_shape_eq;
use crate::shared::{Shared, WeakShared, recycle};
use crate::storage::StorageCell;
use crate::tensor::{TensorId, TensorInner};
use crate::{DType, Device, Error, Result, Shape, Tensor};

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
    static BN_SUPPRESSIONS: Cell<usize> = const { Cell::new(0) };
}

/// Generates documented autograd guard and mode helper functions.
macro_rules! autograd_fns {
    ($( $(#[$m:meta])* $vis:vis fn $name:ident $(<$($g:ident),*>)? ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } )*) => {
        $( $(#[$m])* $vis fn $name $(<$($g),*>)? ($($args)*) $(-> $ret)? { $($body)* } )*
    };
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

/// Guard returned by [`no_bn_stats_update`]. Updates resume after the last guard is dropped.
#[must_use = "the guard immediately restores BN stats updates if dropped"]
pub struct NoBnStatsGuard {
    _not_send: PhantomData<*const ()>,
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|g| g.set(self.prev));
    }
}

impl Drop for NoBnStatsGuard {
    fn drop(&mut self) {
        BN_SUPPRESSIONS.set(BN_SUPPRESSIONS.get() - 1);
    }
}

autograd_fns! {
    /// True unless a [`no_grad`] guard is alive on this thread.
    pub fn is_grad_enabled() -> bool { GRAD_ENABLED.with(Cell::get) }
    /// Enable graph recording on this thread until the returned guard is dropped.
    pub fn enable_grad() -> NoGradGuard { grad_mode(true) }
    pub(crate) fn grad_mode(enabled: bool) -> NoGradGuard { NoGradGuard { prev: GRAD_ENABLED.with(|g| g.replace(enabled)), _not_send: PhantomData } }
    /// Run `f` with grad recording disabled.
    pub fn with_no_grad<R>(f: impl FnOnce() -> R) -> R { let _g = no_grad(); f() }
    /// Run `f` with grad recording enabled.
    pub fn with_grad<R>(f: impl FnOnce() -> R) -> R { let _g = enable_grad(); f() }
    /// Whether `BatchNorm2d` updates its running statistics during training forward on this thread.
    #[inline] pub fn is_bn_stats_update_enabled() -> bool { BN_SUPPRESSIONS.get() == 0 }
    /// Suppress `BatchNorm2d` running-statistics updates on this thread while still using batch statistics in
    /// training mode. Nesting-safe and panic-safe.
    #[inline] pub fn no_bn_stats_update() -> NoBnStatsGuard { BN_SUPPRESSIONS.set(BN_SUPPRESSIONS.get() + 1); NoBnStatsGuard { _not_send: PhantomData } }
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
        let (_g, _c, _bn) = (
            grad_mode(self.grad),
            crate::autocast::autocast_as(self.cast),
            RestoreBn(BN_SUPPRESSIONS.replace(self.bn_suppressions)),
        );
        f()
    }
}

/// One optional gradient per input of a node.
pub(crate) type InputGrads = SmallVec<[Option<Tensor>; 2]>;

pub(crate) enum EdgeTarget {
    /// Non-leaf tensor: always requires grad and continues through `Shared<Node>`.
    Node(Shared<Node>),
    /// Leaf tensor: holds a weak handle to observe live `set_requires_grad(false)` toggles and
    /// live `dtype`/`device` without pinning storage.
    ///
    /// Enabling `requires_grad` after forward (`initial_req == false`) never retroactively
    /// differentiates already-recorded ops (whose forward pass may have stripped dead captures),
    /// while disabling it on a live leaf suppresses gradient delivery. If a leaf with
    /// `initial_req == true` is disabled via `set_requires_grad(false)` and then dropped before
    /// `backward`, the weak handle can no longer be upgraded and falls back to `initial_req`.
    Leaf { inner: WeakShared<TensorInner>, initial_req: bool },
}

/// Storage-free graph edge recorded on a backward [`Node`]: retains topology and metadata
/// without pinning the input tensor's [`StorageCell`].
pub(crate) struct GraphEdge {
    id: TensorId,
    shape: Shape,
    dtype: DType,
    device: Device,
    pub target: EdgeTarget,
}

impl GraphEdge {
    autograd_fns! {
        #[inline] pub(crate) fn is_leaf(&self) -> bool { matches!(self.target, EdgeTarget::Leaf { .. }) }
        #[inline] fn node(&self) -> Option<&Shared<Node>> { match &self.target { EdgeTarget::Node(n) => Some(n), EdgeTarget::Leaf { .. } => None } }
    }

    pub(crate) fn from_tensor(t: &Tensor) -> Self {
        let target = match t.node_arc() {
            Some(node) => EdgeTarget::Node(node),
            None => EdgeTarget::Leaf { inner: Shared::downgrade(&t.0), initial_req: t.requires_grad() },
        };
        GraphEdge { id: t.id(), shape: t.shape().clone(), dtype: t.dtype(), device: t.device(), target }
    }

    /// Take the producing node out of an edge whose owner is being torn down.
    #[inline]
    fn take_node(&mut self) -> Option<Shared<Node>> {
        match std::mem::replace(
            &mut self.target,
            EdgeTarget::Leaf { inner: WeakShared::new(), initial_req: false },
        ) {
            EdgeTarget::Node(n) => Some(n),
            EdgeTarget::Leaf { .. } => None,
        }
    }

    /// The dtype and device a gradient for this input must have now, or `None` if it wants no gradient.
    ///
    /// Upgrading a leaf's weak handle is an atomic read-modify-write, so this looks the leaf up once for all three.
    #[inline]
    fn wants_grad(&self) -> Option<(DType, Device)> {
        match &self.target {
            EdgeTarget::Leaf { initial_req: false, .. } => None,
            EdgeTarget::Leaf { inner, .. } => match inner.upgrade() {
                Some(t) => t.requires_grad_live().then(|| (t.dtype(), t.device())),
                None => Some((self.dtype, self.device)),
            },
            EdgeTarget::Node(_) => Some((self.dtype, self.device)),
        }
    }
}

pub(crate) struct BackwardState {
    pub saved: SmallVec<[(Shared<StorageCell>, u64); 2]>,
    pub backward: BackwardFn,
}

impl BackwardState {
    /// Run the backward closure for the last time, dropping its version-check handles before the closure allocates.
    fn run_last(&mut self, op: &'static str, g: &Tensor) -> Result<InputGrads> {
        check_saved_versions(op, &self.saved)?;
        self.saved.clear();
        self.backward.call(g)
    }
}

pub(crate) struct Node {
    pub op: &'static str,
    pub inputs: SmallVec<[GraphEdge; 2]>,
    pub state: RwLock<Option<BackwardState>>,
    consumed: AtomicBool,
}

recycle!(Node);

impl Node {
    pub(crate) fn new(
        op: &'static str,
        inputs: SmallVec<[GraphEdge; 2]>,
        saved: SmallVec<[(Shared<StorageCell>, u64); 2]>,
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

    /// Take the backward state of a node other handles can still reach, marking it consumed for them.
    fn take_state(&self) -> Result<BackwardState> {
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        let state = guard.take().ok_or_else(|| consumed_err(self.op))?;
        self.consumed.store(true, Ordering::Release);
        Ok(state)
    }

    /// Run the backward closure of a node only the caller can reach and drop its state: no lock, and nobody left to
    /// tell that the node is consumed.
    fn run_own(&mut self, g: &Tensor) -> Result<InputGrads> {
        let slot = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        let state = slot.as_mut().ok_or_else(|| consumed_err(self.op))?;
        let grads = state.run_last(self.op, g);
        *slot = None;
        grads
    }

    /// Run the backward closure and keep the graph.
    fn run_kept(&self, g: &Tensor) -> Result<InputGrads> {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        let state = guard.as_ref().ok_or_else(|| consumed_err(self.op))?;
        check_saved_versions(self.op, &state.saved)?;
        state.backward.call(g)
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        type Stack = SmallVec<[Shared<Node>; 4]>;
        fn drain_node(n: &mut Node, stack: &mut Stack) {
            stack.extend(n.inputs.iter_mut().filter_map(GraphEdge::take_node));
            // Drop `state` after moving child `Shared<Node>`s onto `stack` so any non-detached `Tensor`
            // captured by a backward closure decrements its child `Shared<Node>` without recursing.
            let _ = n.state.get_mut().unwrap_or_else(|e| e.into_inner()).take();
        }
        let mut stack = Stack::new();
        drain_node(self, &mut stack);
        while let Some(node) = stack.pop() {
            if let Some(mut n) = node.into_inner() {
                drain_node(&mut n, &mut stack);
            }
        }
    }
}

/// Hasher for [`TensorId`] keys. Ids come from a counter, so SipHash's protection against chosen keys has nothing to
/// protect.
///
/// The map takes the bucket from the low bits and the tag from the high ones. A multiplication mixes only upwards, so
/// ids a power of two apart would share their low bits. Folding the high half down spreads them, at the price of the
/// perfect spread that consecutive ids had.
#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    #[inline]
    fn write_u64(&mut self, id: u64) {
        let h = (self.0 ^ id).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(b as u64));
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type IdMap<V> = HashMap<TensorId, V, BuildHasherDefault<IdHasher>>;

/// Gradients from [`Tensor::backward`], keyed by tensor identity.
#[derive(Default)]
pub struct Grads(IdMap<Tensor>);

impl Grads {
    autograd_fns! {
        /// Gradient of `t`, if reached.
        pub fn get(&self, t: &Tensor) -> Option<&Tensor> { self.0.get(&t.id()) }
        /// Remove and return the gradient of `t`.
        pub fn remove(&mut self, t: &Tensor) -> Option<Tensor> { self.0.remove(&t.id()) }
        /// Set the gradient of `t` (e.g. after clipping).
        pub fn insert(&mut self, t: &Tensor, grad: Tensor) { self.0.insert(t.id(), grad); }
        /// Number of tensors with a gradient.
        pub fn len(&self) -> usize { self.0.len() }
        /// True if no gradient was produced.
        pub fn is_empty(&self) -> bool { self.0.is_empty() }
        /// All `(id, gradient)` pairs, in arbitrary order.
        pub fn iter(&self) -> impl Iterator<Item = (TensorId, &Tensor)> { self.0.iter().map(|(&k, v)| (k, v)) }
    }
}

impl std::fmt::Debug for Grads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.0.iter().map(|(k, v)| (k, v.shape()))).finish()
    }
}

const NO_GRAD_SLOT: u32 = u32::MAX;

/// `n` as a slot number or an offset into the input slots, both of which stay below [`NO_GRAD_SLOT`].
#[inline]
fn slot_index(n: usize) -> Result<u32> {
    match u32::try_from(n) {
        Ok(n) if n != NO_GRAD_SLOT => Ok(n),
        _ => Err(Error::Autograd(format!("backward: the graph has {NO_GRAD_SLOT} or more nodes or edges"))),
    }
}

/// The part of the graph a backward pass reaches, as dense slots in discovery order (slot 0 is the root).
struct Graph {
    /// The leaf each slot delivers to, or `None` for a recorded node.
    leaves: Vec<Option<TensorId>>,
    /// Input slots of every node, one run per node starting at `first_input[slot]`.
    input_slots: Vec<u32>,
    first_input: Vec<u32>,
    /// Slots in post-order: inputs before the nodes that use them.
    order: Vec<u32>,
    /// Some node was already consumed by an earlier [`backward_consuming`].
    consumed: bool,
}

impl Graph {
    fn slot(&self, node: usize, input: usize) -> u32 {
        self.input_slots[self.first_input[node] as usize + input]
    }
}

/// Number the slots `root` reaches, and return the node of each (`None` for leaves).
///
/// The visiting order fixes the order in which gradients of a shared input are summed, hence their bits.
fn topo_order(root: &Tensor) -> Result<(Graph, Vec<Option<&Node>>)> {
    let mut g = Graph {
        leaves: Vec::with_capacity(64),
        input_slots: Vec::with_capacity(128),
        first_input: Vec::with_capacity(64),
        order: Vec::with_capacity(64),
        consumed: false,
    };
    let mut nodes: Vec<Option<&Node>> = Vec::with_capacity(64);
    // Slots of inputs that more than one edge may lead to.
    let mut shared = IdMap::<u32>::default();
    let mut stack: Vec<(u32, u32)> = Vec::with_capacity(64);

    type Nodes<'a> = Vec<Option<&'a Node>>;
    fn push<'a>(g: &mut Graph, nodes: &mut Nodes<'a>, id: TensorId, node: Option<&'a Node>) -> Result<u32> {
        let (slot, first_input) = (slot_index(nodes.len())?, g.input_slots.len());
        // The end bounds the start too, and every index into the run.
        let end = first_input.saturating_add(node.map_or(0, |n| n.inputs.len()));
        slot_index(end)?;
        g.first_input.push(first_input as u32);
        g.leaves.push(node.is_none().then_some(id));
        nodes.push(node);
        match node {
            Some(n) => {
                g.consumed |= n.is_consumed();
                g.input_slots.resize(end, NO_GRAD_SLOT);
            }
            None => g.order.push(slot),
        }
        Ok(slot)
    }

    push(&mut g, &mut nodes, root.id(), root.node())?;
    stack.extend(root.node().map(|_| (0, 0)));
    while let Some((u, next)) = stack.last_mut() {
        let (slot, i) = (*u as usize, *next as usize);
        let Some(edge) = nodes[slot].and_then(|n| n.inputs.get(i)) else {
            g.order.push(*u);
            stack.pop();
            continue;
        };
        *next += 1;
        if edge.wants_grad().is_none() {
            continue;
        }
        // Every edge holds one count on its input, so a count of one means no other edge leads there. That holds
        // for the whole graph under the borrowed root and spares most inputs the map.
        let (target, sole) = match &edge.target {
            EdgeTarget::Node(n) => (Some(&**n), Shared::strong_count(n) == 1),
            EdgeTarget::Leaf { inner, .. } => (None, inner.weak_count() == 1),
        };
        let mut fresh = |g: &mut Graph| -> Result<u32> {
            let idx = push(g, &mut nodes, edge.id, target)?;
            stack.extend(target.map(|_| (idx, 0)));
            Ok(idx)
        };
        let input = if sole {
            fresh(&mut g)?
        } else {
            match shared.entry(edge.id) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => *e.insert(fresh(&mut g)?),
            }
        };
        let at = g.first_input[slot] as usize + i;
        g.input_slots[at] = input;
    }
    Ok((g, nodes))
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

autograd_fns! {
    fn consumed_err(op: &'static str) -> Error { Error::Autograd(format!("backward of `{op}`: graph node was already consumed by backward_consuming()")) }
    fn check_root(op: &'static str, root: &Tensor, seed: &Tensor) -> Result<()> { if !root.requires_grad() { return Err(Error::Autograd(format!("{op}() on a tensor that does not require grad"))); } check_shape_eq(op, root.shape(), seed.shape()) }
    pub(crate) fn backward_consuming(root: Tensor, seed: Tensor) -> Result<Grads> { backward_releasing("backward_consuming", root, seed, Walk::Consume) }
    /// [`backward_consuming`] for a graph the caller built and drops here, which may lead into one it did not build:
    /// frees what only this graph holds as the walk passes it, and keeps nodes that others can still reach.
    pub(crate) fn backward_unshared(root: Tensor, seed: Tensor) -> Result<Grads> { backward_releasing("backward", root, seed, Walk::ConsumeUnshared) }
}

fn check_saved_versions(op: &'static str, saved: &[(Shared<StorageCell>, u64)]) -> Result<()> {
    for (cell, v) in saved {
        let cur = cell.version();
        if cur != *v {
            return Err(Error::ModifiedInPlace { op, recorded: *v, current: cur });
        }
    }
    Ok(())
}

/// What a backward pass does with the nodes it walks.
#[derive(Clone, Copy)]
enum Walk {
    /// Take every node: the graph can be walked once, and later walks of it are errors.
    Consume,
    /// Take the nodes nothing else can reach, and leave shared ones usable.
    ConsumeUnshared,
}

/// Number the graph under `root`, refusing one that an earlier walk consumed.
fn plan(root: &Tensor) -> Result<(Graph, Vec<Option<&Node>>)> {
    let (graph, nodes) = topo_order(root)?;
    if graph.consumed {
        let first = graph.order.iter().rev().filter_map(|&u| nodes[u as usize]).find(|n| n.is_consumed());
        return Err(consumed_err(first.map_or("?", |n| n.op)));
    }
    Ok((graph, nodes))
}

pub(crate) fn backward(root: &Tensor, seed: Tensor) -> Result<Grads> {
    let _guard = no_grad();
    check_root("backward", root, &seed)?;
    let (graph, nodes) = plan(root)?;
    let mut sums = Sums::new(&graph, seed);
    for &u in graph.order.iter().rev() {
        let u = u as usize;
        let Some(g) = sums.take(&graph, u) else { continue };
        let node = nodes[u].expect("only nodes keep a pending gradient");
        let grads = node.run_kept(&g)?;
        drop(g);
        sums.deliver(&graph, u, node, grads)?;
    }
    Ok(sums.out)
}

fn backward_releasing(op: &'static str, root: Tensor, seed: Tensor, walk: Walk) -> Result<Grads> {
    let _guard = no_grad();
    check_root(op, &root, &seed)?;
    let graph = plan(&root)?.0;
    // Each finished node passes the handles of its inputs on and is dropped, so a node whose users are all done is held
    // only here. An input that got no gradient is not passed on and goes with its last user.
    let mut held: Vec<Option<Shared<Node>>> = vec![None; graph.leaves.len()];
    held[0] = root.node_arc();
    drop(root);
    let mut sums = Sums::new(&graph, seed);
    for &u in graph.order.iter().rev() {
        let u = u as usize;
        let Some(g) = sums.take(&graph, u) else { continue };
        let mut node = held[u].take().expect("a node with a gradient has a finished user");
        // Slots of the inputs whose handles this node passes on: those with a gradient, unless another user did it.
        let wanted = |i: usize, sums: &Sums, held: &[Option<Shared<Node>>]| {
            let slot = graph.slot(u, i);
            let wanted = slot != NO_GRAD_SLOT && held[slot as usize].is_none();
            (wanted && sums.pending[slot as usize].is_some()).then_some(slot as usize)
        };
        if let Some(own) = Shared::get_mut(&mut node) {
            let grads = own.run_own(&g)?;
            drop(g);
            sums.deliver(&graph, u, own, grads)?;
            for (i, input) in own.inputs.iter_mut().enumerate() {
                if let Some(slot) = wanted(i, &sums, &held) {
                    held[slot] = input.take_node();
                }
            }
            continue;
        }
        let grads = match walk {
            Walk::Consume => node.take_state()?.run_last(node.op, &g)?,
            Walk::ConsumeUnshared => node.run_kept(&g)?,
        };
        drop(g);
        sums.deliver(&graph, u, &node, grads)?;
        for (i, input) in node.inputs.iter().enumerate() {
            if let Some(slot) = wanted(i, &sums, &held) {
                held[slot] = input.node().cloned();
            }
        }
    }
    Ok(sums.out)
}

/// The gradients of a walk: running sums of slots whose users are not all done, and finished leaves.
struct Sums {
    pending: Vec<Option<Tensor>>,
    out: Grads,
}

impl Sums {
    fn new(graph: &Graph, seed: Tensor) -> Self {
        let mut pending = vec![None; graph.leaves.len()];
        pending[0] = Some(seed);
        let leaves = graph.leaves.iter().flatten().count();
        Self { pending, out: Grads(IdMap::with_capacity_and_hasher(leaves, Default::default())) }
    }

    /// The finished gradient of node `u`. A leaf's goes to the output instead.
    fn take(&mut self, graph: &Graph, u: usize) -> Option<Tensor> {
        let g = self.pending[u].take()?;
        match graph.leaves[u] {
            Some(id) => {
                self.out.0.insert(id, g);
                None
            }
            None => Some(g),
        }
    }

    /// Check the gradients `node` (slot `u`) returned and add them to its inputs' sums.
    fn deliver(&mut self, graph: &Graph, u: usize, node: &Node, grads: InputGrads) -> Result<()> {
        if grads.len() != node.inputs.len() {
            return Err(Error::Autograd(format!(
                "backward of `{}` returned {} gradients for {} inputs",
                node.op,
                grads.len(),
                node.inputs.len()
            )));
        }
        for (i, (inp, gi)) in node.inputs.iter().zip(grads).enumerate() {
            let Some(gi) = gi else { continue };
            let slot = graph.slot(u, i);
            if slot == NO_GRAD_SLOT {
                continue;
            }
            let Some((dtype, device)) = inp.wants_grad() else { continue };
            if gi.shape() != &inp.shape || gi.dtype() != dtype || gi.device() != device {
                return Err(Error::Autograd(format!(
                    "backward of `{}` produced a gradient [{} {} {}] for an input [{} {} {}]",
                    node.op,
                    gi.shape(),
                    gi.dtype(),
                    gi.device(),
                    inp.shape,
                    dtype,
                    device
                )));
            }
            let sum = &mut self.pending[slot as usize];
            *sum = Some(match sum.take() {
                Some(acc) => accumulate(acc, &gi)?,
                None => gi,
            });
        }
        Ok(())
    }
}

#[test]
fn autograd_guard_hash_and_slot_invariants() {
    // Worker keeps suspended batch-norm guards separate.
    let forward = ForwardModes::capture();
    let (first, second) = (no_bn_stats_update(), no_bn_stats_update());
    assert!(forward.run(is_bn_stats_update_enabled));
    assert!(std::panic::catch_unwind(|| forward.run(|| panic!("interrupted forward"))).is_err());
    drop(first);
    assert!(!is_bn_stats_update_enabled());
    let replay = ForwardModes::capture();
    drop(second);
    assert!(is_bn_stats_update_enabled());
    assert!(!replay.run(is_bn_stats_update_enabled));
    assert!(is_bn_stats_update_enabled());
    // IdHasher spreads ids a power of two apart.
    for shift in 0..32 {
        let buckets: std::collections::HashSet<u64> = (0..1024u64)
            .map(|i| {
                let mut h = IdHasher::default();
                h.write_u64(12_345 + (i << shift));
                h.finish() % 1024
            })
            .collect();
        assert!(buckets.len() > 256, "ids 2^{shift} apart fill {} of 1024 buckets", buckets.len());
    }
    // Slot indices stop below NO_GRAD_SLOT.
    let max = NO_GRAD_SLOT as usize;
    assert_eq!((slot_index(0).unwrap(), slot_index(max - 1).unwrap()), (0, NO_GRAD_SLOT - 1));
    for n in [max, max.saturating_add(1), usize::MAX] {
        assert!(matches!(slot_index(n), Err(Error::Autograd(_))), "{n}");
    }
}
