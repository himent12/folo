//! Layout through taffy (`=0.9.0`, GPUI 0.2.2): `TaffyLayoutEngine`, `LayoutTree` (incremental
//! previous-frame subtree reuse with exact fresh-layout fidelity), and the `Window` layout API.
//! Owner tag: `"window"`.
//!
//! Per-frame cache exception: a cached final layout is invalidated once the node is measured (`ComputeSize`)
//! again after being stored, because taffy's block algorithm lays children out at the measuring width.

use std::{
    collections::{HashMap, HashSet},
    hash::{BuildHasherDefault, Hash, Hasher},
};

use smallvec::SmallVec;
use taffy::{
    AvailableSpace as TaffySpace, Cache, Display, Layout, LayoutInput, LayoutOutput, NodeId, RunMode, Size,
    Style, compute_block_layout, compute_cached_layout, compute_flexbox_layout, compute_grid_layout,
    compute_hidden_layout, compute_leaf_layout, compute_root_layout, round_layout,
};

use crate::{
    App, AvailableSpace, Bounds, LayoutId, Pixels, Point, Style as UiStyle, Window, point, size,
    text::fx_hash::FxHasher,
};

pub(crate) type NodeMeasureFn = Box<
    dyn FnMut(
        crate::Size<Option<Pixels>>,
        crate::Size<AvailableSpace>,
        &mut Window,
        &mut App,
    ) -> crate::Size<Pixels>,
>;

/// What a measured node's result depends on besides the requests (unkeyed nodes are never reused).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MeasureKey {
    Text { hash: u64, text: crate::SharedString },
    UniformList { item_count: usize, width_bits: u32, height_bits: u32 },
}

impl MeasureKey {
    fn hash_into(&self, hasher: &mut FxHasher) {
        match self {
            Self::Text { hash, .. } => {
                0u8.hash(hasher);
                hash.hash(hasher);
            }
            Self::UniformList { item_count, width_bits, height_bits } => {
                1u8.hash(hasher);
                item_count.hash(hasher);
                width_bits.hash(hasher);
                height_bits.hash(hasher);
            }
        }
    }
}

pub(crate) struct Measured {
    pub(crate) measure: NodeMeasureFn,
    pub(crate) key: Option<MeasureKey>,
    pub(crate) reset: Option<Box<dyn Fn()>>,
}

type Invocation = (Size<Option<f32>>, Size<TaffySpace>);

#[derive(Default)]
struct Node {
    style: Style,
    first: u32,
    count: u32,
    parent: Option<NodeId>,
    measured: Option<Measured>,
    sig: u64,
    reused_from: Option<u32>,
    reusable: bool,
    answers: SmallVec<[(LayoutInput, LayoutOutput); 1]>,
    requests: SmallVec<[u32; 4]>,
    matched: u32,
    invocations: SmallVec<[Invocation; 1]>,
    measured_now: bool,
    font_generation: u64,
    unrounded: Layout,
    final_layout: Layout,
}

impl Node {
    fn record(&mut self, inputs: LayoutInput, output: LayoutOutput) {
        let k = self.answers.iter().position(|&(i, o)| i == inputs && o == output).unwrap_or_else(|| {
            self.answers.push((inputs, output));
            self.answers.len() - 1
        });
        self.requests.push(k as u32);
    }
}

#[derive(Default)]
pub(crate) struct LayoutTree {
    nodes: Vec<Node>,
    caches: Vec<Cache>,
    remeasured: Vec<bool>,
    children: Vec<NodeId>,
    previous: Vec<Node>,
    previous_children: Vec<NodeId>,
    scale: u32,
    previous_scale: u32,
    by_sig: HashMap<u64, SmallVec<[u32; 1]>, BuildHasherDefault<FxHasher>>,
    taken: Vec<bool>,
    pub(crate) answered: u32,
    pub(crate) computed: u32,
    pub(crate) answered_last: u32,
    pub(crate) computed_last: u32,
}

impl LayoutTree {
    pub(crate) fn clear(&mut self) {
        std::mem::swap(&mut self.nodes, &mut self.previous);
        std::mem::swap(&mut self.children, &mut self.previous_children);
        self.nodes.clear();
        self.caches.clear();
        self.remeasured.clear();
        self.previous_scale = self.scale;
        self.children.clear();
        let room = |len: usize| len + len / 8 + 16;
        let node_room = room(self.previous.len());
        trim(&mut self.nodes, node_room);
        trim(&mut self.caches, node_room);
        trim(&mut self.remeasured, node_room);
        trim(&mut self.children, room(self.previous_children.len()));
        self.by_sig.clear();
        for (ix, node) in self.previous.iter().enumerate() {
            self.by_sig.entry(node.sig).or_default().push(ix as u32);
        }
        self.taken.clear();
        self.taken.resize(self.previous.len(), false);
        self.answered_last = std::mem::take(&mut self.answered);
        self.computed_last = std::mem::take(&mut self.computed);
    }

    pub(crate) fn add(
        &mut self,
        style: Style,
        children: &[NodeId],
        measured: Option<Measured>,
        scale_factor: f32,
        font_generation: u64,
    ) -> NodeId {
        self.scale = scale_factor.to_bits();
        let id = NodeId::from(self.nodes.len());
        let mut hasher = FxHasher::default();
        hash_style(&style, &mut hasher);
        measured.is_some().hash(&mut hasher);
        if let Some(key) = measured.as_ref().and_then(|m| m.key.as_ref()) {
            key.hash_into(&mut hasher);
        }
        for child in children {
            self.nodes[usize::from(*child)].sig.hash(&mut hasher);
        }
        let sig = hasher.finish();
        let reuse = self.find_previous(sig, &style, children, measured.as_ref(), font_generation);
        let first = self.children.len() as u32;
        self.children.extend_from_slice(children);
        for child in children {
            self.nodes[usize::from(*child)].parent = Some(id);
        }
        let mut node = Node {
            style,
            first,
            count: children.len() as u32,
            measured,
            sig,
            font_generation,
            ..Node::default()
        };
        if let Some(prev) = reuse {
            self.taken[prev as usize] = true;
            let old = &mut self.previous[prev as usize];
            node.reused_from = Some(prev);
            node.reusable = true;
            node.answers = std::mem::take(&mut old.answers);
            node.requests = std::mem::take(&mut old.requests);
            node.invocations = std::mem::take(&mut old.invocations);
            node.unrounded = old.unrounded;
        }
        self.nodes.push(node);
        self.caches.push(Cache::new());
        self.remeasured.push(false);
        id
    }

    fn find_previous(
        &self,
        sig: u64,
        style: &Style,
        children: &[NodeId],
        measured: Option<&Measured>,
        font_generation: u64,
    ) -> Option<u32> {
        if self.scale != self.previous_scale {
            return None;
        }
        let key = match measured {
            Some(Measured { key: None, .. }) => return None,
            Some(Measured { key: Some(key), .. }) => Some(key),
            None => None,
        };
        if children.iter().any(|c| {
            let n = &self.nodes[usize::from(*c)];
            !n.reusable || n.reused_from.is_none()
        }) {
            return None;
        }
        self.by_sig.get(&sig)?.iter().copied().find(|&ix| {
            let old = &self.previous[ix as usize];
            !self.taken[ix as usize]
                && old.font_generation == font_generation
                && old.count as usize == children.len()
                && old.measured.as_ref().map(|m| m.key.as_ref()) == measured.map(|_| key)
                && old.style == *style
                && self.previous_children[old.first as usize..(old.first + old.count) as usize]
                    .iter()
                    .zip(children)
                    .all(|(&prev_child, &child)| {
                        self.nodes[usize::from(child)].reused_from == Some(usize::from(prev_child) as u32)
                    })
        })
    }

    pub(crate) fn compute(
        &mut self,
        root: NodeId,
        available: Size<TaffySpace>,
        window: &mut Window,
        cx: &mut App,
    ) {
        let scale_factor = window.scale_factor();
        let mut view = View { tree: self, window, cx, scale_factor };
        compute_root_layout(&mut view, root, available);
        view.finish(root);
        round_layout(&mut view, root);
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        fn spilled<A: smallvec::Array>(v: &SmallVec<A>) -> usize {
            if v.spilled() { v.capacity() * std::mem::size_of::<A::Item>() } else { 0 }
        }
        let records = |nodes: &[Node]| -> usize {
            nodes.iter().map(|n| spilled(&n.answers) + spilled(&n.requests) + spilled(&n.invocations)).sum()
        };
        (self.nodes.capacity() + self.previous.capacity()) * std::mem::size_of::<Node>()
            + self.caches.capacity() * std::mem::size_of::<Cache>()
            + self.remeasured.capacity()
            + (self.children.capacity() + self.previous_children.capacity()) * std::mem::size_of::<NodeId>()
            + records(&self.nodes)
            + records(&self.previous)
    }

    pub(crate) fn final_layout(&self, id: NodeId) -> &Layout {
        &self.nodes[usize::from(id)].final_layout
    }

    pub(crate) fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.nodes[usize::from(id)].parent
    }

    pub(crate) fn children(&self, id: NodeId) -> &[NodeId] {
        let node = &self.nodes[usize::from(id)];
        &self.children[node.first as usize..(node.first + node.count) as usize]
    }
}

#[cfg(test)]
impl LayoutTree {
    pub(crate) fn request(
        &mut self,
        node: NodeId,
        inputs: LayoutInput,
        window: &mut Window,
        cx: &mut App,
    ) -> LayoutOutput {
        use taffy::LayoutPartialTree as _;
        let scale_factor = window.scale_factor();
        View { tree: self, window, cx, scale_factor }.compute_child_layout(node, inputs)
    }

    pub(crate) fn unrounded(&self, id: NodeId) -> &Layout {
        &self.nodes[usize::from(id)].unrounded
    }
}

fn trim<T>(v: &mut Vec<T>, room: usize) {
    if v.capacity() > room + room / 2 {
        v.shrink_to(room);
    }
    v.reserve_exact(room.saturating_sub(v.len()));
}

struct View<'a> {
    tree: &'a mut LayoutTree,
    window: &'a mut Window,
    cx: &'a mut App,
    scale_factor: f32,
}

impl View<'_> {
    fn compute_fresh(&mut self, node: NodeId, inputs: LayoutInput) -> LayoutOutput {
        self.tree.computed += 1;
        let output = if inputs.run_mode == RunMode::PerformHiddenLayout {
            compute_hidden_layout(self, node)
        } else {
            compute_cached_layout(self, node, inputs, |view, node, inputs| {
                let ix = usize::from(node);
                if inputs.run_mode == RunMode::ComputeSize {
                    view.tree.remeasured[ix] = true;
                }
                match (view.tree.nodes[ix].style.display, view.tree.nodes[ix].count > 0) {
                    (Display::None, _) => compute_hidden_layout(view, node),
                    (Display::Block, true) => compute_block_layout(view, node, inputs),
                    (Display::Flex, true) => compute_flexbox_layout(view, node, inputs),
                    (Display::Grid, true) => compute_grid_layout(view, node, inputs),
                    (_, false) => view.compute_leaf(ix, inputs),
                }
            })
        };
        self.tree.nodes[usize::from(node)].record(inputs, output);
        output
    }

    fn compute_leaf(&mut self, ix: usize, inputs: LayoutInput) -> LayoutOutput {
        let (scale_factor, window, cx) = (self.scale_factor, &mut *self.window, &mut *self.cx);
        let node = &mut self.tree.nodes[ix];
        compute_leaf_layout(
            inputs,
            &node.style,
            |_, _| 0.0,
            |known, available| {
                let Some(measured) = node.measured.as_mut() else { return Size::ZERO };
                node.invocations.push((known, available));
                node.measured_now = true;
                measure(&mut measured.measure, known, available, scale_factor, window, cx)
            },
        )
    }

    fn reset_subtree(&mut self, ix: usize, unplaced: bool) {
        let mut stack: SmallVec<[usize; 32]> = SmallVec::from_elem(ix, 1);
        while let Some(ix) = stack.pop() {
            let node = &mut self.tree.nodes[ix];
            node.reusable = false;
            node.answers.clear();
            node.requests.clear();
            node.matched = 0;
            node.invocations.clear();
            self.tree.caches[ix].clear();
            self.tree.remeasured[ix] = false;
            if unplaced {
                node.unrounded = Layout::new();
            }
            if node.measured_now {
                node.measured_now = false;
                if let Some(reset) = node.measured.as_ref().and_then(|m| m.reset.as_ref()) {
                    reset();
                }
            }
            let (first, count) = (node.first as usize, node.count as usize);
            stack.extend(self.tree.children[first..first + count].iter().map(|c| usize::from(*c)));
        }
    }

    fn diverge(&mut self, ix: usize) {
        let node = &self.tree.nodes[ix];
        let answered: SmallVec<[LayoutInput; 8]> =
            node.requests[..node.matched as usize].iter().map(|&k| node.answers[k as usize].0).collect();
        self.reset_subtree(ix, false);
        for inputs in answered {
            self.compute_fresh(NodeId::from(ix), inputs);
        }
    }

    fn finish(&mut self, root: NodeId) {
        let mut stack: SmallVec<[(usize, bool); 64]> = SmallVec::from_elem((usize::from(root), false), 1);
        while let Some((ix, covered)) = stack.pop() {
            let node = &self.tree.nodes[ix];
            let mut covers = false;
            if node.reusable {
                let (matched, len) = (node.matched as usize, node.requests.len());
                if matched > 0 && matched < len {
                    self.diverge(ix);
                    continue;
                }
                if matched == 0 && len > 0 && !covered {
                    self.reset_subtree(ix, true);
                    continue;
                }
                if !node.measured_now && !node.invocations.is_empty() {
                    self.replay(ix);
                }
                covers = covered || len > 0;
            }
            let node = &self.tree.nodes[ix];
            let (first, count) = (node.first as usize, node.count as usize);
            stack.extend(self.tree.children[first..first + count].iter().map(|c| (usize::from(*c), covers)));
        }
    }

    fn replay(&mut self, ix: usize) {
        let (scale_factor, window, cx) = (self.scale_factor, &mut *self.window, &mut *self.cx);
        let node = &mut self.tree.nodes[ix];
        node.measured_now = true;
        if let Some(measured) = node.measured.as_mut() {
            for &(known, available) in &node.invocations {
                measure(&mut measured.measure, known, available, scale_factor, window, cx);
            }
        }
    }
}

fn measure(
    measure: &mut NodeMeasureFn,
    known: Size<Option<f32>>,
    available: Size<TaffySpace>,
    scale_factor: f32,
    window: &mut Window,
    cx: &mut App,
) -> Size<f32> {
    let known = crate::Size {
        width: known.width.map(|e| Pixels(e / scale_factor)),
        height: known.height.map(|e| Pixels(e / scale_factor)),
    };
    let unscale = |space: TaffySpace| match AvailableSpace::from(space) {
        AvailableSpace::Definite(px) => AvailableSpace::Definite(Pixels(px.0 / scale_factor)),
        other => other,
    };
    let measured = measure(known, size(unscale(available.width), unscale(available.height)), window, cx);
    Size { width: measured.width.0 * scale_factor, height: measured.height.0 * scale_factor }
}

fn hash_style(s: &Style, h: &mut FxHasher) {
    let mut raw = |v: taffy::CompactLength| {
        h.write_usize(v.tag());
        h.write_u32(v.value().to_bits());
    };
    for v in [
        s.size.width,
        s.size.height,
        s.min_size.width,
        s.min_size.height,
        s.max_size.width,
        s.max_size.height,
        s.flex_basis,
    ] {
        raw(v.into_raw());
    }
    for r in [s.inset, s.margin] {
        [r.left, r.right, r.top, r.bottom].into_iter().for_each(|v| raw(v.into_raw()));
    }
    for r in [s.padding, s.border] {
        [r.left, r.right, r.top, r.bottom].into_iter().for_each(|v| raw(v.into_raw()));
    }
    raw(s.gap.width.into_raw());
    raw(s.gap.height.into_raw());
    for b in [
        s.display as u8,
        s.position as u8,
        s.overflow.x as u8,
        s.overflow.y as u8,
        s.flex_direction as u8,
        s.flex_wrap as u8,
        s.align_items.map_or(255, |v| v as u8),
        s.align_self.map_or(255, |v| v as u8),
        s.align_content.map_or(255, |v| v as u8),
        s.justify_content.map_or(255, |v| v as u8),
    ] {
        h.write_u8(b);
    }
    for bits in [
        s.flex_grow.to_bits(),
        s.flex_shrink.to_bits(),
        s.scrollbar_width.to_bits(),
        s.aspect_ratio.map_or(u32::MAX, f32::to_bits),
    ] {
        h.write_u32(bits);
    }
    h.write_usize(s.grid_template_rows.len());
    h.write_usize(s.grid_template_columns.len());
}

impl taffy::TraversePartialTree for View<'_> {
    type ChildIter<'a>
        = std::iter::Copied<std::slice::Iter<'a, NodeId>>
    where
        Self: 'a;
    fn child_ids(&self, parent: NodeId) -> Self::ChildIter<'_> {
        self.tree.children(parent).iter().copied()
    }
    fn child_count(&self, parent: NodeId) -> usize {
        self.tree.nodes[usize::from(parent)].count as usize
    }
    fn get_child_id(&self, parent: NodeId, index: usize) -> NodeId {
        self.tree.children(parent)[index]
    }
}
impl taffy::TraverseTree for View<'_> {}

impl taffy::LayoutPartialTree for View<'_> {
    type CoreContainerStyle<'a>
        = &'a Style
    where
        Self: 'a;
    type CustomIdent = String;
    fn get_core_container_style(&self, node: NodeId) -> Self::CoreContainerStyle<'_> {
        &self.tree.nodes[usize::from(node)].style
    }
    fn set_unrounded_layout(&mut self, node: NodeId, layout: &Layout) {
        self.tree.nodes[usize::from(node)].unrounded = *layout;
    }
    fn resolve_calc_value(&self, _val: *const (), _basis: f32) -> f32 {
        0.0
    }
    fn compute_child_layout(&mut self, node: NodeId, inputs: LayoutInput) -> LayoutOutput {
        let ix = usize::from(node);
        let n = &mut self.tree.nodes[ix];
        if n.reusable {
            if let Some(&k) = n.requests.get(n.matched as usize)
                && let (recorded, output) = n.answers[k as usize]
                && recorded == inputs
            {
                n.matched += 1;
                self.tree.answered += 1;
                return output;
            }
            self.diverge(ix);
        }
        self.compute_fresh(node, inputs)
    }
}

impl taffy::CacheTree for View<'_> {
    fn cache_get(
        &self,
        node: NodeId,
        known: Size<Option<f32>>,
        avail: Size<TaffySpace>,
        mode: RunMode,
    ) -> Option<LayoutOutput> {
        let ix = usize::from(node);
        if mode == RunMode::PerformLayout && self.tree.remeasured[ix] {
            return None;
        }
        self.tree.caches[ix].get(known, avail, mode)
    }
    fn cache_store(
        &mut self,
        node: NodeId,
        known: Size<Option<f32>>,
        avail: Size<TaffySpace>,
        mode: RunMode,
        out: LayoutOutput,
    ) {
        let ix = usize::from(node);
        if mode == RunMode::PerformLayout {
            self.tree.remeasured[ix] = false;
        }
        self.tree.caches[ix].store(known, avail, mode, out)
    }
    fn cache_clear(&mut self, node: NodeId) {
        let ix = usize::from(node);
        self.tree.caches[ix].clear();
        self.tree.remeasured[ix] = false;
    }
}

macro_rules! impl_taffy_container {
    ($trait:ident, $c_ty:ident, $i_ty:ident, $c_fn:ident, $i_fn:ident) => {
        impl taffy::$trait for View<'_> {
            type $c_ty<'a>
                = &'a Style
            where
                Self: 'a;
            type $i_ty<'a>
                = &'a Style
            where
                Self: 'a;
            fn $c_fn(&self, node: NodeId) -> Self::$c_ty<'_> {
                &self.tree.nodes[usize::from(node)].style
            }
            fn $i_fn(&self, child: NodeId) -> Self::$i_ty<'_> {
                &self.tree.nodes[usize::from(child)].style
            }
        }
    };
}
impl_taffy_container!(
    LayoutBlockContainer,
    BlockContainerStyle,
    BlockItemStyle,
    get_block_container_style,
    get_block_child_style
);
impl_taffy_container!(
    LayoutFlexboxContainer,
    FlexboxContainerStyle,
    FlexboxItemStyle,
    get_flexbox_container_style,
    get_flexbox_child_style
);
impl_taffy_container!(
    LayoutGridContainer,
    GridContainerStyle,
    GridItemStyle,
    get_grid_container_style,
    get_grid_child_style
);

impl taffy::RoundTree for View<'_> {
    fn get_unrounded_layout(&self, node: NodeId) -> Layout {
        self.tree.nodes[usize::from(node)].unrounded
    }
    fn set_final_layout(&mut self, node: NodeId, layout: &Layout) {
        self.tree.nodes[usize::from(node)].final_layout = *layout;
    }
}

// ── Per-window TaffyLayoutEngine & Window layout API ────────────────────────────────────────────────

#[derive(Default)]
pub(crate) struct TaffyLayoutEngine {
    pub(crate) tree: LayoutTree,
    pub(crate) absolute_layout_bounds: Vec<Option<Bounds<Pixels>>>,
    pub(crate) computed_layouts: HashSet<LayoutId>,
    pub(crate) child_buffer: Vec<NodeId>,
}

impl TaffyLayoutEngine {
    pub(crate) fn clear(&mut self) {
        self.tree.clear();
        self.absolute_layout_bounds.clear();
        self.computed_layouts.clear();
    }

    pub(crate) fn compute_layout(
        &mut self,
        id: LayoutId,
        avail: crate::Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) {
        if !self.computed_layouts.insert(id) {
            let mut stack = SmallVec::<[LayoutId; 64]>::from_elem(id, 1);
            while let Some(id) = stack.pop() {
                if let Some(slot) = self.absolute_layout_bounds.get_mut(usize::from(id.0)) {
                    *slot = None;
                }
                stack.extend(self.tree.children(id.0).iter().copied().map(LayoutId));
            }
        }
        let sf = window.scale_factor();
        let scale = |sp: AvailableSpace| match sp {
            AvailableSpace::Definite(px) => AvailableSpace::Definite(Pixels(px.0 * sf)),
            other => other,
        };
        let taffy_space = Size { width: scale(avail.width).into(), height: scale(avail.height).into() };
        self.tree.compute(id.0, taffy_space, window, cx);
    }

    pub(crate) fn layout_bounds(&mut self, id: LayoutId, sf: f32) -> Bounds<Pixels> {
        let index = usize::from(id.0);
        if let Some(bounds) = self.absolute_layout_bounds.get(index).copied().flatten() {
            return bounds;
        }
        let layout = self.tree.final_layout(id.0);
        let mut bounds = Bounds {
            origin: point(Pixels(layout.location.x / sf), Pixels(layout.location.y / sf)),
            size: size(Pixels(layout.size.width / sf), Pixels(layout.size.height / sf)),
        };
        if let Some(parent) = self.tree.parent(id.0) {
            bounds.origin += self.layout_bounds(LayoutId(parent), sf).origin;
        }
        if index >= self.absolute_layout_bounds.len() {
            self.absolute_layout_bounds.resize(index + 1, None);
        }
        self.absolute_layout_bounds[index] = Some(bounds);
        bounds
    }
}

impl Window {
    /// Adds a layout node for an element with `style` and child nodes `children`.
    pub fn request_layout(
        &mut self,
        style: UiStyle,
        children: impl IntoIterator<Item = LayoutId>,
        _cx: &mut App,
    ) -> LayoutId {
        self.request_layout_ref(&style, children)
    }

    pub(crate) fn request_layout_ref(
        &mut self,
        style: &UiStyle,
        children: impl IntoIterator<Item = LayoutId>,
    ) -> LayoutId {
        let (rem, scale, fgen) = (self.rem_size(), self.scale_factor(), self.text_system.font_generation());
        let eng = self.layout_engine_mut();
        let taffy_style = style.to_taffy(rem, scale);
        eng.child_buffer.clear();
        eng.child_buffer.extend(children.into_iter().map(|id| id.0));
        LayoutId(eng.tree.add(taffy_style, &eng.child_buffer, None, scale, fgen))
    }

    fn request_measured_inner(&mut self, style: &UiStyle, measured: Measured) -> LayoutId {
        let (rem, scale, fgen) = (self.rem_size(), self.scale_factor(), self.text_system.font_generation());
        let taffy_style = style.to_taffy(rem, scale);
        LayoutId(self.layout_engine_mut().tree.add(taffy_style, &[], Some(measured), scale, fgen))
    }

    /// Adds a leaf whose size `measure` computes from known dimensions and available space.
    pub fn request_measured_layout<F>(&mut self, style: UiStyle, measure: F) -> LayoutId
    where
        F: FnMut(
                crate::Size<Option<Pixels>>,
                crate::Size<AvailableSpace>,
                &mut Window,
                &mut App,
            ) -> crate::Size<Pixels>
            + 'static,
    {
        self.request_measured_inner(&style, Measured { measure: Box::new(measure), key: None, reset: None })
    }

    pub(crate) fn request_keyed_measured_layout(
        &mut self,
        style: UiStyle,
        key: MeasureKey,
        reset: impl Fn() + 'static,
        measure: impl FnMut(
            crate::Size<Option<Pixels>>,
            crate::Size<AvailableSpace>,
            &mut Window,
            &mut App,
        ) -> crate::Size<Pixels>
        + 'static,
    ) -> LayoutId {
        self.request_keyed_measured_layout_ref(&style, key, reset, measure)
    }

    pub(crate) fn request_keyed_measured_layout_ref(
        &mut self,
        style: &UiStyle,
        key: MeasureKey,
        reset: impl Fn() + 'static,
        measure: impl FnMut(
            crate::Size<Option<Pixels>>,
            crate::Size<AvailableSpace>,
            &mut Window,
            &mut App,
        ) -> crate::Size<Pixels>
        + 'static,
    ) -> LayoutId {
        self.request_measured_inner(
            style,
            Measured { measure: Box::new(measure), key: Some(key), reset: Some(Box::new(reset)) },
        )
    }

    /// Computes the layout under `layout_id` in `available_space`.
    pub fn compute_layout(
        &mut self,
        layout_id: LayoutId,
        available_space: crate::Size<AvailableSpace>,
        cx: &mut App,
    ) {
        let mut engine = self.layout_engine.take().expect("compute_layout is not re-entrant");
        engine.compute_layout(layout_id, available_space, self, cx);
        self.layout_engine = Some(engine);
    }

    /// A node's bounds in window coordinates (adds the current element offset).
    pub fn layout_bounds(&mut self, layout_id: LayoutId) -> Bounds<Pixels> {
        let sf = self.scale_factor();
        let mut bounds = self.layout_engine_mut().layout_bounds(layout_id, sf);
        bounds.origin += self.element_offset();
        bounds
    }

    /// The current element offset (scroll containers and `prepaint_at` push it).
    pub fn element_offset(&self) -> Point<Pixels> {
        self.element_offset_stack.last().copied().unwrap_or_default()
    }

    fn layout_engine_mut(&mut self) -> &mut TaffyLayoutEngine {
        self.layout_engine.as_mut().expect("the layout engine is out only during compute_layout")
    }
}
