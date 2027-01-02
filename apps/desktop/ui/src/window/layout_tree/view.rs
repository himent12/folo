//! Taffy tree view over [`super::LayoutTree`]: incremental reuse, divergence recovery,
//! lazy cache allocation, and zero-replay text keep-alive. Owner tag: `"window"`.

use smallvec::SmallVec;
use taffy::{
    AvailableSpace as TaffySpace, Cache, Display, Layout, LayoutInput, LayoutOutput, NodeId, RunMode, Size,
    compute_block_layout, compute_cached_layout, compute_flexbox_layout, compute_grid_layout,
    compute_hidden_layout, compute_leaf_layout,
};

use super::{
    style::LayoutStyle,
    tree::{LayoutTree, MeasuredSlot, NO_CACHE, NodeMeasureFn},
};
use crate::{App, AvailableSpace, Pixels, Window, elements::text::measure_text_node, size};

pub(super) struct View<'a> {
    pub(super) tree: &'a mut LayoutTree,
    pub(super) window: &'a mut Window,
    pub(super) cx: &'a mut App,
    pub(super) scale_factor: f32,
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
                    view.tree.nodes[ix].remeasured = true;
                }
                match (view.tree.style_of(ix).display, view.tree.nodes[ix].count > 0) {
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
        let style = *self.tree.style_of(ix);
        let slot = self.tree.nodes[ix].measured;
        compute_leaf_layout(
            inputs,
            &style,
            |_, _| 0.0,
            |known, available| {
                if slot == MeasuredSlot::None {
                    return Size::ZERO;
                }
                let node = &mut self.tree.nodes[ix];
                node.invocations.push((known, available));
                node.measured_now = true;
                self.run_measure(slot, known, available)
            },
        )
    }

    fn run_measure(
        &mut self,
        slot: MeasuredSlot,
        known: Size<Option<f32>>,
        available: Size<TaffySpace>,
    ) -> Size<f32> {
        let scale_factor = self.scale_factor;
        match slot {
            MeasuredSlot::None => Size::ZERO,
            MeasuredSlot::Text(idx) => {
                let (known_px, avail_px) = unscale_measure_args(known, available, scale_factor);
                let measured = measure_text_node(
                    self.tree.text_measures[idx as usize].as_mut().expect("text measure slot"),
                    known_px,
                    avail_px,
                    self.window,
                    self.cx,
                );
                Size { width: measured.width.0 * scale_factor, height: measured.height.0 * scale_factor }
            }
            MeasuredSlot::UniformList(idx) => {
                self.tree.uniform_lists[idx as usize].measure(known, available, scale_factor)
            }
            MeasuredSlot::Custom(idx) => measure(
                &mut self.tree.custom_measures[idx as usize].measure,
                known,
                available,
                scale_factor,
                self.window,
                self.cx,
            ),
        }
    }

    fn reset_subtree(&mut self, ix: usize, unplaced: bool) {
        let mut stack: SmallVec<[usize; 32]> = SmallVec::from_elem(ix, 1);
        while let Some(ix) = stack.pop() {
            let (measured, measured_now, cache_slot, first, count) = {
                let node = &mut self.tree.nodes[ix];
                node.reusable = false;
                node.answers.clear();
                node.requests.clear();
                node.matched = 0;
                node.invocations.clear();
                node.remeasured = false;
                if unplaced {
                    node.unrounded = Layout::new();
                }
                let was_measured = std::mem::replace(&mut node.measured_now, false);
                (node.measured, was_measured, node.cache_slot, node.first as usize, node.count as usize)
            };
            if cache_slot != NO_CACHE {
                self.tree.caches[cache_slot as usize].clear();
            }
            match measured {
                MeasuredSlot::None | MeasuredSlot::UniformList(_) => {}
                MeasuredSlot::Text(slot) => {
                    if let Some(tm) = self.tree.text_measures[slot as usize].as_mut() {
                        tm.cached = None;
                        tm.cache_keys.clear();
                        if let Some(ext) = tm.external_layout.as_ref() {
                            *ext.0.borrow_mut() = None;
                        }
                    }
                }
                MeasuredSlot::Custom(slot) if measured_now => {
                    if let Some(reset) = self.tree.custom_measures[slot as usize].reset.as_ref() {
                        reset();
                    }
                }
                MeasuredSlot::Custom(_) => {}
            }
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

    pub(super) fn finish(&mut self, root: NodeId) {
        let text_system = self.window.text_system.clone();
        let mut touch = None;
        let mut stack: SmallVec<[(usize, bool); 64]> = SmallVec::from_elem((usize::from(root), false), 1);
        while let Some((ix, covered)) = stack.pop() {
            let node = &self.tree.nodes[ix];
            let mut covers = false;
            if node.reusable {
                let (matched, len) = (node.matched as usize, node.requests.len());
                if matched > 0 && matched < len {
                    touch = None;
                    self.diverge(ix);
                    continue;
                }
                if matched == 0 && len > 0 && !covered {
                    touch = None;
                    self.reset_subtree(ix, true);
                    continue;
                }
                if !node.measured_now && !node.invocations.is_empty() {
                    match node.measured {
                        MeasuredSlot::Text(slot) => {
                            let tm =
                                self.tree.text_measures[slot as usize].as_ref().expect("text measure slot");
                            if tm.cached.is_some() {
                                if !tm.cache_keys.is_empty() {
                                    touch
                                        .get_or_insert_with(|| text_system.begin_touch_wrapped())
                                        .touch(&tm.cache_keys);
                                }
                                if let Some(ext) = tm.external_layout.as_ref() {
                                    *ext.0.borrow_mut() = tm.cached.clone();
                                }
                                self.tree.nodes[ix].measured_now = true;
                            } else {
                                touch = None;
                                self.replay(ix);
                            }
                        }
                        MeasuredSlot::UniformList(_) => {
                            self.tree.nodes[ix].measured_now = true;
                        }
                        MeasuredSlot::Custom(_) => {
                            touch = None;
                            self.replay(ix);
                        }
                        MeasuredSlot::None => {}
                    }
                }
                covers = covered || len > 0;
            }
            let node = &self.tree.nodes[ix];
            let (first, count) = (node.first as usize, node.count as usize);
            stack.extend(self.tree.children[first..first + count].iter().map(|c| (usize::from(*c), covers)));
        }
    }

    fn replay(&mut self, ix: usize) {
        let slot = self.tree.nodes[ix].measured;
        self.tree.nodes[ix].measured_now = true;
        let len = self.tree.nodes[ix].invocations.len();
        for k in 0..len {
            let (known, available) = self.tree.nodes[ix].invocations[k];
            self.run_measure(slot, known, available);
        }
    }
}

#[inline]
fn unscale_measure_args(
    known: Size<Option<f32>>,
    available: Size<TaffySpace>,
    scale_factor: f32,
) -> (crate::Size<Option<Pixels>>, crate::Size<AvailableSpace>) {
    let known = crate::Size {
        width: known.width.map(|e| Pixels(e / scale_factor)),
        height: known.height.map(|e| Pixels(e / scale_factor)),
    };
    let unscale = |space: TaffySpace| match AvailableSpace::from(space) {
        AvailableSpace::Definite(px) => AvailableSpace::Definite(Pixels(px.0 / scale_factor)),
        other => other,
    };
    (known, size(unscale(available.width), unscale(available.height)))
}

fn measure(
    measure: &mut NodeMeasureFn,
    known: Size<Option<f32>>,
    available: Size<TaffySpace>,
    scale_factor: f32,
    window: &mut Window,
    cx: &mut App,
) -> Size<f32> {
    let (known, available) = unscale_measure_args(known, available, scale_factor);
    let measured = measure(known, available, window, cx);
    Size { width: measured.width.0 * scale_factor, height: measured.height.0 * scale_factor }
}

impl taffy::TraversePartialTree for View<'_> {
    type ChildIter<'a>
        = std::iter::Copied<std::slice::Iter<'a, NodeId>>
    where
        Self: 'a;
    crate::impl_fns! {
        fn child_ids(&self, parent: NodeId) -> Self::ChildIter<'_> => self.tree.children(parent).iter().copied();
        fn child_count(&self, parent: NodeId) -> usize => self.tree.nodes[usize::from(parent)].count as usize;
        fn get_child_id(&self, parent: NodeId, index: usize) -> NodeId => self.tree.children(parent)[index];
    }
}
impl taffy::TraverseTree for View<'_> {}

impl taffy::LayoutPartialTree for View<'_> {
    type CoreContainerStyle<'a>
        = &'a LayoutStyle
    where
        Self: 'a;
    type CustomIdent = String;
    crate::impl_fns! {
        fn get_core_container_style(&self, node: NodeId) -> Self::CoreContainerStyle<'_> => self.tree.style_of(usize::from(node));
        fn set_unrounded_layout(&mut self, node: NodeId, layout: &Layout) => self.tree.nodes[usize::from(node)].unrounded = *layout;
        fn resolve_calc_value(&self, _val: *const (), _basis: f32) -> f32 => 0.0;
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
        let n = &self.tree.nodes[usize::from(node)];
        if n.cache_slot == NO_CACHE || (mode == RunMode::PerformLayout && n.remeasured) {
            return None;
        }
        self.tree.caches[n.cache_slot as usize].get(known, avail, mode)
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
        let mut slot = self.tree.nodes[ix].cache_slot;
        if slot == NO_CACHE {
            slot = self.tree.caches.len() as u32;
            self.tree.caches.push(Cache::new());
            self.tree.nodes[ix].cache_slot = slot;
        }
        if mode == RunMode::PerformLayout {
            self.tree.nodes[ix].remeasured = false;
        }
        self.tree.caches[slot as usize].store(known, avail, mode, out);
    }
    fn cache_clear(&mut self, node: NodeId) {
        let ix = usize::from(node);
        let slot = self.tree.nodes[ix].cache_slot;
        if slot != NO_CACHE {
            self.tree.caches[slot as usize].clear();
        }
        self.tree.nodes[ix].remeasured = false;
    }
}

macro_rules! impl_taffy_container {
    ($( $trait:ident : $c_ty:ident, $i_ty:ident, $c_fn:ident, $i_fn:ident );* $(;)?) => {$(
        impl taffy::$trait for View<'_> {
            type $c_ty<'a> = &'a LayoutStyle where Self: 'a;
            type $i_ty<'a> = &'a LayoutStyle where Self: 'a;
            fn $c_fn(&self, node: NodeId) -> Self::$c_ty<'_> { self.tree.style_of(usize::from(node)) }
            fn $i_fn(&self, child: NodeId) -> Self::$i_ty<'_> { self.tree.style_of(usize::from(child)) }
        }
    )*};
}
impl_taffy_container! {
    LayoutBlockContainer: BlockContainerStyle, BlockItemStyle, get_block_container_style, get_block_child_style;
    LayoutFlexboxContainer: FlexboxContainerStyle, FlexboxItemStyle, get_flexbox_container_style, get_flexbox_child_style;
    LayoutGridContainer: GridContainerStyle, GridItemStyle, get_grid_container_style, get_grid_child_style;
}

impl taffy::RoundTree for View<'_> {
    crate::impl_fns! {
        fn get_unrounded_layout(&self, node: NodeId) -> Layout => self.tree.nodes[usize::from(node)].unrounded;
        fn set_final_layout(&mut self, node: NodeId, layout: &Layout) => self.tree.nodes[usize::from(node)].final_layout = *layout;
    }
}
