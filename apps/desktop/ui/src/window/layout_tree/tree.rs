//! Incremental previous-frame layout tree: compact node/style storage, lazy Taffy caches,
//! O(1) intrusive signature matching, and inline measured-leaf side tables. Owner tag: `"window"`.

use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hash, Hasher},
};

use smallvec::SmallVec;
use taffy::{
    AvailableSpace as TaffySpace, Cache, Layout, LayoutInput, LayoutOutput, NodeId, Size,
    compute_root_layout, round_layout,
};

use super::{style::LayoutStyle, view::View};
use crate::{
    App, AvailableSpace, Pixels, SharedString, TextLayout, TextRun, TextStyle, Window,
    elements::text::{TextLayoutInner, text_measure_hash},
    text::{TextCacheKey, fx_hash::FxHasher},
};

pub(super) const DEFAULT_STYLE_IDX: u32 = u32::MAX;
pub(super) const NO_CACHE: u32 = u32::MAX;
const END_CHAIN: u32 = u32::MAX;

pub(crate) type NodeMeasureFn = Box<
    dyn FnMut(
        crate::Size<Option<Pixels>>,
        crate::Size<AvailableSpace>,
        &mut Window,
        &mut App,
    ) -> crate::Size<Pixels>,
>;

/// What a measured node's result depends on besides the requests (unkeyed nodes are never reused).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MeasureKey {
    Text { hash: u64, text: SharedString },
}

impl MeasureKey {
    fn hash_into(&self, hasher: &mut FxHasher) {
        match self {
            Self::Text { hash, .. } => {
                0u8.hash(hasher);
                hash.hash(hasher);
            }
        }
    }
}

/// Inline text measurement record stored in `LayoutTree::text_measures` (zero per-node closure boxes).
#[derive(Default)]
pub(crate) struct TextMeasure {
    pub(crate) hash: u64,
    pub(crate) text: SharedString,
    pub(crate) runs: Option<Vec<TextRun>>,
    pub(crate) font_size: Pixels,
    pub(crate) line_height: Pixels,
    pub(crate) text_style: TextStyle,
    pub(crate) cached: Option<TextLayoutInner>,
    pub(crate) cache_keys: SmallVec<[TextCacheKey; 1]>,
    pub(crate) external_layout: Option<TextLayout>,
}

/// Inline uniform-list measurement record (pure arithmetic, zero closure boxes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct UniformListMeasure {
    pub(super) item_count: usize,
    pub(super) width_bits: u32,
    pub(super) height_bits: u32,
}

impl UniformListMeasure {
    #[inline]
    fn hash_into(&self, hasher: &mut FxHasher) {
        2u8.hash(hasher);
        self.item_count.hash(hasher);
        self.width_bits.hash(hasher);
        self.height_bits.hash(hasher);
    }

    #[inline]
    pub(super) fn measure(
        &self,
        known: Size<Option<f32>>,
        available: Size<TaffySpace>,
        scale_factor: f32,
    ) -> Size<f32> {
        let item_w = f32::from_bits(self.width_bits);
        let item_h = f32::from_bits(self.height_bits);
        let desired_h = item_h * self.item_count as f32;
        let width = match known.width {
            Some(w) => w / scale_factor,
            None => match available.width {
                TaffySpace::Definite(w) => w / scale_factor,
                _ => item_w,
            },
        };
        let height = match available.height {
            TaffySpace::Definite(h) => desired_h.min(h / scale_factor),
            _ => desired_h,
        };
        Size { width: width * scale_factor, height: height * scale_factor }
    }
}

pub(super) struct CustomMeasure {
    pub(super) measure: NodeMeasureFn,
    pub(super) key: Option<MeasureKey>,
    pub(super) reset: Option<Box<dyn Fn()>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum MeasuredSlot {
    #[default]
    None,
    Text(u32),
    UniformList(u32),
    Custom(u32),
}

pub(super) type Invocation = (Size<Option<f32>>, Size<TaffySpace>);

#[derive(Default)]
pub(super) struct Node {
    pub(super) style_idx: u32,
    pub(super) first: u32,
    pub(super) count: u32,
    pub(super) parent: Option<NodeId>,
    pub(super) measured: MeasuredSlot,
    pub(super) sig: u64,
    pub(super) reused_from: Option<u32>,
    pub(super) reusable: bool,
    pub(super) cache_slot: u32,
    pub(super) remeasured: bool,
    pub(super) answers: SmallVec<[(LayoutInput, LayoutOutput); 1]>,
    pub(super) requests: SmallVec<[u32; 4]>,
    pub(super) matched: u32,
    pub(super) invocations: SmallVec<[Invocation; 1]>,
    pub(super) measured_now: bool,
    pub(super) font_generation: u64,
    pub(super) unrounded: Layout,
    pub(super) final_layout: Layout,
}

impl Node {
    pub(super) fn record(&mut self, inputs: LayoutInput, output: LayoutOutput) {
        let k = self.answers.iter().position(|&(i, o)| i == inputs && o == output).unwrap_or_else(|| {
            self.answers.push((inputs, output));
            self.answers.len() - 1
        });
        self.requests.push(k as u32);
    }
}

#[derive(Default)]
pub(crate) struct LayoutTree {
    pub(super) nodes: Vec<Node>,
    pub(super) styles: Vec<LayoutStyle>,
    pub(super) caches: Vec<Cache>,
    pub(super) children: Vec<NodeId>,
    pub(super) text_measures: Vec<Option<TextMeasure>>,
    pub(super) uniform_lists: Vec<UniformListMeasure>,
    pub(super) custom_measures: Vec<CustomMeasure>,
    previous: Vec<Node>,
    previous_styles: Vec<LayoutStyle>,
    previous_children: Vec<NodeId>,
    previous_text_measures: Vec<Option<TextMeasure>>,
    previous_uniform_lists: Vec<UniformListMeasure>,
    previous_custom_measures: Vec<CustomMeasure>,
    previous_caches_len: usize,
    scale: u32,
    previous_scale: u32,
    by_sig: HashMap<u64, u32, BuildHasherDefault<FxHasher>>,
    sig_next: Vec<u32>,
    pub(crate) answered: u32,
    pub(crate) computed: u32,
    pub(crate) answered_last: u32,
    pub(crate) computed_last: u32,
}

impl LayoutTree {
    pub(crate) fn clear(&mut self) {
        std::mem::swap(&mut self.nodes, &mut self.previous);
        std::mem::swap(&mut self.styles, &mut self.previous_styles);
        std::mem::swap(&mut self.children, &mut self.previous_children);
        std::mem::swap(&mut self.text_measures, &mut self.previous_text_measures);
        std::mem::swap(&mut self.uniform_lists, &mut self.previous_uniform_lists);
        std::mem::swap(&mut self.custom_measures, &mut self.previous_custom_measures);
        self.previous_caches_len = self.caches.len();
        self.nodes.clear();
        self.styles.clear();
        self.caches.clear();
        self.children.clear();
        self.text_measures.clear();
        self.uniform_lists.clear();
        self.custom_measures.clear();
        self.previous_scale = self.scale;
        let room = |len: usize| len + len / 8 + 16;
        let node_room = room(self.previous.len());
        trim(&mut self.nodes, node_room);
        trim(&mut self.styles, room(self.previous_styles.len()));
        trim_shrink_only(&mut self.caches, room(self.previous_caches_len));
        trim(&mut self.children, room(self.previous_children.len()));
        trim(&mut self.text_measures, room(self.previous_text_measures.len()));
        trim(&mut self.uniform_lists, room(self.previous_uniform_lists.len()));
        trim_shrink_only(&mut self.custom_measures, room(self.previous_custom_measures.len()));

        self.by_sig.clear();
        if self.by_sig.capacity() > node_room * 2 {
            self.by_sig.shrink_to(node_room);
        }
        self.sig_next.clear();
        trim(&mut self.sig_next, node_room);
        self.sig_next.resize(self.previous.len(), END_CHAIN);
        for ix in (0..self.previous.len()).rev() {
            let sig = self.previous[ix].sig;
            let prev_head = self.by_sig.insert(sig, ix as u32).unwrap_or(END_CHAIN);
            self.sig_next[ix] = prev_head;
        }
        self.answered_last = std::mem::take(&mut self.answered);
        self.computed_last = std::mem::take(&mut self.computed);
    }

    #[inline]
    pub(super) fn style_of(&self, ix: usize) -> &LayoutStyle {
        let s = self.nodes[ix].style_idx;
        if s == DEFAULT_STYLE_IDX { &LayoutStyle::DEFAULT } else { &self.styles[s as usize] }
    }

    #[inline]
    fn prev_style_of(&self, ix: usize) -> &LayoutStyle {
        let s = self.previous[ix].style_idx;
        if s == DEFAULT_STYLE_IDX { &LayoutStyle::DEFAULT } else { &self.previous_styles[s as usize] }
    }

    fn take_previous(&mut self, sig: u64, mut matches: impl FnMut(&Self, usize) -> bool) -> Option<u32> {
        if self.scale != self.previous_scale {
            return None;
        }
        let head = *self.by_sig.get(&sig)?;
        let mut cur = head;
        let mut prev_ix: Option<usize> = None;
        while cur != END_CHAIN {
            let ix = cur as usize;
            if matches(self, ix) {
                let next = self.sig_next[ix];
                match prev_ix {
                    None => {
                        if let Some(slot) = self.by_sig.get_mut(&sig) {
                            *slot = next;
                        }
                    }
                    Some(p) => self.sig_next[p] = next,
                }
                return Some(cur);
            }
            prev_ix = Some(ix);
            cur = self.sig_next[ix];
        }
        None
    }

    fn children_match(&self, prev_ix: usize, children: &[NodeId]) -> bool {
        let old = &self.previous[prev_ix];
        old.count as usize == children.len()
            && self.previous_children[old.first as usize..(old.first + old.count) as usize]
                .iter()
                .zip(children)
                .all(|(&prev_child, &child)| {
                    self.nodes[usize::from(child)].reused_from == Some(usize::from(prev_child) as u32)
                })
    }

    fn all_children_reusable(&self, children: &[NodeId]) -> bool {
        !children.iter().any(|c| {
            let n = &self.nodes[usize::from(*c)];
            !n.reusable || n.reused_from.is_none()
        })
    }

    fn finish_add(
        &mut self,
        style: Option<LayoutStyle>,
        children: &[NodeId],
        measured: MeasuredSlot,
        sig: u64,
        font_generation: u64,
        reuse: Option<u32>,
    ) -> NodeId {
        let id = NodeId::from(self.nodes.len());
        let style_idx = match style {
            None => DEFAULT_STYLE_IDX,
            Some(s) => {
                let ix = self.styles.len() as u32;
                self.styles.push(s);
                ix
            }
        };
        let first = self.children.len() as u32;
        self.children.extend_from_slice(children);
        for child in children {
            self.nodes[usize::from(*child)].parent = Some(id);
        }
        let mut node = Node {
            style_idx,
            first,
            count: children.len() as u32,
            measured,
            sig,
            cache_slot: NO_CACHE,
            font_generation,
            ..Node::default()
        };
        if let Some(prev) = reuse {
            let old = &mut self.previous[prev as usize];
            node.reused_from = Some(prev);
            node.reusable = true;
            node.answers = std::mem::take(&mut old.answers);
            node.requests = std::mem::take(&mut old.requests);
            node.invocations = std::mem::take(&mut old.invocations);
            node.unrounded = old.unrounded;
        }
        self.nodes.push(node);
        id
    }

    pub(super) fn add_plain(
        &mut self,
        style: Option<LayoutStyle>,
        children: &[NodeId],
        scale_factor: f32,
        font_generation: u64,
    ) -> NodeId {
        self.scale = scale_factor.to_bits();
        let mut hasher = match &style {
            Some(s) => {
                let mut h = FxHasher::default();
                s.hash_into(&mut h);
                h
            }
            None => LayoutStyle::default_hasher(),
        };
        0u8.hash(&mut hasher);
        for child in children {
            self.nodes[usize::from(*child)].sig.hash(&mut hasher);
        }
        let sig = hasher.finish();
        let reuse = if self.all_children_reusable(children) {
            let cmp_style = style.as_ref().unwrap_or(&LayoutStyle::DEFAULT);
            let is_default = style.is_none();
            self.take_previous(sig, |tree, ix| {
                let old = &tree.previous[ix];
                old.font_generation == font_generation
                    && old.measured == MeasuredSlot::None
                    && ((is_default && old.style_idx == DEFAULT_STYLE_IDX)
                        || tree.prev_style_of(ix) == cmp_style)
                    && tree.children_match(ix, children)
            })
        } else {
            None
        };
        self.finish_add(style, children, MeasuredSlot::None, sig, font_generation, reuse)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_text(
        &mut self,
        text: SharedString,
        runs: Option<Vec<TextRun>>,
        font_size: Pixels,
        line_height: Pixels,
        text_style: &TextStyle,
        external_layout: Option<TextLayout>,
        scale_factor: f32,
        font_generation: u64,
    ) -> NodeId {
        self.scale = scale_factor.to_bits();
        let hash = text_measure_hash(&text, font_size, line_height, runs.as_deref(), text_style);
        let mut hasher = LayoutStyle::default_hasher();
        1u8.hash(&mut hasher);
        hash.hash(&mut hasher);
        let sig = hasher.finish();
        let reuse = self.take_previous(sig, |tree, ix| {
            let old = &tree.previous[ix];
            if old.font_generation != font_generation || old.count != 0 || old.style_idx != DEFAULT_STYLE_IDX
            {
                return false;
            }
            let MeasuredSlot::Text(old_slot) = old.measured else { return false };
            let Some(old_tm) = tree.previous_text_measures[old_slot as usize].as_ref() else {
                return false;
            };
            text_measure_matches(old_tm, hash, &text, font_size, line_height, runs.as_deref(), text_style)
        });
        let tm = if let Some(prev) = reuse
            && let MeasuredSlot::Text(old_slot) = self.previous[prev as usize].measured
            && let Some(mut tm) = self.previous_text_measures[old_slot as usize].take()
        {
            if runs.is_none() && tm.runs.is_none() {
                let dec_changed = tm.text_style.color != text_style.color
                    || tm.text_style.background_color != text_style.background_color
                    || tm.text_style.underline != text_style.underline
                    || tm.text_style.strikethrough != text_style.strikethrough;
                if dec_changed {
                    tm.text_style.color = text_style.color;
                    tm.text_style.background_color = text_style.background_color;
                    tm.text_style.underline = text_style.underline;
                    tm.text_style.strikethrough = text_style.strikethrough;
                    if let Some(cached) = tm.cached.as_mut() {
                        for line in &mut cached.lines {
                            for dec in &mut line.decoration_runs {
                                dec.color = text_style.color;
                                dec.background_color = text_style.background_color;
                                dec.underline = text_style.underline;
                                dec.strikethrough = text_style.strikethrough;
                            }
                        }
                    }
                }
            } else if tm.runs != runs {
                tm.runs = runs;
                tm.cached = None;
                tm.cache_keys.clear();
            }
            if let Some(cached) = tm.cached.as_mut() {
                cached.bounds = None;
            }
            tm.external_layout = external_layout;
            tm
        } else {
            TextMeasure {
                hash,
                text,
                runs,
                font_size,
                line_height,
                text_style: text_style.clone(),
                cached: None,
                cache_keys: SmallVec::new(),
                external_layout,
            }
        };
        let slot = self.text_measures.len() as u32;
        self.text_measures.push(Some(tm));
        self.finish_add(None, &[], MeasuredSlot::Text(slot), sig, font_generation, reuse)
    }

    pub(super) fn add_uniform_list(
        &mut self,
        style: LayoutStyle,
        measure: UniformListMeasure,
        scale_factor: f32,
        font_generation: u64,
    ) -> NodeId {
        self.scale = scale_factor.to_bits();
        let mut hasher = FxHasher::default();
        style.hash_into(&mut hasher);
        measure.hash_into(&mut hasher);
        let sig = hasher.finish();
        let reuse = self.take_previous(sig, |tree, ix| {
            let old = &tree.previous[ix];
            if old.font_generation != font_generation || old.count != 0 || *tree.prev_style_of(ix) != style {
                return false;
            }
            let MeasuredSlot::UniformList(old_slot) = old.measured else { return false };
            tree.previous_uniform_lists[old_slot as usize] == measure
        });
        let slot = self.uniform_lists.len() as u32;
        self.uniform_lists.push(measure);
        self.finish_add(Some(style), &[], MeasuredSlot::UniformList(slot), sig, font_generation, reuse)
    }

    pub(super) fn add_custom(
        &mut self,
        style: LayoutStyle,
        measured: CustomMeasure,
        scale_factor: f32,
        font_generation: u64,
    ) -> NodeId {
        self.scale = scale_factor.to_bits();
        let mut hasher = FxHasher::default();
        style.hash_into(&mut hasher);
        3u8.hash(&mut hasher);
        if let Some(key) = measured.key.as_ref() {
            key.hash_into(&mut hasher);
        }
        let sig = hasher.finish();
        let reuse = if let Some(key) = measured.key.as_ref() {
            self.take_previous(sig, |tree, ix| {
                let old = &tree.previous[ix];
                if old.font_generation != font_generation
                    || old.count != 0
                    || *tree.prev_style_of(ix) != style
                {
                    return false;
                }
                let MeasuredSlot::Custom(old_slot) = old.measured else { return false };
                tree.previous_custom_measures[old_slot as usize].key.as_ref() == Some(key)
            })
        } else {
            None
        };
        let slot = self.custom_measures.len() as u32;
        self.custom_measures.push(measured);
        self.finish_add(Some(style), &[], MeasuredSlot::Custom(slot), sig, font_generation, reuse)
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
            + (self.styles.capacity() + self.previous_styles.capacity()) * std::mem::size_of::<LayoutStyle>()
            + self.caches.capacity() * std::mem::size_of::<Cache>()
            + (self.children.capacity() + self.previous_children.capacity()) * std::mem::size_of::<NodeId>()
            + (self.text_measures.capacity() + self.previous_text_measures.capacity())
                * std::mem::size_of::<Option<TextMeasure>>()
            + (self.uniform_lists.capacity() + self.previous_uniform_lists.capacity())
                * std::mem::size_of::<UniformListMeasure>()
            + (self.custom_measures.capacity() + self.previous_custom_measures.capacity())
                * std::mem::size_of::<CustomMeasure>()
            + self.sig_next.capacity() * std::mem::size_of::<u32>()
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

    pub(super) fn text_measure(&self, id: NodeId) -> Option<&TextMeasure> {
        match self.nodes[usize::from(id)].measured {
            MeasuredSlot::Text(slot) => self.text_measures.get(slot as usize).and_then(Option::as_ref),
            _ => None,
        }
    }

    pub(super) fn text_measure_mut(&mut self, id: NodeId) -> Option<&mut TextMeasure> {
        match self.nodes[usize::from(id)].measured {
            MeasuredSlot::Text(slot) => self.text_measures.get_mut(slot as usize).and_then(Option::as_mut),
            _ => None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn text_measure_matches(
    old: &TextMeasure,
    hash: u64,
    text: &SharedString,
    font_size: Pixels,
    line_height: Pixels,
    runs: Option<&[TextRun]>,
    style: &TextStyle,
) -> bool {
    old.hash == hash
        && old.text == *text
        && old.font_size == font_size
        && old.line_height == line_height
        && old.runs.is_some() == runs.is_some()
        && old.text_style.white_space == style.white_space
        && old.text_style.line_clamp == style.line_clamp
        && old.text_style.text_overflow == style.text_overflow
        && old.text_style.font_weight == style.font_weight
        && old.text_style.font_style == style.font_style
        && old.text_style.font_family == style.font_family
        && old.text_style.font_features == style.font_features
        && old.text_style.font_fallbacks == style.font_fallbacks
        && match (old.runs.as_deref(), runs) {
            (Some(a), Some(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len == y.len && x.font == y.font)
            }
            _ => true,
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

    pub(crate) fn allocated_caches(&self) -> usize {
        self.caches.len()
    }

    pub(crate) fn caches_capacity(&self) -> usize {
        self.caches.capacity()
    }
}

fn trim<T>(v: &mut Vec<T>, room: usize) {
    if v.capacity() > room + room / 2 {
        v.shrink_to(room);
    }
    v.reserve_exact(room.saturating_sub(v.len()));
}

fn trim_shrink_only<T>(v: &mut Vec<T>, room: usize) {
    if v.capacity() > room + room / 2 {
        v.shrink_to(room);
    }
}
