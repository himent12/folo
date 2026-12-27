//! Layout through taffy (`=0.9.0`, GPUI 0.2.2): `TaffyLayoutEngine`, `LayoutTree` (incremental
//! previous-frame subtree reuse with exact fresh-layout fidelity), compact `LayoutStyle`, and the
//! `Window` layout API. Owner tag: `"window"`.
//!
//! Per-frame cache exception: a cached final layout is invalidated once the node is measured (`ComputeSize`)
//! again after being stored, because taffy's block algorithm lays children out at the measuring width.

pub(crate) mod style;
mod tree;
mod view;

pub(crate) use tree::{LayoutTree, MeasureKey, TextMeasure};

use std::{collections::HashSet, sync::LazyLock};

use smallvec::SmallVec;
use taffy::{NodeId, Size};

use self::{
    style::LayoutStyle,
    tree::{CustomMeasure, UniformListMeasure},
};
use crate::{
    App, AvailableSpace, Bounds, LayoutId, Pixels, Point, SharedString, Style as UiStyle, TextLayout,
    TextRun, TextStyle, Window, elements::text::paint_text_lines, point, size,
};

static DEFAULT_TEXT_STYLE: LazyLock<TextStyle> = LazyLock::new(TextStyle::default);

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

    /// Adds a default-styled empty leaf layout node without constructing or hashing a `UiStyle`.
    pub(crate) fn request_default_layout(&mut self) -> LayoutId {
        let (scale, fgen) = (self.scale_factor(), self.text_system.font_generation());
        let eng = self.layout_engine_mut();
        LayoutId(eng.tree.add_plain(None, &[], scale, fgen))
    }

    pub(crate) fn request_layout_ref(
        &mut self,
        style: &UiStyle,
        children: impl IntoIterator<Item = LayoutId>,
    ) -> LayoutId {
        let (rem, scale, fgen) = (self.rem_size(), self.scale_factor(), self.text_system.font_generation());
        let layout_style = LayoutStyle::from_ui(style, rem, scale);
        let eng = self.layout_engine_mut();
        eng.child_buffer.clear();
        eng.child_buffer.extend(children.into_iter().map(|id| id.0));
        LayoutId(eng.tree.add_plain(Some(layout_style), &eng.child_buffer, scale, fgen))
    }

    /// Adds a text leaf layout node with inline measurement storage and zero-replay cache reuse.
    pub(crate) fn request_text_layout(
        &mut self,
        text: SharedString,
        runs: Option<Vec<TextRun>>,
        external_layout: Option<TextLayout>,
    ) -> LayoutId {
        let (rem, scale, fgen) = (self.rem_size(), self.scale_factor(), self.text_system.font_generation());
        let text_style = self.text_style_stack.last().unwrap_or(&DEFAULT_TEXT_STYLE);
        let font_size = text_style.font_size.to_pixels(rem);
        let line_height = text_style.line_height.to_pixels(font_size.into(), rem);
        let eng = self.layout_engine.as_mut().expect("the layout engine is out only during compute_layout");
        LayoutId(eng.tree.add_text(
            text,
            runs,
            font_size,
            line_height,
            text_style,
            external_layout,
            scale,
            fgen,
        ))
    }

    /// Whether the text layout node `id` has a measured layout ready to prepaint/paint.
    pub(crate) fn has_measured_text(&self, id: LayoutId) -> bool {
        self.layout_engine
            .as_ref()
            .and_then(|eng| eng.tree.text_measure(id.0))
            .is_some_and(|tm| tm.cached.is_some())
    }

    /// Records prepaint bounds on a measured text layout node so inline text leaves carry only `LayoutId`.
    pub(crate) fn prepaint_text_node(&mut self, id: LayoutId, bounds: Bounds<Pixels>) {
        let tm = self.layout_engine_mut().tree.text_measure_mut(id.0).expect("text layout node missing");
        let cached = tm.cached.as_mut().unwrap_or_else(|| panic!("text {:?} was not measured", tm.text));
        cached.bounds = Some(bounds);
    }

    /// Paints an inline plain text node using the bounds recorded during [`Self::prepaint_text_node`].
    pub(crate) fn paint_inline_text_node(&mut self, id: LayoutId, cx: &mut App) {
        let (state, bounds) = {
            let tm = self.layout_engine_mut().tree.text_measure_mut(id.0).expect("text layout node missing");
            let state = tm.cached.take().unwrap_or_else(|| panic!("text {:?} was not measured", tm.text));
            let bounds = state.bounds.unwrap_or_else(|| panic!("text {:?} was not prepainted", tm.text));
            (state, bounds)
        };
        paint_text_lines(&state, bounds, self, cx);
        if let Some(tm) = self.layout_engine_mut().tree.text_measure_mut(id.0) {
            tm.cached = Some(state);
        }
    }

    /// Paints a plain text layout node directly from `LayoutTree`'s inline cache (zero `Rc`/`RefCell`).
    pub(crate) fn paint_text_node(
        &mut self,
        id: LayoutId,
        bounds: Option<Bounds<Pixels>>,
        text: &str,
        cx: &mut App,
    ) {
        let bounds = bounds.unwrap_or_else(|| panic!("text {text:?} was not prepainted"));
        let state = self
            .layout_engine_mut()
            .tree
            .text_measure_mut(id.0)
            .and_then(|tm| tm.cached.take())
            .unwrap_or_else(|| panic!("text {text:?} was not measured"));
        paint_text_lines(&state, bounds, self, cx);
        if let Some(tm) = self.layout_engine_mut().tree.text_measure_mut(id.0) {
            tm.cached = Some(state);
        }
    }

    /// Adds a uniform-list leaf layout node with inline arithmetic measurement (zero closure boxes).
    pub(crate) fn request_uniform_list_layout(
        &mut self,
        style: &UiStyle,
        item_count: usize,
        item_size: crate::Size<Pixels>,
    ) -> LayoutId {
        let (rem, scale, fgen) = (self.rem_size(), self.scale_factor(), self.text_system.font_generation());
        let layout_style = LayoutStyle::from_ui(style, rem, scale);
        let measure = UniformListMeasure {
            item_count,
            width_bits: item_size.width.0.to_bits(),
            height_bits: item_size.height.0.to_bits(),
        };
        let eng = self.layout_engine_mut();
        LayoutId(eng.tree.add_uniform_list(layout_style, measure, scale, fgen))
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
        let (rem, scale, fgen) = (self.rem_size(), self.scale_factor(), self.text_system.font_generation());
        let layout_style = LayoutStyle::from_ui(&style, rem, scale);
        let eng = self.layout_engine_mut();
        LayoutId(eng.tree.add_custom(
            layout_style,
            CustomMeasure { measure: Box::new(measure), key: None, reset: None },
            scale,
            fgen,
        ))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn request_keyed_measured_layout(
        &mut self,
        style: impl std::borrow::Borrow<UiStyle>,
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
        let (rem, scale, fgen) = (self.rem_size(), self.scale_factor(), self.text_system.font_generation());
        let layout_style = LayoutStyle::from_ui(style.borrow(), rem, scale);
        let eng = self.layout_engine_mut();
        LayoutId(eng.tree.add_custom(
            layout_style,
            CustomMeasure { measure: Box::new(measure), key: Some(key), reset: Some(Box::new(reset)) },
            scale,
            fgen,
        ))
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
