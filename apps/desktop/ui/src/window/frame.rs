//! What one paint produces: `Frame` (scene, hitboxes, listeners, dispatch tree, cursor styles,
//! input handler, tooltip requests, window control areas, element states) and its types.
//! Owner tag: `"window"`.

use std::{
    any::{Any, TypeId},
    borrow::Borrow,
    hash::{Hash, Hasher},
};

use smallvec::SmallVec;

use crate::{
    AnyTooltip, App, Bounds, ContentMask, CursorStyle, DispatchTree, FocusHandle, FocusId, GlobalElementId,
    Pixels, Point, Scene, Window, WindowControlArea,
    window::{DispatchNodeId, InputHandlerSlot, PaintAnimation},
};

/// A hitbox's id in its frame (its index in insertion order, so a later id is on top).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HitboxId(pub(crate) usize);

impl HitboxId {
    /// Whether the mouse is over this hitbox and nothing above it blocks it.
    pub fn is_hovered(self, window: &Window) -> bool {
        let ht = &window.mouse_hit_test;
        ht.ids.iter().take(ht.hover_hitbox_count).any(|id| *id == self)
    }

    /// Whether the mouse is over this hitbox for scrolling (only `BlockMouse` above blocks).
    pub fn should_handle_scroll(self, window: &Window) -> bool {
        window.mouse_hit_test.ids.contains(&self)
    }
}

/// How a hitbox affects the ones under it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HitboxBehavior {
    /// Others under it still receive mouse events.
    #[default]
    Normal,
    /// Hitboxes under it are not hovered and get no mouse events (`occlude`).
    BlockMouse,
    /// As `BlockMouse`, except scroll wheel events pass through.
    BlockMouseExceptScroll,
}

/// A rectangle that takes part in hit testing, clipped by the content mask it was inserted under.
#[derive(Clone, Debug)]
pub struct Hitbox {
    /// Its id.
    pub id: HitboxId,
    /// Its bounds (window logical px).
    pub bounds: Bounds<Pixels>,
    /// The content mask in effect.
    pub content_mask: ContentMask<Pixels>,
    /// How it blocks hitboxes below.
    pub behavior: HitboxBehavior,
}

impl Hitbox {
    /// Whether the mouse is over it (and not blocked).
    pub fn is_hovered(&self, window: &Window) -> bool {
        self.id.is_hovered(window)
    }

    /// Whether it should handle scroll wheel events.
    pub fn should_handle_scroll(&self, window: &Window) -> bool {
        self.id.should_handle_scroll(window)
    }

    /// Whether `point` is inside its bounds (ignoring content mask and occlusion).
    pub fn contains(&self, point: &Point<Pixels>) -> bool {
        self.bounds.contains(point)
    }
}

/// Compact hit-test entry with precomputed `bounds ∩ content_mask`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HitboxEntry {
    pub(crate) id: HitboxId,
    pub(crate) clipped: Bounds<Pixels>,
    pub(crate) behavior: HitboxBehavior,
}

/// Hit-test result: hovered hitboxes, topmost first, up to and including the first blocking one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct HitTest {
    pub(crate) ids: SmallVec<[HitboxId; 8]>,
    pub(crate) hover_hitbox_count: usize,
}

/// Capture runs root to leaf, bubble leaf to root (GPUI's `DispatchPhase`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DispatchPhase {
    /// Leaf to root; the default for listeners.
    #[default]
    Bubble,
    /// Root to leaf, before bubble.
    Capture,
}

impl DispatchPhase {
    /// Whether this is the bubble phase.
    pub fn bubble(self) -> bool {
        self == Self::Bubble
    }

    /// Whether this is the capture phase.
    pub fn capture(self) -> bool {
        self == Self::Capture
    }
}

pub(crate) type AnyMouseListener = Box<dyn FnMut(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static>;

/// One mouse-down listener slot in paint order: click-to-focus stays inline (no heap box).
pub(crate) enum MouseDownEntry {
    Focus { hitbox_id: HitboxId, focus_handle: FocusHandle },
    Boxed(AnyMouseListener),
}

/// One mouse-move listener slot in paint order: hover-refresh stays inline (no heap box).
pub(crate) enum MouseMoveEntry {
    HoverRefresh { hitbox_id: HitboxId, was_hovered: bool },
    Boxed(AnyMouseListener),
}

#[derive(Clone, Debug)]
pub(crate) struct CursorStyleRequest {
    pub(crate) hitbox_id: Option<HitboxId>,
    pub(crate) style: CursorStyle,
}

#[derive(Clone)]
pub(crate) struct TooltipRequest {
    pub(crate) id: TooltipId,
    pub(crate) tooltip: AnyTooltip,
    pub(crate) source_hitbox: Option<HitboxId>,
}

/// A tooltip request's id in its frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TooltipId(pub(crate) usize);

#[derive(Clone, Debug)]
pub(crate) struct WindowControlHitbox {
    pub(crate) area: WindowControlArea,
    pub(crate) hitbox: Hitbox,
}

pub(crate) struct DeferredDraw {
    pub(crate) priority: usize,
    pub(crate) parent_node: DispatchNodeId,
    pub(crate) element_id_stack: crate::element::ElementIdStack,
    pub(crate) text_style: Option<crate::TextStyle>,
    pub(crate) element: Option<crate::AnyElement>,
    pub(crate) absolute_offset: Point<Pixels>,
}

/// Owned key for `ElementStateMap` supporting zero-clone borrowed lookups via [`ElementStateKeyRef`].
#[derive(Clone, Debug, Eq)]
pub(crate) struct ElementStateKey(pub(crate) GlobalElementId, pub(crate) TypeId);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ElementStateKeyRef<'a> {
    pub(crate) global_id: &'a GlobalElementId,
    pub(crate) type_id: TypeId,
}

pub(crate) trait AsElementStateKey {
    fn as_element_state_key(&self) -> ElementStateKeyRef<'_>;
}

impl PartialEq for dyn AsElementStateKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.as_element_state_key() == other.as_element_state_key()
    }
}
impl Eq for dyn AsElementStateKey + '_ {}
impl Hash for dyn AsElementStateKey + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_element_state_key().hash(state);
    }
}
impl AsElementStateKey for ElementStateKey {
    fn as_element_state_key(&self) -> ElementStateKeyRef<'_> {
        ElementStateKeyRef { global_id: &self.0, type_id: self.1 }
    }
}
impl AsElementStateKey for ElementStateKeyRef<'_> {
    fn as_element_state_key(&self) -> ElementStateKeyRef<'_> {
        *self
    }
}
impl PartialEq for ElementStateKey {
    fn eq(&self, other: &Self) -> bool {
        self.as_element_state_key() == other.as_element_state_key()
    }
}
impl Hash for ElementStateKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_element_state_key().hash(state);
    }
}
impl<'a> Borrow<dyn AsElementStateKey + 'a> for ElementStateKey {
    fn borrow(&self) -> &(dyn AsElementStateKey + 'a) {
        self
    }
}

pub(crate) type ElementStateMap = crate::text::fx_hash::FxHashMap<ElementStateKey, Box<dyn Any>>;
pub(crate) type ElementIdMap = crate::text::fx_hash::FxHashMap<u64, SmallVec<[GlobalElementId; 1]>>;

/// Everything one paint produced (two frames are swapped each draw; `clear` keeps capacity).
#[derive(Default)]
pub(crate) struct Frame {
    #[cfg(windows)]
    pub(crate) controls: Vec<super::accessibility::Control>,
    #[cfg(windows)]
    pub(crate) control_scope: u64,
    pub(crate) focus: Option<FocusId>,
    pub(crate) element_ids: ElementIdMap,
    pub(crate) element_states: ElementStateMap,
    pub(crate) hitboxes: Vec<HitboxEntry>,
    pub(crate) mouse_down_listeners: Vec<MouseDownEntry>,
    pub(crate) mouse_up_listeners: Vec<AnyMouseListener>,
    pub(crate) mouse_move_listeners: Vec<MouseMoveEntry>,
    pub(crate) scroll_wheel_listeners: Vec<AnyMouseListener>,
    pub(crate) other_mouse_listeners: Vec<AnyMouseListener>,
    pub(crate) dispatch_tree: DispatchTree,
    pub(crate) scene: Scene,
    pub(crate) cursor_styles: Vec<CursorStyleRequest>,
    pub(crate) input_handlers: Vec<Option<InputHandlerSlot>>,
    pub(crate) tooltip_requests: Vec<Option<TooltipRequest>>,
    pub(crate) window_control_hitboxes: Vec<WindowControlHitbox>,
    pub(crate) deferred_draws: Vec<DeferredDraw>,
    pub(crate) paint_animations: Vec<PaintAnimation>,
}

impl Frame {
    pub(crate) fn clear(&mut self) {
        #[cfg(windows)]
        {
            self.controls.clear();
            self.control_scope = 0;
        }
        self.focus = None;
        self.element_ids.clear();
        self.element_states.clear();
        self.hitboxes.clear();
        self.mouse_down_listeners.clear();
        self.mouse_up_listeners.clear();
        self.mouse_move_listeners.clear();
        self.scroll_wheel_listeners.clear();
        self.other_mouse_listeners.clear();
        self.dispatch_tree.clear();
        self.scene.clear();
        self.cursor_styles.clear();
        self.input_handlers.clear();
        self.tooltip_requests.clear();
        self.window_control_hitboxes.clear();
        self.deferred_draws.clear();
        self.paint_animations.clear();
    }

    /// Hit tests `position` against this frame's hitboxes (topmost first).
    pub(crate) fn hit_test(&self, position: Point<Pixels>) -> HitTest {
        let mut hit_test = HitTest::default();
        let mut hover_count_set = false;
        for hitbox in self.hitboxes.iter().rev() {
            if !hitbox.clipped.contains(&position) {
                continue;
            }
            hit_test.ids.push(hitbox.id);
            if !hover_count_set && hitbox.behavior == HitboxBehavior::BlockMouseExceptScroll {
                hit_test.hover_hitbox_count = hit_test.ids.len();
                hover_count_set = true;
            }
            if hitbox.behavior == HitboxBehavior::BlockMouse {
                break;
            }
        }
        if !hover_count_set {
            hit_test.hover_hitbox_count = hit_test.ids.len();
        }
        hit_test
    }

    /// The cursor this frame asks for under the mouse (window-wide beats hitbox-scoped).
    pub(crate) fn cursor_style(&self, window: &Window) -> Option<CursorStyle> {
        let mut style = None;
        for req in self.cursor_styles.iter().rev() {
            match req.hitbox_id {
                None => return Some(req.style),
                Some(id) if style.is_none() && id.is_hovered(window) => style = Some(req.style),
                Some(_) => {}
            }
        }
        style
    }
}
