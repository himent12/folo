//! The element-author API on `Window` besides painting: content masks, text style, opacity, element ids,
//! element state, hitboxes, listeners, input handler, cursor styles, tooltips, deferred draws, offsets,
//! dispatch nodes. Owner tag: `"window"`.

use std::{
    any::{Any, TypeId},
    rc::Rc,
};

use crate::{
    AnyElement, AnyTooltip, App, Bounds, ContentMask, CursorStyle, CursorStyleRequest, DeferredDraw,
    DispatchPhase, ElementId, FocusHandle, GlobalElementId, Hitbox, HitboxBehavior, HitboxId, InputHandler,
    KeyEvent, MouseDownEvent, MouseEvent, MouseMoveEvent, MouseUpEvent, Pixels, Point, ScrollWheelEvent,
    TextStyle, TextStyleRefinement, TooltipId, TooltipRequest, Window, WindowControlArea,
    WindowControlHitbox,
    style::Refineable,
    window::{
        AnyMouseListener, AsElementStateKey, DispatchNodeId, ElementStateKey, ElementStateKeyRef,
        HitboxEntry, InputHandlerSlot, MouseDownEntry, MouseMoveEntry,
    },
};

impl Window {
    /// Runs `f` with `mask` intersected into the content mask (`None` leaves it as is).
    pub fn with_content_mask<R>(
        &mut self,
        mask: Option<ContentMask<Pixels>>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let Some(mask) = mask else { return f(self) };
        let mask = mask.intersect(&self.content_mask());
        self.content_mask_stack.push(mask);
        let result = f(self);
        self.content_mask_stack.pop();
        result
    }

    /// The current content mask (the whole viewport at the root).
    pub fn content_mask(&self) -> ContentMask<Pixels> {
        self.content_mask_stack.last().cloned().unwrap_or_else(|| ContentMask {
            bounds: Bounds { origin: Point::default(), size: self.viewport_size },
        })
    }

    /// Runs `f` with `style` refining the text style (`None` leaves it as is).
    pub fn with_text_style<F, R>(&mut self, style: Option<TextStyleRefinement>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.with_text_style_ref(style.as_ref(), f)
    }

    /// Runs `f` with a borrowed `TextStyleRefinement` refining the current resolved text style.
    pub(crate) fn with_text_style_ref<F, R>(&mut self, style: Option<&TextStyleRefinement>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        let Some(style) = style else { return f(self) };
        let mut resolved = self.text_style();
        resolved.refine(style);
        self.text_style_stack.push(resolved);
        let result = f(self);
        self.text_style_stack.pop();
        result
    }

    /// The text style in effect (the default refined by every pushed refinement).
    pub fn text_style(&self) -> TextStyle {
        self.text_style_stack.last().cloned().unwrap_or_default()
    }

    pub(crate) fn text_style_ref(&self) -> Option<&TextStyle> {
        self.text_style_stack.last()
    }

    /// Runs `f` with colours painted at `opacity` times the current element opacity.
    pub fn with_element_opacity<R>(&mut self, opacity: Option<f32>, f: impl FnOnce(&mut Self) -> R) -> R {
        let Some(opacity) = opacity else { return f(self) };
        if !self.opacity_group_stack.is_empty() {
            return self.with_opacity_group(opacity, f).0;
        }
        let previous = self.element_opacity;
        self.element_opacity = previous * opacity;
        let result = f(self);
        self.element_opacity = previous;
        result
    }

    /// The opacity colours are painted at now.
    pub fn element_opacity(&self) -> f32 {
        self.element_opacity
    }

    /// Runs `f` with `offset` added to the element offset (scroll containers).
    pub fn with_element_offset<R>(&mut self, offset: Point<Pixels>, f: impl FnOnce(&mut Self) -> R) -> R {
        if offset.x == Pixels::ZERO && offset.y == Pixels::ZERO {
            return f(self);
        }
        self.with_absolute_element_offset(self.element_offset() + offset, f)
    }

    /// Runs `f` with the element offset set to `offset`.
    pub fn with_absolute_element_offset<R>(
        &mut self,
        offset: Point<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.element_offset_stack.push(offset);
        let result = f(self);
        self.element_offset_stack.pop();
        result
    }

    /// Interns a `GlobalElementId` for the current `element_id_stack` across two frame generations.
    pub(crate) fn intern_global_id(&mut self) -> GlobalElementId {
        let path = self.element_id_stack.as_slice();
        let hash = GlobalElementId::hash_path(path);
        if !self.drawing {
            return GlobalElementId::from_parts(path, hash);
        }
        if let Some(bucket) = self.next_frame.element_ids.get(&hash)
            && let Some(existing) = bucket.iter().find(|id| id.path() == path)
        {
            return existing.clone();
        }
        if let Some(bucket) = self.rendered_frame.element_ids.get_mut(&hash)
            && let Some(pos) = bucket.iter().position(|id| id.path() == path)
        {
            let existing = bucket.swap_remove(pos);
            let reused = existing.clone();
            self.next_frame.element_ids.entry(hash).or_default().push(existing);
            return reused;
        }
        let created = GlobalElementId::from_parts(path, hash);
        self.next_frame.element_ids.entry(hash).or_default().push(created.clone());
        created
    }

    /// Runs `f` with `element_id` pushed on the id path, giving it the element's global id.
    pub fn with_global_id<R>(
        &mut self,
        element_id: ElementId,
        f: impl FnOnce(&GlobalElementId, &mut Self) -> R,
    ) -> R {
        self.element_id_stack.push(element_id);
        let global_id = self.intern_global_id();
        let result = f(&global_id, self);
        self.element_id_stack.pop();
        result
    }

    /// Runs `f` with `id` pushed on the id path.
    pub fn with_id<R>(&mut self, id: impl Into<ElementId>, f: impl FnOnce(&mut Self) -> R) -> R {
        self.element_id_stack.push(id.into());
        let result = f(self);
        self.element_id_stack.pop();
        result
    }

    fn take_element_state<S: 'static>(
        &mut self,
        global_id: &GlobalElementId,
    ) -> Option<(ElementStateKey, Box<dyn Any>, S)> {
        let lookup = ElementStateKeyRef { global_id, type_id: TypeId::of::<S>() };
        let key_ref: &dyn AsElementStateKey = &lookup;
        let (key, mut boxed) = self
            .next_frame
            .element_states
            .remove_entry(key_ref)
            .or_else(|| self.rendered_frame.element_states.remove_entry(key_ref))?;
        let state = boxed
            .downcast_mut::<Option<S>>()
            .expect("element state of the requested type")
            .take()
            .expect("re-entrant with_element_state for one element and type");
        Some((key, boxed, state))
    }

    fn store_element_state<S: 'static>(
        &mut self,
        global_id: &GlobalElementId,
        slot: Option<(ElementStateKey, Box<dyn Any>)>,
        state: S,
    ) {
        if let Some((key, mut boxed)) = slot {
            *boxed.downcast_mut::<Option<S>>().expect("checked above") = Some(state);
            self.next_frame.element_states.insert(key, boxed);
        } else {
            self.next_frame
                .element_states
                .insert(ElementStateKey(global_id.clone(), TypeId::of::<S>()), Box::new(Some(state)));
        }
    }

    /// Runs `f` with the element's state of type `S` from the previous frame and keeps the returned state.
    pub fn with_element_state<S: 'static, R>(
        &mut self,
        global_id: &GlobalElementId,
        f: impl FnOnce(Option<S>, &mut Self) -> (R, S),
    ) -> R {
        let (slot, state) = match self.take_element_state::<S>(global_id) {
            Some((k, b, s)) => (Some((k, b)), Some(s)),
            None => (None, None),
        };
        let (result, state) = f(state, self);
        self.store_element_state(global_id, slot, state);
        result
    }

    /// Like `with_optional_element_state`, omitting boxing/storage when `is_empty(&state)` is true.
    pub(crate) fn with_sparse_element_state<S: Default + 'static, R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        is_empty: impl Fn(&S) -> bool,
        f: impl FnOnce(Option<S>, &mut Self) -> (R, Option<S>),
    ) -> R {
        let Some(global_id) = global_id else {
            return f(None, self).0;
        };
        let (slot, state) = match self.take_element_state::<S>(global_id) {
            Some((k, b, s)) => (Some((k, b)), s),
            None => (None, S::default()),
        };
        let (result, state) = f(Some(state), self);
        if let Some(state) = state
            && !is_empty(&state)
        {
            self.store_element_state(global_id, slot, state);
        }
        result
    }

    /// `with_element_state` for an element that may have no id.
    pub fn with_optional_element_state<S: 'static, R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        f: impl FnOnce(Option<Option<S>>, &mut Self) -> (R, Option<S>),
    ) -> R {
        match global_id {
            Some(global_id) => self.with_element_state(global_id, |state, window| {
                let (result, state) = f(Some(state), window);
                (result, state.expect("an element with an id returns its state"))
            }),
            None => f(None, self).0,
        }
    }

    /// Adds a hitbox (clipped by the content mask) to this frame.
    pub fn insert_hitbox(&mut self, bounds: Bounds<Pixels>, behavior: HitboxBehavior) -> Hitbox {
        let id = HitboxId(self.next_hitbox_id);
        self.next_hitbox_id = self.next_hitbox_id.wrapping_add(1);
        let content_mask = self.content_mask();
        let clipped = bounds.intersect(&content_mask.bounds);
        // Under `Pixels`'s total order, keep non-inverted intervals (including edge-touching / -0.0).
        if clipped.left() <= clipped.right() && clipped.top() <= clipped.bottom() {
            self.next_frame.hitboxes.push(HitboxEntry { id, clipped, behavior });
        }
        Hitbox { id, bounds, content_mask, behavior }
    }

    /// Adds a window control area (caption, minimize, maximize, close) for the platform's hit test.
    pub fn insert_window_control_hitbox(&mut self, area: WindowControlArea, hitbox: Hitbox) {
        self.next_frame.window_control_hitboxes.push(WindowControlHitbox { area, hitbox });
    }

    /// Sets the cursor over `hitbox`.
    pub fn set_cursor_style(&mut self, style: CursorStyle, hitbox: &Hitbox) {
        self.next_frame.cursor_styles.push(CursorStyleRequest { hitbox_id: Some(hitbox.id), style });
    }

    /// Sets the cursor for the whole window this frame.
    pub fn set_window_cursor_style(&mut self, style: CursorStyle) {
        self.next_frame.cursor_styles.push(CursorStyleRequest { hitbox_id: None, style });
    }

    /// Asks for a tooltip this frame.
    pub fn set_tooltip(&mut self, tooltip: AnyTooltip) -> TooltipId {
        self.set_tooltip_for(tooltip, None)
    }

    pub(crate) fn set_tooltip_for(
        &mut self,
        tooltip: AnyTooltip,
        source_hitbox: Option<HitboxId>,
    ) -> TooltipId {
        let id = TooltipId(self.next_tooltip_id);
        self.next_tooltip_id = self.next_tooltip_id.wrapping_add(1);
        self.next_frame.tooltip_requests.push(Some(TooltipRequest { id, tooltip, source_hitbox }));
        id
    }

    /// Adds a mouse listener of event type `Event` for this frame, partitioned by event kind.
    pub fn on_mouse_event<Event: MouseEvent>(
        &mut self,
        mut handler: impl FnMut(&Event, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        let listener: AnyMouseListener =
            Box::new(move |event: &dyn Any, phase, window: &mut Window, cx: &mut App| {
                if let Some(event) = event.downcast_ref::<Event>() {
                    handler(event, phase, window, cx)
                }
            });
        let ty = TypeId::of::<Event>();
        if ty == TypeId::of::<MouseDownEvent>() {
            self.next_frame.mouse_down_listeners.push(MouseDownEntry::Boxed(listener));
        } else if ty == TypeId::of::<MouseUpEvent>() {
            self.next_frame.mouse_up_listeners.push(listener);
        } else if ty == TypeId::of::<MouseMoveEvent>() {
            self.next_frame.mouse_move_listeners.push(MouseMoveEntry::Boxed(listener));
        } else if ty == TypeId::of::<ScrollWheelEvent>() {
            self.next_frame.scroll_wheel_listeners.push(listener);
        } else {
            self.next_frame.other_mouse_listeners.push(listener);
        }
    }

    pub(crate) fn on_mouse_down_focus(&mut self, hitbox_id: HitboxId, focus_handle: FocusHandle) {
        self.next_frame.mouse_down_listeners.push(MouseDownEntry::Focus { hitbox_id, focus_handle });
    }

    pub(crate) fn on_hover_refresh(&mut self, hitbox_id: HitboxId, was_hovered: bool) {
        self.next_frame.mouse_move_listeners.push(MouseMoveEntry::HoverRefresh { hitbox_id, was_hovered });
    }

    /// Adds a key listener of event type `Event` to the current dispatch node.
    pub fn on_key_event<Event: KeyEvent>(
        &mut self,
        listener: impl Fn(&Event, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.next_frame.dispatch_tree.on_key_event(Rc::new(
            move |event: &dyn Any, phase, window: &mut Window, cx: &mut App| {
                if let Some(event) = event.downcast_ref::<Event>() {
                    listener(event, phase, window, cx)
                }
            },
        ));
    }

    /// Adds an action listener to the current dispatch node.
    pub fn on_action(
        &mut self,
        action_type: TypeId,
        listener: impl Fn(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.next_frame.dispatch_tree.on_action(action_type, Rc::new(listener));
    }

    /// Records `input_handler` for the focused element's `focus_handle`.
    pub fn handle_input(&mut self, focus_handle: &FocusHandle, input_handler: impl InputHandler, _cx: &App) {
        if focus_handle.is_focused(self) {
            self.next_frame
                .input_handlers
                .push(Some(InputHandlerSlot { focus_id: focus_handle.id, handler: Box::new(input_handler) }));
        }
    }

    /// Draws `element` after the main tree, at `absolute_offset`, above lower priorities.
    pub fn defer_draw(&mut self, element: AnyElement, absolute_offset: Point<Pixels>, priority: usize) {
        let parent_node = self.next_frame.dispatch_tree.active_node_id().unwrap_or_default();
        self.next_frame.deferred_draws.push(DeferredDraw {
            priority,
            parent_node,
            element_id_stack: self.element_id_stack.clone(),
            text_style: self.text_style_stack.last().cloned(),
            element: Some(element),
            absolute_offset,
        });
    }

    pub(crate) fn push_dispatch_node(&mut self) -> DispatchNodeId {
        self.next_frame.dispatch_tree.push_node()
    }

    pub(crate) fn pop_dispatch_node(&mut self) {
        self.next_frame.dispatch_tree.pop_node()
    }

    pub(crate) fn set_active_dispatch_node(&mut self, node: DispatchNodeId) {
        self.next_frame.dispatch_tree.set_active_node(node)
    }

    /// Sets the current dispatch node's key context.
    pub fn set_key_context(&mut self, context: crate::KeyContext) {
        self.next_frame.dispatch_tree.set_key_context(context);
    }

    /// Makes the current dispatch node track `focus_handle` (prepaint: the focus path).
    pub fn set_focus_handle(&mut self, focus_handle: &FocusHandle, _cx: &App) {
        if focus_handle.is_focused(self) {
            self.next_frame.focus = Some(focus_handle.id);
        }
        self.next_frame.dispatch_tree.set_focus_id(focus_handle.id);
    }

    pub(crate) fn insert_tab_stop(&mut self, focus_handle: &FocusHandle) {
        let (tab_index, tab_stop) = focus_handle.tab_stop_config();
        self.next_frame.dispatch_tree.insert_tab_stop(focus_handle.id, tab_index, tab_stop);
    }

    /// Prevents the default of the event being dispatched.
    pub fn prevent_default(&mut self) {
        self.default_prevented = true;
    }

    /// Whether `prevent_default` was called for the event being dispatched.
    pub fn default_prevented(&self) -> bool {
        self.default_prevented
    }
}
