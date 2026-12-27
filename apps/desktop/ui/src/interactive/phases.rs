//! `Interactivity`'s three phases (`request_layout`, `prepaint`, `paint`) and style computation.
//! Owner tag: `"window"`.

use std::{collections::HashMap, rc::Rc};

use smallvec::SmallVec;

use crate::{
    App, Bounds, Display, GlobalElementId, Hitbox, HitboxBehavior, HitboxId, InspectorElementId,
    InteractiveElementState, Interactivity, LayoutId, Overflow, Pixels, Point, Refineable, SharedString,
    Size, Style, StyleRefinement, Visibility, Window,
    interactive::{ElementClickedState, listeners::set_tooltip_on_window},
    px, size,
};

fn with_state<R>(
    global_id: Option<&GlobalElementId>,
    window: &mut Window,
    f: impl FnOnce(Option<InteractiveElementState>, &mut Window) -> (R, Option<InteractiveElementState>),
) -> R {
    window.with_sparse_element_state(global_id, InteractiveElementState::is_empty, f)
}

impl Interactivity {
    /// Computes the style for this frame and requests the layout (the closure adds children).
    pub fn request_layout(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
        f: impl FnOnce(Style, &mut Window, &mut App) -> LayoutId,
    ) -> LayoutId {
        self.request_layout_ref(global_id, inspector_id, window, cx, |style, window, cx| {
            f(style.clone(), window, cx)
        })
    }

    /// Borrowed-style variant of [`Self::request_layout`]: computes the base+active style once and
    /// caches it in `Window::frame_styles` for `prepaint` and `paint` while drawing.
    pub(crate) fn request_layout_ref(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
        f: impl FnOnce(&Style, &mut Window, &mut App) -> LayoutId,
    ) -> LayoutId {
        if global_id.is_none() && self.extras.is_none() {
            let mut style = Style::default();
            style.refine(&self.base_style);
            let layout_id = f(&style, window, cx);
            if window.drawing
                && let Ok(index) = u32::try_from(window.frame_styles.len())
            {
                window.frame_styles.push(style);
                self.cached_style = Some(index);
            } else {
                self.cached_style = None;
            }
            return layout_id;
        }
        with_state(global_id, window, |mut element_state, window| {
            if let Some(state) = element_state.as_ref()
                && window.active_drag.is_some()
            {
                if let Some(pending) = state.pending_mouse_down.as_ref() {
                    *pending.borrow_mut() = None;
                }
                if let Some(clicked) = state.clicked_state.as_ref() {
                    *clicked.borrow_mut() = Default::default();
                }
            }

            if let Some(extras) = self.extras.as_deref_mut()
                && extras.focusable
                && extras.tracked_focus_handle.is_none()
                && let Some(state) = element_state.as_mut()
            {
                let mut handle = state
                    .focus_handle
                    .get_or_insert_with(|| cx.focus_handle())
                    .clone()
                    .tab_stop(extras.tab_stop);
                if let Some(index) = extras.tab_index {
                    handle = handle.tab_index(index);
                }
                extras.tracked_focus_handle = Some(handle);
            }

            if let Some(scroll_handle) = self.tracked_scroll_handle().cloned() {
                self.extras_mut().scroll_offset = Some(scroll_handle.0.borrow().offset.clone());
            } else if (self.base_style.overflow.x == Some(Overflow::Scroll)
                || self.base_style.overflow.y == Some(Overflow::Scroll))
                && let Some(state) = element_state.as_mut()
            {
                self.extras_mut().scroll_offset =
                    Some(state.scroll_offset.get_or_insert_with(Rc::default).clone());
            }

            let clicked = element_clicked_state(element_state.as_ref());
            let style = self.compute_style_internal(None, element_state.as_ref(), window);
            let layout_id = f(&style, window, cx);
            if window.drawing
                && let Ok(index) = u32::try_from(window.frame_styles.len())
            {
                window.frame_styles.push(style);
                self.cached_style = Some(index);
                if clicked.is_clicked() || self.extras.is_some() {
                    self.extras_mut().cached_clicked = clicked;
                }
            } else {
                self.cached_style = None;
            }
            (layout_id, element_state)
        })
    }

    /// Runs `f` with the prepaint `Style` (reusing the cached style from `request_layout` when unchanged).
    pub(crate) fn with_prepaint_style<R>(
        &self,
        global_id: Option<&GlobalElementId>,
        window: &mut Window,
        f: impl FnOnce(&Style, &Window) -> R,
    ) -> R {
        if global_id.is_none() && self.extras.is_none() {
            if let Some(index) = self.cached_style_index(ElementClickedState::default(), window) {
                return f(&window.frame_styles[index], window);
            }
            let mut style = Style::default();
            style.refine(&self.base_style);
            return f(&style, window);
        }
        with_state(global_id, window, |element_state, window| {
            let clicked = element_clicked_state(element_state.as_ref());
            let result = if let Some(index) = self.cached_style_index(clicked, window) {
                f(&window.frame_styles[index], window)
            } else {
                let style = self.compute_style_internal(None, element_state.as_ref(), window);
                f(&style, window)
            };
            (result, element_state)
        })
    }

    fn needs_dispatch_node(&self) -> bool {
        self.extras.as_deref().is_some_and(|e| {
            e.tracked_focus_handle.is_some()
                || e.key_context.is_some()
                || !e.key_down_listeners.is_empty()
                || !e.action_listeners.is_empty()
                || !e.click_listeners.is_empty()
        })
    }

    /// Pushes the dispatch node and focus id, inserts the hitbox, clamps the scroll offset, and
    /// prepaints children through `f`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepaint<R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        content_size: Size<Pixels>,
        window: &mut Window,
        cx: &mut App,
        f: impl FnOnce(&Style, Point<Pixels>, Option<Hitbox>, &mut Window, &mut App) -> R,
    ) -> R {
        self.prepaint_with_dispatch(global_id, inspector_id, bounds, content_size, true, window, cx, f)
    }

    /// Internal prepaint used by `Div`: skips pushing a pass-through dispatch node when
    /// `force_dispatch_node` is false (no non-`Div`/non-`Text` direct children) and the element
    /// carries no focus, key-context, key, action, or click handlers of its own.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepaint_with_dispatch<R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        content_size: Size<Pixels>,
        force_dispatch_node: bool,
        window: &mut Window,
        cx: &mut App,
        f: impl FnOnce(&Style, Point<Pixels>, Option<Hitbox>, &mut Window, &mut App) -> R,
    ) -> R {
        let needs_dispatch =
            force_dispatch_node || window.next_frame.dispatch_tree.len() == 0 || self.needs_dispatch_node();
        self.dispatch_node = needs_dispatch.then(|| window.push_dispatch_node());

        if global_id.is_none() && self.extras.is_none() {
            let reused_index = self.take_cached_style_index(ElementClickedState::default(), window);
            let style = match reused_index {
                Some(index) => std::mem::take(&mut window.frame_styles[index]),
                None => {
                    let mut s = Style::default();
                    s.refine(&self.base_style);
                    s
                }
            };
            let result = window.with_text_style_ref(style.text_style(), |window| {
                window.with_content_mask(style.overflow_mask(bounds, window.rem_size()), |window| {
                    let hitbox = style
                        .mouse_cursor
                        .is_some()
                        .then(|| window.insert_hitbox(bounds, HitboxBehavior::Normal));
                    f(&style, Point::default(), hitbox, window, cx)
                })
            });
            if let Some(index) = reused_index
                && index < window.frame_styles.len()
            {
                window.frame_styles[index] = style;
                self.cached_style = u32::try_from(index).ok();
            }
            if self.dispatch_node.is_some() {
                window.pop_dispatch_node();
            }
            return result;
        }

        if let Some(extras) = self.extras.as_deref_mut() {
            extras.content_size = content_size;
            if let Some(focus_handle) = extras.tracked_focus_handle.as_ref() {
                window.set_focus_handle(focus_handle, cx);
            }
        }
        let result = with_state(global_id, window, |mut element_state, window| {
            let clicked = element_clicked_state(element_state.as_ref());
            let reused_index = self.take_cached_style_index(clicked, window);
            let style = match reused_index {
                Some(index) => std::mem::take(&mut window.frame_styles[index]),
                None => self.compute_style_internal(None, element_state.as_ref(), window),
            };

            if let Some(state) = element_state.as_mut() {
                if state.clicked_state.is_some() {
                    self.extras_mut().active = Some(clicked.element);
                }
                if self.extras().is_none_or(|e| e.tooltip_builder.is_none()) {
                    state.active_tooltip.take();
                }
            }

            let has_active_click = clicked.is_clicked();
            let hitbox_behavior = self.extras().map_or(HitboxBehavior::Normal, |e| e.hitbox_behavior);
            let result = window.with_text_style_ref(style.text_style(), |window| {
                window.with_content_mask(style.overflow_mask(bounds, window.rem_size()), |window| {
                    let hitbox = (self.should_insert_hitbox(&style) || has_active_click)
                        .then(|| window.insert_hitbox(bounds, hitbox_behavior));
                    if self.extras().is_some_and(|e| e.tooltip_builder.is_some())
                        && let Some(active_tooltip) =
                            element_state.as_ref().and_then(|s| s.active_tooltip.as_ref())
                    {
                        self.extras_mut().tooltip_id =
                            set_tooltip_on_window(active_tooltip, hitbox.as_ref().map(|h| h.id), window);
                    }
                    let scroll_offset = self.clamp_scroll_position(bounds, &style, window);
                    f(&style, scroll_offset, hitbox, window, cx)
                })
            });
            if let Some(index) = reused_index
                && index < window.frame_styles.len()
            {
                window.frame_styles[index] = style;
                self.cached_style = u32::try_from(index).ok();
            }
            (result, element_state)
        });
        if self.dispatch_node.is_some() {
            window.pop_dispatch_node();
        }
        result
    }

    fn should_insert_hitbox(&self, style: &Style) -> bool {
        if style.mouse_cursor.is_some() {
            return true;
        }
        let Some(e) = self.extras() else { return false };
        e.hitbox_behavior != HitboxBehavior::Normal
            || e.window_control.is_some()
            || e.group.is_some()
            || e.scroll_offset.is_some()
            || e.tracked_focus_handle.is_some()
            || e.hover_style.is_some()
            || e.group_hover_style.is_some()
            || e.active_style.is_some()
            || e.group_active_style.is_some()
            || e.hover_listener.is_some()
            || !e.mouse_up_listeners.is_empty()
            || !e.mouse_down_listeners.is_empty()
            || !e.mouse_move_listeners.is_empty()
            || !e.click_listeners.is_empty()
            || !e.scroll_wheel_listeners.is_empty()
            || !e.drop_listeners.is_empty()
            || e.tooltip_builder.is_some()
    }

    fn clamp_scroll_position(
        &mut self,
        bounds: Bounds<Pixels>,
        style: &Style,
        window: &mut Window,
    ) -> Point<Pixels> {
        let Some(extras) = self.extras.as_deref_mut() else { return Point::default() };
        let Some(scroll_offset) = extras.scroll_offset.as_ref() else { return Point::default() };
        let mut handle_state = extras.tracked_scroll_handle.as_ref().map(|h| h.0.borrow_mut());
        let mut scroll_to_bottom = false;
        if let Some(state) = handle_state.as_deref_mut() {
            state.overflow = style.overflow;
            state.bounds = bounds;
            scroll_to_bottom = std::mem::take(&mut state.scroll_to_bottom);
            state.scroll_to_active_item();
        }
        let border = style.border_widths.to_pixels(window.rem_size());
        let inner = size(
            (bounds.size.width - border.left - border.right).max(px(0.)),
            (bounds.size.height - border.top - border.bottom).max(px(0.)),
        );
        let pad = style.padding.to_pixels(bounds.size.into(), window.rem_size());
        let content_size = extras.content_size;
        let padded = content_size + size(pad.left + pad.right, pad.top + pad.bottom);
        let max_axis = |content: Pixels, padded: Pixels, inner: Pixels| -> Pixels {
            if !content.0.is_finite() || content <= px(0.) {
                return px(0.);
            }
            let diff = padded - inner;
            if diff.0.is_finite() { ((diff * 100.).round() / 100.).max(px(0.)) } else { px(0.) }
        };
        let scroll_max = size(
            max_axis(content_size.width, padded.width, inner.width),
            max_axis(content_size.height, padded.height, inner.height),
        );
        extras.scroll_max = scroll_max;
        let mut offset = scroll_offset.borrow_mut();
        let ox = if offset.x.0.is_finite() { offset.x } else { px(0.) };
        let oy = if offset.y.0.is_finite() { offset.y } else { px(0.) };
        offset.x = ox.clamp(-scroll_max.width, px(0.));
        offset.y = if scroll_to_bottom { -scroll_max.height } else { oy.clamp(-scroll_max.height, px(0.)) };
        if let Some(mut state) = handle_state {
            state.max_offset = scroll_max;
        }
        *offset
    }

    /// Paints background, borders and shadows, registers listeners, key context, focus and cursor, and
    /// paints children through `f`.
    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        hitbox: Option<&Hitbox>,
        window: &mut Window,
        cx: &mut App,
        f: impl FnOnce(&Style, &mut Window, &mut App),
    ) {
        let pushed_dispatch = if let Some(node) = self.dispatch_node {
            window.set_active_dispatch_node(node);
            true
        } else {
            false
        };

        if global_id.is_none() && self.extras.is_none() {
            let reused_index = self.take_cached_style_index(ElementClickedState::default(), window);
            let style = match reused_index {
                Some(index) => std::mem::take(&mut window.frame_styles[index]),
                None => {
                    let mut s = Style::default();
                    s.refine(&self.base_style);
                    s
                }
            };
            if style.visibility != Visibility::Hidden {
                window.with_element_opacity(style.opacity, |window| {
                    let paint = window.style_paint();
                    style.paint_before_children(bounds, &paint, &mut window.next_frame.scene);
                    window.with_text_style_ref(style.text_style(), |window| {
                        window.with_content_mask(style.overflow_mask(bounds, window.rem_size()), |window| {
                            if let Some(hitbox) = hitbox {
                                if let Some(cursor) = style.mouse_cursor
                                    && window.active_drag.is_none()
                                {
                                    window.set_cursor_style(cursor, hitbox);
                                }
                                if self.base_style.mouse_cursor.is_some() {
                                    window.on_hover_refresh(hitbox.id, hitbox.is_hovered(window));
                                }
                            }
                            f(&style, window, cx);
                        });
                    });
                    let paint = window.style_paint();
                    style.paint_after_children(bounds, &paint, &mut window.next_frame.scene);
                });
            }
            if pushed_dispatch {
                window.pop_dispatch_node();
            }
            return;
        }

        if let Some(extras) = self.extras.as_deref_mut() {
            extras.hovered = hitbox.map(|hitbox| hitbox.is_hovered(window));
        }
        with_state(global_id, window, |mut element_state, window| {
            let clicked = element_clicked_state(element_state.as_ref());
            let reused_index = self.take_cached_style_index(clicked, window);
            let style =
                self.resolve_paint_style(reused_index, clicked, hitbox, element_state.as_ref(), window);
            self.paint_hover_group_handler(window);
            if style.visibility == Visibility::Hidden {
                return ((), element_state);
            }
            if let Some(focus_handle) = self.extras().and_then(|e| e.tracked_focus_handle.as_ref()) {
                window.insert_tab_stop(focus_handle);
            }
            window.with_element_opacity(style.opacity, |window| {
                let paint = window.style_paint();
                style.paint_before_children(bounds, &paint, &mut window.next_frame.scene);
                window.with_text_style_ref(style.text_style(), |window| {
                    window.with_content_mask(style.overflow_mask(bounds, window.rem_size()), |window| {
                        if let Some(hitbox) = hitbox {
                            if let Some(cursor) = style.mouse_cursor
                                && window.active_drag.is_none()
                            {
                                window.set_cursor_style(cursor, hitbox);
                            }
                            if let Some(group) = self.extras().and_then(|e| e.group.clone()) {
                                window.group_hitboxes.push(group, hitbox.id);
                            }
                            if let Some(area) = self.extras().and_then(|e| e.window_control) {
                                window.insert_window_control_hitbox(area, hitbox.clone());
                            }
                            #[cfg(windows)]
                            if let Some(extras) = self.extras.as_deref_mut()
                                && let (Some(control), Some(handle)) =
                                    (extras.accessible.take(), &extras.tracked_focus_handle)
                            {
                                window.record_control(hitbox, handle, control, &extras.click_listeners);
                            }
                            self.paint_mouse_listeners(hitbox, element_state.as_mut(), window);
                            self.paint_scroll_listener(hitbox, &style, window);
                        }
                        self.paint_keyboard_listeners(window);
                        f(&style, window, cx);
                        if hitbox.is_some()
                            && let Some(group) = self.extras().and_then(|e| e.group.as_ref())
                        {
                            window.group_hitboxes.pop(group);
                        }
                    });
                });
                let paint = window.style_paint();
                style.paint_after_children(bounds, &paint, &mut window.next_frame.scene);
            });
            ((), element_state)
        });
        if pushed_dispatch {
            window.pop_dispatch_node();
        }
    }

    /// The style for this frame: base refined by group hover, hover, group active, and active.
    pub fn compute_style(
        &self,
        global_id: Option<&GlobalElementId>,
        hitbox: Option<&Hitbox>,
        window: &mut Window,
        _cx: &mut App,
    ) -> Style {
        with_state(global_id, window, |element_state, window| {
            (self.compute_style_internal(hitbox, element_state.as_ref(), window), element_state)
        })
    }

    fn cached_style_index(&self, clicked: ElementClickedState, window: &Window) -> Option<usize> {
        let cached_clicked = self.extras().map_or_else(ElementClickedState::default, |e| e.cached_clicked);
        self.cached_style
            .map(|i| i as usize)
            .filter(|&i| window.drawing && clicked == cached_clicked && i < window.frame_styles.len())
    }

    fn take_cached_style_index(&mut self, clicked: ElementClickedState, window: &Window) -> Option<usize> {
        let index = self.cached_style_index(clicked, window);
        self.cached_style = None;
        index
    }

    fn active_hover_refinements(
        &self,
        hitbox: Option<&Hitbox>,
        window: &Window,
    ) -> (Option<&StyleRefinement>, Option<&StyleRefinement>) {
        let (Some(hitbox), Some(extras)) = (hitbox, self.extras()) else { return (None, None) };
        if window.active_drag.is_some() {
            return (None, None);
        }
        let group_hover = extras
            .group_hover_style
            .as_ref()
            .filter(|g| window.group_hitboxes.get(&g.group).is_some_and(|id| id.is_hovered(window)))
            .map(|g| g.style.as_ref());
        let self_hover = extras.hover_style.as_deref().filter(|_| hitbox.is_hovered(window));
        (group_hover, self_hover)
    }

    fn apply_refinements(style: &mut Style, a: Option<&StyleRefinement>, b: Option<&StyleRefinement>) {
        for r in [a, b].into_iter().flatten() {
            style.refine(r);
        }
    }

    fn resolve_paint_style(
        &self,
        reused_index: Option<usize>,
        clicked: ElementClickedState,
        hitbox: Option<&Hitbox>,
        element_state: Option<&InteractiveElementState>,
        window: &mut Window,
    ) -> Style {
        let (group_hover, self_hover) = self.active_hover_refinements(hitbox, window);
        if let Some(index) = reused_index
            && (!clicked.is_clicked() || (group_hover.is_none() && self_hover.is_none()))
        {
            let mut style = std::mem::take(&mut window.frame_styles[index]);
            Self::apply_refinements(&mut style, group_hover, self_hover);
            return style;
        }
        self.compute_style_internal(hitbox, element_state, window)
    }

    fn compute_style_internal(
        &self,
        hitbox: Option<&Hitbox>,
        element_state: Option<&InteractiveElementState>,
        window: &Window,
    ) -> Style {
        let mut style = Style::default();
        style.refine(&self.base_style);
        let (group_hover, self_hover) = self.active_hover_refinements(hitbox, window);
        Self::apply_refinements(&mut style, group_hover, self_hover);
        if let Some(extras) = self.extras() {
            let clicked = element_clicked_state(element_state);
            Self::apply_refinements(
                &mut style,
                extras.group_active_style.as_ref().filter(|_| clicked.group).map(|g| g.style.as_ref()),
                extras.active_style.as_deref().filter(|_| clicked.element),
            );
        }
        style
    }
}

#[derive(Default)]
pub(crate) struct GroupHitboxes(pub(crate) HashMap<SharedString, SmallVec<[HitboxId; 1]>>);

impl GroupHitboxes {
    pub(crate) fn get(&self, name: &SharedString) -> Option<HitboxId> {
        self.0.get(name).and_then(|stack| stack.last()).copied()
    }

    pub(crate) fn push(&mut self, name: SharedString, hitbox: HitboxId) {
        self.0.entry(name).or_default().push(hitbox);
    }

    pub(crate) fn pop(&mut self, name: &SharedString) {
        if let Some(stack) = self.0.get_mut(name) {
            stack.pop();
        }
    }
}

pub(crate) fn skips_children(style: &Style) -> bool {
    style.display == Display::None
}

#[inline]
fn element_clicked_state(element_state: Option<&InteractiveElementState>) -> ElementClickedState {
    element_state
        .and_then(|state| state.clicked_state.as_ref())
        .map_or_else(ElementClickedState::default, |clicked| *clicked.borrow())
}
