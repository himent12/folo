//! The frame pipeline (`Window::draw` / `present`), per-frame phase timings (`FrameTimes`,
//! `FOLO_UI_TRACE=frames`), and opacity-group paint animations (`PaintAnimation`). Owner tag: `"window"`.
//!
//! Frame order (GPUI 0.2.2): render and lay out the root at viewport size, prepaint it, prepaint deferred
//! draws by priority, prepaint tooltip, hit test, paint root / deferred draws / tooltip, install focused
//! input handler, swap frames; then `present` rasterizes the scene and presents the damage.

use std::{sync::OnceLock, time::Instant};

use crate::{
    Animation, AnyElement, App, AvailableSpace, Bounds, IntoElement, Pixels, Point, RequestFrameOptions,
    Size, Window,
    elements::progress,
    point, px,
    window::{Frame, HitTest, SharedInputHandler, WindowInputHandler},
};

/// Microseconds spent in each phase of one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameTimes {
    /// The frame's number in this window (1 for the first).
    pub frame: u64,
    /// Rendering the views and building the element and layout trees (`render` + `request_layout`).
    pub build_us: u32,
    /// The views' `render` calls alone (part of `build_us`).
    pub render_us: u32,
    /// Computing the layout (taffy, measure functions).
    pub layout_us: u32,
    /// Prepaint: bounds, hitboxes, dispatch nodes, scroll offsets, deferred draws and the tooltip.
    pub prepaint_us: u32,
    /// Paint: the scene, listeners, cursor styles, key contexts.
    pub paint_us: u32,
    /// The frame swap and end-of-frame bookkeeping (caches, input handler, cursor).
    pub finish_us: u32,
    /// Rasterizing the scene into the framebuffer (`Renderer::render`).
    pub raster_us: u32,
    /// Handing the damage to the platform (`PlatformWindow::present`).
    pub present_us: u32,
    /// Primitives in the scene.
    pub primitives: u32,
    /// Hitboxes in the frame.
    pub hitboxes: u32,
    /// Elements laid out this frame (every `AnyElement` that ran `request_layout`).
    pub elements: u32,
}

impl FrameTimes {
    /// The whole frame, in microseconds.
    pub fn total_us(&self) -> u32 {
        self.build_us
            + self.layout_us
            + self.prepaint_us
            + self.paint_us
            + self.finish_us
            + self.raster_us
            + self.present_us
    }
}

fn trace_frames() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("FOLO_UI_TRACE").is_ok_and(|v| v.split(',').any(|part| part.trim() == "frames"))
    })
}

fn micros_since(start: Instant) -> u32 {
    start.elapsed().as_micros().min(u32::MAX as u128) as u32
}

fn print_frame(t: &FrameTimes) {
    eprintln!(
        "folo-ui frame {}: build {} (render {}) layout {} prepaint {} paint {} finish {} raster {} present {} = {} us ({} prims, {} elements, {} hitboxes)",
        t.frame,
        t.build_us,
        t.render_us,
        t.layout_us,
        t.prepaint_us,
        t.paint_us,
        t.finish_us,
        t.raster_us,
        t.present_us,
        t.total_us(),
        t.primitives,
        t.elements,
        t.hitboxes,
    );
}

/// The smallest factor change a paint animation tick shows (one 8-bit level of alpha).
const MIN_OPACITY_STEP: f32 = 1.0 / 255.0;

/// An opacity animation registered by a paint (runs without rebuilding the UI).
pub(crate) struct PaintAnimation {
    pub(crate) group: u32,
    pub(crate) start: Instant,
    pub(crate) animation: Animation,
    pub(crate) animator: Box<dyn Fn(f32) -> f32>,
    pub(crate) done: bool,
    pub(crate) factor: f32,
}

fn clamp_tooltip_axis(mouse: Pixels, size: Pixels, limit: Pixels) -> Pixels {
    let pos = mouse + px(1.);
    if pos + size <= limit {
        return pos;
    }
    let flipped = mouse - size - px(1.);
    if flipped >= Pixels::ZERO { flipped } else { Pixels::ZERO.max(limit - size) }
}

impl Window {
    /// Paints `f` inside a new opacity group with `factor` (`opacity.rs`), returning `(result, group)`.
    pub(crate) fn with_opacity_group<R>(&mut self, factor: f32, f: impl FnOnce(&mut Self) -> R) -> (R, u32) {
        let scene = &mut self.next_frame.scene;
        let parent = self.opacity_group_stack.last().copied();
        let outer = if parent.is_some() { 1.0 } else { self.element_opacity };
        if let Some((parent, start)) = parent {
            scene.push_group_span(parent, start);
        }
        let group = scene.push_opacity_group(parent.map(|(g, _)| g), outer, factor);
        self.opacity_group_stack.push((group, scene.len()));
        let element_opacity = std::mem::replace(&mut self.element_opacity, 1.0);
        let result = f(self);
        self.element_opacity = element_opacity;
        let (_, start) = self.opacity_group_stack.pop().expect("pushed above");
        let scene = &mut self.next_frame.scene;
        scene.push_group_span(group, start);
        if let Some((_, start)) = self.opacity_group_stack.last_mut() {
            *start = scene.len();
        }
        (result, group)
    }

    /// Registers the paint animation of `group` for this frame.
    pub(crate) fn register_paint_animation(&mut self, animation: PaintAnimation) {
        self.next_frame.paint_animations.push(animation);
    }

    /// Whether a paint animation of the frame on screen is still running.
    pub(crate) fn has_running_paint_animations(&self) -> bool {
        self.rendered_frame.paint_animations.iter().any(|a| !a.done)
    }

    /// Advances the paint animations of the frame on screen to now; returns whether the scene changed.
    pub(crate) fn tick_paint_animations(&mut self, cx: &mut App) -> bool {
        if self.rendered_frame.paint_animations.is_empty() {
            return false;
        }
        let now = cx.background_executor().now();
        let frame = &mut self.rendered_frame;
        let (mut moved, mut running) = (false, false);
        for anim in &mut frame.paint_animations {
            if anim.done {
                continue;
            }
            let (delta, done) = progress(&anim.animation, now.saturating_duration_since(anim.start));
            let raw = (anim.animator)(delta);
            let factor = if raw.is_finite() { raw } else { 1.0 };
            let current = frame.scene.opacity_groups[anim.group as usize].factor;
            moved |= factor != current && (done || (factor - current).abs() >= MIN_OPACITY_STEP);
            anim.done = done;
            anim.factor = factor;
            running |= !done;
        }
        if moved {
            for anim in &frame.paint_animations {
                frame.scene.set_group_factor(anim.group, anim.factor);
            }
            frame.scene.apply_opacity_groups();
        }
        if running {
            self.platform_window.request_frame();
        }
        moved
    }

    /// The `on_request_frame` callback: runs `on_next_frame` callbacks, draws/presents if dirty,
    /// ticks paint animations, or satisfies `require_presentation`.
    pub(crate) fn on_request_frame(&mut self, options: RequestFrameOptions, cx: &mut App) {
        let callbacks = std::mem::take(&mut *self.next_frame_callbacks.borrow_mut());
        for callback in callbacks {
            callback(self, cx);
        }
        if options.force_render {
            self.renderer.invalidate();
        }
        let (presented, traced) = if self.dirty.get() || options.force_render {
            self.draw(cx);
            (self.present(), true)
        } else if self.tick_paint_animations(cx) {
            self.frame_times = FrameTimes { frame: self.frame_times.frame + 1, ..FrameTimes::default() };
            (self.present(), true)
        } else if self.needs_present {
            (self.present(), false)
        } else {
            (false, false)
        };
        if traced && trace_frames() {
            print_frame(&self.frame_times);
        }
        if options.require_presentation && !presented {
            self.present_all();
        }
        self.platform_window.completed_frame();
    }

    /// Builds the next frame and makes it the rendered one.
    pub fn draw(&mut self, cx: &mut App) {
        let start = Instant::now();
        self.dirty.set(false);
        self.drawing = true;
        self.frame_styles.clear();
        self.tooltip_bounds = None;
        self.frame_times.frame += 1;
        self.frame_times.render_us = 0;
        self.frame_times.elements = 0;

        self.platform_window.take_input_handler();
        self.input_handler = None;

        let Some(root) = self.root.clone() else {
            self.drawing = false;
            return;
        };
        let outer_drawing = cx.drawing_window.replace(self.handle.id);
        let mut root_element = root.into_any_element();
        root_element.request_layout(self, cx);
        let built = Instant::now();
        self.frame_times.build_us = micros_since(start);

        let viewport: Size<AvailableSpace> = self.viewport_size.into();
        root_element.layout_as_root(viewport, self, cx);
        let laid_out = Instant::now();
        self.frame_times.layout_us = micros_since(built);

        root_element.prepaint_at(Point::default(), self, cx);
        self.run_deferred_draws(cx, true, |el, offset, window, cx| {
            window.with_absolute_element_offset(offset, |w| el.prepaint(w, cx));
        });
        self.mouse_hit_test = self.hit_test_mouse(&self.next_frame);
        let mut tooltip_element = if self.active_drag.is_none() {
            self.prepaint_tooltip(cx)
        } else {
            self.next_frame.tooltip_requests.clear();
            None
        };
        if tooltip_element.is_some() {
            self.mouse_hit_test = self.hit_test_mouse(&self.next_frame);
        }
        let prepainted = Instant::now();
        self.frame_times.prepaint_us = micros_since(laid_out);

        self.painting = true;
        root_element.paint(self, cx);
        self.run_deferred_draws(cx, false, |el, _, window, cx| el.paint(window, cx));
        if let Some(tooltip) = tooltip_element.as_mut() {
            tooltip.paint(self, cx);
        }
        self.painting = false;
        let painted = Instant::now();
        self.frame_times.paint_us = micros_since(prepainted);

        self.finish_frame(cx);
        cx.drawing_window = outer_drawing;
        drop(root_element);
        drop(tooltip_element);
        self.frame_times.finish_us = micros_since(painted);
    }

    fn finish_frame(&mut self, cx: &mut App) {
        if let Some(Some(slot)) = self.next_frame.input_handlers.pop()
            && Some(slot.focus_id) == self.focus
        {
            let handler = SharedInputHandler::new(slot.handler);
            self.input_handler = Some(handler.clone());
            self.platform_window.set_input_handler(Box::new(WindowInputHandler {
                app: cx.this.clone(),
                window: self.handle,
                handler,
            }));
        }
        if let Some(engine) = self.layout_engine.as_mut() {
            engine.clear();
        }
        self.text_system.finish_frame();
        self.glyph_masks.end_frame();
        self.icon_masks.end_frame();
        self.next_frame.scene.seal_opacity_groups();

        std::mem::swap(&mut self.rendered_frame, &mut self.next_frame);
        #[cfg(windows)]
        self.publish_controls();
        self.next_frame.clear();
        self.frame_styles.clear();
        self.frame_times.primitives = self.rendered_frame.scene.len() as u32;
        self.frame_times.hitboxes = self.rendered_frame.hitboxes.len() as u32;

        self.reset_cursor_style(cx);
        self.needs_present = true;
        self.drawing = false;
        if std::mem::take(&mut self.animation_frame_requested) {
            self.refresh();
        } else if self.has_running_paint_animations() {
            self.platform_window.request_frame();
        }
    }

    /// The hit test of the mouse against `frame`: nothing while the mouse is outside the window.
    pub(crate) fn hit_test_mouse(&self, frame: &Frame) -> HitTest {
        if self.hovered.get() { frame.hit_test(self.mouse_position) } else { HitTest::default() }
    }

    /// Sets the platform cursor from the rendered frame, when the mouse is over the window.
    pub(crate) fn reset_cursor_style(&self, cx: &App) {
        if self.hovered.get() {
            cx.platform.set_cursor_style(self.rendered_frame.cursor_style(self).unwrap_or_default());
        }
    }

    /// Renders `rendered_frame.scene` into the framebuffer and presents non-empty damage.
    pub(crate) fn present(&mut self) -> bool {
        let start = Instant::now();
        // A draw can precede an animation tick without an intervening present (key dispatch
        // or accessibility). In that case even a same-length scene needs fresh tile lists.
        self.damage = self.renderer.render_frame(
            &self.rendered_frame.scene,
            self.glyph_blend,
            &mut self.framebuffer,
            !self.needs_present,
        );
        let rastered = Instant::now();
        self.frame_times.raster_us = micros_since(start);
        if !self.damage.is_empty() {
            self.platform_window.present(&self.framebuffer, &self.damage);
            crate::app::trace::frame_presented();
        }
        self.frame_times.present_us = micros_since(rastered);
        self.needs_present = false;
        !self.damage.is_empty()
    }

    fn present_all(&mut self) {
        let full = Bounds::new(
            Point::default(),
            crate::size(
                crate::DevicePixels(self.framebuffer.width as i32),
                crate::DevicePixels(self.framebuffer.height as i32),
            ),
        );
        self.platform_window.present(&self.framebuffer, &[full]);
    }

    /// The platform resized the window or changed its scale.
    pub(crate) fn on_resize(&mut self, content_size: Size<Pixels>, scale_factor: f32, _cx: &mut App) {
        self.viewport_size = content_size;
        self.scale_factor = scale_factor;
        self.display_id = self.platform_window.display().map(|d| d.id());
        self.resize_framebuffer();
        self.renderer.invalidate();
        self.refresh();
    }

    /// The window moved: the display (and its scale) may have changed.
    pub(crate) fn on_moved(&mut self, cx: &mut App) {
        self.display_id = self.platform_window.display().map(|d| d.id());
        let scale_factor = self.platform_window.scale_factor();
        let size = self.platform_window.content_size();
        if scale_factor != self.scale_factor || size != self.viewport_size {
            self.on_resize(size, scale_factor, cx);
        }
    }

    /// Lays out and prepaints the topmost active tooltip, clamped within the viewport.
    pub(crate) fn prepaint_tooltip(&mut self, cx: &mut App) -> Option<AnyElement> {
        let mut winner = None;
        for ix in (0..self.next_frame.tooltip_requests.len()).rev() {
            let Some(request) = self.next_frame.tooltip_requests[ix].take() else { continue };
            let mut element = request.tooltip.view.clone().into_any_element();
            let mouse = request.tooltip.mouse_position;
            let tip_size = element.layout_as_root(AvailableSpace::min_size(), self, cx);
            let bounds = Bounds::new(
                point(
                    clamp_tooltip_axis(mouse.x, tip_size.width, self.viewport_size.width),
                    clamp_tooltip_axis(mouse.y, tip_size.height, self.viewport_size.height),
                ),
                tip_size,
            );
            if !(request.tooltip.check_visible_and_update)(bounds, request.source_hitbox, self, cx) {
                continue;
            }
            self.with_absolute_element_offset(bounds.origin, |w| element.prepaint(w, cx));
            self.tooltip_bounds = Some((request.id, bounds));
            winner = Some(element);
            break;
        }
        self.next_frame.tooltip_requests.clear();
        winner
    }

    fn run_deferred_draws(
        &mut self,
        cx: &mut App,
        sort_and_check: bool,
        mut f: impl FnMut(&mut AnyElement, Point<Pixels>, &mut Window, &mut App),
    ) {
        let mut draws = std::mem::take(&mut self.next_frame.deferred_draws);
        let mut order = std::mem::take(&mut self.scratch_order);
        if sort_and_check {
            order.clear();
            order.extend(0..draws.len());
            order.sort_by_key(|ix| draws[*ix].priority);
        }
        for &ix in &order {
            let draw = &mut draws[ix];
            self.element_id_stack.clone_from(&draw.element_id_stack);
            self.text_style_stack.clear();
            if let Some(style) = draw.text_style.clone() {
                self.text_style_stack.push(style);
            }
            if draw.parent_node.0 < self.next_frame.dispatch_tree.len() {
                self.next_frame.dispatch_tree.set_active_node(draw.parent_node);
            }
            if let Some(element) = draw.element.as_mut() {
                f(element, draw.absolute_offset, self, cx);
            }
        }
        if sort_and_check {
            debug_assert!(self.next_frame.deferred_draws.is_empty(), "defer_draw during deferred drawing");
        }
        self.next_frame.deferred_draws = draws;
        self.scratch_order = order;
        self.element_id_stack.clear();
        self.text_style_stack.clear();
    }
}
