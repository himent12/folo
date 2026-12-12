//! The window: `Window`, handles (`WindowId`, `AnyWindowHandle`, `WindowHandle<V>`), queries/operations,
//! and the platform IME input handler seam (`WindowInputHandler`). Owner tag: `"window"`.
//!
//! `App.windows` holds each `Window` in an `Option<Box<Window>>` slot; a window update leases it out, so
//! every callback gets `(&mut Window, &mut App)`. Platform callbacks hold only a weak reference to the app
//! and the window's handle, and lease the window for each call.

#[cfg(windows)]
pub(crate) mod accessibility;
mod dispatch;
mod draw;
mod element_api;
mod events;
mod frame;
mod layout_tree;
mod primitives;

#[cfg(test)]
mod tests;

pub(crate) use dispatch::DispatchNodeId;
pub use dispatch::{DispatchTree, FocusHandle, FocusId, FocusMap, Focusable, WeakFocusHandle};
pub use draw::FrameTimes;
pub(crate) use draw::PaintAnimation;
pub use frame::*;
pub(crate) use layout_tree::{MeasureKey, TaffyLayoutEngine};
pub use primitives::{PaintQuad, fill, outline, quad};

use std::{
    any::TypeId,
    cell::{Cell, RefCell},
    marker::PhantomData,
    ops::Range,
    rc::{Rc, Weak},
    sync::Arc,
};

use smallvec::SmallVec;

use crate::{
    AnyDrag, AnyView, App, AppCell, AppContext, Bounds, Context, DisplayId, Entity, Framebuffer, GlyphBlend,
    GroupHitboxes, InputHandler, Modifiers, Pixels, PlatformDisplay, PlatformInputHandler, PlatformWindow,
    Point, RenderGlyphParams, RenderSvgParams, Size, SvgRenderer, TextStyle, UTF16Selection,
    WindowAppearance, WindowBounds, WindowOptions, WindowParams, WindowTextSystem, element::ElementIdStack,
    px, raster,
};

/// A window's id for this run of the app (never reused).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WindowId(pub(crate) u64);

impl WindowId {
    /// The id as a number.
    pub fn as_u64(self) -> u64 {
        self.0
    }
}

/// A handle to a window whose root view type is erased.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AnyWindowHandle {
    pub(crate) id: WindowId,
    pub(crate) state_type: TypeId,
}

impl AnyWindowHandle {
    /// The window's id.
    pub fn window_id(&self) -> WindowId {
        self.id
    }

    /// Updates the window (`Err` when it has closed).
    pub fn update<C: AppContext, R>(
        self,
        cx: &mut C,
        update: impl FnOnce(AnyView, &mut Window, &mut App) -> R,
    ) -> anyhow::Result<R> {
        cx.update_window(self, update)
    }
}

/// A handle to a window whose root view is a `V` (what `open_window` returns).
pub struct WindowHandle<V> {
    pub(crate) any_handle: AnyWindowHandle,
    state_type: PhantomData<fn(V) -> V>,
}

impl<V: 'static> WindowHandle<V> {
    pub(crate) fn new(id: WindowId) -> Self {
        Self { any_handle: AnyWindowHandle { id, state_type: TypeId::of::<V>() }, state_type: PhantomData }
    }

    /// The window's id.
    pub fn window_id(&self) -> WindowId {
        self.any_handle.id
    }

    /// Updates the root view with the window (`Err` when the window has closed).
    pub fn update<C: AppContext, R>(
        &self,
        cx: &mut C,
        update: impl FnOnce(&mut V, &mut Window, &mut Context<V>) -> R,
    ) -> anyhow::Result<R> {
        cx.update_window(self.any_handle, |root, window, cx| {
            let view = root.downcast::<V>().map_err(|_| {
                anyhow::anyhow!("the window's root view is not a {}", std::any::type_name::<V>())
            })?;
            Ok(view.update(cx, |view, cx| update(view, window, cx)))
        })?
    }

    /// The root view's entity.
    pub fn entity(&self, cx: &App) -> anyhow::Result<Entity<V>> {
        let window = cx
            .windows
            .get(&self.any_handle.id)
            .ok_or_else(|| anyhow::anyhow!("window closed"))?
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("window is being updated"))?;
        let root = window.root.clone().ok_or_else(|| anyhow::anyhow!("window has no root view"))?;
        root.downcast::<V>()
            .map_err(|_| anyhow::anyhow!("the window's root view is not a {}", std::any::type_name::<V>()))
    }
}

impl<V> Clone for WindowHandle<V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for WindowHandle<V> {}

impl<V: 'static> From<WindowHandle<V>> for AnyWindowHandle {
    fn from(handle: WindowHandle<V>) -> Self {
        handle.any_handle
    }
}

/// An input handler painted this frame, for the element with `focus_id`.
pub(crate) struct InputHandlerSlot {
    pub(crate) focus_id: FocusId,
    pub(crate) handler: Box<dyn InputHandler>,
}

/// The rendered frame's input handler, shared by the window and the platform's `WindowInputHandler`.
#[derive(Clone)]
pub(crate) struct SharedInputHandler(pub(crate) Rc<RefCell<Box<dyn InputHandler>>>);

impl SharedInputHandler {
    pub(crate) fn new(handler: Box<dyn InputHandler>) -> Self {
        Self(Rc::new(RefCell::new(handler)))
    }
}

/// The platform's view of the focused element's input handler: leases the window for each IME call.
pub(crate) struct WindowInputHandler {
    pub(crate) app: Weak<AppCell>,
    pub(crate) window: AnyWindowHandle,
    pub(crate) handler: SharedInputHandler,
}

impl WindowInputHandler {
    fn with<R>(&mut self, f: impl FnOnce(&mut dyn InputHandler, &mut Window, &mut App) -> R) -> Option<R> {
        let handler = self.handler.0.clone();
        update_window(&self.app, self.window, move |window, cx| f(handler.borrow_mut().as_mut(), window, cx))
    }
}

impl PlatformInputHandler for WindowInputHandler {
    fn selected_text_range(&mut self, ignore: bool) -> Option<UTF16Selection> {
        self.with(|h, w, cx| h.selected_text_range(ignore, w, cx)).flatten()
    }
    fn marked_text_range(&mut self) -> Option<Range<usize>> {
        self.with(|h, w, cx| h.marked_text_range(w, cx)).flatten()
    }
    fn text_for_range(&mut self, r: Range<usize>, adj: &mut Option<Range<usize>>) -> Option<String> {
        self.with(|h, w, cx| h.text_for_range(r, adj, w, cx)).flatten()
    }
    fn replace_text_in_range(&mut self, r: Option<Range<usize>>, text: &str) {
        self.with(|h, w, cx| h.replace_text_in_range(r, text, w, cx));
    }
    fn replace_and_mark_text_in_range(
        &mut self,
        r: Option<Range<usize>>,
        t: &str,
        sel: Option<Range<usize>>,
    ) {
        self.with(|h, w, cx| h.replace_and_mark_text_in_range(r, t, sel, w, cx));
    }
    fn unmark_text(&mut self) {
        self.with(|h, w, cx| h.unmark_text(w, cx));
    }
    fn bounds_for_range(&mut self, r: Range<usize>) -> Option<Bounds<Pixels>> {
        self.with(|h, w, cx| h.bounds_for_range(r, w, cx)).flatten()
    }
    fn character_index_for_point(&mut self, pt: Point<Pixels>) -> Option<usize> {
        self.with(|h, w, cx| h.character_index_for_point(pt, w, cx)).flatten()
    }
}

pub(crate) type ShouldCloseHandler = Box<dyn FnMut(&mut Window, &mut App) -> bool>;
pub(crate) type AppearanceHandler = Box<dyn FnMut(&mut Window, &mut App)>;
pub(crate) type FrameCallback = Box<dyn FnOnce(&mut Window, &mut App)>;

/// A window: its platform window, the root view, the two frames, the input state, the framebuffer.
pub struct Window {
    pub(crate) handle: AnyWindowHandle,
    pub(crate) removed: bool,
    pub(crate) platform_window: Box<dyn PlatformWindow>,
    pub(crate) display_id: Option<DisplayId>,
    pub(crate) text_system: Arc<WindowTextSystem>,
    pub(crate) glyph_blend: GlyphBlend,
    pub(crate) svg_renderer: SvgRenderer,
    pub(crate) root: Option<AnyView>,
    pub(crate) rem_size: Pixels,
    pub(crate) viewport_size: Size<Pixels>,
    pub(crate) scale_factor: f32,
    pub(crate) layout_engine: Option<TaffyLayoutEngine>,
    pub(crate) element_id_stack: ElementIdStack,
    pub(crate) text_style_stack: SmallVec<[TextStyle; 8]>,
    pub(crate) element_offset_stack: Vec<Point<Pixels>>,
    pub(crate) content_mask_stack: Vec<crate::ContentMask<Pixels>>,
    pub(crate) element_opacity: f32,
    pub(crate) opacity_group_stack: Vec<(u32, usize)>,
    pub(crate) rendered_frame: Frame,
    pub(crate) next_frame: Frame,
    pub(crate) next_frame_callbacks: Rc<RefCell<Vec<FrameCallback>>>,
    pub(crate) dirty: Rc<Cell<bool>>,
    pub(crate) drawing: bool,
    pub(crate) painting: bool,
    pub(crate) needs_present: bool,
    pub(crate) animation_frame_requested: bool,
    pub(crate) next_hitbox_id: usize,
    pub(crate) next_tooltip_id: usize,
    pub(crate) tooltip_bounds: Option<(TooltipId, Bounds<Pixels>)>,
    pub(crate) group_hitboxes: GroupHitboxes,
    pub(crate) mouse_position: Point<Pixels>,
    pub(crate) pressed_buttons: SmallVec<[crate::MouseButton; 4]>,
    pub(crate) mouse_hit_test: HitTest,
    pub(crate) modifiers: Modifiers,
    pub(crate) active: Rc<Cell<bool>>,
    pub(crate) activations: u64,
    pub(crate) hovered: Rc<Cell<bool>>,
    pub(crate) focus: Option<FocusId>,
    pub(crate) default_prevented: bool,
    pub(crate) active_drag: Option<AnyDrag>,
    pub(crate) should_close_handler: Option<ShouldCloseHandler>,
    pub(crate) appearance_handler: Option<AppearanceHandler>,
    pub(crate) input_handler: Option<SharedInputHandler>,
    pub(crate) framebuffer: Framebuffer,
    pub(crate) renderer: raster::Renderer,
    pub(crate) glyph_masks: raster::MaskCache<RenderGlyphParams, raster::GlyphMask>,
    pub(crate) icon_masks: raster::MaskCache<RenderSvgParams>,
    pub(crate) damage: Vec<Bounds<crate::DevicePixels>>,
    pub(crate) frame_times: FrameTimes,
    pub(crate) scratch_order: SmallVec<[usize; 8]>,
    pub(crate) frame_styles: Vec<crate::Style>,
    pub(crate) element_scratch_pool: Vec<Vec<crate::AnyElement>>,
}

impl Window {
    /// Opens the platform window, wires its callbacks to the app, and builds the window.
    pub(crate) fn new(handle: AnyWindowHandle, opts: WindowOptions, cx: &mut App) -> anyhow::Result<Self> {
        let bounds = opts.window_bounds.map(|b| b.get_bounds()).unwrap_or_else(|| {
            opts.display_id
                .and_then(|id| cx.displays().into_iter().find(|d| d.id() == id))
                .or_else(|| cx.primary_display())
                .map(|d| d.default_bounds())
                .unwrap_or_else(|| Bounds::new(Point::default(), crate::DEFAULT_WINDOW_SIZE))
        });
        let platform_window = cx.platform.open_window(WindowParams {
            bounds,
            titlebar: opts.titlebar,
            kind: opts.kind,
            is_movable: opts.is_movable,
            is_resizable: opts.is_resizable,
            is_minimizable: opts.is_minimizable,
            focus: opts.focus,
            show: opts.show,
            display_id: opts.display_id,
            window_min_size: opts.window_min_size,
            app_id: opts.app_id,
        })?;
        match opts.window_bounds {
            Some(WindowBounds::Fullscreen(_)) => platform_window.toggle_fullscreen(),
            Some(WindowBounds::Maximized(_)) => platform_window.zoom(),
            _ => {}
        }
        wire_callbacks(platform_window.as_ref(), cx.this.clone(), handle);

        let mut frames = [Frame::default(), Frame::default()];
        for frame in &mut frames {
            frame.dispatch_tree.keymap = Some(cx.keymap.clone());
        }
        let [rendered_frame, next_frame] = frames;
        let mut window = Window {
            handle,
            removed: false,
            display_id: platform_window.display().map(|d| d.id()),
            text_system: Arc::new(WindowTextSystem::new(cx.text_system().clone())),
            glyph_blend: cx.text_system().glyph_blend(),
            svg_renderer: SvgRenderer::new(cx.asset_source().clone()),
            root: None,
            rem_size: px(16.),
            viewport_size: platform_window.content_size(),
            scale_factor: platform_window.scale_factor(),
            layout_engine: Some(TaffyLayoutEngine::default()),
            element_id_stack: SmallVec::new(),
            text_style_stack: SmallVec::new(),
            element_offset_stack: Vec::new(),
            content_mask_stack: Vec::new(),
            element_opacity: 1.0,
            opacity_group_stack: Vec::new(),
            rendered_frame,
            next_frame,
            next_frame_callbacks: Rc::default(),
            dirty: Rc::new(Cell::new(false)),
            drawing: false,
            painting: false,
            needs_present: false,
            animation_frame_requested: false,
            next_hitbox_id: 0,
            next_tooltip_id: 0,
            tooltip_bounds: None,
            group_hitboxes: GroupHitboxes::default(),
            mouse_position: platform_window.mouse_position(),
            pressed_buttons: SmallVec::new(),
            mouse_hit_test: HitTest::default(),
            modifiers: platform_window.modifiers(),
            active: Rc::new(Cell::new(platform_window.is_active())),
            activations: 0,
            hovered: Rc::new(Cell::new(platform_window.is_hovered())),
            focus: None,
            default_prevented: false,
            active_drag: None,
            should_close_handler: None,
            appearance_handler: None,
            input_handler: None,
            framebuffer: Framebuffer::new(0, 0),
            renderer: raster::Renderer::new(),
            glyph_masks: raster::MaskCache::new(),
            icon_masks: raster::MaskCache::new(),
            damage: Vec::new(),
            frame_times: FrameTimes::default(),
            scratch_order: SmallVec::new(),
            frame_styles: Vec::new(),
            element_scratch_pool: Vec::new(),
            platform_window,
        };
        window.resize_framebuffer();
        window.refresh();
        Ok(window)
    }

    /// Takes a cleared, reusable `Vec<AnyElement>` scratch buffer from this window's pool.
    pub(crate) fn take_element_scratch(&mut self) -> Vec<crate::AnyElement> {
        let mut buf = self.element_scratch_pool.pop().unwrap_or_default();
        buf.clear();
        buf
    }

    /// Returns a `Vec<AnyElement>` scratch buffer to this window's pool (capped depth/capacity).
    pub(crate) fn return_element_scratch(&mut self, mut buf: Vec<crate::AnyElement>) {
        buf.clear();
        if self.element_scratch_pool.len() < 8 && buf.capacity() > 0 && buf.capacity() <= 256 {
            self.element_scratch_pool.push(buf);
        }
    }

    /// The window's handle.
    pub fn window_handle(&self) -> AnyWindowHandle {
        self.handle
    }

    /// Marks the window dirty and asks the platform for one frame (idempotent; ignored while drawing).
    pub fn refresh(&mut self) {
        if !self.drawing && !self.dirty.replace(true) {
            self.platform_window.request_frame();
        }
    }

    /// Whether a native assistive client requested this window's control tree.
    pub fn accessibility_requested(&self) -> bool {
        #[cfg(windows)]
        {
            self.platform_window.accessibility().is_some_and(|bridge| bridge.listening())
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    /// Keeps drawing: the window is dirty again right after this frame (animations).
    pub fn request_animation_frame(&mut self) {
        self.animation_frame_requested = true;
        if !self.drawing {
            self.refresh();
        }
    }

    /// Runs `callback` at the start of the next frame (and requests one).
    pub fn on_next_frame(&mut self, callback: impl FnOnce(&mut Window, &mut App) + 'static) {
        self.next_frame_callbacks.borrow_mut().push(Box::new(callback));
        self.platform_window.request_frame();
    }

    /// Registers the handler asked when the user closes the window; `false` keeps it open.
    pub fn on_window_should_close(
        &mut self,
        _cx: &App,
        f: impl FnMut(&mut Window, &mut App) -> bool + 'static,
    ) {
        self.should_close_handler = Some(Box::new(f));
    }

    /// The system's light / dark appearance, as this window sees it.
    pub fn appearance(&self) -> WindowAppearance {
        self.platform_window.appearance()
    }

    /// Registers the handler called after the system's appearance changes. The window redraws either way.
    pub fn on_appearance_changed(&mut self, _cx: &App, f: impl FnMut(&mut Window, &mut App) + 'static) {
        self.appearance_handler = Some(Box::new(f));
    }

    /// Draws the window's system frame dark or light, or following the system (`None`).
    pub fn set_frame_appearance(&self, appearance: Option<WindowAppearance>) {
        self.platform_window.set_frame_appearance(appearance);
    }

    /// Phase timings of the last drawn frame.
    pub fn last_frame_times(&self) -> FrameTimes {
        self.frame_times
    }

    /// The display list of the frame on screen.
    pub fn rendered_scene(&self) -> &crate::Scene {
        &self.rendered_frame.scene
    }

    /// The framebuffer the last frame was rendered into.
    pub fn framebuffer(&self) -> &Framebuffer {
        &self.framebuffer
    }

    /// Sizes the framebuffer to the viewport in device pixels.
    pub(crate) fn resize_framebuffer(&mut self) {
        let width = (self.viewport_size.width.0 * self.scale_factor).round().max(0.) as u32;
        let height = (self.viewport_size.height.0 * self.scale_factor).round().max(0.) as u32;
        if self.framebuffer.width != width || self.framebuffer.height != height {
            self.framebuffer.resize(width, height);
            self.renderer.invalidate();
        }
    }

    /// The client area's size (logical px).
    pub fn viewport_size(&self) -> Size<Pixels> {
        self.viewport_size
    }

    /// Device pixels per logical pixel.
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    /// The root font size (16 px).
    pub fn rem_size(&self) -> Pixels {
        self.rem_size
    }

    /// The text style's line height at the current font size.
    pub fn line_height(&self) -> Pixels {
        let rem_size = self.rem_size();
        match self.text_style_ref() {
            Some(style) => style.line_height_in_pixels(rem_size),
            None => crate::phi().to_pixels(crate::rems(1.).into(), rem_size).round(),
        }
    }

    /// The per-window text system (shaping, line layout cache).
    pub fn text_system(&self) -> &Arc<WindowTextSystem> {
        &self.text_system
    }

    /// The mouse position (window logical px).
    pub fn mouse_position(&self) -> Point<Pixels> {
        self.mouse_position
    }

    /// Modifier keys held.
    pub fn modifiers(&self) -> Modifiers {
        self.modifiers
    }

    /// The window's outer bounds (screen logical px).
    pub fn bounds(&self) -> Bounds<Pixels> {
        self.platform_window.bounds()
    }

    /// The restored bounds and mode (what the app saves).
    pub fn window_bounds(&self) -> WindowBounds {
        self.platform_window.window_bounds()
    }

    /// The display the window is on.
    pub fn display(&self, _cx: &App) -> Option<Rc<dyn PlatformDisplay>> {
        self.platform_window.display()
    }

    /// Whether the window is maximized.
    pub fn is_maximized(&self) -> bool {
        self.platform_window.is_maximized()
    }

    /// Whether the window is full screen.
    pub fn is_fullscreen(&self) -> bool {
        self.platform_window.is_fullscreen()
    }

    /// Whether the window is active.
    pub fn is_window_active(&self) -> bool {
        self.active.get()
    }

    /// How many times the window became active since it opened.
    pub fn window_activations(&self) -> u64 {
        self.activations
    }

    /// Enters or leaves full screen.
    pub fn toggle_fullscreen(&self) {
        self.platform_window.toggle_fullscreen()
    }

    /// Minimizes the window.
    pub fn minimize_window(&self) {
        self.platform_window.minimize()
    }

    /// Maximizes or restores the window.
    pub fn zoom_window(&self) {
        self.platform_window.zoom()
    }

    /// Sets the title.
    pub fn set_window_title(&mut self, title: &str) {
        self.platform_window.set_title(title)
    }

    /// Closes the window after the current update.
    pub fn remove_window(&mut self) {
        self.removed = true;
    }

    /// Focuses `handle`; the window redraws (no-op if already focused).
    pub fn focus(&mut self, handle: &FocusHandle) {
        self.focus_id(handle.id);
    }

    /// Focuses the element with `id`.
    pub(crate) fn focus_id(&mut self, id: FocusId) {
        if self.focus != Some(id) {
            self.focus = Some(id);
            self.refresh();
        }
    }

    /// Clears focus.
    pub fn blur(&mut self) {
        if self.focus.take().is_some() {
            self.refresh();
        }
    }

    /// The focused handle, if any (and still alive).
    pub fn focused(&self, cx: &App) -> Option<FocusHandle> {
        self.focus.and_then(|id| FocusHandle::for_id(id, &cx.focus_handles))
    }

    /// The focused id, if its handle is still alive.
    pub(crate) fn focused_id(&self, cx: &App) -> Option<FocusId> {
        self.focus.filter(|id| cx.focus_handles.handles.read().contains_key(id))
    }

    /// Whether `handle` was painted into the current frame's dispatch tree.
    pub fn is_focus_mounted(&self, handle: &FocusHandle) -> bool {
        let frame = if self.painting { &self.next_frame } else { &self.rendered_frame };
        frame.dispatch_tree.focusable_node_id(handle.id).is_some()
    }

    /// Moves focus to the next tab stop of the rendered frame (wrapping).
    pub fn focus_next(&mut self) {
        if let Some(id) = self.rendered_frame.dispatch_tree.next_tab_stop(self.focus, false) {
            self.focus_id(id);
        }
    }

    /// Moves focus to the previous tab stop (wrapping).
    pub fn focus_prev(&mut self) {
        if let Some(id) = self.rendered_frame.dispatch_tree.next_tab_stop(self.focus, true) {
            self.focus_id(id);
        }
    }
}

/// Leases window `handle` out of the app for `f`, inside an app update (effects flush after it).
pub(crate) fn update_window<R>(
    app: &Weak<AppCell>,
    handle: AnyWindowHandle,
    f: impl FnOnce(&mut Window, &mut App) -> R,
) -> Option<R> {
    let app = app.upgrade()?;
    let mut cx = app.borrow_mut();
    cx.update(|cx| cx.update_window_id(handle, |_, window, cx| f(window, cx)).ok())
}

/// Registers the window's platform callbacks: each leases the window for its call.
fn wire_callbacks(pw: &dyn PlatformWindow, app: Weak<AppCell>, handle: AnyWindowHandle) {
    macro_rules! cb {
        (($($arg:ident),*) => |$w:pat_param, $cx:pat_param| $body:expr) => {{
            let app = app.clone();
            Box::new(move |$($arg),*| { update_window(&app, handle, |$w, $cx| $body); })
        }};
        (($($arg:ident),*) => ret |$w:pat_param, $cx:pat_param| $body:expr; default $def:expr) => {{
            let app = app.clone();
            Box::new(move |$($arg),*| update_window(&app, handle, |$w, $cx| $body).unwrap_or($def))
        }};
    }
    pw.on_request_frame(cb!((opts) => |w, cx| w.on_request_frame(opts, cx)));
    #[cfg(windows)]
    if let Some(bridge) = pw.accessibility() {
        let app = app.clone();
        bridge.on_request(move |request| {
            // A nested message loop must never re-enter the app.
            let Some(app) = app.upgrade() else { return false };
            let Some(mut cx) = app.try_borrow_mut() else {
                if matches!(request, accessibility::Request::Snapshot) {
                    app.defer_accessibility_snapshot(handle);
                }
                return false;
            };
            cx.update(|cx| {
                cx.update_window_id(handle, |_, w, cx| w.accessibility_request(request, cx)).is_ok()
            })
        });
    }
    pw.on_input(cb!((ev) => ret |w, cx| w.dispatch_event(ev, cx); default Default::default()));
    pw.on_resize(cb!((sz, sc) => |w, cx| w.on_resize(sz, sc, cx)));
    pw.on_moved(cb!(() => |w, cx| w.on_moved(cx)));
    pw.on_hover_status_change(cb!((hovered) => |w, cx| w.on_hover_status_change(hovered, cx)));
    pw.on_close(cb!(() => |w, _| w.remove_window()));
    pw.on_active_status_change(cb!((active) => |w, _| {
        let was_active = w.active.replace(active);
        if active && !was_active {
            w.activations += 1;
        }
        let mods = w.platform_window.modifiers();
        let mods_changed = w.modifiers != mods;
        w.modifiers = mods;
        if was_active != active || mods_changed {
            w.refresh();
        }
    }));
    pw.on_should_close(cb!(() => ret |w, cx| match w.should_close_handler.take() {
        Some(mut h) => {
            let close = h(w, cx);
            w.should_close_handler.get_or_insert(h);
            close
        }
        None => true,
    }; default true));
    pw.on_hit_test_window_control(cb!(() => ret |w, _| w.hit_test_window_control(); default None));
    pw.on_appearance_changed(cb!(() => |w, cx| {
        w.refresh();
        if let Some(mut h) = w.appearance_handler.take() {
            h(w, cx);
            w.appearance_handler.get_or_insert(h);
        }
    }));
}
