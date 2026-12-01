// Adapted from GPUI (Apache-2.0): crates/gpui/src/elements/animation.rs (progress rule)
//! `Animation`, `AnimationExt::with_animation` (re-renders each frame), and
//! `AnimationExt::with_opacity_animation` (paints once inside an opacity group and re-fades without
//! rebuilding the UI). Owner tag: `"elements"`.

use std::{
    panic,
    rc::Rc,
    time::{Duration, Instant},
};

use super::impl_into_element;
use crate::{
    AnyElement, App, Bounds, Element, ElementId, GlobalElementId, InspectorElementId, IntoElement, LayoutId,
    Pixels, Window, window::PaintAnimation,
};

/// An animation: duration, repeat, easing.
#[derive(Clone)]
pub struct Animation {
    /// One cycle.
    pub duration: Duration,
    /// Runs once (`false`: repeats forever).
    pub oneshot: bool,
    /// Maps linear progress to eased progress.
    pub easing: Rc<dyn Fn(f32) -> f32>,
}

impl Animation {
    /// A one-shot linear animation of `duration`.
    pub fn new(duration: Duration) -> Self {
        Animation { duration, oneshot: true, easing: Rc::new(|t| t) }
    }
    /// Repeats forever.
    pub fn repeat(mut self) -> Self {
        self.oneshot = false;
        self
    }
    /// Sets the easing function.
    pub fn with_easing(mut self, easing: impl Fn(f32) -> f32 + 'static) -> Self {
        self.easing = Rc::new(easing);
        self
    }
}

/// Adds `with_animation` and `with_opacity_animation` to every element.
pub trait AnimationExt {
    /// Renders `self` through `animator(self, progress)` each frame of `animation`.
    fn with_animation(
        self,
        id: impl Into<ElementId>,
        animation: Animation,
        animator: impl Fn(Self, f32) -> Self + 'static,
    ) -> AnimationElement<Self>
    where
        Self: Sized,
    {
        AnimationElement { id: id.into(), element: Some(self), animator: Box::new(animator), animation }
    }

    /// Paints `self` at the opacity `animator(progress)` while `animation` runs, without re-rendering,
    /// laying out or repainting anything.
    fn with_opacity_animation(
        self,
        id: impl Into<ElementId>,
        animation: Animation,
        animator: impl Fn(f32) -> f32 + 'static,
    ) -> OpacityAnimationElement<Self>
    where
        Self: Sized,
    {
        OpacityAnimationElement {
            id: id.into(),
            element: Some(self),
            animation,
            animator: Some(Box::new(animator)),
            start: None,
            factor: 1.0,
            done: true,
        }
    }
}

impl<E: IntoElement + 'static> AnimationExt for E {}

/// An element being animated.
pub struct AnimationElement<E> {
    pub(crate) id: ElementId,
    pub(crate) element: Option<E>,
    pub(crate) animation: Animation,
    pub(crate) animator: Box<dyn Fn(E, f32) -> E + 'static>,
}

/// An element whose opacity is animated by the window (`with_opacity_animation`).
pub struct OpacityAnimationElement<E> {
    id: ElementId,
    element: Option<E>,
    animation: Animation,
    animator: Option<Box<dyn Fn(f32) -> f32>>,
    start: Option<Instant>,
    factor: f32,
    done: bool,
}

struct AnimationState {
    start: Instant,
}

fn animation_sample(
    animation: &Animation,
    global_id: Option<&GlobalElementId>,
    window: &mut Window,
    cx: &App,
) -> (Instant, f32, bool) {
    let global_id = global_id.expect("an animation element has an id");
    let now = cx.background_executor().now();
    let start = window.with_element_state(global_id, |state: Option<AnimationState>, _| {
        let state = state.unwrap_or(AnimationState { start: now });
        (state.start, state)
    });
    let (delta, done) = progress(animation, now.saturating_duration_since(start));
    (start, delta, done)
}

macro_rules! impl_anim_element {
    ($ty:ident, layout |$this:ident, $gid:ident, $w:ident, $cx:ident| $layout:expr, paint |$pthis:ident, $pel:ident, $pw:ident, $pcx:ident| $paint:expr) => {
        impl<E: IntoElement + 'static> Element for $ty<E> {
            type RequestLayoutState = AnyElement;
            type PrepaintState = ();
            fn id(&self) -> Option<ElementId> { Some(self.id.clone()) }
            fn source_location(&self) -> Option<&'static panic::Location<'static>> { None }
            fn request_layout(
                &mut self,
                $gid: Option<&GlobalElementId>,
                _: Option<&InspectorElementId>,
                $w: &mut Window,
                $cx: &mut App,
            ) -> (LayoutId, AnyElement) {
                let $this = self;
                let mut element: AnyElement = $layout;
                (element.request_layout($w, $cx), element)
            }
            fn prepaint(
                &mut self,
                _: Option<&GlobalElementId>,
                _: Option<&InspectorElementId>,
                _: Bounds<Pixels>,
                element: &mut AnyElement,
                window: &mut Window,
                cx: &mut App,
            ) {
                element.prepaint(window, cx);
            }
            fn paint(
                &mut self,
                _: Option<&GlobalElementId>,
                _: Option<&InspectorElementId>,
                _: Bounds<Pixels>,
                $pel: &mut AnyElement,
                _: &mut (),
                $pw: &mut Window,
                $pcx: &mut App,
            ) {
                let $pthis = self;
                $paint
            }
        }
        impl_into_element!([E: IntoElement + 'static] $ty<E>);
    };
}

impl_anim_element!(
    AnimationElement,
    layout | this,
    gid,
    w,
    cx | {
        let (_, delta, done) = animation_sample(&this.animation, gid, w, cx);
        if !done {
            w.request_animation_frame();
        }
        (this.animator)(this.element.take().expect("an animation element lays out once"), delta)
            .into_any_element()
    },
    paint | _this,
    el,
    w,
    cx | el.paint(w, cx)
);

impl_anim_element!(
    OpacityAnimationElement,
    layout | this,
    gid,
    w,
    cx | {
        let (start, delta, done) = animation_sample(&this.animation, gid, w, cx);
        let raw = (this.animator.as_ref().expect("the animator is kept until paint"))(delta);
        this.factor = if raw.is_finite() { raw } else { 1.0 };
        this.start = Some(start);
        this.done = done;
        this.element.take().expect("an animation element lays out once").into_any_element()
    },
    paint | this,
    el,
    w,
    cx | {
        let ((), group) = w.with_opacity_group(this.factor, |w| el.paint(w, cx));
        if let (Some(animator), Some(start)) = (this.animator.take(), this.start) {
            w.register_paint_animation(PaintAnimation {
                group,
                start,
                animation: this.animation.clone(),
                animator,
                done: this.done,
                factor: this.factor,
            });
        }
    }
);

/// The eased progress of `animation` after `elapsed`, and whether it has finished.
pub(crate) fn progress(animation: &Animation, elapsed: Duration) -> (f32, bool) {
    let duration = animation.duration.as_secs_f32();
    if !duration.is_finite() || duration <= 0.0 {
        let eased = (animation.easing)(1.0);
        return (if eased.is_finite() { eased } else { 1.0 }, true);
    }
    let mut delta = elapsed.as_secs_f32() / duration;
    let mut done = false;
    if !delta.is_finite() || delta >= 1.0 {
        if animation.oneshot {
            done = true;
            delta = 1.0;
        } else if delta.is_finite() {
            delta %= 1.0;
        } else {
            delta = 0.0;
        }
    }
    let eased = (animation.easing)(delta.clamp(0.0, 1.0));
    (if eased.is_finite() { eased } else { 1.0 }, done)
}
