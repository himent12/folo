//! Reduce-motion setting and opacity fade-in helper.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_ui::{Animation, AnimationExt, AnyElement, IntoElement, SharedString, Styled};

static REDUCE_MOTION: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    static TEST_REDUCE_MOTION: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
#[must_use]
pub(crate) struct ReduceMotionGuard(Option<bool>, std::marker::PhantomData<*const ()>);

#[cfg(test)]
impl Drop for ReduceMotionGuard {
    fn drop(&mut self) {
        TEST_REDUCE_MOTION.with(|c| c.set(self.0));
    }
}

/// Pin [`reduce_motion`] on the current test thread so parallel tests cannot race it.
#[cfg(test)]
pub(crate) fn override_reduce_motion_for_test(on: bool) -> ReduceMotionGuard {
    ReduceMotionGuard(TEST_REDUCE_MOTION.with(|c| c.replace(Some(on))), std::marker::PhantomData)
}

/// Whether the OS prefers reduced motion (deterministic `false` in unit tests).
pub fn os_prefers_reduced_motion() -> bool {
    #[cfg(all(windows, not(test)))]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            SPI_GETCLIENTAREAANIMATION, SystemParametersInfoW,
        };
        let mut on: i32 = 1;
        // SAFETY: SPI_GETCLIENTAREAANIMATION writes one BOOL into the pointed-to value.
        unsafe {
            SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, (&mut on as *mut i32).cast(), 0) != 0
                && on == 0
        }
    }
    #[cfg(not(all(windows, not(test))))]
    false
}

pub fn set_reduce_motion(on: bool) {
    REDUCE_MOTION.store(on, Ordering::Relaxed);
}

pub fn reduce_motion() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_REDUCE_MOTION.with(|c| c.get()) {
        return v;
    }
    REDUCE_MOTION.load(Ordering::Relaxed)
}

/// Fade an overlay in over 160 ms (instant under Reduce motion).
pub fn appear<E: IntoElement + Styled + 'static>(el: E, id: &str) -> AnyElement {
    if reduce_motion() {
        return el.into_any_element();
    }
    el.with_opacity_animation(
        SharedString::from(id.to_string()),
        Animation::new(Duration::from_millis(160)).with_easing(folo_ui::ease_out_quint()),
        |p| p,
    )
    .into_any_element()
}
