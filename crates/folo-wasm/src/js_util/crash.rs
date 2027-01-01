//! Calls that end with an error when the module crashes in them.

use std::mem::ManuallyDrop;
use std::pin::Pin;
use std::task::{Context, Poll};

use js_sys::{Array, Promise};
use wasm_bindgen::prelude::*;

use super::js_err;

#[wasm_bindgen]
extern "C" {
    /// `Reflect.apply(step, this, args)`. A crash in `step` is an exception in JS, so it comes back as `Err`.
    #[wasm_bindgen(catch, js_namespace = Reflect, js_name = apply)]
    fn apply(step: &mut dyn FnMut(), this: &JsValue, args: &Array) -> Result<(), JsValue>;
}

/// `future`, but a crash of the module in one of its steps (out of memory, a panic) is its result.
///
/// Such a crash skips the rest of the step in Rust. Without the detour through JS it also ends the loop that runs the
/// tasks of all calls: the promise of this call never settles, and the tasks behind it wait for the next call.
struct CatchCrash<F>(Option<Pin<Box<F>>>);

impl<T, F: Future<Output = Result<T, JsValue>>> Future for CatchCrash<F> {
    type Output = F::Output;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        let future = self.0.take().expect("polled after it ended");
        // After a crash the future is in the middle of a step and its state is wrong, so it must never be dropped.
        let mut future = ManuallyDrop::new(future);
        let mut out = Poll::Pending;
        let mut step = || out = future.as_mut().poll(cx);
        if let Err(e) = apply(&mut step, &JsValue::UNDEFINED, &Array::new()) {
            return Poll::Ready(Err(crashed(&e)));
        }
        let future = ManuallyDrop::into_inner(future);
        if out.is_pending() {
            self.0 = Some(future);
        }
        out
    }
}

/// The error that a page gets for a call in which the module crashed.
fn crashed(e: &JsValue) -> JsValue {
    let why = e.dyn_ref::<js_sys::Error>().map_or_else(|| format!("{e:?}"), |e| String::from(e.to_string()));
    js_err(format!(
        "FOLO crashed in this call, often because it ran out of memory ({why}). Reload the page, or load the module \
         again in a new worker, before you go on"
    ))
}

/// Runs `future` so that a crash of the module in it becomes its error.
pub(crate) fn catch_crash<T>(
    future: impl Future<Output = Result<T, JsValue>>,
) -> impl Future<Output = Result<T, JsValue>> {
    CatchCrash(Some(Box::pin(future)))
}

/// The promise of a call. It is rejected when `future` fails, and also when the module crashes in it.
pub(crate) fn promise(future: impl Future<Output = Result<JsValue, JsValue>> + 'static) -> Promise {
    wasm_bindgen_futures::future_to_promise(catch_crash(future))
}
