//! Calls that take an image and options and answer with a promise, and the class masks that such a call can return.

use std::rc::Rc;

use folo_vision::semseg::ClassMask;
use js_sys::{Promise, Reflect};
use serde::Serialize;
use serde::de::DeserializeOwned;
use wasm_bindgen::prelude::*;

use super::{
    byte_view, checked_rgba_len, copy_detached_safe_bytes, extract_rgba_source, js_err, object_dim,
    parse_options, to_js, zeroed,
};
use crate::runtime::{PooledBytes, RgbaPool};

/// The JS arguments `(image, width?, height?, options?)` of a prediction.
pub(crate) struct ImageCall {
    pub(crate) image: JsValue,
    pub(crate) width: Option<JsValue>,
    pub(crate) height: Option<JsValue>,
    pub(crate) options: Option<JsValue>,
}

impl ImageCall {
    /// Validate the arguments and copy the RGBA pixels into a pooled wasm buffer, before any `.await`.
    pub(crate) fn read<O: DeserializeOwned + Default>(
        &self,
        op: &str,
        pool: &Rc<RgbaPool>,
    ) -> Result<(PooledBytes, u32, u32, O), JsValue> {
        let (data, w, h, expected) =
            extract_rgba_source(&self.image, self.width.as_ref(), self.height.as_ref(), op)?;
        let (view, byte_len) = byte_view(&data, op)?;
        let len_err = |got: usize| {
            js_err(format!("{op}: expected {expected} RGBA bytes for a {w}x{h} image, got {got}"))
        };
        if byte_len != expected {
            return Err(len_err(byte_len));
        }
        let opts: O = parse_options(self.options.as_ref())?;
        let mut pooled = pool.take(expected).map_err(|e| js_err(format!("{op}: {e}")))?;
        if let Some(view) = view {
            if view.length() as usize != expected {
                return Err(len_err(view.length() as usize));
            }
            view.copy_to(&mut pooled.buf);
        }
        Ok((pooled, w, h, opts))
    }

    /// Read the arguments now and resolve to what `run` makes of them, as JSON.
    pub(crate) fn run<O, R, Fut>(
        self,
        op: &str,
        pool: &Rc<RgbaPool>,
        run: impl FnOnce(PooledBytes, u32, u32, O) -> Fut + 'static,
    ) -> Promise
    where
        O: DeserializeOwned + Default + 'static,
        R: Serialize + 'static,
        Fut: Future<Output = Result<R, String>> + 'static,
    {
        self.run_to(op, pool, run, to_js)
    }

    /// [`Self::run`] with a result that `to_js` turns into a JS value.
    pub(crate) fn run_to<O, R, Fut>(
        self,
        op: &str,
        pool: &Rc<RgbaPool>,
        run: impl FnOnce(PooledBytes, u32, u32, O) -> Fut + 'static,
        to_js: fn(&R) -> Result<JsValue, JsValue>,
    ) -> Promise
    where
        O: DeserializeOwned + Default + 'static,
        R: 'static,
        Fut: Future<Output = Result<R, String>> + 'static,
    {
        let args = self.read::<O>(op, pool);
        wasm_bindgen_futures::future_to_promise(async move {
            let (rgba, w, h, opts) = args?;
            to_js(&run(rgba, w, h, opts).await.map_err(js_err)?)
        })
    }
}

/// Copy a class mask, `{ data, width, height }` with one byte per pixel.
pub(crate) fn class_mask_of(mask: &JsValue, op: &str) -> Result<ClassMask, JsValue> {
    let bad = || js_err(format!("{op}: expected a mask {{ data, width, height }}"));
    if !mask.is_object() {
        return Err(bad());
    }
    let side = |key| object_dim(mask, op, key)?.ok_or_else(bad);
    let (w, h) = (side("width")?, side("height")?);
    let data = Reflect::get(mask, &"data".into()).map_err(|_| bad())?;
    let len_err = |got: usize| format!("{op}: expected one byte per pixel of a {w}x{h} mask, got {got}");
    let (_, len) = byte_view(&data, op)?;
    if u64::from(w) * u64::from(h) != len as u64 {
        return Err(js_err(len_err(len)));
    }
    // Before copying a mask whose picture could not exist.
    checked_rgba_len(w, h, op).map_err(|_| js_err(format!("{op}: mask is too large ({w}x{h})")))?;
    let data = copy_detached_safe_bytes(&data, len, op, zeroed, || len_err(0), len_err)?;
    ClassMask::from_raw(w as usize, h as usize, data).map_err(js_err)
}
