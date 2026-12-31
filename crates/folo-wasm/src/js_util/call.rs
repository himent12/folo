//! Calls that take an image and options and answer with a promise.

use std::rc::Rc;

use js_sys::Promise;
use serde::Serialize;
use serde::de::DeserializeOwned;
use wasm_bindgen::prelude::*;

use super::{byte_view, extract_rgba_source, js_err, parse_options, to_js};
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

    /// Read the arguments now and resolve to what `run` makes of them.
    pub(crate) fn run<O, R, Fut>(
        self,
        op: &str,
        pool: &Rc<RgbaPool>,
        run: impl FnOnce(PooledBytes, u32, u32, O) -> Fut + 'static,
    ) -> Promise
    where
        O: DeserializeOwned + Default + 'static,
        R: Serialize,
        Fut: Future<Output = Result<R, String>> + 'static,
    {
        let args = self.read::<O>(op, pool);
        wasm_bindgen_futures::future_to_promise(async move {
            let (rgba, w, h, opts) = args?;
            to_js(&run(rgba, w, h, opts).await.map_err(js_err)?)
        })
    }
}
