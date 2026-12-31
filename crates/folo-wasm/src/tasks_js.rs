//! `wasm-bindgen` JS wrappers over [`crate::tasks`]: [`FoloSegmenter`], [`FoloPoseEstimator`] and `inspectModelTask`.
//! Their TypeScript declarations are in `ts_tasks.rs`.

use std::rc::Rc;

use js_sys::Promise;
use wasm_bindgen::prelude::*;

use crate::js_util::{ImageCall, bytes_of, header_bytes_of, js_err, parse_options, to_js};
use crate::runtime::RgbaPool;
use crate::tasks::{PoseEstimator, Segmenter, inspect_model_task};

/// The task of the model in a `.folo` file (`Uint8Array` or `ArrayBuffer`): `"detect"` (`FoloDetector`), `"segment"`
/// (`FoloSegmenter`), `"pose"` (`FoloPoseEstimator`), `"world"` (`FoloWorld`), `"omni"` (`FoloOmni`) or another name.
/// Reads the header only, so it is quick whatever the size of the file. Throws if the bytes are not a `.folo` file.
#[wasm_bindgen(js_name = inspectModelTask, unchecked_return_type = "FoloModelTask")]
pub fn inspect_task(
    #[wasm_bindgen(unchecked_param_type = "Uint8Array | ArrayBuffer")] bytes: JsValue,
) -> Result<String, JsValue> {
    const OP: &str = "inspectModelTask";
    inspect_model_task(&header_bytes_of(&bytes, OP)?).map_err(|e| js_err(format!("{OP}: {e}")))
}

/// An instance segmentation model loaded from `.folo` bytes. Create with `FoloSegmenter.load`; call `free()` to release
/// it.
#[wasm_bindgen]
pub struct FoloSegmenter {
    inner: Rc<Segmenter>,
    pool: Rc<RgbaPool>,
}

#[wasm_bindgen]
impl FoloSegmenter {
    /// Load a `.folo` file with a segmentation model onto WebGPU or the CPU (`options.backend`).
    #[wasm_bindgen(skip_typescript)]
    pub async fn load(bytes: JsValue, options_: Option<JsValue>) -> Result<FoloSegmenter, JsValue> {
        let bytes = bytes_of(&bytes, "FoloSegmenter.load")?;
        let model = Segmenter::load(bytes, parse_options(options_.as_ref())?).await.map_err(js_err)?;
        Ok(FoloSegmenter { inner: Rc::new(model), pool: Rc::default() })
    }

    /// `"webgpu"` or `"cpu"`.
    #[wasm_bindgen(getter)]
    pub fn backend(&self) -> String {
        self.inner.info().backend.as_str().into()
    }

    /// Backend, adapter, fallback reason, model and class details.
    #[wasm_bindgen(unchecked_return_type = "FoloSegmenterInfo")]
    pub fn info(&self) -> Result<JsValue, JsValue> {
        to_js(self.inner.info())
    }

    /// Find and outline objects. The image is given as for `FoloDetector.detect`.
    #[wasm_bindgen(skip_typescript)]
    pub fn predict(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Promise {
        let inner = self.inner.clone();
        ImageCall { image, width, height, options: options_ }.run(
            "predict",
            &self.pool,
            |rgba, w, h, opts| async move { inner.predict(&rgba.buf, w, h, opts).await },
        )
    }
}

/// A pose estimation model loaded from `.folo` bytes. Create with `FoloPoseEstimator.load`; call `free()` to release it.
#[wasm_bindgen]
pub struct FoloPoseEstimator {
    inner: Rc<PoseEstimator>,
    pool: Rc<RgbaPool>,
}

#[wasm_bindgen]
impl FoloPoseEstimator {
    /// Load a `.folo` file with a pose model onto WebGPU or the CPU (`options.backend`).
    #[wasm_bindgen(skip_typescript)]
    pub async fn load(bytes: JsValue, options_: Option<JsValue>) -> Result<FoloPoseEstimator, JsValue> {
        let bytes = bytes_of(&bytes, "FoloPoseEstimator.load")?;
        let model = PoseEstimator::load(bytes, parse_options(options_.as_ref())?).await.map_err(js_err)?;
        Ok(FoloPoseEstimator { inner: Rc::new(model), pool: Rc::default() })
    }

    /// `"webgpu"` or `"cpu"`.
    #[wasm_bindgen(getter)]
    pub fn backend(&self) -> String {
        self.inner.info().backend.as_str().into()
    }

    /// Backend, adapter, fallback reason, model and class details.
    #[wasm_bindgen(unchecked_return_type = "FoloPoseEstimatorInfo")]
    pub fn info(&self) -> Result<JsValue, JsValue> {
        to_js(self.inner.info())
    }

    /// Find objects and their keypoints. The image is given as for `FoloDetector.detect`.
    #[wasm_bindgen(skip_typescript)]
    pub fn predict(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Promise {
        let inner = self.inner.clone();
        ImageCall { image, width, height, options: options_ }.run(
            "predict",
            &self.pool,
            |rgba, w, h, opts| async move { inner.predict(&rgba.buf, w, h, opts).await },
        )
    }
}
