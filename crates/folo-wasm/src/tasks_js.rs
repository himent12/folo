//! `wasm-bindgen` JS wrappers over [`crate::tasks`]: [`FoloSegmenter`], [`FoloPoseEstimator`], [`FoloObbDetector`],
//! [`FoloClassifier`], [`FoloSemSeg`], [`FoloDepth`] and `inspectModelTask`. Their TypeScript declarations are in
//! `ts_tasks.rs`.

use std::rc::Rc;

use js_sys::{Float32Array, Promise, Reflect, Uint8Array, Uint8ClampedArray};
use wasm_bindgen::prelude::*;

use crate::js_util::{
    ImageCall, bytes_of, catch_crash, class_mask_of, depth_map_of, header_bytes_of, js_err, parse_options,
    to_js,
};
use crate::runtime::RgbaPool;
use crate::tasks::{
    Classifier, DepthEstimator, DepthPaintOptions, DepthResult, ObbDetector, PoseEstimator, Segmenter,
    SemSegResult, SemSegmenter, inspect_model_task,
};

/// The task of the model in a `.folo` file (`Uint8Array` or `ArrayBuffer`): `"detect"` (`FoloDetector`), `"segment"`
/// (`FoloSegmenter`), `"pose"` (`FoloPoseEstimator`), `"obb"` (`FoloObbDetector`), `"classify"` (`FoloClassifier`),
/// `"semseg"` (`FoloSemSeg`), `"depth"` (`FoloDepth`), `"world"` (`FoloWorld`), `"omni"` (`FoloOmni`) or another name.
/// Reads the header only, so it is quick whatever the size of the file. Throws if the bytes are not a `.folo` file.
#[wasm_bindgen(js_name = inspectModelTask, unchecked_return_type = "FoloModelTask")]
pub fn inspect_task(
    #[wasm_bindgen(unchecked_param_type = "Uint8Array | ArrayBuffer")] bytes: JsValue,
) -> Result<String, JsValue> {
    const OP: &str = "inspectModelTask";
    inspect_model_task(&header_bytes_of(&bytes, OP)?).map_err(|e| js_err(format!("{OP}: {e}")))
}

/// Defines the JS class of a model in [`crate::tasks`]. All have the same methods, and `result` turns what `predict`
/// finds into a JS value.
macro_rules! task_class {
    ($(#[$doc:meta])* $class:ident($model:ty), info: $info:literal, result: $to_js:expr) => {
        $(#[$doc])*
        #[wasm_bindgen]
        pub struct $class {
            inner: Rc<$model>,
            pool: Rc<RgbaPool>,
        }

        #[wasm_bindgen]
        impl $class {
            /// Load a `.folo` file with a model of this task onto WebGPU or the CPU (`options.backend`).
            #[wasm_bindgen(skip_typescript)]
            pub async fn load(bytes: JsValue, options_: Option<JsValue>) -> Result<$class, JsValue> {
                catch_crash(async move {
                    let bytes = bytes_of(&bytes, concat!(stringify!($class), ".load"))?;
                    let model = <$model>::load(bytes, parse_options(options_.as_ref())?).await.map_err(js_err)?;
                    Ok($class { inner: Rc::new(model), pool: Rc::default() })
                })
                .await
            }

            /// `"webgpu"` or `"cpu"`.
            #[wasm_bindgen(getter)]
            pub fn backend(&self) -> String {
                self.inner.info().backend.as_str().into()
            }

            /// Backend, adapter, fallback reason, model and class details.
            #[wasm_bindgen(unchecked_return_type = $info)]
            pub fn info(&self) -> Result<JsValue, JsValue> {
                to_js(self.inner.info())
            }

            /// Run the model on an image, given as for `FoloDetector.detect`.
            #[wasm_bindgen(skip_typescript)]
            pub fn predict(
                &self,
                image: JsValue,
                width: Option<JsValue>,
                height: Option<JsValue>,
                options_: Option<JsValue>,
            ) -> Promise {
                let inner = self.inner.clone();
                ImageCall { image, width, height, options: options_ }.run_to(
                    "predict",
                    &self.pool,
                    |rgba, w, h, opts| async move { inner.predict(&rgba.buf, w, h, opts).await },
                    $to_js,
                )
            }
        }
    };
}

task_class! {
    /// An instance segmentation model loaded from `.folo` bytes. Create with `FoloSegmenter.load`; call `free()` to
    /// release it.
    FoloSegmenter(Segmenter), info: "FoloSegmenterInfo", result: to_js
}

task_class! {
    /// A pose estimation model loaded from `.folo` bytes. Create with `FoloPoseEstimator.load`; call `free()` to
    /// release it.
    FoloPoseEstimator(PoseEstimator), info: "FoloPoseEstimatorInfo", result: to_js
}

task_class! {
    /// An oriented-box detection model loaded from `.folo` bytes. Create with `FoloObbDetector.load`; call `free()` to
    /// release it.
    FoloObbDetector(ObbDetector), info: "FoloObbDetectorInfo", result: to_js
}

task_class! {
    /// An image classification model loaded from `.folo` bytes. Create with `FoloClassifier.load`; call `free()` to
    /// release it.
    FoloClassifier(Classifier), info: "FoloClassifierInfo", result: to_js
}

task_class! {
    /// A semantic segmentation model loaded from `.folo` bytes. Create with `FoloSemSeg.load`; call `free()` to release
    /// it.
    FoloSemSeg(SemSegmenter), info: "FoloSemSegInfo", result: semseg_to_js
}

task_class! {
    /// A monocular depth model loaded from `.folo` bytes. Create with `FoloDepth.load`; call `free()` to release it.
    FoloDepth(DepthEstimator), info: "FoloDepthInfo", result: depth_to_js
}

/// JSON, with the values of the mask as a `Uint8Array`.
fn semseg_to_js(result: &SemSegResult) -> Result<JsValue, JsValue> {
    let js = to_js(result)?;
    let mask = Reflect::get(&js, &"mask".into())?;
    Reflect::set(&mask, &"data".into(), &Uint8Array::from(result.mask.data()))?;
    Ok(js)
}

#[wasm_bindgen]
impl FoloSemSeg {
    /// Paint a mask in the colours of its classes: RGBA pixels at the size of the mask, to lay over the image.
    #[wasm_bindgen(skip_typescript)]
    pub fn colorize(&self, mask: JsValue, options_: Option<JsValue>) -> Result<Uint8ClampedArray, JsValue> {
        let mask = class_mask_of(&mask, "colorize")?;
        let rgba = self.inner.colorize(&mask, &parse_options(options_.as_ref())?).map_err(js_err)?;
        Ok(Uint8ClampedArray::from(&rgba[..]))
    }

    /// The RGBA pixels of an image, given as for `predict`, with the colours of a mask blended in.
    #[wasm_bindgen(js_name = overlayRgba, skip_typescript)]
    pub fn overlay_rgba(
        &self,
        mask: JsValue,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Result<Uint8ClampedArray, JsValue> {
        const OP: &str = "overlayRgba";
        let mask = class_mask_of(&mask, OP)?;
        let call = ImageCall { image, width, height, options: options_ };
        let (mut rgba, w, h, opts) = call.read(OP, &self.pool)?;
        self.inner.overlay(&mask, &mut rgba.buf, w, h, &opts).map_err(js_err)?;
        Ok(Uint8ClampedArray::from(&rgba.buf[..]))
    }
}

/// JSON, with the depths as a `Float32Array`.
fn depth_to_js(result: &DepthResult) -> Result<JsValue, JsValue> {
    let js = to_js(result)?;
    let depth = Reflect::get(&js, &"depth".into())?;
    Reflect::set(&depth, &"data".into(), &Float32Array::from(&result.depth.map.data[..]))?;
    Ok(js)
}

#[wasm_bindgen]
impl FoloDepth {
    /// Paint a depth map: RGBA pixels at its size.
    #[wasm_bindgen(skip_typescript)]
    pub fn colorize(&self, depth: JsValue, options_: Option<JsValue>) -> Result<Uint8ClampedArray, JsValue> {
        let map = depth_map_of(&depth, "colorize")?;
        let opts: DepthPaintOptions = parse_options(options_.as_ref())?;
        Ok(Uint8ClampedArray::from(&opts.colorize(&map).map_err(js_err)?[..]))
    }

    /// The RGBA pixels of an image, given as for `predict`, with the colours of a depth map blended in.
    #[wasm_bindgen(js_name = overlayRgba, skip_typescript)]
    pub fn overlay_rgba(
        &self,
        depth: JsValue,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Result<Uint8ClampedArray, JsValue> {
        const OP: &str = "overlayRgba";
        let map = depth_map_of(&depth, OP)?;
        let call = ImageCall { image, width, height, options: options_ };
        let (mut rgba, w, h, opts) = call.read::<DepthPaintOptions>(OP, &self.pool)?;
        opts.overlay(&map, &mut rgba.buf, w, h).map_err(js_err)?;
        Ok(Uint8ClampedArray::from(&rgba.buf[..]))
    }
}
