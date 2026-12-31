//! `wasm-bindgen` JS wrappers over [`crate::tasks`]: [`FoloSegmenter`], [`FoloPoseEstimator`], [`FoloObbDetector`],
//! [`FoloClassifier`] and `inspectModelTask`. Their TypeScript declarations are in `ts_tasks.rs`.

use std::rc::Rc;

use js_sys::Promise;
use wasm_bindgen::prelude::*;

use crate::js_util::{ImageCall, bytes_of, header_bytes_of, js_err, parse_options, to_js};
use crate::runtime::RgbaPool;
use crate::tasks::{Classifier, ObbDetector, PoseEstimator, Segmenter, inspect_model_task};

/// The task of the model in a `.folo` file (`Uint8Array` or `ArrayBuffer`): `"detect"` (`FoloDetector`), `"segment"`
/// (`FoloSegmenter`), `"pose"` (`FoloPoseEstimator`), `"obb"` (`FoloObbDetector`), `"classify"` (`FoloClassifier`),
/// `"world"` (`FoloWorld`), `"omni"` (`FoloOmni`) or another name. Reads the header only, so it is quick whatever the
/// size of the file. Throws if the bytes are not a `.folo` file.
#[wasm_bindgen(js_name = inspectModelTask, unchecked_return_type = "FoloModelTask")]
pub fn inspect_task(
    #[wasm_bindgen(unchecked_param_type = "Uint8Array | ArrayBuffer")] bytes: JsValue,
) -> Result<String, JsValue> {
    const OP: &str = "inspectModelTask";
    inspect_model_task(&header_bytes_of(&bytes, OP)?).map_err(|e| js_err(format!("{OP}: {e}")))
}

/// Defines the JS class of a model in [`crate::tasks`]. All have the same methods.
macro_rules! task_class {
    ($(#[$doc:meta])* $class:ident($model:ty), info: $info:literal) => {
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
                let bytes = bytes_of(&bytes, concat!(stringify!($class), ".load"))?;
                let model = <$model>::load(bytes, parse_options(options_.as_ref())?).await.map_err(js_err)?;
                Ok($class { inner: Rc::new(model), pool: Rc::default() })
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
                ImageCall { image, width, height, options: options_ }.run(
                    "predict",
                    &self.pool,
                    |rgba, w, h, opts| async move { inner.predict(&rgba.buf, w, h, opts).await },
                )
            }
        }
    };
}

task_class! {
    /// An instance segmentation model loaded from `.folo` bytes. Create with `FoloSegmenter.load`; call `free()` to
    /// release it.
    FoloSegmenter(Segmenter), info: "FoloSegmenterInfo"
}

task_class! {
    /// A pose estimation model loaded from `.folo` bytes. Create with `FoloPoseEstimator.load`; call `free()` to
    /// release it.
    FoloPoseEstimator(PoseEstimator), info: "FoloPoseEstimatorInfo"
}

task_class! {
    /// An oriented-box detection model loaded from `.folo` bytes. Create with `FoloObbDetector.load`; call `free()` to
    /// release it.
    FoloObbDetector(ObbDetector), info: "FoloObbDetectorInfo"
}

task_class! {
    /// An image classification model loaded from `.folo` bytes. Create with `FoloClassifier.load`; call `free()` to
    /// release it.
    FoloClassifier(Classifier), info: "FoloClassifierInfo"
}
