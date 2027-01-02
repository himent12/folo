//! Loading and running a task model on either backend.

use std::cell::RefCell;

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Letterbox;
use folo_gpu::GpuContext;
use folo_nn::Module;
use folo_nn::io::FoloFile;
use folo_vision::DetectorOutput;
use serde::{Serialize, Serializer, ser::SerializeStruct};

use super::{TaskInfo, check_task};
use crate::detector::{
    Backend, BackendChoice, Instant, LoadOptions, Precision, err, ms, network_input, validate_imgsz,
    validate_rgba,
};
use crate::runtime::{
    ClearBufferCache, TensorDownloadBatch, available_threads, ensure_f32, gpu_adapter_name,
};
use crate::simd::RgbaScratch;

/// A model of `folo-vision`, as [`TaskRuntime`] loads and runs it.
pub(super) trait TaskNet: Module + Sized {
    /// `folo.task` of its files.
    const TASK: &'static str;

    /// What the network says about a batch.
    type Output;

    /// Reads the model for inference and fuses it.
    fn read(file: &FoloFile) -> folo_vision::Result<Self>;

    /// What [`TaskInfo`] says about the model itself.
    fn describe(&self) -> NetInfo;

    /// The network's input for a checked RGBA image, at most `imgsz` pixels per side, and where the image lies in it.
    fn input(
        rgba: &[u8],
        size: [u32; 2],
        imgsz: u32,
        rect: bool,
        scratch: &mut RgbaScratch,
    ) -> Result<(Tensor, Letterbox), String> {
        network_input(rgba, size, imgsz, rect, scratch)
    }

    /// Runs the network on `[1, 3, H, W]`.
    fn run(&self, input: &Tensor) -> folo_vision::Result<Self::Output>;

    /// The tensors of an output that its post-processing reads.
    fn tensors(out: &mut Self::Output) -> Vec<&mut Tensor>;
}

/// The part of [`TaskInfo`] that comes from the model.
#[derive(Default)]
pub(super) struct NetInfo {
    /// Architecture, with or without the task at its end.
    pub(super) arch: String,
    pub(super) classes: Vec<String>,
    pub(super) imgsz: u32,
    pub(super) num_protos: Option<usize>,
    pub(super) kpt_shape: Option<[usize; 2]>,
    pub(super) colors: Option<Vec<String>>,
    pub(super) depth_range: Option<[f32; 2]>,
}

/// The tensors of a detector's prediction. Drops those that only training reads.
pub(super) fn detector_tensors(out: &mut DetectorOutput) -> impl Iterator<Item = &mut Tensor> {
    out.head.o2o = None;
    out.aux_box_raw.clear();
    [&mut out.head.box_raw, &mut out.head.cls_raw].into_iter().chain(&mut out.iou_raw)
}

/// What the network said about one image, on the host in `f32`.
pub(super) struct Outputs<O> {
    pub(super) net: O,
    pub(super) letterbox: Letterbox,
    pub(super) preprocess_ms: f64,
    pub(super) inference_ms: f64,
}

/// Serializes a 2-field `{ width, height }` struct for masks and depth maps.
pub(super) fn serialize_grid_size<T: Serialize, S: Serializer>(
    name: &'static str,
    width: T,
    height: T,
    to: S,
) -> Result<S::Ok, S::Error> {
    let mut size = to.serialize_struct(name, 2)?;
    size.serialize_field("width", &width)?;
    size.serialize_field("height", &height)?;
    size.end()
}

/// Builds a non-box task result (`ClassifyResult`, `SemSegResult`, `DepthResult`) with shared metadata fields.
macro_rules! task_result {
    ($Result:ident, $info:expr, ($w:expr, $h:expr), ($pre:expr, $inf:expr, $start:expr); $($field:ident),+ $(,)?) => {{
        let info = $info;
        $Result {
            model_id: info.model_id.clone(),
            image: folo_api::ImageSize { width: $w, height: $h },
            $($field,)+
            timing: folo_vision::Timing::new($pre, $inf, crate::detector::ms($start)).to_api(),
            device: info.device.clone(),
            backend: info.backend,
        }
    }};
}
pub(super) use task_result;

/// Declares a task wrapper struct (`pub struct $Name(TaskRuntime<$Model>)`) with its `load` and `info` methods.
macro_rules! task_wrapper {
    ($(#[$struct_doc:meta])* pub struct $Name:ident($Model:ty), load: $load_doc:literal, info: $info_doc:literal) => {
        $(#[$struct_doc])*
        pub struct $Name(TaskRuntime<$Model>);

        impl $Name {
            #[doc = $load_doc]
            pub async fn load(bytes: Vec<u8>, opts: LoadOptions) -> Result<Self, String> {
                TaskRuntime::load(bytes, opts).await.map(Self)
            }

            #[doc = $info_doc]
            pub fn info(&self) -> &TaskInfo {
                &self.0.info
            }
        }
    };
}
pub(super) use task_wrapper;

/// Expands the boilerplate `read` and `run` methods of [`TaskNet`].
macro_rules! task_net_io {
    (checked_fuse, $Output:ty) => {
        fn read(file: &FoloFile) -> folo_vision::Result<Self> {
            let mut model = Self::from_file(file, Purpose::Inference)?;
            if !model.is_fused() {
                model.fuse()?;
            }
            Ok(model)
        }

        fn run(&self, input: &Tensor) -> folo_vision::Result<$Output> {
            self.forward(input)
        }
    };
    (always_fuse, $Output:ty) => {
        fn read(file: &FoloFile) -> folo_vision::Result<Self> {
            let mut model = Self::from_file(file, Purpose::Inference)?;
            model.fuse()?;
            Ok(model)
        }

        fn run(&self, input: &Tensor) -> folo_vision::Result<$Output> {
            self.forward(input).map_err(Into::into)
        }
    };
}
pub(super) use task_net_io;

/// A loaded model.
pub(super) struct TaskRuntime<M> {
    pub(super) model: M,
    pub(super) info: TaskInfo,
    gpu: Option<GpuContext>,
    device: Device,
    dtype: DType,
    scratch: RefCell<RgbaScratch>,
    _clear_cache: ClearBufferCache,
}

impl<M: TaskNet> TaskRuntime<M> {
    pub(super) async fn load(bytes: Vec<u8>, opts: LoadOptions) -> Result<Self, String> {
        opts.imgsz.map_or(Ok(()), validate_imgsz)?;
        check_task(&bytes, M::TASK)?;
        let file = FoloFile::from_bytes(bytes).map_err(err)?;
        let mut fallback = None;
        if opts.backend != BackendChoice::Cpu {
            match Self::load_gpu(&file, &opts).await {
                Ok(loaded) => return Ok(loaded),
                Err(e) if opts.backend == BackendChoice::Auto => fallback = Some(e),
                Err(e) => return Err(format!("WebGPU backend unavailable: {e}")),
            }
        }
        let model = M::read(&file).map_err(err)?;
        let reason = (opts.precision == Some(Precision::F16))
            .then_some("f16 needs WebGPU with shader-f16; running in f32 on the CPU");
        Self::new(model, None, (Device::Cpu, DType::F32), &opts, fallback, reason)
    }

    async fn load_gpu(file: &FoloFile, opts: &LoadOptions) -> Result<Self, String> {
        let device = folo_gpu::init_async().await.map_err(err)?;
        let ctx = GpuContext::shared().map_err(err)?;
        let mut model = M::read(file).map_err(err)?;
        let (mut dtype, mut reason) = (DType::F32, None);
        if opts.precision == Some(Precision::F16) {
            if ctx.caps().shader_f16 {
                dtype = DType::F16;
                model.to_dtype(dtype).map_err(err)?;
            } else {
                reason = Some("the WebGPU adapter lacks shader-f16; running in f32");
            }
        }
        model.to_device(device).map_err(err)?;
        let loaded = Self::new(model, Some(ctx), (device, dtype), opts, None, reason)?;
        // Compiles the kernels that a call needs, and shows shader and device errors while `auto` can still fall back.
        let gray = [114u8; 64 * 64 * 4];
        loaded.run(&gray, 64, 64, true).await.map_err(|e| format!("test pass failed: {e}"))?;
        Ok(loaded)
    }

    fn new(
        model: M,
        gpu: Option<GpuContext>,
        (device, dtype): (Device, DType),
        opts: &LoadOptions,
        fallback: Option<String>,
        precision_fallback: Option<&str>,
    ) -> Result<Self, String> {
        let net = model.describe();
        let imgsz = opts.imgsz.unwrap_or(net.imgsz);
        validate_imgsz(imgsz)?;
        let precision_fallback = match opts.precision {
            Some(Precision::Int8) => Some("int8 is for detection models; running in f32"),
            _ => precision_fallback,
        };
        let of_task = format!("-{}", M::TASK);
        let arch = net.arch.strip_suffix(&of_task).unwrap_or(&net.arch).to_string();
        let info = TaskInfo {
            task: M::TASK.into(),
            backend: if gpu.is_some() { Backend::Webgpu } else { Backend::Cpu },
            device: device.to_string(),
            adapter: gpu_adapter_name(gpu.as_ref()),
            fallback,
            precision: if dtype == DType::F16 { Precision::F16 } else { Precision::F32 },
            precision_fallback: precision_fallback.map(Into::into),
            simd128: folo_core::cpu::gemm::uses_simd128(),
            threads: available_threads(),
            family: arch.split('-').next().unwrap_or_default().into(),
            arch,
            imgsz,
            classes: net.classes,
            model_id: opts.model_id.clone().unwrap_or_default(),
            num_protos: net.num_protos,
            kpt_shape: net.kpt_shape,
            colors: net.colors,
            depth_range: net.depth_range,
        };
        Ok(TaskRuntime {
            model,
            info,
            gpu,
            device,
            dtype,
            scratch: RefCell::default(),
            _clear_cache: ClearBufferCache,
        })
    }

    /// Runs the network on an RGBA image. Holds no borrow across the wait for the GPU, so calls may overlap.
    pub(super) async fn run(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        rect: bool,
    ) -> Result<Outputs<M::Output>, String> {
        let start = Instant::now();
        validate_rgba(rgba, width, height)?;
        let (input, letterbox) =
            M::input(rgba, [width, height], self.info.imgsz, rect, &mut self.scratch.borrow_mut())?;
        let preprocess_ms = ms(start);
        let start = Instant::now();
        let mut net = {
            let _g = no_grad();
            let input = input.to_device(self.device).and_then(|t| t.to_dtype(self.dtype)).map_err(err)?;
            self.model.run(&input).map_err(err)?
        };
        if let Some(ctx) = &self.gpu {
            download(ctx, M::tensors(&mut net)).await?;
        }
        Ok(Outputs { net, letterbox, preprocess_ms, inference_ms: ms(start) })
    }
}

/// Brings tensors to the host in one readback that does not block, which the browser forbids.
async fn download(ctx: &GpuContext, tensors: Vec<&mut Tensor>) -> Result<(), String> {
    let on_device = tensors.iter().map(|t| ensure_f32(t)).collect::<Result<Vec<_>, _>>()?;
    let mut batch = TensorDownloadBatch::with_capacity(on_device.len());
    for t in &on_device {
        batch.push(t);
    }
    let host = batch.download(ctx).await?;
    if host.len() != tensors.len() {
        return Err("a network output is missing".into());
    }
    for (t, host) in tensors.into_iter().zip(host) {
        *t = host;
    }
    Ok(())
}
