//! Loading and running a detector with an extra head on either backend.

use std::cell::RefCell;

use folo_core::{DType, Tensor, no_grad};
use folo_data::Letterbox;
use folo_gpu::GpuContext;
use folo_nn::io::FoloFile;
use folo_vision::segment::TaskModel;
use folo_vision::{DetectorOutput, HeadOutput};

use super::{TaskInfo, check_task};
use crate::detector::{
    Backend, BackendChoice, Instant, LoadOptions, Precision, err, ms, network_input, validate_imgsz,
    validate_rgba,
};
use crate::runtime::{TensorDownloadBatch, available_threads, ensure_f32, gpu_adapter_name};
use crate::simd::RgbaScratch;

/// A detector with an extra head, as [`TaskRuntime`] loads and runs it.
pub(super) trait TaskNet: TaskModel {
    /// `folo.task` of its files.
    const TASK: &'static str;

    /// Reads the model for inference and fuses it.
    fn read(file: &FoloFile) -> folo_vision::Result<Self>;

    /// The network's outputs for `[1, 3, H, W]`: the detector's, and `N` tensors of the extra head.
    fn run(&self, input: &Tensor) -> folo_vision::Result<(DetectorOutput, Vec<Tensor>)>;

    /// Adds what is particular to the task.
    fn describe(&self, info: &mut TaskInfo);
}

/// What the network said about one image, on the host in `f32`.
pub(super) struct Outputs {
    pub(super) detect: DetectorOutput,
    pub(super) extra: Vec<Tensor>,
    pub(super) letterbox: Letterbox,
    pub(super) preprocess_ms: f64,
    pub(super) inference_ms: f64,
}

/// A loaded model.
pub(super) struct TaskRuntime<M> {
    pub(super) model: M,
    pub(super) info: TaskInfo,
    gpu: Option<GpuContext>,
    scratch: RefCell<RgbaScratch>,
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
        Self::new(model, None, &opts, fallback, reason)
    }

    async fn load_gpu(file: &FoloFile, opts: &LoadOptions) -> Result<Self, String> {
        let device = folo_gpu::init_async().await.map_err(err)?;
        let ctx = GpuContext::shared().map_err(err)?;
        let mut model = M::read(file).map_err(err)?;
        let mut reason = None;
        if opts.precision == Some(Precision::F16) {
            if ctx.caps().shader_f16 {
                model.to_dtype(DType::F16).map_err(err)?;
            } else {
                reason = Some("the WebGPU adapter lacks shader-f16; running in f32");
            }
        }
        model.to_device(device).map_err(err)?;
        let loaded = Self::new(model, Some(ctx), opts, None, reason)?;
        // Compiles the kernels that a call needs, and shows shader and device errors while `auto` can still fall back.
        let gray = [114u8; 64 * 64 * 4];
        loaded.run(&gray, 64, 64, true).await.map_err(|e| format!("test pass failed: {e}"))?;
        Ok(loaded)
    }

    fn new(
        model: M,
        gpu: Option<GpuContext>,
        opts: &LoadOptions,
        fallback: Option<String>,
        precision_fallback: Option<&str>,
    ) -> Result<Self, String> {
        let det = model.detector();
        let imgsz = opts.imgsz.unwrap_or(det.imgsz());
        validate_imgsz(imgsz)?;
        let precision_fallback = match opts.precision {
            Some(Precision::Int8) => Some("int8 is for detection models; running in f32"),
            _ => precision_fallback,
        };
        let mut info = TaskInfo {
            task: M::TASK.into(),
            backend: if gpu.is_some() { Backend::Webgpu } else { Backend::Cpu },
            device: det.device().to_string(),
            adapter: gpu_adapter_name(gpu.as_ref()),
            fallback,
            precision: if det.dtype() == DType::F16 { Precision::F16 } else { Precision::F32 },
            precision_fallback: precision_fallback.map(Into::into),
            simd128: folo_core::cpu::gemm::uses_simd128(),
            threads: available_threads(),
            family: if det.is_v2() { "folo2" } else { "folo" }.into(),
            arch: det.arch(),
            imgsz,
            classes: det.classes().to_vec(),
            model_id: opts.model_id.clone().unwrap_or_default(),
            num_protos: None,
            kpt_shape: None,
        };
        model.describe(&mut info);
        Ok(TaskRuntime { model, info, gpu, scratch: RefCell::default() })
    }

    /// Runs the network on an RGBA image. Holds no borrow across the wait for the GPU, so calls may overlap.
    pub(super) async fn run(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        rect: bool,
    ) -> Result<Outputs, String> {
        let start = Instant::now();
        validate_rgba(rgba, width, height)?;
        let (input, letterbox) =
            network_input(rgba, [width, height], self.info.imgsz, rect, &mut self.scratch.borrow_mut())?;
        let preprocess_ms = ms(start);
        let start = Instant::now();
        let (detect, extra) = {
            let _g = no_grad();
            let det = self.model.detector();
            let input = input.to_device(det.device()).and_then(|t| t.to_dtype(det.dtype())).map_err(err)?;
            self.model.run(&input).map_err(err)?
        };
        let (detect, extra) = match &self.gpu {
            Some(ctx) => download(ctx, detect, extra).await?,
            None => (detect, extra),
        };
        Ok(Outputs { detect, extra, letterbox, preprocess_ms, inference_ms: ms(start) })
    }
}

/// Brings the network's outputs to the host in one readback that does not block, which the browser forbids.
async fn download(
    ctx: &GpuContext,
    detect: DetectorOutput,
    extra: Vec<Tensor>,
) -> Result<(DetectorOutput, Vec<Tensor>), String> {
    let DetectorOutput { head, iou_raw, .. } = detect;
    let on_device = [&head.box_raw, &head.cls_raw].into_iter().chain(&iou_raw).chain(&extra);
    let on_device = on_device.map(ensure_f32).collect::<Result<Vec<_>, _>>()?;
    let mut batch = TensorDownloadBatch::with_capacity(on_device.len());
    for t in &on_device {
        batch.push(t);
    }
    let mut host = batch.download(ctx).await?.into_iter();
    let mut next = || host.next().ok_or("a network output is missing");
    let (box_raw, cls_raw) = (next()?, next()?);
    let iou_raw = iou_raw.map(|_| next()).transpose()?;
    let head = HeadOutput { box_raw, cls_raw, o2o: None, ..head };
    Ok((DetectorOutput { head, iou_raw, aux_box_raw: Vec::new() }, host.collect()))
}
