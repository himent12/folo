//! folo-core's [`Backend`] on a [`GpuContext`]: tensors on `Device::Gpu(i)` live in pooled wgpu buffers.

mod adaln_swiglu;
mod bias_act;
mod bias_softmax;
mod bilinear_pts;
mod cdn_loss;
mod conv_fused;
mod convert;
mod encode;
mod extra;
mod fdr_edge;
mod fdr_mhc;
mod fdr_refine;
mod flash_attn;
mod norm;
mod norm_planes;
mod norm_residual;
mod ops;
mod plan;
mod sites;
mod sparse_gather;
mod sparse_geo_bias;
mod storage;
mod validate;
mod vision;
mod vit;
mod ws_repconv;
pub use storage::poison_uninit;

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

#[cfg(doc)]
use folo_core::backend::Backend;
use folo_core::{
    CpuStorage, DType as CoreDType, Device, DeviceStorage, Error, Result, Shape, Storage, Tensor,
};

pub use self::bias_act::try_bias_act;
pub use self::bias_softmax::try_bias_mask_softmax;
pub use self::bilinear_pts::try_bilinear_pts_sample;
pub use self::cdn_loss::{
    CdnBoxLossConfig, CdnBoxLossOutput, CdnClsLossConfig, try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss,
    try_sparse_cdn_decode,
};
use self::convert::{Core, elem, strided_of};
#[cfg(test)]
pub(crate) use self::encode::conv_input;
pub use self::fdr_edge::try_fdr_edge_sample;
pub use self::fdr_mhc::{
    try_channel_scale_f32_gate, try_conv1x1_sites_add, try_fdr_film_silu, try_fdr_summary,
};
pub use self::fdr_refine::{
    fdr_dwfilm, fdr_dwfilm_backward, fdr_dwfilm_table, fdr_edge_feat_backward, fdr_edge_summary,
    fdr_edge_summary_backward, fdr_refine_supported, try_fdr_half_sum,
};
pub use self::flash_attn::{
    try_flash_attn_key_mask, try_vit_qkv_bias_flash_attn_key_mask, try_vit_qkv_flash_attn_key_mask,
};
pub use self::norm_planes::try_layer_norm_planes;
pub use self::norm_residual::{
    try_gated_residual_add, try_gated_residual_add_nchw, try_norm_residual_adaln, try_norm_residual_affine,
};
pub use self::plan::{ForwardPlans, Tensors};
pub use self::sites::{
    detect_decode_sites_with_iou, detect_decode_sites_with_iou_stats, detect_decode_sites_with_stats,
};
pub use self::sparse_gather::try_gather_last_shared;
pub use self::sparse_geo_bias::try_sparse_geo_bias;
pub use self::vision::{
    color_feedback, detect_candidates_with_stats, effective_storage_limit, effective_storage_slots,
    group_norm_film_act, motion_feedback, qk_rmsnorm_rope2d, set_storage_preflight_cap,
    set_storage_slots_cap, storage_fits_limit, try_forecast_midpoint, try_project_upcat2x, try_sppf_maxpool3,
};
pub(crate) use self::vision::{ctx_storage_limit, ctx_storage_slots};
pub use self::vit::{
    try_qkv_split_heads, try_vit_qkv_bias_flash_attn, try_vit_qkv_flash_attn, try_vit_window_qkv_split,
    try_vit_window_unpartition,
};
pub use self::ws_repconv::{try_ws_repconv_fold, ws_repconv_fold};
use crate::context::{GpuContext, WeakGpuContext, adapter_from_env};
use crate::error::GpuError;
use crate::kernels::strided;
use crate::pool::GpuBuffer;

/// Generates documented backend registration, buffer, and error helper functions.
macro_rules! backend_fns {
    ($( $(#[$m:meta])* $vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } )*) => {
        $( $(#[$m])* $vis fn $name ($($args)*) $(-> $ret)? { $($body)* } )*
    };
}

/// Name used in errors.
pub const BACKEND_NAME: &str = "wgpu";

/// Buffer behind a GPU tensor's storage.
pub struct GpuStorage {
    buf: GpuBuffer,
}
impl GpuStorage {
    backend_fns! {
        /// Pooled buffer holding dense elements from byte 0.
        pub fn buffer(&self) -> &GpuBuffer { &self.buf }
    }
}

/// folo-core's [`Backend`] for one [`GpuContext`].
pub struct GpuBackend {
    ctx: GpuContext,
    device: Device,
}
impl std::fmt::Debug for GpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBackend").field("device", &self.device).field("ctx", &self.ctx).finish()
    }
}
impl GpuBackend {
    backend_fns! {
        /// Creates a backend serving `device` with `ctx`.
        pub fn new(ctx: GpuContext, device: Device) -> Self { Self { ctx, device } }
        /// Underlying [`GpuContext`].
        pub fn context(&self) -> &GpuContext { &self.ctx }
    }
}

static INIT: OnceLock<std::result::Result<Device, String>> = OnceLock::new();

backend_fns! {
    fn register_shared(ctx: std::result::Result<GpuContext, GpuError>) -> std::result::Result<Device, String> { let ctx = ctx.map_err(|e| e.reason())?; let device = Device::Gpu(0); register(ctx, device).map_err(|e| e.to_string())?; Ok(device) }
    /// Starts a non-blocking download of `t` into a new CPU tensor.
    pub fn download_deferred(ctx: &GpuContext, t: &Tensor) -> Result<DeferredDownload> { Ok(download_many_deferred(ctx, &[t])?.pop().expect("single download")) }
    /// Copies all `tensors` to CPU in one GPU submission and wait (blocking; native only).
    pub fn download_many(ctx: &GpuContext, tensors: &[&Tensor]) -> Result<Vec<Tensor>> { download_many_deferred(ctx, tensors)?.into_iter().map(DeferredDownload::finish).collect() }
    fn contexts() -> &'static std::sync::Mutex<Vec<(Device, GpuContext)>> { static CONTEXTS: OnceLock<std::sync::Mutex<Vec<(Device, GpuContext)>>> = OnceLock::new(); CONTEXTS.get_or_init(Default::default) }
    /// Whether `device: auto` may use the GPU `device`. Not when its adapter is a software one
    /// ([`AdapterSummary::is_software`](crate::AdapterSummary::is_software)), unless `FOLO_GPU_ADAPTER` asks for it: a
    /// machine without a GPU often has one, and FOLO's own CPU kernels are usually much faster.
    pub fn auto_may_use(device: Device) -> bool { context_for(device).is_none_or(|ctx| ctx.summary().suits_auto(adapter_from_env)) }
    /// What to tell a user who named the GPU `device`, when it is a software adapter that [`auto_may_use`] refuses.
    pub fn software_note(device: Device) -> Option<String> { context_for(device)?.summary().software_note(device, adapter_from_env) }
    /// Fast-path conversion for contiguous packed `[oh, ow, 3]` `U8` RGB tensors in one GPU buffer into
    /// `[B, 3, oh, ow]` (`F32` or `F16`). Returns `Ok(None)` if the layout does not qualify.
    pub fn rgb8_hwc_to_chw_norm_batch(ctx: &GpuContext, device: Device, images: &[&Tensor], oh: usize, ow: usize, scale: f32, dtype: CoreDType) -> Result<Option<Tensor>> { rgb8_hwc_to_chw_affine_batch(ctx, device, images, oh, ow, scale, 0.0, dtype) }
    /// Wraps a pooled buffer as a dense folo-core tensor of `shape` and `dtype`.
    pub fn tensor_from_buffer(device: Device, dtype: CoreDType, shape: impl Into<Shape>, buf: GpuBuffer) -> Result<Tensor> { let shape = shape.into(); Tensor::from_storage(Storage::Device(DeviceStorage::new(device, dtype, shape.numel(), GpuStorage { buf })), shape) }
    pub(super) fn raw_storage_buf(s: &Storage) -> Option<&wgpu::Buffer> { match s { Storage::Device(ds) => ds.downcast_ref::<GpuStorage>().map(|s| s.buf.raw()), Storage::Cpu(_) => None } }
    pub(super) fn raw_tensor_buf(t: &Tensor) -> Option<wgpu::Buffer> { t.with_view(|v| raw_storage_buf(v.storage).cloned()) }
    /// Underlying wgpu buffer of a dense (contiguous, offset 0) GPU tensor, or `None`.
    pub fn dense_buffer(t: &Tensor) -> Option<wgpu::Buffer> { (t.is_contiguous() && t.layout().offset() == 0).then(|| raw_tensor_buf(t)).flatten() }
    #[cfg(test)]
    pub(crate) fn storage_buffer(t: &Tensor) -> wgpu::Buffer { raw_tensor_buf(t).expect("a GPU tensor") }
    fn is_gpu_err(e: &Error, sample: GpuError) -> bool { let prefix = sample.to_string(); matches!(e, Error::Backend { backend, msg } if *backend == BACKEND_NAME && msg.starts_with(prefix.as_str())) }
    /// Whether `e` is this backend reporting [`GpuError::DeviceLost`].
    pub fn is_device_lost(e: &Error) -> bool { is_gpu_err(e, GpuError::DeviceLost(String::new())) }
    /// Whether `e` is this backend reporting [`GpuError::OutOfMemory`].
    pub fn is_out_of_memory(e: &Error) -> bool { is_gpu_err(e, GpuError::OutOfMemory(String::new())) }
    fn core_err(e: GpuError) -> Error { Error::Backend { backend: BACKEND_NAME, msg: e.to_string() } }
}

impl From<GpuError> for Error {
    fn from(e: GpuError) -> Self {
        core_err(e)
    }
}

/// Registers [`GpuContext::shared`] as `Device::Gpu(0)` once per process (use [`init_async`] in the browser).
pub fn init() -> std::result::Result<Device, GpuError> {
    if let Some(r) = INIT.get() {
        return r.clone().map_err(GpuError::NoAdapter);
    }
    let ctx = GpuContext::shared();
    #[cfg(target_arch = "wasm32")]
    if let Err(e) = ctx {
        return Err(e);
    }
    INIT.get_or_init(|| register_shared(ctx)).clone().map_err(GpuError::NoAdapter)
}

/// Non-blocking [`init`] over [`GpuContext::shared_async`] (for browser WebGPU).
pub async fn init_async() -> std::result::Result<Device, GpuError> {
    if INIT.get().is_none() {
        let ctx = GpuContext::shared_async().await;
        INIT.get_or_init(|| register_shared(ctx)).clone().map_err(GpuError::NoAdapter)?;
    }
    init()
}

/// Handle to an in-flight GPU-to-CPU tensor download ([`download_deferred`], [`download_many_deferred`]).
pub struct DeferredDownload {
    inner: DeferredDownloadInner,
}

enum DeferredDownloadInner {
    Ready(Tensor),
    Pending { readback: crate::context::Readback, shape: Shape, dtype: CoreDType },
}

impl DeferredDownload {
    /// Polls non-blockingly and reports whether the CPU tensor is ready.
    pub fn poll_ready(&self) -> Result<bool> {
        match &self.inner {
            DeferredDownloadInner::Ready(_) => Ok(true),
            DeferredDownloadInner::Pending { readback, .. } => readback.poll_ready().core(),
        }
    }

    /// Waits for this download's submission (blocking; native only) and returns the CPU tensor.
    pub fn finish(self) -> Result<Tensor> {
        match self.inner {
            DeferredDownloadInner::Ready(t) => Ok(t),
            DeferredDownloadInner::Pending { readback, shape, dtype } => {
                let host = readback.finish(|b| CpuStorage::from_bytes(b, dtype)).core()??;
                Tensor::from_storage(Storage::Cpu(host), shape)
            }
        }
    }

    /// Awaits this download without blocking and returns the CPU tensor.
    pub async fn finish_async(self) -> Result<Tensor> {
        match self.inner {
            DeferredDownloadInner::Ready(t) => Ok(t),
            DeferredDownloadInner::Pending { readback, shape, dtype } => {
                let host = readback.finish_async(|b| CpuStorage::from_bytes(b, dtype)).await.core()??;
                Tensor::from_storage(Storage::Cpu(host), shape)
            }
        }
    }
}

/// Starts non-blocking downloads of all `tensors` in a single GPU submission.
pub fn download_many_deferred(ctx: &GpuContext, tensors: &[&Tensor]) -> Result<Vec<DeferredDownload>> {
    if tensors.is_empty() {
        return Ok(Vec::new());
    }
    for t in tensors.iter().filter(|t| !t.device().is_cpu()) {
        t.with_view(|v| -> Result<()> {
            if raw_storage_buf(v.storage).is_none() {
                return Err(core_err(GpuError::Shape("device storage is not a wgpu buffer".into())));
            }
            validate::check_layout_fits(v.layout, v.storage.len(), "download_async")
        })?;
    }
    enum Slot {
        Ready(Tensor),
        Pending(Shape, CoreDType),
    }
    let (mut slots, mut held_dense, mut read_specs) =
        (Vec::with_capacity(tensors.len()), Vec::new(), Vec::new());
    for t in tensors {
        if t.device().is_cpu() {
            slots.push(Slot::Ready(Tensor::from_storage(
                Storage::Cpu(t.to_cpu_storage()?),
                t.shape().clone(),
            )?));
            continue;
        }
        let (dtype, n) = (t.dtype(), t.numel());
        if n == 0 {
            let empty = CpuStorage::from_bytes(&[], dtype)?;
            slots.push(Slot::Ready(Tensor::from_storage(Storage::Cpu(empty), t.shape().clone())?));
            continue;
        }
        let eb = dtype.size_in_bytes();
        let (buf, off) = t.with_view(|v| -> Result<(wgpu::Buffer, u64)> {
            let src = raw_storage_buf(v.storage).expect("validated above");
            let off = v.layout.offset() * eb;
            if v.layout.is_contiguous() && off.is_multiple_of(4) {
                return Ok((src.clone(), off as u64));
            }
            let dense = ctx.alloc(elem(dtype).buffer_bytes(n).core()?).core()?;
            strided::gather_strided(ctx, elem(dtype), src, &strided_of(v.layout), dense.raw()).core()?;
            let raw = dense.raw().clone();
            held_dense.push(dense);
            Ok((raw, 0))
        })?;
        read_specs.push((buf, off, (n * eb) as u64));
        slots.push(Slot::Pending(t.shape().clone(), dtype));
    }
    let read_refs: Vec<_> = read_specs.iter().map(|(b, off, len)| (b, *off, *len)).collect();
    let mut readbacks = ctx.read_batch_deferred(&read_refs).core()?.into_iter();
    drop(held_dense);
    Ok(slots
        .into_iter()
        .map(|slot| DeferredDownload {
            inner: match slot {
                Slot::Ready(t) => DeferredDownloadInner::Ready(t),
                Slot::Pending(shape, dtype) => DeferredDownloadInner::Pending {
                    readback: readbacks.next().expect("readback"),
                    shape,
                    dtype,
                },
            },
        })
        .collect())
}

/// Copies `t` to a new CPU tensor without blocking.
pub async fn download_async(ctx: &GpuContext, t: &Tensor) -> Result<Tensor> {
    download_deferred(ctx, t)?.finish_async().await
}

/// Copies all `tensors` to CPU in one GPU submission without blocking.
pub async fn download_many_async(ctx: &GpuContext, tensors: &[&Tensor]) -> Result<Vec<Tensor>> {
    let mut out = Vec::with_capacity(tensors.len());
    for d in download_many_deferred(ctx, tensors)? {
        out.push(d.finish_async().await?);
    }
    Ok(out)
}

static CONTEXT_REG_EPOCH: AtomicU64 = AtomicU64::new(1);

thread_local! {
    // A stale snapshot must never own the last queue. Its destructor can run after
    // wgpu's thread-local lock tracker has already been destroyed.
    static LOCAL_CONTEXTS: RefCell<(u64, Vec<(Device, WeakGpuContext)>)> = const { RefCell::new((0, Vec::new())) };
}

/// Registers a [`GpuBackend`] over `ctx` as `device` and records it for [`context_for`].
pub fn register(ctx: GpuContext, device: Device) -> Result<()> {
    folo_core::backend::register_backend(device, Arc::new(GpuBackend::new(ctx.clone(), device)))?;
    let mut m = contexts().lock().expect("context registry lock");
    let old = if let Some((_, old)) = m.iter_mut().find(|(d, _)| *d == device) {
        Some(std::mem::replace(old, ctx))
    } else {
        m.push((device, ctx));
        None
    };
    CONTEXT_REG_EPOCH.fetch_add(1, Ordering::Release);
    drop(m);
    // Replacing the registry entry can now release the last queue.
    drop(old);
    Ok(())
}

/// Context serving `device`, if registered through [`init`] or [`register`].
pub fn context_for(device: Device) -> Option<GpuContext> {
    if device.is_cpu() {
        return None;
    }
    let epoch = CONTEXT_REG_EPOCH.load(Ordering::Acquire);
    LOCAL_CONTEXTS.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.0 == epoch {
            let (_, ctx) = cache.1.iter().find(|(d, _)| *d == device)?;
            if let Some(ctx) = ctx.upgrade() {
                return Some(ctx);
            }
            // Registration raced the epoch load and released the previous context.
        }
        let m = contexts().lock().expect("context registry lock");
        cache.1.clear();
        cache.1.extend(m.iter().map(|(d, ctx)| (*d, ctx.downgrade())));
        cache.0 = CONTEXT_REG_EPOCH.load(Ordering::Acquire);
        m.iter().find(|(d, _)| *d == device).map(|(_, ctx)| ctx.clone())
    })
}

/// Fast-path conversion for contiguous packed `[oh, ow, 3]` `U8` RGB tensors in one GPU buffer into
/// `[B, 3, oh, ow]` (`F32` or `F16`), applying `f32(u8) * scale + bias` in a single kernel dispatch.
/// Returns `Ok(None)` if the layout does not qualify.
#[allow(clippy::too_many_arguments)]
pub fn rgb8_hwc_to_chw_affine_batch(
    ctx: &GpuContext,
    device: Device,
    images: &[&Tensor],
    oh: usize,
    ow: usize,
    scale: f32,
    bias: f32,
    dtype: CoreDType,
) -> Result<Option<Tensor>> {
    if images.is_empty() || oh == 0 || ow == 0 {
        return Ok(None);
    }
    let kdt = match dtype {
        CoreDType::F32 => crate::DType::F32,
        CoreDType::F16 if ctx.caps().shader_f16 => crate::DType::F16,
        _ => return Ok(None),
    };
    let Some(per) = oh.checked_mul(ow).and_then(|p| p.checked_mul(3)) else { return Ok(None) };
    let Some(len) = images.len().checked_mul(per) else { return Ok(None) };
    let mut first: Option<(wgpu::Buffer, usize)> = None;
    for (i, &im) in images.iter().enumerate() {
        if im.device() != device
            || im.dtype() != CoreDType::U8
            || !im.is_contiguous()
            || im.dims() != [oh, ow, 3]
        {
            return Ok(None);
        }
        let Some((buf, off)) =
            im.with_view(|v| raw_storage_buf(v.storage).map(|b| (b.clone(), v.layout.offset())))
        else {
            return Ok(None);
        };
        match &first {
            None => {
                if !off.is_multiple_of(4) || off.checked_add(len).is_none_or(|e| e > u32::MAX as usize) {
                    return Ok(None);
                }
                first = Some((buf, off));
            }
            Some((fb, fo)) if off != fo + i * per || *fb != buf => return Ok(None),
            Some(_) => {}
        }
    }
    let (first_buf, first_off) = first.expect("non-empty images");
    let out = ctx.alloc(kdt.bytes(len)).core()?;
    crate::kernels::vision::rgb8_hwc_to_chw_affine(
        ctx,
        &first_buf,
        out.raw(),
        images.len(),
        oh,
        ow,
        first_off,
        0,
        scale,
        bias,
        kdt,
    )
    .core()?;
    Ok(Some(tensor_from_buffer(device, dtype, [images.len(), 3, oh, ow], out)?))
}
