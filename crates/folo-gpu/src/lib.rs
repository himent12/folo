//! FOLO's GPU compute layer on [wgpu](https://wgpu.rs): Vulkan, DX12 and Metal natively, WebGPU in the browser.
//!
//! Layers: [`context`] ([`GpuContext`]), [`kernels`] (raw-buffer WGSL entry points), [`tensor`] ([`GpuTensor`]),
//! and [`backend`] ([`GpuBackend`], implementing `folo_core::backend::Backend`). See `docs/GPU.md` and
//! `crates/folo-gpu/README.md` for the full module map.
//!
//! ```no_run
//! use folo_gpu::{GpuContext, GpuTensor};
//! let ctx = GpuContext::new()?;
//! let a = GpuTensor::from_slice(&ctx, &[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
//! let b = a.matmul(&a)?;
//! assert_eq!(b.to_vec()?, vec![7.0, 10.0, 15.0, 22.0]);
//! # Ok::<(), folo_gpu::GpuError>(())
//! ```

// Keep diagnostics lazy: format a message only if a validation check fails.
macro_rules! shape_error_if {
    ($condition:expr, $message:expr $(,)?) => {
        if $condition {
            return Err($crate::error::shape_err($message));
        }
    };
}

macro_rules! limit_error_if {
    ($condition:expr, $message:expr $(,)?) => {
        if $condition {
            return Err($crate::GpuError::Limit($message));
        }
    };
}

/// Compact single-expression function/method definitions preserving doc comments, attributes, generics, `const`, and `async`.
/// Multi-statement functions stay outside this macro so `rustfmt` formats them directly.
macro_rules! short_fns {
    () => {};
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis async fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis async fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => {
        $crate::short_fns!(@gen [$(#[$m])*] [$vis] [$name] [] $($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)*>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)* >>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@gen $m:tt $vis:tt $name:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::short_fns!(@gen $m $vis $name [$($g)* $t] $($rest)*);
    };
}
pub(crate) use short_fns;

pub mod backend;
pub mod context;
pub mod detect;
pub mod distill;
pub mod dtype;
pub mod error;
mod kernel_list;
pub mod kernels;
pub mod memory_budget;
pub(crate) mod pipeline;
pub mod pipeline_cache;
pub mod pool;
pub mod profile;
pub mod tensor;

pub use backend::{
    CdnBoxLossConfig, CdnBoxLossOutput, CdnClsLossConfig, DeferredDownload, ForwardPlans, GpuBackend,
    GpuStorage, Tensors, auto_may_use, color_feedback, context_for, dense_buffer,
    detect_candidates_with_stats, detect_decode_sites_with_iou, detect_decode_sites_with_iou_stats,
    detect_decode_sites_with_stats, download_async, download_deferred, download_many, download_many_async,
    download_many_deferred, effective_storage_limit, effective_storage_slots, fdr_dwfilm,
    fdr_dwfilm_backward, fdr_dwfilm_table, fdr_edge_feat_backward, fdr_edge_summary,
    fdr_edge_summary_backward, fdr_refine_supported, group_norm_film_act, init, init_async, is_device_lost,
    is_out_of_memory, motion_feedback, poison_uninit, qk_rmsnorm_rope2d, register,
    rgb8_hwc_to_chw_affine_batch, rgb8_hwc_to_chw_norm_batch, set_storage_preflight_cap,
    set_storage_slots_cap, software_note, storage_fits_limit, tensor_from_buffer, try_bias_act,
    try_bias_mask_softmax, try_bilinear_pts_sample, try_channel_scale_f32_gate, try_conv1x1_sites_add,
    try_fdr_edge_sample, try_fdr_film_silu, try_fdr_half_sum, try_fdr_summary, try_flash_attn_key_mask,
    try_forecast_midpoint, try_gated_residual_add, try_gated_residual_add_nchw, try_gather_last_shared,
    try_layer_norm_planes, try_norm_residual_adaln, try_norm_residual_affine, try_project_upcat2x,
    try_qkv_split_heads, try_sparse_cdn_box_loss, try_sparse_cdn_cls_loss, try_sparse_cdn_decode,
    try_sparse_geo_bias, try_sppf_maxpool3, try_vit_qkv_bias_flash_attn,
    try_vit_qkv_bias_flash_attn_key_mask, try_vit_qkv_flash_attn, try_vit_qkv_flash_attn_key_mask,
    try_vit_window_qkv_split, try_vit_window_unpartition, try_ws_repconv_fold, ws_repconv_fold,
};
pub use context::{
    AdapterSummary, Capabilities, Frozen, GpuContext, GpuOptions, MAX_PLAN_BYTES, MAX_PLAN_BYTES_EACH,
    MAX_PLANS, Readback, Staged, TracedOp, VramStats, WorkStats, request_tensor_cores,
};
pub use dtype::DType;
pub use error::{GpuError, Result};
pub use kernels::bias_act::BiasAct;
pub use kernels::elementwise::{BinaryOp, UnaryOp};
pub use kernels::vision::{AdagnAct, DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS, detect_record_words};
pub use memory_budget::{
    AllocationKind, HeadroomBlocker, HeadroomEstimate, MemoryBudget, MemoryLimits, MemoryUsage, PeakMemory,
};
pub use pipeline_cache::{pipeline_cache_dir, save_pipeline_caches, set_pipeline_cache_dir};
pub use pool::{GpuBuffer, PoolStats};
pub use tensor::GpuTensor;
/// The write-only view of mapped staging memory that [`GpuContext::upload_with`] hands its `fill` closure.
pub use wgpu::WriteOnly;

/// Locks `m`, recovering the inner value if a previous holder panicked.
pub(crate) fn lock_unpoison<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod wgsl_strict;
