//! GPU kernel tests against straightforward CPU references.
//!
//! Every test asks for the shared context and skips when no hardware adapter exists (`FOLO_GPU_TEST_SOFTWARE=1`
//! allows software adapters). Data comes from a seeded RNG.

pub(crate) mod amp;
pub(crate) mod backend;
mod backend_net;
mod binds;
mod conv;
mod coop;
mod coop_conv;
mod elementwise;
mod f16;
mod gemm;
mod layout;
mod muon;
mod optim_repeat;
mod pipeline_cache;
mod plan;
mod pool;
mod precompile;
mod readback;
mod reduce;
mod rng;
mod runtime;
mod sites;
#[cfg(not(target_arch = "wasm32"))]
mod submit;
mod vision;

use std::cell::Cell;
use std::path::Path;
use std::thread::LocalKey;

use crate::kernels::conv::Conv2dDesc;
use crate::kernels::pooling::Window2d;
use crate::pipeline::{Access, KernelDef, Source};
use crate::{DType, GpuBuffer, GpuContext, GpuError, GpuOptions, GpuTensor, UnaryOp};

/// Simple read-write `X[i] += f32(N)` kernel shared by pipeline-cache and runtime tests.
const ADD_N_SRC: &str = "@group(0) @binding(1) var<storage, read_write> X: array<f32>;\n\
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < pu(0u)) { X[g.x] += f32(N); } }\n";
pub(crate) static ADD_N: KernelDef =
    KernelDef { name: "test_add_n", storage: &[Access::ReadWrite], source: Source::Static(ADD_N_SRC) };

/// The shared context, or `None` (with a note on stderr) when no suitable adapter exists.
pub(crate) fn ctx() -> Option<GpuContext> {
    let c = GpuContext::shared().map_err(|e| eprintln!("note: skipping GPU test, no adapter: {e}")).ok()?;
    if c.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", c.summary().name);
        return None;
    }
    Some(c)
}

/// A private context, skipping only when no suitable adapter exists; panics if creating the second
/// context fails once `ctx()` succeeded.
pub(crate) fn private_ctx() -> Option<GpuContext> {
    let _shared = ctx()?;
    Some(GpuContext::new().unwrap())
}

/// Like [`private_ctx`], but also skips (with a note) when creating a second context fails.
pub(crate) fn try_private_ctx() -> Option<GpuContext> {
    let _shared = ctx()?;
    GpuContext::new().map_err(|e| eprintln!("note: skipping, no second context: {e}")).ok()
}

pub(crate) fn cached_ctx(dir: &Path) -> GpuContext {
    let opts = GpuOptions { pipeline_cache_dir: Some(dir.to_path_buf()), ..GpuOptions::from_env() };
    GpuContext::with_options(&opts).unwrap()
}

pub(crate) fn register_private_dev(ordinal: usize) -> Option<(GpuContext, folo_core::Device)> {
    let (ctx, d) = (private_ctx()?, folo_core::Device::Gpu(ordinal));
    crate::register(ctx.clone(), d).unwrap();
    Some((ctx, d))
}

/// Registers a fresh private GPU context on a centrally allocated ordinal (`>= 32`), avoiding collisions
/// with hardcoded test ordinals across parallel test modules.
pub(crate) fn alloc_private_dev() -> Option<(GpuContext, folo_core::Device)> {
    register_private_dev(next_private_ordinal())
}

/// Like [`alloc_private_dev`], with `shader-f16` disabled (`enable_f16: false`).
pub(crate) fn alloc_private_no_f16_dev() -> Option<(GpuContext, folo_core::Device)> {
    let _shared = ctx()?;
    let opts = GpuOptions { enable_f16: false, ..GpuOptions::from_env() };
    let ctx = GpuContext::with_options(&opts)
        .map_err(|e| eprintln!("note: skipping, no !shader-f16 context: {e}"))
        .ok()?;
    let d = folo_core::Device::Gpu(next_private_ordinal());
    crate::register(ctx.clone(), d).unwrap();
    Some((ctx, d))
}

fn next_private_ordinal() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(32);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn try_register_private_dev(ordinal: usize) -> Option<(GpuContext, folo_core::Device)> {
    let (ctx, d) = (try_private_ctx()?, folo_core::Device::Gpu(ordinal));
    crate::register(ctx.clone(), d).unwrap();
    Some((ctx, d))
}

macro_rules! gpu {
    () => {{
        let Some(c) = $crate::tests::ctx() else { return };
        c
    }};
}
pub(crate) use gpu;

macro_rules! private_gpu {
    () => {{
        let Some(c) = $crate::tests::private_ctx() else { return };
        c
    }};
}
pub(crate) use private_gpu;

macro_rules! try_private_gpu {
    () => {{
        let Some(c) = $crate::tests::try_private_ctx() else { return };
        c
    }};
}
pub(crate) use try_private_gpu;

macro_rules! dev16 {
    () => {{
        let dev = $crate::tests::backend::dev!();
        if !folo_core::backend::computes_f16(dev) {
            return;
        }
        dev
    }};
}
pub(crate) use dev16;

pub(crate) struct CellGuard(&'static LocalKey<Cell<bool>>, bool);
impl CellGuard {
    pub fn set(key: &'static LocalKey<Cell<bool>>, v: bool) -> Self {
        Self(key, key.replace(v))
    }
}
impl Drop for CellGuard {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

pub(crate) fn sg_guard(portable: bool) -> CellGuard {
    CellGuard::set(&crate::kernels::FORCE_NO_SUBGROUPS, portable)
}

/// Runs `f` with subgroups enabled (`false`) and then forced to the portable path (`true`).
pub(crate) fn for_portable(mut f: impl FnMut(bool)) {
    for portable in [false, true] {
        let _sg = sg_guard(portable);
        f(portable);
    }
}

pub(crate) use folo_test_support::FixtureRng as Rng;

pub(crate) fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
}

/// Asserts `|got - want| <= atol + rtol·|want|` elementwise (NaNs and infinities must match exactly).
#[track_caller]
pub(crate) fn assert_close(got: &[f32], want: &[f32], atol: f32, rtol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut worst: Option<(usize, f64)> = None;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() || g.is_nan() {
            assert!(w.is_nan() && g.is_nan(), "{what}[{i}]: got {g}, want {w}");
        } else if w.is_infinite() || g.is_infinite() {
            assert_eq!(g, w, "{what}[{i}]");
        } else {
            let err = (g as f64 - w as f64).abs() - rtol as f64 * (w as f64).abs();
            if (err > atol as f64 || err.is_nan()) && worst.is_none_or(|(_, b)| err > b) {
                worst = Some((i, err));
            }
        }
    }
    if let Some((i, err)) = worst {
        panic!("{what}[{i}]: got {}, want {} (err {err}, tol {atol}/{rtol})", got[i], want[i]);
    }
}

#[track_caller]
pub(crate) fn close(got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert!(!got.is_empty(), "empty comparison");
    assert_close(got, want, atol, rtol, "");
}

pub(crate) fn f16_round(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
}
pub(crate) fn to_f16(v: &[f32]) -> Vec<half::f16> {
    v.iter().map(|&x| half::f16::from_f32(x)).collect()
}
pub(crate) fn q_tensor(t: &folo_core::Tensor) -> folo_core::Tensor {
    t.to_dtype(folo_core::DType::F16).unwrap().to_dtype(folo_core::DType::F32).unwrap()
}
pub(crate) fn on_dev(t: folo_core::Tensor, dev: folo_core::Device) -> folo_core::Tensor {
    t.to_device(dev).unwrap()
}
pub(crate) fn on16(t: folo_core::Tensor, dev: folo_core::Device) -> folo_core::Tensor {
    on_dev(t, dev).to_dtype(folo_core::DType::F16).unwrap()
}
pub(crate) fn f32_v(t: &folo_core::Tensor) -> Vec<f32> {
    t.to_dtype(folo_core::DType::F32).unwrap().to_vec::<f32>().unwrap()
}
/// Bits of a tensor widened to `F32`, so equal vectors mean bit-equal values.
pub(crate) fn f32_bits(t: &folo_core::Tensor) -> Vec<u32> {
    f32_v(t).into_iter().map(f32::to_bits).collect()
}
/// Allocate a raw GPU buffer sized for `elems` values of `dt`.
pub(crate) fn alloc_dt(ctx: &GpuContext, elems: usize, dt: DType) -> GpuBuffer {
    ctx.alloc(dt.bytes(elems)).unwrap()
}
/// Allocate a raw GPU buffer sized for `elems` `F32` values.
pub(crate) fn alloc_f32(ctx: &GpuContext, elems: usize) -> GpuBuffer {
    alloc_dt(ctx, elems, DType::F32)
}
/// Draw `n` uniform random `f32` values in `[lo, hi)`.
pub(crate) fn unif_vec(rng: &mut folo_core::rng::Rng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.uniform(lo, hi)).collect()
}
pub(crate) fn sq(k: usize, s: usize, p: usize) -> Window2d {
    Window2d::square(k, s, p)
}
pub(crate) fn win(k: (usize, usize), s: (usize, usize), p: (usize, usize), d: (usize, usize)) -> Window2d {
    Window2d { kernel: k, stride: s, padding: p, dilation: d }
}
pub(crate) type ConvSpec = (usize, usize, usize, usize, usize, usize, Window2d);
pub(crate) fn conv_desc(c: ConvSpec, act: UnaryOp, dtype: DType) -> Conv2dDesc {
    let (n, c_in, h, w, c_out, groups, win) = c;
    Conv2dDesc { n, c_in, h, w, c_out, groups, win, act, dtype }
}
pub(crate) fn draw(rng: &mut Rng, n: usize, s: f32, dt: DType) -> Vec<f32> {
    let v = rng.vec(n, -s, s);
    if dt == DType::F16 { f16_round(&v) } else { v }
}
pub(crate) fn empty(ctx: &GpuContext, n: usize, dt: DType) -> GpuTensor {
    GpuTensor::empty(ctx, &[n], dt).unwrap()
}
pub(crate) fn zeros(ctx: &GpuContext, n: usize, dt: DType) -> GpuTensor {
    GpuTensor::zeros(ctx, &[n], dt).unwrap()
}
pub(crate) fn tensor(ctx: &GpuContext, v: &[f32], s: &[usize]) -> GpuTensor {
    GpuTensor::from_slice(ctx, v, s).unwrap()
}
pub(crate) fn raw_buf(dev: &wgpu::Device, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
}
pub(crate) fn upload_tensor(ctx: &GpuContext, v: &[f32], dt: DType) -> GpuTensor {
    if dt == DType::F32 {
        tensor(ctx, v, &[v.len()])
    } else {
        GpuTensor::from_f16(ctx, &to_f16(v), &[v.len()]).unwrap()
    }
}
pub(crate) fn upload_pod<T: bytemuck::Pod>(ctx: &GpuContext, v: &[T]) -> GpuBuffer {
    ctx.upload(bytemuck::cast_slice(v)).unwrap()
}
pub(crate) fn read_pod<T: bytemuck::Pod>(ctx: &GpuContext, buf: &wgpu::Buffer, len: usize) -> Vec<T> {
    bytemuck::pod_collect_to_vec(&ctx.read(buf, 0, (len * std::mem::size_of::<T>()) as u64).unwrap())
}
pub(crate) fn upload_dtype(ctx: &GpuContext, v: &[f32], dt: DType) -> GpuBuffer {
    if dt == DType::F32 {
        return upload_pod(ctx, v);
    }
    let bits: Vec<u16> = v.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
    upload_pod(ctx, &bits)
}
pub(crate) fn read_dtype(ctx: &GpuContext, buf: &wgpu::Buffer, elems: usize, dt: DType) -> Vec<f32> {
    if dt == DType::F32 {
        return read_pod(ctx, buf, elems);
    }
    read_pod::<u16>(ctx, buf, elems).into_iter().map(|b| half::f16::from_bits(b).to_f32()).collect()
}
pub(crate) fn f16_dtypes(ctx: &GpuContext) -> &'static [DType] {
    if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] }
}
pub(crate) fn trace_with<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, Vec<&'static str>) {
    ctx.trace_begin();
    let r = f();
    (r, ctx.trace_end().into_iter().map(|o| o.name).collect())
}
pub(crate) fn trace_names(ctx: &GpuContext, f: impl FnOnce()) -> Vec<&'static str> {
    trace_with(ctx, f).1
}

/// Observe the tile that the portable kernel actually dispatched.
#[track_caller]
pub(crate) fn traced_gemm_tile(ctx: &GpuContext, name: &str, run: impl FnOnce()) -> (u32, u32, u32) {
    ctx.trace_begin();
    run();
    let ops = ctx.trace_end();
    let mut found = ops.iter().filter(|op| op.name == name);
    let op = found.next().expect("expected one portable product");
    assert!(found.next().is_none(), "multiple {name} dispatches");
    let dim =
        |key: &str| op.spec.split_whitespace().find_map(|p| p.strip_prefix(key)).unwrap().parse().unwrap();
    (dim("BM="), dim("BN="), dim("BK="))
}

#[track_caller]
pub(crate) fn traced_splits<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> usize {
    ctx.trace_begin();
    let _ = f();
    let ops = ctx.trace_end();
    let splits: Vec<usize> = ops
        .iter()
        .filter(|o| o.name.starts_with("conv_split_finish"))
        .map(|o| o.spec.split(' ').find_map(|p| p.strip_prefix("S=")).unwrap().parse().unwrap())
        .collect();
    assert!(splits.len() <= 1, "one conv, several split-K finish passes: {splits:?}");
    splits.first().copied().unwrap_or(1)
}

/// Asserts that `r` returned [`GpuError::DeviceLost`].
#[track_caller]
pub(crate) fn assert_lost<T>(r: crate::Result<T>) {
    assert!(matches!(r, Err(GpuError::DeviceLost(_))));
}

/// Asserts two `f32` slices match bit-for-bit (treating any pair of NaNs as equal).
#[track_caller]
pub(crate) fn assert_bits_eq(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())));
}

#[track_caller]
pub(crate) fn assert_registered(ctx: &GpuContext) {
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
