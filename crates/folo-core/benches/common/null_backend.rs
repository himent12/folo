//! A device backend without kernels: every op checks nothing, computes nothing and returns a buffer of the right
//! length. What is left of a training step on it is the host cost of recording, walking and freeing the graph.
//!
//! The backend counts the logical bytes its live buffers would hold, so a bench can report the peak a real device
//! would see. [`CountingAlloc`] counts host heap allocations.
#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout as MemLayout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use folo_core::backend::{
    Backend, BinaryOp, Conv2dParams, FlashAttnParams, Pool2dParams, ReduceOp, RunningUpdate, UnaryOp, View,
    register_backend,
};
use folo_core::{CpuStorage, DType, Device, DeviceStorage, Layout, Result, Shape, Storage, Tensor};

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

/// The system allocator, counting allocations while [`count_allocs`] runs.
pub struct CountingAlloc;

// SAFETY: every call goes to `System` unchanged; the counters do not touch the returned memory.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, l: MemLayout) -> *mut u8 {
        if COUNTING.load(Relaxed) {
            ALLOCS.fetch_add(1, Relaxed);
            ALLOC_BYTES.fetch_add(l.size() as u64, Relaxed);
        }
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: MemLayout) {
        // SAFETY: `p` came from `System.alloc` above with the same layout.
        unsafe { System.dealloc(p, l) }
    }
}

/// `(allocations, bytes)` made while `f` runs.
pub fn count_allocs(f: impl FnOnce()) -> (u64, u64) {
    let (a, b) = (ALLOCS.load(Relaxed), ALLOC_BYTES.load(Relaxed));
    COUNTING.store(true, Relaxed);
    f();
    COUNTING.store(false, Relaxed);
    (ALLOCS.load(Relaxed) - a, ALLOC_BYTES.load(Relaxed) - b)
}

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Peak logical device bytes held while `f` runs, above what was live before.
pub fn peak_device_bytes(f: impl FnOnce()) -> usize {
    let base = LIVE.load(Relaxed);
    PEAK.store(base, Relaxed);
    f();
    PEAK.load(Relaxed) - base
}

struct NullBuf(usize);
impl Drop for NullBuf {
    fn drop(&mut self) {
        LIVE.fetch_sub(self.0, Relaxed);
    }
}

fn buf(device: Device, dt: DType, len: usize) -> Storage {
    let bytes = len * dt.size_in_bytes();
    PEAK.fetch_max(LIVE.fetch_add(bytes, Relaxed) + bytes, Relaxed);
    Storage::Device(DeviceStorage::new(device, dt, len, NullBuf(bytes)))
}

fn like(v: View<'_>, len: usize) -> Storage {
    buf(v.storage.device(), v.storage.dtype(), len)
}

fn same(v: View<'_>) -> Storage {
    like(v, v.shape().numel())
}

fn f32_of(v: View<'_>, len: usize) -> Storage {
    buf(v.storage.device(), DType::F32, len)
}

fn matmul_len(a: View<'_>, b: View<'_>) -> usize {
    let (d, r) = (a.shape().dims(), a.shape().rank());
    d[..r - 1].iter().product::<usize>() * b.shape().dims()[r - 1]
}

struct NullBackend;

#[rustfmt::skip]
impl Backend for NullBackend {
    fn name(&self) -> &'static str { "null" }
    fn computes_f16(&self) -> bool { true }
    fn full(&self, d: Device, dt: DType, len: usize, _v: f64) -> Result<Storage> { Ok(buf(d, dt, len)) }
    fn upload(&self, d: Device, data: &CpuStorage) -> Result<Storage> { Ok(buf(d, data.dtype(), data.len())) }
    fn download(&self, s: View<'_>) -> Result<CpuStorage> { Ok(CpuStorage::full(s.storage.dtype(), s.shape().numel(), 0.0)) }
    fn copy_strided(&self, s: View<'_>) -> Result<Storage> { Ok(same(s)) }
    fn copy_into(&self, _dst: &mut Storage, _l: &Layout, _s: View<'_>) -> Result<()> { Ok(()) }
    fn cast(&self, s: View<'_>, dt: DType) -> Result<Storage> { Ok(buf(s.storage.device(), dt, s.shape().numel())) }
    fn unary(&self, _op: UnaryOp, x: View<'_>) -> Result<Storage> { Ok(same(x)) }
    fn unary_backward(&self, _op: UnaryOp, x: View<'_>, _g: View<'_>) -> Result<Storage> { Ok(same(x)) }
    fn binary(&self, _op: BinaryOp, a: View<'_>, _b: View<'_>) -> Result<Storage> { Ok(same(a)) }
    fn where_cond(&self, _c: View<'_>, a: View<'_>, _b: View<'_>) -> Result<Storage> { Ok(same(a)) }
    fn gather(&self, x: View<'_>, _dim: usize, idx: View<'_>) -> Result<Storage> { Ok(like(x, idx.shape().numel())) }
    fn gather_backward(&self, g: View<'_>, _dim: usize, _idx: View<'_>, s: &Shape) -> Result<Storage> { Ok(like(g, s.numel())) }
    fn softmax(&self, x: View<'_>, _dim: usize, _log: bool) -> Result<Storage> { Ok(same(x)) }
    fn softmax_backward(&self, y: View<'_>, _g: View<'_>, _dim: usize, _log: bool) -> Result<Storage> { Ok(same(y)) }
    fn reduce(&self, _op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage> { Ok(like(x, x.shape().numel() / x.shape()[dim].max(1))) }
    fn reduce_as(&self, _op: ReduceOp, x: View<'_>, dim: usize, out: DType) -> Result<Storage> { Ok(buf(x.storage.device(), out, x.shape().numel() / x.shape()[dim].max(1))) }
    fn matmul(&self, a: View<'_>, b: View<'_>) -> Result<Storage> { Ok(like(a, matmul_len(a, b))) }
    fn matmul_as(&self, a: View<'_>, b: View<'_>, _alpha: f32, out: DType) -> Result<Storage> { Ok(buf(a.storage.device(), out, matmul_len(a, b))) }
    fn layer_norm(&self, x: View<'_>, _w: Option<View<'_>>, _b: Option<View<'_>>, _eps: f32) -> Result<(Storage, Storage, Storage)> {
        let outer = x.shape().numel() / x.shape().dims()[x.shape().rank() - 1];
        Ok((same(x), f32_of(x, outer), f32_of(x, outer)))
    }
    fn layer_norm_backward(&self, x: View<'_>, _g: View<'_>, _w: Option<View<'_>>, _m: View<'_>, _r: View<'_>, nw: bool, nb: bool) -> Result<(Storage, Option<Storage>, Option<Storage>)> {
        let d = x.shape().dims()[x.shape().rank() - 1];
        Ok((same(x), nw.then(|| like(x, d)), nb.then(|| like(x, d))))
    }
    fn flash_attn(&self, q: View<'_>, _k: View<'_>, _v: View<'_>, p: &FlashAttnParams) -> Result<(Storage, Option<Storage>)> {
        let d = q.shape().dims();
        Ok((same(q), p.save_lse.then(|| f32_of(q, d[0] * d[1] * d[2]))))
    }
    fn flash_attn_backward(&self, q: View<'_>, k: View<'_>, v: View<'_>, _o: View<'_>, _g: View<'_>, _l: View<'_>, _p: &FlashAttnParams, need: [bool; 3]) -> Result<[Option<Storage>; 3]> {
        Ok([need[0].then(|| same(q)), need[1].then(|| same(k)), need[2].then(|| same(v))])
    }
    fn conv2d(&self, x: View<'_>, w: View<'_>, _b: Option<View<'_>>, p: &Conv2dParams) -> Result<Storage> {
        let (d, k) = (x.shape().dims(), w.shape().dims());
        let [oh, ow] = p.output_hw(d[2], d[3], k[2], k[3]).expect("conv geometry");
        Ok(like(x, d[0] * k[0] * oh * ow))
    }
    fn conv2d_backward_input(&self, g: View<'_>, _w: View<'_>, s: &Shape, _p: &Conv2dParams) -> Result<Storage> { Ok(like(g, s.numel())) }
    fn conv2d_backward_weight(&self, x: View<'_>, _g: View<'_>, s: &Shape, _p: &Conv2dParams) -> Result<Storage> { Ok(like(x, s.numel())) }
    fn conv2d_backward_weight_as(&self, x: View<'_>, _g: View<'_>, s: &Shape, _p: &Conv2dParams, out: DType) -> Result<Storage> { Ok(buf(x.storage.device(), out, s.numel())) }
    fn batch_norm_act(&self, x: View<'_>, _w: View<'_>, _b: View<'_>, _eps: f32, _a: Option<UnaryOp>, _r: Option<RunningUpdate<'_>>) -> Result<(Storage, Storage, Storage)> {
        let c = x.shape()[1];
        Ok((same(x), f32_of(x, c), f32_of(x, c)))
    }
    fn batch_norm_act_backward(&self, x: View<'_>, _g: View<'_>, _w: View<'_>, _b: View<'_>, _m: View<'_>, _i: View<'_>, _a: Option<UnaryOp>) -> Result<(Storage, Storage, Storage)> {
        let c = x.shape()[1];
        Ok((same(x), f32_of(x, c), f32_of(x, c)))
    }
    fn upsample_nearest2d(&self, x: View<'_>, s: [usize; 2]) -> Result<Storage> { Ok(like(x, x.shape().numel() * s[0] * s[1])) }
    fn upsample_nearest2d_backward(&self, g: View<'_>, s: [usize; 2]) -> Result<Storage> { Ok(like(g, g.shape().numel() / (s[0] * s[1]))) }
    fn max_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<(Storage, Storage)> {
        let d = x.shape().dims();
        let [oh, ow] = p.output_hw(d[2], d[3]).expect("pool geometry");
        let n = d[0] * d[1] * oh * ow;
        Ok((like(x, n), buf(x.storage.device(), DType::I64, n)))
    }
    fn max_pool2d_backward(&self, g: View<'_>, _i: View<'_>, s: &Shape, _p: &Pool2dParams) -> Result<Storage> { Ok(like(g, s.numel())) }
}

/// The null device, registered on first use.
pub fn null_device() -> Device {
    static DEV: OnceLock<Device> = OnceLock::new();
    *DEV.get_or_init(|| {
        let dev = Device::Gpu(0);
        register_backend(dev, Arc::new(NullBackend)).expect("register null backend");
        dev
    })
}

/// A trainable `F32` leaf of `shape` on the null device.
pub fn leaf(shape: &[usize]) -> Tensor {
    Tensor::zeros_with(shape, DType::F32, null_device()).expect("leaf").requires_grad_()
}

/// A constant `F32` tensor of `shape` on the null device.
pub fn input(shape: &[usize]) -> Tensor {
    Tensor::zeros_with(shape, DType::F32, null_device()).expect("input")
}

/// Command line `[name filter] [--steps N]`: `N` timed steps per case instead of a time budget, for `perf stat`.
pub fn args() -> (Option<String>, Option<usize>) {
    let (mut filter, mut steps, mut args) = (None, None, std::env::args().skip(1));
    while let Some(a) = args.next() {
        match a.as_str() {
            // The report needs at least one timed step.
            "--steps" => steps = args.next().and_then(|n| n.parse().ok()).map(|n: usize| n.max(1)),
            a if a.starts_with("--") => {}
            _ => filter = Some(a),
        }
    }
    (filter, steps)
}
