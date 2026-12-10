//! Autograd memory soundness, dead-capture stripping, and progressive `backward_consuming` tests.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use folo_core::backend::{
    Backend, BinaryOp, Conv2dParams, Pool2dParams, ReduceOp, UnaryOp, View, backend, register_backend,
};
use folo_core::rng::Rng;
use folo_core::{
    CpuStorage, DType, Device, DeviceStorage, Error, Layout, Result, Shape, Storage, Tensor, autocast,
    with_no_grad,
};

#[derive(Default)]
struct LiveStats {
    live_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
}

impl LiveStats {
    fn alloc(&self, bytes: usize) {
        let cur = self.live_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak_bytes.fetch_max(cur, Ordering::Relaxed);
    }
    fn free(&self, bytes: usize) {
        self.live_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }
    fn live(&self) -> usize {
        self.live_bytes.load(Ordering::Relaxed)
    }
    fn peak(&self) -> usize {
        self.peak_bytes.load(Ordering::Relaxed)
    }
    fn reset_peak(&self) {
        self.peak_bytes.store(self.live(), Ordering::Relaxed);
    }
}

struct TrackedBuf {
    data: CpuStorage,
    bytes: usize,
    stats: Arc<LiveStats>,
}

impl Drop for TrackedBuf {
    fn drop(&mut self) {
        self.stats.free(self.bytes);
    }
}

struct TrackingBackend {
    dev: Device,
    f16_compute: bool,
    stats: Arc<LiveStats>,
}

impl TrackingBackend {
    fn new(dev: Device, f16_compute: bool) -> (Arc<Self>, Arc<LiveStats>) {
        let stats = Arc::new(LiveStats::default());
        (Arc::new(Self { dev, f16_compute, stats: stats.clone() }), stats)
    }
    fn cpu(&self) -> Arc<dyn Backend> {
        backend(Device::Cpu).expect("cpu backend")
    }
    fn wrap(&self, s: Storage) -> Storage {
        let Storage::Cpu(c) = s else { unreachable!("cpu backend returned non-cpu storage") };
        let (dt, len) = (c.dtype(), c.len());
        let bytes = len * dt.size_in_bytes();
        self.stats.alloc(bytes);
        Storage::Device(DeviceStorage::new(
            self.dev,
            dt,
            len,
            TrackedBuf { data: c, bytes, stats: self.stats.clone() },
        ))
    }
    fn unwrap(&self, s: &Storage) -> Storage {
        match s {
            Storage::Device(d) => {
                Storage::Cpu(d.downcast_ref::<TrackedBuf>().expect("tracked buf").data.clone())
            }
            Storage::Cpu(c) => Storage::Cpu(c.clone()),
        }
    }
    fn run(
        &self,
        out_dt: DType,
        views: &[View<'_>],
        f: impl FnOnce(&dyn Backend, &[View<'_>]) -> Result<Storage>,
    ) -> Result<Storage> {
        let cpu = self.cpu();
        let (mut storages, mut layouts) = (Vec::with_capacity(views.len()), Vec::with_capacity(views.len()));
        for v in views {
            let s = self.unwrap(v.storage);
            if self.f16_compute && s.dtype() == DType::F16 {
                storages.push(cpu.cast(View::new(&s, v.layout), DType::F32)?);
                layouts.push(Layout::contiguous(v.shape().clone()));
            } else {
                layouts.push(v.layout.clone());
                storages.push(s);
            }
        }
        let cpu_views: Vec<View<'_>> = storages.iter().zip(&layouts).map(|(s, l)| View::new(s, l)).collect();
        let res = f(cpu.as_ref(), &cpu_views)?;
        if res.dtype() == out_dt {
            Ok(self.wrap(res))
        } else {
            let l = Layout::contiguous(Shape::new(&[res.len()]));
            Ok(self.wrap(cpu.cast(View::new(&res, &l), out_dt)?))
        }
    }
}

macro_rules! track_methods {
    ($(fn $m:ident(&$self:ident $(, $a:ident : $t:ty)*) -> $r:ty { $($body:tt)* })*) => {
        $(fn $m(&$self $(, $a: $t)*) -> $r { $($body)* })*
    };
}

impl Backend for TrackingBackend {
    track_methods! {
        fn name(&self) -> &'static str { "tracking" }
        fn computes_f16(&self) -> bool { self.f16_compute }
        fn full(&self, _d: Device, dt: DType, len: usize, v: f64) -> Result<Storage> { Ok(self.wrap(self.cpu().full(Device::Cpu, dt, len, v)?)) }
        fn upload(&self, _d: Device, data: &CpuStorage) -> Result<Storage> { Ok(self.wrap(Storage::Cpu(data.clone()))) }
        fn download(&self, src: View<'_>) -> Result<CpuStorage> { let s = self.unwrap(src.storage); self.cpu().download(View::new(&s, src.layout)) }
        fn copy_strided(&self, src: View<'_>) -> Result<Storage> { let s = self.unwrap(src.storage); Ok(self.wrap(self.cpu().copy_strided(View::new(&s, src.layout))?)) }
        fn copy_into(&self, dst: &mut Storage, dl: &Layout, src: View<'_>) -> Result<()> {
            let (mut d, s) = (self.unwrap(dst), self.unwrap(src.storage));
            self.cpu().copy_into(&mut d, dl, View::new(&s, src.layout))?;
            *dst = self.wrap(d);
            Ok(())
        }
        fn cast(&self, src: View<'_>, dtype: DType) -> Result<Storage> { let s = self.unwrap(src.storage); Ok(self.wrap(self.cpu().cast(View::new(&s, src.layout), dtype)?)) }
        fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> { self.run(x.storage.dtype(), &[x], |c, v| c.unary(op, v[0])) }
        fn unary_backward(&self, op: UnaryOp, x: View<'_>, g: View<'_>) -> Result<Storage> { self.run(x.storage.dtype(), &[x, g], |c, v| c.unary_backward(op, v[0], v[1])) }
        fn binary(&self, op: BinaryOp, a: View<'_>, b: View<'_>) -> Result<Storage> { self.run(a.storage.dtype(), &[a, b], |c, v| c.binary(op, v[0], v[1])) }
        fn where_cond(&self, cond: View<'_>, a: View<'_>, b: View<'_>) -> Result<Storage> { self.run(a.storage.dtype(), &[cond, a, b], |c, v| c.where_cond(v[0], v[1], v[2])) }
        fn reduce(&self, op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage> {
            let dt = if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) { DType::I64 } else { x.storage.dtype() };
            self.run(dt, &[x], |c, v| c.reduce(op, v[0], dim))
        }
        fn softmax(&self, x: View<'_>, dim: usize, log: bool) -> Result<Storage> { self.run(x.storage.dtype(), &[x], |c, v| c.softmax(v[0], dim, log)) }
        fn softmax_backward(&self, y: View<'_>, g: View<'_>, dim: usize, log: bool) -> Result<Storage> { self.run(y.storage.dtype(), &[y, g], |c, v| c.softmax_backward(v[0], v[1], dim, log)) }
        fn matmul(&self, a: View<'_>, b: View<'_>) -> Result<Storage> { self.run(a.storage.dtype(), &[a, b], |c, v| c.matmul(v[0], v[1])) }
        fn conv2d(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams) -> Result<Storage> {
            let mut vs = vec![x, w];
            if let Some(b) = bias { vs.push(b); }
            self.run(x.storage.dtype(), &vs, |c, v| c.conv2d(v[0], v[1], (v.len() == 3).then(|| v[2]), p))
        }
        fn conv2d_backward_input(&self, g: View<'_>, w: View<'_>, s: &Shape, p: &Conv2dParams) -> Result<Storage> { self.run(g.storage.dtype(), &[g, w], |c, v| c.conv2d_backward_input(v[0], v[1], s, p)) }
        fn conv2d_backward_weight(&self, x: View<'_>, g: View<'_>, s: &Shape, p: &Conv2dParams) -> Result<Storage> { self.run(x.storage.dtype(), &[x, g], |c, v| c.conv2d_backward_weight(v[0], v[1], s, p)) }
        fn max_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<(Storage, Storage)> {
            let s = self.unwrap(x.storage);
            let (v, i) = self.cpu().max_pool2d(View::new(&s, x.layout), p)?;
            Ok((self.wrap(v), self.wrap(i)))
        }
        fn max_pool2d_backward(&self, g: View<'_>, idx: View<'_>, s: &Shape, p: &Pool2dParams) -> Result<Storage> {
            let (gs, is) = (self.unwrap(g.storage), self.unwrap(idx.storage));
            Ok(self.wrap(self.cpu().max_pool2d_backward(View::new(&gs, g.layout), View::new(&is, idx.layout), s, p)?))
        }
        fn avg_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<Storage> { self.run(x.storage.dtype(), &[x], |c, v| c.avg_pool2d(v[0], p)) }
        fn avg_pool2d_backward(&self, g: View<'_>, s: &Shape, p: &Pool2dParams) -> Result<Storage> { self.run(g.storage.dtype(), &[g], |c, v| c.avg_pool2d_backward(v[0], s, p)) }
        fn adaptive_avg_pool2d(&self, x: View<'_>, hw: [usize; 2]) -> Result<Storage> { self.run(x.storage.dtype(), &[x], |c, v| c.adaptive_avg_pool2d(v[0], hw)) }
        fn adaptive_avg_pool2d_backward(&self, g: View<'_>, s: &Shape) -> Result<Storage> { self.run(g.storage.dtype(), &[g], |c, v| c.adaptive_avg_pool2d_backward(v[0], s)) }
        fn upsample_nearest2d(&self, x: View<'_>, sc: [usize; 2]) -> Result<Storage> { self.run(x.storage.dtype(), &[x], |c, v| c.upsample_nearest2d(v[0], sc)) }
        fn upsample_nearest2d_backward(&self, g: View<'_>, sc: [usize; 2]) -> Result<Storage> { self.run(g.storage.dtype(), &[g], |c, v| c.upsample_nearest2d_backward(v[0], sc)) }
    }
}

type UnaryCase = (&'static str, fn(&Tensor) -> Result<Tensor>);

fn bits(t: &Tensor) -> Result<Vec<u32>> {
    Ok(t.to_vec::<f32>()?.into_iter().map(f32::to_bits).collect())
}

fn assert_bit_exact(name: &str, a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()), "{name}: meta mismatch");
    let (av, bv) = (a.to_vec::<f32>()?, b.to_vec::<f32>()?);
    let max_diff = av.iter().zip(&bv).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
    assert_eq!(max_diff, 0.0, "{name}: max_abs_diff = {max_diff}");
    assert_eq!(bits(a)?, bits(b)?, "{name}: bitwise mismatch");
    Ok(())
}

#[test]
fn storage_free_ops_do_not_retain_input_storage() -> Result<()> {
    let mut rng = Rng::seed(1001);
    let leaf = Tensor::randn([2, 4, 4, 4], 0.0, 1.0, &mut rng).requires_grad_();
    let other = Tensor::randn([2, 4, 4, 4], 0.0, 1.0, &mut rng).requires_grad_();
    let frozen = Tensor::randn([2, 4, 4, 4], 0.0, 1.0, &mut rng);
    let make_act = || -> Result<Tensor> {
        let h = leaf.add_scalar(0.25)?;
        assert_eq!(h.storage_ref_count(), 1);
        Ok(h)
    };

    // Binary Add / Sub retain neither operand.
    let (a, b) = (make_act()?, other.add_scalar(0.5)?);
    let (y_add, y_sub) = (a.add(&b)?, a.sub(&b)?);
    assert_eq!((a.storage_ref_count(), b.storage_ref_count()), (1, 1));
    assert!(y_add.sum_all()?.backward().is_ok() && y_sub.sum_all()?.backward().is_ok());

    // Storage-free unary ops retain zero references to their input storage.
    let unary_ops: [UnaryCase; 10] = [
        ("neg", Tensor::neg),
        ("add_scalar", |t| t.add_scalar(3.0)),
        ("mul_scalar", |t| t.mul_scalar(2.5)),
        ("div_scalar", |t| t.div_scalar(2.0)),
        ("rsub_scalar", |t| t.rsub_scalar(1.0)),
        ("floor", Tensor::floor),
        ("ceil", Tensor::ceil),
        ("round", Tensor::round),
        ("sign", Tensor::sign),
        ("powf(0)", |t| t.powf(0.0)),
    ];
    for (label, f) in unary_ops {
        let h = make_act()?;
        let y = f(&h)?;
        assert_eq!(h.storage_ref_count(), 1, "{label} retained input storage");
        assert!(y.sum_all()?.backward().is_ok(), "{label} backward failed");
    }

    // Copy, view, reduction, pooling, upsampling, softmax, and indexing ops.
    let (a, b) = (make_act()?, other.add_scalar(0.1)?);
    let y_cat = Tensor::cat(&[&a, &b], 1)?;
    let y_pad = a.pad(&[(1, 1), (1, 1)], 0.0)?;
    let y_sum = a.sum([1, 2], false)?;
    let y_mean = a.mean([1, 2], false)?;
    let y_rsum = a.reduce_sum_as([2, 3], true, DType::F32)?;
    let y_up = a.upsample_nearest2d(2)?;
    let y_avg = a.avg_pool2d(2, 2, 0)?;
    let y_aavg = a.adaptive_avg_pool2d([2, 2])?;
    let y_max = a.max_pool2d(2, 2, 0)?;
    let y_sm = a.softmax(-1)?;
    let y_lsm = a.log_softmax(-1)?;
    let nc = a.transpose(1, 2)?;
    let (y_contig, y_nc_reshape) = (nc.contiguous()?, nc.reshape([-1])?);
    drop(nc);
    let loss_views = a
        .reshape([2, 64])?
        .transpose(0, 1)?
        .permute([1, 0])?
        .narrow(1, 0, 32)?
        .broadcast_to([3, 2, 32])?
        .sum_all()?;
    let idx = Tensor::from_slice(&[0i64, 2, 1], [3])?;
    let y_isel = a.index_select(1, &idx)?;
    let y_iadd = a.index_add(1, &idx, &Tensor::zeros([2, 3, 4, 4]))?;
    let (y_topk, _) = a.topk(2, true)?;
    let y_where = frozen.gt_scalar(0.0)?.where_cond(&a, &b)?;
    assert_eq!((a.storage_ref_count(), b.storage_ref_count()), (1, 1));
    assert!(y_sm.storage_ref_count() >= 2 && y_lsm.storage_ref_count() >= 2);
    for t in [
        y_cat,
        y_pad,
        y_sum,
        y_mean,
        y_rsum,
        y_up,
        y_avg,
        y_aavg,
        y_max,
        y_sm,
        y_lsm,
        y_contig,
        y_nc_reshape,
        y_isel,
        y_iadd,
        y_topk,
        y_where,
    ] {
        assert!(t.sum_all()?.backward().is_ok());
    }
    assert!(loss_views.backward().is_ok());

    // Asymmetric requires_grad: Mul / Div / MatMul / Conv2d save ONLY operands read in backward.
    let a = make_act()?;
    let y_mul = a.mul(&frozen)?;
    assert_eq!(a.storage_ref_count(), 1, "mul(grad, frozen) must not retain lhs");
    assert!(frozen.storage_ref_count() >= 2);
    assert!(y_mul.sum_all()?.backward().is_ok());
    drop(y_mul);
    assert_eq!(frozen.storage_ref_count(), 1);

    let y_mul_r = frozen.mul(&a)?;
    assert_eq!(a.storage_ref_count(), 1, "mul(frozen, grad) must not retain rhs");
    assert!(y_mul_r.sum_all()?.backward().is_ok());

    let y_div = a.div(&frozen.abs()?.add_scalar(0.5)?)?;
    assert_eq!(a.storage_ref_count(), 1, "div(grad, frozen) must not retain numerator");
    assert!(y_div.sum_all()?.backward().is_ok());

    let x2_act = Tensor::randn([4, 8], 0.0, 1.0, &mut rng).requires_grad_().add_scalar(0.1)?;
    let w_frozen = Tensor::randn([8, 6], 0.0, 1.0, &mut rng);
    let y_mm = x2_act.matmul(&w_frozen)?;
    assert_eq!(x2_act.storage_ref_count(), 1, "matmul(grad, frozen_w) must not retain lhs");
    assert!(y_mm.sum_all()?.backward().is_ok());

    let w_grad = Tensor::randn([8, 6], 0.0, 1.0, &mut rng).requires_grad_();
    let y_mm2 = Tensor::randn([4, 8], 0.0, 1.0, &mut rng).matmul(&w_grad)?;
    assert_eq!(w_grad.storage_ref_count(), 1, "matmul(frozen_x, grad_w) must not retain rhs");
    assert!(y_mm2.sum_all()?.backward().is_ok());

    let y_mm0 = x2_act.matmul_scaled_as(&w_grad, 0.0, DType::F32)?;
    assert_eq!((x2_act.storage_ref_count(), w_grad.storage_ref_count()), (1, 1));
    assert!(y_mm0.sum_all()?.backward().is_ok());

    let cw_frozen = Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng);
    let cb_grad = Tensor::zeros([4]).requires_grad_();
    let y_conv = a.conv2d(&cw_frozen, Some(&cb_grad), 1, 1, 1, 1)?;
    assert_eq!((a.storage_ref_count(), cb_grad.storage_ref_count()), (1, 1));
    assert!(y_conv.sum_all()?.backward().is_ok());

    // F16-capable backend: `to_dtype(F16)` and autocast `matmul` / `conv2d` never pin F32 activations.
    let dev = Device::Gpu(55);
    let (be, _) = TrackingBackend::new(dev, true);
    let _ = register_backend(dev, be);
    let x = Tensor::randn([2, 8], 0.0, 1.0, &mut rng).to_device(dev)?.detach().requires_grad_();
    let w = Tensor::randn([8, 6], 0.0, 0.2, &mut rng).to_device(dev)?.detach().requires_grad_();
    let h = x.add_scalar(0.1)?;
    let h16 = h.to_dtype(DType::F16)?;
    assert_eq!(h.storage_ref_count(), 1, "to_dtype(F16) must not retain F32 input");
    assert!(h16.to_dtype(DType::F32)?.sum_all()?.backward().is_ok());

    let _ac = autocast();
    let y_mm = h.matmul(&w)?;
    assert_eq!(h.storage_ref_count(), 1, "autocast matmul must not retain F32 activation");
    assert!(y_mm.to_dtype(DType::F32)?.sum_all()?.backward().is_ok());

    let cx = Tensor::randn([1, 4, 4, 4], 0.0, 1.0, &mut rng).to_device(dev)?.detach().requires_grad_();
    let cw = Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng).to_device(dev)?.detach().requires_grad_();
    let ch = cx.add_scalar(0.1)?;
    let y_cv = ch.conv2d(&cw, None, 1, 1, 1, 1)?;
    assert_eq!(ch.storage_ref_count(), 1, "autocast conv2d must not retain F32 activation");
    assert!(y_cv.to_dtype(DType::F32)?.sum_all()?.backward().is_ok());
    Ok(())
}

#[test]
fn modified_in_place_remains_sound_for_all_saved_ops() -> Result<()> {
    let expect_mod = |label: &str, r: Result<folo_core::Grads>| {
        assert!(
            matches!(r, Err(Error::ModifiedInPlace { .. })),
            "{label}: expected ModifiedInPlace, got {r:?}"
        );
    };
    let mut rng = Rng::seed(1002);

    let (a, b) = (
        Tensor::randn([4], 1.0, 0.5, &mut rng).requires_grad_(),
        Tensor::randn([4], 1.0, 0.5, &mut rng).requires_grad_(),
    );
    let y = a.mul(&b)?.sum_all()?;
    with_no_grad(|| b.fill_assign(9.0))?;
    expect_mod("mul backward", y.backward());
    expect_mod("mul backward_consuming", y.backward_consuming());

    let (a, c) = (Tensor::randn([4], 1.0, 0.5, &mut rng).requires_grad_(), Tensor::full([4], 2.0));
    let y = a.mul(&c)?.sum_all()?;
    with_no_grad(|| c.fill_assign(5.0))?;
    expect_mod("mul frozen rhs", y.backward());

    let (a, b) = (Tensor::full([4], 2.0).requires_grad_(), Tensor::full([4], 3.0).requires_grad_());
    let y = a.div(&b)?.sum_all()?;
    with_no_grad(|| a.fill_assign(5.0))?;
    expect_mod("div lhs mutated", y.backward());
    let (a2, b2) = (Tensor::full([4], 2.0).requires_grad_(), Tensor::full([4], 3.0));
    let y2 = a2.div(&b2)?.sum_all()?;
    with_no_grad(|| b2.fill_assign(4.0))?;
    expect_mod("div rhs mutated", y2.backward());

    let nonlinear: [UnaryCase; 6] = [
        ("silu", Tensor::silu),
        ("gelu", Tensor::gelu),
        ("relu", Tensor::relu),
        ("square", Tensor::square),
        ("exp", Tensor::exp),
        ("tanh", Tensor::tanh),
    ];
    for (label, f) in nonlinear {
        let x = Tensor::randn([4], 0.5, 0.5, &mut rng).requires_grad_();
        let loss = f(&x)?.sum_all()?;
        with_no_grad(|| x.fill_assign(7.0))?;
        expect_mod(label, loss.backward());
    }

    // Softmax / log_softmax check output `y`, not input `x`.
    let x = Tensor::randn([2, 4], 0.0, 1.0, &mut rng).requires_grad_();
    let s = x.softmax(-1)?;
    let loss_s = s.mul(&Tensor::ones([2, 4]))?.sum_all()?;
    with_no_grad(|| x.fill_assign(3.0))?;
    assert!(loss_s.backward().is_ok());
    with_no_grad(|| s.detach().fill_assign(0.0))?;
    expect_mod("softmax output", loss_s.backward());

    let ls = Tensor::randn([2, 4], 0.0, 1.0, &mut rng).requires_grad_().log_softmax(-1)?;
    let loss_ls = ls.sum_all()?;
    with_no_grad(|| ls.detach().fill_assign(0.0))?;
    expect_mod("log_softmax output", loss_ls.backward_consuming());

    // MatMul, Conv2d, and untouched external ops (LayerNorm, GroupNorm, SwiGLU, RoPE2d).
    let (mx, mw) = (
        Tensor::randn([2, 4], 0.0, 1.0, &mut rng).requires_grad_(),
        Tensor::randn([4, 3], 0.0, 1.0, &mut rng).requires_grad_(),
    );
    let loss_mm = mx.matmul(&mw)?.sum_all()?;
    with_no_grad(|| mw.fill_assign(1.0))?;
    expect_mod("matmul w", loss_mm.backward());

    let (cx, cw) = (
        Tensor::randn([1, 2, 4, 4], 0.0, 1.0, &mut rng).requires_grad_(),
        Tensor::randn([2, 2, 3, 3], 0.0, 0.2, &mut rng).requires_grad_(),
    );
    let loss_cv = cx.conv2d(&cw, None, 1, 1, 1, 1)?.sum_all()?;
    with_no_grad(|| cx.fill_assign(1.0))?;
    expect_mod("conv2d x", loss_cv.backward());

    let (lx, lw) =
        (Tensor::randn([2, 8], 0.0, 1.0, &mut rng).requires_grad_(), Tensor::ones([8]).requires_grad_());
    let loss_ln = lx.layer_norm(Some(&lw), None, 1e-5)?.sum_all()?;
    with_no_grad(|| lw.fill_assign(2.0))?;
    expect_mod("layer_norm w", loss_ln.backward());

    let gx = Tensor::randn([1, 4, 4, 4], 0.0, 1.0, &mut rng).requires_grad_();
    let loss_gn = gx.group_norm(2, None, None, 1e-5)?.sum_all()?;
    with_no_grad(|| gx.fill_assign(2.0))?;
    expect_mod("group_norm x", loss_gn.backward());

    let (sg, su) = (
        Tensor::randn([2, 8], 0.0, 1.0, &mut rng).requires_grad_(),
        Tensor::randn([2, 8], 0.0, 1.0, &mut rng).requires_grad_(),
    );
    let loss_sw = sg.swiglu(&su)?.sum_all()?;
    with_no_grad(|| sg.fill_assign(2.0))?;
    expect_mod("swiglu gate", loss_sw.backward());

    let rx = Tensor::randn([1, 2, 4, 8], 0.0, 1.0, &mut rng).requires_grad_();
    let (ch, sh, cw, sw) =
        (Tensor::ones([2, 2]), Tensor::zeros([2, 2]), Tensor::ones([2, 2]), Tensor::zeros([2, 2]));
    let loss_rp = rx.rope2d(&ch, &sh, &cw, &sw)?.sum_all()?;
    with_no_grad(|| ch.fill_assign(0.5))?;
    expect_mod("rope2d cos_h", loss_rp.backward());
    Ok(())
}

struct MiniNet {
    c1_w: Tensor,
    c1_b: Tensor,
    c2_w: Tensor,
    c2_b: Tensor,
    c3_w: Tensor,
    c3_b: Tensor,
    q_w: Tensor,
    k_w: Tensor,
    v_w: Tensor,
    o_w: Tensor,
    ln_w: Tensor,
    ln_b: Tensor,
}

impl MiniNet {
    fn new(dev: Device, seed: u64) -> Result<Self> {
        let mut rng = Rng::seed(seed);
        let p = |shape: &[usize], std: f32, rng: &mut Rng| -> Result<Tensor> {
            Ok(Tensor::randn(shape, 0.0, std, rng).to_device(dev)?.detach().requires_grad_())
        };
        let z = |shape: &[usize]| -> Result<Tensor> {
            Ok(Tensor::zeros(shape).to_device(dev)?.detach().requires_grad_())
        };
        Ok(Self {
            c1_w: p(&[16, 8, 3, 3], 0.15, &mut rng)?,
            c1_b: z(&[16])?,
            c2_w: p(&[16, 16, 3, 3], 0.15, &mut rng)?,
            c2_b: z(&[16])?,
            c3_w: p(&[16, 32, 1, 1], 0.15, &mut rng)?,
            c3_b: z(&[16])?,
            q_w: p(&[16, 16], 0.2, &mut rng)?,
            k_w: p(&[16, 16], 0.2, &mut rng)?,
            v_w: p(&[16, 16], 0.2, &mut rng)?,
            o_w: p(&[16, 16], 0.2, &mut rng)?,
            ln_w: Tensor::ones([16]).to_device(dev)?.detach().requires_grad_(),
            ln_b: z(&[16])?,
        })
    }

    fn params(&self) -> [(&'static str, &Tensor); 12] {
        [
            ("c1_w", &self.c1_w),
            ("c1_b", &self.c1_b),
            ("c2_w", &self.c2_w),
            ("c2_b", &self.c2_b),
            ("c3_w", &self.c3_w),
            ("c3_b", &self.c3_b),
            ("q_w", &self.q_w),
            ("k_w", &self.k_w),
            ("v_w", &self.v_w),
            ("o_w", &self.o_w),
            ("ln_w", &self.ln_w),
            ("ln_b", &self.ln_b),
        ]
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h1 = x.conv2d(&self.c1_w, Some(&self.c1_b), 1, 1, 1, 1)?.silu()?;
        let h2 = h1.avg_pool2d(2, 2, 0)?.conv2d(&self.c2_w, Some(&self.c2_b), 1, 1, 1, 1)?.gelu()?;
        let cat = Tensor::cat(&[&h1, &h2.upsample_nearest2d(2)?], 1)?;
        let fused = cat.conv2d(&self.c3_w, Some(&self.c3_b), 1, 0, 1, 1)?.add(&h1)?;
        let (b, c, h, w) = fused.dims4()?;
        let tokens = fused.reshape([b, c, h * w])?.transpose(1, 2)?;
        let normed = tokens.layer_norm(Some(&self.ln_w), Some(&self.ln_b), 1e-5)?;
        let (q, k, v) = (normed.matmul(&self.q_w)?, normed.matmul(&self.k_w)?, normed.matmul(&self.v_w)?);
        let attn = q.matmul(&k.transpose(1, 2)?)?.mul_scalar((c as f32).sqrt().recip())?.softmax(-1)?;
        attn.matmul(&v)?.matmul(&self.o_w)?.add(&tokens)?.square()?.mean_all()
    }
}

#[test]
fn backward_consuming_matches_backward_bit_exact() -> Result<()> {
    let mut rng = Rng::seed(1003);
    let x = Tensor::randn([2, 8, 8, 8], 0.0, 1.0, &mut rng).requires_grad_();
    let net = MiniNet::new(Device::Cpu, 1004)?;

    let loss_keep = net.forward(&x)?;
    let (g_ref1, g_ref2) = (loss_keep.backward()?, loss_keep.backward()?);
    let g_cons = net.forward(&x)?.backward_consuming()?;

    assert_bit_exact("x (repeat)", g_ref1.get(&x).unwrap(), g_ref2.get(&x).unwrap())?;
    assert_bit_exact("x (consuming)", g_ref1.get(&x).unwrap(), g_cons.get(&x).unwrap())?;
    for (name, p) in net.params() {
        assert_bit_exact(name, g_ref1.get(p).unwrap(), g_ref2.get(p).unwrap())?;
        assert_bit_exact(name, g_ref1.get(p).unwrap(), g_cons.get(p).unwrap())?;
    }

    let (a, w, seed) = (
        Tensor::randn([4, 6], 0.0, 1.0, &mut rng).requires_grad_(),
        Tensor::randn([6, 4], 0.0, 1.0, &mut rng).requires_grad_(),
        Tensor::randn([4, 4], 0.0, 1.0, &mut rng),
    );
    let build = || -> Result<Tensor> {
        let h = a.silu()?.matmul(&w)?;
        h.mul(&h)?.add(&h)
    };
    let (gw_ref, gw_cons) = (build()?.backward_with(&seed)?, build()?.backward_with_consuming(&seed)?);
    assert_bit_exact("diamond a", gw_ref.get(&a).unwrap(), gw_cons.get(&a).unwrap())?;
    assert_bit_exact("diamond w", gw_ref.get(&w).unwrap(), gw_cons.get(&w).unwrap())?;

    // Deep 20k-node graph runs backward_consuming cleanly on a small 256 KiB thread stack.
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| -> Result<()> {
            let x = Tensor::ones([1]).requires_grad_();
            let mut y = x.clone();
            for _ in 0..20_000 {
                y = y.add_scalar(1.0)?;
            }
            assert_eq!(y.backward_consuming()?.get(&x).unwrap().item::<f32>()?, 1.0);
            Ok(())
        })
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn backward_consuming_rejects_double_consumption_cleanly() -> Result<()> {
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4])?.requires_grad_();
    let w = Tensor::from_slice(&[0.5f32, -1.0, 2.0, 0.25], [4])?.requires_grad_();

    let loss = x.mul(&w)?.silu()?.sum_all()?;
    let clone = loss.clone();
    assert_eq!(loss.backward_consuming()?.len(), 2);
    assert!(matches!(clone.backward(), Err(Error::Autograd(_))));
    assert!(matches!(clone.backward_consuming(), Err(Error::Autograd(_))));

    let shared = x.mul(&w)?.silu()?;
    let (root1, root2) = (shared.add_scalar(1.0)?.sum_all()?, shared.mul_scalar(2.0)?.sum_all()?);
    assert!(root1.backward_consuming().is_ok());
    assert!(matches!(root2.backward(), Err(Error::Autograd(_))));
    assert!(matches!(root2.backward_consuming(), Err(Error::Autograd(_))));

    assert!(matches!(x.mul(&w)?.backward_consuming(), Err(Error::Autograd(_))));
    assert!(matches!(Tensor::ones([1]).backward_consuming(), Err(Error::Autograd(_))));
    assert!(matches!(
        x.mul(&w)?.backward_with_consuming(&Tensor::ones([2])),
        Err(Error::ShapeMismatch { .. })
    ));
    Ok(())
}

#[test]
fn progressive_release_reduces_peak_live_bytes() -> Result<()> {
    let dev = Device::Gpu(56);
    let (be, stats) = TrackingBackend::new(dev, false);
    register_backend(dev, be)?;

    let mut rng = Rng::seed(1005);
    let x = Tensor::randn([2, 32, 16, 16], 0.0, 1.0, &mut rng).to_device(dev)?.detach();
    let layers = 6usize;
    let conv_ws: Vec<Tensor> = (0..layers)
        .map(|_| {
            Ok(Tensor::randn([32, 32, 3, 3], 0.0, 0.1, &mut rng).to_device(dev)?.detach().requires_grad_())
        })
        .collect::<Result<_>>()?;
    let conv_bs: Vec<Tensor> = (0..layers)
        .map(|_| Ok(Tensor::zeros([32]).to_device(dev)?.detach().requires_grad_()))
        .collect::<Result<_>>()?;
    let scale = Tensor::full([1, 32, 1, 1], 0.5).to_device(dev)?.detach();

    let run_forward =
        |mut keep_all: Option<&mut Vec<Tensor>>, probe: Option<&Arc<Mutex<Vec<usize>>>>| -> Result<Tensor> {
            let mut h = x.clone();
            let mut pin = |t: &Tensor| {
                if let Some(v) = keep_all.as_deref_mut() {
                    v.push(t.clone());
                }
            };
            for i in 0..layers {
                let conv = h.conv2d(&conv_ws[i], Some(&conv_bs[i]), 1, 1, 1, 1)?;
                pin(&conv);
                let act = conv.silu()?;
                pin(&act);
                let scaled = act.mul(&scale)?;
                pin(&scaled);
                let shifted = scaled.add_scalar(0.01)?;
                pin(&shifted);
                let res = shifted.add(&h)?;
                pin(&res);
                h = if let Some(samples) = probe {
                    let (s_ref, st_ref) = (samples.clone(), stats.clone());
                    let out = with_no_grad(|| res.contiguous())?;
                    Tensor::custom_op("mem_probe", &[&res], out, move |g| {
                        s_ref.lock().unwrap().push(st_ref.live());
                        Ok(vec![Some(g.clone())])
                    })?
                } else {
                    res
                };
            }
            let flat = h.reshape([2, 32, 256])?;
            pin(&flat);
            let probs = flat.softmax(-1)?;
            pin(&probs);
            let pooled = probs.mean(-1, false)?;
            pin(&pooled);
            pooled.sum_all()
        };

    let base_live = stats.live();
    stats.reset_peak();
    let (peak_legacy, fwd_live_legacy) = {
        let mut pinned = Vec::new();
        let loss = run_forward(Some(&mut pinned), None)?;
        let fwd_live = stats.live() - base_live;
        assert_eq!(loss.backward()?.len(), 2 * layers);
        (stats.peak() - base_live, fwd_live)
    };
    assert_eq!(stats.live(), base_live);

    stats.reset_peak();
    let (peak_graph_edge, fwd_live_new) = {
        let loss = run_forward(None, None)?;
        let fwd_live = stats.live() - base_live;
        assert_eq!(loss.backward()?.len(), 2 * layers);
        (stats.peak() - base_live, fwd_live)
    };
    assert_eq!(stats.live(), base_live);

    let samples = Arc::new(Mutex::new(Vec::new()));
    let post_bwd_live = {
        let loss = run_forward(None, Some(&samples))?;
        let grads = loss.backward_consuming()?;
        assert_eq!(grads.len(), 2 * layers);
        stats.live() - base_live
    };
    assert_eq!(stats.live(), base_live);

    stats.reset_peak();
    let peak_consuming = {
        let loss = run_forward(None, None)?;
        assert_eq!(loss.backward_consuming()?.len(), 2 * layers);
        stats.peak() - base_live
    };
    assert_eq!(stats.live(), base_live);

    let reduction_pct = (1.0 - peak_consuming as f64 / peak_legacy as f64) * 100.0;
    let probe_vals = samples.lock().unwrap().clone();
    eprintln!(
        "autograd_memory F32 ResConv+Softmax: fwd_live {fwd_live_legacy}B -> {fwd_live_new}B | \
         peak_live legacy={peak_legacy}B -> graph_edge={peak_graph_edge}B -> consuming={peak_consuming}B \
         ({reduction_pct:.1}% reduction) | post_bwd={post_bwd_live}B | probe={probe_vals:?}"
    );
    assert!(fwd_live_new < fwd_live_legacy);
    assert!(peak_consuming < peak_graph_edge);
    assert!(reduction_pct >= 30.0, "got {reduction_pct:.1}%");
    assert_eq!(probe_vals.len(), layers);
    assert!(probe_vals.windows(2).all(|w| w[0] > w[1]), "non-monotonic probe: {probe_vals:?}");
    assert!(post_bwd_live < fwd_live_new);

    // Weak leaf edge releases leaf StorageCell immediately upon drop while preserving gradient delivery.
    {
        let before = stats.live();
        let leaf = Tensor::randn([1, 8, 8, 8], 0.0, 1.0, &mut rng).to_device(dev)?.detach().requires_grad_();
        let leaf_id = leaf.id();
        let y = leaf.add_scalar(1.0)?.sum_all()?;
        assert_eq!(leaf.storage_ref_count(), 1);
        drop(leaf);
        assert!(stats.live() <= before + 16, "live={} before={}", stats.live(), before);
        assert!(y.backward_consuming()?.iter().any(|(id, g)| id == leaf_id && g.dims() == [1, 8, 8, 8]));
    }

    // All-trainable MiniNet ResConv+Attention AMP (`autocast`) benchmark on F16-capable backend.
    let dev16 = Device::Gpu(57);
    let (be16, stats16) = TrackingBackend::new(dev16, true);
    register_backend(dev16, be16)?;
    let net = MiniNet::new(dev16, 1006)?;
    let x16 = Tensor::randn([2, 8, 16, 16], 0.0, 1.0, &mut rng).to_device(dev16)?.detach();
    let param_refs: Vec<&Tensor> = net.params().iter().map(|(_, p)| *p).collect();
    Tensor::prewarm_f16_caches(&param_refs)?;
    let base16 = stats16.live();

    let run_amp = |mut pin_all: Option<&mut Vec<Tensor>>| -> Result<Tensor> {
        let _ac = autocast();
        let mut pin = |t: &Tensor| {
            if let Some(v) = pin_all.as_deref_mut() {
                v.push(t.clone());
            }
        };
        let h1 = x16.conv2d(&net.c1_w, Some(&net.c1_b), 1, 1, 1, 1)?;
        pin(&h1);
        let h1a = h1.silu()?;
        pin(&h1a);
        let down = h1a.avg_pool2d(2, 2, 0)?;
        pin(&down);
        let h2 = down.conv2d(&net.c2_w, Some(&net.c2_b), 1, 1, 1, 1)?;
        pin(&h2);
        let h2a = h2.gelu()?;
        pin(&h2a);
        let up = h2a.upsample_nearest2d(2)?;
        pin(&up);
        let cat = Tensor::cat(&[&h1a, &up], 1)?;
        pin(&cat);
        let c3 = cat.conv2d(&net.c3_w, Some(&net.c3_b), 1, 0, 1, 1)?;
        pin(&c3);
        let fused = c3.add(&h1a)?;
        pin(&fused);
        let (b, c, h, w) = fused.dims4()?;
        let tokens = fused.reshape([b, c, h * w])?.transpose(1, 2)?;
        pin(&tokens);
        let (q, k, v) = (tokens.matmul(&net.q_w)?, tokens.matmul(&net.k_w)?, tokens.matmul(&net.v_w)?);
        pin(&q);
        pin(&k);
        pin(&v);
        let scores = q.matmul(&k.transpose(1, 2)?)?.mul_scalar((c as f32).sqrt().recip())?;
        pin(&scores);
        let attn = scores.softmax(-1)?;
        pin(&attn);
        let av = attn.matmul(&v)?;
        pin(&av);
        let proj = av.matmul(&net.o_w)?;
        pin(&proj);
        let out = proj.add(&tokens)?;
        pin(&out);
        out.to_dtype(DType::F32)?.square()?.mean_all()
    };

    stats16.reset_peak();
    let peak_amp_legacy = {
        let mut pinned = Vec::new();
        let loss = run_amp(Some(&mut pinned))?;
        let _g = loss.backward()?;
        stats16.peak() - base16
    };
    assert_eq!(stats16.live(), base16);

    stats16.reset_peak();
    let peak_amp_graph_edge = {
        let loss = run_amp(None)?;
        let _g = loss.backward()?;
        stats16.peak() - base16
    };
    assert_eq!(stats16.live(), base16);

    stats16.reset_peak();
    let peak_amp_consuming = {
        let loss = run_amp(None)?;
        let _g = loss.backward_consuming()?;
        stats16.peak() - base16
    };
    assert_eq!(stats16.live(), base16);

    let amp_red = (1.0 - peak_amp_consuming as f64 / peak_amp_legacy as f64) * 100.0;
    eprintln!(
        "autograd_memory AMP MiniNet ResConv+Attention F16: \
         peak_live legacy={peak_amp_legacy}B -> graph_edge={peak_amp_graph_edge}B -> consuming={peak_amp_consuming}B \
         ({amp_red:.1}% reduction)"
    );
    assert!(peak_amp_graph_edge < peak_amp_legacy);
    assert!(peak_amp_consuming < peak_amp_graph_edge);
    assert!(amp_red >= 25.0, "got {amp_red:.1}%");
    Ok(())
}
