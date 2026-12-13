//! Autograd memory soundness, dead-capture stripping, and progressive `backward_consuming` tests.

mod soundness;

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
    fn measure_peak<R>(&self, base: usize, f: impl FnOnce() -> Result<R>) -> Result<(usize, R)> {
        self.peak_bytes.store(self.live(), Ordering::Relaxed);
        let out = f()?;
        let peak = self.peak() - base;
        assert_eq!(self.live(), base);
        Ok((peak, out))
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

fn assert_bit_exact(name: &str, a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()), "{name}: meta mismatch");
    let (av, bv) = (a.to_vec::<f32>()?, b.to_vec::<f32>()?);
    assert_eq!(
        av.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        bv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{name}: bitwise mismatch"
    );
    Ok(())
}

fn assert_both_bwd_err(y: &Tensor) {
    assert!(matches!(y.backward(), Err(Error::Autograd(_))));
    assert!(matches!(y.clone().backward_consuming(), Err(Error::Autograd(_))));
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
    let (y_sm, y_lsm) = (a.softmax(-1)?, a.log_softmax(-1)?);
    let nc = a.transpose(1, 2)?;
    let (y_contig, y_nc_reshape) = (nc.contiguous()?, nc.reshape([-1])?);
    drop(nc);
    let idx = Tensor::from_slice(&[0i64, 2, 1], [3])?;
    let (y_topk, _) = a.topk(2, true)?;
    let ops = [
        Tensor::cat(&[&a, &b], 1)?,
        a.pad(&[(1, 1), (1, 1)], 0.0)?,
        a.sum([1, 2], false)?,
        a.mean([1, 2], false)?,
        a.reduce_sum_as([2, 3], true, DType::F32)?,
        a.upsample_nearest2d(2)?,
        a.avg_pool2d(2, 2, 0)?,
        a.adaptive_avg_pool2d([2, 2])?,
        a.max_pool2d(2, 2, 0)?,
        y_contig,
        y_nc_reshape,
        a.index_select(1, &idx)?,
        a.index_add(1, &idx, &Tensor::zeros([2, 3, 4, 4]))?,
        y_topk,
        frozen.gt_scalar(0.0)?.where_cond(&a, &b)?,
    ];
    let loss_views = a
        .reshape([2, 64])?
        .transpose(0, 1)?
        .permute([1, 0])?
        .narrow(1, 0, 32)?
        .broadcast_to([3, 2, 32])?
        .sum_all()?;
    assert_eq!((a.storage_ref_count(), b.storage_ref_count()), (1, 1));
    assert!(y_sm.storage_ref_count() >= 2 && y_lsm.storage_ref_count() >= 2);
    for t in ops.into_iter().chain([y_sm, y_lsm]) {
        assert!(t.sum_all()?.backward().is_ok());
    }
    assert!(loss_views.backward().is_ok());

    // Asymmetric requires_grad: Mul / Div / MatMul / Conv2d save ONLY operands read in backward.
    let a = make_act()?;
    let y_mul = a.mul(&frozen)?;
    assert!(
        a.storage_ref_count() == 1 && frozen.storage_ref_count() >= 2 && y_mul.sum_all()?.backward().is_ok()
    );
    drop(y_mul);
    assert_eq!(frozen.storage_ref_count(), 1);
    for y in [frozen.mul(&a)?, a.div(&frozen.abs()?.add_scalar(0.5)?)?] {
        assert!(a.storage_ref_count() == 1 && y.sum_all()?.backward().is_ok());
    }

    let x2_act = Tensor::randn([4, 8], 0.0, 1.0, &mut rng).requires_grad_().add_scalar(0.1)?;
    let w_frozen = Tensor::randn([8, 6], 0.0, 1.0, &mut rng);
    let y_mm = x2_act.matmul(&w_frozen)?;
    assert!(x2_act.storage_ref_count() == 1 && y_mm.sum_all()?.backward().is_ok());
    let w_grad = Tensor::randn([8, 6], 0.0, 1.0, &mut rng).requires_grad_();
    let y_mm2 = Tensor::randn([4, 8], 0.0, 1.0, &mut rng).matmul(&w_grad)?;
    assert!(w_grad.storage_ref_count() == 1 && y_mm2.sum_all()?.backward().is_ok());
    let y_mm0 = x2_act.matmul_scaled_as(&w_grad, 0.0, DType::F32)?;
    assert!(
        (x2_act.storage_ref_count(), w_grad.storage_ref_count()) == (1, 1)
            && y_mm0.sum_all()?.backward().is_ok()
    );
    let cw_frozen = Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng);
    let cb_grad = Tensor::zeros([4]).requires_grad_();
    let y_conv = a.conv2d(&cw_frozen, Some(&cb_grad), 1, 1, 1, 1)?;
    assert!(
        (a.storage_ref_count(), cb_grad.storage_ref_count()) == (1, 1)
            && y_conv.sum_all()?.backward().is_ok()
    );

    // F16-capable backend: `to_dtype(F16)` and autocast `matmul` / `conv2d` never pin F32 activations.
    let dev = Device::Gpu(55);
    let (be, _) = TrackingBackend::new(dev, true);
    let _ = register_backend(dev, be);
    let on_dev = |t: Tensor| -> Result<Tensor> { Ok(t.to_device(dev)?.detach().requires_grad_()) };
    let (x, w) = (
        on_dev(Tensor::randn([2, 8], 0.0, 1.0, &mut rng))?,
        on_dev(Tensor::randn([8, 6], 0.0, 0.2, &mut rng))?,
    );
    let h = x.add_scalar(0.1)?;
    let h16 = h.to_dtype(DType::F16)?;
    assert!(h.storage_ref_count() == 1 && h16.to_dtype(DType::F32)?.sum_all()?.backward().is_ok());

    let _ac = autocast();
    let y_mm = h.matmul(&w)?;
    assert!(h.storage_ref_count() == 1 && y_mm.to_dtype(DType::F32)?.sum_all()?.backward().is_ok());
    let cx = on_dev(Tensor::randn([1, 4, 4, 4], 0.0, 1.0, &mut rng))?;
    let cw = on_dev(Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng))?;
    let ch = cx.add_scalar(0.1)?;
    let y_cv = ch.conv2d(&cw, None, 1, 1, 1, 1)?;
    assert!(ch.storage_ref_count() == 1 && y_cv.to_dtype(DType::F32)?.sum_all()?.backward().is_ok());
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

    fn forward_ex(&self, x: &Tensor, amp: bool, pin_all: Option<&mut Vec<Tensor>>) -> Result<Tensor> {
        let _ac = amp.then(autocast);
        let cell = pin_all.is_some().then(|| std::cell::RefCell::new(Vec::new()));
        let pin = |t: Tensor| -> Tensor {
            if let Some(c) = &cell {
                c.borrow_mut().push(t.clone());
            }
            t
        };
        let h1 = pin(pin(x.conv2d(&self.c1_w, Some(&self.c1_b), 1, 1, 1, 1)?).silu()?);
        let down = pin(h1.avg_pool2d(2, 2, 0)?);
        let h2 = pin(pin(down.conv2d(&self.c2_w, Some(&self.c2_b), 1, 1, 1, 1)?).gelu()?);
        let up = pin(h2.upsample_nearest2d(2)?);
        let cat = pin(Tensor::cat(&[&h1, &up], 1)?);
        let fused = pin(pin(cat.conv2d(&self.c3_w, Some(&self.c3_b), 1, 0, 1, 1)?).add(&h1)?);
        let (b, c, h, w) = fused.dims4()?;
        let tokens = pin(fused.reshape([b, c, h * w])?.transpose(1, 2)?);
        let src =
            if amp { tokens.clone() } else { tokens.layer_norm(Some(&self.ln_w), Some(&self.ln_b), 1e-5)? };
        let (q, k, v) =
            (pin(src.matmul(&self.q_w)?), pin(src.matmul(&self.k_w)?), pin(src.matmul(&self.v_w)?));
        let scores = pin(q.matmul(&k.transpose(1, 2)?)?.mul_scalar((c as f32).sqrt().recip())?);
        let attn = pin(scores.softmax(-1)?);
        let out = pin(pin(pin(attn.matmul(&v)?).matmul(&self.o_w)?).add(&tokens)?);
        let loss = (if amp { out.to_dtype(DType::F32)? } else { out }).square()?.mean_all()?;
        if let (Some(dst), Some(c)) = (pin_all, cell) {
            dst.extend(c.into_inner());
        }
        Ok(loss)
    }
}

#[test]
fn backward_consuming_matches_backward_bit_exact() -> Result<()> {
    let mut rng = Rng::seed(1003);
    let x = Tensor::randn([2, 8, 8, 8], 0.0, 1.0, &mut rng).requires_grad_();
    let net = MiniNet::new(Device::Cpu, 1004)?;

    let loss_keep = net.forward_ex(&x, false, None)?;
    let (g_ref1, g_ref2) = (loss_keep.backward()?, loss_keep.backward()?);
    let g_cons = net.forward_ex(&x, false, None)?.backward_consuming()?;

    for (name, p) in std::iter::once(("x", &x)).chain(net.params()) {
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
    assert_both_bwd_err(&clone);

    let shared = x.mul(&w)?.silu()?;
    let (root1, root2) = (shared.add_scalar(1.0)?.sum_all()?, shared.mul_scalar(2.0)?.sum_all()?);
    assert!(root1.backward_consuming().is_ok());
    assert_both_bwd_err(&root2);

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
        |keep_all: Option<&mut Vec<Tensor>>, probe: Option<&Arc<Mutex<Vec<usize>>>>| -> Result<Tensor> {
            let mut h = x.clone();
            let cell = keep_all.is_some().then(|| std::cell::RefCell::new(Vec::new()));
            let pin = |t: Tensor| -> Tensor {
                if let Some(c) = &cell {
                    c.borrow_mut().push(t.clone());
                }
                t
            };
            for i in 0..layers {
                let res =
                    pin(pin(pin(pin(pin(h.conv2d(&conv_ws[i], Some(&conv_bs[i]), 1, 1, 1, 1)?).silu()?)
                        .mul(&scale)?)
                    .add_scalar(0.01)?)
                    .add(&h)?);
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
            let loss = pin(pin(pin(h.reshape([2, 32, 256])?).softmax(-1)?).mean(-1, false)?).sum_all()?;
            if let (Some(dst), Some(c)) = (keep_all, cell) {
                dst.extend(c.into_inner());
            }
            Ok(loss)
        };

    let base_live = stats.live();
    let (peak_legacy, fwd_live_legacy) = stats.measure_peak(base_live, || {
        let mut pinned = Vec::new();
        let loss = run_forward(Some(&mut pinned), None)?;
        let fwd = stats.live() - base_live;
        assert_eq!(loss.backward()?.len(), 2 * layers);
        Ok(fwd)
    })?;
    let (peak_graph_edge, fwd_live_new) = stats.measure_peak(base_live, || {
        let loss = run_forward(None, None)?;
        let fwd = stats.live() - base_live;
        assert_eq!(loss.backward()?.len(), 2 * layers);
        Ok(fwd)
    })?;
    let samples = Arc::new(Mutex::new(Vec::new()));
    let (_, post_bwd_live) = stats.measure_peak(base_live, || {
        let loss = run_forward(None, Some(&samples))?;
        let grads = loss.backward_consuming()?;
        assert_eq!(grads.len(), 2 * layers);
        Ok(stats.live() - base_live)
    })?;
    let (peak_consuming, ()) = stats.measure_peak(base_live, || {
        let loss = run_forward(None, None)?;
        assert_eq!(loss.backward_consuming()?.len(), 2 * layers);
        Ok(())
    })?;

    let reduction_pct = (1.0 - peak_consuming as f64 / peak_legacy as f64) * 100.0;
    let probe_vals = samples.lock().unwrap().clone();
    assert!(fwd_live_new < fwd_live_legacy && peak_consuming < peak_graph_edge && reduction_pct >= 30.0);
    assert!(
        probe_vals.len() == layers
            && probe_vals.windows(2).all(|w| w[0] > w[1])
            && post_bwd_live < fwd_live_new
    );

    // Weak leaf edge releases leaf StorageCell immediately upon drop while preserving gradient delivery.
    {
        let before = stats.live();
        let leaf = Tensor::randn([1, 8, 8, 8], 0.0, 1.0, &mut rng).to_device(dev)?.detach().requires_grad_();
        let leaf_id = leaf.id();
        let y = leaf.add_scalar(1.0)?.sum_all()?;
        assert_eq!(leaf.storage_ref_count(), 1);
        drop(leaf);
        assert!(stats.live() <= before + 16);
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

    let (peak_amp_legacy, ()) = stats16.measure_peak(base16, || {
        let mut pinned = Vec::new();
        let _g = net.forward_ex(&x16, true, Some(&mut pinned))?.backward()?;
        Ok(())
    })?;
    let (peak_amp_graph_edge, ()) = stats16.measure_peak(base16, || {
        let _g = net.forward_ex(&x16, true, None)?.backward()?;
        Ok(())
    })?;
    let (peak_amp_consuming, ()) = stats16.measure_peak(base16, || {
        let _g = net.forward_ex(&x16, true, None)?.backward_consuming()?;
        Ok(())
    })?;
    let amp_red = (1.0 - peak_amp_consuming as f64 / peak_amp_legacy as f64) * 100.0;
    assert!(
        peak_amp_graph_edge < peak_amp_legacy && peak_amp_consuming < peak_amp_graph_edge && amp_red >= 25.0
    );
    Ok(())
}
