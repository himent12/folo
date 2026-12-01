//! Autograd semantics and the backend registry contract.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use folo_core::backend::{Backend, View, available_devices, backend, register_backend};
use folo_core::{
    CpuStorage, DType, Device, DeviceStorage, Error, Layout, Pool2dParams, Result, Storage, Tensor, no_grad,
};

fn f32s(t: &Tensor) -> Result<Vec<f32>> {
    t.to_vec::<f32>()
}
fn t1(v: &[f32]) -> Result<Tensor> {
    Tensor::from_slice(v, [v.len()])
}
fn bwd_vec(y: &Tensor, x: &Tensor) -> Result<Vec<f32>> {
    f32s(y.sum_all()?.backward()?.get(x).unwrap())
}
fn bwd_item(y: &Tensor, x: &Tensor) -> Result<f32> {
    y.sum_all()?.backward()?.get(x).unwrap().item::<f32>()
}

#[test]
fn grads_for_leaves_only() -> Result<()> {
    let (a, b) = (t1(&[1., 2., 3.])?.requires_grad_(), t1(&[4., 5., 6.])?);
    let h = a.mul(&b)?;
    let loss = h.sum_all()?;
    let g = loss.backward()?;
    assert_eq!(f32s(g.get(&a).unwrap())?, [4.0, 5.0, 6.0]);
    assert!(g.get(&b).is_none() && g.get(&h).is_none());
    assert_eq!((loss.grad_fn_name(), a.is_leaf(), h.is_leaf()), (Some("sum"), true, false));
    Ok(())
}

#[test]
fn diamond_graph_and_repeated_backward() -> Result<()> {
    let x = t1(&[2.0])?.requires_grad_();
    let y = x.square()?;
    let z = y.mul(&x)?.add(&y)?; // x^3 + x^2 -> 3x^2 + 2x = 16
    assert_eq!((bwd_vec(&z, &x)?, bwd_vec(&z, &x)?), (vec![16.0], vec![16.0]));
    Ok(())
}

#[test]
fn no_grad_and_detach() -> Result<()> {
    let w = Tensor::ones([2]).requires_grad_();
    {
        let _g = no_grad();
        assert!(!folo_core::is_grad_enabled() && !w.mul_scalar(3.0)?.requires_grad());
        {
            let _g2 = no_grad();
        }
        assert!(!folo_core::is_grad_enabled());
    }
    assert!(folo_core::is_grad_enabled());
    let d = w.detach();
    assert!(!d.requires_grad() && d.same_storage(&w));
    assert_eq!(bwd_vec(&w.mul(&d)?, &w)?, [1.0, 1.0]);
    assert!(Tensor::ones([2]).sum_all()?.backward().is_err() && w.mul_scalar(2.0)?.backward().is_err());
    let seeded = w.mul_scalar(2.0)?.backward_with(&t1(&[1.0, 10.0])?)?;
    assert_eq!(f32s(seeded.get(&w).unwrap())?, [2.0, 20.0]);
    w.set_requires_grad(false);
    assert!(!w.requires_grad());
    Ok(())
}

#[test]
fn deep_graph_drops_without_stack_overflow() -> Result<()> {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| -> Result<()> {
            let mut y = Tensor::ones([1]).requires_grad_();
            for _ in 0..20_000 {
                y = y.add_scalar(1.0)?;
            }
            assert_eq!(y.item::<f32>()?, 20_001.0);
            drop(y);
            Ok(())
        })
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn errors_name_the_op_and_shapes() {
    let a = Tensor::zeros([2, 3]);
    let e = a.matmul(&Tensor::zeros([4, 5])).unwrap_err().to_string();
    assert!(e.contains("matmul") && e.contains("[2, 3]") && e.contains("[4, 5]"), "{e}");
    assert!(a.reshape([7, -1]).unwrap_err().to_string().contains("reshape"));
    let e = a.sum(5, false).unwrap_err().to_string();
    assert!(e.contains("sum") && e.contains("rank-2"), "{e}");
    let e = Tensor::zeros([1, 3, 4, 4]).conv2d(&Tensor::zeros([2, 2, 3, 3]), None, 1, 1, 1, 1).unwrap_err();
    assert!(matches!(e, Error::ShapeMismatch { op: "conv2d", .. }), "{e}");
}

struct FakeGpu;
struct FakeBuf(CpuStorage);

impl FakeGpu {
    fn host<'a>(&self, v: &View<'a>) -> &'a CpuStorage {
        match v.storage {
            Storage::Device(d) => &d.downcast_ref::<FakeBuf>().expect("our buffer").0,
            Storage::Cpu(_) => panic!("fake gpu got host storage"),
        }
    }
    fn upload_cpu(&self, dev: Device, s: Storage) -> Result<Storage> {
        let Storage::Cpu(c) = s else { unreachable!() };
        self.upload(dev, &c)
    }
    fn on_cpu<R>(&self, x: &View<'_>, f: impl FnOnce(&dyn Backend, View<'_>) -> Result<R>) -> Result<R> {
        let host = Storage::Cpu(self.host(x).clone());
        f(backend(Device::Cpu)?.as_ref(), View::new(&host, x.layout))
    }
}

macro_rules! inline_backend {
    ($(fn $m:ident(&$self:ident $(, $a:ident : $t:ty)*) -> $r:ty { $($body:tt)* })*) => {
        $(fn $m(&$self $(, $a: $t)*) -> $r { $($body)* })*
    };
}

impl Backend for FakeGpu {
    inline_backend! {
        fn name(&self) -> &'static str { "fake" }
        fn full(&self, d: Device, dt: DType, len: usize, v: f64) -> Result<Storage> { Ok(Storage::Device(DeviceStorage::new(d, dt, len, FakeBuf(CpuStorage::full(dt, len, v))))) }
        fn upload(&self, d: Device, data: &CpuStorage) -> Result<Storage> { Ok(Storage::Device(DeviceStorage::new(d, data.dtype(), data.len(), FakeBuf(data.clone())))) }
        fn download(&self, src: View<'_>) -> Result<CpuStorage> { self.on_cpu(&src, |b, v| b.download(v)) }
        fn copy_strided(&self, src: View<'_>) -> Result<Storage> { self.upload(src.storage.device(), &self.download(src)?) }
        fn copy_into(&self, _dst: &mut Storage, _l: &Layout, _src: View<'_>) -> Result<()> { Err(Error::NotSupported { op: "copy_into", backend: "fake" }) }
        fn cast(&self, src: View<'_>, dtype: DType) -> Result<Storage> {
            let (host, l) = (Storage::Cpu(self.download(src)?), Layout::contiguous(src.shape().clone()));
            self.upload_cpu(src.storage.device(), backend(Device::Cpu)?.cast(View::new(&host, &l), dtype)?)
        }
    }
}

#[test]
fn backend_registry_contract() -> Result<()> {
    let dev = Device::Gpu(7);
    assert!(matches!(Tensor::ones([2]).to_device(dev), Err(Error::BackendNotRegistered(Device::Gpu(7)))));
    register_backend(dev, Arc::new(FakeGpu))?;
    assert!(register_backend(Device::Cpu, Arc::new(FakeGpu)).is_err() && available_devices().contains(&dev));

    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [2, 2])?.requires_grad_();
    let g = x.to_device(dev)?;
    assert_eq!(
        (g.device(), f32s(&g.t()?)?, g.to_dtype(DType::U8)?.to_vec::<u8>()?),
        (dev, vec![1., 3., 2., 4.], vec![1, 2, 3, 4])
    );
    assert!(matches!(g.exp(), Err(Error::NotSupported { op: "unary", backend: "fake" })));
    assert!(matches!(g.add(&x), Err(Error::DeviceMismatch { .. })));
    let back = g.to_device(Device::Cpu)?;
    assert_eq!(bwd_vec(&back.mul(&back)?, &x)?, [2.0, 4.0, 6.0, 8.0]);
    Ok(())
}

#[test]
fn saved_indices_masks_and_outputs_are_version_checked() -> Result<()> {
    let expect_mod =
        |r: Result<folo_core::Grads>| assert!(matches!(r, Err(Error::ModifiedInPlace { .. })), "got {r:?}");
    let x = t1(&[1.0, 2.0])?.requires_grad_();
    let idx = Tensor::from_slice(&[0i64], [1])?;
    let y = x.index_select(0, &idx)?.sum_all()?;
    idx.copy_from(&Tensor::from_slice(&[1i64], [1])?)?;
    expect_mod(y.backward());

    let mask = t1(&[1.0, 0.0])?;
    let y = mask.where_cond(&x, &Tensor::scalar(0.0))?.sum_all()?;
    mask.fill_assign(1.0)?;
    expect_mod(y.backward());

    let s = x.softmax(0)?;
    let loss = s.mul(&t1(&[1.0, 0.0])?)?.sum_all()?;
    folo_core::with_no_grad(|| s.detach().fill_assign(0.0))?;
    expect_mod(loss.backward());

    let (v, i) = x.topk(1, true)?;
    let loss = v.sum_all()?;
    i.copy_from(&Tensor::from_slice(&[0i64], [1])?)?;
    expect_mod(loss.backward());
    Ok(())
}

#[test]
fn copy_into_rejects_bad_layouts() -> Result<()> {
    let b = backend(Device::Cpu)?;
    let mut dst = Storage::Cpu(CpuStorage::F32(vec![0.0; 511]));
    let src = Storage::Cpu(CpuStorage::F32(vec![1.0; 256 * 256]));
    let src_l = Layout::contiguous([256usize, 256]);
    let overlapping = Layout::new(folo_core::Shape::new(&[256, 256]), [1usize, 1].into_iter().collect(), 0);
    assert!(b.copy_into(&mut dst, &overlapping, View::new(&src, &src_l)).is_err());
    assert!(b.copy_into(&mut dst, &src_l, View::new(&src, &src_l)).is_err());
    Ok(())
}

#[test]
fn edge_case_and_numerical_tail_gradients() -> Result<()> {
    let (a, b) = (Tensor::full([1], 1e-30), Tensor::full([1], 1e-30).requires_grad_());
    for v in [
        bwd_item(&a.div(&b)?, &b)?,
        bwd_item(&b.rdiv_scalar(1e-30)?, &b)?,
        b.recip()?.backward_with(&a)?.get(&b).unwrap().item::<f32>()?,
    ] {
        assert!(v.is_finite() && (v / -1e30 - 1.0).abs() < 1e-3, "{v}");
    }
    assert_eq!(
        (
            Tensor::scalar(1e-39).div_scalar(1e-39)?.item::<f32>()?,
            (Tensor::scalar(1e-39) / 1e-39)?.item::<f32>()?
        ),
        (1.0, 1.0)
    );

    let base = Tensor::zeros([1]).requires_grad_();
    assert_eq!(bwd_item(&base.pow(&Tensor::zeros([1]))?, &base)?, 0.0);
    let w = Tensor::zeros([0, 4]).requires_grad_();
    assert_eq!(Tensor::zeros([2, 3, 0]).matmul(&w)?.sum_all()?.backward()?.get(&w).unwrap().dims(), &[0, 4]);
    let e = Tensor::zeros([1, 1, 0, 3]).requires_grad_();
    let u = e.upsample_nearest2d(2)?;
    assert_eq!(
        (u.dims(), u.sum_all()?.backward()?.get(&e).unwrap().dims()),
        (&[1, 1, 0, 6][..], &[1, 1, 0, 3][..])
    );
    assert!(Tensor::zeros([1, 1, 0, 3]).max_pool2d(2, 2, 1).is_err());

    let x = Tensor::full([1], -90.0).requires_grad_();
    let y = x.silu()?;
    let v = y.item::<f32>()?;
    assert!(v < 0.0 && ((v as f64) / (-90.0 * (-90f64).exp()) - 1.0).abs() < 1e-3, "{v}");
    let g = y.backward_with(&Tensor::full([1], 1e38))?.get(&x).unwrap().item::<f32>()?;
    let want = 1e38 * (-89.0f64) * (-90f64).exp();
    assert!(((g as f64) / want - 1.0).abs() < 1e-3, "{g} vs {want}");
    let p = Tensor::zeros([1]).requires_grad_();
    let gp = bwd_item(&Tensor::full([1], 1e-40).pow(&p)?, &p)?;
    assert!((gp - (1e-40f64).ln() as f32).abs() < 1e-2, "{gp}");
    Ok(())
}

#[derive(Default)]
struct PoolCounter {
    indexed: AtomicUsize,
    values: AtomicUsize,
}

impl PoolCounter {
    fn counts(&self) -> (usize, usize) {
        (self.indexed.load(Ordering::Relaxed), self.values.load(Ordering::Relaxed))
    }
}

impl Backend for PoolCounter {
    inline_backend! {
        fn name(&self) -> &'static str { "pool-counter" }
        fn full(&self, d: Device, dt: DType, len: usize, v: f64) -> Result<Storage> { FakeGpu.full(d, dt, len, v) }
        fn upload(&self, d: Device, data: &CpuStorage) -> Result<Storage> { FakeGpu.upload(d, data) }
        fn download(&self, src: View<'_>) -> Result<CpuStorage> { FakeGpu.download(src) }
        fn copy_strided(&self, src: View<'_>) -> Result<Storage> { FakeGpu.copy_strided(src) }
        fn copy_into(&self, dst: &mut Storage, l: &Layout, src: View<'_>) -> Result<()> { FakeGpu.copy_into(dst, l, src) }
        fn cast(&self, src: View<'_>, dt: DType) -> Result<Storage> { FakeGpu.cast(src, dt) }
        fn max_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<(Storage, Storage)> {
            self.indexed.fetch_add(1, Ordering::Relaxed);
            let (v, i) = FakeGpu.on_cpu(&x, |b, v| b.max_pool2d(v, p))?;
            Ok((FakeGpu.upload_cpu(x.storage.device(), v)?, FakeGpu.upload_cpu(x.storage.device(), i)?))
        }
        fn max_pool2d_values(&self, x: View<'_>, p: &Pool2dParams) -> Result<Storage> {
            self.values.fetch_add(1, Ordering::Relaxed);
            FakeGpu.upload_cpu(x.storage.device(), FakeGpu.on_cpu(&x, |b, v| b.max_pool2d_values(v, p))?)
        }
    }
}

#[test]
fn max_pool_makes_indices_only_when_recorded() -> Result<()> {
    let (dev, counter) = (Device::Gpu(8), Arc::new(PoolCounter::default()));
    register_backend(dev, counter.clone())?;
    let data: Vec<f32> = (0..2 * 3 * 7 * 6).map(|i| ((i * 2654435761usize) % 97) as f32 - 48.0).collect();
    let (x, leaf) = (
        Tensor::from_vec(data.clone(), [2, 3, 7, 6])?,
        Tensor::from_vec(data, [2, 3, 7, 6])?.requires_grad_(),
    );
    let bits = |t: &Tensor| -> Result<Vec<u32>> { Ok(f32s(t)?.iter().map(|v| v.to_bits()).collect()) };

    let recorded = leaf.to_device(dev)?.max_pool2d(3, 2, 1)?;
    assert_eq!((counter.counts(), recorded.grad_fn_name()), ((1, 0), Some("max_pool2d")));
    let plain = folo_core::with_no_grad(|| leaf.to_device(dev)?.max_pool2d(3, 2, 1))?;
    assert_eq!(counter.counts(), (1, 1));
    let untracked = x.to_device(dev)?.max_pool2d(3, 2, 1)?;
    assert_eq!(counter.counts(), (1, 2));
    for t in [&plain, &untracked] {
        assert!(t.is_leaf() && !t.requires_grad() && bits(t)? == bits(&recorded)?);
    }

    let y = leaf.max_pool2d(2, 2, 0)?;
    assert_eq!((y.grad_fn_name(), bits(&x.max_pool2d(2, 2, 0)?)?), (Some("max_pool2d"), bits(&y)?));
    let (g, xs, ys) = (bwd_vec(&y, &leaf)?, f32s(&x)?, f32s(&y)?);
    for (o, &v) in ys.iter().enumerate() {
        let (pl, oy, ox) = (o / 9, o / 3 % 3, o % 3);
        let win: Vec<usize> = (0..4).map(|t| pl * 42 + (2 * oy + t / 2) * 6 + 2 * ox + t % 2).collect();
        let first = *win.iter().find(|&&i| xs[i] == v).unwrap();
        assert!(win.iter().all(|&i| g[i] == if i == first { 1.0 } else { 0.0 }), "window {o}");
    }
    Ok(())
}

#[test]
fn dense_topo_and_inplace_track_saved_handle_diamonds_and_custom_op() -> Result<()> {
    let x = Tensor::from_slice(&[1.0f32, -2.0, 3.0, 4.0], [2, 2])?.requires_grad_();
    let w = Tensor::from_slice(&[0.5f32, 1.5, -1.0, 2.0], [2, 2])?.requires_grad_();
    let c = Tensor::from_slice(&[10.0f32, 20.0, 30.0, 40.0], [2, 2])?;
    let (branch_a, branch_b) = (x.mul(&x)?.mul(&w)?.add(&c)?, x.add(&w)?.max([1], true)?);
    let out = folo_core::with_no_grad(|| branch_a.add(&branch_b))?;
    let out_copy = out.clone();
    let fused = Tensor::custom_op("add_and_scale", &[&branch_a, &branch_b, &c], out, move |g| {
        let _ = out_copy.shape();
        Ok(vec![Some(g.mul_scalar(2.0)?), Some(g.mul_scalar(3.0)?.sum([1], true)?), None])
    })?;
    let grads = fused.sum_all()?.backward()?;
    assert_eq!(
        (f32s(grads.get(&x).unwrap())?, f32s(grads.get(&w).unwrap())?),
        (vec![8., -12., -12., 38.], vec![8., 8., 18., 38.])
    );
    assert!(grads.get(&c).is_none());

    let y = t1(&[2.0, 3.0])?.requires_grad_();
    let raw_out = folo_core::with_no_grad(|| y.mul_scalar(5.0))?;
    let tracked =
        Tensor::custom_op("scale5", &[&y], raw_out.clone(), |g| Ok(vec![Some(g.mul_scalar(5.0)?)]))?;
    folo_core::with_no_grad(|| raw_out.add_assign(&Tensor::ones([2])))?;
    assert!(matches!(
        tracked.backward_with(&Tensor::ones([2])),
        Err(Error::ModifiedInPlace { op: "scale5", .. })
    ));
    Ok(())
}
