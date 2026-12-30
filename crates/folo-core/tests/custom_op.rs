//! Public `Tensor::custom_op`, in-place `to_device_`, and unsupported fused call graph preservation.

use folo_core::rng::Rng;
use folo_core::testing::grad_check;
use folo_core::{Device, Error, Result, Tensor, no_grad};

fn fused_affine_silu(x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    let ((c, n), xs, sc, sh) =
        (x.dims2()?, x.to_vec::<f32>()?, scale.to_vec::<f32>()?, shift.to_vec::<f32>()?);
    let mut out = vec![0f32; c * n];
    for i in 0..c {
        for j in 0..n {
            let z = xs[i * n + j] * sc[i] + sh[i];
            out[i * n + j] = z / (1.0 + (-z).exp());
        }
    }
    let (xd, scd, shd) = (x.detach(), scale.detach(), shift.detach());
    Tensor::custom_op("fused_affine_silu", &[x, scale, shift], Tensor::from_vec(out, [c, n])?, move |g| {
        let z = xd.mul(&scd)?.add(&shd)?;
        let s = z.sigmoid()?;
        let dz = g.mul(&s.mul(&z.mul(&s.rsub_scalar(1.0)?)?.add_scalar(1.0)?)?)?;
        Ok(vec![Some(dz.mul(&scd)?), Some(dz.mul(&xd)?.sum(1, true)?), Some(dz.sum(1, true)?)])
    })
}

#[test]
fn custom_op_grad_and_semantics() -> Result<()> {
    let mut rng = Rng::seed(5);
    grad_check(
        |v| fused_affine_silu(&v[0], &v[1], &v[2]),
        &[
            Tensor::randn([3, 4], 0.0, 1.0, &mut rng),
            Tensor::randn([3, 1], 1.0, 0.3, &mut rng),
            Tensor::randn([3, 1], 0.0, 0.5, &mut rng),
        ],
    )?;

    let (x, out) = (Tensor::ones([2]).requires_grad_(), folo_core::with_no_grad(|| Tensor::full([2], 2.0)));
    let bad_bwd = |name, f: fn(&Tensor) -> Result<Vec<Option<Tensor>>>| -> Result<Result<folo_core::Grads>> {
        Ok(Tensor::custom_op(name, &[&x], out.clone(), f)?.sum_all()?.backward())
    };
    assert!(matches!(bad_bwd("bad", |g| Ok(vec![Some(g.clone()), None]))?, Err(Error::Autograd(_))));
    assert!(bad_bwd("bad_shape", |_| Ok(vec![Some(Tensor::ones([3]))]))?.is_err());
    assert!(
        !Tensor::custom_op("const", &[&Tensor::ones([2])], out.clone(), |_| Ok(vec![None]))?.requires_grad()
    );
    assert!(matches!(
        bad_bwd("u8_grad", |_| Ok(vec![Some(Tensor::from_slice(&[1u8, 1], [2])?)]))?,
        Err(Error::Autograd(_))
    ));

    let y = Tensor::custom_op("scale2", &[&x], out, |g| Ok(vec![Some(g.mul_scalar(2.0)?)]))?;
    let loss = y.sum_all()?;
    assert_eq!(loss.backward()?.get(&x).unwrap().to_vec::<f32>()?, [2.0, 2.0]);
    folo_core::with_no_grad(|| y.fill_assign(0.0))?;
    assert!(matches!(loss.backward(), Err(Error::ModifiedInPlace { .. })));

    // `custom_op_only_saved` version-checks ONLY `saved` (not `inputs` or `output`) and never pins `inputs`.
    let x2 = Tensor::from_slice(&[2.0f32, 3.0, 4.0], [3])?.requires_grad_();
    let act = x2.mul_scalar(2.0)?;
    let mask = Tensor::from_slice(&[0.5f32, -1.5, 2.0], [3])?;
    let m_saved = mask.detach();
    let y_raw = folo_core::with_no_grad(|| act.mul(&mask))?;
    let y_only = Tensor::custom_op_only_saved("mask_only", &[&act], &[&mask], y_raw.clone(), move |g| {
        Ok(vec![Some(g.mul(&m_saved)?)])
    })?;
    // `act` storage is NOT pinned by `y_only`: once `act` drops, a detached handle has unique ownership.
    let act_detached = act.detach();
    let loss_only = y_only.sum_all()?;
    drop(act);
    let owned = folo_core::with_no_grad(|| act_detached.try_into_unique_cpu_f32())
        .expect("custom_op_only_saved must not pin input storage");
    assert_eq!(owned, vec![4.0, 6.0, 8.0]);
    // Mutating `y_only` (output) does NOT invalidate `loss_only` because output was not in `saved`.
    folo_core::with_no_grad(|| y_only.fill_assign(99.0))?;
    assert_eq!(loss_only.backward()?.get(&x2).unwrap().to_vec::<f32>()?, [1.0, -3.0, 4.0]);
    // Mutating `mask` (which IS in `saved`) MUST fail with `ModifiedInPlace`.
    folo_core::with_no_grad(|| mask.fill_assign(0.0))?;
    assert!(matches!(loss_only.backward(), Err(Error::ModifiedInPlace { .. })));
    // Without grad or non-requiring input, no backward node is attached.
    let no_req = Tensor::custom_op_only_saved("mask_no_req", &[&Tensor::ones([3])], &[&mask], y_raw, |_| {
        Ok(vec![None])
    })?;
    assert!(!no_req.requires_grad());
    Ok(())
}

#[test]
fn to_device_in_place_and_unsupported_fused_calls() {
    use folo_core::backend::OptimStep;
    let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0], [3]).unwrap().requires_grad_();
    let id = t.id();
    t.to_device_(Device::Cpu).unwrap();
    assert!(matches!(t.to_device_(Device::Gpu(31)), Err(Error::BackendNotRegistered(Device::Gpu(31)))));
    assert_eq!((t.id(), t.device(), t.to_vec::<f32>().unwrap()), (id, Device::Cpu, vec![1.0, 2.0, 3.0]));
    assert!(t.mul_scalar(2.0).unwrap().to_device_(Device::Cpu).is_ok());
    assert!(matches!(t.mul_scalar(2.0).unwrap().to_device_(Device::Gpu(31)), Err(Error::Autograd(_))));

    let p = Tensor::from_slice(&[1.0f32, 2.0], [2]).unwrap().requires_grad_();
    let y = p.square().unwrap().sum_all().unwrap();
    {
        let _g = no_grad();
        let step = OptimStep::Sgd { lr: 0.1, momentum: 0.0, weight_decay: 0.0, nesterov: false };
        assert!(!p.optimizer_step_(&Tensor::ones([2]), &[], &step).unwrap());
    }
    assert!(y.backward().is_ok());
    let (x, rm, rv) = (Tensor::ones([2, 1, 2, 2]).requires_grad_(), Tensor::zeros([1]), Tensor::ones([1]));
    let z = rm.add(&x).unwrap().sum_all().unwrap();
    assert!(
        x.batch_norm_act_train(&Tensor::ones([1]), &Tensor::zeros([1]), 1e-3, None, Some((&rm, &rv, 0.1)))
            .unwrap()
            .is_none()
    );
    assert!(z.backward().is_ok());
}

#[test]
fn custom_op_never_records_on_the_callers_output_handle() -> Result<()> {
    let x = Tensor::ones([2]).requires_grad_();
    let double = |g: &Tensor| Ok(vec![Some(g.mul_scalar(2.0)?)]);
    let record = [
        |x: &Tensor, out: Tensor, f| Tensor::custom_op("op", &[x], out, f),
        |x: &Tensor, out: Tensor, f| Tensor::custom_op_only_saved("op", &[x], &[], out, f),
        |x: &Tensor, out: Tensor, f| Tensor::custom_op_no_saved("op", &[x], out, f),
    ];
    let constant = Tensor::ones([2]);
    for op in record {
        // A handle someone else holds stays a plain tensor; a leaf or a recorded output is cut from its graph.
        let (shared, leaf) = (Tensor::ones([2]), Tensor::ones([2]).requires_grad_());
        for out in [shared.clone(), leaf.clone(), leaf.mul_scalar(3.0)?] {
            let y = op(&x, out.clone(), double)?;
            assert!(y.id() != out.id() && y.same_storage(&out));
            let grads = y.sum_all()?.backward()?;
            assert_eq!((grads.len(), grads.get(&x).unwrap().to_vec::<f32>()?), (1, vec![2.0, 2.0]));
            assert!(!op(&constant, out, double)?.requires_grad());
        }
        assert!(!shared.requires_grad() && shared.is_leaf() && leaf.requires_grad() && leaf.is_leaf());
        // The only handle: the same storage comes back recorded.
        let y = op(&x, Tensor::ones([2]), double)?;
        assert!(y.requires_grad() && !y.is_leaf());
        assert_eq!(y.sum_all()?.backward()?.get(&x).unwrap().to_vec::<f32>()?, [2.0, 2.0]);
    }
    Ok(())
}
