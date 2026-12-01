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

    let x = Tensor::ones([2]).requires_grad_();
    let out = folo_core::with_no_grad(|| x.mul_scalar(2.0))?;
    assert!(matches!(
        Tensor::custom_op("bad", &[&x], out.clone(), |g| Ok(vec![Some(g.clone()), None]))?
            .sum_all()?
            .backward(),
        Err(Error::Autograd(_))
    ));
    assert!(
        Tensor::custom_op("bad_shape", &[&x], out.clone(), |_| Ok(vec![Some(Tensor::ones([3]))]))?
            .sum_all()?
            .backward()
            .is_err()
    );
    assert!(
        !Tensor::custom_op("const", &[&Tensor::ones([2])], out.clone(), |_| Ok(vec![None]))?.requires_grad()
    );
    assert!(matches!(
        Tensor::custom_op("u8_grad", &[&x], x.detach(), |_| Ok(vec![Some(Tensor::from_slice(
            &[1u8, 1],
            [2]
        )?)]))?
        .sum_all()?
        .backward(),
        Err(Error::Autograd(_))
    ));

    let y = Tensor::custom_op("scale2", &[&x], out, |g| Ok(vec![Some(g.mul_scalar(2.0)?)]))?;
    let loss = y.sum_all()?;
    assert_eq!(loss.backward()?.get(&x).unwrap().to_vec::<f32>()?, [2.0, 2.0]);
    folo_core::with_no_grad(|| y.fill_assign(0.0))?;
    assert!(matches!(loss.backward(), Err(Error::ModifiedInPlace { .. })));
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
