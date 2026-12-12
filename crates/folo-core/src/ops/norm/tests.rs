use super::adaln::layer_norm_adaln_backward_composite;
use super::group_film::group_norm_film_act_backward_composite;
use crate::backend::{Backend, NormAct, View};
use crate::cpu::CpuBackend;
use crate::ops::test_mock::{MockF16Backend, assert_close};
use crate::rng::Rng;
use crate::testing::grad_check;
use crate::{CpuStorage, DType, Device, Error, Layout, Result, Storage, Tensor};

fn v1(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}

#[test]
fn norm_validation_aliasing_composite_and_edge_cases() -> Result<()> {
    let (s, x, bad_w, z) = (
        Tensor::scalar(1.0),
        Tensor::randn([2, 6], 0.0, 1.0, &mut Rng::seed(101)),
        Tensor::ones([5]),
        Tensor::zeros([2, 0]),
    );
    for r in [
        s.layer_norm(None, None, 1e-5),
        s.rms_norm(None, 1e-5),
        x.layer_norm(None, None, -1e-5),
        x.layer_norm(None, None, f32::NAN),
        x.rms_norm(None, f32::INFINITY),
        x.layer_norm(Some(&bad_w), None, 1e-5),
        x.layer_norm(None, Some(&bad_w), 1e-5),
        x.rms_norm(Some(&bad_w), 1e-5),
        z.layer_norm(None, None, 1e-5),
        z.rms_norm(None, 1e-5),
    ] {
        assert!(r.is_err());
    }

    let (empty, w, b) = (
        Tensor::zeros([0, 6]).requires_grad_(),
        Tensor::ones([6]).requires_grad_(),
        Tensor::zeros([6]).requires_grad_(),
    );
    let y = empty.layer_norm(Some(&w), Some(&b), 1e-5)?;
    let g = y.backward_with(&Tensor::zeros([0, 6]))?;
    assert_eq!(
        (y.dims(), v1(g.get(&w).unwrap()), v1(g.get(&b).unwrap())),
        (&[0, 6][..], vec![0.0; 6], vec![0.0; 6])
    );

    let v = Tensor::from_slice(&[1.0f32, 2., 3., 4.], [4])?.requires_grad_();
    assert_eq!(v.layer_norm(Some(&v), Some(&v), 1e-5)?.sum_all()?.backward()?.get(&v).unwrap().dims(), &[4]);
    assert_eq!(v.rms_norm(Some(&v), 1e-5)?.sum_all()?.backward()?.get(&v).unwrap().dims(), &[4]);

    let mut rng = Rng::seed(102);
    let (x, w, b, eps) = (
        Tensor::randn([4, 3, 19], 0.2, 1.5, &mut rng),
        Tensor::randn([19], 1.0, 0.3, &mut rng),
        Tensor::randn([19], 0.0, 0.2, &mut rng),
        1e-5,
    );
    let diff = x.sub(&x.mean(-1, true)?)?;
    let ref_ln = diff.mul(&diff.square()?.mean(-1, true)?.add_scalar(eps)?.rsqrt()?)?.mul(&w)?.add(&b)?;
    let ref_rms = x.mul(&x.square()?.mean(-1, true)?.add_scalar(eps)?.rsqrt()?)?.mul(&w)?;
    assert_close(&x.layer_norm(Some(&w), Some(&b), eps)?, &ref_ln, 1e-5, "ln");
    assert_close(&x.rms_norm(Some(&w), eps)?, &ref_rms, 1e-5, "rms");

    let (x8, w1, s1) = (
        Storage::Cpu(CpuStorage::F32(vec![1.0; 8])),
        Storage::Cpu(CpuStorage::F32(vec![1.0])),
        Storage::Cpu(CpuStorage::F32(vec![1.0])),
    );
    let (lx8, lw1, ls1) = (Layout::contiguous([8]), Layout::contiguous([1]), Layout::contiguous([1]));
    let (vx, vw, vs) = (View::new(&x8, &lx8), View::new(&w1, &lw1), View::new(&s1, &ls1));
    assert!(
        CpuBackend.rms_norm(vx, Some(vw), 1e-5).is_err()
            && CpuBackend.layer_norm(vx, Some(vw), None, 1e-5).is_err()
    );
    assert!(CpuBackend.rms_norm_backward(vx, vw, None, vs, false).is_err());

    // Post-forward requires_grad toggles.
    let (x, w, b) = (
        Tensor::randn([3, 8], 0.0, 1.0, &mut Rng::seed(103)).requires_grad_(),
        Tensor::ones([8]),
        Tensor::zeros([8]),
    );
    let (y_ln, y_rms) = (x.layer_norm(Some(&w), Some(&b), 1e-5)?, x.rms_norm(Some(&w), 1e-5)?);
    w.set_requires_grad(true);
    b.set_requires_grad(true);
    let g_ln = y_ln.sum_all()?.backward()?;
    assert!(
        g_ln.get(&w).is_none() && g_ln.get(&b).is_none() && y_rms.sum_all()?.backward()?.get(&w).is_none()
    );
    let (y_ln2, y_rms2) = (x.layer_norm(Some(&w), Some(&b), 1e-5)?, x.rms_norm(Some(&w), 1e-5)?);
    let g_ln2 = y_ln2.sum_all()?.backward()?;
    assert!(
        g_ln2.get(&w).is_some() && g_ln2.get(&b).is_some() && y_rms2.sum_all()?.backward()?.get(&w).is_some()
    );
    w.set_requires_grad(false);
    let g_ln3 = y_ln2.sum_all()?.backward()?;
    assert!(
        g_ln3.get(&w).is_none() && g_ln3.get(&b).is_some() && y_rms2.sum_all()?.backward()?.get(&w).is_none()
    );

    let big = Tensor::from_slice(&[100_000_000.0f32, 100_000_008.0], [2])?.requires_grad_();
    assert_eq!(v1(big.var(0, false, false)?.backward()?.get(&big).unwrap()), [-4.0, 4.0]);
    let dx = v1(big.layer_norm(None, None, 0.0)?.sum_all()?.backward()?.get(&big).unwrap());
    assert!((dx[0] + dx[1]).abs() < 1e-6 && (dx[0] - 0.088_388_35).abs() < 1e-5, "{dx:?}");
    for val in [1e20f32, 1e-23] {
        let t1 = Tensor::from_slice(&[val], [1])?;
        assert!((t1.rms_norm(None, 0.0)?.item::<f32>()? - 1.0).abs() < 1e-6);
        assert!((super::scaled_normalize(&t1, 0.0)?.item::<f32>()? - 1.0).abs() < 1e-6);
        let t2 = v1(&Tensor::from_slice(&[val, -val], [2])?.layer_norm(None, None, 0.0)?);
        assert!((t2[0] - 1.0).abs() < 1e-6 && (t2[1] + 1.0).abs() < 1e-6);
    }

    let (xf32, wf32) = (Tensor::ones([2, 4]), Tensor::ones([4]));
    let (xf16, wf16, bf16) =
        (xf32.to_dtype(DType::F16)?, wf32.to_dtype(DType::F16)?, Tensor::zeros([4]).to_dtype(DType::F16)?);
    for r in [
        xf32.layer_norm(Some(&wf16), None, 1e-5),
        xf32.layer_norm(None, Some(&bf16), 1e-5),
        xf32.rms_norm(Some(&wf16), 1e-5),
        xf16.layer_norm(Some(&wf32), None, 1e-5),
        xf16.rms_norm(Some(&wf32), 1e-5),
    ] {
        assert!(matches!(r, Err(Error::DTypeMismatch { .. })));
    }
    Ok(())
}

#[test]
fn group_norm_validation_empty_batch_and_composite_backward() -> Result<()> {
    let mut rng = Rng::seed(201);
    let (x, bad_w) = (Tensor::randn([2, 6, 3, 4], 0.1, 1.2, &mut rng), Tensor::ones([5]));
    for r in [
        Tensor::zeros([2, 6, 3]).group_norm(2, None, None, 1e-5),
        x.group_norm(0, None, None, 1e-5),
        x.group_norm(4, None, None, 1e-5),
        Tensor::zeros([2, 0, 3, 4]).group_norm(1, None, None, 1e-5),
        Tensor::zeros([2, 6, 0, 4]).group_norm(2, None, None, 1e-5),
        x.group_norm(2, None, None, -1e-5),
        x.group_norm(2, None, None, f32::NAN),
        x.group_norm(2, Some(&bad_w), None, 1e-5),
        x.group_norm(2, None, Some(&bad_w), 1e-5),
    ] {
        assert!(r.is_err());
    }
    assert!(matches!(
        x.group_norm(2, Some(&Tensor::ones([6]).to_dtype(DType::F16)?), None, 1e-5),
        Err(Error::DTypeMismatch { .. })
    ));

    let (empty, w, b) = (
        Tensor::zeros([0, 6, 3, 4]).requires_grad_(),
        Tensor::ones([6]).requires_grad_(),
        Tensor::zeros([6]).requires_grad_(),
    );
    let y = empty.group_norm(2, Some(&w), Some(&b), 1e-5)?;
    let g = y.backward_with(&Tensor::zeros([0, 6, 3, 4]))?;
    assert_eq!(
        (y.dims(), v1(g.get(&w).unwrap()), v1(g.get(&b).unwrap())),
        (&[0, 6, 3, 4][..], vec![0.0; 6], vec![0.0; 6])
    );

    let (w, b, go) = (
        Tensor::randn([6], 1.0, 0.3, &mut rng).requires_grad_(),
        Tensor::randn([6], 0.0, 0.2, &mut rng).requires_grad_(),
        Tensor::randn([2, 6, 3, 4], 0.0, 1.0, &mut rng),
    );
    let xl = x.detach().requires_grad_();
    let gr = xl.group_norm(2, Some(&w), Some(&b), 1e-5)?.backward_with(&go)?;
    let xg = x.reshape([4, 36])?;
    let mean = xg.mean(-1, false)?.reshape([4, 1])?;
    let rstd = xg.sub(&mean)?.square()?.mean(-1, false)?.add_scalar(1e-5)?.rsqrt()?.reshape([4, 1])?;
    let stats = Tensor::cat(&[&mean, &rstd, &Tensor::ones([4, 1])], 1)?;
    let comp =
        super::group_norm_backward_composite(&x, &go, 2, Some(&w), Some(&b), &stats, (true, true, true))?;
    for (i, want) in [gr.get(&xl).unwrap(), gr.get(&w).unwrap(), gr.get(&b).unwrap()].into_iter().enumerate()
    {
        assert_close(comp[i].as_ref().unwrap(), want, 1e-5, "gn_comp");
    }
    let comp_aff =
        super::group_norm_backward_composite(&x, &go, 2, Some(&w), Some(&b), &stats, (false, true, true))?;
    assert!(comp_aff[0].is_none());
    assert_close(comp_aff[1].as_ref().unwrap(), gr.get(&w).unwrap(), 1e-5, "gn_aff_w");
    assert_close(comp_aff[2].as_ref().unwrap(), gr.get(&b).unwrap(), 1e-5, "gn_aff_b");

    let empty_comp = super::group_norm_backward_composite(
        &Tensor::zeros([0, 6, 3, 4]),
        &Tensor::zeros([0, 6, 3, 4]),
        2,
        Some(&w),
        Some(&b),
        &Tensor::zeros([0, 3]),
        (true, true, true),
    )?;
    assert_eq!(
        (
            empty_comp[0].as_ref().unwrap().dims(),
            v1(empty_comp[1].as_ref().unwrap()),
            v1(empty_comp[2].as_ref().unwrap())
        ),
        (&[0, 6, 3, 4][..], vec![0.0; 6], vec![0.0; 6])
    );
    Ok(())
}

#[test]
fn group_norm_film_act_validation_gradcheck_and_composite_backward() -> Result<()> {
    let mut rng = Rng::seed(301);
    let (x, w, b, fs, fb, go) = (
        Tensor::randn([2, 4, 2, 3], 0.1, 0.9, &mut rng),
        Tensor::randn([4], 1.0, 0.25, &mut rng),
        Tensor::randn([4], 0.0, 0.2, &mut rng),
        Tensor::randn([2, 4], 0.0, 0.3, &mut rng),
        Tensor::randn([2, 4], 0.0, 0.3, &mut rng),
        Tensor::randn([2, 4, 2, 3], 0.0, 1.0, &mut rng),
    );
    assert!(
        x.group_norm_film_act(2, None, None, Some(&Tensor::zeros([2, 5])), None, 1e-5, NormAct::Gelu)
            .is_err()
    );
    assert!(
        x.group_norm_film_act(2, None, None, None, Some(&Tensor::zeros([2, 4, 2, 1])), 1e-5, NormAct::Silu)
            .is_err()
    );
    assert!(matches!(
        x.group_norm_film_act(2, None, None, Some(&fs.to_dtype(DType::F16)?), None, 1e-5, NormAct::Gelu),
        Err(Error::DTypeMismatch { .. })
    ));

    let xg = x.reshape([4, 12])?;
    let mean = xg.mean(-1, false)?.reshape([4, 1])?;
    let rstd = xg.sub(&mean)?.square()?.mean(-1, false)?.add_scalar(1e-5)?.rsqrt()?.reshape([4, 1])?;
    let stats = Tensor::cat(&[&mean, &rstd, &Tensor::ones([4, 1])], 1)?;
    let (fs4, fb4) = (fs.reshape([2, 4, 1, 1])?, fb.reshape([2, 4, 1, 1])?);
    for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
        grad_check(
            |xs| xs[0].group_norm_act(2, Some(&xs[1]), Some(&xs[2]), 1e-5, act),
            &[x.clone(), w.clone(), b.clone()],
        )?;
        for (s_in, b_in) in [(&fs, &fb), (&fs4, &fb4)] {
            grad_check(
                |xs| {
                    xs[0].group_norm_film_act(
                        2,
                        Some(&xs[1]),
                        Some(&xs[2]),
                        Some(&xs[3]),
                        Some(&xs[4]),
                        1e-5,
                        act,
                    )
                },
                &[x.clone(), w.clone(), b.clone(), s_in.clone(), b_in.clone()],
            )?;
        }
        let (xl, wl, bl, fsl, fbl) = (
            x.detach().requires_grad_(),
            w.detach().requires_grad_(),
            b.detach().requires_grad_(),
            fs.detach().requires_grad_(),
            fb.detach().requires_grad_(),
        );
        let gr = xl
            .group_norm_film_act(2, Some(&wl), Some(&bl), Some(&fsl), Some(&fbl), 1e-5, act)?
            .backward_with(&go)?;
        let comp = group_norm_film_act_backward_composite(
            &x,
            &go,
            2,
            Some(&w),
            Some(&b),
            Some(&fs),
            Some(&fb),
            &stats,
            act,
            [true; 5],
        )?;
        for (i, want) in [&xl, &wl, &bl, &fsl, &fbl].into_iter().map(|t| gr.get(t).unwrap()).enumerate() {
            let got = comp[i].as_ref().unwrap();
            assert_eq!(got.dims(), want.dims());
            assert_close(got, want, 1e-5, "gn_film_comp");
        }
    }

    let (empty, wl, bl, fsl, fbl) = (
        Tensor::zeros([0, 4, 2, 3]).requires_grad_(),
        Tensor::ones([4]).requires_grad_(),
        Tensor::zeros([4]).requires_grad_(),
        Tensor::zeros([0, 4]).requires_grad_(),
        Tensor::zeros([0, 4, 1, 1]).requires_grad_(),
    );
    let y0 =
        empty.group_norm_film_act(2, Some(&wl), Some(&bl), Some(&fsl), Some(&fbl), 1e-5, NormAct::Gelu)?;
    let g0 = y0.backward_with(&Tensor::zeros([0, 4, 2, 3]))?;
    assert_eq!(
        (
            y0.dims(),
            v1(g0.get(&wl).unwrap()),
            v1(g0.get(&bl).unwrap()),
            g0.get(&fsl).unwrap().dims(),
            g0.get(&fbl).unwrap().dims()
        ),
        (&[0, 4, 2, 3][..], vec![0.0; 4], vec![0.0; 4], &[0, 4][..], &[0, 4, 1, 1][..])
    );
    let comp0 = group_norm_film_act_backward_composite(
        &empty,
        &Tensor::zeros([0, 4, 2, 3]),
        2,
        Some(&wl),
        Some(&bl),
        Some(&fsl),
        Some(&fbl),
        &Tensor::zeros([0, 3]),
        NormAct::Silu,
        [true; 5],
    )?;
    assert_eq!(
        (
            comp0[0].as_ref().unwrap().dims(),
            v1(comp0[1].as_ref().unwrap()),
            v1(comp0[2].as_ref().unwrap()),
            comp0[3].as_ref().unwrap().dims(),
            comp0[4].as_ref().unwrap().dims()
        ),
        (&[0, 4, 2, 3][..], vec![0.0; 4], vec![0.0; 4], &[0, 4][..], &[0, 4, 1, 1][..])
    );
    Ok(())
}

#[test]
fn f16_backend_with_f32_only_norm_hooks_falls_back_cleanly() -> Result<()> {
    let dev = Device::Gpu(47);
    MockF16Backend::register(dev)?;
    let mut rng = Rng::seed(205);
    let r_f16 = |dims: &[usize], rng: &mut Rng| -> Result<Tensor> {
        Tensor::randn(dims, 0.0, 1.0, rng).to_dtype(DType::F16)?.to_dtype(DType::F32)
    };
    let (x2, w2, b2, g2) = (
        r_f16(&[2, 6], &mut rng)?,
        Tensor::randn([6], 1.0, 0.2, &mut rng),
        Tensor::randn([6], 0.0, 0.2, &mut rng),
        Tensor::randn([2, 6], 0.0, 1.0, &mut rng),
    );
    let (x4, g4, fs2, fb2) = (
        r_f16(&[2, 6, 2, 2], &mut rng)?,
        Tensor::randn([2, 6, 2, 2], 0.0, 1.0, &mut rng),
        Tensor::randn([2, 6], 0.0, 0.2, &mut rng),
        Tensor::randn([2, 6], 0.0, 0.2, &mut rng),
    );
    let (x3, g3) = (r_f16(&[2, 3, 6], &mut rng)?, Tensor::randn([2, 3, 6], 0.0, 1.0, &mut rng));
    let lift = |t: &Tensor, dt: DType| -> Result<Tensor> {
        Ok(t.to_device(dev)?.to_dtype(dt)?.detach().requires_grad_())
    };

    let check =
        |y: Tensor, y_ref: Tensor, g: &Tensor, x_l: &Tensor, params: &[&Tensor], tag: &str| -> Result<()> {
            assert_eq!(y.dtype(), DType::F16, "{tag}");
            assert_close(&y, &y_ref, 3e-3, tag);
            let gr = y.backward_with(&g.to_device(dev)?.to_dtype(DType::F16)?)?;
            assert_eq!(gr.get(x_l).unwrap().dtype(), DType::F16, "{tag} dx");
            for p in params {
                assert_eq!(gr.get(p).unwrap().dtype(), DType::F32, "{tag} dp");
            }
            Ok(())
        };

    let (x_ln, w_ln, b_ln) = (lift(&x2, DType::F16)?, lift(&w2, DType::F32)?, lift(&b2, DType::F32)?);
    check(
        x_ln.layer_norm(Some(&w_ln), Some(&b_ln), 1e-5)?,
        x2.layer_norm(Some(&w2), Some(&b2), 1e-5)?,
        &g2,
        &x_ln,
        &[&w_ln, &b_ln],
        "ln",
    )?;

    let (x_r, w_r) = (lift(&x2, DType::F16)?, lift(&w2, DType::F32)?);
    check(x_r.rms_norm(Some(&w_r), 1e-5)?, x2.rms_norm(Some(&w2), 1e-5)?, &g2, &x_r, &[&w_r], "rms")?;

    let (x_g, w_g, b_g) = (lift(&x4, DType::F16)?, lift(&w2, DType::F32)?, lift(&b2, DType::F32)?);
    check(
        x_g.group_norm(2, Some(&w_g), Some(&b_g), 1e-5)?,
        x4.group_norm(2, Some(&w2), Some(&b2), 1e-5)?,
        &g4,
        &x_g,
        &[&w_g, &b_g],
        "gn",
    )?;

    let (x_f, w_f, b_f, fs_f, fb_f) = (
        lift(&x4, DType::F16)?,
        lift(&w2, DType::F32)?,
        lift(&b2, DType::F32)?,
        lift(&fs2, DType::F32)?,
        lift(&fb2, DType::F32)?,
    );
    check(
        x_f.group_norm_film_act(2, Some(&w_f), Some(&b_f), Some(&fs_f), Some(&fb_f), 1e-5, NormAct::Gelu)?,
        x4.group_norm_film_act(2, Some(&w2), Some(&b2), Some(&fs2), Some(&fb2), 1e-5, NormAct::Gelu)?,
        &g4,
        &x_f,
        &[&w_f, &b_f, &fs_f, &fb_f],
        "gn_film",
    )?;

    let (x_a, w_a, b_a, sc_a, sh_a) = (
        lift(&x3, DType::F16)?,
        lift(&w2, DType::F32)?,
        lift(&b2, DType::F32)?,
        lift(&fs2, DType::F32)?,
        lift(&fb2, DType::F32)?,
    );
    check(
        x_a.layer_norm_adaln(Some(&w_a), Some(&b_a), Some(&sc_a), Some(&sh_a), 1e-5)?,
        x3.layer_norm_adaln(Some(&w2), Some(&b2), Some(&fs2), Some(&fb2), 1e-5)?,
        &g3,
        &x_a,
        &[&w_a, &b_a, &sc_a, &sh_a],
        "adaln",
    )?;
    Ok(())
}

#[test]
fn layer_norm_adaln_validation_empty_strided_and_grad_check() -> Result<()> {
    let mut rng = Rng::seed(209);
    let x = Tensor::randn([2, 3, 6], 0.1, 1.0, &mut rng);
    for r in [
        Tensor::randn([6], 0.0, 1.0, &mut rng).layer_norm_adaln(None, None, None, None, 1e-5),
        x.layer_norm_adaln(None, None, Some(&Tensor::zeros([3, 6])), None, 1e-5),
        x.layer_norm_adaln(None, None, None, Some(&Tensor::zeros([2, 2, 6])), 1e-5),
        x.layer_norm_adaln(None, None, Some(&Tensor::zeros([2, 5])), None, 1e-5),
        x.layer_norm_adaln(None, None, None, None, -1e-5),
    ] {
        assert!(r.is_err());
    }
    assert!(matches!(
        x.layer_norm_adaln(None, None, Some(&Tensor::zeros([2, 6]).to_dtype(DType::F16)?), None, 1e-5),
        Err(Error::DTypeMismatch { .. })
    ));

    for (x_shape, m_shape) in [([0, 3, 6], [0, 6]), ([2, 0, 6], [2, 6])] {
        let (ex, ew, eb, esc, esh) = (
            Tensor::zeros(x_shape).requires_grad_(),
            Tensor::ones([6]).requires_grad_(),
            Tensor::zeros([6]).requires_grad_(),
            Tensor::zeros(m_shape).requires_grad_(),
            Tensor::zeros(m_shape).requires_grad_(),
        );
        let ey = ex.layer_norm_adaln(Some(&ew), Some(&eb), Some(&esc), Some(&esh), 1e-5)?;
        let egr = ey.backward_with(&Tensor::zeros(x_shape))?;
        assert_eq!(
            (
                ey.dims(),
                v1(egr.get(&ew).unwrap()),
                v1(egr.get(&eb).unwrap()),
                v1(egr.get(&esc).unwrap()),
                v1(egr.get(&esh).unwrap())
            ),
            (&x_shape[..], vec![0.0; 6], vec![0.0; 6], vec![0.0; m_shape[0] * 6], vec![0.0; m_shape[0] * 6])
        );
    }

    let (w, b, proj6, coeff) = (
        Tensor::randn([6], 1.0, 0.25, &mut rng),
        Tensor::randn([6], 0.0, 0.25, &mut rng),
        Tensor::randn([2, 36], 0.0, 0.25, &mut rng),
        Tensor::randn([2, 3, 6], 0.0, 1.0, &mut rng),
    );
    grad_check(
        |xs| {
            let (sh, sc) =
                (xs[1].narrow(1, 0, 6)?.reshape([2, 1, 6])?, xs[1].narrow(1, 6, 6)?.reshape([2, 1, 6])?);
            xs[0].layer_norm_adaln(None, None, Some(&sc), Some(&sh), 1e-5)?.mul(&coeff)?.sum_all()
        },
        &[x.clone(), proj6.clone()],
    )?;
    grad_check(
        |xs| {
            let (sc, sh) = (xs[3].narrow(1, 0, 6)?, xs[3].narrow(1, 6, 6)?);
            xs[0]
                .layer_norm_adaln(Some(&xs[1]), Some(&xs[2]), Some(&sc), Some(&sh), 1e-5)?
                .mul(&coeff)?
                .sum_all()
        },
        &[x.clone(), w.clone(), b.clone(), proj6.clone()],
    )?;
    let (xt, sc, sh) = (
        Tensor::randn([3, 2, 6], 0.0, 1.0, &mut rng),
        Tensor::randn([2, 6], 0.0, 0.25, &mut rng),
        Tensor::randn([2, 6], 0.0, 0.25, &mut rng),
    );
    grad_check(
        |xs| {
            xs[0]
                .transpose(0, 1)?
                .layer_norm_adaln(None, None, Some(&xs[1]), Some(&xs[2]), 1e-5)?
                .mul(&coeff)?
                .sum_all()
        },
        &[xt, sc.clone(), sh.clone()],
    )?;
    let (x2, c2) = (Tensor::randn([2, 6], 0.0, 1.0, &mut rng), Tensor::randn([2, 6], 0.0, 1.0, &mut rng));
    grad_check(
        |xs| xs[0].layer_norm_adaln(None, None, Some(&xs[1]), Some(&xs[2]), 1e-5)?.mul(&c2)?.sum_all(),
        &[x2, sc.clone(), sh.clone()],
    )?;

    let (xr, wr, br, scr, shr) = (
        x.detach().requires_grad_(),
        w.detach().requires_grad_(),
        b.detach().requires_grad_(),
        sc.detach().requires_grad_(),
        sh.detach().requires_grad_(),
    );
    let gr =
        xr.layer_norm_adaln(Some(&wr), Some(&br), Some(&scr), Some(&shr), 1e-5)?.backward_with(&coeff)?;
    let mean = x.mean(-1, true)?;
    let rstd = x.sub(&mean)?.square()?.mean(-1, true)?.add_scalar(1e-5)?.rsqrt()?;
    let stats = Tensor::cat(&[mean.reshape([6, 1])?, rstd.reshape([6, 1])?], 1)?;
    let comp = layer_norm_adaln_backward_composite(
        &x,
        &coeff,
        Some(&w),
        Some(&b),
        Some(&sc),
        Some(&sh),
        &stats,
        [true; 5],
    )?;
    for (i, want) in [&xr, &wr, &br, &scr, &shr].into_iter().map(|t| gr.get(t).unwrap()).enumerate() {
        assert_close(comp[i].as_ref().unwrap(), want, 1e-5, "adaln_comp");
    }
    Ok(())
}
