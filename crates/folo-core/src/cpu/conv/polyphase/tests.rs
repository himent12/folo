use super::*;
use crate::cpu::test_support::{
    assert_bits_eq, assert_close_aff, to_f32, with_threads, with_threads_no_grad,
};
use crate::{Conv2dParams, UnaryOp, no_grad, rng::Rng};

const S2P1: Conv2dParams = Conv2dParams { stride: [2; 2], padding: [1; 2], dilation: [1; 2], groups: 1 };

fn assert_polyphase_matches(xs: &[&Tensor], w: &Tensor, b: &Tensor, tag: &str) -> Result<Vec<f32>> {
    let direct = if xs.len() == 1 {
        to_f32(&xs[0].conv2d_with(w, Some(b), &S2P1)?.silu()?)
    } else {
        to_f32(&Tensor::cat(xs, 1)?.conv2d_with(w, Some(b), &S2P1)?.silu()?)
    };
    let fast = to_f32(&try_conv2d_act_cat_polyphase(xs, w, b, &S2P1)?.expect(tag));
    let auto = to_f32(&if xs.len() == 1 {
        xs[0].conv2d_act(w, Some(b), &S2P1, Some(UnaryOp::Silu))?
    } else {
        Tensor::conv2d_act_cat(xs, w, Some(b), &S2P1, Some(UnaryOp::Silu))?
    });
    assert_bits_eq(&auto, &fast, tag);
    assert_close_aff(&auto, &direct, 3e-5, 1e-5, tag);
    Ok(fast)
}

/// All 25 × 9 pairs of spatial basis vectors, with nine output channels for the kernel taps.
#[test]
fn basis_vectors_land_at_the_requested_stride() {
    if !has_avx2_fma() {
        return;
    }
    let (grid, mut f) = (Grid { c: 1, o: 9, h: 8, w: 8 }, [0f32; 81]);
    (0..9).for_each(|i| f[10 * i] = 1.);
    let u = PolyphaseFilter::new(&f, 9, 1).unwrap();
    for p in 0..64 {
        let (mut x, mut y) = ([0.; 64], [f32::NAN; 144]);
        x[p] = 1.;
        assert!(grid.compute(PlanesSrc::Slices(&[&x[..]]), WeightsSrc::Slice(&f), &u, &[0.; 9], &mut y));
        for (i, &value) in y.iter().enumerate() {
            let (tap, oy, ox) = (i / 16, (i / 4) % 4, i % 4);
            let hit = 2 * oy + tap / 3 == p / 8 + 1 && 2 * ox + tap % 3 == p % 8 + 1;
            let expected = if hit { 1. / (1. + (-1f32).exp()) } else { 0. };
            assert!((value - expected).abs() < 2e-6, "input {p}, tap {tap}, ({oy},{ox}) = {value}");
        }
    }
}

#[test]
fn matches_fused_convolution_across_workers_row_tails_and_weight_updates() -> Result<()> {
    if !has_avx2_fma() {
        return Ok(());
    }
    let mut rng = Rng::seed(2316);
    #[rustfmt::skip]
    let shapes = [
        (16, 32, 192, 320), (64, 64, 92, 156), (128, 128, 80, 80), (256, 384, 40, 40),
        (256, 384, 24, 40), (256, 256, 48, 80), (384, 512, 40, 44),
    ];
    for (idx, (c, o, h, w)) in shapes.into_iter().enumerate() {
        let x = if idx % 2 == 0 {
            Tensor::randn([1, c, h, w], 0., 0.5, &mut rng)
        } else {
            Tensor::randn([1, c, h, w + 1], 0., 0.5, &mut rng).narrow(3, 1, w)?
        };
        let weight = Tensor::randn([o, c, 3, 3], 0., 0.025, &mut rng);
        let bias = if idx % 2 == 0 {
            Tensor::randn([o], 0., 0.3, &mut rng)
        } else {
            Tensor::randn([o + 1], 0., 0.3, &mut rng).narrow(0, 1, o)?
        };
        let run = |workers| {
            with_threads_no_grad(workers, || {
                try_downsample_silu(&x, &weight, &bias)?.expect("eligible downsampling grid").to_vec::<f32>()
            })
        };
        assert!(try_downsample_silu(&x, &weight, &bias)?.is_none());
        let _ng = no_grad();
        let expected = to_f32(&x.conv2d_with(&weight, Some(&bias), &S2P1)?.silu()?);
        let actual = run(4)?;
        assert_close_aff(&actual, &expected, 3e-5, 1e-5, &format!("{c}->{o} {h}x{w}"));
        let auto = to_f32(&x.conv2d_act(&weight, Some(&bias), &S2P1, Some(UnaryOp::Silu))?);
        assert_bits_eq(&actual, &auto, "auto");
        if c == 64 || (c == 256 && h == 40) {
            for workers in [1, 8, 28] {
                assert_bits_eq(&run(workers)?, &actual, &format!("{c}->{o} {h}x{w} {workers}t"));
            }
        }
        if c == 256 && h == 24 {
            crate::cpu::poison_uninit(true);
            let poisoned = run(8);
            crate::cpu::poison_uninit(false);
            assert_bits_eq(&poisoned?, &actual, "poisoned");
        }
        if c == 64 {
            weight.copy_from(&Tensor::zeros([o, c, 3, 3]))?;
            bias.copy_from(&Tensor::zeros([o]))?;
            assert!(run(4)?.iter().all(|&v| v == 0.));
        }
    }
    Ok(())
}

#[test]
fn admission_uses_all_channels_across_worker_partitions() {
    if !has_avx2_fma() {
        return;
    }
    let (grid, mut w, mut x) = (Grid { c: 2, o: 1, h: 16, w: 128 }, [0.; 18], vec![0.; 2 * 16 * 128]);
    (w[4], w[13], x[0], x[16 * 128 + 14 * 128]) = (1., 1., 300., 300.);
    let filter = PolyphaseFilter::new(&w, 1, 2).unwrap();
    let planes: Vec<&[f32]> = x.chunks_exact(grid.h * grid.w).collect();
    for workers in [1, 4] {
        let mut y = vec![0.; 8 * 64];
        assert!(!with_threads(workers, || {
            grid.compute(PlanesSrc::Slices(&planes), WeightsSrc::Slice(&w), &filter, &[0.], &mut y)
        }));
    }
}

#[test]
fn finite_cancellation_in_inputs_and_weights_falls_back() -> Result<()> {
    if !has_avx2_fma() {
        return Ok(());
    }
    let _ng = no_grad();
    let (x, w, bias) = (Tensor::zeros([1, 64, 96, 160]), Tensor::zeros([64, 64, 3, 3]), Tensor::zeros([64]));
    let check = || -> Result<()> {
        assert!(try_downsample_silu(&x, &w, &bias)?.is_none());
        let y = x.conv2d_act(&w, Some(&bias), &S2P1, Some(UnaryOp::Silu))?.with_f32_slice(|a| a[2])?;
        assert!((y - 1. / (1. + (-1f32).exp())).abs() < 2e-6);
        Ok(())
    };
    let big = (1 << 26) as f32;
    x.update_f32(|a| (a[3], a[5]) = (1., big))?;
    w.update_f32(|g| g[3] = 1.)?;
    check()?;
    w.update_f32(|g| (g[3], g[12]) = (0., 1.))?;
    assert!(try_downsample_silu(&x, &w, &bias)?.is_some());
    x.update_f32(|a| (a[3], a[5]) = (0., 1.))?;
    w.update_f32(|g| (g[12], g[3], g[5]) = (0., big, 1.))?;
    check()?;
    x.update_f32(|a| {
        a.as_chunks_mut::<{ 96 * 160 }>().0.iter_mut().for_each(|ch| (ch[3], ch[5]) = (1.75e-6, 64.))
    })?;
    w.update_f32(|g| {
        g.fill(0.);
        g.as_chunks_mut::<9>().0[..64].iter_mut().for_each(|row| row[3] = 1.);
    })?;
    assert!(try_downsample_silu(&x, &w, &bias)?.is_none());
    assert!(x.conv2d_act(&w, Some(&bias), &S2P1, Some(UnaryOp::Silu))?.with_f32_slice(|a| a[2])? > 5e-5);
    Ok(())
}

#[test]
fn repeated_small_terms_use_ordinary_tap_order() -> Result<()> {
    if !has_avx2_fma() {
        return Ok(());
    }
    let _ng = no_grad();
    for (c, o, h, w) in
        [(16, 32, 160, 320), (16, 32, 180, 300), (64, 64, 96, 160), (128, 128, 80, 80), (256, 256, 40, 40)]
    {
        let (x, wt, bias) = (Tensor::zeros([1, c, h, w]), Tensor::zeros([o, c, 3, 3]), Tensor::zeros([o]));
        x.update_f32(|a| {
            for ch in a.chunks_exact_mut(h * w) {
                for j in 0..8 {
                    let off = 4 * j * w + 4 * j;
                    (ch[off + 3], ch[off + 5]) = (14e-6, 448. / c as f32);
                }
            }
        })?;
        wt.update_f32(|a| a[..c * 9].as_chunks_mut::<9>().0.iter_mut().for_each(|row| row[3] = 1.))?;
        let actual =
            to_f32(&try_downsample_silu(&x, &wt, &bias)?.expect("sparse suspect tiles should recover"));
        let reference = to_f32(&x.conv2d_with(&wt, Some(&bias), &S2P1)?.silu()?);
        for j in 0..8 {
            let i = 2 * j * (w / 2) + 2 * j + 2;
            assert!((actual[i] - reference[i]).abs() < 1e-6 && actual[i] > 0.0001, "c={c} j={j}");
        }
        x.update_f32(|a| a.fill(28.))?;
        assert!(try_downsample_silu(&x, &wt, &bias)?.is_none());
    }
    Ok(())
}

#[test]
fn unsupported_shapes_and_transform_overflow_fall_back() -> Result<()> {
    let _ng = no_grad();
    let (x, w, b) = (Tensor::zeros([1, 64, 96, 160]), Tensor::zeros([64, 64, 3, 3]), Tensor::zeros([64]));
    for bad in [
        Tensor::zeros([1, 64, 48, 48]),
        Tensor::zeros([2, 64, 96, 160]),
        Tensor::zeros([1, 64, 95, 160]),
        Tensor::zeros([1, 64, 384, 32]),
        x.to_dtype(DType::F16)?,
    ] {
        assert!(try_downsample_silu(&bad, &w, &b)?.is_none());
    }
    if !has_avx2_fma() {
        return Ok(());
    }
    assert!(try_downsample_silu(&x, &Tensor::full([64, 64, 3, 3], 2e38), &b)?.is_none());
    x.update_f32(|v| (v[3], v[5]) = (2e38, -2e38))?;
    assert!(try_downsample_silu(&x, &w, &b)?.is_none());
    Ok(())
}

#[test]
fn unshared_coherent_accumulation_matches_ordinary_conv() -> Result<()> {
    if !has_avx2_fma() {
        return Ok(());
    }
    let _ng = no_grad();
    let (x, w, bias) =
        (Tensor::full([1, 512, 24, 40], 1.0), Tensor::zeros([128, 512, 3, 3]), Tensor::zeros([128]));
    w.update_f32(|a| (0..512).for_each(|c| a[c * 9 + 4] = 0.2))?;
    bias.update_f32(|b| b[0] = -102.4)?;
    assert_polyphase_matches(&[&x], &w, &bias, "sparse unshared")?;
    w.update_f32(|a| (0..128 * 512).for_each(|i| a[i * 9 + 4] = 0.2))?;
    bias.update_f32(|b| b.fill(-102.4))?;
    assert!(try_downsample_silu(&x, &w, &bias)?.is_none());
    let expected_all = to_f32(&x.conv2d_with(&w, Some(&bias), &S2P1)?.silu()?);
    let actual_all = to_f32(&x.conv2d_act(&w, Some(&bias), &S2P1, Some(UnaryOp::Silu))?);
    assert_close_aff(&actual_all, &expected_all, 3e-5, 1e-5, "unshared fallback");
    Ok(())
}

#[test]
fn batched_and_cat_automatic_dispatch_match_direct_conv() -> Result<()> {
    if !has_avx2_fma() {
        return Ok(());
    }
    let (_ng, mut rng) = (no_grad(), Rng::seed(2317));
    let (x2, w2, b2) = (
        Tensor::randn([2, 64, 80, 80], 0., 0.5, &mut rng),
        Tensor::randn([64, 64, 3, 3], 0., 0.03, &mut rng),
        Tensor::randn([64], 0., 0.2, &mut rng),
    );
    assert_polyphase_matches(&[&x2], &w2, &b2, "batched N=2")?;
    for strided in [false, true] {
        let a = if strided {
            Tensor::randn([2, 48, 80, 81], 0., 0.5, &mut rng).narrow(3, 1, 80)?
        } else {
            Tensor::randn([2, 48, 80, 80], 0., 0.5, &mut rng)
        };
        let (b, w, bias) = (
            Tensor::randn([2, 80, 80, 80], 0., 0.5, &mut rng),
            Tensor::randn([128, 128, 3, 3], 0., 0.025, &mut rng),
            Tensor::randn([128], 0., 0.2, &mut rng),
        );
        assert_polyphase_matches(&[&a, &b], &w, &bias, "conv2d_act_cat")?;
    }
    Ok(())
}

#[test]
fn sparse_repairs_preserve_every_output_and_k_block_boundary() -> Result<()> {
    if !has_avx2_fma() {
        return Ok(());
    }
    let _ng = no_grad();
    let mut rng = Rng::seed(9821);
    for (c, o, h, w) in [(64, 64, 64, 64), (256, 128, 24, 40)] {
        let x = Tensor::randn([1, c, h, w], 0., 0.001, &mut rng);
        let wt = Tensor::randn([o, c, 3, 3], 0., 0.01, &mut rng);
        let bias = Tensor::randn([o], 0., 0.2, &mut rng);
        // The center tap of one output channel sees a coherent dot of about
        // 32 across top-edge, left-edge, interior, and bottom-right tiles.
        // Keep all other taps nonzero to exercise split KC panels.
        let mut tiles = (0..w / 4).map(|tx| (tx * (h / 4 - 1) / (w / 4 - 1), tx)).collect::<Vec<_>>();
        tiles.push((1, 0));
        x.update_f32(|data| {
            for plane in data.chunks_exact_mut(h * w) {
                for &(ty, tx) in &tiles {
                    plane[4 * ty * w + 4 * tx] = 32. / c as f32;
                }
            }
        })?;
        wt.update_f32(|data| {
            for kernel in data[(o - 1) * c * 9..].as_chunks_mut::<9>().0 {
                kernel[4] = 1.;
            }
        })?;
        let expected = to_f32(&x.conv2d_with(&wt, Some(&bias), &S2P1)?);
        let run = |threads| {
            with_threads_no_grad(threads, || {
                try_downsample_silu(&x, &wt, &bias)?.expect("sparse recovery").to_vec::<f32>()
            })
        };
        let y = run(1)?;
        let parallel = run(8)?;
        assert_bits_eq(&y, &parallel, &format!("c={c}"));
        for (ty, tx) in tiles {
            for dy in 0..2 {
                for dx in 0..2 {
                    let pos = ((o - 1) * (h / 2) + 2 * ty + dy) * (w / 2) + 2 * tx + dx;
                    assert_eq!(
                        crate::cpu::elementwise::silu_epilogue_scalar(expected[pos]).to_bits(),
                        y[pos].to_bits(),
                        "c={c}, tile ({ty},{tx}), {dy},{dx}"
                    );
                }
            }
        }
    }
    Ok(())
}
