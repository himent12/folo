use super::*;
use crate::{Conv2dParams, UnaryOp, no_grad, rng::Rng};

/// All 25 × 9 pairs of spatial basis vectors, with nine output
/// channels for the kernel taps. Check the entire canvas, so this
/// exercises both sides of every interior overlap and the padded edges.
#[test]
fn basis_vectors_land_at_the_requested_stride() {
    if !has_avx2_fma() {
        return;
    }
    let grid = Grid { c: 1, o: 9, h: 8, w: 8 };
    let mut f = [0f32; 81];
    for i in 0..9 {
        f[10 * i] = 1.;
    }
    let u = PolyphaseFilter::new(&f, 9, 1).unwrap();
    // Include all 5×5 tile positions and impulses on the outer edges.
    for p in 0..64 {
        let mut x = [0.; 64];
        x[p] = 1.;
        let mut y = [f32::NAN; 144];
        let planes = [&x[..]];
        assert!(grid.compute(PlanesSrc::Slices(&planes), WeightsSrc::Slice(&f), &u, &[0.; 9], &mut y));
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
    // Exercises contiguous zero-copy fast path and non-contiguous fallback across narrow, wide,
    // rectangular, odd-tile-count, and `c, o <= 512` shapes.
    for (idx, (c, o, h, w)) in [
        (16, 32, 192, 320),
        (64, 64, 92, 156),
        (128, 128, 80, 80),
        (256, 384, 40, 40),
        (256, 384, 24, 40),
        (256, 256, 48, 80),
        (384, 512, 40, 44),
    ]
    .into_iter()
    .enumerate()
    {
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
        let p = Conv2dParams { stride: [2; 2], padding: [1; 2], ..Default::default() };
        let run = |workers| {
            rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                let _ng = no_grad();
                try_downsample_silu(&x, &weight, &bias)?.expect("eligible downsampling grid").to_vec::<f32>()
            })
        };
        assert!(try_downsample_silu(&x, &weight, &bias)?.is_none());
        let _ng = no_grad();
        // Compare against direct conv2d_with + silu so automatic conv2d_act polyphase dispatch is verified too.
        let expected = x.conv2d_with(&weight, Some(&bias), &p)?.silu()?.to_vec::<f32>()?;
        let actual = run(4)?;
        assert_eq!(actual.len(), expected.len());
        assert!(actual.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 3e-5 + 1e-5 * b.abs()));
        // Verify automatic dispatch through `conv2d_act` matches `try_downsample_silu` bit-for-bit.
        let auto = x.conv2d_act(&weight, Some(&bias), &p, Some(UnaryOp::Silu))?.to_vec::<f32>()?;
        assert!(actual.iter().zip(&auto).all(|(a, b)| a.to_bits() == b.to_bits()));
        if c == 64 || (c == 256 && h == 40) {
            for workers in [1, 8, 28] {
                assert!(
                    run(workers)?.iter().zip(&actual).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "determinism mismatch for {c}->{o} {h}x{w} at {workers}t"
                );
            }
        }
        if c == 256 && h == 24 {
            crate::cpu::poison_uninit(true);
            let poisoned = run(8);
            crate::cpu::poison_uninit(false);
            assert!(poisoned?.iter().zip(&actual).all(|(a, b)| a.to_bits() == b.to_bits()));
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
    // Two distant peaks land in different blocks with four workers.
    // Their combined scale must make the same decision as one worker.
    let grid = Grid { c: 2, o: 1, h: 16, w: 128 };
    let mut w = [0.; 18];
    w[4] = 1.;
    w[13] = 1.;
    let filter = PolyphaseFilter::new(&w, 1, 2).unwrap();
    let mut x = vec![0.; 2 * 16 * 128];
    x[0] = 300.;
    x[16 * 128 + 14 * 128] = 300.;
    let planes: Vec<&[f32]> = x.chunks_exact(grid.h * grid.w).collect();
    for workers in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        let mut y = vec![0.; 8 * 64];
        assert!(!pool.install(|| {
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
    let x = Tensor::zeros([1, 64, 96, 160]);
    let w = Tensor::zeros([64, 64, 3, 3]);
    let bias = Tensor::zeros([64]);
    let p = Conv2dParams { stride: [2; 2], padding: [1; 2], ..Default::default() };
    let check = || -> Result<()> {
        assert!(try_downsample_silu(&x, &w, &bias)?.is_none());
        let plain = x.conv2d_act(&w, Some(&bias), &p, Some(UnaryOp::Silu))?;
        let y = plain.with_f32_slice(|a| a[2])?;
        assert!((y - 1. / (1. + (-1f32).exp())).abs() < 2e-6);
        Ok(())
    };
    let big = (1 << 26) as f32;
    x.update_f32(|a| {
        a[3] = 1.;
        a[5] = big;
    })?;
    w.update_f32(|g| g[3] = 1.)?;
    // A rounded 1 - 2^26 would lose the 1 from the requested dot.
    check()?;
    // An unrelated channel's large value must not disable the transform.
    w.update_f32(|g| {
        g[3] = 0.;
        g[12] = 1.;
    })?;
    assert!(try_downsample_silu(&x, &w, &bias)?.is_some());
    // Update the same cached storage. This time 2^26 + 1 rounds away
    // the right tap, even though all inputs have magnitude <= 1.
    x.update_f32(|a| {
        a[3] = 0.;
        a[5] = 1.;
    })?;
    w.update_f32(|g| {
        g[12] = 0.;
        g[3] = big;
        g[5] = 1.;
    })?;
    check()?;
    // Also catch accumulation across channels. No individual product
    // has a large enough magnitude to trip a per-channel check here.
    x.update_f32(|a| {
        for ch in a.as_chunks_mut::<{ 96 * 160 }>().0 {
            ch[3] = 1.75e-6;
            ch[5] = 64.;
        }
    })?;
    w.update_f32(|g| {
        g.fill(0.);
        for row in &mut g.as_chunks_mut::<9>().0[..64] {
            row[3] = 1.;
        }
    })?;
    assert!(try_downsample_silu(&x, &w, &bias)?.is_none());
    let plain = x.conv2d_act(&w, Some(&bias), &p, Some(UnaryOp::Silu))?;
    assert!(plain.with_f32_slice(|a| a[2])? > 5e-5);
    Ok(())
}

#[test]
fn repeated_small_terms_use_ordinary_tap_order() -> Result<()> {
    if !has_avx2_fma() {
        return Ok(());
    }
    let _ng = no_grad();
    let p = Conv2dParams { stride: [2; 2], padding: [1; 2], ..Default::default() };
    for (c, o, h, w) in
        [(16, 32, 160, 320), (16, 32, 180, 300), (64, 64, 96, 160), (128, 128, 80, 80), (256, 256, 40, 40)]
    {
        let x = Tensor::zeros([1, c, h, w]);
        let wt = Tensor::zeros([o, c, 3, 3]);
        let bias = Tensor::zeros([o]);
        x.update_f32(|a| {
            for ch in a.chunks_exact_mut(h * w) {
                for j in 0..8 {
                    // One affected lane per run so a wrong grouped
                    // permutation cannot repair the right set by chance.
                    let off = 4 * j * w + 4 * j;
                    ch[off + 3] = 14e-6;
                    ch[off + 5] = 448. / c as f32;
                }
            }
        })?;
        wt.update_f32(|a| {
            for row in a[..c * 9].as_chunks_mut::<9>().0 {
                row[3] = 1.;
            }
        })?;
        let result = try_downsample_silu(&x, &wt, &bias)?;
        let reference = x.conv2d_with(&wt, Some(&bias), &p)?.silu()?.to_vec::<f32>()?;
        // With KC-blocked Direct::tile, sparse suspect tiles recover bit-exact across all c <= 512.
        let actual = result
            .expect("sparse suspect tiles should recover via KC-blocked Direct::tile")
            .to_vec::<f32>()?;
        for j in 0..8 {
            let i = 2 * j * (w / 2) + 2 * j + 2;
            assert!(
                (actual[i] - reference[i]).abs() < 1e-6,
                "c={c} j={j}: {} vs {}",
                actual[i],
                reference[i]
            );
            assert!(actual[i] > 0.0001);
        }
        // A dense set of suspect values must take the whole operation back to GEMM.
        x.update_f32(|a| a.fill(28.))?;
        assert!(try_downsample_silu(&x, &wt, &bias)?.is_none());
    }
    Ok(())
}

#[test]
fn unsupported_shapes_and_transform_overflow_fall_back() -> Result<()> {
    let _ng = no_grad();
    let x = Tensor::zeros([1, 64, 96, 160]);
    let w = Tensor::zeros([64, 64, 3, 3]);
    let b = Tensor::zeros([64]);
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
    // A transformed activation can overflow even when the ordinary
    // convolution with a zero filter gives an all-zero result.
    x.update_f32(|v| {
        v[3] = 2e38;
        v[5] = -2e38;
    })?;
    assert!(try_downsample_silu(&x, &w, &b)?.is_none());
    Ok(())
}

#[test]
fn unshared_coherent_accumulation_matches_ordinary_conv() -> Result<()> {
    if !has_avx2_fma() {
        return Ok(());
    }
    let _ng = no_grad();
    let p = Conv2dParams { stride: [2; 2], padding: [1; 2], ..Default::default() };
    let x = Tensor::full([1, 512, 24, 40], 1.0);
    // Center tap `0.2` produces zero on all nine shared products and `102.4` on the unshared center products;
    // bias `-102.4` cancels to near zero so F32 reduction order must stay within `3e-5`.
    let w = Tensor::zeros([128, 512, 3, 3]);
    w.update_f32(|a| {
        for c in 0..512 {
            a[c * 9 + 4] = 0.2;
        }
    })?;
    let bias = Tensor::zeros([128]);
    bias.update_f32(|b| b[0] = -102.4)?;
    let expected = x.conv2d_with(&w, Some(&bias), &p)?.silu()?.to_vec::<f32>()?;
    let fast = try_downsample_silu(&x, &w, &bias)?
        .expect("sparse unshared case must take polyphase + Direct::tile repair")
        .to_vec::<f32>()?;
    let actual = x.conv2d_act(&w, Some(&bias), &p, Some(UnaryOp::Silu))?.to_vec::<f32>()?;
    assert!(actual.iter().zip(&fast).all(|(a, f)| a.to_bits() == f.to_bits()));
    assert!(
        actual.iter().zip(&expected).all(|(a, e)| (a - e).abs() <= 3e-5 + 1e-5 * e.abs()),
        "max diff {}",
        actual.iter().zip(&expected).map(|(a, e)| (a - e).abs()).fold(0.0f32, f32::max)
    );
    // When every output channel carries the same coherent unshared product, repair budget trips and falls back.
    w.update_f32(|a| {
        for o in 0..128 {
            for c in 0..512 {
                a[(o * 512 + c) * 9 + 4] = 0.2;
            }
        }
    })?;
    bias.update_f32(|b| b.fill(-102.4))?;
    assert!(try_downsample_silu(&x, &w, &bias)?.is_none());
    let expected_all = x.conv2d_with(&w, Some(&bias), &p)?.silu()?.to_vec::<f32>()?;
    let actual_all = x.conv2d_act(&w, Some(&bias), &p, Some(UnaryOp::Silu))?.to_vec::<f32>()?;
    assert!(actual_all.iter().zip(&expected_all).all(|(a, e)| (a - e).abs() <= 3e-5 + 1e-5 * e.abs()));
    Ok(())
}

#[test]
fn batched_and_cat_automatic_dispatch_match_direct_conv() -> Result<()> {
    if !has_avx2_fma() {
        return Ok(());
    }
    let _ng = no_grad();
    let mut rng = Rng::seed(2317);
    let p = Conv2dParams { stride: [2; 2], padding: [1; 2], ..Default::default() };

    // N = 2 batched automatic dispatch via `conv2d_act`.
    let x2 = Tensor::randn([2, 64, 80, 80], 0., 0.5, &mut rng);
    let w2 = Tensor::randn([64, 64, 3, 3], 0., 0.03, &mut rng);
    let b2 = Tensor::randn([64], 0., 0.2, &mut rng);
    let direct2 = x2.conv2d_with(&w2, Some(&b2), &p)?.silu()?.to_vec::<f32>()?;
    let fast2 = try_conv2d_act_cat_polyphase(&[&x2], &w2, &b2, &p)?
        .expect("batched N=2 conv2d_act must hit polyphase fast path")
        .to_vec::<f32>()?;
    let auto2 = x2.conv2d_act(&w2, Some(&b2), &p, Some(UnaryOp::Silu))?.to_vec::<f32>()?;
    assert_eq!(auto2.len(), direct2.len());
    assert!(auto2.iter().zip(&fast2).all(|(a, f)| a.to_bits() == f.to_bits()));
    assert!(auto2.iter().zip(&direct2).all(|(a, e)| (a - e).abs() < 3e-5 + 1e-5 * e.abs()));

    // Multi-input `conv2d_act_cat` automatic dispatch (both contiguous zero-copy and strided snapshot paths).
    for strided in [false, true] {
        let a = if strided {
            Tensor::randn([2, 48, 80, 81], 0., 0.5, &mut rng).narrow(3, 1, 80)?
        } else {
            Tensor::randn([2, 48, 80, 80], 0., 0.5, &mut rng)
        };
        let b = Tensor::randn([2, 80, 80, 80], 0., 0.5, &mut rng);
        let w = Tensor::randn([128, 128, 3, 3], 0., 0.025, &mut rng);
        let bias = Tensor::randn([128], 0., 0.2, &mut rng);
        let direct = Tensor::cat(&[&a, &b], 1)?.conv2d_with(&w, Some(&bias), &p)?.silu()?.to_vec::<f32>()?;
        let fast = try_conv2d_act_cat_polyphase(&[&a, &b], &w, &bias, &p)?
            .expect("conv2d_act_cat must hit polyphase fast path")
            .to_vec::<f32>()?;
        let auto =
            Tensor::conv2d_act_cat(&[&a, &b], &w, Some(&bias), &p, Some(UnaryOp::Silu))?.to_vec::<f32>()?;
        assert_eq!(auto.len(), direct.len());
        assert!(auto.iter().zip(&fast).all(|(x, f)| x.to_bits() == f.to_bits()));
        assert!(auto.iter().zip(&direct).all(|(x, y)| (x - y).abs() < 3e-5 + 1e-5 * y.abs()));
    }
    Ok(())
}
