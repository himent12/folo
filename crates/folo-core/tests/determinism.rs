//! Bitwise reproducibility across runs and rayon thread counts.

use folo_core::rng::Rng;
use folo_core::{AllDims, Conv2dParams, DType, Grads, Result, Tensor, UnaryOp, no_grad};

fn bits_in_pool(threads: usize, f: &(dyn Fn() -> Result<Vec<Tensor>> + Sync)) -> Vec<Vec<u32>> {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
        f().unwrap()
            .iter()
            .map(|t| t.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect())
            .collect()
    })
}

fn assert_reproducible(name: &str, f: &(dyn Fn() -> Result<Vec<Tensor>> + Sync)) {
    let want = bits_in_pool(1, f);
    for threads in [1, 2, 3, 5, 8, 16, 28] {
        assert!(bits_in_pool(threads, f) == want, "{name}: differs with {threads} threads");
    }
}

fn rn(rng: &mut Rng, shape: &[usize], std: f32) -> Tensor {
    Tensor::randn(shape, 0.0, std, rng)
}
fn rg(rng: &mut Rng, shape: &[usize], std: f32) -> Tensor {
    rn(rng, shape, std).requires_grad_()
}
fn bwd1(y: &Tensor, g: &Tensor, x: &Tensor) -> Result<Tensor> {
    Ok(y.backward_with(g)?.get(x).unwrap().clone())
}
fn take(g: &Grads, xs: &[&Tensor]) -> Vec<Tensor> {
    xs.iter().map(|t| g.get(t).unwrap().clone()).collect()
}

#[test]
fn full_reductions_are_bitwise_reproducible() -> Result<()> {
    let (mut rng, n) = (Rng::seed(11), 3_000_017);
    let v: Vec<f32> = (0..n).map(|_| rng.normal() * 10f32.powf(rng.uniform(-3.0, 3.0))).collect();
    let (x, x4) = (Tensor::from_vec(v, [n])?, rn(&mut rng, &[8, 16, 96, 96], 1.0));
    assert_reproducible("sum_all", &|| {
        Ok(vec![
            x.sum_all()?,
            x.mean_all()?,
            x.max_all()?,
            x.min(AllDims, false)?,
            x4.sum_all()?,
            x4.sum([0, 2, 3], false)?,
            x4.mean([0, 2], true)?,
            x4.var([0, 2, 3], false, false)?,
            x4.var(3, false, false)?,
            x4.var(1, true, false)?,
            x4.var(AllDims, false, false)?,
            x4.sum(1, false)?,
            x4.transpose(1, 3)?.sum_all()?,
        ])
    });
    let exact: f64 = x.to_vec::<f32>()?.iter().map(|&v| v as f64).sum();
    let got = x.sum_all()?.item::<f32>()? as f64;
    let scale = x.abs()?.sum_all()?.item::<f32>()? as f64;
    assert!((got - exact).abs() <= 1e-6 * scale, "{got} vs {exact}");
    Ok(())
}

#[test]
fn training_gradients_are_bitwise_reproducible() -> Result<()> {
    let mut r = Rng::seed(12);
    let x = rg(&mut r, &[4, 3, 96, 96], 1.0);
    let w = rg(&mut r, &[16, 3, 3, 3], 0.3);
    let w2 = rg(&mut r, &[64, 16, 3, 3], 0.1);
    let b2 = rg(&mut r, &[64], 0.1);
    let w3 = rg(&mut r, &[24, 64, 1, 1], 0.1);
    let table = rg(&mut r, &[500, 64], 1.0);
    let rows = Tensor::from_vec((0..4000).map(|_| r.below(500) as i64).collect(), [4000])?;
    let cols = Tensor::from_vec((0..4000 * 8).map(|_| r.below(64) as i64).collect(), [4000, 8])?;
    assert_reproducible("grads", &|| {
        let y = x.conv2d(&w, None, 1, 1, 1, 1)?.silu()?.conv2d(&w2, Some(&b2), 2, 1, 1, 1)?;
        let y = y.conv2d(&w3, None, 1, 0, 1, 1)?;
        let loss =
            y.square()?.mean_all()?.add(&table.index_select(0, &rows)?.gather(1, &cols)?.sum_all()?)?;
        let mut out = vec![loss.clone()];
        out.extend(take(&loss.backward()?, &[&x, &w, &w2, &b2, &w3, &table]));
        Ok(out)
    });
    Ok(())
}

#[test]
fn fused_inference_convs_are_bitwise_reproducible() {
    let mut r = Rng::seed(13);
    let p = |s, pad, g| Conv2dParams { stride: [s; 2], padding: [pad; 2], dilation: [1; 2], groups: g };
    let (x, x2) = (rn(&mut r, &[1, 16, 41, 37], 1.0), rn(&mut r, &[2, 8, 41, 37], 1.0));
    let wide = rn(&mut r, &[2, 24, 41, 37], 1.0);
    let (w3, ws2) = (rn(&mut r, &[24, 16, 3, 3], 0.2), rn(&mut r, &[24, 16, 3, 3], 0.2));
    let (w1, wd) = (rn(&mut r, &[40, 24, 1, 1], 0.2), rn(&mut r, &[16, 1, 3, 3], 0.2));
    let (b24, b40, silu) = (rn(&mut r, &[24], 0.2), rn(&mut r, &[40], 0.2), Some(UnaryOp::Silu));
    assert_reproducible("fused convs", &|| {
        let _g = no_grad();
        let parts = [&x2, &wide.narrow(1, 4, 16)?];
        Ok(vec![
            x.conv2d_act(&w3, Some(&b24), &p(1, 1, 1), silu)?,
            x.conv2d_act(&ws2, Some(&b24), &p(2, 1, 1), silu)?,
            x.conv2d_act(&wd, None, &p(1, 1, 16), silu)?,
            Tensor::conv2d_act_cat(&parts, &w1, Some(&b40), &p(1, 0, 1), silu)?,
        ])
    });
}

#[test]
fn elementwise_simd_ops_are_bitwise_reproducible() {
    let mut r = Rng::seed(14);
    let x = rg(&mut r, &[40_005], 2.5);
    let xp = Tensor::rand_uniform([40_005], 0.05, 50.0, &mut r).requires_grad_();
    let g = rn(&mut r, &[40_005], 1.0);
    assert_reproducible("elementwise simd", &|| {
        let ys = [x.exp()?, xp.log()?, x.tanh()?, x.sigmoid()?, x.silu()?, x.gelu()?, x.softplus()?];
        let mut out = ys.to_vec();
        for (y, src) in ys.iter().zip([&x, &xp, &x, &x, &x, &x, &x]) {
            out.push(bwd1(y, &g, src)?);
        }
        Ok(out)
    });
}

#[test]
fn softmax_and_backward_are_bitwise_reproducible() {
    let mut r = Rng::seed(15);
    let cases = [
        (rg(&mut r, &[64, 513], 2.0), rn(&mut r, &[64, 513], 1.0), -1i32),
        (rg(&mut r, &[8, 5003], 2.0), rn(&mut r, &[8, 5003], 1.0), -1),
        (rg(&mut r, &[2, 19, 1029], 2.0), rn(&mut r, &[2, 19, 1029], 1.0), 1),
    ];
    assert_reproducible("softmax", &|| {
        let mut out = Vec::with_capacity(12);
        for (x, g, d) in &cases {
            let (s, ls) = (x.softmax(*d)?, x.log_softmax(*d)?);
            out.extend([s.clone(), ls.clone(), bwd1(&s, g, x)?, bwd1(&ls, g, x)?]);
        }
        Ok(out)
    });
}

#[test]
fn avg_pool_upsample_cast_minmax_and_topk_are_bitwise_reproducible() {
    let mut r = Rng::seed(16);
    let x = rg(&mut r, &[4, 32, 37, 41], 1.0);
    let (g_avg, g_up) = (rn(&mut r, &[4, 32, 18, 20], 1.0), rn(&mut r, &[4, 32, 74, 82], 1.0));
    assert_reproducible("avg_pool_upsample", &|| {
        let (a2, a3, u2) = (x.avg_pool2d(2, 2, 0)?, x.avg_pool2d(3, 1, 1)?, x.upsample_nearest2d(2)?);
        Ok(vec![a2.clone(), a3, u2.clone(), bwd1(&a2, &g_avg, &x)?, bwd1(&u2, &g_up, &x)?])
    });
    let mut r = Rng::seed(17);
    let (x, x3) = (rn(&mut r, &[64, 600], 2.0), rn(&mut r, &[4, 37, 257], 2.0));
    assert_reproducible("cast_minmax_topk", &|| {
        let c = x.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
        Ok(vec![c, x.topk(10, true)?.0, x.topk(1, false)?.0, x.max(1, false)?, x3.min(1, false)?])
    });
}

#[test]
fn layer_norm_and_rms_norm_are_bitwise_reproducible() {
    let mut r = Rng::seed(18);
    let x = rg(&mut r, &[128, 389], 1.5);
    let w = Tensor::randn([389], 1.0, 0.3, &mut r).requires_grad_();
    let (b, g) = (rg(&mut r, &[389], 0.2), rn(&mut r, &[128, 389], 1.0));
    let xl = rg(&mut r, &[1, 40_003], 1.5);
    let wl = Tensor::randn([40_003], 1.0, 0.2, &mut r).requires_grad_();
    let gl = rn(&mut r, &[1, 40_003], 1.0);
    assert_reproducible("norm_and_var", &|| {
        let (ln, rn_y) = (x.layer_norm(Some(&w), Some(&b), 1e-5)?, x.rms_norm(Some(&w), 1e-5)?);
        let (ln_l, rn_l) = (xl.layer_norm(Some(&wl), None, 1e-5)?, xl.rms_norm(Some(&wl), 1e-5)?);
        let mut out = Vec::with_capacity(13);
        let cases: [(&Tensor, &Tensor, &[&Tensor]); 4] = [
            (&ln, &g, &[&x, &w, &b]),
            (&rn_y, &g, &[&x, &w]),
            (&ln_l, &gl, &[&xl, &wl]),
            (&rn_l, &gl, &[&xl, &wl]),
        ];
        for (y, gr, xs) in cases {
            out.push(y.clone());
            out.extend(take(&y.backward_with(gr)?, xs));
        }
        Ok(out)
    });
}

#[test]
fn transpose_cat_and_depthwise_are_bitwise_reproducible() {
    let mut r = Rng::seed(19);
    let (a, b) = (rn(&mut r, &[1, 3, 128, 128], 1.0), rn(&mut r, &[1, 128, 128, 3], 1.0));
    let (c, d) = (rn(&mut r, &[2, 97, 89, 4], 1.0), rn(&mut r, &[1, 80, 80, 16], 1.0));
    let e = rn(&mut r, &[1, 256, 8, 64], 1.0);
    let (c1, c2) = (rn(&mut r, &[2, 16, 40, 40], 1.0), rn(&mut r, &[2, 24, 40, 40], 1.0));
    let (c3, c4) = (rn(&mut r, &[1, 32, 40, 40], 1.0), rn(&mut r, &[1, 48, 40, 40], 1.0));
    let (t1, t2) = (rn(&mut r, &[2048, 4], 1.0), rn(&mut r, &[2048, 20], 1.0));
    assert_reproducible("transpose_and_cat", &|| {
        Ok(vec![
            a.permute([0, 2, 3, 1])?.contiguous()?,
            b.permute([0, 3, 1, 2])?.contiguous()?,
            c.permute([0, 3, 1, 2])?.contiguous()?,
            d.permute([0, 3, 1, 2])?.contiguous()?,
            e.permute([0, 2, 1, 3])?.contiguous()?,
            Tensor::cat(&[&c1, &c2, &c1], 1)?,
            Tensor::cat(&[&c3, &c4], 1)?,
            Tensor::cat(&[&t1, &t2], 1)?,
        ])
    });

    let mut r = Rng::seed(20);
    let (x, w3) = (rg(&mut r, &[2, 32, 41, 43], 1.0), rg(&mut r, &[32, 1, 3, 3], 0.3));
    let (w5, b) = (rg(&mut r, &[32, 1, 5, 5], 0.2), rn(&mut r, &[32], 0.1));
    let (g_s1, g_s2) = (rn(&mut r, &[2, 32, 41, 43], 1.0), rn(&mut r, &[2, 32, 21, 22], 1.0));
    let p = |s, pad| Conv2dParams { stride: [s; 2], padding: [pad; 2], dilation: [1; 2], groups: 32 };
    assert_reproducible("depthwise_s1_s2", &|| {
        let gr1 = x.conv2d(&w3, None, 1, 1, 1, 32)?.backward_with(&g_s1)?;
        let gr2 = x.conv2d(&w3, None, 2, 1, 1, 32)?.backward_with(&g_s2)?;
        let mut out = vec![
            x.detach().conv2d_act(&w3.detach(), Some(&b), &p(1, 1), Some(UnaryOp::Relu))?,
            x.detach().conv2d_act(&w3.detach(), Some(&b), &p(2, 1), Some(UnaryOp::Silu))?,
            x.detach().conv2d_act(&w5.detach(), Some(&b), &p(2, 2), Some(UnaryOp::Relu))?,
        ];
        out.extend(take(&gr1, &[&x, &w3]));
        out.extend(take(&gr2, &[&x, &w3]));
        Ok(out)
    });
}

#[test]
fn elementwise_activations_binary_where_and_pooling_are_bitwise_reproducible() -> Result<()> {
    let mut r = Rng::seed(21);
    let x = rg(&mut r, &[64, 631], 2.5);
    let xp = Tensor::rand_uniform([64, 631], 0.1, 20.0, &mut r).requires_grad_();
    let (b, g) = (rg(&mut r, &[1, 631], 1.5), rn(&mut r, &[64, 631], 1.0));
    let cond_f = x.gt_scalar(0.0)?;
    let cond_u = cond_f.to_dtype(DType::U8)?;
    assert_reproducible("elementwise_activations_binary_where", &|| {
        let (y_lr, y_hs, y_cl, y_rs) = (x.leaky_relu(0.1)?, x.hardswish()?, x.clamp(-1.5, 1.5)?, xp.rsqrt()?);
        let mut out = vec![
            x.relu()?,
            y_lr.clone(),
            y_hs.clone(),
            y_cl.clone(),
            xp.sqrt()?,
            y_rs.clone(),
            xp.recip()?,
            x.add(&b)?,
            x.maximum(&b)?,
            x.minimum(&b)?,
            cond_f.where_cond(&x, &b)?,
            cond_u.where_cond(&x, &b)?,
        ];
        for (y, src) in [(&y_hs, &x), (&y_lr, &x), (&y_cl, &x), (&y_rs, &xp)] {
            out.push(bwd1(y, &g, src)?);
        }
        Ok(out)
    });

    let mut r = Rng::seed(22);
    let x = rg(&mut r, &[4, 32, 37, 41], 1.0);
    let (g_s1, g_s2) = (rn(&mut r, &[4, 32, 37, 41], 1.0), rn(&mut r, &[4, 32, 18, 20], 1.0));
    let (g_gap, g_ad) = (rn(&mut r, &[4, 32, 1, 1], 1.0), rn(&mut r, &[4, 32, 5, 7], 1.0));
    assert_reproducible("max_pool_and_adaptive_avg", &|| {
        let (mv5, mv2) = folo_core::with_no_grad(|| {
            Ok::<_, folo_core::Error>((x.max_pool2d(5, 1, 2)?, x.max_pool2d(2, 2, 0)?))
        })?;
        let (m5, m2, a3) = (x.max_pool2d(5, 1, 2)?, x.max_pool2d(2, 2, 0)?, x.avg_pool2d(3, 1, 1)?);
        let (gap, ad) = (x.adaptive_avg_pool2d([1, 1])?, x.adaptive_avg_pool2d([5, 7])?);
        let mut out = vec![mv5, mv2, m5.clone(), m2.clone(), gap.clone(), ad.clone()];
        for (y, gy) in [(&m5, &g_s1), (&m2, &g_s2), (&a3, &g_s1), (&gap, &g_gap), (&ad, &g_ad)] {
            out.push(bwd1(y, gy, &x)?);
        }
        Ok(out)
    });
    Ok(())
}

#[test]
fn philox_and_world_primitives_are_bitwise_reproducible() -> Result<()> {
    let mut r = Rng::seed(23);
    let x4 = rg(&mut r, &[4, 16, 20, 20], 1.2);
    let w = Tensor::randn([16], 1.0, 0.2, &mut r).requires_grad_();
    let b = rg(&mut r, &[16], 0.2);
    let g4 = rn(&mut r, &[4, 16, 20, 20], 1.0);
    assert_reproducible("philox_and_world_primitives", &|| {
        let mut rng = Rng::seed(777);
        let u32 = Tensor::rand_uniform_on([40_005], -2.0, 3.0, DType::F32, folo_core::Device::Cpu, &mut rng)?;
        let n32 = Tensor::randn_on([40_005], 0.5, 1.5, DType::F32, folo_core::Device::Cpu, &mut rng)?;
        let u16 = Tensor::rand_uniform_on([40_005], 0.0, 1.0, DType::F16, folo_core::Device::Cpu, &mut rng)?
            .to_dtype(DType::F32)?;
        let gn = x4.group_norm(4, Some(&w), Some(&b), 1e-5)?;
        let gr = gn.backward_with(&g4)?;
        let ps = x4.pixel_shuffle(2)?;
        let pu = ps.pixel_unshuffle(2)?;
        let (wc, bc) = (w.clone(), b.clone());
        let cp = folo_core::checkpoint(&[&x4], &[w.clone(), b.clone()], move |xs| {
            xs[0].group_norm(4, Some(&wc), Some(&bc), 1e-5)?.gelu()
        })?;
        let cgr = cp.backward_with(&g4)?;
        let mut out = vec![u32, n32, u16, gn, ps, pu, cp];
        out.extend(take(&gr, &[&x4, &w, &b]));
        out.extend(take(&cgr, &[&x4, &w, &b]));
        Ok(out)
    });
    Ok(())
}

#[test]
fn flash_attn_general_shapes_are_bitwise_reproducible() -> Result<()> {
    let mut r = Rng::seed(24);
    let (q_vit, k_vit, v_vit) = (
        rn(&mut r, &[2, 4, 100, 64], 0.8),
        rn(&mut r, &[2, 4, 100, 64], 0.8),
        rn(&mut r, &[2, 4, 100, 64], 0.8),
    );
    let (q_c, k_c, v_c) = (
        rn(&mut r, &[1, 4, 73, 48], 0.8),
        rn(&mut r, &[1, 4, 73, 48], 0.8),
        rn(&mut r, &[1, 4, 73, 48], 0.8),
    );
    let (q_kv, k_kv, v_kv) = (
        rn(&mut r, &[1, 8, 1, 64], 0.8),
        rn(&mut r, &[1, 8, 137, 64], 0.8),
        rn(&mut r, &[1, 8, 137, 64], 0.8),
    );
    let (q_d, k_d, v_d) = (
        rn(&mut r, &[2, 6, 45, 12], 0.8),
        rn(&mut r, &[2, 6, 45, 12], 0.8),
        rn(&mut r, &[2, 6, 45, 12], 0.8),
    );
    assert_reproducible("flash_attn_general", &|| {
        let _ng = no_grad();
        Ok(vec![
            Tensor::flash_attn_with(&q_vit, &k_vit, &v_vit, 0.125, false, 0, true)?,
            Tensor::flash_attn_with(&q_vit, &k_vit, &v_vit, 0.125, false, 0, false)?,
            Tensor::flash_attn_with(&q_c, &k_c, &v_c, 0.144, true, 0, true)?,
            Tensor::flash_attn_with(&q_kv, &k_kv, &v_kv, 0.125, true, 136, true)?,
            Tensor::flash_attn_with(&q_d, &k_d, &v_d, 0.288, false, 0, false)?,
        ])
    });
    // One head of many queries splits into parts whose key and value gradients are summed privately.
    let long = [0, 1, 2].map(|_| rg(&mut r, &[1, 2, 300, 24], 0.8));
    let (g, g_vit) = (rn(&mut r, &[1, 300, 2, 24], 1.0), rn(&mut r, &[2, 4, 100, 64], 1.0));
    let vit = [&q_vit, &k_vit, &v_vit].map(|x| x.detach().requires_grad_());
    assert_reproducible("flash_attn_backward", &|| {
        let mut out = Vec::new();
        for (x, g, causal, bnhd) in
            [(&long, &g, false, true), (&long, &g, true, true), (&vit, &g_vit, false, false)]
        {
            let y = Tensor::flash_attn_with(&x[0], &x[1], &x[2], 0.2, causal, 0, bnhd)?;
            out.extend(take(&y.backward_with(g)?, &x.each_ref()));
            out.push(y);
        }
        Ok(out)
    });
    Ok(())
}

#[test]
fn rope2d_and_qkv_qk_norm_rope2d_are_bitwise_reproducible() -> Result<()> {
    let mut r = Rng::seed(24);
    let (b, h, gh, gw, hd) = (2usize, 4usize, 16usize, 16usize, 64usize);
    let (n, d) = (gh * gw, h * hd);
    let x = rg(&mut r, &[b, h, n, hd], 1.0);
    let qkv = rg(&mut r, &[b, n, 3 * d], 1.0);
    let wq = Tensor::randn([hd], 1.0, 0.2, &mut r).requires_grad_();
    let wk = Tensor::randn([hd], 1.0, 0.2, &mut r).requires_grad_();
    let (th, tw) = (rn(&mut r, &[gh, hd / 4], 1.0), rn(&mut r, &[gw, hd / 4], 1.0));
    let (ch, sh, cw, sw) = (th.cos()?, th.sin()?, tw.cos()?, tw.sin()?);
    let [gq, gk, gv] = [0, 1, 2].map(|_| rn(&mut r, &[b, h, n, hd], 0.5));
    assert_reproducible("rope2d_and_qkv_qk_norm_rope2d", &|| {
        let rx = x.rope2d(&ch, &sh, &cw, &sw)?;
        let drx = bwd1(&rx, &gq, &x)?;
        let (q, k, v) = qkv.qkv_qk_norm_rope2d(
            h,
            true,
            Some(&wq),
            Some(&wk),
            1e-6,
            1e-6,
            Some((&ch, &sh, &cw, &sw, gh, gw)),
        )?;
        let loss = q.mul(&gq)?.add(&k.mul(&gk)?)?.add(&v.mul(&gv)?)?.sum_all()?;
        let mut out = vec![rx, drx, q, k, v];
        out.extend(take(&loss.backward()?, &[&qkv, &wq, &wk]));
        Ok(out)
    });
    Ok(())
}

/// Small batches of products run on the calling thread and larger ones on the pool. Both give each product the bits it
/// has on its own.
#[test]
fn batched_matmul_has_the_bits_of_single_products() -> Result<()> {
    let mut rng = Rng::seed(33);
    for (b, m, k, n) in
        [(4, 5, 7, 3), (2, 9, 16, 16), (6, 33, 32, 40), (4, 64, 64, 63), (4, 64, 64, 64), (5, 64, 64, 70)]
    {
        let (x, y) = (rn(&mut rng, &[b, k, m], 1.0).t()?, rn(&mut rng, &[b, k, n], 1.0));
        assert_reproducible("batched matmul", &|| Ok(vec![x.matmul(&y)?]));
        let bits = |t: &Tensor| t.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let all = bits(&x.matmul(&y)?);
        for (i, got) in all.chunks(m * n).enumerate() {
            let one = x.narrow(0, i, 1)?.squeeze(0)?.matmul(&y.narrow(0, i, 1)?.squeeze(0)?)?;
            assert!(got == bits(&one), "product {i} of [{b}, {m}, {k}] x [{b}, {k}, {n}]");
        }
    }
    Ok(())
}
