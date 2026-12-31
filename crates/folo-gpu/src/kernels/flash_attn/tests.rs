use super::*;
use crate::context::GpuOptions;
use crate::kernels::assert_close_slice;
use crate::tests::{read_pod, sg_guard, to_f16, upload_pod};

mod nonfinite;

fn upload(ctx: &GpuContext, dtype: DType, v: &[f32]) -> crate::GpuBuffer {
    if dtype == DType::F16 { upload_pod(ctx, &to_f16(v)) } else { upload_pod(ctx, v) }
}

fn read(ctx: &GpuContext, dtype: DType, buf: &wgpu::Buffer, n: usize) -> Vec<f32> {
    if dtype == DType::F16 {
        read_pod::<half::f16>(ctx, buf, n).into_iter().map(f32::from).collect()
    } else {
        read_pod(ctx, buf, n)
    }
}

fn test_cfg(
    b: usize,
    heads: usize,
    n_q: usize,
    n_kv: usize,
    hd: usize,
    causal: bool,
    out_bnhd: bool,
) -> FlashAttnConfig {
    FlashAttnConfig {
        b,
        heads,
        n_q,
        n_kv,
        head_dim: hd,
        scale: (hd as f32).powf(-0.5),
        causal,
        past_len: 0,
        out_bnhd,
        dtype: DType::F32,
    }
}

#[test]
fn portable_no_subgroup_scalar_matches_subgroup_path() {
    let Some(_shared) = crate::tests::ctx() else { return };
    // Without tensor cores, which would take the `F16` jobs.
    let opts = GpuOptions { tensor_cores: Some(false), ..GpuOptions::from_env() };
    let ctx = GpuContext::with_options(&opts).unwrap();
    let dtypes: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    // Cover separate_kv (hd=48, REGS=3), shared KVs (hd=96, REGS=6), BR=32 (n=136 > 128, hd=64), the widest tile
    // (hd=128) and jobs large enough for two rows per thread in dK/dV (n=520), both unmasked and with a broadcast
    // per-window key-padding mask.
    for &(b, heads, n, hd, causal, out_bnhd, masked) in &[
        (1usize, 2usize, 36usize, 48usize, false, true, false),
        (1, 2, 25, 96, true, false, false),
        (1, 2, 136, 64, true, true, false),
        (1, 2, 136, 48, false, true, false), // Tiles that are not a multiple of, or are smaller than, the workgroup.
        (1, 2, 136, 16, true, false, false),
        (8, 8, 520, 32, true, true, false),
        (4, 2, 36, 48, false, true, true),
        (4, 2, 25, 96, true, false, true),
        (4, 2, 136, 64, false, true, true),
        (2, 2, 170, 128, true, true, true),
        (8, 8, 520, 32, true, false, true),
    ] {
        let num_win = 2usize;
        let (q_elems, lse_elems) = (b * heads * n * hd, b * heads * n);
        let inputs = [1u32, 2, 3, 4].map(|mut x| -> Vec<f32> {
            let mut next = || {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                ((x >> 9) as f32 / (1u32 << 23) as f32) * 1.4 - 0.7
            };
            (0..q_elems).map(|_| next()).collect()
        });
        let mask_vals: Vec<f32> = (0..num_win * n)
            .map(|idx| {
                let (w, k) = (idx / n, idx % n);
                if (w == 0 && k % 5 == 4) || (w == 1 && k >= n * 2 / 3 && k > 0) { -1e9 } else { 0.0 }
            })
            .collect();
        let mb = upload_pod(&ctx, &mask_vals);
        let km = masked.then_some(KeyMask { buf: mb.raw(), num_win });
        for &dtype in dtypes {
            let cfg = FlashAttnConfig { dtype, ..test_cfg(b, heads, n, n, hd, causal, out_bnhd) };
            let [q, k, v, go] = [0, 1, 2, 3].map(|i| upload(&ctx, dtype, &inputs[i]));
            if crate::kernels::use_subgroups(&ctx) {
                let rows = scalar_tile_spec(&ctx, cfg, ScalarKernel::Dkv).0.get_u32("RR", 0);
                assert_eq!(rows, if n == 520 { 2 } else { 1 }, "dK/dV rows per thread (n={n} hd={hd})");
            }
            let run = |portable| {
                let _g = sg_guard(portable);
                let [o, dq, dk, dv] = [(); 4].map(|_| ctx.alloc(dtype.bytes(q_elems)).unwrap());
                let lse = ctx.alloc(DType::F32.bytes(lse_elems)).unwrap();
                let (qr, kr, vr, or, lr) = (q.raw(), k.raw(), v.raw(), o.raw(), lse.raw());
                flash_attn_forward_masked(&ctx, qr, kr, vr, or, Some(lr), km, cfg).unwrap();
                let grads = FlashAttnGradOut { dq: Some(dq.raw()), dk: Some(dk.raw()), dv: Some(dv.raw()) };
                flash_attn_backward_masked(&ctx, qr, kr, vr, or, go.raw(), lr, km, grads, cfg).unwrap();
                [o, dq, dk, dv].map(|buf| read(&ctx, dtype, buf.raw(), q_elems))
            };
            let (sg_out, p_out) = (run(false), run(true));
            for ((tag, a), bv) in ["O", "dQ", "dK", "dV"].iter().zip(&sg_out).zip(&p_out) {
                // Both paths round to `F16` at the end, and feed a rounded `O` to the backward pass.
                let max = bv.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                assert!(max > 1e-4, "{tag} is empty");
                let tol = if dtype == DType::F16 { 2e-3 * max } else { 1e-5 };
                let what = format!("{tag} ({dtype:?} n={n} hd={hd} causal={causal} masked={masked})");
                assert_close_slice(a, bv, ..tol, &what);
            }
        }
    }
}

#[test]
fn zero_dim_fills_poisoned_buffers_and_past_len_normalizes() {
    let Some(ctx) = crate::tests::ctx() else { return };
    let (nan, b, heads, hd) = (0x7fc0_0000u32, 1usize, 2usize, 16usize);
    let (elems, lse_elems, dummy) = (b * heads * 4 * hd, b * heads * 4, ctx.alloc(16).unwrap());
    let poison = |m| {
        let buf = ctx.alloc(DType::F32.bytes(m)).unwrap();
        strided::fill_words(&ctx, buf.raw(), m, nan, nan).unwrap();
        buf
    };
    let all_eq = |buf: &wgpu::Buffer, m, v| read_pod::<f32>(&ctx, buf, m).iter().all(|&x| x == v);

    // 1. q_elems > 0, n_kv == 0: o -> 0.0, lse -> -inf, dq -> 0.0 (unmasked and masked).
    let mask_buf = upload_pod(&ctx, &[0.0f32; 4]);
    for km in [None, Some(KeyMask { buf: mask_buf.raw(), num_win: 1 })] {
        let (q, o, lse, dq) =
            (ctx.alloc(DType::F32.bytes(elems)).unwrap(), poison(elems), poison(lse_elems), poison(elems));
        let (dr, qr, or, lr) = (dummy.raw(), q.raw(), o.raw(), lse.raw());
        let cfg_empty_kv = test_cfg(b, heads, 4, 0, hd, true, false);
        flash_attn_forward_masked(&ctx, qr, dr, dr, or, Some(lr), km, cfg_empty_kv).unwrap();
        assert!(all_eq(or, elems, 0.0) && all_eq(lr, lse_elems, f32::NEG_INFINITY));
        let dq_only = FlashAttnGradOut { dq: Some(dq.raw()), dk: None, dv: None };
        flash_attn_backward_masked(&ctx, qr, dr, dr, or, or, lr, km, dq_only, cfg_empty_kv).unwrap();
        assert!(all_eq(dq.raw(), elems, 0.0));

        // 2. q_elems == 0, kv_elems > 0: dk -> 0.0, dv -> 0.0.
        let (dk, dv) = (poison(elems), poison(elems));
        let cfg_empty_q = FlashAttnConfig { n_q: 0, n_kv: 4, ..cfg_empty_kv };
        let dkv_only = FlashAttnGradOut { dq: None, dk: Some(dk.raw()), dv: Some(dv.raw()) };
        flash_attn_backward_masked(&ctx, dr, qr, qr, dr, dr, dr, km, dkv_only, cfg_empty_q).unwrap();
        assert!(all_eq(dk.raw(), elems, 0.0) && all_eq(dv.raw(), elems, 0.0));
    }

    // 3. !causal or past_len >= n_kv normalizes cleanly (even huge past_len does not fail Params::uz).
    let cfg_empty_kv = test_cfg(b, heads, 4, 0, hd, true, false);
    for causal in [true, false] {
        let cfg_huge = FlashAttnConfig { n_q: 4, n_kv: 4, causal, past_len: usize::MAX, ..cfg_empty_kv };
        let (norm_cfg, _, _) = validate_common(&ctx, cfg_huge, "test").unwrap();
        assert!(!norm_cfg.causal && norm_cfg.past_len == 0);
    }

    // 4. key_mask num_win validation rejects non-divisor or zero when b > 0.
    let cfg_b3 = test_cfg(3, heads, 4, 4, hd, false, false);
    assert!(validate_key_mask(Some(KeyMask { buf: mask_buf.raw(), num_win: 0 }), cfg_b3, "test").is_err());
    assert!(validate_key_mask(Some(KeyMask { buf: mask_buf.raw(), num_win: 2 }), cfg_b3, "test").is_err());
    let cfg_b0 = test_cfg(0, heads, 4, 4, hd, false, false);
    assert!(validate_key_mask(Some(KeyMask { buf: mask_buf.raw(), num_win: 0 }), cfg_b0, "test").is_ok());
}

#[test]
fn raw_flash_attn_rejects_aliased_writable_buffers() {
    let Some(ctx) = crate::tests::ctx() else { return };
    let cfg = test_cfg(2, 2, 4, 4, 16, false, false);
    let elems = 2 * 2 * 4 * 16;
    let alloc = || ctx.alloc(DType::F32.bytes(elems)).unwrap();
    let (q, k, v, o, go, lse, dq, dk, dv) =
        (alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc(), alloc());
    let mask = upload_pod(&ctx, &[0.0f32; 8]);
    let km = Some(KeyMask { buf: mask.raw(), num_win: 2 });

    // Read-read aliasing is permitted.
    flash_attn_forward_masked(&ctx, q.raw(), q.raw(), q.raw(), o.raw(), Some(lse.raw()), km, cfg).unwrap();

    // Writable output aliasing inputs or another writable output must fail (non-empty and zero-dim).
    assert!(flash_attn_forward_masked(&ctx, q.raw(), k.raw(), v.raw(), q.raw(), None, km, cfg).is_err());
    assert!(
        flash_attn_forward_masked(&ctx, q.raw(), k.raw(), v.raw(), o.raw(), Some(o.raw()), km, cfg).is_err()
    );
    assert!(flash_attn_forward_masked(&ctx, q.raw(), k.raw(), v.raw(), mask.raw(), None, km, cfg).is_err());
    assert!(
        flash_attn_forward_masked(&ctx, q.raw(), k.raw(), v.raw(), o.raw(), Some(mask.raw()), km, cfg)
            .is_err()
    );
    let cfg_z = FlashAttnConfig { n_kv: 0, ..cfg };
    assert!(
        flash_attn_forward_masked(&ctx, q.raw(), k.raw(), v.raw(), q.raw(), Some(lse.raw()), km, cfg_z)
            .is_err()
    );
    assert!(
        flash_attn_forward_masked(&ctx, q.raw(), k.raw(), v.raw(), o.raw(), Some(o.raw()), km, cfg_z)
            .is_err()
    );

    // Backward read-read aliasing is permitted; writable aliasing is rejected.
    let ok_grads = FlashAttnGradOut { dq: Some(dq.raw()), dk: Some(dk.raw()), dv: Some(dv.raw()) };
    flash_attn_backward_masked(
        &ctx,
        q.raw(),
        q.raw(),
        v.raw(),
        o.raw(),
        o.raw(),
        lse.raw(),
        km,
        ok_grads,
        cfg,
    )
    .unwrap();
    for bad in [
        FlashAttnGradOut { dq: Some(q.raw()), dk: Some(dk.raw()), dv: Some(dv.raw()) },
        FlashAttnGradOut { dq: Some(mask.raw()), dk: Some(dk.raw()), dv: Some(dv.raw()) },
        FlashAttnGradOut { dq: Some(dq.raw()), dk: Some(k.raw()), dv: Some(dv.raw()) },
        FlashAttnGradOut { dq: Some(dq.raw()), dk: Some(dk.raw()), dv: Some(o.raw()) },
        FlashAttnGradOut { dq: Some(dq.raw()), dk: Some(dq.raw()), dv: Some(dv.raw()) },
        FlashAttnGradOut { dq: Some(dq.raw()), dk: Some(dk.raw()), dv: Some(dk.raw()) },
        FlashAttnGradOut { dq: Some(dq.raw()), dk: Some(mask.raw()), dv: None },
    ] {
        assert!(
            flash_attn_backward_masked(
                &ctx,
                q.raw(),
                k.raw(),
                v.raw(),
                o.raw(),
                go.raw(),
                lse.raw(),
                km,
                bad,
                cfg,
            )
            .is_err()
        );
    }
    let bad_z = FlashAttnGradOut { dq: Some(q.raw()), dk: None, dv: None };
    assert!(
        flash_attn_backward_masked(
            &ctx,
            q.raw(),
            k.raw(),
            v.raw(),
            o.raw(),
            go.raw(),
            lse.raw(),
            km,
            bad_z,
            cfg_z,
        )
        .is_err()
    );
}

#[test]
fn flash_attn_wgsl_avoids_const_nonfinite_bitcasts() {
    use crate::pipeline::{Source, Spec};

    for def in DEFS.iter().copied().flatten() {
        let Source::Generated(gen_fn) = def.source else { continue };
        for (sg, causal, x_f16, km) in [
            (false, false, false, false),
            (true, true, false, true),
            (true, false, true, false),
            (true, true, true, true),
        ] {
            let mut spec = Spec::new()
                .u32("REGS", 4)
                .u32("BR", if x_f16 { 64 } else { 16 })
                .u32("BC", if x_f16 { 64 } else { 16 })
                .u32("RR", if causal { 2 } else { 1 })
                .u32("OUTER", 64)
                .u32("HD", if x_f16 { 32 } else { 64 })
                .flags(&["VEC4", "OUT_BNHD", "NEED_DK", "NEED_DV"], true)
                .bool("X_F16", x_f16)
                .bool("CAUSAL", causal)
                .f16(x_f16)
                .subgroups(sg);
            if km {
                spec = spec.bool("HAS_KEY_MASK", true);
            }
            let wgsl = gen_fn(&spec);
            // NVIDIA's Vulkan compiler folds arithmetic on a NaN that it knows at compile time.
            assert!(!wgsl.contains("bits = 0x7fc00000u;"), "{}: qnan_f must depend on a uniform", def.name);
            crate::kernels::assert_no_const_nonfinite(
                &wgsl,
                &format!("{} (sg={sg}, causal={causal}, f16={x_f16}, km={km})", def.name),
            );
            if matches!(
                def.name,
                "flash_attn_fwd_scalar"
                    | "flash_attn_fwd_scalar_mask"
                    | "flash_attn_fwd_gen"
                    | "flash_attn_fwd_gen_mask"
                    | "flash_attn_fwd_coop"
                    | "flash_attn_fwd_coop_mask"
            ) {
                let main_body = wgsl.split("fn main(").nth(1).expect("main entry");
                assert!(
                    !main_body.contains("neg_inf_f()"),
                    "{} inference shader should not materialize -Inf",
                    def.name
                );
            }
        }
        // Empty/default `Spec::new()` must stay total (valid WGSL even when `!NEED_DK && !NEED_DV`).
        let empty_wgsl = gen_fn(&Spec::new());
        assert!(empty_wgsl.contains("fn main("), "{} default Spec missing main", def.name);
        if def.name == "flash_attn_bwd_dkv_coop" {
            assert!(
                !empty_wgsl.contains("p_0 ="),
                "flash_attn_bwd_dkv_coop(&Spec::new()) must not reference undeclared p_0"
            );
        }
    }
}
