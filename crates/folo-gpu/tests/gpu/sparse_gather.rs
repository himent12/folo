//! GPU integration tests for opt-in compact shared-index gather (`folo_gpu::try_gather_last_shared`)
//! and its deterministic two-pass bucketed bitmap backward (`gather_last_shared_bwd_mark` +
//! `gather_last_shared_bwd_accum`).

use std::collections::HashSet;

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::kernels::strided::{self, GATHER_SHARED_DEFAULT_BUCKETS};
use folo_gpu::{set_storage_preflight_cap, try_gather_last_shared};

use super::{
    PoisonGuard, TEST_LOCK, assert_ops, assert_registered, f32_bits, f32s, gpu_finite_diff_sampled, leaf,
    measure_vram_delta, private_dev_with_buffers, private_no_f16_dev, to_dev,
};

fn cpu_gather_shared_ref(x: &Tensor, idx: &Tensor) -> Tensor {
    let (b, d, _hw) = x.dims3().unwrap();
    let (_, e) = idx.dims2().unwrap();
    let idx_exp = idx.unsqueeze(1).unwrap().broadcast_to([b, d, e]).unwrap().contiguous().unwrap();
    x.gather(2, &idx_exp).unwrap()
}

fn hash_u32_bits(bits: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bits {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn make_indices(b: usize, e: usize, hw: usize, mode: &str, rng: &mut Rng) -> Vec<u32> {
    let mut out = Vec::with_capacity(b * e);
    for bi in 0..b {
        for ei in 0..e {
            let v = match mode {
                "all_zero" => 0,
                "heavy_coll" => {
                    // Mix corner hotspots (0, hw-1) and small bucket collisions across batches.
                    match (ei + bi) % 7 {
                        0 | 1 => 0,
                        2 => hw - 1,
                        3 => (bi * 13 + (ei % 5)) % hw,
                        _ => (rng.next_u64() as usize) % hw.min(16),
                    }
                }
                "unique" => (bi * 7 + ei) % hw,
                "edges" => match ei % 4 {
                    0 => 0,
                    1 => hw - 1,
                    2 => hw / 2,
                    _ => (ei * 37 + bi * 11) % hw,
                },
                _ => (rng.next_u64() as usize) % hw,
            };
            out.push(v as u32);
        }
    }
    out
}

#[test]
fn sparse_gather_cpu_vs_gpu_bit_exact_parity_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(4) else { return };
    let mut rng = Rng::seed(4101);

    // 1. Bit-exact CPU vs GPU forward & backward parity across DIRECT (hw <= 512 within 16 MiB)
    //    and bucketed (hw > 512), DIRECT+C4, scalar (E % 4 != 0) and vec4 (E % 4 == 0), word
    //    boundaries (31/32/33/64/65/127/128/129/256/257), 1x1, unique, and heavy-collision regimes.
    let cases: &[(usize, usize, usize, usize, &str)] = &[
        (1, 1, 1, 1, "all_zero"),
        (2, 3, 1, 35, "all_zero"),
        (1, 5, 7, 31, "heavy_coll"),
        (2, 4, 16, 32, "edges"),
        (2, 7, 21, 33, "heavy_coll"),
        (3, 8, 64, 65, "unique"),
        (2, 16, 128, 576, "heavy_coll"),
        (2, 16, 129, 576, "heavy_coll"),
        (2, 16, 400, 1080, "heavy_coll"),
        (2, 24, 400, 100, "unique"),
        (1, 16, 1600, 3600, "random"),
        (2, 3, 257, 127, "edges"),
        (2, 3, 257, 128, "edges"),
        (2, 3, 257, 129, "edges"),
        (2, 3, 257, 256, "heavy_coll"),
        (16, 16, 64, 257, "heavy_coll"),
        (8, 16, 400, 260, "heavy_coll"),
        (8, 16, 600, 260, "heavy_coll"),
    ];
    for &(b, d, hw, e, mode) in cases {
        let x_cpu = Tensor::randn([b, d, hw], 0.0, 0.8, &mut rng);
        let idx_cpu = Tensor::from_vec(make_indices(b, e, hw, mode, &mut rng), [b, e]).unwrap();
        let up_cpu = Tensor::randn([b, d, e], 0.0, 0.6, &mut rng);

        let xc = x_cpu.detach().requires_grad_();
        let yc = cpu_gather_shared_ref(&xc, &idx_cpu);
        let gc = yc.backward_with(&up_cpu).unwrap();

        let xg = leaf(&x_cpu, dev, DType::F32);
        let ig = idx_cpu.to_device(dev).unwrap();
        let ug = to_dev(&up_cpu, dev, DType::F32);
        let yg = try_gather_last_shared(&xg, &ig).unwrap().expect("GPU kernel active");
        let gg = yg.backward_with(&ug).unwrap();

        let tag = format!("b={b} d={d} hw={hw} e={e} {mode}");
        assert_eq!(f32_bits(&yg), f32_bits(&yc), "{tag} fwd bit-exact");
        assert_eq!(f32_bits(gg.get(&xg).unwrap()), f32_bits(gc.get(&xc).unwrap()), "{tag} bwd bit-exact");
    }

    // 2. Non-contiguous / offset / transposed inputs AND strided broadcast upstream grad + F16 upstream grad.
    let (b, d, hw, e) = (2usize, 6usize, 140usize, 72usize);
    let x_raw = Tensor::randn([b + 1, hw, d], 0.0, 0.7, &mut rng);
    let idx_raw = Tensor::from_vec(make_indices(b + 1, e, hw, "heavy_coll", &mut rng), [b + 1, e]).unwrap();
    let up_raw = Tensor::randn([b, 1, e], 0.0, 0.5, &mut rng);

    let x_cpu_leaf = x_raw.detach().requires_grad_();
    let x_cpu_view = x_cpu_leaf.narrow(0, 1, b).unwrap().transpose(1, 2).unwrap();
    let idx_cpu_view = idx_raw.narrow(0, 1, b).unwrap();
    let up_cpu_bcast = up_raw.broadcast_to([b, d, e]).unwrap();
    let yc = cpu_gather_shared_ref(&x_cpu_view, &idx_cpu_view);
    let gc = yc.backward_with(&up_cpu_bcast).unwrap();

    let x_gpu_leaf = leaf(&x_raw, dev, DType::F32);
    let x_gpu_view = x_gpu_leaf.narrow(0, 1, b).unwrap().transpose(1, 2).unwrap();
    let idx_gpu_view = idx_raw.to_device(dev).unwrap().narrow(0, 1, b).unwrap();
    let up_gpu_bcast = to_dev(&up_raw, dev, DType::F32).broadcast_to([b, d, e]).unwrap();
    let yg = try_gather_last_shared(&x_gpu_view, &idx_gpu_view).unwrap().unwrap();
    let gg = yg.backward_with(&up_gpu_bcast).unwrap();
    assert_eq!(f32_bits(&yg), f32_bits(&yc), "strided fwd");
    assert_eq!(f32_bits(gg.get(&x_gpu_leaf).unwrap()), f32_bits(gc.get(&x_cpu_leaf).unwrap()), "strided bwd");

    // Repeated backward() and backward_with_consuming() both match bit-for-bit.
    let gg2 = yg.backward_with(&up_gpu_bcast).unwrap();
    assert_eq!(f32_bits(gg2.get(&x_gpu_leaf).unwrap()), f32_bits(gc.get(&x_cpu_leaf).unwrap()));
    let gg3 = yg.backward_with_consuming(&up_gpu_bcast).unwrap();
    assert_eq!(f32_bits(gg3.get(&x_gpu_leaf).unwrap()), f32_bits(gc.get(&x_cpu_leaf).unwrap()));

    // F16 upstream grad works on both native F16 and `!shader_f16` adapters.
    let up16_cpu = up_cpu_bcast.contiguous().unwrap().to_dtype(DType::F16).unwrap();
    let up16_ref = up16_cpu.to_dtype(DType::F32).unwrap();
    let xc16 = x_cpu_view.detach().requires_grad_();
    let gc16_dx = cpu_gather_shared_ref(&xc16, &idx_cpu_view).backward_with(&up16_ref).unwrap();
    {
        let xl = leaf(&x_cpu_view.contiguous().unwrap(), dev, DType::F32);
        let il = idx_cpu_view.contiguous().unwrap().to_device(dev).unwrap();
        let out = try_gather_last_shared(&xl, &il).unwrap().unwrap();
        let gg16 = out.backward_with(&up16_cpu.to_device(dev).unwrap()).unwrap();
        assert_eq!(f32_bits(gg16.get(&xl).unwrap()), f32_bits(gc16_dx.get(&xc16).unwrap()), "default f16 up");
    }
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        let xl = leaf(&x_cpu_view.contiguous().unwrap(), dev_nf, DType::F32);
        let il = idx_cpu_view.contiguous().unwrap().to_device(dev_nf).unwrap();
        let out = try_gather_last_shared(&xl, &il).unwrap().unwrap();
        let gg16 = out.backward_with(&up16_cpu.to_device(dev_nf).unwrap()).unwrap();
        assert_eq!(f32_bits(gg16.get(&xl).unwrap()), f32_bits(gc16_dx.get(&xc16).unwrap()), "!f16 up");
        ctx_nf.sync().unwrap();
        assert_registered(&ctx_nf, "sparse_gather !f16");
    }

    // 3. Out-of-range indices (idx >= hw) return 0.0 in forward and are safely skipped in backward.
    let x_oob = leaf(&Tensor::arange(1.0, 17.0, 1.0).unwrap().reshape([2, 2, 4]).unwrap(), dev, DType::F32);
    let idx_oob =
        Tensor::from_vec(vec![0u32, 4, u32::MAX, 3, 2, 99, 2, 1], [2, 4]).unwrap().to_device(dev).unwrap();
    let y_oob = try_gather_last_shared(&x_oob, &idx_oob).unwrap().unwrap();
    assert_eq!(
        f32s(&y_oob),
        vec![
            1.0, 0.0, 0.0, 4.0, // b=0 c=0
            5.0, 0.0, 0.0, 8.0, // b=0 c=1
            11.0, 0.0, 11.0, 10.0, // b=1 c=0
            15.0, 0.0, 15.0, 14.0, // b=1 c=1
        ]
    );
    let g_oob = y_oob.backward_with(&Tensor::full_with([2, 2, 4], 1.0, DType::F32, dev).unwrap()).unwrap();
    assert_eq!(
        f32s(g_oob.get(&x_oob).unwrap()),
        vec![
            1.0, 0.0, 0.0, 1.0, // b=0 c=0
            1.0, 0.0, 0.0, 1.0, // b=0 c=1
            0.0, 1.0, 2.0, 0.0, // b=1 c=0
            0.0, 1.0, 2.0, 0.0, // b=1 c=1
        ]
    );

    // 4. Frozen input (`!x.requires_grad()`), CPU fallback, device/batch mismatches, `ModifiedInPlace`.
    let x_frozen = to_dev(&Tensor::randn([2, 4, 10], 0.0, 1.0, &mut rng), dev, DType::F32);
    let idx_f = Tensor::from_vec(make_indices(2, 12, 10, "heavy_coll", &mut rng), [2, 12])
        .unwrap()
        .to_device(dev)
        .unwrap();
    let y_frozen = try_gather_last_shared(&x_frozen, &idx_f).unwrap().unwrap();
    assert!(!y_frozen.requires_grad());
    assert_eq!(
        f32_bits(&y_frozen),
        f32_bits(&cpu_gather_shared_ref(
            &x_frozen.to_device(folo_core::Device::Cpu).unwrap(),
            &idx_f.to_device(folo_core::Device::Cpu).unwrap()
        ))
    );
    assert!(
        try_gather_last_shared(
            &Tensor::zeros([2, 4, 8]),
            &Tensor::zeros_with([2, 4], DType::U32, folo_core::Device::Cpu).unwrap()
        )
        .unwrap()
        .is_none()
    );
    assert!(matches!(
        try_gather_last_shared(
            &x_frozen,
            &Tensor::zeros_with([2, 4], DType::U32, folo_core::Device::Cpu).unwrap()
        ),
        Err(CoreError::DeviceMismatch { .. })
    ));
    assert!(matches!(
        try_gather_last_shared(&x_frozen, &Tensor::zeros_with([3, 4], DType::U32, dev).unwrap()),
        Err(CoreError::ShapeMismatch { .. })
    ));

    // ModifiedInPlace triggers on `idx` mutation, NOT on `x` or `out` mutation.
    let x_mip = leaf(&Tensor::randn([2, 4, 16], 0.0, 1.0, &mut rng), dev, DType::F32);
    let idx_mip = Tensor::from_vec(make_indices(2, 16, 16, "heavy_coll", &mut rng), [2, 16])
        .unwrap()
        .to_device(dev)
        .unwrap();
    let y_mip = try_gather_last_shared(&x_mip, &idx_mip).unwrap().unwrap();
    let loss_mip = y_mip.sum_all().unwrap();
    with_no_grad(|| {
        x_mip.fill_assign(42.0).unwrap();
        y_mip.fill_assign(-7.0).unwrap();
    });
    assert!(loss_mip.backward().is_ok(), "mutating x or out must not trip saved-idx check");
    with_no_grad(|| idx_mip.fill_assign(0.0).unwrap());
    assert!(matches!(loss_mip.backward(), Err(CoreError::ModifiedInPlace { .. })));

    // Mutating the underlying GPU tensor behind a `narrow` (offset) `idx` view must also trip ModifiedInPlace.
    let x_nv = leaf(&Tensor::randn([2, 4, 8], 0.0, 1.0, &mut rng), dev, DType::F32);
    let idx_base =
        Tensor::from_vec(make_indices(3, 12, 8, "edges", &mut rng), [3, 12]).unwrap().to_device(dev).unwrap();
    let idx_narrow = idx_base.narrow(0, 1, 2).unwrap();
    let y_nv = try_gather_last_shared(&x_nv, &idx_narrow).unwrap().unwrap();
    let loss_nv = y_nv.sum_all().unwrap();
    with_no_grad(|| idx_base.fill_assign(0.0).unwrap());
    assert!(matches!(loss_nv.backward(), Err(CoreError::ModifiedInPlace { .. })));

    // Zero-dim shapes whose right-to-left (`d * e`) or left-to-right (`b * d`) subproducts overflow
    // `usize` must return `Ok(None)`, not panic inside `Shape::contiguous_strides` or `Shape::numel`.
    let x_ovf_r =
        Tensor::zeros_with([0, 1, 1], DType::F32, dev).unwrap().broadcast_to([0, usize::MAX / 2, 1]).unwrap();
    let idx_ovf_r = Tensor::zeros_with([0, 4], DType::U32, dev).unwrap();
    assert!(try_gather_last_shared(&x_ovf_r, &idx_ovf_r).unwrap().is_none());
    let x_ovf_l =
        Tensor::zeros_with([2, 1, 0], DType::F32, dev).unwrap().broadcast_to([2, usize::MAX, 0]).unwrap();
    let idx_ovf_l = Tensor::zeros_with([2, 0], DType::U32, dev).unwrap();
    assert!(try_gather_last_shared(&x_ovf_l, &idx_ovf_l).unwrap().is_none());

    assert_registered(&ctx, "sparse_gather parity");
}

#[test]
fn sparse_gather_poison_zero_dims_vram_tape_and_bucket_fallback() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(4) else { return };

    // 1. Zero-dim shapes under poison_uninit(true) produce zero NaNs and exact zero grads.
    for &(b, d, hw, e) in &[(0usize, 4, 8, 12), (2, 0, 8, 12), (2, 4, 8, 0), (2, 4, 0, 12)] {
        let x = Tensor::zeros_with([b, d, hw], DType::F32, dev).unwrap().requires_grad_();
        let idx = Tensor::zeros_with([b, e], DType::U32, dev).unwrap();
        let y = try_gather_last_shared(&x, &idx).unwrap().unwrap();
        assert_eq!(y.dims(), [b, d, e]);
        assert!(f32s(&y).iter().all(|&v| v == 0.0));
        let g = y.backward_with(&Tensor::full_with([b, d, e], 1.0, DType::F32, dev).unwrap()).unwrap();
        let dx = g.get(&x).unwrap();
        assert_eq!(dx.dims(), [b, d, hw]);
        assert!(f32s(dx).iter().all(|&v| v == 0.0));
    }
    // DIRECT (R == HW, hw <= 512) and bucketed (R < HW, hw = 600 > 512) under poison_uninit(true)
    // must overwrite/clear every NaN-poisoned element of both `out` and `d_x`.
    let mut rng = Rng::seed(4109);
    for hw in [1usize, 17, 128, 129, 300, 600] {
        let x = leaf(&Tensor::randn([2, 8, hw], 0.0, 1.0, &mut rng), dev, DType::F32);
        let idx_v = make_indices(2, 64, hw, "edges", &mut rng);
        let idx = Tensor::from_vec(idx_v.clone(), [2, 64]).unwrap().to_device(dev).unwrap();
        let y = try_gather_last_shared(&x, &idx).unwrap().unwrap();
        let dx = y
            .backward_with(&Tensor::full_with([2, 8, 64], 1.0, DType::F32, dev).unwrap())
            .unwrap()
            .remove(&x)
            .unwrap();
        let x_cpu = x.to_device(folo_core::Device::Cpu).unwrap().detach().requires_grad_();
        let y_cpu = cpu_gather_shared_ref(&x_cpu, &Tensor::from_vec(idx_v, [2, 64]).unwrap());
        let dx_cpu = y_cpu.backward_with(&Tensor::ones([2, 8, 64])).unwrap().remove(&x_cpu).unwrap();
        assert_eq!(f32_bits(&y), f32_bits(&y_cpu), "poison fwd hw={hw}");
        assert_eq!(f32_bits(&dx), f32_bits(&dx_cpu), "poison bwd hw={hw}");
    }

    // 2. Non-pinning & compact tape VRAM verification:
    //    `feat_proj` ([B=4, D=48, HW=6400] = 4.92 MiB) is produced by an upstream op, passed to
    //    `try_gather_last_shared` with `idx [4, 10800]` (0.17 MiB), and then dropped.
    //    Only `idx` (0.17 MiB) + `out` (`[4, 48, 10800]` = 8.29 MiB) stay live — NOT `feat_proj` and
    //    NOT an expanded `[4, 48, 10800]` U32 index tensor (8.29 MiB)!
    let (b, d, hw, e) = (4usize, 48usize, 6400usize, 10_800usize);
    let base_x = leaf(&Tensor::zeros([b, d, hw]), dev, DType::F32);
    let idx_big = Tensor::from_vec(make_indices(b, e, hw, "heavy_coll", &mut rng), [b, e])
        .unwrap()
        .to_device(dev)
        .unwrap();
    let old_tape_delta = measure_vram_delta(&ctx, || {
        let feat_proj = base_x.add_scalar(1.0).unwrap();
        let idx_exp = idx_big.unsqueeze(1).unwrap().broadcast_to([b, d, e]).unwrap().contiguous().unwrap();
        let y = feat_proj.gather(2, &idx_exp).unwrap();
        drop(feat_proj);
        y
    });
    let new_tape_delta = measure_vram_delta(&ctx, || {
        let feat_proj = base_x.add_scalar(1.0).unwrap();
        let y = try_gather_last_shared(&feat_proj, &idx_big).unwrap().unwrap();
        drop(feat_proj);
        y
    });
    // Expanded index buffer alone is 4 * 48 * 10800 * 4 = 8,294,400 B (~7.91 MiB).
    assert!(
        old_tape_delta >= new_tape_delta + 7_500_000,
        "expected >= 7.5 MB tape savings (no idx expansion & no feat pinning): old={old_tape_delta} new={new_tape_delta}"
    );
    // And verify `feat_proj` itself was NOT pinned: new_tape_delta is just `y` (~8.3 MiB, pool class <= 10.5 MiB),
    // definitely < `y + feat_proj` (~13.2 MiB)!
    assert!(
        new_tape_delta < 11_000_000,
        "projected feat appears pinned on tape: new_tape_delta={new_tape_delta}"
    );

    // 3. Bucket-selection adaptive halving & fallback under tight storage preflight cap.
    struct CapGuard(Option<u64>);
    impl Drop for CapGuard {
        fn drop(&mut self) {
            set_storage_preflight_cap(self.0);
        }
    }
    let (r_full, direct_full, _, bytes_full) =
        strided::gather_last_shared_buckets(&ctx, 2, 400, 10_800, GATHER_SHARED_DEFAULT_BUCKETS).unwrap();
    assert_eq!((r_full, direct_full), (128, false));
    // Cap strictly below full R=128 bitmap but above R=32 bitmap -> shrinks to a power of 2 < 128!
    let _cap = CapGuard(set_storage_preflight_cap(Some(bytes_full / 2)));
    let shrink = strided::gather_last_shared_buckets(&ctx, 2, 400, 10_800, GATHER_SHARED_DEFAULT_BUCKETS);
    let (r_shrunk, direct_shrunk, _, _) = shrink.expect("shrunk bucket fits");
    assert!(r_shrunk < 128 && r_shrunk.is_power_of_two() && !direct_shrunk);
    // Tiny cap below even R=1 bitmap -> `try_gather_last_shared` gracefully returns `Ok(None)`.
    // Specifically test bitmap-only rejection: B=2, D=1, HW=1, E=1 needs 8 B per tensor (fits 16 B)
    // while its packed vec4<u32> bitmap needs 2 * 1 * 1 * 16 = 32 B (> 16 B).
    let x_small = leaf(&Tensor::zeros([2, 1, 1]), dev, DType::F32);
    let idx_small = Tensor::zeros_with([2, 1], DType::U32, dev).unwrap();
    set_storage_preflight_cap(Some(16));
    let bm_only_fallback = try_gather_last_shared(&x_small, &idx_small).unwrap();
    set_storage_preflight_cap(Some(64));
    let fallback = try_gather_last_shared(&base_x, &idx_big).unwrap();
    drop(_cap);
    assert!(bm_only_fallback.is_none());
    assert!(fallback.is_none());

    assert_registered(&ctx, "sparse_gather poison/vram");
}

#[test]
fn sparse_gather_gpu_finite_diff_and_16_run_determinism() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(4) else { return };
    let mut rng = Rng::seed(4123);

    // 1. Finite-difference gradient checks on both DIRECT (HW = 7) and bucketed (HW = 520, R = 128).
    for &(b, d, hw, e, mode) in &[(2usize, 3, 7, 35, "heavy_coll"), (2, 4, 520, 40, "heavy_coll")] {
        let x = to_dev(&Tensor::randn([b, d, hw], 0.0, 0.7, &mut rng), dev, DType::F32);
        let idx =
            Tensor::from_vec(make_indices(b, e, hw, mode, &mut rng), [b, e]).unwrap().to_device(dev).unwrap();
        let w = to_dev(&Tensor::randn([b, d, e], 0.0, 0.5, &mut rng), dev, DType::F32);
        gpu_finite_diff_sampled(
            &[x],
            |v| try_gather_last_shared(&v[0], &idx).unwrap().unwrap().mul(&w).unwrap(),
            Some(48),
            2e-3,
            &format!("fd hw={hw} e={e}"),
        );
    }

    // 2. Dispatch trace checks: 1 dispatch forward, 3 ops (DIRECT: clear BM + mark + accum) or
    //    4 ops (bucketed: clear BM + clear dP + mark + accum) backward.
    {
        let x_dir = leaf(&Tensor::randn([2, 8, 64], 0.0, 1.0, &mut rng), dev, DType::F32);
        let i_dir = Tensor::from_vec(make_indices(2, 128, 64, "heavy_coll", &mut rng), [2, 128])
            .unwrap()
            .to_device(dev)
            .unwrap();
        let u_dir = to_dev(&Tensor::randn([2, 8, 128], 0.0, 1.0, &mut rng), dev, DType::F32);
        let y_dir = assert_ops(&ctx, &["gather_last_shared"], "direct fwd", || {
            try_gather_last_shared(&x_dir, &i_dir).unwrap().unwrap()
        });
        assert_ops(
            &ctx,
            &["clear", "gather_last_shared_bwd_mark", "gather_last_shared_bwd_accum"],
            "direct bwd",
            || y_dir.backward_with(&u_dir).unwrap(),
        );

        // P5 (hw=400 <= 512) also takes the zero-clear DIRECT path under the default policy.
        let x_p5 = leaf(&Tensor::randn([2, 8, 400], 0.0, 1.0, &mut rng), dev, DType::F32);
        let i_p5 = Tensor::from_vec(make_indices(2, 512, 400, "heavy_coll", &mut rng), [2, 512])
            .unwrap()
            .to_device(dev)
            .unwrap();
        let u_p5 = to_dev(&Tensor::randn([2, 8, 512], 0.0, 1.0, &mut rng), dev, DType::F32);
        let y_p5 = assert_ops(&ctx, &["gather_last_shared"], "p5 direct fwd", || {
            try_gather_last_shared(&x_p5, &i_p5).unwrap().unwrap()
        });
        assert_ops(
            &ctx,
            &["clear", "gather_last_shared_bwd_mark", "gather_last_shared_bwd_accum"],
            "p5 direct bwd",
            || y_p5.backward_with(&u_p5).unwrap(),
        );

        let x_bkt = leaf(&Tensor::randn([2, 8, 600], 0.0, 1.0, &mut rng), dev, DType::F32);
        let i_bkt = Tensor::from_vec(make_indices(2, 512, 600, "heavy_coll", &mut rng), [2, 512])
            .unwrap()
            .to_device(dev)
            .unwrap();
        let u_bkt = to_dev(&Tensor::randn([2, 8, 512], 0.0, 1.0, &mut rng), dev, DType::F32);
        let y_bkt = assert_ops(&ctx, &["gather_last_shared"], "bucketed fwd", || {
            try_gather_last_shared(&x_bkt, &i_bkt).unwrap().unwrap()
        });
        assert_ops(
            &ctx,
            &["clear", "clear", "gather_last_shared_bwd_mark", "gather_last_shared_bwd_accum"],
            "bucketed bwd",
            || y_bkt.backward_with(&u_bkt).unwrap(),
        );
    }

    // 3. 16-replay bitwise determinism across collision-heavy (P5/P3 scale), 1x1, DIRECT, and unique cases.
    for &(label, b, d, hw, e, mode) in &[
        ("p5_heavy_coll", 2usize, 16usize, 400usize, 10_800usize, "heavy_coll"),
        ("p3_coll", 2, 16, 6400, 10_800, "heavy_coll"),
        ("direct_coll", 2, 16, 64, 2_304, "heavy_coll"),
        ("1x1_all_zero", 2, 16, 1, 1_152, "all_zero"),
        ("unique", 2, 16, 400, 200, "unique"),
    ] {
        let x_cpu = Tensor::randn([b, d, hw], 0.0, 0.9, &mut rng);
        let idx_cpu = Tensor::from_vec(make_indices(b, e, hw, mode, &mut rng), [b, e]).unwrap();
        let up_cpu = Tensor::randn([b, d, e], 0.0, 0.7, &mut rng);

        let xc = x_cpu.detach().requires_grad_();
        let cpu_dx_bits =
            f32_bits(cpu_gather_shared_ref(&xc, &idx_cpu).backward_with(&up_cpu).unwrap().get(&xc).unwrap());

        let ig = idx_cpu.to_device(dev).unwrap();
        let ug = to_dev(&up_cpu, dev, DType::F32);
        let mut hashes = HashSet::new();
        for run in 0..16 {
            let xg = leaf(&x_cpu, dev, DType::F32);
            let yg = try_gather_last_shared(&xg, &ig).unwrap().unwrap();
            let gg = yg.backward_with(&ug).unwrap();
            let bits = f32_bits(gg.get(&xg).unwrap());
            assert_eq!(bits, cpu_dx_bits, "{label} replay {run} diverged from CPU");
            hashes.insert(hash_u32_bits(&bits));
        }
        assert_eq!(hashes.len(), 1, "{label}: expected 1/16 distinct grad hashes, got {}", hashes.len());
    }

    assert_registered(&ctx, "sparse_gather determinism");
}
