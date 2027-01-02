//! GPU integration tests for opt-in compact shared-index gather (`try_gather_last_shared`)
//! and its deterministic two-pass bucketed bitmap backward.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::kernels::strided::{self, GATHER_SHARED_DEFAULT_BUCKETS};
use folo_gpu::{set_storage_preflight_cap, try_gather_last_shared};

use super::{
    PoisonGuard, PreflightCapGuard, TEST_LOCK, assert_deterministic, assert_ops, assert_registered, cpu_leaf,
    f32_bits, f32s, full_on, gpu_finite_diff_sampled, leaf, measure_vram_delta, private_dev_with_buffers,
    private_no_f16_dev, to_dev, zeros_on,
};

fn cpu_gather_ref(x: &Tensor, idx: &Tensor) -> Tensor {
    let ((b, d, _), (_, e)) = (x.dims3().unwrap(), idx.dims2().unwrap());
    x.gather(2, &idx.unsqueeze(1).unwrap().broadcast_to([b, d, e]).unwrap().contiguous().unwrap()).unwrap()
}

fn make_indices(b: usize, e: usize, hw: usize, mode: &str, rng: &mut Rng) -> Tensor {
    let mut out = Vec::with_capacity(b * e);
    for (bi, ei) in (0..b).flat_map(|bi| (0..e).map(move |ei| (bi, ei))) {
        let v = match mode {
            "all_zero" => 0,
            "heavy_coll" => match (ei + bi) % 7 {
                0 | 1 => 0,
                2 => hw - 1,
                3 => (bi * 13 + (ei % 5)) % hw,
                _ => (rng.next_u64() as usize) % hw.min(16),
            },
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
    Tensor::from_vec(out, [b, e]).unwrap()
}

#[test]
fn sparse_gather_cpu_vs_gpu_bit_exact_parity_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(4) else { return };
    let mut rng = Rng::seed(4101);

    // 1. Bit-exact CPU vs GPU parity across DIRECT/bucketed, DIRECT+C4, scalar/vec4, word boundaries, 1x1, collisions.
    for &(b, d, hw, e, mode) in &[
        (1, 1, 1, 1, "all_zero"),
        (1, 5, 7, 31, "heavy_coll"),
        (2, 16, 128, 576, "heavy_coll"),
        (2, 16, 129, 576, "heavy_coll"),
        (2, 24, 400, 100, "unique"),
        (1, 16, 1600, 3600, "random"),
        (2, 3, 257, 127, "edges"),
        (2, 3, 257, 128, "edges"),
        (2, 3, 257, 129, "edges"),
        (8, 16, 600, 260, "heavy_coll"),
    ] {
        let (x_c, idx_c, u_c) = (
            Tensor::randn([b, d, hw], 0.0, 0.8, &mut rng),
            make_indices(b, e, hw, mode, &mut rng),
            Tensor::randn([b, d, e], 0.0, 0.6, &mut rng),
        );
        let (xc, xg) = (cpu_leaf(&x_c), leaf(&x_c, dev, DType::F32));
        let (yc, yg) = (
            cpu_gather_ref(&xc, &idx_c),
            try_gather_last_shared(&xg, &idx_c.to_device(dev).unwrap()).unwrap().unwrap(),
        );
        let (gc, gg) =
            (yc.backward_with(&u_c).unwrap(), yg.backward_with(&to_dev(&u_c, dev, DType::F32)).unwrap());
        let tag = format!("b={b} d={d} hw={hw} e={e} {mode}");
        assert_eq!(f32_bits(&yg), f32_bits(&yc), "{tag} fwd");
        assert_eq!(f32_bits(gg.get(&xg).unwrap()), f32_bits(gc.get(&xc).unwrap()), "{tag} bwd");
    }

    // 2. Strided/offset/transposed inputs + broadcast upstream + repeated/consuming bwd + F16 upstream + !f16.
    let (b, d, hw, e) = (2usize, 6usize, 140usize, 72usize);
    let (x_raw, idx_raw, u_raw) = (
        Tensor::randn([b + 1, hw, d], 0.0, 0.7, &mut rng),
        make_indices(b + 1, e, hw, "heavy_coll", &mut rng),
        Tensor::randn([b, 1, e], 0.0, 0.5, &mut rng),
    );
    let (xc_l, xg_l) = (cpu_leaf(&x_raw), leaf(&x_raw, dev, DType::F32));
    let (xc_v, ic_v, uc_b) = (
        xc_l.narrow(0, 1, b).unwrap().transpose(1, 2).unwrap(),
        idx_raw.narrow(0, 1, b).unwrap(),
        u_raw.broadcast_to([b, d, e]).unwrap(),
    );
    let yc = cpu_gather_ref(&xc_v, &ic_v);
    let gc = yc.backward_with(&uc_b).unwrap();
    let (xg_v, ig_v, ug_b) = (
        xg_l.narrow(0, 1, b).unwrap().transpose(1, 2).unwrap(),
        idx_raw.to_device(dev).unwrap().narrow(0, 1, b).unwrap(),
        to_dev(&u_raw, dev, DType::F32).broadcast_to([b, d, e]).unwrap(),
    );
    let yg = try_gather_last_shared(&xg_v, &ig_v).unwrap().unwrap();
    let want_dx = f32_bits(gc.get(&xc_l).unwrap());
    assert_eq!(f32_bits(&yg), f32_bits(&yc), "strided fwd");
    assert_eq!(f32_bits(yg.backward_with(&ug_b).unwrap().get(&xg_l).unwrap()), want_dx);
    assert_eq!(f32_bits(yg.backward_with_consuming(&ug_b).unwrap().get(&xg_l).unwrap()), want_dx);

    let up16_c = uc_b.contiguous().unwrap().to_dtype(DType::F16).unwrap();
    let xc16 = cpu_leaf(&xc_v);
    let gc16 = f32_bits(
        cpu_gather_ref(&xc16, &ic_v)
            .backward_with(&up16_c.to_dtype(DType::F32).unwrap())
            .unwrap()
            .get(&xc16)
            .unwrap(),
    );
    let check_f16_up = |td: Device| {
        let xl = leaf(&xc_v.contiguous().unwrap(), td, DType::F32);
        let out =
            try_gather_last_shared(&xl, &ic_v.contiguous().unwrap().to_device(td).unwrap()).unwrap().unwrap();
        assert_eq!(
            f32_bits(out.backward_with(&up16_c.to_device(td).unwrap()).unwrap().get(&xl).unwrap()),
            gc16
        );
    };
    check_f16_up(dev);
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        check_f16_up(dev_nf);
        ctx_nf.sync().unwrap();
        assert_registered(&ctx_nf, "sparse_gather !f16");
    }

    // 3. Out-of-range indices (idx >= hw).
    let x_oob = leaf(&Tensor::arange(1.0, 17.0, 1.0).unwrap().reshape([2, 2, 4]).unwrap(), dev, DType::F32);
    let idx_oob =
        Tensor::from_vec(vec![0u32, 4, u32::MAX, 3, 2, 99, 2, 1], [2, 4]).unwrap().to_device(dev).unwrap();
    let y_oob = try_gather_last_shared(&x_oob, &idx_oob).unwrap().unwrap();
    assert_eq!(
        f32s(&y_oob),
        vec![1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 0.0, 8.0, 11.0, 0.0, 11.0, 10.0, 15.0, 0.0, 15.0, 14.0]
    );
    let g_oob = y_oob.backward_with(&full_on([2, 2, 4], 1.0, DType::F32, dev)).unwrap();
    assert_eq!(
        f32s(g_oob.get(&x_oob).unwrap()),
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 2.0, 0.0]
    );

    // 4. Frozen input, CPU fallback, device/shape mismatch, ModifiedInPlace (only idx, including narrow), overflow.
    let (x_fr, i_fr) = (
        to_dev(&Tensor::randn([2, 4, 10], 0.0, 1.0, &mut rng), dev, DType::F32),
        make_indices(2, 12, 10, "heavy_coll", &mut rng).to_device(dev).unwrap(),
    );
    let y_fr = try_gather_last_shared(&x_fr, &i_fr).unwrap().unwrap();
    assert!(
        !y_fr.requires_grad()
            && f32_bits(&y_fr)
                == f32_bits(&cpu_gather_ref(
                    &x_fr.to_device(Device::Cpu).unwrap(),
                    &i_fr.to_device(Device::Cpu).unwrap()
                ))
    );
    assert!(
        try_gather_last_shared(&Tensor::zeros([2, 4, 8]), &zeros_on([2, 4], DType::U32, Device::Cpu))
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        try_gather_last_shared(&x_fr, &zeros_on([2, 4], DType::U32, Device::Cpu)),
        Err(CoreError::DeviceMismatch { .. })
    ));
    assert!(matches!(
        try_gather_last_shared(&x_fr, &zeros_on([3, 4], DType::U32, dev)),
        Err(CoreError::ShapeMismatch { .. })
    ));

    let (x_mip, idx_mip) = (
        leaf(&Tensor::randn([2, 4, 16], 0.0, 1.0, &mut rng), dev, DType::F32),
        make_indices(2, 16, 16, "heavy_coll", &mut rng).to_device(dev).unwrap(),
    );
    let y_mip = try_gather_last_shared(&x_mip, &idx_mip).unwrap().unwrap();
    let loss_mip = y_mip.sum_all().unwrap();
    with_no_grad(|| {
        x_mip.fill_assign(42.0).unwrap();
        y_mip.fill_assign(-7.0).unwrap();
    });
    assert!(loss_mip.backward().is_ok());
    with_no_grad(|| idx_mip.fill_assign(0.0).unwrap());
    assert!(matches!(loss_mip.backward(), Err(CoreError::ModifiedInPlace { .. })));

    let (x_nv, idx_base) = (
        leaf(&Tensor::randn([2, 4, 8], 0.0, 1.0, &mut rng), dev, DType::F32),
        make_indices(3, 12, 8, "edges", &mut rng).to_device(dev).unwrap(),
    );
    let loss_nv = try_gather_last_shared(&x_nv, &idx_base.narrow(0, 1, 2).unwrap())
        .unwrap()
        .unwrap()
        .sum_all()
        .unwrap();
    with_no_grad(|| idx_base.fill_assign(0.0).unwrap());
    assert!(matches!(loss_nv.backward(), Err(CoreError::ModifiedInPlace { .. })));

    let x_ovf_r = zeros_on([0, 1, 1], DType::F32, dev).broadcast_to([0, usize::MAX / 2, 1]).unwrap();
    let x_ovf_l = zeros_on([2, 1, 0], DType::F32, dev).broadcast_to([2, usize::MAX, 0]).unwrap();
    assert!(try_gather_last_shared(&x_ovf_r, &zeros_on([0, 4], DType::U32, dev)).unwrap().is_none());
    assert!(try_gather_last_shared(&x_ovf_l, &zeros_on([2, 0], DType::U32, dev)).unwrap().is_none());
    assert_registered(&ctx, "sparse_gather parity");
}

#[test]
fn sparse_gather_poison_vram_preflight_fd_dispatch_and_determinism() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(4) else { return };
    let mut rng = Rng::seed(4109);

    // 1. Zero-dim & DIRECT/bucketed under poison_uninit(true).
    for &(b, d, hw, e) in &[(0usize, 4, 8, 12), (2, 0, 8, 12), (2, 4, 8, 0), (2, 4, 0, 12)] {
        let (x, idx) =
            (zeros_on([b, d, hw], DType::F32, dev).requires_grad_(), zeros_on([b, e], DType::U32, dev));
        let y = try_gather_last_shared(&x, &idx).unwrap().unwrap();
        assert_eq!(y.dims(), [b, d, e]);
        assert!(f32s(&y).iter().all(|&v| v == 0.0));
        let dx = y.backward_with(&full_on([b, d, e], 1.0, DType::F32, dev)).unwrap().remove(&x).unwrap();
        assert!(dx.dims() == [b, d, hw] && f32s(&dx).iter().all(|&v| v == 0.0));
    }
    for hw in [128usize, 300] {
        let (xc_raw, idx_c) =
            (Tensor::randn([2, 8, hw], 0.0, 1.0, &mut rng), make_indices(2, 64, hw, "edges", &mut rng));
        let (xc, xg) = (cpu_leaf(&xc_raw), leaf(&xc_raw, dev, DType::F32));
        let (yc, yg) = (
            cpu_gather_ref(&xc, &idx_c),
            try_gather_last_shared(&xg, &idx_c.to_device(dev).unwrap()).unwrap().unwrap(),
        );
        let (dxc, dxg) = (
            yc.backward_with(&Tensor::ones([2, 8, 64])).unwrap().remove(&xc).unwrap(),
            yg.backward_with(&full_on([2, 8, 64], 1.0, DType::F32, dev)).unwrap().remove(&xg).unwrap(),
        );
        assert_eq!((f32_bits(&yg), f32_bits(&dxg)), (f32_bits(&yc), f32_bits(&dxc)), "poison hw={hw}");
    }

    // 2. Non-pinning & compact tape VRAM + bucket halving / preflight cap fallback.
    let (b, d, hw, e) = (4usize, 48usize, 6400usize, 10_800usize);
    let (base_x, idx_big) = (
        leaf(&Tensor::zeros([b, d, hw]), dev, DType::F32),
        make_indices(b, e, hw, "heavy_coll", &mut rng).to_device(dev).unwrap(),
    );
    let old_d = measure_vram_delta(&ctx, || {
        let fp = base_x.add_scalar(1.0).unwrap();
        let ie = idx_big.unsqueeze(1).unwrap().broadcast_to([b, d, e]).unwrap().contiguous().unwrap();
        let y = fp.gather(2, &ie).unwrap();
        drop(fp);
        y
    });
    let new_d = measure_vram_delta(&ctx, || {
        let fp = base_x.add_scalar(1.0).unwrap();
        let y = try_gather_last_shared(&fp, &idx_big).unwrap().unwrap();
        drop(fp);
        y
    });
    assert!(old_d >= new_d + 7_500_000 && new_d < 11_000_000, "old={old_d} new={new_d}");

    let (r_full, direct_full, _, bytes_full) =
        strided::gather_last_shared_buckets(&ctx, 2, 400, 10_800, GATHER_SHARED_DEFAULT_BUCKETS).unwrap();
    assert_eq!((r_full, direct_full), (128, false));
    let _cap = PreflightCapGuard::set(bytes_full / 2);
    let (r_shrunk, direct_shrunk, _, _) =
        strided::gather_last_shared_buckets(&ctx, 2, 400, 10_800, GATHER_SHARED_DEFAULT_BUCKETS).unwrap();
    assert!(r_shrunk < 128 && r_shrunk.is_power_of_two() && !direct_shrunk);
    set_storage_preflight_cap(Some(16));
    assert!(
        try_gather_last_shared(
            &leaf(&Tensor::zeros([2, 1, 1]), dev, DType::F32),
            &zeros_on([2, 1], DType::U32, dev)
        )
        .unwrap()
        .is_none()
    );
    set_storage_preflight_cap(Some(64));
    assert!(try_gather_last_shared(&base_x, &idx_big).unwrap().is_none());
    drop(_cap);

    // 3. FD + dispatch trace + 16-replay determinism (drop PoisonGuard for clean op tracing).
    drop(_poison);
    let _lk = TEST_LOCK.read().unwrap();
    for &(b, d, hw, e) in &[(2usize, 3, 7, 35), (2, 4, 520, 40)] {
        let (x, idx, w) = (
            to_dev(&Tensor::randn([b, d, hw], 0.0, 0.7, &mut rng), dev, DType::F32),
            make_indices(b, e, hw, "heavy_coll", &mut rng).to_device(dev).unwrap(),
            to_dev(&Tensor::randn([b, d, e], 0.0, 0.5, &mut rng), dev, DType::F32),
        );
        gpu_finite_diff_sampled(
            &[x],
            |v| try_gather_last_shared(&v[0], &idx).unwrap().unwrap().mul(&w).unwrap(),
            Some(48),
            2e-3,
            &format!("fd hw={hw}"),
        );
    }

    let direct_bwd: &[&str] = &["clear", "gather_last_shared_bwd_mark", "gather_last_shared_bwd_accum"];
    let bucket_bwd: &[&str] =
        &["clear", "clear", "gather_last_shared_bwd_mark", "gather_last_shared_bwd_accum"];
    for &(tag, hw, e, want_bwd) in &[
        ("direct", 64usize, 128usize, direct_bwd),
        ("p5 direct", 400, 512, direct_bwd),
        ("bucketed", 600, 512, bucket_bwd),
    ] {
        let (x, idx, u) = (
            leaf(&Tensor::randn([2, 8, hw], 0.0, 1.0, &mut rng), dev, DType::F32),
            make_indices(2, e, hw, "heavy_coll", &mut rng).to_device(dev).unwrap(),
            to_dev(&Tensor::randn([2, 8, e], 0.0, 1.0, &mut rng), dev, DType::F32),
        );
        let y = assert_ops(&ctx, &["gather_last_shared"], tag, || {
            try_gather_last_shared(&x, &idx).unwrap().unwrap()
        });
        assert_ops(&ctx, want_bwd, tag, || y.backward_with(&u).unwrap());
    }

    for &(lbl, b, d, hw, e, mode) in &[
        ("p5_heavy_coll", 2usize, 16usize, 400usize, 10_800usize, "heavy_coll"),
        ("p3_coll", 2, 16, 6400, 10_800, "heavy_coll"),
        ("1x1_all_zero", 2, 16, 1, 1_152, "all_zero"),
    ] {
        let (x_c, idx_c, u_c) = (
            Tensor::randn([b, d, hw], 0.0, 0.9, &mut rng),
            make_indices(b, e, hw, mode, &mut rng),
            Tensor::randn([b, d, e], 0.0, 0.7, &mut rng),
        );
        let xc = cpu_leaf(&x_c);
        let cpu_bits = f32_bits(cpu_gather_ref(&xc, &idx_c).backward_with(&u_c).unwrap().get(&xc).unwrap());
        let (ig, ug) = (idx_c.to_device(dev).unwrap(), to_dev(&u_c, dev, DType::F32));
        assert_deterministic(16, lbl, || {
            let xg = leaf(&x_c, dev, DType::F32);
            let bits = f32_bits(
                try_gather_last_shared(&xg, &ig)
                    .unwrap()
                    .unwrap()
                    .backward_with(&ug)
                    .unwrap()
                    .get(&xg)
                    .unwrap(),
            );
            assert_eq!(bits, cpu_bits, "{lbl} diverged from CPU");
            bits
        });
    }
    assert_registered(&ctx, "sparse_gather all");
}
