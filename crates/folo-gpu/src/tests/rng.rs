//! GPU-vs-CPU parity and determinism tests for Philox-4x32-10 PRNG kernels and `Tensor::*_on`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};

use super::backend::{assert_close_t, dev};
use super::{assert_close, gpu};

#[test]
fn philox_uniform_matches_cpu_bit_exact_and_wraps_counter() {
    let ctx = gpu!();
    let dev = dev!();
    let backend = folo_core::backend::backend(dev).unwrap();

    // Direct backend parity with explicit counter wrap across u32::MAX (carry into c1).
    for &(len, lo, hi, key, offset) in &[
        (0usize, 0.0f32, 1.0f32, 0u64, 0u64),
        (1, 0.0, 1.0, 42, 7),
        (3, 0.0, 1.0, 0x1234_5678_9abc_def0, u32::MAX as u64 - 1),
        (3, -2.5, 4.5, 0x1234_5678_9abc_def0, u32::MAX as u64 - 1),
        (4, 0.0, 1.0, 0, 0),
        (17, 0.0, 1.0, 0xdead_beef_cafe_babe, u32::MAX as u64 - 2),
        (1027, 0.0, 1.0, 99, 0x0000_0001_ffff_fffe),
        (1027, -3.5, 2.5, 99, 0x0000_0001_ffff_fffe),
        (40_005, 0.0, 1.0, 777, 123_456),
    ] {
        let span = hi - lo;
        // Exact bit equality whenever `span` is a power of two (no FMA contraction possible in `lo + span * u`).
        let exact_bits = span == 0.0 || (span.to_bits() & 0x007f_ffff) == 0;
        for dt in [DType::F32, DType::F16] {
            let cpu = folo_core::backend::backend(Device::Cpu)
                .unwrap()
                .rand_uniform_philox(Device::Cpu, dt, len, lo, hi, key, offset)
                .unwrap();
            let gpu_s = backend.rand_uniform_philox(dev, dt, len, lo, hi, key, offset).unwrap();
            let tc = Tensor::from_storage(cpu, [len]).unwrap();
            let tg = Tensor::from_storage(gpu_s, [len]).unwrap();
            match dt {
                DType::F32 => {
                    let vc = tc.to_vec::<f32>().unwrap();
                    let vg = tg.to_vec::<f32>().unwrap();
                    if exact_bits {
                        let bc: Vec<u32> = vc.into_iter().map(f32::to_bits).collect();
                        let bg: Vec<u32> = vg.into_iter().map(f32::to_bits).collect();
                        assert_eq!(bg, bc, "uniform f32 len={len} [{lo}, {hi}) off={offset:#x}");
                    } else {
                        // GPU compilers may contract `lo + span * u` to FMA; bound by `max(|lo|, |hi|, span) * eps`.
                        let tol = lo.abs().max(hi.abs()).max(span) * f32::EPSILON;
                        assert_close(
                            &vg,
                            &vc,
                            tol,
                            0.0,
                            &format!("uniform f32 len={len} [{lo}, {hi}) off={offset:#x}"),
                        );
                    }
                }
                DType::F16 => {
                    let vc: Vec<u16> =
                        tc.to_vec::<half::f16>().unwrap().into_iter().map(half::f16::to_bits).collect();
                    let vg: Vec<u16> =
                        tg.to_vec::<half::f16>().unwrap().into_iter().map(half::f16::to_bits).collect();
                    if exact_bits {
                        assert_eq!(vg, vc, "uniform f16 len={len} [{lo}, {hi}) off={offset:#x}");
                    } else {
                        assert_eq!(vg.len(), vc.len());
                        for (i, (&g, &c)) in vg.iter().zip(&vc).enumerate() {
                            let (gf, cf) =
                                (half::f16::from_bits(g).to_f32(), half::f16::from_bits(c).to_f32());
                            assert!(
                                (gf - cf).abs() <= span * 2e-3 + 1e-6,
                                "uniform f16 len={len} [{lo}, {hi}) off={offset:#x} [{i}]: {gf} vs {cf}"
                            );
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    // High-level `Tensor::rand_uniform_on` with identical seeded Rng gives bit-exact CPU == GPU.
    for dt in [DType::F32, DType::F16] {
        let mut r_cpu = Rng::seed(2026);
        let mut r_gpu = Rng::seed(2026);
        let tc = Tensor::rand_uniform_on([16, 37], -1.0, 3.0, dt, Device::Cpu, &mut r_cpu).unwrap();
        let tg = Tensor::rand_uniform_on([16, 37], -1.0, 3.0, dt, dev, &mut r_gpu).unwrap();
        assert_eq!(r_cpu.state(), r_gpu.state());
        assert_close_t(
            &tg.to_dtype(DType::F32).unwrap(),
            &tc.to_dtype(DType::F32).unwrap(),
            0.0,
            0.0,
            "uniform_on",
        );
    }

    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn philox_normal_matches_cpu_and_distribution() {
    let ctx = gpu!();
    let dev = dev!();

    for &(shape, mean, std, seed) in &[
        (&[0usize][..], 0.0f32, 1.0f32, 1u64),
        (&[1], 0.0, 1.0, 2),
        (&[7, 13], -1.5, 2.25, 3),
        (&[64, 631], 0.5, 1.75, 4),
    ] {
        let mut r_cpu = Rng::seed(seed);
        let mut r_gpu = Rng::seed(seed);
        let tc = Tensor::randn_on(shape, mean, std, DType::F32, Device::Cpu, &mut r_cpu).unwrap();
        let tg = Tensor::randn_on(shape, mean, std, DType::F32, dev, &mut r_gpu).unwrap();
        let (vc, vg) = (tc.to_vec::<f32>().unwrap(), tg.to_vec::<f32>().unwrap());
        assert!(vg.iter().all(|v| v.is_finite()));
        assert_close(&vg, &vc, 1e-5, 1e-5, &format!("randn_on f32 {shape:?}"));
        if vc.len() >= 10_000 {
            let m = vg.iter().map(|&x| x as f64).sum::<f64>() / vg.len() as f64;
            let var = vg.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / vg.len() as f64;
            assert!((m - mean as f64).abs() < 0.05 && (var.sqrt() - std as f64).abs() < 0.05, "{m} {var}");
        }

        let mut r_cpu16 = Rng::seed(seed + 100);
        let mut r_gpu16 = Rng::seed(seed + 100);
        let tc16 = Tensor::randn_on(shape, mean, std, DType::F16, Device::Cpu, &mut r_cpu16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let tg16 = Tensor::randn_on(shape, mean, std, DType::F16, dev, &mut r_gpu16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        assert_close(
            &tg16.to_vec::<f32>().unwrap(),
            &tc16.to_vec::<f32>().unwrap(),
            2e-2,
            1e-2,
            "randn_on f16",
        );
    }

    assert!(Tensor::rand_uniform_on([4], 2.0, 1.0, DType::F32, dev, &mut Rng::seed(9)).is_err());
    assert!(Tensor::randn_on([4], 0.0, -1.0, DType::F32, dev, &mut Rng::seed(9)).is_err());
    assert!(Tensor::randn_on([4], 0.0, 1.0, DType::U32, dev, &mut Rng::seed(9)).is_err());
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
