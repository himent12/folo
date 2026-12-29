//! Unit tests for `q8::stem` (pixel rounding, `SPD(2×2)` packing, `stem_spd12_u8`, `stem_spd12_f32`, and
//! `stem_spd12_f32_tensor` non-contiguous / error / queued-writer concurrency safety).

use super::*;
use crate::cpu::q8::tests::{c4, pixel_u8_ref, rand_rgb0};
use crate::cpu::q8::{Grid, SLACK, alloc, conv, recycle};
use crate::cpu::test_support::{assert_bits_eq, rand_f32, with_poison_uninit, with_threads};
use crate::rng::Rng;
use crate::{DType, Tensor};

#[test]
fn pixel_rounding_matches_both_sides_of_every_half_step() {
    for byte in 0..255 {
        let half = (byte as f32 + 0.5) / 255.0;
        for v in [half.next_down(), half, half.next_up()] {
            assert_eq!(f32_to_pixel_u8(v), pixel_u8_ref(v), "{v:?}");
        }
    }
}

#[test]
fn pack_f32_to_spd12_c4_matches_scalar_bit_exact() {
    let mut rng = Rng::seed(0x5BD1_2001);
    #[rustfmt::skip]
    let shapes = [(1usize, 2usize, 2usize), (1, 4, 6), (1, 4, 14), (1, 6, 16), (2, 4, 18), (1, 10, 34), (2, 8, 64), (1, 6, 320),
                  (1, 256, 256), (3, 128, 128)];
    for (n, h, w) in shapes {
        let ((oh, ow, hw), ohw) = ((h / 2, w / 2, h * w), (h / 2) * (w / 2));
        let mut x = rand_f32(&mut rng, n * 3 * hw, -0.15, 1.15);
        x[..6].copy_from_slice(&[
            f32::NAN,
            0.5 / 255.0,
            1.5 / 255.0,
            254.5 / 255.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
        ]);
        let (mut got, mut want) = (vec![0u32; n * 3 * ohw], vec![0u32; n * 3 * ohw]);
        pack_f32_to_spd12_c4(&x, n, h, w, &mut got);
        for img in 0..n {
            let dst = &mut want[img * 3 * ohw..(img + 1) * 3 * ohw];
            for oy in 0..oh {
                for ox in 0..ow {
                    let p: [u8; 12] = std::array::from_fn(|k| {
                        let (c, q) = (k % 3, k / 3);
                        let v = x[(img * 3 + c) * hw + (2 * oy + q / 2) * w + 2 * ox + q % 2];
                        pixel_u8_ref(v)
                    });
                    for g in 0..3 {
                        dst[g * ohw + oy * ow + ox] =
                            u32::from_le_bytes(p[4 * g..4 * g + 4].try_into().unwrap());
                    }
                }
            }
        }
        assert_eq!(got, want, "pack_f32_to_spd12_c4 mismatch for ({n}, {h}, {w})");
    }
}

#[test]
fn stem_spd12_u8_matches_pack_plus_conv_bit_exact() {
    let mut rng = Rng::seed(0x5BD1_2002);
    let (pixel_grids, out_grid) = ([Grid { scale: PIXEL_SCALE, zero: 0 }; 12], Grid::from_range(-1.5, 4.5));
    #[rustfmt::skip]
    let cases = [
        (1usize, 3usize, 1usize, 8usize, true), (1, 3, 7, 8, false), (1, 3, 8, 12, true),
        (1, 3, 9, 12, false), (1, 3, 15, 16, true), (1, 3, 16, 16, true), (1, 3, 23, 20, true),
        (1, 3, 24, 16, false), (1, 3, 25, 16, true), (2, 4, 49, 16, true), (1, 6, 160, 16, true),
        (1, 4, 320, 12, true),
    ];
    for (n, oh, ow, o, silu) in cases {
        let ((h, w), ohw) = ((2 * oh, 2 * ow), oh * ow);
        let hw = h * w;
        let (x_rgb0, wt, bias) = (
            rand_rgb0(&mut rng, n * hw),
            rand_f32(&mut rng, o * 12, -0.6, 0.6),
            rand_f32(&mut rng, o, -0.4, 0.4),
        );
        let cv = QConv::new(&wt, &bias, (o, 12, 1), 1, 0, silu, &pixel_grids);

        // Reference: pack `x_rgb0` into `[n, 3, oh, ow]` C4 words, then run `q8::conv`.
        let mut spd = vec![0u32; n * 3 * ohw + SLACK];
        for img in 0..n {
            let src = &x_rgb0[img * hw..(img + 1) * hw];
            let (g0, rest) = spd[img * 3 * ohw..(img + 1) * 3 * ohw].split_at_mut(ohw);
            let (g1, g2) = rest.split_at_mut(ohw);
            for oy in 0..oh {
                pack_rgb0_to_spd12_tail(
                    &src[(2 * oy) * w..(2 * oy + 1) * w],
                    &src[(2 * oy + 1) * w..(2 * oy + 2) * w],
                    &mut g0[oy * ow..(oy + 1) * ow],
                    &mut g1[oy * ow..(oy + 1) * ow],
                    &mut g2[oy * ow..(oy + 1) * ow],
                    0,
                    ow,
                );
            }
        }
        let spd_view = c4(&spd, 0, 3 * ohw, 12, 0);
        let pc_grids: Vec<Grid> =
            (0..o).map(|i| Grid::from_range(-1.2 - 0.05 * i as f32, 3.0 + 0.1 * i as f32)).collect();
        fn mk_out<'a>(pc: bool, data: &'a mut [u32], grids: &'a [Grid], grid: Grid) -> QOut<'a> {
            if pc { QOut::U8PerChannel { data, grids } } else { QOut::U8 { data, grid } }
        }
        for pc in [false, true] {
            let (mut got, mut want) = (alloc(n, o, ohw), alloc(n, o, ohw));
            stem_spd12_u8(&x_rgb0, n, h, w, &cv, mk_out(pc, &mut got, &pc_grids, out_grid));
            conv(&[spd_view], n, oh, ow, &cv, None, mk_out(pc, &mut want, &pc_grids, out_grid));
            assert_eq!(
                &got[..n * (o / 4) * ohw],
                &want[..n * (o / 4) * ohw],
                "stem_spd12_u8 pc={pc} n={n} {oh}x{ow} o={o} silu={silu}"
            );
            recycle(got);
            recycle(want);
        }
        let (mut got_f, mut want_f) = (vec![0.0f32; n * o * ohw], vec![0.0f32; n * o * ohw]);
        stem_spd12_u8(&x_rgb0, n, h, w, &cv, QOut::F32 { data: &mut got_f });
        conv(&[spd_view], n, oh, ow, &cv, None, QOut::F32 { data: &mut want_f });
        assert_bits_eq(&got_f, &want_f, "stem_spd12_u8 F32");
    }
}

#[test]
fn stem_spd12_f32_matches_pack_plus_conv_bit_exact() {
    let mut rng = Rng::seed(0x5BD1_2003);
    let (pixel_grids, out_grid) = ([Grid { scale: PIXEL_SCALE, zero: 0 }; 12], Grid::from_range(-1.5, 4.5));
    #[rustfmt::skip]
    let cases = [
        (1usize, 3usize, 1usize, 8usize, true), (1, 3, 7, 8, false), (1, 3, 8, 12, true),
        (1, 3, 9, 12, false), (1, 3, 15, 16, true), (1, 3, 16, 16, false), (1, 3, 24, 16, true),
        (1, 3, 25, 16, true), (2, 4, 49, 16, true), (1, 4, 320, 12, true),
    ];
    with_poison_uninit(|| {
        for (n, oh, ow, o, silu) in cases {
            let ((h, w), ohw) = ((2 * oh, 2 * ow), oh * ow);
            let hw = h * w;
            let (mut x_f32, wt, bias) = (
                rand_f32(&mut rng, n * 3 * hw, -0.15, 1.15),
                rand_f32(&mut rng, o * 12, -0.6, 0.6),
                rand_f32(&mut rng, o, -0.4, 0.4),
            );
            let special = [
                f32::NAN,
                f32::NEG_INFINITY,
                f32::INFINITY,
                0.5 / 255.0,
                1.5 / 255.0,
                254.5 / 255.0,
                -0.0,
                0.0,
            ];
            let k = special.len().min(x_f32.len());
            x_f32[..k].copy_from_slice(&special[..k]);
            let cv = QConv::new(&wt, &bias, (o, 12, 1), 1, 0, silu, &pixel_grids);

            let mut spd = vec![0u32; n * 3 * ohw + SLACK];
            pack_f32_to_spd12_c4(&x_f32, n, h, w, &mut spd[..n * 3 * ohw]);
            let spd_view = c4(&spd, 0, 3 * ohw, 12, 0);
            let pc_grids: Vec<Grid> =
                (0..o).map(|i| Grid::from_range(-1.2 - 0.05 * i as f32, 3.0 + 0.1 * i as f32)).collect();
            fn mk_out<'a>(pc: bool, data: &'a mut [u32], grids: &'a [Grid], grid: Grid) -> QOut<'a> {
                if pc { QOut::U8PerChannel { data, grids } } else { QOut::U8 { data, grid } }
            }
            for pc in [false, true] {
                let (mut got, mut want) = (alloc(n, o, ohw), alloc(n, o, ohw));
                stem_spd12_f32(&x_f32, n, h, w, &cv, mk_out(pc, &mut got, &pc_grids, out_grid));
                conv(&[spd_view], n, oh, ow, &cv, None, mk_out(pc, &mut want, &pc_grids, out_grid));
                assert_eq!(
                    &got[..n * (o / 4) * ohw],
                    &want[..n * (o / 4) * ohw],
                    "stem_spd12_f32 pc={pc} n={n} {oh}x{ow} o={o} silu={silu}"
                );
                if ow == 49 && !pc {
                    let mut mt = alloc(n, o, ohw);
                    with_threads(4, || {
                        stem_spd12_f32(&x_f32, n, h, w, &cv, QOut::U8 { data: &mut mt, grid: out_grid })
                    });
                    assert_eq!(&mt[..n * (o / 4) * ohw], &want[..n * (o / 4) * ohw], "stem_spd12_f32 4t");
                    recycle(mt);
                }
                recycle(got);
                recycle(want);
            }
            let (mut got_f, mut want_f) = (vec![0.0f32; n * o * ohw], vec![0.0f32; n * o * ohw]);
            stem_spd12_f32(&x_f32, n, h, w, &cv, QOut::F32 { data: &mut got_f });
            conv(&[spd_view], n, oh, ow, &cv, None, QOut::F32 { data: &mut want_f });
            assert_bits_eq(&got_f, &want_f, "stem_spd12_f32 F32");
        }
    });
}

#[test]
fn stem_spd12_f32_tensor_handles_non_contiguous_errors_and_queued_writer_without_deadlock() {
    let mut rng = Rng::seed(0x5BD1_2004);
    let (n, h, w, o) = (1usize, 16usize, 16usize, 12usize);
    let (oh, ow) = (h / 2, w / 2);
    let (ohw, words) = (oh * ow, n * (o / 4) * oh * ow);
    let (pixel_grids, out_grid) = ([Grid { scale: PIXEL_SCALE, zero: 0 }; 12], Grid::from_range(-1.5, 4.5));
    let (wt, bias) = (rand_f32(&mut rng, o * 12, -0.6, 0.6), rand_f32(&mut rng, o, -0.4, 0.4));
    let cv = QConv::new(&wt, &bias, (o, 12, 1), 1, 0, true, &pixel_grids);

    // 1. Contiguous + non-contiguous (narrow + transpose) views match `stem_spd12_f32` bit-for-bit across 1t/4t.
    let raw = Tensor::rand_uniform([n, 3, w, h + 2], -0.1, 1.1, &mut rng);
    let x_strided = raw.narrow(3, 1, h).unwrap().transpose(2, 3).unwrap();
    assert!(x_strided.layout().contiguous_range().is_none());
    let x_flat = x_strided.to_vec::<f32>().unwrap();
    let mut want = alloc(n, o, ohw);
    stem_spd12_f32(&x_flat, n, h, w, &cv, QOut::U8 { data: &mut want, grid: out_grid });
    for t in [1usize, 4] {
        let mut got = alloc(n, o, ohw);
        with_threads(t, || {
            stem_spd12_f32_tensor(&x_strided, &cv, QOut::U8 { data: &mut got, grid: out_grid }).unwrap();
        });
        assert_eq!(&got[..words], &want[..words], "strided tensor {t}t");
        recycle(got);
    }

    // 2. Non-F32 and wrong-channel inputs return Err cleanly; empty offset views succeed across 1t/4t.
    let mut scratch = alloc(n, o, ohw);
    let x_f16 = Tensor::zeros([n, 3, h, w]).to_dtype(DType::F16).unwrap();
    assert!(stem_spd12_f32_tensor(&x_f16, &cv, QOut::U8 { data: &mut scratch, grid: out_grid }).is_err());
    let x_c4 = Tensor::zeros([n, 4, h, w]);
    assert!(stem_spd12_f32_tensor(&x_c4, &cv, QOut::U8 { data: &mut scratch, grid: out_grid }).is_err());
    recycle(scratch);

    let x_empty_off = Tensor::zeros([0, 4]).narrow(1, 1, 3).unwrap().reshape([0, 3, h, w]).unwrap();
    for t in [1usize, 4] {
        let mut empty_out = alloc(0, o, ohw);
        with_threads(t, || {
            stem_spd12_f32_tensor(&x_empty_off, &cv, QOut::U8 { data: &mut empty_out, grid: out_grid })
                .unwrap();
        });
        recycle(empty_out);
    }

    // 3. Genuine breadth-first (FIFO) 2-worker Rayon pool with a queued sibling `fill_assign` writer on the
    //    same input tensor: when worker 2 is occupied, nested `run_par` joins pop the older queued writer on
    //    worker 1 before running the second band. Must finish within the timeout (no read guard spans `run_par`)
    //    and produce a tear-free output matching either the pre-write or post-write tensor.
    #[cfg(not(target_arch = "wasm32"))]
    {
        struct ReleaseOnDrop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for ReleaseOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Release);
            }
        }

        #[allow(deprecated)]
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).breadth_first().build().unwrap();
        let mut want_a = alloc(n, o, ohw);
        let mut want_b = alloc(n, o, ohw);
        stem_spd12_f32(
            &vec![0.1f32; n * 3 * h * w],
            n,
            h,
            w,
            &cv,
            QOut::U8 { data: &mut want_a, grid: out_grid },
        );
        stem_spd12_f32(
            &vec![0.85f32; n * 3 * h * w],
            n,
            h,
            w,
            &cv,
            QOut::U8 { data: &mut want_b, grid: out_grid },
        );

        let cv_arc = std::sync::Arc::new(cv);
        for iter in 0..8 {
            let x = Tensor::full([n, 3, h, w], 0.1);
            let cv_ref = std::sync::Arc::clone(&cv_arc);
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let busy_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (tx, rx) = std::sync::mpsc::channel();
            let (b_spin, d_spin) = (std::sync::Arc::clone(&barrier), std::sync::Arc::clone(&busy_done));
            pool.spawn(move || {
                b_spin.wait();
                while !d_spin.load(std::sync::atomic::Ordering::Acquire) {
                    std::hint::spin_loop();
                }
            });
            pool.spawn(move || {
                barrier.wait();
                let _release = ReleaseOnDrop(&busy_done);
                let mut got = alloc(n, o, ohw);
                rayon::join(
                    || {
                        stem_spd12_f32_tensor(&x, &cv_ref, QOut::U8 { data: &mut got, grid: out_grid })
                            .unwrap();
                    },
                    || {
                        x.fill_assign(0.85).unwrap();
                    },
                );
                let _ = tx.send(got);
            });
            let got = rx
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap_or_else(|_| panic!("queued writer deadlock at iter {iter}"));
            assert!(
                got[..words] == want_a[..words] || got[..words] == want_b[..words],
                "queued writer iter {iter}: output torn between pre-write and post-write snapshots"
            );
            recycle(got);
        }
        recycle(want_a);
        recycle(want_b);
    }
    recycle(want);
}
