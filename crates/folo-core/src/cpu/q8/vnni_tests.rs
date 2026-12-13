//! Bit-exactness and edge-case tests for x86-64 VNNI (512-bit AVX-512 VNNI, 256-bit AVX-VNNI, AVX-512 VL,
//! and AVX2) microkernels, K-unrolling boundaries, `VECS` tail specialization, and odd spatial widths.

use super::conv::{PartWeights, QConv, QOut, conv, conv_per_channel};
use super::kernel::{MR, NR, QKernel, Tile, kernel_scalar};
use super::silu::silu_q8;
use super::stem::{QStem, stem_u8};
use super::{C4, Grid, SLACK, alloc, quantize, quantize_per_channel, recycle};

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

fn next_f32(seed: &mut u64, lo: f32, hi: f32) -> f32 {
    lo + (((lcg(seed) >> 40) as f32) / ((1u32 << 24) as f32)) * (hi - lo)
}

#[allow(clippy::too_many_arguments)]
fn dot_part_pixel(
    x_words: &[u32],
    (h, w, groups, k, stride, pad): (usize, usize, usize, usize, usize, usize),
    zeros: &[u8],
    (img, g, r, oy, ox): (usize, usize, usize, usize, usize),
    part: &PartWeights,
) -> i32 {
    let (hw, taps) = (h * w, k * k);
    let (g_start, g_cnt) = (part.row_offset / taps, part.ks / taps);
    let mut acc = 0i64;
    for lg in 0..g_cnt {
        let ic_g = g_start + lg;
        let zw = u32::from_le_bytes(zeros[4 * ic_g..4 * ic_g + 4].try_into().unwrap());
        for ky in 0..k {
            let iy = (oy * stride + ky) as isize - pad as isize;
            for kx in 0..k {
                let ix = (ox * stride + kx) as isize - pad as isize;
                let xw = if iy < 0 || iy >= h as isize || ix < 0 || ix >= w as isize {
                    zw
                } else {
                    x_words[(img * groups + ic_g) * hw + iy as usize * w + ix as usize]
                };
                let (xb, wb) = (
                    xw.to_le_bytes(),
                    part.a[(g * part.ks + lg * taps + ky * k + kx) * MR + r].to_le_bytes(),
                );
                for t in 0..4 {
                    acc += xb[t] as i64 * wb[t] as i8 as i64;
                }
            }
        }
    }
    acc as i32
}

/// Independent scalar reference directly evaluating `cv`'s packed `PartWeights` (`i64` dot sums + exact FMA epilogue).
#[allow(clippy::too_many_arguments)]
fn conv_ref_packed(
    xs: &[C4<'_>],
    n: usize,
    h: usize,
    w: usize,
    cv: &QConv,
    res: Option<(C4<'_>, &[Grid])>,
    out_grids: Option<&[Grid]>,
) -> (Vec<u32>, Vec<f32>) {
    let (oh, ow) = cv.out_hw(h, w);
    let (hw, ohw, og, groups) = (h * w, oh * ow, cv.o / 4, cv.c / 4);
    let (mut out_u8, mut out_f32, mut x_words) =
        (vec![0u32; n * og * ohw], vec![0.0f32; n * cv.o * ohw], vec![0u32; n * groups * hw]);
    for img in 0..n {
        let mut g0 = 0;
        for x in xs {
            let base = x.offset + img * x.img_stride;
            for lg in 0..x.c / 4 {
                x_words[(img * groups + g0 + lg) * hw..][..hw]
                    .copy_from_slice(&x.data[base + lg * hw..][..hw]);
            }
            g0 += x.c / 4;
        }
    }
    let geom = (h, w, groups, cv.k, cv.stride, cv.pad);
    for img in 0..n {
        for g in 0..og {
            for oy in 0..oh {
                for ox in 0..ow {
                    let (px, mut word) = (oy * ow + ox, 0u32);
                    for r in 0..MR {
                        let oc = 4 * g + r;
                        let mut y = if cv.parts.len() == 1 {
                            let part = &cv.parts[0];
                            let acc = dot_part_pixel(&x_words, geom, &cv.zeros, (img, g, r, oy, ox), part);
                            super::silu::fmadd(
                                acc.wrapping_sub(part.corr[oc]) as f32,
                                part.scale[oc],
                                cv.bias[oc],
                            )
                        } else {
                            cv.parts.iter().fold(0.0f32, |sum, part| {
                                let acc =
                                    dot_part_pixel(&x_words, geom, &cv.zeros, (img, g, r, oy, ox), part);
                                super::silu::fmadd(
                                    acc.wrapping_sub(part.corr[oc]) as f32,
                                    part.scale[oc],
                                    sum,
                                )
                            }) + cv.bias[oc]
                        };
                        if cv.silu {
                            y = silu_q8(y);
                        }
                        if let Some((rv, rg)) = &res {
                            let rw = rv.data[rv.offset + img * rv.img_stride + g * ohw + px];
                            let rq = ((rw >> (8 * r)) & 0xFF) as i32;
                            y = super::silu::fmadd(rg[oc].scale, (rq - rg[oc].zero as i32) as f32, y);
                        }
                        if let Some(ogs) = out_grids {
                            word |= (ogs[oc].quantize(y) as u32) << (8 * r);
                        } else {
                            out_f32[(img * cv.o + oc) * ohw + px] = y;
                        }
                    }
                    if out_grids.is_some() {
                        out_u8[(img * og + g) * ohw + px] = word;
                    }
                }
            }
        }
    }
    (out_u8, out_f32)
}

#[derive(Clone, Copy)]
struct ConvSpec<'a> {
    n: usize,
    hw: (usize, usize),
    parts: &'a [usize],
    o: usize,
    ksp: (usize, usize, usize),
    silu: bool,
    res: bool,
    u8_out: bool,
    pc_out: bool,
    decouple: bool,
}

impl Default for ConvSpec<'_> {
    fn default() -> Self {
        Self {
            n: 1,
            hw: (1, 1),
            parts: &[8],
            o: 8,
            ksp: (1, 1, 0),
            silu: true,
            res: false,
            u8_out: true,
            pc_out: false,
            decouple: false,
        }
    }
}

fn check_conv(seed: &mut u64, s: ConvSpec<'_>, tag: &str) {
    let ((h, w), (k, stride, pad), c) = (s.hw, s.ksp, s.parts.iter().sum::<usize>());
    let hw = h * w;
    let p_grids: Vec<Vec<Grid>> = s
        .parts
        .iter()
        .enumerate()
        .map(|(i, &pc)| vec![Grid::from_range(-1.0 - i as f32 * 2.0, 2.5 + (i % 2) as f32); pc])
        .collect();
    let p_grefs: Vec<&[Grid]> = p_grids.iter().map(Vec::as_slice).collect();
    let p_zeros: Vec<Vec<u8>> = p_grids.iter().map(|pg| pg.iter().map(|g| g.zero).collect()).collect();
    let p_zrefs: Vec<&[u8]> = p_zeros.iter().map(Vec::as_slice).collect();
    let x_bufs: Vec<Vec<u32>> = s
        .parts
        .iter()
        .enumerate()
        .map(|(pi, &pc)| {
            if pc == 0 {
                return vec![0u32; SLACK];
            }
            let xf: Vec<f32> = (0..s.n * pc * hw).map(|_| next_f32(seed, -2.0, 3.0)).collect();
            let mut xb = alloc(s.n, pc, hw);
            quantize(&xf, s.n, pc, hw, p_grids[pi][0], &mut xb);
            xb
        })
        .collect();
    let xvs: Vec<C4<'_>> = x_bufs
        .iter()
        .zip(s.parts.iter().enumerate())
        .map(|(xb, (pi, &pc))| C4 {
            data: xb,
            offset: 0,
            img_stride: if pc == 0 { 0 } else { (pc / 4) * hw },
            c: pc,
            zero: p_grids[pi].first().map_or(0, |g| g.zero),
        })
        .collect();
    let wf: Vec<f32> = (0..s.o * c * k * k).map(|_| next_f32(seed, -0.7, 0.7)).collect();
    let bias: Vec<f32> = (0..s.o).map(|_| next_f32(seed, -0.4, 0.4)).collect();
    let cv = QConv::new_parts(&wf, &bias, (s.o, c, k), stride, pad, s.silu, &p_grefs, s.decouple);
    let (oh, ow) = cv.out_hw(h, w);
    let ohw = oh * ow;
    let res_grid = Grid::from_range(-1.2, 1.2);
    let res_grids = vec![res_grid; s.o];
    let mut rb = alloc(s.n, s.o, ohw);
    if s.res {
        let rf: Vec<f32> = (0..s.n * s.o * ohw).map(|_| next_f32(seed, -1.2, 1.2)).collect();
        quantize(&rf, s.n, s.o, ohw, res_grid, &mut rb);
    }
    let rv = C4 { data: &rb, offset: 0, img_stride: (s.o / 4) * ohw, c: s.o, zero: res_grid.zero };
    let out_grid = Grid::from_range(-2.5, 3.5);
    let out_grids: Vec<Grid> = if s.pc_out {
        (0..s.o).map(|i| Grid::from_range(-2.0 - 0.1 * i as f32, 3.0)).collect()
    } else {
        vec![out_grid; s.o]
    };
    let (ref_u8, ref_f32) = conv_ref_packed(
        &xvs,
        s.n,
        h,
        w,
        &cv,
        s.res.then_some((rv, res_grids.as_slice())),
        s.u8_out.then_some(out_grids.as_slice()),
    );
    if s.u8_out {
        let mut got = alloc(s.n, s.o, ohw);
        if s.pc_out {
            conv_per_channel(
                &xvs,
                &p_zrefs,
                s.n,
                h,
                w,
                &cv,
                s.res.then_some((rv, res_grids.as_slice())),
                QOut::U8PerChannel { data: &mut got, grids: &out_grids },
            );
        } else {
            conv(
                &xvs,
                s.n,
                h,
                w,
                &cv,
                s.res.then_some((rv, res_grid)),
                QOut::U8 { data: &mut got, grid: out_grid },
            );
        }
        assert_eq!(
            &got[..s.n * (s.o / 4) * ohw],
            &ref_u8[..],
            "{tag} u8 mismatch n={} {h}x{w} {:?} o={}",
            s.n,
            s.parts,
            s.o
        );
        recycle(got);
    } else {
        let mut got = vec![0.0f32; s.n * s.o * ohw];
        conv(&xvs, s.n, h, w, &cv, s.res.then_some((rv, res_grid)), QOut::F32 { data: &mut got });
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{tag} f32 mismatch n={} {h}x{w} {:?} o={}",
            s.n,
            s.parts,
            s.o
        );
    }
    for (xb, &pc) in x_bufs.into_iter().zip(s.parts) {
        if pc > 0 {
            recycle(xb);
        }
    }
    recycle(rb);
}

#[test]
fn microkernels_bit_exact_across_ks_and_extreme_values() {
    let mut seed = 0xD15EA5E_u64;
    #[allow(unused_mut)]
    let mut kernels: Vec<(&'static str, QKernel)> = vec![("active", super::kernel::kernel())];
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            kernels.push(("kernel_avx2", super::kernel::kernel_avx2 as QKernel));
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni") {
            kernels.push(("kernel_vnni", super::kernel::kernel_vnni as QKernel));
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512vl")
        {
            kernels.push(("kernel_avx512vnni", super::kernel::kernel_avx512vnni as QKernel));
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            kernels.push(("kernel_avx512vnni_zmm", super::vnni512::kernel_avx512vnni_zmm as QKernel));
        }
    }
    for &ks in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
        for mode in 0..5 {
            let a: Vec<i32> = (0..ks * MR)
                .map(|i| match mode {
                    0 => i32::from_le_bytes([0x80; 4]),
                    1 => i32::from_le_bytes([0x7F; 4]),
                    2 => i32::from_le_bytes([0x80, 0x7F, 0, 0xFF]),
                    3 => match i % 7 {
                        0 => i32::from_le_bytes([0x80; 4]),
                        1 => i32::from_le_bytes([0x7F; 4]),
                        2 => i32::from_le_bytes([0x80, 0x7F, 0x80, 0x7F]),
                        _ => (lcg(&mut seed) >> 11) as i32,
                    },
                    _ => (lcg(&mut seed) >> 8) as i32,
                })
                .collect();
            let b_buf: Vec<u32> = (0..ks * (NR + 8))
                .map(|i| match mode {
                    0 | 1 => u32::MAX,
                    2 => u32::from_le_bytes([255, 0, 128, 1]),
                    3 => match i % 5 {
                        0 => u32::MAX,
                        1 => 0,
                        2 => 0xFF00_FF00,
                        _ => (lcg(&mut seed) >> 9) as u32,
                    },
                    _ => (lcg(&mut seed) >> 8) as u32,
                })
                .collect();
            let rows: Vec<*const u32> = (0..ks).map(|p| b_buf[p * (NR + 8)..].as_ptr()).collect();
            for col in [0usize, 1, 3] {
                let mut expected: Tile = [[0; NR]; MR];
                // SAFETY: `a` has `ks * MR` words; each `rows[p]` has `NR + 8 >= col + NR` words.
                unsafe { kernel_scalar(ks, a.as_ptr(), rows.as_ptr(), col, &mut expected) };
                for &(name, kfn) in &kernels {
                    let mut got: Tile = [[0; NR]; MR];
                    // SAFETY: feature gate checked when building `kernels`; bounds valid.
                    unsafe { kfn(ks, a.as_ptr(), rows.as_ptr(), col, &mut got) };
                    assert_eq!(got, expected, "{name} mismatch at ks={ks} mode={mode} col={col}");
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn silu_avx512_matches_scalar_bit_for_bit() {
    if !std::is_x86_feature_detected!("avx512f") {
        return;
    }
    let mut xs = vec![
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        85.0,
        -85.0,
        86.0,
        -86.0,
        1e6,
        -1e6,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::NAN,
        -f32::NAN,
    ];
    xs.extend((-1000..=1000).map(|i| i as f32 * 0.1));
    xs.resize(xs.len().next_multiple_of(32), 0.25);
    #[target_feature(enable = "avx512f")]
    unsafe fn eval32(src: &[f32]) -> [f32; 32] {
        use std::arch::x86_64::*;
        let mut out = [0.0f32; 32];
        // SAFETY: `src.len() >= 32` and `out.len() == 32`.
        unsafe {
            let [r0, r1] = super::vnni512::silu_q8_avx512_x2([
                _mm512_loadu_ps(src.as_ptr()),
                _mm512_loadu_ps(src.as_ptr().add(16)),
            ]);
            _mm512_storeu_ps(out.as_mut_ptr(), r0);
            _mm512_storeu_ps(out.as_mut_ptr().add(16), r1);
        }
        out
    }
    for chunk in xs.as_chunks::<32>().0 {
        // SAFETY: avx512f detected above.
        for (&g, &x) in unsafe { eval32(chunk) }.iter().zip(chunk) {
            let exp = silu_q8(x);
            if x.is_nan() {
                assert!(g.is_nan() && exp.is_nan());
            } else {
                assert_eq!(g.to_bits(), exp.to_bits(), "x={x}");
            }
        }
    }
}

#[test]
fn conv_1x1_and_3x3_and_5x5_odd_tail_shapes_bit_exact() {
    let mut seed = 0x516_C0DE_u64;
    for &(h, w, c, o, silu, res, u8_out) in &[
        (1, 1, 4, 4, true, false, true),
        (1, 7, 12, 8, false, true, true),
        (1, 8, 8, 8, true, true, true),
        (1, 9, 12, 4, true, false, false),
        (1, 15, 20, 8, false, true, true),
        (1, 16, 16, 12, true, true, true),
        (1, 17, 4, 8, true, false, true),
        (1, 23, 12, 8, false, false, false),
        (1, 24, 12, 8, true, true, true),
        (1, 25, 8, 8, true, false, true),
        (1, 31, 12, 8, true, true, false),
        (1, 32, 12, 8, true, true, true),
        (1, 47, 12, 8, false, true, true),
        (1, 48, 12, 8, true, false, true),
        (1, 49, 20, 8, true, true, true),
        (5, 5, 12, 8, true, true, true),
        (20, 20, 12, 16, true, true, true),
    ] {
        check_conv(
            &mut seed,
            ConvSpec { hw: (h, w), parts: &[c], o, silu, res, u8_out, ..Default::default() },
            "1x1",
        );
    }
    for &(h, w) in &[(1, 7), (1, 16), (1, 25), (1, 48), (1, 53), (4, 5)] {
        for decouple in [false, true] {
            check_conv(
                &mut seed,
                ConvSpec { hw: (h, w), parts: &[8, 12], pc_out: true, decouple, ..Default::default() },
                "1x1-multi",
            );
        }
    }
    for &(h, w, c, o, k, s, p) in &[
        (5, 7, 8, 8, 3, 2, 1),
        (5, 16, 12, 8, 3, 2, 1),
        (5, 32, 8, 8, 3, 2, 1),
        (5, 48, 8, 8, 3, 2, 1),
        (5, 50, 8, 8, 3, 2, 1),
        (5, 98, 8, 8, 3, 2, 1),
        (9, 17, 12, 8, 3, 1, 1),
        (9, 49, 8, 8, 3, 1, 1),
        (7, 25, 8, 8, 5, 1, 2),
        (7, 51, 8, 8, 5, 1, 2),
    ] {
        check_conv(
            &mut seed,
            ConvSpec { hw: (h, w), parts: &[c], o, ksp: (k, s, p), res: true, ..Default::default() },
            "spatial",
        );
    }
}

#[test]
fn stem_u8_odd_and_48_boundary_widths_bit_exact() {
    let (mut seed, o) = (0x57E4_0048_u64, 16usize);
    let wf: Vec<f32> = (0..o * 27).map(|_| next_f32(&mut seed, -0.8, 0.8)).collect();
    let bias: Vec<f32> = (0..o).map(|_| next_f32(&mut seed, -0.5, 0.5)).collect();
    let stem = QStem::new(&wf, &bias, (o, 3), 2, 1, true);
    let out_grid = Grid::from_range(-2.0, 4.0);
    for &ow in &[1usize, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 47, 48, 49, 64, 80, 97] {
        let (h, w, oh) = (6usize, 2 * ow, 3usize);
        let ohw = oh * ow;
        let x_rgb0: Vec<u32> = (0..h * w)
            .map(|_| {
                let r = lcg(&mut seed);
                u32::from_le_bytes([(r >> 8) as u8, (r >> 16) as u8, (r >> 24) as u8, 0])
            })
            .collect();
        let mut got = alloc(1, o, ohw);
        stem_u8(&x_rgb0, 1, h, w, &stem, QOut::U8 { data: &mut got, grid: out_grid });
        for g in 0..o / 4 {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut word = 0u32;
                    for r in 0..MR {
                        let (oc, mut acc) = (4 * g + r, 0i32);
                        for ky in 0..3 {
                            let iy = (2 * oy + ky) as isize - 1;
                            for kx in 0..3 {
                                let ix = (2 * ox + kx) as isize - 1;
                                let px = if iy < 0 || iy >= h as isize || ix < 0 || ix >= w as isize {
                                    [0u8; 4]
                                } else {
                                    x_rgb0[iy as usize * w + ix as usize].to_le_bytes()
                                };
                                let wb = stem.a[(g * 9 + ky * 3 + kx) * MR + r].to_le_bytes();
                                acc += (0..4).map(|t| px[t] as i32 * wb[t] as i8 as i32).sum::<i32>();
                            }
                        }
                        let y = silu_q8(super::silu::fmadd(acc as f32, stem.scale[oc], stem.bias[oc]));
                        word |= (out_grid.quantize(y) as u32) << (8 * r);
                    }
                    assert_eq!(
                        got[g * ohw + oy * ow + ox],
                        word,
                        "stem_u8 mismatch ow={ow} g={g} ({oy},{ox})"
                    );
                }
            }
        }
        recycle(got);
    }
}

#[test]
fn per_channel_large_3x3_s1_hits_rotating_strip_bit_exact() {
    let (h, w, c, o, hw, mut seed) = (32, 32, 400, 8, 32 * 32, 0x33_51_u64);
    let x_grids: Vec<Grid> = (0..c).map(|i| Grid::from_range(-1.0 - (i % 4) as f32 * 0.2, 2.0)).collect();
    let x_zeros: Vec<u8> = x_grids.iter().map(|g| g.zero).collect();
    let out_grids: Vec<Grid> = (0..o).map(|i| Grid::from_range(-3.0, 3.0 + i as f32 * 0.1)).collect();
    let xf: Vec<f32> = (0..c * hw).map(|_| next_f32(&mut seed, -1.0, 2.0)).collect();
    let mut xb = vec![0u32; (c / 4) * hw + SLACK];
    quantize_per_channel(&xf, 1, c, hw, &x_grids, &mut xb);
    let xv = C4 { data: &xb, offset: 0, img_stride: (c / 4) * hw, c, zero: 0 };
    let wf: Vec<f32> = (0..o * c * 9).map(|_| next_f32(&mut seed, -0.5, 0.5)).collect();
    let bias: Vec<f32> = (0..o).map(|_| next_f32(&mut seed, -0.2, 0.2)).collect();
    let cv = QConv::new(&wf, &bias, (o, c, 3), 1, 1, true, &x_grids);
    let mut got = alloc(1, o, hw);
    conv_per_channel(
        &[xv],
        &[&x_zeros],
        1,
        h,
        w,
        &cv,
        None,
        QOut::U8PerChannel { data: &mut got, grids: &out_grids },
    );
    let (p0, geom) = (&cv.parts[0], (h, w, c / 4, 3, 1, 1));
    for &(oy, ox) in &[(0, 0), (0, 15), (0, 16), (0, 23), (0, 24), (0, 31), (15, 17), (31, 0), (31, 31)] {
        for g in 0..o / 4 {
            let mut word = 0u32;
            for r in 0..MR {
                let oc = 4 * g + r;
                let acc = dot_part_pixel(&xb, geom, &cv.zeros, (0, g, r, oy, ox), p0);
                let y = silu_q8(super::silu::fmadd((acc - p0.corr[oc]) as f32, p0.scale[oc], cv.bias[oc]));
                word |= (out_grids[oc].quantize(y) as u32) << (8 * r);
            }
            assert_eq!(got[g * hw + oy * w + ox], word, "large 3x3 s1 mismatch at ({oy}, {ox}) g={g}");
        }
    }
    recycle(got);
}

#[test]
fn zero_channel_concat_and_decoupled_padded_wide_multipart_bit_exact() {
    let mut seed = 0x00C4_0097_u64;
    for &(h, w) in &[(1usize, 97usize), (1, 104)] {
        for decouple in [false, true] {
            check_conv(
                &mut seed,
                ConvSpec { hw: (h, w), parts: &[0, 4], decouple, ..Default::default() },
                "zero-ch",
            );
        }
    }
    for u8_out in [true, false] {
        check_conv(
            &mut seed,
            ConvSpec {
                hw: (4, 52),
                parts: &[8, 8],
                ksp: (3, 1, 1),
                res: true,
                u8_out,
                decouple: true,
                ..Default::default()
            },
            "decoupled-3x3",
        );
    }
}

#[test]
fn kernel_name_and_uses_vnni_consistent() {
    assert_eq!(
        super::uses_vnni(),
        matches!(super::kernel_name(), "AVX-512 VNNI (512-bit)" | "AVX-VNNI" | "AVX-512 VNNI")
    );
}

#[test]
fn packed_1x1_direct_and_multipart_bit_exact_across_tails_and_outputs() {
    let mut seed = 0x9AC4_1011_u64;
    let cases = [
        ConvSpec { hw: (32, 33), parts: &[48], o: 16, ..Default::default() },
        ConvSpec { hw: (33, 33), parts: &[48], o: 16, res: true, ..Default::default() },
        ConvSpec {
            hw: (32, 34),
            parts: &[24, 24],
            o: 20,
            silu: false,
            res: true,
            u8_out: false,
            ..Default::default()
        },
        ConvSpec { hw: (31, 35), parts: &[28, 20, 4], o: 16, u8_out: false, ..Default::default() },
        ConvSpec { hw: (32, 35), parts: &[48], o: 16, silu: false, ..Default::default() },
        ConvSpec { hw: (33, 35), parts: &[48], o: 16, res: true, ..Default::default() },
        ConvSpec { hw: (20, 20), parts: &[192], o: 16, res: true, ..Default::default() },
        ConvSpec { hw: (17, 19), parts: &[96, 96], o: 16, u8_out: false, ..Default::default() },
    ];
    for base in cases {
        check_conv(&mut seed, base, "packed-1x1");
        if base.parts.len() > 1 {
            check_conv(&mut seed, ConvSpec { decouple: true, ..base }, "packed-1x1-decoupled");
        }
    }
}

#[test]
fn fused_3x3_multirow_and_shared_small_s1_bit_exact() {
    let mut seed = 0x3333_B47C_u64;
    for &(n, h, w, c, o, s, silu, res, u8_out) in &[
        (1, 1, 7, 8, 8, 1, true, false, true),
        (2, 7, 20, 16, 12, 1, true, true, true),
        (1, 20, 20, 64, 16, 1, true, false, true),
        (1, 24, 25, 16, 12, 1, false, true, false),
        (1, 33, 40, 16, 12, 1, true, true, true),
        (1, 40, 33, 32, 16, 1, true, false, false),
        (2, 10, 18, 12, 8, 2, true, true, true),
        (1, 22, 40, 16, 16, 2, false, false, false),
        (1, 40, 40, 32, 16, 2, true, true, true),
    ] {
        check_conv(
            &mut seed,
            ConvSpec {
                n,
                hw: (h, w),
                parts: &[c],
                o,
                ksp: (3, s, 1),
                silu,
                res,
                u8_out,
                ..Default::default()
            },
            "fused-3x3",
        );
    }
}

#[test]
fn pack_f32_to_rgb0_u8_and_deinterleave_unrolled_bit_exact() {
    let mut seed = 0x57E4_2222_u64;
    for &(n, h, w) in &[(1usize, 1usize, 33usize), (2, 17, 19), (1, 160, 211)] {
        let hw = h * w;
        let src: Vec<f32> = (0..n * 3 * hw).map(|_| next_f32(&mut seed, -0.1, 1.1)).collect();
        let mut got = vec![0u32; n * hw];
        super::pack_f32_to_rgb0_u8(&src, n, h, w, &mut got);
        let cvt = |v: f32| {
            super::silu::minps(super::silu::maxps(v * 255.0, 0.0), 255.0).round_ties_even() as i32 as u8
        };
        for img in 0..n {
            let base = img * 3 * hw;
            for p in 0..hw {
                let exp = u32::from_le_bytes([
                    cvt(src[base + p]),
                    cvt(src[base + hw + p]),
                    cvt(src[base + 2 * hw + p]),
                    0,
                ]);
                assert_eq!(got[img * hw + p], exp, "rgb0 mismatch n={n} {h}x{w} img={img} p={p}");
            }
        }
    }
    for &w in &[0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
        let src: Vec<u32> = (0..w).map(|_| lcg(&mut seed) as u32).collect();
        let (pairs, pad) = (w.div_ceil(2) + 3, 0x1122_3344u32);
        let (mut ev, mut od) = (vec![0u32; pairs], vec![0u32; pairs]);
        super::deinterleave_even_odd(&src, &mut ev, &mut od, pad);
        for j in 0..pairs {
            assert_eq!(
                (ev[j], od[j]),
                (src.get(2 * j).copied().unwrap_or(pad), src.get(2 * j + 1).copied().unwrap_or(pad))
            );
        }
    }
}
