//! Int8 kernels against a scalar integer reference: bit-exact on every path (AVX-512 VNNI, AVX-VNNI, AVX2,
//! portable; vectorised or portable epilogues; K-unrolling, odd tails, multi-part, decoupled, per-channel, threads).

use std::sync::atomic::Ordering;

use super::conv::{PartWeights, TASK_MACS, TEST_TASK_MACS, plan};
use super::kernel::{Epi, MR, NR, Out, QKernel, Tile, kernel_scalar};
use super::silu::fmadd;
use super::*;
#[cfg(target_arch = "x86_64")]
use crate::cpu::test_support::assert_same_val;
use crate::cpu::test_support::{assert_bits_eq, assert_panics_with, rand_f32, with_threads};
use crate::rng::Rng;

pub(super) fn c4<'a>(data: &'a [u32], offset: usize, img_stride: usize, c: usize, zero: u8) -> C4<'a> {
    C4 { data, offset, img_stride, c, zero }
}
pub(super) fn codes_shifted(rng: &mut Rng, n: usize, shift: u32, sentinel: u32) -> Vec<u32> {
    (0..n).map(|_| (rng.next_u64() >> shift) as u32).chain(std::iter::repeat_n(sentinel, SLACK)).collect()
}
pub(super) fn codes(rng: &mut Rng, n: usize) -> Vec<u32> {
    codes_shifted(rng, n, 7, 0xDEAD_BEEF)
}
pub(super) fn rand_rgb0(rng: &mut Rng, len: usize) -> Vec<u32> {
    (0..len)
        .map(|_| {
            let r = rng.next_u64();
            u32::from_le_bytes([(r >> 8) as u8, (r >> 16) as u8, (r >> 24) as u8, 0])
        })
        .collect()
}
pub(super) fn pixel_u8_ref(v: f32) -> u8 {
    super::silu::minps(super::silu::maxps(v * 255.0, 0.0), 255.0).round_ties_even() as i32 as u8
}
pub(super) fn check_deinterleave(
    src: &[u32],
    pairs: usize,
    pad: u32,
    f: fn(&[u32], &mut [u32], &mut [u32], u32),
) {
    let (mut ev, mut od) = (vec![0u32; pairs], vec![0u32; pairs]);
    f(src, &mut ev, &mut od, pad);
    for j in 0..pairs {
        assert_eq!(
            (ev[j], od[j]),
            (src.get(2 * j).copied().unwrap_or(pad), src.get(2 * j + 1).copied().unwrap_or(pad))
        );
    }
}
pub(super) fn microkernel_inputs(
    rng: &mut Rng,
    ks: usize,
    mode: usize,
    nr_pad: usize,
) -> (Vec<i32>, Vec<u32>) {
    let a = (0..ks * MR)
        .map(|i| match mode {
            0 => i32::from_le_bytes([0x80; 4]),
            1 => i32::from_le_bytes([0x7F; 4]),
            2 => i32::from_le_bytes([0x80, 0x7F, 0, 0xFF]),
            3 => match i % 7 {
                0 => i32::from_le_bytes([0x80; 4]),
                1 => i32::from_le_bytes([0x7F; 4]),
                2 => i32::from_le_bytes([0x80, 0x7F, 0x80, 0x7F]),
                _ => (rng.next_u64() >> 11) as i32,
            },
            _ => (rng.next_u64() >> 8) as i32,
        })
        .collect();
    let b = (0..ks * (NR + nr_pad))
        .map(|i| match mode {
            0 | 1 => u32::MAX,
            2 => u32::from_le_bytes([255, 0, 128, 1]),
            3 => match i % 5 {
                0 => u32::MAX,
                1 => 0,
                2 => 0xFF00_FF00,
                _ => (rng.next_u64() >> 9) as u32,
            },
            _ => (rng.next_u64() >> 8) as u32,
        })
        .collect();
    (a, b)
}
pub(super) fn check_microkernels(
    rng: &mut Rng,
    ks_list: &[usize],
    modes: &[usize],
    cols: &[usize],
    nr_pad: usize,
    kernels: &[(&str, QKernel)],
) {
    for &ks in ks_list {
        for &mode in modes {
            let (a, b_buf) = microkernel_inputs(rng, ks, mode, nr_pad);
            let rows: Vec<*const u32> = (0..ks).map(|p| b_buf[p * (NR + nr_pad)..].as_ptr()).collect();
            for &col in cols {
                let mut expected: Tile = [[0; NR]; MR];
                // SAFETY: `a` has `ks * MR` words; each `rows[p]` has `NR + nr_pad >= col + NR` words.
                unsafe { kernel_scalar(ks, a.as_ptr(), rows.as_ptr(), col, &mut expected) };
                for &(name, kfn) in kernels {
                    let mut got: Tile = [[0; NR]; MR];
                    // SAFETY: feature gate checked by caller; bounds valid.
                    unsafe { kfn(ks, a.as_ptr(), rows.as_ptr(), col, &mut got) };
                    assert_eq!(got, expected, "{name} mismatch at ks={ks} mode={mode} col={col}");
                }
            }
        }
    }
}
pub(super) fn check_conv_vs_ref(
    (xs, p_zrefs): (&[C4<'_>], &[&[u8]]),
    (n, h, w): (usize, usize, usize),
    cv: &QConv,
    res: Option<(C4<'_>, Grid)>,
    out_grid: Option<(Grid, Option<&[Grid]>)>,
    threads: &[usize],
    tag: &str,
) {
    let ((oh, ow), res_grids) = (cv.out_hw(h, w), res.map(|(_, g)| vec![g; cv.o]));
    let (ohw, ogs) = (oh * ow, out_grid.map(|(g, pc)| pc.map_or_else(|| vec![g; cv.o], |s| s.to_vec())));
    let (ref_u8, ref_f32) = conv_ref_packed(
        xs,
        n,
        h,
        w,
        cv,
        res.map(|(r, _)| (r, res_grids.as_deref().unwrap())),
        ogs.as_deref(),
    );
    for &t in threads {
        let run = || match out_grid {
            Some((og, pc)) => {
                let mut got = alloc(n, cv.o, ohw);
                if let Some(grids) = pc {
                    conv_per_channel(
                        xs,
                        p_zrefs,
                        n,
                        h,
                        w,
                        cv,
                        res.map(|(r, _)| (r, res_grids.as_deref().unwrap())),
                        QOut::U8PerChannel { data: &mut got, grids },
                    );
                } else {
                    conv(xs, n, h, w, cv, res, QOut::U8 { data: &mut got, grid: og });
                }
                assert_eq!(&got[..ref_u8.len()], &ref_u8[..], "{tag} u8 {t}t");
                recycle(got);
            }
            None => {
                let mut got = vec![0.0f32; n * cv.o * ohw];
                conv(xs, n, h, w, cv, res, QOut::F32 { data: &mut got });
                assert_bits_eq(&got, &ref_f32, &format!("{tag} f32 {t}t"));
            }
        };
        if threads.len() == 1 && t == 1 { run() } else { with_threads(t, run) }
    }
}
fn byte_of(w: &[u32], g: usize, hw: usize, p: usize, t: usize) -> u8 {
    w[g * hw + p].to_le_bytes()[t]
}
fn spread(rng: &mut Rng, dense: &[u32], n: usize, per_img: usize, gap: usize) -> Vec<u32> {
    let mut v = Vec::new();
    for img in 0..n {
        v.extend((0..gap).map(|_| rng.next_u64() as u32));
        v.extend_from_slice(&dense[img * per_img..(img + 1) * per_img]);
    }
    v.extend((0..SLACK).map(|_| rng.next_u64() as u32));
    v
}

fn dot_part_pixel(
    x_words: &[u32],
    (h, w, groups, k, stride, pad): (usize, usize, usize, usize, usize, usize),
    zeros: &[u8],
    (img, g, r, oy, ox): (usize, usize, usize, usize, usize),
    part: &PartWeights,
) -> i32 {
    let ((hw, taps), (g_start, g_cnt), mut acc) =
        ((h * w, k * k), (part.row_offset / (k * k), part.ks / (k * k)), 0i64);
    for lg in 0..g_cnt {
        let ic_g = g_start + lg;
        let zw = u32::from_le_bytes(zeros[4 * ic_g..4 * ic_g + 4].try_into().unwrap());
        for ky in 0..k {
            let iy = (oy * stride + ky) as isize - pad as isize;
            for kx in 0..k {
                let ix = (ox * stride + kx) as isize - pad as isize;
                let xw = if (0..h as isize).contains(&iy) && (0..w as isize).contains(&ix) {
                    x_words[(img * groups + ic_g) * hw + iy as usize * w + ix as usize]
                } else {
                    zw
                };
                let (xb, wb) = (
                    xw.to_le_bytes(),
                    part.a[(g * part.ks + lg * taps + ky * k + kx) * MR + r].to_le_bytes(),
                );
                acc += (0..4).map(|t| xb[t] as i64 * wb[t] as i8 as i64).sum::<i64>();
            }
        }
    }
    acc as i32
}

/// Independent scalar reference directly evaluating `cv`'s packed `PartWeights` (`i64` dots + exact FMA epilogue).
pub(super) fn conv_ref_packed(
    xs: &[C4<'_>],
    n: usize,
    h: usize,
    w: usize,
    cv: &QConv,
    res: Option<(C4<'_>, &[Grid])>,
    out_grids: Option<&[Grid]>,
) -> (Vec<u32>, Vec<f32>) {
    let ((oh, ow), (hw, og, groups)) = (cv.out_hw(h, w), (h * w, cv.o / 4, cv.c / 4));
    let (ohw, geom) = (oh * ow, (h, w, groups, cv.k, cv.stride, cv.pad));
    let (mut out_u8, mut out_f32, mut x_words) =
        (vec![0u32; n * og * ohw], vec![0.0f32; n * cv.o * ohw], vec![0u32; n * groups * hw]);
    for img in 0..n {
        let mut g0 = 0;
        for x in xs {
            for lg in 0..x.c / 4 {
                x_words[(img * groups + g0 + lg) * hw..][..hw]
                    .copy_from_slice(&x.data[x.offset + img * x.img_stride + lg * hw..][..hw]);
            }
            g0 += x.c / 4;
        }
    }
    for img in 0..n {
        for g in 0..og {
            for oy in 0..oh {
                for ox in 0..ow {
                    let (px, mut word) = (oy * ow + ox, 0u32);
                    for r in 0..MR {
                        let oc = 4 * g + r;
                        let dot = |p: &PartWeights| {
                            dot_part_pixel(&x_words, geom, &cv.zeros, (img, g, r, oy, ox), p)
                        };
                        let mut y = match cv.parts.as_slice() {
                            [p] => fmadd(dot(p).wrapping_sub(p.corr[oc]) as f32, p.scale[oc], cv.bias[oc]),
                            ps => {
                                ps.iter().fold(0.0f32, |s, p| {
                                    fmadd(dot(p).wrapping_sub(p.corr[oc]) as f32, p.scale[oc], s)
                                }) + cv.bias[oc]
                            }
                        };
                        if cv.silu {
                            y = silu_q8(y);
                        }
                        if let Some((rv, rg)) = &res {
                            let rq = ((rv.data[rv.offset + img * rv.img_stride + g * ohw + px] >> (8 * r))
                                & 0xFF) as i32;
                            y = fmadd(rg[oc].scale, (rq - rg[oc].zero as i32) as f32, y);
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
struct Case<'a> {
    n: usize,
    hw: (usize, usize),
    parts: &'a [usize],
    o: usize,
    ksp: (usize, usize, usize),
    flags: u8, // bit 0: silu, 1: res, 2: u8_out, 3: pc_out, 4: decouple
    gap: usize,
    threads: &'a [usize],
}
const F_SILU: u8 = 1;
const F_RES: u8 = 2;
const F_U8: u8 = 4;
const F_PC: u8 = 8;
const F_DEC: u8 = 16;
const SRU: u8 = F_SILU | F_RES | F_U8;
const SU: u8 = F_SILU | F_U8;
const RU: u8 = F_RES | F_U8;
const SR: u8 = F_SILU | F_RES;

#[allow(clippy::too_many_arguments)]
fn case<'a>(
    n: usize,
    hw: (usize, usize),
    parts: &'a [usize],
    o: usize,
    ksp: (usize, usize, usize),
    flags: u8,
    gap: usize,
    threads: &'a [usize],
) -> Case<'a> {
    Case { n, hw, parts, o, ksp, flags, gap, threads }
}

fn check_case(rng: &mut Rng, s: Case<'_>, tag: &str) {
    let ((h, w), (k, stride, pad), c, hw) = (s.hw, s.ksp, s.parts.iter().sum::<usize>(), s.hw.0 * s.hw.1);
    let (silu, has_res, u8_out, pc_out, decouple) = (
        s.flags & F_SILU != 0,
        s.flags & F_RES != 0,
        s.flags & F_U8 != 0,
        s.flags & F_PC != 0,
        s.flags & F_DEC != 0,
    );
    let p_grids: Vec<Vec<Grid>> =
        s.parts
            .iter()
            .enumerate()
            .map(|(i, &pc)| {
                vec![
                    Grid {
                        scale: rng.uniform(0.01, 0.06) * (1.0 + i as f32),
                        zero: (rng.next_u64() % 256) as u8
                    };
                    pc
                ]
            })
            .collect();
    let p_grefs: Vec<&[Grid]> = p_grids.iter().map(Vec::as_slice).collect();
    let p_zeros: Vec<Vec<u8>> = p_grids.iter().map(|pg| pg.iter().map(|g| g.zero).collect()).collect();
    let p_zrefs: Vec<&[u8]> = p_zeros.iter().map(Vec::as_slice).collect();
    let mk_buf = |rng: &mut Rng, cnt: usize| {
        let d = codes(rng, cnt);
        if s.gap > 0 { spread(rng, &d, s.n, cnt / s.n, s.gap) } else { d }
    };
    let x_bufs: Vec<Vec<u32>> = s
        .parts
        .iter()
        .map(|&pc| if pc == 0 { vec![0u32; SLACK] } else { mk_buf(rng, s.n * (pc / 4) * hw) })
        .collect();
    let xvs: Vec<C4<'_>> = x_bufs
        .iter()
        .zip(s.parts.iter().enumerate())
        .map(|(xb, (pi, &pc))| {
            let (off, stride) = if pc == 0 { (0, 0) } else { (s.gap, (pc / 4) * hw + s.gap) };
            c4(xb, off, stride, pc, p_grids[pi].first().map_or(0, |g| g.zero))
        })
        .collect();
    let (wf, bias) = (rand_f32(rng, s.o * c * k * k, -0.6, 0.6), rand_f32(rng, s.o, -1.5, 1.5));
    let cv = QConv::new_parts(&wf, &bias, (s.o, c, k), stride, pad, silu, &p_grefs, decouple);
    let flat_grids: Vec<Grid> = p_grids.iter().flatten().copied().collect();
    assert_eq!(cv.zeros, flat_grids.iter().map(|g| g.zero).collect::<Vec<_>>(), "{tag} zeros");
    let parts_g: Vec<&[Grid]> =
        if decouple && p_grefs.len() > 1 { p_grefs.clone() } else { vec![&flat_grids] };
    assert_eq!(cv.parts.len(), parts_g.len(), "{tag} parts");
    let (mut ch0, taps) = (0usize, k * k);
    for (part, pg) in cv.parts.iter().zip(parts_g) {
        let pc = pg.len();
        let mut folded = Vec::with_capacity(s.o * pc * taps);
        for oc in 0..s.o {
            for (ic, g) in pg.iter().enumerate() {
                folded.extend(wf[(oc * c + ch0 + ic) * taps..][..taps].iter().map(|&v| v * g.scale));
            }
        }
        let (q, sc) = quantize_weights(&folded, s.o);
        assert_eq!(part.scale, sc, "{tag} scale");
        assert!(
            (0..s.o).all(|oc| part.corr[oc]
                == q[oc * pc * taps..(oc + 1) * pc * taps]
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v as i32 * pg[i / taps].zero as i32)
                    .sum::<i32>()),
            "{tag} corr"
        );
        ch0 += pc;
    }
    let ((oh, ow), rg, og) =
        (cv.out_hw(h, w), Grid { scale: 0.03, zero: 17 }, Grid { scale: 0.05, zero: 40 });
    let rb = if has_res { mk_buf(rng, s.n * (s.o / 4) * oh * ow) } else { Vec::new() };
    let rv = has_res.then(|| (c4(&rb, s.gap, (s.o / 4) * oh * ow + s.gap, s.o, rg.zero), rg));
    let ogs: Vec<Grid> = (0..s.o).map(|i| Grid::from_range(-2.0 - 0.1 * i as f32, 3.0)).collect();
    check_conv_vs_ref(
        (&xvs, &p_zrefs),
        (s.n, h, w),
        &cv,
        rv,
        u8_out.then_some((og, pc_out.then_some(ogs.as_slice()))),
        s.threads,
        tag,
    );
}

fn check_grid_roundtrip_and_ops(
    rng: &mut Rng,
    g: Grid,
    (n, c, h, w): (usize, usize, usize, usize),
    ks: &[usize],
    step: usize,
) {
    let (hw, x) = (h * w, rand_f32(rng, n * c * h * w, -2.0, 3.8));
    let (mut q, mut back, mut up) = (alloc(n, c, hw), vec![0f32; n * c * hw], alloc(n, c, 4 * hw));
    quantize(&x, n, c, hw, g, &mut q);
    let view = c4(&q, 0, c / 4 * hw, c, g.zero);
    dequantize(view, n, hw, g, &mut back);
    x.iter().zip(&back).for_each(|(&a, &b)| assert_eq!(g.dequantize(g.quantize(a)), b));
    let mps: Vec<(usize, Vec<u32>)> = ks
        .iter()
        .map(|&k| {
            let mut mp = alloc(n, c, hw);
            max_pool(view, n, h, w, k, &mut mp);
            (k, mp)
        })
        .collect();
    upsample2(view, n, h, w, &mut up);
    for img in 0..n {
        for ch in 0..c {
            let plane = &back[(img * c + ch) * hw..][..hw];
            for y in (0..h).step_by(step) {
                for xo in (0..w).step_by(step) {
                    for (k, mp) in &mps {
                        let r = k / 2;
                        let mut m = f32::NEG_INFINITY;
                        for yy in y.saturating_sub(r)..=y.saturating_add(r).min(h - 1) {
                            for xx in xo.saturating_sub(r)..=xo.saturating_add(r).min(w - 1) {
                                m = m.max(plane[yy * w + xx]);
                            }
                        }
                        assert_eq!(
                            g.dequantize(byte_of(&mp[img * c / 4 * hw..], ch / 4, hw, y * w + xo, ch % 4)),
                            m,
                            "max_pool k={k}"
                        );
                    }
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let u = byte_of(
                            &up[img * c / 4 * 4 * hw..],
                            ch / 4,
                            4 * hw,
                            (2 * y + dy) * 2 * w + 2 * xo + dx,
                            ch % 4,
                        );
                        assert_eq!(g.dequantize(u), plane[y * w + xo]);
                    }
                }
            }
        }
    }
}

fn check_thread_det(n: usize, c: usize, hw: usize, threads: usize, run: impl Fn(&mut [u32]) + Sync) {
    let (mut a, mut b) = (alloc(n, c, hw), alloc(n, c, hw));
    with_threads(1, || run(&mut a));
    with_threads(threads, || run(&mut b));
    assert_eq!(a[..n * (c / 4) * hw], b[..n * (c / 4) * hw]);
}

#[test]
fn conv_matches_integer_reference_across_threads_and_tails() {
    let (mut rng, mt, s1) = (Rng::seed(100), &[1usize, 3, 8][..], &[1usize][..]);
    let mt_cases = [
        case(1, (7, 9), &[8], 8, (3, 1, 1), SRU, 0, mt),
        case(2, (11, 10), &[12], 16, (3, 2, 1), SU, 0, mt),
        case(1, (13, 13), &[4, 8, 4], 12, (1, 1, 0), RU, 0, mt),
        case(2, (6, 11), &[8, 4], 8, (1, 1, 0), SRU, 37, mt),
        case(2, (7, 9), &[8], 8, (3, 1, 1), SRU, 5, mt),
        case(1, (7, 9), &[16], 8, (1, 1, 0), 0, 0, mt),
        case(1, (5, 6), &[64], 4, (3, 1, 1), SU, 0, mt),
        case(1, (9, 9), &[8], 8, (3, 2, 1), F_SILU, 0, mt),
    ];
    for task_macs in [0, 1] {
        TEST_TASK_MACS.store(task_macs, Ordering::Relaxed);
        mt_cases.into_iter().for_each(|c| check_case(&mut rng, c, "mt"));
    }
    TEST_TASK_MACS.store(0, Ordering::Relaxed);

    #[rustfmt::skip]
    let c1x1 = [
        (1, 1, 4, 4, SU), (1, 7, 12, 8, RU), (1, 8, 8, 8, SRU), (1, 9, 12, 4, F_SILU),
        (1, 15, 20, 8, RU), (1, 16, 16, 12, SRU), (1, 17, 4, 8, SU), (1, 23, 12, 8, 0),
        (1, 24, 12, 8, SRU), (1, 25, 8, 8, SU), (1, 31, 12, 8, SR), (1, 32, 12, 8, SRU),
        (1, 47, 12, 8, RU), (1, 48, 12, 8, SU), (1, 49, 20, 8, SRU), (5, 5, 12, 8, SRU), (20, 20, 12, 16, SRU),
    ];
    for (h, w, c, o, f) in c1x1 {
        check_case(&mut rng, case(1, (h, w), &[c], o, (1, 1, 0), f, 0, s1), "1x1");
    }
    for dec in [0, F_DEC] {
        for (h, w) in [(1, 7), (1, 16), (1, 25), (1, 48), (1, 53), (4, 5)] {
            check_case(&mut rng, case(1, (h, w), &[8, 12], 8, (1, 1, 0), SU | F_PC | dec, 0, s1), "m");
        }
        for (h, w) in [(1usize, 97usize), (1, 104)] {
            check_case(&mut rng, case(1, (h, w), &[0, 4], 8, (1, 1, 0), SU | dec, 0, s1), "z");
        }
    }
    for out_f in [F_U8, 0] {
        check_case(&mut rng, case(1, (4, 52), &[8, 8], 8, (3, 1, 1), SR | F_DEC | out_f, 0, s1), "d3");
    }
    #[rustfmt::skip]
    let spatial = [
        (5, 7, 8, 8, 3, 2, 1), (5, 16, 12, 8, 3, 2, 1), (5, 32, 8, 8, 3, 2, 1), (5, 48, 8, 8, 3, 2, 1),
        (5, 50, 8, 8, 3, 2, 1), (5, 98, 8, 8, 3, 2, 1), (9, 17, 12, 8, 3, 1, 1), (9, 49, 8, 8, 3, 1, 1),
        (15, 55, 8, 8, 3, 2, 0), (7, 25, 8, 8, 5, 1, 2), (7, 51, 8, 8, 5, 1, 2),
    ];
    for (h, w, c, o, k, s, p) in spatial {
        check_case(&mut rng, case(1, (h, w), &[c], o, (k, s, p), SRU, 0, s1), "spatial");
    }
    #[rustfmt::skip]
    let packed = [
        ((32, 33), &[48][..], 16, SU), ((33, 33), &[48][..], 16, SRU), ((32, 34), &[24, 24][..], 20, F_RES),
        ((31, 35), &[28, 20, 4][..], 16, F_SILU), ((32, 35), &[48][..], 16, F_U8), ((33, 35), &[48][..], 16, SRU),
        ((20, 20), &[192][..], 16, SRU), ((17, 19), &[96, 96][..], 16, F_SILU),
    ];
    for (hw, parts, o, f) in packed {
        check_case(&mut rng, case(1, hw, parts, o, (1, 1, 0), f, 0, s1), "packed-1x1");
        if parts.len() > 1 {
            check_case(&mut rng, case(1, hw, parts, o, (1, 1, 0), f | F_DEC, 0, s1), "packed-1x1-decoupled");
        }
    }
    #[rustfmt::skip]
    let f3x3 = [
        (1, 1, 7, 8, 8, 1, SU), (2, 7, 20, 16, 12, 1, SRU), (1, 20, 20, 64, 16, 1, SU),
        (1, 24, 25, 16, 12, 1, F_RES), (1, 33, 40, 16, 12, 1, SRU), (1, 40, 33, 32, 16, 1, F_SILU),
        (2, 10, 18, 12, 8, 2, SRU), (1, 22, 40, 16, 16, 2, 0), (1, 40, 40, 32, 16, 2, SRU),
    ];
    for (n, h, w, c, o, s, f) in f3x3 {
        check_case(&mut rng, case(n, (h, w), &[c], o, (3, s, 1), f, 0, s1), "fused-3x3");
    }
    crate::cpu::test_support::with_poison_uninit(|| {
        for (h, w, k, s, p, f) in [
            (4, 24, 1, 1, 0, SU),
            (4, 25, 1, 1, 0, SRU),
            (4, 24, 1, 1, 0, F_SILU),
            (4, 24, 1, 1, 0, F_U8),
            (6, 25, 3, 1, 1, SU),
        ] {
            check_case(&mut rng, case(1, (h, w), &[16], 12, (k, s, p), f, 0, s1), "poison-epi");
        }
    });
}

#[test]
fn microkernels_bit_exact_across_ks_and_extreme_values() {
    assert_eq!(uses_vnni(), matches!(kernel_name(), "AVX-512 VNNI (512-bit)" | "AVX-VNNI" | "AVX-512 VNNI"));
    let mut rng = Rng::seed(0xD15EA5E);
    #[allow(unused_mut)]
    let mut kernels: Vec<(&'static str, QKernel)> = vec![("active", super::kernel::kernel())];
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        kernels.push(("avx2", super::kernel::kernel_avx2 as QKernel));
        if std::is_x86_feature_detected!("avxvnni") {
            kernels.push(("vnni", super::kernel::kernel_vnni as QKernel));
        }
        if std::is_x86_feature_detected!("avx512vnni") && std::is_x86_feature_detected!("avx512vl") {
            kernels.push(("avx512vnni", super::kernel::kernel_avx512vnni as QKernel));
            if std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
            {
                kernels.push(("avx512vnni_zmm", super::vnni512::kernel_avx512vnni_zmm as QKernel));
            }
        }
    }
    check_microkernels(
        &mut rng,
        &[0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65],
        &[0, 1, 2, 3, 4],
        &[0, 1, 3, 5],
        8,
        &kernels,
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn silu_q8_scalar_avx2_and_avx512_agree() {
    let mut rng = Rng::seed(10);
    let mut xs = rand_f32(&mut rng, 4096, -100.0, 100.0);
    for v in [0.0f32, 1e-30, 85.0, 86.9, 87.0, 88.0, 200.0, f32::MIN_POSITIVE, f32::INFINITY, f32::NAN] {
        xs.extend([v, -v]);
    }
    xs.extend([f32::MAX, f32::MIN, f32::from_bits(0x7fc0_1234)]);
    xs.resize(xs.len().next_multiple_of(96), 0.37);
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn eval_avx2(sc: &[f32; 32]) -> ([f32; 32], [f32; 32], [f32; 32]) {
            use std::arch::x86_64::*;
            let (mut d1, mut d2, mut d4) = ([0f32; 32], [0f32; 32], [0f32; 32]);
            unsafe {
                let x = [0, 8, 16, 24].map(|o| _mm256_loadu_ps(sc.as_ptr().add(o)));
                let [a0, a1] = super::silu::silu_q8_avx2_x2([x[0], x[1]]);
                let [a2, a3] = super::silu::silu_q8_avx2_x2([x[2], x[3]]);
                let y = super::silu::silu_q8_avx2_x4(x);
                for (i, v2) in [a0, a1, a2, a3].into_iter().enumerate() {
                    _mm256_storeu_ps(d1.as_mut_ptr().add(8 * i), super::kernel::silu_q8_avx2(x[i]));
                    _mm256_storeu_ps(d2.as_mut_ptr().add(8 * i), v2);
                    _mm256_storeu_ps(d4.as_mut_ptr().add(8 * i), y[i]);
                }
            }
            (d1, d2, d4)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn eval_avx2_x3(sc: &[f32; 24]) -> [f32; 24] {
            use std::arch::x86_64::*;
            let mut d3 = [0f32; 24];
            unsafe {
                let x = [0, 8, 16].map(|o| _mm256_loadu_ps(sc.as_ptr().add(o)));
                for (i, v) in super::silu::silu_q8_avx2_x3(x).into_iter().enumerate() {
                    _mm256_storeu_ps(d3.as_mut_ptr().add(8 * i), v);
                }
            }
            d3
        }
        for chunk in xs.as_chunks::<32>().0 {
            let (g1, g2, g4) = unsafe { eval_avx2(chunk) };
            for (((&x, &y1), &y2), &y4) in chunk.iter().zip(&g1).zip(&g2).zip(&g4) {
                let want = silu_q8(x);
                assert_same_val(y1, want, "silu_q8_avx2");
                assert_same_val(y2, want, "silu_q8_avx2_x2");
                assert_same_val(y4, want, "silu_q8_avx2_x4");
            }
        }
        for chunk in xs.as_chunks::<24>().0 {
            let g3 = unsafe { eval_avx2_x3(chunk) };
            for (&x, &y3) in chunk.iter().zip(&g3) {
                assert_same_val(y3, silu_q8(x), "silu_q8_avx2_x3");
            }
        }
    }
    if std::is_x86_feature_detected!("avx512f") {
        #[target_feature(enable = "avx512f")]
        unsafe fn eval32(src: &[f32; 32]) -> [f32; 32] {
            use std::arch::x86_64::*;
            let mut out = [0.0f32; 32];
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
            unsafe { eval32(chunk) }
                .iter()
                .zip(chunk)
                .for_each(|(&g, &x)| assert_same_val(g, silu_q8(x), "silu_q8_avx512"));
        }
    }
}

#[test]
fn plan_supports_limits_and_invalid_inputs() {
    for ((n, chunks, og, unit, threads), (input, min_og_blk)) in [
        (1, 67, 32, 4608, 28),
        (1, 17, 64, 3072, 28),
        (1, 1067, 16, 1152, 28),
        (2, 5, 3, 100, 8),
        (1, 9, 40, 9216, 1),
    ]
    .into_iter()
    .flat_map(|c| [(c, (1 << 10, 1)), (c, (1 << 10, 4)), (c, (1 << 30, 1))])
    {
        let (cb, ob) = plan(n, chunks, og, unit, input, min_og_blk, (threads, TASK_MACS));
        let (tasks, macs) = (n * chunks.div_ceil(cb) * og.div_ceil(ob), n * chunks * og * unit);
        assert!((1..=chunks).contains(&cb) && (1..=og).contains(&ob) && tasks <= (3 * threads).max(1));
        assert!((tasks <= n || macs / tasks >= TASK_MACS / 2) && (threads != 1 || tasks == 1));
    }

    assert!(QConv::supports((4, 4, 3), 1, 1) && QConv::supports((8, 4, 1), MAX_STRIDE, MAX_PAD));
    let imax = isize::MAX as usize;
    #[rustfmt::skip]
    let bad = [
        ((6, 4, 1), 1, 0), ((4, 4, 0), 1, 0), ((4, 4, 1), 0, 0), ((4, 4, 1), MAX_STRIDE + 1, 0),
        ((4, 4, 1), 1, MAX_PAD + 1), ((4, 4 * 1024, 3), 1, 1), ((4, 4, usize::MAX), 1, 0), ((0, 4, 3), 1, 1),
        ((4, 0, 3), 1, 1), ((usize::MAX & !3, 4, 1), 1, 0), (((usize::MAX / 4) & !3, 4, 1), 1, 0),
        (((imax / 4) & !3, 4, 1), 1, 0), ((((imax / 16) + 4) & !3, 4, 1), 1, 0),
    ];
    for (shape, s, p) in bad {
        assert!(!QConv::supports(shape, s, p), "{shape:?} s={s} p={p}");
    }
    assert_eq!(
        (
            out_size(80, 80, 3, 1, 1),
            out_size(80, 81, 3, 2, 1),
            out_size(2, 2, 1, 65, 32),
            out_size(1, 2, 3, 1, 0),
            out_size(4, 4, 1, 0, 0),
            out_size(usize::MAX, 4, 1, 1, 1)
        ),
        (Some((80, 80)), Some((40, 41)), Some((2, 2)), None, None, None)
    );
    let (big, n, side) =
        (1usize << (usize::BITS / 2 - 1), usize::MAX / 64 + 1, 1usize << (usize::BITS / 2 - 3));
    assert!(
        conv_size(2, 64, 32, 80, 80, 3, 1, 1) == Some((80, 80))
            && out_size(big, big, 1, 64, 0).is_some()
            && conv_size(1, 64, 4, big, big, 1, 64, 0).is_none()
            && conv_size(n, 4, 64, 1, 1, 1, 1, 0).is_none()
            && conv_size(1, 8, 4, side, side, 1, 1, 0).is_none()
            && conv_size(1, 8, 4, side / 2, side / 2, 1, 1, 0).is_some()
    );
    assert_eq!(
        (conv_size(1, 32, 4, 1, 1, 1, 1, 4096).is_none(), conv_size(1, 4, 4, 1, 2, 3, 1, 0)),
        (usize::BITS == 32, None)
    );

    let g = Grid { scale: 0.05, zero: 10 };
    let cv = QConv::new(&[0.1; 144], &[0.0; 4], (4, 4, 3), 1, 1, true, &[g; 4]);
    let (x0, mut o0) = (vec![0u32; SLACK], vec![0u32; SLACK]);
    conv(&[c4(&x0, 0, 0, 4, g.zero)], 0, 8, 8, &cv, None, QOut::U8 { data: &mut o0, grid: g });
    let run_bad_conv = |msg: &str, pad: usize, (h, w): (usize, usize), z: u8, grids: Vec<Grid>, seed: u64| {
        assert_panics_with(msg, || {
            let cv = QConv::new(&[0.1; 144], &[0.0; 4], (4, 4, 3), 1, pad, false, &grids);
            let (x, mut out) = (codes(&mut Rng::seed(seed), h * w), alloc(1, 4, (h * w).max(1)));
            conv(&[c4(&x, 0, h * w, 4, z)], 1, h, w, &cv, None, QOut::U8 { data: &mut out, grid: g });
        });
    };
    run_bad_conv("zero point", 1, (3, 3), 1, (1..=4).map(|zero| Grid { scale: 0.05, zero }).collect(), 1);
    run_bad_conv("under a 3×3 kernel", 0, (1, 2), 3, vec![Grid { scale: 0.05, zero: 3 }; 4], 2);
    assert_panics_with("c · k²", || {
        let c = 4 * 1024;
        QConv::new(
            &vec![1.0; 4 * c * 9],
            &[0.0; 4],
            (4, c, 3),
            1,
            1,
            false,
            &vec![Grid { scale: 1.0, zero: 255 }; c],
        );
    });
    assert_panics_with("C4: buffer", || {
        c4(&vec![0u32; 128 + SLACK], 128, usize::MAX - 127, 4, 0).check(2, 64)
    });
    let (big_n, x_f, in_q) = ((usize::MAX / 4) + 10_000, vec![0.0f32; 64], vec![0u32; 64 + SLACK]);
    let (mut out_q, mut out_f, mut out_mp) = (vec![0u32; 64 + SLACK], vec![0.0f32; 64], vec![0u32; 64]);
    let view = c4(&in_q, 0, 0, 4, 0);
    assert_panics_with("", || quantize(&x_f, big_n, 4, 1, g, &mut out_q));
    assert_panics_with("", || quantize_per_channel(&x_f, big_n, 4, 1, &[g; 4], &mut out_q));
    assert_panics_with("", || dequantize(view, big_n, 1, g, &mut out_f));
    assert_panics_with("", || dequantize_per_channel(view, big_n, 1, &[g; 4], &mut out_f));
    assert_panics_with("", || max_pool(view, usize::MAX, 1, 2, 3, &mut out_mp));
    assert_panics_with("", || upsample2(view, big_n, 1, 1, &mut out_mp));
    assert_panics_with("", || pack_f32_to_rgb0_u8(&x_f, (usize::MAX / 3) + 4, 1, 1, &mut out_mp));
}

#[test]
fn quantize_weights_epilogue_ties_and_helpers_exact() {
    let (q, s) = quantize_weights(&[127.0, -127.0, 2.5, -2.5, 0.5, -0.5, 1.49, 0.0], 1);
    assert_eq!((s, q), (vec![1.0], vec![127, -127, 3, -3, 1, -1, 1, 0]));
    for m in [1.0f32, 0.1, 3.3, 1e-20, 1e30, f32::MAX] {
        let (q, s) = quantize_weights(&[m, -m, m / 2.0, 0.0], 1);
        assert!(q[0] == 127 && q[1] == -127 && s[0] == m / 127.0 && (q[2] - 64).abs() <= 1);
    }
    assert_eq!(quantize_weights(&[0.0; 8], 2), (vec![0; 8], vec![1.0, 1.0]));

    let (corr, scale, bias, zero) = ([24; MR], [0.5; MR], [0.0; MR], 128);
    let acc: Tile = [std::array::from_fn(|j| 2 * j as i32 + 1); MR];
    let epi = Epi {
        corr: &corr,
        scale: &scale,
        bias: &bias,
        silu: false,
        res: None,
        out: Out::U8 { inv: &[1.0; MR], zero: &[zero; MR] },
    };
    let want: Vec<u32> = (0..NR)
        .map(|j| {
            let lo = (2 * j as i32 + 1 - 24).div_euclid(2);
            u32::from_le_bytes([((if lo % 2 == 0 { lo } else { lo + 1 }) + zero) as u8; 4])
        })
        .collect();
    let (res, mut f, mut q) = ([0u32; NR], [[0f32; NR]; MR], [0u32; NR]);
    epi.apply(&acc, NR, &res, &mut q, &mut f);
    assert_eq!(q.to_vec(), want);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        let mut q = [0u32; NR];
        unsafe { epi.apply_avx2(&acc, &res, &mut q, &mut f) };
        assert_eq!(q.to_vec(), want);
    }

    let (mut rng, g) = (Rng::seed(42), Grid::from_range(-0.3, 5.0));
    assert!(g.dequantize(g.zero) == 0.0 && (0..=255u8).all(|c| g.quantize(g.dequantize(c)) == c));
    check_grid_roundtrip_and_ops(&mut rng, g, (2, 8, 6, 7), &[5], 1);
    for (h, w) in [(11usize, 27usize), (27, 35)] {
        check_grid_roundtrip_and_ops(
            &mut rng,
            Grid::from_range(-1.2, 3.4),
            (2, 8, h, w),
            &[3, 5, usize::MAX],
            3,
        );
    }
    let (g2, n, c, hw) = (Grid::from_range(-1.0, 3.0), 2usize, 8usize, 4096 + 1500);
    let (x, mut q) = (rand_f32(&mut rng, n * c * hw, -1.5, 3.5), alloc(n, c, hw));
    quantize(&x, n, c, hw, g2, &mut q);
    for img in 0..n {
        for ch in 0..c {
            for p in (0..hw).step_by(7) {
                assert_eq!(
                    byte_of(&q[img * c / 4 * hw..], ch / 4, hw, p, ch % 4),
                    g2.quantize(x[(img * c + ch) * hw + p])
                );
            }
        }
    }
    let (n, c, hw) = (2usize, 16usize, 1200usize);
    let grids: Vec<Grid> =
        (0..c).map(|i| Grid::from_range(-0.5 - 0.1 * i as f32, 2.0 + 0.2 * i as f32)).collect();
    let (x, mut q, mut back) =
        (rand_f32(&mut rng, n * c * hw, -2.0, 4.0), alloc(n, c, hw), vec![0f32; n * c * hw]);
    quantize_per_channel(&x, n, c, hw, &grids, &mut q);
    dequantize_per_channel(c4(&q, 0, c / 4 * hw, c, grids[0].zero), n, hw, &grids, &mut back);
    for img in 0..n {
        for (ch, grid) in grids.iter().enumerate() {
            for p in (0..hw).step_by(17) {
                let idx = (img * c + ch) * hw + p;
                assert_eq!(back[idx], grid.dequantize(grid.quantize(x[idx])));
            }
        }
    }
    for (n, h, w) in [(1usize, 1usize, 33usize), (2, 17, 19), (1, 160, 211)] {
        let hw = h * w;
        let (src, mut got) = (rand_f32(&mut rng, n * 3 * hw, -0.1, 1.1), vec![0u32; n * hw]);
        pack_f32_to_rgb0_u8(&src, n, h, w, &mut got);
        for img in 0..n {
            let base = img * 3 * hw;
            for p in 0..hw {
                assert_eq!(
                    got[img * hw + p],
                    u32::from_le_bytes([
                        pixel_u8_ref(src[base + p]),
                        pixel_u8_ref(src[base + hw + p]),
                        pixel_u8_ref(src[base + 2 * hw + p]),
                        0
                    ])
                );
            }
        }
    }
    for w in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
        let src: Vec<u32> = (0..w).map(|_| rng.next_u64() as u32).collect();
        check_deinterleave(&src, w.div_ceil(2) + 3, 0x1122_3344u32, deinterleave_even_odd);
    }
}

#[test]
fn stem_u8_rotating_strip_and_wide_parallel_determinism() {
    let (mut rng, o, out_grid) = (Rng::seed(0x57E4_0048), 16usize, Grid::from_range(-2.0, 4.0));
    let (wf, bias) = (rand_f32(&mut rng, o * 27, -0.8, 0.8), rand_f32(&mut rng, o, -0.5, 0.5));
    let stem = QStem::new(&wf, &bias, (o, 3), 2, 1, true);
    for ow in [1usize, 7, 8, 9, 15, 16, 17, 23, 24, 25, 27, 31, 32, 47, 48, 49, 64, 80, 97] {
        let ((h, w, oh), ohw) = ((6usize, 2 * ow, 3usize), 3 * ow);
        let (x_rgb0, mut got) = (rand_rgb0(&mut rng, h * w), alloc(1, o, ohw));
        stem_u8(&x_rgb0, 1, h, w, &stem, QOut::U8 { data: &mut got, grid: out_grid });
        for g in 0..o / 4 {
            for oy in 0..oh {
                for ox in 0..ow {
                    let word = (0..MR).fold(0u32, |w0, r| {
                        let (oc, mut acc) = (4 * g + r, 0i32);
                        for ky in 0..3 {
                            let iy = (2 * oy + ky) as isize - 1;
                            for kx in 0..3 {
                                let ix = (2 * ox + kx) as isize - 1;
                                if (0..h as isize).contains(&iy) && (0..w as isize).contains(&ix) {
                                    let (px, wb) = (
                                        x_rgb0[iy as usize * w + ix as usize].to_le_bytes(),
                                        stem.a[(g * 9 + ky * 3 + kx) * MR + r].to_le_bytes(),
                                    );
                                    acc += (0..4).map(|t| px[t] as i32 * wb[t] as i8 as i32).sum::<i32>();
                                }
                            }
                        }
                        w0 | ((out_grid.quantize(silu_q8(fmadd(acc as f32, stem.scale[oc], stem.bias[oc])))
                            as u32)
                            << (8 * r))
                    });
                    assert_eq!(got[g * ohw + oy * ow + ox], word, "stem_u8 ow={ow}");
                }
            }
        }
        if ow == 27 {
            check_thread_det(1, o, ohw, 4, |out| {
                stem_u8(&x_rgb0, 1, h, w, &stem, QOut::U8 { data: out, grid: out_grid })
            });
        }
        recycle(got);
    }

    let (h, w, c, o, hw) = (32, 32, 400, 8, 32 * 32);
    let x_grids: Vec<Grid> = (0..c).map(|i| Grid::from_range(-1.0 - (i % 4) as f32 * 0.2, 2.0)).collect();
    let x_zeros: Vec<u8> = x_grids.iter().map(|g| g.zero).collect();
    let out_grids: Vec<Grid> = (0..o).map(|i| Grid::from_range(-3.0, 3.0 + i as f32 * 0.1)).collect();
    let mut xb = vec![0u32; (c / 4) * hw + SLACK];
    quantize_per_channel(&rand_f32(&mut rng, c * hw, -1.0, 2.0), 1, c, hw, &x_grids, &mut xb);
    let (wf, bias) = (rand_f32(&mut rng, o * c * 9, -0.5, 0.5), rand_f32(&mut rng, o, -0.2, 0.2));
    let (cv, mut got) = (QConv::new(&wf, &bias, (o, c, 3), 1, 1, true, &x_grids), alloc(1, o, hw));
    conv_per_channel(
        &[c4(&xb, 0, (c / 4) * hw, c, 0)],
        &[&x_zeros],
        1,
        h,
        w,
        &cv,
        None,
        QOut::U8PerChannel { data: &mut got, grids: &out_grids },
    );
    let (p0, geom) = (&cv.parts[0], (h, w, c / 4, 3, 1, 1));
    for (oy, ox) in [(0, 0), (0, 15), (0, 16), (0, 23), (0, 24), (0, 31), (15, 17), (31, 0), (31, 31)] {
        for g in 0..o / 4 {
            let word = (0..MR).fold(0u32, |w0, r| {
                let oc = 4 * g + r;
                let acc = dot_part_pixel(&xb, geom, &cv.zeros, (0, g, r, oy, ox), p0);
                w0 | ((out_grids[oc].quantize(silu_q8(fmadd(
                    (acc - p0.corr[oc]) as f32,
                    p0.scale[oc],
                    cv.bias[oc],
                ))) as u32)
                    << (8 * r))
            });
            assert_eq!(got[g * hw + oy * w + ox], word, "large 3x3 s1");
        }
    }
    recycle(got);

    for has_res in [false, true] {
        let ((h, w, o, hw), (g0, g1, gout, gres)) = (
            (7usize, 31usize, 8usize, 7 * 31),
            (
                Grid { scale: 0.01, zero: 15 },
                Grid { scale: 0.25, zero: 90 },
                Grid { scale: 0.05, zero: 32 },
                Grid { scale: 0.04, zero: 20 },
            ),
        );
        let (x0, x1, res_buf) = (codes(&mut rng, hw), codes(&mut rng, 2 * hw), codes(&mut rng, o / 4 * hw));
        let (wt, bias) = (rand_f32(&mut rng, o * 108, -0.4, 0.4), rand_f32(&mut rng, o, -1.0, 1.0));
        let cv = QConv::new_parts(&wt, &bias, (o, 12, 3), 1, 1, true, &[&[g0; 4], &[g1; 8]], true);
        assert_eq!(cv.num_parts(), 2);
        let (views, rv) = (
            [c4(&x0, 0, hw, 4, g0.zero), c4(&x1, 0, 2 * hw, 8, g1.zero)],
            has_res.then_some((c4(&res_buf, 0, o / 4 * hw, o, gres.zero), gres)),
        );
        check_thread_det(1, o, hw, 8, |out| {
            conv(&views, 1, h, w, &cv, rv, QOut::U8 { data: out, grid: gout })
        });
    }
    for (n, c, h, w, k) in [(2usize, 256usize, 20usize, 20usize, 5usize), (2, 32, 64, 65, 3)] {
        let hw = h * w;
        assert!(n * (c / 4) * hw >= crate::cpu::PAR_MIN);
        let q = codes(&mut rng, n * (c / 4) * hw);
        check_thread_det(n, c, hw, 4, |out| max_pool(c4(&q, 0, (c / 4) * hw, c, 0), n, h, w, k, out));
    }
    for (c, h, w, s) in [(320usize, 40usize, 40usize, 1usize), (160, 40, 40, 2)] {
        let (o, g_in, g_out) = (8, Grid { scale: 0.05, zero: 17 }, Grid { scale: 0.1, zero: 33 });
        let (wt, bias) = (rand_f32(&mut rng, o * c * 9, -0.2, 0.2), rand_f32(&mut rng, o, -0.5, 0.5));
        let cv = QConv::new(&wt, &bias, (o, c, 3), s, 1, true, &vec![g_in; c]);
        let ((oh, ow), x) = (cv.out_hw(h, w), codes(&mut rng, (c / 4) * h * w));
        check_thread_det(1, o, oh * ow, 4, |out| {
            conv(
                &[c4(&x, 0, (c / 4) * h * w, c, g_in.zero)],
                1,
                h,
                w,
                &cv,
                None,
                QOut::U8 { data: out, grid: g_out },
            )
        });
    }
}
