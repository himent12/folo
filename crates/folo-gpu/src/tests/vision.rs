//! Vision pre-processing and packed `u8` upload/normalize kernel tests against CPU references.

use super::{
    Rng, alloc_private_dev, alloc_private_no_f16_dev, close, f16_dtypes, f32_v, gpu, on_dev, private_gpu,
    read_dtype, read_pod, register_private_dev, trace_names, trace_with, upload_dtype, upload_pod,
};
use crate::kernels::strided::{self, Elem};
use crate::kernels::vision::{
    LetterboxDesc, letterbox_rgb8, rgb8_hwc_to_chw_affine, rgb8_hwc_to_chw_norm, u8_to_float_scale,
    upload_rgb8_hwc_to_chw_norm, upload_u8_scaled,
};
use crate::{DType, GpuContext as Ctx};
use wgpu::Buffer as Buf;

fn round_dt(v: f32, dt: DType) -> f32 {
    if dt == DType::F16 { half::f16::from_f32(v).to_f32() } else { v }
}

#[track_caller]
fn assert_vision_parity(got: &[f32], want: &[f32], dt: DType) {
    assert_eq!(got.len(), want.len());
    if dt == DType::F32 {
        return close(got, want, 0.0, 0.0);
    }
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let (gb, wb) = (half::f16::from_f32(g).to_bits(), half::f16::from_f32(w).to_bits());
        let z = (gb & 0x7fff) == 0 && (wb & 0x7fff) == 0;
        assert!(z || ((gb & 0x8000) == (wb & 0x8000) && gb.abs_diff(wb) <= 1), "[{i}]: {g} vs {w}");
    }
}

#[track_caller]
fn check_sent(
    ctx: &Ctx,
    (o, n, p): (usize, usize, usize),
    (s, dt): (f32, DType),
    w: &[f32],
    f: impl FnOnce(&Buf),
) {
    let (tot, sv) = (o + n + p, round_dt(s, dt));
    let out = upload_dtype(ctx, &vec![sv; tot], dt);
    f(out.raw());
    let got = read_dtype(ctx, out.raw(), tot, dt);
    if n == 0 {
        assert!(got[o..o + n].is_empty() && w.is_empty());
    } else {
        assert_vision_parity(&got[o..o + n], w, dt);
    }
    assert!(got[..o].iter().all(|&v| v == sv) && got[o + n..].iter().all(|&v| v == sv));
}

fn cpu_scale(bytes: &[u8], scale: f32, dt: DType) -> Vec<f32> {
    bytes.iter().map(|&b| round_dt(b as f32 * scale, dt)).collect()
}

fn cpu_hwc_to_chw(rgb: &[u8], (batch, h, w): (usize, usize, usize), scale: f32, dt: DType) -> Vec<f32> {
    cpu_hwc_to_chw_affine(rgb, (batch, h, w), scale, 0.0, dt)
}

fn cpu_hwc_to_chw_affine(
    rgb: &[u8],
    (batch, h, w): (usize, usize, usize),
    scale: f32,
    bias: f32,
    dt: DType,
) -> Vec<f32> {
    let (hw, mut out) = (h * w, vec![0.0f32; batch * 3 * h * w]);
    for b in 0..batch {
        for p in 0..hw {
            let s = (b * hw + p) * 3;
            (0..3)
                .for_each(|c| out[b * 3 * hw + c * hw + p] = round_dt(rgb[s + c] as f32 * scale + bias, dt));
        }
    }
    out
}

fn cpu_hwc_to_chw_affine_fma(
    rgb: &[u8],
    (batch, h, w): (usize, usize, usize),
    scale: f32,
    bias: f32,
) -> Vec<f32> {
    let (hw, mut out) = (h * w, vec![0.0f32; batch * 3 * h * w]);
    for b in 0..batch {
        for p in 0..hw {
            let s = (b * hw + p) * 3;
            (0..3).for_each(|c| out[b * 3 * hw + c * hw + p] = (rgb[s + c] as f32).mul_add(scale, bias));
        }
    }
    out
}

#[track_caller]
fn assert_affine_parity(
    got: &[f32],
    rgb: &[u8],
    shape: (usize, usize, usize),
    scale: f32,
    bias: f32,
    dt: DType,
) {
    let want = cpu_hwc_to_chw_affine(rgb, shape, scale, bias, dt);
    if bias == 0.0 || dt == DType::F16 {
        return assert_vision_parity(got, &want, dt);
    }
    let want_fma = cpu_hwc_to_chw_affine_fma(rgb, shape, scale, bias);
    assert_eq!(got.len(), want.len());
    for (i, ((&g, &w), &wf)) in got.iter().zip(&want).zip(&want_fma).enumerate() {
        assert!(
            g == w || g == wf,
            "[{i}]: got {g} (0x{:08x}) vs non-FMA {w} (0x{:08x}) / FMA {wf} (0x{:08x})",
            g.to_bits(),
            w.to_bits(),
            wf.to_bits(),
        );
    }
}

/// Independent exact-integer CPU reference for `letterbox_rgb8` (shared with `tests/runtime.rs`).
pub(crate) fn cpu_letterbox(src: &[u8], d: &LetterboxDesc, tx: &[u32], ty: &[u32], dt: DType) -> Vec<f32> {
    let ([ow, oh], [sw, sh], [px, py], [rw, rh], [fx, fy]) = (d.out, d.src, d.pad, d.resized, d.prefilter);
    let sample = |gx: usize, gy: usize| -> [u32; 3] {
        let (bx0, bx1, by0, by1) = (gx * fx, (gx * fx + fx).min(sw), gy * fy, (gy * fy + fy).min(sh));
        let mut s = [0u32; 3];
        for y in by0..by1 {
            for x in bx0..bx1 {
                let o = d.src_offset + (y * sw + x) * 3;
                (0..3).for_each(|c| s[c] += src[o + c] as u32);
            }
        }
        let n = ((bx1 - bx0) * (by1 - by0)) as u32;
        s.map(|v| (v + n / 2) / n)
    };
    let (plane, mut want) = (ow * oh, vec![round_dt(f32::from(d.pad_value) * d.scale, dt); 3 * ow * oh]);
    for y in py..py + rh {
        for x in px..px + rw {
            let (dx, dy) = (x - px, y - py);
            let (x0, x1, wx) = (tx[dx] as usize, tx[rw + dx] as usize, tx[2 * rw + dx]);
            let (y0, y1, wy) = (ty[dy] as usize, ty[rh + dy] as usize, ty[2 * rh + dy]);
            let (p00, p10, p01, p11) = (sample(x0, y0), sample(x1, y0), sample(x0, y1), sample(x1, y1));
            let (iwx, iwy) = (2048 - wx, 2048 - wy);
            for c in 0..3 {
                let (top, bot) = (p00[c] * iwx + p10[c] * wx, p01[c] * iwx + p11[c] * wx);
                let v = ((top * iwy + bot * wy + (1 << 21)) >> 22) as f32 * d.scale;
                want[y * ow + x + c * plane] = round_dt(v, dt);
            }
        }
    }
    want
}

pub(super) fn lb_desc(a: [[usize; 2]; 3], b: [[usize; 2]; 3]) -> LetterboxDesc {
    LetterboxDesc {
        src: a[0],
        out: a[1],
        pad: a[2],
        resized: b[0],
        prefilter: b[1],
        src_offset: b[2][0],
        out_offset: b[2][1],
        pad_value: 114,
        scale: 1.0 / 255.0,
        taps: 0,
    }
}

pub(super) fn make_taps(n: usize, lim: usize, w_fn: impl Fn(usize) -> u32) -> Vec<u32> {
    let a: Vec<u32> = (0..n).map(|i| ((i * lim) / n).min(lim - 1) as u32).collect();
    let b: Vec<u32> = a.iter().map(|&v| (v + 1).min(lim as u32 - 1)).collect();
    [a, b, (0..n).map(w_fn).collect()].concat()
}

pub(super) fn check_lb_plain(ctx: &Ctx, sb: &Buf, src: &[u8], d: &LetterboxDesc, (tx, ty): (&[u32], &[u32])) {
    let (tb, n) = (upload_pod(ctx, &[tx, ty].concat()), 3 * d.out[0] * d.out[1]);
    let ob = ctx.alloc(DType::F32.bytes(n)).unwrap();
    letterbox_rgb8(ctx, sb, tb.raw(), ob.raw(), d, DType::F32).unwrap();
    close(&read_dtype(ctx, ob.raw(), n, DType::F32), &cpu_letterbox(src, d, tx, ty, DType::F32), 0.0, 0.0);
}

#[test]
fn u8_to_float_scale_parity_and_slack_safety() {
    let (ctx, scale) = (gpu!(), 1.0 / 255.0);
    let src: Vec<u8> = (0..320usize).map(|i| (i % 256) as u8).collect();
    let sb = ctx.upload(&src).unwrap();
    let cases = [
        (256, 0, 0),
        (256, 4, 4),
        (0, 0, 0),
        (1, 0, 0),
        (3, 4, 0),
        (5, 0, 1),
        (257, 4, 3),
        (13, 1, 0),
        (17, 2, 2),
        (259, 3, 5),
    ];
    for &dt in f16_dtypes(&ctx) {
        for (n, so, oo) in cases {
            let want = cpu_scale(&src[so..so + n], scale, dt);
            let run = |o: &Buf| u8_to_float_scale(&ctx, sb.raw(), o, n, so, oo, scale, dt).unwrap();
            check_sent(&ctx, (oo, n, 7), (-17.25, dt), &want, run);
        }
        for n in [0usize, 1, 3, 15, 256, 261] {
            let buf = upload_u8_scaled(&ctx, &src[..n], scale, dt).unwrap();
            if n > 0 {
                let got = read_dtype(&ctx, buf.raw(), n, dt);
                assert_vision_parity(&got, &cpu_scale(&src[..n], scale, dt), dt);
            }
        }
    }
    let (ts, td, ok) = (ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap(), ctx.alloc(4096).unwrap());
    assert!(u8_to_float_scale(&ctx, ts.raw(), td.raw(), 128, 0, 0, scale, DType::F32).is_err());
    assert!(u8_to_float_scale(&ctx, ts.raw(), ok.raw(), 512, 0, 0, scale, DType::F32).is_err());
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn rgb8_hwc_to_chw_norm_parity_and_slack_safety() {
    let (ctx, scale, mut rng) = (gpu!(), 1.0 / 255.0, Rng::new(0x5eed_cafe_1234));
    let cases = [
        (1, 4, 4, 0, 0),
        (3, 8, 6, 4, 8),
        (2, 16, 17, 0, 0),
        (1, 1, 1, 0, 0),
        (2, 5, 7, 0, 0),
        (2, 3, 5, 1, 3),
        (2, 4, 4, 2, 0),
        (2, 4, 4, 3, 1),
        (0, 4, 4, 0, 0),
    ];
    for &dt in f16_dtypes(&ctx) {
        for (b, h, w, so, oo) in cases {
            let total = b * h * w * 3;
            let src: Vec<u8> = (0..so + total + 5).map(|_| (rng.next_u64() & 0xff) as u8).collect();
            let sb = ctx.upload(&src).unwrap();
            let want = cpu_hwc_to_chw(&src[so..so + total], (b, h, w), scale, dt);
            let run = |o: &Buf| rgb8_hwc_to_chw_norm(&ctx, sb.raw(), o, b, h, w, so, oo, scale, dt).unwrap();
            check_sent(&ctx, (oo, total, 6), (-11.5, dt), &want, run);
        }
        for (b, h, w) in [(2, 8, 8), (2, 5, 7), (0, 4, 4)] {
            let rgb: Vec<u8> = (0..b * h * w * 3).map(|i| ((i * 37 + 13) % 256) as u8).collect();
            let buf = upload_rgb8_hwc_to_chw_norm(&ctx, &rgb, b, h, w, scale, dt).unwrap();
            if b * h * w > 0 {
                let got = read_dtype(&ctx, buf.raw(), rgb.len(), dt);
                assert_vision_parity(&got, &cpu_hwc_to_chw(&rgb, (b, h, w), scale, dt), dt);
            }
        }
    }
    assert!(upload_rgb8_hwc_to_chw_norm(&ctx, &[0u8; 5], 1, 2, 2, scale, DType::F32).is_err());
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn letterbox_prefilter_specialized_and_plain_parity() {
    let ctx = gpu!();
    let src: Vec<u8> = (0..10 * 8 * 3).map(|i| ((i * 53 + 7) % 256) as u8).collect();
    let sb = ctx.upload(&src).unwrap();
    for (fx, fy, rw, rh, ow, oh, px, py) in [(1, 1, 6, 4, 8, 6, 1, 1), (2, 2, 4, 3, 6, 5, 1, 1)] {
        let tx = make_taps(rw, 10usize.div_ceil(fx), |x| ((x * 733) % 2049) as u32);
        let ty = make_taps(rh, 8usize.div_ceil(fy), |y| ((y * 911) % 2049) as u32);
        let d = lb_desc([[10, 8], [ow, oh], [px, py]], [[rw, rh], [fx, fy], [0, 0]]);
        check_lb_plain(&ctx, sb.raw(), &src, &d, (&tx, &ty));
    }
    let (st, so) = (ctx.alloc(256).unwrap(), ctx.alloc(256).unwrap());
    let base = lb_desc([[2, 2], [2, 2], [0, 0]], [[2, 2], [1, 1], [0, 0]]);
    let bads = [
        LetterboxDesc { src_offset: (u32::MAX - 7) as usize, ..base },
        LetterboxDesc { taps: (u32::MAX - 4) as usize, ..base },
        LetterboxDesc { out_offset: (u32::MAX - 4) as usize, ..base },
    ];
    bads.iter().for_each(|bad| {
        assert!(letterbox_rgb8(&ctx, sb.raw(), st.raw(), so.raw(), bad, DType::F32).is_err())
    });
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn letterbox_two_pass_prefilter_vec4_f16_offsets_and_dispatch_paths() {
    let (ctx, mut rng) = (private_gpu!(), Rng::new(0x1e77_eb0c_5130));
    let cases = [
        ([23usize, 19], [3, 2], [8, 6], [12, 8], [1, 1], 0, 0, false, true),
        ([29, 23], [6, 5], [7, 5], [12, 8], [3, 2], 1, 4, false, true),
        ([23, 19], [3, 2], [8, 6], [12, 8], [2, 1], 2, 8, false, true),
        ([23, 19], [3, 2], [8, 6], [12, 8], [0, 0], 3, 0, false, true),
        ([23, 19], [3, 2], [7, 5], [11, 7], [1, 1], 1, 3, false, true),
        ([18, 12], [2, 1], [8, 6], [12, 8], [2, 1], 2, 4, false, false),
        ([20, 20], [2, 2], [1, 1], [8, 4], [2, 1], 0, 0, false, false),
        ([12, 8], [1, 1], [12, 8], [12, 8], [0, 0], 3, 4, true, false),
        ([12, 8], [1, 1], [12, 8], [16, 10], [1, 1], 1, 8, false, false),
        ([15, 11], [1, 1], [10, 7], [12, 8], [1, 0], 2, 4, false, false),
    ];
    for &dt in f16_dtypes(&ctx) {
        for &(src, pf, res, out, pad, so, oo, id_taps, two_pass) in &cases {
            let src_p: Vec<u8> =
                (0..so + src[0] * src[1] * 3 + 5).map(|_| (rng.next_u64() & 0xff) as u8).collect();
            let sb = ctx.upload(&src_p).unwrap();
            let (pw, ph) = (src[0].div_ceil(pf[0]), src[1].div_ceil(pf[1]));
            let wx = |x| if id_taps || x % 3 == 0 { 0 } else { ((x * 733 + 17) % 2049) as u32 };
            let wy = |y| if id_taps || y % 2 == 0 { 0 } else { ((y * 911 + 31) % 2049) as u32 };
            let (tx, ty) = (make_taps(res[0], pw, wx), make_taps(res[1], ph, wy));
            let tb = upload_pod(&ctx, &[&tx[..], &ty[..]].concat());
            let d = lb_desc([src, out, pad], [res, pf, [so, oo]]);
            let want = cpu_letterbox(&src_p, &d, &tx, &ty, dt);
            let exp: &[&str] = if two_pass { &["letterbox_prefilter", "letterbox"] } else { &["letterbox"] };
            check_sent(&ctx, (oo, 3 * out[0] * out[1], 6), (-19.25, dt), &want, |ob| {
                let ns = trace_names(&ctx, || letterbox_rgb8(&ctx, sb.raw(), tb.raw(), ob, &d, dt).unwrap());
                assert_eq!(ns, exp);
            });
        }
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn strided_cast_u8_to_float_vec4_and_odd_exact() {
    let ctx = gpu!();
    let bytes: Vec<u8> = (0u8..=255).collect();
    let sb = ctx.upload(&bytes).unwrap();
    for (to, elem) in [(DType::F32, Elem::F32), (DType::F16, Elem::F16)] {
        for (off, n) in [(0, 256), (4, 252), (0, 255), (1, 17), (3, 16)] {
            let dst = ctx.alloc(elem.buffer_bytes(n).unwrap().max(4)).unwrap();
            strided::cast(&ctx, sb.raw(), Elem::U8, off, dst.raw(), elem, n).unwrap();
            let sl = &bytes[off..off + n];
            if to == DType::F32 {
                let want: Vec<f32> = sl.iter().map(|&b| b as f32).collect();
                assert_eq!(read_pod::<f32>(&ctx, dst.raw(), n), want);
            } else {
                let want: Vec<u16> = sl.iter().map(|&b| half::f16::from_f32(b as f32).to_bits()).collect();
                assert_eq!(read_pod::<u16>(&ctx, dst.raw(), n), want);
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn tensor_u8_to_float_scale_gpu_vs_cpu_parity_and_dispatch() {
    use folo_core::{DType as CDType, Tensor};
    let Some((ctx, d)) = register_private_dev(12) else { return };
    let scale = 1.0 / 255.0;
    let raw: Vec<u8> = (0..300usize).map(|i| ((i * 73 + 19) % 256) as u8).collect();
    let cpu = Tensor::from_vec(raw, [3, 10, 10]).unwrap();
    let gpu_t = on_dev(cpu.clone(), d);
    for &gdt in f16_dtypes(&ctx) {
        let dt = if gdt == DType::F16 { CDType::F16 } else { CDType::F32 };
        let (g_out, names) = trace_with(&ctx, || gpu_t.u8_to_float_scale(scale, dt).unwrap());
        assert_eq!((names.as_slice(), g_out.dtype()), (&["u8_to_float_scale"][..], dt));
        assert_eq!(g_out.dims(), cpu.dims());
        assert_vision_parity(&f32_v(&g_out), &f32_v(&cpu.u8_to_float_scale(scale, dt).unwrap()), gdt);
        let gn = gpu_t.flatten_all().unwrap().narrow(0, 3, 257).unwrap();
        let cn = cpu.flatten_all().unwrap().narrow(0, 3, 257).unwrap();
        for (gv, cv) in [(gn, cn), (gpu_t.transpose(1, 2).unwrap(), cpu.transpose(1, 2).unwrap())] {
            let go = gv.u8_to_float_scale(scale, dt).unwrap();
            let co = cv.u8_to_float_scale(scale, dt).unwrap();
            assert_vision_parity(&f32_v(&go), &f32_v(&co), gdt);
        }
        let eo = on_dev(Tensor::from_vec(Vec::<u8>::new(), [0, 4]).unwrap(), d)
            .u8_to_float_scale(scale, dt)
            .unwrap();
        assert_eq!((eo.dtype(), eo.dims()), (dt, &[0, 4][..]));
    }
    assert!(on_dev(Tensor::ones([4]), d).u8_to_float_scale(scale, CDType::F32).is_err());
    assert!(gpu_t.u8_to_float_scale(scale, CDType::U32).is_err());
}

#[test]
fn letterbox_rgb8_identity_batch_uses_single_rgb8_hwc_to_chw_dispatch() {
    use folo_core::backend::LetterboxImage;
    use folo_core::{DType as CDType, Tensor};
    let Some((ctx, d)) = register_private_dev(14) else { return };
    let (scale, batch, h, w) = (1.0 / 255.0, 4usize, 16usize, 16usize);
    let per = h * w * 3;
    let raw: Vec<u8> = (0..batch * per + 8).map(|i| ((i * 59 + 11) % 256) as u8).collect();
    let packed = on_dev(Tensor::from_vec(raw.clone(), [raw.len()]).unwrap(), d);
    let tv = [&make_taps(w, w, |_| 0)[..], &make_taps(h, h, |_| 0)[..]].concat();
    let taps = on_dev(Tensor::from_vec(tv, [3 * (w + h)]).unwrap(), d);
    let g0 = LetterboxImage { src: [w, h], pad: [0, 0], resized: [w, h], prefilter: [1, 1], taps: 0 };
    let geoms = vec![g0; batch];
    let slice = |s| -> Vec<Tensor> {
        (0..batch).map(|i| packed.narrow(0, s + i * per, per).unwrap().reshape([h, w, 3]).unwrap()).collect()
    };
    let (aligned, unaligned) = (slice(4), slice(1));
    let (arefs, urefs): (Vec<&Tensor>, Vec<&Tensor>) = (aligned.iter().collect(), unaligned.iter().collect());
    for &gdt in f16_dtypes(&ctx) {
        let dt = if gdt == DType::F16 { CDType::F16 } else { CDType::F32 };
        let run = || crate::rgb8_hwc_to_chw_norm_batch(&ctx, d, &arefs, h, w, scale, dt).unwrap();
        let (out, names) = trace_with(&ctx, run);
        assert_eq!(names, ["rgb8_hwc_to_chw_norm"]);
        let want = cpu_hwc_to_chw(&raw[4..4 + batch * per], (batch, h, w), scale, gdt);
        assert_vision_parity(&f32_v(&out.unwrap()), &want, gdt);
    }
    let (rx, ry): (Vec<u32>, Vec<u32>) = ((0..w as u32).rev().collect(), (0..h as u32).collect());
    let rv = [&rx[..], &rx, &vec![0; w], &ry, &ry, &vec![0; h]].concat();
    let rev_t = on_dev(Tensor::from_vec(rv, [3 * (w + h)]).unwrap(), d);
    let lb = Tensor::letterbox_rgb8(&arefs, &rev_t, &geoms, [h, w], 114, scale, CDType::F32).unwrap();
    let got_rev = lb.unwrap().to_vec::<f32>().unwrap();
    for i in 0..batch * h * w {
        let (b, y, x) = (i / (h * w), (i / w) % h, i % w);
        let s = 4 + b * per + (y * w + (w - 1 - x)) * 3;
        for c in 0..3 {
            assert_eq!(got_rev[(b * 3 + c) * (h * w) + y * w + x], raw[s + c] as f32 * scale);
        }
    }
    assert!(crate::rgb8_hwc_to_chw_norm_batch(&ctx, d, &urefs, h, w, scale, CDType::F32).unwrap().is_none());
    let run_u = || Tensor::letterbox_rgb8(&urefs, &taps, &geoms, [h, w], 114, scale, CDType::F32).unwrap();
    let (out_u, names) = trace_with(&ctx, run_u);
    assert_eq!(names, vec!["letterbox"; batch]);
    let want_u = cpu_hwc_to_chw(&raw[1..1 + batch * per], (batch, h, w), scale, DType::F32);
    close(&out_u.unwrap().to_vec::<f32>().unwrap(), &want_u, 0.0, 0.0);
}

#[test]
fn rgb8_hwc_to_chw_affine_parity_vec4_scalar_and_slack_safety() {
    let (ctx, mut rng) = (gpu!(), Rng::new(0xaff1_0e25_5001));
    let cases = [
        (1, 4, 4, 0, 0),   // VEC4 = true, batch = 1
        (3, 8, 6, 4, 8),   // VEC4 = true, batch > 1, 4-aligned non-zero offsets
        (2, 16, 17, 0, 0), // VEC4 = true (hw = 272 % 4 == 0), batch > 1
        (1, 1, 1, 0, 0),   // VEC4 = false (odd hw = 1)
        (2, 5, 7, 0, 0),   // VEC4 = false (odd hw = 35), batch > 1
        (2, 3, 5, 1, 3),   // VEC4 = false (odd hw + unaligned offsets)
        (2, 4, 4, 2, 0),   // VEC4 = false (aligned hw + unaligned src_offset)
        (2, 4, 4, 3, 1),   // VEC4 = false (aligned hw + unaligned src & out offsets)
        (0, 4, 4, 0, 0),   // empty batch
    ];
    let params = [(2.0 / 255.0, -1.0), (1.0 / 255.0, 0.0), (1.0 / 128.0, 0.25)];
    for &dt in f16_dtypes(&ctx) {
        let sv = round_dt(-13.75, dt);
        for &(scale, bias) in &params {
            for (b, h, w, so, oo) in cases {
                let total = b * h * w * 3;
                let mut src: Vec<u8> = (0..so + total + 5).map(|_| (rng.next_u64() & 0xff) as u8).collect();
                for (k, &edge) in [0u8, 1, 127, 128, 254, 255].iter().enumerate() {
                    if k < total {
                        src[so + k] = edge;
                    }
                }
                let sb = ctx.upload(&src).unwrap();
                let tot = oo + total + 6;
                let out = upload_dtype(&ctx, &vec![sv; tot], dt);
                rgb8_hwc_to_chw_affine(&ctx, sb.raw(), out.raw(), b, h, w, so, oo, scale, bias, dt).unwrap();
                let got = read_dtype(&ctx, out.raw(), tot, dt);
                if total > 0 {
                    assert_affine_parity(
                        &got[oo..oo + total],
                        &src[so..so + total],
                        (b, h, w),
                        scale,
                        bias,
                        dt,
                    );
                }
                assert!(got[..oo].iter().all(|&v| v == sv) && got[oo + total..].iter().all(|&v| v == sv));
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn rgb8_hwc_to_chw_affine_batch_single_dispatch_and_parity() {
    use folo_core::{DType as CDType, Tensor};
    let Some((ctx, d)) = alloc_private_dev() else { return };
    let (scale, bias) = (2.0 / 255.0, -1.0);
    for (batch, h, w) in [(3usize, 8usize, 8usize), (2, 5, 7)] {
        let per = h * w * 3;
        let mut raw: Vec<u8> = (0..batch * per + 8).map(|i| ((i * 59 + 11) % 256) as u8).collect();
        for (k, &edge) in [0u8, 1, 127, 128, 254, 255].iter().enumerate() {
            if 4 + k < raw.len() {
                raw[4 + k] = edge;
            }
        }
        let packed = on_dev(Tensor::from_vec(raw.clone(), [raw.len()]).unwrap(), d);
        let slice = |s| -> Vec<Tensor> {
            (0..batch)
                .map(|i| packed.narrow(0, s + i * per, per).unwrap().reshape([h, w, 3]).unwrap())
                .collect()
        };
        let (aligned, unaligned) = (slice(4), slice(1));
        let (arefs, urefs): (Vec<&Tensor>, Vec<&Tensor>) =
            (aligned.iter().collect(), unaligned.iter().collect());
        for &gdt in f16_dtypes(&ctx) {
            let dt = if gdt == DType::F16 { CDType::F16 } else { CDType::F32 };
            let (out, names) = trace_with(&ctx, || {
                crate::rgb8_hwc_to_chw_affine_batch(&ctx, d, &arefs, h, w, scale, bias, dt).unwrap()
            });
            assert_eq!(names, ["rgb8_hwc_to_chw_norm"]);
            let out = out.expect("aligned batch should qualify");
            assert_eq!((out.dims(), out.dtype()), (&[batch, 3, h, w][..], dt));
            assert_affine_parity(&f32_v(&out), &raw[4..4 + batch * per], (batch, h, w), scale, bias, gdt);

            let (zero_bias, znames) = trace_with(&ctx, || {
                crate::rgb8_hwc_to_chw_affine_batch(&ctx, d, &arefs, h, w, 1.0 / 255.0, 0.0, dt).unwrap()
            });
            let norm_out =
                crate::rgb8_hwc_to_chw_norm_batch(&ctx, d, &arefs, h, w, 1.0 / 255.0, dt).unwrap().unwrap();
            assert_eq!(znames, ["rgb8_hwc_to_chw_norm"]);
            assert_eq!(f32_v(&zero_bias.unwrap()), f32_v(&norm_out));
        }
        assert!(
            crate::rgb8_hwc_to_chw_affine_batch(&ctx, d, &urefs, h, w, scale, bias, CDType::F32)
                .unwrap()
                .is_none()
        );
    }
    assert!(
        crate::rgb8_hwc_to_chw_affine_batch(&ctx, d, &[], 4, 4, scale, bias, CDType::F32).unwrap().is_none()
    );
    if let Some((ctx_no_f16, d_no_f16)) = alloc_private_no_f16_dev() {
        let img = on_dev(Tensor::from_vec(vec![0u8; 4 * 4 * 3], [4, 4, 3]).unwrap(), d_no_f16);
        assert!(
            crate::rgb8_hwc_to_chw_affine_batch(
                &ctx_no_f16,
                d_no_f16,
                &[&img],
                4,
                4,
                scale,
                bias,
                CDType::F16
            )
            .unwrap()
            .is_none()
        );
        assert!(
            crate::rgb8_hwc_to_chw_affine_batch(
                &ctx_no_f16,
                d_no_f16,
                &[&img],
                4,
                4,
                scale,
                bias,
                CDType::F32
            )
            .unwrap()
            .is_some()
        );
    }
    assert!(ctx.kernels_without_registry().is_empty());
}
