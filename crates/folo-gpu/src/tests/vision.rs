//! Vision pre-processing and packed `u8` upload/normalize kernel tests against CPU references.

use super::{Rng, assert_close, gpu};
use crate::DType;
use crate::kernels::strided::{self, Elem};
use crate::kernels::vision::{
    LetterboxDesc, letterbox_rgb8, rgb8_hwc_to_chw_norm, u8_to_float_scale, upload_rgb8_hwc_to_chw_norm,
    upload_u8_scaled,
};

fn read_out(ctx: &crate::GpuContext, buf: &wgpu::Buffer, elems: usize, dtype: DType) -> Vec<f32> {
    let raw = ctx.read(buf, 0, (elems * dtype.size()) as u64).unwrap();
    match dtype {
        DType::F32 => bytemuck::cast_slice::<u8, f32>(&raw).to_vec(),
        DType::F16 => {
            bytemuck::cast_slice::<u8, u16>(&raw).iter().map(|&b| half::f16::from_bits(b).to_f32()).collect()
        }
    }
}

fn assert_vision_parity(got: &[f32], want: &[f32], dtype: DType, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    match dtype {
        DType::F32 => assert_close(got, want, 0.0, 0.0, ctx),
        // WGSL f32 -> f16 narrowing permits either adjacent representable binary16 value (<= 1 ULP).
        DType::F16 => {
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                let gb = half::f16::from_f32(g).to_bits();
                let wb = half::f16::from_f32(w).to_bits();
                let same_zero = (gb & 0x7fff) == 0 && (wb & 0x7fff) == 0;
                let same_sign = (gb & 0x8000) == (wb & 0x8000);
                assert!(
                    same_zero || (same_sign && gb.abs_diff(wb) <= 1),
                    "{ctx}[{i}]: f16 mismatch got={g} (0x{gb:04x}) want={w} (0x{wb:04x})"
                );
            }
        }
    }
}

fn cpu_scale(bytes: &[u8], scale: f32, dtype: DType) -> Vec<f32> {
    bytes
        .iter()
        .map(|&b| {
            let v = b as f32 * scale;
            match dtype {
                DType::F32 => v,
                DType::F16 => half::f16::from_f32(v).to_f32(),
            }
        })
        .collect()
}

fn cpu_hwc_to_chw(rgb: &[u8], batch: usize, h: usize, w: usize, scale: f32, dtype: DType) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; batch * 3 * hw];
    for b in 0..batch {
        for p in 0..hw {
            let s = (b * hw + p) * 3;
            for c in 0..3 {
                let v = rgb[s + c] as f32 * scale;
                out[b * 3 * hw + c * hw + p] = match dtype {
                    DType::F32 => v,
                    DType::F16 => half::f16::from_f32(v).to_f32(),
                };
            }
        }
    }
    out
}

#[test]
fn u8_to_float_scale_parity_and_slack_safety() {
    let ctx = gpu!();
    let scale = 1.0 / 255.0;
    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }

    // Exercise every byte value 0..=255 plus VEC4, aligned-src odd-n/odd-out, and unaligned-src phases.
    let mut src_bytes = vec![0u8; 320];
    for (i, b) in src_bytes.iter_mut().enumerate() {
        *b = (i % 256) as u8;
    }
    let src_buf = ctx.upload(&src_bytes).unwrap();

    for dtype in dtypes {
        let sentinel = match dtype {
            DType::F32 => -17.25f32,
            DType::F16 => half::f16::from_f32(-17.25).to_f32(),
        };
        let cases = [
            // (n, src_offset, out_offset)
            (256usize, 0usize, 0usize), // VEC4, all 256 byte values
            (256, 4, 4),                // VEC4, non-zero 4-aligned offsets
            (0, 0, 0),                  // empty
            (1, 0, 0),                  // aligned src, odd n
            (3, 4, 0),                  // aligned src, odd n = 3
            (5, 0, 1),                  // aligned src, odd n and odd out_offset
            (257, 4, 3),                // aligned src, >1 workgroup element count + odd out
            (13, 1, 0),                 // unaligned src phase 1
            (17, 2, 2),                 // unaligned src phase 2
            (259, 3, 5),                // unaligned src phase 3, >256 elems
        ];
        for (n, src_off, out_off) in cases {
            let total_out = out_off + n + 7;
            let init_f32 = vec![sentinel; total_out];
            let out_buf = match dtype {
                DType::F32 => ctx.upload(bytemuck::cast_slice(&init_f32)).unwrap(),
                DType::F16 => {
                    let h: Vec<u16> = init_f32.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
                    ctx.upload(bytemuck::cast_slice(&h)).unwrap()
                }
            };
            u8_to_float_scale(&ctx, src_buf.raw(), out_buf.raw(), n, src_off, out_off, scale, dtype).unwrap();
            let got = read_out(&ctx, out_buf.raw(), total_out, dtype);
            let want = cpu_scale(&src_bytes[src_off..src_off + n], scale, dtype);
            assert_vision_parity(
                &got[out_off..out_off + n],
                &want,
                dtype,
                &format!("u8_to_float_scale {dtype:?} n={n} src={src_off} out={out_off}"),
            );
            assert!(
                got[..out_off].iter().all(|&v| v == sentinel),
                "prefix slack clobbered for {dtype:?} n={n} src={src_off} out={out_off}"
            );
            assert!(
                got[out_off + n..].iter().all(|&v| v == sentinel),
                "suffix slack clobbered for {dtype:?} n={n} src={src_off} out={out_off}"
            );
        }

        // End-to-end staging upload + GPU normalize (aligned, odd, and empty).
        for n in [0usize, 1, 3, 15, 256, 261] {
            let buf = upload_u8_scaled(&ctx, &src_bytes[..n], scale, dtype).unwrap();
            if n > 0 {
                let got = read_out(&ctx, buf.raw(), n, dtype);
                let want = cpu_scale(&src_bytes[..n], scale, dtype);
                assert_vision_parity(&got, &want, dtype, &format!("upload_u8_scaled {dtype:?} n={n}"));
            }
        }
    }

    // Validation errors: too-small buffers reject cleanly before dispatch (pool MIN_CLASS is 256 bytes).
    let tiny_src = ctx.alloc(4).unwrap();
    let tiny_dst = ctx.alloc(4).unwrap();
    let out_ok = ctx.alloc(4096).unwrap();
    assert!(u8_to_float_scale(&ctx, tiny_src.raw(), tiny_dst.raw(), 128, 0, 0, scale, DType::F32).is_err());
    assert!(u8_to_float_scale(&ctx, tiny_src.raw(), out_ok.raw(), 512, 0, 0, scale, DType::F32).is_err());
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn rgb8_hwc_to_chw_norm_parity_and_slack_safety() {
    let ctx = gpu!();
    let scale = 1.0 / 255.0;
    let mut rng = Rng::new(0x5eed_cafe_1234);
    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }

    // (batch, h, w, src_off, out_off) covering VEC4 fast path, odd H*W, batch > 1, and every alignment phase.
    let cases = [
        (1usize, 4usize, 4usize, 0usize, 0usize), // VEC4 single image
        (3, 8, 6, 4, 8),                          // VEC4 batch > 1, non-zero aligned offsets
        (2, 16, 17, 0, 0),                        // VEC4 with odd W (H*W = 272, multiple of 4)
        (1, 1, 1, 0, 0),                          // scalar 1x1
        (2, 5, 7, 0, 0),                          // scalar odd H*W = 35, batch > 1
        (2, 3, 5, 1, 3),                          // scalar unaligned src phase 1, odd out
        (2, 4, 4, 2, 0),                          // unaligned src phase 2 forces scalar
        (2, 4, 4, 3, 1),                          // unaligned src phase 3 + odd out
        (0, 4, 4, 0, 0),                          // empty batch
    ];

    for dtype in dtypes {
        let sentinel = match dtype {
            DType::F32 => -11.5f32,
            DType::F16 => half::f16::from_f32(-11.5).to_f32(),
        };
        for (b, h, w, src_off, out_off) in cases {
            let total = b * h * w * 3;
            let mut src_bytes = vec![0u8; src_off + total + 5];
            for byte in &mut src_bytes {
                *byte = (rng.next_u64() & 0xff) as u8;
            }
            let src_buf = ctx.upload(&src_bytes).unwrap();
            let total_out = out_off + total + 6;
            let init_f32 = vec![sentinel; total_out];
            let out_buf = match dtype {
                DType::F32 => ctx.upload(bytemuck::cast_slice(&init_f32)).unwrap(),
                DType::F16 => {
                    let h16: Vec<u16> = init_f32.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
                    ctx.upload(bytemuck::cast_slice(&h16)).unwrap()
                }
            };
            rgb8_hwc_to_chw_norm(&ctx, src_buf.raw(), out_buf.raw(), b, h, w, src_off, out_off, scale, dtype)
                .unwrap();
            let got = read_out(&ctx, out_buf.raw(), total_out, dtype);
            let want = cpu_hwc_to_chw(&src_bytes[src_off..src_off + total], b, h, w, scale, dtype);
            assert_vision_parity(
                &got[out_off..out_off + total],
                &want,
                dtype,
                &format!("rgb8_hwc_to_chw_norm {dtype:?} [{b},{h},{w}] src={src_off} out={out_off}"),
            );
            assert!(got[..out_off].iter().all(|&v| v == sentinel));
            assert!(got[out_off + total..].iter().all(|&v| v == sentinel));
        }

        // End-to-end staging upload + HWC->CHW normalize (both VEC4 and scalar odd H*W).
        for (b, h, w) in [(2usize, 8usize, 8usize), (2, 5, 7), (0, 4, 4)] {
            let rgb: Vec<u8> = (0..(b * h * w * 3)).map(|i| ((i * 37 + 13) % 256) as u8).collect();
            let buf = upload_rgb8_hwc_to_chw_norm(&ctx, &rgb, b, h, w, scale, dtype).unwrap();
            if b * h * w > 0 {
                let got = read_out(&ctx, buf.raw(), rgb.len(), dtype);
                let want = cpu_hwc_to_chw(&rgb, b, h, w, scale, dtype);
                assert_vision_parity(&got, &want, dtype, &format!("upload_rgb8 {dtype:?} [{b},{h},{w}]"));
            }
        }
    }

    assert!(upload_rgb8_hwc_to_chw_norm(&ctx, &[0u8; 5], 1, 2, 2, scale, DType::F32).is_err());
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn letterbox_prefilter_specialized_and_plain_parity() {
    let ctx = gpu!();
    let scale = 1.0 / 255.0;
    let [sw, sh] = [10usize, 8usize];
    let src: Vec<u8> = (0..(sw * sh * 3)).map(|i| ((i * 53 + 7) % 256) as u8).collect();
    let src_buf = ctx.upload(&src).unwrap();

    // Test both PREFILTER=false (fx=1, fy=1) and PREFILTER=true (fx=2, fy=2) against exact CPU integer formula.
    for (fx, fy, rw, rh, ow, oh, px, py) in
        [(1usize, 1usize, 6usize, 4usize, 8usize, 6usize, 1usize, 1usize), (2, 2, 4, 3, 6, 5, 1, 1)]
    {
        let pw = sw.div_ceil(fx);
        let ph = sh.div_ceil(fy);
        let x0: Vec<u32> = (0..rw).map(|x| ((x * pw) / rw).min(pw - 1) as u32).collect();
        let x1: Vec<u32> = x0.iter().map(|&a| (a + 1).min(pw as u32 - 1)).collect();
        let wx: Vec<u32> = (0..rw).map(|x| ((x * 733) % 2049) as u32).collect();
        let y0: Vec<u32> = (0..rh).map(|y| ((y * ph) / rh).min(ph - 1) as u32).collect();
        let y1: Vec<u32> = y0.iter().map(|&a| (a + 1).min(ph as u32 - 1)).collect();
        let wy: Vec<u32> = (0..rh).map(|y| ((y * 911) % 2049) as u32).collect();
        let mut taps: Vec<u32> = Vec::new();
        taps.extend(&x0);
        taps.extend(&x1);
        taps.extend(&wx);
        taps.extend(&y0);
        taps.extend(&y1);
        taps.extend(&wy);
        let taps_buf = ctx.upload(bytemuck::cast_slice(&taps)).unwrap();
        let pad_value = 114u8;

        let sample_px = |gx: usize, gy: usize| -> [u32; 3] {
            if fx == 1 && fy == 1 {
                let off = (gy * sw + gx) * 3;
                return [src[off] as u32, src[off + 1] as u32, src[off + 2] as u32];
            }
            let bx0 = gx * fx;
            let bx1 = (bx0 + fx).min(sw);
            let by0 = gy * fy;
            let by1 = (by0 + fy).min(sh);
            let mut s = [0u32; 3];
            for y in by0..by1 {
                for x in bx0..bx1 {
                    let off = (y * sw + x) * 3;
                    for c in 0..3 {
                        s[c] += src[off + c] as u32;
                    }
                }
            }
            let n = ((bx1 - bx0) * (by1 - by0)) as u32;
            [(s[0] + n / 2) / n, (s[1] + n / 2) / n, (s[2] + n / 2) / n]
        };

        let mut want = vec![0.0f32; 3 * ow * oh];
        let plane = ow * oh;
        for y in 0..oh {
            for x in 0..ow {
                let idx = y * ow + x;
                if x < px || x >= px + rw || y < py || y >= py + rh {
                    let v = pad_value as f32 * scale;
                    want[idx] = v;
                    want[idx + plane] = v;
                    want[idx + 2 * plane] = v;
                } else {
                    let (dx, dy) = (x - px, y - py);
                    let p00 = sample_px(x0[dx] as usize, y0[dy] as usize);
                    let p10 = sample_px(x1[dx] as usize, y0[dy] as usize);
                    let p01 = sample_px(x0[dx] as usize, y1[dy] as usize);
                    let p11 = sample_px(x1[dx] as usize, y1[dy] as usize);
                    let (iwx, iwy) = (2048 - wx[dx], 2048 - wy[dy]);
                    for c in 0..3 {
                        let t = p00[c] * iwx + p10[c] * wx[dx];
                        let u = p01[c] * iwx + p11[c] * wx[dx];
                        let v = (t * iwy + u * wy[dy] + (1 << 21)) >> 22;
                        want[idx + c * plane] = v as f32 * scale;
                    }
                }
            }
        }

        let out_buf = ctx.alloc(DType::F32.bytes(3 * plane)).unwrap();
        let desc = LetterboxDesc {
            out: [ow, oh],
            src: [sw, sh],
            src_offset: 0,
            pad: [px, py],
            resized: [rw, rh],
            prefilter: [fx, fy],
            pad_value,
            scale,
            out_offset: 0,
            taps: 0,
        };
        letterbox_rgb8(&ctx, src_buf.raw(), taps_buf.raw(), out_buf.raw(), &desc, DType::F32).unwrap();
        let got = read_out(&ctx, out_buf.raw(), 3 * plane, DType::F32);
        assert_close(&got, &want, 0.0, 0.0, &format!("letterbox prefilter=({fx},{fy})"));
    }

    // Overflowing offsets that would wrap u32 on wasm32 must be rejected before dispatch.
    let small_taps = ctx.alloc(256).unwrap();
    let small_out = ctx.alloc(256).unwrap();
    let bad_base = LetterboxDesc {
        out: [2, 2],
        src: [2, 2],
        src_offset: 0,
        pad: [0, 0],
        resized: [2, 2],
        prefilter: [1, 1],
        pad_value: 114,
        scale,
        out_offset: 0,
        taps: 0,
    };
    let mut bad_src = bad_base;
    bad_src.src_offset = (u32::MAX - 7) as usize;
    assert!(
        letterbox_rgb8(&ctx, src_buf.raw(), small_taps.raw(), small_out.raw(), &bad_src, DType::F32).is_err()
    );
    let mut bad_taps = bad_base;
    bad_taps.taps = (u32::MAX - 4) as usize;
    assert!(
        letterbox_rgb8(&ctx, src_buf.raw(), small_taps.raw(), small_out.raw(), &bad_taps, DType::F32)
            .is_err()
    );
    let mut bad_out = bad_base;
    bad_out.out_offset = (u32::MAX - 4) as usize;
    assert!(
        letterbox_rgb8(&ctx, src_buf.raw(), small_taps.raw(), small_out.raw(), &bad_out, DType::F32).is_err()
    );
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn letterbox_two_pass_prefilter_vec4_f16_offsets_and_dispatch_paths() {
    let _shared = gpu!();
    let ctx = crate::GpuContext::new().unwrap();
    let scale = 1.0 / 255.0;
    let mut rng = Rng::new(0x1e77_eb0c_5130);
    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }

    // (sw, sh, fx, fy, rw, rh, ow, oh, px, py, src_off, out_off, identity_taps, expect_two_pass)
    // Covers:
    // - 2-pass prefilter + VEC4 with partial tail blocks, partial-edge 4-px pad spans (px=1/3), all 4 byte phases
    // - 2-pass prefilter + scalar (odd ow / odd out_off)
    // - 1-pass prefilter fallback (fx*fy < 4 and tiny 1x1 resized output)
    // - No-prefilter VEC4 identity (wx=0, wy=0) and non-zero taps, plus fractional scalar
    let cases = [
        (
            23usize, 19usize, 3usize, 2usize, 8usize, 6usize, 12usize, 8usize, 1usize, 1usize, 0usize,
            0usize, false, true,
        ),
        (29, 23, 6, 5, 7, 5, 12, 8, 3, 2, 1, 4, false, true),
        (23, 19, 3, 2, 8, 6, 12, 8, 2, 1, 2, 8, false, true),
        (23, 19, 3, 2, 8, 6, 12, 8, 0, 0, 3, 0, false, true),
        (23, 19, 3, 2, 7, 5, 11, 7, 1, 1, 1, 3, false, true), // 2-pass + scalar (odd ow & out_off)
        (18, 12, 2, 1, 8, 6, 12, 8, 2, 1, 2, 4, false, false), // fx*fy == 2 -> 1-pass fallback
        (20, 20, 2, 2, 1, 1, 8, 4, 2, 1, 0, 0, false, false), // 4*rw*rh <= pw*ph -> 1-pass fallback
        (12, 8, 1, 1, 12, 8, 12, 8, 0, 0, 3, 4, true, false), // same-size identity VEC4 (wx=0, wy=0)
        (12, 8, 1, 1, 12, 8, 16, 10, 1, 1, 1, 8, false, false), // same-size non-zero taps VEC4 + partial edge
        (15, 11, 1, 1, 10, 7, 12, 8, 1, 0, 2, 4, false, false), // fractional no-prefilter scalar
    ];

    let cpu_letterbox = |src: &[u8],
                         sw: usize,
                         sh: usize,
                         fx: usize,
                         fy: usize,
                         ow: usize,
                         oh: usize,
                         px: usize,
                         py: usize,
                         rw: usize,
                         rh: usize,
                         pad_value: u8,
                         x0: &[u32],
                         x1: &[u32],
                         wx: &[u32],
                         y0: &[u32],
                         y1: &[u32],
                         wy: &[u32],
                         dtype: DType|
     -> Vec<f32> {
        let sample_px = |gx: usize, gy: usize| -> [u32; 3] {
            if fx == 1 && fy == 1 {
                let off = (gy * sw + gx) * 3;
                return [src[off] as u32, src[off + 1] as u32, src[off + 2] as u32];
            }
            let bx0 = gx * fx;
            let bx1 = (bx0 + fx).min(sw);
            let by0 = gy * fy;
            let by1 = (by0 + fy).min(sh);
            let mut s = [0u32; 3];
            for y in by0..by1 {
                for x in bx0..bx1 {
                    let off = (y * sw + x) * 3;
                    for c in 0..3 {
                        s[c] += src[off + c] as u32;
                    }
                }
            }
            let n = ((bx1 - bx0) * (by1 - by0)) as u32;
            [(s[0] + n / 2) / n, (s[1] + n / 2) / n, (s[2] + n / 2) / n]
        };
        let plane = ow * oh;
        let mut want = vec![0.0f32; 3 * plane];
        for y in 0..oh {
            for x in 0..ow {
                let idx = y * ow + x;
                if x < px || x >= px + rw || y < py || y >= py + rh {
                    let v = pad_value as f32 * scale;
                    let v = if dtype == DType::F16 { half::f16::from_f32(v).to_f32() } else { v };
                    want[idx] = v;
                    want[idx + plane] = v;
                    want[idx + 2 * plane] = v;
                } else {
                    let (dx, dy) = (x - px, y - py);
                    let p00 = sample_px(x0[dx] as usize, y0[dy] as usize);
                    let p10 = sample_px(x1[dx] as usize, y0[dy] as usize);
                    let p01 = sample_px(x0[dx] as usize, y1[dy] as usize);
                    let p11 = sample_px(x1[dx] as usize, y1[dy] as usize);
                    let (iwx, iwy) = (2048 - wx[dx], 2048 - wy[dy]);
                    for c in 0..3 {
                        let t = p00[c] * iwx + p10[c] * wx[dx];
                        let u = p01[c] * iwx + p11[c] * wx[dx];
                        let v = ((t * iwy + u * wy[dy] + (1 << 21)) >> 22) as f32 * scale;
                        want[idx + c * plane] =
                            if dtype == DType::F16 { half::f16::from_f32(v).to_f32() } else { v };
                    }
                }
            }
        }
        want
    };

    for dtype in dtypes {
        let sentinel = match dtype {
            DType::F32 => -19.25f32,
            DType::F16 => half::f16::from_f32(-19.25).to_f32(),
        };
        for &(sw, sh, fx, fy, rw, rh, ow, oh, px, py, src_off, out_off, identity_taps, expect_two_pass) in
            &cases
        {
            let src_len = sw * sh * 3;
            let mut src_padded = vec![0u8; src_off + src_len + 5];
            for b in &mut src_padded {
                *b = (rng.next_u64() & 0xff) as u8;
            }
            let src_buf = ctx.upload(&src_padded).unwrap();
            let pw = sw.div_ceil(fx);
            let ph = sh.div_ceil(fy);
            let (x0, x1, wx, y0, y1, wy) = if identity_taps {
                (
                    (0..rw as u32).collect::<Vec<_>>(),
                    (0..rw as u32).map(|i| (i + 1).min(pw as u32 - 1)).collect::<Vec<_>>(),
                    vec![0u32; rw],
                    (0..rh as u32).collect::<Vec<_>>(),
                    (0..rh as u32).map(|i| (i + 1).min(ph as u32 - 1)).collect::<Vec<_>>(),
                    vec![0u32; rh],
                )
            } else {
                let x0: Vec<u32> = (0..rw).map(|x| ((x * pw) / rw).min(pw - 1) as u32).collect();
                let x1: Vec<u32> = x0.iter().map(|&a| (a + 1).min(pw as u32 - 1)).collect();
                // Mix wy == 0 and non-zero wy / wx values to exercise both branches of sample_bilinear.
                let wx: Vec<u32> =
                    (0..rw).map(|x| if x % 3 == 0 { 0 } else { ((x * 733 + 17) % 2049) as u32 }).collect();
                let y0: Vec<u32> = (0..rh).map(|y| ((y * ph) / rh).min(ph - 1) as u32).collect();
                let y1: Vec<u32> = y0.iter().map(|&a| (a + 1).min(ph as u32 - 1)).collect();
                let wy: Vec<u32> =
                    (0..rh).map(|y| if y % 2 == 0 { 0 } else { ((y * 911 + 31) % 2049) as u32 }).collect();
                (x0, x1, wx, y0, y1, wy)
            };
            let mut taps: Vec<u32> = Vec::with_capacity(3 * (rw + rh));
            taps.extend(&x0);
            taps.extend(&x1);
            taps.extend(&wx);
            taps.extend(&y0);
            taps.extend(&y1);
            taps.extend(&wy);
            let taps_buf = ctx.upload(bytemuck::cast_slice(&taps)).unwrap();
            let pad_value = 114u8;
            let out_elems = 3 * ow * oh;
            let total_out = out_off + out_elems + 6;
            let init_f32 = vec![sentinel; total_out];
            let out_buf = match dtype {
                DType::F32 => ctx.upload(bytemuck::cast_slice(&init_f32)).unwrap(),
                DType::F16 => {
                    let h16: Vec<u16> = init_f32.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
                    ctx.upload(bytemuck::cast_slice(&h16)).unwrap()
                }
            };
            let desc = LetterboxDesc {
                out: [ow, oh],
                src: [sw, sh],
                src_offset: src_off,
                pad: [px, py],
                resized: [rw, rh],
                prefilter: [fx, fy],
                pad_value,
                scale,
                out_offset: out_off,
                taps: 0,
            };
            ctx.trace_begin();
            letterbox_rgb8(&ctx, src_buf.raw(), taps_buf.raw(), out_buf.raw(), &desc, dtype).unwrap();
            let tr = ctx.trace_end();
            let names: Vec<&str> = tr.iter().map(|o| o.name).collect();
            let want_names: &[&str] =
                if expect_two_pass { &["letterbox_prefilter", "letterbox"] } else { &["letterbox"] };
            assert_eq!(names, want_names, "dispatch trace {dtype:?} {sw}x{sh} fx={fx} fy={fy}");

            let got = read_out(&ctx, out_buf.raw(), total_out, dtype);
            let want = cpu_letterbox(
                &src_padded[src_off..src_off + src_len],
                sw,
                sh,
                fx,
                fy,
                ow,
                oh,
                px,
                py,
                rw,
                rh,
                pad_value,
                &x0,
                &x1,
                &wx,
                &y0,
                &y1,
                &wy,
                dtype,
            );
            assert_vision_parity(
                &got[out_off..out_off + out_elems],
                &want,
                dtype,
                &format!(
                    "letterbox {dtype:?} {sw}x{sh} -> {ow}x{oh} fx={fx} fy={fy} src={src_off} out={out_off}"
                ),
            );
            assert!(got[..out_off].iter().all(|&v| v == sentinel), "prefix slack clobbered");
            assert!(got[out_off + out_elems..].iter().all(|&v| v == sentinel), "suffix slack clobbered");
        }
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn strided_cast_u8_to_float_vec4_and_odd_exact() {
    let ctx = gpu!();
    let bytes: Vec<u8> = (0u8..=255).collect();
    let src_buf = ctx.upload(&bytes).unwrap();

    for (to, elem) in [(DType::F32, Elem::F32), (DType::F16, Elem::F16)] {
        // 4-aligned offset 0 and offset 4 (hits `cast_u8_vec4`), plus odd length & odd offset (fallback).
        for (offset, n) in [(0usize, 256usize), (4, 252), (0, 255), (1, 17), (3, 16)] {
            let dst_buf = ctx.alloc(elem.buffer_bytes(n).unwrap().max(4)).unwrap();
            strided::cast(&ctx, src_buf.raw(), Elem::U8, offset, dst_buf.raw(), elem, n).unwrap();
            let raw = ctx.read(dst_buf.raw(), 0, (n * elem.bytes()) as u64).unwrap();
            match to {
                DType::F32 => {
                    let got = bytemuck::cast_slice::<u8, f32>(&raw);
                    let want: Vec<f32> = bytes[offset..offset + n].iter().map(|&b| b as f32).collect();
                    assert_eq!(got, want.as_slice(), "u8 -> f32 off={offset} n={n}");
                }
                DType::F16 => {
                    let got = bytemuck::cast_slice::<u8, u16>(&raw);
                    let want: Vec<u16> = bytes[offset..offset + n]
                        .iter()
                        .map(|&b| half::f16::from_f32(b as f32).to_bits())
                        .collect();
                    assert_eq!(got, want.as_slice(), "u8 -> f16 off={offset} n={n}");
                }
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn tensor_u8_to_float_scale_gpu_vs_cpu_parity_and_dispatch() {
    let _shared = gpu!();
    let ctx = crate::GpuContext::new().unwrap();
    let d = folo_core::Device::Gpu(12);
    crate::register(ctx.clone(), d).unwrap();
    let scale = 1.0 / 255.0;
    let mut dtypes = vec![folo_core::DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(folo_core::DType::F16);
    }

    let bytes: Vec<u8> = (0..300usize).map(|i| ((i * 73 + 19) % 256) as u8).collect();
    let cpu = folo_core::Tensor::from_vec(bytes, [3, 10, 10]).unwrap();
    let gpu_t = cpu.to_device(d).unwrap();

    for dt in dtypes {
        // Contiguous full tensor -> single fused `u8_to_float_scale` GPU dispatch.
        ctx.trace_begin();
        let g_out = gpu_t.u8_to_float_scale(scale, dt).unwrap();
        let tr = ctx.trace_end();
        assert_eq!(
            tr.iter().map(|o| o.name).collect::<Vec<_>>(),
            vec!["u8_to_float_scale"],
            "contiguous {dt} should dispatch one fused kernel"
        );
        let c_out = cpu.u8_to_float_scale(scale, dt).unwrap();
        assert_eq!(g_out.dtype(), dt);
        assert_eq!(g_out.dims(), cpu.dims());
        let gv = g_out.to_dtype(folo_core::DType::F32).unwrap().to_vec::<f32>().unwrap();
        let cv = c_out.to_dtype(folo_core::DType::F32).unwrap().to_vec::<f32>().unwrap();
        assert_vision_parity(
            &gv,
            &cv,
            if dt == folo_core::DType::F16 { DType::F16 } else { DType::F32 },
            "u8_scale full",
        );

        // Contiguous narrow slice with non-zero odd byte offset -> still fused kernel.
        let g_slice = gpu_t.flatten_all().unwrap().narrow(0, 3, 257).unwrap();
        let c_slice = cpu.flatten_all().unwrap().narrow(0, 3, 257).unwrap();
        let gs_out = g_slice.u8_to_float_scale(scale, dt).unwrap();
        let cs_out = c_slice.u8_to_float_scale(scale, dt).unwrap();
        assert_vision_parity(
            &gs_out.to_dtype(folo_core::DType::F32).unwrap().to_vec::<f32>().unwrap(),
            &cs_out.to_dtype(folo_core::DType::F32).unwrap().to_vec::<f32>().unwrap(),
            if dt == folo_core::DType::F16 { DType::F16 } else { DType::F32 },
            "u8_scale slice",
        );

        // Non-contiguous transposed view -> fallback path matches CPU.
        let gt_out = gpu_t.transpose(1, 2).unwrap().u8_to_float_scale(scale, dt).unwrap();
        let ct_out = cpu.transpose(1, 2).unwrap().u8_to_float_scale(scale, dt).unwrap();
        assert_vision_parity(
            &gt_out.to_dtype(folo_core::DType::F32).unwrap().to_vec::<f32>().unwrap(),
            &ct_out.to_dtype(folo_core::DType::F32).unwrap().to_vec::<f32>().unwrap(),
            if dt == folo_core::DType::F16 { DType::F16 } else { DType::F32 },
            "u8_scale non-contiguous",
        );

        // Empty tensor edge case.
        let empty = folo_core::Tensor::from_vec(Vec::<u8>::new(), [0, 4]).unwrap().to_device(d).unwrap();
        let e_out = empty.u8_to_float_scale(scale, dt).unwrap();
        assert_eq!((e_out.dtype(), e_out.dims()), (dt, &[0, 4][..]));
    }

    // Invalid source or output dtypes are rejected.
    assert!(
        folo_core::Tensor::ones([4])
            .to_device(d)
            .unwrap()
            .u8_to_float_scale(scale, folo_core::DType::F32)
            .is_err()
    );
    assert!(gpu_t.u8_to_float_scale(scale, folo_core::DType::U32).is_err());
}

#[test]
fn letterbox_rgb8_identity_batch_uses_single_rgb8_hwc_to_chw_dispatch() {
    use folo_core::backend::LetterboxImage;

    let _shared = gpu!();
    let ctx = crate::GpuContext::new().unwrap();
    let d = folo_core::Device::Gpu(14);
    crate::register(ctx.clone(), d).unwrap();
    let scale = 1.0 / 255.0;
    let (batch, h, w) = (4usize, 16usize, 16usize);
    let per = h * w * 3;
    let raw: Vec<u8> = (0..(batch * per + 8)).map(|i| ((i * 59 + 11) % 256) as u8).collect();
    let packed = folo_core::Tensor::from_vec(raw.clone(), [raw.len()]).unwrap().to_device(d).unwrap();

    // Build valid identity taps for [w, h].
    let mut taps_v: Vec<u32> = Vec::with_capacity(3 * (w + h));
    taps_v.extend(0..w as u32);
    taps_v.extend((0..w as u32).map(|x| (x + 1).min(w as u32 - 1)));
    taps_v.extend(std::iter::repeat_n(0u32, w));
    taps_v.extend(0..h as u32);
    taps_v.extend((0..h as u32).map(|y| (y + 1).min(h as u32 - 1)));
    taps_v.extend(std::iter::repeat_n(0u32, h));
    let taps = folo_core::Tensor::from_vec(taps_v, [3 * (w + h)]).unwrap().to_device(d).unwrap();

    let geoms =
        vec![LetterboxImage { src: [w, h], pad: [0, 0], resized: [w, h], prefilter: [1, 1], taps: 0 }; batch];

    let mut dtypes = vec![folo_core::DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(folo_core::DType::F16);
    }
    for dt in dtypes {
        // Explicit identity fast path: 4-byte-aligned packed back-to-back batch -> single `rgb8_hwc_to_chw_norm`.
        let start = 4usize;
        let imgs: Vec<folo_core::Tensor> = (0..batch)
            .map(|i| packed.narrow(0, start + i * per, per).unwrap().reshape([h, w, 3]).unwrap())
            .collect();
        let refs: Vec<&folo_core::Tensor> = imgs.iter().collect();
        ctx.trace_begin();
        let out = crate::rgb8_hwc_to_chw_norm_batch(&ctx, d, &refs, h, w, scale, dt)
            .unwrap()
            .expect("aligned packed batch takes fast path");
        let tr = ctx.trace_end();
        assert_eq!(
            tr.iter().map(|o| o.name).collect::<Vec<_>>(),
            vec!["rgb8_hwc_to_chw_norm"],
            "identity packed batch ({dt}) must fuse into 1 rgb8_hwc_to_chw_norm dispatch"
        );
        let got = out.to_dtype(folo_core::DType::F32).unwrap().to_vec::<f32>().unwrap();
        let want = cpu_hwc_to_chw(
            &raw[start..start + batch * per],
            batch,
            h,
            w,
            scale,
            if dt == folo_core::DType::F16 { DType::F16 } else { DType::F32 },
        );
        assert_vision_parity(
            &got,
            &want,
            if dt == folo_core::DType::F16 { DType::F16 } else { DType::F32 },
            &format!("letterbox identity batch {dt}"),
        );
    }

    // `Tensor::letterbox_rgb8` must always honor caller taps even on 4-byte-aligned same-size inputs
    // (e.g., taps reversing horizontal pixel order).
    let mut rev_taps: Vec<u32> = Vec::with_capacity(3 * (w + h));
    rev_taps.extend((0..w as u32).rev());
    rev_taps.extend((0..w as u32).rev());
    rev_taps.extend(std::iter::repeat_n(0u32, w));
    rev_taps.extend(0..h as u32);
    rev_taps.extend(0..h as u32);
    rev_taps.extend(std::iter::repeat_n(0u32, h));
    let rev_taps_t = folo_core::Tensor::from_vec(rev_taps, [3 * (w + h)]).unwrap().to_device(d).unwrap();
    let aligned_imgs: Vec<folo_core::Tensor> =
        (0..batch).map(|i| packed.narrow(0, 4 + i * per, per).unwrap().reshape([h, w, 3]).unwrap()).collect();
    let aligned_refs: Vec<&folo_core::Tensor> = aligned_imgs.iter().collect();
    let out_rev = folo_core::Tensor::letterbox_rgb8(
        &aligned_refs,
        &rev_taps_t,
        &geoms,
        [h, w],
        114,
        scale,
        folo_core::DType::F32,
    )
    .unwrap()
    .expect("gpu kernel");
    let got_rev = out_rev.to_vec::<f32>().unwrap();
    for b_idx in 0..batch {
        for y in 0..h {
            for x in 0..w {
                let src_px = 4 + b_idx * per + (y * w + (w - 1 - x)) * 3;
                for c in 0..3 {
                    let got_v = got_rev[(b_idx * 3 + c) * (h * w) + y * w + x];
                    let want_v = raw[src_px + c] as f32 * scale;
                    assert_eq!(got_v, want_v, "reversed tap mismatch at b={b_idx} c={c} ({x},{y})");
                }
            }
        }
    }

    // Unaligned start offset (1) declines the packed fast path and falls back to `letterbox_rgb8`.
    let imgs_unaligned: Vec<folo_core::Tensor> =
        (0..batch).map(|i| packed.narrow(0, 1 + i * per, per).unwrap().reshape([h, w, 3]).unwrap()).collect();
    let refs_unaligned: Vec<&folo_core::Tensor> = imgs_unaligned.iter().collect();
    assert!(
        crate::rgb8_hwc_to_chw_norm_batch(&ctx, d, &refs_unaligned, h, w, scale, folo_core::DType::F32)
            .unwrap()
            .is_none()
    );
    ctx.trace_begin();
    let out_u = folo_core::Tensor::letterbox_rgb8(
        &refs_unaligned,
        &taps,
        &geoms,
        [h, w],
        114,
        scale,
        folo_core::DType::F32,
    )
    .unwrap()
    .expect("gpu kernel");
    let tr_u = ctx.trace_end();
    assert_eq!(tr_u.len(), batch);
    assert!(tr_u.iter().all(|o| o.name == "letterbox"));
    let got_u = out_u.to_vec::<f32>().unwrap();
    let want_u = cpu_hwc_to_chw(&raw[1..1 + batch * per], batch, h, w, scale, DType::F32);
    assert_close(&got_u, &want_u, 0.0, 0.0, "letterbox unaligned fallback");
}
