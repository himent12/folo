use super::*;
use crate::Shape;

const F32_F16_EDGES: &[f32] = &[
    0.0,
    -0.0,
    f32::from_bits(0x3300_0000),
    f32::from_bits(0x3300_0001),
    f32::from_bits(0x3380_0000),
    f32::from_bits(0x33C0_0000),
    f32::from_bits(0x387F_EFFF),
    f32::from_bits(0x387F_F000),
    f32::from_bits(0x3880_0000),
    1.0 + 0.000_488_281_25,
    1.0 + 0.000_976_562_5 + 0.000_488_281_25,
    65504.0,
    65519.996,
    65520.0,
    -65520.0,
    f32::MAX,
    f32::MIN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    -f32::NAN,
    f32::from_bits(0x7fc0_1234),
    f32::from_bits(0x7f80_0001),
];

fn assert_bits_eq_nan(got_nan: bool, want_nan: bool, got_bits: u32, want_bits: u32, ctx: &str) {
    if want_nan {
        assert!(got_nan, "{ctx}: expected NaN, got {got_bits:#x}");
    } else {
        assert_eq!(got_bits, want_bits, "{ctx}: got {got_bits:#x}, want {want_bits:#x}");
    }
}

macro_rules! cast_as {
    ($var:ident, $src:expr, $layout:expr, $dtype:expr) => {{
        let CpuStorage::$var(v) = cast($src, $layout, $dtype) else {
            panic!("expected {}", stringify!($var))
        };
        v
    }};
}

#[test]
fn f16_f32_exhaustive_ties_subnormals_extremes_and_32wide_tails() {
    let all_f16: Vec<f16> = (0u16..=u16::MAX).map(f16::from_bits).collect();
    let mut got = vec![0f32; all_f16.len()];
    f16_to_f32_slice(&all_f16, &mut got);
    for (&h, &v) in all_f16.iter().zip(&got) {
        let w = h.to_f32();
        assert_bits_eq_nan(v.is_nan(), w.is_nan(), v.to_bits(), w.to_bits(), "f16->f32");
    }
    for len in 0..17 {
        let mut tail = vec![0f32; len];
        f16_to_f32_slice(&all_f16[..len], &mut tail);
        for i in 0..len {
            assert_eq!(tail[i].to_bits(), all_f16[i].to_f32().to_bits(), "f16->f32 subnormal len={len}[{i}]");
        }
    }
    let par_out = cast_as!(
        F32,
        &CpuStorage::F16(all_f16.clone()),
        &Layout::contiguous(Shape::new(&[all_f16.len()])),
        DType::F32
    );
    for (&a, &b) in par_out.iter().zip(&got) {
        assert_bits_eq_nan(a.is_nan(), b.is_nan(), a.to_bits(), b.to_bits(), "par f16->f32");
    }

    let mut xs: Vec<f32> = all_f16.iter().filter(|h| !h.is_nan()).map(|h| h.to_f32()).collect();
    xs.extend_from_slice(F32_F16_EDGES);
    while xs.len() % 8 != 5 {
        xs.push(0.125);
    }
    let got_h =
        cast_as!(F16, &CpuStorage::F32(xs.clone()), &Layout::contiguous(Shape::new(&[xs.len()])), DType::F16);
    for (&x, &h) in xs.iter().zip(&got_h) {
        let w = f16::from_f32(x);
        assert_bits_eq_nan(h.is_nan(), w.is_nan(), h.to_bits() as u32, w.to_bits() as u32, "f32->f16");
    }

    for len in [0usize, 1, 7, 8, 9, 15, 24, 31, 32, 33, 39, 40, 41, 63, 64, 65] {
        let vals: Vec<f32> = (0..len).map(|i| (i as f32 - 17.5) * 0.375).collect();
        let (mut hs, mut back) = (vec![f16::ZERO; len], vec![0f32; len]);
        f32_to_f16_slice(&vals, &mut hs);
        f16_to_f32_slice(&hs, &mut back);
        for i in 0..len {
            assert_eq!(hs[i].to_bits(), f16::from_f32(vals[i]).to_bits(), "f32->f16 len={len}[{i}]");
            assert_eq!(back[i].to_bits(), hs[i].to_f32().to_bits(), "f16->f32 len={len}[{i}]");
        }
    }
}

#[test]
fn cast_handles_empty_offset_and_non_contiguous_views() {
    let empty = Layout::new(Shape::new(&[0, 4]), vec![4, 1].into(), 10);
    assert!(cast_as!(F16, &CpuStorage::F32(vec![]), &empty, DType::F16).is_empty());

    let src: Vec<f32> = (0..24).map(|i| i as f32 * 0.5 - 3.0).collect();
    let lt = Layout::contiguous(Shape::new(&[4, 6])).transpose(0, 1);
    let h = cast_as!(F16, &CpuStorage::F32(src.clone()), &lt, DType::F16);
    for c in 0..6 {
        for r in 0..4 {
            assert_eq!(h[c * 4 + r].to_bits(), f16::from_f32(src[r * 6 + c]).to_bits());
        }
    }
    let big: i64 = (1i64 << 53) + 1;
    let out = cast_as!(F32, &CpuStorage::I64(vec![big]), &Layout::contiguous(Shape::new(&[1])), DType::F32);
    assert_eq!(out[0].to_bits(), (big as f32).to_bits());
}

#[test]
fn u8_f32_u32_avx2_casts_match_scalar_bitwise() {
    // 1. U8 -> F32
    let bytes: Vec<u8> = (0u8..=255).collect();
    for len in [0usize, 1, 7, 8, 9, 15, 31, 32, 33, 65, 256] {
        let mut got = vec![0f32; len];
        u8_to_f32_slice(&bytes[..len], &mut got);
        assert!(got.iter().zip(&bytes[..len]).all(|(&g, &b)| g.to_bits() == (b as f32).to_bits()));
    }
    let big_u8: Vec<u8> = (0..PAR_MIN + 37).map(|i| (i * 31) as u8).collect();
    let got_big = cast_as!(
        F32,
        &CpuStorage::U8(big_u8.clone()),
        &Layout::contiguous(Shape::new(&[big_u8.len()])),
        DType::F32
    );
    assert!(got_big.iter().zip(&big_u8).all(|(&g, &b)| g.to_bits() == (b as f32).to_bits()));

    // 2. F32 -> U8
    let mut f_vals = vec![
        0.0f32,
        -0.0,
        -0.1,
        -1.0,
        -1000.0,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0x7f80_0001),
        0.0001,
        0.5,
        0.9999,
        1.0,
        1.9999,
        127.5,
        128.5,
        254.0,
        254.9999,
        255.0,
        255.0001,
        255.9,
        256.0,
        1e20,
        f32::MAX,
        f32::INFINITY,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
    ];
    f_vals.extend((0..45).map(|i| i as f32 * 6.25 - 12.3));
    for len in [0usize, 1, 7, 8, 9, 15, 31, 32, 33, 41, f_vals.len()] {
        let mut got = vec![0u8; len];
        f32_to_u8_slice(&f_vals[..len], &mut got);
        assert!(got.iter().zip(&f_vals[..len]).all(|(&g, &x)| g == x as u8));
    }
    let big_f: Vec<f32> = (0..PAR_MIN + 41).map(|i| (i % 300) as f32 - 20.5).collect();
    let got_u8 = cast_as!(
        U8,
        &CpuStorage::F32(big_f.clone()),
        &Layout::contiguous(Shape::new(&[big_f.len()])),
        DType::U8
    );
    assert!(got_u8.iter().zip(&big_f).all(|(&g, &x)| g == x as u8));
    let lt = Layout::contiguous(Shape::new(&[4, 9])).transpose(0, 1);
    let got_t = cast_as!(U8, &CpuStorage::F32(f_vals[..36].to_vec()), &lt, DType::U8);
    for c in 0..9 {
        for r in 0..4 {
            assert_eq!(got_t[c * 4 + r], f_vals[r * 9 + c] as u8);
        }
    }

    // 3. U32 -> F32
    let mut u_vals = vec![
        0u32,
        1,
        0xFFFF,
        0x1_0000,
        0x1_0001,
        (1u32 << 24) - 1,
        1u32 << 24,
        (1u32 << 24) + 1,
        (1u32 << 24) + 2,
        (1u32 << 24) + 3,
        0x7FFF_FF7F,
        0x7FFF_FF80,
        0x7FFF_FFBF,
        0x7FFF_FFC0,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0001,
        0x8000_0080,
        0x8000_0081,
        0x8000_0180,
        0xFFFF_FF7F,
        0xFFFF_FF80,
        0xFFFF_FF81,
        u32::MAX,
    ];
    let mut rng = crate::rng::Rng::seed(12345);
    u_vals.extend((0..50).map(|_| (rng.next_u64() >> 17) as u32));
    for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 33, u_vals.len()] {
        let mut got = vec![0f32; len];
        u32_to_f32_slice(&u_vals[..len], &mut got);
        assert!(got.iter().zip(&u_vals[..len]).all(|(&g, &u)| g.to_bits() == (u as f32).to_bits()));
    }
    let big_u32: Vec<u32> = (0..PAR_MIN + 29).map(|i| (i as u32).wrapping_mul(2_654_435_761)).collect();
    let got_uf = cast_as!(
        F32,
        &CpuStorage::U32(big_u32.clone()),
        &Layout::contiguous(Shape::new(&[big_u32.len()])),
        DType::F32
    );
    assert!(got_uf.iter().zip(&big_u32).all(|(&g, &u)| g.to_bits() == (u as f32).to_bits()));
}

/// Verify the exact branchless integer `f16 <-> f32` algorithm used by Wasm SIMD128 natively.
#[test]
fn branchless_f16_f32_algorithm_is_bit_exact() {
    fn branchless_f16_to_f32(h: u16) -> f32 {
        let (sign, exp, mant) = (((h as u32) & 0x8000) << 16, ((h as u32) >> 10) & 0x1F, (h as u32) & 0x03FF);
        let norm = sign | ((exp + 112) << 23) | (mant << 13);
        let sub = sign | ((mant as f32) * f32::from_bits(0x3380_0000)).to_bits();
        let inf_nan = sign | 0x7F80_0000 | (mant << 13) | if mant != 0 { 0x0040_0000 } else { 0 };
        f32::from_bits(if exp == 31 {
            inf_nan
        } else if exp == 0 {
            sub
        } else {
            norm
        })
    }
    fn branchless_f32_to_f16(x: f32) -> f16 {
        let (u, abs_u) = (x.to_bits(), x.to_bits() & 0x7FFF_FFFF);
        let sign = (u >> 16) & 0x8000;
        let sub_h = (f32::from_bits(abs_u) + 0.5f32).to_bits().wrapping_sub(0x3F00_0000);
        let norm_h =
            abs_u.wrapping_sub(0x3800_0000).wrapping_add(0x0FFF).wrapping_add((abs_u >> 13) & 1) >> 13;
        let nan_h = 0x7E00 | ((abs_u >> 13) & 0x03FF);
        let mag = if abs_u > 0x7F80_0000 {
            nan_h
        } else if abs_u >= 0x4780_0000 {
            0x7C00
        } else if abs_u < 0x3880_0000 {
            sub_h
        } else {
            norm_h
        };
        f16::from_bits((sign | mag) as u16)
    }

    for b in 0u16..=u16::MAX {
        let (h, g) = (f16::from_bits(b), branchless_f16_to_f32(b));
        let w = h.to_f32();
        assert_bits_eq_nan(g.is_nan(), w.is_nan(), g.to_bits(), w.to_bits(), "branchless f16->f32");
        let (rt, wr) = (branchless_f32_to_f16(w), f16::from_f32(w));
        assert_bits_eq_nan(
            rt.is_nan(),
            wr.is_nan(),
            rt.to_bits() as u32,
            wr.to_bits() as u32,
            "branchless rt",
        );
    }
    for &x in F32_F16_EDGES {
        let (g, w) = (branchless_f32_to_f16(x), f16::from_f32(x));
        assert_bits_eq_nan(g.is_nan(), w.is_nan(), g.to_bits() as u32, w.to_bits() as u32, "branchless edge");
    }
}
