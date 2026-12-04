//! Counter-based deterministic Philox-4x32-10 PRNG (Salmon et al., 2011) matching the WGSL GPU kernel.
//!
//! Pure 32-bit word arithmetic with 10 rounds; each counter block generates 4 uniform `f32`/`f16` values in
//! `[lo, hi)` (bit-exact across CPU and GPU for `[0, 1)` and exact power-of-two spans; within
//! `max(|lo|, |hi|, hi - lo) * f32::EPSILON` for arbitrary `[lo, hi)` due to GPU FMA contraction) or 4
//! Box-Muller normal values `(mean, std)`.

use crate::cpu::{CHUNK, PAR_MIN, alloc_uninit, par_chunks};
use crate::{CpuStorage, DType, Error, Result, Storage};

/// Philox-4x32 multiplier 0.
pub const PHILOX_M0: u32 = 0xD251_1F53;
/// Philox-4x32 multiplier 1.
pub const PHILOX_M1: u32 = 0xCD9E_8D57;
/// Philox-4x32 Weyl key increment 0.
pub const PHILOX_W0: u32 = 0x9E37_79B9;
/// Philox-4x32 Weyl key increment 1.
pub const PHILOX_W1: u32 = 0xBB67_AE85;

const INV_2_24: f32 = 1.0 / 16_777_216.0;

#[inline(always)]
fn mulhilo32(a: u32, b: u32) -> (u32, u32) {
    let p = (a as u64) * (b as u64);
    (p as u32, (p >> 32) as u32)
}

/// 10-round Philox-4x32 bijection mapping `(ctr, key)` to 4 pseudo-random `u32` words.
#[inline]
pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let (lo0, hi0) = mulhilo32(PHILOX_M0, ctr[0]);
        let (lo1, hi1) = mulhilo32(PHILOX_M1, ctr[2]);
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        key[0] = key[0].wrapping_add(PHILOX_W0);
        key[1] = key[1].wrapping_add(PHILOX_W1);
    }
    ctr
}

/// Evaluate one 4-word Philox-4x32-10 block at `offset.wrapping_add(block)`.
#[inline]
pub fn philox_block(key: u64, offset: u64, block: u64) -> [u32; 4] {
    let c = offset.wrapping_add(block);
    philox4x32_10([c as u32, (c >> 32) as u32, 0, 0], [key as u32, (key >> 32) as u32])
}

fn f16_next_up(h: half::f16) -> Option<half::f16> {
    if h.to_f32() == 0.0 {
        return Some(half::f16::from_bits(0x0001));
    }
    let b = h.to_bits();
    if b == 0x7bff {
        return None;
    }
    if h.is_sign_positive() {
        Some(half::f16::from_bits(b + 1))
    } else {
        let nb = b - 1;
        Some(if nb == 0x8000 { half::f16::ZERO } else { half::f16::from_bits(nb) })
    }
}

fn f16_next_down(h: half::f16) -> Option<half::f16> {
    if h.to_f32() == 0.0 {
        return Some(half::f16::from_bits(0x8001));
    }
    let b = h.to_bits();
    if b == 0xfbff {
        return None;
    }
    if h.is_sign_negative() { Some(half::f16::from_bits(b + 1)) } else { Some(half::f16::from_bits(b - 1)) }
}

fn f16_ceil(x: f32) -> Option<half::f16> {
    if x > half::f16::MAX.to_f32() {
        return None;
    }
    if x <= half::f16::MIN.to_f32() {
        return Some(half::f16::MIN);
    }
    let h = half::f16::from_f32(x);
    if h.to_f32() < x { f16_next_up(h) } else { Some(h) }
}

fn f16_strict_below(x: f32) -> Option<half::f16> {
    if x <= half::f16::MIN.to_f32() {
        return None;
    }
    if x > half::f16::MAX.to_f32() {
        return Some(half::f16::MAX);
    }
    let h = half::f16::from_f32(x);
    if h.to_f32() >= x { f16_next_down(h) } else { Some(h) }
}

/// Validate `[lo, hi)` for `dtype` and return `(lo_clamp, hi_clamp)` in `f32` such that clamping a
/// candidate value to `[lo_clamp, hi_clamp]` and casting to `dtype` always yields a finite value in
/// `[lo, hi)` (or `lo` when `lo == hi`).
pub fn uniform_clamp_bounds(dtype: DType, lo: f32, hi: f32) -> Result<(f32, f32)> {
    let op = "rand_uniform_philox";
    if !lo.is_finite() || !hi.is_finite() || lo > hi || !(hi - lo).is_finite() {
        return Err(Error::invalid_arg(op, format!("bad range [{lo}, {hi})")));
    }
    match dtype {
        DType::F32 => {
            let hi_clamp = if lo < hi { hi.next_down() } else { lo };
            Ok((lo, hi_clamp))
        }
        DType::F16 => {
            if lo == hi {
                let h = half::f16::from_f32(lo);
                if !h.is_finite() {
                    return Err(Error::invalid_arg(op, format!("f16 range endpoint {lo} is not finite")));
                }
                let v = h.to_f32();
                return Ok((v, v));
            }
            let lo_h = f16_ceil(lo)
                .ok_or_else(|| Error::invalid_arg(op, format!("no finite f16 in [{lo}, {hi})")))?;
            let hi_h = f16_strict_below(hi)
                .ok_or_else(|| Error::invalid_arg(op, format!("no finite f16 in [{lo}, {hi})")))?;
            if lo_h.to_f32() > hi_h.to_f32() {
                return Err(Error::invalid_arg(op, format!("no representable f16 in [{lo}, {hi})")));
            }
            Ok((lo_h.to_f32(), hi_h.to_f32()))
        }
        _ => Err(Error::UnsupportedDType { op, dtype }),
    }
}

#[inline(always)]
fn uniform_block(w: [u32; 4], lo: f32, hi: f32, lo_clamp: f32, hi_clamp: f32) -> [f32; 4] {
    let span = hi - lo;
    [
        (lo + span * ((w[0] >> 8) as f32 * INV_2_24)).clamp(lo_clamp, hi_clamp),
        (lo + span * ((w[1] >> 8) as f32 * INV_2_24)).clamp(lo_clamp, hi_clamp),
        (lo + span * ((w[2] >> 8) as f32 * INV_2_24)).clamp(lo_clamp, hi_clamp),
        (lo + span * ((w[3] >> 8) as f32 * INV_2_24)).clamp(lo_clamp, hi_clamp),
    ]
}

#[inline(always)]
fn normal_block(w: [u32; 4], mean: f32, std: f32) -> [f32; 4] {
    let u1_a = 1.0 - (w[0] >> 8) as f32 * INV_2_24;
    let u2_a = (w[1] >> 8) as f32 * INV_2_24;
    let r_a = (-2.0 * u1_a.ln()).sqrt();
    let th_a = std::f32::consts::TAU * u2_a;

    let u1_b = 1.0 - (w[2] >> 8) as f32 * INV_2_24;
    let u2_b = (w[3] >> 8) as f32 * INV_2_24;
    let r_b = (-2.0 * u1_b.ln()).sqrt();
    let th_b = std::f32::consts::TAU * u2_b;

    [
        mean + std * (r_a * th_a.cos()),
        mean + std * (r_a * th_a.sin()),
        mean + std * (r_b * th_b.cos()),
        mean + std * (r_b * th_b.sin()),
    ]
}

fn fill_blocks<T: Copy + Send>(
    out: &mut [T],
    key: u64,
    offset: u64,
    make: impl Fn([u32; 4]) -> [T; 4] + Sync,
) {
    debug_assert_eq!(CHUNK % 4, 0);
    let fill_chunk = |chunk_idx: usize, chunk: &mut [T]| {
        let base_block = (chunk_idx * (CHUNK / 4)) as u64;
        let (full, tail) = chunk.as_chunks_mut::<4>();
        for (i, dst) in full.iter_mut().enumerate() {
            *dst = make(philox_block(key, offset, base_block + i as u64));
        }
        if !tail.is_empty() {
            let vals = make(philox_block(key, offset, base_block + full.len() as u64));
            tail.copy_from_slice(&vals[..tail.len()]);
        }
    };
    if out.len() >= PAR_MIN {
        par_chunks(out, CHUNK, &fill_chunk);
    } else {
        fill_chunk(0, out);
    }
}

/// Fill `out` with deterministic Philox-4x32-10 uniform samples in `[lo, hi)`.
pub fn fill_uniform_f32(out: &mut [f32], lo: f32, hi: f32, key: u64, offset: u64) {
    let hi_clamp = if lo < hi { hi.next_down() } else { lo };
    fill_blocks(out, key, offset, |w| uniform_block(w, lo, hi, lo, hi_clamp));
}

/// Fill `out` with deterministic Philox-4x32-10 normal samples `(mean, std)`.
pub fn fill_normal_f32(out: &mut [f32], mean: f32, std: f32, key: u64, offset: u64) {
    fill_blocks(out, key, offset, |w| normal_block(w, mean, std));
}

/// Fill `out` with deterministic Philox-4x32-10 `F16` uniform samples in `[lo, hi)`.
pub fn fill_uniform_f16(out: &mut [half::f16], lo: f32, hi: f32, key: u64, offset: u64) -> Result<()> {
    let (lo_c, hi_c) = uniform_clamp_bounds(DType::F16, lo, hi)?;
    fill_blocks(out, key, offset, |w| uniform_block(w, lo, hi, lo_c, hi_c).map(half::f16::from_f32));
    Ok(())
}

/// Fill `out` with deterministic Philox-4x32-10 `F16` normal samples `(mean, std)`.
pub fn fill_normal_f16(out: &mut [half::f16], mean: f32, std: f32, key: u64, offset: u64) {
    fill_blocks(out, key, offset, |w| normal_block(w, mean, std).map(half::f16::from_f32));
}

/// CPU [`crate::backend::Backend::rand_uniform_philox`] implementation.
pub(crate) fn cpu_rand_uniform(
    dtype: DType,
    len: usize,
    lo: f32,
    hi: f32,
    key: u64,
    offset: u64,
) -> Result<Storage> {
    let (lo_c, hi_c) = uniform_clamp_bounds(dtype, lo, hi)?;
    match dtype {
        DType::F32 => {
            let mut v = alloc_uninit(len);
            fill_blocks(&mut v, key, offset, |w| uniform_block(w, lo, hi, lo_c, hi_c));
            Ok(Storage::Cpu(CpuStorage::F32(v)))
        }
        DType::F16 => {
            let mut v = vec![half::f16::ZERO; len];
            fill_blocks(&mut v, key, offset, |w| {
                uniform_block(w, lo, hi, lo_c, hi_c).map(half::f16::from_f32)
            });
            Ok(Storage::Cpu(CpuStorage::F16(v)))
        }
        _ => Err(Error::UnsupportedDType { op: "rand_uniform_philox", dtype }),
    }
}

/// CPU [`crate::backend::Backend::rand_normal_philox`] implementation.
pub(crate) fn cpu_rand_normal(
    dtype: DType,
    len: usize,
    mean: f32,
    std: f32,
    key: u64,
    offset: u64,
) -> Result<Storage> {
    match dtype {
        DType::F32 => {
            let mut v = alloc_uninit(len);
            fill_normal_f32(&mut v, mean, std, key, offset);
            Ok(Storage::Cpu(CpuStorage::F32(v)))
        }
        DType::F16 => {
            let mut v = vec![half::f16::ZERO; len];
            fill_normal_f16(&mut v, mean, std, key, offset);
            Ok(Storage::Cpu(CpuStorage::F16(v)))
        }
        _ => Err(Error::UnsupportedDType { op: "rand_normal_philox", dtype }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure 32-bit half-word 32x32->64 multiply matching WGSL `mulhilo32`.
    fn mulhilo32_wgsl(a: u32, b: u32) -> (u32, u32) {
        let (a_lo, a_hi) = (a & 0xffff, a >> 16);
        let (b_lo, b_hi) = (b & 0xffff, b >> 16);
        let p0 = a_lo * b_lo;
        let p1 = a_lo * b_hi;
        let p2 = a_hi * b_lo;
        let p3 = a_hi * b_hi;
        let mid = (p0 >> 16) + (p1 & 0xffff) + (p2 & 0xffff);
        let lo = (p0 & 0xffff) | (mid << 16);
        let hi = p3 + (p1 >> 16) + (p2 >> 16) + (mid >> 16);
        (lo, hi)
    }

    #[test]
    fn half_word_mul_matches_u64_on_edges() {
        let vals = [
            0u32,
            1,
            0xffff,
            0x1_0000,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_fffe,
            u32::MAX,
            PHILOX_M0,
            PHILOX_M1,
        ];
        for &a in &vals {
            for &b in &vals {
                assert_eq!(mulhilo32_wgsl(a, b), mulhilo32(a, b), "a={a:#x} b={b:#x}");
            }
        }
    }

    #[test]
    fn philox_known_vector_and_stats() {
        // Known Random123 Philox-4x32-10 test vector for ctr=[0,0,0,0], key=[0,0].
        assert_eq!(philox4x32_10([0, 0, 0, 0], [0, 0]), [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]);

        // Distribution sanity on both serial and parallel paths (> PAR_MIN).
        let n = PAR_MIN + 13;
        let mut u = vec![0f32; n];
        fill_uniform_f32(&mut u, -2.0, 6.0, 0x1234_5678, 0xffff_ffff);
        assert!(u.iter().all(|&x| (-2.0..6.0).contains(&x)));
        let u_mean = u.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        assert!((u_mean - 2.0).abs() < 0.05, "u_mean={u_mean}");

        let mut z = vec![0f32; n];
        fill_normal_f32(&mut z, 1.5, 2.5, 0xdead_beef, 7);
        assert!(z.iter().all(|x| x.is_finite()));
        let z_mean = z.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        let z_var = z.iter().map(|&x| (x as f64 - z_mean).powi(2)).sum::<f64>() / n as f64;
        assert!(
            (z_mean - 1.5).abs() < 0.05 && (z_var.sqrt() - 2.5).abs() < 0.05,
            "{z_mean} {}",
            z_var.sqrt()
        );
    }

    #[test]
    fn uniform_endpoint_bounds_and_span_validation() {
        // Overflowing span is rejected.
        assert!(uniform_clamp_bounds(DType::F32, -f32::MAX, f32::MAX).is_err());
        assert!(uniform_clamp_bounds(DType::F16, -f32::MAX, f32::MAX).is_err());
        // Empty F16 interval with no representable f16 value is rejected.
        assert!(uniform_clamp_bounds(DType::F16, 1.0001, 1.0002).is_err());

        // Single-ULP F32 interval `[1.0, 1.0.next_up())` stays strictly below `hi`.
        let hi = 1.0f32.next_up();
        let mut u = [0.0f32; 16];
        fill_uniform_f32(&mut u, 1.0, hi, 0, 0);
        assert!(u.iter().all(|&x| x >= 1.0 && x < hi), "{u:?}");

        // F16 uniform `[0.0, 1.0)` never rounds up to `1.0`.
        let mut h = vec![half::f16::ZERO; 65_536];
        fill_uniform_f16(&mut h, 0.0, 1.0, 0, 0).unwrap();
        assert!(h.iter().all(|x| x.is_finite() && x.to_f32() >= 0.0 && x.to_f32() < 1.0));
        assert!(fill_uniform_f16(&mut h[..4], 1.0001, 1.0002, 0, 0).is_err());
    }
}
