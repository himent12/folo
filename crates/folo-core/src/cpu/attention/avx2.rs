//! Explicit non-FMA x86-64 AVX2 microkernels for bit-exact CPU self-attention.
//!
//! Uses `KEYS = 8` independent accumulator chains in `Q @ K^T` to cover `vaddps` latency, L1-tiled
//! `P @ V` with fused `1 / sum` scaling to avoid re-streaming `V` from L2/L3, and a dedicated
//! 8-key-at-a-time single-query kernel (in-register 8×8 transpose) for `N_q = 1` KV-cache decode
//! and `N_q % 8 = 1` tails.

use std::arch::x86_64::*;

use super::{
    QUERIES, Tile, WorkerScratch, pack_queries, pv_kv_tile, softmax_tile_scores, update_peak_scalar,
    write_tile_out,
};

const COLS: usize = 8;

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn max_nan_exact_avx2(peak: __m256, z: __m256) -> __m256 {
    let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(z, peak);
    let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(z, z);
    let best = _mm256_blendv_ps(peak, z, gt);
    _mm256_blendv_ps(best, _mm256_set1_ps(f32::NAN), is_nan)
}

/// In-register 8×8 `f32` matrix transpose using AVX2.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose8x8_ps(r: [__m256; 8]) -> [__m256; 8] {
    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);

    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

    [
        _mm256_permute2f128_ps::<0x20>(u0, u4),
        _mm256_permute2f128_ps::<0x20>(u1, u5),
        _mm256_permute2f128_ps::<0x20>(u2, u6),
        _mm256_permute2f128_ps::<0x20>(u3, u7),
        _mm256_permute2f128_ps::<0x31>(u0, u4),
        _mm256_permute2f128_ps::<0x31>(u1, u5),
        _mm256_permute2f128_ps::<0x31>(u2, u6),
        _mm256_permute2f128_ps::<0x31>(u3, u7),
    ]
}

/// Pack 8 queries (`[8, d]`) into `packed[..d * 8]` (`[d, 8]`) using 8×8 AVX2 in-register transposes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_queries_8_avx2(q: &[f32], d: usize, packed: &mut [f32]) {
    let q_ptr = q.as_ptr();
    let p_ptr = packed.as_mut_ptr();
    let d_vec = d & !7;
    let mut i = 0usize;
    // SAFETY: `q.len() >= 8 * d`, `packed.len() >= d * 8`, and `i + 8 <= d_vec <= d`.
    unsafe {
        while i < d_vec {
            let rows = [
                _mm256_loadu_ps(q_ptr.add(i)),
                _mm256_loadu_ps(q_ptr.add(d + i)),
                _mm256_loadu_ps(q_ptr.add(2 * d + i)),
                _mm256_loadu_ps(q_ptr.add(3 * d + i)),
                _mm256_loadu_ps(q_ptr.add(4 * d + i)),
                _mm256_loadu_ps(q_ptr.add(5 * d + i)),
                _mm256_loadu_ps(q_ptr.add(6 * d + i)),
                _mm256_loadu_ps(q_ptr.add(7 * d + i)),
            ];
            let cols = transpose8x8_ps(rows);
            for (t, col) in cols.into_iter().enumerate() {
                _mm256_storeu_ps(p_ptr.add((i + t) * QUERIES), col);
            }
            i += 8;
        }
    }
    for r in 0..QUERIES {
        let q_row = &q[r * d..r * d + d];
        for c in d_vec..d {
            packed[c * QUERIES + r] = q_row[c];
        }
    }
}

/// Compute `scores[0..k_common] = (Q @ K^T) * scale` and per-query `peak` using 8-key AVX2 panels.
#[target_feature(enable = "avx2")]
unsafe fn qk_common_avx2(
    packed: &[f32],
    k: &[f32],
    scores: &mut [f32],
    k_common: usize,
    d: usize,
    scale: f32,
) -> [f32; QUERIES] {
    let neg_zero = _mm256_set1_ps(-0.0);
    let vscale = _mm256_set1_ps(scale);
    let mut vpeak = _mm256_set1_ps(f32::NEG_INFINITY);
    let p_ptr = packed.as_ptr();
    let k_ptr = k.as_ptr();
    let s_ptr = scores.as_mut_ptr();
    let (d2, d3) = (2 * d, 3 * d);

    let mut kj = 0usize;
    // SAFETY: `packed.len() >= d * 8`, `k.len() >= k_common * d`, `scores.len() >= k_common * 8`.
    unsafe {
        while kj + 8 <= k_common {
            let kb0 = k_ptr.add(kj * d);
            let kb4 = kb0.add(4 * d);
            let (mut a0, mut a1, mut a2, mut a3) = (neg_zero, neg_zero, neg_zero, neg_zero);
            let (mut a4, mut a5, mut a6, mut a7) = (neg_zero, neg_zero, neg_zero, neg_zero);
            for i in 0..d {
                let qv = _mm256_loadu_ps(p_ptr.add(i * QUERIES));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb0.add(i))));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb0.add(d + i))));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb0.add(d2 + i))));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb0.add(d3 + i))));
                a4 = _mm256_add_ps(a4, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb4.add(i))));
                a5 = _mm256_add_ps(a5, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb4.add(d + i))));
                a6 = _mm256_add_ps(a6, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb4.add(d2 + i))));
                a7 = _mm256_add_ps(a7, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb4.add(d3 + i))));
            }
            for (r, a) in [a0, a1, a2, a3, a4, a5, a6, a7].into_iter().enumerate() {
                let z = _mm256_mul_ps(a, vscale);
                _mm256_storeu_ps(s_ptr.add((kj + r) * QUERIES), z);
                vpeak = max_nan_exact_avx2(vpeak, z);
            }
            kj += 8;
        }
        if kj + 4 <= k_common {
            let kb0 = k_ptr.add(kj * d);
            let (mut a0, mut a1, mut a2, mut a3) = (neg_zero, neg_zero, neg_zero, neg_zero);
            for i in 0..d {
                let qv = _mm256_loadu_ps(p_ptr.add(i * QUERIES));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb0.add(i))));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb0.add(d + i))));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb0.add(d2 + i))));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb0.add(d3 + i))));
            }
            for (r, a) in [a0, a1, a2, a3].into_iter().enumerate() {
                let z = _mm256_mul_ps(a, vscale);
                _mm256_storeu_ps(s_ptr.add((kj + r) * QUERIES), z);
                vpeak = max_nan_exact_avx2(vpeak, z);
            }
            kj += 4;
        }
        while kj < k_common {
            let kb0 = k_ptr.add(kj * d);
            let mut a0 = neg_zero;
            for i in 0..d {
                let qv = _mm256_loadu_ps(p_ptr.add(i * QUERIES));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb0.add(i))));
            }
            let z = _mm256_mul_ps(a0, vscale);
            _mm256_storeu_ps(s_ptr.add(kj * QUERIES), z);
            vpeak = max_nan_exact_avx2(vpeak, z);
            kj += 1;
        }
        let mut peak = [0f32; QUERIES];
        _mm256_storeu_ps(peak.as_mut_ptr(), vpeak);
        peak
    }
}

/// Compute causal diagonal scores `k_common..k_limit` (`<= 7` keys) and update `peak` on active lanes.
#[target_feature(enable = "avx2")]
unsafe fn qk_diagonal_avx2(packed: &[f32], tile: &Tile<'_>, scores: &mut [f32], peak: &mut [f32; QUERIES]) {
    let neg_zero = _mm256_set1_ps(-0.0);
    let vscale = _mm256_set1_ps(tile.scale);
    let p_ptr = packed.as_ptr();
    let k_ptr = tile.k.as_ptr();
    let s_ptr = scores.as_mut_ptr();
    let d = tile.d;

    for kj in tile.k_common..tile.k_limit {
        let r_start = kj - tile.causal_base;
        let mut row = [0f32; QUERIES];
        // SAFETY: `kj < tile.k_limit`, `tile.k.len() >= tile.k_limit * d`, `scores.len() >= tile.k_limit * 8`.
        unsafe {
            let kb0 = k_ptr.add(kj * d);
            let mut a0 = neg_zero;
            for i in 0..d {
                let qv = _mm256_loadu_ps(p_ptr.add(i * QUERIES));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(qv, _mm256_broadcast_ss(&*kb0.add(i))));
            }
            let z = _mm256_mul_ps(a0, vscale);
            _mm256_storeu_ps(s_ptr.add(kj * QUERIES), z);
            _mm256_storeu_ps(row.as_mut_ptr(), z);
        }
        for j in r_start..tile.m {
            update_peak_scalar(&mut peak[j], row[j]);
        }
    }
}

/// Accumulate `y[r][x..x+8] += scores[kj][r] * v[kj][x..x+8]` for a fixed `M` query count over `kb..kb_end`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pv_strip8_fixed_avx2<const M: usize, const FIRST: bool>(
    s_base: *const f32,
    v_base: *const f32,
    y_base: *mut f32,
    kb: usize,
    kb_end: usize,
    d: usize,
    x: usize,
) {
    // SAFETY: caller guarantees `x + 8 <= d`, `kb_end * d <= v.len()`, `kb_end * 8 <= scores.len()`, and `M * d <= y.len()`.
    unsafe {
        let mut acc = [_mm256_setzero_ps(); M];
        if !FIRST {
            for (r, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_loadu_ps(y_base.add(r * d + x));
            }
        }
        let mut kj = kb;
        while kj + 2 <= kb_end {
            let vv0 = _mm256_loadu_ps(v_base.add(kj * d + x));
            let sp0 = s_base.add(kj * QUERIES);
            for (r, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_add_ps(*slot, _mm256_mul_ps(_mm256_broadcast_ss(&*sp0.add(r)), vv0));
            }
            let vv1 = _mm256_loadu_ps(v_base.add((kj + 1) * d + x));
            let sp1 = s_base.add((kj + 1) * QUERIES);
            for (r, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_add_ps(*slot, _mm256_mul_ps(_mm256_broadcast_ss(&*sp1.add(r)), vv1));
            }
            kj += 2;
        }
        if kj < kb_end {
            let vv = _mm256_loadu_ps(v_base.add(kj * d + x));
            let sp = s_base.add(kj * QUERIES);
            for (r, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_add_ps(*slot, _mm256_mul_ps(_mm256_broadcast_ss(&*sp.add(r)), vv));
            }
        }
        for (r, &val) in acc.iter().enumerate() {
            _mm256_storeu_ps(y_base.add(r * d + x), val);
        }
    }
}

/// L1-cache-tiled `P @ V` over `0..k_common` with fused `scores * inv` scaling.
/// Initializes every output float of `y[..m * d]` when `k_common > 0`.
#[target_feature(enable = "avx2")]
unsafe fn pv_common_avx2(
    scores: &mut [f32],
    v: &[f32],
    y: &mut [f32],
    inv: [f32; QUERIES],
    m: usize,
    k_common: usize,
    d: usize,
) {
    let vinv = unsafe { _mm256_loadu_ps(inv.as_ptr()) };
    let v_base = v.as_ptr();
    let d_vec = d & !7;
    let pv_tile = pv_kv_tile(d);

    let mut kb = 0usize;
    while kb < k_common {
        let first = kb == 0;
        let kb_end = (kb + pv_tile).min(k_common);
        // Re-derive raw pointers per tile so slice accesses in `d_vec < d` below never alias them.
        {
            let s_base = scores.as_mut_ptr();
            let y_base = y.as_mut_ptr();
            // Scale this L1 tile of scores right before consuming it in `P @ V`.
            for kj in kb..kb_end {
                // SAFETY: `kj < k_common` and `scores.len() >= k_common * 8`.
                unsafe {
                    let sp = s_base.add(kj * QUERIES);
                    _mm256_storeu_ps(sp, _mm256_mul_ps(_mm256_loadu_ps(sp), vinv));
                }
            }
            let mut x = 0usize;
            while x < d_vec {
                // SAFETY: `x + 8 <= d`, all slice lengths verified by caller.
                unsafe {
                    match (m, first) {
                        (8, true) => {
                            pv_strip8_fixed_avx2::<8, true>(s_base, v_base, y_base, kb, kb_end, d, x)
                        }
                        (8, false) => {
                            pv_strip8_fixed_avx2::<8, false>(s_base, v_base, y_base, kb, kb_end, d, x)
                        }
                        (4, true) => {
                            pv_strip8_fixed_avx2::<4, true>(s_base, v_base, y_base, kb, kb_end, d, x)
                        }
                        (4, false) => {
                            pv_strip8_fixed_avx2::<4, false>(s_base, v_base, y_base, kb, kb_end, d, x)
                        }
                        _ => {
                            let mut acc = [_mm256_setzero_ps(); QUERIES];
                            if !first {
                                for (r, slot) in acc.iter_mut().enumerate().take(m) {
                                    *slot = _mm256_loadu_ps(y_base.add(r * d + x));
                                }
                            }
                            for kj in kb..kb_end {
                                let vv = _mm256_loadu_ps(v_base.add(kj * d + x));
                                let sp = s_base.add(kj * QUERIES);
                                for (r, slot) in acc.iter_mut().enumerate().take(m) {
                                    *slot = _mm256_add_ps(
                                        *slot,
                                        _mm256_mul_ps(_mm256_broadcast_ss(&*sp.add(r)), vv),
                                    );
                                }
                            }
                            for (r, &val) in acc.iter().enumerate().take(m) {
                                _mm256_storeu_ps(y_base.add(r * d + x), val);
                            }
                        }
                    }
                }
                x += COLS;
            }
        }
        if d_vec < d {
            if first {
                for r in 0..m {
                    y[r * d + d_vec..r * d + d].fill(0.0);
                }
            }
            for kj in kb..kb_end {
                let s = &scores[kj * QUERIES..(kj + 1) * QUERIES];
                let v_tail = &v[kj * d + d_vec..kj * d + d];
                for r in 0..m {
                    let w = s[r];
                    let yr = &mut y[r * d + d_vec..r * d + d];
                    for (dst, &z) in yr.iter_mut().zip(v_tail) {
                        *dst += w * z;
                    }
                }
            }
        }
        kb = kb_end;
    }
}

/// Accumulate a single `y_row += w * v_row` using AVX2 + scalar tail (exact non-FMA order).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn axpy_row_avx2(y_row: &mut [f32], v_row: &[f32], w: f32) {
    let d = y_row.len();
    let d_vec = d & !7;
    let vw = _mm256_set1_ps(w);
    let yp = y_row.as_mut_ptr();
    let vp = v_row.as_ptr();
    let mut x = 0usize;
    // SAFETY: `x + 8 <= d_vec <= d == y_row.len() <= v_row.len()`.
    unsafe {
        while x < d_vec {
            let cur = _mm256_loadu_ps(yp.add(x));
            let prod = _mm256_mul_ps(vw, _mm256_loadu_ps(vp.add(x)));
            _mm256_storeu_ps(yp.add(x), _mm256_add_ps(cur, prod));
            x += 8;
        }
    }
    for (dst, &vv) in y_row[d_vec..].iter_mut().zip(&v_row[d_vec..]) {
        *dst += w * vv;
    }
}

/// Eight-key dot product for a single query `q` against `k[0..8, 0..d]` in exact increasing `d` order.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot8_single_query_avx2(q_ptr: *const f32, k_ptr: *const f32, d: usize, d_vec: usize) -> __m256 {
    let mut acc = _mm256_set1_ps(-0.0);
    let (d2, d3) = (2 * d, 3 * d);
    // SAFETY: caller guarantees `q_ptr` covers `d` floats and `k_ptr` covers `8 * d` floats.
    unsafe {
        let kb4 = k_ptr.add(4 * d);
        let mut i = 0usize;
        while i < d_vec {
            let rows = [
                _mm256_loadu_ps(k_ptr.add(i)),
                _mm256_loadu_ps(k_ptr.add(d + i)),
                _mm256_loadu_ps(k_ptr.add(d2 + i)),
                _mm256_loadu_ps(k_ptr.add(d3 + i)),
                _mm256_loadu_ps(kb4.add(i)),
                _mm256_loadu_ps(kb4.add(d + i)),
                _mm256_loadu_ps(kb4.add(d2 + i)),
                _mm256_loadu_ps(kb4.add(d3 + i)),
            ];
            let cols = transpose8x8_ps(rows);
            for (t, col) in cols.into_iter().enumerate() {
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(i + t)), col));
            }
            i += 8;
        }
        while i < d {
            let kv = _mm256_setr_ps(
                *k_ptr.add(i),
                *k_ptr.add(d + i),
                *k_ptr.add(d2 + i),
                *k_ptr.add(d3 + i),
                *kb4.add(i),
                *kb4.add(d + i),
                *kb4.add(d2 + i),
                *kb4.add(d3 + i),
            );
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(i)), kv));
            i += 1;
        }
    }
    acc
}

/// Dedicated `m == 1` AVX2 path (KV-cache decode and `n_q % 8 == 1` tails): 8 keys at a time in QK
/// via in-register 8×8 transpose + register-resident (`d == 64`) or L1-streaming AVX2 `P @ V`.
#[target_feature(enable = "avx2")]
unsafe fn run_single_query_avx2(tile: Tile<'_>, scores: &mut [f32], y: &mut [f32]) {
    let Tile { q, k, v, out_ptr, out_stride, d, k_limit, scale, .. } = tile;
    let q_ptr = q.as_ptr();
    let k_ptr = k.as_ptr();
    let s_ptr = scores.as_mut_ptr();
    let vscale = _mm256_set1_ps(scale);
    let mut vpeak = _mm256_set1_ps(f32::NEG_INFINITY);
    let d_vec = d & !7;

    let mut kj = 0usize;
    // SAFETY: `q.len() >= d`, `k.len() >= k_limit * d`, `scores.len() >= k_limit`.
    unsafe {
        while kj + 16 <= k_limit {
            let a0 = dot8_single_query_avx2(q_ptr, k_ptr.add(kj * d), d, d_vec);
            let a1 = dot8_single_query_avx2(q_ptr, k_ptr.add((kj + 8) * d), d, d_vec);
            let z0 = _mm256_mul_ps(a0, vscale);
            let z1 = _mm256_mul_ps(a1, vscale);
            _mm256_storeu_ps(s_ptr.add(kj), z0);
            _mm256_storeu_ps(s_ptr.add(kj + 8), z1);
            vpeak = max_nan_exact_avx2(vpeak, z0);
            vpeak = max_nan_exact_avx2(vpeak, z1);
            kj += 16;
        }
        if kj + 8 <= k_limit {
            let a0 = dot8_single_query_avx2(q_ptr, k_ptr.add(kj * d), d, d_vec);
            let z0 = _mm256_mul_ps(a0, vscale);
            _mm256_storeu_ps(s_ptr.add(kj), z0);
            vpeak = max_nan_exact_avx2(vpeak, z0);
            kj += 8;
        }
    }
    let mut peak_lanes = [0f32; 8];
    // SAFETY: `peak_lanes` holds 8 floats.
    unsafe { _mm256_storeu_ps(peak_lanes.as_mut_ptr(), vpeak) };
    let mut peak = f32::NEG_INFINITY;
    for lane in peak_lanes {
        update_peak_scalar(&mut peak, lane);
    }
    while kj < k_limit {
        let mut acc = -0.0f32;
        for (&qv, &kv) in q.iter().zip(&k[kj * d..(kj + 1) * d]) {
            acc += qv * kv;
        }
        let z = acc * scale;
        scores[kj] = z;
        update_peak_scalar(&mut peak, z);
        kj += 1;
    }

    let mut sum = 0.0f32;
    for s in &mut scores[..k_limit] {
        let e = (*s - peak).exp();
        *s = e;
        sum += e;
    }
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    let y_row = &mut y[..d];

    if d == 64 {
        let v_ptr = v.as_ptr();
        // Keep all 64 output channels in 8 YMM registers for the entire single-pass V sweep.
        // SAFETY: `d == 64`, `v.len() >= k_limit * 64`, `y_row.len() == 64`.
        unsafe {
            let (mut y0, mut y1, mut y2, mut y3) =
                (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut y4, mut y5, mut y6, mut y7) =
                (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            for (kj, &s) in scores[..k_limit].iter().enumerate() {
                let vw = _mm256_set1_ps(s * inv);
                let vp = v_ptr.add(kj * 64);
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vw, _mm256_loadu_ps(vp)));
                y1 = _mm256_add_ps(y1, _mm256_mul_ps(vw, _mm256_loadu_ps(vp.add(8))));
                y2 = _mm256_add_ps(y2, _mm256_mul_ps(vw, _mm256_loadu_ps(vp.add(16))));
                y3 = _mm256_add_ps(y3, _mm256_mul_ps(vw, _mm256_loadu_ps(vp.add(24))));
                y4 = _mm256_add_ps(y4, _mm256_mul_ps(vw, _mm256_loadu_ps(vp.add(32))));
                y5 = _mm256_add_ps(y5, _mm256_mul_ps(vw, _mm256_loadu_ps(vp.add(40))));
                y6 = _mm256_add_ps(y6, _mm256_mul_ps(vw, _mm256_loadu_ps(vp.add(48))));
                y7 = _mm256_add_ps(y7, _mm256_mul_ps(vw, _mm256_loadu_ps(vp.add(56))));
            }
            let yp = y_row.as_mut_ptr();
            _mm256_storeu_ps(yp, y0);
            _mm256_storeu_ps(yp.add(8), y1);
            _mm256_storeu_ps(yp.add(16), y2);
            _mm256_storeu_ps(yp.add(24), y3);
            _mm256_storeu_ps(yp.add(32), y4);
            _mm256_storeu_ps(yp.add(40), y5);
            _mm256_storeu_ps(yp.add(48), y6);
            _mm256_storeu_ps(yp.add(56), y7);
        }
    } else {
        y_row.fill(0.0);
        for (&s, v_row) in scores[..k_limit].iter().zip(v.chunks_exact(d)) {
            // SAFETY: AVX2 enabled on this function; `y_row.len() == v_row.len() == d`.
            unsafe { axpy_row_avx2(y_row, v_row, s * inv) };
        }
    }
    // SAFETY: `tile.out_ptr` owns this single output row of length `d`.
    unsafe { write_tile_out(y_row, out_ptr, out_stride, 1, d) };
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn run_tile_avx2(tile: Tile<'_>, scratch: &mut WorkerScratch<'_>) {
    let (scores, packed, y) = scratch.split_mut();
    if tile.m == 1 {
        // SAFETY: AVX2 enabled; `scores.len() >= tile.k_limit` and `y.len() >= tile.d`.
        unsafe { run_single_query_avx2(tile, scores, y) };
        return;
    }
    let Tile { q, k, v, out_ptr, out_stride, m, d, k_common, k_limit, causal_base, scale } = tile;
    if m == QUERIES {
        // SAFETY: AVX2 enabled; `q.len() == 8 * d` and `packed.len() >= d * 8`.
        unsafe { pack_queries_8_avx2(q, d, packed) };
    } else {
        pack_queries(q, m, d, packed);
    }

    // SAFETY: AVX2 enabled; all slices match `d`, `k_common`, and `k_limit`.
    let mut peak = unsafe { qk_common_avx2(packed, k, scores, k_common, d, scale) };
    if k_common < k_limit {
        // SAFETY: AVX2 enabled; causal diagonal range is `k_common..k_limit`.
        unsafe { qk_diagonal_avx2(packed, &tile, scores, &mut peak) };
    }
    let score_rows = scores[..k_limit * QUERIES].as_chunks_mut::<QUERIES>().0;
    let inv = softmax_tile_scores(score_rows, peak, m, k_common, k_limit, causal_base);
    let y_active = &mut y[..m * d];

    if k_common > 0 {
        // SAFETY: AVX2 enabled; `pv_common_avx2` initializes every element of `y_active` on `kb == 0`.
        unsafe { pv_common_avx2(scores, v, y_active, inv, m, k_common, d) };
    } else {
        y_active.fill(0.0);
    }
    for kj in k_common..k_limit {
        let r_start = kj - causal_base;
        let v_row = &v[kj * d..(kj + 1) * d];
        for r in r_start..m {
            let w = scores[kj * QUERIES + r] * inv[r];
            // SAFETY: AVX2 enabled; `y_row.len() == v_row.len() == d`.
            unsafe { axpy_row_avx2(&mut y_active[r * d..(r + 1) * d], v_row, w) };
        }
    }
    // SAFETY: `tile.out_ptr` owns `m` output rows of length `d` spaced by `out_stride`.
    unsafe { write_tile_out(y_active, out_ptr, out_stride, m, d) };
}
