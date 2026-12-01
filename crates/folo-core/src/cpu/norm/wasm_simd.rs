//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) `layer_norm` and `rms_norm` forward and backward kernels,
//! bitwise identical to their scalar twins in `norm/mod.rs` on all non-NaN inputs.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::{BwdCoeffs, BwdOuts, BwdPtrs, dispatch_bwd_write_bools, finish_bwd_sums16};

unsafe fn norm_apply_wasm_k<const LN: bool, const W: bool, const B: bool>(
    x: *const f32,
    y: *mut f32,
    w: *const f32,
    b: *const f32,
    n: usize,
    m: f32,
    r: f32,
) -> usize {
    let (vm, vr, mut i) = (f32x4_splat(m), f32x4_splat(r), 0usize);
    // SAFETY: caller asserted slice lengths >= n; loops check `i + 8 <= n` / `i + 4 <= n`.
    unsafe {
        macro_rules! step {
            ($off:expr) => {{
                let xv = v128_load(x.add($off) as *const v128);
                let nh = if LN { f32x4_mul(f32x4_sub(xv, vm), vr) } else { f32x4_mul(xv, vr) };
                let out = match (W, B) {
                    (true, true) => f32x4_add(
                        f32x4_mul(nh, v128_load(w.add($off) as *const v128)),
                        v128_load(b.add($off) as *const v128),
                    ),
                    (true, false) => f32x4_mul(nh, v128_load(w.add($off) as *const v128)),
                    (false, true) => f32x4_add(nh, v128_load(b.add($off) as *const v128)),
                    (false, false) => nh,
                };
                v128_store(y.add($off) as *mut v128, out);
            }};
        }
        while i + 8 <= n {
            step!(i);
            step!(i + 4);
            i += 8;
        }
        if i + 4 <= n {
            step!(i);
            i += 4;
        }
    }
    i
}

pub(super) fn norm_apply_wasm<const LN: bool>(
    x: &[f32],
    y: &mut [f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    m: f32,
    r: f32,
) -> usize {
    let n = x.len();
    assert!(y.len() == n && w.is_none_or(|s| s.len() == n) && b.is_none_or(|s| s.len() == n));
    let (xp, yp) = (x.as_ptr(), y.as_mut_ptr());
    let (wp, bp) = (w.map_or(std::ptr::null(), <[f32]>::as_ptr), b.map_or(std::ptr::null(), <[f32]>::as_ptr));
    // SAFETY: lengths asserted above.
    unsafe {
        match (w.is_some(), b.is_some()) {
            (true, true) => norm_apply_wasm_k::<LN, true, true>(xp, yp, wp, bp, n, m, r),
            (true, false) => norm_apply_wasm_k::<LN, true, false>(xp, yp, wp, bp, n, m, r),
            (false, true) => norm_apply_wasm_k::<LN, false, true>(xp, yp, wp, bp, n, m, r),
            (false, false) => norm_apply_wasm_k::<LN, false, false>(xp, yp, wp, bp, n, m, r),
        }
    }
}

fn norm_bwd_sums_wasm_k<const LN: bool, const W: bool>(
    x: &[f32],
    g: &[f32],
    w: &[f32],
    m: f32,
    r: f32,
) -> (f32, f32, f32) {
    let (mut a, mut i) = ([[0.0f32; 16]; 3], 0usize);
    let (vm, vr, z) = (f32x4_splat(m), f32x4_splat(r), f32x4_splat(0.0));
    let (mut s1, mut s2, mut s3) = ([z; 4], [z; 4], [z; 4]);
    // SAFETY: caller asserted lengths >= x.len(), loops check `i + 16 <= n`, `a` holds `[f32; 16]` rows.
    unsafe {
        while i + 16 <= x.len() {
            for k in 0..4 {
                let off = i + k * 4;
                let xv = v128_load(x.as_ptr().add(off) as *const v128);
                let xh = if LN { f32x4_mul(f32x4_sub(xv, vm), vr) } else { f32x4_mul(xv, vr) };
                let gv = v128_load(g.as_ptr().add(off) as *const v128);
                let gw = if W { f32x4_mul(gv, v128_load(w.as_ptr().add(off) as *const v128)) } else { gv };
                if LN {
                    s1[k] = f32x4_add(s1[k], gw);
                    s3[k] = f32x4_add(s3[k], xh);
                }
                s2[k] = f32x4_add(s2[k], f32x4_mul(gw, xh));
            }
            i += 16;
        }
        for k in 0..4 {
            if LN {
                v128_store(a[0].as_mut_ptr().add(k * 4) as *mut v128, s1[k]);
                v128_store(a[2].as_mut_ptr().add(k * 4) as *mut v128, s3[k]);
            }
            v128_store(a[1].as_mut_ptr().add(k * 4) as *mut v128, s2[k]);
        }
    }
    finish_bwd_sums16::<LN, W>(a, &x[i..], &g[i..], if W { &w[i..] } else { &[] }, m, r)
}

pub(super) fn norm_bwd_sums_wasm<const LN: bool>(
    x: &[f32],
    g: &[f32],
    w: Option<&[f32]>,
    m: f32,
    r: f32,
) -> (f32, f32, f32) {
    assert!(g.len() == x.len() && w.is_none_or(|s| s.len() == x.len()));
    match w {
        Some(w) => norm_bwd_sums_wasm_k::<LN, true>(x, g, w, m, r),
        None => norm_bwd_sums_wasm_k::<LN, false>(x, g, &[], m, r),
    }
}

unsafe fn norm_bwd_write_wasm_k<const LN: bool, const W: bool, const DW: bool, const DB: bool>(
    p: BwdPtrs,
    n: usize,
    c: BwdCoeffs,
) -> usize {
    let (vm, vr, vc1, vc2) = (f32x4_splat(c.mean), f32x4_splat(c.rstd), f32x4_splat(c.c1), f32x4_splat(c.c2));
    let mut i = 0usize;
    // SAFETY: caller guarantees valid non-aliasing pointers of length `n`.
    unsafe {
        while i + 4 <= n {
            let xv = v128_load(p.x.add(i) as *const v128);
            let xh = if LN { f32x4_mul(f32x4_sub(xv, vm), vr) } else { f32x4_mul(xv, vr) };
            let gv = v128_load(p.g.add(i) as *const v128);
            let gw = if W { f32x4_mul(gv, v128_load(p.w.add(i) as *const v128)) } else { gv };
            let adj = if LN { f32x4_add(vc1, f32x4_mul(xh, vc2)) } else { f32x4_mul(xh, vc2) };
            v128_store(p.dx.add(i) as *mut v128, f32x4_mul(vr, f32x4_sub(gw, adj)));
            if DW {
                let dp = p.dw.add(i) as *mut v128;
                v128_store(dp, f32x4_add(v128_load(dp as *const v128), f32x4_mul(gv, xh)));
            }
            if LN && DB {
                let bp = p.db.add(i) as *mut v128;
                v128_store(bp, f32x4_add(v128_load(bp as *const v128), gv));
            }
            i += 4;
        }
    }
    i
}

pub(super) fn norm_bwd_write_wasm<const LN: bool>(
    x: &[f32],
    g: &[f32],
    w: Option<&[f32]>,
    out: &mut BwdOuts<'_>,
    c: BwdCoeffs,
) -> usize {
    let n = x.len();
    assert!(
        g.len() == n
            && out.dx.len() == n
            && w.is_none_or(|s| s.len() == n)
            && out.dw.as_ref().is_none_or(|s| s.len() == n)
            && out.db.as_ref().is_none_or(|s| s.len() == n)
    );
    let (has_w, has_dw, has_db) = (w.is_some(), out.dw.is_some(), LN && out.db.is_some());
    let ptrs = BwdPtrs::new(x, g, w, out);
    // SAFETY: lengths asserted above and mutable slices are disjoint.
    unsafe { dispatch_bwd_write_bools!(has_w, has_dw, has_db, norm_bwd_write_wasm_k, LN, ptrs, n, c) }
}
