// Four anchors per thread (`LANES` = 4) or one, for dense detection passes; `kernels/detect.rs` emits the aliases
// `VF`/`VU`/`VI`/`VB`, `ANY`, `LANE`, `SET_LANE` and `HSUM`. The math repeats `detect_common.wgsl`'s scalar `fexp`, `log1p_unit`,
// `sigmoid_f`, and `pow_pos` operation by operation. Tests find the same bits in both widths on Vulkan; WGSL lets a compiler
// round or fuse the two differently, and DX12's differ in the last bits.
fn non_finite_v(x: VF) -> VB { return (bitcast<VU>(x) & VU(0x7f800000u)) == VU(0x7f800000u); }
fn is_nan_v(x: VF) -> VB { return (bitcast<VU>(x) & VU(0x7fffffffu)) > VU(0x7f800000u); }
fn fexp_v(x: VF) -> VF {
    let xc = clamp(x, VF(-104.0), VF(89.0)); let z = fma(xc, VF(1.442695041), VF(12582912.0));
    let n = z - VF(12582912.0); let r = fma(n, VF(2.1219444e-4), fma(n, VF(-0.6933594), xc));
    var p = VF(8.290312e-3); p = fma(p, r, VF(4.1897953e-2)); p = fma(p, r, VF(1.6667636e-1));
    p = fma(p, r, VF(4.999915e-1)); p = fma(p, r, VF(9.999997e-1));
    let y = fma(p, r, VF(1.0)); let ni = bitcast<VI>(z) - VI(0x4b400000); let n1 = ni >> VU(1u); let n2 = ni - n1;
    return (y * bitcast<VF>(VU(n1 + VI(127)) << VU(23u))) * bitcast<VF>(VU(n2 + VI(127)) << VU(23u));
}
fn log1p_unit_v(e: VF) -> VF {
    let z = e / (VF(2.0) + e); let z2 = z * z;
    var s = VF(1.3893566e-1); s = fma(s, z2, VF(1.402164e-1)); s = fma(s, z2, VF(2.0009655e-1)); s = fma(s, z2, VF(3.3333224e-1));
    let u = VF(2.0) * z; return fma(u * z2, s, u);
}
fn pow_pos_v(x: VF, y: f32) -> VF {
    if (y == 0.0) { return VF(1.0); }
    var r: VF; if (y == 2.0) { r = x * x; } else if (y == 1.0) { r = x; } else { r = pow(x, VF(y)); }
    return select(r, VF(0.0), x <= VF(0.0));
}
// Sigmoid of `x`, sigmoid of `-x` (finite `x` only), and softplus of `x`, from one `fexp(-|x|)`.
struct Logit { p: VF, q: VF, sp: VF }
fn logit_v(x: VF) -> Logit {
    let e = fexp_v(-abs(x)); let r = VF(1.0) / (VF(1.0) + e); let er = e * r;
    let p = select(select(er, r, x >= VF(0.0)), VF(0.0), x <= VF(-88.72284));
    let q = select(select(er, r, x <= VF(0.0)), VF(0.0), x >= VF(88.72284));
    return Logit(select(p, x, is_nan_v(x)), q, max(x, VF(0.0)) + log1p_unit_v(e));
}
