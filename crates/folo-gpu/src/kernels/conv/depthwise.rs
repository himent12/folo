//! The direct depthwise kernels: forward and input / weight gradients. Stride-1 windows of up to 49 taps run the
//! row kernels of [`super::dw_rows`]; the generators here take the rest (4-px unrolled forward, stride-2 and generic
//! input gradients, one gradient pixel per thread in the weight gradient).

use std::fmt::Write as _;

use super::dw_rows;
use crate::kernels::{UNARY_FN, WGSL_MAIN_1D, emit_binds};
use crate::pipeline::{Access, KernelDef, Spec};

pub(super) const DW_VX: u32 = 4;

const MAX_LISTED_TAPS: u64 = 1024;
const MAX_LISTED_LINES: u64 = 1 << 16;

fn ld_clamped(name: &str, arr: &str) -> String {
    format!(
        "fn {name}(row: u32, ix: i32, lim: i32) -> f32 {{ return select(0.0, f32({arr}[row + u32(clamp(ix, 0, lim - 1))]), ix >= 0 && ix < lim); }}\n"
    )
}

fn emit_weights(s: &mut String, ind: &str, taps: u32) {
    for t in 0..taps {
        let _ = writeln!(s, "{ind}let w{t} = f32(Wt[wbase + {t}u]);");
    }
}

fn emit_store4(
    s: &mut String,
    arr: &str,
    vec4: bool,
    v_idx: &str,
    (s_base, col, lim): (&str, &str, &str),
    val: impl Fn(usize) -> String,
) {
    if vec4 {
        let _ = writeln!(
            s,
            "  {arr}[{v_idx}] = vec4<T>(vec4<f32>({}, {}, {}, {}));",
            val(0),
            val(1),
            val(2),
            val(3)
        );
    } else {
        let _ = writeln!(s, "  let out = {s_base};\n  {arr}[out] = T({});", val(0));
        for k in 1..4 {
            let _ = writeln!(s, "  if ({col} + {k}u < {lim}) {{ {arr}[out + {k}u] = T({}); }}", val(k));
        }
    }
}

fn gen_depthwise(spec: &Spec) -> String {
    if spec.get_u32("ROWS", 0) > 0 {
        return dw_rows::gen_conv(spec, false);
    }
    let g = |n: &str| spec.get_u32(n, 1);
    let (kw, sw, dh, dw, vec4_out) = (g("KW"), g("SW"), g("DH"), g("DW"), spec.get_bool("VEC4_OUT"));
    // Every tap of an empty plane falls into the padding: none is read or multiplied.
    let kh = if spec.get_bool("EMPTY") { 0 } else { g("KH") };
    let span = (DW_VX - 1) * sw + (kw - 1) * dw + 1;
    let mut taps = String::from(
        "fn taps(acc: ptr<function, array<f32, DW_VX>>, base: u32, wbase: u32, iy0: i32, ix0: i32, h: i32, w: i32) {\n",
    );
    emit_weights(&mut taps, "  ", kh * kw);
    for ky in 0..kh {
        let _ = writeln!(
            taps,
            "  {{ let iy = iy0 + {}; if (iy >= 0 && iy < h) {{ let row = base + u32(iy) * u32(w);",
            ky * dh
        );
        for j in 0..span {
            let _ = writeln!(taps, "    let x{j} = ld(row, ix0 + {j}, w);");
        }
        for v in 0..DW_VX {
            for kx in 0..kw {
                let _ = writeln!(
                    taps,
                    "    (*acc)[{v}] = fma(x{}, w{}, (*acc)[{v}]);",
                    v * sw + kx * dw,
                    ky * kw + kx
                );
            }
        }
        taps.push_str("  } }\n");
    }
    taps.push_str("}\nfn store(acc: ptr<function, array<f32, DW_VX>>, out_b: u32, ox0: u32, ow: u32, b: f32) {\n  let alpha = pf(6u);\n");
    emit_store4(&mut taps, "Y", vec4_out, "out_b / 4u", ("out_b", "ox0", "ow"), |k| {
        format!("unary1(ACT, (*acc)[{k}] + b, alpha)")
    });
    taps.push_str("}\n");
    let body = include_str!("../../shaders/depthwise.wgsl").replace(
        "var<storage, read_write> Y: array<T>;",
        &format!("var<storage, read_write> Y: array<{}>;", if vec4_out { "vec4<T>" } else { "T" }),
    );
    format!("const DW_VX: u32 = {DW_VX}u;\n{UNARY_FN}{taps}{body}")
}

pub(super) static DEPTHWISE: KernelDef = KernelDef::generated(
    "conv2d_depthwise",
    &[Access::Read, Access::Read, Access::Read, Access::ReadWrite],
    gen_depthwise,
);

fn dw_grad_head(gx_ty: &str, with_ld: bool) -> String {
    format!(
        "{}{}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let h = pu(1u); let w = pu(2u); let oh = pu(3u); let ow = pu(4u); let cin = pu(5u);\n",
        emit_binds(&[("G", "T"), ("Wt", "T")], &[("GX", gx_ty)]),
        if with_ld { ld_clamped("ld_g", "G") } else { String::new() }
    )
}

fn gen_depthwise_grad_s2(spec: &Spec) -> String {
    let ((kh, kw), (ph, pw), vec2_out) = (
        (spec.get_u32("KH", 1), spec.get_u32("KW", 1)),
        (spec.get_u32("PH", 0) as i32, spec.get_u32("PW", 0) as i32),
        spec.get_bool("VEC2_OUT"),
    );
    let (mut dys, mut dxs) = (Vec::new(), Vec::new());
    let mut taps_for: [Vec<(i32, i32, u32)>; 4] = Default::default();
    for p in 0..4i32 {
        for ky in 0..kh {
            let ny = (p >> 1) + ph - ky as i32;
            if (ny & 1) != 0 {
                continue;
            }
            for kx in 0..kw {
                let nx = (p & 1) + pw - kx as i32;
                if (nx & 1) != 0 {
                    continue;
                }
                let (dy, dx) = (ny >> 1, nx >> 1);
                dys.push(dy);
                dxs.push(dx);
                taps_for[p as usize].push((dy, dx, ky * kw + kx));
            }
        }
    }
    dys.sort_unstable_by(|a, b| b.cmp(a));
    dys.dedup();
    dxs.sort_unstable();
    dxs.dedup();
    let mut s = dw_grad_head(if vec2_out { "vec2<T>" } else { "T" }, true);
    s.push_str("  let bh = pu(6u); let bw = pu(7u); let bx = i % bw; let t = i / bw; let by = t % bh; let nc = t / bh; let ci = nc % cin; let n = nc / cin;\n  var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;\n");
    for (xi, &dx) in dxs.iter().enumerate() {
        let _ = writeln!(s, "  let ox{xi} = i32(bx) + ({dx}); let vx{xi} = ox{xi} >= 0 && ox{xi} < i32(ow);");
    }
    let _ = writeln!(
        s,
        "  for (var m = 0u; m < MULT; m++) {{\n    let co = ci * MULT + m; let gbase = (n * cin * MULT + co) * oh * ow; let wbase = co * {kh}u * {kw}u;"
    );
    emit_weights(&mut s, "    ", kh * kw);
    for (yi, &dy) in dys.iter().enumerate() {
        let _ = writeln!(
            s,
            "    {{ let oy = i32(by) + ({dy}); if (oy >= 0 && oy < i32(oh)) {{ let row = gbase + u32(oy) * ow;"
        );
        for (xi, &dx) in dxs.iter().enumerate() {
            if taps_for.iter().any(|ts| ts.iter().any(|&(ty, tx, _)| ty == dy && tx == dx)) {
                let _ = writeln!(s, "      let g{yi}_{xi} = ld_g(row, ox{xi}, i32(ow));");
            }
        }
        for (pid, ts) in taps_for.iter().enumerate() {
            for &(_, tx, wt) in ts.iter().filter(|t| t.0 == dy) {
                let xi = dxs.iter().position(|&d| d == tx).expect("present");
                let _ = writeln!(s, "      a{pid} = select(a{pid}, fma(g{yi}_{xi}, w{wt}, a{pid}), vx{xi});");
            }
        }
        s.push_str("    } }\n");
    }
    s.push_str("  }\n  let iy0 = by * 2u; let ix0 = bx * 2u;\n");
    s.push_str(if vec2_out {
        "  let w2 = w / 2u; GX[(nc * h + iy0) * w2 + bx] = vec2<T>(T(a0), T(a1));\n  if (iy0 + 1u < h) { GX[(nc * h + iy0 + 1u) * w2 + bx] = vec2<T>(T(a2), T(a3)); }\n}\n"
    } else {
        "  let r0 = (nc * h + iy0) * w + ix0; GX[r0] = T(a0); if (ix0 + 1u < w) { GX[r0 + 1u] = T(a1); }\n  if (iy0 + 1u < h) { let r1 = r0 + w; GX[r1] = T(a2); if (ix0 + 1u < w) { GX[r1 + 1u] = T(a3); } }\n}\n"
    });
    s
}

fn gen_depthwise_grad(spec: &Spec) -> String {
    let (kh, kw) = (spec.get_u32("KH", 1), spec.get_u32("KW", 1));
    if spec.get_u32("MODE", 0) == 0 {
        if spec.get_u32("ROWS", 0) > 0 {
            return dw_rows::gen_conv(spec, true);
        }
        if spec.get_bool("S2") {
            return gen_depthwise_grad_s2(spec);
        }
        return format!(
            "{}  let ix = i % w; let t = i / w; let iy = t % h; let nc = t / h; let ci = nc % cin; let n = nc / cin; var acc = 0.0;\n\
             \x20 for (var m = 0u; m < MULT; m++) {{\n    let co = ci * MULT + m; let gbase = (n * cin * MULT + co) * oh * ow; let wbase = co * KH * KW;\n\
             \x20   for (var ky = 0u; ky < KH; ky++) {{\n      let th = i32(iy) + PH - i32(ky * DH); if (th < 0) {{ continue; }} let uh = u32(th); if (uh % SH != 0u || uh / SH >= oh) {{ continue; }}\n\
             \x20     for (var kx = 0u; kx < KW; kx++) {{\n        let tw = i32(ix) + PW - i32(kx * DW); if (tw < 0) {{ continue; }} let uw = u32(tw); if (uw % SW != 0u || uw / SW >= ow) {{ continue; }}\n\
             \x20       acc = fma(f32(G[gbase + (uh / SH) * ow + uw / SW]), f32(Wt[wbase + ky * KW + kx]), acc);\n      }}\n    }}\n  }}\n  GX[i] = T(acc);\n}}\n",
            dw_grad_head("T", false)
        );
    }

    let (rows, sg, taps) = (spec.get_u32("ROWS", 0) > 0, spec.is_subgroups(), kh * kw);
    let red_decl = if sg {
        format!("var<workgroup> red: array<f32, {}>;", taps.max(1) * 8)
    } else {
        "var<workgroup> red: array<vec4<f32>, 256>;".into()
    };
    let extra = if sg {
        ", @builtin(subgroup_invocation_id) s_lane: u32, @builtin(subgroup_id) sg_id: u32"
    } else {
        ""
    };
    let elem = if rows && spec.get_bool("VEC4") { "vec4<T>" } else { "T" };
    let mut s = format!(
        "{}{red_decl}\n\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         \x20 let g = wid.y * nwg.x + wid.x; let cout = pu(0u); let chunks = pu(1u); let co = g / chunks; let sidx = g % chunks; let valid = co < cout;\n\
         \x20 let ps = pu(2u); let np = pu(3u); let per_image = pu(4u); let per_row = pu(5u); let h = pu(6u); let w = pu(7u);\n",
        emit_binds(&[("G", elem), ("X", elem)], &[("OUT", "f32")]),
    );
    for t in 0..taps {
        let _ = writeln!(s, "  var acc{t} = 0.0;");
    }
    s.push_str(
        "  let p0 = sidx * ps;\n  if (valid && p0 < np) {\n\
         \x20   let rem = min(ps, np - p0); let n_iter = rem / 256u + select(0u, 1u, (rem % 256u) != 0u); let cin = cout / MULT; let ci = co / MULT;\n\
         \x20   for (var it = 0u; it < n_iter; it += 1u) {\n      let off = it * 256u + lid;\n      if (off < rem) {\n\
         \x20       let p = p0 + off; let n = p / per_image; let r = p % per_image; let py = r / per_row; let px = r % per_row;\n",
    );
    if rows {
        dw_rows::push_weight_grad_block(&mut s, spec, "        ");
    } else {
        s.push_str(
            "        let base = (n * cin + ci) * h * w; let gv = f32(G[(n * cout + co) * per_image + r]);\n\
             \x20       let iy0 = i32(py * SH) - PH; let ix0 = i32(px * SW) - PW;\n",
        );
        for ky in 0..kh {
            let _ = writeln!(
                s,
                "        {{ let iy = iy0 + i32({ky}u * DH); if (iy >= 0 && iy < i32(h)) {{ let row = base + u32(iy) * w;"
            );
            for kx in 0..kw {
                let t = ky * kw + kx;
                let _ = writeln!(
                    s,
                    "          {{ let ix = ix0 + i32({kx}u * DW); if (ix >= 0 && ix < i32(w)) {{ acc{t} = fma(gv, f32(X[row + u32(ix)]), acc{t}); }} }}"
                );
            }
            s.push_str("        } }\n");
        }
    }
    s.push_str("      }\n    }\n  }\n");
    if sg {
        s.push_str("  let sg = min(sg_id, 7u);\n");
        for t in 0..taps {
            let _ = writeln!(
                s,
                "  let sg{t} = subgroupAdd(acc{t}); if (s_lane == 0u) {{ red[{}u + sg] = sg{t}; }}",
                t * 8
            );
        }
        let _ = writeln!(
            s,
            "  workgroupBarrier();\n  if (lid < {taps}u && valid) {{ let off = lid * 8u; OUT[(sidx * cout + co) * {taps}u + lid] = ((red[off] + red[off + 1u]) + (red[off + 2u] + red[off + 3u])) + ((red[off + 4u] + red[off + 5u]) + (red[off + 6u] + red[off + 7u])); }}"
        );
    } else {
        for t0 in (0..taps).step_by(4) {
            let l = |k| if t0 + k < taps { format!("acc{}", t0 + k) } else { "0.0".into() };
            let _ = writeln!(
                s,
                "  red[lid] = vec4<f32>({}, {}, {}, {});\n{}  if (lid == 0u && valid) {{ let sum = red[0];",
                l(0),
                l(1),
                l(2),
                l(3),
                crate::kernels::wgsl_tree256_sum("red"),
            );
            for (k, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                let t = t0 + k as u32;
                if t < taps {
                    let _ = writeln!(s, "    OUT[(sidx * cout + co) * {taps}u + {t}u] = sum.{comp};");
                }
            }
            s.push_str(if t0 + 4 < taps { "  }\n  workgroupBarrier();\n" } else { "  }\n" });
        }
    }
    s.push_str("}\n");
    s
}

fn stride_dil(spec: &Spec, def_s: u32) -> [u32; 4] {
    [spec.get_u32("SH", def_s), spec.get_u32("SW", def_s), spec.get_u32("DH", 1), spec.get_u32("DW", 1)]
}

pub(super) fn forward_fits(spec: &Spec) -> bool {
    let g = |n: &str| u64::from(spec.get_u32(n, 1));
    let (kh, kw, sh, sw, dh, dw) = (g("KH"), g("KW"), g("SH"), g("SW"), g("DH"), g("DW"));
    if [kh, kw, sh, sw, dh, dw].contains(&0) {
        return false;
    }
    if spec.get_u32("ROWS", 0) > 0 {
        return dw_rows::fits(spec);
    }
    let span = (u64::from(DW_VX) - 1) * sw + (kw - 1) * dw + 1;
    kh * kw <= MAX_LISTED_TAPS && kh * (span + u64::from(DW_VX) * kw) <= MAX_LISTED_LINES
}

pub(super) fn grad_fits(spec: &Spec, max_taps: usize) -> bool {
    let taps = u64::from(spec.get_u32("KH", 1)) * u64::from(spec.get_u32("KW", 1));
    let in_range = (1..=max_taps as u64).contains(&taps);
    match spec.get_u32("MODE", 0) {
        0 | 1 if spec.get_u32("ROWS", 0) > 0 => dw_rows::fits(spec),
        0 if spec.get_bool("S2") => in_range && stride_dil(spec, 2) == [2, 2, 1, 1],
        0 => true,
        1 => in_range,
        _ => false,
    }
}

pub(super) static DEPTHWISE_GRAD: KernelDef = KernelDef::generated(
    "conv2d_depthwise_grad",
    &[Access::Read, Access::Read, Access::ReadWrite],
    gen_depthwise_grad,
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::pooling::Window2d;

    #[test]
    fn depthwise_dw_portable_emits_no_subgroup_tokens() {
        let spec = Window2d::square(3, 1, 1).spec().u32("MULT", 1).u32("MODE", 1);
        crate::pipeline::portable_wgsl(&DEPTHWISE_GRAD, spec.clone());
        crate::pipeline::portable_wgsl(&DEPTHWISE_GRAD, spec.u32("ROWS", 4).bool("VEC4", true));
    }
}
