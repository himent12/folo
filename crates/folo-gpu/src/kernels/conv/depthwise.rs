//! WGSL generators of the direct depthwise kernels: forward (16×16 tiled or 4-px unrolled) and input / weight
//! gradients.

use std::fmt::Write as _;

use crate::kernels::UNARY_FN;
use crate::pipeline::{Access, KernelDef, Source, Spec};

pub(super) const DW_VX: u32 = 4;
pub(super) const DW_TILE_H: u32 = 16;
pub(super) const DW_TILE_W: u32 = 16;
pub(super) const DW_TILED_MIN_K: u32 = 2;
pub(super) const DW_TILED_MAX_K: u32 = 7;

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

fn emit_vx_fmas(s: &mut String, ind: &str, ky: u32, kw: u32, (val, mask): (&str, &str), rev: bool) {
    for v in 0..DW_VX {
        for kx in 0..kw {
            let j = if rev { v + kw - 1 - kx } else { v + kx };
            let _ = writeln!(
                s,
                "{ind}acc{v} = select(acc{v}, fma({val}{j}, w{}, acc{v}), {mask}{j});",
                ky * kw + kx
            );
        }
    }
}

fn emit_store4(
    s: &mut String,
    arr: &str,
    vec4: bool,
    v_idx: &str,
    (s_base, col, lim): (&str, &str, &str),
    vals: [&str; 4],
) {
    if vec4 {
        let _ = writeln!(
            s,
            "  {arr}[{v_idx}] = vec4<T>(vec4<f32>({}, {}, {}, {}));",
            vals[0], vals[1], vals[2], vals[3]
        );
    } else {
        let _ = writeln!(s, "  let out = {s_base};\n  {arr}[out] = T({});", vals[0]);
        for (k, v) in vals.iter().enumerate().skip(1) {
            let _ = writeln!(s, "  if ({col} + {k}u < {lim}) {{ {arr}[out + {k}u] = T({v}); }}");
        }
    }
}

/// Shared 16×16 shared-memory tiled depthwise generator for forward (`grad = false`) and input gradient (`grad = true`).
fn gen_dw_tiled(spec: &Spec, grad: bool) -> String {
    let (kh, kw, vec4_out) = (spec.get_u32("KH", 1), spec.get_u32("KW", 1), spec.get_bool("VEC4_OUT"));
    let (sh_h, sh_w) = (DW_TILE_H + kh - 1, DW_TILE_W + kw - 1);
    let sh_stride = if sh_w.is_multiple_of(4) { sh_w + 1 } else { sh_w };
    let (sh_elems, sh_total, span, out_ty) =
        (sh_h * sh_w, sh_h * sh_stride, DW_VX + kw - 1, if vec4_out { "vec4<T>" } else { "T" });
    let mut s = if grad {
        format!(
            "@group(0) @binding(1) var<storage, read> G: array<T>;\n@group(0) @binding(2) var<storage, read> Wt: array<T>;\n@group(0) @binding(3) var<storage, read_write> GX: array<{out_ty}>;\n"
        )
    } else {
        format!(
            "{UNARY_FN}@group(0) @binding(1) var<storage, read> X: array<T>;\n@group(0) @binding(2) var<storage, read> Wt: array<T>;\n@group(0) @binding(3) var<storage, read> BIAS: array<T>;\n@group(0) @binding(4) var<storage, read_write> Y: array<{out_ty}>;\n"
        )
    };
    let (tx_u, ty_u) = if grad { (6, 7) } else { (7, 8) };
    let _ = writeln!(
        s,
        "var<workgroup> sh: array<f32, {sh_total}>;\n@compute @workgroup_size(4, 16)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) tid: vec3<u32>) {{\n\
         \x20 let lid = tid.y * 4u + tid.x; let g = wid.y * nwg.x + wid.x; let valid_tile = g < pu(0u);\n\
         \x20 let tiles_x = pu({tx_u}u); let tiles_y = pu({ty_u}u); let tx_tile = g % tiles_x; let t = g / tiles_x; let ty_tile = t % tiles_y; let nc = t / tiles_y;\n\
         \x20 let tile_x = tx_tile * {DW_TILE_W}u; let tile_y = ty_tile * {DW_TILE_H}u; let out_y = tile_y + tid.y; let out_x0 = tile_x + tid.x * 4u;\n\
         \x20 var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;"
    );
    let (src_arr, sh_h_lim, sh_w_lim, out_h, out_w, ind, h_ind) = if grad {
        s.push_str(
            "  let h = pu(1u); let w = pu(2u); let oh = i32(pu(3u)); let ow = i32(pu(4u)); let cin = pu(5u); let ci = nc % cin; let n = nc / cin;\n\
             \x20 let hy0 = i32(tile_y) + PH - i32(KH - 1u); let hx0 = i32(tile_x) + PW - i32(KW - 1u); let x_base = i32(out_x0) + PW - i32(KW - 1u);\n\
             \x20 for (var m = 0u; m < MULT; m++) {\n    let co = ci * MULT + m; let base = (n * cin * MULT + co) * u32(oh) * u32(ow);\n",
        );
        ("G", "oh", "ow", "h", "w", "      ", "    ")
    } else {
        s.push_str(
            "  let h = i32(pu(1u)); let w = i32(pu(2u)); let oh = pu(3u); let ow = pu(4u); let cout = pu(5u); let co = nc % cout; let n = nc / cout;\n\
             \x20 let base = (n * (cout / MULT) + co / MULT) * u32(h) * u32(w); let hy0 = i32(tile_y) - PH; let hx0 = i32(tile_x) - PW; let x_base = i32(out_x0) - PW;\n",
        );
        ("X", "h", "w", "oh", "ow", "  ", "  ")
    };
    let _ = writeln!(
        s,
        "{h_ind}for (var idx = lid; idx < {sh_elems}u; idx += 64u) {{\n\
         {h_ind}  let sy = idx / {sh_w}u; let sx = idx - sy * {sh_w}u; let hy = hy0 + i32(sy); let hx = hx0 + i32(sx); var v = 0.0;\n\
         {h_ind}  if (valid_tile && hy >= 0 && hy < {sh_h_lim} && hx >= 0 && hx < {sh_w_lim}) {{ v = f32({src_arr}[base + u32(hy) * u32({sh_w_lim}) + u32(hx)]); }}\n\
         {h_ind}  sh[sy * {sh_stride}u + sx] = v;\n{h_ind}}}\n{h_ind}workgroupBarrier();"
    );
    s.push_str(if grad {
        "    if (valid_tile && out_y < h && out_x0 < w) {\n"
    } else {
        "  if (!valid_tile || out_y >= oh || out_x0 >= ow) { return; }\n"
    });
    let _ = writeln!(s, "{ind}let wbase = co * {kh}u * {kw}u; let sx0 = tid.x * 4u;");
    emit_weights(&mut s, ind, kh * kw);
    for j in 0..span {
        let _ = writeln!(s, "{ind}let vx{j} = x_base + {j} >= 0 && x_base + {j} < {sh_w_lim};");
    }
    for ky in 0..kh {
        let (sy_off, y_expr) = if grad {
            (kh - 1 - ky, format!("i32(out_y) + PH - {ky}"))
        } else {
            (ky, format!("i32(out_y) - PH + {ky}"))
        };
        let _ = writeln!(
            s,
            "{ind}{{ let hy = {y_expr}; if (hy >= 0 && hy < {sh_h_lim}) {{ let row_off = (tid.y + {sy_off}u) * {sh_stride}u + sx0;"
        );
        for j in 0..span {
            let _ = writeln!(s, "{ind}  let x{j} = sh[row_off + {j}u];");
        }
        emit_vx_fmas(&mut s, &format!("{ind}  "), ky, kw, ("x", "vx"), grad);
        let _ = writeln!(s, "{ind}}} }}");
    }
    let v_idx = format!("(nc * {out_h} + out_y) * ({out_w} / 4u) + (out_x0 / 4u)");
    let s_base = format!("(nc * {out_h} + out_y) * {out_w} + out_x0");
    if grad {
        s.push_str("    }\n    if (m + 1u < MULT) { workgroupBarrier(); }\n  }\n  if (!valid_tile || out_y >= h || out_x0 >= w) { return; }\n");
        emit_store4(
            &mut s,
            "GX",
            vec4_out,
            &v_idx,
            (&s_base, "out_x0", out_w),
            ["acc0", "acc1", "acc2", "acc3"],
        );
    } else {
        s.push_str("  var b = 0.0; if (HAS_BIAS) { b = f32(BIAS[co]); } let alpha = pf(6u);\n");
        emit_store4(
            &mut s,
            "Y",
            vec4_out,
            &v_idx,
            (&s_base, "out_x0", out_w),
            [
                "unary1(ACT, acc0 + b, alpha)",
                "unary1(ACT, acc1 + b, alpha)",
                "unary1(ACT, acc2 + b, alpha)",
                "unary1(ACT, acc3 + b, alpha)",
            ],
        );
    }
    s.push_str("}\n");
    s
}

fn gen_depthwise(spec: &Spec) -> String {
    if spec.get_bool("TILED") {
        return gen_dw_tiled(spec, false);
    }
    let g = |n: &str| spec.get_u32(n, 1);
    let (kh, kw, sw, dh, dw, vec4_out) =
        (g("KH"), g("KW"), g("SW"), g("DH"), g("DW"), spec.get_bool("VEC4_OUT"));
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
    taps.push_str("}\nfn store(acc: ptr<function, array<f32, DW_VX>>, out: u32, ox0: u32, ow: u32, b: f32) {\n  let alpha = pf(6u);\n");
    if vec4_out {
        taps.push_str("  Y[out / 4u] = vec4<T>(vec4<f32>(unary1(ACT, (*acc)[0] + b, alpha), unary1(ACT, (*acc)[1] + b, alpha), unary1(ACT, (*acc)[2] + b, alpha), unary1(ACT, (*acc)[3] + b, alpha)));\n}\n");
    } else {
        for v in 0..DW_VX {
            let _ = writeln!(
                taps,
                "  if (ox0 + {v}u < ow) {{ Y[out + {v}u] = T(unary1(ACT, (*acc)[{v}] + b, alpha)); }}"
            );
        }
        taps.push_str("}\n");
    }
    let body = include_str!("../../shaders/depthwise.wgsl").replace(
        "var<storage, read_write> Y: array<T>;",
        &format!("var<storage, read_write> Y: array<{}>;", if vec4_out { "vec4<T>" } else { "T" }),
    );
    format!("const DW_VX: u32 = {DW_VX}u;\n{UNARY_FN}{taps}{body}")
}

pub(super) static DEPTHWISE: KernelDef = KernelDef {
    name: "conv2d_depthwise",
    storage: &[Access::Read, Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_depthwise),
};

fn dw_grad_head(gx_ty: &str, with_ld: bool) -> String {
    format!(
        "@group(0) @binding(1) var<storage, read> G: array<T>;\n@group(0) @binding(2) var<storage, read> Wt: array<T>;\n\
         @group(0) @binding(3) var<storage, read_write> GX: array<{gx_ty}>;\n{}\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let h = pu(1u); let w = pu(2u); let oh = pu(3u); let ow = pu(4u); let cin = pu(5u);\n",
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
        if spec.get_bool("TILED") {
            return gen_dw_tiled(spec, true);
        }
        if spec.get_bool("S2") {
            return gen_depthwise_grad_s2(spec);
        }
        if spec.get_bool("VX4") {
            let (vec4_out, span) = (spec.get_bool("VEC4_OUT"), DW_VX + kw.saturating_sub(1));
            let mut s = dw_grad_head(if vec4_out { "vec4<T>" } else { "T" }, true);
            s.push_str(
                "  let qw = pu(6u); let q = i % qw; let t = i / qw; let iy = t % h; let nc = t / h; let ci = nc % cin; let n = nc / cin;\n\
                 \x20 let ix0 = q * 4u; let ox_base = i32(ix0) + PW - i32(KW - 1u); var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;\n\
                 \x20 for (var m = 0u; m < MULT; m++) {\n    let co = ci * MULT + m; let gbase = (n * cin * MULT + co) * oh * ow; let wbase = co * KH * KW;\n",
            );
            emit_weights(&mut s, "    ", kh * kw);
            for ky in 0..kh {
                let _ = writeln!(
                    s,
                    "    {{ let oy = i32(iy) + PH - {ky}; if (oy >= 0 && oy < i32(oh)) {{ let row = gbase + u32(oy) * ow;"
                );
                for j in 0..span {
                    let _ = writeln!(
                        s,
                        "      let ox{j} = ox_base + {j}; let vg{j} = ox{j} >= 0 && ox{j} < i32(ow); let g{j} = ld_g(row, ox{j}, i32(ow));"
                    );
                }
                emit_vx_fmas(&mut s, "      ", ky, kw, ("g", "vg"), true);
                s.push_str("    } }\n");
            }
            s.push_str("  }\n");
            emit_store4(
                &mut s,
                "GX",
                vec4_out,
                "i",
                ("(nc * h + iy) * w + ix0", "ix0", "w"),
                ["acc0", "acc1", "acc2", "acc3"],
            );
            s.push_str("}\n");
            return s;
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

    let (vec4, sg, taps) = (spec.get_bool("VEC4"), spec.is_subgroups(), kh * kw);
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
    let mut s = format!(
        "@group(0) @binding(1) var<storage, read> G: array<{}>;\n@group(0) @binding(2) var<storage, read> X: array<T>;\n\
         @group(0) @binding(3) var<storage, read_write> OUT: array<f32>;\n{red_decl}\n{}\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32{extra}) {{\n\
         \x20 let g = wid.y * nwg.x + wid.x; let cout = pu(0u); let chunks = pu(1u); let co = g / chunks; let sidx = g % chunks; let valid = co < cout;\n\
         \x20 let ps = pu(2u); let np = pu(3u); let ohow = pu(4u); let ow = pu(5u); let h = pu(6u); let w = pu(7u);\n",
        if vec4 { "vec4<T>" } else { "T" },
        if vec4 { ld_clamped("ld_x", "X") } else { String::new() }
    );
    for t in 0..taps {
        let _ = writeln!(s, "  var acc{t} = 0.0;");
    }
    let (dh, dw) = (i64::from(spec.get_u32("DH", 1)), i64::from(spec.get_u32("DW", 1)));
    let _ = writeln!(
        s,
        "  let p0 = sidx * ps;\n  if (valid && p0 < np) {{\n\
         \x20   let rem = min(ps, np - p0); let n_iter = rem / 256u + select(0u, 1u, (rem % 256u) != 0u); let cin = cout / MULT; let ci = co / MULT;\n\
         \x20   for (var it = 0u; it < n_iter; it += 1u) {{\n      let off = it * 256u + lid;\n      if (off < rem) {{\n\
         \x20       let p = p0 + off; let n = p / ohow; let r = p % ohow; let base = (n * cin + ci) * h * w;\n\
         \x20       let gv = {}(G[(n * cout + co) * ohow + r]); let iy0 = i32((r / ow) * SH) - PH; let ix0 = i32((r % ow) * {}) - PW;",
        if vec4 { "vec4<f32>" } else { "f32" },
        if vec4 { "4u" } else { "SW" }
    );
    for ky in 0..kh {
        let _ = writeln!(
            s,
            "        {{ let iy = iy0 + {}; if (iy >= 0 && iy < i32(h)) {{ let row = base + u32(iy) * w;",
            ky as i64 * dh
        );
        if vec4 {
            for j in 0..3 + kw {
                let _ = writeln!(
                    s,
                    "          let ix{j} = ix0 + {j}; let vx{j} = ix{j} >= 0 && ix{j} < i32(w); let x{j} = ld_x(row, ix{j}, i32(w));"
                );
            }
            for kx in 0..kw {
                for (c, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                    let _ = writeln!(
                        s,
                        "          acc{0} = select(acc{0}, fma(gv.{comp}, x{1}, acc{0}), vx{1});",
                        ky * kw + kx,
                        kx + c as u32
                    );
                }
            }
        } else {
            for kx in 0..kw {
                let _ = writeln!(
                    s,
                    "          {{ let ix = ix0 + {}; if (ix >= 0 && ix < i32(w)) {{ acc{} = fma(gv, f32(X[row + u32(ix)]), acc{}); }} }}",
                    kx as i64 * dw,
                    ky * kw + kx,
                    ky * kw + kx
                );
            }
        }
        s.push_str("        } }\n");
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
                "  red[lid] = vec4<f32>({}, {}, {}, {}); workgroupBarrier();\n  for (var s = 128u; s > 0u; s >>= 1u) {{ if (lid < s) {{ red[lid] += red[lid + s]; }} workgroupBarrier(); }}\n  if (lid == 0u && valid) {{ let sum = red[0];",
                l(0),
                l(1),
                l(2),
                l(3)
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

fn tiled_k_fits(spec: &Spec) -> bool {
    let ok = |k| (DW_TILED_MIN_K..=DW_TILED_MAX_K).contains(&k);
    ok(spec.get_u32("KH", 1))
        && ok(spec.get_u32("KW", 1))
        && [spec.get_u32("SH", 1), spec.get_u32("SW", 1), spec.get_u32("DH", 1), spec.get_u32("DW", 1)]
            == [1; 4]
}

pub(super) fn forward_fits(spec: &Spec) -> bool {
    let g = |n: &str| u64::from(spec.get_u32(n, 1));
    let (kh, kw, sh, sw, dh, dw) = (g("KH"), g("KW"), g("SH"), g("SW"), g("DH"), g("DW"));
    if [kh, kw, sh, sw, dh, dw].contains(&0) {
        return false;
    }
    if spec.get_bool("TILED") {
        return tiled_k_fits(spec);
    }
    let span = (u64::from(DW_VX) - 1) * sw + (kw - 1) * dw + 1;
    kh * kw <= MAX_LISTED_TAPS && kh * (span + u64::from(DW_VX) * kw) <= MAX_LISTED_LINES
}

pub(super) fn grad_fits(spec: &Spec, max_taps: usize) -> bool {
    let taps = u64::from(spec.get_u32("KH", 1)) * u64::from(spec.get_u32("KW", 1));
    let in_range = (1..=max_taps as u64).contains(&taps);
    match spec.get_u32("MODE", 0) {
        0 if spec.get_bool("TILED") => tiled_k_fits(spec),
        0 if spec.get_bool("S2") => {
            in_range
                && [
                    spec.get_u32("SH", 2),
                    spec.get_u32("SW", 2),
                    spec.get_u32("DH", 1),
                    spec.get_u32("DW", 1),
                ] == [2, 2, 1, 1]
        }
        0 => !spec.get_bool("VX4") || in_range,
        1 => in_range,
        _ => false,
    }
}

pub(super) static DEPTHWISE_GRAD: KernelDef = KernelDef {
    name: "conv2d_depthwise_grad",
    storage: &[Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_depthwise_grad),
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depthwise_dw_portable_emits_no_subgroup_tokens() {
        let spec = Spec::new().u32("KH", 3).u32("KW", 3).u32("MODE", 1).bool("VEC4", true).subgroups(false);
        let wgsl = crate::pipeline::render(&DEPTHWISE_GRAD, &spec);
        assert!(!wgsl.contains("subgroup"), "portable depthwise dW emitted subgroup token:\n{wgsl}");
    }
}
