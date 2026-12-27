//! Stride-1 shared-memory tiled and whole-plane `vec4` backward shaders for [`super::max_pool2d_backward`]
//! (forward tiled/vec4 index shaders live in [`crate::kernels::pooling`]).

use std::fmt::Write as _;

use crate::kernels::emit_binds;
use crate::kernels::pooling::maxpool_fits;
use crate::pipeline::{Spec, SpecVal};

const UNPACK_BW_V4: &str = "let g4 = vec4<f32>(X[o4]); let p01 = IDX[2u * o4]; let p23 = IDX[2u * o4 + 1u]; \
    sh_g[s] = g4.x; sh_g[s + 1u] = g4.y; sh_g[s + 2u] = g4.z; sh_g[s + 3u] = g4.w; \
    sh_idx[s] = p01.x; sh_idx[s + 1u] = p01.z; sh_idx[s + 2u] = p23.x; sh_idx[s + 3u] = p23.z;";

fn emit_bw_dx_loop(kw: u32, idx_expr: &str, check_bounds: bool) -> String {
    let pw = kw / 2;
    let mut s = String::new();
    for dx in 0..kw + 3 {
        if check_bounds {
            let _ = write!(
                s,
                "      {{ let ox = i32(x0) + {dx} - {pw}; if (ox >= 0 && ox < i32(w)) {{ let pos = {idx_expr}; "
            );
        } else {
            let _ = write!(s, "      {{ let pos = {idx_expr} + {dx}u; ");
        }
        s.push_str("let id = sh_idx[pos]; let gv = sh_g[pos]; ");
        for c in 0..4u32 {
            if dx >= c && dx < c + kw {
                let _ = write!(s, "if (id == own0 + {c}u) {{ a{c} += gv; }} ");
            }
        }
        s.push_str(if check_bounds { "} }\n" } else { "}\n" });
    }
    s
}

/// Whole-plane `vec4` stride-1 same-padded `max_pool2d_backward`.
pub(super) fn gen_pool_bw_idx_plane_vec4(kh: u32, kw: u32, cap: u32) -> String {
    let (ph, wg, cap_sc) = (kh / 2, if cap > 256 { 256u32 } else { 128u32 }, cap * 4);
    format!(
        "{}var<workgroup> sh_idx: array<u32, {cap_sc}u>; var<workgroup> sh_g: array<f32, {cap_sc}u>;\n\
         @compute @workgroup_size({wg}) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let p = wid.y * nwg.x + wid.x; let valid = p < pu(0u); let h = pu(1u); let w4 = pu(2u); let hw4 = pu(3u); let w = w4 << 2u; let base4 = p * hw4;\n\
         \x20 if (valid) {{ for (var u = lid; u < hw4; u += {wg}u) {{ let o4 = base4 + u; let s = u << 2u; {UNPACK_BW_V4} }} }}\n\
         \x20 workgroupBarrier(); if (!valid) {{ return; }}\n\
         \x20 for (var u = lid; u < hw4; u += {wg}u) {{\n\
         \x20   let y = u / w4; let x0 = (u - y * w4) << 2u; let own0 = u << 2u; var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;\n\
         \x20   for (var dy = 0u; dy < {kh}u; dy++) {{ let oy = i32(y) + i32(dy) - {ph}; if (oy >= 0 && oy < i32(h)) {{ let row = u32(oy) * w;\n{}    }} }}\n\
         \x20   Y[base4 + u] = vec4<T>(vec4<f32>(a0, a1, a2, a3));\n  }}\n}}\n",
        emit_binds(&[("X", "vec4<T>"), ("IDX", "vec4<u32>")], &[("Y", "vec4<T>")]),
        emit_bw_dx_loop(kw, "row + u32(ox)", true),
    )
}

/// Shared-memory `32×16` (`8×16` threads of `vec4`) stride-1 same-padded `max_pool2d_backward`.
pub(super) fn gen_pool_bw_idx_tiled_vec4(kh: u32, kw: u32) -> String {
    let (ph, pw, load_v4) = (kh / 2, kw / 2, (16 + kh - 1) * 10);
    let load_sc = load_v4 * 4;
    format!(
        "{}var<workgroup> sh_idx: array<u32, {load_sc}u>; var<workgroup> sh_g: array<f32, {load_sc}u>;\n\
         @compute @workgroup_size(8, 16) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let tile_id = wid.y * nwg.x + wid.x; let valid = tile_id < pu(0u);\n\
         \x20 let h = pu(1u); let w4 = pu(2u); let tiles_x = pu(3u); let tiles_y = pu(4u);\n\
         \x20 let tx4_0 = (tile_id % tiles_x) * 8u; let tmp = tile_id / tiles_x; let ty0 = (tmp % tiles_y) * 16u; let base4 = (tmp / tiles_y) * h * w4; let tid = lid.y * 8u + lid.x;\n\
         \x20 if (valid) {{ for (var idx = tid; idx < {load_v4}u; idx += 128u) {{\n\
         \x20   let ly = idx / 10u; let oy = i32(ty0 + ly) - {ph}; let ox4 = i32(tx4_0 + idx - ly * 10u) - 1; let s = idx << 2u;\n\
         \x20   if (oy >= 0 && oy < i32(h) && ox4 >= 0 && ox4 < i32(w4)) {{ let o4 = base4 + u32(oy) * w4 + u32(ox4); {UNPACK_BW_V4} }}\n\
         \x20   else {{ sh_g[s] = 0.0; sh_g[s + 1u] = 0.0; sh_g[s + 2u] = 0.0; sh_g[s + 3u] = 0.0; sh_idx[s] = 0xffffffffu; sh_idx[s + 1u] = 0xffffffffu; sh_idx[s + 2u] = 0xffffffffu; sh_idx[s + 3u] = 0xffffffffu; }}\n  }} }}\n\
         \x20 workgroupBarrier(); if (!valid) {{ return; }}\n\
         \x20 let ix4 = tx4_0 + lid.x; let iy = ty0 + lid.y;\n\
         \x20 if (iy < h && ix4 < w4) {{\n\
         \x20   let own0 = (iy * w4 + ix4) << 2u; let col0 = (4u - {pw}u) + (lid.x << 2u); var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;\n\
         \x20   for (var dy = 0u; dy < {kh}u; dy++) {{ let row = (lid.y + dy) * 40u + col0;\n{}    }}\n\
         \x20   Y[base4 + iy * w4 + ix4] = vec4<T>(vec4<f32>(a0, a1, a2, a3));\n  }}\n}}\n",
        emit_binds(&[("X", "vec4<T>"), ("IDX", "vec4<u32>")], &[("Y", "vec4<T>")]),
        emit_bw_dx_loop(kw, "row", false),
    )
}

/// Shared-memory `16×16` tiled stride-1 `max_pool2d_backward`.
pub(super) fn gen_pool_bw_idx_tiled() -> String {
    format!(
        "{}const LOAD_H: u32 = 16u + KH - 1u; const LOAD_W: u32 = 16u + KW - 1u; const LOAD_N: u32 = LOAD_H * LOAD_W;\n\
         var<workgroup> sh_idx: array<u32, LOAD_N>; var<workgroup> sh_g: array<f32, LOAD_N>;\n\
         @compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let tile_id = wid.y * nwg.x + wid.x; let valid = tile_id < pu(0u);\n\
         \x20 let h = pu(1u); let w = pu(2u); let oh = pu(3u); let ow = pu(4u); let ph = i32(pu(5u)); let pw = i32(pu(6u)); let tiles_x = pu(7u); let tiles_y = pu(8u);\n\
         \x20 let tx0 = (tile_id % tiles_x) * 16u; let tmp = tile_id / tiles_x; let ty0 = (tmp % tiles_y) * 16u; let p = tmp / tiles_y;\n\
         \x20 let gbase = p * oh * ow; let oy_base = i32(ty0) + ph - i32(KH - 1u); let ox_base = i32(tx0) + pw - i32(KW - 1u);\n\
         \x20 if (valid) {{ for (var idx = lid.y * 16u + lid.x; idx < LOAD_N; idx += 256u) {{\n\
         \x20   let oy = oy_base + i32(idx / LOAD_W); let ox = ox_base + i32(idx % LOAD_W);\n\
         \x20   if (oy >= 0 && oy < i32(oh) && ox >= 0 && ox < i32(ow)) {{ let o = gbase + u32(oy) * ow + u32(ox); sh_idx[idx] = IDX[2u * o]; sh_g[idx] = f32(X[o]); }}\n\
         \x20   else {{ sh_idx[idx] = 0xffffffffu; sh_g[idx] = 0.0; }}\n  }} }}\n\
         \x20 workgroupBarrier(); if (!valid) {{ return; }}\n\
         \x20 let ix = tx0 + lid.x; let iy = ty0 + lid.y;\n\
         \x20 if (iy < h && ix < w) {{ let own = iy * w + ix; var acc = 0.0;\n\
         \x20   for (var dy = 0u; dy < KH; dy++) {{ let row = (lid.y + dy) * LOAD_W + lid.x; for (var dx = 0u; dx < KW; dx++) {{ if (sh_idx[row + dx] == own) {{ acc += sh_g[row + dx]; }} }} }}\n\
         \x20   Y[(p * h + iy) * w + ix] = T(acc); }}\n}}\n",
        emit_binds(&[("X", "T"), ("IDX", "u32")], &[("Y", "T")]),
    )
}

/// Bounds check for precompiling `"pool"`, `"pool_idx"`, and `"pool_bw_idx"` from a kernel list
/// (`kernels/bounds.rs`).
pub(crate) fn pool_tiled_fits(name: &str, spec: &Spec) -> bool {
    if !spec.get_bool("PLANE_VEC4") && !spec.get_bool("TILED_VEC4") && !spec.get_bool("TILED") {
        return true;
    }
    let expected_mode = match name {
        "pool_idx" => 0,
        "pool_bw_idx" => 1,
        _ => return false,
    };
    matches!(spec.get("MODE"), Some(SpecVal::U32(m)) if m == expected_mode) && maxpool_fits(spec)
}
