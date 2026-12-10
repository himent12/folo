//! Fused `3×3` peak-preserving lateral suppression kernels (`PeakSuppress`, forward and atomic-free
//! deterministic backward).
//!
//! Computes:
//! ```text
//! y[b, c, y, x] = z - ((max_pool3x3_s1_p1(z) - z) * sigmoid(gate_logit[b, 0, y, x])) * softplus(alpha[c])
//! ```
//! in `F32` registers from native `F32` or `F16` buffers (independently per input), writing `y` in `cls`'s
//! dtype and reducing `d_alpha` in `F32`. Backward recomputes the `3×3` argmax in shared memory with zero
//! saved pooling index buffers and zero float atomics.

use super::detect::common_prelude;
use super::{check_buf, prod, strided, use_subgroups, wg256_entry, wg256_reduce_sum_fn};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Shape and per-operand dtypes for [`peak_suppress_forward`] and [`peak_suppress_backward`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeakSuppressConfig {
    /// Batch size `B`.
    pub b: usize,
    /// Channels `C` (`num_classes`).
    pub c: usize,
    /// Spatial height `H`.
    pub h: usize,
    /// Spatial width `W`.
    pub w: usize,
    /// Element dtype of `cls`, forward output `y`, and `d_cls`.
    pub cls_dtype: DType,
    /// Element dtype of `alpha_raw` (`d_alpha` is always accumulated and written as `F32`).
    pub alpha_dtype: DType,
    /// Element dtype of `gate_logit` and `d_gate_logit`.
    pub gate_dtype: DType,
}

/// Optional backward output buffers for [`peak_suppress_backward`].
pub struct PeakSuppressGradOut<'a> {
    /// Gradient w.r.t. `cls` (`[B, C, H, W]`, `cfg.cls_dtype`).
    pub d_cls: Option<&'a wgpu::Buffer>,
    /// Gradient w.r.t. `alpha_raw` (`[C]`, `F32`).
    pub d_alpha: Option<&'a wgpu::Buffer>,
    /// Gradient w.r.t. `gate_logit` (`[B, 1, H, W]`, `cfg.gate_dtype`).
    pub d_gate: Option<&'a wgpu::Buffer>,
}

const MATH_EXTRA: &str = "\
fn isnan1(v: f32) -> bool { return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u; }\n\
fn softplus_safe(x: f32) -> f32 {\n\
  if (isnan1(x)) { return x; }\n\
  if (x > 88.0) { return x; }\n\
  if (x <= -88.72284) { return 0.0; }\n\
  return max(x, 0.0) + log1p_unit(fexp(-abs(x)));\n\
}\n";

fn scalar_io(alias: &str, load: &str, store: Option<&str>, f16: bool) -> String {
    let mut s = if f16 {
        format!("alias {alias} = f16;\nfn {load}(x: {alias}) -> f32 {{ return f32(x); }}\n")
    } else {
        format!("alias {alias} = f32;\nfn {load}(x: {alias}) -> f32 {{ return x; }}\n")
    };
    if let Some(st) = store {
        if f16 {
            s.push_str(&format!(
                "fn {st}(x: f32) -> {alias} {{\n\
                 \x20 let b = bitcast<u32>(x); let a = b & 0x7fffffffu;\n\
                 \x20 let inf = bitcast<f32>((b & 0x80000000u) | 0x7f800000u);\n\
                 \x20 let fin = clamp(x, -65504.0, 65504.0);\n\
                 \x20 return f16(select(select(fin, inf, a >= 0x477ff000u), x, a > 0x7f800000u));\n\
                 }}\n"
            ));
        } else {
            s.push_str(&format!("fn {st}(x: f32) -> {alias} {{ return x; }}\n"));
        }
    }
    s
}

fn gen_fwd(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let c_f16 = f16 && spec.get_bool("C_F16");
    let a_f16 = f16 && spec.get_bool("A_F16");
    let g_f16 = f16 && spec.get_bool("G_F16");
    let mut s = common_prelude(MATH_EXTRA);
    s.push_str(&scalar_io("CE", "CL", Some("COUT"), c_f16));
    s.push_str(&scalar_io("AE", "AL", None, a_f16));
    s.push_str(&scalar_io("GE", "GL", None, g_f16));
    s.push_str(
        "@group(0) @binding(1) var<storage, read> CLS: array<CE>;\n\
         @group(0) @binding(2) var<storage, read> ALPHA: array<AE>;\n\
         @group(0) @binding(3) var<storage, read> GATE: array<GE>;\n\
         @group(0) @binding(4) var<storage, read_write> OUT: array<CE>;\n\
         var<workgroup> sh_z: array<f32, 324>;\n\
         fn run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, _sgid: u32, _lane: u32) {\n\
           let tile_id = wid.y * nwg.x + wid.x; let valid = tile_id < pu(0u);\n\
           let c_dim = pu(1u); let h = pu(2u); let w = pu(3u);\n\
           let tiles_x = pu(4u); let tiles_y = pu(5u);\n\
           let tx = tile_id % tiles_x; let tmp = tile_id / tiles_x;\n\
           let ty = tmp % tiles_y; let p = tmp / tiles_y;\n\
           let tx0 = tx * 16u; let ty0 = ty * 16u; let hw = h * w; let base = p * hw;\n\
           if (valid) {\n\
             for (var idx = lid; idx < 324u; idx += 256u) {\n\
               let ly = idx / 18u; let lx = idx - ly * 18u;\n\
               let sy = i32(ty0 + ly) - 1; let sx = i32(tx0 + lx) - 1;\n\
               if (sy >= 0 && sy < i32(h) && sx >= 0 && sx < i32(w)) {\n\
                 sh_z[idx] = CL(CLS[base + u32(sy) * w + u32(sx)]);\n\
               } else {\n\
                 sh_z[idx] = bitcast<f32>(0xff800000u);\n\
               }\n\
             }\n\
           }\n\
           workgroupBarrier();\n\
           if (!valid) { return; }\n\
           let lx = lid & 15u; let ly = lid >> 4u;\n\
           let iy = ty0 + ly; let ix = tx0 + lx;\n\
           if (iy < h && ix < w) {\n\
             let r0 = ly * 18u + lx;\n\
             var best = bitcast<f32>(0xff800000u);\n\
             for (var dy = 0u; dy < 3u; dy++) {\n\
               let row = r0 + dy * 18u;\n\
               for (var dx = 0u; dx < 3u; dx++) {\n\
                 let v = sh_z[row + dx];\n\
                 if (v > best || (isnan1(v) && !isnan1(best))) { best = v; }\n\
               }\n\
             }\n\
             let z = sh_z[(ly + 1u) * 18u + (lx + 1u)];\n\
             let b_idx = p / c_dim; let c_idx = p - b_idx * c_dim;\n\
             let g = sigmoid_f(GL(GATE[(b_idx * h + iy) * w + ix]));\n\
             let a = softplus_safe(AL(ALPHA[c_idx]));\n\
             OUT[base + iy * w + ix] = COUT(z - ((best - z) * g) * a);\n\
           }\n\
         }\n",
    );
    s.push_str(&wg256_entry("run", false));
    s
}

fn gen_bwd_cls_impl(spec: &Spec, write_alpha: bool) -> String {
    let f16 = spec.is_f16();
    let sg = write_alpha && spec.is_subgroups();
    let c_f16 = f16 && spec.get_bool("C_F16");
    let a_f16 = f16 && spec.get_bool("A_F16");
    let g_f16 = f16 && spec.get_bool("G_F16");
    let dy_f16 = f16 && spec.get_bool("DY_F16");
    let mut s = common_prelude(MATH_EXTRA);
    s.push_str(&scalar_io("CE", "CL", Some("COUT"), c_f16));
    s.push_str(&scalar_io("AE", "AL", None, a_f16));
    s.push_str(&scalar_io("GE", "GL", None, g_f16));
    s.push_str(&scalar_io("DYE", "DYL", None, dy_f16));
    s.push_str(
        "@group(0) @binding(1) var<storage, read> CLS: array<CE>;\n\
         @group(0) @binding(2) var<storage, read> ALPHA: array<AE>;\n\
         @group(0) @binding(3) var<storage, read> GATE: array<GE>;\n\
         @group(0) @binding(4) var<storage, read> GRAD: array<DYE>;\n\
         @group(0) @binding(5) var<storage, read_write> D_CLS: array<CE>;\n",
    );
    if write_alpha {
        s.push_str("@group(0) @binding(6) var<storage, read_write> PART_ALPHA: array<f32>;\n");
    }
    s.push_str(
        "var<workgroup> sh_z: array<f32, 400>;\n\
         var<workgroup> sh_dg: array<f32, 324>;\n\
         var<workgroup> sh_idx: array<u32, 324>;\n",
    );
    if write_alpha {
        let n_red = if sg { 8 } else { 256 };
        s.push_str(&format!("var<workgroup> sh_red: array<f32, {n_red}>;\n"));
        s.push_str(&wg256_reduce_sum_fn("wg_sum", "sh_red", sg, false));
    }
    let alpha_accum = if write_alpha {
        "    let wy = win_q / w; let wx = win_q - wy * w;\n\
         \x20   let m_q = sh_z[u32(i32(wy) - i32(ty0) + 2) * 20u + u32(i32(wx) - i32(tx0) + 2)];\n\
         \x20   let z_q = sh_z[(ly + 2u) * 20u + (lx + 2u)];\n\
         \x20   alpha_term = -(dy_q * g_q) * (m_q - z_q);\n"
    } else {
        ""
    };
    let alpha_finish = if write_alpha {
        "  let tile_sum = wg_sum(lid, sgid, lane, alpha_term);\n\
         \x20 if (valid && lid == 0u) {\n\
         \x20   let tiles_per_c = pu(6u);\n\
         \x20   if (tiles_per_c == 1u) {\n\
         \x20     PART_ALPHA[c_idx] = tile_sum * sigmoid_f(AL(ALPHA[c_idx]));\n\
         \x20   } else {\n\
         \x20     let c_tile = (b_idx * tiles_y + ty) * tiles_x + tx;\n\
         \x20     PART_ALPHA[c_idx * tiles_per_c + c_tile] = tile_sum;\n\
         \x20   }\n\
         \x20 }\n"
    } else {
        ""
    };
    s.push_str(&format!(
        "fn run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
           let tile_id = wid.y * nwg.x + wid.x; let valid = tile_id < pu(0u);\n\
           let c_dim = pu(1u); let h = pu(2u); let w = pu(3u);\n\
           let tiles_x = pu(4u); let tiles_y = pu(5u);\n\
           let tx = tile_id % tiles_x; let tmp = tile_id / tiles_x;\n\
           let ty = tmp % tiles_y; let p = tmp / tiles_y;\n\
           let b_idx = p / c_dim; let c_idx = p - b_idx * c_dim;\n\
           let tx0 = tx * 16u; let ty0 = ty * 16u; let hw = h * w; let base = p * hw;\n\
           if (valid) {{\n\
             for (var idx = lid; idx < 400u; idx += 256u) {{\n\
               let ly = idx / 20u; let lx = idx - ly * 20u;\n\
               let sy = i32(ty0 + ly) - 2; let sx = i32(tx0 + lx) - 2;\n\
               if (sy >= 0 && sy < i32(h) && sx >= 0 && sx < i32(w)) {{\n\
                 sh_z[idx] = CL(CLS[base + u32(sy) * w + u32(sx)]);\n\
               }} else {{\n\
                 sh_z[idx] = 0.0;\n\
               }}\n\
             }}\n\
             let g_base = b_idx * hw;\n\
             for (var idx = lid; idx < 324u; idx += 256u) {{\n\
               let ly = idx / 18u; let lx = idx - ly * 18u;\n\
               let sy = i32(ty0 + ly) - 1; let sx = i32(tx0 + lx) - 1;\n\
               if (sy >= 0 && sy < i32(h) && sx >= 0 && sx < i32(w)) {{\n\
                 let off = u32(sy) * w + u32(sx);\n\
                 sh_dg[idx] = DYL(GRAD[base + off]) * sigmoid_f(GL(GATE[g_base + off]));\n\
               }} else {{\n\
                 sh_dg[idx] = 0.0;\n\
               }}\n\
             }}\n\
           }}\n\
           workgroupBarrier();\n\
           if (valid) {{\n\
             for (var idx = lid; idx < 324u; idx += 256u) {{\n\
               let ly = idx / 18u; let lx = idx - ly * 18u;\n\
               let py = i32(ty0 + ly) - 1; let px = i32(tx0 + lx) - 1;\n\
               if (py < 0 || py >= i32(h) || px < 0 || px >= i32(w)) {{\n\
                 sh_idx[idx] = 0xffffffffu;\n\
               }} else {{\n\
                 var best = bitcast<f32>(0xff800000u);\n\
                 var bi = 0xffffffffu;\n\
                 for (var ky = 0u; ky < 3u; ky++) {{\n\
                   let ny = py + i32(ky) - 1;\n\
                   if (ny < 0 || ny >= i32(h)) {{ continue; }}\n\
                   let zrow = (ly + ky) * 20u + lx;\n\
                   for (var kx = 0u; kx < 3u; kx++) {{\n\
                     let nx = px + i32(kx) - 1;\n\
                     if (nx < 0 || nx >= i32(w)) {{ continue; }}\n\
                     let v = sh_z[zrow + kx];\n\
                     if (bi == 0xffffffffu || v > best || (isnan1(v) && !isnan1(best))) {{\n\
                       best = v; bi = u32(ny) * w + u32(nx);\n\
                     }}\n\
                   }}\n\
                 }}\n\
                 sh_idx[idx] = bi;\n\
               }}\n\
             }}\n\
           }}\n\
           workgroupBarrier();\n\
           let lx = lid & 15u; let ly = lid >> 4u;\n\
           let iy = ty0 + ly; let ix = tx0 + lx;\n\
           var alpha_term = 0.0;\n\
           if (valid && iy < h && ix < w) {{\n\
             let own = iy * w + ix;\n\
             let a = softplus_safe(AL(ALPHA[c_idx]));\n\
             let dy_q = DYL(GRAD[base + own]);\n\
             let g_q = sigmoid_f(GL(GATE[b_idx * hw + own]));\n\
             let w_q = a * g_q;\n\
             let win_q = sh_idx[(ly + 1u) * 18u + (lx + 1u)];\n\
             var acc: f32;\n\
             if (win_q == own && is_finite_f(w_q)) {{\n\
               acc = dy_q;\n\
             }} else {{\n\
               acc = dy_q * (1.0 + w_q);\n\
               if (win_q == own) {{ acc -= dy_q * w_q; }}\n\
             }}\n\
             for (var dy = 0u; dy < 3u; dy++) {{\n\
               let row = (ly + dy) * 18u + lx;\n\
               for (var dx = 0u; dx < 3u; dx++) {{\n\
                 if (dy == 1u && dx == 1u) {{ continue; }}\n\
                 let nb = row + dx;\n\
                 if (sh_idx[nb] == own) {{ acc -= a * sh_dg[nb]; }}\n\
               }}\n\
             }}\n\
             D_CLS[base + own] = COUT(acc);\n\
             {alpha_accum}\
           }}\n\
           {alpha_finish}\
         }}\n"
    ));
    s.push_str(&wg256_entry("run", sg));
    s
}

fn gen_bwd_cls(spec: &Spec) -> String {
    gen_bwd_cls_impl(spec, false)
}

fn gen_bwd_cls_alpha(spec: &Spec) -> String {
    gen_bwd_cls_impl(spec, true)
}

fn gen_bwd_alpha_part(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let sg = spec.is_subgroups();
    let c_f16 = f16 && spec.get_bool("C_F16");
    let a_f16 = f16 && spec.get_bool("A_F16");
    let g_f16 = f16 && spec.get_bool("G_F16");
    let dy_f16 = f16 && spec.get_bool("DY_F16");
    let n_red = if sg { 8 } else { 256 };
    let mut s = common_prelude(MATH_EXTRA);
    s.push_str(&scalar_io("CE", "CL", None, c_f16));
    s.push_str(&scalar_io("AE", "AL", None, a_f16));
    s.push_str(&scalar_io("GE", "GL", None, g_f16));
    s.push_str(&scalar_io("DYE", "DYL", None, dy_f16));
    s.push_str(&format!(
        "@group(0) @binding(1) var<storage, read> CLS: array<CE>;\n\
         @group(0) @binding(2) var<storage, read> ALPHA: array<AE>;\n\
         @group(0) @binding(3) var<storage, read> GATE: array<GE>;\n\
         @group(0) @binding(4) var<storage, read> GRAD: array<DYE>;\n\
         @group(0) @binding(5) var<storage, read_write> PART_ALPHA: array<f32>;\n\
         var<workgroup> sh_z: array<f32, 324>;\n\
         var<workgroup> sh_red: array<f32, {n_red}>;\n"
    ));
    s.push_str(&wg256_reduce_sum_fn("wg_sum", "sh_red", sg, false));
    s.push_str(
        "fn run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {\n\
           let tile_id = wid.y * nwg.x + wid.x; let valid = tile_id < pu(0u);\n\
           let c_dim = pu(1u); let h = pu(2u); let w = pu(3u);\n\
           let tiles_x = pu(4u); let tiles_y = pu(5u);\n\
           let tx = tile_id % tiles_x; let tmp = tile_id / tiles_x;\n\
           let ty = tmp % tiles_y; let p = tmp / tiles_y;\n\
           let b_idx = p / c_dim; let c_idx = p - b_idx * c_dim;\n\
           let tx0 = tx * 16u; let ty0 = ty * 16u; let hw = h * w; let base = p * hw;\n\
           if (valid) {\n\
             for (var idx = lid; idx < 324u; idx += 256u) {\n\
               let ly = idx / 18u; let lx = idx - ly * 18u;\n\
               let sy = i32(ty0 + ly) - 1; let sx = i32(tx0 + lx) - 1;\n\
               if (sy >= 0 && sy < i32(h) && sx >= 0 && sx < i32(w)) {\n\
                 sh_z[idx] = CL(CLS[base + u32(sy) * w + u32(sx)]);\n\
               } else {\n\
                 sh_z[idx] = bitcast<f32>(0xff800000u);\n\
               }\n\
             }\n\
           }\n\
           workgroupBarrier();\n\
           let lx = lid & 15u; let ly = lid >> 4u;\n\
           let iy = ty0 + ly; let ix = tx0 + lx;\n\
           var alpha_term = 0.0;\n\
           if (valid && iy < h && ix < w) {\n\
             let r0 = ly * 18u + lx;\n\
             var best = bitcast<f32>(0xff800000u);\n\
             for (var dy = 0u; dy < 3u; dy++) {\n\
               let row = r0 + dy * 18u;\n\
               for (var dx = 0u; dx < 3u; dx++) {\n\
                 let v = sh_z[row + dx];\n\
                 if (v > best || (isnan1(v) && !isnan1(best))) { best = v; }\n\
               }\n\
             }\n\
             let z = sh_z[(ly + 1u) * 18u + (lx + 1u)];\n\
             let off = iy * w + ix;\n\
             let dy_q = DYL(GRAD[base + off]);\n\
             let g_q = sigmoid_f(GL(GATE[b_idx * hw + off]));\n\
             alpha_term = -(dy_q * g_q) * (best - z);\n\
           }\n\
           let tile_sum = wg_sum(lid, sgid, lane, alpha_term);\n\
           if (valid && lid == 0u) {\n\
             let tiles_per_c = pu(6u);\n\
             if (tiles_per_c == 1u) {\n\
               PART_ALPHA[c_idx] = tile_sum * sigmoid_f(AL(ALPHA[c_idx]));\n\
             } else {\n\
               let c_tile = (b_idx * tiles_y + ty) * tiles_x + tx;\n\
               PART_ALPHA[c_idx * tiles_per_c + c_tile] = tile_sum;\n\
             }\n\
           }\n\
         }\n",
    );
    s.push_str(&wg256_entry("run", sg));
    s
}

fn gen_bwd_alpha_reduce(spec: &Spec) -> String {
    let a_f16 = spec.is_f16() && spec.get_bool("A_F16");
    let sg = spec.is_subgroups();
    let n_red = if sg { 8 } else { 256 };
    let mut s = common_prelude(MATH_EXTRA);
    s.push_str(&scalar_io("AE", "AL", None, a_f16));
    s.push_str(&format!(
        "@group(0) @binding(1) var<storage, read> PART: array<f32>;\n\
         @group(0) @binding(2) var<storage, read> ALPHA: array<AE>;\n\
         @group(0) @binding(3) var<storage, read_write> D_ALPHA: array<f32>;\n\
         var<workgroup> sh_red: array<f32, {n_red}>;\n"
    ));
    s.push_str(&wg256_reduce_sum_fn("wg_sum", "sh_red", sg, false));
    s.push_str(
        "fn run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {\n\
           let c_idx = wid.y * nwg.x + wid.x; let valid = c_idx < pu(0u);\n\
           let tiles_per_c = pu(1u);\n\
           var s = 0.0;\n\
           if (valid) {\n\
             let base = c_idx * tiles_per_c;\n\
             for (var i = lid; i < tiles_per_c; i += 256u) { s += PART[base + i]; }\n\
           }\n\
           let total = wg_sum(lid, sgid, lane, s);\n\
           if (valid && lid == 0u) {\n\
             D_ALPHA[c_idx] = total * sigmoid_f(AL(ALPHA[c_idx]));\n\
           }\n\
         }\n",
    );
    s.push_str(&wg256_entry("run", sg));
    s
}

fn gen_bwd_gate(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let c_f16 = f16 && spec.get_bool("C_F16");
    let a_f16 = f16 && spec.get_bool("A_F16");
    let g_f16 = f16 && spec.get_bool("G_F16");
    let dy_f16 = f16 && spec.get_bool("DY_F16");
    let mut s = common_prelude(MATH_EXTRA);
    s.push_str(&scalar_io("CE", "CL", None, c_f16));
    s.push_str(&scalar_io("AE", "AL", None, a_f16));
    s.push_str(&scalar_io("GE", "GL", Some("GOUT"), g_f16));
    s.push_str(&scalar_io("DYE", "DYL", None, dy_f16));
    s.push_str(
        "@group(0) @binding(1) var<storage, read> CLS: array<CE>;\n\
         @group(0) @binding(2) var<storage, read> ALPHA: array<AE>;\n\
         @group(0) @binding(3) var<storage, read> GATE: array<GE>;\n\
         @group(0) @binding(4) var<storage, read> GRAD: array<DYE>;\n\
         @group(0) @binding(5) var<storage, read_write> D_GATE: array<GE>;\n\
         var<workgroup> sh_z: array<f32, 324>;\n\
         fn run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, _sgid: u32, _lane: u32) {\n\
           let tile_id = wid.y * nwg.x + wid.x; let valid = tile_id < pu(0u);\n\
           let c_dim = pu(1u); let h = pu(2u); let w = pu(3u);\n\
           let tiles_x = pu(4u); let tiles_y = pu(5u);\n\
           let tx = tile_id % tiles_x; let tmp = tile_id / tiles_x;\n\
           let ty = tmp % tiles_y; let b_idx = tmp / tiles_y;\n\
           let tx0 = tx * 16u; let ty0 = ty * 16u; let hw = h * w;\n\
           let lx = lid & 15u; let ly = lid >> 4u;\n\
           let iy = ty0 + ly; let ix = tx0 + lx;\n\
           let in_px = valid && iy < h && ix < w;\n\
           var acc = 0.0;\n\
           for (var c_idx = 0u; c_idx < c_dim; c_idx++) {\n\
             let base = (b_idx * c_dim + c_idx) * hw;\n\
             if (valid) {\n\
               for (var idx = lid; idx < 324u; idx += 256u) {\n\
                 let sy_l = idx / 18u; let sx_l = idx - sy_l * 18u;\n\
                 let sy = i32(ty0 + sy_l) - 1; let sx = i32(tx0 + sx_l) - 1;\n\
                 if (sy >= 0 && sy < i32(h) && sx >= 0 && sx < i32(w)) {\n\
                   sh_z[idx] = CL(CLS[base + u32(sy) * w + u32(sx)]);\n\
                 } else {\n\
                   sh_z[idx] = bitcast<f32>(0xff800000u);\n\
                 }\n\
               }\n\
             }\n\
             workgroupBarrier();\n\
             if (in_px) {\n\
               let r0 = ly * 18u + lx;\n\
               var best = bitcast<f32>(0xff800000u);\n\
               for (var dy = 0u; dy < 3u; dy++) {\n\
                 let row = r0 + dy * 18u;\n\
                 for (var dx = 0u; dx < 3u; dx++) {\n\
                   let v = sh_z[row + dx];\n\
                   if (v > best || (isnan1(v) && !isnan1(best))) { best = v; }\n\
                 }\n\
               }\n\
               let z = sh_z[(ly + 1u) * 18u + (lx + 1u)];\n\
               let dy_v = DYL(GRAD[base + iy * w + ix]);\n\
               let a = softplus_safe(AL(ALPHA[c_idx]));\n\
               acc -= (dy_v * a) * (best - z);\n\
             }\n\
             workgroupBarrier();\n\
           }\n\
           if (in_px) {\n\
             let goff = (b_idx * h + iy) * w + ix;\n\
             let g = sigmoid_f(GL(GATE[goff]));\n\
             D_GATE[goff] = GOUT(acc * (g * (1.0 - g)));\n\
           }\n\
         }\n",
    );
    s.push_str(&wg256_entry("run", false));
    s
}

use Access::{Read as R, ReadWrite as RW};

static PEAK_SUPPRESS_FWD: KernelDef =
    KernelDef { name: "peak_suppress_fwd", storage: &[R, R, R, RW], source: Source::Generated(gen_fwd) };
static PEAK_SUPPRESS_BWD_CLS: KernelDef = KernelDef {
    name: "peak_suppress_bwd_cls",
    storage: &[R, R, R, R, RW],
    source: Source::Generated(gen_bwd_cls),
};
static PEAK_SUPPRESS_BWD_CLS_ALPHA: KernelDef = KernelDef {
    name: "peak_suppress_bwd_cls_alpha",
    storage: &[R, R, R, R, RW, RW],
    source: Source::Generated(gen_bwd_cls_alpha),
};
static PEAK_SUPPRESS_BWD_ALPHA_PART: KernelDef = KernelDef {
    name: "peak_suppress_bwd_alpha_part",
    storage: &[R, R, R, R, RW],
    source: Source::Generated(gen_bwd_alpha_part),
};
static PEAK_SUPPRESS_BWD_ALPHA_REDUCE: KernelDef = KernelDef {
    name: "peak_suppress_bwd_alpha_reduce",
    storage: &[R, R, RW],
    source: Source::Generated(gen_bwd_alpha_reduce),
};
static PEAK_SUPPRESS_BWD_GATE: KernelDef = KernelDef {
    name: "peak_suppress_bwd_gate",
    storage: &[R, R, R, R, RW],
    source: Source::Generated(gen_bwd_gate),
};

fn validate_cfg(ctx: &GpuContext, cfg: PeakSuppressConfig, op: &'static str) -> Result<(usize, usize)> {
    check_dtype(ctx, cfg.cls_dtype, op)?;
    check_dtype(ctx, cfg.alpha_dtype, op)?;
    check_dtype(ctx, cfg.gate_dtype, op)?;
    let hw = prod(&[cfg.h, cfg.w])?;
    let total = prod(&[cfg.b, cfg.c, hw])?;
    let gate_n = prod(&[cfg.b, hw])?;
    if cfg.h.max(cfg.w) > (i32::MAX as usize - 32)
        || hw >= u32::MAX as usize
        || total.max(gate_n).max(cfg.c) > u32::MAX as usize
    {
        return Err(GpuError::Limit(format!("{op}: tensor too large for 32-bit indexing")));
    }
    Ok((total, gate_n))
}

/// Fused single-dispatch `PeakSuppress` forward pass: `cls [B, C, H, W]` → `out [B, C, H, W]`.
pub fn peak_suppress_forward(
    ctx: &GpuContext,
    cls: &wgpu::Buffer,
    alpha: &wgpu::Buffer,
    gate: &wgpu::Buffer,
    out: &wgpu::Buffer,
    cfg: PeakSuppressConfig,
) -> Result<()> {
    const OP: &str = "peak_suppress";
    if ctx.caps().max_storage_buffers < 4 {
        return Err(GpuError::Limit("peak_suppress requires at least 4 storage buffers".into()));
    }
    let (total, gate_n) = validate_cfg(ctx, cfg, OP)?;
    check_buf(cls, total, cfg.cls_dtype, "peak_suppress cls")?;
    check_buf(alpha, cfg.c, cfg.alpha_dtype, "peak_suppress alpha")?;
    check_buf(gate, gate_n, cfg.gate_dtype, "peak_suppress gate")?;
    check_buf(out, total, cfg.cls_dtype, "peak_suppress out")?;
    if total == 0 {
        return Ok(());
    }
    let (tiles_x, tiles_y) = (cfg.w.div_ceil(16), cfg.h.div_ceil(16));
    let total_tiles = prod(&[cfg.b, cfg.c, tiles_y, tiles_x])?;
    if total_tiles > u32::MAX as usize {
        return Err(GpuError::Limit("peak_suppress: tile count exceeds u32".into()));
    }
    let any_f16 =
        cfg.cls_dtype == DType::F16 || cfg.alpha_dtype == DType::F16 || cfg.gate_dtype == DType::F16;
    let spec = Spec::new()
        .f16(any_f16)
        .bool("C_F16", cfg.cls_dtype == DType::F16)
        .bool("A_F16", cfg.alpha_dtype == DType::F16)
        .bool("G_F16", cfg.gate_dtype == DType::F16);
    let k = ctx.kernel(&PEAK_SUPPRESS_FWD, spec)?;
    let p = Params::new().uz(total_tiles)?.uz(cfg.c)?.uz(cfg.h)?.uz(cfg.w)?.uz(tiles_x)?.uz(tiles_y)?;
    ctx.dispatch(&k, &[cls, alpha, gate, out], &p, ctx.grid_1d(total_tiles as u64, 1)?)
}

/// Fused atomic-free deterministic `PeakSuppress` backward pass producing any requested subset of
/// `(d_cls, d_alpha [F32], d_gate)`.
#[allow(clippy::too_many_arguments)]
pub fn peak_suppress_backward(
    ctx: &GpuContext,
    cls: &wgpu::Buffer,
    alpha: &wgpu::Buffer,
    gate: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    grad_dtype: DType,
    out: PeakSuppressGradOut<'_>,
    cfg: PeakSuppressConfig,
) -> Result<()> {
    const OP: &str = "peak_suppress_backward";
    check_dtype(ctx, grad_dtype, OP)?;
    let (total, gate_n) = validate_cfg(ctx, cfg, OP)?;
    check_buf(cls, total, cfg.cls_dtype, "peak_suppress_bwd cls")?;
    check_buf(alpha, cfg.c, cfg.alpha_dtype, "peak_suppress_bwd alpha")?;
    check_buf(gate, gate_n, cfg.gate_dtype, "peak_suppress_bwd gate")?;
    check_buf(grad, total, grad_dtype, "peak_suppress_bwd grad")?;
    if let Some(dc) = out.d_cls {
        check_buf(dc, total, cfg.cls_dtype, "peak_suppress_bwd d_cls")?;
    }
    if let Some(da) = out.d_alpha {
        check_buf(da, cfg.c, DType::F32, "peak_suppress_bwd d_alpha")?;
    }
    if let Some(dg) = out.d_gate {
        check_buf(dg, gate_n, cfg.gate_dtype, "peak_suppress_bwd d_gate")?;
    }
    let need_any = out.d_cls.is_some() || out.d_alpha.is_some() || out.d_gate.is_some();
    if !need_any {
        return Ok(());
    }
    if total == 0 {
        if cfg.c > 0
            && let Some(da) = out.d_alpha
        {
            strided::fill_words(ctx, da, cfg.c, 0, 0)?;
        }
        if gate_n > 0
            && let Some(dg) = out.d_gate
        {
            let words = (gate_n * cfg.gate_dtype.size()).div_ceil(4);
            strided::fill_words(ctx, dg, words, 0, 0)?;
        }
        return Ok(());
    }
    if ctx.caps().max_storage_buffers < 5 {
        return Err(GpuError::Limit("peak_suppress_backward requires at least 5 storage buffers".into()));
    }

    let (tiles_x, tiles_y) = (cfg.w.div_ceil(16), cfg.h.div_ceil(16));
    let tiles_per_c = prod(&[cfg.b, tiles_y, tiles_x])?;
    let total_tiles = prod(&[cfg.c, tiles_per_c])?;
    if total_tiles > u32::MAX as usize {
        return Err(GpuError::Limit("peak_suppress_backward: tile count exceeds u32".into()));
    }
    let any_f16 = cfg.cls_dtype == DType::F16
        || cfg.alpha_dtype == DType::F16
        || cfg.gate_dtype == DType::F16
        || grad_dtype == DType::F16;
    let base_spec = Spec::new()
        .f16(any_f16)
        .bool("C_F16", cfg.cls_dtype == DType::F16)
        .bool("A_F16", cfg.alpha_dtype == DType::F16)
        .bool("G_F16", cfg.gate_dtype == DType::F16)
        .bool("DY_F16", grad_dtype == DType::F16);
    let sg = use_subgroups(ctx);

    let p_tiles = Params::new()
        .uz(total_tiles)?
        .uz(cfg.c)?
        .uz(cfg.h)?
        .uz(cfg.w)?
        .uz(tiles_x)?
        .uz(tiles_y)?
        .uz(tiles_per_c)?;
    let grid_tiles = ctx.grid_1d(total_tiles as u64, 1)?;

    // Allocate partial alpha buffer only when `d_alpha` is requested and `tiles_per_c > 1`.
    let part_alpha_buf = match out.d_alpha {
        Some(_) if tiles_per_c > 1 => Some(ctx.alloc((total_tiles as u64) * 4)?),
        _ => None,
    };
    let alpha_dst = match (&part_alpha_buf, out.d_alpha) {
        (Some(buf), _) => Some(buf.raw()),
        (None, Some(da)) => Some(da),
        (None, None) => None,
    };

    match (out.d_cls, alpha_dst) {
        (Some(dc), Some(pa)) if ctx.caps().max_storage_buffers >= 6 => {
            let k = ctx.kernel(&PEAK_SUPPRESS_BWD_CLS_ALPHA, base_spec.clone().subgroups(sg))?;
            ctx.dispatch(&k, &[cls, alpha, gate, grad, dc, pa], &p_tiles, grid_tiles)?;
        }
        (Some(dc), Some(pa)) => {
            let k_c = ctx.kernel(&PEAK_SUPPRESS_BWD_CLS, base_spec.clone())?;
            ctx.dispatch(&k_c, &[cls, alpha, gate, grad, dc], &p_tiles, grid_tiles)?;
            let k_a = ctx.kernel(&PEAK_SUPPRESS_BWD_ALPHA_PART, base_spec.clone().subgroups(sg))?;
            ctx.dispatch(&k_a, &[cls, alpha, gate, grad, pa], &p_tiles, grid_tiles)?;
        }
        (Some(dc), None) => {
            let k = ctx.kernel(&PEAK_SUPPRESS_BWD_CLS, base_spec.clone())?;
            ctx.dispatch(&k, &[cls, alpha, gate, grad, dc], &p_tiles, grid_tiles)?;
        }
        (None, Some(pa)) => {
            let k = ctx.kernel(&PEAK_SUPPRESS_BWD_ALPHA_PART, base_spec.clone().subgroups(sg))?;
            ctx.dispatch(&k, &[cls, alpha, gate, grad, pa], &p_tiles, grid_tiles)?;
        }
        (None, None) => {}
    }

    if let (Some(part_buf), Some(da)) = (&part_alpha_buf, out.d_alpha) {
        let a_f16 = cfg.alpha_dtype == DType::F16;
        let k_red = ctx.kernel(
            &PEAK_SUPPRESS_BWD_ALPHA_REDUCE,
            Spec::new().f16(a_f16).bool("A_F16", a_f16).subgroups(sg),
        )?;
        let p_red = Params::new().uz(cfg.c)?.uz(tiles_per_c)?;
        ctx.dispatch(&k_red, &[part_buf.raw(), alpha, da], &p_red, ctx.grid_1d(cfg.c as u64, 1)?)?;
    }

    if let Some(dg) = out.d_gate {
        let k_g = ctx.kernel(&PEAK_SUPPRESS_BWD_GATE, base_spec)?;
        let p_g = Params::new().uz(tiles_per_c)?.uz(cfg.c)?.uz(cfg.h)?.uz(cfg.w)?.uz(tiles_x)?.uz(tiles_y)?;
        ctx.dispatch(&k_g, &[cls, alpha, gate, grad, dg], &p_g, ctx.grid_1d(tiles_per_c as u64, 1)?)?;
    }
    Ok(())
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[
    &PEAK_SUPPRESS_FWD,
    &PEAK_SUPPRESS_BWD_CLS,
    &PEAK_SUPPRESS_BWD_CLS_ALPHA,
    &PEAK_SUPPRESS_BWD_ALPHA_PART,
    &PEAK_SUPPRESS_BWD_ALPHA_REDUCE,
    &PEAK_SUPPRESS_BWD_GATE,
];

#[cfg(test)]
mod tests {
    use folo_core::Tensor;
    use folo_core::rng::Rng;

    use super::*;
    use crate::tests::{assert_close, read_pod, sg_guard, upload_pod};

    #[test]
    fn peak_suppress_portable_no_subgroup_parity_against_cpu() {
        let Some(ctx) = crate::tests::ctx() else { return };
        if ctx.caps().max_storage_buffers < 5 {
            return;
        }
        // Single-tile (`tiles_per_c == 1`) and multi-tile (`tiles_per_c > 1`) shapes.
        for &(b, c, h, w) in &[(1usize, 4, 8, 8), (2, 5, 17, 19)] {
            let mut rng = Rng::seed((b * 1000 + c * 100 + h * 10 + w) as u64);
            let cls = Tensor::rand_uniform([b, c, h, w], -3.0, 3.0, &mut rng);
            let alpha = Tensor::rand_uniform([c], -2.0, 2.5, &mut rng);
            let gate = Tensor::rand_uniform([b, 1, h, w], -2.5, 2.5, &mut rng);
            let dy = Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng);

            let (cc, ac, gc) = (
                cls.detach().requires_grad_(),
                alpha.detach().requires_grad_(),
                gate.detach().requires_grad_(),
            );
            let y_cpu = cc.peak_suppress(&ac, &gc).unwrap();
            let g_cpu = y_cpu.backward_with(&dy).unwrap();
            let y_ref = y_cpu.to_vec::<f32>().unwrap();
            let dc_ref = g_cpu.get(&cc).unwrap().to_vec::<f32>().unwrap();
            let da_ref = g_cpu.get(&ac).unwrap().to_vec::<f32>().unwrap();
            let dg_ref = g_cpu.get(&gc).unwrap().to_vec::<f32>().unwrap();

            let cls_buf = upload_pod(&ctx, &cls.to_vec::<f32>().unwrap());
            let alpha_buf = upload_pod(&ctx, &alpha.to_vec::<f32>().unwrap());
            let gate_buf = upload_pod(&ctx, &gate.to_vec::<f32>().unwrap());
            let dy_buf = upload_pod(&ctx, &dy.to_vec::<f32>().unwrap());

            let total = b * c * h * w;
            let gate_n = b * h * w;
            let cfg = PeakSuppressConfig {
                b,
                c,
                h,
                w,
                cls_dtype: DType::F32,
                alpha_dtype: DType::F32,
                gate_dtype: DType::F32,
            };

            for portable in [false, true] {
                let _sg = sg_guard(portable);
                if portable {
                    assert!(!use_subgroups(&ctx));
                }
                let out_buf = ctx.alloc(DType::F32.bytes(total)).unwrap();
                peak_suppress_forward(
                    &ctx,
                    cls_buf.raw(),
                    alpha_buf.raw(),
                    gate_buf.raw(),
                    out_buf.raw(),
                    cfg,
                )
                .unwrap();
                let y_got = read_pod::<f32>(&ctx, out_buf.raw(), total);
                assert_close(&y_got, &y_ref, 1e-5, 1e-5, &format!("fwd {b}x{c}x{h}x{w} portable={portable}"));

                // `[true, true, true]` hits `bwd_cls_alpha` (+ `bwd_alpha_reduce` on multi-tile);
                // `[false, true, false]` hits `bwd_alpha_part` (+ `bwd_alpha_reduce` on multi-tile).
                for need in [[true, true, true], [false, true, false]] {
                    let dc_buf = need[0].then(|| ctx.alloc(DType::F32.bytes(total)).unwrap());
                    let da_buf = need[1].then(|| ctx.alloc(DType::F32.bytes(c)).unwrap());
                    let dg_buf = need[2].then(|| ctx.alloc(DType::F32.bytes(gate_n)).unwrap());
                    peak_suppress_backward(
                        &ctx,
                        cls_buf.raw(),
                        alpha_buf.raw(),
                        gate_buf.raw(),
                        dy_buf.raw(),
                        DType::F32,
                        PeakSuppressGradOut {
                            d_cls: dc_buf.as_ref().map(|x| x.raw()),
                            d_alpha: da_buf.as_ref().map(|x| x.raw()),
                            d_gate: dg_buf.as_ref().map(|x| x.raw()),
                        },
                        cfg,
                    )
                    .unwrap();
                    let tag = format!("{b}x{c}x{h}x{w} portable={portable} need={need:?}");
                    if let Some(dc) = &dc_buf {
                        assert_close(&read_pod::<f32>(&ctx, dc.raw(), total), &dc_ref, 2e-5, 2e-5, &tag);
                    }
                    if let Some(da) = &da_buf {
                        assert_close(&read_pod::<f32>(&ctx, da.raw(), c), &da_ref, 1e-4, 1e-4, &tag);
                    }
                    if let Some(dg) = &dg_buf {
                        assert_close(&read_pod::<f32>(&ctx, dg.raw(), gate_n), &dg_ref, 2e-5, 2e-5, &tag);
                    }
                }
            }
        }
    }

    #[test]
    fn peak_suppress_validate_cfg_rejects_spatial_and_sentinel_limits() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let mk = |h, w| PeakSuppressConfig {
            b: 0,
            c: 1,
            h,
            w,
            cls_dtype: DType::F32,
            alpha_dtype: DType::F32,
            gate_dtype: DType::F32,
        };
        assert!(matches!(
            validate_cfg(&ctx, mk(i32::MAX as usize - 31, 1), "peak_suppress"),
            Err(GpuError::Limit(_))
        ));
        assert!(matches!(
            validate_cfg(&ctx, mk(1, i32::MAX as usize - 31), "peak_suppress"),
            Err(GpuError::Limit(_))
        ));
        // 65535 * 65537 == 2^32 - 1 == u32::MAX (collides with `0xffffffffu` sentinel in `sh_idx`).
        assert!(matches!(validate_cfg(&ctx, mk(65_535, 65_537), "peak_suppress"), Err(GpuError::Limit(_))));
        assert!(validate_cfg(&ctx, mk(65_535, 65_536), "peak_suppress").is_ok());
    }
}
