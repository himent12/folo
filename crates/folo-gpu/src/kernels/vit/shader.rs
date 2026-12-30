//! WGSL shader generators and [`KernelDef`]s for fused ViT QKV head splitting/packing and
//! divisible windowed attention partitioning/unpartitioning.

use std::fmt::Write as _;

use crate::kernels::{WGSL_MAIN_1D, emit_binds, typed_io, vec_prelude_for};
use crate::pipeline::{Access, KernelDef, Spec};

use Access::{Read as R, ReadWrite as RW};

pub(super) static VIT_QKV_SPLIT: KernelDef =
    KernelDef::generated("vit_qkv_split", &[R, RW, RW, RW], gen_vit_qkv_split);
pub(super) static VIT_QKV_PACK_BWD: KernelDef =
    KernelDef::generated("vit_qkv_pack_bwd", &[R, R, R, RW], gen_vit_qkv_pack_bwd);
pub(super) static VIT_WIN_UNPART_FWD: KernelDef =
    KernelDef::generated("vit_win_unpart_fwd", &[R, RW], gen_vit_win_unpart_fwd);
pub(super) static VIT_WIN_UNPART_BWD: KernelDef =
    KernelDef::generated("vit_win_unpart_bwd", &[R, RW], gen_vit_win_unpart_bwd);

/// All fixed kernel definitions in `kernels::vit`, for precompile registration.
pub(crate) static DEFS: &[&KernelDef] =
    &[&VIT_QKV_SPLIT, &VIT_QKV_PACK_BWD, &VIT_WIN_UNPART_FWD, &VIT_WIN_UNPART_BWD];

fn elem_alias(vec4: bool, f16: bool) -> &'static str {
    match (vec4, f16) {
        (true, false) => "vec4<f32>",
        (false, false) => "f32",
        (true, true) => "vec4<f16>",
        (false, true) => "f16",
    }
}

fn zero_expr(vec4: bool, f16: bool) -> &'static str {
    match (vec4, f16) {
        (true, false) => "vec4<f32>(0.0)",
        (false, false) => "0.0",
        (true, true) => "vec4<f16>(0.0h)",
        (false, true) => "0.0h",
    }
}

/// Unpacks the windowed layout's parameters (`pu(4u)` to `pu(10u)`).
pub(super) fn wgsl_window_params() -> &'static str {
    "  let num_win = pu(4u); let nw_w = pu(5u); let wh = pu(6u); let ww = pu(7u);\n\
     \x20 let gw = pu(8u); let num_reg = pu(9u); let seq_w = pu(10u);\n"
}

/// `src`: where the windowed layout keeps unit `j` of head `hi` for the spatial token `tok` of image `bi`.
pub(super) fn wgsl_window_src() -> &'static str {
    "    let sp = tok - num_reg; let y = sp / gw; let x = sp - y * gw;\n\
     \x20   let wy = y / wh; let ry = y - wy * wh; let wx = x / ww; let rx = x - wx * ww;\n\
     \x20   let wi = wy * nw_w + wx; let si = num_reg + ry * ww + rx;\n\
     \x20   let src = (((bi * num_win + wi) * heads + hi) * seq_w + si) * hd_u + j;\n"
}

fn gen_vit_qkv_split(spec: &Spec) -> String {
    gen_split(spec, false)
}

/// The QKV split, of `QKV + BIAS` when `bias` (`T_F16` and `B_F16` then give the two dtypes).
pub(super) fn gen_split(spec: &Spec, bias: bool) -> String {
    let vec4 = spec.get_bool("VEC4");
    let f16 = spec.is_f16();
    let windowed = spec.get_bool("WINDOWED");
    let mut s = String::with_capacity(1536);
    let outs = [("Q_OUT", "E"), ("K_OUT", "E"), ("V_OUT", "E")];
    if bias {
        s.push_str(&typed_io("E", "VE", Some("OUT"), f16 && spec.get_bool("T_F16"), vec4));
        s.push_str(&typed_io("EB", "VB", None, f16 && spec.get_bool("B_F16"), vec4));
        s.push_str(&emit_binds(&[("QKV", "E"), ("BIAS", "EB")], &outs));
    } else {
        let _ = writeln!(s, "alias E = {};", elem_alias(vec4, f16));
        s.push_str(&emit_binds(&[("QKV", "E")], &outs));
    }
    s.push_str(WGSL_MAIN_1D);
    s.push_str(
        "  let gid = linear_id(wid, nwg, lid, 256u);\n\
         \x20 if (gid >= pu(0u)) { return; }\n\
         \x20 let total_n = pu(1u); let heads = pu(2u); let hd_u = pu(3u); let c_u = heads * hd_u;\n\
         \x20 let j = gid % hd_u; let t0 = gid / hd_u;\n",
    );
    if windowed {
        s.push_str(
            "  let num_win = pu(4u); let nw_w = pu(5u); let wh = pu(6u); let ww = pu(7u);\n\
             \x20 let gw = pu(8u); let num_reg = pu(9u); let seq_w = pu(10u);\n\
             \x20 let si = t0 % seq_w; let t1 = t0 / seq_w;\n\
             \x20 let hi = t1 % heads; let bw = t1 / heads;\n\
             \x20 let bi = bw / num_win; let wi = bw - bi * num_win;\n\
             \x20 var src_tok = si;\n\
             \x20 if (si >= num_reg) {\n\
             \x20   let sp = si - num_reg; let ry = sp / ww; let rx = sp - ry * ww;\n\
             \x20   let wy = wi / nw_w; let wx = wi - wy * nw_w;\n\
             \x20   src_tok = num_reg + (wy * wh + ry) * gw + (wx * ww + rx);\n\
             \x20 }\n\
             \x20 let src_q = (bi * total_n + src_tok) * (3u * c_u) + hi * hd_u + j;\n",
        );
    } else {
        s.push_str(
            "  let ni = t0 % total_n; let t1 = t0 / total_n;\n\
             \x20 let hi = t1 % heads; let bi = t1 / heads;\n\
             \x20 let src_q = (bi * total_n + ni) * (3u * c_u) + hi * hd_u + j;\n",
        );
    }
    s.push_str(if bias {
        "  let bc = hi * hd_u + j;\n\
         \x20 Q_OUT[gid] = OUT(VE(QKV[src_q]) + VB(BIAS[bc]));\n\
         \x20 K_OUT[gid] = OUT(VE(QKV[src_q + c_u]) + VB(BIAS[bc + c_u]));\n\
         \x20 V_OUT[gid] = OUT(VE(QKV[src_q + 2u * c_u]) + VB(BIAS[bc + 2u * c_u]));\n\
         }\n"
    } else {
        "  Q_OUT[gid] = QKV[src_q];\n\
         \x20 K_OUT[gid] = QKV[src_q + c_u];\n\
         \x20 V_OUT[gid] = QKV[src_q + 2u * c_u];\n\
         }\n"
    });
    s
}

fn gen_vit_qkv_pack_bwd(spec: &Spec) -> String {
    let vec4 = spec.get_bool("VEC4");
    let f16 = spec.is_f16();
    let windowed = spec.get_bool("WINDOWED");
    let (has_dq, has_dk, has_dv) =
        (spec.get_bool("HAS_DQ"), spec.get_bool("HAS_DK"), spec.get_bool("HAS_DV"));
    let zero = zero_expr(vec4, f16);
    let mut s = String::with_capacity(2048);
    s.push_str(vec_prelude_for(spec));
    s.push_str(&emit_binds(&[("DQ", "E"), ("DK", "E"), ("DV", "E")], &[("D_QKV", "E")]));
    s.push_str(WGSL_MAIN_1D);
    s.push_str(
        "  let gid = linear_id(wid, nwg, lid, 256u);\n\
         \x20 if (gid >= pu(0u)) { return; }\n\
         \x20 let total_n = pu(1u); let heads = pu(2u); let hd_u = pu(3u); let c_u = heads * hd_u;\n\
         \x20 let j = gid % hd_u; let t0 = gid / hd_u;\n\
         \x20 let hi = t0 % heads; let bn = t0 / heads;\n\
         \x20 let bi = bn / total_n; let tok = bn - bi * total_n;\n\
         \x20 let dst_q = bn * (3u * c_u) + hi * hd_u + j;\n",
    );
    let q_direct = if has_dq { "DQ[src]" } else { zero };
    let k_direct = if has_dk { "DK[src]" } else { zero };
    let v_direct = if has_dv { "DV[src]" } else { zero };
    if !windowed {
        let _ = writeln!(
            s,
            "  let src = ((bi * heads + hi) * total_n + tok) * hd_u + j;\n\
             \x20 D_QKV[dst_q] = {q_direct};\n\
             \x20 D_QKV[dst_q + c_u] = {k_direct};\n\
             \x20 D_QKV[dst_q + 2u * c_u] = {v_direct};\n}}"
        );
        return s;
    }
    let _ = writeln!(
        s,
        "{}\
         \x20 if (tok >= num_reg) {{\n\
         {}\
         \x20   D_QKV[dst_q] = {q_direct};\n\
         \x20   D_QKV[dst_q + c_u] = {k_direct};\n\
         \x20   D_QKV[dst_q + 2u * c_u] = {v_direct};\n\
         \x20 }} else {{",
        wgsl_window_params(),
        wgsl_window_src(),
    );
    if has_dq {
        s.push_str("    var aq = vec4<f32>(0.0);\n");
    }
    if has_dk {
        s.push_str("    var ak = vec4<f32>(0.0);\n");
    }
    if has_dv {
        s.push_str("    var av = vec4<f32>(0.0);\n");
    }
    s.push_str(
        "    let base_bw = bi * num_win;\n\
         \x20   for (var wi = 0u; wi < num_win; wi += 1u) {\n\
         \x20     let src = (((base_bw + wi) * heads + hi) * seq_w + tok) * hd_u + j;\n",
    );
    if has_dq {
        s.push_str("      aq += V4(DQ[src]);\n");
    }
    if has_dk {
        s.push_str("      ak += V4(DK[src]);\n");
    }
    if has_dv {
        s.push_str("      av += V4(DV[src]);\n");
    }
    let q_acc = if has_dq { "OUT(aq)" } else { zero };
    let k_acc = if has_dk { "OUT(ak)" } else { zero };
    let v_acc = if has_dv { "OUT(av)" } else { zero };
    let _ = writeln!(
        s,
        "    }}\n\
         \x20   D_QKV[dst_q] = {q_acc};\n\
         \x20   D_QKV[dst_q + c_u] = {k_acc};\n\
         \x20   D_QKV[dst_q + 2u * c_u] = {v_acc};\n\
         \x20 }}\n}}"
    );
    s
}

fn gen_vit_win_unpart_fwd(spec: &Spec) -> String {
    let mut s = String::with_capacity(1536);
    s.push_str(vec_prelude_for(spec));
    s.push_str(&emit_binds(&[("IN_W", "E")], &[("OUT_T", "E")]));
    s.push_str(WGSL_MAIN_1D);
    s.push_str(
        "  let gid = linear_id(wid, nwg, lid, 256u);\n\
         \x20 if (gid >= pu(0u)) { return; }\n\
         \x20 let total_n = pu(1u); let c_u = pu(2u); let num_win = pu(3u); let nw_w = pu(4u);\n\
         \x20 let wh = pu(5u); let ww = pu(6u); let gw = pu(7u); let num_reg = pu(8u);\n\
         \x20 let seq_w = pu(9u); let inv_win = pf(10u);\n\
         \x20 let u = gid % c_u; let bn = gid / c_u;\n\
         \x20 let bi = bn / total_n; let tok = bn - bi * total_n;\n\
         \x20 if (tok >= num_reg) {\n\
         \x20   let sp = tok - num_reg; let y = sp / gw; let x = sp - y * gw;\n\
         \x20   let wy = y / wh; let ry = y - wy * wh; let wx = x / ww; let rx = x - wx * ww;\n\
         \x20   let wi = wy * nw_w + wx; let si = num_reg + ry * ww + rx;\n\
         \x20   OUT_T[gid] = IN_W[((bi * num_win + wi) * seq_w + si) * c_u + u];\n\
         \x20 } else {\n\
         \x20   var acc = vec4<f32>(0.0);\n\
         \x20   let base_bw = bi * num_win;\n\
         \x20   for (var wi = 0u; wi < num_win; wi += 1u) {\n\
         \x20     acc += V4(IN_W[((base_bw + wi) * seq_w + tok) * c_u + u]);\n\
         \x20   }\n\
         \x20   OUT_T[gid] = OUT(acc * inv_win);\n\
         \x20 }\n\
         }\n",
    );
    s
}

fn gen_vit_win_unpart_bwd(spec: &Spec) -> String {
    let vec4 = spec.get_bool("VEC4");
    let f16 = spec.is_f16();
    let g_f16 = f16 && spec.get_bool("G_F16");
    let out_f16 = f16 && spec.get_bool("OUT_F16");
    let mut s = String::with_capacity(1536);
    s.push_str(&typed_io("EG", "VG", None, g_f16, vec4));
    s.push_str(&typed_io("EO", "VO", Some("OUT_O"), out_f16, vec4));
    s.push_str(&emit_binds(&[("D_OUT", "EG")], &[("D_IN_W", "EO")]));
    let spatial_store = if g_f16 == out_f16 {
        "D_IN_W[gid] = D_OUT[(bi * total_n + src_tok) * c_u + u];"
    } else {
        "D_IN_W[gid] = OUT_O(VG(D_OUT[(bi * total_n + src_tok) * c_u + u]));"
    };
    let _ = write!(
        s,
        "{WGSL_MAIN_1D}\
         \x20 let gid = linear_id(wid, nwg, lid, 256u);\n\
         \x20 if (gid >= pu(0u)) {{ return; }}\n\
         \x20 let total_n = pu(1u); let c_u = pu(2u); let num_win = pu(3u); let nw_w = pu(4u);\n\
         \x20 let wh = pu(5u); let ww = pu(6u); let gw = pu(7u); let num_reg = pu(8u);\n\
         \x20 let seq_w = pu(9u); let inv_win = pf(10u);\n\
         \x20 let u = gid % c_u; let t0 = gid / c_u;\n\
         \x20 let si = t0 % seq_w; let bw = t0 / seq_w;\n\
         \x20 let bi = bw / num_win; let wi = bw - bi * num_win;\n\
         \x20 if (si < num_reg) {{\n\
         \x20   D_IN_W[gid] = OUT_O(VG(D_OUT[(bi * total_n + si) * c_u + u]) * inv_win);\n\
         \x20 }} else {{\n\
         \x20   let sp = si - num_reg; let ry = sp / ww; let rx = sp - ry * ww;\n\
         \x20   let wy = wi / nw_w; let wx = wi - wy * nw_w;\n\
         \x20   let src_tok = num_reg + (wy * wh + ry) * gw + (wx * ww + rx);\n\
         \x20   {spatial_store}\n\
         \x20 }}\n\
         }}\n"
    );
    s
}
