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
    s.push_str("  let gid = linear_id(wid, nwg, lid, 256u); if (gid >= pu(0u)) { return; } let total_n = pu(1u); let heads = pu(2u); let hd_u = pu(3u); let c_u = heads * hd_u; let j = gid % hd_u; let t0 = gid / hd_u;\n");
    s.push_str(if windowed {
        "  let num_win = pu(4u); let nw_w = pu(5u); let wh = pu(6u); let ww = pu(7u); let gw = pu(8u); let num_reg = pu(9u); let seq_w = pu(10u);
  let si = t0 % seq_w; let t1 = t0 / seq_w; let hi = t1 % heads; let bw = t1 / heads; let bi = bw / num_win; let wi = bw - bi * num_win; var src_tok = si;
  if (si >= num_reg) { let sp = si - num_reg; let ry = sp / ww; let rx = sp - ry * ww; let wy = wi / nw_w; let wx = wi - wy * nw_w; src_tok = num_reg + (wy * wh + ry) * gw + (wx * ww + rx); }
  let src_q = (bi * total_n + src_tok) * (3u * c_u) + hi * hd_u + j;\n"
    } else {
        "  let ni = t0 % total_n; let t1 = t0 / total_n; let hi = t1 % heads; let bi = t1 / heads; let src_q = (bi * total_n + ni) * (3u * c_u) + hi * hd_u + j;\n"
    });
    s.push_str(if bias {
        "  let bc = hi * hd_u + j; Q_OUT[gid] = OUT(VE(QKV[src_q]) + VB(BIAS[bc])); K_OUT[gid] = OUT(VE(QKV[src_q + c_u]) + VB(BIAS[bc + c_u])); V_OUT[gid] = OUT(VE(QKV[src_q + 2u * c_u]) + VB(BIAS[bc + 2u * c_u]));\n}\n"
    } else {
        "  Q_OUT[gid] = QKV[src_q]; K_OUT[gid] = QKV[src_q + c_u]; V_OUT[gid] = QKV[src_q + 2u * c_u];\n}\n"
    });
    s
}

fn gen_vit_qkv_pack_bwd(spec: &Spec) -> String {
    let (vec4, f16, windowed) = (spec.get_bool("VEC4"), spec.is_f16(), spec.get_bool("WINDOWED"));
    let (has_dq, has_dk, has_dv) =
        (spec.get_bool("HAS_DQ"), spec.get_bool("HAS_DK"), spec.get_bool("HAS_DV"));
    let zero = zero_expr(vec4, f16);
    let mut s = String::with_capacity(2048);
    s.push_str(vec_prelude_for(spec));
    s.push_str(&emit_binds(&[("DQ", "E"), ("DK", "E"), ("DV", "E")], &[("D_QKV", "E")]));
    s.push_str(WGSL_MAIN_1D);
    s.push_str("  let gid = linear_id(wid, nwg, lid, 256u); if (gid >= pu(0u)) { return; } let total_n = pu(1u); let heads = pu(2u); let hd_u = pu(3u); let c_u = heads * hd_u; let j = gid % hd_u; let t0 = gid / hd_u; let hi = t0 % heads; let bn = t0 / heads; let bi = bn / total_n; let tok = bn - bi * total_n; let dst_q = bn * (3u * c_u) + hi * hd_u + j;\n");
    let [q_direct, k_direct, v_direct] = [(has_dq, "DQ[src]"), (has_dk, "DK[src]"), (has_dv, "DV[src]")]
        .map(|(on, e)| if on { e } else { zero });
    if !windowed {
        let _ = writeln!(
            s,
            "  let src = ((bi * heads + hi) * total_n + tok) * hd_u + j; D_QKV[dst_q] = {q_direct}; D_QKV[dst_q + c_u] = {k_direct}; D_QKV[dst_q + 2u * c_u] = {v_direct};\n}}"
        );
        return s;
    }
    let _ = writeln!(
        s,
        "{}  if (tok >= num_reg) {{\n{}    D_QKV[dst_q] = {q_direct}; D_QKV[dst_q + c_u] = {k_direct}; D_QKV[dst_q + 2u * c_u] = {v_direct};\n  }} else {{",
        wgsl_window_params(),
        wgsl_window_src(),
    );
    for (on, a) in [(has_dq, "aq"), (has_dk, "ak"), (has_dv, "av")] {
        if on {
            let _ = writeln!(s, "    var {a} = vec4<f32>(0.0);");
        }
    }
    s.push_str("    let base_bw = bi * num_win; for (var wi = 0u; wi < num_win; wi += 1u) { let src = (((base_bw + wi) * heads + hi) * seq_w + tok) * hd_u + j;\n");
    for (on, a, b) in [(has_dq, "aq", "DQ"), (has_dk, "ak", "DK"), (has_dv, "av", "DV")] {
        if on {
            let _ = writeln!(s, "      {a} += V4({b}[src]);");
        }
    }
    let [q_acc, k_acc, v_acc] = [(has_dq, "OUT(aq)"), (has_dk, "OUT(ak)"), (has_dv, "OUT(av)")]
        .map(|(on, e)| if on { e } else { zero });
    let _ = writeln!(
        s,
        "    }}\n    D_QKV[dst_q] = {q_acc}; D_QKV[dst_q + c_u] = {k_acc}; D_QKV[dst_q + 2u * c_u] = {v_acc};\n  }}\n}}"
    );
    s
}

fn gen_vit_win_unpart_fwd(spec: &Spec) -> String {
    format!(
        "{}{}{WGSL_MAIN_1D}  let gid = linear_id(wid, nwg, lid, 256u); if (gid >= pu(0u)) {{ return; }}
  let total_n = pu(1u); let c_u = pu(2u); let num_win = pu(3u); let nw_w = pu(4u); let wh = pu(5u); let ww = pu(6u); let gw = pu(7u); let num_reg = pu(8u); let seq_w = pu(9u); let inv_win = pf(10u);
  let u = gid % c_u; let bn = gid / c_u; let bi = bn / total_n; let tok = bn - bi * total_n;
  if (tok >= num_reg) {{ let sp = tok - num_reg; let y = sp / gw; let x = sp - y * gw; let wy = y / wh; let ry = y - wy * wh; let wx = x / ww; let rx = x - wx * ww; let wi = wy * nw_w + wx; let si = num_reg + ry * ww + rx; OUT_T[gid] = IN_W[((bi * num_win + wi) * seq_w + si) * c_u + u]; }}
  else {{ var acc = vec4<f32>(0.0); let base_bw = bi * num_win; for (var wi = 0u; wi < num_win; wi += 1u) {{ acc += V4(IN_W[((base_bw + wi) * seq_w + tok) * c_u + u]); }} OUT_T[gid] = OUT(acc * inv_win); }}\n}}\n",
        vec_prelude_for(spec),
        emit_binds(&[("IN_W", "E")], &[("OUT_T", "E")]),
    )
}

fn gen_vit_win_unpart_bwd(spec: &Spec) -> String {
    let (vec4, f16) = (spec.get_bool("VEC4"), spec.is_f16());
    let (g_f16, out_f16) = (f16 && spec.get_bool("G_F16"), f16 && spec.get_bool("OUT_F16"));
    let spatial_store = if g_f16 == out_f16 {
        "D_IN_W[gid] = D_OUT[(bi * total_n + src_tok) * c_u + u];"
    } else {
        "D_IN_W[gid] = OUT_O(VG(D_OUT[(bi * total_n + src_tok) * c_u + u]));"
    };
    format!(
        "{}{}{}{WGSL_MAIN_1D}  let gid = linear_id(wid, nwg, lid, 256u); if (gid >= pu(0u)) {{ return; }}
  let total_n = pu(1u); let c_u = pu(2u); let num_win = pu(3u); let nw_w = pu(4u); let wh = pu(5u); let ww = pu(6u); let gw = pu(7u); let num_reg = pu(8u); let seq_w = pu(9u); let inv_win = pf(10u);
  let u = gid % c_u; let t0 = gid / c_u; let si = t0 % seq_w; let bw = t0 / seq_w; let bi = bw / num_win; let wi = bw - bi * num_win;
  if (si < num_reg) {{ D_IN_W[gid] = OUT_O(VG(D_OUT[(bi * total_n + si) * c_u + u]) * inv_win); }}
  else {{ let sp = si - num_reg; let ry = sp / ww; let rx = sp - ry * ww; let wy = wi / nw_w; let wx = wi - wy * nw_w; let src_tok = num_reg + (wy * wh + ry) * gw + (wx * ww + rx); {spatial_store} }}\n}}\n",
        typed_io("EG", "VG", None, g_f16, vec4),
        typed_io("EO", "VO", Some("OUT_O"), out_f16, vec4),
        emit_binds(&[("D_OUT", "EG")], &[("D_IN_W", "EO")]),
    )
}
