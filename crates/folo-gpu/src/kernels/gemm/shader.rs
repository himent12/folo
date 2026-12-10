//! WGSL generator for the tiled GEMM and implicit-GEMM convolution kernels, plus shared WGSL emitters reused
//! by [`crate::kernels::coop::shader`].

use std::fmt::Write as _;

use crate::kernels::{UNARY_FN, conv, gemm_cat};
use crate::pipeline::Spec;

pub(crate) fn wgsl_ty(f16: bool, vec: bool) -> &'static str {
    match (f16, vec) {
        (false, false) => "f32",
        (false, true) => "vec4<f32>",
        (true, false) => "f16",
        (true, true) => "vec4<f16>",
    }
}

/// Computes `(inner, total)` load units for a `(rows, cols)` tile with `(vec, trans)`.
pub(crate) fn load_dims(vec: bool, trans: bool, rows: u32, cols: u32) -> (u32, u32) {
    let inner = if trans { rows } else { cols };
    if vec { (inner / 4, rows * cols / 4) } else { (inner, rows * cols) }
}

/// Column-broadcast bias expression `vec4<f32>(...)` for `BIAS_KIND == 2`.
pub(crate) fn bias_col_vec4(arr: &str, check_n: bool) -> String {
    let b = |k: u32| {
        if check_n {
            format!("f32({arr}[offBias + min(col + {k}u, N - 1u)])")
        } else {
            format!("f32({arr}[offBias + col + {k}u])")
        }
    };
    format!("vec4<f32>({}, {}, {}, {})", b(0), b(1), b(2), b(3))
}

/// Decoded specialisation options shared by [`gen_gemm`] and [`crate::kernels::coop::shader::gen_coop`].
pub(crate) struct CommonSpec {
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub va: bool,
    pub vb: bool,
    pub vc: bool,
    pub ta: bool,
    pub tb: bool,
    pub check_m: bool,
    pub check_n: bool,
    pub check_k: bool,
    pub mode: u32,
    pub phase: bool,
    pub subpixel: bool,
    pub per_img: bool,
    pub split: bool,
    pub tap_mask: bool,
    pub dx_tap_mask: bool,
    pub phase_tap_mask: bool,
    pub sites: bool,
    pub bias: u32,
    pub cat: u32,
    pub has_res: bool,
    pub up2x: bool,
}

impl CommonSpec {
    pub(crate) fn decode(spec: &Spec, def_bk: u32) -> Self {
        let (check, mode) = (spec.get_bool("CHECK"), spec.get_u32("CONV_MODE", 0));
        let phase = mode == 2 && spec.get_bool("PHASE");
        let split = spec.get_bool("SPLIT");
        let sites = mode == 1 && spec.get_bool("SITES");
        let cat = spec.get_u32("CAT", 1);
        let taps = spec.get_u32("KH", 1).saturating_mul(spec.get_u32("KW", 1));
        let ptaps = spec.get_u32("PTH", 1).saturating_mul(spec.get_u32("PTW", 1));
        Self {
            bm: spec.get_u32("BM", 128),
            bn: spec.get_u32("BN", 128),
            bk: spec.get_u32("BK", def_bk),
            va: spec.get_bool("VEC_A"),
            vb: spec.get_bool("VEC_B"),
            vc: spec.get_bool("VEC_C"),
            ta: spec.get_bool("TRANS_A"),
            tb: spec.get_bool("TRANS_B"),
            check_m: check || spec.get_bool("CHECK_M"),
            check_n: check || spec.get_bool("CHECK_N"),
            check_k: check || spec.get_bool("CHECK_K"),
            mode,
            phase,
            subpixel: mode == 1 && spec.get_bool("SUBPIXEL"),
            per_img: mode == 3 && spec.get_bool("PER_IMG"),
            split,
            tap_mask: mode == 1 && (1..=32).contains(&taps),
            dx_tap_mask: mode == 2
                && !phase
                && spec.get_u32("SH", 1) == 1
                && spec.get_u32("SW", 1) == 1
                && (1..=32).contains(&taps),
            phase_tap_mask: phase && (1..=32).contains(&ptaps),
            sites,
            bias: spec.get_u32("BIAS_KIND", 0),
            cat,
            has_res: spec.get_bool("HAS_RESIDUAL") && !split && !sites && cat == 1,
            up2x: mode == 1 && spec.get_bool("UP2X"),
        }
    }
}

/// Emits shared `UNARY_FN`, optional `PHASE_PIXEL`, storage bindings, and optional `CAT`/`SITES`/`RES` helpers.
pub(crate) fn emit_bindings(
    s: &mut String,
    c: &CommonSpec,
    prefix: &str,
    names: [&str; 4],
    tys: [&str; 4],
    cat_b_ty: &str,
    res_name: &str,
) {
    s.push_str(UNARY_FN);
    if c.phase {
        s.push_str(conv::PHASE_PIXEL);
    }
    let _ = writeln!(
        s,
        "{prefix}@group(0) @binding(1) var<storage, read> {}: array<{}>;\n\
         @group(0) @binding(2) var<storage, read> {}: array<{}>;\n\
         @group(0) @binding(3) var<storage, read> {}: array<{}>;\n\
         @group(0) @binding(4) var<storage, read_write> {}: array<{}>;",
        names[0], tys[0], names[1], tys[1], names[2], tys[2], names[3], tys[3]
    );
    if c.cat > 1 {
        s.push_str(&gemm_cat::cat_source(c.cat, names[1], cat_b_ty, c.vb && c.mode == 0));
    }
    if c.sites {
        s.push_str(conv::SITES_BINDING);
    }
    if c.has_res {
        let _ = writeln!(s, "@group(0) @binding(5) var<storage, read> {res_name}: array<{}>;", tys[3]);
    }
}

pub(crate) fn emit_header_offsets(s: &mut String, c: &CommonSpec) {
    let split_hdr = if c.split {
        "  let S = pu(28u); let zz = wid.z / S; let sidx = wid.z % S; let b1 = zz / pu(6u); let b2 = zz % pu(6u);\n\
         \x20 let kbeg = sidx * pu(29u); let K = min(pu(2u), kbeg + pu(29u));\n\
         \x20 let offC = pu(14u) + b1 * pu(15u) + b2 * pu(16u) + sidx * pu(30u);\n"
    } else {
        "  let b1 = wid.z / pu(6u); let b2 = wid.z % pu(6u); let kbeg = 0u; let K = pu(2u);\n\
         \x20 let offC = pu(14u) + b1 * pu(15u) + b2 * pu(16u);\n"
    };
    let _ = writeln!(
        s,
        "  let M = pu(0u); let N = pu(1u); let lda = pu(3u); let ldb = pu(4u); let ldc = pu(5u);\n{split_hdr}\
         \x20 let offA = pu(8u) + b1 * pu(9u) + b2 * pu(10u); let offB = pu(11u) + b1 * pu(12u) + b2 * pu(13u);\n\
         \x20 let offBias = pu(18u) + b1 * pu(19u) + b2 * pu(20u);\n  let m0 = wid.y * {}u; let n0 = wid.x * {}u;",
        c.bm, c.bn
    );
    if c.sites {
        s.push_str(conv::SITES_LIVE);
    }
}

pub(crate) fn emit_conv_setup(
    s: &mut String,
    c: &CommonSpec,
    spec: &Spec,
    b_inner: &str,
    base_var: &str,
    wb: Option<&conv::WgradPlan>,
) {
    let (kh, kw, dh, dw) =
        (spec.get_u32("KH", 1), spec.get_u32("KW", 1), spec.get_u32("DH", 1), spec.get_u32("DW", 1));
    match c.mode {
        1 => {
            s.push_str("  let IH = pu(24u); let IW = pu(25u); let OW = pu(27u);\n");
            if c.up2x {
                let _ = writeln!(
                    s,
                    "  let cj = n0 + {b_inner}; let cjok = cj < N;\n\
                     \x20 let coh = cj / OW; let cow = cj % OW;\n\
                     \x20 let cih0 = i32(coh) - i32(1u - (b2 >> 1u)); let ciw0 = i32(cow) - i32(1u - (b2 & 1u));"
                );
            } else {
                s.push_str(&conv::forward_column(b_inner, c.sites));
            }
            if c.tap_mask {
                let prefix = if c.cat > 1 { "" } else { "offB + " };
                s.push_str(&conv::tap_mask_setup_with(
                    kh,
                    kw,
                    dh,
                    dw,
                    ("cih0", "ciw0", "+", "IH", "IW"),
                    base_var,
                    prefix,
                    "let IHW = IH * IW; let DHIW = DH * IW;",
                ));
            }
        }
        2 if c.phase => {
            let _ = writeln!(
                s,
                "  let OH = pu(26u); let OW = pu(27u); let WR = pu(33u); let cj = n0 + {b_inner}; let cjok = cj < N;\n  let ca = pi(30u) + i32(cj / WR); let cb = pi(31u) + i32(cj % WR);"
            );
            if c.phase_tap_mask {
                s.push_str(&conv::tap_mask_setup(
                    spec.get_u32("PTH", 1),
                    spec.get_u32("PTW", 1),
                    1,
                    1,
                    ("ca", "cb", "-", "OH", "OW"),
                    "pbase",
                    "let OHW = OH * OW;",
                ));
            }
        }
        2 => {
            let _ = writeln!(
                s,
                "  let IW = pu(25u); let OH = pu(26u); let OW = pu(27u); let cj = n0 + {b_inner}; let cjok = cj < N;\n  let cih = i32(cj / IW) + PH; let ciw = i32(cj % IW) + PW;"
            );
            if c.dx_tap_mask {
                s.push_str(&conv::tap_mask_setup(
                    kh,
                    kw,
                    dh,
                    dw,
                    ("cih", "ciw", "-", "OH", "OW"),
                    base_var,
                    "let OHW = OH * OW; let DHOW = DH * OW;",
                ));
            }
        }
        3 => {
            s.push_str(&conv::weight_grad_dims(spec));
            if !c.per_img {
                s.push_str("  let SAN = pu(32u); let SBN = pu(33u);\n");
            }
            if let Some(wb) = wb {
                let _ = writeln!(s, "  let wl = tid % {0}u; let wq = tid / {0}u;", wb.run);
                s.push_str(&conv::wgrad_b_setup(wb, c.per_img));
            }
        }
        _ => {}
    }
}

fn guarded_assign(c1: Option<&str>, c2: Option<&str>, dst: &str, val: &str, zero: &str) -> String {
    match (c1, c2) {
        (Some(a), Some(b)) => {
            format!("    if ({a} && {b}) {{ {dst} = {val}; }} else {{ {dst} = {zero}; }}\n")
        }
        (Some(a), None) | (None, Some(a)) => {
            format!("    if ({a}) {{ {dst} = {val}; }} else {{ {dst} = {zero}; }}\n")
        }
        (None, None) => format!("    {dst} = {val};\n"),
    }
}

fn plain_idx(
    vec: bool,
    trans: bool,
    (off, ld, r0, r_lim, c0, c_lim): (&str, &str, &str, &str, &str, &str),
    (o, i): (&str, &str),
) -> (String, String, String) {
    let (ro, ci) = if trans { (c0, r0) } else { (r0, c0) };
    let idx = if vec {
        format!("({off} / 4u) + ({ro} + {o}) * ({ld} / 4u) + (({ci} >> 2u) + {i})")
    } else {
        format!("{off} + ({ro} + {o}) * {ld} + {ci} + {i}")
    };
    let i_sc = if vec { format!("{i} * 4u") } else { i.into() };
    if trans {
        (idx, format!("{r0} + {i_sc} < {r_lim}"), format!("{c0} + {o} < {c_lim}"))
    } else {
        (idx, format!("{r0} + {o} < {r_lim}"), format!("{c0} + {i_sc} < {c_lim}"))
    }
}

fn wrap_cast(cast: &str, e: String) -> String {
    if cast.is_empty() { e } else { format!("{cast}({e})") }
}

pub(crate) fn a_load_stmt(
    c: &CommonSpec,
    (o, i): (&str, &str),
    (arr, dst, cast, zero): (&str, &str, &str, &str),
) -> String {
    let (idx, m_c, k_c) = if c.mode == 3 && !c.per_img && !c.ta {
        let (k_off, div4) = if c.va { (format!("k0 + {i} * 4u"), "/ 4u") } else { (format!("k0 + {i}"), "") };
        (
            format!("(offA + (({k_off}) / OHOW) * SAN + (m0 + {o}) * OHOW + ({k_off}) % OHOW) {div4}"),
            format!("m0 + {o} < M"),
            format!("{k_off} < K"),
        )
    } else {
        plain_idx(c.va, c.ta, ("offA", "lda", "m0", "M", "k0", "K"), (o, i))
    };
    guarded_assign(
        c.check_m.then_some(m_c.as_str()),
        c.check_k.then_some(k_c.as_str()),
        dst,
        &wrap_cast(cast, format!("{arr}[{idx}]")),
        zero,
    )
}

pub(crate) fn b_load_stmt(
    c: &CommonSpec,
    (o, i): (&str, &str),
    (arr, base, dst, cast, zero): (&str, &str, &str, &str, &str),
) -> String {
    let kcheck = if c.check_k { "k < K && " } else { "" };
    match c.mode {
        1 if c.tap_mask && c.cat > 1 => format!(
            "    {{ let k = k0 + {o}; let ch = k / (KH * KW); let r = k - ch * (KH * KW);\n\
             \x20     if ({kcheck}((vm >> r) & 1u) != 0u) {{ {dst} = {}; }} else {{ {dst} = {zero}; }} }}\n",
            wrap_cast(cast, format!("cat_b(ch, {base} + (r / KW) * DHIW + (r % KW) * DW, b1)")),
        ),
        1 if c.tap_mask => conv::tap_mask_load(
            (arr, base, dst, cast, zero, o),
            ("KH * KW", "ch * IHW + (r / KW) * DHIW + (r % KW) * DW"),
            c.check_k,
        ),
        1 if c.cat > 1 => format!(
            "    {{ let k = k0 + {o}; let ci = k / (KH * KW); let r = k % (KH * KW);\n\
             \x20     let ih = cih0 + i32((r / KW) * DH); let iw = ciw0 + i32((r % KW) * DW);\n\
             \x20     if (cjok && {kcheck}ih >= 0 && ih < i32(IH) && iw >= 0 && iw < i32(IW)) {{ {dst} = {}; }} else {{ {dst} = {zero}; }} }}\n",
            wrap_cast(cast, "cat_b(ci, u32(ih) * IW + u32(iw), b1)".into()),
        ),
        1 => format!(
            "    {{ let k = k0 + {o}; let ci = k / (KH * KW); let r = k % (KH * KW);\n\
             \x20     let ih = cih0 + i32((r / KW) * DH); let iw = ciw0 + i32((r % KW) * DW);\n\
             \x20     if (cjok && {kcheck}ih >= 0 && ih < i32(IH) && iw >= 0 && iw < i32(IW)) {{ {dst} = {}; }} else {{ {dst} = {zero}; }} }}\n",
            wrap_cast(cast, format!("{arr}[offB + (ci * IH + u32(ih)) * IW + u32(iw)]"))
        ),
        2 if c.phase_tap_mask => conv::tap_mask_load(
            (arr, "pbase", dst, cast, zero, o),
            ("PTH * PTW", "ch * OHW - (r / PTW) * OW - (r % PTW)"),
            c.check_k,
        ),
        2 if c.phase => format!(
            "    {{ let k = k0 + {o}; let co = k / (PTH * PTW); let r = k % (PTH * PTW); let oh = ca - i32(r / PTW); let ow = cb - i32(r % PTW); var v = {zero};\n\
             \x20     if (cjok && {kcheck}oh >= 0 && ow >= 0 && oh < i32(OH) && ow < i32(OW)) {{ v = {}; }} {dst} = v; }}\n",
            wrap_cast(cast, format!("{arr}[offB + (co * OH + u32(oh)) * OW + u32(ow)]"))
        ),
        2 if c.dx_tap_mask => conv::tap_mask_load(
            (arr, base, dst, cast, zero, o),
            ("KH * KW", "ch * OHW - (r / KW) * DHOW - (r % KW) * DW"),
            c.check_k,
        ),
        2 => format!(
            "    {{ let k = k0 + {o}; let co = k / (KH * KW); let r = k % (KH * KW); let th = cih - i32((r / KW) * DH); let tw = ciw - i32((r % KW) * DW); var v = {zero};\n\
             \x20     if (cjok && {kcheck}th >= 0 && tw >= 0) {{ let uh = u32(th); let uw = u32(tw); if (uh % SH == 0u && uw % SW == 0u && uh / SH < OH && uw / SW < OW) {{ v = {}; }} }} {dst} = v; }}\n",
            wrap_cast(cast, format!("{arr}[offB + (co * OH + uh / SH) * OW + uw / SW]"))
        ),
        _ => {
            let (idx, k_c, n_c) = plain_idx(c.vb, c.tb, ("offB", "ldb", "k0", "K", "n0", "N"), (o, i));
            let fetch = match (c.cat > 1, c.vb) {
                (true, true) => format!("cat_b(k0 + {o}, (n0 >> 2u) + {i}, b1)"),
                (true, false) => format!("cat_b(k0 + {o}, n0 + {i}, b1)"),
                (false, _) => format!("{arr}[{idx}]"),
            };
            guarded_assign(
                c.check_k.then_some(k_c.as_str()),
                c.check_n.then_some(n_c.as_str()),
                dst,
                &wrap_cast(cast, fetch),
                zero,
            )
        }
    }
}

/// Adds residual buffer `arr` into `v: vec4<f32>` in F32 registers before activation and final store.
pub(crate) fn emit_res_add(s: &mut String, ind: &str, arr: &str, vc: bool, check_n: bool) {
    if vc {
        let (g, e) = if check_n { ("if (col < N) { ", " }") } else { ("", "") };
        let _ = writeln!(s, "{ind}{g}v += vec4<f32>({arr}[(offC + row * ldc + col) / 4u]);{e}");
        return;
    }
    for c in 0..4 {
        let (g, e) = if check_n { (format!("if (col + {c}u < N) {{ "), " }") } else { (String::new(), "") };
        let _ = writeln!(s, "{ind}{g}v[{c}] += f32({arr}[offC + row * ldc + col + {c}u]);{e}");
    }
}

pub(crate) fn emit_c_store(
    s: &mut String,
    (ind, arr, v_expr): (&str, &str, &str),
    s_cast: impl Fn(usize) -> String,
    (vc, check_n, phase, up2x): (bool, bool, bool, bool),
) {
    if vc {
        let (g, e) = if check_n { ("if (col < N) { ", " }") } else { ("", "") };
        let _ = writeln!(s, "{ind}{g}{arr}[(offC + row * ldc + col) / 4u] = {v_expr};{e}");
        return;
    }
    if up2x {
        let _ = writeln!(
            s,
            "{ind}var uy = col / OW; var ux = col - uy * OW; let uqy = b2 >> 1u; let uqx = b2 & 1u; let uw2 = OW * 2u;"
        );
        for c in 0..4 {
            let (g, e) =
                if check_n { (format!("if (col + {c}u < N) {{ "), " }") } else { (String::new(), "") };
            let _ = writeln!(
                s,
                "{ind}{g}{arr}[offC + row * ldc + (uy * 2u + uqy) * uw2 + ux * 2u + uqx] = {};{e}",
                s_cast(c)
            );
            if c < 3 {
                let _ = writeln!(s, "{ind}ux += 1u; if (ux == OW) {{ ux = 0u; uy += 1u; }}");
            }
        }
        return;
    }
    if phase {
        let _ = writeln!(s, "{ind}var pp = ppix_at(col);");
    }
    for c in 0..4 {
        let at = if phase { "ppix_off(pp)".into() } else { format!("col + {c}u") };
        let (g, e) = if check_n { (format!("if (col + {c}u < N) {{ "), " }") } else { (String::new(), "") };
        let _ = writeln!(s, "{ind}{g}{arr}[offC + row * ldc + {at}] = {};{e}", s_cast(c));
        if phase && c < 3 {
            let _ = writeln!(s, "{ind}ppix_next(&pp);");
        }
    }
}

struct Plan {
    vec: bool,
    inner: u32,
    count: u32,
    step: u32,
}
fn plan(vec: bool, trans: bool, rows: u32, cols: u32, threads: u32) -> Plan {
    let (inner, total) = load_dims(vec, trans, rows, cols);
    Plan { vec, inner, count: total / threads, step: threads / inner }
}

fn emit_wg_store(
    st: &mut String,
    p: &Plan,
    (arr, reg, i_var, o_var): (&str, &str, &str, &str),
    k0s: u32,
    (row_is_inner, tile_vec): (bool, bool),
) {
    for u in 0..p.count {
        let o = format!("({o_var} + {}u)", u * p.step);
        match (p.vec, row_is_inner, tile_vec) {
            (true, false, true) => {
                let _ = writeln!(st, "    {arr}[{k0s}u + {o}][{i_var}] = {reg}[{u}];");
            }
            (true, false, false) => {
                for k in 0..4 {
                    let _ = writeln!(st, "    {arr}[{k0s}u + {o}][{i_var} * 4u + {k}u] = {reg}[{u}][{k}];");
                }
            }
            (true, true, _) => {
                for k in 0..4 {
                    let _ = writeln!(st, "    {arr}[{k0s}u + {i_var} * 4u + {k}u][{o}] = {reg}[{u}][{k}];");
                }
            }
            (false, false, _) => {
                let _ = writeln!(st, "    {arr}[{k0s}u + {o}][{i_var}] = {reg}[{}][{}];", u / 4, u % 4);
            }
            (false, true, _) => {
                let _ = writeln!(st, "    {arr}[{k0s}u + {i_var}][{o}] = {reg}[{}][{}];", u / 4, u % 4);
            }
        }
    }
}

pub(crate) fn gen_gemm(spec: &Spec) -> String {
    let c = CommonSpec::decode(spec, 16);
    let (tm, tn, f16) = (spec.get_u32("TM", 8), spec.get_u32("TN", 8), spec.is_f16());
    let (c_f16, wgx, wgy, conv_mode) = (f16 && !spec.get_bool("OUT_F32"), c.bn / tn, c.bm / tm, c.mode != 0);
    let threads = wgx * wgy;
    let pa = plan(c.va, c.ta, c.bm, c.bk, threads);
    let pb = plan(c.vb, c.tb, c.bk, c.bn, threads);
    let (as_vec, bs_vec) = (pa.vec && c.ta, !conv_mode && pb.vec && !c.tb);
    let b_pad = if c.mode == 3 && spec.get_bool("WG_PAD") {
        4
    } else if c.tb || c.mode == 3 {
        1
    } else {
        0
    };
    let (at, aw) = if as_vec { ("vec4<f32>", c.bm / 4) } else { ("f32", c.bm + 1) };
    let (bt, bw) = if bs_vec { ("vec4<f32>", c.bn / 4) } else { ("f32", c.bn + b_pad) };

    let mut s = String::with_capacity(32 * 1024);
    emit_bindings(
        &mut s,
        &c,
        "",
        ["A", "B", "BIAS", "C"],
        [wgsl_ty(f16, c.va), wgsl_ty(f16, c.vb && !conv_mode), "T", wgsl_ty(c_f16, c.vc)],
        wgsl_ty(f16, c.vb && !conv_mode),
        "RES",
    );
    let tx_ty = if wgx == 16 && wgy == 4 {
        "  let warp = tid >> 5u; let lane = tid & 31u; let ty = lane >> 3u; let tx = warp * 8u + (lane & 7u);\n"
    } else if wgx == 16 && wgy >= 8 && wgy.is_multiple_of(4) {
        "  let warp = tid >> 5u; let lane = tid & 31u; let ty = (warp >> 1u) * 4u + (lane >> 3u); let tx = (warp & 1u) * 8u + (lane & 7u);\n"
    } else {
        "  let tx = lid3.x; let ty = lid3.y;\n"
    };
    let _ = writeln!(
        s,
        "var<workgroup> As: array<array<{at}, {aw}>, {}>;\nvar<workgroup> Bs: array<array<{bt}, {bw}>, {}>;\n\
         @compute @workgroup_size({wgx}, {wgy}, 1)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid3: vec3<u32>) {{\n\
         \x20 let tid = lid3.y * {wgx}u + lid3.x;\n{tx_ty}",
        2 * c.bk,
        2 * c.bk
    );
    emit_header_offsets(&mut s, &c);
    let _ = writeln!(
        s,
        "  let ai = tid % {}u; let ao = tid / {}u; let bi = tid % {}u; let bo = tid / {}u;",
        pa.inner, pa.inner, pb.inner, pb.inner
    );
    let wb =
        (c.mode == 3).then(|| conv::wgrad_b_units(threads, c.bk, c.bn, spec.get_u32("WG_RUN", c.bk.min(16))));
    emit_conv_setup(&mut s, &c, spec, "bi", "cbase", wb.as_ref());
    let _ = writeln!(
        s,
        "  var ra: array<vec4<f32>, {}>; var rb: array<vec4<f32>, {}>;",
        pa.count.div_ceil(if pa.vec { 1 } else { 4 }).max(1),
        pb.count.div_ceil(if pb.vec { 1 } else { 4 }).max(1)
    );
    for i in 0..tm {
        for j in 0..tn / 4 {
            let _ = writeln!(s, "  var acc_{i}_{j} = vec4<f32>(0.0);");
        }
    }
    for i in (0..tm / 4).filter(|_| !as_vec) {
        let _ = writeln!(s, "  let ac{i} = (ty + {}u) * 4u;", i * wgy);
    }
    for j in (0..tn / 4).filter(|_| !bs_vec) {
        let _ = writeln!(s, "  let bc{j} = (tx + {}u) * 4u;", j * wgx);
    }
    let _ = writeln!(
        s,
        "  let nt = select(0u, (K - kbeg + BK - 1u) / BK, {});",
        if c.sites { "kbeg < K && n0 < live" } else { "kbeg < K" }
    );

    let mut load = String::new();
    let reg_slot = |vec: bool, u: u32, r: &str| {
        if vec { format!("{r}[{u}]") } else { format!("{r}[{}][{}]", u / 4, u % 4) }
    };
    let cast_zero = |vec: bool| if vec { ("vec4<f32>", "vec4<f32>(0.0)") } else { ("f32", "0.0") };
    let (ac, az) = cast_zero(pa.vec);
    for u in 0..pa.count {
        let dst = reg_slot(pa.vec, u, "ra");
        load.push_str(&a_load_stmt(&c, (&format!("(ao + {}u)", u * pa.step), "ai"), ("A", &dst, ac, az)));
    }
    if let Some(wb) = &wb {
        load.push_str(&conv::wgrad_b_load(
            wb,
            "B",
            |u| format!("rb[{}][{}]", u / 4, u % 4),
            "f32",
            "0.0",
            c.per_img,
            (c.check_k, c.check_n),
        ));
    }
    let (bc, bz) = cast_zero(pb.vec && !conv_mode);
    for u in (0..pb.count).filter(|_| c.mode != 3) {
        let dst = reg_slot(pb.vec, u, "rb");
        load.push_str(&b_load_stmt(
            &c,
            (&format!("(bo + {}u)", u * pb.step), "bi"),
            ("B", "cbase", &dst, bc, bz),
        ));
    }

    let store = |sb: u32| -> String {
        let (mut st, k0s) = (String::new(), sb * c.bk);
        emit_wg_store(&mut st, &pa, ("As", "ra", "ai", "ao"), k0s, (!c.ta, as_vec));
        for (u, (run, w)) in wb.iter().flat_map(|wb| wb.units.iter().map(move |w| (wb.run, w))).enumerate() {
            let _ =
                writeln!(st, "    Bs[{k0s}u + {} * {run}u + wl][{}] = rb[{}][{}];", w.kq, w.jj, u / 4, u % 4);
        }
        if c.mode != 3 {
            emit_wg_store(&mut st, &pb, ("Bs", "rb", "bi", "bo"), k0s, (c.tb, bs_vec));
        }
        st
    };

    let compute = |sb: u32| -> String {
        let mut out = String::new();
        let read4 = |a: &str, r: u32, col: &str| {
            format!(
                "vec4<f32>({a}[{r}u][{col}], {a}[{r}u][{col} + 1u], {a}[{r}u][{col} + 2u], {a}[{r}u][{col} + 3u])"
            )
        };
        for kk in 0..c.bk {
            let r = sb * c.bk + kk;
            out.push_str("    {\n");
            for i in 0..tm / 4 {
                let v = if as_vec {
                    format!("As[{r}u][ty + {}u]", i * wgy)
                } else {
                    read4("As", r, &format!("ac{i}"))
                };
                let _ = writeln!(out, "      let a{i} = {v};");
            }
            for j in 0..tn / 4 {
                let v = if bs_vec {
                    format!("Bs[{r}u][tx + {}u]", j * wgx)
                } else {
                    read4("Bs", r, &format!("bc{j}"))
                };
                let _ = writeln!(out, "      let b{j} = {v};");
            }
            for i in 0..tm / 4 {
                for q in 0..4 {
                    for j in 0..tn / 4 {
                        let _ = writeln!(
                            out,
                            "      acc_{0}_{j} = fma(vec4<f32>(a{i}[{q}]), b{j}, acc_{0}_{j});",
                            i * 4 + q
                        );
                    }
                }
            }
            out.push_str("    }\n");
        }
        out
    };

    let _ = writeln!(
        s,
        "  if (nt > 0u) {{\n    {{ let k0 = kbeg;\n{load}    }}\n    {{\n{}    }}\n    workgroupBarrier();\n    for (var t = 0u; t < nt; t += 2u) {{",
        store(0)
    );
    for (cur, nxt, step, guard) in [(0, 1, 1, ""), (1, 0, 2, "if (t + 1u < nt) ")] {
        let _ = writeln!(
            s,
            "     {guard}{{\n      let more = t + {step}u < nt;\n      if (more) {{ let k0 = kbeg + (t + {step}u) * BK;\n{load}      }}\n{}      if (more) {{\n{}        workgroupBarrier();\n      }}\n     }}",
            compute(cur),
            store(nxt)
        );
    }
    s.push_str("    }\n  }\n\n");

    if c.sites {
        s.push_str("  if (n0 < live) {\n");
    }
    if c.subpixel {
        s.push_str(&conv::subpixel_epilogue_gemm(tm, tn, wgx, wgy, c.vc, c_f16));
    } else {
        s.push_str("  let alpha = pf(7u); let act_alpha = pf(17u);\n");
        for i in 0..tm / 4 {
            for r in 0..4 {
                let row_i = i * 4 + r;
                let _ = writeln!(
                    s,
                    "  {{ let row = m0 + ({}u + ty) * 4u + {r}u; {}{{",
                    i * wgy,
                    if c.check_m { "if (row < M) " } else { "" }
                );
                for j in 0..tn / 4 {
                    let _ = writeln!(
                        s,
                        "    {{ let col = n0 + ({}u + tx) * 4u; var v = acc_{row_i}_{j} * alpha;",
                        j * wgx
                    );
                    match c.bias {
                        1 => s.push_str("      v += vec4<f32>(f32(BIAS[offBias + row]));\n"),
                        2 => {
                            let _ = writeln!(s, "      v += {};", bias_col_vec4("BIAS", c.check_n));
                        }
                        _ => {}
                    }
                    if c.has_res {
                        emit_res_add(&mut s, "      ", "RES", c.vc, c.check_n);
                    }
                    s.push_str("      v = unary4(ACT, v, act_alpha);\n");
                    emit_c_store(
                        &mut s,
                        ("      ", "C", if c_f16 { "vec4<f16>(v)" } else { "v" }),
                        |k| if c_f16 { format!("f16(v[{k}])") } else { format!("v[{k}]") },
                        (c.vc, c.check_n, c.phase, c.up2x && !c.split),
                    );
                    s.push_str("    }\n");
                }
                s.push_str("  } }\n");
            }
        }
    }
    if c.sites {
        s.push_str("  }\n");
    }
    s.push_str("}\n");
    s
}
