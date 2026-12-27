//! WGSL shader definitions and generators for [`super`] (`kernels::muon`): multi-tensor gather / apply /
//! depthwise LMO, Frobenius norm & divide, step-0 Schatten-4 / Schatten-8 norms, and the grouped `vec4` GEMM.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};

use super::post;
use super::{MANY, STRIDE};
use crate::kernels::{WGSL_MAIN_1D, wgsl_tree256_sum};
use crate::pipeline::{Access, KernelDef, Source, Spec};

/// Emit Muon storage bindings beginning at the supplied binding number.
pub(super) fn mbinds_at(start: usize, bs: &[(&str, bool, &str)]) -> String {
    let mut s = String::new();
    for (i, &(n, rw, t)) in bs.iter().enumerate() {
        let a = if rw { "read_write" } else { "read" };
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, {a}> {n}: array<{t}>;", start + i);
    }
    s
}

/// Reserve binding zero for parameters and emit the remaining bindings.
pub(super) fn mbinds(bs: &[(&str, bool, &str)]) -> String {
    mbinds_at(1, bs)
}

/// Repeat one binding layout for every matrix in the dispatch.
pub(super) fn emit_many_binds(
    s: &mut String,
    j: usize,
    per_item: &[(&str, bool)],
    tail: &[(&str, bool, &str)],
) {
    let k = per_item.len();
    for t in 0..j {
        for (i, &(pfx, rw)) in per_item.iter().enumerate() {
            let a = if rw { "read_write" } else { "read" };
            let _ =
                write!(s, "@group(0) @binding({}) var<storage, {a}> {pfx}{t}: array<f32>; ", k * t + i + 1);
        }
        s.push('\n');
    }
    s.push_str(&mbinds_at(k * j + 1, tail));
}

pub(super) const ORIENT: &str = "fn oriented_pad(e: u32, r: u32, c: u32, ld_c: u32, trans: bool) -> u32 { if (trans) { return (e % r) * ld_c + e / r; } return (e / c) * ld_c + e % c; }\n";
fn find_matrix(field: usize) -> String {
    format!(
        "fn find_matrix(w: u32) -> u32 {{ var lo = 0u; var hi = pu(0u); loop {{ if (lo + 1u >= hi) {{ break; }} let mid = (lo + hi) / 2u; if (TBL[mid * {STRIDE}u + {field}u] <= w) {{ lo = mid; }} else {{ hi = mid; }} }} return lo; }}\n"
    )
}

pub(super) fn many_def(name: &'static str, j: usize) -> &'static KernelDef {
    static DEFS: OnceLock<Mutex<HashMap<(&'static str, usize), &'static KernelDef>>> = OnceLock::new();
    let mut defs = DEFS.get_or_init(Default::default).lock().expect("muon defs lock");
    defs.entry((name, j)).or_insert_with(|| {
        let (r, rw) = (Access::Read, Access::ReadWrite);
        let (storage, source): (Vec<Access>, fn(&Spec) -> String) = match name {
            "muon_gather" => (std::iter::repeat_n(r, 2 * j).chain([rw, rw, r]).collect(), gen_gather),
            "muon_dw_lmo" => ((0..j).flat_map(|_| [rw, r, r]).chain([r]).collect(), gen_dw_lmo),
            "muon_apply" => (std::iter::repeat_n(rw, j).chain([r, r]).collect(), gen_apply),
            _ => post::many_spec(name, j),
        };
        Box::leak(Box::new(KernelDef {
            name,
            storage: Box::leak(storage.into_boxed_slice()),
            source: Source::Generated(source),
        }))
    })
}

pub(crate) fn many_def_for(name: &str, spec: &Spec) -> Option<&'static KernelDef> {
    let j = spec.get_u32("J", 0) as usize;
    let name = ["muon_gather", "muon_apply", "muon_dw_lmo"]
        .into_iter()
        .chain(post::MANY_NAMES.iter().copied())
        .find(|n| *n == name)?;
    (1..=MANY).contains(&j).then(|| many_def(name, j))
}

pub(super) fn many_prologue(s: &mut String, j: usize, table_stride: usize) {
    s.push_str(WGSL_MAIN_1D);
    s.push_str("  let w = wid.y * nwg.x + wid.x;\n  if (w >= pu(3u)) { return; }\n  var t = 0u;\n");
    for t in 1..j {
        let _ = writeln!(s, "  if (w >= pu({}u)) {{ t = {t}u; }}", 16 + t);
    }
    let _ = writeln!(
        s,
        "  let lw = w - pu(16u + t); let e = lw * 256u + lid; let n = pu(32u + t); let ok = e < n;\n\
         \x20 let q = (pu(0u) + t) * {table_stride}u;"
    );
}

fn gen_gather(spec: &Spec) -> String {
    let j = spec.get_u32("J", 1) as usize;
    let mut s = String::new();
    emit_many_binds(
        &mut s,
        j,
        &[("G", false), ("M", false)],
        &[("X", true, "f32"), ("PART", true, "f32"), ("TBL", false, "u32")],
    );
    let _ =
        writeln!(s, "var<workgroup> red: array<f32, 256>; var<workgroup> big_flag: atomic<u32>;\n{ORIENT}");
    many_prologue(&mut s, j, STRIDE);
    s.push_str("  if (lid == 0u) { atomicStore(&big_flag, 0u); } workgroupBarrier();\n  let r = TBL[q]; let c = TBL[q + 1u]; let ld_c = (c + 3u) & 0xfffffffcu; var g = 0.0; var m = 0.0; if (ok) { switch t {\n");
    for t in 0..j {
        let _ = writeln!(s, "  case {t}u: {{ g = G{t}[e]; m = M{t}[e]; }}");
    }
    let _ = write!(
        s,
        "  default: {{}} }} }}\n  var u = m; if (NESTEROV) {{ u = (g * pf(2u)) * 1.0 + m * pf(1u); }}\n  if (ok) {{ X[TBL[q + 3u] + oriented_pad(e, r, c, ld_c, TBL[q + 2u] != 0u)] = u; if (pu(4u) != 0u && abs(u) > bitcast<f32>(0x57800000u)) {{ atomicStore(&big_flag, 1u); }} }} else if (e < r * ld_c) {{ let pe = e - n; let pad = ld_c - c; X[TBL[q + 3u] + (pe / pad) * ld_c + c + pe % pad] = 0.0; }}\n  workgroupBarrier(); let is_big = atomicLoad(&big_flag) != 0u; let u_s = select(u, u * bitcast<f32>(0x17800000u), is_big); red[lid] = select(0.0, u_s * u_s, ok);\n{}  if (lid == 0u && e < r * ld_c) {{ let pidx = (TBL[q + 5u] + lw) * 2u; PART[pidx] = red[0]; PART[pidx + 1u] = select(0.0, 1.0, is_big); }}\n}}\n",
        wgsl_tree256_sum("red"),
    );
    s
}

/// Scalar update shared by depthwise Muon kernels.
pub(super) const DW_U: &str = "fn dw_u(g: f32, m: f32, omu: f32, mu: f32) -> f32 { var u = m; if (NESTEROV) { u = (g * omu) * 1.0 + m * mu; } return u; }\n";

/// Emit the polar update for a depthwise filter row.
pub(super) fn emit_dw_row_polar(s: &mut String, t: usize, row_expr: &str, eps: &str) {
    let _ = write!(
        s,
        "let base = {row_expr} * cols; var max_abs = 0.0; for (var k = 0u; k < cols; k++) {{ max_abs = max(max_abs, abs(dw_u(G{t}[base + k], M{t}[base + k], omu, mu))); }} let sc_big = select(1.0, bitcast<f32>(0x17800000u), max_abs > bitcast<f32>(0x57800000u)); var sq = 0.0; for (var k = 0u; k < cols; k++) {{ let u = dw_u(G{t}[base + k], M{t}[base + k], omu, mu); let us = select(u, u * sc_big, sc_big != 1.0); sq += us * us; }} let denom = sqrt(sq) + {eps} * sc_big; "
    );
}

/// Build the per-matrix update kernel with any additional read binding.
pub(super) fn emit_apply(j: usize, extra_bind: Option<(&str, &str)>, body: &str, step_expr: &str) -> String {
    let mut s = String::new();
    let mut tail = vec![("X", false, "f32")];
    if let Some((n, ty)) = extra_bind {
        tail.push((n, false, ty));
    }
    tail.push(("TBL", false, "u32"));
    emit_many_binds(&mut s, j, &[("P", true)], &tail);
    s.push_str(ORIENT);
    many_prologue(&mut s, j, STRIDE);
    let _ = writeln!(
        s,
        "  if (!ok) {{ return; }} let r = TBL[q]; let c = TBL[q + 1u]; let trans = TBL[q + 2u] != 0u; let ld_c = (c + 3u) & 0xfffffffcu;\n{body}  switch t {{"
    );
    for t in 0..j {
        let _ = writeln!(s, "  case {t}u: {{ P{t}[e] = P{t}[e] * 1.0 + o * {step_expr}; }}");
    }
    s.push_str("  default: {} }\n}\n");
    s
}

fn gen_apply(spec: &Spec) -> String {
    let lr = if spec.get_bool("PER_LR") { "bitcast<f32>(TBL[pu(2u) * 10u + pu(0u) + t])" } else { "pf(1u)" };
    emit_apply(
        spec.get_u32("J", 1) as usize,
        None,
        &format!(
            "  let sc = bitcast<f32>(TBL[pu(2u) * {STRIDE}u + pu(0u) + t]); var o = X[TBL[q + 3u] + oriented_pad(e, r, c, ld_c, trans)]; if (sc != 1.0) {{ o = o * sc; }}\n"
        ),
        lr,
    )
}

fn per_matrix_red256(binds: &[(&str, bool, &str)], body: &str) -> String {
    format!(
        "{}var<workgroup> red: array<f32, 256>;\n{WGSL_MAIN_1D}  let i = wid.y * nwg.x + wid.x; let count = pu(0u); if (i >= count) {{ return; }} let q = i * {STRIDE}u;\n{body}",
        mbinds(binds)
    )
}

fn gen_norm(_: &Spec) -> String {
    per_matrix_red256(
        &[("PART", false, "f32"), ("D", true, "f32"), ("TBL", false, "u32")],
        &format!(
            "  let first = TBL[q + 5u]; let ld_c = (TBL[q + 1u] + 3u) & 0xfffffffcu; let n = (TBL[q] * ld_c + 255u) / 256u; var any_big = 0.0; for (var e = lid; e < n; e += 256u) {{ any_big = max(any_big, PART[(first + e) * 2u + 1u]); }}\n  red[lid] = any_big; workgroupBarrier(); for (var h = 128u; h > 0u; h >>= 1u) {{ if (lid < h) {{ red[lid] = max(red[lid], red[lid + h]); }} workgroupBarrier(); }}\n  let big = red[0] != 0.0; workgroupBarrier(); var acc = 0.0; for (var e = lid; e < n; e += 256u) {{ let pv = PART[(first + e) * 2u]; let pb = PART[(first + e) * 2u + 1u] != 0.0; if (big && !pb) {{ let s = sqrt(pv) * bitcast<f32>(0x17800000u); acc += s * s; }} else {{ acc += pv; }} }}\n  red[lid] = acc;\n{}  if (lid == 0u) {{ let sc = select(1.0, bitcast<f32>(0x17800000u), big); D[i] = sqrt(red[0]) + pf(1u) * sc; D[count + i] = sc; }}\n}}\n",
            wgsl_tree256_sum("red"),
        ),
    )
}

fn gen_divide(_: &Spec) -> String {
    format!(
        "{}{}{WGSL_MAIN_1D}  let w = wid.y * nwg.x + wid.x; if (w >= pu(1u)) {{ return; }} let i = find_matrix(w); let q = i * {STRIDE}u; let ld_c = (TBL[q + 1u] + 3u) & 0xfffffffcu; let e = (w - TBL[q + 5u]) * 256u + lid; if (e >= TBL[q] * ld_c) {{ return; }} let at = TBL[q + 3u] + e; let sc = D[pu(0u) + i]; var v = X[at]; if (sc != 1.0) {{ v = v * sc; }} X[at] = v / D[i];\n}}\n",
        mbinds(&[("X", true, "f32"), ("D", false, "f32"), ("TBL", false, "u32")]),
        find_matrix(5)
    )
}

fn gen_schatten(s8: bool) -> String {
    let (binds, src, root, tail): (&[(&str, bool, &str)], _, _, _) = if s8 {
        (
            &[
                ("A0_4", false, "vec4<f32>"),
                ("A2_4", true, "vec4<f32>"),
                ("D", false, "f32"),
                ("TBL", true, "u32"),
            ],
            "A2_4",
            "sqrt(sqrt(sqrt(red[0])))",
            "    red[0] = inv_a; } workgroupBarrier(); let ia = red[0]; let ia2 = ia * ia; let g_s = pf(2u) * ia2; let ia4 = ia2 * ia2; let delta = pf(3u);\n  for (var e = lid; e < n4; e += 256u) { let row = e / ld_r4; let col4 = (e - row * ld_r4) * 4u; var sv = A0_4[base4 + e] * g_s + A2_4[base4 + e] * ia4; if (row >= col4 && row < col4 + 4u) { sv += vec4<f32>(select(0.0, delta, row == col4), select(0.0, delta, row == col4 + 1u), select(0.0, delta, row == col4 + 2u), select(0.0, delta, row == col4 + 3u)); } A2_4[base4 + e] = sv; }\n}\n",
        )
    } else {
        (
            &[("A4", false, "vec4<f32>"), ("D", false, "f32"), ("TBL", true, "u32")],
            "A4",
            "sqrt(sqrt(red[0]))",
            "  }\n}\n",
        )
    };
    per_matrix_red256(
        binds,
        &format!(
            "  let r = TBL[q]; let ld_r4 = ((r + 3u) & 0xfffffffcu) >> 2u; let base4 = TBL[q + 4u] >> 2u; let n4 = r * ld_r4; var acc = 0.0; for (var e = lid; e < n4; e += 256u) {{ let v = {src}[base4 + e]; acc += dot(v, v); }} red[lid] = acc;\n{}  if (lid == 0u) {{ let alpha = {root} + (pf(1u) * D[count + i]) / D[i]; let inv_a = select(1.0 / alpha, 0.0, alpha == 0.0); TBL[count * 9u + i] = bitcast<u32>(inv_a);\n{tail}",
            wgsl_tree256_sum("red"),
        ),
    )
}

use Access::{Read as R, ReadWrite as RW};
pub(super) static NORM: KernelDef = KernelDef::generated("muon_norm", &[R, RW, R], gen_norm);
pub(super) static DIVIDE: KernelDef = KernelDef::generated("muon_divide", &[RW, R, R], gen_divide);
pub(super) static S4_NORM: KernelDef = KernelDef::generated("muon_s4", &[R, R, RW], |_| gen_schatten(false));
pub(super) static S8_FORM_S0: KernelDef =
    KernelDef::generated("muon_s8", &[R, RW, R, RW], |_| gen_schatten(true));
pub(super) static GROUPED: KernelDef = KernelDef::generated("muon_gemm", &[R, R, R, RW, R], gen_grouped);

/// This module's fixed kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] =
    &[&NORM, &DIVIDE, &S4_NORM, &S8_FORM_S0, &GROUPED, &post::NORMUON_ROWSQ];

fn gen_grouped(spec: &Spec) -> String {
    let [mode, bm, bn, tm, tn, depth] =
        [("MODE", 0), ("BM", 64), ("BN", 64), ("TM", 4), ("TN", 4), ("DEPTH", 16)]
            .map(|(k, d)| spec.get_u32(k, d));
    let [dbuf, s4, s8, diag_bias, inplace_sr] =
        ["DBUF", "S4", "S8", "DIAG_BIAS", "INPLACE_SR"].map(|k| spec.get_bool(k));
    let (wgx, wgy) = (bn / tn, bm / tm);
    let (threads, bn4, d4, tm4, tn4) = (wgx * wgy, bn / 4, depth / 4, tm / 4, tn / 4);
    let sh_rows = if dbuf { 2 * depth } else { depth };
    let (pa_count, pa_step, pb_count, pb_step) =
        ((bm * d4) / threads, threads / d4, (depth * bn4) / threads, threads / bn4);
    let (swz_shift, swz_expr) = (u32::from(d4 == 4), if d4 == 4 { "(pk4 << 1u)" } else { "pk4" });

    let mut s = format!(
        "{}var<workgroup> As: array<array<f32, {bm}>, {sh_rows}>; var<workgroup> Bs: array<array<{}, {}>, {sh_rows}>; var<workgroup> prob: array<u32, 13>;\n{}\
         @compute @workgroup_size({wgx}, {wgy}, 1) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) tid: u32, @builtin(local_invocation_id) lid3: vec3<u32>) {{\n\
         \x20 let w = wid.y * nwg.x + wid.x; if (w >= pu(4u)) {{ return; }}\n\
         \x20 if (tid == 0u) {{ let count = pu(0u); let i = find_matrix(w); let q = i * {STRIDE}u; let r = TBL[q]; let c = TBL[q + 1u]; let ox = TBL[q + 3u]; let oa = TBL[q + 4u]; let ld_r = (r + 3u) & 0xfffffffcu; let ld_c = (c + 3u) & 0xfffffffcu; let inv_a = TBL[count * 9u + i];\n",
        mbinds(&[
            ("SP", false, "vec4<f32>"),
            ("SQ", false, "vec4<f32>"),
            ("SR", false, "vec4<f32>"),
            ("SC", true, "vec4<f32>"),
            ("TBL", false, "u32")
        ]),
        if mode == 2 { "vec4<f32>" } else { "f32" },
        if mode == 2 { bn4 } else { bn },
        find_matrix(if mode == 2 { 7 } else { 6 })
    );
    if mode != 2 {
        let (k, op, lp) = if mode == 0 { ("c", "ox", "ld_c") } else { ("r", "oa", "ld_r") };
        let _ = writeln!(
            s,
            "    let tr = (r + {}u) / {bm}u; let t = w - TBL[q + 6u]; var tm_i = 0u; var rem = t; loop {{ let row_len = tr - tm_i; if (rem < row_len) {{ break; }} rem -= row_len; tm_i += 1u; }} let tn_i = tm_i + rem; let diag = select(0u, 1u, tm_i == tn_i);\n\
             \x20   prob = array<u32, 13>(r, r, {k}, {op}, {lp}, {op}, {lp}, oa, ld_r, tm_i * {bm}u, tn_i * {bn}u, diag, inv_a);",
            bm - 1
        );
    } else {
        let _ = writeln!(
            s,
            "    let tc = (c + {}u) / {bn}u; let t = w - TBL[q + 7u]; prob = array<u32, 13>(r, c, r, oa, ld_r, ox, ld_c, ox, ld_c, (t / tc) * {bm}u, (t % tc) * {bn}u, 0u, inv_a);",
            bn - 1
        );
    }
    let _ = writeln!(
        s,
        "  }}\n  let pr = workgroupUniformLoad(&prob); let M = pr[0]; let N = pr[1]; let K = pr[2]; let offP = pr[3]; let ldP = pr[4]; let offQ = pr[5]; let ldQ = pr[6]; let offC = pr[7]; let ldC = pr[8]; let m0 = pr[9]; let n0 = pr[10];{}\n\
         \x20 let tx = lid3.x; let ty = lid3.y; let pk4 = tid % {d4}u; let pm0 = tid / {d4}u;{} var ra: array<vec4<f32>, {pa_count}>; var rb: array<vec4<f32>, {}>;",
        if mode != 2 { " let diag = pr[11];" } else { "" },
        if mode == 2 { format!(" let qn4 = tid % {bn4}u; let qk0 = tid / {bn4}u;") } else { String::new() },
        if mode == 2 { pb_count } else { pa_count }
    );
    for bi in 0..tm4 {
        for r in 0..4 {
            for bj in 0..tn4 {
                let _ = writeln!(s, "  var acc_{bi}_{r}_{bj} = vec4<f32>(0.0);");
            }
        }
    }
    let _ = writeln!(s, "  let nt = (K + {}u) / {depth}u;", depth - 1);

    let emit_row_load =
        |out: &mut String, (base, lim, off, ld, arr, reg): (&str, &str, &str, &str, &str, &str)| {
            for u in 0..pa_count {
                let _ = writeln!(
                    out,
                    "      {{ let i = {base} + pm0 + {}u; let k = k0 + pk4 * 4u; if (i < {lim} && k < K) {{ {reg}[{u}] = {arr}[({off} + i * {ld} + k) >> 2u]; }} else {{ {reg}[{u}] = vec4<f32>(0.0); }} }}",
                    u * pa_step
                );
            }
        };
    let mut load = String::new();
    emit_row_load(&mut load, ("m0", "M", "offP", "ldP", "SP", "ra"));
    if mode == 2 {
        for u in 0..pb_count {
            let _ = writeln!(
                load,
                "    {{ let k = k0 + qk0 + {}u; let n = n0 + qn4 * 4u; if (k < K && n < N) {{ rb[{u}] = SQ[(offQ + k * ldQ + n) >> 2u]; }} else {{ rb[{u}] = vec4<f32>(0.0); }} }}",
                u * pb_step
            );
        }
    } else {
        load.push_str("    if (diag == 0u) {\n");
        emit_row_load(&mut load, ("n0", "N", "offQ", "ldQ", "SQ", "rb"));
        load.push_str("    }\n");
    }

    let emit_swz_store = |out: &mut String, arr: &str, reg: &str, base: u32| {
        for u in 0..pa_count {
            let _ = writeln!(
                out,
                "      {{ let mm = pm0 + {}u; let idx = (((mm >> 2u) ^ {swz_expr}) << 2u) | (mm & 3u);",
                u * pa_step
            );
            for c in 0..4 {
                let _ = writeln!(out, "        {arr}[{base}u + pk4 * 4u + {c}u][idx] = {reg}[{u}][{c}];");
            }
            out.push_str("      }\n");
        }
    };
    let store = |sb: u32| -> String {
        let (mut st, base) = (String::new(), sb * depth);
        emit_swz_store(&mut st, "As", "ra", base);
        if mode == 2 {
            for u in 0..pb_count {
                let _ = writeln!(st, "    Bs[{base}u + qk0 + {}u][qn4] = rb[{u}];", u * pb_step);
            }
        } else {
            st.push_str("    if (diag == 0u) {\n");
            emit_swz_store(&mut st, "Bs", "rb", base);
            st.push_str("    }\n");
        }
        st
    };

    let emit_swz_vec = |c: &mut String,
                        (arr, pfx, ax): (&str, &str, &str),
                        (row, idx, off, swz): (u32, u32, u32, u32)| {
        let _ = writeln!(
            c,
            "      let {pfx}b{idx} = (({off}u + {ax}) ^ {swz}u) << 2u; let {pfx}{idx} = vec4<f32>({arr}[{row}u][{pfx}b{idx}], {arr}[{row}u][{pfx}b{idx} + 1u], {arr}[{row}u][{pfx}b{idx} + 2u], {arr}[{row}u][{pfx}b{idx} + 3u]);"
        );
    };
    let emit_fmas = |c: &mut String, sb: u32, use_a_for_b: bool| {
        for kk in 0..depth {
            let (row, swz) = (sb * depth + kk, (kk >> 2) << swz_shift);
            c.push_str("    {\n");
            for bi in 0..tm4 {
                emit_swz_vec(c, ("As", "a", "ty"), (row, bi, bi * wgy, swz));
            }
            for bj in 0..tn4 {
                if mode == 2 {
                    let _ = writeln!(c, "      let b{bj} = Bs[{row}u][{}u + tx];", bj * wgx);
                } else {
                    emit_swz_vec(
                        c,
                        (if use_a_for_b { "As" } else { "Bs" }, "b", "tx"),
                        (row, bj, bj * wgx, swz),
                    );
                }
            }
            for bi in 0..tm4 {
                for r in 0..4 {
                    for bj in 0..tn4 {
                        let _ = writeln!(
                            c,
                            "      acc_{bi}_{r}_{bj} = fma(vec4<f32>(a{bi}[{r}]), b{bj}, acc_{bi}_{r}_{bj});"
                        );
                    }
                }
            }
            c.push_str("    }\n");
        }
    };
    let compute = |sb: u32| -> String {
        let mut c = String::new();
        if mode == 2 {
            emit_fmas(&mut c, sb, false);
        } else {
            c.push_str("    if (diag != 0u) {\n");
            emit_fmas(&mut c, sb, true);
            c.push_str("    } else {\n");
            emit_fmas(&mut c, sb, false);
            c.push_str("    }\n");
        }
        c
    };

    if dbuf {
        let _ = writeln!(
            s,
            "  {{ let k0 = 0u;\n{load}  }}\n  {{\n{}  }}\n  workgroupBarrier();\n  for (var t = 0u; t < nt; t += 2u) {{",
            store(0)
        );
        for (cur, nxt, step, guard) in [(0, 1, 1, ""), (1, 0, 2, "if (t + 1u < nt) ")] {
            let _ = writeln!(
                s,
                "   {guard}{{\n    let more = t + {step}u < nt;\n    if (more) {{ let k0 = (t + {step}u) * {depth}u;\n{load}    }}\n{}    if (more) {{\n{}      workgroupBarrier();\n    }}\n   }}",
                compute(cur),
                store(nxt)
            );
        }
        s.push_str("  }\n");
    } else {
        let _ = writeln!(
            s,
            "  for (var t = 0u; t < nt; t += 1u) {{\n    let k0 = t * {depth}u;\n{load}{}\n    workgroupBarrier();\n{}\n    workgroupBarrier();\n  }}",
            store(0),
            compute(0)
        );
    }

    match mode {
        1 => {
            if s8 || s4 {
                let cc = if s8 { "pf(3u)" } else { "pf(3u) * (ia2 * ia2)" };
                let _ = writeln!(
                    s,
                    "  let ia = bitcast<f32>(pr[12]); let ia2 = ia * ia; let bb = pf(2u) * ia2; let cc = {cc};"
                );
            } else {
                s.push_str("  let bb = pf(2u); let cc = pf(3u);\n");
            }
            if diag_bias {
                s.push_str("  let dd = pf(1u);\n");
            }
        }
        2 => s.push_str(if s4 {
            "  let ia = bitcast<f32>(pr[12]); let a_s4 = pf(1u) * ia;\n"
        } else {
            "  let a = pf(1u);\n"
        }),
        _ => {}
    }
    for bi in 0..tm4 {
        let _ = writeln!(s, "  {{ let m_base = m0 + ({}u + ty) * 4u;", bi * wgy);
        for bj in 0..tn4 {
            let _ = writeln!(
                s,
                "    {{ let n_base = n0 + ({}u + tx) * 4u; if (n_base < ldC) {{ let col_ok = vec4<bool>(n_base < N, n_base + 1u < N, n_base + 2u < N, n_base + 3u < N);",
                bj * wgx
            );
            for r in 0..4 {
                let (acc, src_r) =
                    (format!("acc_{bi}_{r}_{bj}"), if inplace_sr { "SC[idx]" } else { "SR[idx]" });
                let expr = match mode {
                    0 => acc,
                    1 => format!("{src_r} * bb + {acc} * cc"),
                    _ if s4 => format!("SR[idx] * a_s4 + {acc} * ia"),
                    _ => format!("SR[idx] * a + {acc}"),
                };
                let diag_stmt = if mode == 1 && diag_bias {
                    format!(
                        " let row_i = m_base + {r}u; if (diag != 0u && row_i >= n_base && row_i < n_base + 4u) {{ v{r} += vec4<f32>(select(0.0, dd, row_i == n_base), select(0.0, dd, row_i == n_base + 1u), select(0.0, dd, row_i == n_base + 2u), select(0.0, dd, row_i == n_base + 3u)); }}"
                    )
                } else {
                    String::new()
                };
                let _ = writeln!(
                    s,
                    "      var v{r} = vec4<f32>(0.0); if (m_base + {r}u < M) {{ let idx = (offC + (m_base + {r}u) * ldC + n_base) >> 2u; v{r} = {expr};{diag_stmt} SC[idx] = select(vec4<f32>(0.0), v{r}, col_ok); }}"
                );
            }
            if mode != 2 {
                s.push_str("      if (diag == 0u) {\n");
                for c in 0..4 {
                    let _ = writeln!(
                        s,
                        "        if (n_base + {c}u < N) {{ SC[(offC + (n_base + {c}u) * ldC + m_base) >> 2u] = vec4<f32>(v0[{c}], v1[{c}], v2[{c}], v3[{c}]); }}"
                    );
                }
                s.push_str("      }\n");
            }
            s.push_str("    } }\n");
        }
        s.push_str("  }\n");
    }
    s.push_str("}\n");
    s
}

fn gen_dw_lmo(spec: &Spec) -> String {
    let j = spec.get_u32("J", 1) as usize;
    let per_lr = spec.get_bool("PER_LR");
    let mut s = String::new();
    emit_many_binds(&mut s, j, &[("P", true), ("G", false), ("M", false)], &[("TBL", false, "u32")]);
    s.push_str(DW_U);
    many_prologue(&mut s, j, 4);
    let neg_lr_expr = if per_lr { "bitcast<f32>(TBL[q + 3u])" } else { "pf(5u)" };
    let _ = writeln!(
        s,
        "  if (!ok) {{ return; }} let cols = TBL[q + 1u]; let sc = bitcast<f32>(TBL[q + 2u]); let mu = pf(1u); let omu = pf(2u); let eps = pf(4u); let neg_lr = {neg_lr_expr}; switch t {{"
    );
    for t in 0..j {
        let _ = write!(s, "  case {t}u: {{ ");
        emit_dw_row_polar(&mut s, t, "e", "eps");
        let _ = writeln!(
            s,
            "for (var k = 0u; k < cols; k++) {{ let u = dw_u(G{t}[base + k], M{t}[base + k], omu, mu); let us = select(u, u * sc_big, sc_big != 1.0); var o = us / denom; if (sc != 1.0) {{ o = o * sc; }} P{t}[base + k] = P{t}[base + k] * 1.0 + o * neg_lr; }} }}"
        );
    }
    s.push_str("  default: {} }\n}\n");
    s
}
