//! WGSL generator of the tensor-core GEMM / implicit-GEMM conv kernel ([`COOP`]), sharing prologue, operand
//! load, and epilogue store emitters with [`crate::kernels::gemm::shader`].

use std::fmt::Write as _;

use super::{CoopConfig, FRAG, PAD};
use crate::kernels::conv;
use crate::kernels::gemm::shader::{
    CommonSpec, a_load_stmt, b_load_stmt, bias_col_vec4, conv_setup, emit_bindings, emit_c_store,
    emit_header_offsets, emit_res_add, emit_wgrad_setup, guarded_assign, load_dims, wgsl_ty,
};
use crate::pipeline::{Access, KernelDef, Spec, SpecVal};

struct Lines {
    threads: u32,
    inner: u32,
    count: u32,
    guard: Option<u32>,
}

fn lines(threads: u32, (inner, units): (u32, u32)) -> Lines {
    Lines { threads, inner, count: units.div_ceil(threads), guard: (units < threads).then_some(units) }
}

impl Lines {
    fn outer(&self, u: u32) -> String {
        format!("(tid / {}u + {}u)", self.inner, u * (self.threads / self.inner))
    }
    fn inner_expr(&self) -> String {
        format!("(tid % {}u)", self.inner)
    }
    fn guarded(&self, body: String) -> String {
        match self.guard {
            Some(n) => format!("    if (tid < {n}u) {{\n{body}    }}\n"),
            None => body,
        }
    }
}

fn emit_tile_store(
    st: &mut String,
    plan: &Lines,
    (arr, stride, reg): (&str, u32, &str),
    (vec, trans, col): (bool, bool, bool),
) {
    let swap = trans && !col;
    if vec && !swap {
        for u in 0..plan.count {
            let body = format!(
                "    {arr}[{} * {}u + {}] = {reg}{u};\n",
                plan.outer(u),
                stride / 4,
                plan.inner_expr()
            );
            st.push_str(&plan.guarded(body));
        }
        return;
    }
    for u in 0..plan.count {
        let (o, i, mut body) = (plan.outer(u), plan.inner_expr(), String::new());
        if vec {
            for c in 0..4 {
                let (r, col_i) = if swap {
                    (format!("({i} * 4u + {c}u)"), o.clone())
                } else {
                    (o.clone(), format!("{i} * 4u + {c}u"))
                };
                let _ = writeln!(body, "    {arr}[{r} * {stride}u + {col_i}] = {reg}{u}[{c}];");
            }
        } else {
            let (r, col_i) = if swap { (i.as_str(), o.as_str()) } else { (o.as_str(), i.as_str()) };
            let _ = writeln!(body, "    {arr}[{r} * {stride}u + {col_i}] = {reg}{u};");
        }
        st.push_str(&plan.guarded(body));
    }
}

// A 32-wide K tile may cross an image boundary (400 pixels). Each
// four-pixel load stays in one plane, and all channels of a lane share K.
fn pointwise_b_load(s: &mut String, c: &CommonSpec, pb: &Lines) {
    let _ = writeln!(
        s,
        "    let bk4 = k0 + {} * 4u; let bn4 = bk4 / OHOW;
    let bbase4 = (offB + bn4 * SBN + (bk4 - bn4 * OHOW)) / 4u;",
        pb.inner_expr()
    );
    for u in 0..pb.count {
        let col = format!("n0 + {}", pb.outer(u));
        let n_check = format!("{col} < N");
        s.push_str(&guarded_assign(
            c.check_n.then_some(n_check.as_str()),
            c.check_k.then_some("bk4 < K"),
            &format!("rb{u}"),
            &format!("MB[bbase4 + ({col}) * (OHOW / 4u)]"),
            "vec4<f16>(0.0)",
        ));
    }
}

pub(crate) fn gen_coop(spec: &Spec) -> String {
    let c = CommonSpec::decode(spec, 32);
    let cfg =
        CoopConfig { bm: c.bm, bn: c.bn, bk: c.bk, wgm: spec.get_u32("WGM", 2), wgn: spec.get_u32("WGN", 4) };
    assert!(cfg.valid(), "invalid tensor-core config {cfg:?}");
    let (threads, subgroups, fm, fnn, conv_mode) =
        (cfg.threads(), cfg.subgroups(), cfg.fm(), cfg.fnn(), c.mode != 0);
    let double_buf = !matches!(spec.get("DOUBLE_BUF"), Some(SpecVal::Bool(false)));
    let (kh, kw) = (spec.get_u32("KH", 1), spec.get_u32("KW", 1));
    let fast_div9 = c.mode == 1 && kh == 3 && kw == 3 && spec.get_bool("FAST_DIV9");
    let a_col = c.ta && spec.get_bool("A_COL");
    let b_col = ((c.tb && !conv_mode) || c.mode == 3) && spec.get_bool("B_COL");
    let (sa, sb) = (if a_col { c.bm + PAD } else { c.bk + PAD }, if b_col { c.bk + PAD } else { c.bn + PAD });
    let (a_len, b_len) =
        (if a_col { c.bk * sa } else { c.bm * sa }, if b_col { c.bn * sb } else { c.bk * sb });

    // Condition 2 of `experimental_opt_in`: every cooperative fragment lies inside its workgroup array.
    let last_frag = |k_outer: bool, wg_cnt: u32, f: u32, s: u32| {
        let m_end = (wg_cnt * f - 1) * 16;
        if k_outer { (c.bk - 16) * s + m_end } else { m_end * s + (c.bk - 16) }
    };
    assert!(
        last_frag(a_col, cfg.wgm, fm, sa) + 15 * sa + 16 <= a_len
            && last_frag(!b_col, cfg.wgn, fnn, sb) + 15 * sb + 16 <= b_len
            && (subgroups - 1) * FRAG + 15 * 16 + 16 <= subgroups * FRAG,
        "coop fragment out of bounds"
    );

    let mut s = String::new();
    let pointwise_b = c.mode == 3 && !c.per_img && c.vb;
    let vec_b = c.vb && (!conv_mode || pointwise_b);
    let trans_b = (c.tb && !conv_mode) || pointwise_b;
    let (a_reg, b_reg) = (wgsl_ty(true, c.va), wgsl_ty(true, vec_b));
    // Tiles whose loads run along the stored lines are staged as `vec4<f16>`: one store per load instead of four.
    // Only f16 pointees are sound here, the driver mis-addresses `coopLoad` through u32 or f32 arrays.
    let (va_sh, vb_sh) = (c.va && (!c.ta || a_col), vec_b && (!trans_b || b_col));
    let (ea, eb) = (if va_sh { 4 } else { 1 }, if vb_sh { 4 } else { 1 });
    let (a_sty, b_sty) = (wgsl_ty(true, va_sh), wgsl_ty(true, vb_sh));
    emit_bindings(
        &mut s,
        &c,
        if spec.get_bool("OUT_F16") { "alias CT = f16;\n" } else { "alias CT = f32;\n" },
        ["MA", "MB", "MBIAS", "MC"],
        [a_reg, b_reg, "CT", if c.vc { "vec4<CT>" } else { "CT" }],
        b_reg,
        "MRES",
    );
    let second_bufs = if double_buf {
        format!(
            " var<workgroup> As1: array<{a_sty}, {}>; var<workgroup> Bs1: array<{b_sty}, {}>;",
            a_len / ea,
            b_len / eb
        )
    } else {
        String::new()
    };
    let _ = writeln!(
        s,
        "var<workgroup> As0: array<{a_sty}, {}>; var<workgroup> Bs0: array<{b_sty}, {}>;{second_bufs} var<workgroup> Cs: array<f32, {}>;\n@compute @workgroup_size({threads}) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32, @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{",
        a_len / ea,
        b_len / eb,
        subgroups * FRAG
    );
    emit_header_offsets(&mut s, &c);
    let _ = writeln!(
        s,
        "  let sg = min(sgid, {}u); let wm = sg / {}u; let wn = sg % {}u;",
        subgroups - 1,
        cfg.wgn,
        cfg.wgn
    );

    let pa = lines(threads, load_dims(c.va, c.ta, c.bm, c.bk));
    let pb = lines(
        threads,
        if conv_mode && !pointwise_b { (c.bn, c.bk * c.bn) } else { load_dims(vec_b, trans_b, c.bk, c.bn) },
    );
    let wb = (c.mode == 3 && !pointwise_b)
        .then(|| conv::wgrad_b_units(threads, c.bk, c.bn, spec.get_u32("WG_RUN", 8)));
    if c.mode == 3 {
        emit_wgrad_setup(&mut s, &c, spec, wb.as_ref());
    } else {
        let st = conv_setup(&c, spec, &pb.inner_expr(), "wbase");
        let _ = writeln!(s, "{}{}  {}", st.dims, st.column, st.consts);
    }

    for u in 0..pa.count {
        let _ = writeln!(s, "  var ra{u} = {a_reg}(0.0);");
    }
    for u in 0..pb.count {
        let _ = writeln!(s, "  var rb{u} = {b_reg}(0.0);");
    }
    for i in 0..fm {
        for j in 0..fnn {
            let _ = writeln!(s, "  var acc{i}_{j} = coop_mat16x16<f32, C>();");
        }
    }
    let nt_expr = format!("(K - kbeg + {}u - 1u) / {}u", c.bk, c.bk);
    let _ = writeln!(
        s,
        "  let nt = {};",
        if c.sites { format!("select(0u, {nt_expr}, n0 < live)") } else { nt_expr }
    );

    let dx_direct_w = c.mode == 2 && !c.phase && !c.ta && !c.va && spec.get_bool("DX_DIRECT_W");
    let (mut load, a_zero, b_zero) = (String::new(), format!("{a_reg}(0.0)"), format!("{b_reg}(0.0)"));
    if dx_direct_w {
        let step = pa.threads / pa.inner;
        let mut blk = format!(
            "      let k_a = k0 + {inner};\n\
             \x20     let co_a = k_a / (KH * KW);\n\
             \x20     let r_a = k_a - co_a * (KH * KW);\n\
             \x20     let a_kbase = offA + (co_a * M + m0 + tid / {bk}u) * (KH * KW) + r_a;\n",
            inner = pa.inner_expr(),
            bk = pa.inner,
        );
        if c.check_k {
            blk.push_str("      let a_kok = k_a < K;\n");
        }
        for u in 0..pa.count {
            let off = u * step;
            let idx = if off == 0 { "a_kbase".into() } else { format!("a_kbase + {off}u * (KH * KW)") };
            let m_c = format!("m0 + {} < M", pa.outer(u));
            blk.push_str(&guarded_assign(
                c.check_m.then_some(m_c.as_str()),
                c.check_k.then_some("a_kok"),
                &format!("ra{u}"),
                &format!("MA[{idx}]"),
                &a_zero,
            ));
        }
        load.push_str(&pa.guarded(format!("    {{\n{blk}    }}\n")));
    } else {
        for u in 0..pa.count {
            load.push_str(&pa.guarded(a_load_stmt(
                &c,
                (&pa.outer(u), &pa.inner_expr()),
                ("MA", &format!("ra{u}"), "", &a_zero),
            )));
        }
    }
    if pointwise_b {
        pointwise_b_load(&mut load, &c, &pb);
    } else if let Some(wb) = &wb {
        load.push_str(&conv::wgrad_b_load(
            wb,
            "MB",
            |u| format!("rb{u}"),
            "",
            "f16(0.0)",
            c.per_img,
            (c.check_k, c.check_n),
        ));
    }
    if c.mode == 1 && c.tap_mask && kh == 3 && kw == 3 {
        let step = pb.threads / pb.inner;
        let div9 = |var: &str| {
            if fast_div9 { format!("(({var} * 7282u) >> 16u)") } else { format!("({var} / 9u)") }
        };
        let kcheck = if c.check_k { "k < K && " } else { "" };
        let mut blk = format!(
            "      var k = k0 + tid / {}u;\n\
             \x20     var ch = {};\n\
             \x20     var r = k - ch * 9u;\n",
            pb.inner,
            div9("k"),
        );
        for u in 0..pb.count {
            if u > 0 {
                if step < 9 {
                    let _ = writeln!(
                        blk,
                        "      k += {step}u; r += {step}u; if (r >= 9u) {{ r -= 9u; ch += 1u; }}"
                    );
                } else {
                    let _ = writeln!(blk, "      k += {step}u; ch = {}; r = k - ch * 9u;", div9("k"));
                }
            }
            let fetch = if c.cat > 1 {
                "cat_b(ch, wbase + ky * DHIW + kx * DW, b1)"
            } else {
                "MB[wbase + ch * IHW + ky * DHIW + kx * DW]"
            };
            let _ = writeln!(
                blk,
                "      {{ let ky = (r * 11u) >> 5u; let kx = r - ky * 3u;\n\
                 \x20       if ({kcheck}((vm >> r) & 1u) != 0u) {{ rb{u} = {fetch}; }} else {{ rb{u} = {b_zero}; }} }}"
            );
        }
        load.push_str(&pb.guarded(format!("    {{\n{blk}    }}\n")));
    } else {
        for u in (0..pb.count).filter(|_| c.mode != 3) {
            load.push_str(&pb.guarded(b_load_stmt(
                &c,
                (&pb.outer(u), &pb.inner_expr()),
                ("MB", "wbase", &format!("rb{u}"), "", &b_zero),
            )));
        }
    }

    let store = |buf: u32| -> String {
        let mut st = String::new();
        emit_tile_store(&mut st, &pa, (&format!("As{buf}"), sa, "ra"), (c.va, c.ta, a_col));
        for (u, (run, w)) in wb.iter().flat_map(|wb| wb.units.iter().map(move |w| (wb.run, w))).enumerate() {
            let row = format!("({} * {run}u + wl)", w.kq);
            let idx =
                if b_col { format!("{} * {sb}u + {row}", w.jj) } else { format!("{row} * {sb}u + {}", w.jj) };
            let _ = writeln!(st, "    Bs{buf}[{idx}] = rb{u};");
        }
        if wb.is_none() {
            emit_tile_store(&mut st, &pb, (&format!("Bs{buf}"), sb, "rb"), (vec_b, trans_b, b_col));
        }
        st
    };

    let compute = |buf: u32| -> String {
        let mut out = String::new();
        let emit_ld = |out: &mut String,
                       (var, kind, arr, wg): (&str, &str, &str, &str),
                       (col, k_outer): (bool, bool),
                       (f, s, kk, e): (u32, u32, u32, u32)| {
            let op = if col { "coopLoad" } else { "coopLoadT" };
            for idx_i in 0..f {
                let off = if k_outer {
                    format!("{}u + {wg} * {}u + {}u", kk * 16 * s / e, f * 16 / e, idx_i * 16 / e)
                } else {
                    format!("({wg} * {}u + {}u) * {}u + {}u", f * 16, idx_i * 16, s / e, kk * 16 / e)
                };
                let _ = writeln!(
                    out,
                    "      let {var}{idx_i} = {op}<coop_mat16x16<f16, {kind}>>(&{arr}{buf}[{off}], {}u);",
                    s / e
                );
            }
        };
        for kk in 0..c.bk / 16 {
            out.push_str("    {\n");
            emit_ld(&mut out, ("fa", "A", "As", "wm"), (a_col, a_col), (fm, sa, kk, ea));
            emit_ld(&mut out, ("fb", "B", "Bs", "wn"), (b_col, !b_col), (fnn, sb, kk, eb));
            for i in 0..fm {
                for j in 0..fnn {
                    let _ = writeln!(out, "      acc{i}_{j} = coopMultiplyAdd(fa{i}, fb{j}, acc{i}_{j});");
                }
            }
            out.push_str("    }\n");
        }
        out
    };

    if double_buf {
        let _ = writeln!(
            s,
            "  {{ let k0 = kbeg;\n{load}  }}\n  {{\n{}  }}\n  workgroupBarrier();\n  var t = 0u;\n  loop {{",
            store(0)
        );
        for (cur, nxt) in [(0, 1), (1, 0)] {
            let _ = writeln!(
                s,
                "   if (t >= nt) {{ break; }}\n   {{\n    let more = t + 1u < nt;\n    if (more) {{ let k0 = kbeg + (t + 1u) * {}u;\n{load}    }}\n{}\
                 \x20   if (more) {{\n{}      workgroupBarrier();\n    }}\n   }}\n   t += 1u;",
                c.bk,
                compute(cur),
                store(nxt)
            );
        }
        s.push_str("  }\n\n");
    } else {
        let _ = writeln!(
            s,
            "  for (var t = 0u; t < nt; t += 1u) {{\n    {{ let k0 = kbeg + t * {}u;\n{load}    }}\n    {{\n{}    }}\n    workgroupBarrier();\n{}\
             \x20   if (t + 1u < nt) {{ workgroupBarrier(); }}\n  }}\n",
            c.bk,
            store(0),
            compute(0),
        );
    }

    if c.subpixel {
        s.push_str(&conv::subpixel_epilogue_coop(fm, fnn, c.vc));
        s.push_str("}\n");
        return s;
    }
    let _ = writeln!(
        s,
        "  let alpha = pf(7u); let act_alpha = pf(17u);\n  let er = (lane & 31u) >> 2u; let ec = (lane & 3u) * 4u;\n  let cbase = sg * {FRAG}u;"
    );
    for i in 0..fm {
        for j in 0..fnn {
            let last = i + 1 == fm && j + 1 == fnn;
            let _ = writeln!(
                s,
                "  coopStoreT(acc{i}_{j}, &Cs[cbase], 16u);\n  subgroupBarrier();\n  {{\n\
                 \x20   let row0 = m0 + wm * {}u + {}u + er; let col = n0 + wn * {}u + {}u + ec;\n    let e0 = cbase + er * 16u + ec;",
                fm * 16,
                i * 16,
                fnn * 16,
                j * 16
            );
            if c.bias == 2 {
                let _ = writeln!(s, "    let bcol = {};", bias_col_vec4("MBIAS", c.check_n));
            }
            for (row_e, e_e) in [("row0", "e0"), ("row0 + 8u", "e0 + 128u")] {
                let _ = writeln!(
                    s,
                    "    {{\n      let row = {row_e}; let e = {e_e};\n      var v = vec4<f32>(Cs[e], Cs[e + 1u], Cs[e + 2u], Cs[e + 3u]) * alpha;\n      {}{{",
                    if c.check_m { "if (row < M) " } else { "" }
                );
                if c.bias == 1 {
                    s.push_str("        v += vec4<f32>(f32(MBIAS[offBias + row]));\n");
                } else if c.bias == 2 {
                    s.push_str("        v += bcol;\n");
                }
                if c.has_res {
                    emit_res_add(&mut s, "        ", "MRES", c.vc, c.check_n);
                }
                s.push_str("        v = unary4(ACT, v, act_alpha);\n");
                emit_c_store(
                    &mut s,
                    ("        ", "MC", "vec4<CT>(v)"),
                    |k| format!("CT(v[{k}])"),
                    (c.vc, c.check_n, c.phase, c.up2x && !c.split),
                );
                s.push_str("      }\n    }\n");
            }
            s.push_str(if last { "  }\n" } else { "  }\n  subgroupBarrier();\n" });
        }
    }
    s.push_str("}\n");
    s
}

const R: Access = Access::Read;
const RW: Access = Access::ReadWrite;
pub(crate) static COOP: KernelDef = KernelDef::generated("coop_gemm", &[R, R, R, RW], gen_coop);
pub(crate) static COOP_SITES: KernelDef =
    KernelDef::generated("coop_gemm_sites", &[R, R, R, RW, R], gen_coop);
pub(crate) static COOP_RES: KernelDef = KernelDef::generated("coop_gemm_res", &[R, R, R, RW, R], gen_coop);
pub(crate) static COOP_CAT: KernelDef =
    KernelDef::generated("coop_gemm_cat", &[R, R, R, RW, R, R, R], gen_coop);

#[cfg(test)]
mod tests {
    use super::*;

    fn coop_spec(cfg: CoopConfig) -> Spec {
        Spec::new()
            .u32("BM", cfg.bm)
            .u32("BN", cfg.bn)
            .u32("BK", cfg.bk)
            .u32("WGM", cfg.wgm)
            .u32("WGN", cfg.wgn)
    }

    #[test]
    fn epilogue_uses_subgroup_barriers_without_trailing_barrier() {
        for cfg in [
            CoopConfig::C16X32,
            CoopConfig::C16X64,
            CoopConfig::C32X32,
            CoopConfig::C32X64,
            CoopConfig::C64X64,
            CoopConfig::C64X128,
            CoopConfig::C64X128_S4,
            CoopConfig::C128X64_S4,
            CoopConfig::C128X128,
            CoopConfig::C32X128,
            CoopConfig::C16X256,
        ] {
            let frags = (cfg.fm() * cfg.fnn()) as usize;
            for subpixel in [false, true] {
                let mut spec =
                    coop_spec(cfg).u32("CONV_MODE", u32::from(subpixel)).bool("SUBPIXEL", subpixel);
                if subpixel {
                    spec = spec.u32("KH", 2).u32("KW", 2);
                }
                let epilogue =
                    gen_coop(&spec).split_once("let cbase = sg * ").expect("epilogue marker").1.to_string();
                assert_eq!(epilogue.matches("workgroupBarrier()").count(), 0, "{cfg:?} subpixel={subpixel}");
                assert_eq!(
                    epilogue.matches("subgroupBarrier()").count(),
                    2 * frags - 1,
                    "{cfg:?} subpixel={subpixel}"
                );
            }
        }
    }

    #[test]
    fn col_major_tiles_emit_coop_load_and_skip_unused_axis_checks() {
        let spec = coop_spec(CoopConfig::C64X64)
            .u32("CONV_MODE", 0)
            .flags(&["VEC_A", "VEC_B", "VEC_C", "TRANS_A", "TRANS_B", "A_COL", "B_COL", "CHECK_N"], true)
            .flags(&["CHECK_M", "CHECK_K"], false);
        let src = gen_coop(&spec);
        assert!(
            src.contains("coopLoad<coop_mat16x16<f16, A>>")
                && src.contains("coopLoad<coop_mat16x16<f16, B>>")
        );
        assert!(
            !src.contains("coopLoadT<")
                && !src.contains("if (row < M)")
                && src.contains("if (col < N)")
                && !src.contains(" < K)")
        );
    }

    #[test]
    fn contiguous_vec4_loads_are_staged_as_vec4() {
        // A `[m][k]` + B `[n][k]` (forward): both run along the stored lines, one shared store per load.
        let base = coop_spec(CoopConfig::C64X128_S4).u32("CONV_MODE", 0).flags(&["VEC_A", "VEC_B"], true);
        let src = gen_coop(&base.clone().flags(&["TRANS_B", "B_COL"], true).bool("DOUBLE_BUF", false));
        assert!(src.contains("var<workgroup> As0: array<vec4<f16>, 640>;"));
        assert!(src.contains("var<workgroup> Bs0: array<vec4<f16>, 1280>;"));
        assert!(src.contains("As0[(tid / 8u + 0u) * 10u + (tid % 8u)] = ra0;"));
        assert!(src.contains("(&As0[(wm * 32u + 16u) * 10u + 4u], 10u);") && !src.contains("As1"));
        // Without column-major tiles a transposed load crosses the stored lines and stays scalar.
        let src = gen_coop(&base.flags(&["TRANS_A", "TRANS_B"], true));
        assert!(src.contains("As0: array<f16, 2560>;") && src.contains("Bs0: array<f16, 4352>;"));
        assert!(!src.contains("<workgroup> As0: array<vec4"));
        // Implicit-GEMM conv loads are scalar taps, only the packed weights are vec4.
        let src = gen_coop(&coop_spec(CoopConfig::C128X64_S4).u32("CONV_MODE", 1).bool("VEC_A", true));
        assert!(src.contains("As0: array<vec4<f16>, 1280>;") && src.contains("Bs0: array<f16, 2304>;"));
    }

    #[test]
    fn dx_direct_w_hoists_kernel_div_and_reads_unpermuted_weight() {
        let spec = coop_spec(CoopConfig::C32X32)
            .flags(&["VEC_C", "CHECK_M", "CHECK_N", "CHECK_K"], true)
            .u32("CONV_MODE", 2)
            .bool("DX_DIRECT_W", true)
            .u32("KH", 3)
            .u32("KW", 3);
        let src = gen_coop(&spec);
        assert!(src.contains("let co_a = k_a / (KH * KW);"));
        assert!(src.contains("let a_kbase = offA + (co_a * M + m0 + tid / 32u) * (KH * KW) + r_a;"));
        assert!(src.contains("MA[a_kbase + 4u * (KH * KW)]"));
        assert!(!src.contains(" * lda "));
    }

    #[test]
    fn residual_up2x_and_general_conv_cat_emit_expected_wgsl() {
        let base = |vc, k| {
            coop_spec(CoopConfig::C32X64)
                .flags(&["OUT_F16", "CHECK_M", "CHECK_N", "CHECK_K"], true)
                .bool("VEC_C", vc)
                .u32("CONV_MODE", 1)
                .u32("KH", k)
                .u32("KW", k)
        };
        let res_src = gen_coop(&base(true, 3).bool("HAS_RESIDUAL", true));
        assert!(res_src.contains("@group(0) @binding(5) var<storage, read> MRES: array<vec4<CT>>;"));
        let res_pos = res_src.find("v += vec4<f32>(MRES[").expect("MRES add");
        let act_pos = res_src.find("v = unary4(ACT, v, act_alpha);").expect("unary4");
        let store_pos = res_src.find("MC[(offC + row * ldc + col) / 4u] = vec4<CT>(v);").expect("MC store");
        assert!(res_pos < act_pos && act_pos < store_pos);

        let up2x_src = gen_coop(&base(false, 2).bool("UP2X", true));
        assert!(up2x_src.contains("let cih0 = i32(coh) - i32(1u - (b2 >> 1u));"));
        assert!(up2x_src.contains("let uqy = b2 >> 1u; let uqx = b2 & 1u; let uw2 = OW * 2u;"));
        let up2x_split = gen_coop(&base(true, 2).flags(&["UP2X", "SPLIT"], true));
        assert!(up2x_split.contains("let cih0 = i32(coh) - i32(1u - (b2 >> 1u));"));
        assert!(!up2x_split.contains("let uqy = b2 >> 1u;"));

        let cat_src = gen_coop(&base(true, 3).u32("CAT", 2));
        assert!(cat_src.contains("fn cat_b(k: u32, i: u32, b1: u32)"));
        assert!(cat_src.contains("let wbase = bitcast<u32>(cih0 * i32(IW) + ciw0);"));
        assert!(cat_src.contains("cat_b(ch, wbase + ky * DHIW + kx * DW, b1)"));
    }

    #[test]
    fn single_buffer_bk16_omits_second_shared_tiles_and_magic_div_is_exact() {
        for cfg in [CoopConfig::C32X128_K16, CoopConfig::C16X256_K16, CoopConfig::C32X64_K16] {
            assert!(cfg.valid());
            assert!(cfg.workgroup_bytes_for(false, false, false) < cfg.workgroup_bytes());
            let spec = coop_spec(cfg).bool("DOUBLE_BUF", false).flags(&["VEC_A", "VEC_B"], true);
            let src = gen_coop(&spec);
            assert!(src.contains("var<workgroup> As0:") && src.contains("var<workgroup> Bs0:"));
            assert!(!src.contains("As1") && !src.contains("Bs1"));
            assert!(src.contains("for (var t = 0u; t < nt; t += 1u)"));
        }
        let fast_src = gen_coop(
            &coop_spec(CoopConfig::C64X64)
                .u32("CONV_MODE", 1)
                .u32("KH", 3)
                .u32("KW", 3)
                .bool("FAST_DIV9", true),
        );
        assert!(fast_src.contains("((k * 7282u) >> 16u)"));
        assert!(!fast_src.contains("/ (KH * KW)"));
        for k in 0..32_768u32 {
            assert_eq!((k * 7282) >> 16, k / 9, "k={k}");
        }
        for r in 0..9u32 {
            assert_eq!((r * 11) >> 5, r / 3, "r={r}");
        }
    }
}
