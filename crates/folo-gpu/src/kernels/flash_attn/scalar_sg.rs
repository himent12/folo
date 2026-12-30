//! Scalar FlashAttention tiles for devices whose subgroups are 32 wide.
//!
//! Four threads (`TP`) share a row of `A` and combine their partial dot products with subgroup shuffles. Reads of
//! shared memory limit these kernels, not arithmetic, so a thread holds the same quarter of `RR` rows and uses
//! every staged word for all of them, and `F16` inputs stay `F16` in shared memory.
//!
//! `A` is the block of `BR` rows a workgroup owns (`Q` in the forward and `dQ` kernels, `K` in the `dK`/`dV`
//! kernel), and the tile is the `BC` rows it streams from the other side.

use std::fmt::Write as _;

use super::{
    ScalarTile, TP, WGSL_BIT_HELPERS, WGSL_FLASH_HELPERS, bnhd_off, bwd_reads, clamp_blk, clamp_regs,
    emit_load_ls_ds, emit_scalar_tile_load, vec4_x_prelude,
};
use crate::kernels::emit_binds;
use crate::pipeline::Spec;

/// Keys that the forward kernel handles per step of its running softmax.
const FWD_CHUNK: u32 = 8;

/// Shape of a subgroup tile, read from a spec.
struct SgTile {
    regs: u32,
    rr: u32,
    br: u32,
    bc: u32,
    x_f16: bool,
    causal: bool,
    out_bnhd: bool,
    key_mask: bool,
}

impl SgTile {
    fn new(spec: &Spec, key_mask: bool) -> Self {
        let regs = clamp_regs(spec);
        SgTile {
            regs,
            rr: clamp_rows(spec),
            br: clamp_blk(spec, "BR"),
            bc: clamp_blk(spec, "BC"),
            x_f16: spec.is_f16() && spec.get_bool("X_F16"),
            causal: spec.get_bool("CAUSAL"),
            out_bnhd: spec.get_bool("OUT_BNHD"),
            key_mask,
        }
    }

    /// `vec4`s per staged row.
    fn sh_d(&self) -> u32 {
        self.regs * TP
    }

    fn threads(&self) -> u32 {
        self.br / self.rr * TP
    }

    /// `(row, register)` pairs a thread holds.
    fn cells(&self) -> impl Iterator<Item = (u32, u32)> + use<> {
        let (rr, regs) = (self.rr, self.regs);
        (0..rr).flat_map(move |r| (0..regs).map(move |u| (r, u)))
    }

    /// Prelude, bindings and the two shared arrays of a tile.
    fn emit_prelude(&self, reads: &[(&str, &str)], rws: &[(&str, &str)], arrays: [&str; 2]) -> String {
        let mut s = String::with_capacity(8192);
        s.push_str(&vec4_x_prelude(self.x_f16));
        s.push_str(WGSL_FLASH_HELPERS);
        s.push_str(WGSL_BIT_HELPERS);
        s.push_str(&emit_binds(reads, rws));
        for name in arrays {
            let _ = writeln!(s, "var<workgroup> {name}: array<XV, {}>;", self.bc * self.sh_d());
        }
        s
    }

    /// Entry point; thread `tp` of its row group holds rows `row_{r}` of the block that starts at `first`.
    ///
    /// Shuffles and ballots address threads by subgroup invocation ID. Nothing ties that to the local invocation
    /// index, so rows and columns follow the former, and `tid` only spreads the loads of shared rows.
    fn emit_main(&self, s: &mut String, first: &str) {
        let mask = if self.key_mask {
            "\n  let num_win = pu(6u); let mask_base = (bi % num_win) * n_kv;"
        } else {
            ""
        };
        let _ = writeln!(
            s,
            "@compute @workgroup_size({})\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32,\n\
             \x20       @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
             \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let d4 = pu(3u);\n\
             \x20 let past = pu(4u); let scale = pf(5u);\n\
             \x20 let {first} = wid.x * {}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;{mask}\n\
             \x20 let grp = sgid * {}u + lane / {TP}u; let tp = lane % {TP}u;\n\
             \x20 let q_base = bh * n_q * d4; let kv_base = bh * n_kv * d4;",
            self.threads(),
            self.br,
            32 / TP,
        );
        for r in 0..self.rr {
            let _ = writeln!(s, "  let row_{r} = {first} + grp * {}u + {r}u;", self.rr);
        }
    }

    /// Declare zeroed registers `{name}_{r}_{u}`.
    fn emit_zeros(&self, s: &mut String, names: &[&str]) {
        for (r, u) in self.cells() {
            s.push_str("  ");
            for name in names {
                let _ = write!(s, "var {name}_{r}_{u} = vec4<f32>(0.0); ");
            }
            s.push('\n');
        }
    }

    /// Fill registers `{name}_{r}_{u}` of row `r` from `buf[row offset + column]` when `ok(r)` holds.
    fn emit_row_loads(&self, s: &mut String, ok: impl Fn(u32) -> String, srcs: &[(&str, &str, String)]) {
        for (r, u) in self.cells() {
            let _ = write!(s, "  if ({} && tp + {}u < d4) {{", ok(r), u * TP);
            for (name, buf, off) in srcs {
                let off = off.replace("{r}", &r.to_string());
                let _ = write!(s, " {name}_{r}_{u} = XVL({buf}[{off} + tp + {}u]);", u * TP);
            }
            s.push_str(" }\n");
        }
    }

    /// Store registers of row `r` when `row_{r} < limit`.
    fn emit_row_stores(&self, s: &mut String, limit: &str, dsts: &[(&str, &str, String)]) {
        for (r, u) in self.cells() {
            let _ = write!(s, "  if (row_{r} < {limit} && tp + {}u < d4) {{", u * TP);
            for (value, buf, off) in dsts {
                let (value, off) = (value.replace("{r}", &r.to_string()), off.replace("{r}", &r.to_string()));
                let _ = write!(
                    s,
                    " {buf}[{off} + tp + {}u] = XVOUT({});",
                    u * TP,
                    value.replace("{u}", &u.to_string())
                );
            }
            s.push_str(" }\n");
        }
    }

    /// Emit `{sum}_{r} = dot({reg}_{r}, row)` over the staged row in registers `{staged}_{u}`.
    fn emit_dot(&self, s: &mut String, sum: &str, reg: &str, staged: &str) {
        for r in 0..self.rr {
            let terms: Vec<_> = (0..self.regs).map(|u| format!("dot({reg}_{r}_{u}, {staged}_{u})")).collect();
            let _ = writeln!(s, "      var {sum}_{r} = {};", terms.join(" + "));
        }
        for r in 0..self.rr {
            let _ = writeln!(
                s,
                "      {sum}_{r} += subgroupShuffleXor({sum}_{r}, 1u); {sum}_{r} += subgroupShuffleXor({sum}_{r}, 2u);"
            );
        }
    }

    /// Read the staged row at `base` of `array` into registers `{name}_{u}`.
    fn emit_staged(&self, s: &mut String, name: &str, array: &str, base: &str) {
        for u in 0..self.regs {
            let _ = writeln!(s, "      let {name}_{u} = XVL({array}[{base} + {}u]);", u * TP);
        }
    }

    /// Emit ` {acc}_{r} += {weight}_{r} * row` for one row `r` of a thread.
    fn axpy(&self, r: u32, (acc, weight, staged): (&str, &str, &str)) -> String {
        (0..self.regs).map(|u| format!(" {acc}_{r}_{u} += {weight}_{r} * {staged}_{u};")).collect()
    }

    /// Emit `body(r)` for every row `r` that tile row `c` counts for. A row it does not count for must not touch the
    /// staged row, which may hold `Inf` or `NaN`. The common case that it counts for all rows costs one branch.
    fn emit_guarded(&self, s: &mut String, body: impl Fn(u32) -> String) {
        let bit = |bits: &str| format!("((({bits}) >> c) & 1u) != 0u");
        let each: String = (0..self.rr)
            .map(|r| format!("      if ({}) {{{}\n      }}\n", bit(&format!("ok_{r}")), body(r)))
            .collect();
        if self.rr == 1 {
            return s.push_str(&each);
        }
        let all: Vec<_> = (0..self.rr).map(|r| format!("ok_{r}")).collect();
        let plain: String = (0..self.rr).map(&body).collect();
        let _ =
            writeln!(s, "      if ({}) {{{plain}\n      }} else {{\n{each}      }}", bit(&all.join(" & ")));
    }

    /// Start the loop over key tiles, and load `K` and `V`. Tiles without a visible key are skipped.
    fn emit_key_tiles(&self, s: &mut String) {
        let (br, bc) = (self.br, self.bc);
        let max_k =
            if self.causal { format!("min(n_kv, past + min(q0 + {br}u, n_q))") } else { "n_kv".into() };
        let _ = writeln!(s, "  let max_k = {max_k};\n  for (var k0 = 0u; k0 < max_k; k0 += {bc}u) {{");
        if self.key_mask {
            // Both subgroups read the same keys, so the skip is uniform across the workgroup.
            let _ = writeln!(
                s,
                "    let kl = k0 + lane;\n\
                 \x20   let km = subgroupBallot(lane < {bc}u && kl < n_kv && key_valid(KEY_MASK[mask_base + kl])).x;\n\
                 \x20   if (km == 0u) {{ continue; }}"
            );
        }
        let tile = ScalarTile {
            size: (bc * self.sh_d(), self.threads(), self.sh_d()),
            rows: ("k0", "n_kv"),
            visible: if self.key_mask { "((km >> c) & 1u) != 0u" } else { "" },
        };
        let src = |buf: &str| format!("{buf}[kv_base + g * d4 + d]");
        emit_scalar_tile_load(s, tile, &[("Ks", &src("K")), ("Vs", &src("V"))], "");
        for r in 0..self.rr {
            // One bit per tile key that counts for row `r`.
            let _ = writeln!(
                s,
                "    let ok_{r} = {}bits_below(sat_sub(k_end_{r}, k0));",
                if self.key_mask { "km & " } else { "" }
            );
        }
    }

    /// Emit `k_end_{r}`: the keys below it may count for row `r`, and none do unless `live(r)`.
    fn emit_key_ends(&self, s: &mut String, live: impl Fn(u32) -> String) {
        for r in 0..self.rr {
            let end = if self.causal { format!("min(n_kv, past + row_{r} + 1u)") } else { "n_kv".into() };
            let _ = writeln!(s, "  let k_end_{r} = select(0u, {end}, {});", live(r));
        }
    }
}

/// Rows of `A` per thread of a subgroup tile.
fn clamp_rows(spec: &Spec) -> u32 {
    match spec.get_u32("RR", 1) {
        2 => 2,
        _ => 1,
    }
}

/// Emit the running softmax over a staged tile, `FWD_CHUNK` keys per step.
///
/// The plain path needs every key of the step to count for every row of the thread, and finite logits. On the exact
/// path, a key that is hidden or whose logit is `-Inf` never touches its value. A `NaN` logit needs no care: its
/// weight is `NaN` whatever `max` made of it, and that reaches the sum and every column of the row.
fn emit_fwd_chunks(s: &mut String, t: &SgTile) {
    let sh_d = t.sh_d();
    let chunk = || 0..FWD_CHUNK;
    let _ = writeln!(
        s,
        "    for (var c0 = 0u; c0 < {}u; c0 += {FWD_CHUNK}u) {{ let base = c0 * {sh_d}u + tp;",
        t.bc
    );
    for k in chunk() {
        t.emit_staged(s, &format!("k{k}"), "Ks", &format!("base + {}u", k * sh_d));
        t.emit_dot(s, &format!("s{k}"), "q", &format!("k{k}"));
        for r in 0..t.rr {
            let _ = writeln!(s, "      s{k}_{r} = logit(s{k}_{r}, scale);");
        }
    }
    let bits: Vec<_> = (0..t.rr).map(|r| format!("ok_{r}")).collect();
    // The sum is finite only if every term is; one that overflows merely takes the exact path.
    let sum: Vec<_> = (0..t.rr).flat_map(|r| chunk().map(move |k| format!("s{k}_{r}"))).collect();
    let maxs: Vec<_> = (0..t.rr).map(|r| format!("m_{r}")).collect();
    let _ = writeln!(
        s,
        "      let probe = {} + {};\n\
         \x20     if (((({}) >> c0) & {}u) == {}u && (bitcast<u32>(probe) & 0x7fffffffu) < 0x7f800000u) {{",
        maxs.join(" * 0.25 + ") + " * 0.25",
        sum.join(" + "),
        bits.join(" & "),
        (1u32 << FWD_CHUNK) - 1,
        (1u32 << FWD_CHUNK) - 1,
    );
    for exact in [false, true] {
        if exact {
            s.push_str("      } else {\n");
        }
        let visible = |k: u32, r: u32| format!("((ok_{r} >> (c0 + {k}u)) & 1u) != 0u");
        for r in 0..t.rr {
            let _ = writeln!(s, "        var mn_{r} = m_{r};");
            for k in chunk() {
                let max = format!("mn_{r} = max(mn_{r}, s{k}_{r});");
                let _ = if exact {
                    writeln!(s, "        if ({}) {{ {max} }}", visible(k, r))
                } else {
                    writeln!(s, "        {max}")
                };
            }
            let _ = writeln!(s, "        let al_{r} = exp(m_{r} - mn_{r}); m_{r} = mn_{r}; l_{r} *= al_{r};");
        }
        for (r, u) in t.cells() {
            let _ = writeln!(s, "        o_{r}_{u} *= al_{r};");
        }
        for k in chunk() {
            s.push_str("        {\n");
            t.emit_staged(s, "v", "Vs", &format!("base + {}u", k * sh_d));
            for r in 0..t.rr {
                let add = format!(
                    "let p_{r} = exp(s{k}_{r} - mn_{r}); l_{r} += p_{r};{}",
                    t.axpy(r, ("o", "p", "v"))
                );
                let _ = if exact {
                    let on = format!("{} && bitcast<u32>(s{k}_{r}) != 0xff800000u", visible(k, r));
                    writeln!(s, "          if ({on}) {{ {add} }}")
                } else {
                    writeln!(s, "          {add}")
                };
            }
            s.push_str("        }\n");
        }
    }
    let _ = writeln!(s, "      }}\n    }}\n    workgroupBarrier();\n  }}");
}

/// Forward pass: `O = softmax(Q K^T scale) V`, with a running maximum `m` and sum `l` per row.
pub(super) fn gen_fwd(spec: &Spec, save_lse: bool, has_key_mask: bool) -> String {
    let t = SgTile::new(spec, has_key_mask);
    let mut reads = vec![("Q", "XV"), ("K", "XV"), ("V", "XV")];
    if has_key_mask {
        reads.push(("KEY_MASK", "f32"));
    }
    let rws: &[(&str, &str)] = if save_lse { &[("O", "XV"), ("LSE", "f32")] } else { &[("O", "XV")] };
    let mut s = t.emit_prelude(&reads, rws, ["Ks", "Vs"]);
    t.emit_main(&mut s, "q0");
    t.emit_zeros(&mut s, &["q", "o"]);
    t.emit_row_loads(&mut s, |r| format!("row_{r} < n_q"), &[("q", "Q", "q_base + row_{r} * d4".into())]);
    for r in 0..t.rr {
        // `-F32::MAX` stands for "no key yet": the first finite maximum scales the empty sums by `exp(-MAX) = 0`.
        let _ = writeln!(s, "  var m_{r} = -3.4028234663852886e38; var l_{r} = 0.0;");
    }
    t.emit_key_ends(&mut s, |r| format!("row_{r} < n_q"));
    t.emit_key_tiles(&mut s);
    emit_fwd_chunks(&mut s, &t);

    for r in 0..t.rr {
        let _ = writeln!(
            s,
            "  let empty_{r} = (bitcast<u32>(l_{r}) & 0x7fffffffu) == 0u; let inv_{r} = select(1.0 / l_{r}, 0.0, empty_{r});"
        );
    }
    let o_val = "select(o_{r}_{u} * inv_{r}, vec4<f32>(0.0), empty_{r})";
    t.emit_row_stores(&mut s, "n_q", &[(o_val, "O", bnhd_off(t.out_bnhd, "row_{r}", "d4"))]);
    if save_lse {
        for r in 0..t.rr {
            let _ = writeln!(
                s,
                "  if (tp == 0u && row_{r} < n_q) {{ if (empty_{r}) {{ LSE[bh * n_q + row_{r}] = neg_inf_f(); }} else {{ LSE[bh * n_q + row_{r}] = m_{r} + log(l_{r}); }} }}"
            );
        }
    }
    s.push_str("}\n");
    s
}

/// `dQ = dS K`, where `dS = P * (dO V^T - D) * scale`.
pub(super) fn gen_dq(spec: &Spec) -> String {
    let t = SgTile::new(spec, spec.get_bool("HAS_KEY_MASK"));
    let mut s = t.emit_prelude(&bwd_reads("XV", t.key_mask), &[("DQ", "XV")], ["Ks", "Vs"]);
    t.emit_main(&mut s, "q0");
    t.emit_zeros(&mut s, &["q", "do", "dq"]);
    t.emit_row_loads(
        &mut s,
        |r| format!("row_{r} < n_q"),
        &[("q", "Q", "q_base + row_{r} * d4".into()), ("do", "DO", bnhd_off(t.out_bnhd, "row_{r}", "d4"))],
    );
    for r in 0..t.rr {
        let load = if t.key_mask {
            format!("let ld = LD[bh * n_q + row_{r}]; ls_{r} = ld.x; ds_{r} = ld.y;")
        } else {
            format!("ls_{r} = LSE[bh * n_q + row_{r}]; ds_{r} = D[bh * n_q + row_{r}];")
        };
        let _ = writeln!(s, "  var ls_{r} = neg_inf_f(); var ds_{r} = 0.0; if (row_{r} < n_q) {{ {load} }}");
    }
    t.emit_key_ends(&mut s, |r| format!("row_{r} < n_q && lse_valid(ls_{r})"));
    t.emit_key_tiles(&mut s);
    let _ = writeln!(s, "    for (var c = 0u; c < {}u; c += 1u) {{ let base = c * {}u + tp;", t.bc, t.sh_d());
    t.emit_staged(&mut s, "k", "Ks", "base");
    t.emit_staged(&mut s, "v", "Vs", "base");
    t.emit_dot(&mut s, "s", "q", "k");
    t.emit_dot(&mut s, "dp", "do", "v");
    t.emit_guarded(&mut s, |r| {
        format!(
            "\n        let w_{r} = exp(logit(s_{r}, scale) - ls_{r}) * (dp_{r} - ds_{r}) * scale;{}",
            t.axpy(r, ("dq", "w", "k"))
        )
    });
    let _ = writeln!(s, "    }}\n    workgroupBarrier();\n  }}");
    t.emit_row_stores(&mut s, "n_q", &[("dq_{r}_{u}", "DQ", "q_base + row_{r} * d4".into())]);
    s.push_str("}\n");
    s
}

/// `dK = dS^T Q` and `dV = P^T dO`; a workgroup owns rows of `K` and `V`, and streams `Q` and `dO`.
pub(super) fn gen_dkv(spec: &Spec) -> String {
    let t = SgTile::new(spec, spec.get_bool("HAS_KEY_MASK"));
    let (need_dk, need_dv) = (spec.get_bool("NEED_DK"), spec.get_bool("NEED_DV"));
    let (br, bq) = (t.br, t.bc);
    let mut s = t.emit_prelude(&bwd_reads("XV", t.key_mask), &[("DK", "XV"), ("DV", "XV")], ["Qs", "dOs"]);
    let _ = writeln!(s, "var<workgroup> Ls: array<f32, {bq}>;\nvar<workgroup> Ds: array<f32, {bq}>;");
    t.emit_main(&mut s, "k0");
    if t.key_mask {
        // Both subgroups read all `BR` keys, so a group without a visible key runs no tile in either.
        let _ = writeln!(
            s,
            "  let kl = k0 + lane;\n\
             \x20 let km = subgroupBallot(lane < {br}u && kl < n_kv && key_valid(KEY_MASK[mask_base + kl])).x;\n\
             \x20 let q_end = select(n_q, 0u, km == 0u);"
        );
        for r in 0..t.rr {
            let _ = writeln!(s, "  let live_{r} = ((km >> (row_{r} - k0)) & 1u) != 0u;");
        }
    } else {
        let _ = writeln!(s, "  let q_end = n_q;");
        for r in 0..t.rr {
            let _ = writeln!(s, "  let live_{r} = row_{r} < n_kv;");
        }
    }
    let mut regs = vec!["k"];
    regs.extend(need_dk.then_some(["v", "dk"]).into_iter().flatten());
    regs.extend(need_dv.then_some("dv"));
    t.emit_zeros(&mut s, &regs);
    let mut srcs = vec![("k", "K", "kv_base + row_{r} * d4".to_string())];
    srcs.extend(need_dk.then(|| ("v", "V", "kv_base + row_{r} * d4".to_string())));
    t.emit_row_loads(&mut s, |r| format!("live_{r}"), &srcs);

    let q_start = if t.causal { "select(0u, k0 - past, k0 > past)" } else { "0u" };
    let _ = writeln!(s, "  for (var q0 = {q_start}; q0 < q_end; q0 += {bq}u) {{");
    emit_scalar_tile_load(
        &mut s,
        ScalarTile { size: (bq * t.sh_d(), t.threads(), t.sh_d()), rows: ("q0", "n_q"), visible: "" },
        &[("Qs", "Q[q_base + g * d4 + d]"), ("dOs", &format!("DO[{} + d]", bnhd_off(t.out_bnhd, "g", "d4")))],
        &emit_load_ls_ds(bq, t.key_mask),
    );
    // One bit per tile query that counts at all, and from it one per query that counts for row `r`.
    let _ = writeln!(
        s,
        "    let ql = min(lane, {}u);\n\
         \x20   let qm = subgroupBallot(lane < {bq}u && q0 + ql < n_q && lse_valid(Ls[ql])).x;",
        bq - 1
    );
    for r in 0..t.rr {
        let causal = if t.causal {
            format!(" & ~bits_below(sat_sub(sat_sub(row_{r}, past), q0))")
        } else {
            String::new()
        };
        let _ = writeln!(s, "    let ok_{r} = select(0u, qm{causal}, live_{r});");
    }
    let _ = writeln!(
        s,
        "    for (var c = 0u; c < {bq}u; c += 1u) {{ let base = c * {}u + tp; let ls = Ls[c];",
        t.sh_d()
    );
    t.emit_staged(&mut s, "q", "Qs", "base");
    t.emit_staged(&mut s, "do", "dOs", "base");
    t.emit_dot(&mut s, "s", "k", "q");
    if need_dk {
        t.emit_dot(&mut s, "dp", "v", "do");
    }
    t.emit_guarded(&mut s, |r| {
        let mut body = format!("\n        let p_{r} = exp(logit(s_{r}, scale) - ls);");
        if need_dv {
            body.push_str(&t.axpy(r, ("dv", "p", "do")));
        }
        if need_dk {
            let _ = write!(body, "\n        let w_{r} = p_{r} * (dp_{r} - Ds[c]) * scale;");
            body.push_str(&t.axpy(r, ("dk", "w", "q")));
        }
        body
    });
    let _ = writeln!(s, "    }}\n    workgroupBarrier();\n  }}");
    let off = || "kv_base + row_{r} * d4".to_string();
    let mut outs = Vec::new();
    outs.extend(need_dk.then(|| ("dk_{r}_{u}", "DK", off())));
    outs.extend(need_dv.then(|| ("dv_{r}_{u}", "DV", off())));
    t.emit_row_stores(&mut s, "n_kv", &outs);
    s.push_str("}\n");
    s
}
