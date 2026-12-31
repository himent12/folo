//! How the threads of a workgroup fill the tiles of the regular GEMM generator.
//!
//! A row of a tile holds one `k` in `vec4`s, each covering four neighbouring rows of `A` or columns of `B`. A thread
//! gathers all four values of a `vec4` and stores them together. The inner product then reads each `vec4` with one
//! load, where a tile of scalars takes four, and no two threads ever write into the same `vec4`.

use std::fmt::Write as _;

use super::shader::{CommonSpec, b_load_stmt, conv_setup, guarded_assign};
use crate::kernels::conv;
use crate::pipeline::Spec;

/// Position inside a tile as a function of `tid`: `Σ (tid / div % rem) · mul + add`.
#[derive(Clone, Copy, Debug)]
struct Pos {
    terms: [(u32, u32, u32); 2],
    add: u32,
}

impl Pos {
    fn new(div: u32, rem: u32, add: u32) -> Self {
        Self { terms: [(div, rem, 1), (1, 1, 0)], add }
    }

    /// The part that depends on `tid`. All units of a thread share it. `threads` drops a remainder that changes
    /// nothing for `tid < threads`.
    fn base(&self, threads: Option<u32>) -> String {
        let term = |(div, rem, mul): (u32, u32, u32)| {
            let remainder = threads.is_none_or(|t| div * rem < t);
            let ops = [('/', div, div > 1), ('%', rem, remainder), ('*', mul, mul > 1)];
            let ops = ops.into_iter().filter(|op| op.2);
            ops.fold("tid".to_string(), |s, (op, by, _)| format!("{s} {op} {by}u"))
        };
        let terms: Vec<_> = self.terms.into_iter().filter(|t| t.1 > 1).map(term).collect();
        if terms.is_empty() { "0u".into() } else { terms.join(" + ") }
    }

    #[cfg(test)]
    fn at(&self, tid: u32) -> u32 {
        self.terms.into_iter().map(|(div, rem, mul)| tid / div % rem * mul).sum::<u32>() + self.add
    }
}

/// One `vec4` of a thread: its `k` in the tile and its place `q` along the row. With `rows == 4` the thread owns the
/// four `vec4`s from `k` on.
#[derive(Clone, Copy, Debug)]
struct Unit {
    k: Pos,
    q: Pos,
    rows: u32,
}

/// The units of each thread for a tile of `bk` rows of `n4` `vec4`s. Neighbouring threads take neighbouring `k`, for
/// operands stored along `K`; in `blocks` of four by four, whose stored `vec4`s run along `K`.
fn along_k(threads: u32, bk: u32, n4: u32, blocks: bool) -> Vec<Unit> {
    let rows = if blocks { 4 } else { 1 };
    let (run, step) = (bk / rows, threads / (bk / rows));
    (0..run * n4 / threads)
        .map(|u| Unit {
            k: Pos { terms: [(1, run, rows), (1, 1, 0)], add: 0 },
            q: Pos::new(run, step, u * step),
            rows,
        })
        .collect()
}

/// The units of each thread where every thread keeps one `q`. Up to `lanes` neighbouring threads share it and take
/// neighbouring `k`: as many as divide the threads of one `q` evenly.
fn across(threads: u32, bk: u32, n4: u32, lanes: u32) -> Vec<Unit> {
    let share = threads / n4;
    let lanes =
        (1..=lanes.min(share)).rev().find(|&l| share.is_multiple_of(l)).expect("a thread for every q");
    (0..bk * n4 / threads)
        .map(|u| Unit {
            k: Pos { terms: [(1, lanes, 1), (lanes * n4, share / lanes, lanes)], add: u * share },
            q: Pos::new(lanes, n4, 0),
            rows: 1,
        })
        .collect()
}

/// Loads and stores of one tile.
pub(super) struct TilePlan {
    /// Workgroup array and private registers.
    names: (&'static str, &'static str),
    units: Vec<(String, String, u32)>,
    /// `vec4`s per tile row. Runs of threads along `k` would meet in one memory bank without the extra one.
    pub width: u32,
    /// Declarations before the `K` loop.
    pub setup: String,
    /// Fills the registers from storage for the tile that starts at `k0`.
    pub load: String,
}

impl TilePlan {
    /// Declares the thread's place in the tile as `{tile}k` and `{tile}q`.
    fn new(names: (&'static str, &'static str), units: &[Unit], width: u32, threads: u32) -> Self {
        let (tile, first) = (names.0, units[0]);
        // Only NVIDIA's compiler tells the two spellings apart, and it schedules the whole loop differently. On an
        // RTX 4080 SUPER, 3×3 convolutions took 14% longer without the remainder in `q`, and `Aᵀ · B` 16% longer
        // with one in `k`.
        let (k, q) = (first.k.base(Some(threads)), first.q.base(None));
        let setup = format!("  let {tile}k = {k}; let {tile}q = {q};\n");
        let place =
            |u: &Unit| (format!("({tile}k + {}u)", u.k.add), format!("({tile}q + {}u)", u.q.add), u.rows);
        Self { names, units: units.iter().map(place).collect(), width, setup, load: String::new() }
    }

    /// Private `vec4`s a thread needs.
    pub fn registers(&self) -> u32 {
        self.units.iter().map(|u| u.2).sum()
    }

    /// Stores the registers into the tile whose first row is `k0`.
    pub fn store(&self, k0: u32) -> String {
        let (mut s, mut reg, (tile, regs)) = (String::new(), 0, self.names);
        for (k, q, rows) in &self.units {
            for r in 0..*rows {
                let _ = writeln!(s, "    {tile}[{}u + {k}][{q}] = {regs}[{reg}];", k0 + r);
                reg += 1;
            }
        }
        s
    }
}

/// An operand of a plain product (or of a weight gradient) as the storage buffer holds it.
struct Stored<'a> {
    buf: &'a str,
    vec: bool,
    /// `K` runs along the stored rows.
    along_k: bool,
    /// Offset, leading dimension, first row or column of the tile, and their number.
    dims: [&'a str; 4],
    /// Checks against the last row or column, and against `K`.
    check: (bool, bool),
}

impl Stored<'_> {
    fn load(&self, c: &CommonSpec, plan: &TilePlan) -> String {
        let [off, ld, first, limit] = self.dims;
        let (mut s, mut reg, regs) = (String::new(), 0, plan.names.1);
        let cat = c.cat > 1 && self.buf == "B";
        for (k, q, rows) in &plan.units {
            if self.vec && !self.along_k {
                let _ = writeln!(s, "    {{ let k = k0 + {k}; let i = {first} / 4u + {q};");
                let value = if cat {
                    "cat_b(k, i, b1)".into()
                } else {
                    format!("{}[{off} / 4u + k * ({ld} / 4u) + i]", self.buf)
                };
                let ok = format!("i * 4u < {limit}");
                s.push_str(&guarded_assign(
                    self.check.0.then_some(&ok),
                    self.check.1.then_some("k < K"),
                    &format!("{regs}[{reg}]"),
                    &format!("vec4<f32>({value})"),
                    "vec4<f32>(0.0)",
                ));
                s.push_str("    }\n");
                reg += 1;
                continue;
            }
            let _ = writeln!(s, "    {{ let k = k0 + {k}; let i = {first} + {q} * 4u;");
            let (at, step) = match (self.along_k, c.mode == 3 && !c.per_img) {
                (true, true) => ("k / OHOW * SAN + k % OHOW + i * OHOW".into(), "OHOW"),
                (true, false) => (format!("i * {ld} + k"), ld),
                (false, _) => (format!("k * {ld} + i"), "1u"),
            };
            if !cat {
                let _ = writeln!(s, "    let at = {off} + {at};");
            }
            let k_ok = self.check.1.then_some("k < K");
            if *rows == 4 {
                for j in 0..4 {
                    let ok = format!("i + {j}u < {limit}");
                    let _ = writeln!(s, "    var q{j}: vec4<f32>;");
                    s.push_str(&guarded_assign(
                        self.check.0.then_some(&ok),
                        k_ok,
                        &format!("q{j}"),
                        &format!("vec4<f32>({}[(at + {j}u * {step}) / 4u])", self.buf),
                        "vec4<f32>(0.0)",
                    ));
                }
                for j in 0..4 {
                    let _ = writeln!(
                        s,
                        "    {regs}[{}] = vec4<f32>(q0[{j}], q1[{j}], q2[{j}], q3[{j}]);",
                        reg + j
                    );
                }
            } else {
                for j in 0..4 {
                    let ok = format!("i + {j}u < {limit}");
                    let value = match (cat, self.vec) {
                        (true, _) => format!("cat_b(k, i + {j}u, b1)"),
                        // Rows start at multiples of four, so all four values have the same place in their vec4.
                        (_, true) => format!("{}[(at + {j}u * {step}) / 4u][at % 4u]", self.buf),
                        _ => format!("{}[at + {j}u * {step}]", self.buf),
                    };
                    s.push_str(&guarded_assign(
                        self.check.0.then_some(&ok),
                        k_ok,
                        &format!("{regs}[{reg}][{j}]"),
                        &format!("f32({value})"),
                        "0.0",
                    ));
                }
            }
            s.push_str("    }\n");
            reg += rows;
        }
        s
    }
}

/// How `threads` threads fill the tile of `A`.
pub(super) fn plan_a(c: &CommonSpec, threads: u32) -> TilePlan {
    let n4 = c.bm / 4;
    let blocks = c.va && !c.ta && (c.bk / 4 * n4).is_multiple_of(threads);
    let units = if c.ta { across(threads, c.bk, n4, 1) } else { along_k(threads, c.bk, n4, blocks) };
    let a = Stored {
        buf: "A",
        vec: c.va,
        along_k: !c.ta,
        dims: ["offA", "lda", "m0", "M"],
        check: (c.check_m, c.check_k),
    };
    let mut plan = TilePlan::new(("As", "ra"), &units, n4 + u32::from(!c.ta), threads);
    plan.load = a.load(c, &plan);
    plan
}

/// How `threads` threads fill the tile of `B`: a matrix, or the image windows of a convolution.
pub(super) fn plan_b(c: &CommonSpec, spec: &Spec, threads: u32) -> TilePlan {
    let n4 = c.bn / 4;
    match c.mode {
        0 => {
            let blocks = c.vb && c.tb && (c.bk / 4 * n4).is_multiple_of(threads);
            let units = if c.tb { along_k(threads, c.bk, n4, blocks) } else { across(threads, c.bk, n4, 1) };
            let b = Stored {
                buf: "B",
                vec: c.vb,
                along_k: c.tb,
                dims: ["offB", "ldb", "n0", "N"],
                check: (c.check_n, c.check_k),
            };
            let mut plan = TilePlan::new(("Bs", "rb"), &units, n4 + u32::from(c.tb), threads);
            plan.load = b.load(c, &plan);
            plan
        }
        3 => {
            // Neighbouring threads take a run of `k` of the same four columns.
            let run = spec.get_u32("WG_RUN", c.bk.min(16));
            let window = (spec.get_u32("KH", 1), spec.get_u32("KW", 1));
            let wb = conv::wgrad_b_units(threads, c.bk, n4, run);
            let units =
                wb.units.iter().map(|w| (format!("({} * {run}u + wl)", w.kq), w.jj.clone(), 1)).collect();
            let column = |w: &conv::WgradUnit, j| conv::WgradUnit {
                kq: w.kq.clone(),
                jj: format!("{} * 4u + {j}u", w.jj),
            };
            let columns = conv::WgradPlan {
                units: wb.units.iter().flat_map(|w| (0..4).map(move |j| column(w, j))).collect(),
                mask: (window.0 * window.1 <= 32).then_some(window),
                hoist: 16,
                ..wb
            };
            let mut setup = String::new();
            super::shader::emit_wgrad_setup(&mut setup, c, spec, Some(&columns));
            let load = conv::wgrad_b_load(
                &columns,
                "B",
                |u| format!("rb[{}][{}]", u / 4, u % 4),
                "f32",
                "0.0",
                c.per_img,
                (c.check_k, c.check_n),
            );
            TilePlan { names: ("Bs", "rb"), units, width: n4 + 1, setup, load }
        }
        _ => plan_windows(c, spec, threads),
    }
}

/// `B` of `CONV_MODE` 1 and 2: each thread keeps four neighbouring output columns for the whole `K` loop.
fn plan_windows(c: &CommonSpec, spec: &Spec, threads: u32) -> TilePlan {
    let n4 = c.bn / 4;
    let units = across(threads, c.bk, n4, 4);
    let mut plan = TilePlan::new(("Bs", "rb"), &units, n4 + 1, threads);
    let masked = c.tap_mask || c.dx_tap_mask || c.phase_tap_mask;
    // What the loads need to know about each column.
    let state: &[(&str, &str)] = match (masked, c.mode, c.phase) {
        (true, _, true) => &[("vm", "u32"), ("pbase", "u32")],
        (true, ..) => &[("vm", "u32"), ("cbase", "u32")],
        (_, 1, _) => &[("cih0", "i32"), ("ciw0", "i32"), ("cjok", "bool")],
        (_, _, true) => &[("ca", "i32"), ("cb", "i32"), ("cjok", "bool")],
        _ => &[("cih", "i32"), ("ciw", "i32"), ("cjok", "bool")],
    };
    for (i, (name, ty)) in state.iter().enumerate() {
        let _ = writeln!(plan.setup, "  var col{i}: vec4<{ty}>; // {name}");
    }
    for j in 0..4 {
        let st = conv_setup(c, spec, &format!("Bsq * 4u + {j}u"), "cbase");
        if j == 0 {
            plan.setup.insert_str(0, &format!("{}{}\n", st.dims, st.consts));
        }
        let _ = write!(plan.setup, "  {{\n{}", st.column);
        for (i, (name, _)) in state.iter().enumerate() {
            let _ = writeln!(plan.setup, "  col{i}[{j}] = {name};");
        }
        plan.setup.push_str("  }\n");
    }
    for (reg, (k, ..)) in plan.units.iter().enumerate() {
        for j in 0..4 {
            plan.load.push_str("    {");
            for (i, (name, _)) in state.iter().enumerate() {
                let _ = write!(plan.load, " let {name} = col{i}[{j}];");
            }
            plan.load.push('\n');
            plan.load.push_str(&b_load_stmt(
                c,
                (k, "0u"),
                ("B", "cbase", &format!("rb[{reg}][{j}]"), "f32", "0.0"),
            ));
            plan.load.push_str("    }\n");
        }
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::gemm::{GemmDesc, TileConfig, base_spec, gen_gemm};

    /// Every `vec4` of the tile belongs to exactly one thread.
    #[track_caller]
    fn check(units: &[Unit], threads: u32, bk: u32, n4: u32) {
        let mut seen = vec![0; (bk * n4) as usize];
        for (tid, u) in (0..threads).flat_map(|t| units.iter().map(move |u| (t, u))) {
            for r in 0..u.rows {
                let (k, q) = (u.k.at(tid) + r, u.q.at(tid));
                assert!(k < bk && q < n4, "{threads} threads, {bk}×{n4}: ({k}, {q}) lies outside, {u:?}");
                seen[(k * n4 + q) as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "{threads} threads, {bk}×{n4}: {units:?}");
    }

    /// Every tile side that [`TileConfig::valid`] allows, powers of two or not.
    #[test]
    fn threads_cover_each_tile_once() {
        let (mut uneven, mut blocks) = (0, 0);
        for threads in 1..=256u32 {
            let divides = |d: &u32| threads.is_multiple_of(*d);
            for bk in (4..=256).step_by(4).filter(divides) {
                for n4 in (1..=64).filter(divides).filter(|n4| (bk * n4).is_multiple_of(threads)) {
                    check(&along_k(threads, bk, n4, false), threads, bk, n4);
                    if (bk / 4 * n4).is_multiple_of(threads) {
                        check(&along_k(threads, bk, n4, true), threads, bk, n4);
                        blocks += 1;
                    }
                    for lanes in [1, 2, 4, 8] {
                        check(&across(threads, bk, n4, lanes), threads, bk, n4);
                        uneven += u32::from(!(threads / n4).is_multiple_of(lanes.min(threads / n4)));
                    }
                }
            }
        }
        assert!(uneven > 100 && blocks > 100, "{uneven} {blocks}");
    }

    /// WGSL lets a write to one component of a `vec4` touch all four, so two threads must never share one.
    #[test]
    fn tiles_are_written_in_whole_vectors_and_fit_their_budget() {
        let tiles = [
            TileConfig::LARGE,
            TileConfig::MEDIUM,
            TileConfig::SMALL,
            TileConfig::SMALL_8X8,
            TileConfig::SMALL_16K,
            TileConfig::WIDE_16K,
            TileConfig::TALL_16K,
            TileConfig::ROWS32,
            TileConfig::HALF,
            TileConfig::ROWS16,
            TileConfig::DEEP,
            TileConfig::COMPACT_32X16,
            TileConfig { bm: 16, bn: 32, bk: 32, tm: 4, tn: 4 },
            TileConfig { bm: 32, bn: 32, bk: 64, tm: 4, tn: 4 },
        ];
        let modes = [(0, ""), (1, ""), (1, "SUBPIXEL"), (2, ""), (2, "PHASE"), (3, "SPLIT"), (3, "PER_IMG")];
        for (cfg, (mode, flag)) in tiles.into_iter().flat_map(|t| modes.map(|m| (t, m))) {
            for bits in 0..if mode == 0 { 16 } else { 2 } {
                let set = |b: u32| bits >> b & 1 == 1;
                let g = GemmDesc::new(cfg.bm as usize, cfg.bn as usize, 4096, set(1), set(2), 1);
                let spec =
                    base_spec(&g, cfg).u32("CONV_MODE", mode).bool("VEC_A", set(0)).bool("VEC_B", set(3));
                let spec = spec.bool("TRANS_A", set(1)).bool("TRANS_B", set(2));
                let wgsl = gen_gemm(&if flag.is_empty() { spec } else { spec.bool(flag, true) });
                let what = format!("{cfg:?} mode {mode} {flag} {bits:04b}");
                let (mut bytes, mut stores) = (0, 0);
                for l in wgsl.lines().map(str::trim) {
                    if let Some(dims) = l.strip_prefix("var<workgroup> ") {
                        let dims = dims.split_once("array<array<vec4<f32>, ").expect("a tile of vec4").1;
                        let (width, depth) = dims.trim_end_matches(">;").split_once(">, ").unwrap();
                        bytes += 16 * width.parse::<u32>().unwrap() * depth.parse::<u32>().unwrap();
                    } else if l.starts_with("As[") || l.starts_with("Bs[") {
                        let (tile, value) = l.split_once(" = ").unwrap();
                        assert!(
                            tile.matches('[').count() == 2 && value.matches('[').count() == 1,
                            "{what}: {l}"
                        );
                        stores += 1;
                    }
                }
                assert_eq!(stores, 3 * (cfg.bm + cfg.bn) / 4 * cfg.bk / cfg.threads(), "{what}");
                assert!(bytes <= cfg.workgroup_bytes(), "{what}: {bytes} B");
            }
        }
    }
}
