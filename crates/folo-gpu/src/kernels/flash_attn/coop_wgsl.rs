//! Shared-memory layout and WGSL emitters of the tensor-core attention kernels.
//!
//! Every workgroup array is made of `vec4`s, so staging, score and `P` traffic moves 8 or 16 bytes per access
//! instead of 2 or 4. `coopLoad`/`coopStoreT` strides and offsets count `vec4`s.

use std::fmt::Write as _;

use super::{
    FlashAttnConfig, TILED_MAX_HD, WGSL_BIT_HELPERS, WGSL_FLASH_HELPERS, emit_binds, vec4_x_prelude,
};
use crate::DType;
use crate::context::GpuContext;
use crate::pipeline::Spec;

const PAD: u32 = 8;
const LOADS_IN_FLIGHT: u32 = 8;
const XYZW: [&str; 4] = ["x", "y", "z", "w"];

pub(super) fn lane_of(pfx: &str, i: u32) -> String {
    format!("{pfx}_{}.{}", i / 4, XYZW[(i % 4) as usize])
}

pub(super) fn reduce4(op: &str, v: &str) -> String {
    if op == "+" {
        format!("(({v}.x + {v}.y) + ({v}.z + {v}.w))")
    } else {
        format!("{op}({op}({v}.x, {v}.y), {op}({v}.z, {v}.w))")
    }
}

/// Tile of a tensor-core attention kernel (`outer` resident rows vs `inner` streamed rows; all multiples of 4).
#[derive(Clone, Copy)]
pub(super) struct CoopTile {
    pub hd: u32,
    pub outer: u32,
    pub inner: u32,
    pub stride_s: u32,
}

impl CoopTile {
    pub fn n_sg(self) -> u32 {
        self.outer / 16
    }
    pub fn threads(self) -> u32 {
        32 * self.n_sg()
    }
    pub fn k_tiles(self) -> u32 {
        self.hd / 16
    }
    pub fn d4(self) -> u32 {
        self.hd / 4
    }
    pub fn stride_d(self) -> u32 {
        self.hd + PAD
    }
    fn stride_p(self) -> u32 {
        self.inner + PAD
    }
    pub fn half_buf(self) -> u32 {
        self.inner * self.stride_d()
    }
    fn buf_len(self) -> u32 {
        (2 * self.inner).max(self.outer) * self.stride_d()
    }
    fn ss_len(self) -> u32 {
        self.n_sg() * 16 * self.stride_s
    }
    fn ps_len(self) -> u32 {
        self.n_sg() * 16 * self.stride_p()
    }
    pub fn shared_bytes(self) -> u32 {
        self.buf_len() * 2 + self.ss_len() * 4 + self.ps_len() * 2
    }

    fn assert_bounds(self, tag: &str) {
        let (sd, ss, sp) = (self.stride_d(), self.stride_s, self.stride_p());
        let last = |stride: u32| 15 * stride + 16;
        let k_off = (self.k_tiles() - 1) * 16;
        assert!(
            (self.n_sg() - 1) * 16 * sd + k_off + last(sd) <= self.buf_len()
                && self.half_buf() + (self.inner - 16) * sd + k_off + last(sd) <= self.buf_len()
                && (self.n_sg() - 1) * 16 * ss + 16 + last(ss) <= self.ss_len()
                && (self.n_sg() - 1) * 16 * sp + (self.inner - 16) + last(sp) <= self.ps_len(),
            "{tag} fragment out of bounds"
        );
        assert!(
            (sd * 2).is_multiple_of(16) && (ss * 4).is_multiple_of(16) && (sp * 2).is_multiple_of(16),
            "{tag} fragment rows are not aligned to 16 bytes"
        );
    }

    fn buf(self, base: &str, off: u32) -> String {
        format!("&Buf[{base}{}u], {}u", off / 4, self.stride_d() / 4)
    }
    pub fn ss(self, col: u32) -> String {
        format!("&Ss[s_base + {}u], {}u", col / 4, self.stride_s / 4)
    }
    fn ps(self, col: u32) -> String {
        format!("&Ps[p_base + {}u], {}u", col / 4, self.stride_p() / 4)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_header(
        self,
        s: &mut String,
        tag: &str,
        reads: &[(&str, &str)],
        rws: &[(&str, &str)],
        (causal, has_key_mask): (bool, bool),
        extra_wg: &str,
        (tile0, sg0, row): (&str, &str, &str),
    ) {
        self.assert_bounds(tag);
        let (n_sg, d4) = (self.n_sg(), self.d4());
        s.push_str(&vec4_x_prelude(true));
        s.push_str(WGSL_FLASH_HELPERS);
        s.push_str(WGSL_BIT_HELPERS);
        s.push_str(WGSL_COOP_HELPERS);
        if causal {
            s.push_str(WGSL_FLAGS);
        }
        s.push_str(&emit_binds(reads, rws));
        let mask_setup = if has_key_mask {
            "  let num_win = pu(5u); let mask_base = (bi % num_win) * n_kv;\n"
        } else {
            ""
        };
        let _ = writeln!(
            s,
            "var<workgroup> Buf: array<vec4<f16>, {}>;\n{extra_wg}\
             var<workgroup> Ss: array<vec4<f32>, {}>;\nvar<workgroup> Ps: array<vec4<f16>, {}>;\n\
             @compute @workgroup_size({})\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32,\n\
             \x20       @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
             \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let past = pu(3u); let scale = pf(4u);\n\
             \x20 let no_fma = select(0u, 1u, heads == 0u);\n\
             \x20 let {tile0} = wid.x * {}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
             {mask_setup}\
             \x20 let sg = min(sgid, {}u); let r_loc = lane >> 1u; let half = lane & 1u;\n\
             \x20 let {sg0} = {tile0} + sg * 16u; let {row} = {sg0} + r_loc;\n\
             \x20 let q_base4 = bh * n_q * {d4}u; let kv_base4 = bh * n_kv * {d4}u;\n\
             \x20 let ld_r0 = tid / {d4}u; let ld_c4 = tid - ld_r0 * {d4}u;\n\
             \x20 let s_base = sg * {}u; let p_base = sg * {}u;\n\
             \x20 let s_row = s_base + r_loc * {}u + half * 4u; let p_row = p_base + r_loc * {}u + half * 4u;",
            self.buf_len() / 4,
            self.ss_len() / 4,
            self.ps_len() / 4,
            self.threads(),
            self.outer,
            n_sg - 1,
            4 * self.stride_s,
            4 * self.stride_p(),
            self.stride_s / 4,
            self.stride_p() / 4,
        );
        if causal {
            let _ = writeln!(s, "  if (tid < 4u) {{ atomicStore(&Nf[tid], 0u); }}");
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_load(
        self,
        s: &mut String,
        ind: &str,
        rows: u32,
        pair: bool,
        base: &str,
        limit: &str,
        isolate: &[&str],
        body: impl Fn(&str, &str, &str, u32) -> String,
    ) {
        let (d4, threads, sd4) = (self.d4(), self.threads(), self.stride_d() / 4);
        assert!((rows * d4).is_multiple_of(threads), "a tile load must fill the workgroup");
        let whole_rows = threads.is_multiple_of(d4);
        let loads: Vec<u32> = (0..rows * d4 / threads).collect();
        for chunk in loads.chunks(LOADS_IN_FLIGHT as usize) {
            let _ = writeln!(s, "{ind}{{");
            for &u in chunk {
                let (pos, col) = if whole_rows {
                    (format!("let r_{u} = ld_r0 + {}u;", u * (threads / d4)), "ld_c4".to_string())
                } else {
                    (
                        format!(
                            "let i_{u} = tid + {}u; let r_{u} = i_{u} / {d4}u; let c_{u} = i_{u} - r_{u} * {d4}u;",
                            u * threads
                        ),
                        format!("c_{u}"),
                    )
                };
                let vb = if pair { format!(" var vb_{u} = vec4<f16>(f16(0.0));") } else { String::new() };
                let _ = writeln!(
                    s,
                    "{ind}  {pos} let g_{u} = {base} + r_{u}; var va_{u} = vec4<f16>(f16(0.0));{vb}\n\
                     {ind}  if (g_{u} < {limit}) {{ {} }}",
                    body(&format!("r_{u}"), &format!("g_{u}"), &col, u),
                );
            }
            if !isolate.is_empty() {
                let sum: Vec<_> =
                    chunk.iter().flat_map(|u| isolate.iter().map(move |v| format!("{v}_{u}"))).collect();
                let _ = writeln!(s, "{ind}  if (tri) {{ if (nonfinite4({})) {{", sum.join(" + "));
                for &u in chunk {
                    let bad = isolate
                        .iter()
                        .map(|v| format!("nonfinite4({v}_{u})"))
                        .collect::<Vec<_>>()
                        .join(" || ");
                    let zero: String =
                        isolate.iter().map(|v| format!("{v}_{u} = vec4<f16>(f16(0.0)); ")).collect();
                    let _ = writeln!(s, "{ind}    if ({bad}) {{ {zero}nf_set({base} - nf0 + r_{u}); }}");
                }
                let _ = writeln!(s, "{ind}  }} }}");
            }
            for &u in chunk {
                let col = if whole_rows { "ld_c4".to_string() } else { format!("c_{u}") };
                let vb = if pair {
                    format!(" Buf[sb + {}u] = vb_{u};", self.half_buf() / 4)
                } else {
                    String::new()
                };
                let _ = writeln!(s, "{ind}  {{ let sb = r_{u} * {sd4}u + {col}; Buf[sb] = va_{u};{vb} }}");
            }
            let _ = writeln!(s, "{ind}}}");
        }
    }

    pub fn emit_stage(
        self,
        s: &mut String,
        pfx: &str,
        base: &str,
        limit: &str,
        body: impl Fn(&str, &str, &str, u32) -> String,
    ) {
        self.emit_load(s, "  ", self.outer, false, base, limit, &[], body);
        let _ = writeln!(s, "  workgroupBarrier();");
        for kt in 0..self.k_tiles() {
            let at = self.buf(&format!("sg * {}u + ", 4 * self.stride_d()), kt * 16);
            let _ = writeln!(s, "  let {pfx}_{kt} = coopLoadT<coop_mat16x16<f16, A>>({at});");
        }
        let _ = writeln!(s, "  workgroupBarrier();");
    }

    pub fn emit_matmul_t(self, s: &mut String, a_pfx: &str, b_off: u32) {
        let _ =
            writeln!(s, "    {{\n      var c0 = coop_mat16x16<f32, C>(); var c1 = coop_mat16x16<f32, C>();");
        for kt in 0..self.k_tiles() {
            let _ = writeln!(
                s,
                "      {{\n\
                 \x20       let b0 = coopLoad<coop_mat16x16<f16, B>>({});\n\
                 \x20       let b1 = coopLoad<coop_mat16x16<f16, B>>({});\n\
                 \x20       c0 = coopMultiplyAdd({a_pfx}_{kt}, b0, c0); c1 = coopMultiplyAdd({a_pfx}_{kt}, b1, c1);\n      }}",
                self.buf("", b_off + kt * 16),
                self.buf("", b_off + 16 * self.stride_d() + kt * 16),
            );
        }
        let _ = writeln!(
            s,
            "      coopStoreT(c0, {}); coopStoreT(c1, {});\n      subgroupBarrier();\n    }}",
            self.ss(0),
            self.ss(16)
        );
    }

    // Uniform zero `no_fma` prevents FMA contraction of `Ss * scale - m`.
    pub fn emit_logits(self, s: &mut String, first: u32) {
        for g in 0..4 {
            let _ = writeln!(
                s,
                "    let sv_{} = bitcast<vec4<f32>>(bitcast<vec4<u32>>(Ss[s_row + {g}u] * scale) | vec4<u32>(no_fma));",
                first + g
            );
        }
    }

    pub fn emit_p_matmul(self, s: &mut String, b_off: u32, then: impl Fn(u32) -> String) {
        let _ = writeln!(s, "    {{");
        for pt in 0..self.inner / 16 {
            let _ = writeln!(s, "    let fp{pt} = coopLoadT<coop_mat16x16<f16, A>>({});", self.ps(pt * 16));
        }
        for dt in 0..self.k_tiles() {
            let _ = writeln!(s, "    {{\n      var r = coop_mat16x16<f32, C>();");
            for pt in 0..self.inner / 16 {
                let _ = writeln!(
                    s,
                    "      {{ let b = coopLoadT<coop_mat16x16<f16, B>>({}); r = coopMultiplyAdd(fp{pt}, b, r); }}",
                    self.buf("", b_off + pt * 16 * self.stride_d() + dt * 16),
                );
            }
            let _ = writeln!(s, "      {}\n    }}", then(dt));
        }
        let _ = writeln!(s, "    }}");
    }
}

/// `ok4(bits, g)`: bits `4g..4g+4` as a mask.
///
/// `mag4(v)` orders the magnitudes of finite values as integers and wraps `NaN` and `Inf` to the bottom of the
/// range, so an integer `max` finds the largest finite magnitude without a branch; `mag_f32` turns it back.
const WGSL_COOP_HELPERS: &str = "\
fn ok4(bits: u32, g: u32) -> vec4<bool> { return (vec4<u32>(bits >> (4u * g)) & vec4<u32>(1u, 2u, 4u, 8u)) != vec4<u32>(0u); }\n\
fn mag4(v: vec4<f32>) -> vec4<u32> { return (bitcast<vec4<u32>>(v) << vec4<u32>(1u)) + vec4<u32>(0x01000000u); }\n\
fn mag_f32(m: u32) -> f32 { return bitcast<f32>(sat_sub(m, 0x01000000u) >> 1u); }\n\
fn nonfinite1(v: f32) -> bool { return (bitcast<u32>(v) & 0x7fffffffu) >= 0x7f800000u; }\n";

/// Flags of non-finite streamed rows, in causal kernels.
///
/// An MMA computes `0 * Inf = NaN`, so a zero weight does not keep such a row out of the resident rows that must
/// not see it. In the tiles that some resident row sees only in part (`tri`), the load therefore stages non-finite
/// `vec4`s as zeros and flags their row ([`CoopTile::emit_load`]). After the loop, each lane adds what the flagged
/// rows contribute to its own row, if that sees them, from the storage buffers ([`emit_flagged_rows`]).
///
/// Flag `i` belongs to row `nf0 + i`, where `nf0` is the first row of the first such tile. They span at most
/// `outer + inner <= 128` rows.
const WGSL_FLAGS: &str = "\
var<workgroup> Nf: array<atomic<u32>, 4>;\n\
fn nonfinite4(v: vec4<f16>) -> bool { return any((bitcast<vec4<u32>>(vec4<f32>(v)) & vec4<u32>(0x7fffffffu)) >= vec4<u32>(0x7f800000u)); }\n\
fn nf_set(i: u32) { atomicOr(&Nf[(i >> 5u) & 3u], 1u << (i & 31u)); }\n\
fn nf_bits(i: u32) -> u32 { return atomicLoad(&Nf[(i >> 5u) & 3u]) >> (i & 31u); }\n\
fn tile_flags(tri: bool, i: u32) -> u32 { if (tri) { return nf_bits(i); } return 0u; }\n";

pub(super) fn emit_flagged_rows(s: &mut String, live: &str, row: &str, [first, end]: [&str; 2], body: &str) {
    let _ = writeln!(
        s,
        "  if ({live} && (nf_bits(0u) | nf_bits(32u) | nf_bits(64u) | nf_bits(96u)) != 0u) {{\n\
         \x20   for (var {row} = {first}; {row} < {end}; {row} += 1u) {{\n\
         \x20   if ((nf_bits({row} - nf0) & 1u) == 0u) {{ continue; }}\n{body}  }} }}"
    );
}

pub(super) fn emit_key_ballot(s: &mut String, ind: &str, decl: &str, chunks: u32, first: &str) {
    for ch in 0..chunks {
        let ok = if first.is_empty() {
            format!("kn_ok_{ch}")
        } else {
            key_visible(&format!("({first} + {}u)", ch * 32))
        };
        let _ = writeln!(s, "{ind}{decl}km_{ch} = subgroupBallot({ok}).x;");
    }
}

fn key_visible(k: &str) -> String {
    format!("({k} < n_kv && key_valid(KEY_MASK[mask_base + {k}]))")
}

pub(super) fn emit_next_keys(s: &mut String, bc: u32, chunks: u32) {
    for ch in 0..chunks {
        let _ = writeln!(
            s,
            "    let kn_{ch} = k0 + {}u + lane; let kn_ok_{ch} = {};",
            bc + ch * 32,
            key_visible(&format!("kn_{ch}")),
        );
    }
    let none = (0..chunks).map(|ch| format!("km_{ch}")).collect::<Vec<_>>().join(" | ");
    let _ = writeln!(s, "    if (({none}) == 0u) {{");
    emit_key_ballot(s, "      ", "", chunks, "");
    let _ = writeln!(s, "      continue;\n    }}");
}

pub(super) fn key_bit_guard(r: &str, bc: u32, load: &str) -> String {
    let bits = if bc == 64 { format!("select(km_0, km_1, {r} >= 32u)") } else { "km_0".into() };
    format!("if ((({bits} >> ({r} & 31u)) & 1u) != 0u) {{ {load} }}")
}

pub(super) fn clamp_hd(spec: &Spec) -> u32 {
    let hd = spec.get_u32("HD", 64);
    if (16..=128).contains(&hd) && hd.is_multiple_of(16) { hd } else { 64 }
}

pub(super) fn clamp_outer_blk(spec: &Spec, key: &str) -> u32 {
    match spec.get_u32(key, 16) {
        v @ (16 | 32 | 64) => v,
        _ => 16,
    }
}

pub(super) fn coop_eligible(ctx: &GpuContext, cfg: FlashAttnConfig, min_smem: u32) -> bool {
    ctx.tensor_cores()
        && cfg.dtype == DType::F16
        && (16..=TILED_MAX_HD).contains(&cfg.head_dim)
        && cfg.head_dim.is_multiple_of(16)
        && min_smem <= ctx.caps().max_workgroup_storage
}

pub(super) fn pick_coop_outer(
    ctx: &GpuContext,
    cfg: FlashAttnConfig,
    n_outer: usize,
    smem_for: impl Fn(u32) -> u32,
) -> u32 {
    let max_wg = ctx.caps().max_workgroup_storage;
    if n_outer > 32 && cfg.b * cfg.heads * n_outer.div_ceil(64) >= 128 && smem_for(64) <= max_wg {
        64
    } else if n_outer > 16 && smem_for(32) <= max_wg {
        32
    } else {
        16
    }
}
