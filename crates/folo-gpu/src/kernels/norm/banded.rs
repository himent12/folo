//! Cache-banded train-mode BatchNorm for operands larger than the GPU's last-level cache.
//!
//! BatchNorm reads its operands twice: once for the per-channel sums, once to write the output. When they outgrow
//! the cache, the second read goes to VRAM again. These kernels walk the channels in *bands* small enough that a
//! band is still cached when its second read comes. The passes of neighbouring bands share a dispatch: one dispatch
//! writes band `k`'s output while it sums band `k + 1`, so `B` bands take `B + 1` dispatches and the GPU drains once
//! per band. One last small dispatch writes the per-channel results.
//!
//! The sizes were measured on a 64 MB L2 (RTX 4080 SUPER), on the layers of whole detector training steps. WebGPU
//! does not report the cache size. On a smaller cache the bands save nothing and cost a few extra dispatches.

use super::fused::push_bwd_stream_pass;
use super::*;

/// Bytes of one band's operands (`X`, `Y` forward; `X`, `G`, `DX` backward).
const BAND_BYTES: usize = 40 << 20;
/// Largest `X + Y` the forward runs in one piece. It is above the cache size because the conv that ran just before
/// left `X` cached.
pub(super) const FWD_WHOLE_BYTES: usize = 96 << 20;
/// Largest `X + G + DX` the backward runs in one piece.
pub(super) const BWD_WHOLE_BYTES: usize = 80 << 20;

#[cfg(test)]
thread_local! {
    /// Overrides the band size and the whole-tensor limits (bytes), so tests can band small tensors.
    pub(crate) static TEST_BAND_BYTES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn band_bytes(whole: usize) -> (usize, usize) {
    #[cfg(test)]
    if let Some(bytes) = TEST_BAND_BYTES.get() {
        return (bytes, bytes);
    }
    (BAND_BYTES, whole)
}

/// The two roles of a dispatch: workgroup rows `y < pu(10)` apply channels `pu(8) ..+ pu(9)`; the others sum
/// channels `pu(12) ..+ pu(13)`. Declares `apply`, `c` and the unit range `start .. end`.
const ROLES: &str = "\
\x20 let rows = pu(10u); let apply = wid.y < rows;\n\
\x20 if (wid.x >= select(pu(13u), pu(9u), apply)) { return; }\n\
\x20 let c = select(pu(12u), pu(8u), apply) + wid.x; let chunk = select(wid.y - rows, wid.y, apply);\n\
\x20 let len = select(pu(15u), pu(11u), apply); let start = chunk * len; let end = min(start + len, pu(2u));\n\
\x20 let parts = pu(14u); let ch_off = c * pu(1u); let hw = pu(1u); let step_n = pu(5u); let step_i = pu(6u);\n\
\x20 let y_ns = pu(0u) * hw; let y_step = step_n * y_ns + step_i; let y_gap = y_ns - hw;\n\
\x20 var e = start + lid; let n0 = e / hw; var wi = e - n0 * hw;\n";

fn head(spec: &Spec, shared: &[&str], decls: &str, binds: String) -> String {
    let sg = spec.is_subgroups();
    let mut s = format!(
        "{}{COMMON}{WGSL_CHAN_MERGE}{}{decls}{binds}",
        vec_prelude_for(spec),
        wgsl_sh_decls(shared, "f32", if sg { 8 } else { 256 }),
    );
    push_main_hdr(&mut s, 256, sg);
    s.push_str(ROLES);
    s
}

/// `PART` holds each channel's `parts` triples `(count, mean, M2)`, then one anchor per channel. Every part measures
/// from that anchor, the channel's first value: far from zero `f32` could not tell the parts' means apart.
///
/// `M2` only adds products of two factors of the same sign, so the variance is never negative and needs no clamp. A
/// clamp would hide NaN: the RTX 4080 SUPER's driver turns even `select(v, 0.0, v < 0.0)` of a NaN into 0.
fn gen_fwd(spec: &Spec) -> String {
    let (sg, vec4, strided) = (spec.is_subgroups(), spec.get_bool("VEC4"), spec.get_bool("STRIDED"));
    let mut s = head(
        spec,
        &["wn", "wm", "wq"],
        "var<workgroup> wmean: f32;\nvar<workgroup> winv: f32;\n",
        emit_binds(&[("X", "E"), ("W", "f32"), ("B", "f32")], &[("PART", "f32"), ("Y", "E")]),
    );
    s.push_str("  let x0 = V4(X[pu(3u) + ch_off]).x; let base = select(0.0, x0, abs(x0) < 1e37);\n");
    let (x_step, x_gap) = if strided {
        s.push_str(
            "  let x_ns = pu(4u); let x_step = step_n * x_ns + step_i; let x_gap = x_ns - hw;\n\
             \x20 var x_idx = pu(3u) + n0 * x_ns + ch_off + wi; var y_idx = n0 * y_ns + ch_off + wi;\n",
        );
        ("x_idx += x_step; y_idx += y_step;", "x_idx += x_gap; y_idx += y_gap;")
    } else {
        s.push_str("  var x_idx = n0 * y_ns + ch_off + wi;\n");
        ("x_idx += y_step;", "x_idx += y_gap;")
    };
    let adv = format!("e += 256u; wi += step_i; {x_step} if (wi >= hw) {{ wi -= hw; {x_gap} }}");
    let y = if strided { "y_idx" } else { "x_idx" };
    let (load, act, out) = if vec4 {
        ("(V4(X[x_idx]) - base)", "bn_act", "OUT(v)")
    } else {
        ("(V4(X[x_idx]).x - base)", "bn_act_f32", "OUT(vec4<f32>(v))")
    };
    s.push_str("  if (apply) {\n");
    s.push_str(MERGE_STATS);
    s.push_str(&wg_chan_reduce(256, sg, "t", "wmean = acc.y; winv = 1.0 / sqrt(acc.z / acc.x + pf(7u));"));
    s.push_str(&format!(
        "  workgroupBarrier();\n  let m = wmean; let inv = winv; let w = W[c]; let b = B[c];\n\
         \x20 loop {{ if (e >= end) {{ break; }} let v = {act}((({load} - m) * inv) * w + b); Y[{y}] = {out}; {adv} }}\n\
         \x20 return;\n  }}\n"
    ));
    s.push_str("  var k = 0.0; var m4 = vec4<f32>(0.0); var q4 = vec4<f32>(0.0);\n");
    let update = if vec4 {
        "let d = x - m4; m4 += d * inv_k; q4 += d * (x - m4);"
    } else {
        "let d = x - m4.x; m4.x += d * inv_k; q4.x += d * (x - m4.x);"
    };
    s.push_str(&format!(
        "  loop {{ if (e >= end) {{ break; }} let x = {load}; k += 1.0; let inv_k = 1.0 / k; {update} {adv} }}\n"
    ));
    s.push_str(if vec4 {
        "  var t = vec3<f32>(0.0);\n\
         \x20 if (k > 0.0) {\n\
         \x20   let d01 = m4.y - m4.x; let m01 = m4.x + 0.5 * d01; let q01 = q4.x + q4.y + (0.5 * k * d01) * d01;\n\
         \x20   let d23 = m4.w - m4.z; let m23 = m4.z + 0.5 * d23; let q23 = q4.z + q4.w + (0.5 * k * d23) * d23;\n\
         \x20   let d = m23 - m01; t = vec3<f32>(4.0 * k, m01 + 0.5 * d, q01 + q23 + (k * d) * d);\n  }\n"
    } else {
        "  let t = vec3<f32>(k, m4.x, q4.x);\n"
    });
    s.push_str(&wg_chan_reduce(
        256,
        sg,
        "t",
        "let o = (c * parts + chunk) * 3u; PART[o] = acc.x; PART[o + 1u] = acc.y; PART[o + 2u] = acc.z;\n\
         if (chunk == 0u) { PART[pu(0u) * parts * 3u + c] = base; }",
    ));
    s.push_str("}\n");
    s
}

/// Merges this thread's share of the channel's `parts` partial `(count, mean, M2)` triples into `t`.
const MERGE_STATS: &str = "\
\x20 var t = vec3<f32>(0.0);\n\
\x20 for (var i = lid; i < parts; i += 256u) {\n\
\x20   let o = (c * parts + i) * 3u; t = chan_merge(t.x, t.y, t.z, PART[o], PART[o + 1u], PART[o + 2u]);\n\
\x20 }\n";

/// Adds this thread's share of the channel's `parts` partial `(Σdz, Σdz·x̂)` pairs into `a`.
const MERGE_SUMS: &str = "\
\x20 var a = vec2<f32>(0.0);\n\
\x20 for (var i = lid; i < parts; i += 256u) { let o = (c * parts + i) * 2u; a += vec2<f32>(PART[o], PART[o + 1u]); }\n";

const SUM_PAIR: [(&str, &str, &str); 2] = [("a.x", "s1", "v1"), ("a.y", "s2", "v2")];

fn gen_bwd(spec: &Spec) -> String {
    let (sg, vec4, strided) = (spec.is_subgroups(), spec.get_bool("VEC4"), spec.get_bool("STRIDED"));
    let mut s = head(
        spec,
        &["s1", "s2"],
        "var<workgroup> wdb: f32;\nvar<workgroup> wdw: f32;\n",
        emit_binds(
            &[("X", "E"), ("G", "E"), ("MEAN", "f32"), ("INVSTD", "f32"), ("W", "f32"), ("B", "f32")],
            &[("PART", "f32"), ("DX", "E")],
        ),
    );
    s.push_str(
        "  let m = MEAN[c]; let inv = INVSTD[c]; let wc = W[c]; let bc = B[c];\n\
         \x20 let dx_step = y_step; let dx_gap = y_gap;\n",
    );
    s.push_str(if strided {
        "  let x_ns = pu(4u); let x_step = step_n * x_ns + step_i; let x_gap = x_ns - hw;\n\
         \x20 let g_ns = pu(17u); let g_step = step_n * g_ns + step_i; let g_gap = g_ns - hw;\n\
         \x20 var x_idx = pu(3u) + n0 * x_ns + ch_off + wi; var g_idx = pu(16u) + n0 * g_ns + ch_off + wi;\n\
         \x20 var dx_idx = n0 * y_ns + ch_off + wi;\n"
    } else {
        "  var x_idx = n0 * y_ns + ch_off + wi;\n"
    });
    s.push_str("  if (apply) {\n");
    s.push_str(MERGE_SUMS);
    push_wg_sums(&mut s, 256, sg, &SUM_PAIR, false, Some("wdb = v1 * pf(7u); wdw = v2 * pf(7u);"));
    s.push_str("  workgroupBarrier();\n  let db_n = wdb; let dw_n = wdw; let scale = wc * inv;\n");
    push_bwd_stream_pass(&mut s, 256, "end", vec4, strided, true);
    s.push_str("  return;\n  }\n  var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0);\n");
    push_bwd_stream_pass(&mut s, 256, "end", vec4, strided, false);
    s.push_str(if vec4 {
        "  let a = vec2<f32>((a1.x + a1.y) + (a1.z + a1.w), (a2.x + a2.y) + (a2.z + a2.w));\n"
    } else {
        "  let a = vec2<f32>(a1.x, a2.x);\n"
    });
    let store = "let o = (c * parts + chunk) * 2u; PART[o] = v1; PART[o + 1u] = v2;";
    push_wg_sums(&mut s, 256, sg, &SUM_PAIR, false, Some(store));
    s.push_str("}\n");
    s
}

/// Writes every channel's `MEAN`, `INVSTD` and running statistics. Params: 0 = parts, 1 = eps, 2 = 1 − momentum,
/// 3 = momentum, 4 = momentum · m / (m − 1), 5 = where the anchors start in `PART`.
fn gen_fwd_stats(spec: &Spec) -> String {
    let sg = spec.is_subgroups();
    let mut s = format!(
        "{WGSL_CHAN_MERGE}{}{}",
        wgsl_sh_decls(&["wn", "wm", "wq"], "f32", if sg { 8 } else { 256 }),
        emit_binds(&[("PART", "f32")], &[("MEAN", "f32"), ("INVSTD", "f32"), ("RM", "f32"), ("RV", "f32")])
    );
    push_main_hdr(&mut s, 256, sg);
    s.push_str("  let c = wid.x; let parts = pu(0u);\n");
    s.push_str(MERGE_STATS);
    s.push_str(&wg_chan_reduce(
        256,
        sg,
        "t",
        "let v = acc.z / acc.x; let mean = PART[pu(5u) + c] + acc.y; MEAN[c] = mean; INVSTD[c] = 1.0 / sqrt(v + pf(1u));\n\
         if (RUNNING) { RM[c] = RM[c] * pf(2u) + pf(3u) * mean; RV[c] = RV[c] * pf(2u) + pf(4u) * v; }",
    ));
    s.push_str("}\n");
    s
}

/// Writes every channel's `DW` and `DB`. Params: 0 = parts.
fn gen_bwd_sums(spec: &Spec) -> String {
    let sg = spec.is_subgroups();
    let mut s = format!(
        "{}{}",
        wgsl_sh_decls(&["s1", "s2"], "f32", if sg { 8 } else { 256 }),
        emit_binds(&[("PART", "f32")], &[("DW", "f32"), ("DB", "f32")])
    );
    push_main_hdr(&mut s, 256, sg);
    s.push_str("  let c = wid.x; let parts = pu(0u);\n");
    s.push_str(MERGE_SUMS);
    push_wg_sums(&mut s, 256, sg, &SUM_PAIR, false, Some("DB[c] = v1; DW[c] = v2;"));
    s.push_str("}\n");
    s
}

pub(super) static FWD: KernelDef = KernelDef::generated("bn_band_fwd", &[R, R, R, RW, RW], gen_fwd);
pub(super) static BWD: KernelDef = KernelDef::generated("bn_band_bwd", &[R, R, R, R, R, R, RW, RW], gen_bwd);
pub(super) static FWD_STATS: KernelDef =
    KernelDef::generated("bn_band_stats", &[R, RW, RW, RW, RW], gen_fwd_stats);
pub(super) static BWD_SUMS: KernelDef = KernelDef::generated("bn_band_sums", &[R, RW, RW], gen_bwd_sums);

/// How a problem is cut: channels per band, and `(workgroups, units each)` per channel for both roles.
#[derive(Clone, Copy, Debug)]
pub(super) struct Bands {
    channels: usize,
    sum: (usize, usize),
    apply: (usize, usize),
}

impl Bands {
    /// The bands of a problem with `tensors` operands of `x`'s size, or `None` if they fit in `whole` bytes or a
    /// single band would hold every channel.
    pub(super) fn plan(d: &BnDesc, m_units: usize, tensors: usize, whole: usize) -> Option<Self> {
        let (band, whole) = band_bytes(whole);
        let per_channel = (d.n * d.hw).saturating_mul(d.dtype.size() * tensors);
        if per_channel.saturating_mul(d.c) <= whole {
            return None;
        }
        let bands = d.c.div_ceil((band / per_channel).max(1));
        if bands < 2 {
            return None;
        }
        let channels = d.c.div_ceil(bands);
        // About 1024 workgroups per role and band fill the GPU; shorter chunks only add reductions.
        let split = |min_len: usize| {
            let want = 1024usize.div_ceil(channels).min(m_units.div_ceil(min_len));
            let len = m_units.div_ceil(want);
            (m_units.div_ceil(len), len)
        };
        Some(Self { channels, sum: split(512), apply: split(1024) })
    }

    pub(super) fn parts(&self) -> usize {
        self.sum.0
    }

    /// Runs `dispatch(params, grid)` once per band plus once, each applying the band the previous call summed.
    pub(super) fn run(
        &self,
        c: usize,
        head: Params,
        tail: &[usize],
        mut dispatch: impl FnMut(&Params, [u32; 3]) -> Result<()>,
    ) -> Result<()> {
        let count = c.div_ceil(self.channels);
        let band = |i: usize| {
            let first = i * self.channels;
            (first, self.channels.min(c - first))
        };
        for i in 0..=count {
            let (a0, an) = if i > 0 { band(i - 1) } else { (0, 0) };
            let (s0, sn) = if i < count { band(i) } else { (0, 0) };
            let rows = if an > 0 { self.apply.0 } else { 0 };
            let p =
                push_uz(head.clone().at(8), &[a0, an, rows, self.apply.1, s0, sn, self.sum.0, self.sum.1])?;
            let p = push_uz(p, tail)?;
            let sums = if sn > 0 { self.sum.0 } else { 0 };
            dispatch(&p, [an.max(sn) as u32, (rows + sums) as u32, 1])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    fn plan(c: usize, hw: usize, dtype: DType, tensors: usize, whole: usize) -> Option<Bands> {
        Bands::plan(&BnDesc { n: 1, c, hw, act: BnAct::Silu, dtype }, hw / 4, tensors, whole)
    }

    /// Every channel and unit is covered, and no grid is larger than a dispatch may be.
    fn check(b: Bands, c: usize, m_units: usize) {
        assert!(b.channels >= 1 && b.channels < c && b.channels <= 65535, "{b:?}");
        for (parts, len) in [b.sum, b.apply] {
            assert!(parts * len >= m_units && (parts - 1) * len < m_units, "{b:?} for {m_units} units");
        }
        assert!(b.sum.0 + b.apply.0 <= 65535, "{b:?}");
    }

    #[test]
    fn bands_start_above_the_whole_tensor_limits() {
        // f16 channels of 512 x 512: 1 MiB of `X + Y` and 1.5 MiB of `X + G + DX` each.
        let hw = MIB / 4;
        let fwd = |c| plan(c, hw, DType::F16, 2, FWD_WHOLE_BYTES);
        let bwd = |c| plan(c, hw, DType::F16, 3, BWD_WHOLE_BYTES);
        assert!(fwd(96).is_none(), "96 MiB still run in one piece");
        assert_eq!(fwd(97).map(|b| b.channels), Some(33), "three bands of at most 40 MiB");
        assert!(bwd(53).is_none(), "79.5 MiB still run in one piece");
        assert_eq!(bwd(54).map(|b| b.channels), Some(18), "three bands of 27 MiB");
        for (b, c) in [(fwd(97), 97), (bwd(54), 54), (fwd(4096), 4096), (bwd(4096), 4096)] {
            check(b.unwrap(), c, hw / 4);
        }
    }

    #[test]
    fn a_channel_larger_than_a_band_gets_its_own() {
        // 128 MiB of `X + Y` per f32 channel.
        let hw = 16 * MIB;
        let b = plan(3, hw, DType::F32, 2, FWD_WHOLE_BYTES).unwrap();
        assert_eq!(b.channels, 1);
        check(b, 3, hw / 4);
        assert!(
            plan(1, hw, DType::F32, 2, FWD_WHOLE_BYTES).is_none(),
            "one channel cannot be split into bands"
        );
    }

    #[test]
    fn the_largest_channel_count_fits_a_dispatch() {
        for (hw, tensors, whole) in [(1024, 2, FWD_WHOLE_BYTES), (400, 3, BWD_WHOLE_BYTES)] {
            let b = plan(65535, hw, DType::F16, tensors, whole).unwrap();
            check(b, 65535, hw / 4);
        }
        assert!(plan(65535, 4, DType::F32, 2, FWD_WHOLE_BYTES).is_none());
    }

    #[test]
    fn portable_kernels_emit_no_subgroup_tokens() {
        for (vec4, strided, half) in (0..8).map(|i| (i & 1 == 1, i & 2 == 2, i & 4 == 4)) {
            let spec = Spec::new().u32("ACT", 1).bool("VEC4", vec4).bool("STRIDED", strided).f16(half);
            crate::pipeline::portable_wgsl(&FWD, spec.clone());
            crate::pipeline::portable_wgsl(&BWD, spec);
        }
        for running in [false, true] {
            crate::pipeline::portable_wgsl(&FWD_STATS, Spec::new().bool("RUNNING", running));
        }
        crate::pipeline::portable_wgsl(&BWD_SUMS, Spec::new());
    }
}
