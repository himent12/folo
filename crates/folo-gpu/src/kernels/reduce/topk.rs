//! Workgroup-parallel top-k along contiguous rows (`f32 -> (f32, i64)`), exact `f32::total_cmp` with
//! `-0.0 == +0.0` and ties broken by lower index:
//! - `d <= 512`: single-dispatch shared-memory bitonic sort (`TOPK`, `BITONIC = true`).
//! - `d > 512` and tiny `k` (`k <= TOPK_SERIAL_MAX`): `k`-pass coalesced workgroup-parallel selection
//!   (`TOPK`, `BITONIC = false`, 32-wide subgroup reduction when available or portable tree fallback).
//! - `d > 512` and `TOPK_SERIAL_MAX < k <= 1024`: WebGPU-portable radix-select + shared-memory bitonic sort
//!   (`TOPK_RADIX`, `11+11+10` bits with `2048` bins for `k <= 512` and `10+10+10+2` bits with `1024` bins
//!   for `512 < k <= 1024`, <= 12.1 KiB workgroup storage, early exit whenever `cand_total <= n_pad_k` and
//!   exact radix index tie-break otherwise). For small `rows` and large `d`, splits each row into chunks
//!   (`TOPK_SPLIT` -> `TOPK_MERGE`) to engage multiple SMs. `find_bin` broadcasts the selected bin via
//!   `workgroupUniformLoad` (1-barrier `subgroupInclusiveAdd` scan when 32-wide subgroups are available, or
//!   2-barrier portable tree otherwise).
//! - `d > 512` and `k > 1024`: radix-select gather (`TOPK_RADIX` with `SORT_CAP = 0`, or direct fill
//!   `TOPK_BITONIC_INIT` when `k == d`) followed by blocked shared-memory + global bitonic sort
//!   (`TOPK_BITONIC_LOCAL`, `TOPK_BITONIC_STEP`, `TOPK_FINISH`).

use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{
    WGSL_MAIN_1D, check_buf, check_u32_span, emit_binds, prod, use_subgroups, wg256_entry, wgsl_sh_decls,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Maximum row length sorted in-place in shared memory with a single-read bitonic sort (`TOPK`).
const TOPK_BITONIC_MAX: usize = 512;
/// Maximum `k` handled by the serial `k`-pass selection fast path for `d > 512`.
const TOPK_SERIAL_MAX: usize = 2;
/// Maximum `k` sorted directly in shared memory by `TOPK_RADIX` / `TOPK_MERGE`.
const TOPK_RADIX_SORT_MAX: usize = 1024;
/// Block size of `TOPK_BITONIC_LOCAL` for the general `k > 1024` bitonic sort path.
const TOPK_LOCAL_BLOCK: usize = 1024;

const TOPK_COMMON: &str = include_str!("../../shaders/topk.wgsl");
const TOPK_SORT_COMMON: &str = "\
const TOPK_EMPTY: u32 = 0xffffffffu;\n\
fn sort_before(ka: u32, ia: u32, kb: u32, ib: u32) -> bool {\n\
  if (ia == TOPK_EMPTY) { return false; } if (ib == TOPK_EMPTY) { return true; }\n\
  if (ka != kb) { return ka < kb; }\n\
  return ia < ib;\n\
}\n";

const TOPK_MAIN_BITONIC_BODY: &str = "\
  let row = wid.y * nwg.x + wid.x; let valid = row < pu(0u); let d = pu(1u); let k = pu(2u); let base = row * d;\n\
  var n_pad = 2u; while (n_pad < d) { n_pad = n_pad << 1u; }\n\
  for (var t = 0u; t < 2u; t++) { let idx = lid + t * 256u; if (idx < n_pad) {\n\
    if (valid && idx < d) { sh_k[idx] = key(X[base + idx]); sh_i[idx] = idx; } else { sh_k[idx] = 0u; sh_i[idx] = TOPK_EMPTY; } } }\n\
  workgroupBarrier(); let half = n_pad >> 1u;\n\
  for (var size = 2u; size <= n_pad; size = size << 1u) { for (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {\n\
    if (lid < half) { let lo = lid & (stride - 1u); let p = ((lid - lo) << 1u) | lo; let q = p | stride;\n\
      let kp = sh_k[p]; let ip = sh_i[p]; let kq = sh_k[q]; let iq = sh_i[q];\n\
      if (select(better_slot(kp, ip, kq, iq), better_slot(kq, iq, kp, ip), (p & size) == 0u)) { sh_k[p] = kq; sh_i[p] = iq; sh_k[q] = kp; sh_i[q] = ip; } }\n\
    workgroupBarrier(); } }\n\
  if (!valid) { return; }\n\
  for (var j = lid; j < k; j += 256u) { let idx = sh_i[j]; V[row * k + j] = X[base + idx]; I[2u * (row * k + j)] = idx; I[2u * (row * k + j) + 1u] = 0u; }\n}\n";

fn gen_topk_select(sg: bool) -> String {
    let (sh_n, reduce) = if sg {
        (
            8u32,
            "    for (var off = 16u; off > 0u; off >>= 1u) { let ok = subgroupShuffleDown(bk, off); let oi = subgroupShuffleDown(bi, off); if (lane < off && better_slot(ok, oi, bk, bi)) { bk = ok; bi = oi; } }\n\
             \x20   if (lane == 0u) { sh_k[min(sgid, 7u)] = bk; sh_i[min(sgid, 7u)] = bi; } workgroupBarrier();\n\
             \x20   var rk = sh_k[lane & 7u]; var ri = sh_i[lane & 7u];\n\
             \x20   for (var off = 4u; off > 0u; off >>= 1u) { let ok = subgroupShuffleXor(rk, off); let oi = subgroupShuffleXor(ri, off); if (better_slot(ok, oi, rk, ri)) { rk = ok; ri = oi; } }\n\
             \x20   pk = rk; pi = ri;\n",
        )
    } else {
        (
            256u32,
            "    sh_k[lid] = bk; sh_i[lid] = bi; workgroupBarrier();\n\
             \x20   for (var s = 128u; s > 0u; s >>= 1u) { if (lid < s) { let ok = sh_k[lid + s]; let oi = sh_i[lid + s]; if (better_slot(ok, oi, sh_k[lid], sh_i[lid])) { sh_k[lid] = ok; sh_i[lid] = oi; } } workgroupBarrier(); }\n\
             \x20   pk = sh_k[0]; pi = sh_i[0];\n",
        )
    };
    format!(
        "{}fn topk_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20 let row = wid.y * nwg.x + wid.x; let valid = row < pu(0u); let d = pu(1u); let k = pu(2u); let base = row * d;\n\
         \x20 var pk = 0u; var pi = TOPK_EMPTY;\n\
         \x20 for (var j = 0u; j < k; j++) {{ var bk = 0u; var bi = TOPK_EMPTY;\n\
         \x20   if (valid) {{ for (var i = lid; i < d; i += 256u) {{ let ki = key(X[base + i]);\n\
         \x20     if (j > 0u && !before(pk, pi, ki, i)) {{ continue; }} if (bi == TOPK_EMPTY || before(ki, i, bk, bi)) {{ bk = ki; bi = i; }} }} }}\n\
         {reduce}    if (lid == 0u && valid) {{ V[row * k + j] = X[base + pi]; I[2u * (row * k + j)] = pi; I[2u * (row * k + j) + 1u] = 0u; }}\n\
         \x20   if (j + 1u < k) {{ workgroupBarrier(); }} }}\n}}{}",
        wgsl_sh_decls(&["sh_k", "sh_i"], "u32", sh_n as usize),
        wg256_entry("topk_run", sg),
    )
}

fn gen_topk(s: &Spec) -> String {
    let binds = emit_binds(&[("X", "u32")], &[("V", "u32"), ("I", "u32")]);
    let main = if s.get_bool("BITONIC") {
        format!("{}{WGSL_MAIN_1D}{TOPK_MAIN_BITONIC_BODY}", wgsl_sh_decls(&["sh_k", "sh_i"], "u32", 512))
    } else {
        gen_topk_select(s.is_subgroups())
    };
    format!("{binds}{TOPK_COMMON}{main}")
}

/// Emits the radix pass parameter helpers (`pass_shift`, `pass_bins`, `pass_bmask`, `pass_pmask`) and the
/// hierarchical bin search `find_bin(lid, sgid, lane, bins, rem_k) -> vec4<u32>` (uniform `(wb, acc, wc, 0)`
/// via `workgroupUniformLoad(&sh_meta)`).
fn radix_helpers(radix10: bool, sg: bool) -> String {
    let (hist_n, pass_fns) = if radix10 {
        (
            1024usize,
            "const RADIX_PASSES: u32 = 4u;\n\
             fn pass_shift(p: u32) -> u32 { switch (p) { case 0u: { return 22u; } case 1u: { return 12u; } case 2u: { return 2u; } default: { return 0u; } } }\n\
             fn pass_bins(p: u32) -> u32 { if (p == 3u) { return 256u; } return 1024u; }\n\
             fn pass_bmask(p: u32) -> u32 { if (p == 3u) { return 0x3u; } return 0x3ffu; }\n\
             fn pass_pmask(p: u32) -> u32 { switch (p) { case 0u: { return 0x00000000u; } case 1u: { return 0xffc00000u; } case 2u: { return 0xfffff000u; } default: { return 0xfffffffcu; } } }\n",
        )
    } else {
        (
            2048usize,
            "const RADIX_PASSES: u32 = 3u;\n\
             fn pass_shift(p: u32) -> u32 { switch (p) { case 0u: { return 21u; } case 1u: { return 10u; } default: { return 0u; } } }\n\
             fn pass_bins(p: u32) -> u32 { if (p == 2u) { return 1024u; } return 2048u; }\n\
             fn pass_bmask(p: u32) -> u32 { if (p == 2u) { return 0x3ffu; } return 0x7ffu; }\n\
             fn pass_pmask(p: u32) -> u32 { switch (p) { case 0u: { return 0x00000000u; } case 1u: { return 0xffe00000u; } default: { return 0xfffffc00u; } } }\n",
        )
    };
    let find_fn = if sg {
        "fn find_bin(lid: u32, sgid: u32, lane: u32, bins: u32, rem_k: u32) -> vec4<u32> {\n\
         \x20 let bpt = bins >> 8u;\n\
         \x20 let tid = sgid * 32u + lane;\n\
         \x20 var s = 0u; let b0 = tid * bpt;\n\
         \x20 for (var t = 0u; t < bpt; t++) { s += atomicLoad(&hist[b0 + t]); }\n\
         \x20 let w_inc = subgroupInclusiveAdd(s);\n\
         \x20 if (lane == 31u) { sh_k[min(sgid, 7u)] = w_inc; }\n\
         \x20 workgroupBarrier();\n\
         \x20 var prev_w = 0u;\n\
         \x20 for (var w = 0u; w < 8u; w++) { if (w < sgid) { prev_w += sh_k[w]; } }\n\
         \x20 let end_c = prev_w + w_inc; let start_c = end_c - s;\n\
         \x20 if (start_c < rem_k && rem_k <= end_c) {\n\
         \x20   var acc = start_c; var wb = b0; var wc = 0u;\n\
         \x20   for (var t = 0u; t < bpt; t++) { let b = b0 + t; let c = atomicLoad(&hist[b]); if (acc + c >= rem_k) { wb = b; wc = c; break; } acc += c; }\n\
         \x20   sh_meta = vec4<u32>(wb, acc, wc, 0u);\n\
         \x20 }\n\
         \x20 return workgroupUniformLoad(&sh_meta);\n\
         }\n"
    } else {
        "fn find_bin(lid: u32, sgid: u32, lane: u32, bins: u32, rem_k: u32) -> vec4<u32> {\n\
         \x20 let bpt = bins >> 8u;\n\
         \x20 var s = 0u; let b0 = lid * bpt;\n\
         \x20 for (var t = 0u; t < bpt; t++) { s += atomicLoad(&hist[b0 + t]); }\n\
         \x20 sh_k[lid] = s;\n\
         \x20 workgroupBarrier();\n\
         \x20 if (lid < 16u) {\n\
         \x20   var s16 = 0u; let o16 = lid * 16u;\n\
         \x20   for (var t = 0u; t < 16u; t++) { s16 += sh_k[o16 + t]; }\n\
         \x20   sh_k[256u + lid] = s16;\n\
         \x20 }\n\
         \x20 workgroupBarrier();\n\
         \x20 if (lid == 0u) {\n\
         \x20   var acc = 0u; var g16 = 0u;\n\
         \x20   for (var t = 0u; t < 16u; t++) { let c = sh_k[256u + t]; if (acc + c >= rem_k) { g16 = t; break; } acc += c; }\n\
         \x20   var g1 = g16 * 16u;\n\
         \x20   for (var t = 0u; t < 16u; t++) { let idx = g16 * 16u + t; let c = sh_k[idx]; if (acc + c >= rem_k) { g1 = idx; break; } acc += c; }\n\
         \x20   var wb = g1 * bpt; var wc = 0u;\n\
         \x20   for (var t = 0u; t < bpt; t++) { let b = g1 * bpt + t; let c = atomicLoad(&hist[b]); if (acc + c >= rem_k) { wb = b; wc = c; break; } acc += c; }\n\
         \x20   sh_meta = vec4<u32>(wb, acc, wc, 0u);\n\
         \x20 }\n\
         \x20 return workgroupUniformLoad(&sh_meta);\n\
         }\n"
    };
    format!(
        "var<workgroup> hist: array<atomic<u32>, {hist_n}>;\n\
         var<workgroup> sh_meta: vec4<u32>;\n\
         var<workgroup> sh_cnt: atomic<u32>;\n\
         {pass_fns}\
         fn clear_hist(lid: u32, bins: u32) {{\n\
         \x20 for (var b = lid; b < bins; b += 256u) {{ atomicStore(&hist[b], 0u); }}\n\
         \x20 workgroupBarrier();\n\
         }}\n\
         {find_fn}"
    )
}

/// Emits the shared-memory bitonic sort epilogue (`gathered_n` elements in `sh_k`/`sh_i`, padded to `n_pad_k`,
/// writing the first `k` sorted results to `V`/`I`).
fn smem_bitonic_epilogue(sort_cap: usize) -> &'static str {
    if sort_cap <= 512 {
        "  for (var j = gathered_n + lid; j < n_pad_k; j += 256u) { sh_k[j] = 0xffffffffu; sh_i[j] = TOPK_EMPTY; }\n\
         \x20 workgroupBarrier();\n\
         \x20 let half = n_pad_k >> 1u;\n\
         \x20 for (var size = 2u; size <= n_pad_k; size = size << 1u) {\n\
         \x20   for (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {\n\
         \x20     if (lid < half) {\n\
         \x20       let lo = lid & (stride - 1u); let p = ((lid - lo) << 1u) | lo; let q = p | stride;\n\
         \x20       let kp = sh_k[p]; let ip = sh_i[p]; let kq = sh_k[q]; let iq = sh_i[q];\n\
         \x20       if (select(sort_before(kp, ip, kq, iq), sort_before(kq, iq, kp, ip), (p & size) == 0u)) {\n\
         \x20         sh_k[p] = kq; sh_i[p] = iq; sh_k[q] = kp; sh_i[q] = ip;\n\
         \x20       }\n\
         \x20     }\n\
         \x20     workgroupBarrier();\n\
         \x20   }\n\
         \x20 }\n\
         \x20 for (var j = lid; j < k; j += 256u) {\n\
         \x20   let idx = sh_i[j]; V[row * k + j] = X[x_base + idx]; I[2u * (row * k + j)] = idx; I[2u * (row * k + j) + 1u] = 0u;\n\
         \x20 }"
    } else {
        "  for (var j = gathered_n + lid; j < n_pad_k; j += 256u) { sh_k[j] = 0xffffffffu; sh_i[j] = TOPK_EMPTY; }\n\
         \x20 workgroupBarrier();\n\
         \x20 let half = n_pad_k >> 1u;\n\
         \x20 for (var size = 2u; size <= n_pad_k; size = size << 1u) {\n\
         \x20   for (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {\n\
         \x20     for (var pair = lid; pair < half; pair += 256u) {\n\
         \x20       let lo = pair & (stride - 1u); let p = ((pair - lo) << 1u) | lo; let q = p | stride;\n\
         \x20       let kp = sh_k[p]; let ip = sh_i[p]; let kq = sh_k[q]; let iq = sh_i[q];\n\
         \x20       if (select(sort_before(kp, ip, kq, iq), sort_before(kq, iq, kp, ip), (p & size) == 0u)) {\n\
         \x20         sh_k[p] = kq; sh_i[p] = iq; sh_k[q] = kp; sh_i[q] = ip;\n\
         \x20       }\n\
         \x20     }\n\
         \x20     workgroupBarrier();\n\
         \x20   }\n\
         \x20 }\n\
         \x20 for (var j = lid; j < k; j += 256u) {\n\
         \x20   let idx = sh_i[j]; V[row * k + j] = X[x_base + idx]; I[2u * (row * k + j)] = idx; I[2u * (row * k + j) + 1u] = 0u;\n\
         \x20 }"
    }
}

/// Emits the core radix-select + tie-break + gather body parameterized by how `(ok, tie_idx, out_idx)` are
/// loaded and where gathered elements go.
struct RadixBody<'a> {
    setup: &'a str,
    load_ok: &'a str,
    load_tie: &'a str,
    early_cap: &'a str,
    max_idx: &'a str,
    emit_item: &'a str,
    epilogue: &'a str,
}

fn emit_radix_body(b: &RadixBody<'_>) -> String {
    format!(
        "{}\
         \x20 var prefix = 0u; var n_less = 0u; var rem_k = k; var thresh = 0u;\n\
         \x20 var idx_thresh = 0xffffffffu; var need_idx_tie = false; var gathered_n = k;\n\
         \x20 for (var p = 0u; p < RADIX_PASSES; p++) {{\n\
         \x20   let shift = pass_shift(p); let bins = pass_bins(p); let bmask = pass_bmask(p); let pmask = pass_pmask(p);\n\
         \x20   clear_hist(lid, bins);\n\
         \x20   var prev_b = 0xffffffffu; var run = 0u;\n\
         \x20   for (var j = lid; j < len; j += 256u) {{\n\
         \x20     let ok = {};\n\
         \x20     if ((ok & pmask) == prefix) {{\n\
         \x20       let bin = (ok >> shift) & bmask;\n\
         \x20       if (bin == prev_b) {{ run += 1u; }} else {{\n\
         \x20         if (run > 0u) {{ atomicAdd(&hist[prev_b], run); }}\n\
         \x20         prev_b = bin; run = 1u;\n\
         \x20       }}\n\
         \x20     }}\n\
         \x20   }}\n\
         \x20   if (run > 0u) {{ atomicAdd(&hist[prev_b], run); }}\n\
         \x20   workgroupBarrier();\n\
         \x20   let bm = find_bin(lid, sgid, lane, bins, rem_k);\n\
         \x20   let wb = bm.x; let wless = bm.y; let wcnt = bm.z;\n\
         \x20   prefix = prefix | (wb << shift);\n\
         \x20   n_less = n_less + wless;\n\
         \x20   rem_k = rem_k - wless;\n\
         \x20   let cand_total = n_less + wcnt;\n\
         \x20   let low_mask = (1u << shift) - 1u;\n\
         \x20   if (cand_total <= ({})) {{\n\
         \x20     thresh = prefix | low_mask; idx_thresh = 0xffffffffu; gathered_n = cand_total; need_idx_tie = false; break;\n\
         \x20   }}\n\
         \x20   if (p + 1u == RADIX_PASSES) {{\n\
         \x20     thresh = prefix; need_idx_tie = true; gathered_n = k;\n\
         \x20   }}\n\
         \x20 }}\n\
         \x20 if (need_idx_tie) {{\n\
         \x20   var ipref = 0u; var irem = rem_k; let max_i = {};\n\
         \x20   for (var p = 0u; p < RADIX_PASSES; p++) {{\n\
         \x20     let shift = pass_shift(p);\n\
         \x20     if (shift > 0u && (max_i >> shift) == 0u) {{ continue; }}\n\
         \x20     let bins = pass_bins(p); let bmask = pass_bmask(p); let pmask = pass_pmask(p);\n\
         \x20     clear_hist(lid, bins);\n\
         \x20     var prev_b = 0xffffffffu; var run = 0u;\n\
         \x20     for (var j = lid; j < len; j += 256u) {{\n\
         \x20       let ok = {};\n\
         \x20       if (ok == thresh) {{\n\
         \x20         let ti = {};\n\
         \x20         if ((ti & pmask) == ipref) {{\n\
         \x20           let bin = (ti >> shift) & bmask;\n\
         \x20           if (bin == prev_b) {{ run += 1u; }} else {{\n\
         \x20             if (run > 0u) {{ atomicAdd(&hist[prev_b], run); }}\n\
         \x20             prev_b = bin; run = 1u;\n\
         \x20           }}\n\
         \x20         }}\n\
         \x20       }}\n\
         \x20     }}\n\
         \x20     if (run > 0u) {{ atomicAdd(&hist[prev_b], run); }}\n\
         \x20     workgroupBarrier();\n\
         \x20     let ibm = find_bin(lid, sgid, lane, bins, irem);\n\
         \x20     let wb = ibm.x; let wless = ibm.y; let wcnt = ibm.z;\n\
         \x20     ipref = ipref | (wb << shift);\n\
         \x20     irem = irem - wless;\n\
         \x20     if (wcnt == irem || p + 1u == RADIX_PASSES) {{\n\
         \x20       idx_thresh = ipref | ((1u << shift) - 1u); break;\n\
         \x20     }}\n\
         \x20   }}\n\
         \x20 }}\n\
         \x20 if (lid == 0u) {{ atomicStore(&sh_cnt, 0u); }}\n\
         \x20 workgroupBarrier();\n\
         \x20 for (var j = lid; j < len; j += 256u) {{\n\
         \x20   let ok = {};\n\
         \x20   if (ok < thresh || (ok == thresh && ({}) <= idx_thresh)) {{\n\
         \x20     let pos = atomicAdd(&sh_cnt, 1u);\n\
         \x20     {}\n\
         \x20   }}\n\
         \x20 }}\n\
         \x20 workgroupBarrier();\n\
         {}\n}}\n",
        b.setup,
        b.load_ok,
        b.early_cap,
        b.max_idx,
        b.load_ok,
        b.load_tie,
        b.load_ok,
        b.load_tie,
        b.emit_item,
        b.epilogue,
    )
}

fn gen_topk_radix(s: &Spec) -> String {
    let (sort_cap, sg) = (s.get_u32("SORT_CAP", 512) as usize, s.is_subgroups());
    let gather_only = sort_cap == 0;
    let radix10 = sort_cap == 1024;
    let (binds, sh_decls, body) = if gather_only {
        (
            emit_binds(&[("X", "u32")], &[("TMP_K", "u32"), ("TMP_I", "u32")]),
            wgsl_sh_decls(&["sh_k"], "u32", 272),
            emit_radix_body(&RadixBody {
                setup: "  let row = wid.y * nwg.x + wid.x; if (row >= pu(0u)) { return; }\n\
                        \x20 let len = pu(1u); let k = pu(2u); let n_pad = pu(3u); let base = row * len; let out_base = row * n_pad;\n",
                load_ok: "okey(X[base + j])",
                load_tie: "j",
                early_cap: "k",
                max_idx: "len - 1u",
                emit_item: "TMP_K[out_base + pos] = ok; TMP_I[out_base + pos] = j;",
                epilogue: "  for (var j = k + lid; j < n_pad; j += 256u) { TMP_K[out_base + j] = 0xffffffffu; TMP_I[out_base + j] = TOPK_EMPTY; }",
            }),
        )
    } else {
        (
            emit_binds(&[("X", "u32")], &[("V", "u32"), ("I", "u32")]),
            wgsl_sh_decls(&["sh_k", "sh_i"], "u32", sort_cap),
            emit_radix_body(&RadixBody {
                setup: "  let row = wid.y * nwg.x + wid.x; if (row >= pu(0u)) { return; }\n\
                        \x20 let len = pu(1u); let k = pu(2u); let x_base = row * len; let base = x_base;\n\
                        \x20 var n_pad_k = 2u; while (n_pad_k < k) { n_pad_k = n_pad_k << 1u; }\n",
                load_ok: "okey(X[base + j])",
                load_tie: "j",
                early_cap: "n_pad_k",
                max_idx: "len - 1u",
                emit_item: "sh_k[pos] = ok; sh_i[pos] = j;",
                epilogue: smem_bitonic_epilogue(sort_cap),
            }),
        )
    };
    format!(
        "{binds}{TOPK_COMMON}{sh_decls}{}fn topk_radix_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n{body}{}",
        radix_helpers(radix10, sg),
        wg256_entry("topk_radix_run", sg),
    )
}

fn gen_topk_split(s: &Spec) -> String {
    let sg = s.is_subgroups();
    let binds = emit_binds(&[("X", "u32")], &[("CAND", "u32")]);
    let sh_decls = wgsl_sh_decls(&["sh_k"], "u32", 272);
    let body = emit_radix_body(&RadixBody {
        setup: "  let g = wid.y * nwg.x + wid.x; if (g >= pu(0u)) { return; }\n\
                \x20 let d = pu(1u); let k = pu(2u); let splits = pu(3u); let chunk = pu(4u);\n\
                \x20 let orig_row = g / splits; let sp = g % splits;\n\
                \x20 let start = sp * chunk; let len = min(chunk, d - start); let base = orig_row * d + start;\n\
                \x20 let out_base = g * k;\n",
        load_ok: "okey(X[base + j])",
        load_tie: "j",
        early_cap: "k",
        max_idx: "len - 1u",
        emit_item: "let o = 2u * (out_base + pos); CAND[o] = ok; CAND[o + 1u] = start + j;",
        epilogue: "",
    });
    format!(
        "{binds}{TOPK_COMMON}{sh_decls}{}fn topk_split_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n{body}{}",
        radix_helpers(false, sg),
        wg256_entry("topk_split_run", sg),
    )
}

fn gen_topk_merge(s: &Spec) -> String {
    let (sort_cap, sg) = (s.get_u32("SORT_CAP", 512) as usize, s.is_subgroups());
    let radix10 = sort_cap == 1024;
    let binds = emit_binds(&[("X", "u32"), ("CAND", "u32")], &[("V", "u32"), ("I", "u32")]);
    let sh_decls = wgsl_sh_decls(&["sh_k", "sh_i"], "u32", sort_cap);
    let body = emit_radix_body(&RadixBody {
        setup: "  let row = wid.y * nwg.x + wid.x; if (row >= pu(0u)) { return; }\n\
                \x20 let len = pu(1u); let k = pu(2u); let orig_d = pu(3u);\n\
                \x20 let x_base = row * orig_d; let c_base = row * len;\n\
                \x20 var n_pad_k = 2u; while (n_pad_k < k) { n_pad_k = n_pad_k << 1u; }\n",
        load_ok: "CAND[2u * (c_base + j)]",
        load_tie: "CAND[2u * (c_base + j) + 1u]",
        early_cap: "n_pad_k",
        max_idx: "orig_d - 1u",
        emit_item: "sh_k[pos] = ok; sh_i[pos] = CAND[2u * (c_base + j) + 1u];",
        epilogue: smem_bitonic_epilogue(sort_cap),
    });
    format!(
        "{binds}{TOPK_COMMON}{sh_decls}{}fn topk_merge_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n{body}{}",
        radix_helpers(radix10, sg),
        wg256_entry("topk_merge_run", sg),
    )
}

fn gen_topk_bitonic_init(_s: &Spec) -> String {
    format!(
        "{}{TOPK_COMMON}{WGSL_MAIN_1D}\
         \x20 let tid = linear_id(wid, nwg, lid, 256u); let rows = pu(0u); let d = pu(1u); let n_pad = pu(2u);\n\
         \x20 if (tid >= rows * n_pad) {{ return; }}\n\
         \x20 let row = tid / n_pad; let j = tid % n_pad;\n\
         \x20 if (j < d) {{ TMP_K[tid] = okey(X[row * d + j]); TMP_I[tid] = j; }}\n\
         \x20 else {{ TMP_K[tid] = 0xffffffffu; TMP_I[tid] = TOPK_EMPTY; }}\n}}\n",
        emit_binds(&[("X", "u32")], &[("TMP_K", "u32"), ("TMP_I", "u32")]),
    )
}

fn gen_topk_bitonic_local(s: &Spec) -> String {
    let merge = s.get_bool("MERGE");
    let loop_body = if merge {
        "  let size = pu(2u); let asc = ((blk * 1024u) & size) == 0u;\n\
         \x20 for (var stride = 512u; stride > 0u; stride = stride >> 1u) {\n\
         \x20   for (var pair = lid; pair < 512u; pair += 256u) {\n\
         \x20     let lo = pair & (stride - 1u); let p = ((pair - lo) << 1u) | lo; let q = p | stride;\n\
         \x20     let kp = sh_k[p]; let ip = sh_i[p]; let kq = sh_k[q]; let iq = sh_i[q];\n\
         \x20     if (select(sort_before(kp, ip, kq, iq), sort_before(kq, iq, kp, ip), asc)) {\n\
         \x20       sh_k[p] = kq; sh_i[p] = iq; sh_k[q] = kp; sh_i[q] = ip;\n\
         \x20     }\n\
         \x20   }\n\
         \x20   workgroupBarrier();\n\
         \x20 }\n"
    } else {
        "  for (var size = 2u; size <= 512u; size = size << 1u) {\n\
         \x20   for (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {\n\
         \x20     for (var pair = lid; pair < 512u; pair += 256u) {\n\
         \x20       let lo = pair & (stride - 1u); let p = ((pair - lo) << 1u) | lo; let q = p | stride;\n\
         \x20       let kp = sh_k[p]; let ip = sh_i[p]; let kq = sh_k[q]; let iq = sh_i[q];\n\
         \x20       if (select(sort_before(kp, ip, kq, iq), sort_before(kq, iq, kp, ip), (p & size) == 0u)) {\n\
         \x20         sh_k[p] = kq; sh_i[p] = iq; sh_k[q] = kp; sh_i[q] = ip;\n\
         \x20       }\n\
         \x20     }\n\
         \x20     workgroupBarrier();\n\
         \x20   }\n\
         \x20 }\n\
         \x20 let asc = (blk & 1u) == 0u;\n\
         \x20 for (var stride = 512u; stride > 0u; stride = stride >> 1u) {\n\
         \x20   for (var pair = lid; pair < 512u; pair += 256u) {\n\
         \x20     let lo = pair & (stride - 1u); let p = ((pair - lo) << 1u) | lo; let q = p | stride;\n\
         \x20     let kp = sh_k[p]; let ip = sh_i[p]; let kq = sh_k[q]; let iq = sh_i[q];\n\
         \x20     if (select(sort_before(kp, ip, kq, iq), sort_before(kq, iq, kp, ip), asc)) {\n\
         \x20       sh_k[p] = kq; sh_i[p] = iq; sh_k[q] = kp; sh_i[q] = ip;\n\
         \x20     }\n\
         \x20   }\n\
         \x20   workgroupBarrier();\n\
         \x20 }\n"
    };
    format!(
        "{}{TOPK_SORT_COMMON}{}{WGSL_MAIN_1D}\
         \x20 let g = wid.y * nwg.x + wid.x; let total_blks = pu(0u); if (g >= total_blks) {{ return; }}\n\
         \x20 let bpr = pu(1u); let row = g / bpr; let blk = g % bpr; let base = (row * bpr + blk) * 1024u;\n\
         \x20 for (var j = lid; j < 1024u; j += 256u) {{ sh_k[j] = TMP_K[base + j]; sh_i[j] = TMP_I[base + j]; }}\n\
         \x20 workgroupBarrier();\n{loop_body}\
         \x20 for (var j = lid; j < 1024u; j += 256u) {{ TMP_K[base + j] = sh_k[j]; TMP_I[base + j] = sh_i[j]; }}\n}}\n",
        emit_binds(&[], &[("TMP_K", "u32"), ("TMP_I", "u32")]),
        wgsl_sh_decls(&["sh_k", "sh_i"], "u32", TOPK_LOCAL_BLOCK),
    )
}

fn gen_topk_bitonic_step(_s: &Spec) -> String {
    format!(
        "{}{TOPK_SORT_COMMON}{WGSL_MAIN_1D}\
         \x20 let tid = linear_id(wid, nwg, lid, 256u); let total_pairs = pu(0u); if (tid >= total_pairs) {{ return; }}\n\
         \x20 let n_pad = pu(1u); let size = pu(2u); let stride = pu(3u); let half = n_pad >> 1u;\n\
         \x20 let row = tid / half; let pair = tid % half;\n\
         \x20 let lo = pair & (stride - 1u); let p = ((pair - lo) << 1u) | lo; let q = p | stride;\n\
         \x20 let base = row * n_pad; let gp = base + p; let gq = base + q;\n\
         \x20 let kp = TMP_K[gp]; let ip = TMP_I[gp]; let kq = TMP_K[gq]; let iq = TMP_I[gq];\n\
         \x20 if (select(sort_before(kp, ip, kq, iq), sort_before(kq, iq, kp, ip), (p & size) == 0u)) {{\n\
         \x20   TMP_K[gp] = kq; TMP_I[gp] = iq; TMP_K[gq] = kp; TMP_I[gq] = ip;\n\
         \x20 }}\n}}\n",
        emit_binds(&[], &[("TMP_K", "u32"), ("TMP_I", "u32")]),
    )
}

fn gen_topk_finish(_s: &Spec) -> String {
    format!(
        "{}{WGSL_MAIN_1D}\
         \x20 let tid = linear_id(wid, nwg, lid, 256u); let total = pu(0u); if (tid >= total) {{ return; }}\n\
         \x20 let d = pu(1u); let k = pu(2u); let n_pad = pu(3u);\n\
         \x20 let row = tid / k; let j = tid % k;\n\
         \x20 let idx = TMP_I[row * n_pad + j];\n\
         \x20 V[tid] = X[row * d + idx]; I[2u * tid] = idx; I[2u * tid + 1u] = 0u;\n}}\n",
        emit_binds(&[("X", "u32"), ("TMP_I", "u32")], &[("V", "u32"), ("I", "u32")]),
    )
}

pub(super) static TOPK: KernelDef = KernelDef::generated("topk", &[R, RW, RW], gen_topk);
pub(super) static TOPK_RADIX: KernelDef = KernelDef::generated("topk_radix", &[R, RW, RW], gen_topk_radix);
pub(super) static TOPK_SPLIT: KernelDef = KernelDef::generated("topk_split", &[R, RW], gen_topk_split);
pub(super) static TOPK_MERGE: KernelDef = KernelDef::generated("topk_merge", &[R, R, RW, RW], gen_topk_merge);
pub(super) static TOPK_BITONIC_INIT: KernelDef =
    KernelDef::generated("topk_bitonic_init", &[R, RW, RW], gen_topk_bitonic_init);
pub(super) static TOPK_BITONIC_LOCAL: KernelDef =
    KernelDef::generated("topk_bitonic_local", &[RW, RW], gen_topk_bitonic_local);
pub(super) static TOPK_BITONIC_STEP: KernelDef =
    KernelDef::generated("topk_bitonic_step", &[RW, RW], gen_topk_bitonic_step);
pub(super) static TOPK_FINISH: KernelDef =
    KernelDef::generated("topk_finish", &[R, R, RW, RW], gen_topk_finish);

/// Chooses `(splits, chunk)` for 2-stage split-D top-k when `rows` is small and `d` is large.
/// Returns `(1, d)` when single-stage radix-select is preferred.
pub(super) fn topk_split_plan(rows: usize, d: usize, k: usize) -> (usize, usize) {
    const MIN_SPLIT_D: usize = 4096;
    const MIN_CHUNK: usize = 1024;
    if rows == 0 || rows >= 64 || d < MIN_SPLIT_D || k == 0 || k > TOPK_RADIX_SORT_MAX {
        return (1, d);
    }
    let min_ch = MIN_CHUNK.max(k.saturating_mul(4));
    let max_s = (d / min_ch).min(96usize.div_ceil(rows)).min(16);
    if max_s <= 1 || (k > 512 && max_s < 3) {
        return (1, d);
    }
    let mut s = max_s;
    while s > 1 {
        let chunk = d.div_ceil(s);
        let used = (s - 1).saturating_mul(chunk);
        if used < d && d - used >= k {
            return (s, chunk);
        }
        s -= 1;
    }
    (1, d)
}

/// Validates `Spec` bounds for precompilable top-k kernels (`bounds::precompilable`).
pub(crate) fn topk_fits(name: &str, spec: &Spec) -> bool {
    use crate::pipeline::SpecVal;
    let req_bool = |k: &str| matches!(spec.get(k), Some(SpecVal::Bool(_)));
    let opt_bool = |k: &str| matches!(spec.get(k), None | Some(SpecVal::Bool(_)));
    match name {
        "topk_radix" => {
            !spec.is_f16()
                && req_bool("LARGEST")
                && matches!(spec.get("SORT_CAP"), None | Some(SpecVal::U32(0 | 512 | 1024)))
        }
        "topk_merge" => {
            !spec.is_f16()
                && req_bool("LARGEST")
                && matches!(spec.get("SORT_CAP"), None | Some(SpecVal::U32(512 | 1024)))
        }
        "topk_split" => !spec.is_f16() && req_bool("LARGEST"),
        "topk_bitonic_init" => !spec.is_f16() && !spec.is_subgroups() && req_bool("LARGEST"),
        "topk_bitonic_local" => !spec.is_f16() && !spec.is_subgroups() && opt_bool("MERGE"),
        "topk_bitonic_step" | "topk_finish" => !spec.is_f16() && !spec.is_subgroups(),
        _ => true,
    }
}

/// The `k` largest (`largest`) or smallest entries of each of `rows` dense f32 rows of length `d`, sorted,
/// ties broken by lower index (`f32::total_cmp`). Values go to `values` (`[rows, k]`), `i64` indices to `indices`.
#[allow(clippy::too_many_arguments)]
pub fn topk(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    values: &wgpu::Buffer,
    indices: &wgpu::Buffer,
    rows: usize,
    d: usize,
    k: usize,
    largest: bool,
) -> Result<()> {
    shape_error_if!(k > d, format!("topk: k = {k} exceeds the row length {d}"));
    check_buf(x, prod(&[rows, d])?, DType::F32, "topk input")?;
    check_buf(values, prod(&[rows, k])?, DType::F32, "topk values")?;
    check_buf(indices, prod(&[rows, k, 2])?, DType::F32, "topk indices")?;
    if rows * k == 0 {
        return Ok(());
    }
    check_u32_span(prod(&[rows, d])?, "topk")?;
    check_u32_span(prod(&[rows, k, 2])?, "topk")?;
    limit_error_if!(d >= u32::MAX as usize, format!("topk: row length {d} reaches TOPK_EMPTY sentinel"));

    if d <= TOPK_BITONIC_MAX || k <= TOPK_SERIAL_MAX {
        let bitonic = d <= TOPK_BITONIC_MAX;
        let spec = Spec::new()
            .bool("LARGEST", largest)
            .bool("BITONIC", bitonic)
            .subgroups(!bitonic && use_subgroups(ctx));
        let kern = ctx.kernel(&TOPK, spec)?;
        let p = Params::new().uz(rows)?.uz(d)?.uz(k)?;
        return ctx.dispatch(&kern, &[x, values, indices], &p, ctx.grid_1d(rows as u64 * 256, 256)?);
    }

    let sg = use_subgroups(ctx);
    if k <= TOPK_RADIX_SORT_MAX {
        let sort_cap = if k <= 512 { 512u32 } else { 1024u32 };
        let (splits, chunk) = topk_split_plan(rows, d, k);
        if splits > 1 {
            let total_wgs = prod(&[rows, splits])?;
            let total_cands = prod(&[splits, k])?;
            let cand_words = prod(&[total_wgs, k, 2])?;
            check_u32_span(cand_words, "topk split candidates")?;
            let cand = ctx.alloc(DType::F32.bytes(cand_words))?;
            let ks = ctx.kernel(&TOPK_SPLIT, Spec::new().bool("LARGEST", largest).subgroups(sg))?;
            let ps = Params::new().uz(total_wgs)?.uz(d)?.uz(k)?.uz(splits)?.uz(chunk)?;
            ctx.dispatch(&ks, &[x, cand.raw()], &ps, ctx.grid_1d(total_wgs as u64 * 256, 256)?)?;
            let km = ctx.kernel(
                &TOPK_MERGE,
                Spec::new().bool("LARGEST", largest).u32("SORT_CAP", sort_cap).subgroups(sg),
            )?;
            let pm = Params::new().uz(rows)?.uz(total_cands)?.uz(k)?.uz(d)?;
            return ctx.dispatch(
                &km,
                &[x, cand.raw(), values, indices],
                &pm,
                ctx.grid_1d(rows as u64 * 256, 256)?,
            );
        }
        let kr = ctx.kernel(
            &TOPK_RADIX,
            Spec::new().bool("LARGEST", largest).u32("SORT_CAP", sort_cap).subgroups(sg),
        )?;
        let pr = Params::new().uz(rows)?.uz(d)?.uz(k)?;
        return ctx.dispatch(&kr, &[x, values, indices], &pr, ctx.grid_1d(rows as u64 * 256, 256)?);
    }

    topk_large_k(ctx, x, values, indices, rows, d, k, largest, sg)
}

#[allow(clippy::too_many_arguments)]
fn topk_large_k(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    values: &wgpu::Buffer,
    indices: &wgpu::Buffer,
    rows: usize,
    d: usize,
    k: usize,
    largest: bool,
    sg: bool,
) -> Result<()> {
    let n_pad = k.next_power_of_two().max(TOPK_LOCAL_BLOCK * 2);
    let total_pad = prod(&[rows, n_pad])?;
    check_u32_span(total_pad, "topk large-k scratch")?;
    let bytes = DType::F32.bytes(total_pad);
    let tmp_k = ctx.alloc(bytes)?;
    let tmp_i = ctx.alloc(bytes)?;

    if k == d {
        let ki = ctx.kernel(&TOPK_BITONIC_INIT, Spec::new().bool("LARGEST", largest))?;
        let pi = Params::new().uz(rows)?.uz(d)?.uz(n_pad)?;
        ctx.dispatch(&ki, &[x, tmp_k.raw(), tmp_i.raw()], &pi, ctx.grid_1d(total_pad as u64, 256)?)?;
    } else {
        let kg =
            ctx.kernel(&TOPK_RADIX, Spec::new().bool("LARGEST", largest).u32("SORT_CAP", 0).subgroups(sg))?;
        let pg = Params::new().uz(rows)?.uz(d)?.uz(k)?.uz(n_pad)?;
        ctx.dispatch(&kg, &[x, tmp_k.raw(), tmp_i.raw()], &pg, ctx.grid_1d(rows as u64 * 256, 256)?)?;
    }

    let bpr = n_pad / TOPK_LOCAL_BLOCK;
    let total_blks = prod(&[rows, bpr])?;
    let kl_init = ctx.kernel(&TOPK_BITONIC_LOCAL, Spec::new().bool("MERGE", false))?;
    let pl_init = Params::new().uz(total_blks)?.uz(bpr)?;
    ctx.dispatch(
        &kl_init,
        &[tmp_k.raw(), tmp_i.raw()],
        &pl_init,
        ctx.grid_1d(total_blks as u64 * 256, 256)?,
    )?;

    let ks = ctx.kernel(&TOPK_BITONIC_STEP, Spec::new())?;
    let kl_merge = ctx.kernel(&TOPK_BITONIC_LOCAL, Spec::new().bool("MERGE", true))?;
    let total_pairs = total_pad / 2;
    let mut size = TOPK_LOCAL_BLOCK * 2;
    while size <= n_pad {
        let mut stride = size >> 1;
        while stride >= TOPK_LOCAL_BLOCK {
            let ps = Params::new().uz(total_pairs)?.uz(n_pad)?.uz(size)?.uz(stride)?;
            ctx.dispatch(&ks, &[tmp_k.raw(), tmp_i.raw()], &ps, ctx.grid_1d(total_pairs as u64, 256)?)?;
            stride >>= 1;
        }
        let pm = Params::new().uz(total_blks)?.uz(bpr)?.uz(size)?;
        ctx.dispatch(
            &kl_merge,
            &[tmp_k.raw(), tmp_i.raw()],
            &pm,
            ctx.grid_1d(total_blks as u64 * 256, 256)?,
        )?;
        size <<= 1;
    }

    let total_out = prod(&[rows, k])?;
    let kf = ctx.kernel(&TOPK_FINISH, Spec::new())?;
    let pf = Params::new().uz(total_out)?.uz(d)?.uz(k)?.uz(n_pad)?;
    ctx.dispatch(&kf, &[x, tmp_i.raw(), values, indices], &pf, ctx.grid_1d(total_out as u64, 256)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topk_portable_shaders_emit_no_subgroup_tokens() {
        crate::pipeline::portable_wgsl(&TOPK, Spec::new().bool("LARGEST", true).bool("BITONIC", true));
        crate::pipeline::portable_wgsl(&TOPK, Spec::new().bool("LARGEST", false).bool("BITONIC", false));
        for cap in [0u32, 512, 1024] {
            let s = Spec::new().bool("LARGEST", true).u32("SORT_CAP", cap);
            let p = crate::pipeline::portable_wgsl(&TOPK_RADIX, s.clone());
            let g = crate::pipeline::render(&TOPK_RADIX, &s.subgroups(true));
            assert!(
                p.contains("workgroupUniformLoad(&sh_meta)") && g.contains("workgroupUniformLoad(&sh_meta)")
            );
        }
        {
            let s = Spec::new().bool("LARGEST", true);
            let p = crate::pipeline::portable_wgsl(&TOPK_SPLIT, s.clone());
            let g = crate::pipeline::render(&TOPK_SPLIT, &s.subgroups(true));
            assert!(
                p.contains("workgroupUniformLoad(&sh_meta)") && g.contains("workgroupUniformLoad(&sh_meta)")
            );
        }
        for cap in [512u32, 1024] {
            let s = Spec::new().bool("LARGEST", false).u32("SORT_CAP", cap);
            let p = crate::pipeline::portable_wgsl(&TOPK_MERGE, s.clone());
            let g = crate::pipeline::render(&TOPK_MERGE, &s.subgroups(true));
            assert!(
                p.contains("workgroupUniformLoad(&sh_meta)") && g.contains("workgroupUniformLoad(&sh_meta)")
            );
        }
        crate::pipeline::portable_wgsl(&TOPK_BITONIC_INIT, Spec::new().bool("LARGEST", true));
        for merge in [false, true] {
            crate::pipeline::portable_wgsl(&TOPK_BITONIC_LOCAL, Spec::new().bool("MERGE", merge));
        }
        crate::pipeline::portable_wgsl(&TOPK_BITONIC_STEP, Spec::new());
        crate::pipeline::portable_wgsl(&TOPK_FINISH, Spec::new());
    }

    #[test]
    fn topk_split_plan_always_covers_d_with_nonempty_chunks_at_least_k() {
        for (rows, d, k) in [
            (1, 8400, 300),
            (1, 13125, 300),
            (1, 8400, 512),
            (4, 8400, 512),
            (16, 8400, 300),
            (32, 8400, 300),
            (1, 65536, 300),
            (1, 2100, 300),
            (1, 4096, 1024),
        ] {
            let (splits, chunk) = topk_split_plan(rows, d, k);
            assert!(splits >= 1 && chunk >= k);
            if splits > 1 {
                let last = d - (splits - 1) * chunk;
                assert!(last >= k && splits * chunk >= d, "({rows},{d},{k}) -> ({splits},{chunk})");
            }
        }
    }
}
