//! What a kernel list may ask a generator for (`crate::kernel_list`). Every integer constant read from a list
//! is bounded ([`MAX_INT`], in `Spec::decode_fields`), and every kernel whose source or unrolled loops scale
//! with a constant is bounded to what its call sites set ([`precompilable`]). Out-of-bound entries are skipped
//! during precompile and still compile lazily if a run asks for them.
#![cfg_attr(target_arch = "wasm32", allow(dead_code, unused_imports, unused_variables))]

use crate::pipeline::{Spec, SpecVal};

/// Largest magnitude of an integer constant read from a kernel list.
pub(crate) const MAX_INT: u32 = 1 << 16;

/// Whether a kernel list may schedule kernel `name` with `spec`.
pub(crate) fn precompilable(name: &str, spec: &Spec) -> bool {
    use super::detect::{MAX_REG_MAX, MAX_TOPK};
    let u = |n: &str, def: u32| spec.get_u32(n, def) as usize;
    let rank = u("RANK", 0) <= super::elementwise::MAX_RANK;
    let cat_fits = (1..=super::gemm_cat::MAX_CAT_PARTS).contains(&u("CAT", 1));
    let eb_fits = [1, 2, 4, 8].contains(&spec.get_u32("EB", 4));
    let gemm_extra_ok = |kind: &str| {
        let (has_res, sites, cat, up2x, split, mode) = (
            spec.get_bool("HAS_RESIDUAL"),
            spec.get_bool("SITES"),
            u("CAT", 1),
            spec.get_bool("UP2X"),
            spec.get_bool("SPLIT"),
            spec.get_u32("CONV_MODE", 0),
        );
        match kind {
            "res" => has_res && !split && !sites && cat == 1 && !up2x,
            "sites" => sites && !has_res && cat == 1 && !up2x,
            "cat" => (2..=super::gemm_cat::MAX_CAT_PARTS).contains(&cat) && !has_res && !sites && !up2x,
            _ => {
                !has_res
                    && !sites
                    && cat == 1
                    && (!up2x
                        || (mode == 1 && !spec.get_bool("SUBPIXEL") && !(spec.get_bool("VEC_C") && !split)))
            }
        }
    };
    match name {
        "conv2d_depthwise" => super::conv::depthwise_fits(spec),
        "conv2d_depthwise_grad" => super::conv::depthwise_grad_fits(spec),
        "conv_halo_silu" | "conv_halo_silu_res" => super::conv::halo_silu_fits(spec),
        "conv_split_finish" => super::conv::split_fits(spec) && !spec.get_bool("HAS_RESIDUAL"),
        "conv_split_finish_res" => super::conv::split_fits(spec) && spec.get_bool("HAS_RESIDUAL"),
        "conv_up2x_split_finish" => super::conv::split_fits(spec),
        "gemm" | "gemm_cat" | "gemm_sites" | "gemm_res" => {
            let cfg = super::gemm::TileConfig {
                bm: spec.get_u32("BM", 128),
                bn: spec.get_u32("BN", 128),
                bk: spec.get_u32("BK", 16),
                tm: spec.get_u32("TM", 8),
                tn: spec.get_u32("TN", 8),
            };
            cfg.valid()
                && cat_fits
                && gemm_extra_ok(name.strip_prefix("gemm_").unwrap_or(""))
                && (1..=cfg.bk).contains(&spec.get_u32("WG_RUN", cfg.bk.min(16)))
        }
        "coop_gemm" | "coop_gemm_cat" | "coop_gemm_sites" | "coop_gemm_res" => {
            let cfg = super::coop::CoopConfig {
                bm: spec.get_u32("BM", 128),
                bn: spec.get_u32("BN", 128),
                bk: spec.get_u32("BK", 32),
                wgm: spec.get_u32("WGM", 2),
                wgn: spec.get_u32("WGN", 4),
            };
            let dx_ok = match spec.get("DX_DIRECT_W") {
                None | Some(SpecVal::Bool(false)) => true,
                Some(SpecVal::Bool(true)) => {
                    matches!(spec.get("CONV_MODE"), Some(SpecVal::U32(2)))
                        && !spec.get_bool("PHASE")
                        && !spec.get_bool("TRANS_A")
                        && !spec.get_bool("VEC_A")
                        && matches!(spec.get("KH"), Some(SpecVal::U32(kh)) if kh >= 1)
                        && matches!(spec.get("KW"), Some(SpecVal::U32(kw)) if kw >= 1)
                }
                Some(_) => false,
            };
            let flags_ok = matches!(spec.get("DOUBLE_BUF"), None | Some(SpecVal::Bool(_)))
                && matches!(spec.get("FAST_DIV9"), None | Some(SpecVal::Bool(_)));
            cfg.valid()
                && cat_fits
                && gemm_extra_ok(name.strip_prefix("coop_gemm_").unwrap_or(""))
                && (1..=cfg.bk).contains(&spec.get_u32("WG_RUN", 8))
                && dx_ok
                && flags_ok
        }
        "ew1" | "ew2" | "ew3" => rank && (1..=4).contains(&u("KIND", 1)) && u("BCAST", 0) < 8,
        "binary" => rank && u("BCAST", 0) < 4,
        "permute" | "scatter_vec4" => rank,
        "move" => rank && eb_fits && u("MODE", 0) <= 2,
        "move_vec4" => rank && u("MODE", 0) <= 1,
        "scatter" => rank && eb_fits,
        "strided_transpose" => {
            matches!(spec.get_u32("EB", 4), 4 | 8) || (spec.get_u32("EB", 4) == 2 && spec.is_f16())
        }
        "tal_topk" => {
            (1..=MAX_TOPK).contains(&u("K", 0))
                && [1, 2, 4, 8, 16, 32, 64, 128].contains(&u("WG", 0))
                && matches!(spec.get("HAS_STAL"), None | Some(SpecVal::Bool(_)))
        }
        "tal_targets" => {
            (1..=MAX_TOPK).contains(&u("K", 0))
                && u("K2", 0) <= MAX_TOPK
                && matches!(spec.get("HAS_WEIGHTS"), None | Some(SpecVal::Bool(_)))
                && matches!(spec.get("HAS_STAL"), None | Some(SpecVal::Bool(_)))
                && !(spec.get_bool("HAS_STAL") && spec.get_bool("HAS_WEIGHTS"))
        }
        "tal_stal_rescue" => {
            (1..=MAX_TOPK).contains(&u("K", 0))
                && matches!(spec.get("HAS_WEIGHTS"), None | Some(SpecVal::Bool(_)))
        }
        "det_box" => {
            let r_ok =
                matches!(spec.get("R"), Some(SpecVal::U32(r)) if (2..=MAX_REG_MAX).contains(&(r as usize)));
            let k_ok =
                matches!(spec.get("K"), Some(SpecVal::U32(k)) if (1..=MAX_TOPK).contains(&(k as usize)));
            let mode_ok = matches!(spec.get("MODE"), None | Some(SpecVal::U32(0 | 1)));
            let kind_ok = matches!(spec.get("BOX_KIND"), None | Some(SpecVal::U32(0..=2)));
            let flags_ok = ["HAS_NWD", "HAS_OT", "HAS_CRPS", "SAFE_SPLIT"]
                .iter()
                .all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))));
            r_ok && k_ok && mode_ok && kind_ok && flags_ok && !(spec.get_bool("HAS_OT") && u("R", 0) <= 2)
        }
        "det_dfl_stats" => {
            matches!(spec.get("R"), Some(SpecVal::U32(r)) if (1..=MAX_REG_MAX).contains(&(r as usize)))
                && matches!(spec.get("MOMENTS"), Some(SpecVal::Bool(_)))
                && matches!(spec.get("ENT"), Some(SpecVal::Bool(_)))
        }
        "detect" | "sites_decode" | "sites_decode_iou" => {
            matches!(spec.get("R"), Some(SpecVal::U32(r)) if (r as usize) <= MAX_REG_MAX)
                && matches!(spec.get("STATS_MASK"), None | Some(SpecVal::U32(0..=3)))
        }
        "det_candidates_iou" => {
            !spec.is_f16() && matches!(spec.get("IOU_F16"), None | Some(SpecVal::Bool(_)))
        }
        "det_iou_fwd" | "det_iou_bwd" => {
            let r_ok =
                matches!(spec.get("R"), Some(SpecVal::U32(r)) if (2..=MAX_REG_MAX).contains(&(r as usize)));
            let k_ok =
                matches!(spec.get("K"), Some(SpecVal::U32(k)) if (1..=MAX_TOPK).contains(&(k as usize)));
            let flags_ok =
                ["IOU_F16", "BOX_F16"].iter().all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))));
            r_ok && k_ok
                && flags_ok
                && !spec.is_subgroups()
                && spec.is_f16() == (spec.get_bool("IOU_F16") || spec.get_bool("BOX_F16"))
        }
        "det_golsd_fwd" | "det_golsd_bwd" => {
            let r_ok =
                matches!(spec.get("R"), Some(SpecVal::U32(r)) if (2..=MAX_REG_MAX).contains(&(r as usize)));
            let k_ok =
                matches!(spec.get("K"), Some(SpecVal::U32(k)) if (1..=MAX_TOPK).contains(&(k as usize)));
            let flags_ok = ["EARLY_F16", "FINAL_F16"]
                .iter()
                .all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))));
            r_ok && k_ok
                && flags_ok
                && !spec.is_subgroups()
                && spec.is_f16() == (spec.get_bool("EARLY_F16") || spec.get_bool("FINAL_F16"))
        }
        "det_aux_reduce" => !spec.is_f16(),
        _ if name.starts_with("tal_") || name.starts_with("det_") => {
            u("K", 0) <= MAX_TOPK && u("K2", 0) <= MAX_TOPK && u("R", 0) <= MAX_REG_MAX
        }
        "max_pool2d" => super::pooling::maxpool_fits(spec),
        "sppf_maxpool3" => super::pooling::sppf_maxpool3_fits(spec),
        "pool" | "pool_idx" | "pool_bw_idx" => super::pool_grad::pool_tiled_fits(name, spec),
        "bn_fused_fwd" | "bn_fused_bwd" => super::norm::fused_fits(spec),
        "arg_reduce_rows" => spec.get_u32("MODE", 0) <= 2,
        "reduce_var_rows" => super::reduce::var_rows_fits(spec),
        "muon_gemm" => super::muon::gemm_fits(spec),
        "muon_apply" => matches!(spec.get("PER_LR"), None | Some(SpecVal::Bool(_))),
        "muon_dw_lmo" => {
            matches!(spec.get("NESTEROV"), None | Some(SpecVal::Bool(_)))
                && matches!(spec.get("PER_LR"), None | Some(SpecVal::Bool(_)))
        }
        "muon_dw_lmo_caut" => matches!(spec.get("NESTEROV"), None | Some(SpecVal::Bool(_))),
        "muon_dw_lmo_norm" => {
            matches!(spec.get("NESTEROV"), None | Some(SpecVal::Bool(_)))
                && matches!(spec.get("CAUTIOUS"), None | Some(SpecVal::Bool(_)))
        }
        "optim_cautious_count" => {
            matches!(spec.get("NS"), Some(SpecVal::U32(0 | 1)))
                && ["DECOUPLED", "FLAG", "NESTEROV"]
                    .iter()
                    .all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))))
        }
        "optim_cautious_apply" => {
            matches!(spec.get("NS"), Some(SpecVal::U32(0 | 1)))
                && ["DECOUPLED", "FLAG", "CAUTIOUS_WD", "NESTEROV"]
                    .iter()
                    .all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))))
        }
        "philox_rng" | "norm_bwd_param" | "norm_adaln_bwd_ac1" | "gn_bwd_param" => {
            matches!(spec.get("MODE"), Some(SpecVal::U32(0 | 1)))
        }
        "norm_adaln_bwd_mod" | "norm_adaln_bwd_wb" | "swiglu_bwd" => {
            matches!(spec.get("MODE"), Some(SpecVal::U32(1..=3)))
        }
        "gn_fwd" | "gn_apply_split" => matches!(spec.get("ACT"), None | Some(SpecVal::U32(0..=2))),
        "gn_film_fwd"
        | "gn_film_bwd_dx"
        | "gn_film_apply_split"
        | "gn_film_bwd_dx_part"
        | "gn_film_bwd_dx_apply" => matches!(spec.get("ACT"), Some(SpecVal::U32(0..=2))),
        "gn_act_bwd_dx" | "gn_act_bwd_dwb" | "gn_act_bwd_dx_part" | "gn_act_bwd_dx_apply" => {
            matches!(spec.get("ACT"), Some(SpecVal::U32(1 | 2)))
        }
        "gn_act_bwd_param" => {
            matches!(spec.get("ACT"), Some(SpecVal::U32(1 | 2)))
                && matches!(spec.get("MODE"), Some(SpecVal::U32(0 | 1)))
        }
        "gn_film_bwd_nc" => {
            matches!(spec.get("ACT"), Some(SpecVal::U32(0..=2)))
                && matches!(spec.get("MASK"), Some(SpecVal::U32(1..=15)))
        }
        "gn_film_bwd_reduce_c" | "gn_film_bwd_reduce_nc" => {
            matches!(spec.get("MODE"), Some(SpecVal::U32(1..=3)))
        }
        "adagn_act" => {
            matches!(spec.get("ACT"), Some(SpecVal::U32(0..=2)))
                && !(spec.is_subgroups() && !spec.get_bool("CACHE"))
        }
        "qk_rmsnorm_rope2d" => matches!(
            spec.get("GRP"),
            Some(SpecVal::U32(g)) if super::vision::rope_norm::ALLOWED_GRPS.contains(&g)
        ),
        "channel_scale_f32_gate" => {
            let packed = spec.get_bool("PACKED_HALF");
            let vec4 = spec.get_bool("VEC4");
            !(packed && (vec4 || spec.is_f16()))
        }
        "fdr_summary" => {
            let r_ok = matches!(spec.get("R"), Some(SpecVal::U32(r)) if r == 0 || (2..=MAX_REG_MAX).contains(&(r as usize)));
            let in_packed = spec.get_bool("IN_PACKED_HALF");
            let in_f16 = spec.get_bool("IN_F16");
            let out_f16 = spec.get_bool("OUT_F16");
            r_ok && !(in_packed && (in_f16 || out_f16 || spec.is_f16()))
                && (spec.is_f16() == (in_f16 || out_f16))
        }
        "fdr_summary_bwd" => {
            let r_ok = matches!(spec.get("R"), Some(SpecVal::U32(r)) if r == 0 || (2..=MAX_REG_MAX).contains(&(r as usize)));
            let flags_ok =
                ["IN_F16", "GRAD_F16"].iter().all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))));
            r_ok && flags_ok
                && !spec.is_subgroups()
                && spec.is_f16() == (spec.get_bool("IN_F16") || spec.get_bool("GRAD_F16"))
        }
        "fdr_film_silu_fwd" => {
            ["VEC4", "H_F16", "G_F16", "B_F16"]
                .iter()
                .all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))))
                && !spec.is_subgroups()
                && spec.is_f16()
                    == (spec.get_bool("H_F16") || spec.get_bool("G_F16") || spec.get_bool("B_F16"))
        }
        "fdr_film_silu_bwd_dx_part" => {
            let flags_ok = ["VEC4", "H_F16", "DY_F16", "G_F16", "B_F16", "NEED_DH", "NEED_PARAM"]
                .iter()
                .all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))));
            let need_dh = spec.get_bool("NEED_DH");
            let need_param = spec.get_bool("NEED_PARAM");
            flags_ok
                && (need_dh || need_param)
                && !(spec.is_subgroups() && !need_param)
                && spec.is_f16()
                    == (spec.get_bool("H_F16")
                        || spec.get_bool("DY_F16")
                        || spec.get_bool("G_F16")
                        || spec.get_bool("B_F16"))
        }
        "fdr_film_silu_bwd_reduce" => {
            ["G_F16", "B_F16", "NEED_DG", "NEED_DB"]
                .iter()
                .all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))))
                && (spec.get_bool("NEED_DG") || spec.get_bool("NEED_DB"))
                && spec.is_f16() == (spec.get_bool("G_F16") || spec.get_bool("B_F16"))
        }
        "conv1x1_sites_add" => {
            let packed = spec.get_bool("PACKED_HALF");
            matches!(spec.get("BASE_MODE"), Some(SpecVal::U32(0..=2))) && !(packed && spec.is_f16())
        }
        "ws_repconv_fold_fwd" | "ws_repconv_fold_bwd" => {
            matches!(spec.get("HAS_GAMMA_ID"), None | Some(SpecVal::Bool(_)))
        }
        "cwd_fwd" | "cwd_bwd" => {
            let cache_ok = match spec.get("CACHE_N") {
                None => true,
                Some(SpecVal::U32(n)) => super::distill_feat::CWD_CACHE_NS.contains(&n),
                Some(_) => false,
            };
            cache_ok
                && ["S_F16", "T_F16", "VEC4"]
                    .iter()
                    .all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))))
                && spec.is_f16() == (spec.get_bool("S_F16") || spec.get_bool("T_F16"))
        }
        "cwd_combine" | "vfm_combine" => !spec.is_f16(),
        "vfm_fwd" | "vfm_bwd" => {
            ["P_F16", "T_F16", "M_F16", "VEC4"]
                .iter()
                .all(|f| matches!(spec.get(f), None | Some(SpecVal::Bool(_))))
                && spec.is_f16()
                    == (spec.get_bool("P_F16") || spec.get_bool("T_F16") || spec.get_bool("M_F16"))
                && !(name == "vfm_bwd" && spec.is_subgroups())
        }
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! sp {
        (@ $s:expr;) => { $s };
        (@ $s:expr; f16 $(, $($r:tt)*)?) => { sp!(@ $s.f16(true); $($($r)*)?) };
        (@ $s:expr; sg $(, $($r:tt)*)?) => { sp!(@ $s.subgroups(true); $($($r)*)?) };
        (@ $s:expr; nosg $(, $($r:tt)*)?) => { sp!(@ $s.subgroups(false); $($($r)*)?) };
        (@ $s:expr; $k:ident = true $(, $($r:tt)*)?) => { sp!(@ $s.bool(stringify!($k), true); $($($r)*)?) };
        (@ $s:expr; $k:ident = false $(, $($r:tt)*)?) => { sp!(@ $s.bool(stringify!($k), false); $($($r)*)?) };
        (@ $s:expr; $k:ident = i($v:expr) $(, $($r:tt)*)?) => { sp!(@ $s.i32(stringify!($k), $v); $($($r)*)?) };
        (@ $s:expr; $k:ident = $v:expr $(, $($r:tt)*)?) => { sp!(@ $s.u32(stringify!($k), $v); $($($r)*)?) };
        (base $b:expr $(, $($t:tt)*)?) => { sp!(@ $b; $($($t)*)?) };
        ($($t:tt)*) => { sp!(@ Spec::new(); $($t)*) };
    }

    #[test]
    fn call_site_constants_fit_and_others_do_not() {
        let g64 = || sp!(BM = 64, BN = 64, BK = 16, TM = 4, TN = 4);
        let cg = |m, n| sp!(BM = m, BN = n, BK = 32, WGM = 2, WGN = 2);
        let c32_dx = || sp!(base cg(32, 32), CONV_MODE = 2, DX_DIRECT_W = true, KH = 3, KW = 3);
        let gn_base = || sp!(HAS_W = true, HAS_B = true, VEC4 = true, HW_VEC4 = true, sg);
        let gn_film = |act| sp!(base gn_base(), ACT = act, HAS_FS = true, HAS_FB = true);
        let mu = |m, b, t, d| sp!(MODE = m, BM = b, BN = b, TM = t, TN = t, DEPTH = d);

        let ok = [
            ("conv2d_depthwise", sp!(KH = 3, KW = 3, SW = 2, DH = 1, DW = 1)),
            (
                "conv2d_depthwise",
                sp!(KH = 7, KW = 7, SH = 1, SW = 1, DH = 1, DW = 1, TILED = true, VEC4_OUT = true),
            ),
            ("conv2d_depthwise", sp!(KH = 31, KW = 31, SW = 1, DH = 1, DW = 1)),
            ("conv2d_depthwise_grad", sp!(KH = 7, KW = 7, MODE = 1, VEC4 = true, sg)),
            ("conv2d_depthwise_grad", sp!(KH = 7, KW = 7, MODE = 0, VX4 = true)),
            (
                "conv2d_depthwise_grad",
                sp!(KH = 5, KW = 5, SH = 1, SW = 1, DH = 1, DW = 1, MODE = 0, TILED = true, VEC4_OUT = true),
            ),
            (
                "conv2d_depthwise_grad",
                sp!(KH = 3, KW = 3, SH = 2, SW = 2, DH = 1, DW = 1, MODE = 0, S2 = true, VEC2_OUT = true),
            ),
            ("conv2d_depthwise_grad", sp!(KH = 99, KW = 99, MODE = 0)),
            ("norm_fwd", sp!(RMS = false, HAS_W = true, HAS_B = true, VEC4 = true, CACHE = true, sg)),
            (
                "norm_fwd",
                sp!(
                    RMS = false,
                    HAS_W = true,
                    HAS_B = true,
                    VEC4 = true,
                    CACHE = true,
                    W_F16 = true,
                    B_F16 = true,
                    f16,
                    sg
                ),
            ),
            ("norm_bwd_dx", sp!(RMS = true, HAS_W = true, VEC4 = true, CACHE = true)),
            ("norm_bwd_dwb", sp!(RMS = false, VEC4 = true)),
            ("norm_bwd_param", sp!(RMS = true, VEC4 = false, MODE = 0)),
            (
                "norm_adaln_fwd",
                sp!(
                    HAS_W = false,
                    HAS_B = false,
                    HAS_SC = true,
                    HAS_SH = true,
                    VEC4 = true,
                    CACHE = true,
                    SC_F16 = true,
                    SH_F16 = true,
                    f16,
                    sg
                ),
            ),
            (
                "norm_adaln_bwd_dx",
                sp!(HAS_W = false, HAS_SC = true, VEC4 = true, CACHE = true, SC_F16 = true, f16, sg),
            ),
            ("norm_adaln_bwd_ac", sp!(VEC4 = true, f16)),
            ("norm_adaln_bwd_ac1", sp!(VEC4 = false, MODE = 1)),
            ("norm_adaln_bwd_mod", sp!(MODE = 3, HAS_W = true, HAS_B = true, VEC4 = true)),
            ("norm_adaln_bwd_wb", sp!(MODE = 3, HAS_SC = true, VEC4 = true, SC_F16 = true, f16)),
            ("swiglu_fwd", sp!(STRIDED = false, VEC4 = true, f16)),
            ("swiglu_fwd", sp!(STRIDED = true, VEC4 = false)),
            ("swiglu_bwd", sp!(MODE = 3, STRIDED = true, VEC4 = true, f16)),
            ("swiglu_split_fwd", sp!(VEC4 = true, f16)),
            ("swiglu_split_bwd", sp!(VEC4 = false)),
            ("gn_fwd", sp!(base gn_base(), CACHE = true, f16, W_F16 = true, B_F16 = true)),
            ("gn_bwd_dx", sp!(HAS_W = true, VEC4 = true, HW_VEC4 = false, CACHE = false, f16, sg)),
            ("gn_bwd_dwb", sp!(VEC4 = true, f16, sg)),
            ("gn_bwd_param", sp!(VEC4 = false, MODE = 1, nosg)),
            ("gn_fwd", sp!(base gn_base(), ACT = 1, CACHE = true)),
            ("gn_film_fwd", sp!(base gn_film(2), CACHE = true, f16)),
            ("gn_act_bwd_dx", sp!(base gn_base(), ACT = 1, CACHE = true)),
            ("gn_film_bwd_dx", sp!(base gn_film(1), CACHE = false, f16)),
            ("gn_act_bwd_dwb", sp!(ACT = 2, HAS_W = true, HAS_B = true, VEC4 = true, sg)),
            ("gn_act_bwd_param", sp!(ACT = 1, MODE = 0, HAS_W = true, HAS_B = true, VEC4 = false, nosg)),
            (
                "gn_film_bwd_nc",
                sp!(
                    ACT = 1,
                    MASK = 15,
                    HAS_W = true,
                    HAS_B = true,
                    HAS_FS = true,
                    HAS_FB = true,
                    VEC4 = true,
                    f16,
                    sg
                ),
            ),
            ("gn_film_bwd_reduce_c", sp!(MODE = 3, sg)),
            ("gn_film_bwd_reduce_nc", sp!(MODE = 1)),
            ("gn_stats_part", sp!(VEC4 = true, f16, sg)),
            ("gn_apply_split", sp!(base gn_base(), f16)),
            ("gn_apply_split", sp!(base gn_base(), ACT = 2)),
            ("gn_film_apply_split", sp!(base gn_film(1), f16)),
            ("gn_bwd_dx_part", sp!(HAS_W = true, VEC4 = true, HW_VEC4 = true, sg)),
            ("gn_bwd_dx_apply", sp!(HAS_W = true, VEC4 = true, HW_VEC4 = true, sg)),
            ("gn_act_bwd_dx_part", sp!(base gn_base(), ACT = 1)),
            ("gn_act_bwd_dx_apply", sp!(base gn_base(), ACT = 2)),
            ("gn_film_bwd_dx_part", gn_film(0)),
            ("gn_film_bwd_dx_apply", sp!(base gn_film(2), f16)),
            ("softmax_bwd_rows", sp!(LOG = false, VEC4 = true, CACHE = true)),
            ("softmax_bwd_cols", sp!(LOG = true, VEC4 = true, f16)),
            ("bn_fused_fwd", sp!(REGS = 0, WG = 512, VEC4 = true, sg)),
            ("bn_fused_fwd", sp!(REGS = 4, WG = 512, VEC4 = true, sg)),
            ("bn_fused_bwd", sp!(REGS = 0, WG = 512, VEC4 = true, STRIDED = true, nosg)),
            ("bn_fused_bwd", sp!(REGS = 8, WG = 256, VEC4 = true, nosg)),
            ("max_pool2d", sp!(S2_VEC4 = true, f16)),
            ("max_pool2d", sp!(TILED = true, KH = 5, KW = 5, f16)),
            ("max_pool2d", sp!(PLANE_VEC4 = true, PLANE_CAP = 256, KH = 5, KW = 5, f16)),
            ("max_pool2d", sp!(PLANE_VEC4 = true, PLANE_CAP = 512, KH = 5, KW = 5)),
            ("max_pool2d", sp!(TILED_VEC4 = true, KH = 3, KW = 7)),
            ("sppf_maxpool3", sp!(MODE = 0, PLANE_CAP = 100, f16)),
            ("sppf_maxpool3", sp!(MODE = 0, PLANE_CAP = 512)),
            ("sppf_maxpool3", sp!(MODE = 1, PLANE_CAP = 1024, f16)),
            ("sppf_maxpool3", sp!(MODE = 2, f16)),
            ("pool_idx", sp!(MODE = 0, TILED = true, KH = 5, KW = 5)),
            ("pool_idx", sp!(MODE = 0, PLANE_VEC4 = true, PLANE_CAP = 256, KH = 5, KW = 5)),
            ("pool_idx", sp!(MODE = 0, PLANE_VEC4 = true, PLANE_CAP = 512, KH = 5, KW = 5)),
            ("pool_idx", sp!(MODE = 0, TILED_VEC4 = true, KH = 7, KW = 3)),
            ("pool_bw_idx", sp!(MODE = 1, TILED = true, KH = 3, KW = 3)),
            ("pool_bw_idx", sp!(MODE = 1, PLANE_VEC4 = true, PLANE_CAP = 256, KH = 5, KW = 5)),
            ("pool_bw_idx", sp!(MODE = 1, PLANE_VEC4 = true, PLANE_CAP = 512, KH = 5, KW = 5)),
            ("pool_bw_idx", sp!(MODE = 1, TILED_VEC4 = true, KH = 3, KW = 5)),
            ("letterbox", sp!(PREFILTER = false, PACKED_SRC = true, VEC4 = true)),
            ("letterbox", sp!(PREFILTER = false, PACKED_SRC = false, VEC4 = false)),
            ("coop_gemm", sp!(BM = 16, BN = 256, BK = 32, WGM = 1, WGN = 8)),
            ("coop_gemm", sp!(BM = 16, BN = 256, BK = 16, WGM = 1, WGN = 8, DOUBLE_BUF = false)),
            ("coop_gemm", sp!(BM = 32, BN = 128, BK = 16, WGM = 1, WGN = 4, DOUBLE_BUF = false)),
            ("coop_gemm", sp!(BM = 16, BN = 32, BK = 32, WGM = 1, WGN = 2, WG_RUN = 16, B_COL = true)),
            ("coop_gemm", c32_dx()),
            ("coop_gemm", sp!(base cg(32, 64), CONV_MODE = 1, DX_DIRECT_W = false, FAST_DIV9 = true)),
            ("conv2d_wgrad_reduce", sp!(FLAT = true)),
            ("conv2d_wgrad_reduce", sp!(FLAT = false, sg)),
            ("strided_transpose", sp!(EB = 4)),
            ("strided_transpose", sp!(EB = 2, f16)),
            ("muon_gemm", sp!(base mu(1, 32, 4, 32), DIAG_BIAS = true)),
            ("muon_gemm", sp!(base mu(1, 32, 4, 32), S8 = true, INPLACE_SR = true)),
            ("muon_gemm", sp!(MODE = 2, BM = 64, BN = 128, TM = 4, TN = 8, DEPTH = 16)),
            ("muon_gemm", sp!(base mu(2, 64, 4, 16), S4 = true)),
            ("muon_gemm", sp!(base mu(0, 32, 4, 32), DBUF = true)),
            ("muon_gemm", sp!(base mu(1, 32, 4, 32), S4 = true)),
            ("arg_reduce_rows", sp!(MAX = true, MODE = 1, VEC4 = true, sg)),
            ("reduce_var_rows", sp!(MODE = 1, VEC4 = true, sg)),
            ("reduce_var_cols", sp!(VEC4 = true, SMALL = true)),
            ("scatter_add_vec4", sp!(IDX64 = true)),
            ("gather_vec4", sp!(IDX64 = true)),
            ("index_add_vec4", sp!(IDX64 = false)),
            ("upsample_2x_vec4", sp!(f16)),
            ("letterbox_prefilter", sp!()),
            ("pool_2x2_s2_vec4", sp!(f16)),
            ("avg_2x2_s2_bwd_vec4", sp!(f16)),
            ("adaptive_gap_bwd", sp!(VEC4 = true)),
            ("conv_halo_silu", sp!(MODE = 0)),
            ("conv_halo_silu", sp!(MODE = 5)),
            ("conv_halo_silu_res", sp!(MODE = 0)),
            ("conv_halo_silu_res", sp!(MODE = 5)),
            ("conv_split_finish", sp!(S = 8)),
            ("conv_split_finish_res", sp!(S = 4, HAS_RESIDUAL = true)),
            ("conv_up2x_split_finish", sp!(S = 4, HAS_BIAS = true)),
            ("gemm", sp!(BM = 64, BN = 128, BK = 16, TM = 4, TN = 8)),
            ("gemm_res", sp!(base g64(), HAS_RESIDUAL = true)),
            ("gemm_cat", sp!(base g64(), CAT = 4, CONV_MODE = 1)),
            ("gemm_sites", sp!(base g64(), SITES = true)),
            ("coop_gemm_sites", sp!(base cg(64, 64), SITES = true)),
            ("coop_gemm_res", sp!(base cg(64, 64), HAS_RESIDUAL = true)),
            ("coop_gemm_cat", sp!(base cg(32, 32), CONV_MODE = 1, CAT = 2)),
            ("coop_gemm", sp!(base cg(64, 64), CONV_MODE = 1, UP2X = true)),
            ("ew2", sp!(KIND = 3, RANK = 8)),
            ("move", sp!(EB = 2, MODE = 1, RANK = 0)),
            ("move_vec4", sp!(MODE = 1, RANK = 0)),
            ("scatter_vec4", sp!(RANK = 8)),
            ("cast_f16_vec4", sp!(TO_F16 = true)),
            ("cast_u8_vec4", sp!(TO_F16 = true)),
            ("u8_to_float_scale", sp!(VEC4 = true, f16)),
            ("rgb8_hwc_to_chw_norm", sp!(VEC4 = true)),
            ("tal_topk", sp!(K = 64, WG = 16)),
            ("tal_topk", sp!(K = 10, WG = 128, HAS_STAL = true)),
            ("tal_targets", sp!(K = 10, K2 = 0)),
            ("tal_targets", sp!(K = 10, K2 = 1, HAS_WEIGHTS = true)),
            ("tal_targets", sp!(K = 10, K2 = 0, HAS_STAL = true)),
            ("tal_stal_rescue", sp!(K = 10)),
            ("tal_stal_rescue", sp!(K = 7, HAS_WEIGHTS = true)),
            ("det_box", sp!(R = 16, K = 10)),
            (
                "det_box",
                sp!(
                    R = 16,
                    K = 10,
                    MODE = 1,
                    BOX_KIND = 2,
                    HAS_NWD = true,
                    HAS_OT = true,
                    HAS_CRPS = true,
                    SAFE_SPLIT = true
                ),
            ),
            ("det_box", sp!(R = 2, K = 1, MODE = 0, BOX_KIND = 1, HAS_OT = false, SAFE_SPLIT = false)),
            ("det_dfl_stats", sp!(f16, R = 16, MOMENTS = true, ENT = true)),
            ("detect", sp!(f16, R = 16)),
            ("detect", sp!(f16, R = 16, STATS_MASK = 3)),
            ("sites_decode", sp!(R = 16)),
            ("sites_decode", sp!(R = 16, STATS_MASK = 1)),
            ("sites_decode", sp!(f16, R = 0, STATS_MASK = 2)),
            ("sites_decode_iou", sp!(R = 16)),
            ("sites_decode_iou", sp!(f16, R = 0)),
            ("sites_decode_iou", sp!(f16, R = 16, STATS_MASK = 3)),
            ("det_candidates_iou", sp!(IOU_F16 = false)),
            ("det_candidates_iou", sp!(IOU_F16 = true)),
            ("det_iou_fwd", sp!(R = 16, K = 10, IOU_F16 = false, BOX_F16 = false)),
            ("det_iou_fwd", sp!(R = 16, K = 10, IOU_F16 = true, BOX_F16 = false, f16)),
            ("det_iou_bwd", sp!(R = 32, K = 64, IOU_F16 = true, BOX_F16 = true, f16)),
            ("det_golsd_fwd", sp!(R = 16, K = 10, EARLY_F16 = false, FINAL_F16 = false)),
            ("det_golsd_fwd", sp!(R = 16, K = 10, EARLY_F16 = true, FINAL_F16 = false, f16)),
            ("det_golsd_bwd", sp!(R = 2, K = 1, EARLY_F16 = true, FINAL_F16 = true, f16)),
            ("det_aux_reduce", sp!(sg)),
            ("det_aux_reduce", sp!(nosg)),
            ("det_bce_fwd", sp!(sg)),
            ("det_combine", sp!(sg)),
            ("reduce_rows", sp!(OP = 0, VEC4 = true, sg)),
            ("reduce_cols", sp!(OP = 0, SPLIT = true, VEC4 = true)),
            ("optim", sp!(MODE = 2, FLAG = true, NESTEROV = false, VEC4 = true)),
            ("unscale_check", sp!(VEC4 = true, sg)),
            ("muon_s8", sp!()),
            ("muon_normuon_rowsq", sp!()),
            ("muon_normuon_update", sp!(J = 4)),
            ("muon_cautious_count", sp!(J = 4)),
            ("muon_cautious_count_norm", sp!(J = 4)),
            ("muon_apply_norm", sp!(J = 4)),
            ("muon_apply_cautious", sp!(J = 4)),
            ("muon_dw_lmo_caut", sp!(J = 2, NESTEROV = true)),
            ("muon_dw_lmo_norm", sp!(J = 2, NESTEROV = true, CAUTIOUS = true)),
            ("optim_cautious_count", sp!(J = 4, NS = 1, DECOUPLED = false, FLAG = true, NESTEROV = true)),
            (
                "optim_cautious_apply",
                sp!(J = 4, NS = 1, DECOUPLED = true, FLAG = true, CAUTIOUS_WD = true, NESTEROV = false),
            ),
            ("philox_rng", sp!(MODE = 0)),
            ("philox_rng", sp!(MODE = 1, f16)),
            ("unary", sp!(OP = 40)),
            ("adagn_act", sp!(VEC4 = true, HW_VEC4 = true, CACHE = true, HAS_FS = true, ACT = 2, f16, sg)),
            ("adagn_act", sp!(VEC4 = false, HW_VEC4 = false, CACHE = false, ACT = 0, nosg)),
            ("qk_rmsnorm_rope2d", sp!(GRP = 16, CACHE = true, HAS_W = true, X_F16 = true, f16)),
            ("qk_rmsnorm_rope2d", sp!(GRP = 256, CACHE = false, HAS_W = false)),
            ("channel_scale_f32_gate", sp!(VEC4 = true, PACKED_HALF = false, f16)),
            ("channel_scale_f32_gate", sp!(PACKED_HALF = true)),
            ("fdr_summary", sp!(IN_PACKED_HALF = false, IN_F16 = true, OUT_F16 = true, R = 16, f16)),
            ("fdr_summary", sp!(IN_PACKED_HALF = true, IN_F16 = false, OUT_F16 = false, R = 0)),
            ("fdr_summary_bwd", sp!(IN_F16 = true, GRAD_F16 = true, R = 16, f16)),
            ("fdr_summary_bwd", sp!(IN_F16 = false, GRAD_F16 = false, R = 0)),
            ("fdr_summary_bwd", sp!(IN_F16 = true, GRAD_F16 = false, R = 32, f16)),
            ("fdr_film_silu_fwd", sp!(VEC4 = true, H_F16 = true, G_F16 = false, B_F16 = false, f16)),
            ("fdr_film_silu_fwd", sp!(VEC4 = false, H_F16 = false, G_F16 = false, B_F16 = false)),
            (
                "fdr_film_silu_bwd_dx_part",
                sp!(
                    VEC4 = true,
                    H_F16 = true,
                    DY_F16 = true,
                    G_F16 = false,
                    B_F16 = false,
                    NEED_DH = true,
                    NEED_PARAM = true,
                    f16,
                    sg
                ),
            ),
            (
                "fdr_film_silu_bwd_dx_part",
                sp!(
                    VEC4 = false,
                    H_F16 = false,
                    DY_F16 = false,
                    G_F16 = false,
                    B_F16 = false,
                    NEED_DH = true,
                    NEED_PARAM = false
                ),
            ),
            (
                "fdr_film_silu_bwd_reduce",
                sp!(G_F16 = false, B_F16 = false, NEED_DG = true, NEED_DB = true, sg),
            ),
            (
                "fdr_film_silu_bwd_reduce",
                sp!(G_F16 = true, B_F16 = false, NEED_DG = true, NEED_DB = false, f16),
            ),
            ("conv1x1_sites_add", sp!(PACKED_HALF = false, BASE_MODE = 1, HAS_BIAS = true, f16)),
            ("conv1x1_sites_add", sp!(PACKED_HALF = true, BASE_MODE = 2, HAS_BIAS = false)),
            ("ws_repconv_fold_fwd", sp!(HAS_GAMMA_ID = true, f16)),
            ("ws_repconv_fold_fwd", sp!(HAS_GAMMA_ID = false)),
            ("ws_repconv_fold_bwd", sp!(HAS_GAMMA_ID = true, f16)),
            ("ws_repconv_fold_bwd", sp!(HAS_GAMMA_ID = false)),
            ("cwd_fwd", sp!(S_F16 = true, T_F16 = true, VEC4 = true, CACHE_N = 4, f16, sg)),
            ("cwd_bwd", sp!(S_F16 = false, T_F16 = true, VEC4 = false, CACHE_N = 0, f16, nosg)),
            ("cwd_combine", sp!(sg)),
            ("vfm_fwd", sp!(P_F16 = true, T_F16 = false, M_F16 = false, VEC4 = true, f16, sg)),
            ("vfm_combine", sp!(nosg)),
            ("vfm_bwd", sp!(P_F16 = true, T_F16 = true, M_F16 = false, VEC4 = true, f16)),
        ];
        let bad = [
            ("conv_halo_silu", sp!()),
            ("conv_halo_silu", sp!(MODE = false)),
            ("conv_halo_silu", sp!(MODE = 6)),
            ("conv_halo_silu_res", sp!()),
            ("conv_halo_silu_res", sp!(MODE = false)),
            ("conv_halo_silu_res", sp!(MODE = 6)),
            ("conv_split_finish", sp!(S = u32::MAX)),
            ("conv_split_finish", sp!(S = 9)),
            ("conv_split_finish", sp!(S = 4, HAS_RESIDUAL = true)),
            ("conv_split_finish_res", sp!(S = 9, HAS_RESIDUAL = true)),
            ("conv_split_finish_res", sp!(S = 4)),
            ("conv_up2x_split_finish", sp!(S = 9)),
            ("gemm", sp!(base g64(), HAS_RESIDUAL = true)),
            ("gemm", sp!(base g64(), UP2X = true, CONV_MODE = 0)),
            ("gemm", sp!(base g64(), UP2X = true, CONV_MODE = 1, VEC_C = true)),
            ("gemm_res", sp!(BM = 65536, HAS_RESIDUAL = true)),
            ("gemm_res", g64()),
            ("gemm_res", sp!(base g64(), HAS_RESIDUAL = true, SPLIT = true)),
            ("coop_gemm", sp!(base cg(64, 64), HAS_RESIDUAL = true)),
            ("coop_gemm", sp!(base cg(64, 64), UP2X = true, CONV_MODE = 0)),
            ("coop_gemm", sp!(base cg(64, 64), UP2X = true, CONV_MODE = 1, VEC_C = true)),
            ("coop_gemm_res", sp!(BK = 65536, HAS_RESIDUAL = true)),
            ("coop_gemm_res", cg(64, 64)),
            ("coop_gemm_cat", sp!(base cg(32, 32), CONV_MODE = 1, CAT = 1)),
            ("max_pool2d", sp!(TILED = true, KH = 8, KW = 5)),
            ("max_pool2d", sp!(TILED = true, KH = 1, KW = 3)),
            ("max_pool2d", sp!(TILED = true, KH = i(5), KW = 5)),
            ("max_pool2d", sp!(PLANE_VEC4 = true, PLANE_CAP = 256, KH = 4, KW = 5)),
            ("max_pool2d", sp!(PLANE_VEC4 = true, PLANE_CAP = 1024, KH = 5, KW = 5)),
            ("max_pool2d", sp!(PLANE_VEC4 = true, KH = 5, KW = 5)),
            ("max_pool2d", sp!(TILED_VEC4 = true, KH = 2, KW = 5)),
            ("sppf_maxpool3", sp!()),
            ("sppf_maxpool3", sp!(MODE = 3)),
            ("sppf_maxpool3", sp!(MODE = 0, PLANE_CAP = 128)),
            ("sppf_maxpool3", sp!(MODE = 1, PLANE_CAP = 4096)),
            ("pool", sp!(TILED = true, MODE = 0, KH = 5, KW = 5)),
            ("pool", sp!(TILED = true, MODE = 2, KH = 5, KW = 5)),
            ("pool", sp!(PLANE_VEC4 = true, PLANE_CAP = 256, MODE = 0, KH = 5, KW = 5)),
            ("pool_idx", sp!(MODE = 0, TILED = true, KH = 8, KW = 5)),
            ("pool_idx", sp!(MODE = 1, TILED = true, KH = 5, KW = 5)),
            ("pool_idx", sp!(MODE = 0, TILED = true, KH = i(5), KW = 5)),
            ("pool_idx", sp!(MODE = 0, PLANE_VEC4 = true, PLANE_CAP = 128, KH = 5, KW = 5)),
            ("pool_idx", sp!(MODE = 1, TILED_VEC4 = true, KH = 5, KW = 5)),
            ("pool_bw_idx", sp!(MODE = 0, TILED = true, KH = 3, KW = 3)),
            ("pool_bw_idx", sp!(MODE = 2, TILED = true, KH = 3, KW = 3)),
            ("pool_bw_idx", sp!(MODE = 0, PLANE_VEC4 = true, PLANE_CAP = 256, KH = 5, KW = 5)),
            ("pool_bw_idx", sp!(MODE = 1, TILED_VEC4 = true, KH = 6, KW = 5)),
            ("conv2d_depthwise", sp!(KH = 65536, KW = 65536)),
            ("conv2d_depthwise", sp!(KH = 3, KW = 3, SW = 65536)),
            ("conv2d_depthwise", sp!(KH = 3, KW = 0)),
            ("conv2d_depthwise", sp!(KH = 8, KW = 3, SH = 1, SW = 1, TILED = true)),
            ("conv2d_depthwise", sp!(KH = 3, KW = 3, SH = 2, SW = 1, TILED = true)),
            ("conv2d_depthwise", sp!(KH = 1, KW = 3, SH = 1, SW = 1, TILED = true)),
            ("conv2d_depthwise_grad", sp!(KH = 8, KW = 8, MODE = 1)),
            ("conv2d_depthwise_grad", sp!(KH = 8, KW = 8, MODE = 0, VX4 = true)),
            ("conv2d_depthwise_grad", sp!(KH = 0, KW = 3, MODE = 0, VX4 = true)),
            ("conv2d_depthwise_grad", sp!(KH = 8, KW = 3, SH = 1, SW = 1, MODE = 0, TILED = true)),
            ("conv2d_depthwise_grad", sp!(KH = 3, KW = 3, SH = 1, SW = 1, MODE = 0, S2 = true)),
            ("bn_fused_fwd", sp!(REGS = 16)),
            ("bn_fused_fwd", sp!(REGS = 4, WG = 128)),
            ("bn_fused_bwd", sp!(REGS = 2)),
            ("bn_fused_bwd", sp!(REGS = 8, WG = 512)),
            ("gemm", sp!(BM = 65536)),
            ("gemm", sp!(TM = 0)),
            ("gemm", sp!(base g64(), WG_RUN = 0)),
            ("move_vec4", sp!(MODE = 2)),
            ("move_vec4", sp!(RANK = 9)),
            ("strided_transpose", sp!(EB = 1)),
            ("strided_transpose", sp!(EB = 2)),
            ("det_dfl_stats", sp!()),
            ("det_dfl_stats", sp!(R = 16)),
            ("det_dfl_stats", sp!(R = 0, MOMENTS = true, ENT = true)),
            ("det_dfl_stats", sp!(R = 33, MOMENTS = true, ENT = true)),
            ("detect", sp!()),
            ("detect", sp!(R = 33)),
            ("detect", sp!(R = 16, STATS_MASK = 4)),
            ("detect", sp!(R = 16, STATS_MASK = true)),
            ("sites_decode", sp!()),
            ("sites_decode", sp!(R = 33)),
            ("sites_decode", sp!(R = 16, STATS_MASK = 4)),
            ("sites_decode_iou", sp!()),
            ("sites_decode_iou", sp!(R = 33)),
            ("sites_decode_iou", sp!(R = 16, STATS_MASK = 4)),
            ("det_candidates_iou", sp!(f16)),
            ("det_iou_fwd", sp!()),
            ("det_iou_fwd", sp!(R = 1, K = 10)),
            ("det_iou_fwd", sp!(R = 33, K = 10)),
            ("det_iou_fwd", sp!(R = 16, K = 0)),
            ("det_iou_fwd", sp!(R = 16, K = 65)),
            ("det_iou_fwd", sp!(R = 16, K = 10, IOU_F16 = true)),
            ("det_iou_bwd", sp!(R = 16, K = 10, f16)),
            ("det_iou_bwd", sp!(R = 16, K = 10, sg)),
            ("det_iou_bwd", sp!(R = 16, K = 10, IOU_F16 = 1)),
            ("det_golsd_fwd", sp!()),
            ("det_golsd_fwd", sp!(R = 1, K = 10)),
            ("det_golsd_fwd", sp!(R = 33, K = 10)),
            ("det_golsd_fwd", sp!(R = 16, K = 0)),
            ("det_golsd_fwd", sp!(R = 16, K = 65)),
            ("det_golsd_fwd", sp!(R = 16, K = 10, EARLY_F16 = true)),
            ("det_golsd_bwd", sp!(R = 16, K = 10, f16)),
            ("det_golsd_bwd", sp!(R = 16, K = 10, sg)),
            ("det_golsd_bwd", sp!(R = 16, K = 10, FINAL_F16 = 1)),
            ("det_aux_reduce", sp!(f16)),
            ("muon_gemm", sp!(MODE = 3)),
            ("muon_gemm", sp!(base mu(0, 32, 4, 32), S8 = true)),
            ("muon_gemm", sp!(base mu(1, 32, 4, 32), S4 = true, S8 = true)),
            ("muon_gemm", sp!(base mu(2, 64, 4, 16), DIAG_BIAS = true)),
            ("muon_gemm", sp!(MODE = 0, BM = 64, BN = 128, TM = 4, TN = 8)),
            ("muon_gemm", mu(1, 64, 4, 16)),
            ("muon_gemm", sp!(MODE = 2, BM = 32, BN = 32, TM = 8, TN = 8)),
            ("muon_apply", sp!(J = 2, PER_LR = 1)),
            ("muon_dw_lmo_norm", sp!(J = 2, NESTEROV = true, CAUTIOUS = 1)),
            ("muon_dw_lmo_caut", sp!(J = 2, NESTEROV = 1)),
            ("optim_cautious_count", sp!(J = 2, NS = 2)),
            ("optim_cautious_apply", sp!(J = 2, NS = 1, CAUTIOUS_WD = 1)),
            ("arg_reduce_rows", sp!(MODE = 3)),
            ("reduce_var_rows", sp!(MODE = 3)),
            ("gemm_sites", sp!(BM = 65536)),
            ("gemm_cat", sp!(base g64(), CAT = 5)),
            ("coop_gemm", sp!(BK = 65536)),
            ("coop_gemm", sp!(base cg(32, 32), CONV_MODE = 1, DX_DIRECT_W = true, KH = 3, KW = 3)),
            ("coop_gemm", sp!(base c32_dx(), PHASE = true)),
            ("coop_gemm", sp!(base c32_dx(), TRANS_A = true)),
            ("coop_gemm", sp!(base c32_dx(), VEC_A = true)),
            ("coop_gemm", sp!(base cg(32, 32), CONV_MODE = 2, DX_DIRECT_W = true, KH = 0, KW = 3)),
            ("coop_gemm", sp!(base cg(32, 32), CONV_MODE = 2, DX_DIRECT_W = true, KH = 3)),
            ("coop_gemm", sp!(base cg(32, 32), CONV_MODE = 2, DX_DIRECT_W = 1, KH = 3, KW = 3)),
            ("coop_gemm", sp!(base cg(32, 32), DOUBLE_BUF = 1)),
            ("coop_gemm", sp!(base cg(32, 32), FAST_DIV9 = 1)),
            ("coop_gemm_sites", sp!(BK = 65536)),
            ("ew1", sp!(RANK = 9)),
            ("move", sp!(EB = 0)),
            ("scatter", sp!(RANK = 65536)),
            ("scatter_vec4", sp!(RANK = 9)),
            ("tal_topk", sp!(K = 65)),
            ("tal_topk", sp!(K = 10, WG = 64, HAS_STAL = 1)),
            ("tal_targets", sp!(K = 0)),
            ("tal_targets", sp!(K = 10, K2 = 65536)),
            ("tal_targets", sp!(K = 10, HAS_WEIGHTS = 1)),
            ("tal_targets", sp!(K = 10, HAS_STAL = 1)),
            ("tal_targets", sp!(K = 10, K2 = 0, HAS_STAL = true, HAS_WEIGHTS = true)),
            ("tal_stal_rescue", sp!(K = 0)),
            ("tal_stal_rescue", sp!(K = 65)),
            ("tal_stal_rescue", sp!(K = 10, HAS_WEIGHTS = 1)),
            ("det_box", sp!(R = 33)),
            ("det_box", sp!(R = 1, K = 10)),
            ("det_box", sp!(R = 16, K = 0)),
            ("det_box", sp!(R = 16, K = 65)),
            ("det_box", sp!(R = 16, K = 10, MODE = 2)),
            ("det_box", sp!(R = 16, K = 10, BOX_KIND = 3)),
            ("det_box", sp!(R = 16, K = 10, HAS_OT = 1)),
            ("det_box", sp!(R = 2, K = 10, HAS_OT = true)),
            ("philox_rng", sp!()),
            ("philox_rng", sp!(MODE = true)),
            ("philox_rng", sp!(MODE = 2)),
            ("norm_bwd_param", sp!()),
            ("norm_bwd_param", sp!(MODE = true)),
            ("norm_bwd_param", sp!(MODE = 2)),
            ("norm_adaln_bwd_ac1", sp!()),
            ("norm_adaln_bwd_ac1", sp!(MODE = 2)),
            ("norm_adaln_bwd_mod", sp!(MODE = 0)),
            ("norm_adaln_bwd_mod", sp!(MODE = 4)),
            ("norm_adaln_bwd_wb", sp!(MODE = 0)),
            ("norm_adaln_bwd_wb", sp!(MODE = 4)),
            ("swiglu_bwd", sp!(MODE = 0)),
            ("swiglu_bwd", sp!(MODE = 4)),
            ("gn_bwd_param", sp!()),
            ("gn_bwd_param", sp!(MODE = true)),
            ("gn_bwd_param", sp!(MODE = 2)),
            ("gn_fwd", sp!(ACT = 3)),
            ("gn_film_fwd", sp!()),
            ("gn_film_fwd", sp!(ACT = 3)),
            ("gn_act_bwd_dx", sp!(ACT = 0)),
            ("gn_act_bwd_dwb", sp!(ACT = 3)),
            ("gn_act_bwd_param", sp!(ACT = 1, MODE = 2)),
            ("gn_film_bwd_nc", sp!(ACT = 1, MASK = 0)),
            ("gn_film_bwd_nc", sp!(ACT = 1, MASK = 16)),
            ("gn_film_bwd_reduce_c", sp!(MODE = 0)),
            ("gn_film_bwd_reduce_nc", sp!(MODE = 4)),
            ("gn_apply_split", sp!(ACT = 3)),
            ("gn_film_apply_split", sp!()),
            ("gn_film_apply_split", sp!(ACT = 3)),
            ("gn_act_bwd_dx_part", sp!()),
            ("gn_act_bwd_dx_part", sp!(ACT = 0)),
            ("gn_act_bwd_dx_part", sp!(ACT = 3)),
            ("gn_act_bwd_dx_apply", sp!()),
            ("gn_act_bwd_dx_apply", sp!(ACT = 0)),
            ("gn_act_bwd_dx_apply", sp!(ACT = 3)),
            ("gn_film_bwd_dx_part", sp!()),
            ("gn_film_bwd_dx_part", sp!(ACT = 3)),
            ("gn_film_bwd_dx_apply", sp!()),
            ("gn_film_bwd_dx_apply", sp!(ACT = 3)),
            ("adagn_act", sp!()),
            ("adagn_act", sp!(ACT = 3)),
            ("adagn_act", sp!(CACHE = false, ACT = 0, sg)),
            ("qk_rmsnorm_rope2d", sp!()),
            ("qk_rmsnorm_rope2d", sp!(GRP = 0)),
            ("qk_rmsnorm_rope2d", sp!(GRP = 12)),
            ("channel_scale_f32_gate", sp!(PACKED_HALF = true, VEC4 = true)),
            ("channel_scale_f32_gate", sp!(PACKED_HALF = true, f16)),
            ("fdr_summary", sp!()),
            ("fdr_summary", sp!(R = 1)),
            ("fdr_summary", sp!(R = 33)),
            ("fdr_summary", sp!(IN_PACKED_HALF = true, IN_F16 = true, R = 16, f16)),
            ("fdr_summary", sp!(IN_F16 = true, OUT_F16 = false, R = 16)),
            ("fdr_summary_bwd", sp!()),
            ("fdr_summary_bwd", sp!(R = 1)),
            ("fdr_summary_bwd", sp!(R = 33)),
            ("fdr_summary_bwd", sp!(IN_F16 = true, GRAD_F16 = false, R = 16)),
            ("fdr_summary_bwd", sp!(IN_F16 = false, GRAD_F16 = false, R = 16, f16)),
            ("fdr_summary_bwd", sp!(IN_F16 = false, GRAD_F16 = false, R = 16, sg)),
            ("fdr_film_silu_fwd", sp!(VEC4 = true, H_F16 = true)),
            ("fdr_film_silu_fwd", sp!(VEC4 = true, f16)),
            ("fdr_film_silu_fwd", sp!(VEC4 = true, sg)),
            ("fdr_film_silu_fwd", sp!(VEC4 = 1)),
            ("fdr_film_silu_bwd_dx_part", sp!(NEED_DH = false, NEED_PARAM = false)),
            ("fdr_film_silu_bwd_dx_part", sp!(NEED_DH = true, NEED_PARAM = false, sg)),
            ("fdr_film_silu_bwd_dx_part", sp!(H_F16 = true, NEED_DH = true, NEED_PARAM = true)),
            ("fdr_film_silu_bwd_dx_part", sp!(NEED_DH = true, NEED_PARAM = true, f16)),
            ("fdr_film_silu_bwd_reduce", sp!(NEED_DG = false, NEED_DB = false)),
            ("fdr_film_silu_bwd_reduce", sp!(G_F16 = true, NEED_DG = true, NEED_DB = false)),
            ("fdr_film_silu_bwd_reduce", sp!(NEED_DG = true, NEED_DB = true, f16)),
            ("fdr_film_silu_bwd_reduce", sp!(NEED_DG = 1, NEED_DB = true)),
            ("conv1x1_sites_add", sp!()),
            ("conv1x1_sites_add", sp!(BASE_MODE = 3)),
            ("conv1x1_sites_add", sp!(PACKED_HALF = true, BASE_MODE = 1, f16)),
            ("ws_repconv_fold_fwd", sp!(HAS_GAMMA_ID = 1)),
            ("ws_repconv_fold_bwd", sp!(HAS_GAMMA_ID = 1)),
            ("cwd_fwd", sp!(CACHE_N = 3)),
            ("cwd_fwd", sp!(S_F16 = true, T_F16 = false, CACHE_N = 1)),
            ("cwd_bwd", sp!(CACHE_N = 8, f16, S_F16 = true)),
            ("cwd_combine", sp!(f16)),
            ("vfm_combine", sp!(f16)),
            ("vfm_fwd", sp!(P_F16 = true, T_F16 = false, M_F16 = false)),
            ("vfm_bwd", sp!(P_F16 = false, T_F16 = false, M_F16 = false, sg)),
        ];
        for (want, cases) in [(true, ok.as_slice()), (false, bad.as_slice())] {
            for (n, s) in cases {
                assert_eq!(precompilable(n, s), want, "{n} {}", s.describe());
            }
        }
    }
}
