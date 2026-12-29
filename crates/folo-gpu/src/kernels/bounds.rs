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
    let opt_bools = |ks: &[&str]| ks.iter().all(|k| matches!(spec.get(k), None | Some(SpecVal::Bool(_))));
    let req_bools = |ks: &[&str]| ks.iter().all(|k| matches!(spec.get(k), Some(SpecVal::Bool(_))));
    let u32_in =
        |k: &str, lo: u32, hi: u32| matches!(spec.get(k), Some(SpecVal::U32(v)) if (lo..=hi).contains(&v));
    let opt_u32_in = |k: &str, lo: u32, hi: u32| spec.get(k).is_none() || u32_in(k, lo, hi);
    let f16_match = |ks: &[&str]| opt_bools(ks) && spec.is_f16() == ks.iter().any(|k| spec.get_bool(k));
    let rk_ok = |r_min: u32| u32_in("R", r_min, MAX_REG_MAX as u32) && u32_in("K", 1, MAX_TOPK as u32);
    let fdr_r_ok = || matches!(spec.get("R"), Some(SpecVal::U32(r)) if r == 0 || (2..=MAX_REG_MAX).contains(&(r as usize)));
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
        "conv_halo_up2x" => matches!(spec.get("HAS_BIAS"), Some(SpecVal::Bool(_))),
        "conv_split_finish" => super::conv::split_fits(spec) && !spec.get_bool("HAS_RESIDUAL"),
        "conv_split_finish_res" => super::conv::split_fits(spec) && spec.get_bool("HAS_RESIDUAL"),
        "conv_up2x_split_finish" => super::conv::split_fits(spec),
        "gemm_thin" => super::gemm::thin_fits(spec),
        "gemm_split_finish" => super::gemm::split_finish_fits(spec, false),
        "gemm_split_finish_res" => super::gemm::split_finish_fits(spec, true),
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
                        && u32_in("KH", 1, u32::MAX)
                        && u32_in("KW", 1, u32::MAX)
                }
                Some(_) => false,
            };
            cfg.valid()
                && cat_fits
                && gemm_extra_ok(name.strip_prefix("coop_gemm_").unwrap_or(""))
                && (1..=cfg.bk).contains(&spec.get_u32("WG_RUN", 8))
                && dx_ok
                && opt_bools(&["DOUBLE_BUF", "FAST_DIV9"])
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
        "gather_last_shared" => opt_bools(&["VEC4"]) && !spec.is_f16() && !spec.is_subgroups(),
        "gather_last_shared_bwd_mark" => opt_bools(&["DIRECT"]) && !spec.is_f16() && !spec.is_subgroups(),
        "gather_last_shared_bwd_accum" => {
            opt_bools(&["DIRECT", "C4"])
                && (!spec.get_bool("C4") || spec.get_bool("DIRECT"))
                && !spec.is_f16()
                && !spec.is_subgroups()
        }
        "tal_topk" => {
            (1..=MAX_TOPK).contains(&u("K", 0))
                && [1, 2, 4, 8, 16, 32, 64, 128].contains(&u("WG", 0))
                && opt_bools(&["HAS_STAL"])
        }
        "tal_targets" => {
            (1..=MAX_TOPK).contains(&u("K", 0))
                && u("K2", 0) <= MAX_TOPK
                && opt_bools(&["HAS_WEIGHTS", "HAS_STAL"])
                && !(spec.get_bool("HAS_STAL") && spec.get_bool("HAS_WEIGHTS"))
        }
        "tal_stal_rescue" => (1..=MAX_TOPK).contains(&u("K", 0)) && opt_bools(&["HAS_WEIGHTS"]),
        "det_box" => {
            rk_ok(2)
                && opt_u32_in("MODE", 0, 1)
                && opt_u32_in("BOX_KIND", 0, 2)
                && opt_bools(&["HAS_NWD", "HAS_OT", "HAS_CRPS", "SAFE_SPLIT"])
                && !(spec.get_bool("HAS_OT") && u("R", 0) <= 2)
        }
        "det_dfl_stats" => {
            u32_in("R", 1, MAX_REG_MAX as u32)
                && matches!(spec.get("MOMENTS"), Some(SpecVal::Bool(_)))
                && matches!(spec.get("ENT"), Some(SpecVal::Bool(_)))
        }
        "detect" | "sites_decode" | "sites_decode_iou" => {
            u32_in("R", 0, MAX_REG_MAX as u32) && opt_u32_in("STATS_MASK", 0, 3)
        }
        "det_candidates_iou" => !spec.is_f16() && opt_bools(&["IOU_F16"]),
        "det_iou_fwd" | "det_iou_bwd" => {
            rk_ok(2) && !spec.is_subgroups() && f16_match(&["IOU_F16", "BOX_F16"])
        }
        "det_golsd_fwd" | "det_golsd_bwd" => {
            rk_ok(2) && !spec.is_subgroups() && f16_match(&["EARLY_F16", "FINAL_F16"])
        }
        "det_aux_reduce" | "cwd_combine" | "vfm_combine" => !spec.is_f16(),
        _ if name.starts_with("tal_") || name.starts_with("det_") => {
            u("K", 0) <= MAX_TOPK && u("K2", 0) <= MAX_TOPK && u("R", 0) <= MAX_REG_MAX
        }
        "max_pool2d" => super::pooling::maxpool_fits(spec),
        "sppf_maxpool3" => super::pooling::sppf_maxpool3_fits(spec),
        "pool" | "pool_idx" | "pool_bw_idx" => super::pool_grad::pool_tiled_fits(name, spec),
        "bn_fused_fwd" | "bn_fused_bwd" => super::norm::fused_fits(spec),
        "arg_reduce_rows" => spec.get_u32("MODE", 0) <= 2,
        "reduce_var_rows" => super::reduce::var_rows_fits(spec),
        "topk_radix" | "topk_split" | "topk_merge" | "topk_bitonic_init" | "topk_bitonic_local"
        | "topk_bitonic_step" | "topk_finish" => super::reduce::topk_fits(name, spec),
        "muon_gemm" => super::muon::gemm_fits(spec),
        "muon_apply" => opt_bools(&["PER_LR"]),
        "muon_dw_lmo" => opt_bools(&["NESTEROV", "PER_LR"]),
        "muon_dw_lmo_caut" => opt_bools(&["NESTEROV"]),
        "muon_dw_lmo_norm" => opt_bools(&["NESTEROV", "CAUTIOUS"]),
        "optim_cautious_count" => u32_in("NS", 0, 1) && opt_bools(&["DECOUPLED", "FLAG", "NESTEROV"]),
        "optim_cautious_apply" => {
            u32_in("NS", 0, 1) && opt_bools(&["DECOUPLED", "FLAG", "CAUTIOUS_WD", "NESTEROV"])
        }
        "norm_fwd" | "norm_adaln_fwd" => {
            opt_bools(&["WARP_ROW"])
                && !(spec.get_bool("WARP_ROW") && (!spec.is_subgroups() || !spec.get_bool("CACHE")))
        }
        "norm_res_fwd" | "norm_res_train_fwd" => {
            req_bools(&["ADALN", "WRITE_X", "HAS_DB", "HAS_GATE", "HAS_SC", "HAS_SH", "VEC4", "CACHE"])
                && (name == "norm_res_fwd" || spec.get_bool("WRITE_X"))
                && opt_bools(&["WARP_ROW"])
                && !(spec.get_bool("WARP_ROW") && (!spec.is_subgroups() || !spec.get_bool("CACHE")))
                && f16_match(&["X_F16", "D_F16", "DB_F16", "G_F16", "SC_F16", "SH_F16", "Y_F16"])
        }
        "gated_res_add" => {
            req_bools(&["NCHW", "HAS_DB", "HAS_GATE", "VEC4"])
                && !spec.is_subgroups()
                && f16_match(&["X_F16", "D_F16", "DB_F16", "G_F16", "Y_F16"])
        }
        "gated_res_bwd_dd" => {
            req_bools(&["HAS_GATE", "VEC4"])
                && !spec.is_subgroups()
                && f16_match(&["G_F16", "GATE_F16", "DD_F16"])
        }
        "gated_res_bwd" => {
            req_bools(&["NEED_DD", "NEED_DB", "NEED_GATE", "HAS_DB", "HAS_GATE", "VEC4"])
                && (spec.get_bool("NEED_DB") || spec.get_bool("NEED_GATE"))
                && !spec.is_subgroups()
                && f16_match(&["G_F16", "D_F16", "DB_F16", "GATE_F16", "DD_F16"])
        }
        "split_col_sum_finish" => {
            u32_in("MODE", 1, 3) && req_bools(&["VEC4"]) && !spec.is_f16() && !spec.is_subgroups()
        }
        "norm_res_bwd_dx" => {
            req_bools(&["HAS_W", "VEC4", "CACHE"])
                && opt_bools(&["WARP_ROW"])
                && !(spec.get_bool("WARP_ROW") && (!spec.is_subgroups() || !spec.get_bool("CACHE")))
                && f16_match(&["X_F16", "G_F16", "W_F16"])
        }
        "norm_res_bwd_dwb" => {
            u32_in("MODE", 1, 3)
                && req_bools(&["VEC4"])
                && !spec.is_subgroups()
                && f16_match(&["X_F16", "G_F16"])
        }
        "vit_qkv_split" => req_bools(&["WINDOWED", "VEC4"]) && !spec.is_subgroups(),
        "vit_qkv_pack_bwd" => {
            req_bools(&["WINDOWED", "HAS_DQ", "HAS_DK", "HAS_DV", "VEC4"])
                && (spec.get_bool("HAS_DQ") || spec.get_bool("HAS_DK") || spec.get_bool("HAS_DV"))
                && !spec.is_subgroups()
        }
        "vit_win_unpart_fwd" => req_bools(&["VEC4"]) && !spec.is_subgroups(),
        "vit_win_unpart_bwd" => {
            req_bools(&["VEC4"]) && !spec.is_subgroups() && f16_match(&["G_F16", "OUT_F16"])
        }
        "philox_rng" | "norm_bwd_param" | "norm_adaln_bwd_ac1" | "gn_bwd_param" => u32_in("MODE", 0, 1),
        "norm_adaln_bwd_mod"
        | "norm_adaln_bwd_wb"
        | "swiglu_bwd"
        | "gn_film_bwd_reduce_c"
        | "gn_film_bwd_reduce_nc" => u32_in("MODE", 1, 3),
        "gn_fwd" | "gn_apply_split" => opt_u32_in("ACT", 0, 2),
        "gn_film_fwd"
        | "gn_film_bwd_dx"
        | "gn_film_apply_split"
        | "gn_film_bwd_dx_part"
        | "gn_film_bwd_dx_apply" => u32_in("ACT", 0, 2),
        "gn_act_bwd_dx" | "gn_act_bwd_dwb" | "gn_act_bwd_dx_part" | "gn_act_bwd_dx_apply" => {
            u32_in("ACT", 1, 2)
        }
        "gn_act_bwd_param" => u32_in("ACT", 1, 2) && u32_in("MODE", 0, 1),
        "gn_film_bwd_nc" => u32_in("ACT", 0, 2) && u32_in("MASK", 1, 15),
        "adagn_act" => u32_in("ACT", 0, 2) && !(spec.is_subgroups() && !spec.get_bool("CACHE")),
        "qk_rmsnorm_rope2d" => matches!(
            spec.get("GRP"),
            Some(SpecVal::U32(g)) if super::vision::rope_norm::ALLOWED_GRPS.contains(&g)
        ),
        "channel_scale_f32_gate" => {
            !(spec.get_bool("PACKED_HALF") && (spec.get_bool("VEC4") || spec.is_f16()))
        }
        "fdr_summary" => {
            let (in_f16, out_f16) = (spec.get_bool("IN_F16"), spec.get_bool("OUT_F16"));
            fdr_r_ok()
                && !(spec.get_bool("IN_PACKED_HALF") && (in_f16 || out_f16 || spec.is_f16()))
                && (spec.is_f16() == (in_f16 || out_f16))
        }
        "fdr_summary_bwd" => fdr_r_ok() && !spec.is_subgroups() && f16_match(&["IN_F16", "GRAD_F16"]),
        "fdr_edge_sample_fwd" => !spec.is_subgroups() && f16_match(&["FEAT_F16", "OFF_F16"]),
        "fdr_edge_sample_bwd" => {
            !spec.is_subgroups()
                && opt_bools(&["NEED_FEAT", "NEED_OFF"])
                && (spec.get_bool("NEED_FEAT") || spec.get_bool("NEED_OFF"))
                && f16_match(&["FEAT_F16", "OFF_F16", "GRAD_F16"])
        }
        "bilinear_pts_fwd" => !spec.is_subgroups() && f16_match(&["FEAT_F16"]),
        "bilinear_pts_bwd_coords" => {
            !spec.is_subgroups()
                && opt_bools(&["NEED_PX", "NEED_PY"])
                && (spec.get_bool("NEED_PX") || spec.get_bool("NEED_PY"))
                && f16_match(&["FEAT_F16", "GRAD_F16"])
        }
        "bilinear_pts_bwd_mark" => opt_bools(&["DIRECT"]) && !spec.is_f16() && !spec.is_subgroups(),
        "bilinear_pts_bwd_accum" => {
            opt_bools(&["DIRECT", "C4"])
                && (!spec.get_bool("C4") || spec.get_bool("DIRECT"))
                && !spec.is_subgroups()
                && f16_match(&["GRAD_F16"])
        }
        "sparse_geo_bias_fwd" => {
            u32_in("P_MODE", 0, 2) && !spec.is_subgroups() && f16_match(&["W1_F16", "B1_F16", "W2_F16"])
        }
        "sparse_geo_bias_bwd_boxes" => {
            u32_in("P_MODE", 0, 2)
                && !spec.is_subgroups()
                && f16_match(&["W1_F16", "B1_F16", "W2_F16", "GRAD_F16"])
        }
        "sparse_geo_bias_bwd_params_part" => {
            u32_in("P_MODE", 0, 2)
                && opt_bools(&["H_WIDE"])
                && !spec.is_subgroups()
                && f16_match(&["W1_F16", "B1_F16", "W2_F16", "GRAD_F16"])
        }
        "sparse_geo_bias_bwd_params_reduce" => {
            !spec.is_subgroups()
                && opt_bools(&["NEED_W1", "NEED_B1", "NEED_W2"])
                && (spec.get_bool("NEED_W1") || spec.get_bool("NEED_B1") || spec.get_bool("NEED_W2"))
                && (!spec.get_bool("W1_F16") || spec.get_bool("NEED_W1"))
                && (!spec.get_bool("B1_F16") || spec.get_bool("NEED_B1"))
                && (!spec.get_bool("W2_F16") || spec.get_bool("NEED_W2"))
                && f16_match(&["W1_F16", "B1_F16", "W2_F16"])
        }
        "fdr_film_silu_fwd" => {
            opt_bools(&["VEC4"]) && !spec.is_subgroups() && f16_match(&["H_F16", "G_F16", "B_F16"])
        }
        "fdr_film_silu_bwd_dx_part" => {
            let need_param = spec.get_bool("NEED_PARAM");
            opt_bools(&["VEC4", "NEED_DH", "NEED_PARAM"])
                && f16_match(&["H_F16", "DY_F16", "G_F16", "B_F16"])
                && (spec.get_bool("NEED_DH") || need_param)
                && !(spec.is_subgroups() && !need_param)
        }
        "fdr_film_silu_bwd_reduce" => {
            opt_bools(&["NEED_DG", "NEED_DB"])
                && f16_match(&["G_F16", "B_F16"])
                && (spec.get_bool("NEED_DG") || spec.get_bool("NEED_DB"))
        }
        "conv1x1_sites_add" => u32_in("BASE_MODE", 0, 2) && !(spec.get_bool("PACKED_HALF") && spec.is_f16()),
        "ws_repconv_fold_fwd" | "ws_repconv_fold_bwd" => opt_bools(&["HAS_GAMMA_ID"]),
        "rgb8_hwc_to_chw_norm" => opt_bools(&["VEC4", "BIAS"]),
        "cwd_fwd" | "cwd_bwd" => {
            matches!(spec.get("CACHE_N"), None | Some(SpecVal::U32(_)))
                && spec.get("CACHE_N").is_none_or(
                    |v| matches!(v, SpecVal::U32(n) if super::distill_feat::CWD_CACHE_NS.contains(&n)),
                )
                && opt_bools(&["VEC4"])
                && f16_match(&["S_F16", "T_F16"])
        }
        "vfm_fwd" | "vfm_bwd" => {
            opt_bools(&["VEC4"])
                && f16_match(&["P_F16", "T_F16", "M_F16"])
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

    macro_rules! check_cases {
        ($want:expr; $( [ $($name:literal),+ ] => [ $($spec:expr),+ $(,)? ] ),+ $(,)?) => {
            $(
                for name in [$($name),+] {
                    for s in [$($spec),+] {
                        assert_eq!(precompilable(name, &s), $want, "{name} {}", s.describe());
                    }
                }
            )+
        };
    }

    #[test]
    fn call_site_constants_fit_and_others_do_not() {
        let g64 = || sp!(BM = 64, BN = 64, BK = 16, TM = 4, TN = 4);
        let cg = |m, n| sp!(BM = m, BN = n, BK = 32, WGM = 2, WGN = 2);
        let c32_dx = || sp!(base cg(32, 32), CONV_MODE = 2, DX_DIRECT_W = true, KH = 3, KW = 3);
        let gn_base = || sp!(HAS_W = true, HAS_B = true, VEC4 = true, HW_VEC4 = true, sg);
        let gn_film = |act| sp!(base gn_base(), ACT = act, HAS_FS = true, HAS_FB = true);
        let mu = |m, b, t, d| sp!(MODE = m, BM = b, BN = b, TM = t, TN = t, DEPTH = d);

        check_cases!(true;
            ["conv2d_depthwise"] => [
                sp!(KH = 3, KW = 3, SW = 2, DH = 1, DW = 1),
                sp!(KH = 7, KW = 7, SH = 1, SW = 1, DH = 1, DW = 1, TILED = true, VEC4_OUT = true),
                sp!(KH = 31, KW = 31, SW = 1, DH = 1, DW = 1),
            ],
            ["conv2d_depthwise_grad"] => [
                sp!(KH = 7, KW = 7, MODE = 1, VEC4 = true, sg), sp!(KH = 7, KW = 7, MODE = 0, VX4 = true),
                sp!(KH = 5, KW = 5, SH = 1, SW = 1, DH = 1, DW = 1, MODE = 0, TILED = true, VEC4_OUT = true),
                sp!(KH = 3, KW = 3, SH = 2, SW = 2, DH = 1, DW = 1, MODE = 0, S2 = true, VEC2_OUT = true),
                sp!(KH = 99, KW = 99, MODE = 0),
            ],
            ["norm_fwd"] => [
                sp!(RMS = false, HAS_W = true, HAS_B = true, VEC4 = true, CACHE = true, sg),
                sp!(RMS = false, HAS_W = true, HAS_B = true, VEC4 = true, CACHE = true, WARP_ROW = true, sg),
                sp!(RMS = false, HAS_W = true, HAS_B = true, VEC4 = true, CACHE = true, W_F16 = true, B_F16 = true, WARP_ROW = true, f16, sg),
            ],
            ["norm_bwd_dx"] => [sp!(RMS = true, HAS_W = true, VEC4 = true, CACHE = true)],
            ["norm_bwd_dwb"] => [sp!(RMS = false, VEC4 = true)],
            ["norm_bwd_param"] => [sp!(RMS = true, VEC4 = false, MODE = 0)],
            ["norm_adaln_fwd"] => [
                sp!(HAS_W = false, HAS_B = false, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, SC_F16 = true, SH_F16 = true, f16, sg),
                sp!(HAS_W = false, HAS_B = false, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, SC_F16 = true, SH_F16 = true, WARP_ROW = true, f16, sg),
            ],
            ["norm_res_fwd"] => [
                sp!(ADALN = true, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, WARP_ROW = true, sg),
                sp!(ADALN = false, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, D_F16 = true, Y_F16 = true, f16, nosg),
            ],
            ["norm_res_train_fwd"] => [
                sp!(ADALN = false, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, WARP_ROW = true, D_F16 = true, Y_F16 = true, f16, sg),
                sp!(ADALN = false, WRITE_X = true, HAS_DB = false, HAS_GATE = false, HAS_SC = false, HAS_SH = false, VEC4 = false, CACHE = false, nosg),
            ],
            ["gated_res_add"] => [
                sp!(NCHW = false, HAS_DB = false, HAS_GATE = true, VEC4 = true),
                sp!(NCHW = true, HAS_DB = false, HAS_GATE = true, VEC4 = true, X_F16 = true, D_F16 = true, Y_F16 = true, f16),
            ],
            ["gated_res_bwd_dd"] => [
                sp!(HAS_GATE = true, VEC4 = true, DD_F16 = true, f16),
                sp!(HAS_GATE = false, VEC4 = false),
            ],
            ["gated_res_bwd"] => [
                sp!(NEED_DD = true, NEED_DB = true, NEED_GATE = true, HAS_DB = true, HAS_GATE = true, VEC4 = true, D_F16 = true, DD_F16 = true, f16),
                sp!(NEED_DD = false, NEED_DB = false, NEED_GATE = true, HAS_DB = false, HAS_GATE = false, VEC4 = false),
            ],
            ["split_col_sum_finish"] => [sp!(MODE = 1, VEC4 = false), sp!(MODE = 3, VEC4 = true)],
            ["norm_res_bwd_dx"] => [
                sp!(HAS_W = true, VEC4 = true, CACHE = true, WARP_ROW = true, G_F16 = true, f16, sg),
                sp!(HAS_W = false, VEC4 = false, CACHE = false, nosg),
            ],
            ["norm_res_bwd_dwb"] => [
                sp!(MODE = 3, VEC4 = true, G_F16 = true, f16),
                sp!(MODE = 2, VEC4 = false),
            ],
            ["vit_qkv_split"] => [sp!(WINDOWED = false, VEC4 = true, f16), sp!(WINDOWED = true, VEC4 = false)],
            ["vit_qkv_pack_bwd"] => [
                sp!(WINDOWED = true, HAS_DQ = true, HAS_DK = true, HAS_DV = true, VEC4 = true, f16),
                sp!(WINDOWED = false, HAS_DQ = false, HAS_DK = true, HAS_DV = false, VEC4 = false),
            ],
            ["vit_win_unpart_fwd"] => [sp!(VEC4 = true, f16), sp!(VEC4 = false)],
            ["vit_win_unpart_bwd"] => [
                sp!(VEC4 = true, G_F16 = false, OUT_F16 = true, f16),
                sp!(VEC4 = true, G_F16 = true, OUT_F16 = true, f16),
                sp!(VEC4 = false, G_F16 = false, OUT_F16 = false),
            ],
            ["norm_adaln_bwd_dx"] => [sp!(HAS_W = false, HAS_SC = true, VEC4 = true, CACHE = true, SC_F16 = true, f16, sg)],
            ["norm_adaln_bwd_ac"] => [sp!(VEC4 = true, f16)],
            ["norm_adaln_bwd_ac1"] => [sp!(VEC4 = false, MODE = 1)],
            ["norm_adaln_bwd_mod"] => [sp!(MODE = 3, HAS_W = true, HAS_B = true, VEC4 = true)],
            ["norm_adaln_bwd_wb"] => [sp!(MODE = 3, HAS_SC = true, VEC4 = true, SC_F16 = true, f16)],
            ["swiglu_fwd"] => [sp!(STRIDED = false, VEC4 = true, f16), sp!(STRIDED = true, VEC4 = false)],
            ["swiglu_bwd"] => [sp!(MODE = 3, STRIDED = true, VEC4 = true, f16)],
            ["swiglu_split_fwd"] => [sp!(VEC4 = true, f16)],
            ["swiglu_split_bwd"] => [sp!(VEC4 = false)],
            ["gn_fwd"] => [sp!(base gn_base(), CACHE = true, f16, W_F16 = true, B_F16 = true), sp!(base gn_base(), ACT = 1, CACHE = true)],
            ["gn_bwd_dx"] => [sp!(HAS_W = true, VEC4 = true, HW_VEC4 = false, CACHE = false, f16, sg)],
            ["gn_bwd_dwb"] => [sp!(VEC4 = true, f16, sg)],
            ["gn_bwd_param"] => [sp!(VEC4 = false, MODE = 1, nosg)],
            ["gn_film_fwd"] => [sp!(base gn_film(2), CACHE = true, f16)],
            ["gn_act_bwd_dx"] => [sp!(base gn_base(), ACT = 1, CACHE = true)],
            ["gn_film_bwd_dx"] => [sp!(base gn_film(1), CACHE = false, f16)],
            ["gn_act_bwd_dwb"] => [sp!(ACT = 2, HAS_W = true, HAS_B = true, VEC4 = true, sg)],
            ["gn_act_bwd_param"] => [sp!(ACT = 1, MODE = 0, HAS_W = true, HAS_B = true, VEC4 = false, nosg)],
            ["gn_film_bwd_nc"] => [sp!(ACT = 1, MASK = 15, HAS_W = true, HAS_B = true, HAS_FS = true, HAS_FB = true, VEC4 = true, f16, sg)],
            ["gn_film_bwd_reduce_c"] => [sp!(MODE = 3, sg)],
            ["gn_film_bwd_reduce_nc"] => [sp!(MODE = 1)],
            ["gn_stats_part"] => [sp!(VEC4 = true, f16, sg)],
            ["gn_apply_split"] => [sp!(base gn_base(), f16), sp!(base gn_base(), ACT = 2)],
            ["gn_film_apply_split"] => [sp!(base gn_film(1), f16)],
            ["gn_bwd_dx_part", "gn_bwd_dx_apply"] => [sp!(HAS_W = true, VEC4 = true, HW_VEC4 = true, sg)],
            ["gn_act_bwd_dx_part"] => [sp!(base gn_base(), ACT = 1)],
            ["gn_act_bwd_dx_apply"] => [sp!(base gn_base(), ACT = 2)],
            ["gn_film_bwd_dx_part"] => [gn_film(0)],
            ["gn_film_bwd_dx_apply"] => [sp!(base gn_film(2), f16)],
            ["softmax_bwd_rows"] => [sp!(LOG = false, VEC4 = true, CACHE = true)],
            ["softmax_bwd_cols"] => [sp!(LOG = true, VEC4 = true, f16)],
            ["bn_fused_fwd"] => [sp!(REGS = 0, WG = 512, VEC4 = true, sg), sp!(REGS = 4, WG = 512, VEC4 = true, sg)],
            ["bn_fused_bwd"] => [sp!(REGS = 0, WG = 512, VEC4 = true, STRIDED = true, nosg), sp!(REGS = 8, WG = 256, VEC4 = true, nosg)],
            ["max_pool2d"] => [
                sp!(S2_VEC4 = true, f16), sp!(TILED = true, KH = 5, KW = 5, f16),
                sp!(PLANE_VEC4 = true, PLANE_CAP = 256, KH = 5, KW = 5, f16),
                sp!(PLANE_VEC4 = true, PLANE_CAP = 512, KH = 5, KW = 5), sp!(TILED_VEC4 = true, KH = 3, KW = 7),
            ],
            ["sppf_maxpool3"] => [
                sp!(MODE = 0, PLANE_CAP = 100, f16), sp!(MODE = 0, PLANE_CAP = 512),
                sp!(MODE = 1, PLANE_CAP = 1024, f16), sp!(MODE = 2, f16),
            ],
            ["pool_idx"] => [
                sp!(MODE = 0, TILED = true, KH = 5, KW = 5), sp!(MODE = 0, PLANE_VEC4 = true, PLANE_CAP = 256, KH = 5, KW = 5),
                sp!(MODE = 0, PLANE_VEC4 = true, PLANE_CAP = 512, KH = 5, KW = 5), sp!(MODE = 0, TILED_VEC4 = true, KH = 7, KW = 3),
            ],
            ["pool_bw_idx"] => [
                sp!(MODE = 1, TILED = true, KH = 3, KW = 3), sp!(MODE = 1, PLANE_VEC4 = true, PLANE_CAP = 256, KH = 5, KW = 5),
                sp!(MODE = 1, PLANE_VEC4 = true, PLANE_CAP = 512, KH = 5, KW = 5), sp!(MODE = 1, TILED_VEC4 = true, KH = 3, KW = 5),
            ],
            ["letterbox"] => [sp!(PREFILTER = false, PACKED_SRC = true, VEC4 = true), sp!(PREFILTER = false, PACKED_SRC = false, VEC4 = false)],
            ["coop_gemm"] => [
                sp!(BM = 16, BN = 256, BK = 32, WGM = 1, WGN = 8),
                sp!(BM = 16, BN = 256, BK = 16, WGM = 1, WGN = 8, DOUBLE_BUF = false),
                sp!(BM = 32, BN = 128, BK = 16, WGM = 1, WGN = 4, DOUBLE_BUF = false),
                sp!(BM = 16, BN = 32, BK = 32, WGM = 1, WGN = 2, WG_RUN = 16, B_COL = true),
                c32_dx(), sp!(base cg(32, 64), CONV_MODE = 1, DX_DIRECT_W = false, FAST_DIV9 = true),
                sp!(base cg(64, 64), CONV_MODE = 1, UP2X = true),
            ],
            ["conv2d_wgrad_reduce"] => [sp!(FLAT = true), sp!(FLAT = false, sg)],
            ["strided_transpose"] => [sp!(EB = 4), sp!(EB = 2, f16)],
            ["muon_gemm"] => [
                sp!(base mu(1, 32, 4, 32), DIAG_BIAS = true), sp!(base mu(1, 32, 4, 32), S8 = true, INPLACE_SR = true),
                sp!(MODE = 2, BM = 64, BN = 128, TM = 4, TN = 8, DEPTH = 16), sp!(base mu(2, 64, 4, 16), S4 = true),
                sp!(base mu(0, 32, 4, 32), DBUF = true), sp!(base mu(1, 32, 4, 32), S4 = true),
            ],
            ["arg_reduce_rows"] => [sp!(MAX = true, MODE = 1, VEC4 = true, sg)],
            ["reduce_var_rows"] => [sp!(MODE = 1, VEC4 = true, sg)],
            ["topk_radix"] => [sp!(LARGEST = true, SORT_CAP = 0, sg), sp!(LARGEST = false, SORT_CAP = 512), sp!(LARGEST = true, SORT_CAP = 1024, sg)],
            ["topk_split"] => [sp!(LARGEST = true), sp!(LARGEST = false, sg)],
            ["topk_bitonic_init"] => [sp!(LARGEST = true), sp!(LARGEST = false)],
            ["topk_merge"] => [sp!(LARGEST = true, SORT_CAP = 512, sg), sp!(LARGEST = false, SORT_CAP = 1024)],
            ["topk_bitonic_local"] => [sp!(MERGE = false), sp!(MERGE = true)],
            ["topk_bitonic_step", "topk_finish"] => [sp!()],
            ["reduce_var_cols"] => [sp!(VEC4 = true, SMALL = true)],
            ["scatter_add_vec4", "gather_vec4"] => [sp!(IDX64 = true)],
            ["index_add_vec4"] => [sp!(IDX64 = false)],
            ["gather_last_shared"] => [sp!(VEC4 = false), sp!(VEC4 = true)],
            ["gather_last_shared_bwd_mark"] => [sp!(DIRECT = false), sp!(DIRECT = true)],
            ["gather_last_shared_bwd_accum"] => [
                sp!(DIRECT = false, C4 = false),
                sp!(DIRECT = true, C4 = false),
                sp!(DIRECT = true, C4 = true),
            ],
            ["upsample_2x_vec4", "pool_2x2_s2_vec4", "avg_2x2_s2_bwd_vec4"] => [sp!(f16)],
            ["letterbox_prefilter", "muon_s8", "muon_normuon_rowsq"] => [sp!()],
            ["adaptive_gap_bwd"] => [sp!(VEC4 = true)],
            ["rgb8_hwc_to_chw_norm"] => [
                sp!(VEC4 = true),
                sp!(VEC4 = true, BIAS = true, f16),
                sp!(VEC4 = false, BIAS = true),
            ],
            ["conv_halo_silu", "conv_halo_silu_res"] => [sp!(MODE = 0), sp!(MODE = 5)],
            ["conv_halo_out3", "conv_halo_out3_tanh"] => [sp!(), sp!(f16)],
            ["conv_halo_up2x"] => [sp!(HAS_BIAS = true), sp!(HAS_BIAS = false, f16)],
            ["conv_split_finish"] => [sp!(S = 8)],
            ["conv_split_finish_res"] => [sp!(S = 4, HAS_RESIDUAL = true)],
            ["conv_up2x_split_finish"] => [sp!(S = 4, HAS_BIAS = true)],
            ["gemm_thin"] => [
                sp!(ROWS = 1, WARPS = 2, VEC = true, CHECK_M = false, BIAS_KIND = 0, ACT = 0, IN_F16 = false, OUT_F16 = false, sg),
                sp!(ROWS = 4, WARPS = 2, VEC = false, CHECK_M = true, BIAS_KIND = 2, ACT = 2, IN_F16 = true, OUT_F16 = true, f16, nosg),
                sp!(ROWS = 8, WARPS = 2, VEC = true, CHECK_M = false, BIAS_KIND = 1, ACT = 0, IN_F16 = true, OUT_F16 = false, f16, sg),
            ],
            ["gemm_split_finish"] => [
                sp!(S = 4, VEC = true, BIAS_KIND = 0, ACT = 0, OUT_F16 = false),
                sp!(S = 8, VEC = false, BIAS_KIND = 2, ACT = 2, OUT_F16 = true, f16),
            ],
            ["gemm_split_finish_res"] => [
                sp!(S = 4, VEC = true, BIAS_KIND = 1, ACT = 0, HAS_RESIDUAL = true, OUT_F16 = true, f16),
            ],
            ["gemm"] => [sp!(BM = 64, BN = 128, BK = 16, TM = 4, TN = 8)],
            ["gemm_res"] => [sp!(base g64(), HAS_RESIDUAL = true)],
            ["gemm_cat"] => [sp!(base g64(), CAT = 4, CONV_MODE = 1)],
            ["gemm_sites"] => [sp!(base g64(), SITES = true)],
            ["coop_gemm_sites"] => [sp!(base cg(64, 64), SITES = true)],
            ["coop_gemm_res"] => [sp!(base cg(64, 64), HAS_RESIDUAL = true)],
            ["coop_gemm_cat"] => [sp!(base cg(32, 32), CONV_MODE = 1, CAT = 2)],
            ["ew2"] => [sp!(KIND = 3, RANK = 8)],
            ["move"] => [sp!(EB = 2, MODE = 1, RANK = 0)],
            ["move_vec4"] => [sp!(MODE = 1, RANK = 0)],
            ["scatter_vec4"] => [sp!(RANK = 8)],
            ["cast_f16_vec4", "cast_u8_vec4"] => [sp!(TO_F16 = true)],
            ["u8_to_float_scale"] => [sp!(VEC4 = true, f16)],
            ["tal_topk"] => [sp!(K = 64, WG = 16), sp!(K = 10, WG = 128, HAS_STAL = true)],
            ["tal_targets"] => [sp!(K = 10, K2 = 0), sp!(K = 10, K2 = 1, HAS_WEIGHTS = true), sp!(K = 10, K2 = 0, HAS_STAL = true)],
            ["tal_stal_rescue"] => [sp!(K = 10), sp!(K = 7, HAS_WEIGHTS = true)],
            ["det_box"] => [
                sp!(R = 16, K = 10),
                sp!(R = 16, K = 10, MODE = 1, BOX_KIND = 2, HAS_NWD = true, HAS_OT = true, HAS_CRPS = true, SAFE_SPLIT = true),
                sp!(R = 2, K = 1, MODE = 0, BOX_KIND = 1, HAS_OT = false, SAFE_SPLIT = false),
            ],
            ["det_dfl_stats"] => [sp!(f16, R = 16, MOMENTS = true, ENT = true)],
            ["detect"] => [sp!(f16, R = 16), sp!(f16, R = 16, STATS_MASK = 3)],
            ["sites_decode"] => [sp!(R = 16), sp!(R = 16, STATS_MASK = 1), sp!(f16, R = 0, STATS_MASK = 2)],
            ["sites_decode_iou"] => [sp!(R = 16), sp!(f16, R = 0), sp!(f16, R = 16, STATS_MASK = 3)],
            ["det_candidates_iou"] => [sp!(IOU_F16 = false), sp!(IOU_F16 = true)],
            ["det_iou_fwd"] => [sp!(R = 16, K = 10, IOU_F16 = false, BOX_F16 = false), sp!(R = 16, K = 10, IOU_F16 = true, BOX_F16 = false, f16)],
            ["det_iou_bwd"] => [sp!(R = 32, K = 64, IOU_F16 = true, BOX_F16 = true, f16)],
            ["det_golsd_fwd"] => [sp!(R = 16, K = 10, EARLY_F16 = false, FINAL_F16 = false), sp!(R = 16, K = 10, EARLY_F16 = true, FINAL_F16 = false, f16)],
            ["det_golsd_bwd"] => [sp!(R = 2, K = 1, EARLY_F16 = true, FINAL_F16 = true, f16)],
            ["det_aux_reduce"] => [sp!(sg), sp!(nosg)],
            ["det_bce_fwd", "det_combine", "cwd_combine"] => [sp!(sg)],
            ["vfm_combine"] => [sp!(nosg)],
            ["reduce_rows"] => [sp!(OP = 0, VEC4 = true, sg)],
            ["reduce_cols"] => [sp!(OP = 0, SPLIT = true, VEC4 = true)],
            ["optim"] => [sp!(MODE = 2, FLAG = true, NESTEROV = false, VEC4 = true)],
            ["unscale_check"] => [sp!(VEC4 = true, sg)],
            ["muon_normuon_update", "muon_cautious_count", "muon_cautious_count_norm", "muon_apply_norm", "muon_apply_cautious"] => [sp!(J = 4)],
            ["muon_dw_lmo_caut"] => [sp!(J = 2, NESTEROV = true)],
            ["muon_dw_lmo_norm"] => [sp!(J = 2, NESTEROV = true, CAUTIOUS = true)],
            ["optim_cautious_count"] => [sp!(J = 4, NS = 1, DECOUPLED = false, FLAG = true, NESTEROV = true)],
            ["optim_cautious_apply"] => [sp!(J = 4, NS = 1, DECOUPLED = true, FLAG = true, CAUTIOUS_WD = true, NESTEROV = false)],
            ["philox_rng"] => [sp!(MODE = 0), sp!(MODE = 1, f16)],
            ["unary"] => [sp!(OP = 40)],
            ["adagn_act"] => [sp!(VEC4 = true, HW_VEC4 = true, CACHE = true, HAS_FS = true, ACT = 2, f16, sg), sp!(VEC4 = false, HW_VEC4 = false, CACHE = false, ACT = 0, nosg)],
            ["qk_rmsnorm_rope2d"] => [sp!(GRP = 16, CACHE = true, HAS_W = true, X_F16 = true, f16), sp!(GRP = 256, CACHE = false, HAS_W = false)],
            ["channel_scale_f32_gate"] => [sp!(VEC4 = true, PACKED_HALF = false, f16), sp!(PACKED_HALF = true)],
            ["fdr_summary"] => [sp!(IN_PACKED_HALF = false, IN_F16 = true, OUT_F16 = true, R = 16, f16), sp!(IN_PACKED_HALF = true, IN_F16 = false, OUT_F16 = false, R = 0)],
            ["fdr_summary_bwd"] => [sp!(IN_F16 = true, GRAD_F16 = true, R = 16, f16), sp!(IN_F16 = false, GRAD_F16 = false, R = 0), sp!(IN_F16 = true, GRAD_F16 = false, R = 32, f16)],
            ["fdr_edge_sample_fwd"] => [sp!(FEAT_F16 = false, OFF_F16 = false), sp!(FEAT_F16 = true, OFF_F16 = false, f16), sp!(FEAT_F16 = true, OFF_F16 = true, f16)],
            ["fdr_edge_sample_bwd"] => [
                sp!(NEED_FEAT = true, NEED_OFF = true, FEAT_F16 = false, OFF_F16 = false, GRAD_F16 = false),
                sp!(NEED_FEAT = true, NEED_OFF = false, FEAT_F16 = true, OFF_F16 = true, GRAD_F16 = true, f16),
                sp!(NEED_FEAT = false, NEED_OFF = true, FEAT_F16 = true, OFF_F16 = false, GRAD_F16 = true, f16),
            ],
            ["bilinear_pts_fwd"] => [sp!(FEAT_F16 = false), sp!(FEAT_F16 = true, f16)],
            ["bilinear_pts_bwd_coords"] => [
                sp!(NEED_PX = true, NEED_PY = true, FEAT_F16 = false, GRAD_F16 = false),
                sp!(NEED_PX = true, NEED_PY = false, FEAT_F16 = true, GRAD_F16 = false, f16),
                sp!(NEED_PX = false, NEED_PY = true, FEAT_F16 = true, GRAD_F16 = true, f16),
            ],
            ["bilinear_pts_bwd_mark"] => [sp!(DIRECT = false), sp!(DIRECT = true)],
            ["bilinear_pts_bwd_accum"] => [
                sp!(DIRECT = false, C4 = false, GRAD_F16 = false),
                sp!(DIRECT = true, C4 = true, GRAD_F16 = false),
                sp!(DIRECT = true, C4 = false, GRAD_F16 = true, f16),
            ],
            ["sparse_geo_bias_fwd"] => [
                sp!(P_MODE = 0, W1_F16 = false, B1_F16 = false, W2_F16 = false),
                sp!(P_MODE = 1, W1_F16 = true, B1_F16 = false, W2_F16 = true, f16),
                sp!(P_MODE = 2, W1_F16 = true, B1_F16 = true, W2_F16 = true, f16),
            ],
            ["sparse_geo_bias_bwd_boxes"] => [
                sp!(P_MODE = 0, W1_F16 = false, B1_F16 = false, W2_F16 = false, GRAD_F16 = false),
                sp!(P_MODE = 2, W1_F16 = true, B1_F16 = true, W2_F16 = false, GRAD_F16 = true, f16),
            ],
            ["sparse_geo_bias_bwd_params_part"] => [
                sp!(P_MODE = 0, H_WIDE = false, W1_F16 = false, B1_F16 = false, W2_F16 = false, GRAD_F16 = false),
                sp!(P_MODE = 2, H_WIDE = true, W1_F16 = false, B1_F16 = false, W2_F16 = true, GRAD_F16 = true, f16),
            ],
            ["sparse_geo_bias_bwd_params_reduce"] => [
                sp!(NEED_W1 = true, NEED_B1 = true, NEED_W2 = true, W1_F16 = false, B1_F16 = false, W2_F16 = false),
                sp!(NEED_W1 = false, NEED_B1 = false, NEED_W2 = true, W1_F16 = false, B1_F16 = false, W2_F16 = true, f16),
            ],
            ["fdr_film_silu_fwd"] => [sp!(VEC4 = true, H_F16 = true, G_F16 = false, B_F16 = false, f16), sp!(VEC4 = false, H_F16 = false, G_F16 = false, B_F16 = false)],
            ["fdr_film_silu_bwd_dx_part"] => [
                sp!(VEC4 = true, H_F16 = true, DY_F16 = true, G_F16 = false, B_F16 = false, NEED_DH = true, NEED_PARAM = true, f16, sg),
                sp!(VEC4 = false, H_F16 = false, DY_F16 = false, G_F16 = false, B_F16 = false, NEED_DH = true, NEED_PARAM = false),
            ],
            ["fdr_film_silu_bwd_reduce"] => [
                sp!(G_F16 = false, B_F16 = false, NEED_DG = true, NEED_DB = true, sg),
                sp!(G_F16 = true, B_F16 = false, NEED_DG = true, NEED_DB = false, f16),
            ],
            ["conv1x1_sites_add"] => [sp!(PACKED_HALF = false, BASE_MODE = 1, HAS_BIAS = true, f16), sp!(PACKED_HALF = true, BASE_MODE = 2, HAS_BIAS = false)],
            ["ws_repconv_fold_fwd", "ws_repconv_fold_bwd"] => [sp!(HAS_GAMMA_ID = true, f16), sp!(HAS_GAMMA_ID = false)],
            ["cwd_fwd"] => [sp!(S_F16 = true, T_F16 = true, VEC4 = true, CACHE_N = 4, f16, sg)],
            ["cwd_bwd"] => [sp!(S_F16 = false, T_F16 = true, VEC4 = false, CACHE_N = 0, f16, nosg)],
            ["vfm_fwd"] => [sp!(P_F16 = true, T_F16 = false, M_F16 = false, VEC4 = true, f16, sg)],
            ["vfm_bwd"] => [sp!(P_F16 = true, T_F16 = true, M_F16 = false, VEC4 = true, f16)],
        );

        check_cases!(false;
            ["conv_halo_silu", "conv_halo_silu_res"] => [sp!(), sp!(MODE = false), sp!(MODE = 6)],
            ["conv_halo_up2x"] => [sp!(), sp!(HAS_BIAS = 1)],
            ["conv_split_finish"] => [sp!(S = u32::MAX), sp!(S = 9), sp!(S = 4, HAS_RESIDUAL = true)],
            ["conv_split_finish_res"] => [sp!(S = 9, HAS_RESIDUAL = true), sp!(S = 4)],
            ["conv_up2x_split_finish"] => [sp!(S = 9)],
            ["gemm_thin"] => [
                sp!(ROWS = 0, WARPS = 2, ACT = 0, IN_F16 = false, OUT_F16 = false),
                sp!(ROWS = 3, WARPS = 2, ACT = 0, IN_F16 = false, OUT_F16 = false),
                sp!(ROWS = 1, WARPS = 4, ACT = 0, IN_F16 = false, OUT_F16 = false),
                sp!(ROWS = 1, WARPS = 2, BIAS_KIND = 3, ACT = 0, IN_F16 = false, OUT_F16 = false),
                sp!(ROWS = 1, WARPS = 2, BIAS_KIND = true, ACT = 0, IN_F16 = false, OUT_F16 = false),
                sp!(ROWS = 1, WARPS = 2, IN_F16 = false, OUT_F16 = false),
                sp!(ROWS = 1, WARPS = 2, ACT = true, IN_F16 = false, OUT_F16 = false),
                sp!(ROWS = 1, WARPS = 2, ACT = 0, IN_F16 = false, OUT_F16 = true),
                sp!(ROWS = 1, WARPS = 2, ACT = 0, IN_F16 = true, OUT_F16 = false),
            ],
            ["gemm_split_finish"] => [
                sp!(S = 1, VEC = true, ACT = 0, OUT_F16 = false),
                sp!(S = 9, VEC = true, ACT = 0, OUT_F16 = false),
                sp!(S = 4, VEC = true, OUT_F16 = false),
                sp!(S = 4, VEC = true, ACT = true, OUT_F16 = false),
                sp!(S = 4, VEC = true, ACT = 0, HAS_RESIDUAL = true, OUT_F16 = false),
                sp!(S = 4, VEC = true, BIAS_KIND = 3, ACT = 0, OUT_F16 = false),
                sp!(S = 4, VEC = true, ACT = 0, OUT_F16 = true),
                sp!(S = 4, VEC = true, ACT = 0, OUT_F16 = false, sg),
            ],
            ["gemm_split_finish_res"] => [
                sp!(S = 4, VEC = true, ACT = 0, OUT_F16 = false),
                sp!(S = 9, VEC = true, ACT = 0, HAS_RESIDUAL = true, OUT_F16 = false),
                sp!(S = 4, VEC = true, HAS_RESIDUAL = true, OUT_F16 = false),
                sp!(S = 4, VEC = true, ACT = 0, HAS_RESIDUAL = true, OUT_F16 = false, sg),
            ],
            ["gemm"] => [
                sp!(base g64(), HAS_RESIDUAL = true), sp!(base g64(), UP2X = true, CONV_MODE = 0),
                sp!(base g64(), UP2X = true, CONV_MODE = 1, VEC_C = true), sp!(BM = 65536), sp!(TM = 0),
                sp!(base g64(), WG_RUN = 0),
            ],
            ["gemm_res"] => [sp!(BM = 65536, HAS_RESIDUAL = true), g64(), sp!(base g64(), HAS_RESIDUAL = true, SPLIT = true)],
            ["gemm_sites"] => [sp!(BM = 65536)],
            ["gemm_cat"] => [sp!(base g64(), CAT = 5)],
            ["coop_gemm"] => [
                sp!(base cg(64, 64), HAS_RESIDUAL = true), sp!(base cg(64, 64), UP2X = true, CONV_MODE = 0),
                sp!(base cg(64, 64), UP2X = true, CONV_MODE = 1, VEC_C = true), sp!(BK = 65536),
                sp!(base cg(32, 32), CONV_MODE = 1, DX_DIRECT_W = true, KH = 3, KW = 3),
                sp!(base c32_dx(), PHASE = true), sp!(base c32_dx(), TRANS_A = true), sp!(base c32_dx(), VEC_A = true),
                sp!(base cg(32, 32), CONV_MODE = 2, DX_DIRECT_W = true, KH = 0, KW = 3),
                sp!(base cg(32, 32), CONV_MODE = 2, DX_DIRECT_W = true, KH = 3),
                sp!(base cg(32, 32), CONV_MODE = 2, DX_DIRECT_W = 1, KH = 3, KW = 3),
                sp!(base cg(32, 32), DOUBLE_BUF = 1), sp!(base cg(32, 32), FAST_DIV9 = 1),
            ],
            ["coop_gemm_res"] => [sp!(BK = 65536, HAS_RESIDUAL = true), cg(64, 64)],
            ["coop_gemm_cat"] => [sp!(base cg(32, 32), CONV_MODE = 1, CAT = 1)],
            ["coop_gemm_sites"] => [sp!(BK = 65536)],
            ["max_pool2d"] => [
                sp!(TILED = true, KH = 8, KW = 5), sp!(TILED = true, KH = 1, KW = 3), sp!(TILED = true, KH = i(5), KW = 5),
                sp!(PLANE_VEC4 = true, PLANE_CAP = 256, KH = 4, KW = 5), sp!(PLANE_VEC4 = true, PLANE_CAP = 1024, KH = 5, KW = 5),
                sp!(PLANE_VEC4 = true, KH = 5, KW = 5), sp!(TILED_VEC4 = true, KH = 2, KW = 5),
            ],
            ["sppf_maxpool3"] => [sp!(), sp!(MODE = 3), sp!(MODE = 0, PLANE_CAP = 128), sp!(MODE = 1, PLANE_CAP = 4096)],
            ["pool"] => [sp!(TILED = true, MODE = 0, KH = 5, KW = 5), sp!(TILED = true, MODE = 2, KH = 5, KW = 5), sp!(PLANE_VEC4 = true, PLANE_CAP = 256, MODE = 0, KH = 5, KW = 5)],
            ["pool_idx"] => [
                sp!(MODE = 0, TILED = true, KH = 8, KW = 5), sp!(MODE = 1, TILED = true, KH = 5, KW = 5),
                sp!(MODE = 0, TILED = true, KH = i(5), KW = 5), sp!(MODE = 0, PLANE_VEC4 = true, PLANE_CAP = 128, KH = 5, KW = 5),
                sp!(MODE = 1, TILED_VEC4 = true, KH = 5, KW = 5),
            ],
            ["pool_bw_idx"] => [
                sp!(MODE = 0, TILED = true, KH = 3, KW = 3), sp!(MODE = 2, TILED = true, KH = 3, KW = 3),
                sp!(MODE = 0, PLANE_VEC4 = true, PLANE_CAP = 256, KH = 5, KW = 5), sp!(MODE = 1, TILED_VEC4 = true, KH = 6, KW = 5),
            ],
            ["conv2d_depthwise"] => [
                sp!(KH = 65536, KW = 65536), sp!(KH = 3, KW = 3, SW = 65536), sp!(KH = 3, KW = 0),
                sp!(KH = 8, KW = 3, SH = 1, SW = 1, TILED = true), sp!(KH = 3, KW = 3, SH = 2, SW = 1, TILED = true),
                sp!(KH = 1, KW = 3, SH = 1, SW = 1, TILED = true),
            ],
            ["conv2d_depthwise_grad"] => [
                sp!(KH = 8, KW = 8, MODE = 1), sp!(KH = 8, KW = 8, MODE = 0, VX4 = true), sp!(KH = 0, KW = 3, MODE = 0, VX4 = true),
                sp!(KH = 8, KW = 3, SH = 1, SW = 1, MODE = 0, TILED = true), sp!(KH = 3, KW = 3, SH = 1, SW = 1, MODE = 0, S2 = true),
            ],
            ["bn_fused_fwd"] => [sp!(REGS = 16), sp!(REGS = 4, WG = 128)],
            ["bn_fused_bwd"] => [sp!(REGS = 2), sp!(REGS = 8, WG = 512)],
            ["move_vec4"] => [sp!(MODE = 2), sp!(RANK = 9)],
            ["strided_transpose"] => [sp!(EB = 1), sp!(EB = 2)],
            ["gather_last_shared"] => [sp!(VEC4 = 1), sp!(VEC4 = true, f16), sp!(VEC4 = true, sg)],
            ["gather_last_shared_bwd_mark"] => [
                sp!(DIRECT = 1),
                sp!(DIRECT = true, f16),
                sp!(DIRECT = false, sg),
            ],
            ["gather_last_shared_bwd_accum"] => [
                sp!(DIRECT = 1, C4 = false),
                sp!(DIRECT = false, C4 = 1),
                sp!(DIRECT = false, C4 = true),
                sp!(DIRECT = true, C4 = true, f16),
                sp!(DIRECT = false, C4 = false, sg),
            ],
            ["det_dfl_stats"] => [sp!(), sp!(R = 16), sp!(R = 0, MOMENTS = true, ENT = true), sp!(R = 33, MOMENTS = true, ENT = true)],
            ["detect", "sites_decode", "sites_decode_iou"] => [sp!(), sp!(R = 33), sp!(R = 16, STATS_MASK = 4)],
            ["detect"] => [sp!(R = 16, STATS_MASK = true)],
            ["det_candidates_iou", "det_aux_reduce", "cwd_combine", "vfm_combine"] => [sp!(f16)],
            ["det_iou_fwd"] => [sp!(), sp!(R = 1, K = 10), sp!(R = 33, K = 10), sp!(R = 16, K = 0), sp!(R = 16, K = 65), sp!(R = 16, K = 10, IOU_F16 = true)],
            ["det_iou_bwd"] => [sp!(R = 16, K = 10, f16), sp!(R = 16, K = 10, sg), sp!(R = 16, K = 10, IOU_F16 = 1)],
            ["det_golsd_fwd"] => [sp!(), sp!(R = 1, K = 10), sp!(R = 33, K = 10), sp!(R = 16, K = 0), sp!(R = 16, K = 65), sp!(R = 16, K = 10, EARLY_F16 = true)],
            ["det_golsd_bwd"] => [sp!(R = 16, K = 10, f16), sp!(R = 16, K = 10, sg), sp!(R = 16, K = 10, FINAL_F16 = 1)],
            ["muon_gemm"] => [
                sp!(MODE = 3), sp!(base mu(0, 32, 4, 32), S8 = true), sp!(base mu(1, 32, 4, 32), S4 = true, S8 = true),
                sp!(base mu(2, 64, 4, 16), DIAG_BIAS = true), sp!(MODE = 0, BM = 64, BN = 128, TM = 4, TN = 8),
                mu(1, 64, 4, 16), sp!(MODE = 2, BM = 32, BN = 32, TM = 8, TN = 8),
            ],
            ["muon_apply"] => [sp!(J = 2, PER_LR = 1)],
            ["muon_dw_lmo_norm"] => [sp!(J = 2, NESTEROV = true, CAUTIOUS = 1)],
            ["muon_dw_lmo_caut"] => [sp!(J = 2, NESTEROV = 1)],
            ["optim_cautious_count"] => [sp!(J = 2, NS = 2)],
            ["optim_cautious_apply"] => [sp!(J = 2, NS = 1, CAUTIOUS_WD = 1)],
            ["arg_reduce_rows", "reduce_var_rows"] => [sp!(MODE = 3)],
            ["topk_radix"] => [
                sp!(),
                sp!(SORT_CAP = 512),
                sp!(LARGEST = true, SORT_CAP = 256),
                sp!(LARGEST = true, SORT_CAP = true),
                sp!(LARGEST = true, SORT_CAP = i(512)),
                sp!(LARGEST = true, SORT_CAP = 512, f16),
            ],
            ["topk_merge"] => [
                sp!(),
                sp!(SORT_CAP = 512),
                sp!(LARGEST = true, SORT_CAP = 0),
                sp!(LARGEST = true, SORT_CAP = true),
                sp!(LARGEST = true, SORT_CAP = i(512)),
                sp!(LARGEST = true, SORT_CAP = 512, f16),
            ],
            ["topk_split"] => [sp!(), sp!(LARGEST = 1), sp!(LARGEST = true, f16)],
            ["topk_bitonic_init"] => [sp!(), sp!(LARGEST = 1), sp!(LARGEST = true, sg)],
            ["topk_bitonic_local"] => [sp!(MERGE = 1), sp!(MERGE = true, f16)],
            ["topk_bitonic_step", "topk_finish"] => [sp!(sg), sp!(f16)],
            ["ew1", "scatter_vec4"] => [sp!(RANK = 9)],
            ["move"] => [sp!(EB = 0)],
            ["scatter"] => [sp!(RANK = 65536)],
            ["tal_topk"] => [sp!(K = 65), sp!(K = 10, WG = 64, HAS_STAL = 1)],
            ["tal_targets"] => [sp!(K = 0), sp!(K = 10, K2 = 65536), sp!(K = 10, HAS_WEIGHTS = 1), sp!(K = 10, HAS_STAL = 1), sp!(K = 10, K2 = 0, HAS_STAL = true, HAS_WEIGHTS = true)],
            ["tal_stal_rescue"] => [sp!(K = 0), sp!(K = 65), sp!(K = 10, HAS_WEIGHTS = 1)],
            ["det_box"] => [sp!(R = 33), sp!(R = 1, K = 10), sp!(R = 16, K = 0), sp!(R = 16, K = 65), sp!(R = 16, K = 10, MODE = 2), sp!(R = 16, K = 10, BOX_KIND = 3), sp!(R = 16, K = 10, HAS_OT = 1), sp!(R = 2, K = 10, HAS_OT = true)],
            ["norm_fwd", "norm_adaln_fwd"] => [
                sp!(WARP_ROW = true, CACHE = true, nosg),
                sp!(WARP_ROW = true, CACHE = false, sg),
                sp!(WARP_ROW = 1, CACHE = true, sg),
            ],
            ["norm_res_fwd"] => [
                sp!(),
                sp!(ADALN = true, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true),
                sp!(ADALN = 1, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true),
                sp!(ADALN = true, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, WARP_ROW = true, nosg),
                sp!(ADALN = true, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = false, WARP_ROW = true, sg),
                sp!(ADALN = true, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, X_F16 = true),
                sp!(ADALN = true, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, f16),
            ],
            ["norm_res_train_fwd"] => [
                sp!(ADALN = false, WRITE_X = false, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true),
                sp!(ADALN = false, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, WARP_ROW = true, nosg),
            ],
            ["gated_res_add"] => [
                sp!(),
                sp!(NCHW = true, HAS_DB = true, HAS_GATE = true),
                sp!(NCHW = 1, HAS_DB = true, HAS_GATE = true, VEC4 = true),
                sp!(NCHW = false, HAS_DB = true, HAS_GATE = true, VEC4 = true, X_F16 = true),
                sp!(NCHW = false, HAS_DB = true, HAS_GATE = true, VEC4 = true, f16),
                sp!(NCHW = false, HAS_DB = true, HAS_GATE = true, VEC4 = true, sg),
            ],
            ["gated_res_bwd_dd"] => [
                sp!(),
                sp!(HAS_GATE = true, VEC4 = true, sg),
                sp!(HAS_GATE = true, VEC4 = true, G_F16 = true),
                sp!(HAS_GATE = true, VEC4 = true, f16),
            ],
            ["gated_res_bwd"] => [
                sp!(),
                sp!(NEED_DD = true, NEED_DB = false, NEED_GATE = false, HAS_DB = false, HAS_GATE = false, VEC4 = true),
                sp!(NEED_DD = true, NEED_DB = true, NEED_GATE = true, HAS_DB = true, HAS_GATE = true, VEC4 = true, sg),
                sp!(NEED_DD = true, NEED_DB = true, NEED_GATE = true, HAS_DB = true, HAS_GATE = true, VEC4 = true, D_F16 = true),
                sp!(NEED_DD = true, NEED_DB = true, NEED_GATE = true, HAS_DB = true, HAS_GATE = true, VEC4 = true, f16),
            ],
            ["split_col_sum_finish"] => [
                sp!(),
                sp!(MODE = 0, VEC4 = true),
                sp!(MODE = 4, VEC4 = true),
                sp!(MODE = 1, VEC4 = true, f16),
                sp!(MODE = 1, VEC4 = true, sg),
            ],
            ["norm_res_bwd_dx"] => [
                sp!(),
                sp!(HAS_W = true, VEC4 = true, CACHE = true, WARP_ROW = true, nosg),
                sp!(HAS_W = true, VEC4 = true, CACHE = false, WARP_ROW = true, sg),
                sp!(HAS_W = true, VEC4 = true, CACHE = true, G_F16 = true),
                sp!(HAS_W = true, VEC4 = true, CACHE = true, f16),
            ],
            ["norm_res_bwd_dwb"] => [
                sp!(),
                sp!(MODE = 0, VEC4 = true),
                sp!(MODE = 4, VEC4 = true),
                sp!(MODE = 3, VEC4 = true, sg),
                sp!(MODE = 3, VEC4 = true, G_F16 = true),
                sp!(MODE = 3, VEC4 = true, f16),
            ],
            ["vit_qkv_split"] => [sp!(), sp!(WINDOWED = true), sp!(WINDOWED = false, VEC4 = true, sg)],
            ["vit_qkv_pack_bwd"] => [
                sp!(),
                sp!(WINDOWED = false, HAS_DQ = false, HAS_DK = false, HAS_DV = false, VEC4 = true),
                sp!(WINDOWED = false, HAS_DQ = true, HAS_DK = false, HAS_DV = false, VEC4 = true, sg),
            ],
            ["vit_win_unpart_fwd"] => [sp!(), sp!(VEC4 = true, sg)],
            ["vit_win_unpart_bwd"] => [
                sp!(),
                sp!(VEC4 = true, sg),
                sp!(VEC4 = true, G_F16 = true),
                sp!(VEC4 = true, f16),
            ],
            ["philox_rng", "norm_bwd_param", "gn_bwd_param"] => [sp!(), sp!(MODE = true), sp!(MODE = 2)],
            ["norm_adaln_bwd_ac1"] => [sp!(), sp!(MODE = 2)],
            ["norm_adaln_bwd_mod", "norm_adaln_bwd_wb", "swiglu_bwd"] => [sp!(MODE = 0), sp!(MODE = 4)],
            ["gn_fwd", "gn_apply_split"] => [sp!(ACT = 3)],
            ["gn_film_fwd", "gn_film_apply_split", "gn_film_bwd_dx_part", "gn_film_bwd_dx_apply"] => [sp!(), sp!(ACT = 3)],
            ["gn_act_bwd_dx"] => [sp!(ACT = 0)],
            ["gn_act_bwd_dwb"] => [sp!(ACT = 3)],
            ["gn_act_bwd_param"] => [sp!(ACT = 1, MODE = 2)],
            ["gn_film_bwd_nc"] => [sp!(ACT = 1, MASK = 0), sp!(ACT = 1, MASK = 16)],
            ["gn_film_bwd_reduce_c"] => [sp!(MODE = 0)],
            ["gn_film_bwd_reduce_nc"] => [sp!(MODE = 4)],
            ["gn_act_bwd_dx_part", "gn_act_bwd_dx_apply"] => [sp!(), sp!(ACT = 0), sp!(ACT = 3)],
            ["adagn_act"] => [sp!(), sp!(ACT = 3), sp!(CACHE = false, ACT = 0, sg)],
            ["qk_rmsnorm_rope2d"] => [sp!(), sp!(GRP = 0), sp!(GRP = 12)],
            ["channel_scale_f32_gate"] => [sp!(PACKED_HALF = true, VEC4 = true), sp!(PACKED_HALF = true, f16)],
            ["fdr_summary"] => [sp!(), sp!(R = 1), sp!(R = 33), sp!(IN_PACKED_HALF = true, IN_F16 = true, R = 16, f16), sp!(IN_F16 = true, OUT_F16 = false, R = 16)],
            ["fdr_summary_bwd"] => [sp!(), sp!(R = 1), sp!(R = 33), sp!(IN_F16 = true, GRAD_F16 = false, R = 16), sp!(IN_F16 = false, GRAD_F16 = false, R = 16, f16), sp!(IN_F16 = false, GRAD_F16 = false, R = 16, sg)],
            ["fdr_edge_sample_fwd"] => [sp!(FEAT_F16 = true, OFF_F16 = false), sp!(FEAT_F16 = false, OFF_F16 = false, f16), sp!(FEAT_F16 = false, OFF_F16 = false, sg)],
            ["fdr_edge_sample_bwd"] => [
                sp!(NEED_FEAT = false, NEED_OFF = false),
                sp!(NEED_FEAT = true, NEED_OFF = true, sg),
                sp!(NEED_FEAT = true, NEED_OFF = true, FEAT_F16 = true),
                sp!(NEED_FEAT = true, NEED_OFF = true, f16),
            ],
            ["bilinear_pts_fwd"] => [sp!(FEAT_F16 = true), sp!(FEAT_F16 = false, f16), sp!(FEAT_F16 = false, sg)],
            ["bilinear_pts_bwd_coords"] => [
                sp!(NEED_PX = false, NEED_PY = false),
                sp!(NEED_PX = true, NEED_PY = true, sg),
                sp!(NEED_PX = true, NEED_PY = true, FEAT_F16 = true),
                sp!(NEED_PX = true, NEED_PY = true, f16),
            ],
            ["bilinear_pts_bwd_mark"] => [sp!(DIRECT = 1), sp!(DIRECT = true, f16), sp!(DIRECT = false, sg)],
            ["bilinear_pts_bwd_accum"] => [
                sp!(DIRECT = 1, C4 = false),
                sp!(DIRECT = false, C4 = true),
                sp!(DIRECT = true, C4 = true, sg),
                sp!(DIRECT = true, C4 = false, GRAD_F16 = true),
                sp!(DIRECT = true, C4 = false, f16),
            ],
            ["sparse_geo_bias_fwd"] => [
                sp!(),
                sp!(P_MODE = 3),
                sp!(P_MODE = 0, sg),
                sp!(P_MODE = 0, W1_F16 = true),
                sp!(P_MODE = 0, f16),
            ],
            ["sparse_geo_bias_bwd_boxes"] => [
                sp!(),
                sp!(P_MODE = 3),
                sp!(P_MODE = 1, sg),
                sp!(P_MODE = 1, GRAD_F16 = true),
                sp!(P_MODE = 1, f16),
            ],
            ["sparse_geo_bias_bwd_params_part"] => [
                sp!(),
                sp!(P_MODE = 3, H_WIDE = false),
                sp!(P_MODE = 0, H_WIDE = 1),
                sp!(P_MODE = 0, H_WIDE = false, sg),
                sp!(P_MODE = 0, H_WIDE = false, W2_F16 = true),
                sp!(P_MODE = 0, H_WIDE = false, f16),
            ],
            ["sparse_geo_bias_bwd_params_reduce"] => [
                sp!(NEED_W1 = false, NEED_B1 = false, NEED_W2 = false),
                sp!(NEED_W1 = true, NEED_B1 = false, NEED_W2 = false, sg),
                sp!(NEED_W1 = true, NEED_B1 = false, NEED_W2 = false, W1_F16 = true),
                sp!(NEED_W1 = true, NEED_B1 = false, NEED_W2 = false, f16),
                sp!(NEED_W1 = false, NEED_B1 = false, NEED_W2 = true, W1_F16 = true, f16),
                sp!(NEED_W1 = true, NEED_B1 = false, NEED_W2 = false, B1_F16 = true, f16),
                sp!(NEED_W1 = true, NEED_B1 = false, NEED_W2 = false, W2_F16 = true, f16),
                sp!(NEED_W1 = 1, NEED_B1 = true, NEED_W2 = false),
            ],
            ["fdr_film_silu_fwd"] => [sp!(VEC4 = true, H_F16 = true), sp!(VEC4 = true, f16), sp!(VEC4 = true, sg), sp!(VEC4 = 1)],
            ["fdr_film_silu_bwd_dx_part"] => [sp!(NEED_DH = false, NEED_PARAM = false), sp!(NEED_DH = true, NEED_PARAM = false, sg), sp!(H_F16 = true, NEED_DH = true, NEED_PARAM = true), sp!(NEED_DH = true, NEED_PARAM = true, f16)],
            ["fdr_film_silu_bwd_reduce"] => [sp!(NEED_DG = false, NEED_DB = false), sp!(G_F16 = true, NEED_DG = true, NEED_DB = false), sp!(NEED_DG = true, NEED_DB = true, f16), sp!(NEED_DG = 1, NEED_DB = true)],
            ["conv1x1_sites_add"] => [sp!(), sp!(BASE_MODE = 3), sp!(PACKED_HALF = true, BASE_MODE = 1, f16)],
            ["ws_repconv_fold_fwd", "ws_repconv_fold_bwd"] => [sp!(HAS_GAMMA_ID = 1)],
            ["rgb8_hwc_to_chw_norm"] => [sp!(BIAS = 1), sp!(VEC4 = 1)],
            ["cwd_fwd"] => [sp!(CACHE_N = 3), sp!(S_F16 = true, T_F16 = false, CACHE_N = 1)],
            ["cwd_bwd"] => [sp!(CACHE_N = 8, f16, S_F16 = true)],
            ["vfm_fwd"] => [sp!(P_F16 = true, T_F16 = false, M_F16 = false)],
            ["vfm_bwd"] => [sp!(P_F16 = false, T_F16 = false, M_F16 = false, sg)],
        );
    }
}
