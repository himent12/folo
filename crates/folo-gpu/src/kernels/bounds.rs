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
    use super::layer_norm::{WARP_MAX_COLS, WARP_MAX_COLS_SHORT};
    let u = |n: &str, def: u32| spec.get_u32(n, def) as usize;
    let opt_bools = |ks: &[&str]| ks.iter().all(|k| matches!(spec.get(k), None | Some(SpecVal::Bool(_))));
    let req_bools = |ks: &[&str]| ks.iter().all(|k| matches!(spec.get(k), Some(SpecVal::Bool(_))));
    let u32_in =
        |k: &str, lo: u32, hi: u32| matches!(spec.get(k), Some(SpecVal::U32(v)) if (lo..=hi).contains(&v));
    let opt_u32_in = |k: &str, lo: u32, hi: u32| spec.get(k).is_none() || u32_in(k, lo, hi);
    let f16_match = |ks: &[&str]| opt_bools(ks) && spec.is_f16() == ks.iter().any(|k| spec.get_bool(k));
    // `half`: the normalized values are F16. `f32_cols`: the most units per lane when they are not.
    let warp_rows = |half: bool, f32_cols: usize| {
        let warp = spec.get_bool("WARP_ROW");
        let max_cols = if half { WARP_MAX_COLS } else { f32_cols };
        opt_bools(&["WARP_ROW", "F16_ROW"])
            && if warp {
                spec.is_subgroups() && spec.get_bool("CACHE") && u32_in("COLS", 1, max_cols as u32)
            } else {
                spec.get("COLS").is_none()
            }
            && (!spec.get_bool("F16_ROW") || (warp && half))
    };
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
        "tal_decode" => {
            u32_in("R", 2, MAX_REG_MAX as u32)
                && opt_bools(&["VEC4"])
                && f16_match(&["BOX_F16"])
                && !spec.is_subgroups()
        }
        "tal_topk" => {
            (1..=MAX_TOPK).contains(&u("K", 0))
                && [1, 2, 4, 8, 16, 32, 64, 128].contains(&u("WG", 0))
                && opt_bools(&["HAS_STAL"])
                && f16_match(&["CLS_F16"])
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
                && f16_match(&["BOX_F16"])
                && !(spec.get_bool("HAS_OT") && u("R", 0) <= 2)
        }
        "det_bce_fwd" | "det_bce_fwd_cw" | "det_bce_bwd" | "det_bce_bwd_cw" => {
            opt_u32_in("KIND", 0, 2)
                && opt_bools(&["FOCAL", "VEC4"])
                && f16_match(&["CLS_F16"])
                && (name.starts_with("det_bce_fwd") || !spec.is_subgroups())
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
        "optim_many_hetero"
        | "ema_update_many"
        | "unscale_check_and_norm_many"
        | "norm_scaled_part"
        | "norm_scaled_clip" => super::optim::precompilable(name, spec),
        "norm_fwd" if spec.get_bool("RMS") => warp_rows(spec.is_f16(), WARP_MAX_COLS_SHORT),
        "norm_fwd" | "norm_adaln_fwd" => warp_rows(spec.is_f16(), WARP_MAX_COLS),
        "norm_res_fwd" | "norm_res_train_fwd" => {
            req_bools(&["ADALN", "WRITE_X", "HAS_DB", "HAS_GATE", "HAS_SC", "HAS_SH", "VEC4", "CACHE"])
                && (name == "norm_res_fwd" || spec.get_bool("WRITE_X"))
                && warp_rows(spec.get_bool("X_F16"), WARP_MAX_COLS_SHORT)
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
        "norm_bwd_one_pass" => {
            u32_in("COLS", 1, super::layer_norm::ONE_PASS_MAX_COLS as u32)
                && req_bools(&["RMS", "PAIRS", "HAS_W", "VEC4"])
                && !(spec.get_bool("RMS") && spec.get_bool("PAIRS"))
                && spec.is_subgroups()
                && f16_match(&["X_F16", "G_F16", "W_F16"])
        }
        "norm_planes_fwd" | "norm_planes_bwd" => {
            let fwd = name == "norm_planes_fwd";
            // The shader of the forward declares `WARPS` itself.
            u32_in("COLS", 1, super::layer_norm::PLANES_MAX_COLS as u32)
                && spec.get("WARPS").is_none()
                && req_bools(if fwd { &["HAS_W", "HAS_B", "STATS"] } else { &["HAS_W"] })
                && spec.get_bool("X_F16")
                && spec.is_subgroups()
                && f16_match(if fwd {
                    &["X_F16", "Y_F16", "W_F16", "B_F16"]
                } else {
                    &["X_F16", "G_F16", "W_F16"]
                })
        }
        "vit_qkv_split" => req_bools(&["WINDOWED", "VEC4"]) && !spec.is_subgroups(),
        "vit_qkv_split_bias" => {
            req_bools(&["WINDOWED", "VEC4"]) && !spec.is_subgroups() && f16_match(&["T_F16", "B_F16"])
        }
        "vit_qkv_pack_bias_bwd" => {
            req_bools(&["WINDOWED", "VEC4"]) && !spec.is_subgroups() && f16_match(&["G_F16", "T_F16"])
        }
        "vit_qkv_pack_bwd" => {
            req_bools(&["WINDOWED", "HAS_DQ", "HAS_DK", "HAS_DV", "VEC4"])
                && (spec.get_bool("HAS_DQ") || spec.get_bool("HAS_DK") || spec.get_bool("HAS_DV"))
                && !spec.is_subgroups()
        }
        "vit_win_unpart_fwd" => req_bools(&["VEC4"]) && !spec.is_subgroups(),
        "vit_win_unpart_bwd" => {
            req_bools(&["VEC4"]) && !spec.is_subgroups() && f16_match(&["G_F16", "OUT_F16"])
        }
        _ if name.starts_with("flash_attn_") => super::flash_attn::flash_attn_fits(name, spec),
        "bias_act_fwd" => {
            u32_in("ACT", 0, 1)
                && req_bools(&["HAS_BIAS", "VEC4"])
                && !spec.is_subgroups()
                && (!spec.get_bool("B_F16") || spec.get_bool("HAS_BIAS"))
                && f16_match(&["X_F16", "B_F16", "Y_F16"])
        }
        "bias_act_bwd_dx" => {
            u32_in("ACT", 0, 1)
                && req_bools(&["HAS_BIAS", "VEC4"])
                && !spec.is_subgroups()
                && (!spec.get_bool("B_F16") || spec.get_bool("HAS_BIAS"))
                && f16_match(&["G_F16", "X_F16", "B_F16"])
        }
        "bias_act_bwd" => {
            u32_in("ACT", 0, 1)
                && req_bools(&["NEED_DX", "VEC4"])
                && !spec.is_subgroups()
                && f16_match(&["G_F16", "X_F16", "B_F16"])
        }
        "softmax_bias_mask_fwd" => {
            req_bools(&["HAS_MASK", "VEC4", "CACHE"])
                && opt_bools(&["WARP_ROW"])
                && !(spec.get_bool("WARP_ROW") && (!spec.is_subgroups() || !spec.get_bool("CACHE")))
                && !spec.is_f16()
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
        "channel_scale_f32_gate_bwd" => req_bools(&["VEC4", "NEED_DX"]),
        "fdr_summary" => {
            let (in_f16, out_f16) = (spec.get_bool("IN_F16"), spec.get_bool("OUT_F16"));
            fdr_r_ok()
                && !(spec.get_bool("IN_PACKED_HALF") && (in_f16 || out_f16 || spec.is_f16()))
                && (spec.is_f16() == (in_f16 || out_f16))
        }
        "fdr_summary_bwd" => fdr_r_ok() && !spec.is_subgroups() && f16_match(&["IN_F16", "GRAD_F16"]),
        "fdr_edge_sample_fwd" => !spec.is_subgroups() && f16_match(&["FEAT_F16", "OFF_F16"]),
        "fdr_edge_sample_bwd" => !spec.is_subgroups() && f16_match(&["FEAT_F16", "OFF_F16", "GRAD_F16"]),
        "fdr_edge_summary_fwd" | "fdr_edge_summary_bwd" => {
            fdr_r_ok()
                && u32_in("CE", 1, super::vision::FDR_MAX_EDGE_CHANNELS as u32)
                // Only the forward can store the distances.
                && (spec.get("SAVE_OFF").is_none() || (name == "fdr_edge_summary_fwd" && opt_bools(&["SAVE_OFF"])))
                && !spec.is_subgroups()
                && f16_match(&["ACT_F16"])
        }
        "fdr_half_sum" => req_bools(&["VEC4"]) && spec.is_f16() && !spec.is_subgroups(),
        "fdr_edge_feat_bwd" => {
            matches!(spec.get("CC"), Some(SpecVal::U32(1 | 4 | 8 | 16)))
                && !spec.is_subgroups()
                && f16_match(&["FEAT_F16", "OFF_F16", "GRAD_F16"])
        }
        "fdr_dwfilm_pack" => !spec.is_subgroups() && f16_match(&["P_F16"]),
        "fdr_dwfilm_fwd" => {
            opt_bools(&["VEC4", "HAS_CTX"]) && !spec.is_subgroups() && f16_match(&["ACT_F16"])
        }
        "fdr_dwfilm_bwd" => opt_bools(&["VEC4", "HAS_CTX"]) && f16_match(&["ACT_F16"]),
        "fdr_dwfilm_reduce" => !spec.is_f16(),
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
        "sparse_cdn_decode_fwd"
        | "sparse_cdn_decode_bwd"
        | "sparse_cdn_box_fwd"
        | "sparse_cdn_box_bwd"
        | "sparse_cdn_cls_fwd"
        | "sparse_cdn_cls_bwd"
        | "sparse_cdn_reduce_sum" => super::vision::cdn_loss::precompilable(name, spec),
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
mod tests;
