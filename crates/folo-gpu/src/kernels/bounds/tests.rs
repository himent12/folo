use super::*;

macro_rules! sp {
    (@ $s:expr;) => { $s };
    (@ $s:expr; f16 $(, $($r:tt)*)?) => { sp!(@ $s.f16(true); $($($r)*)?) };
    (@ $s:expr; coop $(, $($r:tt)*)?) => { sp!(@ $s.coop(true); $($($r)*)?) };
    (@ $s:expr; sg $(, $($r:tt)*)?) => { sp!(@ $s.subgroups(true); $($($r)*)?) };
    (@ $s:expr; nosg $(, $($r:tt)*)?) => { sp!(@ $s.subgroups(false); $($($r)*)?) };
    (@ $s:expr; +$k:ident $(, $($r:tt)*)?) => { sp!(@ $s.set(stringify!($k), SpecVal::Bool(true)); $($($r)*)?) };
    (@ $s:expr; -$k:ident $(, $($r:tt)*)?) => { sp!(@ $s.set(stringify!($k), SpecVal::Bool(false)); $($($r)*)?) };
    (@ $s:expr; $k:ident = b($v:expr) $(, $($r:tt)*)?) => { sp!(@ $s.set(stringify!($k), SpecVal::Bool($v)); $($($r)*)?) };
    (@ $s:expr; $k:ident = i($v:expr) $(, $($r:tt)*)?) => { sp!(@ $s.set(stringify!($k), SpecVal::I32($v)); $($($r)*)?) };
    (@ $s:expr; $k:ident = $v:expr $(, $($r:tt)*)?) => { sp!(@ $s.set(stringify!($k), SpecVal::U32($v)); $($($r)*)?) };
    (base $b:expr $(, $($t:tt)*)?) => { sp!(@ $b; $($($t)*)?) };
    ($($t:tt)*) => { sp!(@ Spec::new(); $($t)*) };
}

macro_rules! check_cases {
    ($want:expr; $( [ $($name:literal),+ ] => [ $($spec:expr),+ $(,)? ] ),+ $(,)?) => {
        $(
            for name in [$($name),+] {
                for s in [$($spec),+] {
                    assert_eq!(precompilable(name, &s), $want, "{name} {}", s.describe());
                    if $want {
                        browser_accepts(name, &s);
                    }
                }
            }
        )+
    };
}

/// Holds most kernels to the browser rules on machines without a GPU. A few of the specs name only the constants
/// that a bound reads, so naga cannot parse their shaders and there is nothing to check.
#[track_caller]
fn browser_accepts(name: &str, spec: &Spec) {
    let def = crate::kernels::find_def(name, spec).expect("a registered kernel");
    let _ = crate::pipeline::check_browser(name, spec, &crate::pipeline::render(def, spec));
}

#[test]
fn call_site_constants_fit_and_others_do_not() {
    let g64 = || sp!(BM = 64, BN = 64, BK = 16, TM = 4, TN = 4);
    let cg = |m, n| sp!(BM = m, BN = n, BK = 32, WGM = 2, WGN = 2);
    let c32_dx = || sp!(base cg(32, 32), CONV_MODE = 2, +DX_DIRECT_W, KH = 3, KW = 3);
    let gn_base = || sp!(+HAS_W, +HAS_B, +VEC4, +HW_VEC4, sg);
    let gn_film = |act| sp!(base gn_base(), ACT = act, +HAS_FS, +HAS_FB);
    let mu = |m, b, t, d| sp!(MODE = m, BM = b, BN = b, TM = t, TN = t, DEPTH = d);
    let ln_v4 = || sp!(-RMS, +HAS_W, +HAS_B, +VEC4, +CACHE);
    let rms_c = || sp!(+RMS, +HAS_W, -HAS_B, +CACHE);
    let nr_all = || sp!(+ADALN, +WRITE_X, +HAS_DB, +HAS_GATE, +HAS_SC, +HAS_SH, +VEC4, +CACHE);
    let nr_af = || sp!(-ADALN, +WRITE_X, +HAS_DB, +HAS_GATE, +HAS_SC, +HAS_SH, +VEC4, +CACHE);
    let gr_on = || sp!(+HAS_DB, +HAS_GATE, +VEC4);
    let gr_bwd = || sp!(+NEED_DD, +NEED_DB, +NEED_GATE, +HAS_DB, +HAS_GATE, +VEC4);
    let gt1 = || sp!(ROWS = 1, WARPS = 2, ACT = 0, -IN_F16, -OUT_F16);
    let gsf4 = || sp!(S = 4, +VEC, ACT = 0, -OUT_F16);
    let fa_c =
        |hd, br, bc, ca, bn| sp!(HD = hd, BR = br, BC = bc, CAUSAL = b(ca), OUT_BNHD = b(bn), f16, coop, sg);
    let fa_s = |r, br, bc, f, ca, bn| {
        sp!(REGS = r, BR = br, BC = bc, X_F16 = b(f), CAUSAL = b(ca), OUT_BNHD = b(bn))
    };
    let cdn_cls = |ck, nm, qm, uq| sp!(CLS_KIND = ck, NEG_MODE = nm, QFL_MODE = qm, USES_QUALITY = b(uq));
    let sgb_f32 = |pm| sp!(P_MODE = pm, -W1_F16, -B1_F16, -W2_F16);
    let np_all = || sp!(+HAS_W, +HAS_B, +STATS, COLS = 1);
    let nbop = || sp!(-RMS, +PAIRS, +HAS_W, +VEC4);
    let ba_on = || sp!(ACT = 0, +HAS_BIAS, +VEC4);
    let fdr_es = || sp!(R = 16, CE = 8);

    check_cases!(true;
        ["conv2d_depthwise"] => [
            sp!(KH = 3, KW = 3, SW = 2, DH = 1, DW = 1),
            sp!(KH = 7, KW = 7, SH = 1, SW = 1, DH = 1, DW = 1, ROWS = 4, +VEC4), sp!(KH = 1, KW = 49, ROWS = 4),
            sp!(KH = 31, KW = 31, SW = 1, DH = 1, DW = 1),
        ],
        ["conv2d_depthwise_grad"] => [
            sp!(KH = 7, KW = 7, MODE = 1, ROWS = 4, +VEC4, sg), sp!(KH = 7, KW = 7, MODE = 1, sg),
            sp!(KH = 5, KW = 5, SH = 1, SW = 1, DH = 1, DW = 1, MODE = 0, ROWS = 4, +VEC4),
            sp!(KH = 3, KW = 3, SH = 2, SW = 2, DH = 1, DW = 1, MODE = 0, +S2, +VEC2_OUT), sp!(KH = 99, KW = 99, MODE = 0),
        ],
        ["norm_fwd"] => [
            sp!(base ln_v4(), sg), sp!(base ln_v4(), +WARP_ROW, COLS = 3, sg),
            sp!(base ln_v4(), +WARP_ROW, COLS = 8, f16, sg), sp!(base ln_v4(), +WARP_ROW, COLS = 8, sg),
            sp!(base rms_c(), +VEC4, +WARP_ROW, COLS = 6, sg), sp!(base rms_c(), -VEC4, +WARP_ROW, COLS = 8, f16, sg),
            sp!(base rms_c(), -VEC4, +WARP_ROW, COLS = 8, +F16_ROW, f16, sg),
            sp!(base ln_v4(), +W_F16, +B_F16, +WARP_ROW, COLS = 3, +F16_ROW, f16, sg),
        ],
        ["norm_bwd_dx"] => [sp!(+RMS, +HAS_W, +VEC4, +CACHE)],
        ["norm_bwd_dwb"] => [sp!(-RMS, +VEC4)],
        ["norm_bwd_param"] => [sp!(+RMS, -VEC4, MODE = 0)],
        ["norm_adaln_fwd"] => [
            sp!(-HAS_W, -HAS_B, +HAS_SC, +HAS_SH, +VEC4, +CACHE, +SC_F16, +SH_F16, f16, sg),
            sp!(-HAS_W, -HAS_B, +HAS_SC, +HAS_SH, +VEC4, +CACHE, +SC_F16, +SH_F16, +WARP_ROW, COLS = 3, +F16_ROW, f16, sg),
        ],
        ["norm_res_fwd"] => [
            sp!(base nr_all(), +WARP_ROW, COLS = 3, sg),
            sp!(base nr_all(), -WRITE_X, +WARP_ROW, COLS = 8, +F16_ROW, +X_F16, +Y_F16, f16, sg),
            sp!(base nr_all(), +WARP_ROW, COLS = 6, sg), sp!(base nr_af(), +D_F16, +Y_F16, f16, nosg),
        ],
        ["norm_res_train_fwd"] => [
            sp!(base nr_af(), +WARP_ROW, COLS = 3, +D_F16, +Y_F16, f16, sg),
            sp!(-ADALN, +WRITE_X, -HAS_DB, -HAS_GATE, -HAS_SC, -HAS_SH, -VEC4, -CACHE, nosg),
        ],
        ["gated_res_add"] => [
            sp!(-NCHW, -HAS_DB, +HAS_GATE, +VEC4), sp!(+NCHW, -HAS_DB, +HAS_GATE, +VEC4, +X_F16, +D_F16, +Y_F16, f16),
        ],
        ["gated_res_bwd_dd"] => [sp!(+HAS_GATE, +VEC4, +DD_F16, f16), sp!(-HAS_GATE, -VEC4)],
        ["gated_res_bwd"] => [
            sp!(base gr_bwd(), +D_F16, +DD_F16, f16), sp!(-NEED_DD, -NEED_DB, +NEED_GATE, -HAS_DB, -HAS_GATE, -VEC4),
        ],
        ["split_col_sum_finish"] => [sp!(MODE = 1, -VEC4), sp!(MODE = 3, +VEC4)],
        ["norm_res_bwd_dx"] => [sp!(+HAS_W, +VEC4, +CACHE, +WARP_ROW, +G_F16, f16, sg), sp!(-HAS_W, -VEC4, -CACHE, nosg)],
        ["norm_res_bwd_dwb"] => [sp!(MODE = 3, +VEC4, +G_F16, f16), sp!(MODE = 2, -VEC4)],
        ["norm_bwd_one_pass"] => [
            sp!(base nbop(), COLS = 3, +G_F16, f16, sg), sp!(+RMS, -PAIRS, -HAS_W, -VEC4, COLS = 8, sg),
        ],
        ["norm_planes_fwd"] => [
            sp!(base np_all(), +X_F16, +Y_F16, f16, sg), sp!(-HAS_W, -HAS_B, -STATS, COLS = 8, +X_F16, f16, sg),
        ],
        ["norm_planes_bwd"] => [sp!(+HAS_W, COLS = 1, +X_F16, +G_F16, f16, sg), sp!(-HAS_W, COLS = 8, +X_F16, f16, sg)],
        ["vit_qkv_split"] => [sp!(-WINDOWED, +VEC4, f16), sp!(+WINDOWED, -VEC4)],
        ["vit_qkv_pack_bias_bwd"] => [
            sp!(-WINDOWED, +VEC4, +G_F16, +T_F16, f16), sp!(+WINDOWED, +VEC4, +T_F16, f16), sp!(+WINDOWED, -VEC4),
        ],
        ["vit_qkv_split_bias"] => [sp!(+WINDOWED, +VEC4, +T_F16, f16), sp!(-WINDOWED, -VEC4)],
        ["vit_qkv_pack_bwd"] => [
            sp!(+WINDOWED, +HAS_DQ, +HAS_DK, +HAS_DV, +VEC4, f16), sp!(-WINDOWED, -HAS_DQ, +HAS_DK, -HAS_DV, -VEC4),
        ],
        ["vit_win_unpart_fwd"] => [sp!(+VEC4, f16), sp!(-VEC4)],
        ["vit_win_unpart_bwd"] => [
            sp!(+VEC4, -G_F16, +OUT_F16, f16), sp!(+VEC4, +G_F16, +OUT_F16, f16), sp!(-VEC4, -G_F16, -OUT_F16),
        ],
        ["bias_act_fwd"] => [
            sp!(base ba_on(), +X_F16, +Y_F16, f16), sp!(ACT = 1, -HAS_BIAS, -VEC4),
            sp!(ACT = 1, +HAS_BIAS, +VEC4, +X_F16, f16),
        ],
        ["bias_act_bwd_dx"] => [sp!(base ba_on(), +G_F16, +X_F16, f16), sp!(ACT = 1, -HAS_BIAS, -VEC4)],
        ["bias_act_bwd"] => [sp!(ACT = 0, +NEED_DX, +VEC4, +G_F16, +X_F16, f16), sp!(ACT = 1, -NEED_DX, -VEC4)],
        ["softmax_bias_mask_fwd"] => [
            sp!(-HAS_MASK, +VEC4, +CACHE, +WARP_ROW, sg), sp!(+HAS_MASK, -VEC4, +CACHE, nosg),
            sp!(+HAS_MASK, +VEC4, -CACHE, sg),
        ],
        ["norm_adaln_bwd_dx"] => [sp!(-HAS_W, +HAS_SC, +VEC4, +CACHE, +SC_F16, f16, sg)],
        ["norm_adaln_bwd_ac"] => [sp!(+VEC4, f16)],
        ["norm_adaln_bwd_ac1"] => [sp!(-VEC4, MODE = 1)],
        ["norm_adaln_bwd_mod"] => [sp!(MODE = 3, +HAS_W, +HAS_B, +VEC4)],
        ["norm_adaln_bwd_wb"] => [sp!(MODE = 3, +HAS_SC, +VEC4, +SC_F16, f16)],
        ["swiglu_fwd"] => [sp!(-STRIDED, +VEC4, f16), sp!(+STRIDED, -VEC4)],
        ["swiglu_bwd"] => [sp!(MODE = 3, +STRIDED, +VEC4, f16)],
        ["swiglu_split_fwd"] => [sp!(+VEC4, f16)],
        ["swiglu_split_bwd"] => [sp!(-VEC4)],
        ["gn_fwd"] => [sp!(base gn_base(), +CACHE, f16, +W_F16, +B_F16), sp!(base gn_base(), ACT = 1, +CACHE)],
        ["gn_bwd_dx"] => [sp!(+HAS_W, +VEC4, -HW_VEC4, -CACHE, f16, sg)],
        ["gn_bwd_dwb"] => [sp!(+VEC4, f16, sg)],
        ["gn_bwd_param"] => [sp!(-VEC4, MODE = 1, nosg)],
        ["gn_film_fwd"] => [sp!(base gn_film(2), +CACHE, f16)],
        ["gn_act_bwd_dx"] => [sp!(base gn_base(), ACT = 1, +CACHE)],
        ["gn_film_bwd_dx"] => [sp!(base gn_film(1), -CACHE, f16)],
        ["gn_act_bwd_dwb"] => [sp!(ACT = 2, +HAS_W, +HAS_B, +VEC4, sg)],
        ["gn_act_bwd_param"] => [sp!(ACT = 1, MODE = 0, +HAS_W, +HAS_B, -VEC4, nosg)],
        ["gn_film_bwd_nc"] => [sp!(ACT = 1, MASK = 15, +HAS_W, +HAS_B, +HAS_FS, +HAS_FB, +VEC4, f16, sg)],
        ["gn_film_bwd_reduce_c"] => [sp!(MODE = 3, sg)],
        ["gn_film_bwd_reduce_nc"] => [sp!(MODE = 1)],
        ["gn_stats_part"] => [sp!(+VEC4, f16, sg)],
        ["gn_apply_split"] => [sp!(base gn_base(), f16), sp!(base gn_base(), ACT = 2)],
        ["gn_film_apply_split"] => [sp!(base gn_film(1), f16)],
        ["gn_bwd_dx_part", "gn_bwd_dx_apply"] => [sp!(+HAS_W, +VEC4, +HW_VEC4, sg)],
        ["gn_act_bwd_dx_part"] => [sp!(base gn_base(), ACT = 1)],
        ["gn_act_bwd_dx_apply"] => [sp!(base gn_base(), ACT = 2)],
        ["gn_film_bwd_dx_part"] => [gn_film(0)],
        ["gn_film_bwd_dx_apply"] => [sp!(base gn_film(2), f16)],
        ["softmax_bwd_rows"] => [sp!(-LOG, +VEC4, +CACHE)],
        ["softmax_bwd_cols"] => [sp!(+LOG, +VEC4, f16)],
        ["bn_fused_fwd"] => [sp!(REGS = 0, WG = 512, +VEC4, sg), sp!(REGS = 4, WG = 512, +VEC4, sg)],
        ["bn_fused_bwd"] => [sp!(REGS = 0, WG = 512, +VEC4, +STRIDED, nosg), sp!(REGS = 8, WG = 256, +VEC4, nosg)],
        ["bn_band_fwd", "bn_band_bwd"] => [sp!(ACT = 1, +VEC4, f16, sg), sp!(ACT = 1, +VEC4, +STRIDED, nosg)],
        ["bn_band_stats"] => [sp!(+RUNNING, sg), sp!(-RUNNING, nosg)],
        ["bn_band_sums"] => [sp!(sg), sp!(nosg)],
        ["max_pool2d"] => [
            sp!(+S2_VEC4, f16), sp!(+TILED, KH = 5, KW = 5, f16), sp!(+PLANE_VEC4, PLANE_CAP = 256, KH = 5, KW = 5, f16),
            sp!(+PLANE_VEC4, PLANE_CAP = 512, KH = 5, KW = 5), sp!(+TILED_VEC4, KH = 3, KW = 7),
        ],
        ["sppf_maxpool3"] => [
            sp!(MODE = 0, PLANE_CAP = 100, f16), sp!(MODE = 0, PLANE_CAP = 512), sp!(MODE = 1, PLANE_CAP = 1024, f16),
            sp!(MODE = 2, f16),
        ],
        ["pool_idx"] => [
            sp!(MODE = 0, +TILED, KH = 5, KW = 5), sp!(MODE = 0, +PLANE_VEC4, PLANE_CAP = 256, KH = 5, KW = 5),
            sp!(MODE = 0, +PLANE_VEC4, PLANE_CAP = 512, KH = 5, KW = 5), sp!(MODE = 0, +TILED_VEC4, KH = 7, KW = 3),
        ],
        ["pool_bw_idx"] => [
            sp!(MODE = 1, +TILED, KH = 3, KW = 3), sp!(MODE = 1, +PLANE_VEC4, PLANE_CAP = 256, KH = 5, KW = 5),
            sp!(MODE = 1, +PLANE_VEC4, PLANE_CAP = 512, KH = 5, KW = 5), sp!(MODE = 1, +TILED_VEC4, KH = 3, KW = 5),
        ],
        ["letterbox"] => [sp!(-PREFILTER, +PACKED_SRC, +VEC4), sp!(-PREFILTER, -PACKED_SRC, -VEC4)],
        ["coop_gemm"] => [
            sp!(BM = 16, BN = 256, BK = 32, WGM = 1, WGN = 8),
            sp!(BM = 16, BN = 256, BK = 16, WGM = 1, WGN = 8, -DOUBLE_BUF),
            sp!(BM = 32, BN = 128, BK = 16, WGM = 1, WGN = 4, -DOUBLE_BUF),
            sp!(BM = 16, BN = 32, BK = 32, WGM = 1, WGN = 2, WG_RUN = 16, +B_COL), c32_dx(),
            sp!(base cg(32, 64), CONV_MODE = 1, -DX_DIRECT_W, +FAST_DIV9), sp!(base cg(64, 64), CONV_MODE = 1, +UP2X),
            sp!(base cg(64, 128), -DOUBLE_BUF, +TRANS_B, +B_COL), sp!(base cg(128, 64), CONV_MODE = 1, -DOUBLE_BUF),
        ],
        ["conv2d_wgrad_reduce"] => [sp!(+FLAT), sp!(-FLAT, sg)],
        ["strided_transpose"] => [sp!(EB = 4), sp!(EB = 2, f16)],
        ["muon_gemm"] => [
            sp!(base mu(1, 32, 4, 32), +DIAG_BIAS), sp!(base mu(1, 32, 4, 32), +S8, +INPLACE_SR),
            sp!(MODE = 2, BM = 64, BN = 128, TM = 4, TN = 8, DEPTH = 16), sp!(base mu(2, 64, 4, 16), +S4),
            sp!(base mu(0, 32, 4, 32), +DBUF), sp!(base mu(1, 32, 4, 32), +S4),
        ],
        ["arg_reduce_rows"] => [sp!(+MAX, MODE = 1, +VEC4, sg)],
        ["reduce_var_rows"] => [sp!(MODE = 1, +VEC4, sg)],
        ["topk_radix"] => [
            sp!(+LARGEST, SORT_CAP = 0, sg), sp!(-LARGEST, SORT_CAP = 512), sp!(+LARGEST, SORT_CAP = 1024, sg),
        ],
        ["topk_split"] => [sp!(+LARGEST), sp!(-LARGEST, sg)],
        ["topk_bitonic_init"] => [sp!(+LARGEST), sp!(-LARGEST)],
        ["topk_merge"] => [sp!(+LARGEST, SORT_CAP = 512, sg), sp!(-LARGEST, SORT_CAP = 1024)],
        ["topk_bitonic_local"] => [sp!(-MERGE), sp!(+MERGE)],
        ["topk_bitonic_step", "topk_finish"] => [sp!()],
        ["reduce_var_cols"] => [sp!(+VEC4, +SMALL)],
        ["gather_vec4"] => [sp!(+IDX64)],
        ["index_order"] => [sp!(+FIRST, -IDX64), sp!(-FIRST, +IDX64)],
        ["index_add"] => [sp!(+VEC4, -IDX64), sp!(-VEC4, +IDX64)],
        ["gather_last_shared"] => [sp!(-VEC4), sp!(+VEC4)],
        ["gather_last_shared_bwd_mark"] => [sp!(-DIRECT), sp!(+DIRECT)],
        ["gather_last_shared_bwd_accum"] => [sp!(-DIRECT, -C4), sp!(+DIRECT, -C4), sp!(+DIRECT, +C4)],
        ["upsample_2x_vec4", "pool_2x2_s2_vec4", "avg_2x2_s2_bwd_vec4"] => [sp!(f16)],
        ["letterbox_prefilter", "muon_s8", "muon_normuon_rowsq"] => [sp!()],
        ["adaptive_gap_bwd"] => [sp!(+VEC4)],
        ["rgb8_hwc_to_chw_norm"] => [sp!(+VEC4), sp!(+VEC4, +BIAS, f16), sp!(-VEC4, +BIAS)],
        ["conv_halo_silu", "conv_halo_silu_res"] => [sp!(MODE = 0), sp!(MODE = 5)],
        ["conv_halo_out3", "conv_halo_out3_tanh"] => [sp!(), sp!(f16)],
        ["conv_halo_up2x"] => [sp!(+HAS_BIAS), sp!(-HAS_BIAS, f16)],
        ["conv_split_finish"] => [sp!(S = 8)],
        ["conv_split_finish_res"] => [sp!(S = 4, +HAS_RESIDUAL)],
        ["conv_up2x_split_finish"] => [sp!(S = 4, +HAS_BIAS)],
        ["gemm_thin"] => [
            sp!(base gt1(), +VEC, -CHECK_M, BIAS_KIND = 0, sg),
            sp!(ROWS = 4, WARPS = 2, -VEC, +CHECK_M, BIAS_KIND = 2, ACT = 2, +IN_F16, +OUT_F16, f16, nosg),
            sp!(ROWS = 8, WARPS = 2, +VEC, -CHECK_M, BIAS_KIND = 1, ACT = 0, +IN_F16, -OUT_F16, f16, sg),
        ],
        ["gemm_split_finish"] => [sp!(base gsf4(), BIAS_KIND = 0), sp!(S = 8, -VEC, BIAS_KIND = 2, ACT = 2, +OUT_F16, f16)],
        ["gemm_split_finish_res"] => [sp!(S = 4, +VEC, BIAS_KIND = 1, ACT = 0, +HAS_RESIDUAL, +OUT_F16, f16)],
        ["gemm"] => [sp!(BM = 64, BN = 128, BK = 16, TM = 4, TN = 8)],
        ["gemm_res"] => [sp!(base g64(), +HAS_RESIDUAL)],
        ["gemm_cat"] => [sp!(base g64(), CAT = 4, CONV_MODE = 1)],
        ["gemm_sites"] => [sp!(base g64(), +SITES)],
        ["coop_gemm_sites"] => [sp!(base cg(64, 64), +SITES)],
        ["coop_gemm_res"] => [sp!(base cg(64, 64), +HAS_RESIDUAL)],
        ["coop_gemm_cat"] => [sp!(base cg(32, 32), CONV_MODE = 1, CAT = 2)],
        ["ew2"] => [sp!(KIND = 3, RANK = 8)],
        ["move"] => [sp!(EB = 2, MODE = 1, RANK = 0)],
        ["move_vec4"] => [sp!(MODE = 1, RANK = 0)],
        ["scatter_vec4"] => [sp!(RANK = 8)],
        ["cast_f16_vec4", "cast_u8_vec4", "cast_transpose_vec4"] => [sp!(+TO_F16)],
        ["u8_to_float_scale"] => [sp!(+VEC4, f16)],
        ["tal_decode"] => [sp!(R = 16, +VEC4, -BOX_F16), sp!(R = 2, -VEC4, +BOX_F16, f16)],
        ["tal_topk"] => [sp!(K = 64, WG = 16), sp!(K = 10, WG = 128, +HAS_STAL), sp!(K = 10, WG = 128, +CLS_F16, f16)],
        ["tal_targets"] => [sp!(K = 10, K2 = 0), sp!(K = 10, K2 = 1, +HAS_WEIGHTS), sp!(K = 10, K2 = 0, +HAS_STAL)],
        ["tal_stal_rescue"] => [sp!(K = 10), sp!(K = 7, +HAS_WEIGHTS)],
        ["det_box"] => [
            sp!(R = 16, K = 10), sp!(R = 16, K = 10, MODE = 1, BOX_KIND = 2, +HAS_NWD, +HAS_OT, +HAS_CRPS, +SAFE_SPLIT),
            sp!(R = 2, K = 1, MODE = 0, BOX_KIND = 1, -HAS_OT, -SAFE_SPLIT), sp!(R = 16, K = 10, MODE = 1, +BOX_F16, f16),
        ],
        ["det_bce_fwd", "det_bce_fwd_cw"] => [sp!(KIND = 0, +FOCAL, +VEC4, +CLS_F16, f16, sg), sp!(KIND = 2, -FOCAL, nosg)],
        ["det_bce_bwd", "det_bce_bwd_cw"] => [sp!(KIND = 1, +FOCAL, -VEC4, -CLS_F16), sp!(KIND = 0, +VEC4, +CLS_F16, f16)],
        ["det_dfl_stats"] => [sp!(f16, R = 16, +MOMENTS, +ENT)],
        ["detect"] => [sp!(f16, R = 16), sp!(f16, R = 16, STATS_MASK = 3)],
        ["sites_decode"] => [sp!(R = 16), sp!(R = 16, STATS_MASK = 1), sp!(f16, R = 0, STATS_MASK = 2)],
        ["sites_decode_iou"] => [sp!(R = 16), sp!(f16, R = 0), sp!(f16, R = 16, STATS_MASK = 3)],
        ["det_candidates_iou"] => [sp!(-IOU_F16), sp!(+IOU_F16)],
        ["det_iou_fwd"] => [sp!(R = 16, K = 10, -IOU_F16, -BOX_F16), sp!(R = 16, K = 10, +IOU_F16, -BOX_F16, f16)],
        ["det_iou_bwd"] => [sp!(R = 32, K = 64, +IOU_F16, +BOX_F16, f16)],
        ["det_golsd_fwd"] => [sp!(R = 16, K = 10, -EARLY_F16, -FINAL_F16), sp!(R = 16, K = 10, +EARLY_F16, -FINAL_F16, f16)],
        ["det_golsd_bwd"] => [sp!(R = 2, K = 1, +EARLY_F16, +FINAL_F16, f16)],
        ["det_aux_reduce"] => [sp!(sg), sp!(nosg)],
        ["det_bce_fwd", "det_combine", "cwd_combine"] => [sp!(sg)],
        ["vfm_combine"] => [sp!(nosg)],
        ["reduce_rows"] => [sp!(OP = 0, +VEC4, sg)],
        ["reduce_cols"] => [sp!(OP = 0, +SPLIT, +VEC4)],
        ["optim"] => [sp!(MODE = 2, +FLAG, -NESTEROV, +VEC4)],
        ["unscale_check"] => [sp!(+VEC4, sg)],
        ["muon_normuon_update", "muon_cautious_count", "muon_cautious_count_norm", "muon_apply_norm", "muon_apply_cautious"] => [
            sp!(J = 4),
        ],
        ["muon_dw_lmo_caut"] => [sp!(J = 2, +NESTEROV)],
        ["muon_dw_lmo_norm"] => [sp!(J = 2, +NESTEROV, +CAUTIOUS)],
        ["optim_cautious_count"] => [sp!(J = 4, NS = 1, -DECOUPLED, +FLAG, +NESTEROV)],
        ["optim_cautious_apply"] => [sp!(J = 4, NS = 1, +DECOUPLED, +FLAG, +CAUTIOUS_WD, -NESTEROV)],
        ["philox_rng"] => [sp!(MODE = 0), sp!(MODE = 1, f16)],
        ["unary"] => [sp!(OP = 40)],
        ["adagn_act"] => [
            sp!(+VEC4, +HW_VEC4, +CACHE, +HAS_FS, ACT = 2, f16, sg), sp!(-VEC4, -HW_VEC4, -CACHE, ACT = 0, nosg),
        ],
        ["qk_rmsnorm_rope2d"] => [sp!(GRP = 16, +CACHE, +HAS_W, +X_F16, f16), sp!(GRP = 256, -CACHE, -HAS_W)],
        ["channel_scale_f32_gate"] => [sp!(+VEC4, -PACKED_HALF, f16), sp!(+PACKED_HALF)],
        ["channel_scale_f32_gate_bwd"] => [sp!(+VEC4, +NEED_DX, f16, sg), sp!(-VEC4, -NEED_DX)],
        ["fdr_summary"] => [
            sp!(-IN_PACKED_HALF, +IN_F16, +OUT_F16, R = 16, f16), sp!(+IN_PACKED_HALF, -IN_F16, -OUT_F16, R = 0),
        ],
        ["fdr_summary_bwd"] => [
            sp!(+IN_F16, +GRAD_F16, R = 16, f16), sp!(-IN_F16, -GRAD_F16, R = 0), sp!(+IN_F16, -GRAD_F16, R = 32, f16),
        ],
        ["fdr_edge_sample_fwd"] => [sp!(-FEAT_F16, -OFF_F16), sp!(+FEAT_F16, -OFF_F16, f16), sp!(+FEAT_F16, +OFF_F16, f16)],
        ["fdr_edge_sample_bwd"] => [
            sp!(-FEAT_F16, -OFF_F16, -GRAD_F16), sp!(+FEAT_F16, +OFF_F16, +GRAD_F16, f16),
            sp!(+FEAT_F16, -OFF_F16, +GRAD_F16, f16),
        ],
        ["fdr_edge_summary_fwd"] => [
            sp!(+ACT_F16, R = 16, CE = 16, +SAVE_OFF, f16), sp!(-ACT_F16, R = 0, CE = 64, -SAVE_OFF),
        ],
        ["fdr_edge_summary_bwd"] => [
            sp!(+ACT_F16, R = 16, CE = 16, f16), sp!(-ACT_F16, R = 0, CE = 1), sp!(-ACT_F16, R = 32, CE = 8),
        ],
        ["fdr_edge_feat_bwd"] => [
            sp!(CC = 16, +FEAT_F16, -OFF_F16, +GRAD_F16, f16), sp!(CC = 1, -FEAT_F16, -OFF_F16, -GRAD_F16),
        ],
        ["fdr_half_sum"] => [sp!(+VEC4, f16), sp!(-VEC4, f16)],
        ["fdr_dwfilm_pack"] => [sp!(-P_F16), sp!(+P_F16, f16)],
        ["fdr_dwfilm_fwd"] => [sp!(+VEC4, +HAS_CTX, +ACT_F16, f16), sp!(-VEC4, -HAS_CTX, -ACT_F16)],
        ["fdr_dwfilm_bwd"] => [sp!(+VEC4, +HAS_CTX, +ACT_F16, f16, sg), sp!(-VEC4, -HAS_CTX, -ACT_F16)],
        ["fdr_dwfilm_reduce"] => [sp!(), sp!(sg)],
        ["bilinear_pts_fwd"] => [sp!(-FEAT_F16), sp!(+FEAT_F16, f16)],
        ["bilinear_pts_bwd_coords"] => [
            sp!(+NEED_PX, +NEED_PY, -FEAT_F16, -GRAD_F16), sp!(+NEED_PX, -NEED_PY, +FEAT_F16, -GRAD_F16, f16),
            sp!(-NEED_PX, +NEED_PY, +FEAT_F16, +GRAD_F16, f16),
        ],
        ["bilinear_pts_bwd_mark"] => [sp!(-DIRECT), sp!(+DIRECT)],
        ["bilinear_pts_bwd_accum"] => [
            sp!(-DIRECT, -C4, -GRAD_F16), sp!(+DIRECT, +C4, -GRAD_F16), sp!(+DIRECT, -C4, +GRAD_F16, f16),
        ],
        ["sparse_geo_bias_fwd"] => [
            sgb_f32(0), sp!(P_MODE = 1, +W1_F16, -B1_F16, +W2_F16, f16), sp!(P_MODE = 2, +W1_F16, +B1_F16, +W2_F16, f16),
        ],
        ["sparse_geo_bias_bwd_boxes"] => [
            sp!(base sgb_f32(0), -GRAD_F16), sp!(P_MODE = 2, +W1_F16, +B1_F16, -W2_F16, +GRAD_F16, f16),
        ],
        ["sparse_geo_bias_bwd_params_part"] => [
            sp!(base sgb_f32(0), -H_WIDE, -GRAD_F16), sp!(P_MODE = 2, +H_WIDE, -W1_F16, -B1_F16, +W2_F16, +GRAD_F16, f16),
        ],
        ["sparse_geo_bias_bwd_params_reduce"] => [
            sp!(+NEED_W1, +NEED_B1, +NEED_W2, -W1_F16, -B1_F16, -W2_F16),
            sp!(-NEED_W1, -NEED_B1, +NEED_W2, -W1_F16, -B1_F16, +W2_F16, f16),
        ],
        ["sparse_cdn_decode_fwd", "sparse_cdn_decode_bwd"] => [
            sp!(R = 0, -HAS_MARGIN), sp!(R = 16, +HAS_MARGIN), sp!(R = 32, -HAS_MARGIN),
        ],
        ["sparse_cdn_box_fwd"] => [sp!(R = 16, -HAS_MARGIN, -HAS_IOU), sp!(R = 0, +HAS_MARGIN, +HAS_IOU)],
        ["sparse_cdn_box_bwd"] => [
            sp!(R = 16, -HAS_MARGIN, -HAS_IOU, +NEED_BOX, -NEED_IOU),
            sp!(R = 16, +HAS_MARGIN, +HAS_IOU, +NEED_BOX, +NEED_IOU),
            sp!(R = 8, -HAS_MARGIN, +HAS_IOU, -NEED_BOX, +NEED_IOU),
        ],
        ["sparse_cdn_cls_fwd", "sparse_cdn_cls_bwd"] => [
            cdn_cls(0, 0, 0, false), cdn_cls(0, 3, 0, true), cdn_cls(1, 2, 0, true), cdn_cls(2, 3, 3, true),
        ],
        ["sparse_cdn_reduce_sum"] => [sp!()],
        ["fdr_film_silu_fwd"] => [sp!(+VEC4, +H_F16, -G_F16, -B_F16, f16), sp!(-VEC4, -H_F16, -G_F16, -B_F16)],
        ["fdr_film_silu_bwd_dx_part"] => [
            sp!(+VEC4, +H_F16, +DY_F16, -G_F16, -B_F16, +NEED_DH, +NEED_PARAM, f16, sg),
            sp!(-VEC4, -H_F16, -DY_F16, -G_F16, -B_F16, +NEED_DH, -NEED_PARAM),
        ],
        ["fdr_film_silu_bwd_reduce"] => [
            sp!(-G_F16, -B_F16, +NEED_DG, +NEED_DB, sg), sp!(+G_F16, -B_F16, +NEED_DG, -NEED_DB, f16),
        ],
        ["conv1x1_sites_add"] => [
            sp!(-PACKED_HALF, BASE_MODE = 1, +HAS_BIAS, f16), sp!(+PACKED_HALF, BASE_MODE = 2, -HAS_BIAS),
        ],
        ["ws_repconv_fold_fwd", "ws_repconv_fold_bwd"] => [sp!(+HAS_GAMMA_ID, f16), sp!(-HAS_GAMMA_ID)],
        ["cwd_fwd"] => [sp!(+S_F16, +T_F16, +VEC4, CACHE_N = 4, f16, sg)],
        ["cwd_bwd"] => [sp!(-S_F16, +T_F16, -VEC4, CACHE_N = 0, f16, nosg)],
        ["vfm_fwd"] => [sp!(+P_F16, -T_F16, -M_F16, +VEC4, f16, sg)],
        ["vfm_bwd"] => [sp!(+P_F16, +T_F16, -M_F16, +VEC4, f16)],
        ["flash_attn_fwd_coop", "flash_attn_fwd_coop_lse", "flash_attn_fwd_coop_mask", "flash_attn_fwd_coop_mask_lse"] => [
            fa_c(64, 64, 32, false, true), fa_c(32, 16, 64, true, false),
        ],
        ["flash_attn_fwd_scalar", "flash_attn_fwd_scalar_lse", "flash_attn_fwd_scalar_mask", "flash_attn_fwd_scalar_mask_lse"] => [
            sp!(base fa_s(4, 32, 32, false, false, true), RR = 2, sg),
            sp!(base fa_s(6, 32, 16, true, true, false), f16, nosg),
        ],
        ["flash_attn_fwd_gen", "flash_attn_fwd_gen_lse", "flash_attn_fwd_gen_mask", "flash_attn_fwd_gen_mask_lse"] => [
            sp!(-X_F16, -CAUSAL, +OUT_BNHD), sp!(+X_F16, +CAUSAL, -OUT_BNHD, f16),
        ],
        ["flash_attn_bwd_d", "flash_attn_bwd_d_ld", "flash_attn_bwd_d_copy", "flash_attn_bwd_d_ld_copy"] => [
            sp!(GRP = 16, +VEC4, +X_F16, +OUT_BNHD, f16, sg),
        ],
        ["flash_attn_bwd_dq_coop"] => [
            sp!(HD = 64, OUTER = 64, -CAUSAL, +OUT_BNHD, +HAS_KEY_MASK, f16, coop, sg),
            sp!(HD = 128, OUTER = 64, -CAUSAL, +OUT_BNHD, f16, coop, sg),
        ],
        ["flash_attn_bwd_dkv_coop"] => [
            sp!(HD = 64, OUTER = 32, +CAUSAL, -OUT_BNHD, +NEED_DK, +NEED_DV, +HAS_KEY_MASK, f16, coop, sg),
        ],
        ["flash_attn_bwd_dq_scalar"] => [sp!(base fa_s(4, 32, 32, false, false, true), RR = 2, +HAS_KEY_MASK, sg)],
        ["flash_attn_bwd_dkv_scalar"] => [
            sp!(base fa_s(4, 16, 16, true, false, true), -NEED_DK, +NEED_DV, +HAS_KEY_MASK, f16, nosg),
            sp!(base fa_s(8, 32, 32, true, false, true), RR = 1, +NEED_DK, +NEED_DV, f16, sg),
        ],
        ["flash_attn_bwd_dq_gen"] => [sp!(-X_F16, +CAUSAL, -OUT_BNHD, +HAS_KEY_MASK)],
        ["flash_attn_bwd_dkv_gen"] => [sp!(+X_F16, -CAUSAL, +OUT_BNHD, +NEED_DK, -NEED_DV, +HAS_KEY_MASK, f16)],
    );

    check_cases!(false;
        ["conv_halo_silu", "conv_halo_silu_res"] => [sp!(), sp!(-MODE), sp!(MODE = 6)],
        ["conv_halo_up2x"] => [sp!(), sp!(HAS_BIAS = 1)],
        ["conv_split_finish"] => [sp!(S = u32::MAX), sp!(S = 9), sp!(S = 4, +HAS_RESIDUAL)],
        ["conv_split_finish_res"] => [sp!(S = 9, +HAS_RESIDUAL), sp!(S = 4)],
        ["conv_up2x_split_finish"] => [sp!(S = 9)],
        ["gemm_thin"] => [
            sp!(base gt1(), ROWS = 0), sp!(base gt1(), ROWS = 3), sp!(base gt1(), WARPS = 4), sp!(base gt1(), BIAS_KIND = 3),
            sp!(base gt1(), +BIAS_KIND), sp!(ROWS = 1, WARPS = 2, -IN_F16, -OUT_F16), sp!(base gt1(), +ACT),
            sp!(base gt1(), +OUT_F16), sp!(base gt1(), +IN_F16),
        ],
        ["gemm_split_finish"] => [
            sp!(base gsf4(), S = 1), sp!(base gsf4(), S = 9), sp!(S = 4, +VEC, -OUT_F16), sp!(base gsf4(), +ACT),
            sp!(base gsf4(), +HAS_RESIDUAL), sp!(base gsf4(), BIAS_KIND = 3), sp!(base gsf4(), +OUT_F16),
            sp!(base gsf4(), sg),
        ],
        ["gemm_split_finish_res"] => [
            gsf4(), sp!(base gsf4(), S = 9, +HAS_RESIDUAL), sp!(S = 4, +VEC, +HAS_RESIDUAL, -OUT_F16),
            sp!(base gsf4(), +HAS_RESIDUAL, sg),
        ],
        ["gemm"] => [
            sp!(base g64(), +HAS_RESIDUAL), sp!(base g64(), +UP2X, CONV_MODE = 0),
            sp!(base g64(), +UP2X, CONV_MODE = 1, +VEC_C), sp!(BM = 65536), sp!(TM = 0), sp!(base g64(), WG_RUN = 0),
        ],
        ["gemm_res"] => [sp!(BM = 65536, +HAS_RESIDUAL), g64(), sp!(base g64(), +HAS_RESIDUAL, +SPLIT)],
        ["gemm_sites"] => [sp!(BM = 65536)],
        ["gemm_cat"] => [sp!(base g64(), CAT = 5)],
        ["coop_gemm"] => [
            sp!(base cg(64, 64), +HAS_RESIDUAL), sp!(base cg(64, 64), +UP2X, CONV_MODE = 0),
            sp!(base cg(64, 64), +UP2X, CONV_MODE = 1, +VEC_C), sp!(BK = 65536),
            sp!(base cg(32, 32), CONV_MODE = 1, +DX_DIRECT_W, KH = 3, KW = 3), sp!(base c32_dx(), +PHASE),
            sp!(base c32_dx(), +TRANS_A), sp!(base c32_dx(), +VEC_A),
            sp!(base cg(32, 32), CONV_MODE = 2, +DX_DIRECT_W, KH = 0, KW = 3),
            sp!(base cg(32, 32), CONV_MODE = 2, +DX_DIRECT_W, KH = 3),
            sp!(base cg(32, 32), CONV_MODE = 2, DX_DIRECT_W = 1, KH = 3, KW = 3), sp!(base cg(32, 32), DOUBLE_BUF = 1),
            sp!(base cg(32, 32), FAST_DIV9 = 1),
        ],
        ["coop_gemm_res"] => [sp!(BK = 65536, +HAS_RESIDUAL), cg(64, 64)],
        ["coop_gemm_cat"] => [sp!(base cg(32, 32), CONV_MODE = 1, CAT = 1)],
        ["coop_gemm_sites"] => [sp!(BK = 65536)],
        ["max_pool2d"] => [
            sp!(+TILED, KH = 8, KW = 5), sp!(+TILED, KH = 1, KW = 3), sp!(+TILED, KH = i(5), KW = 5),
            sp!(+PLANE_VEC4, PLANE_CAP = 256, KH = 4, KW = 5), sp!(+PLANE_VEC4, PLANE_CAP = 1024, KH = 5, KW = 5),
            sp!(+PLANE_VEC4, KH = 5, KW = 5), sp!(+TILED_VEC4, KH = 2, KW = 5),
        ],
        ["sppf_maxpool3"] => [sp!(), sp!(MODE = 3), sp!(MODE = 0, PLANE_CAP = 128), sp!(MODE = 1, PLANE_CAP = 4096)],
        ["pool"] => [
            sp!(+TILED, MODE = 0, KH = 5, KW = 5), sp!(+TILED, MODE = 2, KH = 5, KW = 5),
            sp!(+PLANE_VEC4, PLANE_CAP = 256, MODE = 0, KH = 5, KW = 5),
        ],
        ["pool_idx"] => [
            sp!(MODE = 0, +TILED, KH = 8, KW = 5), sp!(MODE = 1, +TILED, KH = 5, KW = 5),
            sp!(MODE = 0, +TILED, KH = i(5), KW = 5), sp!(MODE = 0, +PLANE_VEC4, PLANE_CAP = 128, KH = 5, KW = 5),
            sp!(MODE = 1, +TILED_VEC4, KH = 5, KW = 5),
        ],
        ["pool_bw_idx"] => [
            sp!(MODE = 0, +TILED, KH = 3, KW = 3), sp!(MODE = 2, +TILED, KH = 3, KW = 3),
            sp!(MODE = 0, +PLANE_VEC4, PLANE_CAP = 256, KH = 5, KW = 5), sp!(MODE = 1, +TILED_VEC4, KH = 6, KW = 5),
        ],
        ["conv2d_depthwise"] => [
            sp!(KH = 65536, KW = 65536), sp!(KH = 3, KW = 3, SW = 65536), sp!(KH = 3, KW = 0),
            sp!(KH = 10, KW = 5, ROWS = 4), sp!(KH = 3, KW = 3, SH = 2, SW = 1, ROWS = 4), sp!(KH = 3, KW = 3, ROWS = 5),
        ],
        ["conv2d_depthwise_grad"] => [
            sp!(KH = 8, KW = 8, MODE = 1), sp!(KH = 8, KW = 8, MODE = 0, ROWS = 4), sp!(KH = 0, KW = 3, MODE = 0, ROWS = 4),
            sp!(KH = 3, KW = 3, DW = 2, MODE = 1, ROWS = 4), sp!(KH = 3, KW = 3, SH = 1, SW = 1, MODE = 0, +S2),
        ],
        ["bn_fused_fwd"] => [sp!(REGS = 16), sp!(REGS = 4, WG = 128)],
        ["bn_fused_bwd"] => [sp!(REGS = 2), sp!(REGS = 8, WG = 512)],
        ["move_vec4"] => [sp!(MODE = 2), sp!(RANK = 9)],
        ["strided_transpose"] => [sp!(EB = 1), sp!(EB = 2)],
        ["gather_last_shared"] => [sp!(VEC4 = 1), sp!(+VEC4, f16), sp!(+VEC4, sg)],
        ["gather_last_shared_bwd_mark"] => [sp!(DIRECT = 1), sp!(+DIRECT, f16), sp!(-DIRECT, sg)],
        ["gather_last_shared_bwd_accum"] => [
            sp!(DIRECT = 1, -C4), sp!(-DIRECT, C4 = 1), sp!(-DIRECT, +C4), sp!(+DIRECT, +C4, f16), sp!(-DIRECT, -C4, sg),
        ],
        ["det_dfl_stats"] => [sp!(), sp!(R = 16), sp!(R = 0, +MOMENTS, +ENT), sp!(R = 33, +MOMENTS, +ENT)],
        ["detect", "sites_decode", "sites_decode_iou"] => [sp!(), sp!(R = 33), sp!(R = 16, STATS_MASK = 4)],
        ["detect"] => [sp!(R = 16, +STATS_MASK)],
        ["det_candidates_iou", "det_aux_reduce", "cwd_combine", "vfm_combine"] => [sp!(f16)],
        ["det_iou_fwd"] => [
            sp!(), sp!(R = 1, K = 10), sp!(R = 33, K = 10), sp!(R = 16, K = 0), sp!(R = 16, K = 65),
            sp!(R = 16, K = 10, +IOU_F16),
        ],
        ["det_iou_bwd"] => [sp!(R = 16, K = 10, f16), sp!(R = 16, K = 10, sg), sp!(R = 16, K = 10, IOU_F16 = 1)],
        ["det_golsd_fwd"] => [
            sp!(), sp!(R = 1, K = 10), sp!(R = 33, K = 10), sp!(R = 16, K = 0), sp!(R = 16, K = 65),
            sp!(R = 16, K = 10, +EARLY_F16),
        ],
        ["det_golsd_bwd"] => [sp!(R = 16, K = 10, f16), sp!(R = 16, K = 10, sg), sp!(R = 16, K = 10, FINAL_F16 = 1)],
        ["muon_gemm"] => [
            sp!(MODE = 3), sp!(base mu(0, 32, 4, 32), +S8), sp!(base mu(1, 32, 4, 32), +S4, +S8),
            sp!(base mu(2, 64, 4, 16), +DIAG_BIAS), sp!(MODE = 0, BM = 64, BN = 128, TM = 4, TN = 8), mu(1, 64, 4, 16),
            sp!(MODE = 2, BM = 32, BN = 32, TM = 8, TN = 8),
        ],
        ["muon_apply"] => [sp!(J = 2, PER_LR = 1)],
        ["muon_dw_lmo_norm"] => [sp!(J = 2, +NESTEROV, CAUTIOUS = 1)],
        ["muon_dw_lmo_caut"] => [sp!(J = 2, NESTEROV = 1)],
        ["optim_cautious_count"] => [sp!(J = 2, NS = 2)],
        ["optim_cautious_apply"] => [sp!(J = 2, NS = 1, CAUTIOUS_WD = 1)],
        ["arg_reduce_rows", "reduce_var_rows"] => [sp!(MODE = 3)],
        ["topk_radix", "topk_merge"] => [
            sp!(), sp!(SORT_CAP = 512), sp!(+LARGEST, +SORT_CAP), sp!(+LARGEST, SORT_CAP = i(512)),
            sp!(+LARGEST, SORT_CAP = 512, f16),
        ],
        ["topk_radix"] => [sp!(+LARGEST, SORT_CAP = 256)],
        ["topk_merge"] => [sp!(+LARGEST, SORT_CAP = 0)],
        ["topk_split"] => [sp!(), sp!(LARGEST = 1), sp!(+LARGEST, f16)],
        ["topk_bitonic_init"] => [sp!(), sp!(LARGEST = 1), sp!(+LARGEST, sg)],
        ["topk_bitonic_local"] => [sp!(MERGE = 1), sp!(+MERGE, f16)],
        ["topk_bitonic_step", "topk_finish"] => [sp!(sg), sp!(f16)],
        ["ew1", "scatter_vec4"] => [sp!(RANK = 9)],
        ["move"] => [sp!(EB = 0)],
        ["scatter"] => [sp!(RANK = 65536)],
        ["tal_decode"] => [
            sp!(), sp!(R = 33), sp!(R = 16, VEC4 = 4), sp!(R = 16, f16), sp!(R = 16, +BOX_F16), sp!(R = 16, sg),
        ],
        ["det_bce_fwd", "det_bce_fwd_cw", "det_bce_bwd", "det_bce_bwd_cw"] => [
            sp!(KIND = 3), sp!(KIND = 0, FOCAL = 1), sp!(KIND = 0, f16), sp!(KIND = 0, +CLS_F16),
        ],
        ["det_bce_bwd", "det_bce_bwd_cw"] => [sp!(KIND = 0, sg)],
        ["tal_topk"] => [sp!(K = 65), sp!(K = 10, WG = 64, HAS_STAL = 1), sp!(K = 10, WG = 64, +CLS_F16)],
        ["tal_targets"] => [
            sp!(K = 0), sp!(K = 10, K2 = 65536), sp!(K = 10, HAS_WEIGHTS = 1), sp!(K = 10, HAS_STAL = 1),
            sp!(K = 10, K2 = 0, +HAS_STAL, +HAS_WEIGHTS),
        ],
        ["tal_stal_rescue"] => [sp!(K = 0), sp!(K = 65), sp!(K = 10, HAS_WEIGHTS = 1)],
        ["det_box"] => [
            sp!(R = 33), sp!(R = 1, K = 10), sp!(R = 16, K = 0), sp!(R = 16, K = 65), sp!(R = 16, K = 10, MODE = 2),
            sp!(R = 16, K = 10, BOX_KIND = 3), sp!(R = 16, K = 10, HAS_OT = 1), sp!(R = 2, K = 10, +HAS_OT),
            sp!(R = 16, K = 10, +BOX_F16),
        ],
        ["norm_fwd"] => [sp!(+RMS, +WARP_ROW, COLS = 7, +CACHE, sg)],
        ["norm_fwd", "norm_adaln_fwd"] => [
            sp!(+WARP_ROW, COLS = 3, +CACHE, nosg), sp!(+WARP_ROW, COLS = 3, -CACHE, sg), sp!(WARP_ROW = 1, +CACHE, sg),
            sp!(+WARP_ROW, +CACHE, sg), sp!(+WARP_ROW, COLS = 0, +CACHE, sg), sp!(+WARP_ROW, COLS = 9, +CACHE, sg),
            sp!(COLS = 3, +CACHE, sg), sp!(+F16_ROW, +CACHE, f16, sg), sp!(+WARP_ROW, COLS = 3, +F16_ROW, +CACHE, sg),
        ],
        ["norm_res_fwd"] => [
            sp!(base nr_all(), +WARP_ROW, COLS = 7, sg), sp!(base nr_all(), +WARP_ROW, COLS = 3, +F16_ROW, +Y_F16, f16, sg),
            sp!(), sp!(+ADALN, +WRITE_X, +HAS_DB, +HAS_GATE, +HAS_SC, +HAS_SH, +VEC4), sp!(base nr_all(), ADALN = 1),
            sp!(base nr_all(), +WARP_ROW, COLS = 3, nosg), sp!(base nr_all(), -CACHE, +WARP_ROW, COLS = 3, sg),
            sp!(base nr_all(), +X_F16), sp!(base nr_all(), f16),
        ],
        ["norm_res_train_fwd"] => [sp!(base nr_af(), -WRITE_X), sp!(base nr_af(), +WARP_ROW, COLS = 3, nosg)],
        ["gated_res_add"] => [
            sp!(), sp!(+NCHW, +HAS_DB, +HAS_GATE), sp!(base gr_on(), NCHW = 1), sp!(base gr_on(), -NCHW, +X_F16),
            sp!(base gr_on(), -NCHW, f16), sp!(base gr_on(), -NCHW, sg),
        ],
        ["gated_res_bwd_dd"] => [
            sp!(), sp!(+HAS_GATE, +VEC4, sg), sp!(+HAS_GATE, +VEC4, +G_F16), sp!(+HAS_GATE, +VEC4, f16),
        ],
        ["gated_res_bwd"] => [
            sp!(), sp!(+NEED_DD, -NEED_DB, -NEED_GATE, -HAS_DB, -HAS_GATE, +VEC4), sp!(base gr_bwd(), sg),
            sp!(base gr_bwd(), +D_F16), sp!(base gr_bwd(), f16),
        ],
        ["split_col_sum_finish"] => [
            sp!(), sp!(MODE = 0, +VEC4), sp!(MODE = 4, +VEC4), sp!(MODE = 1, +VEC4, f16), sp!(MODE = 1, +VEC4, sg),
        ],
        ["norm_res_bwd_dx"] => [
            sp!(), sp!(+HAS_W, +VEC4, +CACHE, +WARP_ROW, nosg), sp!(+HAS_W, +VEC4, -CACHE, +WARP_ROW, sg),
            sp!(+HAS_W, +VEC4, +CACHE, +G_F16), sp!(+HAS_W, +VEC4, +CACHE, f16),
        ],
        ["norm_res_bwd_dwb"] => [
            sp!(), sp!(MODE = 0, +VEC4), sp!(MODE = 4, +VEC4), sp!(MODE = 3, +VEC4, sg), sp!(MODE = 3, +VEC4, +G_F16),
            sp!(MODE = 3, +VEC4, f16),
        ],
        ["norm_bwd_one_pass"] => [
            sp!(), sp!(base nbop(), COLS = 0, sg), sp!(base nbop(), COLS = 9, sg), sp!(base nbop(), COLS = 3),
            sp!(base nbop(), +RMS, COLS = 3, sg), sp!(base nbop(), COLS = 3, f16, sg),
        ],
        ["norm_planes_fwd"] => [
            sp!(), sp!(base np_all(), COLS = 9, +X_F16, f16, sg), sp!(base np_all(), +X_F16, f16), sp!(base np_all(), sg),
            sp!(base np_all(), +X_F16, WARPS = 8, f16, sg),
        ],
        ["norm_planes_bwd"] => [
            sp!(), sp!(+HAS_W, COLS = 0, +X_F16, f16, sg), sp!(+HAS_W, COLS = 1, +X_F16, f16), sp!(+HAS_W, COLS = 1, sg),
        ],
        ["vit_qkv_split"] => [sp!(), sp!(+WINDOWED), sp!(-WINDOWED, +VEC4, sg)],
        ["vit_qkv_pack_bias_bwd"] => [
            sp!(+WINDOWED), sp!(-WINDOWED, +VEC4, sg), sp!(+WINDOWED, +VEC4, +T_F16), sp!(+WINDOWED, +VEC4, f16),
        ],
        ["vit_qkv_split_bias"] => [sp!(+WINDOWED), sp!(+WINDOWED, +VEC4, +T_F16), sp!(+WINDOWED, +VEC4, f16)],
        ["vit_qkv_pack_bwd"] => [
            sp!(), sp!(-WINDOWED, -HAS_DQ, -HAS_DK, -HAS_DV, +VEC4), sp!(-WINDOWED, +HAS_DQ, -HAS_DK, -HAS_DV, +VEC4, sg),
        ],
        ["vit_win_unpart_fwd"] => [sp!(), sp!(+VEC4, sg)],
        ["vit_win_unpart_bwd"] => [sp!(), sp!(+VEC4, sg), sp!(+VEC4, +G_F16), sp!(+VEC4, f16)],
        ["bias_act_fwd"] => [
            sp!(), sp!(base ba_on(), ACT = 2), sp!(ACT = 0, -HAS_BIAS, +VEC4, +B_F16, f16), sp!(base ba_on(), +X_F16),
            sp!(base ba_on(), f16), sp!(base ba_on(), sg),
        ],
        ["bias_act_bwd_dx"] => [
            sp!(), sp!(base ba_on(), ACT = 2), sp!(ACT = 0, -HAS_BIAS, +VEC4, +B_F16, f16), sp!(base ba_on(), +G_F16),
            sp!(base ba_on(), f16), sp!(base ba_on(), sg),
        ],
        ["bias_act_bwd"] => [
            sp!(), sp!(ACT = 2, +NEED_DX, +VEC4), sp!(ACT = 0, +NEED_DX, +VEC4, +G_F16), sp!(ACT = 0, +NEED_DX, +VEC4, f16),
            sp!(ACT = 0, +NEED_DX, +VEC4, sg),
        ],
        ["softmax_bias_mask_fwd"] => [
            sp!(), sp!(-HAS_MASK, +VEC4, +CACHE, +WARP_ROW, nosg), sp!(-HAS_MASK, +VEC4, -CACHE, +WARP_ROW, sg),
            sp!(-HAS_MASK, +VEC4, +CACHE, f16),
        ],
        ["philox_rng", "norm_bwd_param", "gn_bwd_param"] => [sp!(), sp!(+MODE), sp!(MODE = 2)],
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
        ["adagn_act"] => [sp!(), sp!(ACT = 3), sp!(-CACHE, ACT = 0, sg)],
        ["qk_rmsnorm_rope2d"] => [sp!(), sp!(GRP = 0), sp!(GRP = 12)],
        ["channel_scale_f32_gate"] => [sp!(+PACKED_HALF, +VEC4), sp!(+PACKED_HALF, f16)],
        ["channel_scale_f32_gate_bwd"] => [sp!(), sp!(+VEC4), sp!(+VEC4, NEED_DX = 1)],
        ["fdr_summary"] => [
            sp!(), sp!(R = 1), sp!(R = 33), sp!(+IN_PACKED_HALF, +IN_F16, R = 16, f16), sp!(+IN_F16, -OUT_F16, R = 16),
        ],
        ["fdr_summary_bwd"] => [
            sp!(), sp!(R = 1), sp!(R = 33), sp!(+IN_F16, -GRAD_F16, R = 16), sp!(-IN_F16, -GRAD_F16, R = 16, f16),
            sp!(-IN_F16, -GRAD_F16, R = 16, sg),
        ],
        ["fdr_edge_sample_fwd"] => [sp!(+FEAT_F16, -OFF_F16), sp!(-FEAT_F16, -OFF_F16, f16), sp!(-FEAT_F16, -OFF_F16, sg)],
        ["fdr_edge_sample_bwd"] => [sp!(sg), sp!(+FEAT_F16), sp!(FEAT_F16 = 1), sp!(f16)],
        ["fdr_edge_summary_fwd", "fdr_edge_summary_bwd"] => [
            sp!(), sp!(R = 1, CE = 8), sp!(R = 33, CE = 8), sp!(R = 16, CE = 0), sp!(R = 16, CE = 65),
            sp!(base fdr_es(), sg), sp!(base fdr_es(), f16), sp!(base fdr_es(), +ACT_F16),
        ],
        ["fdr_edge_summary_fwd"] => [sp!(base fdr_es(), SAVE_OFF = 1)],
        ["fdr_edge_summary_bwd"] => [sp!(base fdr_es(), +SAVE_OFF), sp!(base fdr_es(), -SAVE_OFF)],
        ["fdr_half_sum"] => [sp!(f16), sp!(VEC4 = 1, f16), sp!(+VEC4), sp!(+VEC4, f16, sg)],
        ["fdr_edge_feat_bwd"] => [
            sp!(), sp!(CC = 0), sp!(CC = 3), sp!(CC = 32), sp!(CC = 16, sg), sp!(CC = 16, f16), sp!(CC = 16, +GRAD_F16),
        ],
        ["fdr_dwfilm_pack"] => [sp!(+P_F16), sp!(f16), sp!(sg)],
        ["fdr_dwfilm_fwd"] => [sp!(VEC4 = 1), sp!(+ACT_F16), sp!(f16), sp!(sg)],
        ["fdr_dwfilm_bwd"] => [sp!(HAS_CTX = 1), sp!(+ACT_F16), sp!(f16)],
        ["fdr_dwfilm_reduce"] => [sp!(f16)],
        ["bilinear_pts_fwd"] => [sp!(+FEAT_F16), sp!(-FEAT_F16, f16), sp!(-FEAT_F16, sg)],
        ["bilinear_pts_bwd_coords"] => [
            sp!(-NEED_PX, -NEED_PY), sp!(+NEED_PX, +NEED_PY, sg), sp!(+NEED_PX, +NEED_PY, +FEAT_F16),
            sp!(+NEED_PX, +NEED_PY, f16),
        ],
        ["bilinear_pts_bwd_mark"] => [sp!(DIRECT = 1), sp!(+DIRECT, f16), sp!(-DIRECT, sg)],
        ["bilinear_pts_bwd_accum"] => [
            sp!(DIRECT = 1, -C4), sp!(-DIRECT, +C4), sp!(+DIRECT, +C4, sg), sp!(+DIRECT, -C4, +GRAD_F16),
            sp!(+DIRECT, -C4, f16),
        ],
        ["sparse_geo_bias_fwd"] => [
            sp!(), sp!(P_MODE = 3), sp!(P_MODE = 0, sg), sp!(P_MODE = 0, +W1_F16), sp!(P_MODE = 0, f16),
        ],
        ["sparse_geo_bias_bwd_boxes"] => [
            sp!(), sp!(P_MODE = 3), sp!(P_MODE = 1, sg), sp!(P_MODE = 1, +GRAD_F16), sp!(P_MODE = 1, f16),
        ],
        ["sparse_geo_bias_bwd_params_part"] => [
            sp!(), sp!(P_MODE = 3, -H_WIDE), sp!(P_MODE = 0, H_WIDE = 1), sp!(P_MODE = 0, -H_WIDE, sg),
            sp!(P_MODE = 0, -H_WIDE, +W2_F16), sp!(P_MODE = 0, -H_WIDE, f16),
        ],
        ["sparse_geo_bias_bwd_params_reduce"] => [
            sp!(-NEED_W1, -NEED_B1, -NEED_W2), sp!(+NEED_W1, -NEED_B1, -NEED_W2, sg),
            sp!(+NEED_W1, -NEED_B1, -NEED_W2, +W1_F16), sp!(+NEED_W1, -NEED_B1, -NEED_W2, f16),
            sp!(-NEED_W1, -NEED_B1, +NEED_W2, +W1_F16, f16), sp!(+NEED_W1, -NEED_B1, -NEED_W2, +B1_F16, f16),
            sp!(+NEED_W1, -NEED_B1, -NEED_W2, +W2_F16, f16), sp!(NEED_W1 = 1, +NEED_B1, -NEED_W2),
        ],
        ["sparse_cdn_decode_fwd", "sparse_cdn_decode_bwd"] => [
            sp!(), sp!(R = 1, -HAS_MARGIN), sp!(R = 33, -HAS_MARGIN), sp!(R = 16, HAS_MARGIN = 1),
            sp!(R = 16, -HAS_MARGIN, f16), sp!(R = 16, -HAS_MARGIN, sg),
        ],
        ["sparse_cdn_box_fwd"] => [
            sp!(), sp!(R = 16, -HAS_MARGIN), sp!(R = 1, -HAS_MARGIN, -HAS_IOU), sp!(R = 16, -HAS_MARGIN, +HAS_IOU, f16),
            sp!(R = 16, -HAS_MARGIN, +HAS_IOU, sg),
        ],
        ["sparse_cdn_box_bwd"] => [
            sp!(), sp!(R = 16, -HAS_MARGIN, -HAS_IOU, -NEED_BOX, -NEED_IOU),
            sp!(R = 16, -HAS_MARGIN, -HAS_IOU, -NEED_BOX, +NEED_IOU),
            sp!(R = 16, -HAS_MARGIN, +HAS_IOU, +NEED_BOX, +NEED_IOU, f16),
            sp!(R = 16, -HAS_MARGIN, +HAS_IOU, +NEED_BOX, +NEED_IOU, sg),
        ],
        ["sparse_cdn_cls_fwd", "sparse_cdn_cls_bwd"] => [
            sp!(), cdn_cls(3, 0, 0, false), cdn_cls(0, 4, 0, false), cdn_cls(0, 0, 1, false), cdn_cls(2, 0, 4, true),
            sp!(base cdn_cls(2, 2, 2, true), f16), sp!(base cdn_cls(2, 2, 2, true), sg),
        ],
        ["sparse_cdn_reduce_sum"] => [sp!(f16), sp!(sg)],
        ["fdr_film_silu_fwd"] => [sp!(+VEC4, +H_F16), sp!(+VEC4, f16), sp!(+VEC4, sg), sp!(VEC4 = 1)],
        ["fdr_film_silu_bwd_dx_part"] => [
            sp!(-NEED_DH, -NEED_PARAM), sp!(+NEED_DH, -NEED_PARAM, sg), sp!(+H_F16, +NEED_DH, +NEED_PARAM),
            sp!(+NEED_DH, +NEED_PARAM, f16),
        ],
        ["fdr_film_silu_bwd_reduce"] => [
            sp!(-NEED_DG, -NEED_DB), sp!(+G_F16, +NEED_DG, -NEED_DB), sp!(+NEED_DG, +NEED_DB, f16),
            sp!(NEED_DG = 1, +NEED_DB),
        ],
        ["conv1x1_sites_add"] => [sp!(), sp!(BASE_MODE = 3), sp!(+PACKED_HALF, BASE_MODE = 1, f16)],
        ["ws_repconv_fold_fwd", "ws_repconv_fold_bwd"] => [sp!(HAS_GAMMA_ID = 1)],
        ["rgb8_hwc_to_chw_norm"] => [sp!(BIAS = 1), sp!(VEC4 = 1)],
        ["cwd_fwd"] => [sp!(CACHE_N = 3), sp!(+S_F16, -T_F16, CACHE_N = 1)],
        ["cwd_bwd"] => [sp!(CACHE_N = 8, f16, +S_F16)],
        ["vfm_fwd"] => [sp!(+P_F16, -T_F16, -M_F16)],
        ["vfm_bwd"] => [sp!(-P_F16, -T_F16, -M_F16, sg)],
        ["flash_attn_fwd_coop", "flash_attn_fwd_coop_mask"] => [
            fa_c(24, 16, 32, false, false), sp!(HD = 64, BR = 16, BC = 32, -CAUSAL, -OUT_BNHD, f16, sg),
            fa_c(64, 16, 64, false, false),
        ],
        ["flash_attn_fwd_scalar", "flash_attn_fwd_scalar_mask"] => [
            sp!(base fa_s(5, 16, 16, false, false, false), RR = 1, sg), sp!(base fa_s(4, 16, 32, false, false, false), sg),
            sp!(base fa_s(4, 32, 32, false, false, false), RR = 4, sg),
            sp!(base fa_s(4, 16, 16, false, false, false), RR = 1, nosg),
            sp!(base fa_s(4, 16, 32, false, false, false), nosg),
        ],
        ["flash_attn_bwd_d", "flash_attn_bwd_d_ld", "flash_attn_bwd_d_copy", "flash_attn_bwd_d_ld_copy"] => [
            sp!(GRP = 256, +VEC4, -X_F16, -OUT_BNHD, sg),
        ],
        ["flash_attn_bwd_dq_coop"] => [
            sp!(HD = 64, OUTER = 64, -CAUSAL, +OUT_BNHD, HAS_KEY_MASK = 1, f16, coop, sg),
            sp!(HD = 128, OUTER = 48, -CAUSAL, +OUT_BNHD, f16, coop, sg),
            sp!(HD = 64, OUTER = 64, -DOUBLE_BUF, -CAUSAL, +OUT_BNHD, f16, coop, sg),
        ],
        ["flash_attn_bwd_dkv_coop"] => [sp!(HD = 64, OUTER = 32, -CAUSAL, +OUT_BNHD, -NEED_DK, -NEED_DV, f16, coop, sg)],
        ["flash_attn_bwd_dq_scalar"] => [
            sp!(base fa_s(4, 32, 16, false, false, true), nosg), sp!(base fa_s(6, 32, 32, false, false, true), RR = 1, sg),
            sp!(base fa_s(8, 32, 32, false, false, true), RR = 1, sg),
        ],
        ["flash_attn_bwd_dkv_gen"] => [sp!(-X_F16, -CAUSAL, +OUT_BNHD, -NEED_DK, -NEED_DV)],
        ["optim_many_hetero"] => [
            sp!(MODE = 1, NS = 1, J = 4, +VEC4), sp!(MODE = 5, NS = 1, J = 4, +VEC4), sp!(MODE = 7, NS = 1, J = 4, +VEC4),
            sp!(MODE = 2, NS = 2, J = 4, +VEC4),
        ],
    );
}
