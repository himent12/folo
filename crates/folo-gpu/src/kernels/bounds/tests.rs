use super::*;

macro_rules! sp {
    (@ $s:expr;) => { $s };
    (@ $s:expr; f16 $(, $($r:tt)*)?) => { sp!(@ $s.f16(true); $($($r)*)?) };
    (@ $s:expr; coop $(, $($r:tt)*)?) => { sp!(@ $s.coop(true); $($($r)*)?) };
    (@ $s:expr; sg $(, $($r:tt)*)?) => { sp!(@ $s.subgroups(true); $($($r)*)?) };
    (@ $s:expr; nosg $(, $($r:tt)*)?) => { sp!(@ $s.subgroups(false); $($($r)*)?) };
    (@ $s:expr; $k:ident = true $(, $($r:tt)*)?) => { sp!(@ $s.set(stringify!($k), SpecVal::Bool(true)); $($($r)*)?) };
    (@ $s:expr; $k:ident = false $(, $($r:tt)*)?) => { sp!(@ $s.set(stringify!($k), SpecVal::Bool(false)); $($($r)*)?) };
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
    let c32_dx = || sp!(base cg(32, 32), CONV_MODE = 2, DX_DIRECT_W = true, KH = 3, KW = 3);
    let gn_base = || sp!(HAS_W = true, HAS_B = true, VEC4 = true, HW_VEC4 = true, sg);
    let gn_film = |act| sp!(base gn_base(), ACT = act, HAS_FS = true, HAS_FB = true);
    let mu = |m, b, t, d| sp!(MODE = m, BM = b, BN = b, TM = t, TN = t, DEPTH = d);
    let ln_v4 = || sp!(RMS = false, HAS_W = true, HAS_B = true, VEC4 = true, CACHE = true);
    let rms_c = || sp!(RMS = true, HAS_W = true, HAS_B = false, CACHE = true);
    let nr_all = || {
        sp!(
            ADALN = true,
            WRITE_X = true,
            HAS_DB = true,
            HAS_GATE = true,
            HAS_SC = true,
            HAS_SH = true,
            VEC4 = true,
            CACHE = true
        )
    };
    let nr_af = || {
        sp!(
            ADALN = false,
            WRITE_X = true,
            HAS_DB = true,
            HAS_GATE = true,
            HAS_SC = true,
            HAS_SH = true,
            VEC4 = true,
            CACHE = true
        )
    };
    let gr_on = || sp!(HAS_DB = true, HAS_GATE = true, VEC4 = true);
    let gr_bwd =
        || sp!(NEED_DD = true, NEED_DB = true, NEED_GATE = true, HAS_DB = true, HAS_GATE = true, VEC4 = true);
    let gt1 = || sp!(ROWS = 1, WARPS = 2, ACT = 0, IN_F16 = false, OUT_F16 = false);
    let gsf4 = || sp!(S = 4, VEC = true, ACT = 0, OUT_F16 = false);
    let fa_c =
        |hd, br, bc, ca, bn| sp!(HD = hd, BR = br, BC = bc, CAUSAL = b(ca), OUT_BNHD = b(bn), f16, coop, sg);
    let fa_s = |r, br, bc, f, ca, bn| {
        sp!(REGS = r, BR = br, BC = bc, X_F16 = b(f), CAUSAL = b(ca), OUT_BNHD = b(bn))
    };
    let cdn_cls = |ck, nm, qm, uq| sp!(CLS_KIND = ck, NEG_MODE = nm, QFL_MODE = qm, USES_QUALITY = b(uq));
    let sgb_f32 = |pm| sp!(P_MODE = pm, W1_F16 = false, B1_F16 = false, W2_F16 = false);
    let np_all = || sp!(HAS_W = true, HAS_B = true, STATS = true, COLS = 1);
    let nbop = || sp!(RMS = false, PAIRS = true, HAS_W = true, VEC4 = true);
    let ba_on = || sp!(ACT = 0, HAS_BIAS = true, VEC4 = true);
    let fdr_es = || sp!(R = 16, CE = 8);

    check_cases!(true;
        ["conv2d_depthwise"] => [
            sp!(KH = 3, KW = 3, SW = 2, DH = 1, DW = 1),
            sp!(KH = 7, KW = 7, SH = 1, SW = 1, DH = 1, DW = 1, ROWS = 4, VEC4 = true), sp!(KH = 1, KW = 49, ROWS = 4),
            sp!(KH = 31, KW = 31, SW = 1, DH = 1, DW = 1),
        ],
        ["conv2d_depthwise_grad"] => [
            sp!(KH = 7, KW = 7, MODE = 1, ROWS = 4, VEC4 = true, sg), sp!(KH = 7, KW = 7, MODE = 1, sg),
            sp!(KH = 5, KW = 5, SH = 1, SW = 1, DH = 1, DW = 1, MODE = 0, ROWS = 4, VEC4 = true),
            sp!(KH = 3, KW = 3, SH = 2, SW = 2, DH = 1, DW = 1, MODE = 0, S2 = true, VEC2_OUT = true),
            sp!(KH = 99, KW = 99, MODE = 0),
        ],
        ["norm_fwd"] => [
            sp!(base ln_v4(), sg), sp!(base ln_v4(), WARP_ROW = true, COLS = 3, sg),
            sp!(base ln_v4(), WARP_ROW = true, COLS = 8, f16, sg), sp!(base ln_v4(), WARP_ROW = true, COLS = 8, sg),
            sp!(base rms_c(), VEC4 = true, WARP_ROW = true, COLS = 6, sg),
            sp!(base rms_c(), VEC4 = false, WARP_ROW = true, COLS = 8, f16, sg),
            sp!(base rms_c(), VEC4 = false, WARP_ROW = true, COLS = 8, F16_ROW = true, f16, sg),
            sp!(base ln_v4(), W_F16 = true, B_F16 = true, WARP_ROW = true, COLS = 3, F16_ROW = true, f16, sg),
        ],
        ["norm_bwd_dx"] => [sp!(RMS = true, HAS_W = true, VEC4 = true, CACHE = true)],
        ["norm_bwd_dwb"] => [sp!(RMS = false, VEC4 = true)],
        ["norm_bwd_param"] => [sp!(RMS = true, VEC4 = false, MODE = 0)],
        ["norm_adaln_fwd"] => [
            sp!(HAS_W = false, HAS_B = false, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, SC_F16 = true, SH_F16 = true, f16, sg),
            sp!(
                HAS_W = false, HAS_B = false, HAS_SC = true, HAS_SH = true, VEC4 = true, CACHE = true, SC_F16 = true, SH_F16 = true,
                WARP_ROW = true, COLS = 3, F16_ROW = true, f16, sg,
            ),
        ],
        ["norm_res_fwd"] => [
            sp!(base nr_all(), WARP_ROW = true, COLS = 3, sg),
            sp!(base nr_all(), WRITE_X = false, WARP_ROW = true, COLS = 8, F16_ROW = true, X_F16 = true, Y_F16 = true, f16, sg),
            sp!(base nr_all(), WARP_ROW = true, COLS = 6, sg),
            sp!(base nr_af(), D_F16 = true, Y_F16 = true, f16, nosg),
        ],
        ["norm_res_train_fwd"] => [
            sp!(base nr_af(), WARP_ROW = true, COLS = 3, D_F16 = true, Y_F16 = true, f16, sg),
            sp!(ADALN = false, WRITE_X = true, HAS_DB = false, HAS_GATE = false, HAS_SC = false, HAS_SH = false, VEC4 = false, CACHE = false, nosg),
        ],
        ["gated_res_add"] => [
            sp!(NCHW = false, HAS_DB = false, HAS_GATE = true, VEC4 = true),
            sp!(NCHW = true, HAS_DB = false, HAS_GATE = true, VEC4 = true, X_F16 = true, D_F16 = true, Y_F16 = true, f16),
        ],
        ["gated_res_bwd_dd"] => [sp!(HAS_GATE = true, VEC4 = true, DD_F16 = true, f16), sp!(HAS_GATE = false, VEC4 = false)],
        ["gated_res_bwd"] => [
            sp!(base gr_bwd(), D_F16 = true, DD_F16 = true, f16),
            sp!(NEED_DD = false, NEED_DB = false, NEED_GATE = true, HAS_DB = false, HAS_GATE = false, VEC4 = false),
        ],
        ["split_col_sum_finish"] => [sp!(MODE = 1, VEC4 = false), sp!(MODE = 3, VEC4 = true)],
        ["norm_res_bwd_dx"] => [
            sp!(HAS_W = true, VEC4 = true, CACHE = true, WARP_ROW = true, G_F16 = true, f16, sg),
            sp!(HAS_W = false, VEC4 = false, CACHE = false, nosg),
        ],
        ["norm_res_bwd_dwb"] => [sp!(MODE = 3, VEC4 = true, G_F16 = true, f16), sp!(MODE = 2, VEC4 = false)],
        ["norm_bwd_one_pass"] => [
            sp!(base nbop(), COLS = 3, G_F16 = true, f16, sg),
            sp!(RMS = true, PAIRS = false, HAS_W = false, VEC4 = false, COLS = 8, sg),
        ],
        ["norm_planes_fwd"] => [
            sp!(base np_all(), X_F16 = true, Y_F16 = true, f16, sg),
            sp!(HAS_W = false, HAS_B = false, STATS = false, COLS = 8, X_F16 = true, f16, sg),
        ],
        ["norm_planes_bwd"] => [
            sp!(HAS_W = true, COLS = 1, X_F16 = true, G_F16 = true, f16, sg),
            sp!(HAS_W = false, COLS = 8, X_F16 = true, f16, sg),
        ],
        ["vit_qkv_split"] => [sp!(WINDOWED = false, VEC4 = true, f16), sp!(WINDOWED = true, VEC4 = false)],
        ["vit_qkv_pack_bias_bwd"] => [
            sp!(WINDOWED = false, VEC4 = true, G_F16 = true, T_F16 = true, f16),
            sp!(WINDOWED = true, VEC4 = true, T_F16 = true, f16),
            sp!(WINDOWED = true, VEC4 = false),
        ],
        ["vit_qkv_split_bias"] => [sp!(WINDOWED = true, VEC4 = true, T_F16 = true, f16), sp!(WINDOWED = false, VEC4 = false)],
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
        ["bias_act_fwd"] => [
            sp!(base ba_on(), X_F16 = true, Y_F16 = true, f16),
            sp!(ACT = 1, HAS_BIAS = false, VEC4 = false),
            sp!(ACT = 1, HAS_BIAS = true, VEC4 = true, X_F16 = true, f16),
        ],
        ["bias_act_bwd_dx"] => [sp!(base ba_on(), G_F16 = true, X_F16 = true, f16), sp!(ACT = 1, HAS_BIAS = false, VEC4 = false)],
        ["bias_act_bwd"] => [sp!(ACT = 0, NEED_DX = true, VEC4 = true, G_F16 = true, X_F16 = true, f16), sp!(ACT = 1, NEED_DX = false, VEC4 = false)],
        ["softmax_bias_mask_fwd"] => [
            sp!(HAS_MASK = false, VEC4 = true, CACHE = true, WARP_ROW = true, sg),
            sp!(HAS_MASK = true, VEC4 = false, CACHE = true, nosg),
            sp!(HAS_MASK = true, VEC4 = true, CACHE = false, sg),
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
        ["bn_band_fwd", "bn_band_bwd"] => [sp!(ACT = 1, VEC4 = true, f16, sg), sp!(ACT = 1, VEC4 = true, STRIDED = true, nosg)],
        ["bn_band_stats"] => [sp!(RUNNING = true, sg), sp!(RUNNING = false, nosg)],
        ["bn_band_sums"] => [sp!(sg), sp!(nosg)],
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
            sp!(base cg(64, 128), DOUBLE_BUF = false, TRANS_B = true, B_COL = true),
            sp!(base cg(128, 64), CONV_MODE = 1, DOUBLE_BUF = false),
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
        ["gather_vec4"] => [sp!(IDX64 = true)],
        ["index_order"] => [sp!(FIRST = true, IDX64 = false), sp!(FIRST = false, IDX64 = true)],
        ["index_add"] => [sp!(VEC4 = true, IDX64 = false), sp!(VEC4 = false, IDX64 = true)],
        ["gather_last_shared"] => [sp!(VEC4 = false), sp!(VEC4 = true)],
        ["gather_last_shared_bwd_mark"] => [sp!(DIRECT = false), sp!(DIRECT = true)],
        ["gather_last_shared_bwd_accum"] => [sp!(DIRECT = false, C4 = false), sp!(DIRECT = true, C4 = false), sp!(DIRECT = true, C4 = true)],
        ["upsample_2x_vec4", "pool_2x2_s2_vec4", "avg_2x2_s2_bwd_vec4"] => [sp!(f16)],
        ["letterbox_prefilter", "muon_s8", "muon_normuon_rowsq"] => [sp!()],
        ["adaptive_gap_bwd"] => [sp!(VEC4 = true)],
        ["rgb8_hwc_to_chw_norm"] => [sp!(VEC4 = true), sp!(VEC4 = true, BIAS = true, f16), sp!(VEC4 = false, BIAS = true)],
        ["conv_halo_silu", "conv_halo_silu_res"] => [sp!(MODE = 0), sp!(MODE = 5)],
        ["conv_halo_out3", "conv_halo_out3_tanh"] => [sp!(), sp!(f16)],
        ["conv_halo_up2x"] => [sp!(HAS_BIAS = true), sp!(HAS_BIAS = false, f16)],
        ["conv_split_finish"] => [sp!(S = 8)],
        ["conv_split_finish_res"] => [sp!(S = 4, HAS_RESIDUAL = true)],
        ["conv_up2x_split_finish"] => [sp!(S = 4, HAS_BIAS = true)],
        ["gemm_thin"] => [
            sp!(base gt1(), VEC = true, CHECK_M = false, BIAS_KIND = 0, sg),
            sp!(ROWS = 4, WARPS = 2, VEC = false, CHECK_M = true, BIAS_KIND = 2, ACT = 2, IN_F16 = true, OUT_F16 = true, f16, nosg),
            sp!(ROWS = 8, WARPS = 2, VEC = true, CHECK_M = false, BIAS_KIND = 1, ACT = 0, IN_F16 = true, OUT_F16 = false, f16, sg),
        ],
        ["gemm_split_finish"] => [sp!(base gsf4(), BIAS_KIND = 0), sp!(S = 8, VEC = false, BIAS_KIND = 2, ACT = 2, OUT_F16 = true, f16)],
        ["gemm_split_finish_res"] => [sp!(S = 4, VEC = true, BIAS_KIND = 1, ACT = 0, HAS_RESIDUAL = true, OUT_F16 = true, f16)],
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
        ["cast_f16_vec4", "cast_u8_vec4", "cast_transpose_vec4"] => [sp!(TO_F16 = true)],
        ["u8_to_float_scale"] => [sp!(VEC4 = true, f16)],
        ["tal_decode"] => [sp!(R = 16, VEC4 = true, BOX_F16 = false), sp!(R = 2, VEC4 = false, BOX_F16 = true, f16)],
        ["tal_topk"] => [sp!(K = 64, WG = 16), sp!(K = 10, WG = 128, HAS_STAL = true), sp!(K = 10, WG = 128, CLS_F16 = true, f16)],
        ["tal_targets"] => [sp!(K = 10, K2 = 0), sp!(K = 10, K2 = 1, HAS_WEIGHTS = true), sp!(K = 10, K2 = 0, HAS_STAL = true)],
        ["tal_stal_rescue"] => [sp!(K = 10), sp!(K = 7, HAS_WEIGHTS = true)],
        ["det_box"] => [
            sp!(R = 16, K = 10),
            sp!(R = 16, K = 10, MODE = 1, BOX_KIND = 2, HAS_NWD = true, HAS_OT = true, HAS_CRPS = true, SAFE_SPLIT = true),
            sp!(R = 2, K = 1, MODE = 0, BOX_KIND = 1, HAS_OT = false, SAFE_SPLIT = false),
            sp!(R = 16, K = 10, MODE = 1, BOX_F16 = true, f16),
        ],
        ["det_bce_fwd", "det_bce_fwd_cw"] => [sp!(KIND = 0, FOCAL = true, VEC4 = true, CLS_F16 = true, f16, sg), sp!(KIND = 2, FOCAL = false, nosg)],
        ["det_bce_bwd", "det_bce_bwd_cw"] => [
            sp!(KIND = 1, FOCAL = true, VEC4 = false, CLS_F16 = false),
            sp!(KIND = 0, VEC4 = true, CLS_F16 = true, f16),
        ],
        ["det_dfl_stats"] => [sp!(f16, R = 16, MOMENTS = true, ENT = true)],
        ["detect"] => [sp!(f16, R = 16), sp!(f16, R = 16, STATS_MASK = 3)],
        ["sites_decode"] => [sp!(R = 16), sp!(R = 16, STATS_MASK = 1), sp!(f16, R = 0, STATS_MASK = 2)],
        ["sites_decode_iou"] => [sp!(R = 16), sp!(f16, R = 0), sp!(f16, R = 16, STATS_MASK = 3)],
        ["det_candidates_iou"] => [sp!(IOU_F16 = false), sp!(IOU_F16 = true)],
        ["det_iou_fwd"] => [sp!(R = 16, K = 10, IOU_F16 = false, BOX_F16 = false), sp!(R = 16, K = 10, IOU_F16 = true, BOX_F16 = false, f16)],
        ["det_iou_bwd"] => [sp!(R = 32, K = 64, IOU_F16 = true, BOX_F16 = true, f16)],
        ["det_golsd_fwd"] => [
            sp!(R = 16, K = 10, EARLY_F16 = false, FINAL_F16 = false),
            sp!(R = 16, K = 10, EARLY_F16 = true, FINAL_F16 = false, f16),
        ],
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
        ["adagn_act"] => [
            sp!(VEC4 = true, HW_VEC4 = true, CACHE = true, HAS_FS = true, ACT = 2, f16, sg),
            sp!(VEC4 = false, HW_VEC4 = false, CACHE = false, ACT = 0, nosg),
        ],
        ["qk_rmsnorm_rope2d"] => [sp!(GRP = 16, CACHE = true, HAS_W = true, X_F16 = true, f16), sp!(GRP = 256, CACHE = false, HAS_W = false)],
        ["channel_scale_f32_gate"] => [sp!(VEC4 = true, PACKED_HALF = false, f16), sp!(PACKED_HALF = true)],
        ["channel_scale_f32_gate_bwd"] => [sp!(VEC4 = true, NEED_DX = true, f16, sg), sp!(VEC4 = false, NEED_DX = false)],
        ["fdr_summary"] => [
            sp!(IN_PACKED_HALF = false, IN_F16 = true, OUT_F16 = true, R = 16, f16),
            sp!(IN_PACKED_HALF = true, IN_F16 = false, OUT_F16 = false, R = 0),
        ],
        ["fdr_summary_bwd"] => [
            sp!(IN_F16 = true, GRAD_F16 = true, R = 16, f16),
            sp!(IN_F16 = false, GRAD_F16 = false, R = 0),
            sp!(IN_F16 = true, GRAD_F16 = false, R = 32, f16),
        ],
        ["fdr_edge_sample_fwd"] => [
            sp!(FEAT_F16 = false, OFF_F16 = false),
            sp!(FEAT_F16 = true, OFF_F16 = false, f16),
            sp!(FEAT_F16 = true, OFF_F16 = true, f16),
        ],
        ["fdr_edge_sample_bwd"] => [
            sp!(FEAT_F16 = false, OFF_F16 = false, GRAD_F16 = false),
            sp!(FEAT_F16 = true, OFF_F16 = true, GRAD_F16 = true, f16),
            sp!(FEAT_F16 = true, OFF_F16 = false, GRAD_F16 = true, f16),
        ],
        ["fdr_edge_summary_fwd"] => [
            sp!(ACT_F16 = true, R = 16, CE = 16, SAVE_OFF = true, f16),
            sp!(ACT_F16 = false, R = 0, CE = 64, SAVE_OFF = false),
        ],
        ["fdr_edge_summary_bwd"] => [
            sp!(ACT_F16 = true, R = 16, CE = 16, f16),
            sp!(ACT_F16 = false, R = 0, CE = 1),
            sp!(ACT_F16 = false, R = 32, CE = 8),
        ],
        ["fdr_edge_feat_bwd"] => [
            sp!(CC = 16, FEAT_F16 = true, OFF_F16 = false, GRAD_F16 = true, f16),
            sp!(CC = 1, FEAT_F16 = false, OFF_F16 = false, GRAD_F16 = false),
        ],
        ["fdr_half_sum"] => [sp!(VEC4 = true, f16), sp!(VEC4 = false, f16)],
        ["fdr_dwfilm_pack"] => [sp!(P_F16 = false), sp!(P_F16 = true, f16)],
        ["fdr_dwfilm_fwd"] => [sp!(VEC4 = true, HAS_CTX = true, ACT_F16 = true, f16), sp!(VEC4 = false, HAS_CTX = false, ACT_F16 = false)],
        ["fdr_dwfilm_bwd"] => [sp!(VEC4 = true, HAS_CTX = true, ACT_F16 = true, f16, sg), sp!(VEC4 = false, HAS_CTX = false, ACT_F16 = false)],
        ["fdr_dwfilm_reduce"] => [sp!(), sp!(sg)],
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
            sgb_f32(0),
            sp!(P_MODE = 1, W1_F16 = true, B1_F16 = false, W2_F16 = true, f16),
            sp!(P_MODE = 2, W1_F16 = true, B1_F16 = true, W2_F16 = true, f16),
        ],
        ["sparse_geo_bias_bwd_boxes"] => [
            sp!(base sgb_f32(0), GRAD_F16 = false),
            sp!(P_MODE = 2, W1_F16 = true, B1_F16 = true, W2_F16 = false, GRAD_F16 = true, f16),
        ],
        ["sparse_geo_bias_bwd_params_part"] => [
            sp!(base sgb_f32(0), H_WIDE = false, GRAD_F16 = false),
            sp!(P_MODE = 2, H_WIDE = true, W1_F16 = false, B1_F16 = false, W2_F16 = true, GRAD_F16 = true, f16),
        ],
        ["sparse_geo_bias_bwd_params_reduce"] => [
            sp!(NEED_W1 = true, NEED_B1 = true, NEED_W2 = true, W1_F16 = false, B1_F16 = false, W2_F16 = false),
            sp!(NEED_W1 = false, NEED_B1 = false, NEED_W2 = true, W1_F16 = false, B1_F16 = false, W2_F16 = true, f16),
        ],
        ["sparse_cdn_decode_fwd", "sparse_cdn_decode_bwd"] => [
            sp!(R = 0, HAS_MARGIN = false),
            sp!(R = 16, HAS_MARGIN = true),
            sp!(R = 32, HAS_MARGIN = false),
        ],
        ["sparse_cdn_box_fwd"] => [sp!(R = 16, HAS_MARGIN = false, HAS_IOU = false), sp!(R = 0, HAS_MARGIN = true, HAS_IOU = true)],
        ["sparse_cdn_box_bwd"] => [
            sp!(R = 16, HAS_MARGIN = false, HAS_IOU = false, NEED_BOX = true, NEED_IOU = false),
            sp!(R = 16, HAS_MARGIN = true, HAS_IOU = true, NEED_BOX = true, NEED_IOU = true),
            sp!(R = 8, HAS_MARGIN = false, HAS_IOU = true, NEED_BOX = false, NEED_IOU = true),
        ],
        ["sparse_cdn_cls_fwd", "sparse_cdn_cls_bwd"] => [
            cdn_cls(0, 0, 0, false),
            cdn_cls(0, 3, 0, true),
            cdn_cls(1, 2, 0, true),
            cdn_cls(2, 3, 3, true),
        ],
        ["sparse_cdn_reduce_sum"] => [sp!()],
        ["fdr_film_silu_fwd"] => [
            sp!(VEC4 = true, H_F16 = true, G_F16 = false, B_F16 = false, f16),
            sp!(VEC4 = false, H_F16 = false, G_F16 = false, B_F16 = false),
        ],
        ["fdr_film_silu_bwd_dx_part"] => [
            sp!(VEC4 = true, H_F16 = true, DY_F16 = true, G_F16 = false, B_F16 = false, NEED_DH = true, NEED_PARAM = true, f16, sg),
            sp!(VEC4 = false, H_F16 = false, DY_F16 = false, G_F16 = false, B_F16 = false, NEED_DH = true, NEED_PARAM = false),
        ],
        ["fdr_film_silu_bwd_reduce"] => [
            sp!(G_F16 = false, B_F16 = false, NEED_DG = true, NEED_DB = true, sg),
            sp!(G_F16 = true, B_F16 = false, NEED_DG = true, NEED_DB = false, f16),
        ],
        ["conv1x1_sites_add"] => [
            sp!(PACKED_HALF = false, BASE_MODE = 1, HAS_BIAS = true, f16),
            sp!(PACKED_HALF = true, BASE_MODE = 2, HAS_BIAS = false),
        ],
        ["ws_repconv_fold_fwd", "ws_repconv_fold_bwd"] => [sp!(HAS_GAMMA_ID = true, f16), sp!(HAS_GAMMA_ID = false)],
        ["cwd_fwd"] => [sp!(S_F16 = true, T_F16 = true, VEC4 = true, CACHE_N = 4, f16, sg)],
        ["cwd_bwd"] => [sp!(S_F16 = false, T_F16 = true, VEC4 = false, CACHE_N = 0, f16, nosg)],
        ["vfm_fwd"] => [sp!(P_F16 = true, T_F16 = false, M_F16 = false, VEC4 = true, f16, sg)],
        ["vfm_bwd"] => [sp!(P_F16 = true, T_F16 = true, M_F16 = false, VEC4 = true, f16)],
        ["flash_attn_fwd_coop", "flash_attn_fwd_coop_lse", "flash_attn_fwd_coop_mask", "flash_attn_fwd_coop_mask_lse"] => [
            fa_c(64, 64, 32, false, true),
            fa_c(32, 16, 64, true, false),
        ],
        ["flash_attn_fwd_scalar", "flash_attn_fwd_scalar_lse", "flash_attn_fwd_scalar_mask", "flash_attn_fwd_scalar_mask_lse"] => [
            sp!(base fa_s(4, 32, 32, false, false, true), RR = 2, sg),
            sp!(base fa_s(6, 32, 16, true, true, false), f16, nosg),
        ],
        ["flash_attn_fwd_gen", "flash_attn_fwd_gen_lse", "flash_attn_fwd_gen_mask", "flash_attn_fwd_gen_mask_lse"] => [
            sp!(X_F16 = false, CAUSAL = false, OUT_BNHD = true), sp!(X_F16 = true, CAUSAL = true, OUT_BNHD = false, f16),
        ],
        ["flash_attn_bwd_d", "flash_attn_bwd_d_ld", "flash_attn_bwd_d_copy", "flash_attn_bwd_d_ld_copy"] => [
            sp!(GRP = 16, VEC4 = true, X_F16 = true, OUT_BNHD = true, f16, sg),
        ],
        ["flash_attn_bwd_dq_coop"] => [
            sp!(HD = 64, OUTER = 64, CAUSAL = false, OUT_BNHD = true, HAS_KEY_MASK = true, f16, coop, sg),
            sp!(HD = 128, OUTER = 64, CAUSAL = false, OUT_BNHD = true, f16, coop, sg),
        ],
        ["flash_attn_bwd_dkv_coop"] => [
            sp!(HD = 64, OUTER = 32, CAUSAL = true, OUT_BNHD = false, NEED_DK = true, NEED_DV = true, HAS_KEY_MASK = true, f16, coop, sg),
        ],
        ["flash_attn_bwd_dq_scalar"] => [sp!(base fa_s(4, 32, 32, false, false, true), RR = 2, HAS_KEY_MASK = true, sg)],
        ["flash_attn_bwd_dkv_scalar"] => [
            sp!(base fa_s(4, 16, 16, true, false, true), NEED_DK = false, NEED_DV = true, HAS_KEY_MASK = true, f16, nosg),
            sp!(base fa_s(8, 32, 32, true, false, true), RR = 1, NEED_DK = true, NEED_DV = true, f16, sg),
        ],
        ["flash_attn_bwd_dq_gen"] => [sp!(X_F16 = false, CAUSAL = true, OUT_BNHD = false, HAS_KEY_MASK = true)],
        ["flash_attn_bwd_dkv_gen"] => [sp!(X_F16 = true, CAUSAL = false, OUT_BNHD = true, NEED_DK = true, NEED_DV = false, HAS_KEY_MASK = true, f16)],
    );

    check_cases!(false;
        ["conv_halo_silu", "conv_halo_silu_res"] => [sp!(), sp!(MODE = false), sp!(MODE = 6)],
        ["conv_halo_up2x"] => [sp!(), sp!(HAS_BIAS = 1)],
        ["conv_split_finish"] => [sp!(S = u32::MAX), sp!(S = 9), sp!(S = 4, HAS_RESIDUAL = true)],
        ["conv_split_finish_res"] => [sp!(S = 9, HAS_RESIDUAL = true), sp!(S = 4)],
        ["conv_up2x_split_finish"] => [sp!(S = 9)],
        ["gemm_thin"] => [
            sp!(base gt1(), ROWS = 0), sp!(base gt1(), ROWS = 3), sp!(base gt1(), WARPS = 4),
            sp!(base gt1(), BIAS_KIND = 3), sp!(base gt1(), BIAS_KIND = true),
            sp!(ROWS = 1, WARPS = 2, IN_F16 = false, OUT_F16 = false),
            sp!(base gt1(), ACT = true), sp!(base gt1(), OUT_F16 = true), sp!(base gt1(), IN_F16 = true),
        ],
        ["gemm_split_finish"] => [
            sp!(base gsf4(), S = 1), sp!(base gsf4(), S = 9), sp!(S = 4, VEC = true, OUT_F16 = false),
            sp!(base gsf4(), ACT = true), sp!(base gsf4(), HAS_RESIDUAL = true),
            sp!(base gsf4(), BIAS_KIND = 3), sp!(base gsf4(), OUT_F16 = true), sp!(base gsf4(), sg),
        ],
        ["gemm_split_finish_res"] => [
            gsf4(), sp!(base gsf4(), S = 9, HAS_RESIDUAL = true),
            sp!(S = 4, VEC = true, HAS_RESIDUAL = true, OUT_F16 = false), sp!(base gsf4(), HAS_RESIDUAL = true, sg),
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
        ["pool"] => [
            sp!(TILED = true, MODE = 0, KH = 5, KW = 5),
            sp!(TILED = true, MODE = 2, KH = 5, KW = 5),
            sp!(PLANE_VEC4 = true, PLANE_CAP = 256, MODE = 0, KH = 5, KW = 5),
        ],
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
            sp!(KH = 10, KW = 5, ROWS = 4), sp!(KH = 3, KW = 3, SH = 2, SW = 1, ROWS = 4), sp!(KH = 3, KW = 3, ROWS = 5),
        ],
        ["conv2d_depthwise_grad"] => [
            sp!(KH = 8, KW = 8, MODE = 1), sp!(KH = 8, KW = 8, MODE = 0, ROWS = 4), sp!(KH = 0, KW = 3, MODE = 0, ROWS = 4),
            sp!(KH = 3, KW = 3, DW = 2, MODE = 1, ROWS = 4), sp!(KH = 3, KW = 3, SH = 1, SW = 1, MODE = 0, S2 = true),
        ],
        ["bn_fused_fwd"] => [sp!(REGS = 16), sp!(REGS = 4, WG = 128)],
        ["bn_fused_bwd"] => [sp!(REGS = 2), sp!(REGS = 8, WG = 512)],
        ["move_vec4"] => [sp!(MODE = 2), sp!(RANK = 9)],
        ["strided_transpose"] => [sp!(EB = 1), sp!(EB = 2)],
        ["gather_last_shared"] => [sp!(VEC4 = 1), sp!(VEC4 = true, f16), sp!(VEC4 = true, sg)],
        ["gather_last_shared_bwd_mark"] => [sp!(DIRECT = 1), sp!(DIRECT = true, f16), sp!(DIRECT = false, sg)],
        ["gather_last_shared_bwd_accum"] => [
            sp!(DIRECT = 1, C4 = false), sp!(DIRECT = false, C4 = 1), sp!(DIRECT = false, C4 = true),
            sp!(DIRECT = true, C4 = true, f16), sp!(DIRECT = false, C4 = false, sg),
        ],
        ["det_dfl_stats"] => [sp!(), sp!(R = 16), sp!(R = 0, MOMENTS = true, ENT = true), sp!(R = 33, MOMENTS = true, ENT = true)],
        ["detect", "sites_decode", "sites_decode_iou"] => [sp!(), sp!(R = 33), sp!(R = 16, STATS_MASK = 4)],
        ["detect"] => [sp!(R = 16, STATS_MASK = true)],
        ["det_candidates_iou", "det_aux_reduce", "cwd_combine", "vfm_combine"] => [sp!(f16)],
        ["det_iou_fwd"] => [
            sp!(),
            sp!(R = 1, K = 10),
            sp!(R = 33, K = 10),
            sp!(R = 16, K = 0),
            sp!(R = 16, K = 65),
            sp!(R = 16, K = 10, IOU_F16 = true),
        ],
        ["det_iou_bwd"] => [sp!(R = 16, K = 10, f16), sp!(R = 16, K = 10, sg), sp!(R = 16, K = 10, IOU_F16 = 1)],
        ["det_golsd_fwd"] => [
            sp!(),
            sp!(R = 1, K = 10),
            sp!(R = 33, K = 10),
            sp!(R = 16, K = 0),
            sp!(R = 16, K = 65),
            sp!(R = 16, K = 10, EARLY_F16 = true),
        ],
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
        ["topk_radix", "topk_merge"] => [
            sp!(),
            sp!(SORT_CAP = 512),
            sp!(LARGEST = true, SORT_CAP = true),
            sp!(LARGEST = true, SORT_CAP = i(512)),
            sp!(LARGEST = true, SORT_CAP = 512, f16),
        ],
        ["topk_radix"] => [sp!(LARGEST = true, SORT_CAP = 256)],
        ["topk_merge"] => [sp!(LARGEST = true, SORT_CAP = 0)],
        ["topk_split"] => [sp!(), sp!(LARGEST = 1), sp!(LARGEST = true, f16)],
        ["topk_bitonic_init"] => [sp!(), sp!(LARGEST = 1), sp!(LARGEST = true, sg)],
        ["topk_bitonic_local"] => [sp!(MERGE = 1), sp!(MERGE = true, f16)],
        ["topk_bitonic_step", "topk_finish"] => [sp!(sg), sp!(f16)],
        ["ew1", "scatter_vec4"] => [sp!(RANK = 9)],
        ["move"] => [sp!(EB = 0)],
        ["scatter"] => [sp!(RANK = 65536)],
        ["tal_decode"] => [sp!(), sp!(R = 33), sp!(R = 16, VEC4 = 4), sp!(R = 16, f16), sp!(R = 16, BOX_F16 = true), sp!(R = 16, sg)],
        ["det_bce_fwd", "det_bce_fwd_cw", "det_bce_bwd", "det_bce_bwd_cw"] => [
            sp!(KIND = 3),
            sp!(KIND = 0, FOCAL = 1),
            sp!(KIND = 0, f16),
            sp!(KIND = 0, CLS_F16 = true),
        ],
        ["det_bce_bwd", "det_bce_bwd_cw"] => [sp!(KIND = 0, sg)],
        ["tal_topk"] => [sp!(K = 65), sp!(K = 10, WG = 64, HAS_STAL = 1), sp!(K = 10, WG = 64, CLS_F16 = true)],
        ["tal_targets"] => [
            sp!(K = 0),
            sp!(K = 10, K2 = 65536),
            sp!(K = 10, HAS_WEIGHTS = 1),
            sp!(K = 10, HAS_STAL = 1),
            sp!(K = 10, K2 = 0, HAS_STAL = true, HAS_WEIGHTS = true),
        ],
        ["tal_stal_rescue"] => [sp!(K = 0), sp!(K = 65), sp!(K = 10, HAS_WEIGHTS = 1)],
        ["det_box"] => [
            sp!(R = 33),
            sp!(R = 1, K = 10),
            sp!(R = 16, K = 0),
            sp!(R = 16, K = 65),
            sp!(R = 16, K = 10, MODE = 2),
            sp!(R = 16, K = 10, BOX_KIND = 3),
            sp!(R = 16, K = 10, HAS_OT = 1),
            sp!(R = 2, K = 10, HAS_OT = true),
            sp!(R = 16, K = 10, BOX_F16 = true),
        ],
        ["norm_fwd"] => [sp!(RMS = true, WARP_ROW = true, COLS = 7, CACHE = true, sg)],
        ["norm_fwd", "norm_adaln_fwd"] => [
            sp!(WARP_ROW = true, COLS = 3, CACHE = true, nosg),
            sp!(WARP_ROW = true, COLS = 3, CACHE = false, sg),
            sp!(WARP_ROW = 1, CACHE = true, sg),
            sp!(WARP_ROW = true, CACHE = true, sg),
            sp!(WARP_ROW = true, COLS = 0, CACHE = true, sg),
            sp!(WARP_ROW = true, COLS = 9, CACHE = true, sg),
            sp!(COLS = 3, CACHE = true, sg),
            sp!(F16_ROW = true, CACHE = true, f16, sg),
            sp!(WARP_ROW = true, COLS = 3, F16_ROW = true, CACHE = true, sg),
        ],
        ["norm_res_fwd"] => [
            sp!(base nr_all(), WARP_ROW = true, COLS = 7, sg),
            sp!(base nr_all(), WARP_ROW = true, COLS = 3, F16_ROW = true, Y_F16 = true, f16, sg),
            sp!(),
            sp!(ADALN = true, WRITE_X = true, HAS_DB = true, HAS_GATE = true, HAS_SC = true, HAS_SH = true, VEC4 = true),
            sp!(base nr_all(), ADALN = 1), sp!(base nr_all(), WARP_ROW = true, COLS = 3, nosg),
            sp!(base nr_all(), CACHE = false, WARP_ROW = true, COLS = 3, sg),
            sp!(base nr_all(), X_F16 = true), sp!(base nr_all(), f16),
        ],
        ["norm_res_train_fwd"] => [sp!(base nr_af(), WRITE_X = false), sp!(base nr_af(), WARP_ROW = true, COLS = 3, nosg)],
        ["gated_res_add"] => [
            sp!(), sp!(NCHW = true, HAS_DB = true, HAS_GATE = true), sp!(base gr_on(), NCHW = 1),
            sp!(base gr_on(), NCHW = false, X_F16 = true), sp!(base gr_on(), NCHW = false, f16), sp!(base gr_on(), NCHW = false, sg),
        ],
        ["gated_res_bwd_dd"] => [
            sp!(),
            sp!(HAS_GATE = true, VEC4 = true, sg),
            sp!(HAS_GATE = true, VEC4 = true, G_F16 = true),
            sp!(HAS_GATE = true, VEC4 = true, f16),
        ],
        ["gated_res_bwd"] => [
            sp!(), sp!(NEED_DD = true, NEED_DB = false, NEED_GATE = false, HAS_DB = false, HAS_GATE = false, VEC4 = true),
            sp!(base gr_bwd(), sg), sp!(base gr_bwd(), D_F16 = true), sp!(base gr_bwd(), f16),
        ],
        ["split_col_sum_finish"] => [
            sp!(),
            sp!(MODE = 0, VEC4 = true),
            sp!(MODE = 4, VEC4 = true),
            sp!(MODE = 1, VEC4 = true, f16),
            sp!(MODE = 1, VEC4 = true, sg),
        ],
        ["norm_res_bwd_dx"] => [
            sp!(), sp!(HAS_W = true, VEC4 = true, CACHE = true, WARP_ROW = true, nosg),
            sp!(HAS_W = true, VEC4 = true, CACHE = false, WARP_ROW = true, sg),
            sp!(HAS_W = true, VEC4 = true, CACHE = true, G_F16 = true), sp!(HAS_W = true, VEC4 = true, CACHE = true, f16),
        ],
        ["norm_res_bwd_dwb"] => [
            sp!(),
            sp!(MODE = 0, VEC4 = true),
            sp!(MODE = 4, VEC4 = true),
            sp!(MODE = 3, VEC4 = true, sg),
            sp!(MODE = 3, VEC4 = true, G_F16 = true),
            sp!(MODE = 3, VEC4 = true, f16),
        ],
        ["norm_bwd_one_pass"] => [
            sp!(),
            sp!(base nbop(), COLS = 0, sg),
            sp!(base nbop(), COLS = 9, sg),
            sp!(base nbop(), COLS = 3),
            sp!(base nbop(), RMS = true, COLS = 3, sg),
            sp!(base nbop(), COLS = 3, f16, sg),
        ],
        ["norm_planes_fwd"] => [
            sp!(), sp!(base np_all(), COLS = 9, X_F16 = true, f16, sg), sp!(base np_all(), X_F16 = true, f16),
            sp!(base np_all(), sg), sp!(base np_all(), X_F16 = true, WARPS = 8, f16, sg),
        ],
        ["norm_planes_bwd"] => [
            sp!(),
            sp!(HAS_W = true, COLS = 0, X_F16 = true, f16, sg),
            sp!(HAS_W = true, COLS = 1, X_F16 = true, f16),
            sp!(HAS_W = true, COLS = 1, sg),
        ],
        ["vit_qkv_split"] => [sp!(), sp!(WINDOWED = true), sp!(WINDOWED = false, VEC4 = true, sg)],
        ["vit_qkv_pack_bias_bwd"] => [
            sp!(WINDOWED = true),
            sp!(WINDOWED = false, VEC4 = true, sg),
            sp!(WINDOWED = true, VEC4 = true, T_F16 = true),
            sp!(WINDOWED = true, VEC4 = true, f16),
        ],
        ["vit_qkv_split_bias"] => [sp!(WINDOWED = true), sp!(WINDOWED = true, VEC4 = true, T_F16 = true), sp!(WINDOWED = true, VEC4 = true, f16)],
        ["vit_qkv_pack_bwd"] => [
            sp!(), sp!(WINDOWED = false, HAS_DQ = false, HAS_DK = false, HAS_DV = false, VEC4 = true),
            sp!(WINDOWED = false, HAS_DQ = true, HAS_DK = false, HAS_DV = false, VEC4 = true, sg),
        ],
        ["vit_win_unpart_fwd"] => [sp!(), sp!(VEC4 = true, sg)],
        ["vit_win_unpart_bwd"] => [sp!(), sp!(VEC4 = true, sg), sp!(VEC4 = true, G_F16 = true), sp!(VEC4 = true, f16)],
        ["bias_act_fwd"] => [
            sp!(),
            sp!(base ba_on(), ACT = 2),
            sp!(ACT = 0, HAS_BIAS = false, VEC4 = true, B_F16 = true, f16),
            sp!(base ba_on(), X_F16 = true),
            sp!(base ba_on(), f16),
            sp!(base ba_on(), sg),
        ],
        ["bias_act_bwd_dx"] => [
            sp!(),
            sp!(base ba_on(), ACT = 2),
            sp!(ACT = 0, HAS_BIAS = false, VEC4 = true, B_F16 = true, f16),
            sp!(base ba_on(), G_F16 = true),
            sp!(base ba_on(), f16),
            sp!(base ba_on(), sg),
        ],
        ["bias_act_bwd"] => [
            sp!(),
            sp!(ACT = 2, NEED_DX = true, VEC4 = true),
            sp!(ACT = 0, NEED_DX = true, VEC4 = true, G_F16 = true),
            sp!(ACT = 0, NEED_DX = true, VEC4 = true, f16),
            sp!(ACT = 0, NEED_DX = true, VEC4 = true, sg),
        ],
        ["softmax_bias_mask_fwd"] => [
            sp!(), sp!(HAS_MASK = false, VEC4 = true, CACHE = true, WARP_ROW = true, nosg),
            sp!(HAS_MASK = false, VEC4 = true, CACHE = false, WARP_ROW = true, sg), sp!(HAS_MASK = false, VEC4 = true, CACHE = true, f16),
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
        ["channel_scale_f32_gate_bwd"] => [sp!(), sp!(VEC4 = true), sp!(VEC4 = true, NEED_DX = 1)],
        ["fdr_summary"] => [
            sp!(),
            sp!(R = 1),
            sp!(R = 33),
            sp!(IN_PACKED_HALF = true, IN_F16 = true, R = 16, f16),
            sp!(IN_F16 = true, OUT_F16 = false, R = 16),
        ],
        ["fdr_summary_bwd"] => [
            sp!(),
            sp!(R = 1),
            sp!(R = 33),
            sp!(IN_F16 = true, GRAD_F16 = false, R = 16),
            sp!(IN_F16 = false, GRAD_F16 = false, R = 16, f16),
            sp!(IN_F16 = false, GRAD_F16 = false, R = 16, sg),
        ],
        ["fdr_edge_sample_fwd"] => [
            sp!(FEAT_F16 = true, OFF_F16 = false),
            sp!(FEAT_F16 = false, OFF_F16 = false, f16),
            sp!(FEAT_F16 = false, OFF_F16 = false, sg),
        ],
        ["fdr_edge_sample_bwd"] => [sp!(sg), sp!(FEAT_F16 = true), sp!(FEAT_F16 = 1), sp!(f16)],
        ["fdr_edge_summary_fwd", "fdr_edge_summary_bwd"] => [
            sp!(), sp!(R = 1, CE = 8), sp!(R = 33, CE = 8), sp!(R = 16, CE = 0), sp!(R = 16, CE = 65),
            sp!(base fdr_es(), sg), sp!(base fdr_es(), f16), sp!(base fdr_es(), ACT_F16 = true),
        ],
        ["fdr_edge_summary_fwd"] => [sp!(base fdr_es(), SAVE_OFF = 1)],
        ["fdr_edge_summary_bwd"] => [sp!(base fdr_es(), SAVE_OFF = true), sp!(base fdr_es(), SAVE_OFF = false)],
        ["fdr_half_sum"] => [sp!(f16), sp!(VEC4 = 1, f16), sp!(VEC4 = true), sp!(VEC4 = true, f16, sg)],
        ["fdr_edge_feat_bwd"] => [sp!(), sp!(CC = 0), sp!(CC = 3), sp!(CC = 32), sp!(CC = 16, sg), sp!(CC = 16, f16), sp!(CC = 16, GRAD_F16 = true)],
        ["fdr_dwfilm_pack"] => [sp!(P_F16 = true), sp!(f16), sp!(sg)],
        ["fdr_dwfilm_fwd"] => [sp!(VEC4 = 1), sp!(ACT_F16 = true), sp!(f16), sp!(sg)],
        ["fdr_dwfilm_bwd"] => [sp!(HAS_CTX = 1), sp!(ACT_F16 = true), sp!(f16)],
        ["fdr_dwfilm_reduce"] => [sp!(f16)],
        ["bilinear_pts_fwd"] => [sp!(FEAT_F16 = true), sp!(FEAT_F16 = false, f16), sp!(FEAT_F16 = false, sg)],
        ["bilinear_pts_bwd_coords"] => [
            sp!(NEED_PX = false, NEED_PY = false), sp!(NEED_PX = true, NEED_PY = true, sg),
            sp!(NEED_PX = true, NEED_PY = true, FEAT_F16 = true), sp!(NEED_PX = true, NEED_PY = true, f16),
        ],
        ["bilinear_pts_bwd_mark"] => [sp!(DIRECT = 1), sp!(DIRECT = true, f16), sp!(DIRECT = false, sg)],
        ["bilinear_pts_bwd_accum"] => [
            sp!(DIRECT = 1, C4 = false), sp!(DIRECT = false, C4 = true), sp!(DIRECT = true, C4 = true, sg),
            sp!(DIRECT = true, C4 = false, GRAD_F16 = true), sp!(DIRECT = true, C4 = false, f16),
        ],
        ["sparse_geo_bias_fwd"] => [sp!(), sp!(P_MODE = 3), sp!(P_MODE = 0, sg), sp!(P_MODE = 0, W1_F16 = true), sp!(P_MODE = 0, f16)],
        ["sparse_geo_bias_bwd_boxes"] => [sp!(), sp!(P_MODE = 3), sp!(P_MODE = 1, sg), sp!(P_MODE = 1, GRAD_F16 = true), sp!(P_MODE = 1, f16)],
        ["sparse_geo_bias_bwd_params_part"] => [
            sp!(), sp!(P_MODE = 3, H_WIDE = false), sp!(P_MODE = 0, H_WIDE = 1),
            sp!(P_MODE = 0, H_WIDE = false, sg), sp!(P_MODE = 0, H_WIDE = false, W2_F16 = true), sp!(P_MODE = 0, H_WIDE = false, f16),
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
        ["sparse_cdn_decode_fwd", "sparse_cdn_decode_bwd"] => [
            sp!(), sp!(R = 1, HAS_MARGIN = false), sp!(R = 33, HAS_MARGIN = false),
            sp!(R = 16, HAS_MARGIN = 1), sp!(R = 16, HAS_MARGIN = false, f16), sp!(R = 16, HAS_MARGIN = false, sg),
        ],
        ["sparse_cdn_box_fwd"] => [
            sp!(), sp!(R = 16, HAS_MARGIN = false), sp!(R = 1, HAS_MARGIN = false, HAS_IOU = false),
            sp!(R = 16, HAS_MARGIN = false, HAS_IOU = true, f16), sp!(R = 16, HAS_MARGIN = false, HAS_IOU = true, sg),
        ],
        ["sparse_cdn_box_bwd"] => [
            sp!(),
            sp!(R = 16, HAS_MARGIN = false, HAS_IOU = false, NEED_BOX = false, NEED_IOU = false),
            sp!(R = 16, HAS_MARGIN = false, HAS_IOU = false, NEED_BOX = false, NEED_IOU = true),
            sp!(R = 16, HAS_MARGIN = false, HAS_IOU = true, NEED_BOX = true, NEED_IOU = true, f16),
            sp!(R = 16, HAS_MARGIN = false, HAS_IOU = true, NEED_BOX = true, NEED_IOU = true, sg),
        ],
        ["sparse_cdn_cls_fwd", "sparse_cdn_cls_bwd"] => [
            sp!(), cdn_cls(3, 0, 0, false), cdn_cls(0, 4, 0, false), cdn_cls(0, 0, 1, false),
            cdn_cls(2, 0, 4, true), sp!(base cdn_cls(2, 2, 2, true), f16), sp!(base cdn_cls(2, 2, 2, true), sg),
        ],
        ["sparse_cdn_reduce_sum"] => [sp!(f16), sp!(sg)],
        ["fdr_film_silu_fwd"] => [sp!(VEC4 = true, H_F16 = true), sp!(VEC4 = true, f16), sp!(VEC4 = true, sg), sp!(VEC4 = 1)],
        ["fdr_film_silu_bwd_dx_part"] => [
            sp!(NEED_DH = false, NEED_PARAM = false),
            sp!(NEED_DH = true, NEED_PARAM = false, sg),
            sp!(H_F16 = true, NEED_DH = true, NEED_PARAM = true),
            sp!(NEED_DH = true, NEED_PARAM = true, f16),
        ],
        ["fdr_film_silu_bwd_reduce"] => [
            sp!(NEED_DG = false, NEED_DB = false),
            sp!(G_F16 = true, NEED_DG = true, NEED_DB = false),
            sp!(NEED_DG = true, NEED_DB = true, f16),
            sp!(NEED_DG = 1, NEED_DB = true),
        ],
        ["conv1x1_sites_add"] => [sp!(), sp!(BASE_MODE = 3), sp!(PACKED_HALF = true, BASE_MODE = 1, f16)],
        ["ws_repconv_fold_fwd", "ws_repconv_fold_bwd"] => [sp!(HAS_GAMMA_ID = 1)],
        ["rgb8_hwc_to_chw_norm"] => [sp!(BIAS = 1), sp!(VEC4 = 1)],
        ["cwd_fwd"] => [sp!(CACHE_N = 3), sp!(S_F16 = true, T_F16 = false, CACHE_N = 1)],
        ["cwd_bwd"] => [sp!(CACHE_N = 8, f16, S_F16 = true)],
        ["vfm_fwd"] => [sp!(P_F16 = true, T_F16 = false, M_F16 = false)],
        ["vfm_bwd"] => [sp!(P_F16 = false, T_F16 = false, M_F16 = false, sg)],
        ["flash_attn_fwd_coop", "flash_attn_fwd_coop_mask"] => [
            fa_c(24, 16, 32, false, false),
            sp!(HD = 64, BR = 16, BC = 32, CAUSAL = false, OUT_BNHD = false, f16, sg),
            fa_c(64, 16, 64, false, false),
        ],
        ["flash_attn_fwd_scalar", "flash_attn_fwd_scalar_mask"] => [
            sp!(base fa_s(5, 16, 16, false, false, false), RR = 1, sg),
            sp!(base fa_s(4, 16, 32, false, false, false), sg),
            sp!(base fa_s(4, 32, 32, false, false, false), RR = 4, sg),
            sp!(base fa_s(4, 16, 16, false, false, false), RR = 1, nosg),
            sp!(base fa_s(4, 16, 32, false, false, false), nosg),
        ],
        ["flash_attn_bwd_d", "flash_attn_bwd_d_ld", "flash_attn_bwd_d_copy", "flash_attn_bwd_d_ld_copy"] => [
            sp!(GRP = 256, VEC4 = true, X_F16 = false, OUT_BNHD = false, sg),
        ],
        ["flash_attn_bwd_dq_coop"] => [
            sp!(HD = 64, OUTER = 64, CAUSAL = false, OUT_BNHD = true, HAS_KEY_MASK = 1, f16, coop, sg),
            sp!(HD = 128, OUTER = 48, CAUSAL = false, OUT_BNHD = true, f16, coop, sg),
            sp!(HD = 64, OUTER = 64, DOUBLE_BUF = false, CAUSAL = false, OUT_BNHD = true, f16, coop, sg),
        ],
        ["flash_attn_bwd_dkv_coop"] => [sp!(HD = 64, OUTER = 32, CAUSAL = false, OUT_BNHD = true, NEED_DK = false, NEED_DV = false, f16, coop, sg)],
        ["flash_attn_bwd_dq_scalar"] => [
            sp!(base fa_s(4, 32, 16, false, false, true), nosg),
            sp!(base fa_s(6, 32, 32, false, false, true), RR = 1, sg),
            sp!(base fa_s(8, 32, 32, false, false, true), RR = 1, sg),
        ],
        ["flash_attn_bwd_dkv_gen"] => [sp!(X_F16 = false, CAUSAL = false, OUT_BNHD = true, NEED_DK = false, NEED_DV = false)],
        ["optim_many_hetero"] => [
            sp!(MODE = 1, NS = 1, J = 4, VEC4 = true),
            sp!(MODE = 5, NS = 1, J = 4, VEC4 = true),
            sp!(MODE = 7, NS = 1, J = 4, VEC4 = true),
            sp!(MODE = 2, NS = 2, J = 4, VEC4 = true),
        ],
    );
}
