//! Unified GPU integration test suite (one compiled binary for fast linking and zero harness duplication).

mod amp_and_rope2d;
mod amp_shadow_and_oom;
mod bias_act;
mod bilinear_pts;
mod cdn_loss;
mod common;
mod conv_add;
mod conv_cat_train;
mod conv_up2x;
mod coop_small_n;
mod det_box_spec;
mod detect_aux;
mod detect_iou;
mod distill_feat;
mod fdr_refine;
mod fdr_train;
mod flash_attn;
mod flash_attn_edges;
mod flash_attn_key_mask;
mod fused_world_ops;
mod group_norm_split;
mod inline_dfl_sppf_upcat;
mod norm_residual;
mod optim_fused;
mod peak_suppress;
mod pool_plan_vram;
mod precompile_exit;
mod qkv_rope;
mod sparse_gather;
mod sparse_geo_bias;
mod vit_qkv_bias;
mod vit_train_ops;
mod ws_repconv;

pub(crate) use common::*;
