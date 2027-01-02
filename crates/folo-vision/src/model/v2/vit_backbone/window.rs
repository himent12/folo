//! ViTDet windowed attention grid resolution, key-padding mask construction, and bounded LRU
//! device caching for [`super::VitBlock`] and [`super::VitStaBackbone`].

use std::sync::{Arc, RwLock};

use folo_core::{Device, Tensor};
use folo_nn::Result;

use super::super::token_ops::lru_get_or_insert;

/// Bounded LRU cache capacity for per-shape padded window attention masks (exceeds `folo_gpu::MAX_PLANS = 32`
/// so cycling active `ForwardPlans` padded shapes never evicts live plan masks).
pub(super) const WINDOW_MASK_CACHE_CAPACITY: usize = 64;

/// Finite additive mask penalty applied to padded spatial key tokens in `F32` attention logits.
pub(super) const WINDOW_PAD_MASK_NEG: f32 = -1e9;

type WindowMaskCacheKey = (Device, usize, usize, usize, usize);
type WindowMaskCacheEntry = (WindowMaskCacheKey, Tensor);
pub(super) type WindowMaskCache = Arc<RwLock<Vec<WindowMaskCacheEntry>>>;

pub_structs! {
    /// Partition geometry for one windowed or global attention layer over a `(gh, gw)` patch grid.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) struct WindowPlan {
        pub wh: usize => "Window height in patch tokens.",
        pub ww: usize => "Window width in patch tokens.",
        pub pad_h: usize => "Bottom spatial zero-padding in patch tokens (`0..wh`).",
        pub pad_w: usize => "Right spatial zero-padding in patch tokens (`0..ww`).",
        pub ph: usize => "Padded grid height (`gh + pad_h`, multiple of `wh`).",
        pub pw: usize => "Padded grid width (`gw + pad_w`, multiple of `ww`).",
        pub nw_h: usize => "Number of windows along height (`ph / wh`).",
        pub nw_w: usize => "Number of windows along width (`pw / ww`).",
    }
}

impl WindowPlan {
    /// Resolve the window partition geometry for a `(gh, gw)` patch grid and target window size `ws`.
    pub(super) fn resolve(gh: usize, gw: usize, ws: usize) -> Self {
        if gh == 0 || gw == 0 {
            return Self { wh: gh, ww: gw, pad_h: 0, pad_w: 0, ph: gh, pw: gw, nw_h: 0, nw_w: 0 };
        }
        let (wh, ww) = resolve_window_grid(gh, gw, ws);
        let pad_h = (wh - gh % wh) % wh;
        let pad_w = (ww - gw % ww) % ww;
        let ph = gh + pad_h;
        let pw = gw + pad_w;
        Self { wh, ww, pad_h, pad_w, ph, pw, nw_h: ph / wh, nw_w: pw / ww }
    }

    short_fns! {
        pub(super) fn is_global(&self) -> bool => self.nw_h == 1 && self.nw_w == 1 => "True when the entire grid fits in one window (global self-attention).";
        pub(super) fn is_padded(&self) -> bool => self.pad_h > 0 || self.pad_w > 0 => "True when right or bottom zero-padding and key masking are required.";
        pub(super) fn num_windows(&self) -> usize => self.nw_h * self.nw_w => "Total number of spatial windows (`nw_h * nw_w`).";
        pub(super) fn win_tokens(&self) -> usize => self.wh * self.ww => "Number of spatial tokens per window (`wh * ww`).";
    }
}

/// Resolve `(wh, ww)` window dimensions for a `(gh, gw)` patch grid with target window size `ws`.
///
/// - Returns global attention `(gh, gw)` when `ws == 0` or `gh <= ws && gw <= ws`.
/// - Otherwise returns `(ws.min(gh), ws.min(gw))`: exact zero-padding partitioning when
///   `gh % wh == 0 && gw % ww == 0` (e.g. `480×480`, `640×640`, `800×800` at `ws = 10`), and
///   ViTDet right/bottom padded windowed attention on all non-divisible square and rectangular grids.
pub fn resolve_window_grid(gh: usize, gw: usize, ws: usize) -> (usize, usize) {
    if ws == 0 || (gh <= ws && gw <= ws) { (gh, gw) } else { (ws.min(gh), ws.min(gw)) }
}

/// Build an additive `F32` key-padding mask `[1, nw_h * nw_w, 1, num_reg + wh * ww]` for ViTDet
/// padded windowed attention (`0.0` on valid register and spatial keys, `-1e9` on padded spatial keys).
///
/// Because `pad_h < wh` and `pad_w < ww`, every window `(wy, wx)` contains at least one valid spatial
/// token at `(ry = 0, rx = 0)`, guaranteeing no query row ever receives an all-masked softmax input.
pub fn build_window_attn_mask(gh: usize, gw: usize, wh: usize, ww: usize, num_reg: usize) -> Vec<f32> {
    if gh == 0 || gw == 0 || wh == 0 || ww == 0 {
        return Vec::new();
    }
    let (nw_h, nw_w) = (gh.div_ceil(wh), gw.div_ceil(ww));
    let seq_w = num_reg + wh * ww;
    let mut mask = vec![0.0f32; nw_h * nw_w * seq_w];
    for wy in 0..nw_h {
        for wx in 0..nw_w {
            let w_base = (wy * nw_w + wx) * seq_w;
            for ry in 0..wh {
                let y = wy * wh + ry;
                for rx in 0..ww {
                    let x = wx * ww + rx;
                    if y >= gh || x >= gw {
                        mask[w_base + num_reg + ry * ww + rx] = WINDOW_PAD_MASK_NEG;
                    }
                }
            }
        }
    }
    mask
}

pub(super) fn new_window_mask_cache() -> WindowMaskCache {
    Arc::new(RwLock::new(Vec::new()))
}

/// Return the cached `[1, num_win, 1, num_reg + wh * ww]` `F32` additive key-padding mask on `dev`.
pub(super) fn cached_window_mask(
    cache_lock: &WindowMaskCache,
    dev: Device,
    gh: usize,
    gw: usize,
    ws: usize,
    num_reg: usize,
) -> Result<Tensor> {
    lru_get_or_insert(cache_lock, (dev, gh, gw, ws, num_reg), WINDOW_MASK_CACHE_CAPACITY, || {
        let wp = WindowPlan::resolve(gh, gw, ws);
        let mask_data = build_window_attn_mask(gh, gw, wp.wh, wp.ww, num_reg);
        let seq_w = num_reg + wp.win_tokens();
        Ok(Tensor::from_vec(mask_data, [1, wp.num_windows(), 1, seq_w])?.to_device(dev)?)
    })
}
