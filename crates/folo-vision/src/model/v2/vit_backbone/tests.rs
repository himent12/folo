use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor, no_grad};
use folo_nn::Module;

use super::*;
use crate::model::blocks::Fuse;
use crate::test_util::{f32v, max_abs_diff};

fn tiny_spec(num_register_tokens: usize) -> VitBackboneSpec {
    VitBackboneSpec {
        name: "custom",
        dim: 16,
        depth: 2,
        heads: 2,
        mlp_ratio: 2,
        patch_size: 16,
        window_size: 2,
        global_layers: [1, 0, 0, 0],
        num_global_layers: 1,
        num_register_tokens,
        base_grid: 2,
        tap_layers: [0, 0, 1],
        sta_channels: [4, 8, 8],
    }
}

#[test]
fn tiny_vit_ema_copies_embeddings_and_running_stats() {
    let (spec, channels) = (tiny_spec(4), [8, 16, 16, 16]);
    let mut rng = Rng::seed(73);
    let mut live = VitStaBackbone::new(spec, 3, channels, &mut Init::new(&mut rng)).unwrap();
    live.set_grad_checkpoint(true);
    let mean = &live.sta_stem.bn.as_ref().unwrap().running_mean;
    folo_nn::init::constant_(mean, 0.25).unwrap();

    let cfg = crate::ModelConfig::new_v2("n", 2).unwrap();
    let shadow = VitStaBackbone::build(spec, 3, channels, &mut LayerInit::Ema(&cfg)).unwrap();
    for t in [&shadow.pos_embed, shadow.register_tokens.as_ref().unwrap()] {
        assert!(f32v(t).iter().all(|&v| v == 0.0));
    }
    let ema = folo_nn::ModelEma::new(shadow, &live).unwrap();
    let copy = ema.module();
    assert!(!copy.grad_checkpoint());
    for (src, dst, trainable) in [
        (&live.pos_embed, &copy.pos_embed, true),
        (live.register_tokens.as_ref().unwrap(), copy.register_tokens.as_ref().unwrap(), true),
        (mean, &copy.sta_stem.bn.as_ref().unwrap().running_mean, false),
    ] {
        assert!(f32v(src).iter().any(|&v| v != 0.0));
        assert_eq!(src.requires_grad(), trainable);
        assert!(!src.same_storage(dst) && !dst.requires_grad());
        assert_eq!(src.to_cpu_storage().unwrap().as_bytes(), dst.to_cpu_storage().unwrap().as_bytes());
    }
    let (live_ts, copy_ts) = (live.named_tensors(), copy.named_tensors());
    assert_eq!(live_ts.len(), copy_ts.len());
    for (a, b) in live_ts.iter().zip(&copy_ts) {
        assert_eq!((&a.name, a.kind, a.tensor.layout()), (&b.name, b.kind, b.tensor.layout()));
        assert!(!a.tensor.same_storage(&b.tensor) && !b.tensor.requires_grad());
        assert_eq!(
            a.tensor.to_cpu_storage().unwrap().as_bytes(),
            b.tensor.to_cpu_storage().unwrap().as_bytes(),
            "{}",
            a.name
        );
    }
}

#[test]
fn resolve_window_grid_and_bilinear_matrix_properties() {
    // Divisible exact fast-path grids.
    assert_eq!(resolve_window_grid(40, 40, 10), (10, 10));
    assert_eq!(resolve_window_grid(30, 30, 10), (10, 10));
    assert_eq!(resolve_window_grid(50, 50, 10), (10, 10));
    assert_eq!(resolve_window_grid(4, 4, 2), (2, 2));
    // Non-divisible square & rectangular grids keep constant ws×ws (clamped to axis when axis < ws).
    assert_eq!(resolve_window_grid(32, 32, 10), (10, 10));
    assert_eq!(resolve_window_grid(36, 36, 10), (10, 10));
    assert_eq!(resolve_window_grid(46, 46, 10), (10, 10));
    assert_eq!(resolve_window_grid(48, 48, 10), (10, 10));
    assert_eq!(resolve_window_grid(24, 40, 10), (10, 10));
    assert_eq!(resolve_window_grid(26, 40, 10), (10, 10));
    assert_eq!(resolve_window_grid(7, 7, 4), (4, 4));
    assert_eq!(resolve_window_grid(7, 11, 4), (4, 4));
    assert_eq!(resolve_window_grid(4, 12, 10), (4, 10));
    assert_eq!(resolve_window_grid(12, 4, 10), (10, 4));
    // Global attention when ws == 0 or grid fits inside one window.
    assert_eq!(resolve_window_grid(8, 10, 10), (8, 10));
    assert_eq!(resolve_window_grid(40, 40, 0), (40, 40));

    // 1-D bilinear matrix rows always sum to 1 and preserve constant/identity vectors.
    for (src, dst) in [(4, 4), (4, 6), (6, 4), (1, 5), (40, 30), (40, 24)] {
        let m = build_bilinear_matrix_1d(src, dst);
        assert_eq!(m.len(), src * dst);
        for y in 0..dst {
            let s: f32 = m[y * src..(y + 1) * src].iter().sum();
            assert!((s - 1.0).abs() < 1e-6, "src={src} dst={dst} row={y} sum={s}");
        }
        if src == dst {
            for y in 0..dst {
                for x in 0..src {
                    let want = if x == y { 1.0 } else { 0.0 };
                    assert!((m[y * src + x] - want).abs() < 1e-6);
                }
            }
        }
    }
}

#[test]
fn tiny_vit_sta_multiscale_fuse_and_finite_diff_grad_check() {
    for num_reg in [0usize, 4] {
        let mut rng = Rng::seed(101 + num_reg as u64);
        let mut bb =
            VitStaBackbone::new(tiny_spec(num_reg), 3, [8, 16, 16, 16], &mut Init::new(&mut rng)).unwrap();
        bb.eval();

        // Multi-scale & rectangular inputs: 32×32 (exact base_grid), 64×64 (2×2 windows + pos interp),
        // and 64×96 (rectangular windows + asymmetric pos interp).
        for (h, w) in [(32usize, 32usize), (64, 64), (64, 96)] {
            let x = Tensor::randn([1, 3, h, w], 0.0, 0.5, &mut rng);
            let _g = no_grad();
            let (p2, p3, p4, p5, gs) = bb.forward_pyramid(&x).unwrap();
            assert_eq!(p2.dims(), [1, 8, h / 4, w / 4]);
            assert_eq!(p3.dims(), [1, 16, h / 8, w / 8]);
            assert_eq!(p4.dims(), [1, 16, h / 16, w / 16]);
            assert_eq!(p5.dims(), [1, 16, h / 32, w / 32]);
            assert_eq!(gs.dims(), [1, 8]);
            assert!(f32v(&p3).iter().chain(f32v(&p5).iter()).all(|v| v.is_finite()));
        }

        // Finite-difference gradient check through windowed + global ViT + pos_embed interp + STA.
        let x = Tensor::randn([1, 3, 64, 64], 0.0, 0.4, &mut rng);
        let (wp2, wp3, wp4, wp5, wgs) = (
            Tensor::randn([1, 8, 16, 16], 0.0, 0.5, &mut rng),
            Tensor::randn([1, 16, 8, 8], 0.0, 0.5, &mut rng),
            Tensor::randn([1, 16, 4, 4], 0.0, 0.5, &mut rng),
            Tensor::randn([1, 16, 2, 2], 0.0, 0.5, &mut rng),
            Tensor::randn([1, 8], 0.0, 0.5, &mut rng),
        );
        let loss_fn = |model: &VitStaBackbone, inp: &Tensor| -> folo_core::Result<Tensor> {
            let (p2, p3, p4, p5, gs) =
                model.forward_pyramid(inp).map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
            p2.mul(&wp2)?
                .mean_all()?
                .add(&p3.mul(&wp3)?.mean_all()?)?
                .add(&p4.mul(&wp4)?.mean_all()?)?
                .add(&p5.mul(&wp5)?.mean_all()?)?
                .add(&gs.mul(&wgs)?.mean_all()?)
        };
        grad_check_with(
            |xs| loss_fn(&bb, &xs[0]),
            std::slice::from_ref(&x),
            &GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 24, seed: 13 + num_reg as u64 },
        )
        .unwrap();

        // Every ViT & STA parameter receives a finite non-zero gradient (including pos_embed,
        // register_tokens, ls1, ls2, final norm, and all STA stages/projections).
        let grads = loss_fn(&bb, &x.clone().requires_grad_()).unwrap().backward().unwrap();
        for (name, p) in bb.named_parameters() {
            let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for `{name}` (reg={num_reg})"));
            let gv = f32v(g);
            assert!(gv.iter().all(|v| v.is_finite()), "non-finite grad for `{name}`");
            assert!(gv.iter().any(|v| v.abs() > 0.0), "zero grad for `{name}` (reg={num_reg})");
        }

        // Per-block gradient checkpointing matches uncheckpointed forward + all gradients.
        bb.set_grad_checkpoint(true);
        assert!(bb.grad_checkpoint());
        let x_ckpt = x.clone().requires_grad_();
        let grads_ckpt = loss_fn(&bb, &x_ckpt).unwrap().backward().unwrap();
        for (name, p) in bb.named_parameters() {
            let g_ref = f32v(grads.get(&p).unwrap());
            let g_ck = f32v(grads_ckpt.get(&p).unwrap_or_else(|| panic!("ckpt grad missing for `{name}`")));
            let d = max_abs_diff(&g_ref, &g_ck);
            assert!(d < 1e-5, "tiny ckpt grad diff for `{name}` (reg={num_reg}): {d}");
        }
        bb.set_grad_checkpoint(false);
        assert!(!bb.grad_checkpoint());

        // Fuse parity check.
        let before = {
            let _g = no_grad();
            let (p2, p3, p4, p5, gs) = bb.forward_pyramid(&x).unwrap();
            (f32v(&p2), f32v(&p3), f32v(&p4), f32v(&p5), f32v(&gs))
        };
        bb.fuse_().unwrap();
        let after = {
            let _g = no_grad();
            let (p2, p3, p4, p5, gs) = bb.forward_pyramid(&x).unwrap();
            (f32v(&p2), f32v(&p3), f32v(&p4), f32v(&p5), f32v(&gs))
        };
        for (tag, a, b) in [
            ("p2", &before.0, &after.0),
            ("p3", &before.1, &after.1),
            ("p4", &before.2, &after.2),
            ("p5", &before.3, &after.3),
            ("gs", &before.4, &after.4),
        ] {
            let d = max_abs_diff(a, b);
            assert!(d < 1e-4, "fuse parity {tag} (reg={num_reg}): diff={d}");
        }

        // Validate patch_size == 16, zero grid rejection in forward_tokens, and unique extra_plan_tensors.
        assert!(VitBackboneSpec { patch_size: 8, ..tiny_spec(num_reg) }.validate().is_err());
        assert!(VitBackboneSpec { patch_size: 32, ..tiny_spec(num_reg) }.validate().is_err());
        assert!(
            bb.blocks.items()[0]
                .forward_tokens(&Tensor::zeros([1, num_reg, 16]), 0, 4, num_reg, DType::F32)
                .is_err()
        );
        assert!(bb.extra_plan_tensors(Device::Cpu, 32, 32).unwrap().is_empty());
        assert_eq!(bb.extra_plan_tensors(Device::Cpu, 64, 64).unwrap().len(), 1);
        assert_eq!(bb.extra_plan_tensors(Device::Cpu, 64, 96).unwrap().len(), 2);

        // CPU F16 input fallback under autocast=false and autocast=true.
        let x_f16 = x.to_dtype(DType::F16).unwrap();
        for ac in [false, true] {
            let _g = no_grad();
            let (p2, p3, p4, p5, gs) = folo_core::with_autocast(ac, || bb.forward_pyramid(&x_f16)).unwrap();
            assert!(
                [&p2, &p3, &p4, &p5, &gs].iter().all(|t| f32v(t).iter().all(|v| v.is_finite())),
                "CPU F16 fallback non-finite (reg={num_reg}, ac={ac})"
            );
        }
    }
}

/// Independent per-window unpadded reference for `VitBlock::forward_tokens` (extracts only real
/// tokens of each `(wy, wx)` window and runs unmasked FlashAttention on them).
fn reference_unpadded_window_block(
    blk: &VitBlock,
    x: &Tensor,
    gh: usize,
    gw: usize,
    num_reg: usize,
) -> Tensor {
    let (b, _, c) = x.dims3().unwrap();
    let wp = WindowPlan::resolve(gh, gw, blk.window_size);
    let scale = (blk.head_dim() as f64).powf(-0.5) as f32;
    let qkv = blk.qkv.forward(&layer_norm_f32(&blk.norm1, x).unwrap()).unwrap();
    let qkv_reg = (num_reg > 0).then(|| qkv.narrow(1, 0, num_reg).unwrap());
    let qkv_sp = qkv.narrow(1, num_reg, gh * gw).unwrap().reshape([b, gh, gw, 3 * c]).unwrap();

    let mut reg_accum: Option<Tensor> = None;
    let mut row_strips = Vec::with_capacity(wp.nw_h);
    for wy in 0..wp.nw_h {
        let y0 = wy * wp.wh;
        let vh = (gh - y0).min(wp.wh);
        let mut col_tiles = Vec::with_capacity(wp.nw_w);
        for wx in 0..wp.nw_w {
            let x0 = wx * wp.ww;
            let vw = (gw - x0).min(wp.ww);
            let tile = qkv_sp
                .narrow(1, y0, vh)
                .unwrap()
                .narrow(2, x0, vw)
                .unwrap()
                .contiguous()
                .unwrap()
                .reshape([b, vh * vw, 3 * c])
                .unwrap();
            let win_in = if let Some(reg) = &qkv_reg { Tensor::cat(&[reg, &tile], 1).unwrap() } else { tile };
            let win_out = blk.run_flash_attn(&win_in, b, num_reg + vh * vw, scale).unwrap();
            if num_reg > 0 {
                let ro = win_out.narrow(1, 0, num_reg).unwrap();
                reg_accum = Some(match reg_accum {
                    Some(acc) => acc.add(&ro).unwrap(),
                    None => ro,
                });
            }
            let sp_out = win_out.narrow(1, num_reg, vh * vw).unwrap().reshape([b, vh, vw, c]).unwrap();
            col_tiles.push(sp_out);
        }
        row_strips.push(Tensor::cat(&col_tiles, 2).unwrap());
    }
    let out_sp = Tensor::cat(&row_strips, 1).unwrap().reshape([b, gh * gw, c]).unwrap();
    let attn = if let Some(acc) = reg_accum {
        let out_reg = acc.mul_scalar(1.0 / wp.num_windows() as f32).unwrap();
        Tensor::cat(&[&out_reg, &out_sp], 1).unwrap()
    } else {
        out_sp
    };
    let t1 =
        x.add(&blk.proj.forward(&attn).unwrap().mul(&blk.ls1.reshape([1, 1, c]).unwrap()).unwrap()).unwrap();
    let h = blk.fc1.forward(&layer_norm_f32(&blk.norm2, &t1).unwrap()).unwrap().gelu().unwrap();
    t1.add(&blk.fc2.forward(&h).unwrap().mul(&blk.ls2.reshape([1, 1, c]).unwrap()).unwrap()).unwrap()
}

#[test]
fn padded_window_mask_invariants_exact_reference_and_grad_check() {
    // 1. Mask invariants: every window ALWAYS contains >= 1 valid spatial token at (ry=0, rx=0),
    //    never producing an all-masked softmax row, and valid count equals num_win * num_reg + gh * gw.
    for &(gh, gw, ws) in &[
        (7usize, 7usize, 4usize),
        (7, 11, 4),
        (10, 10, 3),
        (32, 32, 10),
        (34, 34, 10),
        (36, 36, 10),
        (38, 38, 10),
        (42, 42, 10),
        (44, 44, 10),
        (46, 46, 10),
        (48, 48, 10),
        (24, 40, 10),
        (26, 40, 10),
        (4, 12, 10),
    ] {
        let wp = WindowPlan::resolve(gh, gw, ws);
        assert!(wp.is_padded(), "expected padded plan for ({gh}, {gw}, ws={ws})");
        assert!(wp.pad_h < wp.wh && wp.pad_w < wp.ww);
        for num_reg in [0usize, 4] {
            let mask = build_window_attn_mask(gh, gw, wp.wh, wp.ww, num_reg);
            let seq_w = num_reg + wp.win_tokens();
            assert_eq!(mask.len(), wp.num_windows() * seq_w);
            let mut total_valid = 0usize;
            for w in 0..wp.num_windows() {
                let slice = &mask[w * seq_w..(w + 1) * seq_w];
                // Register positions + top-left spatial token (0, 0) are ALWAYS unmasked.
                for &v in &slice[..num_reg] {
                    assert_eq!(v, 0.0);
                }
                assert_eq!(slice[num_reg], 0.0, "window {w} top-left spatial token must be valid");
                let valid_in_win = slice.iter().filter(|&&v| v == 0.0).count();
                assert!(valid_in_win > num_reg);
                total_valid += valid_in_win;
            }
            assert_eq!(total_valid, wp.num_windows() * num_reg + gh * gw);
        }
    }

    // 2. Exact mathematical parity of padded windowed VitBlock vs independent unpadded per-window
    //    reference on non-divisible square (7×7), rectangular (7×11), and axis-clamped rectangular
    //    (3×7, 7×3) grids with ws=4 (B=2, reg=0/4), for forward output and EVERY parameter + input gradient!
    for num_reg in [0usize, 4] {
        let mut rng = Rng::seed(202 + num_reg as u64);
        let blk = VitBlock::new(16, 2, 2, 4, &mut Init::new(&mut rng)).unwrap();
        for &(gh, gw) in &[(7usize, 7usize), (7, 11), (3, 7), (7, 3)] {
            let x_base = Tensor::randn([2, num_reg + gh * gw, 16], 0.0, 0.5, &mut rng);
            let w_loss = Tensor::randn([2, num_reg + gh * gw, 16], 0.0, 0.5, &mut rng);

            let x_pad = x_base.detach().requires_grad_();
            let y_pad = blk.forward_tokens(&x_pad, gh, gw, num_reg, DType::F32).unwrap();
            let g_pad = y_pad.mul(&w_loss).unwrap().mean_all().unwrap().backward().unwrap();

            let x_ref = x_base.detach().requires_grad_();
            let y_ref = reference_unpadded_window_block(&blk, &x_ref, gh, gw, num_reg);
            let g_ref = y_ref.mul(&w_loss).unwrap().mean_all().unwrap().backward().unwrap();

            let yp = f32v(&y_pad);
            assert!(yp.iter().all(|v| v.is_finite()), "non-finite padded output ({gh}x{gw}, reg={num_reg})");
            let dy = max_abs_diff(&yp, &f32v(&y_ref));
            assert!(dy < 1e-5, "padded vs reference forward diff ({gh}x{gw}, reg={num_reg}): {dy}");

            let dx_d = max_abs_diff(&f32v(g_pad.get(&x_pad).unwrap()), &f32v(g_ref.get(&x_ref).unwrap()));
            assert!(dx_d < 1e-5, "padded vs reference dx diff ({gh}x{gw}, reg={num_reg}): {dx_d}");
            for (name, p) in blk.named_parameters() {
                let gp = f32v(g_pad.get(&p).unwrap_or_else(|| panic!("missing padded grad `{name}`")));
                let gr = f32v(g_ref.get(&p).unwrap_or_else(|| panic!("missing ref grad `{name}`")));
                assert!(gp.iter().all(|v| v.is_finite()), "non-finite grad `{name}`");
                let d = max_abs_diff(&gp, &gr);
                assert!(d < 1e-5, "padded vs reference grad `{name}` ({gh}x{gw}, reg={num_reg}): {d}");
            }

            // Finite-difference gradient check on B=1 through padded windowed VitBlock.
            let x1 = Tensor::randn([1, num_reg + gh * gw, 16], 0.0, 0.4, &mut rng);
            let w1 = Tensor::randn([1, num_reg + gh * gw, 16], 0.0, 0.5, &mut rng);
            grad_check_with(
                |xs| {
                    blk.forward_tokens(&xs[0], gh, gw, num_reg, DType::F32)
                        .map_err(|e| folo_core::Error::Autograd(e.to_string()))?
                        .mul(&w1)?
                        .mean_all()
                },
                std::slice::from_ref(&x1),
                &GradCheck {
                    eps: 5e-3,
                    atol: 3e-3,
                    rtol: 2e-2,
                    max_checks: 20,
                    seed: 31 + gh as u64 + gw as u64,
                },
            )
            .unwrap();
        }
    }

    // 3. Exact bit-identical fast path on divisible grids (`4×4` with ws=2, `10×10` with ws=5 / ws=10):
    //    never populates the padded mask cache and matches direct unpadded reference bit-for-bit.
    for &(gh, gw, ws) in &[(4usize, 4usize, 2usize), (10, 10, 5), (10, 10, 10)] {
        let mut rng = Rng::seed(303 + ws as u64);
        let blk = VitBlock::new(16, 2, 2, ws, &mut Init::new(&mut rng)).unwrap();
        let x = Tensor::randn([1, gh * gw, 16], 0.0, 0.5, &mut rng);
        let _g = no_grad();
        let y0 = blk.forward_tokens(&x, gh, gw, 0, DType::F32).unwrap();
        let y1 = blk.forward_tokens(&x, gh, gw, 0, DType::F32).unwrap();
        assert!(
            blk.window_mask_cache.read().unwrap().is_empty(),
            "divisible/global ({gh}x{gw}, ws={ws}) must not touch window_mask_cache"
        );
        assert_eq!(
            y0.to_cpu_storage().unwrap().as_bytes(),
            y1.to_cpu_storage().unwrap().as_bytes(),
            "divisible fast path determinism ({gh}x{gw}, ws={ws})"
        );
        let y_ref = reference_unpadded_window_block(&blk, &x, gh, gw, 0);
        assert!(max_abs_diff(&f32v(&y0), &f32v(&y_ref)) < 1e-6);
    }

    // 4. Zero-grid guard, extra_plan_tensors (including replaced public VitBlock with its own mask cache),
    //    and bounded LRU cap (WINDOW_MASK_CACHE_CAPACITY = 64).
    let zero_wp = WindowPlan::resolve(0, 4, 4);
    assert!(!zero_wp.is_padded() && zero_wp.num_windows() == 0);
    let mut rng = Rng::seed(404);
    let spec_ws3 = VitBackboneSpec { window_size: 3, ..tiny_spec(4) };
    let mut bb_ws3 = VitStaBackbone::new(spec_ws3, 3, [8, 16, 16, 16], &mut Init::new(&mut rng)).unwrap();
    // 96×96 -> 6×6 (divisible by 3): 1 interp matrix, 0 window masks.
    assert_eq!(bb_ws3.extra_plan_tensors(Device::Cpu, 96, 96).unwrap().len(), 1);
    // 64×96 -> 4×6 (pad_h=2, pad_w=0): 2 interp matrices + 1 window mask = 3.
    assert_eq!(bb_ws3.extra_plan_tensors(Device::Cpu, 64, 96).unwrap().len(), 3);
    // Replacing a public block with a standalone VitBlock registers its distinct mask cache cleanly.
    bb_ws3.blocks.items_mut()[0] = VitBlock::new(16, 2, 2, 3, &mut Init::new(&mut rng)).unwrap();
    let extra_replaced = bb_ws3.extra_plan_tensors(Device::Cpu, 64, 96).unwrap();
    assert_eq!(extra_replaced.len(), 3);
    assert!(!bb_ws3.blocks.items()[0].window_mask_cache.read().unwrap().is_empty());
    // Bounded LRU cap (WINDOW_MASK_CACHE_CAPACITY = 64).
    let cache = window::new_window_mask_cache();
    for k in 0..(window::WINDOW_MASK_CACHE_CAPACITY + 16) {
        window::cached_window_mask(&cache, Device::Cpu, 5 + k * 2, 7, 4, 0).unwrap();
    }
    assert_eq!(cache.read().unwrap().len(), window::WINDOW_MASK_CACHE_CAPACITY);
}
