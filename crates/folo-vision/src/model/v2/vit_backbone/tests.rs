use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor, no_grad};
use folo_nn::Module;

use super::*;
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
    assert_eq!(resolve_window_grid(40, 40, 10), (10, 10));
    assert_eq!(resolve_window_grid(30, 30, 10), (10, 10));
    assert_eq!(resolve_window_grid(24, 40, 10), (8, 10));
    assert_eq!(resolve_window_grid(32, 32, 10), (8, 8));
    assert_eq!(resolve_window_grid(26, 40, 10), (26, 40));
    assert_eq!(resolve_window_grid(8, 10, 10), (8, 10));
    assert_eq!(resolve_window_grid(4, 4, 2), (2, 2));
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
