//! Where `VitBlock` adds the `qkv` bias and in which precision: alike in both passes of a checkpoint, in `F32` when no
//! fused attention takes it, and before the projection is narrowed.

use folo_core::{Device, with_autocast};
use folo_vision::model::v2::{VitBackboneSpec, VitStaBackbone};

use super::*;

/// `(window, grid h, grid w, registers)`: global, divisible windows, and padded windows with a key mask.
const LAYOUTS: &[(usize, usize, usize, usize)] = &[(0, 8, 8, 0), (4, 8, 8, 4), (10, 14, 12, 4)];

fn set(t: &Tensor, v: Vec<f32>) {
    t.copy_from(&Tensor::from_vec(v, t.dims()).unwrap()).unwrap();
}

fn fill(t: &Tensor, v: f32) {
    set(t, vec![v; t.numel()]);
}

/// Makes `norm1` output ones and every `qkv` projection `proj`, so that the attention sees `proj + bias` everywhere.
fn constant_qkv(blk: &VitBlock, proj: f32, bias: f32) {
    folo_core::with_no_grad(|| {
        fill(blk.norm1.weight.as_ref().unwrap(), 0.0);
        fill(blk.norm1.bias.as_ref().unwrap(), 1.0);
        let dim = blk.dim;
        set(&blk.qkv.weight, (0..3 * dim * dim).map(|i| if i % dim == 0 { proj } else { 0.0 }).collect());
        fill(blk.qkv.bias.as_ref().unwrap(), bias);
    });
}

/// Makes the block add the attention output unchanged and drop its MLP.
fn attention_only(blk: &VitBlock) {
    folo_core::with_no_grad(|| {
        let dim = blk.dim;
        set(&blk.proj.weight, (0..dim * dim).map(|i| f32::from(i % (dim + 1) == 0)).collect());
        fill(blk.proj.bias.as_ref().unwrap(), 0.0);
        fill(&blk.ls1, 1.0);
        fill(&blk.fc2.weight, 0.0);
        fill(blk.fc2.bias.as_ref().unwrap(), 0.0);
    });
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()
}

/// A checkpointed block runs once under `no_grad` and again for the backward, and its gradients belong to the second
/// run: both must round `qkv + bias` alike, and like a block without a checkpoint. `-1024 + 1024.25` tells the two
/// roundings apart: 0.25 when the sum is rounded, 0 when the bias is.
#[test]
fn v2_vit_checkpoint_forward_and_replay_round_the_qkv_bias_alike() {
    with_locked_gpu(|dev, ctx| {
        let amp: &[bool] = if folo_core::backend::computes_f16(dev) { &[false, true] } else { &[false] };
        let mut wrong = Vec::new();
        // Divisible windows and global blocks, then padded windows.
        for (window_size, (h, w)) in [(4usize, (128usize, 128usize)), (10, (192, 224))] {
            let spec = VitBackboneSpec {
                name: "test_qkv_bias",
                dim: 64,
                depth: 3,
                heads: 4,
                mlp_ratio: 2,
                patch_size: 16,
                base_grid: 4,
                window_size,
                global_layers: [1, 1, 1, 1],
                num_global_layers: 1,
                tap_layers: [0, 1, 2],
                sta_channels: [16, 32, 32],
                num_register_tokens: 4,
            };
            let x =
                Tensor::rand_uniform([2, 3, h, w], 0.0, 1.0, &mut Rng::seed(9601)).to_device(dev).unwrap();
            for (cancel, &amp) in [false, true].into_iter().flat_map(|c| amp.iter().map(move |a| (c, a))) {
                let run = |ckpt: bool| {
                    let init = &mut Rng::seed(9602);
                    let mut bb =
                        VitStaBackbone::new(spec, 3, [16, 32, 32, 32], &mut Init::new(init)).unwrap();
                    fill_non_zero_bias(&bb, 9603);
                    if cancel {
                        bb.blocks.items().iter().for_each(|blk| constant_qkv(blk, -1024.0, 1024.25));
                    }
                    bb.set_grad_checkpoint(ckpt);
                    bb.to_device(dev).unwrap();
                    bb.train();
                    ctx.trace_begin();
                    let (p2, p3, p4, p5, gs) = with_autocast(amp, || bb.forward_pyramid(&x).unwrap());
                    let ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
                    let term = |t: &Tensor| {
                        let f = t.to_dtype(DType::F32).unwrap();
                        f.mul(&f).unwrap().mean_all().unwrap()
                    };
                    let outs = [p2, p3, p4, p5, gs];
                    let loss = outs.iter().map(term).reduce(|a, b| a.add(&b).unwrap()).unwrap();
                    let g = loss.backward().unwrap();
                    let grads: Vec<_> = bb
                        .named_parameters()
                        .into_iter()
                        .filter(|(name, _)| name.starts_with("block"))
                        .map(|(name, p)| (name, bits(g.get(&p).unwrap())))
                        .collect();
                    (outs.map(|t| bits(&t)), grads, ops)
                };
                let what = format!("window {window_size} cancel {cancel} amp {amp}");
                let ((out, grads, ops), (out_ck, grads_ck, ops_ck)) = (run(false), run(true));
                for (i, (a, b)) in out.iter().zip(&out_ck).enumerate() {
                    let differ = a.iter().zip(b).filter(|(a, b)| a != b).count();
                    if differ > 0 {
                        wrong.push(format!("{what}: output {i} differs in {differ} of {} values", a.len()));
                    }
                }
                assert!(grads.len() > 30, "{what}: {} gradients", grads.len());
                let differ = grads.iter().zip(&grads_ck).filter(|(a, b)| a != b).map(|(a, _)| &a.0);
                wrong.extend(differ.map(|name| format!("{what}: gradient of {name}")));
                for ops in [&ops, &ops_ck] {
                    if !ops.contains(&"vit_qkv_split_bias") || ops.contains(&"vit_qkv_split") {
                        wrong.push(format!("{what}: bias not fused"));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
    });
}

/// Seven storage slots leave no fused backward, so the block adds the bias itself. Its gradient, a sum over all
/// tokens, must not be taken in `F16`, where 64 tokens of `2048` already overflow.
#[test]
fn v2_vit_unfused_qkv_bias_gradient_is_an_f32_sum() {
    with_locked_gpu(|dev, ctx| {
        if !folo_core::backend::computes_f16(dev) || ctx.caps().max_storage_buffers < 8 {
            return;
        }
        for &(ws, gh, gw, num_reg) in LAYOUTS {
            let mut blk = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9611))).unwrap();
            fill_non_zero_bias(&blk, 9612);
            attention_only(&blk);
            blk.to_device(dev).unwrap();
            let n = num_reg + gh * gw;
            let x = Tensor::randn([2, n, 64], 0.0, 0.5, &mut Rng::seed(9613)).to_device(dev).unwrap();
            let go = Tensor::full([2, n, 64], 2048.0).to_device(dev).unwrap();
            let run = |cap: Option<u32>| {
                let _cap = StorageCapGuard(folo_gpu::set_storage_slots_cap(cap));
                let x = x.detach().requires_grad_();
                ctx.trace_begin();
                let y = with_autocast(true, || blk.forward_tokens(&x, gh, gw, num_reg, DType::F16)).unwrap();
                let fused = ctx.trace_end().iter().any(|o| o.name == "vit_qkv_split_bias");
                let g = y.backward_with(&go).unwrap();
                let grad = |t: &Tensor| g.get(t).unwrap().clone();
                (y, fused, grad(&x), grad(&blk.qkv.weight), grad(blk.qkv.bias.as_ref().unwrap()))
            };
            let what = format!("window {ws} on {gh}x{gw}");
            let ((y, fused, dx, dw, db), (y7, fused7, dx7, dw7, db7)) = (run(None), run(Some(7)));
            assert!(fused && !fused7, "{what}: fused {fused}, with 7 slots {fused7}");
            assert!(f32s(&db7).iter().any(|v| v.abs() > 65504.0), "{what}: the sum must exceed F16");
            close_tensor(&y7, &y, 2e-2, 2e-2, &format!("{what}: y"));
            for (name, got, want) in [("dx", &dx7, &dx), ("d_weight", &dw7, &dw), ("d_bias", &db7, &db)] {
                close_scale(&f32s(got), &f32s(want), 0.0, 1e-2, true, &format!("{what}: {name}"));
            }
        }
    });
}

/// `F32` weights without autocast, but `F16` attention: `65536 - 65535.5` is 0.5 when the sum is narrowed, while the
/// projection alone would become infinite. Training must agree with inference, whose `Linear` adds in `F32`.
#[test]
fn v2_vit_adds_the_qkv_bias_before_narrowing_the_projection() {
    with_locked_gpu(|dev, _| {
        if !folo_core::backend::computes_f16(dev) {
            return;
        }
        for &(ws, gh, gw, num_reg) in LAYOUTS {
            check_projection_beyond_f16(dev, (ws, gh, gw, num_reg));
        }
    });
}

fn check_projection_beyond_f16(dev: Device, (ws, gh, gw, num_reg): (usize, usize, usize, usize)) {
    let what = format!("window {ws} on {gh}x{gw}");
    let cpu = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9621))).unwrap();
    constant_qkv(&cpu, 65536.0, -65535.5);
    attention_only(&cpu);
    let mut blk = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9621))).unwrap();
    folo_core::with_no_grad(|| {
        for ((_, dst), (_, src)) in blk.named_parameters().into_iter().zip(cpu.named_parameters()) {
            dst.copy_from(&src).unwrap();
        }
    });
    blk.to_device(dev).unwrap();
    let mut rng = Rng::seed(9622);
    let n = num_reg + gh * gw;
    let (x_c, go) =
        (Tensor::randn([2, n, 64], 0.0, 0.5, &mut rng), Tensor::randn([2, n, 64], 0.0, 0.5, &mut rng));
    let y_c = cpu.forward_tokens(&x_c, gh, gw, num_reg, DType::F32).unwrap();
    let g_c = y_c.backward_with(&go).unwrap();

    let x = x_c.to_device(dev).unwrap();
    let y = blk.forward_tokens(&x, gh, gw, num_reg, DType::F16).unwrap();
    let y_ng = folo_core::with_no_grad(|| blk.forward_tokens(&x, gh, gw, num_reg, DType::F16)).unwrap();
    close_tensor(&y, &y_c, 2e-3, 2e-3, &format!("{what}: training"));
    close_tensor(&y_ng, &y_c, 2e-3, 2e-3, &format!("{what}: inference"));
    let g = y.backward_with(&go.to_device(dev).unwrap()).unwrap();
    let grad = |g: &folo_core::Grads, b: &VitBlock| f32s(g.get(b.qkv.bias.as_ref().unwrap()).unwrap());
    close_scale(&grad(&g, &blk), &grad(&g_c, &cpu), 1e-2, 2e-2, true, &format!("{what}: d_bias"));
}
