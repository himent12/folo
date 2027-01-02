//! GPU `VitBlock` `qkv` bias precision/rounding tests (checkpointing parity, 7-slot F32 grad, pre-narrow addition).

use super::*;

const LAYOUTS: &[(usize, usize, usize, usize)] = &[(0, 8, 8, 0), (4, 8, 8, 4), (10, 14, 12, 4)];

fn set(t: &Tensor, v: Vec<f32>) {
    t.copy_from(&Tensor::from_vec(v, t.dims()).unwrap()).unwrap();
}
fn fill(t: &Tensor, v: f32) {
    set(t, vec![v; t.numel()]);
}
fn constant_qkv(blk: &VitBlock, proj: f32, bias: f32) {
    folo_core::with_no_grad(|| {
        fill(blk.norm1.weight.as_ref().unwrap(), 0.0);
        fill(blk.norm1.bias.as_ref().unwrap(), 1.0);
        let d = blk.dim;
        set(&blk.qkv.weight, (0..3 * d * d).map(|i| if i % d == 0 { proj } else { 0.0 }).collect());
        fill(blk.qkv.bias.as_ref().unwrap(), bias);
    });
}
fn attention_only(blk: &VitBlock) {
    folo_core::with_no_grad(|| {
        let d = blk.dim;
        set(&blk.proj.weight, (0..d * d).map(|i| f32::from(i % (d + 1) == 0)).collect());
        fill(blk.proj.bias.as_ref().unwrap(), 0.0);
        fill(&blk.ls1, 1.0);
        fill(&blk.fc2.weight, 0.0);
        fill(blk.fc2.bias.as_ref().unwrap(), 0.0);
    });
}
fn bits(t: &Tensor) -> Vec<u32> {
    t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()
}

#[test]
fn v2_vit_qkv_bias_checkpoint_rounding_f32_grad_and_pre_narrow_addition() {
    with_locked_gpu(|dev, ctx| {
        let has_f16 = folo_core::backend::computes_f16(dev);
        let amp_list: &[bool] = if has_f16 { &[false, true] } else { &[false] };
        let mut wrong = Vec::new();
        for (window_size, (h, w)) in [(4usize, (128usize, 128usize)), (10, (192, 224))] {
            let spec = test_vit_spec("test_qkv_bias", 64, 3, 4, 4, window_size, [1, 1, 1, 1], 1, [0, 1, 2]);
            let x = Tensor::rand_uniform([2, 3, h, w], 0., 1., &mut Rng::seed(9601)).to_device(dev).unwrap();
            for (cancel, &amp) in [false, true].into_iter().flat_map(|c| amp_list.iter().map(move |a| (c, a)))
            {
                let run = |ckpt: bool| {
                    let mut bb =
                        VitStaBackbone::new(spec, 3, [16, 32, 32, 32], &mut Init::new(&mut Rng::seed(9602)))
                            .unwrap();
                    fill_non_zero_bias(&bb, 9603);
                    if cancel {
                        bb.blocks.items().iter().for_each(|b| constant_qkv(b, -1024.0, 1024.25));
                    }
                    bb.set_grad_checkpoint(ckpt);
                    bb.to_device(dev).unwrap();
                    bb.train();
                    let (outs, ops) =
                        trace_ops(&ctx, || with_autocast(amp, || bb.forward_pyramid(&x).unwrap()));
                    let arr = [outs.0, outs.1, outs.2, outs.3, outs.4];
                    let g = pyr_mean_sq_f32((
                        arr[0].clone(),
                        arr[1].clone(),
                        arr[2].clone(),
                        arr[3].clone(),
                        arr[4].clone(),
                    ))
                    .backward()
                    .unwrap();
                    let grads: Vec<_> = bb
                        .named_parameters()
                        .into_iter()
                        .filter(|(n, _)| n.starts_with("block"))
                        .map(|(n, p)| (n, bits(g.get(&p).unwrap())))
                        .collect();
                    (arr.map(|t| bits(&t)), grads, ops)
                };
                let what = format!("ws={window_size} cancel={cancel} amp={amp}");
                let ((out, grads, ops), (out_ck, grads_ck, ops_ck)) = (run(false), run(true));
                for (i, (a, b)) in out.iter().zip(&out_ck).enumerate() {
                    if a != b {
                        wrong.push(format!("{what}: out {i} differs"));
                    }
                }
                assert!(grads.len() > 30);
                wrong.extend(
                    grads
                        .iter()
                        .zip(&grads_ck)
                        .filter(|(a, b)| a != b)
                        .map(|(a, _)| format!("{what}: grad {}", a.0)),
                );
                for o in [&ops, &ops_ck] {
                    if !o.contains(&"vit_qkv_split_bias") || o.contains(&"vit_qkv_split") {
                        wrong.push(format!("{what}: bias not fused"));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        assert!(ctx.kernels_without_registry().is_empty());

        if !has_f16 {
            return;
        }
        // Unfused 7-slot qkv bias gradient must accumulate in F32 (not overflow F16)
        if ctx.caps().max_storage_buffers >= 8 {
            for &(ws, gh, gw, num_reg) in LAYOUTS {
                let mut blk = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9611))).unwrap();
                fill_non_zero_bias(&blk, 9612);
                attention_only(&blk);
                blk.to_device(dev).unwrap();
                let n = num_reg + gh * gw;
                let (x, go) = (
                    Tensor::randn([2, n, 64], 0., 0.5, &mut Rng::seed(9613)).to_device(dev).unwrap(),
                    Tensor::full([2, n, 64], 2048.0).to_device(dev).unwrap(),
                );
                let run = |cap: Option<u32>| {
                    let _cap = StorageCapGuard(folo_gpu::set_storage_slots_cap(cap));
                    let x = x.detach().requires_grad_();
                    let (y, ops) = trace_ops(&ctx, || {
                        with_autocast(true, || blk.forward_tokens(&x, gh, gw, num_reg, DType::F16)).unwrap()
                    });
                    let g = y.backward_with(&go).unwrap();
                    (
                        y,
                        ops.contains(&"vit_qkv_split_bias"),
                        g.get(&x).unwrap().clone(),
                        g.get(&blk.qkv.weight).unwrap().clone(),
                        g.get(blk.qkv.bias.as_ref().unwrap()).unwrap().clone(),
                    )
                };
                let ((y, f, dx, dw, db), (y7, f7, dx7, dw7, db7)) = (run(None), run(Some(7)));
                assert!(f && !f7 && f32s(&db7).iter().any(|v| v.abs() > 65504.0));
                close_tensor(&y7, &y, 2e-2, 2e-2, "7-slot y");
                for (got, want) in [(&dx7, &dx), (&dw7, &dw), (&db7, &db)] {
                    close_scale(&f32s(got), &f32s(want), 0.0, 1e-2, true, "7-slot grad");
                }
            }
        }

        // F32 weights + F16 attention adds qkv bias before narrowing (65536 - 65535.5 = 0.5)
        for &(ws, gh, gw, num_reg) in LAYOUTS {
            let cpu = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9621))).unwrap();
            constant_qkv(&cpu, 65536.0, -65535.5);
            attention_only(&cpu);
            let mut blk = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9621))).unwrap();
            copy_module_state(&blk, &cpu);
            blk.to_device(dev).unwrap();
            let mut rng = Rng::seed(9622);
            let n = num_reg + gh * gw;
            let (x_c, go) =
                (Tensor::randn([2, n, 64], 0., 0.5, &mut rng), Tensor::randn([2, n, 64], 0., 0.5, &mut rng));
            let y_c = cpu.forward_tokens(&x_c, gh, gw, num_reg, DType::F32).unwrap();
            let g_c = y_c.backward_with(&go).unwrap();
            let x = x_c.to_device(dev).unwrap();
            let y = blk.forward_tokens(&x, gh, gw, num_reg, DType::F16).unwrap();
            let y_ng =
                folo_core::with_no_grad(|| blk.forward_tokens(&x, gh, gw, num_reg, DType::F16)).unwrap();
            close_tensor(&y, &y_c, 2e-3, 2e-3, "pre-narrow train");
            close_tensor(&y_ng, &y_c, 2e-3, 2e-3, "pre-narrow eval");
            let g = y.backward_with(&go.to_device(dev).unwrap()).unwrap();
            close_scale(
                &f32s(g.get(blk.qkv.bias.as_ref().unwrap()).unwrap()),
                &f32s(g_c.get(cpu.qkv.bias.as_ref().unwrap()).unwrap()),
                1e-2,
                2e-2,
                true,
                "pre-narrow d_bias",
            );
        }
    });
}
