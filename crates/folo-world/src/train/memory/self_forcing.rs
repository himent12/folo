//! Per-lane autoregressive Self-Forcing helper for multi-step truncated BPTT unrolling.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_data::world::SequenceBatch;

use crate::error::Result;
use crate::model::{WorldModel, match_dtype};
use crate::train::batch::merge_selected_lanes;

/// Deterministically select eligible non-boundary, unpadded batch lanes for BPTT Self-Forcing.
pub(super) fn select_bptt_sf_lanes(
    batch: &SequenceBatch,
    b: usize,
    steps: usize,
    prev_act_step: usize,
    self_forcing_prob: f32,
    rng: &mut Rng,
) -> Vec<u32> {
    let has_step_mask = batch.step_mask.len() >= b * steps;
    let has_dones = batch.dones.len() >= b * steps;
    let mut selected = Vec::new();
    for bi in 0..b {
        let prev_idx = bi * steps + prev_act_step;
        let step_ok = !has_step_mask || batch.step_mask[prev_idx] != 0;
        let not_done = !has_dones || batch.dones[prev_idx] == 0;
        if step_ok && not_done && (self_forcing_prob >= 1.0 || rng.next_f32() < self_forcing_prob) {
            selected.push(bi as u32);
        }
    }
    selected
}

/// Generate detached (`no_grad`) 1-step `t = 0` predictions `x1_hat` from step `k - 1`'s
/// `(prev_ctx, prev_act, prev_h_in)` **only** for `selected_lanes`, and substitute slot `L - 1`
/// of step `k`'s `gt_ctx` via `index_select` (compacting the forward batch to `selected_lanes.len()`
/// and avoiding `0.0 * Inf/NaN` arithmetic on unselected lanes).
///
/// Pixel-space predictions (`!model.config().latent_space`) are clamped to `[-1, 1]`; latent-space
/// Gaussian latents (`model.config().latent_space == true`) remain unclamped.
pub(super) fn apply_bptt_self_forcing<W: WorldModel + ?Sized>(
    model: &W,
    gt_ctx: &Tensor,
    prev_ctx: &Tensor,
    prev_act: &Tensor,
    prev_h_in: Option<&Tensor>,
    selected_lanes: &[u32],
    rng: &mut Rng,
) -> Result<Tensor> {
    let (b, cc, h, w) = gt_ctx.dims4()?;
    let k_sel = selected_lanes.len();
    debug_assert!(k_sel >= 1 && k_sel <= b);
    let cfg = model.config();
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    debug_assert_eq!(cc, c_z * l);
    let device = gt_ctx.device();

    let _ng = no_grad();
    let all_selected = k_sel == b;
    let (in_ctx, in_act, in_h) = if all_selected {
        (prev_ctx.clone(), prev_act.clone(), prev_h_in.cloned())
    } else {
        let sel_cpu = Tensor::from_slice(selected_lanes, [k_sel])?;
        let sel_idx = if device.is_cpu() { sel_cpu } else { sel_cpu.to_device(device)? };
        let c = prev_ctx.index_select(0, &sel_idx)?;
        let a = prev_act.index_select(0, &sel_idx)?;
        let h_sel = prev_h_in.map(|hm| hm.index_select(0, &sel_idx)).transpose()?;
        (c, a, h_sel)
    };

    let t_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
    let tau_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
    let z0 = Tensor::randn_on([k_sel, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
    let pred =
        model.predict_velocity_with_memory(&z0, &in_ctx, &t_zero, &tau_zero, &in_act, in_h.as_ref())?;

    with_autocast(false, || -> Result<Tensor> {
        let v_f32 = match_dtype(&pred.velocity, DType::F32)?;
        let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };
        let next_last = if all_selected {
            x_self
        } else {
            let gt_last_f32 = match_dtype(&gt_ctx.narrow(1, c_z * (l - 1), c_z)?, DType::F32)?;
            merge_selected_lanes(gt_last_f32, x_self, selected_lanes, b, device)?
        };
        if l == 1 {
            Ok(next_last)
        } else {
            let prefix_f32 = match_dtype(&gt_ctx.narrow(1, 0, c_z * (l - 1))?, DType::F32)?;
            Ok(Tensor::cat(&[prefix_f32, next_last], 1)?)
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use folo_core::rng::Rng;
    use folo_core::{DType, Device, Tensor, is_grad_enabled};
    use folo_data::world::SequenceBatch;
    use folo_nn::Module;

    use super::super::{BpttOptions, compute_bptt_microbatch};
    use crate::config::{WorldActionConfig, WorldModelConfig, WorldScale};
    use crate::error::Result;
    use crate::flow::{FlowObjective, FlowObjectiveConfig};
    use crate::model::{VelocityOutput, WorldModel};

    #[test]
    fn bptt_self_forcing_respects_boundaries_clamping_compaction_and_memory_grad() {
        #[derive(Clone)]
        struct CallRec {
            batch: usize,
            grad: bool,
            ctx_grad: bool,
            ctx_slots: Vec<Vec<f32>>,
            act_slots: Vec<Vec<u32>>,
            mem_first: Vec<f32>,
        }
        struct SpyBpttModel {
            cfg: WorldModelConfig,
            step0_mem: Tensor,
            calls: Mutex<Vec<CallRec>>,
        }
        impl Module for SpyBpttModel {}
        impl WorldModel for SpyBpttModel {
            fn config(&self) -> &WorldModelConfig {
                &self.cfg
            }
            fn memory_shape(&self, b: usize, hw: [usize; 2]) -> Option<[usize; 4]> {
                (self.cfg.memory_channels > 0).then_some([b, self.cfg.memory_channels, hw[0] / 8, hw[1] / 8])
            }
            fn predict_velocity(
                &self,
                x: &Tensor,
                c: &Tensor,
                t: &Tensor,
                tau: &Tensor,
                a: &Tensor,
            ) -> Result<VelocityOutput> {
                self.predict_velocity_with_memory(x, c, t, tau, a, None)
            }
            fn predict_velocity_with_memory(
                &self,
                x_t: &Tensor,
                context: &Tensor,
                _: &Tensor,
                _: &Tensor,
                action: &Tensor,
                memory: Option<&Tensor>,
            ) -> Result<VelocityOutput> {
                let (b, c_z, h, w) = x_t.dims4()?;
                let (l, elems) = (self.cfg.context_len, c_z * h * w);
                let cv = context.detach().to_vec::<f32>()?;
                let ctx_slots = (0..b).map(|bi| (0..l).map(|s| cv[(bi * l + s) * elems]).collect()).collect();
                let av = action.detach().to_vec::<u32>()?;
                let act_slots = (0..b).map(|bi| av[bi * l..(bi + 1) * l].to_vec()).collect();
                let mem_first = match memory {
                    Some(m) => {
                        let mv = m.detach().to_vec::<f32>()?;
                        (0..b).map(|bi| mv[bi * (mv.len() / b)]).collect()
                    }
                    None => Vec::new(),
                };
                self.calls.lock().unwrap().push(CallRec {
                    batch: b,
                    grad: is_grad_enabled(),
                    ctx_grad: context.requires_grad(),
                    ctx_slots,
                    act_slots,
                    mem_first,
                });
                let mut velocity =
                    Tensor::full_with([b, c_z, h, w], 2.75, DType::F32, Device::Cpu)?.sub(x_t)?;
                let memory_out = if self.cfg.memory_channels > 0 {
                    let m_shape = [b, self.cfg.memory_channels, h / 8, w / 8];
                    Some(match memory {
                        Some(m) => {
                            velocity = velocity
                                .add(&m.narrow(1, 0, 1)?.broadcast_to([b, c_z, h, w])?.mul_scalar(1e-4)?)?;
                            m.add_scalar(1.0)?
                        }
                        None => self.step0_mem.narrow(0, 0, b)?.broadcast_to(m_shape)?.contiguous()?,
                    })
                } else {
                    None
                };
                Ok(VelocityOutput { velocity, reward: None, done_logits: None, memory_out })
            }
        }

        let make_batch = |b: usize, t: usize, c_z: usize, dones: Vec<u8>, step_mask: Vec<u8>| {
            let plane = c_z * 64;
            let frames =
                (0..b * t).flat_map(|i| std::iter::repeat_n(-0.8 + i as f32 * 0.05, plane)).collect();
            SequenceBatch {
                frames,
                frames_u8: Vec::new(),
                shape: [b, t, c_z, 8, 8],
                actions_discrete: vec![1u32; b * (t - 1)],
                actions_continuous: Vec::new(),
                action_dim: 0,
                rewards: Vec::new(),
                dones,
                frame_mask: vec![1u8; b * t],
                step_mask,
                meta: Vec::new(),
                frame_boxes: None,
            }
        };
        let obj = FlowObjective::new(FlowObjectiveConfig {
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            t_zero_prob: 0.0,
            ..Default::default()
        })
        .unwrap();
        let pixel_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(4)
        .with_reward_done(false);
        let mk_spy = |cfg: WorldModelConfig, b: usize| SpyBpttModel {
            cfg,
            step0_mem: Tensor::ones([b, 1, 1, 1]).requires_grad_(),
            calls: Mutex::new(Vec::new()),
        };
        let run = |spy: &SpyBpttModel,
                   batch: &SequenceBatch,
                   cfg: &WorldModelConfig,
                   bptt_steps: usize,
                   sf: f32,
                   seed: u64| {
            compute_bptt_microbatch(
                &obj,
                spy,
                None,
                batch,
                cfg,
                BpttOptions {
                    bptt_steps,
                    has_rewards: false,
                    has_dones: false,
                    self_forcing_prob: sf,
                    context_noise_std: 0.0,
                    device: Device::Cpu,
                },
                &mut Rng::seed(seed),
            )
            .unwrap()
        };

        let batch = make_batch(
            4,
            5,
            3,
            vec![0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0],
            vec![1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1],
        );
        // 1. sf=0 -> 3 train calls; sf=1 -> 3 train + 2 compacted no_grad SF calls + live BPTT grad only on lane 0.
        let spy_off = mk_spy(pixel_cfg.clone(), 4);
        assert!(run(&spy_off, &batch, &pixel_cfg, 3, 0.0, 10).2 && spy_off.calls.lock().unwrap().len() == 3);

        let spy_px = mk_spy(pixel_cfg.clone(), 4);
        let (tot_px, _, fin_px) = run(&spy_px, &batch, &pixel_cfg, 3, 1.0, 10);
        assert!(fin_px);
        let calls = spy_px.calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 5);
        assert!(calls.iter().all(|c| !c.ctx_grad));
        assert!(!calls[1].grad && calls[1].batch == 1 && !calls[3].grad && calls[3].batch == 4);
        assert_eq!(calls[3].mem_first, vec![1.0, 0.0, 0.0, 0.0]);
        assert!((calls[2].ctx_slots[0][1] - 1.0).abs() < 1e-4 && calls[2].act_slots[0] == vec![1, 1]);
        assert_eq!(calls[2].act_slots[1], vec![4, 1]);
        assert_eq!(calls[2].act_slots[2], vec![4, 1]);
        assert_eq!(calls[2].act_slots[3], vec![4, 1]);
        let d_h0 =
            tot_px.unwrap().backward().unwrap().get(&spy_px.step0_mem).unwrap().to_vec::<f32>().unwrap();
        assert!(d_h0[0].is_finite() && d_h0[0].abs() > 0.0 && d_h0[1..4] == [0.0, 0.0, 0.0]);

        // 2. Latent space stays unclamped (2.75) for L=1 and L=2; all-done batch skips SF forward.
        for l in [1usize, 2] {
            let lat_cfg = WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                l,
                WorldActionConfig::Discrete { num_actions: 4 },
            )
            .with_latent_channels(4)
            .with_memory_channels(4);
            let lat_b = make_batch(1, l + 2, 4, vec![0; l + 1], vec![1; l + 1]);
            let spy_lat = mk_spy(lat_cfg.clone(), 1);
            assert!(run(&spy_lat, &lat_b, &lat_cfg, 2, 1.0, 12).2);
            assert!((spy_lat.calls.lock().unwrap()[2].ctx_slots[0][l - 1] - 2.75).abs() < 1e-3);
        }
        let spy_skip = mk_spy(pixel_cfg.clone(), 2);
        assert!(
            run(&spy_skip, &make_batch(2, 4, 3, vec![0, 1, 0, 0, 2, 0], vec![1; 6]), &pixel_cfg, 2, 1.0, 15)
                .2
        );
        assert_eq!(spy_skip.calls.lock().unwrap().len(), 2);

        // 3. Pre-reset isolation (L=3, bptt=3).
        let iso_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            3,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(4);
        let mut b_a = make_batch(1, 6, 3, vec![0, 0, 1, 0, 0], vec![1; 5]);
        b_a.actions_discrete = vec![0, 1, 2, 3, 1];
        let mut b_b = b_a.clone();
        b_b.frames[0..3 * 3 * 64].fill(-0.99);
        b_b.actions_discrete[0..3].copy_from_slice(&[3, 2, 0]);
        let (sa, sb) = (mk_spy(iso_cfg.clone(), 1), mk_spy(iso_cfg.clone(), 1));
        run(&sa, &b_a, &iso_cfg, 3, 1.0, 99);
        run(&sb, &b_b, &iso_cfg, 3, 1.0, 99);
        let (ca, cb) = (sa.calls.into_inner().unwrap(), sb.calls.into_inner().unwrap());
        assert_eq!(ca.len(), 4);
        for idx in 1..4 {
            assert_eq!(
                (&ca[idx].ctx_slots, &ca[idx].act_slots, &ca[idx].mem_first),
                (&cb[idx].ctx_slots, &cb[idx].act_slots, &cb[idx].mem_first)
            );
        }
    }
}
