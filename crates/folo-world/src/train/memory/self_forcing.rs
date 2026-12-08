//! Per-lane autoregressive Self-Forcing helper for multi-step truncated BPTT unrolling.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_data::world::SequenceBatch;

use crate::error::Result;
use crate::model::WorldModel;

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
        let v_f32 = if pred.velocity.dtype() == DType::F32 {
            pred.velocity
        } else {
            pred.velocity.to_dtype(DType::F32)?
        };
        // At t = 0, 1-step Euler integrates x1_hat = z0 + 1.0 * v_theta(z0, prev_ctx, 0, 0, prev_act, prev_h_in).
        // Latent-space Gaussian latents must remain unclamped; only pixel-space frames live in [-1, 1].
        let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };

        let next_last = if all_selected {
            x_self
        } else {
            let gt_last = gt_ctx.narrow(1, c_z * (l - 1), c_z)?;
            let gt_last_f32 =
                if gt_last.dtype() == DType::F32 { gt_last } else { gt_last.to_dtype(DType::F32)? };
            let mut merge: Vec<u32> = (0..b as u32).collect();
            for (pos, &lane) in selected_lanes.iter().enumerate() {
                merge[lane as usize] = (b + pos) as u32;
            }
            let merge_cpu = Tensor::from_slice(&merge, [b])?;
            let merge_idx = if device.is_cpu() { merge_cpu } else { merge_cpu.to_device(device)? };
            Tensor::cat(&[gt_last_f32, x_self], 0)?.index_select(0, &merge_idx)?
        };

        if l == 1 {
            Ok(next_last)
        } else {
            let prefix = gt_ctx.narrow(1, 0, c_z * (l - 1))?;
            let prefix_f32 =
                if prefix.dtype() == DType::F32 { prefix } else { prefix.to_dtype(DType::F32)? };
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
        struct CallRecord {
            batch: usize,
            grad_enabled: bool,
            ctx_requires_grad: bool,
            t_vals: Vec<f32>,
            tau_vals: Vec<f32>,
            ctx_slots: Vec<Vec<f32>>,
            act_slots: Vec<Vec<u32>>,
            has_memory: bool,
            mem_first_per_lane: Vec<f32>,
        }

        struct SpyBpttModel {
            cfg: WorldModelConfig,
            pred_target: f32,
            /// Used ONLY on step `k == 0` (`memory.is_none()`) to emit `h_0` without affecting step-0
            /// velocity, so any non-zero gradient on `step0_mem[bi]` strictly proves live BPTT flow
            /// through `h_0 -> h_1 -> ...` on lane `bi`.
            step0_mem: Tensor,
            calls: Mutex<Vec<CallRecord>>,
        }

        impl Module for SpyBpttModel {}

        impl WorldModel for SpyBpttModel {
            fn config(&self) -> &WorldModelConfig {
                &self.cfg
            }
            fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
                (self.cfg.memory_channels > 0).then_some([
                    batch,
                    self.cfg.memory_channels,
                    latent_hw[0] / 8,
                    latent_hw[1] / 8,
                ])
            }
            fn predict_velocity(
                &self,
                x_t: &Tensor,
                context: &Tensor,
                t: &Tensor,
                tau: &Tensor,
                action: &Tensor,
            ) -> Result<VelocityOutput> {
                self.predict_velocity_with_memory(x_t, context, t, tau, action, None)
            }
            fn predict_velocity_with_memory(
                &self,
                x_t: &Tensor,
                context: &Tensor,
                t: &Tensor,
                tau: &Tensor,
                action: &Tensor,
                memory: Option<&Tensor>,
            ) -> Result<VelocityOutput> {
                let (b, c_z, h, w) = x_t.dims4()?;
                let l = self.cfg.context_len;
                let ctx_vals = context.detach().to_vec::<f32>()?;
                let slot_elems = c_z * h * w;
                let ctx_slots =
                    (0..b).map(|bi| (0..l).map(|s| ctx_vals[(bi * l + s) * slot_elems]).collect()).collect();
                let act_vals = action.detach().to_vec::<u32>()?;
                let act_slots = (0..b).map(|bi| act_vals[bi * l..(bi + 1) * l].to_vec()).collect();
                let mem_first_per_lane = match memory {
                    Some(m) => {
                        let mv = m.detach().to_vec::<f32>()?;
                        let lane_elems = mv.len() / b;
                        (0..b).map(|bi| mv[bi * lane_elems]).collect()
                    }
                    None => Vec::new(),
                };
                self.calls.lock().unwrap().push(CallRecord {
                    batch: b,
                    grad_enabled: is_grad_enabled(),
                    ctx_requires_grad: context.requires_grad(),
                    t_vals: t.detach().to_vec::<f32>()?,
                    tau_vals: tau.detach().to_vec::<f32>()?,
                    ctx_slots,
                    act_slots,
                    has_memory: memory.is_some(),
                    mem_first_per_lane,
                });

                // At t = 0: z0 + velocity = pred_target (2.75 > 1.0) so we directly distinguish
                // pixel-space clamping (1.0) from latent-space unclamped (2.75).
                let target_t =
                    Tensor::full_with([b, c_z, h, w], self.pred_target as f64, DType::F32, Device::Cpu)?;
                let mut velocity = target_t.sub(x_t)?;
                let memory_out = if self.cfg.memory_channels > 0 {
                    let m_shape = [b, self.cfg.memory_channels, h / 8, w / 8];
                    match memory {
                        Some(m) => {
                            let h_next = m.add_scalar(1.0)?;
                            // Couple ONLY step k >= 1 velocity to incoming memory (per-lane) so
                            // `step0_mem` receives gradient iff `h_0` stays attached to step `k >= 1`.
                            let lane_bias =
                                m.narrow(1, 0, 1)?.broadcast_to([b, c_z, h, w])?.mul_scalar(1e-4)?;
                            velocity = velocity.add(&lane_bias)?;
                            Some(h_next)
                        }
                        None => Some(self.step0_mem.narrow(0, 0, b)?.broadcast_to(m_shape)?.contiguous()?),
                    }
                } else {
                    None
                };
                Ok(VelocityOutput { velocity, reward: None, done_logits: None, memory_out })
            }
        }

        let make_batch = |b: usize, t: usize, c_z: usize, dones: Vec<u8>, step_mask: Vec<u8>| {
            let plane = c_z * 8 * 8;
            let mut frames = Vec::with_capacity(b * t * plane);
            for bi in 0..b {
                for fi in 0..t {
                    let val = -0.8 + (bi * t + fi) as f32 * 0.05;
                    frames.extend(std::iter::repeat_n(val, plane));
                }
            }
            let steps = t - 1;
            SequenceBatch {
                frames,
                frames_u8: Vec::new(),
                shape: [b, t, c_z, 8, 8],
                actions_discrete: vec![1u32; b * steps],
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
            ..FlowObjectiveConfig::default()
        })
        .unwrap();

        // B = 4, L = 2, bptt_steps = 3 => T = 5, steps = 4 (k=0 -> act_step=1; k=1 -> act_step=2).
        // Lane 0: Running; Lane 1: Terminated at k=0; Lane 2: Truncated at k=0; Lane 3: step_mask[1]=0.
        let batch = make_batch(
            4,
            5,
            3,
            vec![0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0],
            vec![1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1],
        );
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
            pred_target: 2.75,
            step0_mem: Tensor::ones([b, 1, 1, 1]).requires_grad_(),
            calls: Mutex::new(Vec::new()),
        };

        // 1. self_forcing_prob == 0.0 -> zero extra forward passes, exact 3 calls.
        let spy_off = mk_spy(pixel_cfg.clone(), 4);
        let (tot_off, _, fin_off) = compute_bptt_microbatch(
            &obj,
            &spy_off,
            None,
            &batch,
            &pixel_cfg,
            BpttOptions {
                bptt_steps: 3,
                has_rewards: false,
                has_dones: false,
                self_forcing_prob: 0.0,
                context_noise_std: 0.0,
                device: Device::Cpu,
            },
            &mut Rng::seed(10),
        )
        .unwrap();
        assert!(fin_off && tot_off.is_some());
        assert_eq!(spy_off.calls.lock().unwrap().len(), 3);

        // 2. Pixel-space self_forcing_prob == 1.0 -> compacted SF batch (B_sel=1 at k=1, B_sel=4 at k=2),
        //    interior-boundary RepeatFirst + null action reset, and live multi-step BPTT memory grad.
        let spy_px = mk_spy(pixel_cfg.clone(), 4);
        let (tot_px, _, fin_px) = compute_bptt_microbatch(
            &obj,
            &spy_px,
            None,
            &batch,
            &pixel_cfg,
            BpttOptions {
                bptt_steps: 3,
                has_rewards: false,
                has_dones: false,
                self_forcing_prob: 1.0,
                context_noise_std: 0.0,
                device: Device::Cpu,
            },
            &mut Rng::seed(10),
        )
        .unwrap();
        assert!(fin_px);
        let calls = spy_px.calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 5, "expected 3 train + 2 no_grad SF calls");
        assert!(calls.iter().all(|c| !c.ctx_requires_grad), "context must never require grad");
        // [0]=train(k=0), [1]=SF(k=1, compacted B=1), [2]=train(k=1), [3]=SF(k=2, B=4), [4]=train(k=2).
        assert!(calls[0].grad_enabled && !calls[0].has_memory);
        assert!(!calls[1].grad_enabled && !calls[1].has_memory && calls[1].batch == 1);
        assert!(calls[1].t_vals == vec![0.0] && calls[1].tau_vals == vec![0.0]);
        assert!(calls[2].grad_enabled && calls[2].has_memory);
        for (bi, slots) in calls[2].ctx_slots.iter().enumerate() {
            let gt_s0 = -0.8 + (bi * 5 + 1) as f32 * 0.05;
            let gt_s1 = -0.8 + (bi * 5 + 2) as f32 * 0.05;
            if bi == 0 {
                assert!((slots[0] - gt_s0).abs() < 1e-5);
                assert!((slots[1] - 1.0).abs() < 1e-4, "lane 0 pixel SF clamps 2.75 -> 1.0");
                assert_eq!(calls[2].act_slots[bi], vec![1, 1]);
            } else if bi == 1 || bi == 2 {
                // Interior done at k=0 resets pre-boundary slot 0 to RepeatFirst(gt_s1) and null action (4).
                assert!((slots[0] - gt_s1).abs() < 1e-5 && (slots[1] - gt_s1).abs() < 1e-5);
                assert_eq!(calls[2].act_slots[bi], vec![4, 1]);
            } else {
                // Left-padded lane 3 at k=0 stays GT and gets null action in slot 0.
                assert!((slots[0] - gt_s0).abs() < 1e-5 && (slots[1] - gt_s1).abs() < 1e-5);
                assert_eq!(calls[2].act_slots[bi], vec![4, 1]);
            }
        }
        // SF at k=2 sees detached incoming h_1: lane 0 live (1.0), lanes 1/2/3 zeroed (done/padded).
        assert!(!calls[3].grad_enabled && calls[3].has_memory && calls[3].batch == 4);
        assert_eq!(calls[3].mem_first_per_lane, vec![1.0, 0.0, 0.0, 0.0]);
        assert!(calls[4].grad_enabled && calls[4].has_memory);
        for (bi, slots) in calls[4].ctx_slots.iter().enumerate() {
            assert!((slots[1] - 1.0).abs() < 1e-4, "lane {bi} at k=2 self-forced to 1.0");
        }
        // Multi-step BPTT gradient strictly through h_0 -> h_1: live ONLY on lane 0, exact 0 on 1/2/3!
        let grads = tot_px.unwrap().backward().unwrap();
        let d_h0 = grads.get(&spy_px.step0_mem).expect("grad for step0_mem").to_vec::<f32>().unwrap();
        assert!(d_h0[0].is_finite() && d_h0[0].abs() > 0.0, "lane 0 must receive multi-step BPTT grad");
        assert_eq!(&d_h0[1..4], &[0.0, 0.0, 0.0], "done/padded lanes must receive zero BPTT grad");

        // 3. Latent-space (`latent_space = true`) keeps predictions unclamped (`2.75 > 1.0`), for L=1 and L=2.
        for l in [1usize, 2] {
            let lat_cfg = WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                l,
                WorldActionConfig::Discrete { num_actions: 4 },
            )
            .with_latent_channels(4)
            .with_memory_channels(4);
            let t_lat = l + 2;
            let lat_batch = make_batch(1, t_lat, 4, vec![0u8; t_lat - 1], vec![1u8; t_lat - 1]);
            let spy_lat = mk_spy(lat_cfg.clone(), 1);
            let (_, _, fin_lat) = compute_bptt_microbatch(
                &obj,
                &spy_lat,
                None,
                &lat_batch,
                &lat_cfg,
                BpttOptions {
                    bptt_steps: 2,
                    has_rewards: false,
                    has_dones: false,
                    self_forcing_prob: 1.0,
                    context_noise_std: 0.0,
                    device: Device::Cpu,
                },
                &mut Rng::seed(12),
            )
            .unwrap();
            assert!(fin_lat);
            let lat_calls = spy_lat.calls.lock().unwrap();
            assert_eq!(lat_calls.len(), 3);
            assert!((lat_calls[2].ctx_slots[0][l - 1] - 2.75).abs() < 1e-3);
        }

        // 4. All lanes ineligible at k=0 -> zero extra no_grad forward even with self_forcing_prob = 1.0.
        let all_done_batch = make_batch(2, 4, 3, vec![0, 1, 0, 0, 2, 0], vec![1; 6]);
        let spy_skip = mk_spy(pixel_cfg.clone(), 2);
        let (_, _, fin_skip) = compute_bptt_microbatch(
            &obj,
            &spy_skip,
            None,
            &all_done_batch,
            &pixel_cfg,
            BpttOptions {
                bptt_steps: 2,
                has_rewards: false,
                has_dones: false,
                self_forcing_prob: 1.0,
                context_noise_std: 0.0,
                device: Device::Cpu,
            },
            &mut Rng::seed(15),
        )
        .unwrap();
        assert!(fin_skip);
        assert_eq!(spy_skip.calls.lock().unwrap().len(), 2);

        // 5. Interior boundary isolation (`L = 3, bptt_steps = 3`): mutating pre-reset frames & actions
        //    leaves post-reset contexts, actions, and self-forced predictions bit-identical.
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
        // Perturb all pre-reset frames (0..=2) and actions (0..=2); keep post-reset (3..=5, act 3..=4) identical.
        let plane = 3 * 8 * 8;
        for v in &mut b_b.frames[0..3 * plane] {
            *v = -0.99;
        }
        b_b.actions_discrete[0] = 3;
        b_b.actions_discrete[1] = 2;
        b_b.actions_discrete[2] = 0;
        let run_iso = |b: &SequenceBatch| {
            let s = mk_spy(iso_cfg.clone(), 1);
            compute_bptt_microbatch(
                &obj,
                &s,
                None,
                b,
                &iso_cfg,
                BpttOptions {
                    bptt_steps: 3,
                    has_rewards: false,
                    has_dones: false,
                    self_forcing_prob: 1.0,
                    context_noise_std: 0.0,
                    device: Device::Cpu,
                },
                &mut Rng::seed(99),
            )
            .unwrap();
            s.calls.into_inner().unwrap()
        };
        let ca = run_iso(&b_a);
        let cb = run_iso(&b_b);
        // [0]=train(k=0), [1]=train(k=1, skipped SF due to done), [2]=SF(k=2), [3]=train(k=2).
        assert_eq!(ca.len(), 4);
        assert_eq!(cb.len(), 4);
        for idx in 1..4 {
            assert_eq!(
                ca[idx].ctx_slots, cb[idx].ctx_slots,
                "call {idx} post-reset context must be invariant"
            );
            assert_eq!(
                ca[idx].act_slots, cb[idx].act_slots,
                "call {idx} post-reset actions must be invariant"
            );
            assert_eq!(ca[idx].mem_first_per_lane, cb[idx].mem_first_per_lane);
        }
    }
}
