//! Unit tests for in-process [`LocalExchange`] synchronization, weighted averaging, scalers,
//! boundary broadcast, cross-collective/epoch mismatch detection, cancellation, panic safety,
//! worker partitioning, heterogeneous per-GPU `auto_batch` resolution, and which failure a run reports.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use folo_api::{LogLevel, RunEvent, RunStatus};
use folo_core::Device;
use folo_gpu::{MemoryBudget, MemoryLimits, MemoryUsage};
use folo_nn::GradScaler;
use folo_nn::io::ModelConfig;

use super::{collect_events, opts_dir, small_cfg, synthetic_data};
use crate::error::Error;
use crate::train::local_swarm::{
    LocalExchange, LocalSwarmTrainer, PARALLEL_REDUCE_THRESHOLD, RankOutcome, partition_workers,
    resolve_swarm_auto_batch_for_budgets, take_root_error,
};
use crate::train::swarm::{Block, Boundary, Exchange, Swarm};
use crate::train::{OptimizerChoice, TrainConfig, TrainOptions, TrainSummary};

const SYNC_TIMEOUT: Duration = Duration::from_secs(5);

/// Runs `f` on a background thread and fails fast if it exceeds `timeout`.
fn run_with_timeout<T: Send + 'static>(
    timeout: Duration,
    label: &str,
    f: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let _ = tx.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)));
    });
    match rx.recv_timeout(timeout) {
        Ok(Ok(val)) => {
            let _ = handle.join();
            val
        }
        Ok(Err(payload)) => {
            let _ = handle.join();
            std::panic::resume_unwind(payload);
        }
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("deadlock/timeout after {timeout:?} in `{label}`"),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let _ = handle.join();
            panic!("test thread `{label}` exited without result");
        }
    }
}

crate::short_fns!(
    fn test_block(epoch: u32, batch: usize, part: usize, images: usize) -> Block => Block { epoch, batch, part, layout: 0x1234_5678, images };
    fn pop2() -> (Arc<LocalExchange>, Arc<LocalExchange>) => { let mut g = LocalExchange::group(2).unwrap(); let ex1 = g.pop().unwrap(); (g.pop().unwrap(), ex1) };
    fn avg_pair(ex: &LocalExchange, st: &AtomicBool, vals: &mut [f32]) -> crate::Result<()> => ex.average(test_block(1, 0, 0, 4), vals, st);
    fn fin_ep(ex: &LocalExchange, st: &AtomicBool, ep: u32) -> crate::Result<()> => ex.finish(&mut test_boundary(ep, None), st);
    fn device_lost_error() -> Error => Error::Core(folo_gpu::GpuError::DeviceLost("Unknown: driver reset".into()).into());
    fn out_of_memory_error() -> Error => Error::Core(folo_gpu::GpuError::OutOfMemory("a 512 MiB buffer".into()).into());
);

fn test_boundary(epoch: u32, scaler: Option<String>) -> Boundary {
    Boundary {
        epoch,
        early_stop: false,
        time_limit: false,
        step: 1,
        param_steps: BTreeMap::new(),
        scaler,
        nonfinite_streak: 0,
    }
}

fn two_ranks<A: Send, B: Send>(
    stop: &Arc<AtomicBool>,
    f0: impl FnOnce(Arc<LocalExchange>, Arc<AtomicBool>) -> A + Send,
    f1: impl FnOnce(Arc<LocalExchange>, Arc<AtomicBool>) -> B + Send,
) -> (A, B) {
    let (ex0, ex1) = pop2();
    std::thread::scope(|s| {
        let (st0, st1) = (stop.clone(), stop.clone());
        let (h0, h1) = (s.spawn(move || f0(ex0, st0)), s.spawn(move || f1(ex1, st1)));
        (h0.join().unwrap(), h1.join().unwrap())
    })
}

#[track_caller]
fn assert_both_err<A: std::fmt::Debug, B: std::fmt::Debug>(
    (r0, r1): (crate::Result<A>, crate::Result<B>),
    needle: Option<(usize, &str)>,
    tag: &str,
) {
    assert!(r0.is_err() && r1.is_err(), "{tag}: {r0:?} / {r1:?}");
    if let Some((rank, want)) = needle {
        let err = if rank == 0 { r0.unwrap_err() } else { r1.unwrap_err() };
        assert!(err.to_string().contains(want), "{tag}: {err}");
    }
}

fn expected_weighted_mean(block: Block, inputs: &[Vec<f32>]) -> Vec<f32> {
    (0..inputs[0].len())
        .map(|j| {
            inputs
                .iter()
                .enumerate()
                .map(|(r, v)| f64::from(v[j]) * block.weight(r, inputs.len()))
                .sum::<f64>() as f32
        })
        .collect()
}

#[test]
fn local_exchange_exact_rank_ordered_weighted_mean_for_2_3_and_4_ranks() {
    run_with_timeout(SYNC_TIMEOUT, "weighted_mean_2_3_4_ranks", || {
        for (world_size, images, batch, len) in
            [(2, 5, 0, 17), (3, 7, 0, 31), (3, 7, 128, 31), (4, 11, 0, PARALLEL_REDUCE_THRESHOLD + 513)]
        {
            let block = test_block(1, batch, 0, images);
            let inputs: Vec<Vec<f32>> = (0..world_size)
                .map(|r| {
                    (0..len)
                        .map(|j| {
                            let base = (r as f32 + 1.0) * 1.37e-2 + (j % 19) as f32 * 0.125;
                            if r % 2 == 0 { base } else { -base * 0.75 + 1.0e-5 }
                        })
                        .collect()
                })
                .collect();
            let want = expected_weighted_mean(block, &inputs);
            let (group, stop) = (LocalExchange::group(world_size).unwrap(), Arc::new(AtomicBool::new(false)));
            std::thread::scope(|s| {
                let handles: Vec<_> = group
                    .into_iter()
                    .zip(inputs)
                    .map(|(ex, mut vals)| {
                        let stop = stop.clone();
                        s.spawn(move || {
                            ex.average(block, &mut vals, &stop).unwrap();
                            let mut vals2 = vals.clone();
                            ex.average(Block { part: 1, ..block }, &mut vals2, &stop).unwrap();
                            (vals, vals2)
                        })
                    })
                    .collect();
                for h in handles {
                    let (v1, v2) = h.join().unwrap();
                    assert_eq!(
                        v1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                    assert!(v2.iter().all(|x| x.is_finite()));
                }
            });
        }
    });
}

#[test]
fn local_exchange_zero_weight_and_nonfinite_inputs() {
    run_with_timeout(SYNC_TIMEOUT, "zero_weight_and_inf", || {
        let (stop, block) = (Arc::new(AtomicBool::new(false)), test_block(1, 0, 0, 1));
        assert_eq!((block.weight(0, 2), block.weight(1, 2)), (1.0, 0.0));
        let avg_arr = |mut v: [f32; 3]| {
            move |ex: Arc<LocalExchange>, st: Arc<AtomicBool>| {
                ex.average(block, &mut v, &st).unwrap();
                v
            }
        };
        let (v0, v1) = two_ranks(&stop, avg_arr([1.25, -3.5, 0.0]), avg_arr([999.0, -42.0, 7.0]));
        assert_eq!((v0, v1), ([1.25, -3.5, 0.0], [1.25, -3.5, 0.0]));
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let res = two_ranks(
                &stop,
                |ex, st| ex.average(block, &mut [1.0, 2.0], &st),
                |ex, st| {
                    ex.wait_for_average_arrivals(1);
                    ex.average(block, &mut [bad, 2.0], &st)
                },
            );
            assert_both_err(res, Some((1, "non-finite")), &format!("{bad}"));
        }
        let zb = test_block(1, 0, 0, 0);
        assert_both_err(
            two_ranks(
                &stop,
                |ex, st| ex.average(zb, &mut [1.0, 2.0], &st),
                |ex, st| ex.average(zb, &mut [3.0, 4.0], &st),
            ),
            None,
            "zero images",
        );
    });
}

#[test]
fn local_exchange_peer_scalers_and_finish_broadcast() {
    run_with_timeout(SYNC_TIMEOUT, "peer_scalers_and_finish", || {
        let (group, stop) = (LocalExchange::group(3).unwrap(), Arc::new(AtomicBool::new(false)));
        let (mut s1, mut s2) = (GradScaler::new(), GradScaler::new());
        s1.update(true);
        s2.update(true);
        s2.update(true);
        let leader_boundary = Boundary {
            epoch: 2,
            early_stop: true,
            step: 42,
            param_steps: BTreeMap::from([("backbone.stem.weight".into(), 19)]),
            scaler: Some(s2.to_json()),
            nonfinite_streak: 3,
            time_limit: false,
        };
        std::thread::scope(|s| {
            let (ex0, ex1, ex2) = (Arc::clone(&group[0]), Arc::clone(&group[1]), Arc::clone(&group[2]));
            let (want_b, stop0, stop1, stop2) =
                (leader_boundary.clone(), stop.clone(), stop.clone(), stop.clone());
            let follow = |ex: Arc<LocalExchange>, st: Arc<AtomicBool>, sj| {
                let mut b = test_boundary(2, Some(sj));
                ex.finish(&mut b, &st).unwrap();
                b
            };
            let (j1, j2) = (s1.to_json(), s2.to_json());
            let (h1, h2) = (s.spawn(move || follow(ex1, stop1, j1)), s.spawn(move || follow(ex2, stop2, j2)));
            let h0 = s.spawn(move || {
                let peers = ex0.peer_scalers(2, &stop0).unwrap();
                assert_eq!((peers.len(), peers[0].scale(), peers[1].scale()), (2, s1.scale(), s2.scale()));
                let mut b = leader_boundary;
                ex0.finish(&mut b, &stop0).unwrap();
            });
            h0.join().unwrap();
            assert_eq!((h1.join().unwrap(), h2.join().unwrap()), (want_b.clone(), want_b));
        });
        let (ex0, ex1) = pop2();
        ex0.finish(&mut Boundary { step: 9, ..test_boundary(1, None) }, &stop).unwrap();
        std::thread::scope(|s| {
            let (st0, st1) = (stop.clone(), stop.clone());
            let h0 = s.spawn(move || {
                let mut v = [2.0_f32, 4.0];
                ex0.average(test_block(2, 0, 0, 4), &mut v, &st0).unwrap();
                v
            });
            let h1 = s.spawn(move || {
                ex1.wait_for_average_arrivals(1);
                let mut fb = test_boundary(1, None);
                ex1.finish(&mut fb, &st1).unwrap();
                assert_eq!(fb.step, 9);
                let mut v = [6.0_f32, 8.0];
                ex1.average(test_block(2, 0, 0, 4), &mut v, &st1).unwrap();
                v
            });
            assert_eq!((h0.join().unwrap(), h1.join().unwrap()), ([4.0, 6.0], [4.0, 6.0]));
        });
    });
}

#[test]
fn local_exchange_mismatches_never_deadlock() {
    run_with_timeout(SYNC_TIMEOUT, "mismatches", || {
        let stop = Arc::new(AtomicBool::new(false));
        assert_both_err(
            two_ranks(
                &stop,
                |e, s| e.average(test_block(1, 0, 0, 6), &mut [1.0, 2.0], &s),
                |e, s| e.average(test_block(1, 0, 1, 6), &mut [3.0, 4.0], &s),
            ),
            Some((0, "mismatch")),
            "block",
        );
        assert_both_err(
            two_ranks(
                &stop,
                |e, s| e.average(test_block(1, 0, 0, 6), &mut [1.0, 2.0], &s),
                |e, s| e.average(test_block(1, 0, 0, 6), &mut [3.0, 4.0, 5.0], &s),
            ),
            None,
            "length",
        );
        let scaler_json = Some(GradScaler::new().to_json());
        let avg = |ex: Arc<LocalExchange>, st: Arc<AtomicBool>| avg_pair(&ex, &st, &mut [1.0, 2.0]);
        let cm = |rank| Some((rank, "collective mismatch"));
        assert_both_err(
            two_ranks(&stop, avg, |e, s| {
                e.wait_for_average_arrivals(1);
                fin_ep(&e, &s, 1)
            }),
            cm(1),
            "1a",
        );
        assert_both_err(
            two_ranks(
                &stop,
                |e, s| {
                    e.wait_for_follower_finish(1, 1);
                    avg(e, s)
                },
                |e, s| fin_ep(&e, &s, 1),
            ),
            cm(0),
            "1b",
        );
        assert_both_err(
            two_ranks(
                &stop,
                |e, s| e.peer_scalers(1, &s),
                |e, s| {
                    e.wait_for_leader_peer_scalers(1);
                    avg(e, s)
                },
            ),
            cm(1),
            "2a",
        );
        assert_both_err(
            two_ranks(
                &stop,
                |e, s| {
                    e.wait_for_average_arrivals(1);
                    e.peer_scalers(1, &s)
                },
                avg,
            ),
            cm(0),
            "2b",
        );
        assert_both_err(
            two_ranks(
                &stop,
                |e, s| {
                    e.wait_for_average_arrivals(1);
                    fin_ep(&e, &s, 1)
                },
                avg,
            ),
            None,
            "3",
        );
        for (lead_ep, foll_ep) in [(2u32, 1u32), (1, 2)] {
            assert_both_err(
                two_ranks(
                    &stop,
                    |e, s| {
                        e.wait_for_follower_finish(foll_ep, 1);
                        fin_ep(&e, &s, lead_ep)
                    },
                    |e, s| fin_ep(&e, &s, foll_ep),
                ),
                None,
                &format!("foll-first ({lead_ep},{foll_ep})"),
            );
            let (ex0, ex1) = pop2();
            fin_ep(&ex0, &stop, lead_ep).unwrap();
            assert!(
                fin_ep(&ex1, &stop, foll_ep).unwrap_err().to_string().contains("epoch boundary mismatch")
            );
        }
        for leader_first in [true, false] {
            let sj = scaler_json.clone();
            assert_both_err(
                two_ranks(
                    &stop,
                    |e, s| {
                        if !leader_first {
                            e.wait_for_follower_finish(2, 1);
                        }
                        e.peer_scalers(1, &s)
                    },
                    |e, s| {
                        if leader_first {
                            e.wait_for_leader_peer_scalers(1);
                        }
                        e.finish(&mut test_boundary(2, sj), &s)
                    },
                ),
                None,
                &format!("peer_scalers mismatch leader_first={leader_first}"),
            );
        }
        let group = LocalExchange::group(3).unwrap();
        std::thread::scope(|s| {
            let (ex1, ex2, st1, st2) =
                (Arc::clone(&group[1]), Arc::clone(&group[2]), stop.clone(), stop.clone());
            let h1 = s.spawn(move || fin_ep(&ex1, &st1, 1));
            let h2 = s.spawn(move || {
                ex2.wait_for_follower_finish(1, 1);
                fin_ep(&ex2, &st2, 2)
            });
            assert!(h1.join().unwrap().is_err() && h2.join().unwrap().is_err());
        });
    });
}

#[test]
fn local_exchange_abort_panic_stop_and_leader_drop_never_deadlock() {
    run_with_timeout(SYNC_TIMEOUT, "abort_panic_stop_leader_drop", || {
        let stop = Arc::new(AtomicBool::new(false));

        fn while_waiting(
            s0: Arc<AtomicBool>,
            on_wait: impl FnOnce(&Arc<LocalExchange>),
        ) -> (Arc<LocalExchange>, crate::Result<()>) {
            let (ex0, ex1) = pop2();
            let res = std::thread::scope(|s| {
                let e0 = Arc::clone(&ex0);
                let h0 = s.spawn(move || avg_pair(&e0, &s0, &mut [1.0, 2.0]));
                ex1.wait_for_average_arrivals(1);
                on_wait(&ex1);
                h0.join().unwrap()
            });
            drop(ex1);
            (ex0, res)
        }

        // Explicit abort wakes waiting peer immediately and sets `Exchange::is_aborted`.
        let (ex0, res) = while_waiting(stop.clone(), |ex1| ex1.abort("simulated rank 1 failure"));
        let err = res.unwrap_err();
        assert!(
            err.to_string().contains("simulated rank 1 failure")
                && ex0.is_aborted()
                && Exchange::is_aborted(ex0.as_ref()),
            "{err}"
        );
        assert_eq!(Exchange::abort_reason(ex0.as_ref()).as_deref(), Some("simulated rank 1 failure"));

        // Panic on rank 1 unwinds and drops LocalExchange, waking waiting rank 0 with an error.
        let (ex0, ex1) = pop2();
        let st0 = stop.clone();
        let h0 = std::thread::spawn(move || avg_pair(&ex0, &st0, &mut [1.0, 2.0]));
        let h1 = std::thread::spawn(move || {
            ex1.wait_for_average_arrivals(1);
            panic!("boom on rank 1");
        });
        assert!(h1.join().is_err());
        assert!(h0.join().unwrap().unwrap_err().to_string().contains("panicked"));

        // Shared stop flag cancels waiting rank cleanly without setting aborted.
        let shared_stop = Arc::new(AtomicBool::new(false));
        let ss = shared_stop.clone();
        let (ex0, res) = while_waiting(shared_stop, move |_| ss.store(true, Ordering::Relaxed));
        assert!(res.is_ok() && !ex0.is_aborted());

        // Disjoint stop flag on one rank wakes the other rank cleanly instead of hanging.
        let (s0, s1) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (_, res) = while_waiting(s0, move |ex1| {
            s1.store(true, Ordering::Relaxed);
            assert!(avg_pair(ex1, &s1, &mut [3.0, 4.0]).is_ok());
        });
        assert!(res.is_err());

        // Leader publishing `finish(1)` and dropping immediately still lets follower read `finish(1)`.
        let (ex0, ex1) = pop2();
        let expected = Boundary { early_stop: true, step: 7, ..test_boundary(1, None) };
        let mut leader_b = expected.clone();
        ex0.finish(&mut leader_b, &stop).unwrap();
        drop(ex0);
        let mut follower_b = test_boundary(1, None);
        ex1.finish(&mut follower_b, &stop).unwrap();
        assert_eq!(follower_b, expected);

        // Leader dropping BEFORE publishing `finish(1)` wakes waiting follower with an error.
        let (ex0, ex1) = pop2();
        let st1 = stop.clone();
        let h1 = std::thread::spawn(move || fin_ep(&ex1, &st1, 1));
        ex0.wait_for_follower_finish(1, 1);
        drop(ex0);
        assert!(h1.join().unwrap().is_err());

        for n in [0, 1, folo_api::MAX_SWARM_SIZE as usize + 1] {
            assert!(LocalExchange::group(n).is_err());
        }
    });
}

#[test]
fn partition_workers_and_heterogeneous_swarm_auto_batch_preserve_limits_and_wd_eff() {
    for (total, ranks, want) in [(0, 4, 0), (16, 4, 4), (16, 8, 2), (3, 8, 1), (1, 2, 1)] {
        assert_eq!(partition_workers(total, ranks), want);
    }

    let budget = |vram_gib: u64, max_buf_gib: u64| MemoryBudget {
        limits: MemoryLimits {
            dedicated_bytes: Some(vram_gib << 30),
            max_buffer_size: max_buf_gib << 30,
            max_storage_buffer_binding_size: (max_buf_gib << 30).min(2 << 30),
        },
        usage: MemoryUsage::default(),
        reserve_bytes: 0,
    };

    let resolve = |cfg: &mut TrainConfig,
                   probe: &mut TrainConfig,
                   mc: &ModelConfig,
                   gpus: &[(Device, MemoryBudget)]| {
        resolve_swarm_auto_batch_for_budgets(cfg, probe, mc, 256, 2, None, Device::Gpu(0), gpus)
    };
    let auto_cfg = |arch: &str| TrainConfig {
        arch: arch.into(),
        imgsz: 320,
        batch: 16,
        nbs: 64,
        auto_batch: true,
        ..TrainConfig::default()
    };
    let (mut cfg, mconf, big, small) =
        (auto_cfg("folo-n"), ModelConfig::new("n", 2).unwrap(), budget(24, 4), budget(2, 1));
    let mut probe_cfg = cfg.clone();
    let (mut s_cfg, mut s_probe) = (cfg.clone(), cfg.clone());
    let single_small =
        resolve(&mut s_cfg, &mut s_probe, &mconf, &[(Device::Gpu(0), small)]).unwrap().unwrap().0;
    let plan = resolve(&mut cfg, &mut probe_cfg, &mconf, &[(Device::Gpu(1), small), (Device::Gpu(0), big)])
        .unwrap()
        .unwrap()
        .0;
    assert_eq!((plan.chosen_batch, cfg.batch), (single_small.chosen_batch, plan.chosen_batch));
    let tiny = MemoryBudget { limits: MemoryLimits { dedicated_bytes: Some(64 << 20), ..big.limits }, ..big };
    for amp in [false, true] {
        let mut cfg = TrainConfig { arch: "folo-n".into(), auto_batch: true, amp, ..TrainConfig::default() };
        let mut probe = cfg.clone();
        let error = resolve(&mut cfg, &mut probe, &mconf, &[(Device::Gpu(0), big), (Device::Gpu(1), tiny)])
            .unwrap_err()
            .to_string();
        assert!(error.contains("cannot fit training on gpu:1: batch 1 does not fit"), "{error}");
        assert_eq!(error.contains("try --amp if `folo doctor` shows tensor cores"), !amp, "{error}");
    }
    let (mut cfg_r0, mut probe_r0) = (auto_cfg("folo-n"), auto_cfg("folo-n"));
    let plan_r0 =
        resolve(&mut cfg_r0, &mut probe_r0, &mconf, &[(Device::Gpu(1), big), (Device::Gpu(0), small)])
            .unwrap()
            .unwrap()
            .0;
    assert!(plan_r0.chosen_val_batch <= single_small.chosen_val_batch);
    let mut vit_cfg = auto_cfg("folo2-n");
    let mut vit_probe =
        TrainConfig { transfer: true, v2_vit_backbone: Some("vit_t".into()), ..vit_cfg.clone() };
    let mut vit_mconf = ModelConfig::new_v2("n", 2).unwrap();
    vit_mconf.vit_backbone = Some("vit_t".into());
    let vit_plan =
        resolve(&mut vit_cfg, &mut vit_probe, &vit_mconf, &[(Device::Gpu(0), big), (Device::Gpu(1), big)])
            .unwrap()
            .unwrap()
            .0;
    assert!(vit_plan.fits && vit_cfg.wd_eff.is_none(), "transfer ViT must not spuriously pin wd_eff");
}

#[test]
fn root_error_is_the_first_aborting_rank_then_any_failing_rank() {
    let ok = || {
        Ok(Ok(TrainSummary {
            time_limit: false,
            status: RunStatus::Completed,
            epochs_completed: 1,
            early_stopped: false,
            best: None,
            best_metrics: None,
            epochs: Vec::new(),
            last: None,
            best_weights: None,
        }))
    };
    let peer = || Ok(Err(Error::Failed("the GPU ran out of memory".into())));
    let oom = || Ok(Err(out_of_memory_error()));
    let not_spawned = || Ok(Err(Error::Failed("cannot spawn".into())));
    let code = |first, mut outcomes: Vec<RankOutcome>| {
        take_root_error(first, &mut outcomes).map(|e| (e.code(), e.to_string()))
    };
    assert_eq!(code(Some(2), vec![peer(), peer(), oom()]).unwrap().0, "gpu_out_of_memory");
    assert_eq!(code(None, vec![ok(), oom(), peer()]).unwrap().0, "gpu_out_of_memory");
    assert_eq!(code(Some(0), vec![ok(), peer()]).unwrap().0, "training_failed");
    assert!(code(Some(1), vec![peer(), Err(())]).unwrap().1.contains("swarm worker 2 panicked"));
    assert!(code(Some(2), vec![peer(), peer(), not_spawned()]).unwrap().1.contains("cannot spawn"));
    assert!(code(Some(0), vec![Err(()), not_spawned()]).unwrap().1.contains("swarm worker 1 panicked"));
    assert_eq!(code(None, vec![ok(), ok()]), None);
}

struct FailsAt {
    inner: Arc<dyn Exchange>,
    at: u32,
    error: fn() -> Error,
}
impl Exchange for FailsAt {
    crate::short_fns!(
        fn average(&self, block: Block, values: &mut [f32], stop: &AtomicBool) -> crate::Result<()> => if block.epoch == self.at { Err((self.error)()) } else { self.inner.average(block, values, stop) };
        fn peer_scalers(&self, epoch: u32, stop: &AtomicBool) -> crate::Result<Vec<GradScaler>> => self.inner.peer_scalers(epoch, stop);
        fn finish(&self, boundary: &mut Boundary, stop: &AtomicBool) -> crate::Result<()> => self.inner.finish(boundary, stop);
        fn is_aborted(&self) -> bool => self.inner.is_aborted();
        fn abort_reason(&self) -> Option<String> => self.inner.abort_reason();
    );
}

#[test]
fn follower_gpu_failure_after_an_epoch_reports_its_code_and_rank_zeros_checkpoint() {
    let data = synthetic_data(8, &["circle", "square"], 101, 0.25);
    for (error, code) in
        [(device_lost_error as fn() -> Error, "training_failed"), (out_of_memory_error, "gpu_out_of_memory")]
    {
        let (dir, (events, sink)) =
            (folo_test_support::TestDir::new("local-swarm-follower-failure"), collect_events());
        let mut swarm = LocalSwarmTrainer::new(
            small_cfg(OptimizerChoice::Sgd),
            vec![Device::Cpu; 2],
            data.clone(),
            TrainOptions { events: Some(sink), ..opts_dir(&dir) },
        )
        .unwrap();
        let inner = Arc::clone(&swarm.trainers[1].swarm.as_ref().unwrap().exchange);
        swarm.trainers[1].swarm = Some(Swarm::new(1, 2, Arc::new(FailsAt { inner, at: 2, error })).unwrap());
        assert_eq!(swarm.run().expect_err("follower failure must fail run").code(), code);
        let events = events.lock().unwrap();
        let ends: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                RunEvent::Status(s) if s.status != RunStatus::Running => Some(s),
                _ => None,
            })
            .collect();
        assert!(
            ends.len() == 1
                && (ends[0].status, ends[0].error_code.as_deref()) == (RunStatus::Failed, Some(code))
        );
        let logs: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                RunEvent::Log(l) if matches!(l.level, LogLevel::Error | LogLevel::Info) => {
                    Some(l.message.as_str())
                }
                _ => None,
            })
            .collect();
        let ckpt = dir.join("weights/last.folo");
        assert!(ckpt.is_file());
        let advice = logs.iter().find(|m| m.contains("folo train --resume")).expect("resume advice");
        assert!(
            advice.contains("after epoch 1 ") && advice.contains(&folo_api::json::path(&ckpt)),
            "{advice}"
        );
        assert!(logs.iter().all(|m| !m.contains("no checkpoint was written yet")));
    }
    let mut swarm = LocalSwarmTrainer::new(
        TrainConfig { epochs: 1, ..small_cfg(OptimizerChoice::Sgd) },
        vec![Device::Cpu; 2],
        data,
        TrainOptions::default(),
    )
    .unwrap();
    assert_eq!(swarm.run().unwrap().status, RunStatus::Completed);
    let exchange = Arc::clone(&swarm.trainers[0].swarm.as_ref().unwrap().exchange);
    let err = run_with_timeout(SYNC_TIMEOUT, "average after completion", move || {
        exchange.average(test_block(2, 0, 0, 6), &mut [1.0], &AtomicBool::new(false)).unwrap_err()
    });
    assert!(err.to_string().contains("exited before completing the reduction"), "{err}");
}
