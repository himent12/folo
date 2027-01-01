//! Unit tests for in-process [`LocalExchange`] synchronization, weighted averaging, scalers,
//! boundary broadcast, cross-collective/epoch mismatch detection, cancellation, panic safety,
//! worker partitioning, heterogeneous per-GPU `auto_batch` resolution, and which failure a run reports.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use folo_api::{LogLevel, RunEvent, RunStatus};
use folo_core::Device;
use folo_gpu::{MemoryBudget, MemoryLimits, MemoryUsage};
use folo_nn::GradScaler;
use folo_nn::io::ModelConfig;

use super::{small_cfg, synthetic_data};
use crate::error::Error;
use crate::train::local_swarm::{
    LocalExchange, LocalSwarmTrainer, PARALLEL_REDUCE_THRESHOLD, RankOutcome, partition_workers,
    resolve_swarm_auto_batch_for_budgets, take_root_error,
};
use crate::train::swarm::{Block, Boundary, Exchange, Swarm};
use crate::train::{OptimizerChoice, TrainConfig, TrainOptions, TrainSummary};

const SYNC_TIMEOUT: Duration = Duration::from_secs(5);

/// Runs `f` on a background thread and fails fast if it exceeds `timeout` so any deadlock
/// regression reports immediately instead of hanging CI.
fn run_with_timeout<T: Send + 'static>(
    timeout: Duration,
    label: &str,
    f: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let _ = tx.send(out);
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
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("deadlock/timeout after {timeout:?} in `{label}`");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let _ = handle.join();
            panic!("test thread for `{label}` exited without sending a result");
        }
    }
}

fn test_block(epoch: u32, batch: usize, part: usize, images: usize) -> Block {
    Block { epoch, batch, part, layout: 0x1234_5678, images }
}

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

fn expected_weighted_mean(block: Block, inputs: &[Vec<f32>]) -> Vec<f32> {
    let size = inputs.len();
    let len = inputs[0].len();
    (0..len)
        .map(|j| {
            let mut acc = 0.0_f64;
            for (r, v) in inputs.iter().enumerate() {
                acc += f64::from(v[j]) * block.weight(r, size);
            }
            acc as f32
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
            let group = LocalExchange::group(world_size).unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            std::thread::scope(|s| {
                let handles: Vec<_> = group
                    .into_iter()
                    .zip(inputs)
                    .map(|(ex, mut vals)| {
                        let stop = stop.clone();
                        s.spawn(move || {
                            ex.average(block, &mut vals, &stop).unwrap();
                            let b2 = Block { part: 1, ..block };
                            let mut vals2 = vals.clone();
                            ex.average(b2, &mut vals2, &stop).unwrap();
                            (vals, vals2)
                        })
                    })
                    .collect();
                for h in handles {
                    let (v1, v2) = h.join().unwrap();
                    assert_eq!(v1.len(), want.len());
                    for (a, b) in v1.iter().zip(&want) {
                        assert_eq!(a.to_bits(), b.to_bits(), "bit-exact rank-ordered mean mismatch");
                    }
                    assert!(v2.iter().all(|x| x.is_finite()));
                }
            });
        }
    });
}

#[test]
fn local_exchange_zero_weight_and_nonfinite_inputs() {
    run_with_timeout(SYNC_TIMEOUT, "zero_weight_and_inf", || {
        let stop = Arc::new(AtomicBool::new(false));

        // 1 image across 2 ranks -> rank 0 weight = 1.0, rank 1 weight = 0.0.
        let block = test_block(1, 0, 0, 1);
        assert_eq!((block.weight(0, 2), block.weight(1, 2)), (1.0, 0.0));
        let group = LocalExchange::group(2).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let (st0, st1) = (stop.clone(), stop.clone());
            let h0 = s.spawn(move || {
                let mut v = [1.25_f32, -3.5, 0.0];
                ex0.average(block, &mut v, &st0).unwrap();
                v
            });
            let h1 = s.spawn(move || {
                let mut v = [999.0_f32, -42.0, 7.0];
                ex1.average(block, &mut v, &st1).unwrap();
                v
            });
            assert_eq!(h0.join().unwrap(), [1.25, -3.5, 0.0]);
            assert_eq!(h1.join().unwrap(), [1.25, -3.5, 0.0]);
        });

        // +Inf and -Inf on a zero-weight rank are still rejected immediately without deadlock.
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let group = LocalExchange::group(2).unwrap();
            std::thread::scope(|s| {
                let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
                let (st0, st1) = (stop.clone(), stop.clone());
                let h0 = s.spawn(move || ex0.average(block, &mut [1.0, 2.0], &st0));
                let h1 = s.spawn(move || {
                    ex1.wait_for_average_arrivals(1);
                    ex1.average(block, &mut [bad, 2.0], &st1)
                });
                let (r0, r1) = (h0.join().unwrap(), h1.join().unwrap());
                assert!(r0.is_err() && r1.is_err(), "expected error for {bad}: {r0:?} / {r1:?}");
                assert!(r1.unwrap_err().to_string().contains("non-finite"));
            });
        }

        // Zero images on an epoch boundary yields NaN weights and is rejected cleanly.
        let zero_block = test_block(1, 0, 0, 0);
        let group = LocalExchange::group(2).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let (st0, st1) = (stop.clone(), stop.clone());
            let h0 = s.spawn(move || ex0.average(zero_block, &mut [1.0, 2.0], &st0));
            let h1 = s.spawn(move || ex1.average(zero_block, &mut [3.0, 4.0], &st1));
            assert!(h0.join().unwrap().is_err() && h1.join().unwrap().is_err());
        });
    });
}

#[test]
fn local_exchange_peer_scalers_and_finish_broadcast() {
    run_with_timeout(SYNC_TIMEOUT, "peer_scalers_and_finish", || {
        let group = LocalExchange::group(3).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let mut s1 = GradScaler::new();
        s1.update(true);
        let mut s2 = GradScaler::new();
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
            let want_boundary = leader_boundary.clone();
            let (stop0, stop1, stop2) = (stop.clone(), stop.clone(), stop.clone());
            let (s1_json, s2_json) = (s1.to_json(), s2.to_json());

            let h1 = s.spawn(move || {
                let mut b = test_boundary(2, Some(s1_json));
                ex1.finish(&mut b, &stop1).unwrap();
                b
            });
            let h2 = s.spawn(move || {
                let mut b = test_boundary(2, Some(s2_json));
                ex2.finish(&mut b, &stop2).unwrap();
                b
            });
            let h0 = s.spawn(move || {
                let peers = ex0.peer_scalers(2, &stop0).unwrap();
                assert_eq!(peers.len(), 2);
                assert_eq!(peers[0].scale(), s1.scale());
                assert_eq!(peers[1].scale(), s2.scale());
                let mut b = leader_boundary;
                ex0.finish(&mut b, &stop0).unwrap();
            });
            h0.join().unwrap();
            assert_eq!(h1.join().unwrap(), want_boundary);
            assert_eq!(h2.join().unwrap(), want_boundary);
        });

        // Valid async overlap: leader publishes finish(1) and already enters average(epoch 2)
        // before follower consumes finish(1) and joins average(epoch 2).
        let group = LocalExchange::group(2).unwrap();
        let mut leader_b = test_boundary(1, None);
        leader_b.step = 9;
        group[0].finish(&mut leader_b, &stop).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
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
            assert_eq!(h0.join().unwrap(), [4.0, 6.0]);
            assert_eq!(h1.join().unwrap(), [4.0, 6.0]);
        });
    });
}

#[test]
fn local_exchange_block_and_length_mismatch_wakes_all_ranks_without_deadlock() {
    run_with_timeout(SYNC_TIMEOUT, "block_and_length_mismatch", || {
        let stop = Arc::new(AtomicBool::new(false));
        let group = LocalExchange::group(2).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let (st0, st1) = (stop.clone(), stop.clone());
            let h0 = s.spawn(move || ex0.average(test_block(1, 0, 0, 6), &mut [1.0, 2.0], &st0));
            let h1 = s.spawn(move || ex1.average(test_block(1, 0, 1, 6), &mut [3.0, 4.0], &st1));
            let (r0, r1) = (h0.join().unwrap(), h1.join().unwrap());
            assert!(r0.is_err() && r1.is_err(), "expected mismatch error on both ranks: {r0:?} / {r1:?}");
            assert!(r0.unwrap_err().to_string().contains("mismatch"));
        });

        let group = LocalExchange::group(2).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let (st0, st1) = (stop.clone(), stop.clone());
            let h0 = s.spawn(move || ex0.average(test_block(1, 0, 0, 6), &mut [1.0, 2.0], &st0));
            let h1 = s.spawn(move || ex1.average(test_block(1, 0, 0, 6), &mut [3.0, 4.0, 5.0], &st1));
            assert!(h0.join().unwrap().is_err() && h1.join().unwrap().is_err());
        });
    });
}

#[test]
fn local_exchange_cross_collective_and_bidirectional_epoch_mismatches_never_deadlock() {
    run_with_timeout(SYNC_TIMEOUT, "cross_collective_and_epoch_mismatches", || {
        let stop = Arc::new(AtomicBool::new(false));
        let scaler_json = Some(GradScaler::new().to_json());

        // 1a. Rank 0 waits in average(), then Rank 1 calls finish() -> both fail fast.
        let group = LocalExchange::group(2).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let (st0, st1) = (stop.clone(), stop.clone());
            let h0 = s.spawn(move || ex0.average(test_block(1, 0, 0, 4), &mut [1.0, 2.0], &st0));
            let h1 = s.spawn(move || {
                ex1.wait_for_average_arrivals(1);
                ex1.finish(&mut test_boundary(1, None), &st1)
            });
            let (r0, r1) = (h0.join().unwrap(), h1.join().unwrap());
            assert!(r0.is_err() && r1.is_err(), "1a: {r0:?} / {r1:?}");
            assert!(r1.unwrap_err().to_string().contains("collective mismatch"));
        });

        // 1b. Reverse arrival: Rank 1 waits in finish(), then Rank 0 calls average() -> both fail fast.
        let group = LocalExchange::group(2).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let (st0, st1) = (stop.clone(), stop.clone());
            let h1 = s.spawn(move || ex1.finish(&mut test_boundary(1, None), &st1));
            let h0 = s.spawn(move || {
                ex0.wait_for_follower_finish(1, 1);
                ex0.average(test_block(1, 0, 0, 4), &mut [1.0, 2.0], &st0)
            });
            let (r0, r1) = (h0.join().unwrap(), h1.join().unwrap());
            assert!(r0.is_err() && r1.is_err(), "1b: {r0:?} / {r1:?}");
            assert!(r0.unwrap_err().to_string().contains("collective mismatch"));
        });

        // 2a. Rank 0 waits in peer_scalers(), then Rank 1 calls average() -> both fail fast.
        let group = LocalExchange::group(2).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let (st0, st1) = (stop.clone(), stop.clone());
            let h0 = s.spawn(move || ex0.peer_scalers(1, &st0));
            let h1 = s.spawn(move || {
                ex1.wait_for_leader_peer_scalers(1);
                ex1.average(test_block(1, 0, 0, 4), &mut [1.0, 2.0], &st1)
            });
            let (r0, r1) = (h0.join().unwrap(), h1.join().unwrap());
            assert!(r0.is_err() && r1.is_err(), "2a: {r0:?} / {r1:?}");
            assert!(r1.unwrap_err().to_string().contains("collective mismatch"));
        });

        // 2b. Reverse arrival: Rank 1 waits in average(), then Rank 0 calls peer_scalers() -> both fail fast.
        let group = LocalExchange::group(2).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let (st0, st1) = (stop.clone(), stop.clone());
            let h1 = s.spawn(move || ex1.average(test_block(1, 0, 0, 4), &mut [1.0, 2.0], &st1));
            let h0 = s.spawn(move || {
                ex0.wait_for_average_arrivals(1);
                ex0.peer_scalers(1, &st0)
            });
            let (r0, r1) = (h0.join().unwrap(), h1.join().unwrap());
            assert!(r0.is_err() && r1.is_err(), "2b: {r0:?} / {r1:?}");
            assert!(r0.unwrap_err().to_string().contains("collective mismatch"));
        });

        // 3. Rank 1 waits in average(), then Rank 0 calls finish() -> both fail fast.
        let group = LocalExchange::group(2).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let (st0, st1) = (stop.clone(), stop.clone());
            let h1 = s.spawn(move || ex1.average(test_block(1, 0, 0, 4), &mut [1.0, 2.0], &st1));
            let h0 = s.spawn(move || {
                ex0.wait_for_average_arrivals(1);
                ex0.finish(&mut test_boundary(1, None), &st0)
            });
            assert!(h0.join().unwrap().is_err() && h1.join().unwrap().is_err());
        });

        // 4. Bidirectional finish epoch mismatches (both (1, 2) and (2, 1), both arrival orders!).
        for (lead_ep, foll_ep) in [(2u32, 1u32), (1u32, 2u32)] {
            // Follower arrives first, then leader arrives with mismatched epoch.
            let group = LocalExchange::group(2).unwrap();
            std::thread::scope(|s| {
                let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
                let (st0, st1) = (stop.clone(), stop.clone());
                let h1 = s.spawn(move || ex1.finish(&mut test_boundary(foll_ep, None), &st1));
                let h0 = s.spawn(move || {
                    ex0.wait_for_follower_finish(foll_ep, 1);
                    ex0.finish(&mut test_boundary(lead_ep, None), &st0)
                });
                let (r0, r1) = (h0.join().unwrap(), h1.join().unwrap());
                assert!(r0.is_err() && r1.is_err(), "foll-first ({lead_ep},{foll_ep}): {r0:?}/{r1:?}");
            });

            // Leader publishes first, then follower arrives with mismatched epoch.
            let group = LocalExchange::group(2).unwrap();
            group[0].finish(&mut test_boundary(lead_ep, None), &stop).unwrap();
            let err = group[1].finish(&mut test_boundary(foll_ep, None), &stop).unwrap_err();
            assert!(err.to_string().contains("epoch boundary mismatch"), "{err}");
        }

        // 5. Bidirectional peer_scalers vs follower finish epoch mismatches.
        for leader_first in [true, false] {
            let group = LocalExchange::group(2).unwrap();
            let sj = scaler_json.clone();
            std::thread::scope(|s| {
                let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
                let (st0, st1) = (stop.clone(), stop.clone());
                let h0 = s.spawn(move || {
                    if !leader_first {
                        ex0.wait_for_follower_finish(2, 1);
                    }
                    ex0.peer_scalers(1, &st0)
                });
                let h1 = s.spawn(move || {
                    if leader_first {
                        ex1.wait_for_leader_peer_scalers(1);
                    }
                    ex1.finish(&mut test_boundary(2, sj), &st1)
                });
                assert!(h0.join().unwrap().is_err() && h1.join().unwrap().is_err());
            });
        }

        // 6. Follower-to-follower epoch mismatch in a 3-rank group.
        let group = LocalExchange::group(3).unwrap();
        std::thread::scope(|s| {
            let (ex1, ex2) = (Arc::clone(&group[1]), Arc::clone(&group[2]));
            let (st1, st2) = (stop.clone(), stop.clone());
            let h1 = s.spawn(move || ex1.finish(&mut test_boundary(1, None), &st1));
            let h2 = s.spawn(move || {
                ex2.wait_for_follower_finish(1, 1);
                ex2.finish(&mut test_boundary(2, None), &st2)
            });
            assert!(h1.join().unwrap().is_err() && h2.join().unwrap().is_err());
        });
    });
}

#[test]
fn local_exchange_abort_panic_stop_and_leader_drop_never_deadlock() {
    run_with_timeout(SYNC_TIMEOUT, "abort_panic_stop_leader_drop", || {
        let stop = Arc::new(AtomicBool::new(false));

        // Explicit abort wakes waiting peer immediately and sets `Exchange::is_aborted`.
        let group = LocalExchange::group(2).unwrap();
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let st0 = stop.clone();
            let h0 = s.spawn(move || ex0.average(test_block(1, 0, 0, 4), &mut [1.0, 2.0], &st0));
            ex1.wait_for_average_arrivals(1);
            ex1.abort("simulated rank 1 failure");
            let err = h0.join().unwrap().unwrap_err();
            assert!(err.to_string().contains("simulated rank 1 failure"), "{err}");
            assert!(group[0].is_aborted());
            assert!(Exchange::is_aborted(group[0].as_ref()));
            assert_eq!(
                Exchange::abort_reason(group[0].as_ref()).as_deref(),
                Some("simulated rank 1 failure")
            );
        });

        // Panic on rank 1 unwinds and drops LocalExchange, waking waiting rank 0 with an error.
        let mut group = LocalExchange::group(2).unwrap();
        let ex1 = group.pop().unwrap();
        let ex0 = group.pop().unwrap();
        let st0 = stop.clone();
        let h0 = std::thread::spawn(move || ex0.average(test_block(1, 0, 0, 4), &mut [1.0, 2.0], &st0));
        let h1 = std::thread::spawn(move || {
            ex1.wait_for_average_arrivals(1);
            panic!("boom on rank 1");
        });
        assert!(h1.join().is_err());
        let err = h0.join().unwrap().unwrap_err();
        assert!(err.to_string().contains("panicked"), "{err}");

        // Shared stop flag cancels waiting rank cleanly without setting aborted.
        let group = LocalExchange::group(2).unwrap();
        let shared_stop = Arc::new(AtomicBool::new(false));
        std::thread::scope(|s| {
            let ex0 = Arc::clone(&group[0]);
            let st0 = shared_stop.clone();
            let h0 = s.spawn(move || ex0.average(test_block(1, 0, 0, 4), &mut [1.0, 2.0], &st0));
            group[1].wait_for_average_arrivals(1);
            shared_stop.store(true, Ordering::Relaxed);
            assert!(h0.join().unwrap().is_ok());
            assert!(!group[0].is_aborted());
        });

        // Disjoint stop flag on one rank wakes the other rank cleanly instead of hanging.
        let group = LocalExchange::group(2).unwrap();
        let stop0 = Arc::new(AtomicBool::new(false));
        let stop1 = Arc::new(AtomicBool::new(false));
        std::thread::scope(|s| {
            let (ex0, ex1) = (Arc::clone(&group[0]), Arc::clone(&group[1]));
            let (s0, s1) = (stop0.clone(), stop1.clone());
            let h0 = s.spawn(move || ex0.average(test_block(1, 0, 0, 4), &mut [1.0, 2.0], &s0));
            ex1.wait_for_average_arrivals(1);
            s1.store(true, Ordering::Relaxed);
            assert!(ex1.average(test_block(1, 0, 0, 4), &mut [3.0, 4.0], &s1).is_ok());
            assert!(h0.join().unwrap().is_err());
        });

        // Leader publishing `finish(1)` and dropping immediately still lets follower read `finish(1)`.
        let mut group = LocalExchange::group(2).unwrap();
        let ex1 = group.pop().unwrap();
        let ex0 = group.pop().unwrap();
        let mut expected = test_boundary(1, None);
        expected.early_stop = true;
        expected.step = 7;
        let mut leader_b = expected.clone();
        ex0.finish(&mut leader_b, &stop).unwrap();
        drop(ex0);
        let mut follower_b = test_boundary(1, None);
        ex1.finish(&mut follower_b, &stop).unwrap();
        assert_eq!(follower_b, expected);

        // Leader dropping BEFORE publishing `finish(1)` wakes waiting follower with an error.
        let mut group = LocalExchange::group(2).unwrap();
        let ex1 = group.pop().unwrap();
        let ex0 = group.pop().unwrap();
        let st1 = stop.clone();
        let h1 = std::thread::spawn(move || ex1.finish(&mut test_boundary(1, None), &st1));
        ex0.wait_for_follower_finish(1, 1);
        drop(ex0);
        assert!(h1.join().unwrap().is_err());

        // Invalid group sizes rejected.
        assert!(LocalExchange::group(0).is_err());
        assert!(LocalExchange::group(1).is_err());
        assert!(LocalExchange::group(folo_api::MAX_SWARM_SIZE as usize + 1).is_err());
    });
}

#[test]
fn partition_workers_and_heterogeneous_swarm_auto_batch_preserve_limits_and_wd_eff() {
    assert_eq!(partition_workers(0, 4), 0);
    assert_eq!(partition_workers(16, 4), 4);
    assert_eq!(partition_workers(16, 8), 2);
    assert_eq!(partition_workers(3, 8), 1);
    assert_eq!(partition_workers(1, 2), 1);

    let budget = |vram_gib: u64, max_buf_gib: u64| MemoryBudget {
        limits: MemoryLimits {
            dedicated_bytes: Some(vram_gib << 30),
            max_buffer_size: max_buf_gib << 30,
            max_storage_buffer_binding_size: (max_buf_gib << 30).min(2 << 30),
        },
        usage: MemoryUsage::default(),
        reserve_bytes: 0,
    };

    // Heterogeneous GPUs: gpu:1 has tighter VRAM than gpu:0 -> swarm picks gpu:1's tighter batch,
    // and rank 0's plan explicitly bounds `val_batch` even if rank 0 is not first in the budget slice.
    let mut cfg = TrainConfig {
        arch: "folo-n".into(),
        imgsz: 320,
        batch: 16,
        nbs: 64,
        auto_batch: true,
        ..TrainConfig::default()
    };
    let mut probe_cfg = cfg.clone();
    let mconf = ModelConfig::new("n", 2).unwrap();
    let big = budget(24, 4);
    let small = budget(2, 1);
    let mut single_small_cfg = cfg.clone();
    let mut single_small_probe = cfg.clone();
    let (single_small, _) = resolve_swarm_auto_batch_for_budgets(
        &mut single_small_cfg,
        &mut single_small_probe,
        &mconf,
        256,
        2,
        None,
        Device::Gpu(0),
        &[(Device::Gpu(0), small)],
    )
    .unwrap()
    .unwrap();
    let (plan, _) = resolve_swarm_auto_batch_for_budgets(
        &mut cfg,
        &mut probe_cfg,
        &mconf,
        256,
        2,
        None,
        Device::Gpu(0),
        &[(Device::Gpu(1), small), (Device::Gpu(0), big)],
    )
    .unwrap()
    .unwrap();
    assert_eq!(plan.chosen_batch, single_small.chosen_batch);
    assert_eq!(cfg.batch, plan.chosen_batch);

    // Where not even one image fits, the error proposes `--amp` only to a run without it.
    let tiny = MemoryBudget { limits: MemoryLimits { dedicated_bytes: Some(64 << 20), ..big.limits }, ..big };
    for amp in [false, true] {
        let mut cfg = TrainConfig { arch: "folo-n".into(), auto_batch: true, amp, ..TrainConfig::default() };
        let gpus = [(Device::Gpu(0), big), (Device::Gpu(1), tiny)];
        let mut probe = cfg.clone();
        let error = resolve_swarm_auto_batch_for_budgets(
            &mut cfg,
            &mut probe,
            &mconf,
            256,
            2,
            None,
            Device::Gpu(0),
            &gpus,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("cannot fit training on gpu:1: batch 1 does not fit"), "{error}");
        assert_eq!(error.contains("try --amp if `folo doctor` shows tensor cores"), !amp, "{error}");
    }

    // When rank 0 has the smaller VRAM and gpu:1 is larger, rank 0 caps val_batch explicitly.
    let mut cfg_r0_small = TrainConfig {
        arch: "folo-n".into(),
        imgsz: 320,
        batch: 16,
        nbs: 64,
        auto_batch: true,
        ..TrainConfig::default()
    };
    let mut probe_r0_small = cfg_r0_small.clone();
    let (plan_r0_small, _) = resolve_swarm_auto_batch_for_budgets(
        &mut cfg_r0_small,
        &mut probe_r0_small,
        &mconf,
        256,
        2,
        None,
        Device::Gpu(0),
        &[(Device::Gpu(1), big), (Device::Gpu(0), small)],
    )
    .unwrap()
    .unwrap();
    assert!(plan_r0_small.chosen_val_batch <= single_small.chosen_val_batch);

    // Transfer ViT config (`probe_cfg` inherits `transfer = true` + `v2_vit_backbone` -> AdamW
    // under auto rule 7, whereas `cfg` has not mutated `transfer`/`v2_vit_backbone` yet):
    // comparing pre-/post-plan `resolved_wd_mode` on `probe_cfg` must NOT spuriously pin `wd_eff`.
    let mut vit_cfg = TrainConfig {
        arch: "folo2-n".into(),
        imgsz: 320,
        batch: 16,
        nbs: 64,
        auto_batch: true,
        ..TrainConfig::default()
    };
    let mut vit_probe =
        TrainConfig { transfer: true, v2_vit_backbone: Some("vit_t".into()), ..vit_cfg.clone() };
    let mut vit_mconf = ModelConfig::new_v2("n", 2).unwrap();
    vit_mconf.vit_backbone = Some("vit_t".into());
    let (vit_plan, _) = resolve_swarm_auto_batch_for_budgets(
        &mut vit_cfg,
        &mut vit_probe,
        &vit_mconf,
        256,
        2,
        None,
        Device::Gpu(0),
        &[(Device::Gpu(0), big), (Device::Gpu(1), big)],
    )
    .unwrap()
    .unwrap();
    // AdamW (decoupled wd) has constant `resolved_wd_mode` independent of `grad_accum`, so
    // `wd_eff` must remain `None` rather than being spuriously pinned due to comparing AdamW vs MuSGD!
    assert!(vit_plan.fits);
    assert_eq!(vit_cfg.wd_eff, None, "transfer ViT must not spuriously pin wd_eff");
}

fn device_lost_error() -> Error {
    Error::Core(folo_gpu::GpuError::DeviceLost("Unknown: driver reset".into()).into())
}

fn out_of_memory_error() -> Error {
    Error::Core(folo_gpu::GpuError::OutOfMemory("a 512 MiB buffer".into()).into())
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
    let code = |first, mut outcomes: Vec<RankOutcome>| {
        take_root_error(first, &mut outcomes).map(|e| (e.code(), e.to_string()))
    };

    // Ranks 0 and 1 only repeat rank 2's failure.
    assert_eq!(code(Some(2), vec![peer(), peer(), oom()]).unwrap().0, "gpu_out_of_memory");
    // Without a usable first rank (none recorded, or it ended well), the lowest failing one.
    assert_eq!(code(None, vec![ok(), oom(), peer()]).unwrap().0, "gpu_out_of_memory");
    assert_eq!(code(Some(0), vec![ok(), peer()]).unwrap().0, "training_failed");
    assert!(code(Some(1), vec![peer(), Err(())]).unwrap().1.contains("swarm worker 2 panicked"));
    // A rank whose thread cannot be spawned comes last, after those that ran. An earlier panic stays the cause.
    let not_spawned = || Ok(Err(Error::Failed("cannot spawn".into())));
    assert!(code(Some(2), vec![peer(), peer(), not_spawned()]).unwrap().1.contains("cannot spawn"));
    assert!(code(Some(0), vec![Err(()), not_spawned()]).unwrap().1.contains("swarm worker 1 panicked"));
    assert_eq!(code(None, vec![ok(), ok()]), None);
}

/// A follower's exchange that fails its rank with a raw GPU error in the averaging of epoch `at`.
struct FailsAt {
    inner: Arc<dyn Exchange>,
    at: u32,
    error: fn() -> Error,
}

impl Exchange for FailsAt {
    fn average(&self, block: Block, values: &mut [f32], stop: &AtomicBool) -> crate::Result<()> {
        if block.epoch == self.at { Err((self.error)()) } else { self.inner.average(block, values, stop) }
    }
    fn peer_scalers(&self, epoch: u32, stop: &AtomicBool) -> crate::Result<Vec<GradScaler>> {
        self.inner.peer_scalers(epoch, stop)
    }
    fn finish(&self, boundary: &mut Boundary, stop: &AtomicBool) -> crate::Result<()> {
        self.inner.finish(boundary, stop)
    }
    fn is_aborted(&self) -> bool {
        self.inner.is_aborted()
    }
    fn abort_reason(&self) -> Option<String> {
        self.inner.abort_reason()
    }
}

#[test]
fn follower_gpu_failure_after_an_epoch_reports_its_code_and_rank_zeros_checkpoint() {
    let data = synthetic_data(8, &["circle", "square"], 101, 0.25);
    for (error, code) in [
        (device_lost_error as fn() -> Error, "training_failed"),
        (out_of_memory_error as fn() -> Error, "gpu_out_of_memory"),
    ] {
        let dir = folo_test_support::TestDir::new("local-swarm-follower-failure");
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let opts = TrainOptions {
            run_dir: Some(dir.to_path_buf()),
            events: Some(Box::new(move |e: &RunEvent| sink.lock().unwrap().push(e.clone()))),
            ..TrainOptions::default()
        };
        let cfg = small_cfg(OptimizerChoice::Sgd);
        let mut swarm =
            LocalSwarmTrainer::new(cfg, vec![Device::Cpu, Device::Cpu], data.clone(), opts).unwrap();
        let inner = Arc::clone(&swarm.trainers[1].swarm.as_ref().unwrap().exchange);
        swarm.trainers[1].swarm = Some(Swarm::new(1, 2, Arc::new(FailsAt { inner, at: 2, error })).unwrap());

        let err = swarm.run().expect_err("the follower's failure must fail the run");
        assert_eq!(err.code(), code, "{err}");

        let events = events.lock().unwrap();
        let ends: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                RunEvent::Status(s) if s.status != RunStatus::Running => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(ends.len(), 1, "one final status: {ends:?}");
        assert_eq!((ends[0].status, ends[0].error_code.as_deref()), (RunStatus::Failed, Some(code)));

        // The follower saved nothing itself. The advice names what rank 0 wrote after epoch 1.
        let logs: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                RunEvent::Log(l) if matches!(l.level, LogLevel::Error | LogLevel::Info) => {
                    Some(l.message.as_str())
                }
                _ => None,
            })
            .collect();
        let checkpoint = dir.join("weights/last.folo");
        assert!(checkpoint.is_file());
        let advice = logs.iter().find(|m| m.contains("folo train --resume")).expect("resume advice");
        assert!(advice.contains("after epoch 1 "), "{advice}");
        assert!(advice.contains(&folo_api::json::path(&checkpoint)), "{advice}");
        assert!(logs.iter().all(|m| !m.contains("no checkpoint was written yet")), "{logs:?}");
    }
}

#[test]
fn a_rank_that_completed_is_detached_while_its_trainer_lives_on() {
    let data = synthetic_data(8, &["circle", "square"], 103, 0.25);
    let cfg = TrainConfig { epochs: 1, ..small_cfg(OptimizerChoice::Sgd) };
    let mut swarm =
        LocalSwarmTrainer::new(cfg, vec![Device::Cpu, Device::Cpu], data, TrainOptions::default()).unwrap();
    assert_eq!(swarm.run().unwrap().status, RunStatus::Completed);
    // A collective entered now has no peer left: it must fail instead of waiting for one.
    let exchange = Arc::clone(&swarm.trainers[0].swarm.as_ref().unwrap().exchange);
    let err = run_with_timeout(SYNC_TIMEOUT, "average after completion", move || {
        exchange.average(test_block(2, 0, 0, 6), &mut [1.0], &AtomicBool::new(false)).unwrap_err()
    });
    assert!(err.to_string().contains("exited before completing the reduction"), "{err}");
}
