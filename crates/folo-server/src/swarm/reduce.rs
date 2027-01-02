//! Leader-side deterministic reduction. Parallelize requests across ranks, then add
//! in rank order in f64. Only one block per peer is ever buffered.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use folo_client::Client;
use folo_vision::train::swarm::{Block, Boundary};
use folo_vision::{Error, Result};

use super::Group;

const POLL: Duration = Duration::from_millis(40);
const TRANSIENT_GRACE: Duration = Duration::from_secs(30);

crate::util::delegate_methods! {
    pub(super) fn encode(values: &[f32]) -> Vec<u8> => values.iter().flat_map(|x| x.to_le_bytes()).collect();
    pub(super) fn decode(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ => bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes);
    // An 8 MiB block can take over a minute in either direction at 1 Mbit/s.
    fn transfer_grace(bytes: usize) -> Duration => TRANSIENT_GRACE + Duration::from_secs(bytes as u64 / 96_000);
}

fn broadcast(group: &Group, path: &str, bytes: &[u8], stop: &AtomicBool) -> Result<()> {
    parallel(group, stop, transfer_grace(bytes.len()), |c| Ok(c.put::<bool>(path, bytes)?.then_some(())))
        .map(|_| ())
}

pub(super) fn finish(group: &Group, boundary: &Boundary, stop: &AtomicBool) -> Result<()> {
    broadcast(
        group,
        &format!("/swarm/boundary/{}", boundary.epoch),
        &serde_json::to_vec(boundary).expect("boundary serializes"),
        stop,
    )
}

fn parallel<T: Send>(
    group: &Group,
    stop: &AtomicBool,
    grace: Duration,
    call: impl Fn(&Client) -> folo_client::Result<Option<T>> + Sync,
) -> Result<Vec<T>> {
    let cancelled = AtomicBool::new(false);
    let peers = &group.peers;
    let collective_deadline = group.deadline.min(Instant::now() + super::TIMEOUT);
    std::thread::scope(|scope| {
        let run = |(i, client): (usize, &Client)| {
            // A healthy "not ready" reply starts a new grace window. Time spent inside
            // the first stalled request counts against the same budget as its retries.
            let mut deadline = collective_deadline.min(Instant::now() + grace);
            let mut delay = POLL;
            loop {
                if stop.load(Ordering::Relaxed) || cancelled.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                if Instant::now() >= deadline {
                    cancelled.store(true, Ordering::Relaxed);
                    return Err(Error::Failed(format!("swarm worker {} timed out", i + 2)));
                }
                match call(&client.until(deadline)) {
                    Ok(Some(result)) => return Ok(Some(result)),
                    Ok(None) => {
                        deadline = collective_deadline.min(Instant::now() + grace);
                        delay = POLL;
                    }
                    Err(e) if e.is_transient() => {
                        delay = (delay * 2).min(Duration::from_secs(2));
                    }
                    // Never repeat a server-supplied error body or a credential in run logs.
                    Err(e) => {
                        cancelled.store(true, Ordering::Relaxed);
                        let status = e.status.map_or(0, |s| s.as_u16());
                        return Err(Error::Failed(format!(
                            "swarm worker {} request failed ({status})",
                            i + 2
                        )));
                    }
                }
                let until = (Instant::now() + delay).min(deadline);
                while Instant::now() < until {
                    if stop.load(Ordering::Relaxed) || cancelled.load(Ordering::Relaxed) {
                        return Ok(None);
                    }
                    std::thread::sleep(POLL.min(until.saturating_duration_since(Instant::now())));
                }
            }
        };
        let handles: Vec<_> = peers.iter().enumerate().map(|p| scope.spawn(move || run(p))).collect();
        let mut results = Vec::with_capacity(peers.len());
        for handle in handles {
            if let Some(v) = handle.join().map_err(|_| Error::Failed("swarm transfer panicked".into()))?? {
                results.push(v);
            }
        }
        Ok(results)
    })
}

pub(super) fn average(group: &Group, block: Block, values: &mut [f32], stop: &AtomicBool) -> Result<()> {
    let path = format!(
        "/swarm/blocks/{}/{}/{}/{}/{}",
        block.epoch, block.batch, block.part, block.layout, block.images
    );
    let len = values.len() * 4;
    let inputs = parallel(group, stop, transfer_grace(len), |c| {
        let (_, bytes) = c.get_bytes_limited(&path, len as u64)?;
        Ok((!bytes.is_empty()).then_some(bytes))
    })?;
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    bail_if!(inputs.len() != group.peers.len(), Error::Failed("incomplete swarm reduction".into()));
    reduce(block, values, inputs)?;
    broadcast(group, &path, &encode(values), stop)
}

fn reduce(block: Block, values: &mut [f32], inputs: Vec<Vec<u8>>) -> Result<()> {
    let size = inputs.len() + 1;
    let w = block.weight(0, size);
    let mut sum: Vec<f64> = values.iter().map(|v| f64::from(*v) * w).collect();
    for (i, bytes) in inputs.into_iter().enumerate() {
        if bytes.len() != values.len() * 4 {
            return Err(Error::Failed(format!("swarm worker {} sent a truncated tensor block", i + 2)));
        }
        let w = block.weight(i + 1, size);
        for (dst, v) in sum.iter_mut().zip(decode(&bytes)) {
            *dst += f64::from(v) * w;
        }
    }
    for (dst, v) in values.iter_mut().zip(sum) {
        *dst = v as f32;
        bail_if!(!dst.is_finite(), Error::Failed("a swarm worker produced a non-finite value".into()));
    }
    Ok(())
}

pub(super) fn peer_scalers(group: &Group, epoch: u32, stop: &AtomicBool) -> Result<Vec<folo_nn::GradScaler>> {
    let path = format!("/swarm/boundary/{epoch}");
    let inputs = parallel(group, stop, TRANSIENT_GRACE, |c| {
        let (_, bytes) = c.get_bytes_limited(&path, 4096)?;
        Ok((!bytes.is_empty()).then_some(bytes))
    })?;
    inputs
        .into_iter()
        .map(|bytes| {
            std::str::from_utf8(&bytes)
                .ok()
                .and_then(|s| folo_nn::GradScaler::from_json(s).ok())
                .ok_or_else(|| Error::Failed("invalid swarm loss scaler".into()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_blocks_get_transfer_time_in_both_directions() {
        assert_eq!(transfer_grace(4096), TRANSIENT_GRACE);
        let grace = transfer_grace(super::super::BLOCK_BYTES);
        assert!(grace >= TRANSIENT_GRACE + Duration::from_secs(68));
        assert!(grace <= Duration::from_secs(120));
    }

    #[test]
    fn a_stalled_first_request_is_bounded_by_the_remaining_run_budget() {
        // Keep the TCP listener open without answering. The worker request would
        // otherwise wait for the client's full timeout, well past the group deadline.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = Client::with_timeouts(
            &format!("http://{}", listener.local_addr().unwrap()),
            Duration::from_secs(1),
            Duration::from_secs(5),
        );
        let group = Group {
            assignment: super::super::Assignment {
                name: "test".into(),
                rank: 0,
                size: 2,
                images: 2,
                budget_s: 1,
                peers: vec![],
            },
            deadline: Instant::now() + Duration::from_millis(100),
            peers: vec![client],
        };
        let error = peer_scalers(&group, 1, &AtomicBool::new(false)).unwrap_err();
        assert!(error.to_string().contains("timed out"), "{error}");
        assert!(Instant::now() < group.deadline + Duration::from_secs(3));
    }

    #[test]
    fn three_ranks_weight_the_uneven_tail_and_reject_missing_or_invalid_floats() {
        let mut block = Block { epoch: 1, batch: 0, part: 3, layout: 0, images: 7 };
        let mut result = [3.0, -7.0];
        let peers = || vec![encode(&[7.0, 0.0]), encode(&[13.0, 3.5])];
        reduce(block, &mut result, peers()).unwrap();
        assert_eq!(result, [7., -2.]);
        block.batch = 512;
        result = [4.0, -3.5];
        reduce(block, &mut result, peers()).unwrap();
        assert_eq!(result, [8., 0.]);
        assert!(reduce(block, &mut result, vec![vec![0; 7]]).is_err());
        assert!(reduce(block, &mut result, vec![encode(&[1.0, f32::NAN])]).is_err());
    }
}
