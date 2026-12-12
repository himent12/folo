//! Leader-side deterministic reduction. Parallelize requests across ranks, then add
//! in rank order in f64. Only one block per peer is ever buffered.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use folo_client::Client;
use folo_vision::train::swarm::{Block, Boundary};
use folo_vision::{Error, Result};

const POLL: Duration = Duration::from_millis(40);
const TRANSIENT_GRACE: Duration = Duration::from_secs(30);

pub(super) fn encode(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) fn decode(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes)
}

fn parallel<T: Send>(
    peers: &[Client],
    stop: &AtomicBool,
    call: impl Fn(&Client) -> folo_client::Result<Option<T>> + Sync,
) -> Result<Vec<T>> {
    let cancelled = AtomicBool::new(false);
    let start = Instant::now();
    std::thread::scope(|scope| {
        let run = |(i, client): (usize, &Client)| {
            let mut transient = None;
            let mut delay = POLL;
            loop {
                if stop.load(Ordering::Relaxed) || cancelled.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                let failure = match call(client) {
                    Ok(Some(result)) => return Ok(Some(result)),
                    Ok(None) => {
                        transient = None;
                        delay = POLL;
                        None
                    }
                    Err(e)
                        if e.is_transient()
                            && transient.get_or_insert_with(Instant::now).elapsed() < TRANSIENT_GRACE =>
                    {
                        delay = (delay * 2).min(Duration::from_secs(2));
                        None
                    }
                    // Never repeat a server-supplied error body or a credential in run logs.
                    Err(e) => Some(format!("request failed ({})", e.status.map_or(0, |s| s.as_u16()))),
                };
                if failure.is_some() || start.elapsed() >= super::TIMEOUT {
                    cancelled.store(true, Ordering::Relaxed);
                    let reason = failure.unwrap_or_else(|| "timed out".into());
                    return Err(Error::Failed(format!("swarm worker {} {reason}", i + 2)));
                }
                let until = Instant::now() + delay;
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

fn broadcast(peers: &[Client], path: &str, bytes: &[u8], stop: &AtomicBool) -> Result<()> {
    parallel(peers, stop, |c| Ok(c.put::<bool>(path, bytes)?.then_some(())))?;
    Ok(())
}

pub(super) fn average(peers: &[Client], block: Block, values: &mut [f32], stop: &AtomicBool) -> Result<()> {
    let path = format!(
        "/swarm/blocks/{}/{}/{}/{}/{}",
        block.epoch, block.batch, block.part, block.layout, block.images
    );
    let len = values.len() * 4;
    let inputs = parallel(peers, stop, |c| {
        let (_, bytes) = c.get_bytes_limited(&path, len as u64)?;
        Ok((!bytes.is_empty()).then_some(bytes))
    })?;
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    if inputs.len() != peers.len() {
        return Err(Error::Failed("incomplete swarm reduction".into()));
    }
    reduce(block, values, inputs)?;
    broadcast(peers, &path, &encode(values), stop)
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
        if !dst.is_finite() {
            return Err(Error::Failed("a swarm worker produced a non-finite value".into()));
        }
    }
    Ok(())
}

pub(super) fn peer_scalers(
    peers: &[Client],
    epoch: u32,
    stop: &AtomicBool,
) -> Result<Vec<folo_nn::GradScaler>> {
    let path = format!("/swarm/boundary/{epoch}");
    let inputs = parallel(peers, stop, |c| {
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

pub(super) fn finish(peers: &[Client], boundary: &Boundary, stop: &AtomicBool) -> Result<()> {
    let path = format!("/swarm/boundary/{}", boundary.epoch);
    broadcast(peers, &path, &serde_json::to_vec(boundary).expect("boundary serializes"), stop)
}

#[cfg(test)]
mod tests {
    use super::*;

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
