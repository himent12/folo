//! Episode decoding and optional [`SpatialCodec`] pre-encoding for [`super::ValueHeadTrainer`].

use folo_core::{Device, Error as CoreError, Tensor, no_grad, with_autocast};
use folo_data::world::{DoneFlag, WorldDataset};

use super::{ValueEpisode, ValueHeadTrainConfig};
use crate::codec::{
    SpatialCodec, tensor_to_cpu_f32, to_device_if_needed, unpack_rgb24_to_chw_01, with_dataset_rgb24,
};
use crate::error::{Result, WorldError};

pub(super) fn encode_dataset_episodes(
    ds: &dyn WorldDataset,
    codec: &dyn SpatialCodec,
    cfg: &ValueHeadTrainConfig,
) -> Result<Vec<ValueEpisode>> {
    let [w, h] = cfg.image_size;
    let down = codec.spatial_downsample();
    let c_z = codec.latent_channels();
    let (hz, wz) = ((h as usize) / down, (w as usize) / down);
    let frame_elems = c_z
        .checked_mul(hz)
        .and_then(|v| v.checked_mul(wz))
        .ok_or_else(|| WorldError::Invalid("ValueHeadTrainer: latent frame size overflow".into()))?;
    let rgb_frame_bytes = (w as usize)
        .checked_mul(h as usize)
        .and_then(|hw| hw.checked_mul(3))
        .ok_or_else(|| WorldError::Invalid("ValueHeadTrainer: RGB frame size overflow".into()))?;

    let _ng = no_grad();
    let mut encode_device = if codec.is_pixel_identity() { Device::Cpu } else { cfg.device };
    let mut episodes = Vec::with_capacity(ds.len());

    for ep in 0..ds.len() {
        let n = ds.episode_len(ep);
        if n < 2 {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainer: episode `{}` has length {n} (< 2)",
                ds.episode_id(ep)
            )));
        }
        let transitions = ds.get_transitions(ep)?;
        let rewards = transitions.rewards.ok_or_else(|| {
            WorldError::Invalid(format!(
                "ValueHeadTrainer: episode `{}` is missing rewards",
                ds.episode_id(ep)
            ))
        })?;
        let dones = transitions.dones.unwrap_or_else(|| vec![DoneFlag::Running; n - 1]);

        let mut encoded_frames = Vec::with_capacity(n * frame_elems);
        for start in (0..n).step_by(cfg.encode_batch_size) {
            let end = (start + cfg.encode_batch_size).min(n);
            let chunk_len = end - start;
            let mut rgb_buf = vec![0.0f32; chunk_len * rgb_frame_bytes];
            for (bi, fi) in (start..end).enumerate() {
                let dst = &mut rgb_buf[bi * rgb_frame_bytes..(bi + 1) * rgb_frame_bytes];
                with_dataset_rgb24(ds, ep, fi, cfg.image_size, "ValueHeadTrainer", |rgb| {
                    unpack_rgb24_to_chw_01(rgb, w as usize, h as usize, false, dst);
                })?;
            }
            let z_vals = encode_chunk_with_codec(
                codec,
                rgb_buf,
                chunk_len,
                h as usize,
                w as usize,
                &mut encode_device,
                chunk_len * frame_elems,
            )?;
            encoded_frames.extend_from_slice(&z_vals);
        }

        episodes.push(ValueEpisode {
            num_frames: n,
            frame_shape: [c_z, hz, wz],
            frames: encoded_frames,
            rewards,
            dones,
        });
    }

    Ok(episodes)
}

fn encode_chunk_with_codec(
    codec: &dyn SpatialCodec,
    rgb_buf: Vec<f32>,
    chunk_len: usize,
    h: usize,
    w: usize,
    encode_device: &mut Device,
    expected_elems: usize,
) -> Result<Vec<f32>> {
    let cpu_rgb = Tensor::from_vec(rgb_buf, [chunk_len, 3, h, w])?;
    let run_on = |dev: Device| -> Result<Tensor> {
        let inp = to_device_if_needed(cpu_rgb.clone(), dev)?;
        with_autocast(false, || codec.encode(&inp))
    };
    let z = match run_on(*encode_device) {
        Ok(z) => z,
        Err(
            WorldError::Core(CoreError::DeviceMismatch { lhs, rhs, .. })
            | WorldError::Nn(folo_nn::Error::Core(CoreError::DeviceMismatch { lhs, rhs, .. })),
        ) => {
            let alt = if lhs == *encode_device { rhs } else { lhs };
            *encode_device = alt;
            run_on(alt)?
        }
        Err(e) => return Err(e),
    };
    let vals = tensor_to_cpu_f32(&z)?;
    if vals.len() != expected_elems {
        return Err(WorldError::Invalid(format!(
            "ValueHeadTrainer: codec produced {} elements, expected {expected_elems}",
            vals.len()
        )));
    }
    Ok(vals)
}
