//! Host and device letterbox batching and shared GPU image uploads for [`super::Predictor`].

use folo_core::{DType, Device, LetterboxImage, Tensor, no_grad};
use folo_data::{Image, Letterbox};
use rayon::prelude::*;

use crate::error::{Error, Result};

const TAPS_NS: u8 = 2;
const TAPS_CACHE_CAP: usize = 32;
/// `u8` pixel → network input (product, not `/ 255`, matching the device letterbox bit for bit).
const INV_255: f32 = 1.0 / 255.0;

struct CachedTaps {
    prefilters: Vec<[usize; 2]>,
    offsets: Vec<usize>,
    tensor: Tensor,
}

fn build_device_taps(keys: &[[u32; 4]], device: Device) -> Result<CachedTaps> {
    let (mut taps, mut prefilters, mut offsets) =
        (Vec::new(), Vec::with_capacity(keys.len()), Vec::with_capacity(keys.len()));
    for &[sw, sh, rw, rh] in keys {
        let plan = folo_data::resize::resize_plan(sw, sh, rw, rh);
        prefilters.push([plan.prefilter[0] as usize, plan.prefilter[1] as usize]);
        offsets.push(taps.len());
        for t in [&plan.x0, &plan.x1, &plan.wx, &plan.y0, &plan.y1, &plan.wy] {
            taps.extend_from_slice(t);
        }
    }
    let n = taps.len();
    let _g = no_grad();
    let tensor = Tensor::from_vec(taps, [n])?.to_device(device)?;
    Ok(CachedTaps { prefilters, offsets, tensor })
}

fn cached_device_taps(keys: Vec<[u32; 4]>, device: Device) -> Result<(Vec<[usize; 2]>, Vec<usize>, Tensor)> {
    let Some(ctx) = folo_gpu::context_for(device) else {
        let c = build_device_taps(&keys, device)?;
        return Ok((c.prefilters, c.offsets, c.tensor));
    };
    let mut cache_key = Vec::with_capacity(1 + keys.len() * 2);
    cache_key.push(match device {
        Device::Cpu => 0,
        Device::Gpu(id) => (id as u64) + 1,
    });
    for &[sw, sh, rw, rh] in &keys {
        cache_key.push(((sw as u64) << 32) | (sh as u64));
        cache_key.push(((rw as u64) << 32) | (rh as u64));
    }
    let cached =
        ctx.cached_static_value(TAPS_NS, &cache_key, TAPS_CACHE_CAP, || build_device_taps(&keys, device))?;
    Ok((cached.prefilters.clone(), cached.offsets.clone(), cached.tensor.clone()))
}

/// `[B, 3, H, W]` network input (`0..1`) of `imgs` letterboxed with `boxes`, built on the host.
pub fn letterbox_on_host(imgs: &[Image], boxes: &[Letterbox]) -> Result<Tensor> {
    let refs: Vec<&Image> = imgs.iter().collect();
    letterbox_on_host_refs(&refs, boxes)
}

pub(super) fn letterbox_on_host_refs(imgs: &[&Image], boxes: &[Letterbox]) -> Result<Tensor> {
    let [w, h] = check_letterbox(imgs, boxes)?;
    let plane = (w * h) as usize;
    let mut input = folo_core::cpu::take_buffer(imgs.len() * 3 * plane);
    input.par_chunks_mut(3 * plane).zip(imgs.par_iter().zip(boxes)).for_each(|(dst, (&img, lb))| {
        lb.apply_planar_f32(img, folo_data::PAD_VALUE, INV_255, dst);
    });
    Ok(Tensor::from_vec(input, [imgs.len(), 3, h as usize, w as usize])?)
}

/// Packed `[B, H, W]` `u32` `[R, G, B, 0]` letterbox canvases for the direct `u8` CPU int8 stem.
pub(super) fn letterbox_on_host_rgb0(
    imgs: &[&Image],
    boxes: &[Letterbox],
) -> Result<(Vec<u32>, usize, usize)> {
    let [w, h] = check_letterbox(imgs, boxes)?;
    let plane = (w * h) as usize;
    let mut out = folo_core::cpu::q8::alloc(imgs.len(), 4, plane);
    out[..imgs.len() * plane].par_chunks_mut(plane).zip(imgs.par_iter().zip(boxes)).for_each(
        |(dst, (&img, lb))| {
            lb.apply_rgb0_u8(img, folo_data::PAD_VALUE, dst);
        },
    );
    Ok((out, h as usize, w as usize))
}

/// [`letterbox_on_host`] on `device` from raw `u8` images (`None` when the device has no letterbox kernel).
pub fn letterbox_on_device(imgs: &[Image], boxes: &[Letterbox], device: Device) -> Result<Option<Tensor>> {
    letterbox_on_device_as(imgs, boxes, device, DType::F32)
}

/// [`letterbox_on_device`] writing a canvas of `dtype` (`F16` for half-precision inference).
pub fn letterbox_on_device_as(
    imgs: &[Image],
    boxes: &[Letterbox],
    device: Device,
    dtype: DType,
) -> Result<Option<Tensor>> {
    let refs: Vec<&Image> = imgs.iter().collect();
    letterbox_on_device_as_refs(&refs, boxes, device, dtype)
}

pub(super) fn letterbox_on_device_as_refs(
    imgs: &[&Image],
    boxes: &[Letterbox],
    device: Device,
    dtype: DType,
) -> Result<Option<Tensor>> {
    let _ = check_letterbox(imgs, boxes)?;
    let dev_imgs = upload_images(imgs, device)?;
    letterbox_uploaded_on_device(&dev_imgs, imgs, boxes, device, dtype)
}

pub(crate) fn upload_images_on_device(imgs: &[&Image], device: Device) -> Result<Vec<Tensor>> {
    upload_images(imgs, device)
}

pub(crate) fn letterbox_uploaded_on_device(
    dev_imgs: &[Tensor],
    imgs: &[&Image],
    boxes: &[Letterbox],
    device: Device,
    dtype: DType,
) -> Result<Option<Tensor>> {
    let [w, h] = check_letterbox(imgs, boxes)?;
    if dev_imgs.len() != imgs.len() {
        return Err(Error::Config(format!(
            "letterbox: {} device images but {} host images",
            dev_imgs.len(),
            imgs.len()
        )));
    }
    let refs: Vec<&Tensor> = dev_imgs.iter().collect();
    if imgs
        .iter()
        .zip(boxes)
        .all(|(&img, lb)| img.width == w && img.height == h && lb.resized == [w, h] && lb.pad == [0.0, 0.0])
        && let Some(ctx) = folo_gpu::context_for(device)
        && let Some(out) =
            folo_gpu::rgb8_hwc_to_chw_norm_batch(&ctx, device, &refs, h as usize, w as usize, INV_255, dtype)?
    {
        return Ok(Some(out));
    }
    let mut unique_keys: Vec<[u32; 4]> = Vec::new();
    let key_indices: Vec<usize> = imgs
        .iter()
        .zip(boxes)
        .map(|(&img, lb)| {
            let key = [img.width, img.height, lb.resized[0], lb.resized[1]];
            unique_keys.iter().position(|&k| k == key).unwrap_or_else(|| {
                unique_keys.push(key);
                unique_keys.len() - 1
            })
        })
        .collect();
    let (prefilters, offsets, taps) = cached_device_taps(unique_keys, device)?;
    let geoms: Vec<LetterboxImage> = imgs
        .iter()
        .zip(boxes)
        .zip(key_indices)
        .map(|((&img, lb), idx)| LetterboxImage {
            src: [img.width as usize, img.height as usize],
            resized: [lb.resized[0] as usize, lb.resized[1] as usize],
            pad: [lb.pad[0] as usize, lb.pad[1] as usize],
            prefilter: prefilters[idx],
            taps: offsets[idx],
        })
        .collect();
    Ok(Tensor::letterbox_rgb8(
        &refs,
        &taps,
        &geoms,
        [h as usize, w as usize],
        folo_data::PAD_VALUE,
        INV_255,
        dtype,
    )?)
}

fn upload_images(imgs: &[&Image], device: Device) -> Result<Vec<Tensor>> {
    let Some(ctx) = folo_gpu::context_for(device) else {
        let host: Vec<Tensor> = imgs
            .par_iter()
            .map(|&im| Tensor::from_vec(im.data.clone(), [im.height as usize, im.width as usize, 3]))
            .collect::<folo_core::Result<_>>()?;
        return Ok(host.iter().map(|t| t.to_device(device)).collect::<folo_core::Result<_>>()?);
    };
    let caps = ctx.caps();
    let limit = caps.max_buffer_size.min(caps.max_storage_buffer_binding_size) as usize;
    let (mut out, mut rest) = (Vec::with_capacity(imgs.len()), imgs);
    while !rest.is_empty() {
        let (mut total, mut n) = (rest[0].data.len().next_multiple_of(4), 1);
        while n < rest.len() && total + rest[n].data.len().next_multiple_of(4) <= limit {
            total += rest[n].data.len().next_multiple_of(4);
            n += 1;
        }
        out.extend(upload_run(&ctx, &rest[..n], device)?);
        rest = &rest[n..];
    }
    Ok(out)
}

fn upload_run(ctx: &folo_gpu::GpuContext, imgs: &[&Image], device: Device) -> Result<Vec<Tensor>> {
    let (mut offsets, mut total) = (Vec::with_capacity(imgs.len()), 0usize);
    for &im in imgs {
        offsets.push(total);
        total += im.data.len().next_multiple_of(4);
    }
    const CHUNK: usize = 64 * 1024;
    let fill = |start: usize, mut dst: folo_gpu::WriteOnly<'_, [u8]>| {
        let end = start + dst.len();
        for (&im, &off) in imgs.iter().zip(&offsets) {
            let (a, b) = (start.max(off), end.min(off + im.data.len()));
            if a < b {
                dst.slice(a - start..b - start).copy_from_slice(&im.data[a - off..b - off]);
            }
        }
    };
    let (buf, ()) = ctx
        .upload_with(total as u64, |dst| {
            let body = dst.len() / CHUNK * CHUNK;
            let (chunks, tail) = dst.split_at(body);
            let (chunks, _) = chunks.into_chunks::<CHUNK>();
            let chunks: Vec<_> = chunks.into_iter().enumerate().collect();
            chunks.into_par_iter().for_each(|(i, c)| fill(i * CHUNK, c.into()));
            fill(body, tail);
        })
        .map_err(folo_core::Error::from)?;
    let all = folo_gpu::tensor_from_buffer(device, DType::U8, [total], buf)?;
    Ok(imgs
        .iter()
        .zip(offsets)
        .map(|(&im, off)| {
            all.narrow(0, off, im.data.len())?.reshape([im.height as usize, im.width as usize, 3])
        })
        .collect::<folo_core::Result<_>>()?)
}

fn check_letterbox(imgs: &[&Image], boxes: &[Letterbox]) -> Result<[u32; 2]> {
    let first = boxes.first().ok_or_else(|| Error::Config("letterbox: no images".into()))?;
    if imgs.len() != boxes.len() {
        return Err(Error::Config(format!(
            "letterbox: {} images but {} geometries",
            imgs.len(),
            boxes.len()
        )));
    }
    for (&img, lb) in imgs.iter().zip(boxes) {
        if lb.orig != [img.width, img.height] || lb.out != first.out {
            return Err(Error::Config(format!(
                "letterbox: geometry {lb:?} does not fit a {}x{} image on a {:?} canvas",
                img.width, img.height, first.out
            )));
        }
    }
    Ok(first.out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::make_anchors;
    use crate::model::lazy_gpu::{device_bins, device_decode_consts};

    #[test]
    fn gpu_tap_and_decode_caches_are_reclaimed_by_release_memory() {
        let Ok(ctx) = folo_gpu::GpuContext::new() else { return };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return;
        }
        let (dev0, dev1) = (Device::Gpu(19), Device::Gpu(20));
        folo_gpu::register(ctx.clone(), dev0).unwrap();
        folo_gpu::register(ctx.clone(), dev1).unwrap();

        let (_, _, taps0) = cached_device_taps(vec![[32, 24, 16, 12]], dev0).unwrap();
        let (_, _, taps1) = cached_device_taps(vec![[32, 24, 16, 12]], dev1).unwrap();
        let anchors = make_anchors(32, 32, &[8, 16], 0.5);
        let consts0 = device_decode_consts(dev0, &anchors, 16).unwrap();
        let consts1 = device_decode_consts(dev1, &anchors, 16).unwrap();
        let bins0 = device_bins(dev0, 16).unwrap();
        let bins1 = device_bins(dev1, 16).unwrap();
        assert_eq!((taps0.device(), consts0.device(), bins0.device()), (dev0, dev0, dev0));
        assert_eq!((taps1.device(), consts1.device(), bins1.device()), (dev1, dev1, dev1));
        assert_eq!(ctx.static_cache_len(), 6);
        drop((taps0, taps1, consts0, consts1, bins0, bins1));
        assert!(ctx.pool_stats().live_bytes > 0);
        ctx.release_memory().unwrap();
        assert_eq!((ctx.static_cache_len(), ctx.pool_stats().live_bytes), (0, 0));
    }
}
