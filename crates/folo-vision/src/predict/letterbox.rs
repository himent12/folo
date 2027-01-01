//! Host and device letterbox batching and shared GPU image uploads for [`super::Predictor`].

use folo_core::{DType, Device, LetterboxImage, Tensor, no_grad};
use folo_data::{Image, Letterbox};
use folo_gpu::WriteOnly;
use rayon::prelude::*;
use std::time::Duration;

use super::ImageView;
use crate::Instant;
use crate::error::{Error, Result};

const TAPS_NS: u8 = 2;
const TAPS_CACHE_CAP: usize = 32;
/// Uploads of packed RGB up to this size are copied on the calling thread. Waking the pool and waiting for it would
/// take longer than its threads save. A 640x640 image fits.
const COPY_HERE_MAX: usize = 1280 << 10;
/// Bytes that one thread copies at a time.
const CHUNK: usize = 64 << 10;
/// A chunk that takes this long (1.3 GB/s) lies in upload memory that the CPU writes slowly (docs/GPU.md, "Uploads on a
/// shared GPU"). It normally takes a few microseconds.
const SLOW_CHUNK: Duration = Duration::from_micros(50);
/// `u8` pixel → network input (product, not `/ 255`, matching the device letterbox bit for bit).
pub(super) const INV_255: f32 = 1.0 / 255.0;

struct CachedTaps {
    prefilters: Vec<[usize; 2]>,
    offsets: Vec<usize>,
    tensor: Tensor,
}

fn build_device_taps(keys: &[[u32; 4]], device: Device, mirror: bool) -> Result<CachedTaps> {
    let (mut taps, mut prefilters, mut offsets) =
        (Vec::new(), Vec::with_capacity(keys.len()), Vec::with_capacity(keys.len()));
    for &[sw, sh, rw, rh] in keys {
        let plan = folo_data::resize::resize_plan(sw, sh, rw, rh);
        prefilters.push([plan.prefilter[0] as usize, plan.prefilter[1] as usize]);
        offsets.push(taps.len());
        // Read exactly the original source samples in the original arithmetic
        // order, but assign their triplets (x0, x1, wx) to reversed columns.
        for t in [&plan.x0, &plan.x1, &plan.wx] {
            let start = taps.len();
            taps.extend_from_slice(t);
            if mirror {
                taps[start..].reverse();
            }
        }
        for t in [&plan.y0, &plan.y1, &plan.wy] {
            taps.extend_from_slice(t);
        }
    }
    let n = taps.len();
    let _g = no_grad();
    let tensor = Tensor::from_vec(taps, [n])?.to_device(device)?;
    Ok(CachedTaps { prefilters, offsets, tensor })
}

fn cached_device_taps(
    keys: Vec<[u32; 4]>,
    device: Device,
    mirror: bool,
) -> Result<(Vec<[usize; 2]>, Vec<usize>, Tensor)> {
    let Some(ctx) = folo_gpu::context_for(device) else {
        let c = build_device_taps(&keys, device, mirror)?;
        return Ok((c.prefilters, c.offsets, c.tensor));
    };
    let mut cache_key = Vec::with_capacity(2 + keys.len() * 2);
    cache_key.push(u64::from(mirror));
    cache_key.push(crate::model::lazy_gpu::device_cache_key(device));
    for &[sw, sh, rw, rh] in &keys {
        cache_key.push(((sw as u64) << 32) | (sh as u64));
        cache_key.push(((rw as u64) << 32) | (rh as u64));
    }
    let cached = ctx.cached_static_value(TAPS_NS, &cache_key, TAPS_CACHE_CAP, || {
        build_device_taps(&keys, device, mirror)
    })?;
    Ok((cached.prefilters.clone(), cached.offsets.clone(), cached.tensor.clone()))
}

/// `[B, 3, H, W]` network input (`0..1`) of `imgs` letterboxed with `boxes`, built on the host.
pub fn letterbox_on_host(imgs: &[Image], boxes: &[Letterbox]) -> Result<Tensor> {
    letterbox_on_host_views(&image_views(imgs), boxes)
}

fn image_views(imgs: &[Image]) -> Vec<ImageView<'_>> {
    imgs.iter().map(ImageView::from).collect()
}

pub(super) fn letterbox_on_host_views(imgs: &[ImageView<'_>], boxes: &[Letterbox]) -> Result<Tensor> {
    let [w, h] = check_letterbox(imgs, boxes)?;
    let plane = (w * h) as usize;
    let mut input = folo_core::cpu::take_buffer(imgs.len() * 3 * plane);
    input.par_chunks_mut(3 * plane).zip(imgs.par_iter().zip(boxes)).for_each(|(dst, (img, lb))| {
        img.letterbox_planar(lb, dst);
    });
    Ok(Tensor::from_vec(input, [imgs.len(), 3, h as usize, w as usize])?)
}

/// Packed `[B, H, W]` `u32` `[R, G, B, 0]` letterbox canvases for the direct `u8` CPU int8 stem.
pub(super) fn letterbox_on_host_rgb0(
    imgs: &[ImageView<'_>],
    boxes: &[Letterbox],
) -> Result<(Vec<u32>, usize, usize)> {
    let [w, h] = check_letterbox(imgs, boxes)?;
    let plane = (w * h) as usize;
    let mut out = folo_core::cpu::q8::alloc(imgs.len(), 4, plane);
    out[..imgs.len() * plane].par_chunks_mut(plane).zip(imgs.par_iter().zip(boxes)).for_each(
        |(dst, (img, lb))| {
            img.letterbox_rgb0(lb, dst);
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
    letterbox_on_device_views(&image_views(imgs), boxes, device, dtype)
}

pub(super) fn letterbox_on_device_views(
    imgs: &[ImageView<'_>],
    boxes: &[Letterbox],
    device: Device,
    dtype: DType,
) -> Result<Option<Tensor>> {
    let _ = check_letterbox(imgs, boxes)?;
    let dev_imgs = upload_images(imgs, device)?;
    sample_uploaded(&dev_imgs, imgs, boxes, device, dtype, false)
}

pub(crate) fn upload_images_on_device(imgs: &[&Image], device: Device) -> Result<Vec<Tensor>> {
    let views: Vec<_> = imgs.iter().map(|&img| img.into()).collect();
    upload_images(&views, device)
}

pub(super) fn sample_uploaded(
    dev_imgs: &[Tensor],
    imgs: &[ImageView<'_>],
    boxes: &[Letterbox],
    device: Device,
    dtype: DType,
    mirror: bool,
) -> Result<Option<Tensor>> {
    let [w, h] = check_letterbox(imgs, boxes)?;
    config_error_if!(
        dev_imgs.len() != imgs.len(),
        "letterbox: {} device images but {} host images",
        dev_imgs.len(),
        imgs.len()
    );
    let refs: Vec<&Tensor> = dev_imgs.iter().collect();
    if !mirror
        && imgs.iter().zip(boxes).all(|(img, lb)| {
            img.width() == w && img.height() == h && lb.resized == [w, h] && lb.pad == [0.0, 0.0]
        })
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
        .map(|(img, lb)| {
            let key = [img.width(), img.height(), lb.resized[0], lb.resized[1]];
            unique_keys.iter().position(|&k| k == key).unwrap_or_else(|| {
                unique_keys.push(key);
                unique_keys.len() - 1
            })
        })
        .collect();
    let (prefilters, offsets, taps) = cached_device_taps(unique_keys, device, mirror)?;
    let mut geoms: Vec<LetterboxImage> = imgs
        .iter()
        .zip(boxes)
        .zip(key_indices)
        .map(|((img, lb), idx)| LetterboxImage {
            src: [img.width() as usize, img.height() as usize],
            resized: [lb.resized[0] as usize, lb.resized[1] as usize],
            pad: [lb.pad[0] as usize, lb.pad[1] as usize],
            prefilter: prefilters[idx],
            taps: offsets[idx],
        })
        .collect();
    if mirror {
        for g in &mut geoms {
            // Exchange asymmetric left and right pads. Keep the original
            // letterbox for mapping detections after undoing the reflection.
            g.pad[0] = (w as usize)
                .checked_sub(g.resized[0])
                .and_then(|remaining| remaining.checked_sub(g.pad[0]))
                .ok_or_else(|| Error::Config("reflected letterbox exceeds canvas width".into()))?;
        }
    }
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

fn upload_images(imgs: &[ImageView<'_>], device: Device) -> Result<Vec<Tensor>> {
    let Some(ctx) = folo_gpu::context_for(device) else {
        let host: Vec<Tensor> = imgs
            .par_iter()
            .map(|im| Tensor::from_vec(im.to_image().data, [im.height() as usize, im.width() as usize, 3]))
            .collect::<folo_core::Result<_>>()?;
        return Ok(host.iter().map(|t| t.to_device(device)).collect::<folo_core::Result<_>>()?);
    };
    let caps = ctx.caps();
    let limit = caps.max_buffer_size.min(caps.max_storage_buffer_binding_size) as usize;
    let (mut out, mut rest) = (Vec::with_capacity(imgs.len()), imgs);
    while !rest.is_empty() {
        let (mut total, mut n) = (rest[0].rgb_len().next_multiple_of(4), 1);
        while n < rest.len() && total + rest[n].rgb_len().next_multiple_of(4) <= limit {
            total += rest[n].rgb_len().next_multiple_of(4);
            n += 1;
        }
        out.extend(upload_run(&ctx, &rest[..n], device)?);
        rest = &rest[n..];
    }
    Ok(out)
}

/// Whether an upload of `total` bytes is copied on the calling thread. Pixels that are converted on the way cost more
/// per byte, so they go to the pool.
fn copies_here(total: usize, imgs: &[ImageView<'_>]) -> bool {
    total <= COPY_HERE_MAX && imgs.iter().all(ImageView::is_packed_rgb)
}

/// Calls `fill` with every part of `dst` and its offset: `here` on the calling thread, otherwise in chunks on the pool.
/// If the first chunk takes `slow` or longer, the pool gets the rest, because more threads may write faster.
fn fill_parts(
    mut dst: WriteOnly<'_, [u8]>,
    here: bool,
    slow: Duration,
    fill: impl Fn(usize, WriteOnly<'_, [u8]>) + Sync,
) {
    let mut start = 0;
    if here {
        start = CHUNK.min(dst.len());
        let (first, rest) = dst.split_at(start);
        let began = Instant::now();
        fill(0, first);
        if began.elapsed() < slow {
            return fill(start, rest);
        }
        dst = rest;
    }
    let body = dst.len() / CHUNK * CHUNK;
    let (chunks, tail) = dst.split_at(body);
    let (chunks, _) = chunks.into_chunks::<CHUNK>();
    let chunks: Vec<_> = chunks.into_iter().enumerate().collect();
    chunks.into_par_iter().for_each(|(i, c)| fill(start + i * CHUNK, c.into()));
    fill(start + body, tail);
}

fn upload_run(ctx: &folo_gpu::GpuContext, imgs: &[ImageView<'_>], device: Device) -> Result<Vec<Tensor>> {
    let (mut offsets, mut total) = (Vec::with_capacity(imgs.len()), 0usize);
    for im in imgs {
        offsets.push(total);
        total += im.rgb_len().next_multiple_of(4);
    }
    let fill = |start: usize, mut dst: WriteOnly<'_, [u8]>| {
        let end = start + dst.len();
        for (im, &off) in imgs.iter().zip(&offsets) {
            let (a, b) = (start.max(off), end.min(off + im.rgb_len()));
            if a < b {
                im.upload(a - off, dst.slice(a - start..b - start));
            }
        }
    };
    let (buf, ()) = ctx
        .upload_with(total as u64, |dst| fill_parts(dst, copies_here(total, imgs), SLOW_CHUNK, fill))
        .map_err(folo_core::Error::from)?;
    let all = folo_gpu::tensor_from_buffer(device, DType::U8, [total], buf)?;
    Ok(imgs
        .iter()
        .zip(offsets)
        .map(|(im, off)| {
            all.narrow(0, off, im.rgb_len())?.reshape([im.height() as usize, im.width() as usize, 3])
        })
        .collect::<folo_core::Result<_>>()?)
}

fn check_letterbox(imgs: &[ImageView<'_>], boxes: &[Letterbox]) -> Result<[u32; 2]> {
    let first = boxes.first().ok_or_else(|| Error::Config("letterbox: no images".into()))?;
    config_error_if!(
        imgs.len() != boxes.len(),
        "letterbox: {} images but {} geometries",
        imgs.len(),
        boxes.len()
    );
    for (img, lb) in imgs.iter().zip(boxes) {
        config_error_if!(
            lb.orig != [img.width(), img.height()] || lb.out != first.out,
            "letterbox: geometry {lb:?} does not fit a {}x{} image on a {:?} canvas",
            img.width(),
            img.height(),
            first.out
        );
    }
    Ok(first.out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::make_anchors;
    use crate::model::lazy_gpu::{device_bins, device_decode_consts};

    #[test]
    fn only_small_uploads_of_packed_rgb_are_copied_on_the_calling_thread() {
        let data = vec![0; 4 * 640 * 640];
        let rgb = |w: u32, h: u32| ImageView::rgb(w, h, &data[..(3 * w * h) as usize]).unwrap();
        let here = |imgs: &[ImageView<'_>]| copies_here(imgs.iter().map(ImageView::rgb_len).sum(), imgs);
        assert!(here(&[rgb(640, 640)]) && here(&[rgb(640, 320); 2]));
        assert!(!here(&[rgb(640, 480); 2]), "the limit holds for all images together");
        assert!(copies_here(COPY_HERE_MAX, &[]) && !copies_here(COPY_HERE_MAX + 1, &[]));
        let rgba = ImageView::rgba(64, 64, &data[..4 * 64 * 64]).unwrap();
        let gaps = ImageView::rgb_with_stride(64, 64, &data[..200 * 64], 200).unwrap();
        assert!(!here(&[rgba]) && !here(&[gaps]) && !here(&[rgb(64, 64), rgba]));
    }

    #[test]
    fn slow_upload_memory_gets_the_pool_after_the_first_chunk() {
        use std::collections::BTreeMap;
        use std::sync::Mutex;
        use std::thread::{ThreadId, current};

        let caller = current().id();
        for len in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 5 * CHUNK + 7] {
            let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 251) as u8 | 1).collect();
            for (here, slow) in [(true, Duration::MAX), (true, Duration::ZERO), (false, Duration::MAX)] {
                let mut out = vec![0; len];
                let parts = Mutex::new(BTreeMap::<usize, (usize, ThreadId)>::new());
                let fill = |start: usize, mut dst: WriteOnly<'_, [u8]>| {
                    if !dst.is_empty() {
                        let part = (dst.len(), current().id());
                        assert!(parts.lock().unwrap().insert(start, part).is_none(), "{start} twice");
                        dst.copy_from_slice(&src[start..start + dst.len()]);
                    }
                };
                fill_parts(WriteOnly::from_mut(&mut out[..]), here, slow, fill);
                assert!(out == src, "{len} {here} {slow:?}");
                let parts = parts.into_inner().unwrap();
                let on_caller = |start: usize| parts.get(&start).is_none_or(|p| p.1 == caller);
                if here && slow == Duration::MAX {
                    assert!(parts.keys().all(|&start| on_caller(start)) && parts.len() <= 2, "{parts:?}");
                } else {
                    assert!(parts.values().all(|p| p.0 <= CHUNK), "{parts:?}");
                    assert!(len < 5 * CHUNK || on_caller(0) == here && !on_caller(CHUNK), "{parts:?}");
                }
            }
        }
    }

    #[test]
    fn uploads_on_either_side_of_the_limit_hold_the_bytes_of_their_images() {
        let Ok(dev) = folo_gpu::init() else { return };
        let Some(ctx) = folo_gpu::context_for(dev) else { return };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return;
        }
        let make = |w: u32, h: u32| {
            let data = (0..w * h * 3).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
            Image::from_raw(w, h, data).unwrap()
        };
        // The widest row that is padded to exactly the limit, then one pixel more, and two images that only pass it
        // together. Most byte counts are no multiple of 4.
        let most = (COPY_HERE_MAX / 3) as u32;
        for sizes in [
            &[(most, 1)][..],
            &[(most + 1, 1)],
            &[(201, 131), (17, 9), (333, 77)],
            &[(501, 601), (17, 9), (499, 603)],
        ] {
            let imgs: Vec<Image> = sizes.iter().map(|&(w, h)| make(w, h)).collect();
            let views: Vec<ImageView<'_>> = imgs.iter().map(Into::into).collect();
            for (got, img) in upload_images(&views, dev).unwrap().iter().zip(&imgs) {
                let got = got.to_device(Device::Cpu).unwrap().to_vec::<u8>().unwrap();
                assert!(got == img.data, "{}x{} of {sizes:?}", img.width, img.height);
            }
        }
    }

    #[test]
    fn mirrored_sampling_matches_a_finished_canvas_in_both_cache_orders() {
        let Ok(dev) = folo_gpu::init() else { return };
        let Some(ctx) = folo_gpu::context_for(dev) else { return };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return;
        }
        let _guard = no_grad();
        let make = |w, h| {
            let data = (0..w * h * 3).map(|i| (i * 89 + i / 23) as u8).collect();
            Image::from_raw(w, h, data).unwrap()
        };
        // Odd horizontal padding, a wide downsample with prefilter, and
        // exact-size input (the ordinary pass can skip interpolation).
        let images = [make(17, 32), make(333, 201), make(32, 32)];
        let refs: Vec<ImageView<'_>> = images.iter().map(Into::into).collect();
        let dev_imgs = upload_images(&refs, dev).unwrap();
        let boxes = super::super::compute_letterboxes(&refs, false, [32; 2]).unwrap();
        assert_eq!((boxes[0].resized[0], boxes[0].pad[0]), (17, 7.));
        for dt in [DType::F32, DType::F16] {
            if dt == DType::F16 && !ctx.caps().shader_f16 {
                continue;
            }
            for r in [0..3, 2..3, 0..2] {
                let sample = |mirror| {
                    let x = sample_uploaded(
                        &dev_imgs[r.clone()],
                        &refs[r.clone()],
                        &boxes[r.clone()],
                        dev,
                        dt,
                        mirror,
                    )
                    .unwrap()
                    .expect("device letterbox");
                    x.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
                };
                let ordinary = letterbox_on_host_views(&refs[r.clone()], &boxes[r.clone()])
                    .unwrap()
                    .to_dtype(dt)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                let mut mirrored = ordinary.clone();
                for row in mirrored.as_chunks_mut::<32>().0 {
                    row.reverse();
                }
                let first = r.start == 0 && r.end == 3;
                for mirror in [first, !first, first] {
                    let expected = if mirror { &mirrored } else { &ordinary };
                    let got = sample(mirror);
                    assert_eq!(got.len(), expected.len());
                    assert!(
                        got.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{dt:?} {r:?} {mirror}"
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_tap_and_decode_caches_are_reclaimed_by_release_memory() {
        let Ok(ctx) = folo_gpu::GpuContext::new() else { return };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return;
        }
        let (dev0, dev1) = (Device::Gpu(19), Device::Gpu(20));
        folo_gpu::register(ctx.clone(), dev0).unwrap();
        folo_gpu::register(ctx.clone(), dev1).unwrap();

        let (_, _, taps0) = cached_device_taps(vec![[32, 24, 16, 12]], dev0, false).unwrap();
        let (_, _, taps1) = cached_device_taps(vec![[32, 24, 16, 12]], dev1, false).unwrap();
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
