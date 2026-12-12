//! Tests for submission-targeted, deferred, and single-submission batched GPU readbacks.

use std::sync::{Arc, Barrier};

use folo_core::{DType, Device, Tensor, no_grad};

use super::backend::dev;
use super::{on_dev, private_gpu, raw_buf, tensor};
use crate::{GpuContext, GpuError, UnaryOp};

fn f32s(b: &[u8]) -> &[f32] {
    bytemuck::cast_slice(b)
}

#[test]
fn deferred_and_batched_buffer_readbacks() {
    let ctx = private_gpu!();
    let a_data: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
    let b_data: Vec<f32> = (0..512).map(|i| -(i as f32) * 0.25).collect();
    let c_bytes: Vec<u8> = (0..37).map(|i| (i * 19 % 251) as u8).collect();
    let (a, b) = (tensor(&ctx, &a_data, &[1024]), tensor(&ctx, &b_data, &[512]));
    let c = ctx.upload(&c_bytes).unwrap();

    let step1 = a.unary(UnaryOp::Square).unwrap();
    let rb = ctx.read_deferred(step1.raw(), 0, 1024 * 4).unwrap();
    assert!((rb.len(), rb.is_empty()) == (1024 * 4, false));
    let mut step2 = b.clone();
    (0..8).for_each(|_| step2 = step2.unary(UnaryOp::Relu).unwrap());
    ctx.flush();
    assert!(f32s(&rb.into_vec().unwrap()).iter().zip(&a_data).all(|(&g, &x)| g == x * x));

    let before = ctx.work_stats().submissions;
    let cl = c_bytes.len() as u64;
    let req = [(step2.raw(), 0, 512 * 4), (c.raw(), 0, 0), (c.raw(), 0, cl), (a.raw(), 16, 32)];
    let batch = ctx.read_batch(&req).unwrap();
    assert_eq!((ctx.work_stats().submissions - before, batch.len()), (1, 4));
    assert!(f32s(&batch[0]).iter().zip(&b_data).all(|(&g, &x)| g == x.max(0.0)));
    assert!(batch[1].is_empty() && batch[2] == c_bytes && f32s(&batch[3]) == &a_data[4..12]);

    let before = ctx.work_stats().submissions;
    let areq = [(a.raw(), 0, 64), (c.raw(), 0, cl), (a.raw(), 0, 0)];
    let ab = pollster::block_on(ctx.read_batch_async(&areq)).unwrap();
    assert_eq!((ctx.work_stats().submissions - before, f32s(&ab[0])), (1, &a_data[..16]));
    assert!(ab[1] == c_bytes && ab[2].is_empty());
}

#[test]
fn read_batch_validation_is_atomic() {
    let ctx = private_gpu!();
    ctx.set_wait_spin(std::time::Duration::ZERO);
    let buf = ctx.upload(&[1u8; 64]).unwrap();
    let no_src = raw_buf(ctx.wgpu_device(), 64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
    ctx.sync().unwrap();

    let valid_in_flight = ctx.read_deferred(buf.raw(), 0, 64).unwrap();
    let before = ctx.work_stats().submissions;
    let bads: &[&[(&wgpu::Buffer, u64, u64)]] = &[
        &[(buf.raw(), 0, 16), (&no_src, 0, 16)],
        &[(buf.raw(), 0, 16), (buf.raw(), 2, 8)],
        &[(buf.raw(), 0, 16), (buf.raw(), 0, 1024)],
        &[(buf.raw(), 0, u64::MAX - 1)],
    ];
    bads.iter()
        .for_each(|bad| assert!(matches!(ctx.read_batch_deferred(bad).err(), Some(GpuError::Shape(_)))));
    assert!(ctx.work_stats().submissions == before && valid_in_flight.into_vec().unwrap() == [1u8; 64]);

    let before_empty = ctx.work_stats().submissions;
    let empty = ctx.read_batch_deferred(&[(buf.raw(), 0, 0), (buf.raw(), 4, 0)]).unwrap();
    assert_eq!(ctx.work_stats().submissions, before_empty);
    assert!(
        empty
            .into_iter()
            .all(|r| r.is_empty() && r.poll_ready().unwrap() && r.into_vec().unwrap().is_empty())
    );

    let race = |on_main: &mut dyn FnMut()| {
        let u = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let destroyed = raw_buf(ctx.wgpu_device(), 64, u);
        destroyed.destroy();
        let (ctx_t, barrier) = (ctx.clone(), Arc::new(Barrier::new(2)));
        let b2 = barrier.clone();
        let t = std::thread::spawn(move || {
            b2.wait();
            ctx_t.read_deferred(&destroyed, 0, 64).and_then(|r| r.into_vec())
        });
        barrier.wait();
        on_main();
        assert!(matches!(t.join().unwrap(), Err(GpuError::Wgpu(_))));
    };
    for _ in 0..8 {
        let mut rb = Some(ctx.read_deferred(buf.raw(), 0, 64).unwrap());
        race(&mut || assert_eq!(rb.take().unwrap().into_vec().unwrap(), [1u8; 64]));
        race(&mut || assert!(ctx.sync().is_ok()));
    }
}

#[test]
fn dropped_deferred_readback_unmaps_cleanly() {
    let ctx = private_gpu!();
    let (n, bytes) = (4096usize, 4096 * 4u64);
    let (a, b) = (tensor(&ctx, &vec![1.0f32; n], &[n]), tensor(&ctx, &vec![2.0f32; n], &[n]));
    let zero = tensor(&ctx, &[0.0f32], &[1]);
    ctx.sync().unwrap();
    for _ in 0..8 {
        let (mut slow, mut second) = (a.clone(), b.clone());
        (0..32).for_each(|_| slow = slow.add(&zero).unwrap());
        drop(ctx.read_deferred(slow.raw(), 0, bytes).unwrap());
        (0..4).for_each(|_| second = second.add(&zero).unwrap());
        let got = ctx.read(second.raw(), 0, bytes).unwrap();
        assert!(f32s(&got).iter().all(|&v| v == 2.0));
    }
    ctx.sync().unwrap();
}

#[test]
fn destroy_device_drives_submitted_callbacks() {
    let ctx = private_gpu!();
    ctx.sync().unwrap();
    let (done, check) = std::sync::mpsc::channel();
    ctx.queue().on_submitted_work_done(move || {
        let _ = done.send(());
    });
    ctx.destroy_device();
    assert!(matches!(ctx.sync(), Err(GpuError::DeviceLost(_))));
    assert!(check.try_recv().is_ok(), "submitted work callback was left queued");
}

#[test]
fn destroy_device_waits_for_poll_callbacks() {
    check_poll_callback(false);
}

#[test]
fn destroy_device_inside_raw_poll_does_not_reenter_wgpu() {
    check_poll_callback(true);
}

fn check_poll_callback(raw_poll: bool) {
    let ctx = private_gpu!();
    ctx.sync().unwrap();
    let other = ctx.clone();
    let (done, check) = std::sync::mpsc::channel();
    ctx.queue().on_submitted_work_done(move || {
        let lock = std::sync::Arc::new(std::sync::Mutex::new(()));
        let _held = lock.lock().unwrap();
        let probe = lock.clone();
        other.queue().on_submitted_work_done(move || {
            let _ = done.send(probe.try_lock().is_ok());
        });
        other.destroy_device();
    });
    if raw_poll {
        let _ = ctx.wgpu_device().poll(wgpu::PollType::wait_indefinitely());
        assert!(ctx.lost_reason().is_some());
        assert!(check.try_recv().is_err(), "destruction started another poll");
    }
    assert!(matches!(ctx.sync(), Err(GpuError::DeviceLost(_))));
    assert_eq!(check.try_recv(), Ok(true), "teardown re-entered a running callback");
}

#[test]
fn destroy_device_waits_for_mapped_callbacks() {
    let ctx = private_gpu!();
    let buf = ctx.upload(&[7u8; 64]).unwrap();
    let other = ctx.clone();
    let (done, check) = std::sync::mpsc::channel();
    let result = ctx.read_with(buf.raw(), 0, 64, |bytes| {
        other.queue().on_submitted_work_done(move || {
            let _ = done.send(());
        });
        other.destroy_device();
        assert!(other.lost_reason().is_some());
        assert!(matches!(other.sync(), Err(GpuError::DeviceLost(_))));
        assert!(check.try_recv().is_err(), "teardown ran inside the mapped callback");
        assert_eq!(bytes, [7u8; 64]);
    });
    assert!(matches!(result, Err(GpuError::DeviceLost(_))));
    assert!(check.try_recv().is_err(), "releasing a mapped view must not drive callbacks");
    assert!(matches!(ctx.sync(), Err(GpuError::DeviceLost(_))));
    assert!(check.try_recv().is_ok(), "teardown did not resume after the last view");
}

#[test]
fn destroy_device_discards_work_during_a_mapped_read() {
    let ctx = private_gpu!();
    let buf = ctx.upload(&[7u8; 64]).unwrap();
    let read = ctx.read_deferred(buf.raw(), 0, 64).unwrap();
    ctx.sync().unwrap();
    let before = ctx.work_stats().submissions;
    let (done, check) = std::sync::mpsc::channel();
    let result = read.finish(|bytes| {
        let probe = ctx.clone();
        ctx.queue().on_submitted_work_done(move || {
            // Check for re-entry without risking a hang on the batch mutex.
            let _ = done.send(probe.profile_idle());
        });
        ctx.destroy_device();
        assert!(matches!(ctx.write(&buf, 0, &[8u8; 64]), Err(GpuError::DeviceLost(_))));
        ctx.clear(buf.raw(), 64);
        ctx.flush();
        assert_eq!(ctx.work_stats().submissions, before);
        assert!(check.try_recv().is_err());
        assert_eq!(bytes, [7u8; 64]);
    });
    assert!(matches!(result, Err(GpuError::DeviceLost(_))));
    assert!(check.try_recv().is_err());
    assert!(matches!(ctx.sync(), Err(GpuError::DeviceLost(_))));
    assert_eq!(check.try_recv(), Ok(true));
}

#[test]
fn destroy_device_defers_until_the_outermost_read() {
    let ctx = private_gpu!();
    let buf = ctx.upload(&[7u8; 64]).unwrap();
    let outer = ctx.read_deferred(buf.raw(), 0, 64).unwrap();
    let inner = ctx.read_deferred(buf.raw(), 0, 64).unwrap();
    ctx.sync().unwrap();
    let (done, check) = std::sync::mpsc::channel();
    let result = outer.finish(|outer_bytes| {
        let nested = pollster::block_on(inner.finish_async(|bytes| {
            ctx.queue().on_submitted_work_done(move || {
                let _ = done.send(());
            });
            ctx.destroy_device();
            assert_eq!(bytes, outer_bytes);
        }));
        assert!(matches!(nested, Err(GpuError::DeviceLost(_))));
        ctx.destroy_device();
        assert!(check.try_recv().is_err());
        assert_eq!(outer_bytes, [7u8; 64]);
    });
    assert!(matches!(result, Err(GpuError::DeviceLost(_))));
    assert!(check.try_recv().is_err(), "releasing a mapped view must not drive callbacks");
    assert!(matches!(ctx.sync(), Err(GpuError::DeviceLost(_))));
    assert!(check.try_recv().is_ok());
}

#[test]
fn destroy_device_keeps_upload_bytes_valid() {
    let ctx = private_gpu!();
    let (done, check) = std::sync::mpsc::channel();
    let result = ctx.upload_with(64, |mut bytes| {
        ctx.queue().on_submitted_work_done(move || {
            let _ = done.send(());
        });
        ctx.destroy_device();
        assert!(check.try_recv().is_err());
        bytes.fill(7);
    });
    assert!(matches!(result, Err(GpuError::DeviceLost(_))));
    assert!(check.try_recv().is_err(), "releasing a mapped view must not drive callbacks");
    assert!(matches!(ctx.sync(), Err(GpuError::DeviceLost(_))));
    assert!(check.try_recv().is_ok());
}

#[test]
fn deferred_readback_reports_device_loss() {
    let ctx = private_gpu!();
    let buf = ctx.upload(&[7u8; 64]).unwrap();
    let mapped = ctx.read_deferred(buf.raw(), 0, 64).unwrap();
    let mapped_async = ctx.read_deferred(buf.raw(), 0, 64).unwrap();
    ctx.sync().unwrap();
    assert!(mapped.poll_ready().unwrap());
    assert!(mapped_async.poll_ready().unwrap());
    let rb = ctx.read_deferred(buf.raw(), 0, 64).unwrap();
    let rb2 = ctx.read_deferred(buf.raw(), 0, 64).unwrap();
    ctx.clone().destroy_device();
    assert!(ctx.lost_reason().is_some());
    assert!(matches!(mapped.poll_ready(), Err(GpuError::DeviceLost(_))));
    assert!(matches!(mapped.into_vec(), Err(GpuError::DeviceLost(_))));
    assert!(matches!(pollster::block_on(mapped_async.into_vec_async()), Err(GpuError::DeviceLost(_))));
    assert!(matches!(rb.poll_ready(), Err(GpuError::DeviceLost(_))));
    assert!(matches!(rb.into_vec(), Err(GpuError::DeviceLost(_))));
    assert!(matches!(rb2.poll_ready(), Err(GpuError::DeviceLost(_))));
    assert!(matches!(rb2.into_vec(), Err(GpuError::DeviceLost(_))));

    let ctx2 = GpuContext::new().unwrap();
    let buf2 = ctx2.upload(&[9u8; 64]).unwrap();
    ctx2.sync().unwrap();
    ctx2.destroy_device();
    let res2 = ctx2.read_deferred(buf2.raw(), 0, 64).and_then(|r| pollster::block_on(r.into_vec_async()));
    assert!(matches!(res2, Err(GpuError::DeviceLost(_))));
}

#[test]
fn tensor_deferred_and_batched_downloads() {
    let (_g, d) = (no_grad(), dev!());
    let ctx = crate::context_for(d).unwrap();
    let cpu_a = Tensor::from_slice(&(0..24).map(|i| i as f32).collect::<Vec<_>>(), [4, 6]).unwrap();
    let gpu_a = on_dev(cpu_a.clone(), d);
    let gpu_s = gpu_a.transpose(0, 1).unwrap();
    let u8_t = Tensor::from_slice(&(0u8..10).collect::<Vec<_>>(), [10]).unwrap();
    let gpu_u8 = on_dev(u8_t, d).narrow(0, 1, 7).unwrap();
    let gpu_empty = on_dev(Tensor::zeros([0, 4]), d);
    let cpu_only = Tensor::from_slice(&[1.5f32, -2.5, 3.25], [3]).unwrap();

    let got = crate::download_many(&ctx, &[&gpu_a, &gpu_s, &gpu_u8, &gpu_empty, &cpu_only, &gpu_a]).unwrap();
    let cpu_v = cpu_a.to_vec::<f32>().unwrap();
    let cpu_t = cpu_a.transpose(0, 1).unwrap().to_vec::<f32>().unwrap();
    assert_eq!((got.len(), got[0].device(), got[2].dtype()), (6, Device::Cpu, DType::U8));
    assert_eq!((got[3].dims(), got[0].to_vec::<f32>().unwrap()), (&[0, 4][..], cpu_v.clone()));
    assert_eq!(
        (got[1].to_vec::<f32>().unwrap(), got[2].to_vec::<u8>().unwrap()),
        (cpu_t.clone(), (1..8).collect())
    );
    assert_eq!(got[4].to_vec::<f32>().unwrap(), [1.5, -2.5, 3.25]);
    assert!(got[3].to_vec::<f32>().unwrap().is_empty() && got[5].to_vec::<f32>().unwrap() == cpu_v);

    let ga = pollster::block_on(crate::download_many_async(&ctx, &[&gpu_s, &gpu_u8])).unwrap();
    assert_eq!((ga[0].to_vec::<f32>().unwrap(), ga[1].to_vec::<u8>().unwrap()), (cpu_t, (1..8).collect()));

    let dl = crate::download_deferred(&ctx, &gpu_a).unwrap();
    let next = gpu_a.mul_scalar(2.0).unwrap();
    ctx.flush();
    assert_eq!(dl.finish().unwrap().to_vec::<f32>().unwrap(), cpu_v);
    let nv = crate::download_deferred(&ctx, &next).unwrap().finish().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(nv, cpu_v.iter().map(|v| v * 2.0).collect::<Vec<_>>());
}
