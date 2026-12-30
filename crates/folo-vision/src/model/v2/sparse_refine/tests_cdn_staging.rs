//! `prepare_dn_batch` staging: packed upload vs the per-segment fallback past the storage-binding limit.

use folo_core::rng::Rng;
use folo_core::{Device, Tensor};

use super::cdn::{DnBatch, DnLayout, cdn_layer_loss, prepare_dn_batch, prepare_dn_batch_within};
use super::tests_cdn::{sample_targets_32, small_refiner};
use super::*;
use crate::loss::{ClsLossKind, LossConfig};

const LEVELS: [(usize, usize); 3] = [(4, 4), (2, 2), (1, 1)];

/// Every staging tensor uploaded for `dn` (not the views of `dn_anchors_and_weight`).
fn segments(dn: &DnBatch) -> Vec<&Tensor> {
    let mut v = vec![
        &dn.dn_box_base,
        &dn.dn_cls_base,
        &dn.dn_max_cls,
        &dn.dn_iou_base,
        &dn.dn_anchors_and_weight,
        &dn.gt_boxes,
        &dn.pos_onehot,
        &dn.active_mask,
    ];
    v.extend(dn.group_mask.as_ref());
    v
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()
}

fn distinct_storages(dn: &DnBatch) -> usize {
    segments(dn).iter().map(|t| t.storage_ptr_id()).collect::<std::collections::HashSet<_>>().len()
}

#[test]
fn cdn_staging_falls_back_to_separate_uploads_past_the_storage_limit() {
    // A private context: other tests trace dispatches on the shared one.
    let gpu = folo_gpu::GpuContext::new()
        .ok()
        .filter(|ctx| ctx.summary().device_type != "Cpu" && ctx.caps().max_storage_buffers >= 8)
        .map(|ctx| {
            folo_gpu::register(ctx, Device::Gpu(24)).unwrap();
            Device::Gpu(24)
        });
    let targets = sample_targets_32(); // 2 and 1 boxes, so the batch also stages a padding mask.
    let loss_cfg = LossConfig { reg_max: 8, cls_loss: ClsLossKind::Vfl, ..LossConfig::default() };
    let cdn_in = SparseCdnInput {
        targets: &targets,
        cdn_cfg: CdnConfig::with_groups(3),
        loss_cfg: &loss_cfg,
        iou_loss_gain: 0.75,
        cdn_gain: 1.0,
        seed: 42,
    };
    for dev in [Some(Device::Cpu), gpu].into_iter().flatten() {
        let mut sp = small_refiner(1, 8, 5, true, &mut Rng::seed(2142)).with_dfl_margin(1);
        sp.to_device(dev).unwrap();
        let bins = sp.bins_on(dev).unwrap();
        let within = |limit| {
            prepare_dn_batch_within(&sp, &cdn_in, LEVELS, 32.0, 32.0, &bins, dev, limit).unwrap().unwrap()
        };
        let packed = prepare_dn_batch(&sp, &cdn_in, LEVELS, 32.0, 32.0, &bins, dev).unwrap().unwrap();
        assert_eq!(distinct_storages(&packed), 1, "{dev:?}: a small batch must stay one upload");

        // The packed buffer's exact size still packs; one element less splits it, and every segment
        // stays inside that limit.
        let lay = DnLayout::new(packed.b * packed.n_dn, 8, 5, Some([packed.b * packed.g_eff, 4])).unwrap();
        let total = lay.total as u64 * 4;
        assert_eq!(distinct_storages(&within(Some(total))), 1);
        let split = within(Some(total - 4));
        let segs = segments(&split);
        assert_eq!(segs.len(), 9);
        assert_eq!(distinct_storages(&split), segs.len(), "{dev:?}: each segment needs its own buffer");
        for (i, (s, p)) in segs.iter().zip(segments(&packed)).enumerate() {
            assert!(s.layout().offset() == 0 && (s.numel() as u64 * 4) < total);
            assert_eq!((s.dims(), bits(s)), (p.dims(), bits(p)), "{dev:?}: segment {i}");
        }
        for (a, b) in [
            (&split.dn_ax, &packed.dn_ax),
            (&split.dn_ay, &packed.dn_ay),
            (&split.dn_st, &packed.dn_st),
            (&split.pos_weight, &packed.pos_weight),
            (&split.sampling_boxes.x1, &packed.sampling_boxes.x1),
            (&split.sampling_boxes.y2, &packed.sampling_boxes.y2),
        ] {
            assert_eq!(bits(a), bits(b));
        }

        // The layer loss and its gradients do not depend on how the batch was staged.
        let mut rng = Rng::seed(7);
        let mut rand = |dims: &[usize]| {
            Tensor::rand_uniform(dims, -0.5, 0.5, &mut rng).to_device(dev).unwrap().detach().requires_grad_()
        };
        let (db, dc) = (rand(packed.dn_box_base.dims()), rand(packed.dn_cls_base.dims()));
        let di = rand(&[packed.b * packed.g_eff, packed.group_size, 1]);
        let bins_1d = bins.reshape([1, 1, 8]).unwrap();
        let run = |dn: &DnBatch| {
            let (l, _) =
                cdn_layer_loss(dn, &db, &dc, Some(&di), &bins_1d, 8, 1, 32.0, 32.0, &loss_cfg, 0.75, false)
                    .unwrap();
            let g = l.backward().unwrap();
            [bits(&l), bits(g.get(&db).unwrap()), bits(g.get(&dc).unwrap()), bits(g.get(&di).unwrap())]
        };
        assert_eq!(run(&split), run(&packed), "{dev:?}: loss or gradients changed with the staging path");
    }
}

#[test]
fn cdn_staging_layout_is_aligned_and_checked() {
    let lay = DnLayout::new(7, 5, 3, Some([2, 3])).unwrap();
    let segs = [
        (lay.boxes, 140),
        (lay.cls, 21),
        (lay.max_cls, 7),
        (lay.iou_base, 7),
        (lay.anchors, 28),
        (lay.gt, 28),
        (lay.onehot, 21),
        (lay.active, 7),
        (lay.mask, 18),
    ];
    let mut end = 0;
    for (s, len) in segs {
        assert_eq!((s.off, s.len), (usize::next_multiple_of(end, 4), len));
        end = s.off + s.len;
    }
    assert_eq!(lay.total, end);
    assert_eq!(DnLayout::new(7, 5, 3, None).unwrap().mask.len, 0);

    // Overflow in a segment, in the running total, and in the byte size are all reported.
    for (n, reg_max, nc, mask) in [
        (usize::MAX / 2, 16, 80, None),
        (8, usize::MAX / 32, usize::MAX / 8, None),
        (8, 16, usize::MAX / 64, None),
        (8, 16, 80, Some([2, usize::MAX / 2])),
    ] {
        assert!(DnLayout::new(n, reg_max, nc, mask).is_err(), "n={n} R={reg_max} nc={nc} {mask:?}");
    }
}
