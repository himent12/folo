//! Host→device staging of a CDN batch: the checked packed layout, and the upload that keeps it in one
//! storage buffer when the adapter can bind that much, or splits it into one buffer per segment when not.

use folo_core::{Device, Tensor};
use folo_nn::{Error, Result};

/// One contiguous `F32` segment of the packed staging buffer, in elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct Seg {
    pub off: usize,
    pub len: usize,
}

/// Element offsets of every CDN staging segment. Segments start on 4-float boundaries so `vec4` kernels
/// stay aligned, and `anchors` holds the rows `[ax, ay, st, pos_weight]` back to back as `[4, N]` so the
/// fused kernels read all four through one binding.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct DnLayout {
    pub boxes: Seg,
    pub cls: Seg,
    pub max_cls: Seg,
    pub iou_base: Seg,
    pub anchors: Seg,
    pub gt: Seg,
    pub onehot: Seg,
    pub active: Seg,
    /// Within-group attention mask (`len == 0` when every image has the same GT count).
    pub mask: Seg,
    /// Packed length in elements.
    pub total: usize,
}

impl DnLayout {
    /// Lays out `n` queries with `reg_max` bins per side and `nc` classes, plus `mask` (`[groups, slots]`)
    /// when padding needs one. Fails when the packed byte size is not addressable on the host.
    pub fn new(n: usize, reg_max: usize, nc: usize, mask: Option<[usize; 2]>) -> Result<Self> {
        Self::checked(n, reg_max, nc, mask).ok_or_else(|| {
            Error::Invalid(format!(
                "SparseQueryRefiner CDN: staging size overflows ({n} queries, reg_max {reg_max}, {nc} classes)"
            ))
        })
    }

    fn checked(n: usize, reg_max: usize, nc: usize, mask: Option<[usize; 2]>) -> Option<Self> {
        let mut end = 0usize;
        let mut push = |len: usize| -> Option<Seg> {
            let off = end.checked_next_multiple_of(4)?;
            end = off.checked_add(len)?;
            Some(Seg { off, len })
        };
        let n4 = n.checked_mul(4)?;
        let n_cls = n.checked_mul(nc)?;
        let mask_len = match mask {
            Some([groups, slots]) => slots.checked_mul(slots)?.checked_mul(groups)?,
            None => 0,
        };
        let boxes = push(n4.checked_mul(reg_max)?)?;
        let cls = push(n_cls)?;
        let max_cls = push(n)?;
        let iou_base = push(n)?;
        let anchors = push(n4)?;
        let gt = push(n4)?;
        let onehot = push(n_cls)?;
        let active = push(n)?;
        let mask = push(mask_len)?;
        let total = end;
        let bytes = total.checked_mul(size_of::<f32>())?;
        (bytes <= isize::MAX as usize).then_some(Self {
            boxes,
            cls,
            max_cls,
            iou_base,
            anchors,
            gt,
            onehot,
            active,
            mask,
            total,
        })
    }
}

/// Staged CDN data on the training device.
pub(super) enum DnStaging {
    /// Every segment in one storage buffer (one upload); views are zero-copy.
    Packed(Tensor),
    /// The packed buffer exceeds the device's storage-binding limit: each segment gets its own upload.
    Separate { host: Vec<f32>, dev: Device },
}

impl DnStaging {
    /// Uploads `host` as one buffer, unless its allocation would exceed `limit` bytes (`None` = unlimited,
    /// as on the CPU). Kernels bind whole buffers, so an oversized packed buffer would fail even though
    /// each segment fits on its own.
    pub fn upload(host: Vec<f32>, dev: Device, limit: Option<u64>) -> Result<Self> {
        let bytes = size_of_val(host.as_slice()) as u64;
        if limit.is_some_and(|l| !folo_gpu::storage_fits_limit(l, bytes)) {
            return Ok(Self::Separate { host, dev });
        }
        let len = host.len();
        Ok(Self::Packed(Tensor::from_vec(host, [len])?.to_device(dev)?))
    }

    /// `seg` on the device, reshaped to `shape`. Uploads it on the [`DnStaging::Separate`] path, so take
    /// each segment once and `narrow` the result for parts of it.
    pub fn take(&self, seg: Seg, shape: &[usize]) -> Result<Tensor> {
        Ok(match self {
            Self::Packed(t) => t.narrow(0, seg.off, seg.len)?.reshape(shape)?,
            Self::Separate { host, dev } => {
                Tensor::from_slice(&host[seg.off..seg.off + seg.len], shape)?.to_device(*dev)?
            }
        })
    }
}
