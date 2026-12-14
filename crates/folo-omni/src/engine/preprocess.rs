//! Arbitrary-resolution RGB frame preprocessing ([`OmniResizePolicy`]) and detection coordinate
//! unmapping via [`folo_data::letterbox`] / [`folo_data::Letterbox::unmap_xyxy`].

use std::borrow::Cow;

use folo_data::{Image, Letterbox, LetterboxOptions, letterbox, resize};
use folo_vision::boxes::Xyxy;
use folo_vision::nms::Detection;
use serde::{Deserialize, Serialize};

use crate::error::{OmniError, Result, ensure_omni};

/// How incoming RGB [`Image`] frames whose resolution differs from a model's `image_size`
/// are adapted before inference and how output detections are mapped back to source pixels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OmniResizePolicy {
    /// Require `frame.width == model.image_size[0]` and `frame.height == model.image_size[1]`
    /// (zero implicit resizing; default for backward compatibility).
    #[default]
    Strict,
    /// Aspect-ratio-preserving letterbox resize + grey-114 padding via [`folo_data::letterbox`],
    /// automatically unmapping output detections back to original source pixel coordinates via
    /// [`folo_data::Letterbox::unmap_xyxy`].
    Letterbox,
    /// Anisotropic bilinear stretch resize via [`folo_data::resize::resize`], automatically
    /// unmapping output detections back to original source pixel coordinates.
    Stretch,
}

fn validate_rgb_image(frame: &Image, caller: &str) -> Result<()> {
    ensure_omni!(
        frame.width > 0 && frame.height > 0,
        "{caller}: frame dimensions {}x{} must be positive",
        frame.width,
        frame.height
    );
    let expected = (frame.width as usize)
        .checked_mul(frame.height as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| {
        OmniError::Invalid(format!("{caller}: frame dimensions {}x{} overflow", frame.width, frame.height))
    })?;
    ensure_omni!(
        frame.data.len() == expected,
        "{caller}: frame buffer length {} does not match {}x{}x3",
        frame.data.len(),
        frame.width,
        frame.height
    );
    Ok(())
}

/// Prepare `frame` to match `target_wh = [target_w, target_h]` according to `policy`.
///
/// Returns `(prepared_image, optional_unmap_geometry)`:
/// - When `frame` already matches `target_wh`, borrows `frame` with zero copies and returns `None`.
/// - When `policy == OmniResizePolicy::Strict` and dimensions differ, returns [`OmniError::Invalid`].
/// - Otherwise resizes via [`folo_data::letterbox`] or [`folo_data::resize::resize`] and returns
///   `Some(Letterbox)` so callers can unmap detections back to original source pixels via
///   [`unmap_detections`].
pub(crate) fn prepare_frame_for_policy<'a>(
    frame: &'a Image,
    target_wh: [usize; 2],
    policy: OmniResizePolicy,
    caller: &str,
) -> Result<(Cow<'a, Image>, Option<Letterbox>)> {
    let [tw_usize, th_usize] = target_wh;
    let tw = u32::try_from(tw_usize)
        .map_err(|_| OmniError::Invalid(format!("{caller}: target width {tw_usize} exceeds u32::MAX")))?;
    let th = u32::try_from(th_usize)
        .map_err(|_| OmniError::Invalid(format!("{caller}: target height {th_usize} exceeds u32::MAX")))?;
    ensure_omni!(tw > 0 && th > 0, "{caller}: target size {tw}x{th} must be positive");
    let target_bytes = (tw as usize)
        .checked_mul(th as usize)
        .and_then(|p| p.checked_mul(3))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| {
            OmniError::Invalid(format!("{caller}: target size {tw}x{th}x3 exceeds addressable memory"))
        })?;
    let _ = target_bytes;
    validate_rgb_image(frame, caller)?;

    if frame.width == tw && frame.height == th {
        return Ok((Cow::Borrowed(frame), None));
    }

    match policy {
        OmniResizePolicy::Strict => Err(OmniError::Invalid(format!(
            "{caller}: frame resolution {}x{} does not match model image_size {tw}x{th}",
            frame.width, frame.height
        ))),
        OmniResizePolicy::Letterbox => {
            let (resized, lb) = letterbox(frame, tw, th, &LetterboxOptions::default());
            Ok((Cow::Owned(resized), Some(lb)))
        }
        OmniResizePolicy::Stretch => {
            let resized = resize::resize(frame, tw, th);
            let lb = Letterbox {
                orig: [frame.width, frame.height],
                resized: [tw, th],
                out: [tw, th],
                ratio: [tw as f32 / frame.width as f32, th as f32 / frame.height as f32],
                pad: [0.0, 0.0],
            };
            Ok((Cow::Owned(resized), Some(lb)))
        }
    }
}

/// Unmap detections in place from resized/letterboxed model pixels back to original source pixels
/// via [`folo_data::Letterbox::unmap_xyxy`].
#[inline]
pub(crate) fn unmap_detections(dets: &mut [Detection], lb: Option<&Letterbox>) {
    let Some(lb) = lb else { return };
    for det in dets {
        det.bbox = Xyxy::from_array(lb.unmap_xyxy(det.bbox.to_array()));
    }
}
