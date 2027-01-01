//! [`InputSize`]: how large the network input of an image is, for the models with a task other than detection.

use folo_data::{Image, Letterbox};

use super::{ImageView, compute_letterboxes, rect_opts};
use crate::error::Result;

/// The network input of an image: a square, or only as much of it as the image needs.
///
/// A plain number is the square, as in validation: `model.predict(&images, 640, ..)`. [`Self::rect`] trims the padding
/// by the rule of [`PredictConfig::rect`](super::PredictConfig::rect), which detectors use by default: a 1280×720 image
/// gets 640×384 instead of 640×640, which is 40% less work. Scores and boxes then differ slightly from the square's. How
/// the accuracy compares has not been measured for these models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputSize {
    /// Side of the square that the image is scaled to fit in, a multiple of 32.
    pub imgsz: u32,
    /// Pad only to the next multiple of 32 instead of to the square. Images of one call get the same input, so the
    /// square comes back when they would need different ones.
    pub rect: bool,
}

impl InputSize {
    /// The input without the padding that the image does not need.
    pub const fn rect(imgsz: u32) -> Self {
        InputSize { imgsz, rect: true }
    }

    /// Where an image of `width × height` pixels lies in its input, when it is the only one of a call.
    pub fn letterbox(self, width: u32, height: u32) -> Letterbox {
        Letterbox::compute(width, height, self.imgsz, self.imgsz, &rect_opts(self.rect))
    }

    /// Where each image lies in the input that they share.
    pub(crate) fn letterboxes(self, images: &[Image]) -> Result<Vec<Letterbox>> {
        let views: Vec<_> = images.iter().map(ImageView::from).collect();
        compute_letterboxes(&views, self.rect, [self.imgsz; 2])
    }
}

/// The square of this side.
impl From<u32> for InputSize {
    fn from(imgsz: u32) -> Self {
        InputSize { imgsz, rect: false }
    }
}
