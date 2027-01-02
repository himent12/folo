//! Rendering a variant from an image file: decode, apply the condition, encode the canonical JPEG.

use folo_api::BBox;

use crate::Error;

use super::Condition;
use super::encoding::{decode, encode_jpeg};
use super::transform::{apply, level};

crate::pub_structs! {
    /// A variant as it is served: the canonical JPEG and the true boxes in its coordinates.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Rendered {
        pub jpeg: Vec<u8> => "The JPEG bytes ([`encode_jpeg`]).",
        pub width: u32 => "Width in pixels (the original's, after EXIF orientation).",
        pub height: u32 => "Height in pixels.",
        pub boxes: Vec<BBox> => "The true boxes under the condition ([`apply`]).",
    }
}

crate::short_fns!(
    pub fn render(bytes: &[u8], condition: Condition, severity: u8, boxes: &[BBox], seed: u64,) -> Result<Rendered, Error> => { level(severity)?; let img = decode(bytes)?; let (img, boxes) = apply(condition, severity, &img, boxes, seed)?; Ok(Rendered { jpeg: encode_jpeg(&img)?, width: img.width(), height: img.height(), boxes }) } => "An image file in, the variant out: [`decode`], [`apply`], [`encode_jpeg`]. `boxes` are the image's true boxes\nin pixels of the upright image; `seed` is the variant's ([`super::variant_seed`]).";
);
