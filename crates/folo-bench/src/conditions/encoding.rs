//! Variant seeds, decoding an image file and the canonical JPEG.

use image::RgbImage;

use crate::Error;
use crate::pixels::{fnv1a_64, mix};

use super::{CANONICAL_QUALITY, Condition, jpeg};

// ---------------------------------------------------------------------------------------------------------------
// Seeds and encoding
// ---------------------------------------------------------------------------------------------------------------

crate::short_fns!(
    pub fn variant_seed(bench_seed: u64, image_key: &str, condition: Condition, severity: u8) -> u64 => mix(mix(mix(bench_seed, fnv1a_64(image_key.as_bytes())), fnv1a_64(condition.id().as_bytes())), severity as u64,) => "The seed of one variant: a function of the benchmark's seed, a stable key of the image (its id within the\nbenchmark), the condition's id and the severity. Equal inputs give equal seeds on every platform and version\nof this crate.";
    pub fn encode_jpeg(image: &RgbImage) -> Result<Vec<u8>, Error> => encode_jpeg_quality(image, CANONICAL_QUALITY) => "The canonical encoding of a variant: a baseline JPEG at quality [`CANONICAL_QUALITY`]. Fails for an empty\nimage or one with a side over 65,535 px.";
);

pub(super) fn encode_jpeg_quality(image: &RgbImage, quality: u8) -> Result<Vec<u8>, Error> {
    use image::ImageEncoder;
    if image.width() == 0 || image.height() == 0 {
        return Err(Error::Encode("the image is empty".into()));
    }
    let (width, height) = (image.width() as usize, image.height() as usize);
    let len = width * height * 3;
    if let Some(jpeg) = jpeg::encode(&image.as_raw()[..len], width, height, quality) {
        return Ok(jpeg);
    }
    // `image` names what is wrong with a size no JPEG can have.
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
        .write_image(&image.as_raw()[..len], image.width(), image.height(), image::ExtendedColorType::Rgb8)
        .map_err(|e| Error::Encode(e.to_string()))?;
    Ok(out)
}

crate::short_fns!(
    pub fn decode(bytes: &[u8]) -> Result<RgbImage, Error> => { let img = folo_data::decode(bytes).map_err(|e| Error::Decode(e.to_string()))?; Ok(RgbImage::from_raw(img.width, img.height, img.data).expect("folo-data images are width x height x 3")) } => "Decodes an image file (JPEG, PNG, BMP, WebP) to upright RGB exactly as datasets are read\n([`folo_data::decode`]: the JPEG EXIF orientation is applied), so the pixels line up with the truth boxes.";
);
