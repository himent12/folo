//! RGB images, decoding (with EXIF orientation), encoding and samples.

use crate::bbox::BBox;
use crate::error::{DataError, Result};
use std::io::{BufRead, BufReader, Cursor, Read, Seek};
use std::path::{Path, PathBuf};

crate::data_structs! {
    /// An 8-bit RGB image stored row-major, interleaved (`HWC`).
    @plain Clone, PartialEq, Eq Image {
        pub width: u32 => "Width in pixels.",
        pub height: u32 => "Height in pixels.",
        pub data: Vec<u8> => "`width * height * 3` bytes, `R G B` per pixel, rows top to bottom.",
    }
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Image({}x{})", self.width, self.height)
    }
}

impl Image {
    /// A `width x height` image filled with one colour.
    pub fn new(width: u32, height: u32, fill: [u8; 3]) -> Self {
        let total = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .expect("image dimensions overflow");
        let data = if fill[0] == fill[1] && fill[1] == fill[2] {
            vec![fill[0]; total]
        } else {
            let mut buf = vec![0u8; total];
            fill_rgb_pattern(&mut buf, fill);
            buf
        };
        Image { width, height, data }
    }

    /// Wraps raw `HWC` RGB bytes; fails if the length does not match.
    pub fn from_raw(width: u32, height: u32, data: Vec<u8>) -> Result<Self> {
        if data.len() != width as usize * height as usize * 3 {
            crate::error::bail_cfg!("image buffer has {} bytes, expected {}x{}x3", data.len(), width, height);
        }
        Ok(Image { width, height, data })
    }

    /// Bytes per row.
    #[inline]
    pub fn stride(&self) -> usize {
        self.width as usize * 3
    }

    /// The pixel at `(x, y)`.
    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let i = (y as usize * self.width as usize + x as usize) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    /// Sets the pixel at `(x, y)`.
    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, p: [u8; 3]) {
        let i = (y as usize * self.width as usize + x as usize) * 3;
        self.data[i..i + 3].copy_from_slice(&p);
    }

    /// Fills the pixel rectangle `[x0, x1) x [y0, y1)` (clipped to the image).
    pub fn fill_rect(&mut self, x0: i64, y0: i64, x1: i64, y1: i64, p: [u8; 3]) {
        let (w, h) = (self.width as i64, self.height as i64);
        let (x0, x1, y0, y1) = (x0.clamp(0, w), x1.clamp(0, w), y0.clamp(0, h), y1.clamp(0, h));
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let (stride, x0b, x1b) = (self.stride(), x0 as usize * 3, x1 as usize * 3);
        for y in y0..y1 {
            fill_rgb_pattern(&mut self.data[y as usize * stride..][x0b..x1b], p);
        }
    }

    /// Applies an EXIF orientation (1–8) so the result is upright. Values outside 2–8 return a clone.
    pub fn oriented(&self, orientation: u8) -> Image {
        if !(2..=8).contains(&orientation) {
            return self.clone();
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let (ow, oh) = if orientation >= 5 { (h, w) } else { (w, h) };
        if w == 0 || h == 0 {
            return Image { width: ow as u32, height: oh as u32, data: Vec::new() };
        }
        crate::simd::assert_image_data(self);
        let mut out = crate::buffers::scratch(ow * oh * 3);
        let (sstride, ostride) = (w * 3, ow * 3);
        match orientation {
            2 | 3 => crate::par::for_rows(&mut out, ostride, |y, dst_row| {
                let sy = if orientation == 3 { h - 1 - y } else { y };
                crate::simd::planar::copy_flip_lr_row(&self.data[sy * sstride..(sy + 1) * sstride], dst_row);
            }),
            4 => crate::par::for_rows(&mut out, ostride, |y, dst_row| {
                let sy = h - 1 - y;
                dst_row.copy_from_slice(&self.data[sy * sstride..(sy + 1) * sstride]);
            }),
            5 => transpose_tiles::<false, false>(&self.data, &mut out, w, h, ow, ostride),
            6 => transpose_tiles::<false, true>(&self.data, &mut out, w, h, ow, ostride),
            7 => transpose_tiles::<true, true>(&self.data, &mut out, w, h, ow, ostride),
            _ => transpose_tiles::<true, false>(&self.data, &mut out, w, h, ow, ostride),
        }
        Image { width: ow as u32, height: oh as u32, data: out }
    }
}

#[inline(always)]
fn transpose_tiles<const FLIP_SX: bool, const FLIP_SY: bool>(
    src: &[u8],
    out: &mut [u8],
    w: usize,
    h: usize,
    ow: usize,
    ostride: usize,
) {
    const TILE: usize = 32;
    crate::par::for_bands(out, ostride, |y0, band| {
        let band_h = band.len() / ostride;
        for ty in (0..band_h).step_by(TILE) {
            let y_end = (ty + TILE).min(band_h);
            for tx in (0..ow).step_by(TILE) {
                let x_end = (tx + TILE).min(ow);
                for ly in ty..y_end {
                    let sx = if FLIP_SX { w - 1 - (y0 + ly) } else { y0 + ly };
                    let drow = &mut band[ly * ostride..][..ostride];
                    for x in tx..x_end {
                        let sy = if FLIP_SY { h - 1 - x } else { x };
                        let (s, d) = ((sy * w + sx) * 3, x * 3);
                        drow[d..d + 3].copy_from_slice(&src[s..s + 3]);
                    }
                }
            }
        }
    });
}

/// Fills an interleaved RGB slice with one colour using doubling `copy_within` (`memcpy`) for non-grey fills.
#[inline]
fn fill_rgb_pattern(buf: &mut [u8], fill: [u8; 3]) {
    let n = buf.len();
    if n < 3 {
        return;
    }
    if fill[0] == fill[1] && fill[1] == fill[2] {
        buf.fill(fill[0]);
        return;
    }
    let seed_len = n.min(48);
    for px in buf[..seed_len].as_chunks_mut::<3>().0.iter_mut() {
        *px = fill;
    }
    let mut filled = seed_len - (seed_len % 3);
    while filled < n {
        let chunk = filled.min(n - filled);
        buf.copy_within(0..chunk, filled);
        filled += chunk;
    }
}

crate::data_structs! {
    /// An image with its boxes, as returned by [`crate::Dataset::get`].
    @plain Clone, Debug, PartialEq Sample {
        pub image: Image => "The decoded RGB image.",
        pub boxes: Vec<BBox> => "Boxes in normalised `cx, cy, w, h`.",
        pub weights: Option<Vec<f32>> => "Optional per-box soft confidence scores in `(0.0, 1.0]`, aligned 1:1 with `boxes` (`None` = all `1.0`).",
    }
}

/// Image file extensions folo-data reads (lower case).
pub const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "bmp", "webp"];

/// Whether `path` has a supported image extension.
pub fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTENSIONS.iter().any(|x| x.eq_ignore_ascii_case(e)))
}

/// Decodes an encoded image (JPEG, PNG, BMP, WebP) to upright RGB, honouring the JPEG EXIF orientation.
pub fn decode(bytes: &[u8]) -> Result<Image> {
    decode_with_path(bytes, Path::new(""))
}

pub(crate) fn decode_with_path(bytes: &[u8], path: &Path) -> Result<Image> {
    decode_using(bytes, path, |frame| frame.decode(bytes))
}

/// [`decode_with_path`] with `jpeg` for the JPEGs that the crate's own decoder takes; `image` decodes the file when it
/// returns `None`.
pub(crate) fn decode_using(
    bytes: &[u8],
    path: &Path,
    jpeg: impl FnOnce(&crate::jpeg::Frame) -> Option<Image>,
) -> Result<Image> {
    let err = |e: image::ImageError| DataError::image(path, e.to_string().trim());
    let img = match decode_jpeg(bytes, jpeg).or_else(|| decode_png(bytes)) {
        Some(img) => img.map_err(err)?,
        None => {
            let rgb = image::load_from_memory(bytes).map_err(err)?.into_rgb8();
            let (width, height) = rgb.dimensions();
            Image { width, height, data: rgb.into_raw() }
        }
    };
    if img.width == 0 || img.height == 0 {
        return Err(DataError::image(path, "image has zero size"));
    }
    match jpeg_exif_orientation(bytes) {
        Some(o) if o != 1 => {
            let upright = img.oriented(o);
            crate::buffers::recycle(img.data);
            Ok(upright)
        }
        _ => Ok(img),
    }
}

/// Fallback conversion through `DynamicImage::from_decoder` for less-common color types.
fn decode_dynamic(dec: impl image::ImageDecoder) -> image::ImageResult<Image> {
    image::DynamicImage::from_decoder(dec).map(|d| {
        let rgb = d.into_rgb8();
        let (width, height) = rgb.dimensions();
        Image { width, height, data: rgb.into_raw() }
    })
}

fn reserve_limits(dec: &mut impl image::ImageDecoder, mut limits: image::Limits) -> image::ImageResult<()> {
    limits.reserve(dec.total_bytes())?;
    dec.set_limits(limits)
}

fn decode_pooled(dec: impl image::ImageDecoder, zeroed: bool, fast_rgba: bool) -> image::ImageResult<Image> {
    use image::ColorType;
    let (width, height) = dec.dimensions();
    let Some(n) = (width as usize).checked_mul(height as usize) else { return decode_dynamic(dec) };
    let Some(rgb_bytes) = n.checked_mul(3) else { return decode_dynamic(dec) };
    let alloc = |len: usize| if zeroed { crate::buffers::zeroed(len) } else { crate::buffers::scratch(len) };
    match dec.color_type() {
        ColorType::Rgb8 => {
            let mut data = alloc(rgb_bytes);
            dec.read_image(&mut data).map(|()| Image { width, height, data })
        }
        ColorType::L8 => {
            let mut luma = alloc(n);
            dec.read_image(&mut luma).map(|()| {
                let mut data = crate::buffers::scratch(rgb_bytes);
                crate::simd::planar::luma_to_rgb(&luma, &mut data);
                crate::buffers::recycle(luma);
                Image { width, height, data }
            })
        }
        ColorType::Rgba8 if fast_rgba => match n.checked_mul(4) {
            Some(rgba_bytes) => {
                let mut rgba = crate::buffers::scratch(rgba_bytes);
                dec.read_image(&mut rgba).map(|()| {
                    let mut data = crate::buffers::scratch(rgb_bytes);
                    crate::simd::planar::rgba_to_rgb(&rgba, &mut data);
                    crate::buffers::recycle(rgba);
                    Image { width, height, data }
                })
            }
            None => decode_dynamic(dec),
        },
        _ => decode_dynamic(dec),
    }
}

fn decode_jpeg(
    bytes: &[u8],
    own: impl FnOnce(&crate::jpeg::Frame) -> Option<Image>,
) -> Option<image::ImageResult<Image>> {
    if image::guess_format(bytes).ok()? != image::ImageFormat::Jpeg {
        return None;
    }
    if let Some(img) = crate::jpeg::Frame::parse(bytes).and_then(|frame| own(&frame)) {
        return Some(Ok(img));
    }
    let dec = image::codecs::jpeg::JpegDecoder::new(std::io::Cursor::new(bytes)).and_then(|mut d| {
        reserve_limits(&mut d, image::Limits::default())?;
        Ok(d)
    });
    // `zune-jpeg` can return `Ok(())` on truncated/malformed multi-SOS streams without writing remaining rows,
    // so JPEG output stays zeroed to match `image::load_from_memory` byte for byte.
    Some(dec.and_then(|d| decode_pooled(d, true, false)))
}

fn decode_png(bytes: &[u8]) -> Option<image::ImageResult<Image>> {
    if image::guess_format(bytes).ok()? != image::ImageFormat::Png {
        return None;
    }
    let limits = image::Limits::default();
    let dec = image::codecs::png::PngDecoder::with_limits(std::io::Cursor::new(bytes), limits.clone())
        .and_then(|mut d| {
            reserve_limits(&mut d, limits)?;
            Ok(d)
        });
    Some(dec.and_then(|d| decode_pooled(d, false, true)))
}

/// Reads and decodes an image file.
pub fn read_image(path: &Path) -> Result<Image> {
    crate::buffers::read_file_bytes(path, |bytes| decode_with_path(bytes, path))
}

/// [`read_image`], and whether the file is a JPEG that was cut off ([`jpeg_truncated`]). The file is read once.
pub fn read_image_checked(path: &Path) -> Result<(Image, bool)> {
    crate::buffers::read_file_bytes(path, |bytes| Ok((decode_with_path(bytes, path)?, jpeg_truncated(bytes))))
}

/// Size `(width, height)` after EXIF orientation, without decoding pixels. Most JPEGs need one buffer fill.
pub fn probe_size(path: &Path) -> Result<(u32, u32)> {
    let file = crate::guard::check(path)
        .and_then(|_| std::fs::File::open(path))
        .map_err(|e| DataError::io(path, e))?;
    probe_reader(path, BufReader::new(file))
}

/// [`probe_size`] of a file whose content `bytes` is in memory.
pub(crate) fn probe_size_of(path: &Path, bytes: &[u8]) -> Result<(u32, u32)> {
    probe_reader(path, BufReader::new(Cursor::new(bytes)))
}

fn probe_reader(path: &Path, mut reader: BufReader<impl Read + Seek>) -> Result<(u32, u32)> {
    // image's JPEG decoder reads its input to EOF even for dimensions. Limit it to the complete
    // header when possible. fill_buf consumes nothing, so every miss can retry from the start.
    if let Ok(prefix) = reader.fill_buf()
        && let Some((header, orientation)) = jpeg_header(prefix)
        && let Ok(size) = oriented_size(path, Cursor::new(header), orientation)
    {
        return Ok(size);
    }
    let orientation = read_jpeg_exif_orientation(&mut reader).unwrap_or(1);
    reader.rewind().map_err(|e| DataError::io(path, e))?;
    oriented_size(path, reader, orientation)
}

fn oriented_size(path: &Path, src: impl HeaderSource, orientation: u8) -> Result<(u32, u32)> {
    let (w, h) = header_reader(src)
        .with_guessed_format()
        .map_err(|e| DataError::io(path, e))?
        .into_dimensions()
        .map_err(|e| DataError::image(path, e))?;
    if w == 0 || h == 0 {
        return Err(DataError::image(path, "image has zero size"));
    }
    Ok(if orientation >= 5 { (h, w) } else { (w, h) })
}

/// A buffered, seekable byte source `image` can read a header from.
pub(crate) trait HeaderSource: std::io::BufRead + std::io::Seek {}
impl<T: std::io::BufRead + std::io::Seek> HeaderSource for T {}

/// `image`'s reader over `src`, behind one reader type for files and memory alike. `image` compiles its decoders
/// once for every reader type it is handed (a second one was a tenth of this crate's code to optimise); a header
/// is a handful of reads, so the indirection costs nothing measurable.
pub(crate) fn header_reader<'a>(
    src: impl HeaderSource + 'a,
) -> image::ImageReader<Box<dyn HeaderSource + 'a>> {
    image::ImageReader::new(Box::new(src))
}

#[inline]
fn is_standalone_marker(m: u8) -> bool {
    m == 0xD8 || (0xD0..=0xD7).contains(&m) || m == 0x01
}

#[inline]
pub(crate) fn exif_from_app1(seg: &[u8]) -> Option<u8> {
    (seg.len() > 6 && &seg[..6] == b"Exif\0\0").then(|| tiff_orientation(&seg[6..]))?
}

/// Streams the JPEG markers before the first scan (seeking over payloads) and returns the EXIF orientation, if any.
/// Unlike a fixed-size prefix this finds EXIF after large ICC or other APP segments.
fn read_jpeg_exif_orientation<R: Read + std::io::Seek>(r: &mut R) -> Option<u8> {
    let mut b2 = [0u8; 2];
    r.read_exact(&mut b2).ok()?;
    if b2 != [0xFF, 0xD8] {
        return None;
    }
    loop {
        r.read_exact(&mut b2).ok()?;
        if b2[0] != 0xFF {
            return None;
        }
        let mut marker = b2[1];
        while marker == 0xFF {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).ok()?;
            marker = b[0];
        }
        if is_standalone_marker(marker) {
            continue;
        }
        if marker == 0xDA || marker == 0xD9 {
            return None;
        }
        r.read_exact(&mut b2).ok()?;
        let len = u16::from_be_bytes(b2) as usize;
        if len < 2 {
            return None;
        }
        if marker == 0xE1 {
            let mut seg = vec![0u8; len - 2];
            r.read_exact(&mut seg).ok()?;
            if let Some(o) = exif_from_app1(&seg) {
                return Some(o);
            }
        } else {
            r.seek(std::io::SeekFrom::Current(len as i64 - 2)).ok()?;
        }
    }
}

/// One step of [`next_jpeg_marker`].
pub(crate) enum JpegStep<'a> {
    Segment(u8, &'a [u8]),
    Sos(usize), // Declared scan start, possibly beyond the available bytes.
    Eoi,
    Truncated,
    Invalid,
}

/// Reads the marker segment at `*i` and moves `*i` past it (a scan or the end of the image leaves `*i` in place).
pub(crate) fn next_jpeg_marker<'a>(bytes: &'a [u8], i: &mut usize) -> JpegStep<'a> {
    loop {
        if *i + 2 > bytes.len() {
            return JpegStep::Truncated;
        }
        if bytes[*i] != 0xFF {
            return JpegStep::Invalid;
        }
        let marker = bytes[*i + 1];
        if marker == 0xFF {
            *i += 1;
            continue;
        }
        if is_standalone_marker(marker) {
            *i += 2;
            return JpegStep::Segment(marker, &[]);
        }
        if marker == 0xD9 {
            return JpegStep::Eoi;
        }
        if *i + 4 > bytes.len() {
            return JpegStep::Truncated;
        }
        let len = u16::from_be_bytes([bytes[*i + 2], bytes[*i + 3]]) as usize;
        if marker == 0xDA {
            return JpegStep::Sos(*i + 2 + len);
        }
        if len < 2 {
            return JpegStep::Invalid;
        }
        let seg = &bytes[*i + 4..(*i + 2 + len).min(bytes.len())];
        *i += 2 + len;
        return JpegStep::Segment(marker, seg);
    }
}

/// Walk by segment lengths through the first complete Start of Scan header. APP payloads
/// can contain thumbnail markers, and EXIF can follow the frame dimensions.
fn jpeg_header(bytes: &[u8]) -> Option<(&[u8], u8)> {
    bytes.strip_prefix(&[0xFF, 0xD8])?;
    let mut i = 2;
    let mut orientation = None;
    loop {
        match next_jpeg_marker(bytes, &mut i) {
            JpegStep::Segment(0xE1, seg) if orientation.is_none() => orientation = exif_from_app1(seg),
            // SOF0..2, Huffman/quantisation tables, restart interval, APPn and comments.
            JpegStep::Segment(0xC0..=0xC2 | 0xC4 | 0xDB | 0xDD | 0xE0..=0xEF | 0xFE, _) => {}
            JpegStep::Sos(end) => return Some((bytes.get(..end)?, orientation.unwrap_or(1))),
            _ => return None,
        }
    }
}

/// The EXIF orientation tag (1–8) of a JPEG, if present. Only the bytes before the first scan are inspected, so a
/// prefix of the file that reaches the first scan is enough.
pub fn jpeg_exif_orientation(bytes: &[u8]) -> Option<u8> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut i = 2;
    loop {
        match next_jpeg_marker(bytes, &mut i) {
            JpegStep::Segment(0xE1, seg) => {
                if let Some(o) = exif_from_app1(seg) {
                    return Some(o);
                }
            }
            JpegStep::Segment(..) => {}
            _ => return None,
        }
    }
}

/// True for a JPEG whose data ends before its end-of-image marker: the file was cut off mid-scan (a partial
/// download or copy). Decoders accept such files and fill the missing rows with grey, so a full decode alone does
/// not notice. A file that ends with the marker `FF D9` counts as complete, so that photos need no search. This is
/// wrong only if the cut is right behind such bytes in a comment, or if a second JPEG follows the cut one. In any
/// other file, the segments are walked by their lengths, before the first scan and between later ones, because a
/// thumbnail or comment can contain `FF D9` too. The data of a scan cannot. Bytes after the end marker are allowed.
/// Non-JPEG bytes are never truncated by this test.
pub fn jpeg_truncated(bytes: &[u8]) -> bool {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return false;
    }
    let mut i = 2;
    let mut in_scans = false;
    loop {
        match next_jpeg_marker(bytes, &mut i) {
            JpegStep::Segment(..) => {}
            // Nearly every complete file is done here, without a search through its picture data.
            JpegStep::Sos(_) if !in_scans && bytes.ends_with(&[0xFF, 0xD9]) => return false,
            JpegStep::Sos(data) => {
                in_scans = true;
                i = scan_end(bytes, data);
            }
            JpegStep::Truncated => return true,
            JpegStep::Eoi | JpegStep::Invalid => return false,
        }
    }
}

/// Where the scan data from `i` on ends: at the next marker, or at the end of the bytes. In scan data, `FF` is
/// followed by `00` (a data byte `FF`), by `D0`..`D7` (a restart) or by another `FF` (fill).
fn scan_end(bytes: &[u8], mut i: usize) -> usize {
    while let Some(n) = bytes.get(i..).and_then(|rest| rest.iter().position(|&b| b == 0xFF)) {
        i += n;
        match bytes.get(i + 1) {
            Some(0x00 | 0xD0..=0xD7) => i += 2,
            Some(0xFF) => i += 1,
            _ => return i,
        }
    }
    bytes.len()
}

fn tiff_orientation(t: &[u8]) -> Option<u8> {
    let le = match t.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |o: usize| -> Option<u16> {
        let b = t.get(o..o.checked_add(2)?)?;
        Some(if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) })
    };
    let u32_at = |o: usize| -> Option<u32> {
        let b = t.get(o..o.checked_add(4)?)?;
        let a = [b[0], b[1], b[2], b[3]];
        Some(if le { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) })
    };
    if u16_at(2)? != 42 {
        return None;
    }
    let ifd = u32_at(4)? as usize;
    let count = u16_at(ifd)? as usize;
    for k in 0..count.min(512) {
        let e = ifd + 2 + k * 12;
        if u16_at(e)? == 0x0112 {
            let v = match u16_at(e + 2)? {
                3 => u16_at(e + 8)? as u32, // SHORT
                4 => u32_at(e + 8)?,        // LONG (non-standard but seen in the wild)
                _ => return None,
            };
            return (1..=8).contains(&v).then_some(v as u8);
        }
    }
    None
}

crate::data_enums! {
    /// Output encoding for [`encode`] / [`write_image`].
    @plain Clone, Copy, Debug, PartialEq, Eq ImageFormat {
        Jpeg(u8) => "Baseline JPEG with the given quality (1–100).",
        Png => "Lossless PNG.",
    }
}

impl ImageFormat {
    /// File extension without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            ImageFormat::Jpeg(_) => "jpg",
            ImageFormat::Png => "png",
        }
    }
}

/// Encodes an image to JPEG or PNG bytes.
pub fn encode(img: &Image, format: ImageFormat) -> Result<Vec<u8>> {
    use image::ImageEncoder;
    #[cfg(target_arch = "x86_64")]
    if let ImageFormat::Jpeg(q) = format
        && let Some(jpeg) = crate::jpeg_enc::encode(&img.data, img.width, img.height, q.clamp(1, 100))
    {
        return Ok(jpeg);
    }
    let mut out = Vec::new();
    let color = image::ExtendedColorType::Rgb8;
    let res = match format {
        ImageFormat::Jpeg(q) => image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, q.clamp(1, 100))
            .write_image(&img.data, img.width, img.height, color),
        ImageFormat::Png => {
            image::codecs::png::PngEncoder::new(&mut out).write_image(&img.data, img.width, img.height, color)
        }
    };
    res.map_err(|e| DataError::image(PathBuf::new(), e))?;
    Ok(out)
}

/// Encodes and writes an image file.
pub fn write_image(img: &Image, path: &Path, format: ImageFormat) -> Result<()> {
    let bytes = encode(img, format)?;
    std::fs::write(path, bytes).map_err(|e| DataError::io(path, e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::pattern_img;

    fn grid() -> Image {
        let mut img = Image::new(3, 2, [0; 3]);
        for y in 0..2 {
            for x in 0..3 {
                img.set_pixel(x, y, [x as u8 * 10, y as u8 * 10, 1]);
            }
        }
        img
    }

    fn generic_decode(bytes: &[u8]) -> image::ImageResult<(u32, u32, Vec<u8>)> {
        image::load_from_memory(bytes).map(|d| {
            let rgb = d.into_rgb8();
            (rgb.width(), rgb.height(), rgb.into_raw())
        })
    }

    fn assert_matches_generic(got: image::ImageResult<Image>, bytes: &[u8], full_len: usize) {
        match (got, generic_decode(bytes)) {
            (Ok(a), Ok((w, h, data))) => assert_eq!((a.width, a.height, a.data), (w, h, data)),
            (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
            (a, b) => panic!("{} of {full_len} bytes: {:?} against {:?}", bytes.len(), a.err(), b.err()),
        }
    }

    fn encode_ct(buf: &[u8], w: u32, h: u32, ct: image::ExtendedColorType, png: bool) -> Vec<u8> {
        use image::ImageEncoder;
        let mut out = Vec::new();
        if png {
            image::codecs::png::PngEncoder::new(&mut out).write_image(buf, w, h, ct).unwrap();
        } else {
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 85)
                .write_image(buf, w, h, ct)
                .unwrap();
        }
        out
    }

    fn pat_img(w: u32, h: u32) -> Image {
        pattern_img(w, h, |i| (i.wrapping_mul(37) % 251) as u8)
    }

    #[test]
    fn jpeg_probe_reads_one_buffer_through_the_first_scan_header() {
        struct Source<'a> {
            cursor: Cursor<&'a [u8]>,
            bytes_read: usize,
        }
        impl Read for Source<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let n = self.cursor.read(buf)?;
                self.bytes_read += n;
                Ok(n)
            }
        }
        impl Seek for Source<'_> {
            fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
                self.cursor.seek(pos)
            }
        }

        for bytes in [
            &include_bytes!("../tests/fixtures/jpeg/s420.jpg")[..],
            include_bytes!("../tests/fixtures/jpeg/progressive420.jpg"),
        ] {
            let sos = bytes.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
            let end = sos + 2 + u16::from_be_bytes([bytes[sos + 2], bytes[sos + 3]]) as usize;
            assert!(end < bytes.len());
            for capacity in [end, end - 1] {
                let mut source = Source { cursor: Cursor::new(bytes), bytes_read: 0 };
                let reader = BufReader::with_capacity(capacity, &mut source);
                assert_eq!(probe_reader(Path::new("probe.jpg"), reader).unwrap(), (61, 37));
                if capacity == end {
                    assert_eq!(source.bytes_read, capacity);
                } else {
                    // One byte short must fall back to the full reader, even with a valid SOF.
                    assert!(source.bytes_read > capacity);
                }
            }
        }
    }

    #[test]
    fn jpeg_probe_rejects_corrupt_scan_after_valid_frame() {
        let mut bytes = include_bytes!("../tests/fixtures/jpeg/s420.jpg").to_vec();
        let sos = bytes.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
        bytes[sos + 5] = 0xFE; // Unknown component ID, still a complete segment.
        let path = Path::new("bad.jpg");
        for bad in [&bytes[..sos], &bytes[..sos + 5], &bytes[..]] {
            let expected = oriented_size(path, Cursor::new(bad), 1).unwrap_err();
            let got = probe_reader(path, BufReader::new(Cursor::new(bad))).unwrap_err();
            assert_eq!(got.to_string(), expected.to_string());
        }
    }

    #[test]
    fn orientations_fill_and_truncated_jpegs() {
        let img = grid();
        let r = img.oriented(6);
        assert_eq!(
            (r.width, r.height, r.pixel(0, 0), r.pixel(1, 0)),
            (2, 3, img.pixel(0, 1), img.pixel(0, 0))
        );
        assert_eq!(
            (img.oriented(8).pixel(0, 0), img.oriented(3).pixel(0, 0)),
            (img.pixel(2, 0), img.pixel(2, 1))
        );
        assert_eq!(
            (
                img.oriented(2).oriented(2),
                img.oriented(6).oriented(8),
                img.oriented(5).oriented(5),
                img.oriented(7).oriented(7)
            ),
            (img.clone(), img.clone(), img.clone(), img.clone())
        );

        let png = encode(&img, ImageFormat::Png).unwrap();
        assert_eq!(decode(&png).unwrap(), img);
        assert!(decode(b"not an image").is_err() && decode(&png[..png.len() / 2]).is_err());

        for &(w, h) in &[(1u32, 1u32), (5, 7), (31, 33), (32, 32), (97, 67), (257, 193)] {
            let src = pattern_img(w, h, |i| (i.wrapping_mul(2654435761) >> 11) as u8);
            for o in 1..=8u8 {
                let want = if o == 1 {
                    src.clone()
                } else {
                    let (sw, sh) = (w as usize, h as usize);
                    let (ow, oh) = if o >= 5 { (sh, sw) } else { (sw, sh) };
                    let mut out = vec![0u8; ow * oh * 3];
                    for y in 0..oh {
                        for x in 0..ow {
                            let (sx, sy) = match o {
                                2 => (sw - 1 - x, y),
                                3 => (sw - 1 - x, sh - 1 - y),
                                4 => (x, sh - 1 - y),
                                5 => (y, x),
                                6 => (y, sh - 1 - x),
                                7 => (sw - 1 - y, sh - 1 - x),
                                _ => (sw - 1 - y, x),
                            };
                            out[(y * ow + x) * 3..][..3]
                                .copy_from_slice(&src.data[(sy * sw + sx) * 3..][..3]);
                        }
                    }
                    Image { width: ow as u32, height: oh as u32, data: out }
                };
                assert_eq!(src.oriented(o), want);
                assert_eq!(crate::par::serial(|| src.oriented(o)), want);
            }
        }

        let grad = pat_img(64, 48);
        let jpg = encode(&grad, ImageFormat::Jpeg(90)).unwrap();
        let mut trailer = jpg.clone();
        trailer.extend_from_slice(b"trailer");
        assert!(
            !jpeg_truncated(&jpg)
                && !jpeg_truncated(&trailer)
                && jpeg_truncated(&jpg[..jpg.len() * 3 / 4])
                && jpeg_truncated(&jpg[..10])
        );
        assert!(
            !jpeg_truncated(&encode(&grad, ImageFormat::Png).unwrap()) && !jpeg_truncated(b"not an image")
        );
        // Only the marker itself is missing, and a thumbnail in the header has one of its own.
        assert!(jpeg_truncated(&jpg[..jpg.len() - 2]) && jpeg_truncated(&jpg[..jpg.len() - 1]));
        let thumbnail = [&jpg[..2], &[0xFF, 0xE1, 0, 6, 0xFF, 0xD8, 0xFF, 0xD9], &jpg[2..]].concat();
        assert!(!jpeg_truncated(&thumbnail) && jpeg_truncated(&thumbnail[..thumbnail.len() / 2]));

        let progressive = include_bytes!("../tests/fixtures/jpeg/progressive420.jpg").as_slice();
        // A comment between two scans that contains the end marker, as a thumbnail or note can.
        let second =
            (2..progressive.len()).filter(|&i| progressive[i..].starts_with(&[0xFF, 0xDA])).nth(1).unwrap();
        let comment = [0xFF, 0xFE, 0, 6, b'h', b'i', 0xFF, 0xD9];
        let noted = [&progressive[..second], &comment, &progressive[second..]].concat();
        let noted_trailer = [&noted, b"trailer".as_slice()].concat();
        assert_eq!(decode(&noted).unwrap(), decode(progressive).unwrap());
        // Scan data ends at a marker, but not at a data byte FF, a restart or a fill byte.
        assert_eq!(scan_end(&[1, 0xFF, 0, 2, 0xFF, 0xD3, 3, 0xFF, 0xFF, 0xD9, 4], 0), 8);
        assert_eq!((scan_end(&[1, 0xFF], 0), scan_end(&[1, 0xFF, 0], 0), scan_end(&[1], 5)), (1, 3, 1));

        let dir = folo_test_support::TestDir::new("read-checked");
        for (bytes, cut) in [
            (jpg.as_slice(), false),
            (&trailer, false),
            (progressive, false),
            (&encode(&grad, ImageFormat::Png).unwrap(), false),
            (&jpg[..jpg.len() / 2], true),
            (&progressive[..progressive.len() / 2], true),
            (&noted, false),
            (&noted_trailer, false),
            (&noted[..noted.len() - 2], true),
            (&noted[..(second + comment.len() + noted.len()) / 2], true),
        ] {
            let file = dir.join("picture");
            std::fs::write(&file, bytes).unwrap();
            assert_eq!(read_image_checked(&file).unwrap(), (read_image(&file).unwrap(), cut));
        }
        assert!(read_image_checked(&dir.join("missing.jpg")).is_err());

        for &(w, h) in &[(0u32, 0u32), (1, 1), (3, 1), (1, 3), (17, 19), (65, 33)] {
            let f = Image::new(w, h, [11, 122, 233]);
            assert!(
                f.data.len() == w as usize * h as usize * 3
                    && f.data.as_chunks::<3>().0.iter().all(|&px| px == [11, 122, 233])
            );
        }
        let mut box_img = Image::new(10, 8, [5, 6, 7]);
        let orig = box_img.clone();
        for (x0, y0, x1, y1) in [(8, 2, 3, 6), (2, 6, 8, 2), (-10, -5, -1, 4), (20, 2, 30, 6)] {
            box_img.fill_rect(x0, y0, x1, y1, [255, 0, 0]);
        }
        assert_eq!(box_img, orig);
        box_img.fill_rect(-2, 1, 4, 3, [90; 3]);
        box_img.fill_rect(6, 5, 15, 12, [10, 20, 30]);
        for y in 0..8 {
            for x in 0..10 {
                let want = if x < 4 && (1..3).contains(&y) {
                    [90; 3]
                } else if x >= 6 && y >= 5 {
                    [10, 20, 30]
                } else {
                    [5, 6, 7]
                };
                assert_eq!(box_img.pixel(x, y), want);
            }
        }
    }

    #[test]
    fn fast_jpeg_png_and_pooled_decoders_match_generic() {
        use image::ExtendedColorType;
        let img = pat_img(61, 37);
        let luma: Vec<u8> = img.data.chunks(3).map(|p| p[1]).collect();
        let mut jpegs = vec![
            encode(&img, ImageFormat::Jpeg(90)).unwrap(),
            encode(&img, ImageFormat::Jpeg(100)).unwrap(),
            encode_ct(&luma, 61, 37, ExtendedColorType::L8, false),
        ];
        jpegs.extend(
            [
                &include_bytes!("../tests/fixtures/jpeg/s420.jpg")[..],
                include_bytes!("../tests/fixtures/jpeg/s422.jpg"),
                include_bytes!("../tests/fixtures/jpeg/s444.jpg"),
                include_bytes!("../tests/fixtures/jpeg/progressive420.jpg"),
                include_bytes!("../tests/fixtures/jpeg/cmyk.jpg"),
            ]
            .map(<[u8]>::to_vec),
        );
        for f in jpegs {
            for bytes in [&f[..], &f[..f.len() * 2 / 3], &f[..f.len() / 4], &f[..3]] {
                assert_matches_generic(
                    decode_jpeg(bytes, |frame| frame.decode(bytes)).unwrap(),
                    bytes,
                    f.len(),
                );
            }
        }
        assert!(decode_jpeg(&encode(&img, ImageFormat::Png).unwrap(), |_| None).is_none());

        let (pw, ph) = (73u32, 41u32);
        let pn = (pw * ph) as usize;
        let pat = |len: usize, mul: usize| -> Vec<u8> {
            (0..len).map(|i| (i.wrapping_mul(mul) % 251) as u8).collect()
        };
        for (buf, ct) in [
            (pat(pn * 3, 37), ExtendedColorType::Rgb8),
            (pat(pn * 4, 53), ExtendedColorType::Rgba8),
            (pat(pn, 29), ExtendedColorType::L8),
            (pat(pn * 2, 19), ExtendedColorType::La8),
            (pat(pn * 6, 41), ExtendedColorType::Rgb16),
        ] {
            let f = encode_ct(&buf, pw, ph, ct, true);
            for bytes in [&f[..], &f[..f.len() * 2 / 3], &f[..12]] {
                assert_matches_generic(decode_png(bytes).unwrap(), bytes, f.len());
            }
        }
        assert!(decode_png(&encode(&grid(), ImageFormat::Jpeg(90)).unwrap()).is_none());

        let _guard = crate::buffers::TEST_POOL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let (w, h) = (200u32, 160u32);
        let n = (w * h) as usize;
        let big = pat_img(w, h);
        let bluma: Vec<u8> = big.data.chunks(3).map(|p| p[1]).collect();
        let brgba: Vec<u8> = big.data.chunks(3).flat_map(|p| [p[0], p[1], p[2], 200]).collect();
        let jpg_rgb = encode(&big, ImageFormat::Jpeg(90)).unwrap();
        let jpg_luma = encode_ct(&bluma, w, h, ExtendedColorType::L8, false);
        let pngs = [
            encode_ct(&big.data, w, h, ExtendedColorType::Rgb8, true),
            encode_ct(&brgba, w, h, ExtendedColorType::Rgba8, true),
            encode_ct(&bluma, w, h, ExtendedColorType::L8, true),
        ];
        let dirty_seed = |len: usize| {
            let mut b = crate::buffers::scratch(len);
            b.fill(0xAA);
            crate::buffers::recycle(b);
        };
        crate::buffers::pooled(|| {
            for f in [&jpg_rgb, &jpg_luma] {
                let mut trunc_eoi = f[..f.len() * 2 / 3].to_vec();
                trunc_eoi.extend_from_slice(&[0xFF, 0xD9]);
                for bytes in [&f[..], &f[..f.len() * 2 / 3], &trunc_eoi[..]] {
                    dirty_seed(n * 3);
                    dirty_seed(n);
                    assert_matches_generic(
                        decode_jpeg(bytes, |frame| frame.decode(bytes)).unwrap(),
                        bytes,
                        f.len(),
                    );
                }
            }
            for f in &pngs {
                [n * 4, n * 3, n].into_iter().for_each(dirty_seed);
                assert_matches_generic(decode_png(f).unwrap(), f, f.len());
            }
        });
    }
}
