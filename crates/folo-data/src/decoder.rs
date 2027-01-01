//! Decoding the images of requests: one at a time and as soon as possible, unlike the loader's many at once.
//!
//! [`ImageDecoder`] gives the pixels of [`decode`](crate::decode), faster for large JPEGs in two ways. They are decoded
//! on several threads while few other decodes run, and into memory that an earlier image has given back, because the
//! system hands out new memory of that size page by page as it is written.
//!
//! **No image shows in another one.** Memory is reused only for JPEGs that the crate's own decoder takes, which writes
//! every byte or fails; what `image` decodes always gets new memory. A buffer has one owner at a time: it leaves the
//! decoder with its [`Decoded`] image and comes back when that is dropped.

use crate::error::Result;
use crate::image::{Image, decode_using};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Smaller images take new memory, which the allocator has at hand.
const MIN_REUSED: usize = 1 << 20;

/// Smaller images are decoded by one thread: starting others costs what they save.
const MIN_PARALLEL: usize = 2 << 20;

/// Decodes images one after another, keeping the memory of the last ones for the next.
pub struct ImageDecoder {
    /// Buffers for reuse, the longest unused first.
    free: Mutex<Vec<Vec<u8>>>,
    /// The most bytes `free` holds.
    keep: usize,
    /// Decodes running now.
    running: AtomicUsize,
}

/// How much is kept, never what: the bytes are pixels of earlier images.
impl std::fmt::Debug for ImageDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageDecoder").field("kept", &self.kept()).field("keep", &self.keep).finish()
    }
}

impl ImageDecoder {
    /// A decoder that keeps at most `keep` bytes for reuse.
    pub const fn new(keep: usize) -> Self {
        ImageDecoder { free: Mutex::new(Vec::new()), keep, running: AtomicUsize::new(0) }
    }

    /// Decodes an encoded image as [`decode`](crate::decode) does. The stream of a JPEG is decoded on up to `threads`
    /// threads of rayon's pool. With 1, the calling thread does everything; otherwise turning a photo upright may use
    /// the whole pool.
    pub fn decode(&self, bytes: &[u8], threads: usize) -> Result<Decoded<'_>> {
        if threads <= 1 {
            crate::par::serial(|| self.decode_on(bytes, 1))
        } else {
            self.decode_on(bytes, threads)
        }
    }

    fn decode_on(&self, bytes: &[u8], threads: usize) -> Result<Decoded<'_>> {
        struct Running<'a>(&'a AtomicUsize);
        impl Drop for Running<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let others = self.running.fetch_add(1, Ordering::Relaxed);
        let _running = Running(&self.running);
        let mut keeper = None;
        let image = decode_using(bytes, Path::new(""), |frame| {
            let len = frame.width as usize * frame.height as usize * 3;
            // Without the crate's own decoder, a buffer taken here would only lie around.
            if len < MIN_REUSED || !crate::jpeg::supported() {
                return frame.decode(bytes);
            }
            // Decodes that run at once share the pool's threads.
            let threads = if len < MIN_PARALLEL || crate::par::is_serial() {
                1
            } else {
                threads.min(rayon::current_num_threads() / (others + 1))
            };
            let mut data = self.take(len);
            if frame.decode_into(bytes, threads, &mut data).is_none() {
                self.give(data);
                return None;
            }
            keeper = Some(self);
            Some(Image { width: frame.width, height: frame.height, data })
        })?;
        Ok(Decoded { image, keeper })
    }

    /// Frees the memory kept for reuse.
    pub fn clear(&self) {
        let freed = std::mem::take(&mut *self.free());
        drop(freed);
    }

    /// Bytes kept for reuse now.
    pub fn kept(&self) -> usize {
        self.free().iter().map(Vec::capacity).sum()
    }

    fn free(&self) -> std::sync::MutexGuard<'_, Vec<Vec<u8>>> {
        self.free.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A buffer of `len` bytes that hold anything: the smallest kept one that is large enough, or a new one.
    fn take(&self, len: usize) -> Vec<u8> {
        let mut free = self.free();
        let fits = free.iter().enumerate().filter(|(_, buf)| buf.capacity() >= len);
        let Some((at, _)) = fits.min_by_key(|(_, buf)| buf.capacity()) else {
            drop(free);
            return vec![0; len];
        };
        let mut buf = free.remove(at);
        drop(free);
        buf.resize(len, 0);
        buf
    }

    /// Keeps `buf` for reuse, instead of older ones when there is too much.
    fn give(&self, buf: Vec<u8>) {
        if !(MIN_REUSED..=self.keep).contains(&buf.capacity()) {
            return;
        }
        let mut free = self.free();
        free.push(buf);
        let mut kept: usize = free.iter().map(Vec::capacity).sum();
        let old = free.iter().take_while(|old| {
            let over = kept > self.keep;
            kept -= if over { old.capacity() } else { 0 };
            over
        });
        let old = old.count();
        let freed: Vec<Vec<u8>> = free.drain(..old).collect();
        drop(free);
        drop(freed);
    }
}

/// An image whose memory goes back to its [`ImageDecoder`] when it is dropped, if that can use it again. The memory of
/// other images is freed, so that the allocator has it for the next one.
pub struct Decoded<'a> {
    image: Image,
    keeper: Option<&'a ImageDecoder>,
}

impl std::fmt::Debug for Decoded<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.image, f)
    }
}

impl From<Image> for Decoded<'_> {
    fn from(image: Image) -> Self {
        Decoded { image, keeper: None }
    }
}

impl std::ops::Deref for Decoded<'_> {
    type Target = Image;

    fn deref(&self) -> &Image {
        &self.image
    }
}

impl Drop for Decoded<'_> {
    fn drop(&mut self) {
        if let Some(keeper) = self.keeper {
            keeper.give(std::mem::take(&mut self.image.data));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{ImageFormat, decode, encode};
    use crate::jpeg::supported;
    use crate::rng::Rng;

    /// A photo-like image: soft colours with noise on top, different for every `seed`.
    fn photo(width: u32, height: u32, seed: u64) -> Image {
        let mut rng = Rng::new(seed);
        let phase = rng.below(200) as u32;
        let mut img = Image::new(width, height, [0; 3]);
        for (i, px) in img.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let (x, y) = (i as u32 % width, i as u32 / width);
            let noise = rng.below(24) as u32;
            let at = [x / 5 + phase, y / 3 + 2 * phase, (x + y) / 7];
            px.iter_mut().zip(at).for_each(|(p, v)| *p = (v % 230 + noise) as u8);
        }
        img
    }

    fn jpeg(width: u32, height: u32, seed: u64) -> Vec<u8> {
        encode(&photo(width, height, seed), ImageFormat::Jpeg(92)).unwrap()
    }

    /// `file` as a phone stores a photo taken upright: to be turned by 90 degrees.
    fn turned(file: &[u8]) -> Vec<u8> {
        let exif =
            b"\xFF\xE1\0\x22Exif\0\0MM\0\x2A\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
        [&file[..2], exif, &file[2..]].concat()
    }

    /// Checks that `decoder` answers as [`decode`] does, with the same pixels or the same error.
    #[track_caller]
    fn check(decoder: &ImageDecoder, bytes: &[u8], what: &str) {
        match (decoder.decode(bytes, 8), decode(bytes)) {
            (Ok(got), Ok(want)) => assert!(*got == want, "{what}: other pixels than decode() gives"),
            (Err(got), Err(want)) => assert_eq!(got.to_string(), want.to_string(), "{what}"),
            (got, want) => {
                panic!("{what}: {:?} but decode() gives {want:?}", got.map(|img| img.image.clone()))
            }
        }
    }

    #[test]
    fn a_reused_buffer_shows_nothing_of_the_last_image() {
        let decoder = ImageDecoder::new(64 << 20);
        let large = jpeg(1300, 1000, 1);
        let turned = turned(&large);
        assert_eq!(decode(&turned).unwrap().width, 1000);
        // The data stops in the middle, with and without an end marker: rows are missing.
        let cut = large[..large.len() / 2].to_vec();
        let cut_with_end = [&cut[..], &[0xFF, 0xD9]].concat();
        let mut damaged = large.clone();
        let at = large.len() / 3;
        damaged[at..at + 64].fill(0x5A);
        let same_size_png = encode(&photo(1300, 1000, 2), ImageFormat::Png).unwrap();
        for (what, bytes) in [
            ("smaller", jpeg(900, 701, 3)),
            ("same size", jpeg(1300, 1000, 4)),
            ("larger", jpeg(1400, 1100, 5)),
            ("small", jpeg(64, 48, 6)),
            ("turned", turned),
            ("cut off", cut),
            ("cut off before its end marker", cut_with_end),
            ("damaged", damaged),
            ("PNG", same_size_png),
            ("not an image", b"not an image".to_vec()),
        ] {
            check(&decoder, &large, "large");
            assert!(!supported() || decoder.kept() >= 1300 * 1000 * 3, "nothing to reuse for {what}");
            check(&decoder, &bytes, what);
        }
    }

    #[test]
    fn images_in_use_never_share_memory() {
        let decoder = ImageDecoder::new(64 << 20);
        let files = [jpeg(1200, 900, 1), jpeg(1200, 900, 2), jpeg(1000, 1100, 3), jpeg(700, 600, 4)];
        let want: Vec<Image> = files.iter().map(|file| decode(file).unwrap()).collect();
        std::thread::scope(|s| {
            for first in 0..4 {
                let (decoder, files, want) = (&decoder, &files, &want);
                s.spawn(move || {
                    for i in 0..12 {
                        let (a, b) = ((first + i) % 4, (first + i + 1) % 4);
                        let held = decoder.decode(&files[a], 8).unwrap();
                        let next = decoder.decode(&files[b], 8).unwrap();
                        assert!(*held == want[a] && *next == want[b], "images {a} and {b} mixed up");
                    }
                });
            }
        });
        assert_eq!(decoder.running.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn kept_memory_is_limited_and_can_be_freed() {
        if !supported() {
            check(&ImageDecoder::new(64 << 20), &jpeg(800, 600, 1), "without the crate's own decoder");
            return;
        }
        let (one, two) = (jpeg(800, 600, 1), jpeg(900, 700, 2));
        let (len_one, len_two) = (800 * 600 * 3, 900 * 700 * 3);
        let decoder = ImageDecoder::new(len_one + len_two);
        let all: Vec<Decoded> = [&one, &one, &two].map(|file| decoder.decode(file, 1).unwrap()).into();
        assert_eq!(decoder.kept(), 0);
        drop(all);
        assert_eq!(decoder.kept(), len_one + len_two, "the longest unused goes first");
        // The smallest that fits is taken.
        let img = decoder.decode(&one, 1).unwrap();
        assert_eq!(decoder.kept(), len_two);
        drop(img);
        decoder.clear();
        assert_eq!(decoder.kept(), 0);

        let png = encode(&photo(800, 600, 1), ImageFormat::Png).unwrap();
        check(&decoder, &png, "PNG");
        assert_eq!(decoder.kept(), 0, "only JPEGs use the memory again");

        let small = ImageDecoder::new(len_one);
        check(&small, &two, "above the limit");
        assert_eq!(small.kept(), 0, "an image above the limit is not kept");
        check(&decoder, &jpeg(64, 48, 3), "small");
        assert_eq!(decoder.kept(), 0, "small images are not kept");
    }

    #[test]
    fn printing_a_decoder_shows_no_pixels() {
        let decoder = ImageDecoder::new(64 << 20);
        let held = decoder.decode(&jpeg(700, 600, 1), 1).unwrap();
        drop(decoder.decode(&jpeg(800, 600, 2), 1).unwrap());
        let kept = if supported() { 800 * 600 * 3 } else { 0 };
        assert_eq!(format!("{decoder:?}"), format!("ImageDecoder {{ kept: {kept}, keep: {} }}", 64 << 20));
        assert_eq!(format!("{held:?}"), "Image(700x600)");
    }

    #[test]
    fn one_thread_means_the_calling_one() {
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        let decoder = ImageDecoder::new(64 << 20);
        let file = turned(&jpeg(1300, 1000, 1));
        let want = decode(&file).unwrap();
        // Every thread of the pool is busy meanwhile. Work given to it would wait until they give up.
        let (busy, done, late) = (AtomicUsize::new(0), AtomicBool::new(false), AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                rayon::broadcast(|_| {
                    busy.fetch_add(1, Ordering::SeqCst);
                    let start = Instant::now();
                    while !done.load(Ordering::SeqCst) && !late.load(Ordering::SeqCst) {
                        late.fetch_or(start.elapsed() > Duration::from_secs(20), Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(1));
                    }
                })
            });
            while busy.load(Ordering::SeqCst) < rayon::current_num_threads() {
                std::thread::sleep(Duration::from_millis(1));
            }
            let got = decoder.decode(&file, 1);
            done.store(true, Ordering::SeqCst);
            assert!(*got.unwrap() == want);
        });
        assert!(!late.load(Ordering::SeqCst), "decoding on one thread waited for the pool");
    }
}
