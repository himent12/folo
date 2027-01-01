//! Bit-exact parity with `image` on synthesised scans: random coefficients in every layout, so also values no encoder
//! writes, restart markers, small and odd sizes, regions and corrupt data.

use super::*;
use crate::rng::Rng;

/// The example luma tables of the JPEG standard (K.3 and K.5): 16 code counts, then the symbols.
const DC_TABLE: &[u8] =
    &[0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// An AC table with every symbol a baseline scan can hold (runs 0-15 of 1 to 10 bits, end of block, 16 zeros), with
/// codes from 2 to 16 bits.
fn ac_table() -> Vec<u8> {
    let mut symbols = vec![0x01u8, 0x00, 0x02, 0x11, 0x03, 0xF0, 0x12, 0x21, 0x31];
    for bits in 1..=10u8 {
        for run in 0..16u8 {
            let s = run << 4 | bits;
            if !symbols.contains(&s) {
                symbols.push(s);
            }
        }
    }
    with_counts([0, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2], &symbols)
}

/// Another code for the same symbols, as encoders use for chroma.
fn chroma_ac_table() -> Vec<u8> {
    let mut symbols = ac_table()[16..].to_vec();
    symbols[..9].reverse();
    symbols[9..].rotate_left(40);
    with_counts([0, 1, 2, 3, 1, 2, 2, 2, 2, 2, 2], &symbols)
}

/// A table with `counts` codes of 1 to 11 bits, and 16 bits for the other symbols.
fn with_counts(counts: [u8; 11], symbols: &[u8]) -> Vec<u8> {
    let used: usize = counts.iter().map(|&n| usize::from(n)).sum();
    [&counts[..], &[0; 4], &[(symbols.len() - used) as u8], symbols].concat()
}

/// Codes of a table by symbol, as `(code, bits)`.
fn codes(table: &[u8]) -> [(u32, u32); 256] {
    let (mut out, mut code, mut at) = ([(0, 0); 256], 0u32, 16);
    for len in 1..=16u32 {
        for _ in 0..table[len as usize - 1] {
            out[usize::from(table[at])] = (code, len);
            (code, at) = (code + 1, at + 1);
        }
        code <<= 1;
    }
    out
}

#[derive(Default)]
struct Writer {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Writer {
    fn put(&mut self, v: u32, bits: u32) {
        self.acc = self.acc << bits | u64::from(v);
        self.n += bits;
        while self.n >= 8 {
            self.n -= 8;
            let byte = (self.acc >> self.n) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
        }
    }

    fn value(&mut self, (code, len): (u32, u32), v: i32, bits: u32) {
        self.put(code, len);
        self.put((if v < 0 { v + (1 << bits) - 1 } else { v }) as u32, bits);
    }

    fn align(&mut self) {
        let pad = (8 - self.n % 8) % 8;
        self.put((1 << pad) - 1, pad);
    }
}

fn bits_of(v: i32) -> u32 {
    32 - v.unsigned_abs().leading_zeros()
}

/// How a test scan is made.
#[derive(Clone, Copy, Debug)]
struct Spec {
    size: [u16; 2],
    /// Sampling byte of the luma component; 0 for a grey image.
    luma: u8,
    restart: u16,
    /// Largest quantisation step.
    step: usize,
    /// Mean number of AC values per block, and the bits of the largest.
    values: usize,
    ac_bits: u32,
}

fn segment(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
    out.extend_from_slice(body);
}

fn synth(spec: Spec, rng: &mut Rng) -> Vec<u8> {
    synth_with(spec, rng, false)
}

/// [`synth`], with codes of their own for chroma when `chroma_codes` is set.
fn synth_with(spec: Spec, rng: &mut Rng, chroma_codes: bool) -> Vec<u8> {
    let [w, h] = spec.size;
    let comps: &[u8] = if spec.luma == 0 { &[0x11] } else { &[spec.luma, 0x11, 0x11] };
    let mut out = vec![0xFF, 0xD8];
    for table in 0..2u8 {
        let mut body = vec![table];
        body.extend((0..64).map(|_| 1 + rng.below(spec.step) as u8));
        segment(&mut out, 0xDB, &body);
    }
    let mut sof = vec![8, (h >> 8) as u8, h as u8, (w >> 8) as u8, w as u8, comps.len() as u8];
    comps.iter().enumerate().for_each(|(k, &s)| sof.extend([k as u8 + 1, s, k.min(1) as u8]));
    segment(&mut out, 0xC0, &sof);
    let ac = ac_table();
    segment(&mut out, 0xC4, &[&[0x00], DC_TABLE, &[0x10], &ac].concat());
    let chroma_ac = if chroma_codes { chroma_ac_table() } else { ac.clone() };
    if chroma_codes {
        segment(&mut out, 0xC4, &[&[0x11], &chroma_ac[..]].concat());
    }
    if spec.restart > 0 {
        segment(&mut out, 0xDD, &spec.restart.to_be_bytes());
    }
    let mut sos = vec![comps.len() as u8];
    (0..comps.len()).for_each(|k| sos.extend([k as u8 + 1, u8::from(chroma_codes && k > 0)]));
    segment(&mut out, 0xDA, &[&sos[..], &[0, 63, 0]].concat());

    let (dc, ac) = (codes(DC_TABLE), [codes(&ac), codes(&chroma_ac), codes(&chroma_ac)]);
    let blocks = |s: u8| u32::from(s >> 4) * u32::from(s & 15);
    let mcu = [8 * u32::from(comps[0] >> 4), 8 * u32::from(comps[0] & 15)];
    let mcus = u32::from(w).div_ceil(mcu[0]) * u32::from(h).div_ceil(mcu[1]);
    let (mut bits, mut pred) = (Writer::default(), [0i32; 3]);
    for m in 0..mcus {
        if spec.restart > 0 && m > 0 && m % u32::from(spec.restart) == 0 {
            bits.align();
            bits.out.extend([0xFF, 0xD0 + ((m / u32::from(spec.restart) - 1) % 8) as u8]);
            pred = [0; 3];
        }
        for (k, &s) in comps.iter().enumerate() {
            let ac = &ac[k];
            for _ in 0..blocks(s) {
                let next = (pred[k] + rng.below(401) as i32 - 200).clamp(-1023, 1023);
                let diff = next - pred[k];
                pred[k] = next;
                bits.value(dc[bits_of(diff) as usize], diff, bits_of(diff));
                let mut at = 1;
                while at < 64 {
                    let run = rng.below(1 + 2 * 63 / (spec.values + 1));
                    if at + run > 63 || spec.values == 0 {
                        break;
                    }
                    (0..run / 16).for_each(|_| bits.put(ac[0xF0].0, ac[0xF0].1));
                    let n = 1 + rng.below(spec.ac_bits as usize) as u32;
                    let v = (1 << (n - 1)) + rng.below(1 << (n - 1)) as i32;
                    let v = if rng.chance(0.5) { -v } else { v };
                    bits.value(ac[(run % 16) << 4 | n as usize], v, n);
                    at += run + 1;
                }
                if at < 64 {
                    bits.put(ac[0].0, ac[0].1);
                }
            }
        }
    }
    bits.align();
    out.extend(bits.out);
    out.extend([0xFF, 0xD9]);
    out
}

fn reference(bytes: &[u8]) -> image::ImageResult<Image> {
    image::load_from_memory(bytes).map(|d| {
        let rgb = d.into_rgb8();
        Image { width: rgb.width(), height: rgb.height(), data: rgb.into_raw() }
    })
}

/// Specs over every layout, from flat to extreme blocks.
fn specs() -> impl Iterator<Item = Spec> {
    let sizes = [[1, 1], [7, 9], [16, 16], [17, 33], [40, 24], [61, 37], [130, 70]];
    let content = [(1, 0, 1), (60, 3, 3), (12, 12, 6), (255, 4, 7), (3, 40, 9), (255, 30, 10)];
    [0x00u8, 0x11, 0x21, 0x22].into_iter().flat_map(move |luma| {
        sizes.into_iter().enumerate().flat_map(move |(i, size)| {
            content.into_iter().enumerate().map(move |(j, (step, values, ac_bits))| {
                let restart = [0, 0, 1, 5][(i + j) % 4];
                Spec { size, luma, restart, step, values, ac_bits }
            })
        })
    })
}

#[test]
fn every_layout_and_region_matches_image() {
    let mut rng = Rng::new(11);
    for spec in specs() {
        let bytes = synth(spec, &mut rng);
        let want = reference(&bytes).unwrap();
        let frame = Frame::parse(&bytes).unwrap_or_else(|| panic!("{spec:?} not taken"));
        assert_eq!([frame.width, frame.height], [want.width, want.height]);
        let Some(got) = frame.decode(&bytes) else {
            #[cfg(target_arch = "x86_64")]
            assert!(!scan::supported(), "{spec:?} given up");
            continue;
        };
        assert!(got == want, "{spec:?} differs from image");
        for _ in 0..6 {
            let region = any_region(&mut rng, [want.width, want.height]);
            let part = frame.decode_region(&bytes, region, None).expect("decoded in full");
            assert_region(&part, &want, region, &spec);
        }
    }
}

/// A region `[x0, y0, x1, y1)` inside `size`.
fn any_region(rng: &mut Rng, size: [u32; 2]) -> [u32; 4] {
    let mut side = |n: u32| {
        let a = rng.below(n as usize) as u32;
        (a, a + 1 + rng.below((n - a) as usize) as u32)
    };
    let ((x0, x1), (y0, y1)) = (side(size[0]), side(size[1]));
    [x0, y0, x1, y1]
}

/// Checks the pixels `[x0, y0, x1, y1)` of `part` against those of `want`.
#[track_caller]
fn assert_region(part: &Image, want: &Image, [x0, y0, x1, y1]: [u32; 4], spec: &Spec) {
    for y in y0..y1 {
        let row = |img: &Image| {
            let at = (y * want.width) as usize * 3;
            img.data[at + x0 as usize * 3..at + x1 as usize * 3].to_vec()
        };
        assert_eq!(row(part), row(want), "{spec:?} region {x0},{y0},{x1},{y1} row {y}");
    }
}

/// A corner of a photo large enough that stepping over the rest uses the multi-symbol table, in every layout.
#[test]
fn far_corners_match_image() {
    let mut rng = Rng::new(17);
    for luma in [0x00, 0x11, 0x21, 0x22] {
        for (restart, values, ac_bits) in [(0, 0, 1), (7, 5, 4), (0, 40, 10)] {
            let spec = Spec { size: [203, 197], luma, restart, step: 12, values, ac_bits };
            let bytes = synth(spec, &mut rng);
            let want = reference(&bytes).unwrap();
            let frame = Frame::parse(&bytes).unwrap();
            for region in [[180, 180, 203, 197], [202, 196, 203, 197]] {
                match frame.decode_region(&bytes, region, None) {
                    Some(part) => assert_region(&part, &want, region, &spec),
                    #[cfg(target_arch = "x86_64")]
                    None => assert!(!scan::supported(), "{spec:?} given up"),
                    #[cfg(not(target_arch = "x86_64"))]
                    None => {}
                }
            }
        }
    }
}

/// Whatever happens to the bytes, a [`Frame`] promises that `image` reads the file, and the pixels stay the same.
#[test]
fn damaged_files_decode_as_image_does() {
    let mut rng = Rng::new(5);
    let (mut taken, mut given_up) = (0, 0);
    for (n, spec) in specs().enumerate().filter(|(_, s)| s.size[0] > 1) {
        let clean = synth(spec, &mut rng);
        let scan = clean.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
        for round in 0..8 {
            let mut bytes = clean.clone();
            // Mostly the scan, sometimes the headers.
            let from = if round < 6 { scan } else { 2 };
            for _ in 0..1 + rng.below(3) {
                let at = from + rng.below(bytes.len() - from);
                match (n + round) % 3 {
                    0 => bytes[at] = rng.below(256) as u8,
                    1 => bytes[at] ^= 1 << rng.below(8),
                    _ => drop(bytes.drain(at..(at + 1 + rng.below(9)).min(clean.len() - 40).max(at))),
                }
            }
            let want = reference(&bytes);
            if let Some(frame) = Frame::parse(&bytes) {
                taken += 1;
                assert!(want.is_ok(), "{spec:?} accepted, but image says {:?}", want.err());
                match frame.decode(&bytes) {
                    Some(got) => assert!(got == want.unwrap(), "{spec:?} round {round} differs from image"),
                    None => given_up += 1,
                }
            }
        }
    }
    assert!(taken > 300 && given_up > 30, "{taken} taken, {given_up} given up");
}

#[test]
fn unusual_headers_are_left_to_image() {
    let spec = Spec { size: [40, 24], luma: 0x22, restart: 0, step: 9, values: 5, ac_bits: 5 };
    let clean = synth(spec, &mut Rng::new(3));
    assert!(Frame::parse(&clean).is_some());
    let find = |marker: u8| clean.windows(2).position(|w| w == [0xFF, marker]).unwrap();
    let with = |at: usize, v: u8| {
        let mut bytes = clean.clone();
        bytes[at] = v;
        bytes
    };
    let insert = |marker: u8, body: &[u8]| {
        let mut bytes = clean[..2].to_vec();
        segment(&mut bytes, marker, body);
        bytes.extend_from_slice(&clean[2..]);
        bytes
    };
    let (sof, sos) = (find(0xC0), find(0xDA));
    let adobe = |transform: u8| [&b"Adobe\0\x64\0\0\0\0"[..], &[transform]].concat();
    for (what, bytes) in [
        ("progressive", with(sof + 1, 0xC2)),
        ("12-bit", with(sof + 4, 12)),
        ("4:4:0", with(sof + 11, 0x12)),
        ("16-bit steps", with(find(0xDB) + 4, 0x10)),
        ("partial spectrum", with(sos + 12, 5)),
        ("Adobe RGB", insert(0xEE, &adobe(0))),
        ("motion JPEG", insert(0xE0, b"AVI1\0\0")),
        ("cut off", clean[..clean.len() - 2].to_vec()),
        ("cut in the headers", clean[..sof + 5].to_vec()),
        ("not a JPEG", b"\x89PNG\r\n\x1a\n".to_vec()),
    ] {
        assert!(Frame::parse(&bytes).is_none(), "{what} was taken");
    }
    let exif =
        |o: u8| [&b"Exif\0\0MM\0\x2A\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0"[..], &[o, 0, 0]].concat();
    for (what, bytes, size) in [
        ("Adobe YCbCr", insert(0xEE, &adobe(1)), [40, 24]),
        ("ICC profile", insert(0xE2, b"ICC_PROFILE\0\x01\x01abc"), [40, 24]),
        ("comment", insert(0xFE, b"hi"), [40, 24]),
        ("turned", insert(0xE1, &exif(6)), [24, 40]),
    ] {
        assert_eq!(Frame::parse(&bytes).expect(what).upright_size(), size, "{what}");
        let deferred = Deferred::new(bytes.clone(), Path::new("x.jpg")).unwrap();
        let whole = deferred.pixels([0, 0, size[0], size[1]]).unwrap();
        assert!(whole == crate::image::decode(&bytes).unwrap(), "{what}");
    }
}

/// `image` builds every Huffman table it meets and misreads an APP0 of length 6, so what it rejects there must not be
/// put off, even when no component uses the table.
#[test]
fn headers_that_image_rejects_are_not_taken() {
    let spec = Spec { size: [40, 24], luma: 0x22, restart: 0, step: 9, values: 5, ac_bits: 5 };
    let clean = synth(spec, &mut Rng::new(3));
    let insert = |marker: u8, body: &[u8]| {
        let mut bytes = clean[..2].to_vec();
        segment(&mut bytes, marker, body);
        bytes.extend_from_slice(&clean[2..]);
        bytes
    };
    // `count` codes of one bit, the first of which stands for `symbol`; two of them use up the all-ones code.
    let table = |slot: u8, count: u8, symbol: u8| {
        [&[slot, count][..], &[0; 15], &[symbol, 1][..usize::from(count)]].concat()
    };
    for (what, bytes) in [
        ("unused DC code", insert(0xC4, &table(0x03, 2, 0))),
        ("unused AC code", insert(0xC4, &table(0x13, 2, 0))),
        ("overwritten DC code", insert(0xC4, &table(0x00, 2, 0))),
        ("overwritten AC code", insert(0xC4, &table(0x10, 2, 0))),
        ("unused DC symbol", insert(0xC4, &table(0x03, 1, 16))),
        ("overwritten DC symbol", insert(0xC4, &table(0x00, 1, 16))),
        ("second table of a segment", insert(0xC4, &[table(0x02, 1, 0), table(0x03, 1, 16)].concat())),
        ("APP0 of length 6", insert(0xE0, b"JFIF")),
    ] {
        assert!(reference(&bytes).is_err(), "image reads {what}");
        assert!(Frame::parse(&bytes).is_none(), "{what} was taken");
    }
    for (what, bytes) in [
        ("unused DC table", insert(0xC4, &table(0x03, 1, 15))),
        ("unused AC table", insert(0xC4, &table(0x13, 1, 16))),
        ("empty table", insert(0xC4, &table(0x03, 0, 0))),
        ("APP0 of length 5", insert(0xE0, b"JFI")),
        ("APP0 of length 7", insert(0xE0, b"JFIF\0")),
    ] {
        assert!(reference(&bytes).is_ok(), "image rejects {what}");
        assert!(Frame::parse(&bytes).is_some(), "{what} was not taken");
    }
}

/// Every restart marker costs memory, so a file cannot have more of them than its size calls for.
#[test]
fn restart_markers_must_be_the_expected_ones() {
    // Six MCUs, so markers 0 and 1.
    let spec = Spec { size: [40, 24], luma: 0x22, restart: 2, step: 9, values: 5, ac_bits: 5 };
    let clean = synth(spec, &mut Rng::new(3));
    assert!(Frame::parse(&clean).is_some());
    let end = clean.len() - 2;
    let with_tail = |tail: &[u8]| [&clean[..end], tail, &clean[end..]].concat();
    let second = clean.windows(2).position(|w| w == [0xFF, 0xD1]).unwrap();
    let mut out_of_order = clean.clone();
    out_of_order[second + 1] = 0xD2;
    for (what, bytes) in [
        ("one too many", with_tail(&[0xFF, 0xD2])),
        ("thousands too many", with_tail(&[0xFF, 0xD2].repeat(5000))),
        ("out of order", out_of_order),
    ] {
        assert!(Frame::parse(&bytes).is_none(), "{what}: taken");
    }
    // The numbers start over after eight markers, and an interval as long as the image needs none.
    for restart in [1, 5, 6, 1000] {
        let spec = Spec { size: [200, 40], restart, ..spec };
        let bytes = synth(spec, &mut Rng::new(4));
        assert!(Frame::parse(&bytes).is_some(), "{spec:?}");
    }
}

/// Specs whose scans are long enough for several threads, in every layout.
#[cfg(target_arch = "x86_64")]
fn long_specs() -> impl Iterator<Item = Spec> {
    [0x00u8, 0x11, 0x21, 0x22].into_iter().flat_map(|luma| {
        [([203, 1317], 40, 9), ([240, 1280], 12, 6), ([345, 1291], 9, 5)]
            .map(|(size, values, ac_bits)| Spec { size, luma, restart: 0, step: 20, values, ac_bits })
    })
}

/// Decodes on up to `threads` threads into memory full of `old`, and says how many bands that took.
#[cfg(target_arch = "x86_64")]
fn in_bands(frame: &Frame, bytes: &[u8], threads: usize, old: u8) -> Option<(usize, Vec<u8>)> {
    fn count<const N: usize, const H: usize, const V: usize>(f: &Frame, b: &[u8], threads: usize) -> usize {
        let stream = huffman::Stream::new(&b[f.scan.clone()]);
        let n = parallel::threads(f, &stream, threads);
        let scan = scan::Scan::<N, H, V>::new(f, b, usize::MAX);
        // SAFETY: the callers checked `supported`.
        if n == 1 { 1 } else { unsafe { parallel::bands(&scan, &stream, n) }.map_or(1, |bands| bands.len()) }
    }
    let bands = match frame.sampling {
        header::Sampling::Grey => count::<1, 1, 1>(frame, bytes, threads),
        header::Sampling::S444 => count::<3, 1, 1>(frame, bytes, threads),
        header::Sampling::S422 => count::<3, 2, 1>(frame, bytes, threads),
        header::Sampling::S420 => count::<3, 2, 2>(frame, bytes, threads),
    };
    let mut data = vec![old; frame.width as usize * frame.height as usize * 3];
    frame.decode_into(bytes, threads, &mut data).map(|()| (bands, data))
}

#[cfg(target_arch = "x86_64")]
#[test]
fn several_threads_give_the_pixels_of_one() {
    if !scan::supported() {
        return;
    }
    let mut rng = Rng::new(23);
    for spec in long_specs() {
        let bytes = synth_with(spec, &mut rng, true);
        let want = reference(&bytes).unwrap();
        let frame = Frame::parse(&bytes).unwrap();
        for (threads, old) in [(1, 0xFF), (3, 0x00), (5, 0xFF), (8, 0x55), (100, 0xFF)] {
            let (bands, data) = in_bands(&frame, &bytes, threads, old).expect("a sound file");
            assert!(data == want.data, "{spec:?} on {threads} threads differs from image");
            assert_eq!(bands > 1, threads > 1, "{spec:?} on {threads} threads took {bands} bands");
            assert!(bands <= threads.min(8), "{spec:?} took {bands} bands on {threads} threads");
        }
    }
    // Restart markers, a short scan, and scans where a wrong place may never show: one code for all components, and
    // equal blocks all over.
    let spec = Spec { size: [320, 960], luma: 0x22, restart: 0, step: 9, values: 12, ac_bits: 6 };
    for spec in [
        Spec { luma: 0x11, ..spec },
        Spec { restart: 7, ..spec },
        Spec { size: [64, 48], ..spec },
        Spec { size: [2500, 2100], values: 0, ..spec },
    ] {
        let bytes = synth(spec, &mut rng);
        let (_, data) = in_bands(&Frame::parse(&bytes).unwrap(), &bytes, 8, 0xFF).expect("a sound file");
        assert!(data == reference(&bytes).unwrap().data, "{spec:?} differs from image");
    }
}

/// Damage anywhere in a scan: several threads give up exactly where one does, and else give the same pixels.
#[cfg(target_arch = "x86_64")]
#[test]
fn several_threads_treat_damage_as_one_does() {
    if !scan::supported() {
        return;
    }
    let mut rng = Rng::new(29);
    let (mut same, mut given_up) = (0, 0);
    for spec in long_specs().filter(|s| s.size[0] < 300) {
        let clean = synth_with(spec, &mut rng, true);
        let scan = Frame::parse(&clean).unwrap().scan;
        for round in 0..12 {
            let mut bytes = clean.clone();
            let at = scan.start + rng.below(scan.len() - 200);
            match round % 3 {
                0 => bytes[at] ^= 1 << rng.below(8),
                1 => bytes[at..at + 100].fill(0),
                _ => drop(bytes.drain(at..at + 1 + rng.below(150))),
            }
            let Some(frame) = Frame::parse(&bytes) else { continue };
            let one = frame.decode(&bytes).map(|img| img.data);
            let many = in_bands(&frame, &bytes, 8, 0xFF).map(|(_, data)| data);
            assert!(one == many, "{spec:?} round {round}: one thread and several differ");
            *if one.is_some() { &mut same } else { &mut given_up } += 1;
        }
    }
    assert!(same > 5 && given_up > 5, "{same} decoded, {given_up} given up");
}

/// Checks that decoding `region` of `bytes` with `notes` about image 0 does what it does without them.
#[cfg(target_arch = "x86_64")]
#[track_caller]
fn assert_same_with_notes(
    notes: &RowStarts,
    frame: &Frame,
    bytes: &[u8],
    region: [u32; 4],
    spec: &Spec,
) -> bool {
    let want = frame.decode_region(bytes, region, None);
    let got = notes.decode(0, bytes, |rows| frame.decode_region(bytes, region, Some(rows)));
    assert_eq!(got.is_some(), want.is_some(), "{spec:?} region {region:?}");
    if let (Some(got), Some(want)) = (&got, &want) {
        assert_region(got, want, region, spec);
    }
    want.is_some()
}

#[test]
#[cfg(target_arch = "x86_64")]
fn known_rows_change_no_pixel() {
    if !scan::supported() {
        return;
    }
    let mut rng = Rng::new(29);
    let specs = specs().chain([0x00, 0x11, 0x21, 0x22].map(|luma| Spec {
        size: [203, 197],
        luma,
        restart: 0,
        step: 12,
        values: 9,
        ac_bits: 6,
    }));
    for spec in specs.filter(|spec| spec.restart == 0) {
        let bytes = synth(spec, &mut rng);
        let frame = Frame::parse(&bytes).unwrap();
        let (notes, size) = (RowStarts::new(1), [frame.width, frame.height]);
        let mcu_rows = frame.height.div_ceil(if spec.luma == 0x22 { 16 } else { 8 }) as usize;
        let mut noted = 0;
        for _ in 0..12 {
            let region = any_region(&mut rng, size);
            assert!(assert_same_with_notes(&notes, &frame, &bytes, region, &spec));
            assert!(notes.rows(0) >= noted, "{spec:?} forgot rows");
            noted = notes.rows(0);
        }
        assert!(assert_same_with_notes(&notes, &frame, &bytes, [0, 0, size[0], size[1]], &spec));
        assert_eq!(notes.rows(0), mcu_rows - 1, "{spec:?}");
        let corner = [size[0] - 1, size[1] - 1, size[0], size[1]];
        assert!(assert_same_with_notes(&notes, &frame, &bytes, corner, &spec));
    }
}

/// Corrupt data is found with notes where it is found without them, and a file that changes is not read with the notes
/// of the old one.
#[test]
#[cfg(target_arch = "x86_64")]
fn known_rows_hide_no_damage_and_no_change() {
    if !scan::supported() {
        return;
    }
    let mut rng = Rng::new(31);
    let (mut decoded, mut given_up) = (0, 0);
    for luma in [0x00, 0x11, 0x21, 0x22] {
        let spec = Spec { size: [130, 150], luma, restart: 0, step: 9, values: 12, ac_bits: 6 };
        let clean = synth(spec, &mut rng);
        let scan = Frame::parse(&clean).unwrap().scan;
        // One slot for all of them, as if the file changed between two epochs.
        let notes = RowStarts::new(1);
        for round in 0..60 {
            let mut bytes = clean.clone();
            if round % 4 > 0 {
                let at = scan.start + rng.below(scan.len());
                bytes[at] = rng.below(255) as u8;
            }
            let Some(frame) = Frame::parse(&bytes) else { continue };
            for _ in 0..5 {
                let region = any_region(&mut rng, [frame.width, frame.height]);
                match assert_same_with_notes(&notes, &frame, &bytes, region, &spec) {
                    true => decoded += 1,
                    false => given_up += 1,
                }
            }
        }
    }
    assert!(decoded > 300 && given_up > 30, "{decoded} decoded, {given_up} given up");
}

#[test]
#[cfg(target_arch = "x86_64")]
fn notes_stay_within_their_limit() {
    if !scan::supported() {
        return;
    }
    let mut rng = Rng::new(37);
    let spec = Spec { size: [16, 800], luma: 0x11, restart: 0, step: 9, values: 2, ac_bits: 4 };
    let bytes = synth(spec, &mut rng);
    let frame = Frame::parse(&bytes).unwrap();
    // Each image has 99 rows after the first, in 10 bytes each: two fit, and the third only in part.
    let notes = RowStarts::with_limit(4, 3000);
    let note = |image: usize, rows: u32| {
        let region = [0, 0, 16, rows * 8];
        let whole = notes.decode(image, &bytes, |rows| frame.decode_region(&bytes, region, Some(rows)));
        assert_region(&whole.unwrap(), &reference(&bytes).unwrap(), region, &spec);
        notes.rows(image)
    };
    assert_eq!([note(0, 50), note(0, 100), note(1, 100)], [49, 99, 99]);
    assert_eq!([note(2, 100), note(2, 40), note(2, 100), note(3, 100)], [0, 39, 39, 0]);
}

/// The limit holds for the list of images too, however long the dataset is.
#[test]
fn notes_of_many_images_stay_within_their_limit() {
    let note = |notes: &RowStarts, image: usize| {
        let bytes = image.to_le_bytes();
        let done = notes.decode(image, &bytes, |rows| {
            (1..30).for_each(|row| rows.note(row, rows::Start { bit: row * 1000, pred: [0; 3] }));
            Some(image)
        });
        assert_eq!(done, Some(image));
        notes.rows(image)
    };
    // An image takes about 400 bytes here. The list has no more places than the limit could fill.
    for (images, limit, least) in
        [(4000, 354_000, 700), (1_000_000, 20_000, 40), (4096, 200, 0), (4096, 0, 0), (10, 1 << 20, 10)]
    {
        let notes = RowStarts::with_limit(images, limit);
        assert_eq!(notes.held(), 0, "nothing before the first JPEG");
        let noted = (0..images.min(4000)).filter(|&image| note(&notes, image) == 29).count();
        assert!(noted >= least, "{images} images in {limit} bytes: only {noted} noted");
        assert!(notes.held() <= limit, "{images} images hold {} of {limit} bytes", notes.held());
        assert_eq!(note(&notes, images - 1), if least == images { 29 } else { 0 });
    }
}
