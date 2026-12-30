//! JPEG headers: which files the fast decoder takes, and the marker check that makes deferring them safe.

use crate::image::{JpegStep, exif_from_app1, next_jpeg_marker};
use std::ops::Range;

/// Largest decoded size taken here, the allocation limit `image` applies by default.
const MAX_RGB_BYTES: u64 = 512 << 20;

/// Chroma layout of a [`Frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sampling {
    Grey,
    S444,
    S422,
    S420,
}

/// One colour component's tables.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Component {
    pub quant: usize,
    pub dc: usize,
    pub ac: usize,
}

/// The headers of a baseline JPEG that `image` decodes without an error, whatever its entropy-coded data holds.
#[derive(Clone, Debug)]
pub(crate) struct Frame {
    /// Width as stored, before EXIF orientation.
    pub width: u32,
    /// Height as stored, before EXIF orientation.
    pub height: u32,
    /// EXIF orientation, 1 when absent.
    pub orientation: u8,
    pub(super) sampling: Sampling,
    pub(super) comps: [Component; 3],
    /// Offsets of the 64 zigzag bytes of each quantisation table.
    pub(super) quant: [Option<usize>; 4],
    /// Offsets of the 16 code counts (the symbols follow) of the `[DC, AC]` Huffman tables.
    pub(super) huffman: [[Option<usize>; 4]; 2],
    /// MCUs between restart markers, 0 for none.
    pub(super) restart: usize,
    /// The entropy-coded bytes, up to the end-of-image marker.
    pub(super) scan: Range<usize>,
}

impl Frame {
    /// Reads the headers of `bytes`, or `None` for any file this decoder leaves to `image`.
    pub(crate) fn parse(bytes: &[u8]) -> Option<Frame> {
        if !bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            return None;
        }
        let mut frame = Frame {
            width: 0,
            height: 0,
            orientation: 1,
            sampling: Sampling::Grey,
            comps: [Component::default(); 3],
            quant: [None; 4],
            huffman: [[None; 4]; 2],
            restart: 0,
            scan: 0..0,
        };
        let (mut i, mut ids, mut orientation, mut adobe): (_, Option<&[u8]>, _, _) = (2, None, None, false);
        let scan_header = loop {
            match next_jpeg_marker(bytes, &mut i) {
                JpegStep::Segment(marker, seg) => {
                    // Wrong for a segment cut off by the end of the file, which the next step then rejects.
                    let at = i.checked_sub(seg.len())?;
                    match marker {
                        0xC0 | 0xC1 if ids.is_none() => ids = Some(frame.read_sof(seg)?),
                        0xC4 => frame.read_huffman(seg, at)?,
                        0xDB => frame.read_quant(seg, at)?,
                        0xDD => frame.restart = usize::from(u16::from_be_bytes(seg.try_into().ok()?)),
                        // Motion JPEG, and a length of 6, for which `zune-jpeg` reads a byte past the segment.
                        0xE0 if seg.len() == 4 || seg.starts_with(b"AVI1\0") => return None,
                        0xE1 => {
                            const EXTENDED_XMP: &[u8] = b"http://ns.adobe.com/xmp/extension/\0";
                            if seg.strip_prefix(EXTENDED_XMP).is_some_and(|rest| rest.len() < 40) {
                                return None;
                            }
                            orientation = orientation.or_else(|| exif_from_app1(seg));
                        }
                        // Adobe's marker names the colour transform; 1 is the YCbCr that is assumed without it.
                        0xEE if seg.starts_with(b"Adobe") => {
                            if seg.get(11) != Some(&1) {
                                return None;
                            }
                            adobe = true;
                        }
                        0xE0..=0xEF | 0xFE => {}
                        _ => return None,
                    }
                }
                JpegStep::Sos(end) => {
                    frame.scan.start = end;
                    break bytes.get(i + 4..end)?;
                }
                _ => return None,
            }
        };
        frame.read_sos(scan_header, ids?)?;
        if adobe && frame.sampling == Sampling::Grey {
            return None;
        }
        frame.orientation = orientation.unwrap_or(1);
        for c in &frame.comps[..frame.components()] {
            frame.quant[c.quant]?;
            frame.huffman[0][c.dc]?;
            frame.huffman[1][c.ac]?;
        }
        frame.scan.end = scan_end(bytes, frame.scan.start, frame.restart_markers())?;
        Some(frame)
    }

    /// Size `[width, height]` after EXIF orientation.
    pub(crate) fn upright_size(&self) -> [u32; 2] {
        if (5..=8).contains(&self.orientation) {
            [self.height, self.width]
        } else {
            [self.width, self.height]
        }
    }

    pub(super) fn components(&self) -> usize {
        if self.sampling == Sampling::Grey { 1 } else { 3 }
    }

    /// Restart markers of a complete scan: one between every two intervals.
    fn restart_markers(&self) -> usize {
        let (h, v) = match self.sampling {
            Sampling::Grey | Sampling::S444 => (8, 8),
            Sampling::S422 => (16, 8),
            Sampling::S420 => (16, 16),
        };
        let mcus = self.width.div_ceil(h) as usize * self.height.div_ceil(v) as usize;
        (mcus - 1).checked_div(self.restart).unwrap_or(0)
    }

    /// Reads the frame header and returns its component table (`id, sampling, quantisation table` each).
    fn read_sof<'a>(&mut self, seg: &'a [u8]) -> Option<&'a [u8]> {
        let (head, table) = seg.split_at_checked(6)?;
        let be = |a: u8, b: u8| u32::from(u16::from_be_bytes([a, b]));
        (self.height, self.width) = (be(head[1], head[2]), be(head[3], head[4]));
        let pixels = u64::from(self.width) * u64::from(self.height);
        if head[0] != 8
            || pixels == 0
            || pixels * 3 > MAX_RGB_BYTES
            || table.len() != usize::from(head[5]) * 3
        {
            return None;
        }
        self.sampling = match (table.len(), table.get(1)?, table.get(4), table.get(7)) {
            (3, 0x11, None, None) => Sampling::Grey,
            (9, 0x11, Some(0x11), Some(0x11)) => Sampling::S444,
            (9, 0x21, Some(0x11), Some(0x11)) => Sampling::S422,
            (9, 0x22, Some(0x11), Some(0x11)) => Sampling::S420,
            _ => return None,
        };
        for (c, entry) in self.comps.iter_mut().zip(table.as_chunks::<3>().0) {
            c.quant = usize::from(entry[2]);
            if c.quant > 3 {
                return None;
            }
        }
        Some(table)
    }

    /// Reads the scan header: one scan with every component in frame order.
    fn read_sos(&mut self, seg: &[u8], frame_table: &[u8]) -> Option<()> {
        let n = self.components();
        if seg.len() != 4 + 2 * n || usize::from(seg[0]) != n || seg[1 + 2 * n..] != [0, 63, 0] {
            return None;
        }
        let mut ids = [0u8; 3];
        for (k, c) in self.comps[..n].iter_mut().enumerate() {
            let (id, tables) = (seg[1 + 2 * k], seg[2 + 2 * k]);
            if id != frame_table[3 * k] || ids[..k].contains(&id) {
                return None;
            }
            ids[k] = id;
            (c.dc, c.ac) = (usize::from(tables >> 4), usize::from(tables & 15));
            if c.dc > 3 || c.ac > 3 {
                return None;
            }
        }
        // Components named R, G, B hold those colours.
        (&ids != b"RGB").then_some(())
    }

    fn read_quant(&mut self, mut seg: &[u8], mut at: usize) -> Option<()> {
        while let Some((&info, rest)) = seg.split_first() {
            // 8-bit tables only (the high nibble is the precision).
            if info > 3 || rest.len() < 64 {
                return None;
            }
            self.quant[usize::from(info)] = Some(at + 1);
            (seg, at) = (&rest[64..], at + 65);
        }
        Some(())
    }

    /// Reads the tables of a segment. All of them are checked, as `image` also rejects a file for one that no component
    /// uses or that a later table replaces.
    fn read_huffman(&mut self, mut seg: &[u8], mut at: usize) -> Option<()> {
        while !seg.is_empty() {
            let (head, rest) = seg.split_at_checked(17)?;
            let symbols: usize = head[1..].iter().map(|&n| usize::from(n)).sum();
            let (class, index) = (usize::from(head[0] >> 4), usize::from(head[0] & 15));
            if class > 1 || index > 3 || symbols > 256 || symbols > rest.len() {
                return None;
            }
            check_huffman_table(&head[1..], &rest[..symbols], class == 0)?;
            self.huffman[class][index] = Some(at + 1);
            (seg, at) = (&rest[symbols..], at + 17 + symbols);
        }
        Some(())
    }
}

/// Checks that a table's 16 code counts make a legal prefix code (and, for DC, that every symbol is a bit length).
fn check_huffman_table(counts: &[u8], symbols: &[u8], dc: bool) -> Option<()> {
    let mut code = 0u32;
    let longest = counts.iter().rposition(|&n| n > 0).map_or(0, |l| l + 1);
    let shortest = counts.iter().position(|&n| n > 0).unwrap_or(0) + 1;
    for len in shortest..=longest {
        code += u32::from(counts[len - 1]);
        // No code may be all ones, so the next code still fits in `len` bits.
        if code >= 1 << len {
            return None;
        }
        code <<= 1;
    }
    (!dc || symbols.iter().all(|&s| s <= 15)).then_some(())
}

/// Index of the first `0xFF` at or after `from`.
#[inline]
fn find_ff(bytes: &[u8], from: usize) -> Option<usize> {
    let mut at = from;
    for block in bytes.get(from..)?.as_chunks::<32>().0 {
        // No early exit inside a block, so that this compiles to vector compares.
        if block.iter().fold(false, |hit, &b| hit | (b == 0xFF)) {
            break;
        }
        at += 32;
    }
    bytes[at..].iter().position(|&b| b == 0xFF).map(|k| at + k)
}

/// End of the entropy-coded data at `from`: the offset of the end-of-image marker, when nothing but stuffed bytes and
/// at most `restarts` restart markers, numbered in order, comes before it. Any other marker could make a decoder fail,
/// and the limit bounds the memory that intervals take.
fn scan_end(bytes: &[u8], from: usize, restarts: usize) -> Option<usize> {
    let (mut at, mut seen) = (from, 0usize);
    loop {
        at = find_ff(bytes, at)?;
        match bytes.get(at + 1)? {
            0x00 => at += 2,
            marker @ 0xD0..=0xD7 if seen < restarts && usize::from(marker - 0xD0) == seen % 8 => {
                (at, seen) = (at + 2, seen + 1);
            }
            0xD9 => return Some(at),
            _ => return None,
        }
    }
}
