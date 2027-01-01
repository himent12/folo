//! Where the MCU rows of a dataset's photos start, kept from one epoch to the next.
//!
//! A bit stream has no index: to show the lower right part of a photo, a decoder steps over all blocks before it, only to
//! learn where the next one starts and which DC values it builds on. Both are the same in every epoch. So the first
//! decode of a photo notes them for each MCU row it passes, and later ones jump over the rows above their region and over
//! what lies right of it.
//!
//! **The pixels and the failures stay the same.** Only rows of a decode that succeeded are noted, so a jump never passes
//! over corrupt data, and the notes are tied to the file's content: a file that has changed since is read as a new one.
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Most memory to keep for the rows of one dataset, with the list of its images: enough for about 380,000 photos of
/// 640 x 480 pixels at 4:4:4, or 660,000 at 4:2:0. What a worker holds only while it decodes is not counted.
const MAX_BYTES: usize = 256 << 20;

/// Where an MCU starts and the DC values before it: all that decoding depends on from there, without restart markers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Start<const N: usize> {
    /// Bits of the unstuffed scan before it.
    pub bit: usize,
    pub pred: [i32; N],
}

impl<const N: usize> Start<N> {
    /// The image's first MCU.
    pub const FIRST: Self = Start { bit: 0, pred: [0; N] };
}

/// A [`Start`] in 10 bytes: the bit in two halves, and the DC values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Row([u16; 5]);

impl Row {
    /// `None` when a number does not fit, which takes a stream of 512 MiB or DC values no encoder writes.
    fn new<const N: usize>(start: Start<N>) -> Option<Self> {
        let bit = u32::try_from(start.bit).ok()?;
        let mut row = [(bit >> 16) as u16, bit as u16, 0, 0, 0];
        for (to, &dc) in row[2..].iter_mut().zip(&start.pred) {
            *to = i16::try_from(dc).ok()? as u16;
        }
        Some(Row(row))
    }

    fn start<const N: usize>(self) -> Start<N> {
        let [high, low, dc @ ..] = self.0;
        Start {
            bit: usize::from(high) << 16 | usize::from(low),
            pred: std::array::from_fn(|k| i32::from(dc[k] as i16)),
        }
    }
}

/// The starts of an image's MCU rows 1, 2, ... as far as they are known.
pub(super) struct Rows<'a> {
    /// Noted by earlier decodes.
    known: &'a [Row],
    /// The ones after them, noted by this decode.
    new: Vec<Row>,
}

impl Rows<'_> {
    /// The last row whose start earlier decodes noted.
    pub(super) fn last_known(&self) -> usize {
        self.known.len()
    }

    /// The last one of them up to `row`, and its start.
    pub(super) fn nearest<const N: usize>(&self, row: usize) -> (usize, Start<N>) {
        let row = row.min(self.last_known());
        (row, self.start(row).unwrap_or(Start::FIRST))
    }

    /// The start of row `row` > 0, when an earlier decode noted it.
    pub(super) fn start<const N: usize>(&self, row: usize) -> Option<Start<N>> {
        self.known.get(row.checked_sub(1)?).map(|known| known.start())
    }

    /// Notes the start of row `row`, if it is the first unknown one.
    pub(super) fn note<const N: usize>(&mut self, row: usize, start: Start<N>) {
        if row == self.known.len() + self.new.len() + 1 {
            self.new.extend(Row::new(start));
        }
    }
}

/// What is known about one file.
struct Known {
    /// Hash of the file's bytes.
    content: u128,
    rows: Box<[Row]>,
}

impl Known {
    /// Memory for an image with `rows` rows: the two pieces, 16 bytes of counters in the [`Arc`], and up to 48 that
    /// allocators add.
    const fn bytes(rows: usize) -> usize {
        size_of::<Known>() + rows * size_of::<Row>() + 64
    }
}

/// The place for what is known about one image.
type Slot = Mutex<Option<Arc<Known>>>;

/// The rows noted for the images of a dataset.
pub(crate) struct RowStarts {
    /// One for each of the first `count` images. They are made for the first JPEG, so other datasets take no memory.
    slots: OnceLock<Box<[Slot]>>,
    count: usize,
    /// Bytes that may still be taken, after the slots.
    left: Mutex<usize>,
}

impl RowStarts {
    /// For a dataset of `images` images.
    pub(crate) fn new(images: usize) -> Self {
        Self::with_limit(images, MAX_BYTES)
    }

    /// Keeps at most `bytes`. That never holds rows for more than `count` images, so later ones get no slot.
    pub(super) fn with_limit(images: usize, bytes: usize) -> Self {
        let count = images.min(bytes / (size_of::<Slot>() + Known::bytes(1)));
        RowStarts { slots: OnceLock::new(), count, left: Mutex::new(bytes - count * size_of::<Slot>()) }
    }

    /// Calls `decode` with the rows known of image `index`, whose file holds `bytes`, and keeps those it notes when it
    /// succeeds.
    pub(super) fn decode<T>(
        &self,
        index: usize,
        bytes: &[u8],
        decode: impl FnOnce(&mut Rows) -> Option<T>,
    ) -> Option<T> {
        let slots = self.slots.get_or_init(|| (0..self.count).map(|_| Mutex::new(None)).collect());
        let Some(image) = slots.get(index) else {
            return decode(&mut Rows { known: &[], new: Vec::new() });
        };
        // Workers may decode the same image at once, so nothing is locked while they do.
        let held = image.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let content = crate::audit::hash128(bytes);
        let known = held.as_ref().filter(|known| known.content == content);
        let mut rows = Rows { known: known.map_or(&[], |known| &known.rows), new: Vec::new() };
        let done = decode(&mut rows)?;
        if !rows.new.is_empty() {
            self.keep(image, Known { content, rows: [rows.known, &rows.new].concat().into() });
        }
        Some(done)
    }

    /// Stores `new` when it says more than what is there, and while there is room.
    fn keep(&self, image: &Slot, new: Known) {
        let size = |known: &Known| Known::bytes(known.rows.len());
        let mut held = image.lock().unwrap_or_else(PoisonError::into_inner);
        let old = held.as_deref();
        if old.is_some_and(|old| old.content == new.content && old.rows.len() >= new.rows.len()) {
            return;
        }
        let mut left = self.left.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(rest) = (*left + old.map_or(0, size)).checked_sub(size(&new)) {
            (*left, *held) = (rest, Some(Arc::new(new)));
        }
    }

    #[cfg(test)]
    pub(super) fn rows(&self, index: usize) -> usize {
        let slot = self.slots.get().and_then(|slots| slots.get(index));
        slot.map_or(0, |slot| slot.lock().unwrap().as_ref().map_or(0, |known| known.rows.len()))
    }

    /// Bytes of the slots and of what they hold, without what the allocator adds.
    #[cfg(test)]
    pub(super) fn held(&self) -> usize {
        let slots = self.slots.get().map_or(&[][..], |slots| slots);
        let known = |slot: &Slot| slot.lock().unwrap().as_ref().map(|known| size_of_val(&*known.rows));
        let images = slots.iter().filter_map(known).map(|rows| rows + size_of::<Known>() + 16);
        size_of_val(slots) + images.sum::<usize>()
    }
}
