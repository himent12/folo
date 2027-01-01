//! Entropy decoding: the unstuffed bit stream, Huffman lookup tables, and blocks that are read or only stepped over.

/// Bits of the lookup tables. Codes that do not fit in them (rare by construction) take a canonical search.
const LOOK: u32 = 11;

/// Symbols read between two refills: `LOOK` bits each at most, as any longer one refills by itself.
const PER_REFILL: usize = 4;

/// Mark of an entry whose value has 8 bits or more.
const LARGE: u32 = 1 << 7;

/// Advance of an end-of-block entry: past every coefficient, so one comparison ends the block.
const END: u32 = 128;

/// Position of zigzag coefficient `k` in a [`Block`], whose rows are stored in the order 0 4 1 5 2 6 3 7: each
/// 256-bit load then holds the pair of rows the IDCT wants.
const POSITION: [u8; 64] = {
    let zigzag: [u8; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,
        6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38,
        31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    let mut out = [0u8; 64];
    let mut k = 0;
    while k < 64 {
        let (row, col) = (zigzag[k] / 8, zigzag[k] % 8);
        out[k] = (2 * (row % 4) + row / 4) * 8 + col;
        k += 1;
    }
    out
};

/// One block's coefficients (or quantisation steps), rows in the order 0 4 1 5 2 6 3 7.
#[repr(align(32))]
#[derive(Clone)]
pub(super) struct Block(pub [i16; 64]);

impl Block {
    /// Puts a table's 64 zigzag bytes in block order.
    pub(super) fn from_zigzag(steps: &[u8]) -> Self {
        let mut out = Block([0; 64]);
        for (&step, &at) in steps.iter().zip(&POSITION) {
            out.0[usize::from(at)] = i16::from(step);
        }
        out
    }
}

/// What [`Bits::block`] read.
#[derive(Clone, Copy)]
pub(super) struct Read {
    /// Zigzag coefficients covered, 1 for a block with only a DC value.
    pub len: usize,
    /// Whether some AC value needs 8 bits or more.
    pub large: bool,
}

/// Lookup tables of one Huffman code.
///
/// An *entry* describes a symbol together with its value: `bits | LARGE | advance << 8 | value << 16`. The bits are
/// those of code and value, the advance is the zero run before the coefficient or [`END`].
pub(super) struct Table {
    /// By the next [`LOOK`] bits: the entry of the first symbol, 0 when they do not hold its code and value.
    look: [u32; 1 << LOOK],
    /// By the next [`LOOK`] bits: the first `symbol | code bits << 8`, 0 when the code is longer.
    code: [u16; 1 << LOOK],
    /// By the next [`LOOK`] bits, for AC codes: every symbol whose code they hold at once, as
    /// `bits | advance << 8 | end of block << 16`, 0 when there is none.
    skip: [u32; 1 << LOOK],
    /// For codes of `len` bits: the end (exclusive) of their range left-aligned in 16 bits, 0 when there are none.
    end: [u32; 17],
    /// For codes of `len` bits: index of their first symbol minus their first code.
    offset: [i32; 17],
    symbols: [u8; 256],
    /// Most value bits of any symbol.
    pub value_bits: u32,
}

impl Table {
    pub(super) fn new() -> Self {
        Table {
            look: [0; 1 << LOOK],
            code: [0; 1 << LOOK],
            skip: [0; 1 << LOOK],
            end: [0; 17],
            offset: [0; 17],
            symbols: [0; 256],
            value_bits: 0,
        }
    }

    /// Fills a new table from the 16 code counts and the symbols that follow them, which `Frame::parse` checked.
    pub(super) fn fill(&mut self, dht: &[u8], dc: bool) {
        let (counts, symbols) = dht.split_at(16);
        let (mut code, mut index) = (0usize, 0usize);
        for len in 1..=16u32 {
            let n = usize::from(counts[len as usize - 1]);
            self.offset[len as usize] = index as i32 - code as i32;
            for &symbol in &symbols[index..index + n] {
                self.symbols[index] = symbol;
                self.value_bits = self.value_bits.max(u32::from(symbol & 15));
                if len <= LOOK {
                    self.fill_symbol(code << (LOOK - len), len, symbol, dc);
                }
                (code, index) = (code + 1, index + 1);
            }
            self.end[len as usize] = if n > 0 { (code as u32) << (16 - len) } else { 0 };
            code <<= 1;
        }
    }

    /// Fills the windows from `first` on that start with a code of `len` bits.
    fn fill_symbol(&mut self, first: usize, len: u32, symbol: u8, dc: bool) {
        let windows = first..first + (1 << (LOOK - len));
        self.code[windows.clone()].fill(u16::from(symbol) | (len as u16) << 8);
        let bits = u32::from(symbol & 15);
        if len + bits > LOOK || bits >= 8 {
            return;
        }
        let (advance, span) = (advance(symbol, dc), 1usize << (LOOK - len - bits));
        for (v, windows) in self.look[windows].chunks_exact_mut(span).enumerate() {
            windows.fill(entry(len + bits, advance, extend(v as i32, bits)));
        }
    }

    /// Fills the table [`Bits::skip`] uses, of an AC code.
    pub(super) fn fill_skip(&mut self) {
        for window in 0..1usize << LOOK {
            let (mut used, mut zeros, mut end) = (0u32, 0u32, 0u32);
            while used < LOOK {
                let code = self.code[(window << used) & ((1 << LOOK) - 1)];
                let (symbol, len) = (code as u8, u32::from(code >> 8));
                // The value's bits may reach past the window, as nothing reads them.
                if code == 0 || len > LOOK - used {
                    break;
                }
                used += len + u32::from(symbol & 15);
                match advance(symbol, false) {
                    END => {
                        end = 1;
                        break;
                    }
                    run => zeros += run + 1,
                }
            }
            self.skip[window] = used | zeros << 8 | end << 16;
        }
    }

    /// The entry of the symbol at the top of `buf` when `look` has none, or `None` when no code matches.
    #[inline(never)]
    fn slow(&self, buf: u64, dc: bool) -> Option<u32> {
        let (symbol, len) = match self.code[(buf >> (64 - LOOK)) as usize] {
            0 => {
                let next = (buf >> 48) as u32;
                let len = (LOOK + 1..=16).find(|&len| next < self.end[len as usize])?;
                let index = (next >> (16 - len)) as i32 + self.offset[len as usize];
                (*self.symbols.get(usize::try_from(index).ok()?)?, len)
            }
            code => (code as u8, u32::from(code >> 8)),
        };
        let bits = u32::from(symbol & 15);
        let value = extend((buf << len >> 1 >> (63 - bits)) as i32, bits);
        Some(entry(len + bits, advance(symbol, dc), value) | if bits >= 8 { LARGE } else { 0 })
    }
}

#[inline(always)]
fn entry(bits: u32, advance: u32, value: i32) -> u32 {
    bits | advance << 8 | (value as u32) << 16
}

/// Coefficients passed over before a symbol's own. Without a value an AC symbol is a run of 16 zeros (its last one
/// counts as the coefficient) or else ends the block.
#[inline(always)]
fn advance(symbol: u8, dc: bool) -> u32 {
    match (symbol >> 4, symbol & 15) {
        _ if dc => 0,
        (0..=14, 0) => END,
        (run, _) => u32::from(run),
    }
}

/// The number that `bits` value bits `v` stand for: negative ones start with a 0.
#[inline(always)]
fn extend(v: i32, bits: u32) -> i32 {
    if bits > 0 && v >> (bits - 1) == 0 { v + 1 - (1 << bits) } else { v }
}

/// Entropy-coded data without its stuffed zero bytes and markers.
pub(super) struct Stream {
    data: Vec<u8>,
    /// End of each restart interval in `data`.
    pub ends: Vec<usize>,
}

/// Readable bytes after the last interval, so that a refill never needs a shorter load.
const PADDING: usize = 8;

impl Stream {
    /// Copies the scan `src`, which holds no `FF` except before a stuffed `00` or a restart marker.
    pub(super) fn new(src: &[u8]) -> Self {
        // The copy moves whole blocks, so up to 31 bytes past the last one are written.
        let mut data = crate::buffers::scratch(src.len() + 32 + PADDING);
        let mut ends = Vec::new();
        let (mut from, mut to) = (0usize, 0usize);
        while let Some(block) = src.get(from..from + 32) {
            data[to..to + 32].copy_from_slice(block);
            let mask = ff_mask(block.try_into().expect("32 bytes"));
            if mask == 0 {
                (from, to) = (from + 32, to + 32);
                continue;
            }
            let at = mask.trailing_zeros() as usize;
            (from, to) = Self::pass_ff(src, from + at, to + at, &mut ends);
        }
        while from < src.len() {
            data[to] = src[from];
            if src[from] == 0xFF {
                (from, to) = Self::pass_ff(src, from, to, &mut ends);
            } else {
                (from, to) = (from + 1, to + 1);
            }
        }
        ends.push(to);
        data[to..to + PADDING].fill(0);
        Stream { data, ends }
    }

    /// Steps over the `FF` at `from`, already copied to `to`: kept when stuffed, dropped with a restart marker.
    #[inline(always)]
    fn pass_ff(src: &[u8], from: usize, to: usize, ends: &mut Vec<usize>) -> (usize, usize) {
        if src.get(from + 1).is_some_and(|&b| b != 0) {
            ends.push(to);
            (from + 2, to)
        } else {
            (from + 2, to + 1)
        }
    }

    pub(super) fn recycle(self) {
        crate::buffers::recycle(self.data);
    }
}

/// Bit `i` set when `block[i]` is `0xFF`.
#[inline(always)]
fn ff_mask(block: &[u8; 32]) -> u32 {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is part of x86_64, and both unaligned loads stay inside `block`.
    unsafe {
        let ones = _mm_set1_epi8(-1);
        let half = |at: usize| {
            let v = _mm_loadu_si128(block.as_ptr().add(at).cast());
            _mm_movemask_epi8(_mm_cmpeq_epi8(v, ones)) as u32
        };
        half(0) | half(16) << 16
    }
}

/// Reads one restart interval of a [`Stream`], most significant bit first.
///
/// `buf` holds the next bits at its top, `held` of them certain. Reading past the interval yields other bits instead
/// of failing; [`Bits::overrun`] tells, and the caller checks it before it uses what was read.
pub(super) struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    end: usize,
    buf: u64,
    held: u32,
}

impl<'a> Bits<'a> {
    /// The interval `[start, end)` of `stream`.
    pub(super) fn new(stream: &'a Stream, start: usize, end: usize) -> Self {
        Bits { data: &stream.data, at: start, end, buf: 0, held: 0 }
    }

    /// The rest of the interval that ends at byte `end` of `stream`, from its bit `bit` on.
    pub(super) fn at_bit(stream: &'a Stream, bit: usize, end: usize) -> Self {
        let mut bits = Bits::new(stream, bit / 8, end);
        bits.refill();
        bits.consume((bit % 8) as u32);
        bits
    }

    /// Bits of the stream before the next one.
    #[inline(always)]
    pub(super) fn bit(&self) -> usize {
        self.at * 8 - self.held as usize
    }

    /// Whether more bits were consumed than the interval holds.
    #[inline(always)]
    pub(super) fn overrun(&self) -> bool {
        self.bit() > self.end * 8
    }

    /// Fills `buf` up to at least 56 bits.
    #[inline(always)]
    fn refill(&mut self) {
        // The last interval is followed by `PADDING` bytes, so the clamp only acts after an overrun.
        let at = self.at.min(self.data.len() - PADDING);
        let word: [u8; 8] = self.data[at..at + 8].try_into().expect("8 bytes");
        self.buf |= u64::from_be_bytes(word) >> self.held;
        self.at += ((63 - self.held) >> 3) as usize;
        self.held |= 56;
    }

    #[inline(always)]
    fn consume(&mut self, bits: u32) {
        self.buf <<= bits;
        self.held -= bits;
    }

    /// Reads the next symbol and returns its entry, or `None` when no code matches.
    #[inline(always)]
    fn symbol(&mut self, table: &Table, dc: bool) -> Option<u32> {
        let e = table.look[(self.buf >> (64 - LOOK)) as usize];
        if e == 0 {
            // Up to 31 bits.
            self.refill();
            let e = table.slow(self.buf, dc)?;
            self.consume(e & 63);
            self.refill();
            return Some(e);
        }
        self.consume(e & 63);
        Some(e)
    }

    /// Reads the DC difference that starts a block.
    #[inline(always)]
    fn dc(&mut self, table: &Table, pred: &mut i32) -> Option<()> {
        self.refill();
        let e = self.symbol(table, true)?;
        *pred = pred.wrapping_add(e as i32 >> 16);
        self.refill();
        Some(())
    }

    /// Reads a block's AC values into the zeroed `out` and its DC value into `pred`, or `None` when the data is corrupt.
    #[inline(never)]
    #[target_feature(enable = "bmi1,bmi2,lzcnt")]
    pub(super) fn block(&mut self, dc: &Table, ac: &Table, out: &mut Block, pred: &mut i32) -> Option<Read> {
        self.dc(dc, pred)?;
        let (mut k, mut seen) = (1usize, 0u32);
        loop {
            for _ in 0..PER_REFILL {
                let e = self.symbol(ac, false)?;
                k += (e >> 8 & 255) as usize;
                if k > 63 {
                    // Anything but an end of block ran past the last coefficient.
                    let len = k.checked_sub(END as usize)?;
                    return Some(Read { len, large: seen & LARGE != 0 });
                }
                // A run of 16 zeros writes its last one here.
                out.0[usize::from(POSITION[k]) & 63] = (e >> 16) as i16;
                seen |= e;
                k += 1;
                if k > 63 {
                    return Some(Read { len: 64, large: seen & LARGE != 0 });
                }
            }
            self.refill();
        }
    }

    /// Steps over a block, keeping only its DC value, or `None` when the data is corrupt.
    #[inline(never)]
    #[target_feature(enable = "bmi1,bmi2,lzcnt")]
    pub(super) fn skip(&mut self, dc: &Table, ac: &Table, pred: &mut i32) -> Option<()> {
        self.dc(dc, pred)?;
        let mut k = 1usize;
        loop {
            // The last value of a `skip` entry reaches past its window: up to 26 bits.
            for _ in 0..2 {
                let several = ac.skip[(self.buf >> (64 - LOOK)) as usize];
                let (next, end) = (k + (several >> 8 & 255) as usize, several >> 16 != 0);
                if several != 0 && next + usize::from(end) <= 64 {
                    self.consume(several & 63);
                    k = next;
                    if end || k == 64 {
                        return Some(());
                    }
                    continue;
                }
                // The block may end inside the window (its 64th value needs no end mark): one symbol at a time.
                k += (self.symbol(ac, false)? >> 8 & 255) as usize;
                if k > 63 {
                    return (k >= END as usize).then_some(());
                }
                k += 1;
                if k > 63 {
                    return Some(());
                }
            }
            self.refill();
        }
    }
}
