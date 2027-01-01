//! How a Winograd pass is cut into blocks of tiles, and how its threads share them.

use crate::cpu::gemm::NR;

/// Floats that the transformed planes of a block take in L2.
const BLOCK_FLOATS: usize = 1 << 18;

/// Whether the threads share the input and the output channels of `blocks` blocks in two passes. Otherwise each
/// block is one task.
pub(super) fn two_passes(blocks: usize, threads: usize, (c, o): (usize, usize)) -> bool {
    threads > 1 && (2 * blocks <= threads || (blocks < 2 * threads && c.saturating_mul(o) >= 8192))
}

/// Columns that the busiest thread multiplies when each block is one task and the last one holds only the rest of
/// `cols`.
fn busiest(cols: usize, width: usize, threads: usize) -> usize {
    let blocks = cols.div_ceil(width);
    let rounds = (blocks - 1) / threads;
    let last = if (blocks - 1).is_multiple_of(threads) { cols - (blocks - 1) * width } else { width };
    rounds * width + last
}

/// Tiles per block of one image for `c -> o` channels in `xi` transformed planes.
///
/// - `pair`: the GEMM kernel takes two `NR`-wide panels at once (AVX-512), and only blocks of at least two reach
///   it. Exactly two also keep the planes small and let the transforms cross row boundaries (`DenseRows`). A block
///   may take up to twice [`BLOCK_FLOATS`] for that, but no thread may get more columns than in L2-sized blocks, and
///   the fewer blocks must not turn one pass into two: on 8 threads that took 1.3 to 1.5 times as long.
/// - `narrow`: one panel keeps the planes small and gives work stealing room to balance faster and slower cores.
///   Small channel counts need several panels per worker to amortize the extra dispatches.
/// - Otherwise a block fills L2, unless the tiles then don't reach all `threads`.
pub(super) fn block_tiles(
    (tiles, threads): (usize, usize),
    (c, o): (usize, usize),
    (xi, max_mult): (usize, usize),
    (pair, narrow): (bool, bool),
) -> usize {
    let (threads, floats) = (threads.max(1), xi * (c + o));
    let min_panels = if c + o >= 96 { 1 } else { 3 };
    if narrow && c + o <= 128 && tiles >= NR * threads * min_panels {
        return NR;
    }
    let cache = (BLOCK_FLOATS / floats).max(NR) / NR * NR;
    let spread = tiles.div_ceil(threads).div_ceil(NR).max(1) * NR;
    let wide = cache.min(spread).clamp(NR, max_mult * NR);
    let (two, cols) = (2 * NR, tiles.next_multiple_of(NR));
    if pair && tiles > NR && NR * floats <= BLOCK_FLOATS {
        let passes = |width: usize| two_passes(tiles.div_ceil(width), threads, (c, o));
        let fits = if passes(two) {
            passes(wide)
        } else {
            busiest(cols, two, threads) <= busiest(cols, wide, threads)
        };
        if fits {
            return two;
        }
    }
    wide
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiles per block for `c -> o` in F(4x4) (`four`) or F(2x2).
    fn width(
        four: bool,
        channels: (usize, usize),
        tiles: usize,
        threads: usize,
        kernel: (bool, bool),
    ) -> usize {
        block_tiles((tiles, threads), channels, if four { (36, 4) } else { (16, 8) }, kernel)
    }

    #[test]
    fn blocks_hold_two_panels_where_the_kernel_takes_two() {
        let pair = (true, false);
        for threads in [1, 2, 4] {
            // Layers of folo-n and folo-s on 20x20 and 40x40 maps, then the most channels that two panels may hold.
            for (four, channels, tiles) in [
                (false, (64, 64), 100),
                (false, (32, 32), 400),
                (true, (64, 32), 100),
                (true, (128, 128), 100),
                (true, (192, 192), 25),
                (true, (227, 228), 25),
            ] {
                assert_eq!(
                    width(four, channels, tiles, threads, pair),
                    32,
                    "{channels:?} on {threads} threads"
                );
            }
            assert_eq!(width(true, (228, 228), 25, threads, pair), 16);
            assert_eq!(width(true, (192, 192), 16, threads, pair), 16);
        }
    }

    #[test]
    fn two_panels_never_give_the_busiest_thread_more_columns() {
        assert_eq!([1, 4, 5, 7].map(|t| busiest(400, 32, t)), [400, 112, 96, 64]);
        // 64 -> 64 at 20x20 on 7 threads has 7 blocks of 16 or 4 of 32, 32 -> 32 at 40x40 on 5 has 80 or 96 columns.
        assert_eq!([6, 7].map(|t| width(false, (64, 64), 100, t, (true, false))), [32, 16]);
        assert_eq!([4, 5, 6, 10].map(|t| width(false, (32, 32), 400, t, (true, false))), [32, 80, 32, 48]);
    }

    #[test]
    fn two_panels_never_turn_one_pass_into_two() {
        // 100 tiles are 7 blocks of 16 or 4 of 32, and 4 blocks are too few for 8 threads. From 14 on, 7 are too.
        assert_eq!([4, 8, 13, 14].map(|t| width(false, (64, 64), 100, t, (true, false))), [32, 16, 16, 32]);
        for (four, tiles) in [(false, 100), (false, 400), (true, 25), (true, 100), (true, 400)] {
            for (c, o) in
                [(32, 16), (32, 32), (64, 32), (64, 64), (128, 24), (128, 128), (192, 192), (256, 24)]
            {
                for threads in 1..=32 {
                    let passes = |pair| {
                        let width = width(four, (c, o), tiles, threads, (pair, false));
                        two_passes(tiles.div_ceil(width), threads, (c, o))
                    };
                    assert!(!passes(true) || passes(false), "{c} -> {o}, {tiles} tiles, {threads} threads");
                }
            }
        }
    }

    #[test]
    fn other_kernels_keep_narrow_or_cache_sized_blocks() {
        let (narrow, plain) = ((false, true), (false, false));
        assert_eq!([1, 4, 8, 16].map(|t| width(false, (64, 64), 100, t, narrow)), [16; 4]);
        // Few channels need several panels per worker.
        assert_eq!([1, 8, 16].map(|t| width(false, (32, 32), 400, t, narrow)), [16, 16, 32]);
        assert_eq!([1, 4, 16].map(|t| width(true, (64, 64), 400, t, plain)), [48, 48, 32]);
        assert_eq!([1, 4, 16].map(|t| width(false, (64, 64), 100, t, plain)), [112, 32, 16]);
    }
}
