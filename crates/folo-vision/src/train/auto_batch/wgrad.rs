//! Split-K convolution weight-gradient scratch-buffer estimator for [`super::auto_batch_plan`].

const MAX_PARTIAL_ELEMS: usize = 16 << 20;
const MAX_DEPTHWISE_TAPS: usize = 49;

type Tile = (usize, usize, usize, usize);

#[derive(Clone, Copy, Debug)]
pub(super) struct ConvWgradShape {
    pub(super) cin: usize,
    pub(super) cout: usize,
    pub(super) k: usize,
    pub(super) groups: usize,
    pub(super) oh: usize,
    pub(super) ow: usize,
}

#[inline]
fn mul3(a: u64, b: u64, c: u64) -> u64 {
    a.saturating_mul(b).saturating_mul(c)
}

pub(super) fn max_wgrad_scratch_bytes(convs: &[ConvWgradShape], batch: usize, amp: bool) -> u64 {
    convs.iter().map(|&c| conv_wgrad_scratch_bytes(c, batch, amp)).max().unwrap_or(0)
}

fn slabs_bytes(slabs: usize, wn: usize) -> u64 {
    if slabs > 1 { mul3(slabs as u64, wn as u64, 4) } else { 0 }
}

fn conv_wgrad_scratch_bytes(c: ConvWgradShape, batch: usize, amp: bool) -> u64 {
    if batch == 0 || c.groups == 0 {
        return 0;
    }
    let (cin_g, cout_g, khkw) = (c.cin / c.groups, c.cout / c.groups, c.k.saturating_mul(c.k));
    let (wn, ohow) = (c.cout.saturating_mul(cin_g).saturating_mul(khkw), c.oh.saturating_mul(c.ow));
    let np = batch.saturating_mul(ohow);
    if wn == 0 || np == 0 {
        return 0;
    }
    if c.groups == c.cin && c.cin == c.cout && khkw <= MAX_DEPTHWISE_TAPS {
        let np_u = if c.ow.is_multiple_of(4) { np / 4 } else { np };
        if np_u == 0 {
            return 0;
        }
        let ch = 1024usize
            .div_ceil(c.cout.max(1))
            .clamp(1, np.div_ceil(4096))
            .min(MAX_PARTIAL_ELEMS / wn)
            .min(np_u)
            .max(1);
        return slabs_bytes(np_u.div_ceil(np_u.div_ceil(ch)), wn);
    }
    let ncols = cin_g.saturating_mul(khkw);
    let plan_sp = |groups: usize, tiles: usize, bk: usize, threads: usize, min_k: usize| {
        let target = (512 * 256 / threads).min(1024);
        let max_sp = ohow
            .div_ceil(min_k * bk)
            .min((MAX_PARTIAL_ELEMS / batch.saturating_mul(wn).max(1)).max(1))
            .min(65_535 / batch.saturating_mul(groups).max(1))
            .max(1);
        let want = target.div_ceil(tiles.saturating_mul(batch).max(1)).min(max_sp).max(1);
        if want <= 1 { 1 } else { ohow.div_ceil(ohow.div_ceil(want).next_multiple_of(bk)) }
    };
    let eval_gemm = |pw: Tile, (bm, bn, bk, threads): Tile| {
        if c.k == 1
            && c.groups == 1
            && ohow >= pw.2
            && batch <= 65_535
            && batch.saturating_mul(wn) <= MAX_PARTIAL_ELEMS
        {
            let tiles = cout_g.div_ceil(pw.0).saturating_mul(cin_g.div_ceil(pw.1));
            return slabs_bytes(batch.saturating_mul(plan_sp(1, tiles, pw.2, pw.3, 8)), wn);
        }
        let tiles = cout_g.div_ceil(bm).saturating_mul(ncols.div_ceil(bn)).saturating_mul(c.groups);
        let want = (512 * 256 / threads)
            .min(1024)
            .div_ceil(tiles.max(1))
            .min(np.div_ceil(16 * bk))
            .min(MAX_PARTIAL_ELEMS / wn)
            .min(65_535 / c.groups)
            .max(1);
        let per_img = ohow >= bk
            && batch.saturating_mul(c.groups) <= 65_535
            && batch.saturating_mul(wn) <= MAX_PARTIAL_ELEMS
            && want >= batch;
        slabs_bytes(
            if per_img { batch.saturating_mul(plan_sp(c.groups, tiles, bk, threads, 16)) } else { want },
            wn,
        )
    };
    let reg = eval_gemm(pick_pw_tile(cout_g, cin_g), pick_wg_tile(cout_g, ncols));
    if !amp { reg } else { reg.max(eval_gemm(pick_coop_tile(cout_g, cin_g), pick_coop_tile(cout_g, ncols))) }
}

fn pick_coop_tile(m: usize, n: usize) -> Tile {
    const W: usize = 65_535;
    match (m, n) {
        _ if m.div_ceil(64) > W => (128, 128, 32, 256),
        (0..=16, 0..=32) => (16, 32, 32, 64),
        (0..=16, _) if n.div_ceil(64) <= W => (16, 64, 32, 128),
        (0..=16, _) => (16, 256, 32, 256),
        _ if (n <= 32 || (m <= 32 && n <= 64)) && m.div_ceil(32) <= W && n.div_ceil(32) <= W => {
            (32, 32, 32, 128)
        }
        (0..=32, 0..=192) if n.div_ceil(64) <= W => (32, 64, 32, 128),
        (0..=32, _) => (32, 128, 32, 128),
        _ if n >= 128 || n.div_ceil(64) > W => (64, 128, 32, 256),
        _ => (64, 64, 32, 128),
    }
}

fn pick_pw_tile(m: usize, n: usize) -> Tile {
    match (m, n) {
        (0..=32, 0..=32) => (32, 32, 16, 64),
        (0..=32, 33..=64) => (32, 64, 16, 128),
        (33..=64, 0..=32) => (64, 32, 16, 128),
        _ => pick_wg_tile(m, n),
    }
}

fn pick_wg_tile(m: usize, n: usize) -> Tile {
    match m {
        0..=16 if n <= 32 => (16, 32, 32, 32),
        _ if n < 128 => (64, 64, 16, 256),
        0..=32 => (32, 128, 32, 256),
        _ if m.div_ceil(128) * 128 * 4 <= m * 5 => (128, 128, 8, 256),
        _ => (64, 128, 16, 256),
    }
}
