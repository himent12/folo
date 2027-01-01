//! GEMMs whose `B` is a concatenation of row blocks in separate buffers, read in place (`CAT` in the GEMM and
//! tensor-core generators).

use std::fmt::Write as _;

use super::check_buf;
use super::gemm::{
    BatchStrides, GEMM_CAT, GemmBias, GemmDesc, TileConfig, base_spec, check_config, check_dtype, extent,
    gemm_params, grid_mn, matmul_spec,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::coop;

/// Most parts one GEMM reads in place.
pub const MAX_CAT_PARTS: usize = 4;
/// Storage bindings of the `CAT` kernels (`A`, part 0, bias, `C`, parts 1..).
pub const CAT_STORAGE_BUFFERS: u32 = 4 + MAX_CAT_PARTS as u32 - 1;
/// First uniform word of the part table.
pub(crate) const CAT_WORD: usize = 40;

/// One row block of a concatenated `B` ([`gemm_cat`]).
#[derive(Clone, Copy, Debug)]
pub struct CatPart<'a> {
    /// Buffer holding the rows.
    pub buf: &'a wgpu::Buffer,
    /// Rows of `B` in this part.
    pub rows: usize,
    /// Element offset of the first row of outer batch 0.
    pub offset: usize,
    /// Elements between outer batches.
    pub outer: usize,
}

/// WGSL of extra part bindings (`{name}1..`) and `cat_b` (one return at end for uniformity).
pub(crate) fn cat_source(parts: u32, name: &str, ty: &str, vec: bool) -> String {
    let mut s = String::new();
    for p in 1..parts {
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, read> {name}{p}: array<{ty}>;", 4 + p);
    }
    let w = if vec { " / 4u" } else { "" };
    let word = CAT_WORD as u32;
    let _ =
        writeln!(s, "fn cat_b(k: u32, i: u32, b1: u32) -> {ty} {{\n  let ld = pu(4u){w};\n  var v: {ty};");
    for p in 0..parts {
        let arr = if p == 0 { name.to_string() } else { format!("{name}{p}") };
        let row = if p == 0 { "k".to_string() } else { format!("(k - pu({}u))", word + p - 1) };
        let at = format!("{arr}[(pu({}u) + b1 * pu({}u)){w} + {row} * ld + i]", word + 4 + p, word + 8 + p);
        let head = match p {
            0 => format!("  if (k < pu({word}u)) {{"),
            _ if p + 1 < parts => format!(" else if (k < pu({}u)) {{", word + p),
            _ => " else {".to_string(),
        };
        let _ = write!(s, "{head} v = {at}; }}");
    }
    s.push_str("\n  return v;\n}\n");
    s
}

fn u32_param(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| GpuError::Limit(format!("{v} does not fit a u32 parameter")))
}

/// Checks `parts` against `d` and returns `(part_table, vec4_eligible)`.
pub(crate) fn part_table(d: &GemmDesc, parts: &[CatPart<'_>]) -> Result<([u32; 12], bool)> {
    shape_error_if!(
        !(2..=MAX_CAT_PARTS).contains(&parts.len()),
        format!("gemm_cat: {} parts (2 to {MAX_CAT_PARTS})", parts.len())
    );
    shape_error_if!(
        d.trans_b || d.batch.1 != 1,
        "gemm_cat: B must not be transposed and the inner batch must be 1"
    );
    if parts.iter().map(|p| p.rows).sum::<usize>() != d.k || parts.iter().any(|p| p.rows == 0) {
        return Err(shape_err(format!("gemm_cat: parts must be non-empty and sum to K={}", d.k)));
    }
    shape_error_if!(d.ldb < d.n, format!("gemm_cat: ldb {} < N {}", d.ldb, d.n));
    let (mut table, mut end, mut vec) = ([0u32; 12], 0, d.ldb.is_multiple_of(4) && d.n.is_multiple_of(4));
    for (i, p) in parts.iter().enumerate() {
        let at = BatchStrides { offset: p.offset, outer: p.outer, inner: 0 };
        check_buf(p.buf, extent(&at, d.batch, p.rows, d.n, d.ldb)?, d.dtype, "gemm_cat B part")?;
        end += p.rows;
        (table[i], table[4 + i], table[8 + i]) = (u32_param(end)?, u32_param(p.offset)?, u32_param(p.outer)?);
        vec &= p.offset.is_multiple_of(4) && p.outer.is_multiple_of(4);
    }
    Ok((table, vec))
}

/// Checks `parts` for a general (non-pointwise) ungrouped conv `d` and returns its `CAT_WORD` table.
pub(crate) fn conv_part_table(
    d: &super::conv::Conv2dDesc,
    parts: &[super::conv::ConvPart<'_>],
) -> Result<[u32; 12]> {
    shape_error_if!(
        !(2..=MAX_CAT_PARTS).contains(&parts.len()),
        format!("conv2d_cat: {} parts (2 to {MAX_CAT_PARTS})", parts.len())
    );
    shape_error_if!(d.groups != 1, "conv2d_cat: only ungrouped convs are supported");
    if parts.iter().map(|p| p.channels).sum::<usize>() != d.c_in || parts.iter().any(|p| p.channels == 0) {
        return Err(shape_err(format!("conv2d_cat: parts must be non-empty and sum to C_in={}", d.c_in)));
    }
    let (hw, mut table, mut end) = (super::prod(&[d.h, d.w])?, [0u32; 12], 0usize);
    for (i, p) in parts.iter().enumerate() {
        let image = super::prod(&[p.channels, hw])?;
        shape_error_if!(
            d.n > 1 && p.at.n_stride < image,
            format!("conv2d_cat: part {i} images {} elements apart overlap ({image} each)", p.at.n_stride)
        );
        let last = match d.n.checked_sub(1) {
            Some(last_img) if image > 0 => last_img
                .checked_mul(p.at.n_stride)
                .and_then(|v| v.checked_add(p.at.offset)?.checked_add(image))
                .ok_or_else(|| shape_err("conv2d_cat: part input extent overflows"))?,
            _ => 0,
        };
        check_buf(p.buf, last, d.dtype, "conv2d_cat part")?;
        end += p.channels;
        (table[i], table[4 + i], table[8 + i]) =
            (u32_param(end)?, u32_param(p.at.offset)?, u32_param(p.at.n_stride)?);
    }
    Ok(table)
}

/// `C = alpha · A · cat(parts) (+ bias) → act` reading `parts` in place (tensor cores for f16 when enabled).
pub fn gemm_cat(
    ctx: &GpuContext,
    d: &GemmDesc,
    a: &wgpu::Buffer,
    parts: &[CatPart<'_>],
    bias: Option<&wgpu::Buffer>,
    c: &wgpu::Buffer,
    cfg: Option<TileConfig>,
) -> Result<()> {
    gemm_cat_inner(ctx, d, a, parts, bias, c, cfg, false)
}

/// Internal `1×1` `conv2d_cat` entry point that may opt eligible batch-1 ungrouped inference convs into
/// experimental shorter tensor-core tiles without affecting standalone [`gemm_cat`] calls.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_cat_for_conv(
    ctx: &GpuContext,
    d: &GemmDesc,
    a: &wgpu::Buffer,
    parts: &[CatPart<'_>],
    bias: Option<&wgpu::Buffer>,
    c: &wgpu::Buffer,
    experimental_short: bool,
) -> Result<()> {
    gemm_cat_inner(ctx, d, a, parts, bias, c, None, experimental_short)
}

#[allow(clippy::too_many_arguments)]
fn gemm_cat_inner(
    ctx: &GpuContext,
    d: &GemmDesc,
    a: &wgpu::Buffer,
    parts: &[CatPart<'_>],
    bias: Option<&wgpu::Buffer>,
    c: &wgpu::Buffer,
    cfg: Option<TileConfig>,
    experimental_short: bool,
) -> Result<()> {
    check_dtype(ctx, d.dtype, "gemm_cat")?;
    if ctx.caps().max_storage_buffers < CAT_STORAGE_BUFFERS {
        return Err(GpuError::Unsupported("gemm_cat: 7 storage buffers per shader stage"));
    }
    if d.m == 0 || d.n == 0 || d.batch.0 == 0 {
        return Ok(());
    }
    let (table, vec_b) = part_table(d, parts)?;
    shape_error_if!(
        d.trans_a || d.lda < d.k || d.ldc < d.n,
        format!("gemm_cat: unsupported A or C layout in {d:?}")
    );
    if parts.iter().map(|p| p.buf).chain([a]).chain(bias).any(|b| b == c) {
        return Err(shape_err("gemm_cat: C must not share a buffer with A, the bias or a part of B"));
    }
    check_buf(a, extent(&d.a, d.batch, d.m, d.k, d.lda)?, d.dtype, "gemm_cat A")?;
    check_buf(c, extent(&d.c, d.batch, d.m, d.n, d.ldc)?, d.dtype, "gemm_cat C")?;
    let bias_buf = match (d.bias, bias) {
        (GemmBias::None, _) => ctx.dummy(),
        (GemmBias::Row, Some(b)) => {
            check_buf(b, extent(&d.bias_strides, d.batch, 1, d.m, d.m)?, d.dtype, "gemm_cat bias")?;
            b
        }
        _ => return Err(shape_err("gemm_cat: only a row bias is supported")),
    };
    let bufs: [&wgpu::Buffer; MAX_CAT_PARTS - 1] =
        std::array::from_fn(|i| parts.get(i + 1).map_or(ctx.dummy(), |p| p.buf));
    let mut p = gemm_params(d)?.at(CAT_WORD);
    for v in table {
        p = p.u(v);
    }
    if cfg.is_none()
        && d.dtype == DType::F16
        && ctx.tensor_cores()
        && coop::encode_gemm_cat(
            ctx,
            d,
            a,
            parts[0].buf,
            bias_buf,
            c,
            &bufs,
            &p,
            parts.len() as u32,
            vec_b,
            experimental_short,
        )?
    {
        return Ok(());
    }
    let cfg = cfg.unwrap_or_else(|| super::gemm::pointwise_config(ctx, d));
    check_config(ctx, cfg)?;
    let vec_a = d.lda.is_multiple_of(4)
        && d.a.offset.is_multiple_of(4)
        && d.a.outer.is_multiple_of(4)
        && d.k.is_multiple_of(4);
    let vec_c = d.ldc.is_multiple_of(4)
        && d.c.offset.is_multiple_of(4)
        && d.c.outer.is_multiple_of(4)
        && d.n.is_multiple_of(4);
    let spec = matmul_spec(base_spec(d, cfg), d, (cfg.bm, cfg.bn, cfg.bk), (vec_a, vec_b, vec_c), 0)
        .u32("CAT", parts.len() as u32);
    let k = ctx.kernel(&GEMM_CAT, spec)?;
    let groups = grid_mn(d.m, d.n, cfg.bm, cfg.bn, d.batch.0, u32::MAX as usize)?;
    ctx.dispatch(&k, &[a, parts[0].buf, bias_buf, c, bufs[0], bufs[1], bufs[2]], &p, groups)
}
