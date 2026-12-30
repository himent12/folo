//! WGSL generators of the stride-1 depthwise kernels: forward, input gradient and weight gradient.
//!
//! One thread owns a block of `ROWS × 4` output pixels. It walks the `ROWS + KH − 1` source rows the block touches
//! once, holding each row's `KW + 3` pixels in registers, and adds every tap that uses the row. So a source row is
//! loaded once per block instead of once per tap row, and no shared memory is needed. With `VEC4` (source and output
//! widths are multiples of 4) a row is a few `vec4` loads whose alignment is known when the shader is built.
//!
//! Taps that fall into the padding are skipped, not multiplied by zero, so an infinite weight or gradient at the
//! edge does not turn into NaN. Only the lanes that can leave the plane carry a mask.

use std::fmt::Write as _;

use super::Conv2dDesc;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::pooling::Window2d;
use crate::kernels::{UNARY_FN, WGSL_MAIN_1D, emit_binds, prod, push_uz};
use crate::pipeline::{Params, Spec};

/// Most rows of output pixels one thread computes (columns: 4).
pub(super) const DW_ROWS: u32 = 4;
/// Most taps of these kernels: every tap is listed `ROWS` times in the shader.
const MAX_TAPS: usize = super::weight_grad::MAX_DEPTHWISE_TAPS;

const LANES: [&str; 4] = ["x", "y", "z", "w"];

/// WGSL of a loaded value and, if it can lie outside the plane, of the mask that is true inside.
type Masked = (String, Option<String>);

/// The source pixels one block row reads: `KW + 3` columns starting `col0` columns from the block's first output
/// column.
struct Window {
    kw: i32,
    vec4: bool,
    /// First loaded unit (vec4 or pixel), relative to the block's own column.
    first: i32,
    /// Pixels between the first loaded one and the first used one.
    skip: i32,
    /// The source is at least as wide as the output, so the block's own vec4 is always inside.
    own_inside: bool,
}

impl Window {
    /// `grad`: the source is the output gradient, read with the kernel flipped.
    fn new(kw: u32, pw: u32, vec4: bool, grad: bool) -> Self {
        let (kw, pw) = (kw as i32, pw as i32);
        let col0 = if grad { pw - (kw - 1) } else { -pw };
        let skip = if vec4 { col0.rem_euclid(4) } else { 0 };
        let first = if vec4 { (col0 - skip) / 4 } else { col0 };
        let own_inside = vec4 && if grad { 2 * pw >= kw - 1 } else { 2 * pw < kw };
        Self { kw, vec4, first, skip, own_inside }
    }

    fn units(&self) -> i32 {
        if self.vec4 { (self.skip + self.kw + 3 + 3) / 4 } else { self.kw + 3 }
    }

    /// Declares the clamped source columns `q*` and their masks `m*`. `col` is the block's column in units, `lim`
    /// the source width in units.
    fn push_columns(&self, s: &mut String, ind: &str, col: &str, lim: &str) {
        for u in 0..self.units() {
            let _ = writeln!(
                s,
                "{ind}let i{u} = i32({col}) + ({}); let m{u} = i{u} >= 0 && i{u} < i32({lim}); let q{u} = u32(clamp(i{u}, 0, i32({lim}) - 1));",
                self.first + u
            );
        }
    }

    fn push_loads(&self, s: &mut String, ind: &str, arr: &str) {
        let ty = if self.vec4 { "vec4<f32>" } else { "f32" };
        for u in 0..self.units() {
            let _ = writeln!(s, "{ind}let v{u} = {ty}({arr}[row + q{u}]);");
        }
    }

    /// Lane `c` of the pixels tap column `o` reads: `(value, mask)`; no mask if it is always inside.
    fn lane(&self, o: i32, c: i32) -> Masked {
        let e = self.skip + o + c;
        if !self.vec4 {
            return (format!("v{e}"), Some(format!("m{e}")));
        }
        let u = e / 4;
        let mask = (!(self.own_inside && self.first + u == 0)).then(|| format!("m{u}"));
        (format!("v{u}.{}", LANES[(e % 4) as usize]), mask)
    }

    /// The four pixels tap column `o` reads and, if any can be outside, their mask.
    fn pixels(&self, o: i32) -> Masked {
        let lanes: Vec<_> = (0..4).map(|c| self.lane(o, c)).collect();
        let list = |f: &dyn Fn(&Masked) -> String| lanes.iter().map(f).collect::<Vec<_>>().join(", ");
        let mask = lanes
            .iter()
            .any(|l| l.1.is_some())
            .then(|| format!("vec4<bool>({})", list(&|l| l.1.clone().unwrap_or_else(|| "true".into()))));
        (format!("vec4<f32>({})", list(&|l| l.0.clone())), mask)
    }
}

fn elem(vec4: bool) -> &'static str {
    if vec4 { "vec4<T>" } else { "T" }
}

/// Forward (`grad = false`, buffers `X, Wt, BIAS, Y`) and input gradient (`grad = true`, buffers `G, Wt, GX`).
///
/// Params: 0 = blocks, 1 / 2 = source height / width, 3 / 4 = output height / width, 5 = channels of the output,
/// 6 = activation parameter, 7 / 8 = blocks per row / column.
pub(super) fn gen_conv(spec: &Spec, grad: bool) -> String {
    let (kh, kw, rows) = (spec.get_u32("KH", 1), spec.get_u32("KW", 1), spec.get_u32("ROWS", DW_ROWS));
    let (ph, vec4) = (spec.get_u32("PH", 0) as i32, spec.get_bool("VEC4"));
    let win = Window::new(kw, spec.get_u32("PW", 0), vec4, grad);
    let (src, dst) = if grad { ("G", "GX") } else { ("X", "Y") };
    let el = elem(vec4);
    let mut s = if grad {
        emit_binds(&[("G", el), ("Wt", "T")], &[("GX", el)])
    } else {
        format!("{UNARY_FN}{}", emit_binds(&[("X", el), ("Wt", "T"), ("BIAS", "T")], &[("Y", el)]))
    };
    let _ = write!(
        s,
        "{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let sh = pu(1u); let sw = pu(2u){div}; let dh = pu(3u); let dw = pu(4u); let channels = pu(5u);\n\
         \x20 let bw = pu(7u); let bh = pu(8u); let bx = i % bw; let t = i / bw; let by = t % bh; let nc = t / bh;\n\
         \x20 let c = nc % channels; let n = nc / channels; let y0 = by * {rows}u;\n",
        div = if vec4 { " / 4u" } else { "" },
    );
    for r in 0..rows {
        let _ = writeln!(s, "  var acc{r} = vec4<f32>(0.0);");
    }
    win.push_columns(&mut s, "  ", if vec4 { "bx" } else { "bx * 4u" }, "sw");
    s.push_str(if grad {
        "  for (var m = 0u; m < MULT; m++) {\n\
         \x20   let co = c * MULT + m; let base = (n * channels * MULT + co) * sh * sw;\n"
    } else {
        "  {\n    let co = c; let base = (n * (channels / MULT) + co / MULT) * sh * sw;\n"
    });
    for t in 0..kh * kw {
        let _ = writeln!(s, "    let w{t} = vec4<f32>(f32(Wt[co * {}u + {t}u]));", kh * kw);
    }
    let row0 = if grad { ph - (kh as i32 - 1) } else { -ph };
    for step in 0..rows + kh - 1 {
        // The kernel is flipped in the gradient: walking the rows backwards adds the taps in kernel order.
        let line = if grad { rows + kh - 2 - step } else { step };
        let _ = writeln!(
            s,
            "    {{ let y = i32(y0) + ({}); if (y >= 0 && y < i32(sh)) {{ let row = base + u32(y) * sw;",
            row0 + line as i32
        );
        win.push_loads(&mut s, "      ", src);
        for kx in 0..kw {
            let o = if grad { kw - 1 - kx } else { kx };
            let (px, mask) = win.pixels(o as i32);
            let _ = writeln!(s, "      let p{kx} = {px};");
            if let Some(mask) = mask {
                let _ = writeln!(s, "      let k{kx} = {mask};");
            }
        }
        for r in (0..rows).filter(|r| (*r..r + kh).contains(&line)) {
            let ky = if grad { kh - 1 - (line - r) } else { line - r };
            for kx in 0..kw {
                let o = if grad { kw - 1 - kx } else { kx };
                let sum = format!("fma(p{kx}, w{}, acc{r})", ky * kw + kx);
                let _ = match win.pixels(o as i32).1 {
                    Some(_) => writeln!(s, "      acc{r} = select(acc{r}, {sum}, k{kx});"),
                    None => writeln!(s, "      acc{r} = {sum};"),
                };
            }
        }
        s.push_str("    } }\n");
    }
    s.push_str("  }\n");
    if !grad {
        s.push_str("  var b = 0.0; if (HAS_BIAS) { b = f32(BIAS[c]); } let alpha = pf(6u);\n");
    }
    for r in 0..rows {
        let val = |c: usize| {
            let v = format!("acc{r}.{}", LANES[c]);
            if grad { v } else { format!("unary1(ACT, {v} + b, alpha)") }
        };
        let _ = write!(s, "  if (y0 + {r}u < dh) {{ ");
        if vec4 {
            let _ = write!(
                s,
                "{dst}[(nc * dh + y0 + {r}u) * bw + bx] = vec4<T>(vec4<f32>({}, {}, {}, {}));",
                val(0),
                val(1),
                val(2),
                val(3)
            );
        } else {
            let _ = write!(s, "let x0 = bx * 4u; let o = (nc * dh + y0 + {r}u) * dw + x0;");
            for c in 0..4 {
                let _ = write!(s, " if (x0 + {c}u < dw) {{ {dst}[o + {c}u] = T({}); }}", val(c));
            }
        }
        s.push_str(" }\n");
    }
    s.push_str("}\n");
    s
}

/// The loop body of the weight gradient: adds the taps of the block at row `py` and column `px` of image `n` to
/// `acc*`. `ROWS` divides the output height, so only the columns of a block can be cut off. Expects `cin`, `ci`, `co`,
/// `cout`, `h`, `w` (the source plane) and `per_image`, `per_row` (blocks) in scope; param 8 is the output width.
pub(super) fn push_weight_grad_block(s: &mut String, spec: &Spec, ind: &str) {
    let (kh, kw, rows) = (spec.get_u32("KH", 1), spec.get_u32("KW", 1), spec.get_u32("ROWS", 1));
    let (ph, vec4) = (spec.get_u32("PH", 0) as i32, spec.get_bool("VEC4"));
    let win = Window::new(kw, spec.get_u32("PW", 0), vec4, false);
    let (div, col) = if vec4 { (" / 4u", "px") } else { ("", "px * 4u") };
    let _ = writeln!(
        s,
        "{ind}let y0 = py * {rows}u; let sw = w{div}; let base = (n * cin + ci) * h * sw; let gw = pu(8u){div}; let x0 = {col};\n\
         {ind}let g0 = (n * cout + co) * (per_image / per_row * {rows}u) * gw + y0 * gw + x0;"
    );
    if !vec4 {
        for c in 1..4 {
            let _ = writeln!(s, "{ind}let b{c} = x0 + {c}u < gw; let o{c} = select(0u, {c}u, b{c});");
        }
    }
    for r in 0..rows {
        let at = format!("g0 + {r}u * gw");
        let _ = if vec4 {
            writeln!(s, "{ind}let gv{r} = vec4<f32>(G[{at}]);")
        } else {
            writeln!(
                s,
                "{ind}let gv{r} = vec4<f32>(f32(G[{at}]), f32(G[{at} + o1]), f32(G[{at} + o2]), f32(G[{at} + o3]));"
            )
        };
    }
    win.push_columns(s, ind, "x0", "sw");
    for line in 0..rows + kh - 1 {
        let _ = writeln!(
            s,
            "{ind}{{ let y = i32(y0) + ({}); if (y >= 0 && y < i32(h)) {{ let row = base + u32(y) * sw;",
            line as i32 - ph
        );
        win.push_loads(s, &format!("{ind}  "), "X");
        for r in (0..rows).filter(|r| (*r..r + kh).contains(&line)) {
            for kx in 0..kw {
                let t = (line - r) * kw + kx;
                for c in 0..4 {
                    let (px, mask) = win.lane(kx as i32, c);
                    let sum = format!("fma(gv{r}.{}, {px}, acc{t})", LANES[c as usize]);
                    let _ = match mask {
                        Some(m) if !vec4 && c > 0 => {
                            writeln!(s, "{ind}  acc{t} = select(acc{t}, {sum}, {m} && b{c});")
                        }
                        Some(m) => writeln!(s, "{ind}  acc{t} = select(acc{t}, {sum}, {m});"),
                        None => writeln!(s, "{ind}  acc{t} = {sum};"),
                    };
                }
            }
        }
        let _ = writeln!(s, "{ind}}} }}");
    }
}

/// Whether these kernels take a window: stride and dilation 1 and at most [`MAX_TAPS`] taps.
pub(super) fn eligible(win: &Window2d) -> bool {
    let taps = win.kernel.0.saturating_mul(win.kernel.1);
    win.stride == (1, 1) && win.dilation == (1, 1) && (1..=MAX_TAPS).contains(&taps)
}

/// Block height of the weight gradient: the largest one that divides the output height.
pub(super) fn weight_rows(oh: usize) -> usize {
    [4, 2].into_iter().find(|r| oh.is_multiple_of(*r)).unwrap_or(1)
}

fn vec4_rows(src_w: usize, out_w: usize) -> bool {
    src_w.is_multiple_of(4) && out_w.is_multiple_of(4)
}

/// Block height of [`gen_conv`]. Without `vec4` stores, writing several rows per thread costs more than it saves in
/// loads, so those blocks stay flat unless the kernel is tall.
fn conv_rows(d: &Conv2dDesc, src_w: usize, out_w: usize) -> u32 {
    if vec4_rows(src_w, out_w) {
        DW_ROWS
    } else if d.win.kernel.0 <= 5 {
        1
    } else {
        2
    }
}

/// The specialization [`gen_conv`] reads, for a source and an output of these widths.
pub(super) fn conv_spec(d: &Conv2dDesc, src_w: usize, out_w: usize) -> Spec {
    d.win
        .spec()
        .u32("MULT", (d.c_out / d.c_in) as u32)
        .u32("ROWS", conv_rows(d, src_w, out_w))
        .bool("VEC4", vec4_rows(src_w, out_w))
}

/// The parameters and the grid of [`gen_conv`] for `c` output channels.
pub(super) fn conv_params(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    c: usize,
    (src_h, src_w): (usize, usize),
    (out_h, out_w): (usize, usize),
    alpha: f32,
) -> Result<(Params, [u32; 3])> {
    let (bw, bh) = (out_w.div_ceil(4), out_h.div_ceil(conv_rows(d, src_w, out_w) as usize));
    let blocks = prod(&[d.n, c, bh, bw])?;
    let p = push_uz(Params::new(), &[blocks, src_h, src_w, out_h, out_w, c])?.f(alpha);
    Ok((push_uz(p, &[bw, bh])?, ctx.grid_1d(blocks as u64, 256)?))
}

/// Whether these generators take `spec`: an [`eligible`] window and a block height they unroll.
pub(super) fn fits(spec: &Spec) -> bool {
    let taps = u64::from(spec.get_u32("KH", 1)) * u64::from(spec.get_u32("KW", 1));
    (1..=MAX_TAPS as u64).contains(&taps)
        && ["SH", "SW", "DH", "DW"].iter().all(|n| spec.get_u32(n, 1) == 1)
        && (1..=DW_ROWS).contains(&spec.get_u32("ROWS", 0))
        && ["PH", "PW"].iter().all(|n| spec.get_u32(n, 0) <= 1 << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pixels of an unaligned window, resolved from the generated lane names.
    fn columns(win: &Window, o: i32) -> Vec<i32> {
        (0..4)
            .map(|c| {
                let (v, _) = win.lane(o, c);
                let (u, lane) = v[1..].split_once('.').map_or((&v[1..], None), |(u, l)| (u, Some(l)));
                let u = win.first + u.parse::<i32>().unwrap();
                lane.map_or(u, |l| 4 * u + LANES.iter().position(|n| *n == l).unwrap() as i32)
            })
            .collect()
    }

    #[test]
    fn windows_name_the_tap_pixels() {
        for (kw, pw, vec4, grad) in (1..=7)
            .flat_map(|k| (0..=k).flat_map(move |p| (0..4).map(move |m| (k, p, m & 1 == 1, m & 2 == 2))))
        {
            let win = Window::new(kw, pw, vec4, grad);
            let col0 = if grad { pw as i32 - (kw as i32 - 1) } else { -(pw as i32) };
            for o in 0..kw as i32 {
                let want: Vec<i32> = (0..4).map(|c| col0 + o + c).collect();
                assert_eq!(columns(&win, o), want, "k{kw} p{pw} vec4={vec4} grad={grad} tap {o}");
            }
        }
    }

    #[test]
    fn only_lanes_that_can_leave_the_plane_are_masked() {
        let win = Window::new(3, 1, true, false);
        assert_eq!(win.units(), 3);
        let masks = |o| (0..4).map(|c| win.lane(o, c).1.is_some()).collect::<Vec<_>>();
        assert_eq!(masks(0), [true, false, false, false]);
        assert_eq!(masks(1), [false; 4]);
        assert_eq!(masks(2), [false, false, false, true]);
        // More padding than "same": the output is wider than the source, so nothing is always inside.
        assert!(Window::new(3, 2, true, false).lane(2, 0).1.is_some());
        assert!(Window::new(3, 0, true, true).lane(2, 0).1.is_some());
    }
}
