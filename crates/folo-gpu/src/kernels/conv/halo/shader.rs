//! Source for the fixed 3×3 strip geometries. Generate constant indices into
//! the shared filter panel. Only the original GEMM partition varies at runtime.

use std::fmt::Write as _;

use super::Strip;

// The same threads fetch the panel and the image. Only loads can be
// conditional. All invocations participate in both workgroup barriers.
fn fetch(src: &mut String, size: usize, threads: usize, name: &str, args: &str) {
    for start in (0..size).step_by(threads) {
        let call = format!("{name}(lid + {start}u, {args});");
        let tail = size - start;
        if tail < threads {
            let _ = writeln!(src, "if (lid < {tail}u) {{ {call} }}");
        } else {
            let _ = writeln!(src, "{call}");
        }
    }
}

impl Strip {
    // Channel count, vectors per channel and vectors per row in shared memory.
    fn patch(self) -> (usize, usize, usize) {
        let inputs = if self.rgb { 3 } else { 4 };
        // Vector 0 supplies its last pixel on the left. At stride two
        // the last vector already contains the rightmost input pixel.
        let pitch = self.cols / 4 * self.stride + if self.stride == 1 { 2 } else { 1 };
        (inputs, ((self.rows - 1) * self.stride + 3) * pitch, pitch)
    }

    pub(super) fn smem_bytes(self) -> u32 {
        let (inputs, plane, _) = self.patch();
        let strip_bytes = inputs * plane * 16;
        let filter_bytes = if self.rgb { self.channels * 27 * 4 } else { self.channels * 9 * 16 };
        (strip_bytes + filter_bytes) as u32
    }
}

// All shapes use the same horizontal taps. Keep selectors constant
// within each four-channel packet, in input-channel and tap order.
fn products(src: &mut String, shape: Strip) {
    let Strip { channels, lanes, stride, rgb, .. } = shape;
    let (inputs, plane, pitch) = shape.patch();
    let step = channels / lanes;
    // Reuse three adjacent vectors to build three horizontal tap vectors.
    // At stride two, the four centers lie on even lanes of two vectors.
    for r in 0..inputs * 3 {
        let base = (r / 3) * plane + (r % 3) * pitch;
        if stride == 2 {
            let _ = writeln!(src, "{{let j = first + {base}u; let b = strip[j + 1u];");
            src.push_str(
                r#"let c = strip[j + 2u];
let left = vec4<f32>(strip[j].w, b.y, b.w, c.y);
let mid = vec4<f32>(b.xz, c.xz);
let right = vec4<f32>(b.yw, c.yw);
"#,
            );
        } else {
            let _ = writeln!(
                src,
                "{{
            let j = first + {base}u;
            let mid = strip[j + 1u];
            let left = vec4<f32>(strip[j].w, mid.xyz);
            let right = vec4<f32>(mid.yzw, strip[j + 2u].x);"
            );
        }
        for (col, pixels) in ["left", "mid", "right"].iter().enumerate() {
            let tap = r * 3 + col;
            for i in 0..lanes {
                let (sum, w) = if rgb {
                    let k = step * i * 27 + tap;
                    ("total", format!("filter_tile[oc * 27u + {k}u]"))
                } else {
                    let index = step * i * 9 + tap / 4;
                    let lane = tap % 4;
                    ("a", format!("filter_tile[oc * 9u + {index}u][{lane}]"))
                };
                let _ = writeln!(src, "{sum}{i} = fma(vec4<f32>({w}), {pixels}, {sum}{i});");
            }
        }
        src.push_str("}\n");
    }
}

/// Epilogue activation supported by [`strip_shader`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HaloAct {
    Identity,
    Silu,
    Tanh,
}

/// Generate the strip convolution kernel for this tile, residual and activation.
pub(super) fn strip_shader(shape: Strip, res: bool, act: HaloAct) -> String {
    let Strip { rows, cols, channels, lanes, stride, rgb } = shape;
    let (vectors, step) = (cols / 4, channels / lanes);
    let threads = rows * vectors * step;
    let (inputs, plane, pitch) = shape.patch();
    let height = plane / pitch;
    let strip_len = inputs * plane;
    let (kind, panel_len) = if rgb { ("T", channels * 27) } else { ("vec4<T>", channels * 9) };
    let shared = if rgb { "f32" } else { "vec4<f32>" };
    let mut src = format!(
        r#"@group(0) @binding(1) var<storage, read> X: array<vec4<T>>;
@group(0) @binding(2) var<storage, read> W: array<{kind}>;
@group(0) @binding(3) var<storage, read> B: array<T>;
@group(0) @binding(4) var<storage, read_write> Y: array<vec4<T>>;
"#
    );
    if res {
        src.push_str("@group(0) @binding(5) var<storage, read> R: array<vec4<T>>;\n");
    }
    if act == HaloAct::Tanh {
        src.push_str(
            "fn tanh_safe(x: vec4<f32>) -> vec4<f32> {\n    let is_nan = (bitcast<vec4<u32>>(x) & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u);\n    return select(select(tanh(clamp(x, vec4<f32>(-9.0), vec4<f32>(9.0))), sign(x), abs(x) >= vec4<f32>(9.0)), x, is_nan);\n}\n",
        );
    }
    let _ = writeln!(
        src,
        "var<workgroup> filter_tile: array<{shared}, {panel_len}>;\nvar<workgroup> strip: array<vec4<f32>, {strip_len}>;"
    );
    if rgb {
        src.push_str("fn load_filter(i: u32, m0: u32) { filter_tile[i] = f32(W[m0 * 27u + i]); }\n");
    } else {
        src.push_str(
            r#"fn load_filter(i: u32, m0: u32, packets: u32, p: u32) {
    filter_tile[i] = vec4<f32>(W[((m0 + i / 9u) * packets + p) * 9u + i % 9u]);
}
"#,
        );
    }
    let _ = writeln!(
        src,
        r#"fn load_strip(i: u32, x0: u32, y0: u32, p: u32, h: u32, w4: u32, offset: u32) {{
    let y = y0 * {stride}u + (i / {pitch}u) % {height}u - 1u;
    let x = x0 * {stride}u + i % {pitch}u - 1u;
    var v = vec4<f32>(0.);
    if (x < w4 * {stride}u && y < h * {stride}u) {{
        v = vec4<f32>(X[offset + (({inputs}u * p + i / {plane}u) * h * {stride}u + y) * w4 * {stride}u + x]);
    }}
    strip[i] = v;
}}

@compute @workgroup_size({threads})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{
    let h = pu(0u); let w4 = pu(1u);
    let m_tiles = pu(5u);
    let b = group.z / m_tiles;
    let m0 = (group.z % m_tiles) * {channels}u;
    let offset = pu(2u) + b * pu(6u);
    let y_off = b * pu(7u);
    let x0 = group.x * {vectors}u; let y0 = group.y * {rows}u;
    let oc = lid / {area}u; let row = (lid / {vectors}u) % {rows}u; let col = lid % {vectors}u;
    let first = (row * {pitch}u + col) * {stride}u;"#,
        area = rows * vectors,
    );
    for i in 0..lanes {
        let _ = writeln!(src, "var total{i} = vec4<f32>(0.);");
    }
    if rgb {
        fetch(&mut src, panel_len, threads, "load_filter", "m0");
        fetch(&mut src, strip_len, threads, "load_strip", "x0, y0, 0u, h, w4, offset");
    } else {
        src.push_str("let packets = pu(3u); let chunk = pu(4u);\n");
        src.push_str("for (var start = 0u; start < packets; start += chunk) {\n");
        for i in 0..lanes {
            let _ = writeln!(src, "var a{i} = vec4<f32>(0.);");
        }
        src.push_str("for (var p = start; p < start + chunk; p++) {\n");
        fetch(&mut src, panel_len, threads, "load_filter", "m0, packets, p");
        fetch(&mut src, strip_len, threads, "load_strip", "x0, y0, p, h, w4, offset");
    }
    src.push_str("workgroupBarrier();\n");
    products(&mut src, shape);
    if !rgb {
        src.push_str("workgroupBarrier();\n}\n");
        // Preserve assign-then-add partials, including signed zeros.
        for i in 0..lanes {
            let _ = writeln!(src, "total{i} = select(total{i} + a{i}, a{i}, start == 0u);");
        }
        src.push_str("}\n");
    }
    let extra = if res { " + vec4<f32>(R[j])" } else { "" };
    for i in 0..lanes {
        let channel = step * i;
        let store = match act {
            HaloAct::Silu => format!(
                "let z = total{i} + vec4<f32>(f32(B[m])){extra}; Y[j] = vec4<T>(z / (vec4<f32>(1.) + exp(-z)));"
            ),
            HaloAct::Tanh => {
                format!("let z = total{i} + vec4<f32>(f32(B[m])){extra}; Y[j] = vec4<T>(tanh_safe(z));")
            }
            HaloAct::Identity => format!("Y[j] = vec4<T>(total{i} + vec4<f32>(f32(B[m])){extra});"),
        };
        let _ = writeln!(
            src,
            "{{ let m = m0 + oc + {channel}u; let j = y_off + (m * h + y0 + row) * w4 + x0 + col; {store} }}"
        );
    }
    src.push_str("}\n");
    src
}
