//! Micro-benchmark for GPU `letterbox_rgb8` preprocessing (`cargo bench -p folo-gpu --bench vision`).

mod common;

use folo_gpu::kernels::vision::{self, LetterboxDesc};

fn build_taps(pw: usize, ph: usize, rw: usize, rh: usize) -> Vec<u32> {
    let axis = |src_n: usize, dst_n: usize| -> [Vec<u32>; 3] {
        let mut out = [Vec::with_capacity(dst_n), Vec::with_capacity(dst_n), Vec::with_capacity(dst_n)];
        for d in 0..dst_n {
            let pos = ((d as f64 + 0.5) * src_n as f64 / dst_n as f64 - 0.5).clamp(0.0, (src_n - 1) as f64);
            let i0 = pos.floor() as usize;
            out[0].push(i0 as u32);
            out[1].push((i0 + 1).min(src_n - 1) as u32);
            out[2].push((((pos - i0 as f64) * 2048.0).round() as u32).min(2048));
        }
        out
    };
    let mut taps = Vec::with_capacity(3 * (rw + rh));
    for v in axis(pw, rw).into_iter().chain(axis(ph, rh)) {
        taps.extend(v);
    }
    taps
}

fn main() {
    let Some(ctx) = common::init_ctx("vision") else { return };
    let cases = [
        ("640x640 -> 640x640 (no prefilter)", 640usize, 640usize, 640, 640, 640, 640, 0, 0, 1, 1),
        ("1280x720 -> 640x384 (fx=2, fy=1)", 1280, 720, 640, 384, 640, 360, 0, 12, 2, 1),
        ("1920x1080 -> 640x384 (fx=3, fy=2)", 1920, 1080, 640, 384, 640, 360, 0, 12, 3, 2),
        ("3840x2160 -> 640x384 (fx=6, fy=5)", 3840, 2160, 640, 384, 640, 360, 0, 12, 6, 5),
        ("3840x2160 -> 1280x736 (fx=3, fy=2)", 3840, 2160, 1280, 736, 1280, 720, 0, 8, 3, 2),
        ("1000x800 -> 640x640 (fx=1, fy=1)", 1000, 800, 640, 640, 640, 512, 0, 64, 1, 1),
    ];

    println!("{:<46} {:>10} {:>10}", "case", "ms", "GB/s");
    for &dt in common::dtypes(&ctx) {
        for &(label, sw, sh, ow, oh, rw, rh, px, py, fx, fy) in &cases {
            let src_bytes = sw * sh * 3;
            let src = common::alloc_zeroed(&ctx, (src_bytes.div_ceil(4) * 4) as u64);
            let taps_vec = build_taps(sw.div_ceil(fx), sh.div_ceil(fy), rw, rh);
            let taps = ctx.upload(bytemuck::cast_slice(&taps_vec)).unwrap();
            let out_elems = 3 * ow * oh;
            let out = ctx.alloc(dt.bytes(out_elems)).unwrap();
            let desc = LetterboxDesc {
                out: [ow, oh],
                src: [sw, sh],
                src_offset: 0,
                pad: [px, py],
                resized: [rw, rh],
                prefilter: [fx, fy],
                pad_value: 114,
                scale: 1.0 / 255.0,
                out_offset: 0,
                taps: 0,
            };
            let secs = common::time_ctx(&ctx, 0.06, 5, 5, 5, 300, || {
                vision::letterbox_rgb8(&ctx, src.raw(), taps.raw(), out.raw(), &desc, dt).unwrap();
            });
            let traffic = (src_bytes as u64 + dt.bytes(out_elems)) as f64;
            println!("{:<46} {:>10.4} {:>10.1}", format!("{label} {dt:?}"), secs * 1e3, traffic / secs / 1e9);
        }
    }
}
