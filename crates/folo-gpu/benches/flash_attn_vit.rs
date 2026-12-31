//! GPU time of FlashAttention-2 forward + backward on real DINOv2-S/B and area-attention shapes, per kernel.
//!
//! `FOLO_GPU_BACKEND=vulkan FOLO_GPU_TENSOR_CORES=1 cargo bench -p folo-gpu --bench flash_attn_vit`.
//! Times are GPU timestamps, the median of `FOLO_BENCH_ROUNDS` (7) rounds. `FOLO_FA_ONLY=vit-s,pad` filters by
//! case name, `FOLO_FA_MODE=tc,f16,f32` by kernel family (tensor cores, or the scalar kernels in either dtype),
//! and `FOLO_FA_CSV=1` prints `case;fwd;d;dq;dkv` rows in microseconds, for pairing two builds of this file.
//! `FOLO_FA_SHAPES=1x4x36x64,8x4x64x64` adds `BxHxNxhd` shapes. `dQ` and `dK`/`dV` may overlap on the GPU, which
//! inflates both of their times: `FOLO_FA_WALL=1` prints `case;step` instead, the wall time of a whole forward and
//! backward step without timestamps.

mod common;

use folo_gpu::kernels::flash_attn::{
    FlashAttnConfig, FlashAttnGradOut, KeyMask, flash_attn_backward_masked, flash_attn_forward_masked,
};
use folo_gpu::{DType, GpuBuffer, GpuContext, GpuOptions};
use folo_test_support::FixtureRng;

/// 80 SMs x 2.55 GHz x 256 F16 FMA with F32 accumulation per clock x 2, the RTX 4080 SUPER's peak at boost clock.
const PEAK_TFLOPS: f64 = 104.4;

#[derive(Clone, Copy, PartialEq)]
enum Mask {
    None,
    /// The last `n` keys of every other window are padding.
    Pad(usize),
}

struct Case {
    name: String,
    /// `[B, H, N, hd]`.
    shape: [usize; 4],
    mask: Mask,
    causal: bool,
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let mut push = |tag: &str, kind: &str, shape: [usize; 4], mask, causal| {
        let name = format!("{tag} {kind} b{} n{}", shape[0], shape[2]);
        v.push(Case { name, shape, mask, causal });
    };
    for (tag, heads) in [("vit-s", 6), ("vit-b", 12)] {
        for b in [8, 24] {
            for n in [256, 257, 400, 1024, 1600] {
                push(tag, "full", [b, heads, n, 64], Mask::None, false);
            }
            for n in [257, 1024] {
                push(tag, "causal", [b, heads, n, 64], Mask::None, true);
            }
            for (n, pad) in [(400, 120), (1024, 300)] {
                push(tag, "pad", [b, heads, n, 64], Mask::Pad(pad), false);
            }
            // 10x10 windows + 4 registers of a 40x40 (exact) and a 38x38 (padded) grid.
            push(tag, "win", [b * 16, heads, 104, 64], Mask::None, false);
            push(tag, "winpad", [b * 16, heads, 104, 64], Mask::Pad(20), false);
        }
    }
    // One image, and the 32-wide heads of FOLO's area attention.
    for n in [256, 1024, 1600] {
        push("vit-s", "one", [1, 6, n, 64], Mask::None, false);
    }
    for (b, n) in [(8, 400), (8, 1600), (32, 400)] {
        push("area", "full", [b, 8, n, 32], Mask::None, false);
    }
    // The widest heads that have a tiled kernel.
    for n in [256, 1024] {
        push("wide", "full", [8, 3, n, 128], Mask::None, false);
    }
    // `FOLO_FA_SHAPES=1x4x36x64,8x4x64x64`: more `BxHxNxhd` shapes.
    for shape in std::env::var("FOLO_FA_SHAPES").unwrap_or_default().split(',').filter(|s| !s.is_empty()) {
        let dims: Vec<usize> = shape.split('x').map(|d| d.trim().parse().expect("BxHxNxhd")).collect();
        let dims: [usize; 4] = dims.try_into().expect("BxHxNxhd");
        push("custom", &format!("h{} hd{}", dims[1], dims[3]), dims, Mask::None, false);
    }
    v
}

struct Bufs {
    cfg: FlashAttnConfig,
    /// `q, k, v, dO, O, dQ, dK, dV`.
    x: [GpuBuffer; 8],
    lse: GpuBuffer,
    mask: Option<(GpuBuffer, usize)>,
}

impl Bufs {
    fn new(ctx: &GpuContext, case: &Case, dtype: DType) -> Self {
        let [b, heads, n, head_dim] = case.shape;
        let len = b * heads * n * head_dim;
        let mut rng = FixtureRng::new(0xfa);
        let x = std::array::from_fn(|i| {
            if i >= 4 {
                return ctx.alloc(dtype.bytes(len)).unwrap();
            }
            let block: Vec<f32> = (0..65_521.min(len)).map(|_| rng.range(-0.7, 0.7)).collect();
            let data = block.iter().copied().cycle().take(len);
            match dtype {
                DType::F32 => ctx.upload(bytemuck::cast_slice(&data.collect::<Vec<f32>>())),
                DType::F16 => {
                    ctx.upload(&data.flat_map(|v| half::f16::from_f32(v).to_le_bytes()).collect::<Vec<u8>>())
                }
            }
            .unwrap()
        });
        let mask = match case.mask {
            Mask::None => None,
            Mask::Pad(pad) => {
                let num_win = if b.is_multiple_of(16) { 16 } else { 8 };
                let data: Vec<f32> = (0..num_win * n)
                    .map(|i| if (i / n) % 2 == 1 && i % n >= n - pad { -1e9 } else { 0.0 })
                    .collect();
                Some((ctx.upload(bytemuck::cast_slice(&data)).unwrap(), num_win))
            }
        };
        let cfg = FlashAttnConfig {
            b,
            heads,
            n_q: n,
            n_kv: n,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            causal: case.causal,
            past_len: 0,
            out_bnhd: true,
            dtype,
        };
        Self { cfg, x, lse: ctx.alloc(DType::F32.bytes(b * heads * n)).unwrap(), mask }
    }

    fn step(&self, ctx: &GpuContext) {
        let [q, k, v, go, o, dq, dk, dv] = self.x.each_ref().map(|b| b.raw());
        let lse = self.lse.raw();
        let mask = self.mask.as_ref().map(|(buf, num_win)| KeyMask { buf: buf.raw(), num_win: *num_win });
        flash_attn_forward_masked(ctx, q, k, v, o, Some(lse), mask, self.cfg).unwrap();
        let grads = FlashAttnGradOut { dq: Some(dq), dk: Some(dk), dv: Some(dv) };
        flash_attn_backward_masked(ctx, q, k, v, o, go, lse, mask, grads, self.cfg).unwrap();
    }
}

/// Largest absolute difference between the tensor-core and the scalar kernels' `[O, dQ, dK, dV]`, over a prefix.
fn parity(ctx: &GpuContext, bufs: &Bufs) -> [f32; 4] {
    let run = |tc: bool| {
        common::with_tensor_cores(ctx, tc, || {
            bufs.step(ctx);
            [4, 5, 6, 7].map(|i| {
                let bytes = bufs.x[i].size().min(4 << 20);
                let raw = ctx.read(bufs.x[i].raw(), 0, bytes).unwrap();
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| half::f16::from_le_bytes(*c).to_f32())
                    .collect::<Vec<_>>()
            })
        })
    };
    let (want, got) = (run(false), run(true));
    std::array::from_fn(|i| {
        let diffs = want[i].iter().zip(&got[i]).map(|(w, g)| (w - g).abs());
        diffs.fold(0.0, |m, d| if d.is_nan() { f32::INFINITY } else { f32::max(m, d) })
    })
}

/// Median GPU microseconds of `[forward, D, dQ, dK + dV]`.
fn time_us(ctx: &GpuContext, rounds: usize, bufs: &Bufs) -> [f64; 4] {
    let round = |reps: usize| {
        for _ in 0..reps {
            bufs.step(ctx);
        }
        ctx.sync().unwrap();
        let mut us = [0.0; 4];
        for r in ctx.profile_take() {
            let slot = ["flash_attn_fwd", "flash_attn_bwd_d", "flash_attn_bwd_dq", "flash_attn_bwd_dkv"]
                .iter()
                .rposition(|p| r.label.contains(p))
                .unwrap_or_else(|| panic!("unexpected kernel {}", r.label));
            us[slot] += r.ms * 1e3 / reps as f64;
        }
        us
    };
    round(2);
    let probe: f64 = round(2).iter().sum();
    let reps = ((8_000.0 / probe) as usize).clamp(2, 64);
    let samples: Vec<[f64; 4]> = (0..rounds).map(|_| round(reps)).collect();
    std::array::from_fn(|i| common::median(samples.iter().map(|s| s[i]).collect()))
}

/// Median wall-clock microseconds of a forward and backward step, over runs of at least 20 ms.
fn wall_us(ctx: &GpuContext, rounds: usize, bufs: &Bufs) -> f64 {
    let round = |reps: usize| {
        let t = std::time::Instant::now();
        for _ in 0..reps {
            bufs.step(ctx);
        }
        ctx.sync().unwrap();
        t.elapsed().as_secs_f64() * 1e6 / reps as f64
    };
    round(4);
    let reps = ((20_000.0 / round(8)) as usize).clamp(4, 512);
    common::median((0..rounds).map(|_| round(reps)).collect())
}

/// Tensor-core operations of `[forward, D, dQ, dK + dV]`: 2, 0, 3 and 4 GEMMs of `2 N^2 hd` each per head. Padded keys
/// count as if they were visible, so the kernels that skip them show a dense-equivalent rate, not their utilisation.
fn flops(case: &Case) -> [f64; 4] {
    let [b, heads, n, hd] = case.shape;
    let pairs = if case.causal { n * (n + 1) / 2 } else { n * n };
    let gemm = 2.0 * (b * heads * pairs * hd) as f64;
    [2.0 * gemm, 0.0, 3.0 * gemm, 4.0 * gemm]
}

fn main() {
    let mut opts = GpuOptions::from_env();
    opts.tensor_cores = Some(true);
    let wall = common::env_flag("FOLO_FA_WALL");
    opts.profile = !wall;
    let ctx = match GpuContext::with_options(&opts) {
        Ok(ctx) => ctx,
        Err(e) => return eprintln!("skipping flash_attn_vit bench: {e}"),
    };
    let csv = common::env_flag("FOLO_FA_CSV");
    if !csv {
        println!("adapter: {} (tensor cores: {})", ctx.summary(), ctx.tensor_cores_status());
    }
    if !wall && !ctx.profiling() {
        return eprintln!("skipping flash_attn_vit bench: no timestamp queries");
    }
    ctx.sync().unwrap();
    let _ = ctx.profile_take(); // The start-up self-test's kernels.
    let only = std::env::var("FOLO_FA_ONLY").unwrap_or_default();
    let modes = std::env::var("FOLO_FA_MODE").unwrap_or_else(|_| "tc,f16,f32".into());
    let rounds = common::env_usize("FOLO_BENCH_ROUNDS", 7).max(1);
    let has_mode = |m: &str| modes.split(',').any(|x| x.trim() == m);
    if !csv && !wall {
        println!(
            "{:<24} {:>4} {:>9} {:>7} {:>9} {:>9} {:>9}  {:>5} {:>5} {:>5}",
            "case", "mode", "fwd us", "D us", "dQ us", "dKV us", "total", "fwd%", "dQ%", "dKV%"
        );
    }
    for case in cases() {
        if !only.is_empty() && !only.split(',').any(|f| case.name.contains(f.trim())) {
            continue;
        }
        for (mode, dtype, tc) in
            [("tc", DType::F16, true), ("f16", DType::F16, false), ("f32", DType::F32, false)]
        {
            if !has_mode(mode) || (dtype == DType::F16 && !ctx.caps().shader_f16) {
                continue;
            }
            if tc && !ctx.can_enable_tensor_cores() {
                eprintln!("skipping {} on tensor cores: {}", case.name, ctx.tensor_cores_status());
                continue;
            }
            let bufs = Bufs::new(&ctx, &case, dtype);
            if tc {
                let err = parity(&ctx, &bufs);
                assert!(err.iter().all(|&e| e < 4e-3), "{}: tensor cores differ by {err:?}", case.name);
                let _ = ctx.profile_take();
            }
            if wall {
                let us = common::with_tensor_cores(&ctx, tc, || wall_us(&ctx, rounds, &bufs));
                println!("{} {mode};{us:.2}", case.name);
                continue;
            }
            let us = common::with_tensor_cores(&ctx, tc, || time_us(&ctx, rounds, &bufs));
            if csv {
                println!("{} {mode};{:.2};{:.2};{:.2};{:.2}", case.name, us[0], us[1], us[2], us[3]);
                continue;
            }
            let fl = flops(&case);
            let peak = |i: usize| 100.0 * fl[i] / us[i] / 1e6 / PEAK_TFLOPS;
            let note = if case.mask == Mask::None { "" } else { "  (dense-equivalent)" };
            println!(
                "{:<24} {mode:>4} {:>9.1} {:>7.1} {:>9.1} {:>9.1} {:>9.1}  {:>4.0}% {:>4.0}% {:>4.0}%{note}",
                case.name,
                us[0],
                us[1],
                us[2],
                us[3],
                us.iter().sum::<f64>(),
                peak(0),
                peak(2),
                peak(3)
            );
        }
    }
}
