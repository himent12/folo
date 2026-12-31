//! Paired A/B FlashAttention forward & backward micro-benchmark (F32, F16 non-TC, F16 TC)
//! across FOLO v2 Frontier `AreaAttention`, `AIFI`, and large sequence shapes.

mod common;

use std::time::Instant;

use folo_gpu::kernels::flash_attn::{
    FlashAttnConfig, FlashAttnGradOut, flash_attn_backward, flash_attn_forward,
};
use folo_gpu::{DType, GpuBuffer, GpuContext, GpuOptions};

#[derive(Clone, Copy)]
enum Layout {
    Bnhd,
    Bhnd,
    CausalBhnd,
}

use Layout::*;

const CASES: &[(&str, [usize; 4], Layout)] = &[
    ("AreaAttn 640p  [64, 8, 400,32]", [64, 8, 400, 32], Bnhd),
    ("AreaAttn 768p  [64, 8, 576,32]", [64, 8, 576, 32], Bnhd),
    ("AreaAttn 896p  [64, 8, 784,32]", [64, 8, 784, 32], Bnhd),
    ("AreaAttn l/x   [64,16, 400,32]", [64, 16, 400, 32], Bnhd),
    ("AreaAttn N256  [32, 8, 256,32]", [32, 8, 256, 32], Bnhd),
    ("AIFI 640p      [16, 8, 400,64]", [16, 8, 400, 64], Bnhd),
    ("AIFI 768p      [16, 8, 576,64]", [16, 8, 576, 64], Bnhd),
    ("AIFI l/x 640p  [16,16, 400,64]", [16, 16, 400, 64], Bnhd),
    ("AIFI l/x 896p  [16,16, 784,64]", [16, 16, 784, 64], Bnhd),
    ("Large N1024    [16, 8,1024,64]", [16, 8, 1024, 64], Bnhd),
    ("HD128 N400     [16, 8, 400,128]", [16, 8, 400, 128], Bhnd),
    ("HD128 N1024    [ 8, 8,1024,128]", [8, 8, 1024, 128], Bhnd),
    ("Causal N512    [16, 8, 512,64]", [16, 8, 512, 64], CausalBhnd),
    ("Small N16      [32, 4,  16,32]", [32, 4, 16, 32], Bnhd),
    ("Small N36      [32, 4,  36,48]", [32, 4, 36, 48], Bnhd),
    ("Small N64      [32, 4,  64,48]", [32, 4, 64, 48], Bnhd),
    ("Small N128     [16, 8, 128,64]", [16, 8, 128, 64], Bnhd),
];

#[derive(Default)]
struct BwdBreakdown {
    total_ms: f64,
    dq_ms: f64,
    dkv_ms: f64,
    dq_kern: String,
    dkv_kern: String,
}

fn fill_pseudo_f32(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 9) as f32 / (1u32 << 23) as f32) * 1.4 - 0.7
        })
        .collect()
}

struct Attention {
    cfg: FlashAttnConfig,
    q: GpuBuffer,
    k: GpuBuffer,
    v: GpuBuffer,
    go: GpuBuffer,
    o: GpuBuffer,
    lse: GpuBuffer,
    dq: GpuBuffer,
    dk: GpuBuffer,
    dv: GpuBuffer,
}

impl Attention {
    fn new(ctx: &GpuContext, cfg: FlashAttnConfig, inputs: &[Vec<f32>; 4]) -> Self {
        let up = |vals: &[f32]| match cfg.dtype {
            DType::F32 => ctx.upload(bytemuck::cast_slice(vals)).unwrap(),
            DType::F16 => {
                let b: Vec<u8> = vals.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
                ctx.upload(&b).unwrap()
            }
        };
        let [q, k, v, go] = inputs.each_ref().map(|x| up(x));
        let alloc = || ctx.alloc(cfg.dtype.bytes(inputs[0].len())).unwrap();
        let lse = ctx.alloc(DType::F32.bytes(cfg.b * cfg.heads * cfg.n_q)).unwrap();
        Self { cfg, q, k, v, go, o: alloc(), lse, dq: alloc(), dk: alloc(), dv: alloc() }
    }

    fn forward(&self, ctx: &GpuContext) {
        flash_attn_forward(
            ctx,
            self.q.raw(),
            self.k.raw(),
            self.v.raw(),
            self.o.raw(),
            Some(self.lse.raw()),
            self.cfg,
        )
        .unwrap();
    }

    fn backward(&self, ctx: &GpuContext) {
        let grads =
            FlashAttnGradOut { dq: Some(self.dq.raw()), dk: Some(self.dk.raw()), dv: Some(self.dv.raw()) };
        flash_attn_backward(
            ctx,
            self.q.raw(),
            self.k.raw(),
            self.v.raw(),
            self.o.raw(),
            self.go.raw(),
            self.lse.raw(),
            grads,
            self.cfg,
        )
        .unwrap();
    }
}

fn timed_batch(ctx: &GpuContext, repeats: usize, dispatch: impl Fn()) -> f64 {
    (0..2).for_each(|_| dispatch());
    ctx.sync().unwrap();
    if ctx.profiling() {
        let _ = ctx.profile_take();
    }
    let t0 = Instant::now();
    (0..repeats).for_each(|_| dispatch());
    ctx.sync().unwrap();
    t0.elapsed().as_secs_f64() * 1e3 / repeats as f64
}

fn time_fwd_once(ctx: &GpuContext, repeats: usize, inputs: &Attention, tc: bool) -> f64 {
    common::with_tensor_cores(ctx, tc, || {
        let wall = timed_batch(ctx, repeats, || inputs.forward(ctx));
        if ctx.profiling() {
            ctx.profile_take().iter().map(|r| r.ms).sum::<f64>() / repeats as f64
        } else {
            wall
        }
    })
}

fn time_bwd_once(ctx: &GpuContext, repeats: usize, inputs: &Attention, tc: bool) -> BwdBreakdown {
    common::with_tensor_cores(ctx, tc, || {
        let wall = timed_batch(ctx, repeats, || inputs.backward(ctx));
        if !ctx.profiling() {
            return BwdBreakdown { total_ms: wall, ..Default::default() };
        }
        let mut out = BwdBreakdown::default();
        for r in ctx.profile_take() {
            let ms = r.ms / repeats as f64;
            out.total_ms += ms;
            if r.label.contains("bwd_dq") {
                (out.dq_ms, out.dq_kern) = (out.dq_ms + ms, r.label);
            } else if r.label.contains("bwd_dkv") {
                (out.dkv_ms, out.dkv_kern) = (out.dkv_ms + ms, r.label);
            }
        }
        out
    })
}

fn main() {
    let mut opts = GpuOptions::from_env();
    opts.tensor_cores = Some(true);
    opts.profile = true;
    let Ok(ctx) = GpuContext::with_options(&opts) else {
        eprintln!("skipping flash_attn bench: no GPU adapter");
        return;
    };
    println!("adapter: {}", ctx.summary());
    println!(
        "caps: shader_f16={} tensor_cores={} max_wg_storage={} bytes profiling={}",
        ctx.caps().shader_f16,
        ctx.tensor_cores(),
        ctx.caps().max_workgroup_storage,
        ctx.profiling(),
    );
    if !ctx.caps().shader_f16 || !ctx.tensor_cores() {
        eprintln!("tensor cores unavailable: {}", ctx.tensor_cores_status());
        return;
    }

    let (pairs, repeats) =
        (common::env_usize("FOLO_BENCH_PAIRS", 5).max(1), common::env_usize("FOLO_BENCH_REPEATS", 8).max(1));
    let filter = std::env::var("FOLO_BENCH_FILTER").ok();

    println!(
        "\n{:<32} | {:>7} {:>7} {:>6} | {:>7} {:>7} {:>7} {:>6} {:>6} | {:>6} {:>6} | {:>6} {:>6} | kern",
        "shape",
        "fwd32",
        "fwdTC",
        "fwdX",
        "bwd32",
        "bwdSc",
        "bwdTC",
        "TC/Sc",
        "TC/32",
        "dqSc",
        "dqTC",
        "dkvSc",
        "dkvTC"
    );
    println!("{}", "-".repeat(146));

    for &(label, [b, heads, n, head_dim], layout) in CASES {
        if filter.as_ref().is_some_and(|f| !label.contains(f.as_str())) {
            continue;
        }
        let inputs = [11, 22, 33, 44].map(|seed| fill_pseudo_f32(b * heads * n * head_dim, seed));
        let config = |dtype| FlashAttnConfig {
            b,
            heads,
            n_q: n,
            n_kv: n,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            causal: matches!(layout, CausalBhnd),
            past_len: 0,
            out_bnhd: matches!(layout, Bnhd),
            dtype,
        };
        let full = Attention::new(&ctx, config(DType::F32), &inputs);
        let half = Attention::new(&ctx, config(DType::F16), &inputs);

        // Populate O and LSE so backward runs on realistic finite data.
        full.forward(&ctx);
        half.forward(&ctx);
        ctx.sync().unwrap();

        let (mut s, mut tc_kern) =
            (std::array::from_fn::<_, 9, _>(|_| Vec::with_capacity(pairs)), String::new());
        let (fwd32, fwd_tc) =
            (|| time_fwd_once(&ctx, repeats, &full, false), || time_fwd_once(&ctx, repeats, &half, true));
        let (bwd32, bwd_sc, bwd_tc) = (
            || time_bwd_once(&ctx, repeats, &full, false),
            || time_bwd_once(&ctx, repeats, &half, false),
            || time_bwd_once(&ctx, repeats, &half, true),
        );
        for i in 0..pairs {
            let (f0, f1, r32, rsc, rtc) = if i % 2 == 0 {
                (fwd32(), fwd_tc(), bwd32(), bwd_sc(), bwd_tc())
            } else {
                let (f1, f0, rtc, rsc) = (fwd_tc(), fwd32(), bwd_tc(), bwd_sc());
                (f0, f1, bwd32(), rsc, rtc)
            };
            let vals = [
                f0,
                f1,
                r32.total_ms,
                rsc.total_ms,
                rtc.total_ms,
                rsc.dq_ms,
                rtc.dq_ms,
                rsc.dkv_ms,
                rtc.dkv_ms,
            ];
            s.iter_mut().zip(vals).for_each(|(v, x)| v.push(x));
            tc_kern = format!(
                "{}|{}",
                rtc.dq_kern.replace("flash_attn_bwd_", ""),
                rtc.dkv_kern.replace("flash_attn_bwd_", "")
            );
        }
        let [f32m, ftcm, b32m, bscm, btcm, dqscm, dqtcm, dkvscm, dkvtcm] = s.map(common::median);
        println!(
            "{label:<32} | {f32m:>7.3} {ftcm:>7.3} {:>5.2}x | {b32m:>7.3} {bscm:>7.3} {btcm:>7.3} {:>5.2}x {:>5.2}x | {dqscm:>6.3} {dqtcm:>6.3} | {dkvscm:>6.3} {dkvtcm:>6.3} | {tc_kern}",
            f32m / ftcm,
            bscm / btcm,
            b32m / btcm,
        );
    }
}
