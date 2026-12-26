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

fn upload_tensor(ctx: &GpuContext, vals: &[f32], dtype: DType) -> GpuBuffer {
    match dtype {
        DType::F32 => ctx.upload(bytemuck::cast_slice(vals)).unwrap(),
        DType::F16 => {
            let bytes: Vec<u8> = vals.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
            ctx.upload(&bytes).unwrap()
        }
    }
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
        let [q, k, v, go] = inputs.each_ref().map(|v| upload_tensor(ctx, v, cfg.dtype));
        let alloc = || ctx.alloc(cfg.dtype.bytes(inputs[0].len())).unwrap();
        Self {
            cfg,
            q,
            k,
            v,
            go,
            o: alloc(),
            lse: ctx.alloc(DType::F32.bytes(cfg.b * cfg.heads * cfg.n_q)).unwrap(),
            dq: alloc(),
            dk: alloc(),
            dv: alloc(),
        }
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

// Flush warm-up work and timestamps before timing exactly one batch of dispatches.
fn timed_batch(ctx: &GpuContext, repeats: usize, dispatch: impl Fn()) -> f64 {
    for _ in 0..2 {
        dispatch();
    }
    ctx.sync().unwrap();
    if ctx.profiling() {
        let _ = ctx.profile_take();
    }
    let t0 = Instant::now();
    for _ in 0..repeats {
        dispatch();
    }
    ctx.sync().unwrap();
    t0.elapsed().as_secs_f64() * 1e3 / repeats as f64
}

fn time_fwd_once(ctx: &GpuContext, repeats: usize, inputs: &Attention, tc: bool) -> f64 {
    common::with_tensor_cores(ctx, tc, || {
        let wall_ms = timed_batch(ctx, repeats, || inputs.forward(ctx));
        if ctx.profiling() {
            ctx.profile_take().iter().map(|r| r.ms).sum::<f64>() / repeats as f64
        } else {
            wall_ms
        }
    })
}

fn time_bwd_once(ctx: &GpuContext, repeats: usize, inputs: &Attention, tc: bool) -> BwdBreakdown {
    common::with_tensor_cores(ctx, tc, || {
        let wall_ms = timed_batch(ctx, repeats, || inputs.backward(ctx));
        if !ctx.profiling() {
            return BwdBreakdown { total_ms: wall_ms, ..Default::default() };
        }
        let rows = ctx.profile_take();
        let mut out = BwdBreakdown::default();
        for r in rows {
            let ms = r.ms / repeats as f64;
            out.total_ms += ms;
            if r.label.contains("bwd_dq") {
                out.dq_ms += ms;
                out.dq_kern = r.label;
            } else if r.label.contains("bwd_dkv") {
                out.dkv_ms += ms;
                out.dkv_kern = r.label;
            }
        }
        out
    })
}

fn main() {
    let mut opts = GpuOptions::from_env();
    opts.tensor_cores = true;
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

    let pairs: usize =
        std::env::var("FOLO_BENCH_PAIRS").ok().and_then(|v| v.parse().ok()).unwrap_or(5).max(1);
    let repeats: usize =
        std::env::var("FOLO_BENCH_REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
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

        // Paired interleaved rounds.
        let (mut f32_s, mut ftc_s) = (Vec::with_capacity(pairs), Vec::with_capacity(pairs));
        let (mut b32_s, mut bsc_s, mut btc_s) =
            (Vec::with_capacity(pairs), Vec::with_capacity(pairs), Vec::with_capacity(pairs));
        let (mut dq_sc, mut dq_tc, mut dkv_sc, mut dkv_tc) = (
            Vec::with_capacity(pairs),
            Vec::with_capacity(pairs),
            Vec::with_capacity(pairs),
            Vec::with_capacity(pairs),
        );
        let mut tc_kern = String::new();

        let fwd32 = || time_fwd_once(&ctx, repeats, &full, false);
        let fwd_tc = || time_fwd_once(&ctx, repeats, &half, true);
        let bwd32 = || time_bwd_once(&ctx, repeats, &full, false);
        let bwd_sc = || time_bwd_once(&ctx, repeats, &half, false);
        let bwd_tc = || time_bwd_once(&ctx, repeats, &half, true);
        for i in 0..pairs {
            let (r32, rsc, rtc) = if i % 2 == 0 {
                f32_s.push(fwd32());
                ftc_s.push(fwd_tc());
                (bwd32(), bwd_sc(), bwd_tc())
            } else {
                ftc_s.push(fwd_tc());
                f32_s.push(fwd32());
                let rtc = bwd_tc();
                let rsc = bwd_sc();
                (bwd32(), rsc, rtc)
            };
            b32_s.push(r32.total_ms);
            bsc_s.push(rsc.total_ms);
            btc_s.push(rtc.total_ms);
            dq_sc.push(rsc.dq_ms);
            dq_tc.push(rtc.dq_ms);
            dkv_sc.push(rsc.dkv_ms);
            dkv_tc.push(rtc.dkv_ms);
            tc_kern = format!(
                "{}|{}",
                rtc.dq_kern.replace("flash_attn_bwd_", ""),
                rtc.dkv_kern.replace("flash_attn_bwd_", "")
            );
        }

        let (f32m, ftcm) = (common::median(f32_s), common::median(ftc_s));
        let (b32m, bscm, btcm) = (common::median(b32_s), common::median(bsc_s), common::median(btc_s));
        let (dqscm, dqtcm, dkvscm, dkvtcm) =
            (common::median(dq_sc), common::median(dq_tc), common::median(dkv_sc), common::median(dkv_tc));
        println!(
            "{:<32} | {:>7.3} {:>7.3} {:>5.2}x | {:>7.3} {:>7.3} {:>7.3} {:>5.2}x {:>5.2}x | {:>6.3} {:>6.3} | {:>6.3} {:>6.3} | {}",
            label,
            f32m,
            ftcm,
            f32m / ftcm,
            b32m,
            bscm,
            btcm,
            bscm / btcm,
            b32m / btcm,
            dqscm,
            dqtcm,
            dkvscm,
            dkvtcm,
            tc_kern
        );
    }
}
