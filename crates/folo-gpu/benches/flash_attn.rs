//! Paired A/B FlashAttention forward & backward micro-benchmark (F32, F16 non-TC, F16 TC)
//! across FOLO v2 Frontier `AreaAttention`, `AIFI`, and large sequence shapes.

mod common;

use std::time::Instant;

use folo_gpu::kernels::flash_attn::{
    FlashAttnConfig, FlashAttnGradOut, flash_attn_backward, flash_attn_forward,
};
use folo_gpu::{DType, GpuContext, GpuOptions};

struct Case {
    label: &'static str,
    b: usize,
    heads: usize,
    n: usize,
    hd: usize,
    causal: bool,
    out_bnhd: bool,
}

const CASES: &[Case] = &[
    Case {
        label: "AreaAttn 640p  [64, 8, 400,32]",
        b: 64,
        heads: 8,
        n: 400,
        hd: 32,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "AreaAttn 768p  [64, 8, 576,32]",
        b: 64,
        heads: 8,
        n: 576,
        hd: 32,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "AreaAttn 896p  [64, 8, 784,32]",
        b: 64,
        heads: 8,
        n: 784,
        hd: 32,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "AreaAttn l/x   [64,16, 400,32]",
        b: 64,
        heads: 16,
        n: 400,
        hd: 32,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "AreaAttn N256  [32, 8, 256,32]",
        b: 32,
        heads: 8,
        n: 256,
        hd: 32,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "AIFI 640p      [16, 8, 400,64]",
        b: 16,
        heads: 8,
        n: 400,
        hd: 64,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "AIFI 768p      [16, 8, 576,64]",
        b: 16,
        heads: 8,
        n: 576,
        hd: 64,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "AIFI l/x 640p  [16,16, 400,64]",
        b: 16,
        heads: 16,
        n: 400,
        hd: 64,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "AIFI l/x 896p  [16,16, 784,64]",
        b: 16,
        heads: 16,
        n: 784,
        hd: 64,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "Large N1024    [16, 8,1024,64]",
        b: 16,
        heads: 8,
        n: 1024,
        hd: 64,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "HD128 N400     [16, 8, 400,128]",
        b: 16,
        heads: 8,
        n: 400,
        hd: 128,
        causal: false,
        out_bnhd: false,
    },
    Case {
        label: "HD128 N1024    [ 8, 8,1024,128]",
        b: 8,
        heads: 8,
        n: 1024,
        hd: 128,
        causal: false,
        out_bnhd: false,
    },
    Case {
        label: "Causal N512    [16, 8, 512,64]",
        b: 16,
        heads: 8,
        n: 512,
        hd: 64,
        causal: true,
        out_bnhd: false,
    },
    Case {
        label: "Small N16      [32, 4,  16,32]",
        b: 32,
        heads: 4,
        n: 16,
        hd: 32,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "Small N36      [32, 4,  36,48]",
        b: 32,
        heads: 4,
        n: 36,
        hd: 48,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "Small N64      [32, 4,  64,48]",
        b: 32,
        heads: 4,
        n: 64,
        hd: 48,
        causal: false,
        out_bnhd: true,
    },
    Case {
        label: "Small N128     [16, 8, 128,64]",
        b: 16,
        heads: 8,
        n: 128,
        hd: 64,
        causal: false,
        out_bnhd: true,
    },
];

#[derive(Default, Clone)]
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

fn upload_tensor(ctx: &GpuContext, vals: &[f32], dtype: DType) -> folo_gpu::GpuBuffer {
    match dtype {
        DType::F32 => ctx.upload(bytemuck::cast_slice(vals)).unwrap(),
        DType::F16 => {
            let bytes: Vec<u8> = vals.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
            ctx.upload(&bytes).unwrap()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn time_bwd_once(
    ctx: &GpuContext,
    repeats: usize,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    o: &wgpu::Buffer,
    go: &wgpu::Buffer,
    lse: &wgpu::Buffer,
    dq: &wgpu::Buffer,
    dk: &wgpu::Buffer,
    dv: &wgpu::Buffer,
    cfg: FlashAttnConfig,
    tc: bool,
) -> BwdBreakdown {
    common::with_tensor_cores(ctx, tc, || {
        // Warmup.
        for _ in 0..2 {
            flash_attn_backward(
                ctx,
                q,
                k,
                v,
                o,
                go,
                lse,
                FlashAttnGradOut { dq: Some(dq), dk: Some(dk), dv: Some(dv) },
                cfg,
            )
            .unwrap();
        }
        ctx.sync().unwrap();
        let use_ts = ctx.profiling();
        if use_ts {
            let _ = ctx.profile_take();
        }
        let t0 = Instant::now();
        for _ in 0..repeats {
            flash_attn_backward(
                ctx,
                q,
                k,
                v,
                o,
                go,
                lse,
                FlashAttnGradOut { dq: Some(dq), dk: Some(dk), dv: Some(dv) },
                cfg,
            )
            .unwrap();
        }
        ctx.sync().unwrap();
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3 / repeats as f64;
        if !use_ts {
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

#[allow(clippy::too_many_arguments)]
fn time_fwd_once(
    ctx: &GpuContext,
    repeats: usize,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    o: &wgpu::Buffer,
    lse: &wgpu::Buffer,
    cfg: FlashAttnConfig,
    tc: bool,
) -> f64 {
    common::with_tensor_cores(ctx, tc, || {
        for _ in 0..2 {
            flash_attn_forward(ctx, q, k, v, o, Some(lse), cfg).unwrap();
        }
        ctx.sync().unwrap();
        let use_ts = ctx.profiling();
        if use_ts {
            let _ = ctx.profile_take();
        }
        let t0 = Instant::now();
        for _ in 0..repeats {
            flash_attn_forward(ctx, q, k, v, o, Some(lse), cfg).unwrap();
        }
        ctx.sync().unwrap();
        if use_ts {
            ctx.profile_take().iter().map(|r| r.ms).sum::<f64>() / repeats as f64
        } else {
            t0.elapsed().as_secs_f64() * 1e3 / repeats as f64
        }
    })
}

fn median_f64(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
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

    for c in CASES {
        if let Some(f) = &filter
            && !c.label.contains(f.as_str())
        {
            continue;
        }
        let elems = c.b * c.heads * c.n * c.hd;
        let lse_elems = c.b * c.heads * c.n;
        let q_v = fill_pseudo_f32(elems, 11);
        let k_v = fill_pseudo_f32(elems, 22);
        let v_v = fill_pseudo_f32(elems, 33);
        let go_v = fill_pseudo_f32(elems, 44);

        let mk_cfg = |dtype| FlashAttnConfig {
            b: c.b,
            heads: c.heads,
            n_q: c.n,
            n_kv: c.n,
            head_dim: c.hd,
            scale: (c.hd as f32).powf(-0.5),
            causal: c.causal,
            past_len: 0,
            out_bnhd: c.out_bnhd,
            dtype,
        };

        // F32 buffers.
        let cfg32 = mk_cfg(DType::F32);
        let (q32, k32, v32, go32) = (
            upload_tensor(&ctx, &q_v, DType::F32),
            upload_tensor(&ctx, &k_v, DType::F32),
            upload_tensor(&ctx, &v_v, DType::F32),
            upload_tensor(&ctx, &go_v, DType::F32),
        );
        let o32 = ctx.alloc(DType::F32.bytes(elems)).unwrap();
        let lse32 = ctx.alloc(DType::F32.bytes(lse_elems)).unwrap();
        let dq32 = ctx.alloc(DType::F32.bytes(elems)).unwrap();
        let dk32 = ctx.alloc(DType::F32.bytes(elems)).unwrap();
        let dv32 = ctx.alloc(DType::F32.bytes(elems)).unwrap();

        // F16 buffers.
        let cfg16 = mk_cfg(DType::F16);
        let (q16, k16, v16, go16) = (
            upload_tensor(&ctx, &q_v, DType::F16),
            upload_tensor(&ctx, &k_v, DType::F16),
            upload_tensor(&ctx, &v_v, DType::F16),
            upload_tensor(&ctx, &go_v, DType::F16),
        );
        let o16 = ctx.alloc(DType::F16.bytes(elems)).unwrap();
        let lse16 = ctx.alloc(DType::F32.bytes(lse_elems)).unwrap();
        let dq16 = ctx.alloc(DType::F16.bytes(elems)).unwrap();
        let dk16 = ctx.alloc(DType::F16.bytes(elems)).unwrap();
        let dv16 = ctx.alloc(DType::F16.bytes(elems)).unwrap();

        // Populate O and LSE so backward runs on realistic finite data.
        flash_attn_forward(&ctx, q32.raw(), k32.raw(), v32.raw(), o32.raw(), Some(lse32.raw()), cfg32)
            .unwrap();
        flash_attn_forward(&ctx, q16.raw(), k16.raw(), v16.raw(), o16.raw(), Some(lse16.raw()), cfg16)
            .unwrap();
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

        for i in 0..pairs {
            if i % 2 == 0 {
                f32_s.push(time_fwd_once(
                    &ctx,
                    repeats,
                    q32.raw(),
                    k32.raw(),
                    v32.raw(),
                    o32.raw(),
                    lse32.raw(),
                    cfg32,
                    false,
                ));
                ftc_s.push(time_fwd_once(
                    &ctx,
                    repeats,
                    q16.raw(),
                    k16.raw(),
                    v16.raw(),
                    o16.raw(),
                    lse16.raw(),
                    cfg16,
                    true,
                ));
                let r32 = time_bwd_once(
                    &ctx,
                    repeats,
                    q32.raw(),
                    k32.raw(),
                    v32.raw(),
                    o32.raw(),
                    go32.raw(),
                    lse32.raw(),
                    dq32.raw(),
                    dk32.raw(),
                    dv32.raw(),
                    cfg32,
                    false,
                );
                let rsc = time_bwd_once(
                    &ctx,
                    repeats,
                    q16.raw(),
                    k16.raw(),
                    v16.raw(),
                    o16.raw(),
                    go16.raw(),
                    lse16.raw(),
                    dq16.raw(),
                    dk16.raw(),
                    dv16.raw(),
                    cfg16,
                    false,
                );
                let rtc = time_bwd_once(
                    &ctx,
                    repeats,
                    q16.raw(),
                    k16.raw(),
                    v16.raw(),
                    o16.raw(),
                    go16.raw(),
                    lse16.raw(),
                    dq16.raw(),
                    dk16.raw(),
                    dv16.raw(),
                    cfg16,
                    true,
                );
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
            } else {
                ftc_s.push(time_fwd_once(
                    &ctx,
                    repeats,
                    q16.raw(),
                    k16.raw(),
                    v16.raw(),
                    o16.raw(),
                    lse16.raw(),
                    cfg16,
                    true,
                ));
                f32_s.push(time_fwd_once(
                    &ctx,
                    repeats,
                    q32.raw(),
                    k32.raw(),
                    v32.raw(),
                    o32.raw(),
                    lse32.raw(),
                    cfg32,
                    false,
                ));
                let rtc = time_bwd_once(
                    &ctx,
                    repeats,
                    q16.raw(),
                    k16.raw(),
                    v16.raw(),
                    o16.raw(),
                    go16.raw(),
                    lse16.raw(),
                    dq16.raw(),
                    dk16.raw(),
                    dv16.raw(),
                    cfg16,
                    true,
                );
                let rsc = time_bwd_once(
                    &ctx,
                    repeats,
                    q16.raw(),
                    k16.raw(),
                    v16.raw(),
                    o16.raw(),
                    go16.raw(),
                    lse16.raw(),
                    dq16.raw(),
                    dk16.raw(),
                    dv16.raw(),
                    cfg16,
                    false,
                );
                let r32 = time_bwd_once(
                    &ctx,
                    repeats,
                    q32.raw(),
                    k32.raw(),
                    v32.raw(),
                    o32.raw(),
                    go32.raw(),
                    lse32.raw(),
                    dq32.raw(),
                    dk32.raw(),
                    dv32.raw(),
                    cfg32,
                    false,
                );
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
        }

        let (f32m, ftcm) = (median_f64(f32_s), median_f64(ftc_s));
        let (b32m, bscm, btcm) = (median_f64(b32_s), median_f64(bsc_s), median_f64(btc_s));
        let (dqscm, dqtcm, dkvscm, dkvtcm) =
            (median_f64(dq_sc), median_f64(dq_tc), median_f64(dkv_sc), median_f64(dkv_tc));
        println!(
            "{:<32} | {:>7.3} {:>7.3} {:>5.2}x | {:>7.3} {:>7.3} {:>7.3} {:>5.2}x {:>5.2}x | {:>6.3} {:>6.3} | {:>6.3} {:>6.3} | {}",
            c.label,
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
