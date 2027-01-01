//! Small convolutions of FOLO-n at batch 1 in F16: short tensor-core tiles, the wide ones, or the ordinary kernel
//! (`cargo bench -p folo-gpu --bench small_layers`).
//!
//! The rows are the layers of one 640x640 prediction whose tile `coop::pick_config_forward` changes. `today` has the
//! wide tiles, `tile` the short ones, `plain` is the ordinary kernel, and `control` is `today` once more. Each form has
//! a device context of its own, so the control also has compiled pipelines and buffers of its own.
//!
//! Each row replays one recorded chain of a layer. Every layer reads the buffer that the one before wrote, so wgpu
//! puts a barrier between them, as in the model. The bench stops if the forms do not calculate the same values, or if
//! `today` and `tile` run the same step.
//!
//! Lines for a script: `plan;layers;rounds;blocks` (blocks per layer), `form;LAYER;COUNT;FORM;steps = workgroups`,
//! `block;LAYER;COUNT;ROUND;POSITION;FORM;us per layer` for each timed block, and `done;blocks` at the end.
//! `encode;LAYER;FORM;us per layer` is the CPU's part: where it comes near the whole time, the GPU was waiting.
//!
//! An argument keeps only the rows whose name contains it. `FOLO_BENCH_ORDER` (0 to 3) picks which form is set up
//! first and where the balanced order of the timed blocks starts. `FOLO_BENCH_FULL=1` calculates the two small
//! layers of the box branch on the whole map, as a model with its full output does. Without tensor cores the bench
//! ends with an error. `FOLO_BENCH_TRIAL=1` runs it anyway, to try the output: all forms are then the ordinary
//! kernel.

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_gpu::kernels::conv::{self, Conv2dDesc, ConvInput};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, Frozen, GpuContext, GpuTensor, TracedOp, UnaryOp};

/// `(name, kernel, input channels, output channels, side of the map, listed pixels, how many of them one picture
/// needs)`. A prediction calculates the second layer of the box branch only at listed pixels, at most this many.
type Layer = (&'static str, usize, usize, usize, usize, Option<usize>, usize);
const LAYERS: [Layer; 9] = [
    ("3x3 32-16 80x80", 3, 32, 16, 80, None, 2),
    ("3x3 16-32 80x80", 3, 16, 32, 80, None, 2),
    ("3x3 32-32 40x40", 3, 32, 32, 40, None, 4),
    ("3x3 64-32 40x40", 3, 64, 32, 40, None, 2),
    ("1x1 64-32 40x40", 1, 64, 32, 40, None, 2),
    ("box 64-24 80x80", 3, 64, 24, 80, None, 1),
    ("box 24-32 80x80", 3, 24, 32, 80, Some(1024), 1),
    ("box 128-24 40x40", 3, 128, 24, 40, None, 1),
    ("box 24-32 40x40", 3, 24, 32, 40, Some(512), 1),
];
/// Layers in one recorded chain. Even, so that the next replay reads what this one wrote last.
const CHAIN: usize = 32;
const FORMS: [&str; 4] = ["today", "tile", "plain", "control"];
/// Each form stands in each place once and follows each other form once.
const ORDERS: [[usize; 4]; 4] = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];

/// A recorded chain, the steps of its first layer, and the last output.
struct Chain {
    plan: Frozen,
    /// Keeps the chain's buffers out of the pool.
    _tensors: Vec<GpuTensor>,
    steps: String,
    output: Vec<f32>,
}

fn record(ctx: &GpuContext, layer: &Layer, form: &str) -> Chain {
    let &(_, kernel, c_in, c_out, side, sites, _) = layer;
    let (k, pixels) = (c_in * kernel * kernel, side * side);
    let win = Window2d::square(kernel, 1, kernel / 2);
    let (act, dtype) = (UnaryOp::Silu, DType::F16);
    let d = Conv2dDesc { n: 1, c_in, h: side, w: side, c_out, groups: 1, win, act, dtype };
    let rng = &mut Rng::seed(7);
    let mut upload = |n: usize, range: f32| {
        let data: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * range).collect();
        GpuTensor::from_slice(ctx, &data, &[n]).unwrap().to_dtype(dtype).unwrap()
    };
    // Small enough weights that the values neither grow nor vanish along the chain.
    let (weight, bias) = (upload(c_out * k, 2.0 / (k as f32).sqrt()), upload(c_out, 1.0));
    let maps = [0; 2].map(|_| upload(c_in.max(c_out) * pixels, 1.0));
    // The number of listed pixels, then the pixels, as the bits of a u32 each.
    let list = sites.map(|cap| {
        let words = std::iter::once(cap).chain((0..cap).map(|i| i * pixels / cap));
        let words: Vec<f32> = words.map(|v| f32::from_bits(v as u32)).collect();
        (cap, GpuTensor::from_slice(ctx, &words, &[words.len()]).unwrap())
    });
    ctx.set_tensor_cores(form != "plain");
    ctx.set_wide_conv_tiles(form != "tile");
    ctx.trace_begin();
    for i in 0..CHAIN {
        let (x, w, b, y) = (maps[i % 2].raw(), weight.raw(), Some(bias.raw()), maps[(i + 1) % 2].raw());
        if let Some((cap, list)) = &list {
            let at = ConvInput { offset: 0, n_stride: c_in * pixels };
            conv::conv2d_sites(ctx, &d, (x, at), w, b, list.raw(), *cap, y).unwrap();
        } else {
            conv::conv2d(ctx, &d, x, w, b, y).unwrap();
        }
    }
    let ops = ctx.trace_end();
    let steps = ops[..ops.len() / CHAIN].iter().map(describe).collect::<Vec<_>>().join(" + ");
    let (plan, output) = (ctx.freeze(&ops).unwrap(), maps[CHAIN % 2].to_vec().unwrap());
    let _tensors = maps.into_iter().chain([weight, bias]).chain(list.map(|(_, list)| list)).collect();
    Chain { plan, _tensors, steps, output }
}

/// Kernel, tile and workgroups of a step.
fn describe(op: &TracedOp) -> String {
    let size = |key: &str| op.spec.split(' ').find_map(|p| p.strip_prefix(key));
    let tile = match (size("BM="), size("BN="), size("BK=")) {
        (Some(m), Some(n), Some(k)) => format!(" {m}x{n}x{k}"),
        _ => String::new(),
    };
    format!("{}{tile} = {}", op.name, op.groups.iter().product::<u32>())
}

fn main() {
    let begin = Instant::now();
    let first = common::env_usize("FOLO_BENCH_ORDER", 0) % ORDERS.len();
    let rounds = common::env_usize("FOLO_BENCH_ROUNDS", 12).max(1);
    let repeats = common::env_usize("FOLO_BENCH_REPEATS", 32).max(1);
    let trial = common::env_usize("FOLO_BENCH_TRIAL", 0) == 1;
    let only = std::env::args().skip(1).find(|a| !a.starts_with('-')).unwrap_or_default();
    let full = common::env_usize("FOLO_BENCH_FULL", 0) == 1;
    let layers = LAYERS.map(|l| if full { (l.0, l.1, l.2, l.3, l.4, None, l.6) } else { l });
    let layers: Vec<&Layer> = layers.iter().filter(|l| l.0.contains(&only)).collect();
    let mut contexts = [const { None }; 4];
    for form in ORDERS[first] {
        let Some(ctx) = common::init_ctx("small_layers") else { std::process::exit(1) };
        if !ctx.tensor_cores() && !(trial && ctx.caps().shader_f16) {
            eprintln!("small_layers needs tensor cores, and they are {}", ctx.tensor_cores_status());
            std::process::exit(1);
        }
        contexts[form] = Some(ctx);
    }
    let contexts = contexts.map(|ctx| ctx.expect("every order names all forms"));
    let _guard = folo_core::no_grad();

    println!("\nF16, batch 1, {CHAIN} layers in a chain, {repeats} times per block, order {first}");
    println!("small box layers: {}", if full { "the whole map" } else { "only listed pixels" });
    println!("plan;layers={};rounds={rounds};blocks={}", layers.len(), rounds * FORMS.len());
    let mut table = Vec::new();
    for layer in &layers {
        let (name, count) = (layer.0, layer.6);
        let mut chains = [const { None }; 4];
        for form in ORDERS[first] {
            chains[form] = Some(record(&contexts[form], layer, FORMS[form]));
        }
        let chains = chains.map(|chain| chain.expect("every order names all forms"));
        for (form, chain) in FORMS.iter().zip(&chains) {
            println!("form;{name};{count};{form};{}", chain.steps);
            let off = chain.output.iter().zip(&chains[0].output).map(|(a, b)| (a - b).abs());
            let off = off.fold(0.0, |m: f32, v| if v.is_nan() { f32::INFINITY } else { m.max(v) });
            assert!(off < 0.02, "{name}: {form} is off by {off}");
        }
        assert!(trial || chains[0].steps != chains[1].steps, "{name}: the tile is the same");
        assert_eq!(chains[0].steps, chains[3].steps, "{name}: the control is another step");

        let (mut samples, mut encode) = ([const { Vec::new() }; 4], [0.0; 4]);
        for round in 0..rounds {
            for (position, form) in ORDERS[(first + round) % ORDERS.len()].into_iter().enumerate() {
                let (ctx, plan) = (&contexts[form], &chains[form].plan);
                let run = |n| (0..n).for_each(|_| ctx.replay_frozen(plan));
                let us = |t: Instant| t.elapsed().as_secs_f64() * 1e6 / (repeats * CHAIN) as f64;
                run(repeats.min(4));
                ctx.sync().unwrap();
                let start = Instant::now();
                run(repeats);
                encode[form] += us(start) / rounds as f64;
                ctx.sync().unwrap();
                let time = us(start);
                println!("block;{name};{count};{round};{position};{};{time:.5}", FORMS[form]);
                samples[form].push(time);
            }
        }
        for (form, us) in FORMS.iter().zip(encode) {
            println!("encode;{name};{form};{us:.5}");
        }
        table.push((name, count, samples.map(common::median)));
    }
    println!("done;blocks={}", layers.len() * rounds * FORMS.len());

    println!("\nmedian us per layer");
    println!("{:<18} {:>3} {:>8} {:>8} {:>8} {:>8}", "layer", "x", "today", "tile", "plain", "control");
    for (name, count, [today, tile, plain, control]) in table {
        println!("{name:<18} {count:>3} {today:>8.2} {tile:>8.2} {plain:>8.2} {control:>8.2}");
    }
    println!("{:.1} s in all", begin.elapsed().as_secs_f64());
}
