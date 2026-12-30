//! End-to-end training throughput, peak pooled GPU memory and result fingerprints of the native
//! `folo-world` trainers: [`WorldTrainer`] (pixel, gradient accumulation, BPTT memory, latent),
//! [`WorldVaeTrainer`] and [`ValueHeadTrainer`].
//!
//! Every case prints one line with the median milliseconds per optimizer step over the measured
//! epochs (data loading included), the peak pooled GPU memory, how often the host waited for the GPU
//! per step, and an FNV-1a fingerprint of the reported losses and final weights. To compare two
//! revisions, build this bench in both, alternate the two binaries and compare the fingerprints. GPU
//! U-Net training is not reproducible from run to run, so compare its fingerprints with `--cpu`.
//!
//! `cargo bench -p folo-world --bench training` runs on the GPU when one is available. Pass
//! `--cpu` for the CPU cases, or a substring such as `unet` or `vae` to select cases.

mod common;

use std::cell::LazyCell;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use folo_api::WorldEvent;
use folo_core::rng::Rng;
use folo_core::{DType, Device};
use folo_data::Split;
use folo_data::world::{
    FrameCodec, PolicyKind, WorldDataset, WorldSynthConfig, open_world, write_world_synth,
};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::train::{LatentEpisodeCache, ValueHeadTrainConfig, ValueHeadTrainer};
use folo_world::vae::{VaeUpsample, WorldVaeTrainConfig, WorldVaeTrainer};
use folo_world::{
    WorldActionConfig, WorldModelConfig, WorldScale, WorldTrainConfig, WorldTrainer, WorldVae,
    WorldVaeConfig, WorldValueHeadConfig,
};

use common::{d8c8_vae_cfg, median_f64, nano_pixel_cfg, prep_eval, synth_arena_dataset, to_cpu_f32};

type LazyDataset<'a> = LazyCell<Arc<dyn WorldDataset>, Box<dyn FnOnce() -> Arc<dyn WorldDataset> + 'a>>;

struct Fingerprint(u64);

impl Fingerprint {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn feed(&mut self, vals: impl IntoIterator<Item = f32>) {
        for v in vals {
            self.0 = (self.0 ^ u64::from(v.to_bits())).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn feed_module(&mut self, m: &dyn Module) {
        for nt in m.named_tensors() {
            self.feed(to_cpu_f32(&nt.tensor));
        }
    }
}

struct Bench {
    dev: Device,
    filter: Option<String>,
    epochs: u32,
}

impl Bench {
    fn wants(&self, label: &str) -> bool {
        self.filter.as_ref().is_none_or(|f| label.contains(f.as_str()))
    }

    fn reset_peak(&self) {
        if let Some(ctx) = folo_gpu::context_for(self.dev) {
            ctx.sync().unwrap();
            ctx.trim_pool();
            ctx.reset_peak_memory();
        }
    }

    /// Times the host has waited for the GPU since the process started.
    fn waits(&self) -> u64 {
        folo_gpu::context_for(self.dev).map_or(0, |ctx| {
            let work = ctx.work_stats();
            work.spin_waits + work.blocked_waits
        })
    }

    /// `epoch_s` holds one duration per epoch. The first one also pays for pipeline compilation. `waits`
    /// covers all epochs.
    fn report(&self, label: &str, epoch_s: &[f64], steps_per_epoch: usize, waits: u64, fp: &Fingerprint) {
        let peak = folo_gpu::context_for(self.dev)
            .map_or(0.0, |c| c.pool_stats().peak_live_bytes as f64 / (1u64 << 20) as f64);
        let mut ms: Vec<f64> = epoch_s[1..].iter().map(|s| s * 1000.0 / steps_per_epoch as f64).collect();
        println!(
            "{label:<30} | {:8.3} ms/step | peak {peak:7.1} MiB | waits {:6.2} | fp={:016x}",
            median_f64(&mut ms),
            waits as f64 / (epoch_s.len() * steps_per_epoch) as f64,
            fp.0
        );
    }

    fn world(
        &self,
        label: &str,
        ds: &Arc<dyn WorldDataset>,
        vae: Option<&WorldVae>,
        tweak: impl FnOnce(&mut WorldTrainConfig),
    ) {
        if !self.wants(label) {
            return;
        }
        let mut cfg = WorldTrainConfig {
            epochs: self.epochs,
            batch_size: 16,
            warmup_iters: 4,
            eval_every: 0,
            seed: 77,
            device: self.dev,
            cache_ram: true,
            ..WorldTrainConfig::default()
        };
        tweak(&mut cfg);
        let bptt = cfg.bptt_steps;
        let windows: usize = (0..ds.len()).map(|ep| ds.episode_len(ep) - bptt).sum();
        let steps = windows.div_ceil(cfg.batch_size).div_ceil(cfg.grad_accum_steps);
        self.reset_peak();
        let trainer = match vae {
            Some(v) => WorldTrainer::new_latent(cfg, v.clone_weights().unwrap(), ds.clone(), None),
            None => WorldTrainer::new(cfg, ds.clone(), None),
        };
        let log = Arc::new(Mutex::new((Vec::new(), Vec::new())));
        let sink = log.clone();
        let mut trainer = trainer.unwrap().with_event_callback(move |e| {
            let mut log = sink.lock().unwrap();
            match e {
                WorldEvent::Epoch(e) => log.0.push(e.duration_s),
                WorldEvent::Step(s) => log.1.extend([s.loss.flow, s.loss.reward, s.loss.done, s.loss.total]),
                _ => {}
            }
        });
        let waits = self.waits();
        trainer.train().unwrap();
        let waits = self.waits() - waits;
        let (epoch_s, losses) = std::mem::take(&mut *log.lock().unwrap());
        let mut fp = Fingerprint::new();
        fp.feed(losses);
        fp.feed_module(trainer.model());
        if let Some(ema) = trainer.ema_model() {
            fp.feed_module(ema);
        }
        self.report(label, &epoch_s, steps, waits, &fp);
    }

    fn vae(&self, label: &str, ds: &Arc<dyn WorldDataset>, cfg: WorldVaeConfig, batch: usize, amp: bool) {
        if !self.wants(label) {
            return;
        }
        let frames: usize = (0..ds.len()).map(|ep| ds.episode_len(ep)).sum();
        let cfg = WorldVaeTrainConfig {
            vae: cfg,
            image_size: ds.episode_resolution(0),
            epochs: self.epochs,
            batch_size: batch,
            warmup_iters: 4,
            amp,
            eval_every: 0,
            seed: 78,
            device: self.dev,
            ..WorldVaeTrainConfig::default()
        };
        self.reset_peak();
        let log = Arc::new(Mutex::new((Vec::new(), Vec::new())));
        let sink = log.clone();
        let mut trainer =
            WorldVaeTrainer::new(cfg, ds.clone(), None).unwrap().with_event_callback(move |e| {
                let mut log = sink.lock().unwrap();
                log.0.push(e.duration_s);
                log.1.extend([e.train_loss.unwrap_or(f32::NAN), e.train_psnr.unwrap_or(f32::NAN)]);
            });
        let waits = self.waits();
        let summary = trainer.train().unwrap();
        let waits = self.waits() - waits;
        let (epoch_s, losses) = std::mem::take(&mut *log.lock().unwrap());
        let mut fp = Fingerprint::new();
        fp.feed(losses);
        fp.feed([summary.latent_scale]);
        fp.feed_module(trainer.model());
        if let Some(ema) = trainer.ema_model() {
            fp.feed_module(ema);
        }
        self.report(label, &epoch_s, frames.div_ceil(batch), waits, &fp);
    }

    fn latent_cache(&self, label: &str, ds: &dyn WorldDataset, vae: &WorldVae, batch: usize) {
        if !self.wants(label) {
            return;
        }
        // Encoding starts a new batch at every episode.
        let batches: usize = (0..ds.len()).map(|ep| ds.episode_len(ep).div_ceil(batch)).sum();
        self.reset_peak();
        let mut fp = Fingerprint::new();
        let mut times = Vec::new();
        let waits = self.waits();
        for _ in 0..self.epochs {
            let t0 = Instant::now();
            let cache = LatentEpisodeCache::build(ds, vae, ds.episode_resolution(0), batch).unwrap();
            times.push(t0.elapsed().as_secs_f64());
            for ep in 0..cache.len() {
                fp.feed(cache.episode(ep).unwrap().latents.iter().copied());
            }
        }
        self.report(label, &times, batches, self.waits() - waits, &fp);
    }

    fn vae_eval(&self, label: &str, ds: &Arc<dyn WorldDataset>, cfg: WorldVaeConfig, batch: usize) {
        if !self.wants(label) {
            return;
        }
        let frames: usize = (0..ds.len()).map(|ep| ds.episode_len(ep)).sum();
        let cfg = WorldVaeTrainConfig {
            vae: cfg,
            image_size: ds.episode_resolution(0),
            batch_size: batch,
            seed: 78,
            device: self.dev,
            ..WorldVaeTrainConfig::default()
        };
        self.reset_peak();
        let trainer = WorldVaeTrainer::new(cfg, ds.clone(), None).unwrap();
        let mut fp = Fingerprint::new();
        let mut times = Vec::new();
        let waits = self.waits();
        for _ in 0..self.epochs {
            let t0 = Instant::now();
            fp.feed([trainer.evaluate(ds).unwrap()]);
            times.push(t0.elapsed().as_secs_f64());
        }
        self.report(label, &times, frames.div_ceil(batch), self.waits() - waits, &fp);
    }

    fn value(&self, label: &str, ds: &dyn WorldDataset, amp: bool) {
        if !self.wants(label) {
            return;
        }
        let transitions: usize = (0..ds.len()).map(|ep| ds.episode_len(ep) - 1).sum();
        let head = WorldValueHeadConfig::new(3).with_channels(vec![32, 64]).with_hidden_dim(128);
        let mut cfg = ValueHeadTrainConfig::new(head, ds.episode_resolution(0));
        (cfg.batch_size, cfg.epochs, cfg.amp, cfg.device) = (32, 1, amp, self.dev);
        self.reset_peak();
        let mut trainer = ValueHeadTrainer::new(cfg, ds, None).unwrap();
        let mut fp = Fingerprint::new();
        let mut times = Vec::new();
        let waits = self.waits();
        for _ in 0..self.epochs {
            let t0 = Instant::now();
            let r = trainer.train().unwrap();
            times.push(t0.elapsed().as_secs_f64());
            fp.feed(r.epoch_losses);
            fp.feed([r.final_twohot_ce, r.final_mse, r.final_mae]);
        }
        let waits = self.waits() - waits;
        fp.feed_module(trainer.model());
        fp.feed_module(trainer.target_model());
        self.report(label, &times, transitions.div_ceil(32), waits, &fp);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| a != "--bench").collect();
    let cpu = args.iter().any(|a| a == "--cpu");
    let filter = args.iter().find(|a| !a.starts_with("--")).cloned();
    let arena = |size, episodes, steps| -> Arc<dyn WorldDataset> {
        synth_arena_dataset(
            Split::Train,
            size,
            15.0,
            episodes,
            steps,
            9,
            true,
            PolicyKind::Random { sticky_prob: 0.2 },
        )
    };
    let gpu = if cpu { None } else { common::GpuBenchEnv::init() };
    let Some(env) = gpu else {
        let b = Bench { dev: Device::Cpu, filter, epochs: 4 };
        let ds = arena(32, 2, 24);
        let tiny = WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            4,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_reward_done(true);
        b.world("cpu unet tiny 32px B=8", &ds, None, |c| (c.model, c.batch_size) = (tiny, 8));
        b.vae("cpu vae d4c4 32px B=8", &ds, WorldVaeConfig::new(4, 4).with_base_channels(16), 8, false);
        b.value("cpu value 32px B=32", &*ds, false);
        return;
    };
    env.print_adapter();

    let b = Bench { dev: env.dev, filter, epochs: 6 };
    let ds64 = arena(64, 8, 24);
    let nano = |mem| nano_pixel_cfg(9, true, mem);
    for (tag, amp) in [("f32", false), ("amp", true)] {
        if amp && !env.f16_ok {
            continue;
        }
        b.world(&format!("unet-n 64px B=16 {tag}"), &ds64, None, |c| (c.model, c.amp) = (nano(0), amp));
        b.vae(&format!("vae d8c8 64px B=16 {tag}"), &ds64, d8c8_vae_cfg(VaeUpsample::Nearest), 16, amp);
        b.value(&format!("value 64px B=32 {tag}"), &*ds64, amp);
    }
    let amp = env.f16_ok;
    b.world("unet-n 64px B=8x2 accum", &ds64, None, |c| {
        (c.model, c.amp, c.batch_size, c.grad_accum_steps) = (nano(0), amp, 8, 2);
    });
    b.world("unet-n 64px B=8 bptt2 mem64", &ds64, None, |c| {
        (c.model, c.amp, c.batch_size, c.bptt_steps) = (nano(64), amp, 8, 2);
    });

    let dir = TestDir::new("world-training-bench");
    // Built on first use, so that filtered runs start quickly.
    let ds256: LazyDataset<'_> = LazyCell::new(Box::new(|| arena(256, 2, 24)));
    let vae = LazyCell::new(|| {
        let vae = WorldVae::new(d8c8_vae_cfg(VaeUpsample::Nearest), &mut Rng::seed(11)).unwrap();
        prep_eval(vae, DType::F32, env.dev)
    });
    // Real datasets store compressed frames, which every batch has to decode.
    let png: LazyDataset<'_> = LazyCell::new(Box::new(|| {
        let synth = WorldSynthConfig {
            episodes: 2,
            val_fraction: 0.0,
            resolution: [256, 256],
            max_steps: 24,
            codec: FrameCodec::Png,
            seed: 9,
            ..WorldSynthConfig::default()
        };
        write_world_synth(&synth, dir.path()).unwrap();
        Arc::new(open_world(dir.path()).unwrap().train)
    }));
    for (tag, ds) in [("raw", &ds256), ("png", &png)] {
        let label = format!("vae d8c8 256px {tag} B=4");
        if b.wants(&label) {
            b.vae(&label, ds, d8c8_vae_cfg(VaeUpsample::Nearest), 4, amp);
        }
        let label = format!("vae eval 256px {tag} B=4");
        if b.wants(&label) {
            b.vae_eval(&label, ds, d8c8_vae_cfg(VaeUpsample::Nearest), 4);
        }
        let label = format!("latent cache 256px {tag} B=8");
        if b.wants(&label) {
            b.latent_cache(&label, &***ds, &vae, 8);
        }
    }
    let label = "unet-n latent 32x32x8 B=16";
    if b.wants(label) {
        b.world(label, &ds256, Some(&vae), |c| (c.model, c.amp) = (common::nano_latent_cfg(9, true), amp));
    }
}
