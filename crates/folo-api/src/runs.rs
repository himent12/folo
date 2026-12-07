//! Training runs (docs/API.md, *Training runs*): the training configuration, a run, what the trainer resolved
//! it to, and the training queue.

use serde::{Deserialize, Serialize};

use crate::{Arch, Compute, RunCloud, default_imgsz};

defaults! {
    fn default_epochs() -> u32 = 100;
    fn default_batch() -> u32 = 16;
    fn default_device() -> String = "auto".into();
    fn default_lr0() -> f32 = 0.01;
}

api_enums! {
    /// The detection head of a model (docs/MODEL.md §6.6), `TrainConfig.head`.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    Head {
        #[default] O2m => "One-to-many head; predictions go through NMS.",
        O2o => "One-to-many plus one-to-one (NMS-free) head, trained with dual assignment; predicts with the one-to-one branch and no NMS.",
    }
    /// Optimizer choice.
    #[serde(rename_all = "lowercase")]
    [Default]
    Optimizer {
        #[default] Auto => "MuSGD at lr0 0.012 on `folo2-*` from scratch and 0.01 otherwise (`auto` rule 6, docs/MODEL.md §8.2 & §11.5).",
        Sgd => "SGD with Nesterov momentum.",
        Adamw => "AdamW.",
        Musgd => "SGD plus a Muon (orthogonalised momentum) update on conv weights (docs/MODEL.md §8.2).",
        #[serde(other)] #[cfg_attr(feature = "schema", schemars(skip))] Unknown =>
            "A value this build does not know (from a newer server or client): decodes instead of failing the whole record, and is refused where a run would train with it (`invalid_config`). Never sent; not in the schema.",
    }
    /// Run lifecycle state.
    #[serde(rename_all = "lowercase")]
    [Hash]
    RunStatus {
        Queued => "Waiting for a device.",
        Running => "Training.",
        Stopping => "Stop requested; finishing the current step and saving a checkpoint.",
        Stopped => "Stopped by the user; the last checkpoint is kept.",
        Completed => "Finished all epochs.",
        Failed => "Failed; see `error`.",
    }
    /// [`ResolvedTrain::optimizer`].
    #[serde(rename_all = "lowercase")]
    ResolvedOptimizer {
        Sgd => "SGD with Nesterov momentum.",
        Adamw => "AdamW (decoupled weight decay).",
        Musgd => "MuSGD: SGD plus a Muon update on conv weights.",
        #[serde(other)] #[cfg_attr(feature = "schema", schemars(skip))] Unknown =>
            "An optimizer this build does not know (a run of a newer server): decodes instead of failing the whole `Run`. Never sent; not in the schema.",
    }
    /// [`QueueRequest::action`].
    #[serde(rename_all = "lowercase")]
    QueueAction {
        Top => "To the front of the queue: it starts next.",
        Up => "One place forward.",
        Down => "One place back.",
        Bottom => "To the back of the queue.",
        Start => "Start it at once when nothing is training, else move it to the front; never preempts the active run.",
    }
}

enum_str!(Head { O2m => "o2m", O2o => "o2o" });

impl RunStatus {
    /// True for `queued`, `running` and `stopping`: the run may still change.
    pub fn is_active(self) -> bool {
        matches!(self, RunStatus::Queued | RunStatus::Running | RunStatus::Stopping)
    }
}

api_structs! {
    /// `GET /api/runs`.
    RunList { pub runs: Vec<Run> => "Runs, newest first." }
    /// Training configuration (`POST /api/runs` body). Every field except `dataset_id` has a default.
    TrainConfig {
        #[serde(default)] pub name: String => "Run name; empty means `<dataset name>-<arch suffix>` (e.g. `shapes-1k-n`).",
        pub dataset_id: String => "Dataset to train on.",
        #[serde(default)] pub arch: Arch => "Architecture.",
        #[serde(default = "default_epochs")] pub epochs: u32 => "Epochs.",
        #[serde(default = "default_batch")] pub batch: u32 => "Batch size.",
        #[serde(default = "default_imgsz")] pub imgsz: u32 => "Square input size.",
        #[serde(default = "default_device")] pub device: String => "`auto`, `cpu` or `gpu:<ordinal>`.",
        #[serde(default)] pub optimizer: Optimizer => "Optimizer.",
        #[serde(default = "default_lr0")] pub lr0: f32 => "Initial learning rate.",
        #[serde(default)] pub weights: Option<String> => "Model id to start from (fine-tune), or `null` for random init.",
        #[serde(default)] pub augment: Augment => "Augmentation.",
        #[serde(default)] pub seed: u64 => "RNG seed.",
        #[serde(default)] pub amp: bool =>
            "Mixed-precision training (f16 on GPU tensor cores, docs/MODEL.md §8.8). Needs a GPU whose context has tensor cores (`folo serve --tensor-cores`); otherwise the run fails with `not_supported`.",
        #[serde(default)] pub head: Head =>
            "Detection head (docs/MODEL.md §6.6): `o2m` (one-to-many, NMS at inference) or `o2o` (adds the NMS-free one-to-one branch, trained with dual assignment; the model predicts end to end without NMS).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub compute: Option<Compute> =>
            "Train on a cloud connection instead of this machine (docs/CLOUD.md); `null` or missing trains here, on `device`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub cos_lr: Option<bool> =>
            "Cosine (`true`) or linear (`false`) LR decay; `null` or missing uses the trainer default (`false`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub patience: Option<u32> =>
            "Early-stopping patience in epochs without a fitness gain (`0` disables early stopping); `null` or missing uses the trainer default (`100`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub lrf: Option<f32> =>
            "Final LR fraction in `(0, 1]`: the last optimizer step runs at `lr0 · lrf`; `null` or missing uses the trainer default (`0.01`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub warmup_epochs: Option<f32> =>
            "Warmup length in epochs (`>= 0`); `null` or missing uses the trainer default (`3.0`).",
    }
    /// Augmentation settings.
    #[serde(default)]
    Augment {
        pub mosaic: f32 => "Mosaic probability.",
        pub mixup: f32 => "Mixup probability.",
        pub hsv: [f32; 3] => "HSV jitter gains `[h, s, v]`.",
        pub fliplr: f32 => "Horizontal flip probability.",
        pub scale: f32 => "Scale jitter (`±` fraction).",
        pub translate: f32 => "Translation jitter (fraction of the image).",
        pub close_mosaic: u32 => "Disable mosaic for the last N epochs.",
    }
    /// A training run.
    Run {
        pub id: String => "Opaque id, e.g. `run_7d1e`.",
        pub name: String => "Name (from the config).",
        pub status: RunStatus => "Lifecycle state.",
        pub config: TrainConfig => "The configuration it was started with (defaults filled in).",
        pub created: String => "RFC 3339 creation time.",
        pub started: Option<String> => "When training started, if it has.",
        pub finished: Option<String> =>
            "When it reached `stopped`, `completed` or `failed`; for a run whose server was killed under it (`stopped`, `interrupted`), when it last reported (a step, an epoch, a log line; recorded at least every 10 s while those come): a run killed during a long phase that reports nothing (a long validation pass) ends at its last report, before that phase.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub paused_s: Option<f64> =>
            "Seconds a resumed run spent not training since `started`: from each end (stop, failure) until it trained again, summed over its resumes; while it waits in the queue after a resume, the wait so far is included (and a resumed run that ends there keeps it). Its training time is `finished` (or now, while it is active) minus `started` minus this, so it does not grow while the run waits. Absent for a run never resumed, and from servers that predate the field.",
        pub epoch: u32 =>
            "Current epoch, 1-based; 0 before the first step. Once ended: the last epoch it finished (`completed`, `stopped`), or the epoch it failed in (`failed`).",
        pub epochs: u32 => "Total epochs.",
        pub step: u64 => "Global optimizer steps completed (over all epochs).",
        pub steps_per_epoch: u64 => "Optimizer steps per epoch.",
        pub eta_s: Option<f64> => "Estimated seconds remaining, `null` when not running.",
        pub best: Option<BestEpoch> => "Best epoch so far by `map50_95`.",
        pub device: String => "Device description, e.g. `NVIDIA GeForce RTX 4080 SUPER (vulkan)`.",
        pub model_id: Option<String> => "Model produced by this run (best weights), once one exists.",
        pub error: Option<String> => "Error message when `failed`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub error_code: Option<String> =>
            "The stable error code (`folo_api::codes`) when `failed`, e.g. `not_supported` or `training_failed`; absent otherwise and from servers that predate the field.",
        #[serde(default)] pub resolved: Option<ResolvedTrain> =>
            "What the trainer resolved `config` to (optimizer, effective LR, ...); `null` until the trainer is built.",
        #[serde(default)] pub queue_position: Option<u32> =>
            "1-based place in the training queue while the run waits there (`1` starts next), else `null`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub cloud: Option<RunCloud> =>
            "Where a cloud run (`config.compute`) executes and how far it is; absent for runs on this machine.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub dataset: Option<RunDataset> =>
            "The dataset as it was when the run was created, so the run still names it (and its classes) once the dataset is removed; absent from servers that predate the field.",
    }
    /// `Run.dataset`: the name and class names of the dataset a run trains on, recorded when it was created.
    RunDataset {
        pub name: String => "The dataset's name.",
        #[serde(default)] pub classes: Vec<String> => "Its class names, in class order; empty for runs created before they were recorded.",
    }
    /// [`Run::resolved`]: the settings a run actually trains with, after `optimizer: auto` and the batch scaling of docs/MODEL.md §8.2 and §8.4. The run folder's `config.json` holds the same numbers.
    ResolvedTrain {
        pub optimizer: ResolvedOptimizer => "The optimizer used, never `auto`.",
        pub lr0: f64 => "Base learning rate of every parameter group: what `auto` picked, else `TrainConfig.lr0`.",
        pub lrf: f64 => "Final LR fraction: the last optimizer step runs at `lr0 · lrf`.",
        pub cos_lr: bool => "Cosine (`true`) or linear (`false`) LR decay.",
        pub momentum: f64 => "SGD momentum, or AdamW β1, after warmup.",
        pub betas: Option<[f64; 2]> => "AdamW's `[β1, β2]`; `null` for SGD.",
        pub weight_decay: f64 => "The weight decay of the decay group after the batch scaling `weight_decay · batch · accumulate / nbs`.",
        pub batch: u32 => "Images per forward / backward pass (`TrainConfig.batch`).",
        pub accumulate: u32 => "Batches whose gradients are summed per optimizer step: `max(round(nbs / batch), 1)`.",
        pub nbs: u32 => "The nominal batch `accumulate` aims at.",
        pub optimizer_steps_per_epoch: u64 => "Optimizer steps per epoch: `ceil(batches per epoch / accumulate)`.",
        pub warmup_iters: u64 =>
            "Warmup length in optimizer steps (from `warmup_epochs`, at most every epoch but the last; runs made before `warmup_floor` existed warm up for at least 100 steps, at most 30% of a short run).",
        pub warmup_epochs: f64 => "Warmup length as configured, in epochs.",
        pub warmup_momentum: f64 => "Momentum / β1 at the start of warmup.",
        pub warmup_bias_lr: f64 => "The bias group's LR at the start of warmup (`0.1`; `0` under `auto` rules 1 to 3).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub close_mosaic: Option<u32> =>
            "Close-mosaic epochs the run trains with: `TrainConfig.augment.close_mosaic` capped at half the run (docs/MODEL.md §8.4), so mosaic is off for the last `close_mosaic` epochs. Left out by servers older than the field and for runs recorded before it whose `config.json` lacks the value.",
        #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "crate::json::exact_opt_f64")]
        pub ema_decay: Option<f64> =>
            "The EMA's asymptotic decay (docs/MODEL.md §8.5, `folo.ema`): 0.9999, or less for a fine-tune whose window is a share of its optimizer steps (`TrainConfig.ema_run_fraction`). Left out for a run without an EMA and by servers older than the field.",
        #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "crate::json::exact_opt_f64")]
        pub ema_tau: Option<f64> =>
            "The EMA's ramp time constant in optimizer steps (docs/MODEL.md §8.5, `folo.ema`): 2000, or a fifth of a fine-tune's window. Left out when `ema_decay` is.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub musgd: Option<ResolvedMusgd> =>
            "MuSGD's step weights and class-head LR factor as the run trains with them (`auto` rule 5 trains a run from scratch at 0.5 / 0.5, whatever `train.musgd` says). Only for MuSGD; left out by servers older than the field and for runs recorded before it.",
    }
    /// [`ResolvedTrain::musgd`] (docs/MODEL.md §8.2).
    [Copy]
    ResolvedMusgd {
        pub muon: f64 => "Weight of the orthogonalised (Muon) update of a conv weight.",
        pub sgd: f64 => "Weight of the SGD update of a conv weight.",
        pub cls_lr: f64 => "LR factor of the head's class branches.",
    }
    /// `POST /api/runs/{id}/queue`: moves a waiting run in the training queue. Exactly one of `action` and `position`.
    [Copy, Default, Eq]
    QueueRequest {
        #[serde(default, skip_serializing_if = "Option::is_none")] pub action: Option<QueueAction> => "A relative move, or `start`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub position: Option<u32> =>
            "The 1-based place to move to (`1` starts next; larger than the queue means its end).",
    }
    /// SSE `queue` payload: a waiting run's place in the training queue, sent to every waiting run after each change of the queue (a run queued, moved, taken by the worker, stopped or deleted).
    [Copy, Eq]
    QueueEvent {
        pub position: u32 => "1-based place in the queue (`Run.queue_position`).",
        pub waiting: u32 => "Runs waiting in the queue, this one included.",
    }
    /// The best epoch of a run.
    [Copy]
    BestEpoch { pub epoch: u32 => "Epoch number.", pub map50_95: f32 => "Its validation mAP@0.5:0.95." }
}

impl Default for Augment {
    fn default() -> Self {
        Augment {
            mosaic: 1.0,
            mixup: 0.0,
            hsv: [0.015, 0.7, 0.4],
            fliplr: 0.5,
            scale: 0.5,
            translate: 0.1,
            close_mosaic: 10,
        }
    }
}
