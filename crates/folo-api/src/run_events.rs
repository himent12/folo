//! What a training run reports while it trains (docs/API.md, *Training runs*): steps, epochs and their
//! validation metrics (`/metrics`), samples (`/samples`), logs (`/logs`) and the SSE events of `/events`.

use serde::{Deserialize, Serialize};

use crate::{BBox, QueueEvent, RunCloud, RunStatus, ScoredBox};

api_enums! {
    /// Log level.
    #[serde(rename_all = "lowercase")]
    LogLevel {
        Debug = "debug" => "Debug.", Info = "info" => "Info.",
        Warn = "warn" => "Warning.", Error = "error" => "Error.",
    }
}

api_structs! {
    /// Loss components.
    [Copy]
    Loss {
        #[serde(rename = "box")] pub box_: f32 => "CIoU box loss.",
        pub cls: f32 => "Classification BCE.",
        pub dfl: f32 => "Distribution focal loss.",
        pub total: f32 => "Weighted sum.",
    }
    /// One optimizer step (SSE `step`, and `/metrics` history).
    [Copy]
    Step {
        pub epoch: u32 => "Epoch the step belongs to, 1-based.",
        pub step: u64 => "Global step number, 1-based.",
        pub lr: f32 => "Learning rate used for this step.",
        pub loss: Loss => "Training loss for this batch.",
        pub imgs_per_s: f32 => "Throughput.",
        pub eta_s: f64 => "Estimated seconds remaining.",
        #[serde(default)] pub steps_per_epoch: u64 => "Optimizer steps per epoch (`Run.steps_per_epoch`); 0 from servers that predate the field.",
        #[serde(default)] pub epochs: u32 => "Total epochs of the run (`Run.epochs`); 0 from servers that predate the field.",
    }
    /// One finished epoch with validation (SSE `epoch`, and `/metrics` history).
    Epoch {
        pub epoch: u32 => "Epoch number, 1-based.",
        pub train_loss: Loss => "Mean training loss over the epoch.",
        pub val: ValMetrics => "Validation metrics.",
        pub duration_s: f64 =>
            "Wall time of the epoch including validation and its checkpoint's snapshot (and a wait for the previous epoch's checkpoint write, if it is still running; docs/API.md).",
    }
    /// Validation metrics, overall and per class.
    ValMetrics {
        pub map50: f32 => "mAP at IoU 0.5.", pub map50_95: f32 => "mAP averaged over IoU 0.5:0.95.",
        pub precision: f32 => "Precision (class mean) at `best_f1_conf`.",
        pub recall: f32 => "Recall (class mean) at `best_f1_conf`.",
        pub per_class: Vec<ClassMetrics> => "Per-class metrics (their precision and recall are taken at `best_f1_conf` too).",
        #[serde(default)] pub best_f1_conf: Option<f32> =>
            "The operating point of `precision` and `recall`: the confidence (on a 0.001 grid) that maximises the class-mean F1 at IoU 0.5, one threshold for every class (docs/METRICS.md). `null` when unknown (epochs recorded before the field). Additive: missing reads as `null`.",
    }
    /// Validation metrics of one class.
    [Copy]
    ClassMetrics {
        pub class: u32 => "Class index.", pub map50: f32 => "mAP at IoU 0.5.",
        pub map50_95: f32 => "mAP averaged over IoU 0.5:0.95.",
        pub precision: f32 => "Precision.", pub recall: f32 => "Recall.",
    }
    /// `GET /api/runs/{id}/metrics`.
    RunMetrics {
        pub steps: Vec<Step> => "Step history, oldest first (every `every`-th step when that query parameter is given).",
        pub epochs: Vec<Epoch> => "Epoch history, oldest first.",
    }
    /// `GET /api/runs/{id}/samples`.
    RunSamples {
        pub epoch: u32 => "Epoch the predictions come from.",
        pub samples: Vec<Sample> => "The fixed validation images with truth and predictions.",
    }
    /// One validation image with ground truth and predictions.
    Sample {
        pub image_id: String => "Image id (fetch it from `/api/datasets/{dataset_id}/images/{image_id}`).",
        pub dataset_id: String => "Dataset id.",
        pub width: u32 => "Width in pixels.", pub height: u32 => "Height in pixels.",
        pub truth: Vec<BBox> => "Ground truth.", pub pred: Vec<ScoredBox> => "Predictions after NMS.",
    }
    /// `GET /api/runs/{id}/logs`.
    RunLogs {
        pub lines: Vec<LogLine> => "The most recent log lines, oldest first (with `after`: the lines after that many).",
        #[serde(default, skip_serializing_if = "crate::is_zero_u64")] pub total: u64 =>
            "Lines in the run's whole log, so `after: total` asks for what comes next. 0 (an empty log, a log without a cursor, a server that predates the field) is left out.",
    }
    /// SSE `status` payload.
    StatusEvent {
        pub status: RunStatus => "New state.",
        pub error: Option<String> => "Error message when `failed`.",
        #[serde(default)] pub steps_per_epoch: u64 =>
            "Optimizer steps per epoch (`Run.steps_per_epoch`): 0 while unknown (a run that has not been built yet) and from servers that predate the field.",
        #[serde(default)] pub epochs: u32 => "Total epochs of the run (`Run.epochs`); 0 from servers that predate the field.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub error_code: Option<String> =>
            "The stable error code when `failed` (`Run.error_code`); absent otherwise.",
    }
    /// SSE `log` payload.
    LogLine { pub t: String => "RFC 3339 time.", pub level: LogLevel => "Level.", pub message: String => "Message." }
}

impl StatusEvent {
    /// A status event with unknown run length (`steps_per_epoch` and `epochs` 0) and no error code.
    pub fn new(status: RunStatus, error: Option<String>) -> StatusEvent {
        StatusEvent { status, error, steps_per_epoch: 0, epochs: 0, error_code: None }
    }

    /// Sets the error code (`failed` events).
    pub fn with_error_code(mut self, code: Option<String>) -> StatusEvent {
        self.error_code = code;
        self
    }

    /// Sets the run's length.
    pub fn with_length(mut self, epochs: u32, steps_per_epoch: u64) -> StatusEvent {
        self.epochs = epochs;
        self.steps_per_epoch = steps_per_epoch;
        self
    }
}

/// One event of `GET /api/runs/{id}/events`. On the wire the SSE `event:` field is [`RunEvent::name`] and `data:`
/// is the JSON of the payload alone.
#[derive(Clone, Debug, PartialEq)]
pub enum RunEvent {
    /// `status`.
    Status(StatusEvent),
    /// `step`.
    Step(Step),
    /// `epoch`.
    Epoch(Epoch),
    /// `log`.
    Log(LogLine),
    /// `queue`.
    Queue(QueueEvent),
    /// `cloud`: the run's [`RunCloud`] after it changed (a new phase, transfer progress, cost). Boxed: it is the
    /// largest payload by far and the rarest event, and the others (a `step` ten times a second) stay small.
    Cloud(Box<RunCloud>),
}

sse_event!(RunEvent {
    Status(p) => "status", Step(p) => "step", Epoch(p) => "epoch",
    Log(p) => "log", Queue(p) => "queue", Cloud(p) => "cloud",
});
