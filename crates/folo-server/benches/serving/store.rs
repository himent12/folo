//! A store whose one live stream the bench drives by hand; everything else is the mock's.

use std::sync::Arc;

use folo_server::MockStore;
use folo_server::api::*;
use folo_server::error::Result;
use folo_server::store::{
    ImageData, ImageQuery, IssueQuery, LogsQuery, MetricsQuery, PredictInput, RunSseStream,
    RunSseSubscription, SseFrame, Store, Subscription,
};
use tokio::sync::broadcast;

/// See the module docs.
pub struct Events {
    inner: MockStore,
    tx: broadcast::Sender<SseFrame>,
}

impl Events {
    pub fn new() -> Events {
        Events { inner: MockStore::new(), tx: broadcast::channel(1024).0 }
    }

    /// Sends a `step`-sized frame stamped with `at`, as a trainer thread does.
    pub fn publish(&self, at: u64) {
        let data =
            format!(r#"{{"step":{at},"epoch":3,"loss":{{"box":0.71,"cls":0.52,"dfl":0.93}},"lr":0.001}}"#);
        let _ = self.tx.send(SseFrame::new("step", Arc::<str>::from(data)));
    }
}

macro_rules! delegate {
    ($(fn $name:ident(&self $(, $a:ident: $t:ty)*) -> $r:ty;)*) => {
        $(fn $name(&self $(, $a: $t)*) -> $r { self.inner.$name($($a),*) })*
    };
}

impl Store for Events {
    delegate! {
        fn is_mock(&self) -> bool;
        fn gpus(&self) -> Vec<GpuInfo>;
        fn list_datasets(&self) -> Result<Vec<Dataset>>;
        fn register_dataset(&self, req: RegisterDataset) -> Result<Dataset>;
        fn create_synthetic(&self, req: SyntheticDataset) -> Result<Dataset>;
        fn get_dataset(&self, id: &str) -> Result<Dataset>;
        fn list_images(&self, id: &str, q: &ImageQuery) -> Result<ImagePage>;
        fn list_issues(&self, id: &str, q: &IssueQuery) -> Result<IssuePage>;
        fn image(&self, id: &str, image_id: &str, thumb: Option<u32>) -> Result<ImageData>;
        fn delete_dataset(&self, id: &str) -> Result<()>;
        fn list_models(&self) -> Result<Vec<Model>>;
        fn get_model(&self, id: &str) -> Result<Model>;
        fn model_eval(&self, id: &str) -> Result<ModelEval>;
        fn export_model(&self, id: &str, spec: ExportSpec) -> Result<ExportResult>;
        fn list_runs(&self) -> Result<Vec<Run>>;
        fn create_run(&self, config: TrainConfig) -> Result<Run>;
        fn get_run(&self, id: &str) -> Result<Run>;
        fn stop_run(&self, id: &str) -> Result<Run>;
        fn delete_run(&self, id: &str) -> Result<()>;
        fn run_metrics(&self, id: &str, q: &MetricsQuery) -> Result<RunMetrics>;
        fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<RunSamples>;
        fn run_logs(&self, id: &str, q: &LogsQuery) -> Result<RunLogs>;
        fn subscribe(&self, id: &str) -> Result<Subscription>;
        fn predict(&self, input: PredictInput) -> Result<PredictResponse>;
    }

    fn subscribe_sse(&self, _id: &str) -> Result<RunSseSubscription> {
        Ok(RunSseSubscription {
            initial: SseFrame::new("status", r#"{"status":"running","error":null}"#),
            stream: RunSseStream::Frames(self.tx.subscribe()),
            resync: None,
        })
    }
}
