//! Agent labeling (docs/API.md, *Agent labeling*): unlabeled images, boxes drawn by a coding-agent CLI on the
//! server's machine (Claude Code, Codex, Antigravity), and the YOLO dataset made from them. Everything under
//! `/api/label`.

use serde::{Deserialize, Serialize};

use crate::{BBox, LogLine, Split};

/// Check a validated class edit against existing boxes. A rename may change a label at its
/// current index, but reusing an old name at a different index would relabel existing boxes.
pub fn label_classes_keep_indices(before: &[String], after: &[String]) -> bool {
    if after.len() < before.len() {
        return false;
    }
    let existing: std::collections::HashMap<_, _> =
        before.iter().enumerate().map(|(i, name)| (name.to_lowercase(), i)).collect();
    after.iter().enumerate().all(|(i, name)| existing.get(&name.to_lowercase()).is_none_or(|j| i == *j))
}

impl LabelJobExpectation {
    /// Compare only supplied fields, without trimming or changing the order of class names.
    pub fn matches(&self, name: &str, classes: &[String], instructions: &str) -> bool {
        self.name.as_deref().is_none_or(|value| value == name)
            && self.classes.as_deref().is_none_or(|value| value == classes)
            && self.instructions.as_deref().is_none_or(|value| value == instructions)
    }
}

/// [`SystemResponse::features`](crate::SystemResponse::features): the `/api/label` endpoints exist.
pub const FEATURE_AGENT_LABELING: &str = "agent_labeling";
/// [`SystemResponse::features`](crate::SystemResponse::features): `GET /api/label/jobs/{id}/images` takes the `reviewed` and `ids` filters (an older server ignores them and answers with every image).
pub const FEATURE_LABEL_IMAGE_FILTERS: &str = "label_image_filters";
/// [`SystemResponse::features`](crate::SystemResponse::features): `PUT /api/label/jobs/{id}/images/{image_id}` takes `expect` (a [`label_box_revision`] checked under the job's lock), and `POST /api/label/jobs/{id}/review` marks many images in one save.
pub const FEATURE_LABEL_REVISIONS: &str = "label_revisions";
/// The server checks the previous values in [`UpdateLabelJob::expect`] under the job lock.
pub const FEATURE_LABEL_JOB_EXPECT: &str = "label_job_expect";
/// [`SystemResponse::features`](crate::SystemResponse::features): `GET /api/label/jobs/{id}/images` takes the `path` filter (an older server ignores it and answers with every image).
pub const FEATURE_LABEL_IMAGE_PATH: &str = "label_image_path";
/// [`SystemResponse::features`](crate::SystemResponse::features): `POST /api/label/jobs/{id}/images` accepts optional multipart `meta` JSON with model-proposed boxes (`source: "model"`) and video/frame [`LabelImageProvenance`].
pub const FEATURE_LABEL_PROVENANCE: &str = "label_provenance";
/// [`SystemResponse::features`](crate::SystemResponse::features): `POST /api/label/jobs/{id}/dataset` and `POST /api/label/jobs/{id}/dataset/preview` honour `reviewed_only`, `split_strategy`, `guard_gap_s`, `dedup_dhash_distance`, `dedup_local_luma`, `val_clips` and `test_clips`.
pub const FEATURE_LABEL_VIDEO_SPLITS: &str = "label_video_splits";
/// [`SystemResponse::features`](crate::SystemResponse::features): `POST /api/label/jobs/{id}/dataset` atomically rejects (`400 invalid_dataset`) and `POST /api/label/jobs/{id}/dataset/preview` warns when `refuse_discarding_test_holdout: true` is paired with `split_strategy: "random"` on a job containing reserved test frames.
pub const FEATURE_LABEL_RANDOM_HOLDOUT_GUARD: &str = "label_random_holdout_guard";

defaults! { fn default_val_fraction() -> f32 = 0.2; }

/// The revision of an image's boxes: their count and a hash of their classes and exact pixel values, e.g.
/// `"3-9f2c41d0"`. Any change to the boxes changes it (with overwhelming odds), so a client can send back the
/// revision it saw (`UpdateLabelImage::expect`) and the server refuses a change made on stale boxes.
pub fn label_box_revision(boxes: &[BBox]) -> String {
    // FNV-1a, 32 bits: stable across platforms and versions, unlike std's hasher.
    let mut h: u32 = 0x811c_9dc5;
    let mut eat = |bytes: [u8; 4]| {
        for b in bytes {
            h = (h ^ b as u32).wrapping_mul(0x0100_0193);
        }
    };
    for b in boxes {
        eat(b.class.to_le_bytes());
        for v in [b.x1, b.y1, b.x2, b.y2] {
            eat(v.to_bits().to_le_bytes());
        }
    }
    format!("{}-{h:08x}", boxes.len())
}

api_enums! {
    /// A coding-agent CLI FOLO can ask for labels.
    #[serde(rename_all = "lowercase")]
    [Hash]
    LabelAgentId {
        Claude => "Claude Code (`claude`).", Codex => "Codex (`codex`).", Antigravity => "Antigravity (`agy`).",
    }
    /// Whether an agent is working on a [`LabelJob`].
    #[serde(rename_all = "lowercase")]
    [Default]
    LabelJobStatus {
        #[default] Idle => "No agent run is active.",
        Running => "An agent run is labeling images.",
        Stopping => "A stop was requested; the calls in flight are being ended.",
    }
    /// How hard the agent's model thinks per call (the CLIs' reasoning effort).
    #[serde(rename_all = "lowercase")]
    LabelEffort { Low => "Fewest reasoning tokens.", Medium => "Medium.", High => "Most." }
    /// How an agent run ended.
    #[serde(rename_all = "lowercase")]
    LabelOutcome {
        Completed => "Every image of the run was tried.",
        Stopped => "Stopped on request.",
        Failed => "Ended early because the agent kept failing (not installed, not signed in, a bad model name, ...); `error` says why.",
    }
    /// Where an image of a [`LabelJob`] stands.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    LabelImageStatus {
        #[default] Pending => "Not labeled yet.",
        Labeling => "In an agent call right now (its previous labels, if any, are still in `boxes`).",
        Labeled => "Labeled (by an agent or by hand).",
        Failed => "An agent call for it failed while it had no labels; `error` says why. (A labeled image whose call fails stays `labeled`, with an `error`.)",
    }
    /// Who drew an image's current boxes.
    #[serde(rename_all = "lowercase")]
    LabelSource {
        Agent => "An agent.",
        Manual => "A person (`PUT /api/label/jobs/{id}/images/{image_id}`).",
        Model => "A detector model proposal uploaded with initial boxes for active-learning review.",
    }
    /// How `POST /api/label/jobs/{id}/dataset` partitions eligible images into `train` and `val`.
    #[serde(rename_all = "snake_case")]
    [Default]
    LabelSplitStrategy {
        #[default] Random => "Seeded random train / val shuffle (default).",
        TemporalBlocks => "Leakage-safe clip or contiguous time-block split with optional guard gaps and perceptual deduplication.",
    }
    /// Which images an agent run labels.
    #[serde(rename_all = "lowercase")]
    [Default]
    LabelScope {
        #[default] Unlabeled => "The images without labels: `pending` and `failed` ones (the default).",
        All => "Every image, replacing the labels they have (hand-drawn ones too).",
    }
}

enum_str!(LabelAgentId [ALL, parse] { Claude => "claude", Codex => "codex", Antigravity => "antigravity" });
enum_str!(LabelEffort { Low => "low", Medium => "medium", High => "high" });
enum_str!(LabelImageStatus [ALL, parse] {
    Pending => "pending", Labeling => "labeling", Labeled => "labeled", Failed => "failed",
});

impl LabelAgentId {
    /// The product name (`Claude Code`, `Codex`, `Antigravity`).
    pub fn display_name(self) -> &'static str {
        match self {
            LabelAgentId::Claude => "Claude Code",
            LabelAgentId::Codex => "Codex",
            LabelAgentId::Antigravity => "Antigravity",
        }
    }
}

impl LabelJobStatus {
    /// True while a run is active (`running` or `stopping`).
    pub fn is_active(self) -> bool {
        self != LabelJobStatus::Idle
    }
}

api_structs! {
    /// `GET /api/label/agents`.
    LabelAgentList { pub agents: Vec<LabelAgent> => "The agents this server knows, installed or not." }
    /// One agent CLI and whether the server found it.
    LabelAgent {
        pub id: LabelAgentId => "The agent.", pub name: String => "Product name, e.g. `Claude Code`.",
        pub available: bool => "True when its CLI is installed on the server's machine and answered `--version`. Whether it is signed in is only known once a run calls it.",
        pub version: Option<String> => "What `--version` printed, e.g. `2.1.302`; `null` when not available.",
        pub models: Vec<LabelModel> => "Models to offer. [`StartLabeling::model`] takes any model name the CLI accepts, listed or not.",
        pub default_model: Option<String> => "The model a run uses when it names none; `null` means the CLI's own default.",
        pub default_effort: LabelEffort => "The reasoning effort a run uses when it names none: the one that labels best for its cost with this agent.",
        #[serde(default)] pub fast: bool =>
            "The agent's default model offers a faster service tier that uses more of the account's usage ([`StartLabeling::fast`]): Codex's Fast (priority processing). Which other models offer it is [`LabelModel::fast`]. Claude Code and Antigravity offer none to FOLO's calls.",
        pub hint: Option<String> => "How to make the agent available (install, sign in); `null` when it is.",
    }
    /// A model of a [`LabelAgent`].
    [Eq]
    LabelModel {
        pub id: String => "What the CLI takes as the model name.", pub label: String => "Display name.",
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub fast: bool =>
            "The model offers the agent's faster service tier ([`StartLabeling::fast`]); a run that asks for it with a model that does not is refused.",
    }
    /// `GET /api/label/jobs`.
    LabelJobList { pub jobs: Vec<LabelJob> => "Labeling jobs, newest first." }
    /// A labeling job: a set of images, the classes to find in them, and the labels so far.
    LabelJob {
        pub id: String => "Opaque id, e.g. `lb_3f9a`.",
        pub name: String => "Display name; the default name of the dataset made from the job.",
        pub classes: Vec<String> => "Class names; a box's `class` indexes this list.",
        pub instructions: String => "What the agent is told about the classes and the images, in the user's words (may be empty).",
        pub created: String => "RFC 3339 creation time.",
        pub status: LabelJobStatus => "Whether an agent run is active.",
        pub counts: LabelCounts => "Image counts.",
        pub run: Option<LabelRun> => "The active agent run, else the most recent one; `null` before the first.",
        pub usage: LabelUsage => "Token use of every run of the job.",
        pub dataset_id: Option<String> => "The dataset most recently made from the job; `null` before the first.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub last_export: Option<LabelSplitSummary> => "Split and deduplication audit of the most recent dataset exported from this job; absent before the first.",
    }
    /// Image counts of a [`LabelJob`]. `pending + labeled + failed == images`.
    [Copy, Default, Eq]
    LabelCounts {
        pub images: u64 => "All images of the job.", pub pending: u64 => "Images no agent has labeled yet.",
        pub labeled: u64 => "Images with labels (possibly zero boxes: a background image).",
        pub failed: u64 => "Images whose status is `failed`: an agent call failed for them while they had no labels. A labeled image whose call fails stays labeled (with an `error`) and is not counted here.",
        pub boxes: u64 => "Boxes over all labeled images.",
    }
    /// One agent run over some images of a [`LabelJob`].
    LabelRun {
        #[serde(default, skip_serializing_if = "String::is_empty")] pub id: String =>
            "Unique id of this run; a waiter compares it to tell its own run from a later one. Empty from servers that predate it.",
        pub agent: LabelAgentId => "The agent.",
        pub model: Option<String> => "The model it was asked for; `null` means the CLI's default.",
        pub effort: LabelEffort => "Reasoning effort.",
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub fast: bool => "It asked for the faster service tier ([`StartLabeling::fast`]).",
        pub started: String => "RFC 3339 start time.",
        pub finished: Option<String> => "RFC 3339 end time; `null` while the run is active.",
        pub total: u64 => "Images the run set out to label.", pub done: u64 => "Images labeled so far.",
        pub failed: u64 => "Images whose call failed so far, labeled ones that kept their labels too (unlike `counts.failed`).",
        pub outcome: Option<LabelOutcome> => "How it ended; `null` while the run is active.",
        pub error: Option<String> => "Why it failed (`outcome: failed`), else `null`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub hint: Option<String> => "How to fix `error`, when there is something useful to say.",
        pub usage: LabelUsage => "Token use of this run.",
    }
    /// Tokens the agent CLIs reported.
    [Copy, Default]
    LabelUsage {
        pub calls: u64 => "Agent calls made (one call labels a batch of images).",
        pub input_tokens: u64 => "Input tokens, cached ones included.",
        pub cached_input_tokens: u64 => "The part of `input_tokens` read from the provider's prompt cache.",
        pub output_tokens: u64 => "Output tokens, reasoning included.",
        pub cost_usd: Option<f64> => "The cost the CLIs reported, in US dollars (Claude Code reports one, at list prices even on a subscription; Codex reports none); `null` when no call reported one.",
    }
    /// `POST /api/label/jobs`: a new job.
    CreateLabelJob {
        pub name: String => "Display name.", pub classes: Vec<String> => "Class names (1 to 80, distinct).",
        #[serde(default)] pub instructions: String => "What to tell the agent about the classes and the images.",
        #[serde(default)] pub path: Option<String> => "A folder of images on the server's machine to start with (as [`ImportLabelImages::path`]).",
    }
    /// Previous field values for a conditional job edit. Omit unrelated fields so other edits can proceed.
    #[serde(deny_unknown_fields)]
    [Default]
    LabelJobExpectation {
        #[serde(default, skip_serializing_if = "Option::is_none")] pub name: Option<String> => "Expected current display name.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub classes: Option<Vec<String>> => "Expected current class names in index order.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub instructions: Option<String> => "Expected current instructions, including line breaks.",
    }
    /// `PUT /api/label/jobs/{id}`: the fields to change (absent ones stay).
    [Default]
    UpdateLabelJob {
        #[serde(default, skip_serializing_if = "Option::is_none")] pub name: Option<String> => "New display name.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub classes: Option<Vec<String>> => "New class list. Once the job has boxes, classes can be renamed and appended, not removed or reordered (boxes refer to them by position).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub instructions: Option<String> => "New instructions.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub expect: Option<LabelJobExpectation> =>
            "With `label_job_expect`, all supplied previous values must still match or the entire update returns `409 label_job_changed`.",
    }
    /// JSON body of `POST /api/label/jobs/{id}/images`: add the images of a folder on the server's machine. (Uploads use `multipart/form-data` with one `image` file part per image.)
    ImportLabelImages { pub path: String => "The folder (searched recursively) or a single image file. Its images are read in place, not copied." }
    /// Answer of `POST /api/label/jobs/{id}/images`.
    LabelImagesAdded {
        pub added: Vec<LabelImage> => "The images added, in order.",
        pub skipped: Vec<SkippedImage> => "Files left out, with the reason (not an image, a duplicate, the job is full).",
        pub job: LabelJob => "The job after the change.",
    }
    /// A file `POST /api/label/jobs/{id}/images` did not add.
    [Eq]
    SkippedImage { pub file: String => "The file's name.", pub reason: String => "Why it was left out." }
    /// Video and active-learning provenance attached to a [`LabelImage`].
    LabelImageProvenance {
        pub clip: String => "Source video clip name or identifier.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub timestamp_ms: Option<u64> => "Frame timestamp within `clip`, in milliseconds.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub frame_index: Option<u64> => "Frame index within `clip`, when known.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub model_id: Option<String> => "Primary detector model id that proposed boxes for this frame.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub model_name: Option<String> => "Display name of the primary detector model.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub compare_model_id: Option<String> => "Optional second detector model id used for disagreement scoring.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub compare_model_name: Option<String> => "Display name of the comparison model.",
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub reasons: Vec<String> => "Selection reason tags (e.g. `uncertain`, `disappeared`, `disagreement`, `empty_frame`).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub detail: Option<String> => "Human-readable explanation of why this frame was selected.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub score: Option<f32> => "Active-learning priority score assigned during video mining.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub dhash: Option<String> => "64-bit perceptual `dHash` formatted as 16 lowercase hex characters.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub proposed_boxes: Option<u32> => "Number of boxes originally proposed by the model before human review.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub split_hint: Option<Split> => "Suggested split role (`train`, `val`, or `test`) assigned during video mining.",
    }
    /// Per-file metadata entry sent in the optional multipart `meta` JSON array on `POST /api/label/jobs/{id}/images`.
    [Default]
    UploadImageMeta {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub file: Option<String> => "Original filename matching an uploaded `image` part (matched positionally when omitted).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub boxes: Option<Vec<BBox>> => "Optional model-proposed boxes (`Some([])` records an unreviewed empty-frame proposal; `None` leaves the image `pending`).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub provenance: Option<Box<LabelImageProvenance>> => "Optional clip/timestamp/model/reason provenance for the uploaded frame.",
    }
    /// One image of a [`LabelJob`] with its labels.
    LabelImage {
        pub id: String => "Opaque id, unique within the job and never reused.",
        pub file: String => "File name, unique within the job; the dataset keeps it.",
        pub width: u32 => "Width in pixels (after EXIF orientation).", pub height: u32 => "Height in pixels.",
        pub status: LabelImageStatus => "Where it stands.",
        pub boxes: Vec<BBox> => "Its labels, pixel `xyxy` (empty until labeled; a labeled image may have none).",
        pub source: Option<LabelSource> => "Who drew `boxes`; `null` until labeled.",
        pub error: Option<String> => "Why the last agent call for it failed, else `null`: a `failed` image, or a `labeled` one that keeps the labels (and review) it had. New labels or saved boxes clear it.",
        #[serde(default)] pub reviewed: bool => "A person checked its labels: saved boxes drawn by hand, or marked them right. Only a `labeled` image is reviewed; an agent that labels it again clears it.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub provenance: Option<Box<LabelImageProvenance>> => "Optional video/model provenance when this frame was mined for active learning.",
    }
    /// `GET /api/label/jobs/{id}/images`.
    LabelImagePage {
        pub total: u64 => "Images matching the filter (before `offset` / `limit`).",
        pub images: Vec<LabelImage> => "This page, in the order the images were added.",
    }
    /// `PUT /api/label/jobs/{id}/images/{image_id}`: labels drawn by hand.
    UpdateLabelImage {
        #[serde(default, skip_serializing_if = "Option::is_none")] pub boxes: Option<Vec<BBox>> =>
            "The image's boxes, pixel `xyxy`, replacing what it has; absent: they stay (to mark them reviewed).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub reviewed: Option<bool> =>
            "Marks the image reviewed or not; absent: reviewed when `boxes` are given, else unchanged.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub expect: Option<String> =>
            "The [`label_box_revision`] of the boxes the change was made on: `409 label_boxes_changed` when the image's boxes are no longer those (feature `label_revisions`; an older server ignores it).",
    }
    /// `POST /api/label/jobs/{id}/review`: marks many images reviewed (or not) in one save (feature `label_revisions`).
    [Default]
    ReviewLabelImages {
        pub image_ids: Vec<String> => "The images (at most 1000; repeats count once).",
        #[serde(default = "crate::default_true")] pub reviewed: bool => "Reviewed (`true`, the default) or not.",
        #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")] pub expect: std::collections::BTreeMap<String, String> =>
            "Per image, the [`label_box_revision`] its boxes were checked on; one whose boxes changed since fails with `label_boxes_changed`.",
    }
    /// `POST /api/label/jobs/{id}/review` result.
    [Default]
    LabelReviewResult {
        pub updated: u64 => "Images marked.",
        #[serde(default, skip_serializing_if = "Vec::is_empty")] pub failed: Vec<LabelReviewFailure> => "The first 20 images that could not be, with why.",
        #[serde(default)] pub failed_total: u64 => "Every image that could not be marked.",
        pub to_review: u64 => "Labeled images of the job that are not reviewed, after the change.",
    }
    /// An image `POST /api/label/jobs/{id}/review` could not mark.
    LabelReviewFailure {
        pub id: String => "The image id as sent.",
        pub code: String => "The error code (`image_not_found`, `label_boxes_changed`, `label_job_active`, `invalid_body`).",
        pub message: String => "What went wrong.",
    }
    /// `POST /api/label/jobs/{id}/start`: ask an agent to label images of the job.
    StartLabeling {
        pub agent: LabelAgentId => "The agent to ask.",
        #[serde(default)] pub model: Option<String> => "Its model; absent or `null` uses [`LabelAgent::default_model`].",
        #[serde(default)] pub effort: Option<LabelEffort> => "Reasoning effort; absent or `null` uses [`LabelAgent::default_effort`].",
        #[serde(default)] pub fast: bool => "Ask for the agent's faster service tier, which uses more of the account's usage; only with a model that offers it ([`LabelModel::fast`]; [`LabelAgent::fast`] for the default model), otherwise `400 invalid_body`.",
        #[serde(default)] pub scope: LabelScope => "Which images to label, unless `image_ids` names them.",
        #[serde(default)] pub image_ids: Option<Vec<String>> => "Exactly these images (whatever their status), instead of `scope`.",
        #[serde(default)] pub note: String => "An extra instruction for this run only, e.g. what the previous labels got wrong.",
        #[serde(default)] pub batch: Option<u32> => "Images per agent call (1 to 16); absent uses the agent's default (Claude Code 4, Codex 8, Antigravity 8).",
        #[serde(default)] pub parallel: Option<u32> => "Agent calls in flight at once (1 to 8, default 3).",
    }
    /// `POST /api/label/jobs/{id}/dataset` and `POST /api/label/jobs/{id}/dataset/preview`: make (or preview) a dataset from the job's labeled images.
    LabelDatasetRequest {
        #[serde(default)] pub name: Option<String> => "Dataset name; defaults to the job's.",
        #[serde(default = "default_val_fraction")] pub val_fraction: f32 => "Share of the images that goes to the `val` split, in `0..=0.5`.",
        #[serde(default)] pub seed: u64 => "Seed of the train / val shuffle.",
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        pub reviewed_only: bool => "When true, only `labeled` images with `reviewed: true` enter the exported dataset.",
        #[serde(default)]
        pub split_strategy: LabelSplitStrategy => "How `train` and `val` are partitioned (`random` or `temporal_blocks`).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub guard_gap_s: Option<f64> => "Minimum temporal separation in seconds between frames from the same clip placed in different splits under `temporal_blocks`.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub dedup_dhash_distance: Option<u32> => "Maximum 64-bit `dHash` Hamming distance (`0..=64`) checked as a near-duplicate across all splits.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub dedup_local_luma: Option<bool> => "When true, verify `dHash` collisions with a `64x36` local mean-luminance grid (distinct when > 6 cells differ by >= 10) so fixed-camera video with moving subjects does not collapse while exact/re-encoded copies remain blocked. Defaults to `true` under `temporal_blocks` and `false` under `random`.",
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub val_clips: Vec<String> => "Explicit clip names placed into the `val` split (checkpoint selection) under `temporal_blocks`.",
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub test_clips: Vec<String> => "Explicit clip names placed into the untouched `test` split under `temporal_blocks` (never used for training or checkpoint selection).",
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        pub refuse_discarding_test_holdout: bool => "When true alongside `split_strategy: \"random\"`, refuse export (`400 invalid_dataset`) if the job snapshot contains any reserved `split_hint: \"test\"` frame so concurrent uploads cannot bypass explicit holdout-retirement consent.",
    }
    /// Split and leakage-audit summary returned by `POST /api/label/jobs/{id}/dataset/preview` and recorded on [`LabelJob::last_export`].
    LabelSplitSummary {
        pub strategy: LabelSplitStrategy => "Split strategy applied.",
        pub reviewed_only: bool => "Whether unreviewed images were excluded.",
        pub total_images: u64 => "All images in the labeling job.",
        pub eligible_images: u64 => "Labeled (and reviewed, when `reviewed_only`) images before guard-gap and near-duplicate filtering.",
        pub train_images: u64 => "Images assigned to `train`.",
        pub val_images: u64 => "Images assigned to `val` (used for validation / checkpoint selection).",
        #[serde(default)]
        pub test_images: u64 => "Images assigned to the untouched held-out `test` split (never used for training or checkpoint selection).",
        pub excluded_unreviewed: u64 => "Labeled images excluded because `reviewed` was false.",
        pub excluded_unlabeled: u64 => "Pending or failed images excluded because they had no labels.",
        pub excluded_guard_gap: u64 => "Images excluded because they fell inside a same-clip temporal guard gap.",
        pub excluded_near_duplicates: u64 => "Images excluded as exact or perceptual (`dHash`) near-duplicates within or across splits.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub guard_gap_s: Option<f64> => "Guard gap in seconds applied between same-clip splits.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub dedup_dhash_distance: Option<u32> => "Perceptual `dHash` Hamming threshold applied.",
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub train_clips: Vec<String> => "Distinct source clips present in `train`.",
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub val_clips: Vec<String> => "Distinct source clips present in `val`.",
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub test_clips: Vec<String> => "Distinct source clips present in `test`.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub min_cross_split_gap_s: Option<f64> => "Smallest same-clip timestamp gap (seconds) between any two images in different splits; `null` when clips are disjoint or only one split is non-empty.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub min_cross_split_dhash_distance: Option<u32> => "Minimum 64-bit `dHash` Hamming distance between any two images in different splits when perceptual deduplication ran.",
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub warnings: Vec<String> => "Honest notices when splits are degraded (for example, no held-out images remained after deduplication).",
    }
    /// SSE `removed` payload.
    [Eq]
    RemovedImage { pub id: String => "The deleted image's id." }
}

impl LabelUsage {
    /// Adds `other` to `self`.
    pub fn add(&mut self, other: &LabelUsage) {
        self.calls += other.calls;
        self.input_tokens += other.input_tokens;
        self.cached_input_tokens += other.cached_input_tokens;
        self.output_tokens += other.output_tokens;
        if let Some(c) = other.cost_usd {
            self.cost_usd = Some(self.cost_usd.unwrap_or(0.0) + c);
        }
    }
}

impl Default for LabelDatasetRequest {
    fn default() -> Self {
        LabelDatasetRequest {
            name: None,
            val_fraction: default_val_fraction(),
            seed: 0,
            reviewed_only: false,
            split_strategy: LabelSplitStrategy::Random,
            guard_gap_s: None,
            dedup_dhash_distance: None,
            dedup_local_luma: None,
            val_clips: Vec::new(),
            test_clips: Vec::new(),
            refuse_discarding_test_holdout: false,
        }
    }
}

/// One event of `GET /api/label/jobs/{id}/events`. On the wire the SSE `event:` field is [`LabelEvent::name`] and
/// `data:` is the JSON of the payload alone.
#[derive(Clone, Debug, PartialEq)]
pub enum LabelEvent {
    /// `job`: the job after a change (status, counts, run progress, usage).
    Job(Box<LabelJob>),
    /// `image`: an image after a change (added, sent to the agent, labeled, failed, edited).
    Image(LabelImage),
    /// `removed`: an image was deleted.
    Removed(RemovedImage),
    /// `reload` (payload `{}`): more changed than the stream carries (many images added at once, or this
    /// subscriber fell behind): load the job's images again.
    Reload,
    /// `log`: a line of the job's log.
    Log(LogLine),
}

sse_event!(LabelEvent {
    Job(p) => "job", Image(p) => "image", Removed(p) => "removed", Reload => "reload", Log(p) => "log",
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_wire_names_usage_and_events() {
        let s: StartLabeling = serde_json::from_str(r#"{"agent":"codex"}"#).unwrap();
        assert_eq!((s.agent, s.effort, s.scope), (LabelAgentId::Codex, None, LabelScope::Unlabeled));
        assert!(s.model.is_none() && s.image_ids.is_none() && s.batch.is_none() && s.note.is_empty());
        assert_eq!(
            serde_json::from_str::<StartLabeling>(r#"{"agent":"antigravity"}"#).unwrap().agent,
            LabelAgentId::Antigravity
        );
        assert!(serde_json::from_str::<StartLabeling>(r#"{"agent":"gemini"}"#).is_err());
        for a in LabelAgentId::ALL {
            assert_eq!(
                (LabelAgentId::parse(a.as_str()), serde_json::to_value(a).unwrap()),
                (Some(a), a.as_str().into())
            );
        }
        for st in LabelImageStatus::ALL {
            assert_eq!(
                (LabelImageStatus::parse(st.as_str()), serde_json::to_value(st).unwrap()),
                (Some(st), st.as_str().into())
            );
        }
        let d: LabelDatasetRequest = serde_json::from_str("{}").unwrap();
        assert_eq!((d.val_fraction, d), (0.2, LabelDatasetRequest::default()));

        let mut u = LabelUsage::default();
        u.add(&LabelUsage {
            calls: 1,
            input_tokens: 10,
            cached_input_tokens: 4,
            output_tokens: 3,
            cost_usd: None,
        });
        assert_eq!(
            (u.calls, u.input_tokens, u.cached_input_tokens, u.output_tokens, u.cost_usd),
            (1, 10, 4, 3, None)
        );
        u.add(&LabelUsage { calls: 1, cost_usd: Some(0.25), ..Default::default() });
        u.add(&LabelUsage { calls: 1, cost_usd: Some(0.5), ..Default::default() });
        assert_eq!((u.calls, u.cost_usd), (3, Some(0.75)));
        let v = serde_json::to_value(LabelUsage::default()).unwrap();
        assert!(v.as_object().unwrap().contains_key("cost_usd") && v["cost_usd"].is_null());

        let image = LabelImage {
            id: "7".into(),
            file: "a.jpg".into(),
            width: 640,
            height: 480,
            status: LabelImageStatus::Labeled,
            boxes: vec![BBox { class: 1, x1: 1.0, y1: 2.0, x2: 30.0, y2: 40.0 }],
            source: Some(LabelSource::Agent),
            error: None,
            reviewed: true,
            provenance: None,
        };
        let mut old = serde_json::to_value(&image).unwrap();
        assert!(!old.as_object().unwrap().contains_key("provenance"));
        old.as_object_mut().unwrap().remove("reviewed");
        assert!(!serde_json::from_value::<LabelImage>(old).unwrap().reviewed);
        assert_eq!(serde_json::to_value(LabelSource::Model).unwrap(), "model");
        assert_eq!(serde_json::from_str::<LabelSource>(r#""model""#).unwrap(), LabelSource::Model);
        let split_req: LabelDatasetRequest = serde_json::from_str(
            r#"{"reviewed_only":true,"split_strategy":"temporal_blocks","guard_gap_s":15.0,"dedup_dhash_distance":6,"dedup_local_luma":true,"val_clips":["game2.mp4"],"test_clips":["game3.mp4"]}"#,
        )
        .unwrap();
        assert_eq!(
            (
                split_req.reviewed_only,
                split_req.split_strategy,
                split_req.guard_gap_s,
                split_req.dedup_dhash_distance,
                split_req.dedup_local_luma,
                split_req.val_clips.as_slice(),
                split_req.test_clips.as_slice()
            ),
            (
                true,
                LabelSplitStrategy::TemporalBlocks,
                Some(15.0),
                Some(6),
                Some(true),
                ["game2.mp4".to_string()].as_slice(),
                ["game3.mp4".to_string()].as_slice()
            )
        );
        for (ev, name) in [
            (LabelEvent::Image(image), "image"),
            (LabelEvent::Removed(RemovedImage { id: "7".into() }), "removed"),
            (LabelEvent::Reload, "reload"),
        ] {
            assert_eq!(ev.name(), name);
            assert_eq!(LabelEvent::from_sse(name, &ev.data_json()).unwrap().unwrap(), ev);
        }
        assert_eq!(LabelEvent::Reload.data_json(), "{}");
        assert!(
            LabelEvent::from_sse("later", "{}").is_none()
                && LabelEvent::from_sse("job", "{").unwrap().is_err()
        );
    }
}
