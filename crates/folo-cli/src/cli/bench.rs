//! `folo bench`: vision benchmarks (docs/BENCH.md) from the command line, the same operations as the MCP
//! benchmark tools.

use std::path::PathBuf;

use super::SplitArg;
use super::bounds::{define_args, define_server_args, define_subcommands, define_value_enums, impl_enum_map};

define_subcommands! {
    /// `folo bench`.
    pub enum BenchCommand {
        Catalog(BenchServerArgs) => "The stress conditions a plan can name, the default plan and the axes of the score.",
        List(BenchServerArgs) => "The benchmarks, newest first, with their best entry.",
        Create(BenchCreateArgs) => "Make a benchmark from a dataset split, a labeling job, or deterministic generated scenes (frozen copies).",
        Show(BenchIdArgs) => "A benchmark: its plan and its leaderboard.",
        Delete(BenchIdArgs) => "Delete a benchmark with its entries (none may be running).",
        Run(BenchRunArgs) => "Add an entry: a model run by FOLO (--model), or predictions made elsewhere (--predictions). Without a\n`folo serve` owning the data dir, a model's entry runs in this process, which waits for it.",
        Status(BenchStatusArgs) => "An entry's progress, and once it is done its score with the numbers behind each axis and each condition.",
        Stop(BenchEntryArgs) => "Stop an entry (nothing of it is scored).",
        #[command(allow_negative_numbers = true)] Compare(BenchCompareArgs) => "Compare two finished entries of a benchmark head-to-head (deltas: candidate - baseline).",
    }
}

define_server_args!(
    "Where a `folo bench` command finds the benchmarks.",
    BenchServerArgs,
    "The data dir whose benchmarks to use [default: $FOLO_HOME or ~/.folo]. When a `folo serve` owns it, the\ncommand goes through that server."
);

define_args! {
    /// `folo bench show` and `delete`.
    pub struct BenchIdArgs {
        @pos(bench: String, "The benchmark's id (`bn_…`, `folo bench list`)."),
        @flat(conn: BenchServerArgs),
    }
    /// `folo bench stop`.
    pub struct BenchEntryArgs {
        @pos(bench: String, "The benchmark's id."),
        @pos(entry: String, "The entry's id (`be_…`, `folo bench show BENCH`)."),
        @flat(conn: BenchServerArgs),
    }
    /// `folo bench status`.
    pub struct BenchStatusArgs {
        @pos(bench: String, "The benchmark's id."),
        @pos(entry: String, "The entry's id (`be_…`, `folo bench show BENCH`)."),
        @flag(wait, "Wait until the entry ends, printing its progress."),
        @flat(conn: BenchServerArgs),
    }
    /// `folo bench create`.
    #[command(group(clap::ArgGroup::new("source").required(true).args(["dataset", "data", "label_job", "generated"])))]
    pub struct BenchCreateArgs {
        @pos(name: String, "The benchmark's name."),
        @opt_vn(dataset: String, "ID", "A registered dataset's id."),
        @opt_vn(data: String, "PATH", "A YOLO or COCO dataset folder (on the server's machine), registered first (a folder registered before is\nthe dataset it already is)."),
        @arg(split: Option<SplitArg>, [long, value_enum, conflicts_with_all = ["label_job", "generated"]], "The split of the dataset to take [default: val]."),
        @opt_vn(label_job: String, "ID", "A labeling job's id: its labeled images, with their boxes as truth."),
        @arg(generated: bool, [long, visible_alias = "synthetic"], "Deterministic generated synthetic scenes (procedural shapes via `folo-data`, no dataset required)."),
        @arg(images: Option<u32>, [long, requires = "generated"], "With --generated: number of scenes to generate [1..=5000] [default: 64]."),
        @arg(classes: Option<Vec<String>>, [long, value_delimiter = ',', requires = "generated"], "With --generated: comma-separated class names (1 to 8) [default: circle,square,triangle]."),
        @arg(imgsz: Option<u32>, [long, requires = "generated"], "With --generated: long side of each generated image in pixels [32..=4096] [default: 640]."),
        @arg(vary_aspect: bool, [long, requires = "generated"], "With --generated: mix aspect ratios (1:1, 4:3, 3:4, 16:9, 3:2) instead of square images."),
        @arg(description: String, [long, default_value = "", hide_default_value = true], "What the benchmark stands for: where the camera is, what makes the job hard."),
        @opt(max_images: u32, "At most this many images (1 to 5000), sampled with --seed when the source has more [default: 500; for\n--generated: 64]."),
        @def(seed: u64 = 0, "Seed of the sample, generated scenes, and conditions' noise [0..=9007199254740991]."),
        @opt_vn(plan: String, "JSON|FILE", "The plan as JSON (`{\"conditions\":[{\"condition\":\"haze\",\"severities\":[1,3],\"weight\":1}]}`), or a file that\nholds it [default: the catalog's default plan]."),
        @flat(conn: BenchServerArgs),
    }
    /// `folo bench run`.
    #[command(group(clap::ArgGroup::new("contestant").required(true).args(["model", "predictions"])))]
    pub struct BenchRunArgs {
        @pos(bench: String, "The benchmark's id."),
        @opt_vn(model: String, "ID", "A model of the data dir, by id or name: a trained run's weights, a .folo file in its models/ folder, or\npublished weights pulled with `folo weights pull` (named as published, e.g. folo-n)."),
        @opt_vn(predictions: PathBuf, "FILE", "A file of predictions made elsewhere: JSON Lines of {\"image\", \"condition\"?, \"severity\"?, \"boxes\": [{\"class\",\n\"score\", \"x1\", \"y1\", \"x2\", \"y2\"}]} records (docs/BENCH.md), read here and sent in parts."),
        @opt(name: String, "The entry's name on the leaderboard [default: the model's]; required with --predictions."),
        @opt(max_images: u32, "--model: run only the first this many images of the benchmark [>= 1] [default: all]."),
        @flag(no_conditions, "--model: run the unchanged images only, not the plan's conditions."),
        @flag(unscored, "--predictions: the model gives no confidences (every score is taken as 1)."),
        @flag(wait, "--model through a `folo serve`: wait until the entry ends, printing its progress (always so without one)."),
        @opt(device: String, "--model without a `folo serve`: the device to run on, auto, cpu or gpu:<n> [default: $FOLO_DEVICE, else\nauto]. A server runs entries on its own --device."),
        @flat(conn: BenchServerArgs),
    }
    /// `folo bench compare`.
    pub struct BenchCompareArgs {
        @pos(bench: String, "The benchmark's id (`bn_…`, `folo bench list`)."),
        @pos(baseline: String, "Baseline entry id (`be_…`, reference)."),
        @pos(candidate: String, "Candidate entry id (`be_…`, compared against baseline)."),
        @enum_def(format: BenchCompareFormat = BenchCompareFormat::Table, "Output format for stdout or `--out`: table, markdown (alias: md), or csv."),
        @arg(out: Option<PathBuf>, [long, visible_alias = "output", value_name = "PATH"], "Write the formatted comparison report atomically to this new file (never overwrites)."),
        @flag(fail_on_regression, "Exit non-zero if `candidate.score - baseline.score < --min-delta` (default threshold: 0.0)."),
        @arg(min_delta: Option<f64>, [long, requires = "fail_on_regression", value_name = "POINTS"], "With --fail-on-regression: minimum allowed score delta in points (negative allows small drops, e.g. -0.5)\n[default: 0.0]."),
        @flat(conn: BenchServerArgs),
    }
}

define_value_enums! {
    /// Output format for `folo bench compare`.
    pub enum BenchCompareFormat [Default] {
        #[default] Table => "Human-readable aligned tables.",
        #[value(alias = "md")] Markdown => "GitHub-flavored Markdown report.",
        Csv => "CSV rows (overall, accuracy, axes, calibration/localization, speed, and conditions).",
    }
}
impl_enum_map!(BenchCompareFormat, "Canonical lowercase name of the format.", as_str -> &'static str {
    Table => "table", Markdown => "markdown", Csv => "csv",
});
