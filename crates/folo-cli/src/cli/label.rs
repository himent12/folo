//! `folo label`: agent labeling (docs/LABELING.md) from the command line, the same operations as the MCP
//! labeling tools.

use std::path::PathBuf;

use clap::builder::NonEmptyStringValueParser;

use super::bounds::{define_args, define_server_args, define_subcommands, define_value_enums};

define_subcommands! {
    /// `folo label`.
    pub enum LabelCommand {
        Agents(LabelServerArgs) => "The agent CLIs that can label images (Claude Code, Codex, Antigravity): installed or not, models, defaults.",
        Jobs(LabelServerArgs) => "The labeling jobs, newest first, with their image counts.",
        Create(LabelCreateArgs) => "Create a labeling job with its classes and, optionally, its first images.",
        Add(LabelAddArgs) => "Add images (folders, searched recursively, or image files on the server's machine) to a job.",
        Start(LabelStartArgs) => "Start an agent run on a job's unlabeled images (or --images). Without a `folo serve` owning the data dir, the\nrun happens in this process, which waits for it.",
        Stop(LabelJobArgs) => "Stop a job's agent run (images already labeled stay).",
        Status(LabelStatusArgs) => "A job's counts (labeled, failed, reviewed), run progress, tokens used and last log lines.",
        Images(LabelImagesArgs) => "A job's images: status, box count, who drew them, reviewed.",
        View(LabelViewArgs) => "Write an image with its boxes drawn and numbered to a JPEG, and print its boxes (default: the next image to\nreview).",
        Set(LabelSetArgs) => "Change an image's boxes, all of them (--box, --clear) or by number (--remove, --relabel, --add). Saved as a\nhand edit and marked reviewed.",
        Review(LabelReviewArgs) => "Mark labeled images reviewed: their boxes are right (--undo takes the mark back).",
        Export(LabelExportArgs) => "Write the job's labeled images as a YOLO dataset (train / val), register it and print its id.",
    }
}

define_server_args!(
    "Where a `folo label` command finds the jobs.",
    LabelServerArgs,
    "The data dir whose labeling jobs to use [default: $FOLO_HOME or ~/.folo]. When a `folo serve` owns it, the\ncommand goes through that server."
);

define_args! {
    /// `folo label stop`.
    pub struct LabelJobArgs {
        @pos(job: String, "The job's id (`lb_…`, `folo label jobs`)."),
        @flat(conn: LabelServerArgs),
    }
    /// `folo label create`.
    pub struct LabelCreateArgs {
        @pos(name: String, "The job's name (also the default name of its dataset)."),
        @arg(classes: Vec<String>, [long, value_delimiter = ',', required = true, num_args = 1..], "The classes to find, comma-separated or repeated (1 to 80)."),
        @arg(instructions: String, [long, default_value = "", hide_default_value = true], "What the agent should know: what counts as each class, what to skip."),
        @arg(paths: Vec<String>, [long = "path", value_name = "PATH"], "Folders (searched recursively) or image files on the server's machine to add; read in place."),
        @flat(conn: LabelServerArgs),
    }
    /// `folo label add`.
    pub struct LabelAddArgs {
        @pos(job: String, "The job's id."),
        @arg(paths: Vec<String>, [required = true], "Folders (searched recursively) or image files on the server's machine; read in place."),
        @flat(conn: LabelServerArgs),
    }
}

define_value_enums! {
    /// An agent CLI.
    pub enum AgentArg { Claude => "Claude Code (`claude`).", Codex => "Codex (`codex`).", Antigravity => "Antigravity (`agy`)." }
    /// A reasoning effort.
    pub enum EffortArg { Low => "Fewest reasoning tokens.", Medium => "Medium.", High => "Most." }
    /// An image status.
    pub enum ImageStatusArg {
        Pending => "Not labeled yet.",
        Labeling => "In an agent call now.",
        Labeled => "Labeled.",
        Failed => "An agent call failed and it has no labels (a labeled image keeps its labels and status).",
    }
}

define_args! {
    /// `folo label start`.
    pub struct LabelStartArgs {
        @pos(job: String, "The job's id."),
        @arg(agent: AgentArg, [long, value_enum], "The agent to ask."),
        @opt(model: String, "Its model [default: the agent's, `folo label agents`]."),
        @enum_opt(effort: EffortArg, "Reasoning effort [default: the agent's]."),
        @flag(fast, "Codex's Fast tier (priority processing, which uses more of the plan); only models that offer it."),
        @arg(images: Vec<String>, [long, value_delimiter = ',', num_args = 1..], "Exactly these images (comma-separated ids), e.g. to ask again with a --note."),
        @arg(all: bool, [long, conflicts_with = "images"], "Every image, replacing the labels they have (hand-drawn ones too); default: the unlabeled ones."),
        @arg(note: String, [long, default_value = "", hide_default_value = true], "An extra instruction for this run only, e.g. what the last labels got wrong."),
        @opt(batch: u32, "Images per agent call (1 to 16) [default: the agent's]."),
        @opt(parallel: u32, "Agent calls in flight (1 to 8) [default: 3]."),
        @flag(wait, "Wait until the run ends, printing its progress (always so without a `folo serve`)."),
        @flat(conn: LabelServerArgs),
    }
    /// `folo label status`.
    pub struct LabelStatusArgs {
        @pos(job: String, "The job's id."),
        @def(log: u32 = 5, "How many of the last log lines to show (0 to 50)."),
        @flat(conn: LabelServerArgs),
    }
    /// `folo label images`.
    pub struct LabelImagesArgs {
        @pos(job: String, "The job's id."),
        @enum_opt(status: ImageStatusArg, "Only images with this status."),
        @opt(reviewed: bool, "Only reviewed (true) or not reviewed (false) images."),
        @flag(boxes, "Include each image's boxes ([class, x1, y1, x2, y2] in pixels of its default 1024 px view, which `size`\ngives) and their revision."),
        @def(offset: u64 = 0, "Skip this many matching images."),
        @def(limit: u64 = 50, "List at most this many (1 to 1000)."),
        @flat(conn: LabelServerArgs),
    }
    /// `folo label view`.
    pub struct LabelViewArgs {
        @pos(job: String, "The job's id."),
        @pos(image: Option<String>, "The image's id [default: the next image to review]."),
        @arg(output: Option<PathBuf>, [long, short], "Where to write the JPEG [default: <job>-<image>.jpg in the current folder]; never one of the job's images."),
        @def(size: u32 = 1024, "Long side of the view in pixels (256 to 1568; never more than the image's own)."),
        @def(from: u32 = 1, "The first box to list [>= 1] (a dense image lists 300 at a time)."),
        @flat(conn: LabelServerArgs),
    }
    /// `folo label set`.
    pub struct LabelSetArgs {
        @pos(job: String, "The job's id."),
        @pos(image: String, "The image's id."),
        @arg(boxes: Vec<String>, [long = "box", value_name = "C,X1,Y1,X2,Y2"], "A box as CLASS,X1,Y1,X2,Y2 (class index, name, `id:INDEX`, or `name:CLASS`, corners in pixels of the view,\nsee --size), repeatable: the image's boxes become exactly these. A box given as `folo label view` lists it\nkeeps its exact pixels."),
        @arg(clear: bool, [long, conflicts_with = "boxes"], "Remove every box (a background image)."),
        @arg(remove: Vec<u32>, [long, value_name = "N"], "Remove box N [>= 1] (as `folo label view` numbers them), repeatable."),
        @arg(relabel: Vec<String>, [long, value_name = "N=CLASS"], "Give box N another class, as N=CLASS (index, name, `id:INDEX`, or `name:CLASS`), repeatable."),
        @arg(add: Vec<String>, [long, value_name = "C,X1,Y1,X2,Y2"], "Add a box, as CLASS,X1,Y1,X2,Y2 (index, name, `id:INDEX`, or `name:CLASS`), repeatable."),
        @arg(expect: String, [long, required = true, value_name = "REVISION", value_parser = NonEmptyStringValueParser::new()], "The revision of the boxes the edit was made on (`folo label view` prints it), required: box numbers are\nthat revision's, and boxes the edit does not list are that revision's too. Another revision now: refused."),
        @opt_vn(size: String, "WxH", "The view the coordinates are in, as WxH (`folo label view` prints it); required with --box and --add."),
        @flat(conn: LabelServerArgs),
    }
    /// `folo label review`.
    pub struct LabelReviewArgs {
        @pos(job: String, "The job's id."),
        @arg(images: Vec<String>, [required = true], "The images whose boxes are right."),
        @flag(undo, "Mark them not reviewed instead."),
        @arg(expect: Vec<String>, [long, value_name = "IMAGE=REVISION"], "IMAGE=REVISION: mark IMAGE only if its boxes are still that revision (as checked), repeatable."),
        @flat(conn: LabelServerArgs),
    }
    /// `folo label export`.
    pub struct LabelExportArgs {
        @pos(job: String, "The job's id."),
        @opt(name: String, "The dataset's name [default: the job's]."),
        @def(val_fraction: f32 = 0.2, "Share of the images in the val split (0 to 0.5)."),
        @def(seed: u64 = 0, "Seed of the train / val shuffle."),
        @flat(conn: LabelServerArgs),
    }
}
