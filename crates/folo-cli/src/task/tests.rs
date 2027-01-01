//! Commands for models other than detectors, run in this process. `tests/task_*.rs` run the program itself.

use std::path::PathBuf;
use std::sync::LazyLock;

use clap::FromArgMatches;
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::ImageFormat;
use folo_data::dataset::classify::{SyntheticClassifyConfig, write_synthetic_image_folder};
use folo_data::dataset::depth::{SyntheticDepthConfig, write_depth};
use folo_data::dataset::obb::{SyntheticObbConfig, write_synthetic_obb};
use folo_nn::io::safetensors::{self, TensorInfo};
use folo_nn::io::{FileKind, ModelConfig, TaskKind};
use folo_test_support::TestDir;
use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_vision::depth::{DepthRange, FoloDepthModel};
use folo_vision::obb::FoloObbModel;
use folo_vision::semseg::FoloSemSegModel;
use folo_vision::{FoloModel, FoloV2Config, FoloV2Model};

use super::classify::Classify;
use super::depth::Depth;
use super::obb::Obb;
use super::*;
use crate::cli::Command;
use crate::output::ExitCode;

pub(super) const SHAPES: [&str; 3] = ["circle", "ring", "square"];
pub(super) const TURNED: [&str; 2] = ["bar", "arrow"];

pub(super) fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_string()).collect()
}

/// All weights of a model.
pub(super) fn weights(model: &dyn Module) -> Vec<Vec<f32>> {
    model.named_tensors().iter().map(|t| t.tensor.to_vec().unwrap()).collect()
}

/// The command line of the program, built once for all commands of a test.
static PROGRAM: LazyLock<clap::Command> = LazyLock::new(|| {
    let mut program = Cli::command();
    program.build();
    program
});

/// A folder with model files and datasets. `@` in a command stands for it.
pub(super) struct Files(TestDir);

impl Files {
    pub(super) fn new(tag: &str) -> Self {
        Files(TestDir::new(tag))
    }

    pub(super) fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// `@shapes`, an image folder with an image of each class to train on and one to validate on.
    fn shapes(self, name: &str, classes: &[&str]) -> Self {
        let cfg = SyntheticClassifyConfig {
            train_per_class: 1,
            val_per_class: 1,
            classes: names(classes),
            imgsz: 32,
            seed: 5,
            ..Default::default()
        };
        write_synthetic_image_folder(&cfg, &self.at(name), ImageFormat::Png).unwrap();
        self
    }

    /// `@turned`, two training images with rotated boxes.
    fn turned(self) -> Self {
        let classes = names(&TURNED);
        let cfg = SyntheticObbConfig {
            images: 2,
            classes,
            imgsz: 32,
            seed: 5,
            val_fraction: 0.0,
            ..Default::default()
        };
        write_synthetic_obb(&cfg, &self.at("turned"), ImageFormat::Png).unwrap();
        self
    }

    /// `@detector.folo`.
    pub(super) fn detector(self) -> Self {
        let mut model = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(1)).unwrap();
        model.set_classes(names(&["cat", "dog"])).unwrap();
        model.save(self.at("detector.folo")).unwrap();
        self
    }

    /// `@v2.folo`, a detector of the second generation.
    pub(super) fn v2(self) -> Self {
        let mut model = FoloV2Model::with_rng(FoloV2Config::new("n", 2).unwrap(), &mut Rng::seed(1)).unwrap();
        model.set_classes(names(&["cat", "dog"])).unwrap();
        model.save(self.at("v2.folo")).unwrap();
        self
    }

    /// `@classify.folo`, a classifier with a small head.
    pub(super) fn classifier(self) -> Self {
        let head = ClassifyHeadConfig { embed: 32, dropout: 0.25 };
        let config = ModelConfig::new("n", SHAPES.len()).unwrap();
        let mut model = FoloClassifier::with_rng(&config, head, &mut Rng::seed(1)).unwrap();
        model.set_classes(names(&SHAPES)).unwrap();
        model.set_imgsz(32);
        model.eval();
        model.save(self.at("classify.folo")).unwrap();
        self
    }

    /// `@obb.folo`, an oriented-box model with this head.
    pub(super) fn obb(self, head: &str) -> Self {
        let config = ModelConfig { head: head.into(), ..ModelConfig::new("n", TURNED.len()).unwrap() };
        let mut model = FoloObbModel::with_rng(&config, &mut Rng::seed(1)).unwrap();
        model.set_classes(names(&TURNED)).unwrap();
        model.set_imgsz(32);
        model.eval();
        model.save(self.at("obb.folo")).unwrap();
        self
    }

    /// `@depth.folo` and `@semseg.folo`, models that give every pixel a value.
    fn maps(self) -> Self {
        let config = ModelConfig::new("n", 2).unwrap();
        FoloSemSegModel::new(&config, &mut Rng::seed(1)).unwrap().save(self.at("semseg.folo")).unwrap();
        self.depth_model(20.0)
    }

    /// `@depth.folo`, a model that predicts depths up to `max_depth`.
    fn depth_model(self, max_depth: f32) -> Self {
        let range = DepthRange { min_depth: 0.5, max_depth };
        let config = ModelConfig::new("n", 2).unwrap();
        let mut model = FoloDepthModel::new(&config, range, &mut Rng::seed(1)).unwrap();
        model.set_imgsz(32);
        model.save(self.at("depth.folo")).unwrap();
        self
    }

    /// `@depth.folo`, a depth model with a weight that is no number.
    pub(super) fn damaged(self) -> Self {
        let range = DepthRange { min_depth: 0.5, max_depth: 20.0 };
        let config = ModelConfig::new("n", 2).unwrap();
        let mut model = FoloDepthModel::new(&config, range, &mut Rng::seed(1)).unwrap();
        model.set_imgsz(32);
        let parameters = model.named_parameters();
        let (_, bias) = parameters.iter().find(|(name, _)| name == "depth.out.bias").unwrap();
        {
            let _guard = folo_core::no_grad();
            bias.copy_from(&Tensor::from_vec(vec![f32::NAN; bias.numel()], bias.dims()).unwrap()).unwrap();
        }
        model.save(self.at("depth.folo")).unwrap();
        self
    }

    /// `@rooms`, an image with its depth map to validate on.
    pub(super) fn rooms(self) -> Self {
        let cfg = SyntheticDepthConfig {
            images: 1,
            width: 32,
            height: 32,
            val_fraction: 1.0,
            ..Default::default()
        };
        write_depth(&cfg, &self.at("rooms"), ImageFormat::Png).unwrap();
        self
    }

    /// `@<task>.folo`, a file of this task with one tensor.
    fn of_task(self, task: &str) -> Self {
        let config = json!({ "family": format!("folo-{task}"), "spec": 1 });
        let kind = TaskKind::parse(task).unwrap();
        let meta = CustomMetadata::new(kind, FileKind::Weights, task, config).unwrap();
        let tensors = [("backbone.weight".into(), Tensor::zeros([2, 3]))];
        safetensors::write_file(&self.at(&format!("{task}.folo")), Some(&meta.to_map()), &tensors).unwrap();
        self
    }

    /// Reads a command line as the program does, on the CPU unless it names a device.
    fn parse(&self, command: &str) -> Result<Cli, CliError> {
        let device = ["train", "val", "predict"].iter().any(|c| command.starts_with(c));
        let device = if device && !command.contains("--device") { " --device cpu" } else { "" };
        let line = format!("folo {command}{device}").replace('@', &format!("{}/", self.0.display()));
        let args: Vec<_> = line.split_whitespace().map(std::ffi::OsString::from).collect();
        let usage = |e: clap::Error| crate::usage_cli_error(&PROGRAM, &args, &e);
        let matches = PROGRAM.clone().try_get_matches_from(&args).map_err(usage)?;
        let mut cli = Cli::from_arg_matches(&matches).map_err(usage)?;
        let explicit = matches.subcommand().map(|(_, m)| crate::explicit_args(m)).unwrap_or_default();
        match &mut cli.command {
            Command::Train(args) => args.explicit = explicit,
            Command::Val(args) => args.explicit = explicit,
            Command::Predict(args) => args.explicit = explicit,
            _ => {}
        }
        Ok(cli)
    }

    /// The arguments of `folo train`.
    pub(super) fn train_args(&self, flags: &str) -> TrainArgs {
        let Command::Train(args) = self.parse(&format!("train {flags}")).unwrap().command else { panic!() };
        args
    }

    fn run(&self, command: &str) -> Result<(), CliError> {
        crate::run(self.parse(command)?, Out { json: false })
    }

    /// Checks that a command fails with this exit code and error code, and says `needle` in its message or hint.
    #[track_caller]
    fn refuses(&self, exit: ExitCode, code: &str, needle: &str, command: &str) {
        let e = self.run(command).expect_err(command);
        assert_eq!((e.exit, e.code.as_str()), (exit, code), "{command}: {}", e.message);
        let text = format!("{} {}", e.message, e.hint.unwrap_or_default());
        assert!(text.contains(needle), "{command}: {text}");
    }
}

#[test]
fn every_task_value_but_detect_has_its_training() {
    let names: Vec<_> = TaskArg::value_variants()
        .iter()
        .filter(|t| **t != TaskArg::Detect)
        .map(|t| t.to_possible_value().unwrap().get_name().to_string())
        .collect();
    let trained = TASKS.iter().filter(|t| t.train.is_some()).map(|t| t.name);
    assert_eq!(names, trained.collect::<Vec<_>>());
}

#[test]
fn flags_that_a_task_does_not_use_are_refused_by_name() {
    let given = |ids: &[&str]| ids.iter().map(|id| id.to_string()).collect::<Vec<_>>();
    // `input` and `TrainArgs` are clap's groups.
    check_flags("train", "pose", &given(&["input", "TrainArgs", "data"]), &["data"]).unwrap();
    let e = check_flags("train", "pose", &given(&["data", "close_mosaic"]), &["data", "imgsz"]).unwrap_err();
    assert_eq!(e.message, "`folo train` does not use --close-mosaic for pose models");
    assert!(e.hint.unwrap().ends_with("take --data, --imgsz"));
}

#[test]
fn training_flags_that_do_not_fit_are_refused() {
    let f = Files::new("task-train-flags").shapes("shapes", &SHAPES).turned().rooms().obb("o2m");
    let train = |task: &str, flags: &str| {
        let data = match task {
            "obb" => "@turned",
            "depth" => "@rooms",
            _ => "@shapes",
        };
        format!("train --task {task} --data {data} --project @runs {flags}")
    };
    for (task, flags, needle) in [
        ("classify", "--mosaic 0.5", "not use --mosaic for classify"),
        ("classify", "--head o2o", "not use --head for classify"),
        ("classify", "--format yolo", "not use --format for classify"),
        ("classify", "--batch auto", "--batch auto"),
        ("classify", "--hsv 0.1,0.2", "--hsv takes three gains"),
        ("obb", "--resume @obb.folo", "not use --resume for obb"),
        ("obb", "--format coco", "YOLO"),
        ("obb", "--device gpu:0,1", "one device"),
        ("obb", "--max-depth 80", "not use --max-depth for obb"),
        ("detect", "--max-depth 80", "--max-depth for depth models, not for detectors"),
        ("detect", "--depth-scale 256", "add --task depth"),
        ("depth", "--mosaic 0.5", "not use --mosaic for depth"),
        ("depth", "--hsv 0,0,0", "not use --hsv for depth"),
        ("depth", "--cos-lr", "not use --cos-lr for depth"),
        ("depth", "--format yolo", "not use --format for depth"),
        ("depth", "--resume @obb.folo", "not use --resume for depth"),
        ("depth", "--optimizer musgd", "adamw or sgd"),
        ("depth", "--batch auto", "--batch auto"),
    ] {
        f.refuses(ExitCode::Usage, "usage", needle, &train(task, flags));
    }
    for (task, flags, needle) in [
        ("classify", "--epochs 0", "epochs"),
        ("classify", "--set mosaic=0.5", "mosaic"),
        ("classify", "--imgsz 64 --set label_smoothing=2", "smoothing"),
        ("classify", "--set dropout=1.5", "dropout"),
        ("classify", "--set augment.min_area=0", "min_area"),
        ("classify", "--imgsz 65", "32"),
        ("obb", "--imgsz 64 --set augment.mixup=0.5", "mixup"),
        ("obb", "--set augment={}", "name one key"),
        ("obb", "--model folo-q", "folo-q"),
        ("depth", "--min-depth 5 --max-depth 2", "min_depth < max_depth"),
        ("depth", "--max-depth inf", "max_depth"),
        ("depth", "--set min_depth=0", "min_depth"),
        ("depth", "--depth-scale 0", "--depth-scale"),
        ("depth", "--set depth_scale=-1", "--depth-scale"),
        ("depth", "--set loss.nope=1", "no training key `nope`"),
        ("depth", "--set loss.grad_gain=many", "--set loss.grad_gain=1"),
        ("depth", "--set augment.hsv_h=0", "no training key `augment`"),
        ("depth", "--imgsz 65", "32"),
        ("depth", "--epochs 0", "epochs"),
    ] {
        f.refuses(ExitCode::Usage, "invalid_config", needle, &train(task, flags));
    }
    assert!(!f.at("runs").exists(), "a refused run leaves no folder");
}

#[test]
fn files_that_do_not_fit_a_task_are_refused() {
    let f = Files::new("task-files").shapes("shapes", &SHAPES).turned().rooms().classifier().obb("o2m");
    let f = f.depth_model(20.0);
    let obb = FoloFile::open(f.at("obb.folo")).unwrap();
    let (meta, tensors) =
        (obb.as_custom_metadata().unwrap(), [("other.weight".into(), Tensor::zeros([2, 3]))]);
    safetensors::write_file(&f.at("bare.folo"), Some(&meta.to_map()), &tensors).unwrap();
    std::fs::create_dir_all(f.at("depth-run/weights")).unwrap();
    std::fs::copy(f.at("depth.folo"), f.at("depth-run/weights/last.folo")).unwrap();
    let (usage, missing, failed) = (ExitCode::Usage, ExitCode::NotFound, ExitCode::Runtime);
    let train = "train --imgsz 64 --project @runs";
    for (exit, code, needle, command) in [
        // Each dataset is for one of the tasks.
        (missing, "dataset_not_found", "none", format!("{train} --task classify --data @none")),
        (failed, "invalid_dataset", "", format!("{train} --task classify --data @turned")),
        (
            missing,
            "model_not_found",
            "",
            format!("{train} --task classify --data @shapes --weights @none.folo"),
        ),
        // `--task classify` starts from such a file, so the error is about its weights.
        (
            failed,
            "invalid_weights",
            "no backbone tensor of this `folo-n-obb` file fits",
            format!("{train} --task classify --data @shapes --weights @bare.folo"),
        ),
        (
            usage,
            "usage",
            "is a classify model",
            format!("{train} --task obb --data @turned --weights @classify.folo"),
        ),
        (
            usage,
            "usage",
            "start from a detector or an obb model",
            format!("{train} --task obb --data @turned --weights @classify.folo"),
        ),
        (usage, "usage", "is a classify model", format!("{train} --data @turned --model @classify.folo")),
        (usage, "usage", "add --task classify", format!("{train} --data @turned --model @classify.folo")),
        (usage, "usage", "add --task depth", format!("{train} --data @turned --weights @depth.folo")),
        (usage, "usage", "whose runs cannot be resumed", "train --resume @depth.folo".into()),
        (usage, "usage", "last.folo is a depth model, whose runs", "train --resume @depth-run".into()),
        // A folder without a checkpoint: what counts is that the task has none.
        (usage, "usage", "not use --resume for obb", "train --task obb --resume @shapes".into()),
        (
            usage,
            "usage",
            "start from a detector or a depth model",
            format!("{train} --task depth --data @rooms --weights @obb.folo"),
        ),
        (missing, "dataset_not_found", "images/train", format!("{train} --task depth --data @none")),
        // It has only an image to validate on.
        (failed, "invalid_dataset", "depths/train", format!("{train} --task depth --data @rooms")),
        (
            failed,
            "invalid_dataset",
            "no test images",
            "val --model @obb.folo --data @turned --split test".into(),
        ),
        // A detector-only command keeps refusing the files.
        (failed, "invalid_weights", "", "quantize --model @obb.folo --data @turned".into()),
    ] {
        f.refuses(exit, code, needle, &command);
    }
    assert!(!f.at("runs").exists(), "a refused run leaves no folder");
}

#[test]
fn a_model_of_a_task_that_a_command_does_not_support_is_named() {
    let f = Files::new("task-unsupported").turned().maps().obb("o2m");
    let f = f.of_task("world").of_task("omni-rl").of_task("video");
    std::fs::write(f.at("text.folo"), "no weights").unwrap();
    let error = |command: &str| {
        let e = f.run(command).expect_err(command);
        assert_eq!(
            (e.exit, e.code.as_str()),
            (ExitCode::Runtime, "invalid_weights"),
            "{command}: {}",
            e.message
        );
        (e.message, e.hint.unwrap_or_default())
    };
    let image = std::fs::read_dir(f.at("turned/images/train")).unwrap().next().unwrap().unwrap().path();
    for start in ["--weights", "--model", "--resume"] {
        let data = if start == "--resume" { "" } else { "--data @turned --project @runs" };
        let (message, hint) = error(&format!("train {start} @semseg.folo {data}"));
        assert!(message.ends_with("is a semseg model, which `folo train` does not support yet"), "{message}");
        assert!(hint.contains("the Rust API trains it") && hint.contains("docs/VISION.md#"), "{hint}");
    }
    for (command, kind, needle) in [
        ("predict --model @world.folo", "a world model, which `folo predict` does", "folo world --help"),
        ("predict --model @omni-rl.folo", "an omni-rl model, which `folo predict` does", "folo omni --help"),
        ("predict --model @video.folo", "a video model, which `folo predict` does", "takes detectors"),
        (
            "profile --model @obb.folo --device cpu",
            "an obb model, which `folo profile` does",
            "`folo predict`, `folo val`",
        ),
        (
            "profile --model @depth.folo --device cpu",
            "a depth model, which `folo profile` does",
            "`folo predict`, `folo val`",
        ),
        (
            "quantize --model @semseg.folo --data @turned --output @no.folo",
            "a semseg model, which `folo quantize` does",
            "`folo predict`, `folo val`",
        ),
        ("describe @world.folo", "a world model, which `folo describe` does", "folo world --help"),
    ] {
        let command = if command.starts_with("predict") {
            format!("{command} {}", image.display())
        } else {
            command.into()
        };
        let (message, hint) = error(&command);
        assert!(
            message.ends_with(&format!("is {kind} not support")) && hint.contains(needle),
            "{message} {hint}"
        );
    }
    // What is not a weights file is still called that.
    assert!(error("export --model @text.folo").0.contains("text.folo is not a .folo weights file ("));
    assert!(!f.at("runs").exists() && !f.at("no.folo").exists());
}

#[test]
fn models_of_maps_are_described() {
    let f = Files::new("task-describe-maps").maps();
    let of = |name: &str| crate::weights::inspect(&f.at(name)).unwrap();
    let depth = of("depth.folo");
    assert_eq!((&depth["task"], &depth["arch"]), (&json!("depth"), &json!("folo-n-depth")));
    assert_eq!((&depth["min_depth"], &depth["max_depth"]), (&json!(0.5), &json!(20.0)));
    assert!(depth.get("classes").is_none() && depth.get("head").is_none(), "{depth}");
    let semseg = of("semseg.folo");
    assert_eq!((&semseg["task"], &semseg["classes"]), (&json!("semseg"), &json!(["class0", "class1"])));
    assert_eq!((&semseg["ignore_index"], &semseg["imgsz"]), (&json!(255), &json!(640)));
}

#[test]
fn flags_of_detectors_are_refused_for_the_other_commands() {
    let f = Files::new("task-other-flags").shapes("shapes", &SHAPES).classifier().obb("o2m");
    let refused = |command: &str, flags: &[&str]| {
        for flags in flags {
            f.refuses(ExitCode::Usage, "usage", "", &format!("{command} {flags}"));
        }
    };
    refused(
        "val --model @classify.folo --data @shapes",
        &["--tta-hflip", "--coco", "--conf 0.1", "--precision int8"],
    );
    let image = "@shapes/val/ring";
    refused(
        &format!("predict --model @classify.folo {image}"),
        &[
            "--conf 0.1",
            "--classes ring",
            "--agnostic-nms",
            "--save @x --save-txt",
            "--track",
            "--tile 32",
            "--rect",
        ],
    );
    refused(
        &format!("predict --model @obb.folo {image}"),
        &["--track", "--tile 32", "--save @x --save-crop", "--save-txt", "--classes ring", "--rect --square"],
    );
    assert!(!f.at("x").exists());
    refused("export --model @obb.folo --format onnx --output @no.onnx", &["--head o2m"]);
    refused("export --model @classify.folo --format onnx --output @no.onnx", &["--project-neck"]);
    // These graphs do not select boxes, whatever the header of the file says.
    for model in ["classify.folo", "obb.folo"] {
        let file = FoloFile::open(f.at(model)).unwrap();
        let mut header = file.as_custom_metadata().unwrap().to_map();
        header.insert("folo.onnx.max_det".into(), "9".into());
        let tensor = |info: &TensorInfo| (info.name.clone(), file.tensor(&info.name).unwrap());
        let tensors: Vec<_> = file.tensor_infos().iter().map(tensor).collect();
        let path = f.at(&format!("old-{model}"));
        safetensors::write_file(&path, Some(&header), &tensors).unwrap();
        for decode in ["", " --decode"] {
            let export =
                format!("export --model @old-{model} --format onnx --output @no.onnx --max-det 5{decode}");
            f.refuses(ExitCode::Usage, "usage", "this graph does not select boxes", &export);
        }
    }
    assert!(!f.at("no.onnx").exists());
}

#[test]
fn flags_of_depth_models_and_of_the_others_do_not_mix() {
    let f = Files::new("task-depth-flags").rooms().maps().detector().obb("o2m");
    let image = "@rooms/images/val/000000.png";
    let (usage, config) = (ExitCode::Usage, "invalid_config");
    for model in ["detector", "obb", "semseg"] {
        for (command, flag) in [
            ("val --data @rooms", "--depth-scale 500"),
            ("val --data @rooms", "--median-scaling"),
            ("predict", "--save @x --save-maps"),
        ] {
            let name = flag.split(' ').find(|word| !["--save", "@x"].contains(word)).unwrap();
            if (model, name) == ("semseg", "--save-maps") {
                continue;
            }
            let place = if command == "predict" { image } else { "" };
            f.refuses(usage, "usage", name, &format!("{command} --model @{model}.folo {place} {flag}"));
        }
    }
    let command = format!("predict --model @detector.folo {image} --save @x --save-maps");
    f.refuses(usage, "usage", "--save-maps for depth and semseg models, not for", &command);
    for flag in ["--save-maps --depth-scale 256", "--save-txt", "--conf 0.1", "--classes class0", "--track"] {
        let command = format!("predict --model @semseg.folo {image} --save @x {flag}");
        f.refuses(usage, "usage", "for semseg models", &command);
    }
    let export = "export --model @semseg.folo --format onnx --output @no.onnx";
    for flag in ["--head o2m", "--project-neck", "--max-det 3", "--decode --max-det 3"] {
        let name = flag.split(' ').rfind(|word| word.starts_with("--")).unwrap();
        f.refuses(usage, "usage", name, &format!("{export} {flag}"));
    }
    // A model that does not exist is not called something else than a depth model.
    let missing = "val --model @none.folo --data @rooms --depth-scale 500";
    f.refuses(ExitCode::NotFound, "model_not_found", "", missing);
    // The same for a damaged file, which can have been one.
    let depth = std::fs::read(f.at("depth.folo")).unwrap();
    std::fs::write(f.at("cut.folo"), &depth[..depth.len() / 2]).unwrap();
    for (command, flags) in [
        ("val --data @rooms", "--depth-scale 500".to_string()),
        ("predict", format!("{image} --save @x --save-maps")),
    ] {
        let command = format!("{command} --model @cut.folo {flags}");
        f.refuses(ExitCode::Runtime, "invalid_weights", "cut.folo", &command);
    }

    for flag in ["--conf 0.1", "--max-det 3", "--classes cat", "--save @x --save-txt", "--track", "--tile 32"]
    {
        let command = format!("predict --model @depth.folo {image} {flag}");
        f.refuses(usage, "usage", "for depth models", &command);
    }
    let val = "val --model @depth.folo --data @rooms";
    for flag in ["--conf 0.1", "--max-det 3", "--coco", "--tta-hflip"] {
        f.refuses(usage, "usage", "for depth models", &format!("{val} {flag}"));
    }
    f.refuses(usage, "usage", "--precision int8", &format!("{val} --precision int8"));
    for scale in ["0", "nan", "inf"] {
        f.refuses(usage, config, "--depth-scale", &format!("{val} --depth-scale {scale}"));
    }
    // `--save-maps` needs a folder, and `--depth-scale` the maps.
    for flags in ["--save-maps", "--save @x --depth-scale 256"] {
        f.refuses(usage, "usage", "required", &format!("predict --model @depth.folo {image} {flags}"));
    }
    let export = "export --model @depth.folo --format onnx --output @no.onnx";
    for flag in ["--decode", "--head o2m", "--project-neck", "--max-det 3", "--max-det 300"] {
        f.refuses(usage, "usage", flag.split(' ').next().unwrap(), &format!("{export} {flag}"));
    }
    let export = "export --model @depth.folo --output @no.folo --max-det 300";
    f.refuses(usage, "usage", "--max-det only applies to --format onnx", export);
    f.refuses(ExitCode::Runtime, "invalid_dataset", "no test images", &format!("{val} --split test"));
    f.refuses(ExitCode::NotFound, "dataset_not_found", "none", "val --model @depth.folo --data @none");
    assert!(["x", "no.onnx", "no.folo"].iter().all(|name| !f.at(name).exists()));
}

#[test]
fn depth_maps_never_replace_a_file_that_is_needed() {
    let f = Files::new("task-depth-save").rooms().depth_model(100.0);
    let predict = |flags: &str| format!("predict --model @depth.folo --save-maps {flags}");
    // 100 m are 100,000 mm, which 16 bits cannot hold.
    let refuses = |needle: &str, flags: &str| f.refuses(ExitCode::Usage, "usage", needle, &predict(flags));
    refuses("pass --depth-scale 655 or less", "@rooms/images/val --save @out");
    // The folder of the dataset holds the image and the map it was measured with.
    let map = f.at("rooms/depths/val/000000.png");
    let before = std::fs::read(&map).unwrap();
    refuses("the copies could replace it", "@rooms/images --save @rooms --depth-scale 500");
    assert_eq!(std::fs::read(&map).unwrap(), before);
    // The copy of an image in a folder `depths` has the place of a map.
    refuses("--save-maps would mix depth maps", "@rooms --save @out --depth-scale 500");
    assert!(!f.at("out").exists() && !f.at("rooms/val").exists());
    // A picture has the name of its map, and a link can bring both to one folder.
    #[cfg(unix)]
    {
        std::fs::create_dir(f.at("linked")).unwrap();
        std::os::unix::fs::symlink(".", f.at("linked/depths")).unwrap();
        refuses("would be the same file", "@rooms/images/val --save @linked --depth-scale 500");
        assert_eq!(std::fs::read_dir(f.at("linked")).unwrap().count(), 1, "only the link");
    }

    f.run(&predict("@rooms/images/val --save @out --depth-scale 655")).unwrap();
    let units = folo_data::dataset::depth::DepthUnits { depth_scale: 655.0, ..Default::default() };
    let saved = folo_data::dataset::depth::read_depth(&f.at("out/depths/000000.png"), &units).unwrap();
    assert_eq!((saved.num_valid(), saved.width), (32 * 32, 32));
}

#[test]
fn depths_that_are_not_finite_numbers_are_an_error() {
    let f = Files::new("task-depth-damaged").rooms().damaged();
    for command in [
        "val --data @rooms",
        "predict @rooms/images/val",
        "predict @rooms/images/val --save @out --save-maps",
    ] {
        let needle = "its weights are damaged, or too large for f32";
        f.refuses(ExitCode::Runtime, "internal", needle, &format!("{command} --model @depth.folo"));
    }
    assert!(!f.at("out").exists());
}

#[test]
fn a_depth_model_is_exported_in_every_format() {
    let f = Files::new("task-export-depth").depth_model(20.0);
    let mut model = Depth::load(&FoloFile::open(f.at("depth.folo")).unwrap(), Purpose::Inference).unwrap();
    Depth::fuse(&mut model).unwrap();
    let axes = DynamicAxes { batch: true, hw: false };
    let graph = Depth::to_onnx(&model, &OnnxOptions::new(32), axes).unwrap();
    assert_eq!(graph.outputs.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), ["depth"]);
    for format in ["folo", "folo-f16", "weights"] {
        f.run(&format!("export --model @depth.folo --format {format} --output @{format}.folo")).unwrap();
        let made = crate::weights::inspect(&f.at(&format!("{format}.folo"))).unwrap();
        assert_eq!((&made["task"], &made["max_depth"]), (&json!("depth"), &json!(20.0)));
    }
}

#[test]
fn a_classifier_is_measured_on_the_classes_that_a_dataset_has() {
    let f = Files::new("task-some-classes")
        .shapes("some", &["ring", "square"])
        .shapes("other", &["ring", "star"])
        .classifier();
    let file = FoloFile::open(f.at("classify.folo")).unwrap();
    let model = Classify::load(&file, Purpose::Inference).unwrap();
    let data = f.at("some");
    let on = Evaluation {
        data: data.to_str().unwrap(),
        split: SplitArg::Val,
        imgsz: 32,
        batch: 1,
        depth_scale: None,
        median_scaling: false,
    };
    let found = Classify::evaluate(&model, &on).unwrap();
    let tested: Vec<_> = found.per_class.iter().map(|(class, _)| *class).collect();
    assert_eq!((found.images, tested), (2, vec![1, 2]));
    let val = "val --model @classify.folo --data @other";
    f.refuses(ExitCode::Runtime, "invalid_dataset", "star", val);
    f.refuses(ExitCode::Runtime, "invalid_dataset", "folo describe", val);
}

/// Exports `@<task>.folo` as every kind of `.folo` file and as both kinds of ONNX graph, whose outputs have the names
/// `raw` and `decoded`.
fn exports<T: FindTask>(f: &Files, raw: &[&str], decoded: &str) {
    let source = f.at(&format!("{}.folo", T::NAME));
    for (format, fused, dtype) in
        [("folo", true, "F32"), ("folo-f16", true, "F16"), ("weights", false, "F32")]
    {
        let command =
            format!("export --model @{0}.folo --format {format} --output @{0}-{format}.folo", T::NAME);
        f.run(&command).unwrap();
        let made = crate::weights::inspect(&f.at(&format!("{}-{format}.folo", T::NAME))).unwrap();
        assert_eq!(
            (&made["task"], &made["fused"], &made["dtype"], &made["arch"]),
            (&json!(T::NAME), &json!(fused), &json!(dtype), &json!(format!("folo-n-{}", T::NAME))),
        );
    }
    let load = |path: &Path| T::load(&FoloFile::open(path).unwrap(), Purpose::Inference).unwrap();
    let mut model = load(&source);
    T::fuse(&mut model).unwrap();
    let mut rng = Rng::seed(3);
    let pixels = (0..48 * 32 * 3).map(|_| rng.uniform(0.0, 256.0) as u8).collect();
    let image = [Image::from_raw(48, 32, pixels).unwrap()];
    let nms = NmsConfig { conf: 1e-4, max_det: 3, ..Default::default() };
    let found = |model: &T::Model| {
        let found = T::predict(model, &image, 32.into(), &nms).unwrap().remove(0);
        found.iter().map(|f| (T::label(f), T::place(f))).collect::<Vec<_>>()
    };
    let want = found(&model);
    assert_eq!(want.len(), 3);
    let fused = load(&f.at(&format!("{}-folo.folo", T::NAME)));
    assert_eq!(found(&fused), want, "fusing before or after the export is the same");

    for (decode, outputs) in [(false, raw), (true, &[decoded][..])] {
        let opts = OnnxOptions { decode, ..OnnxOptions::new(32) };
        let graph = T::to_onnx(&model, &opts, DynamicAxes { batch: !decode, hw: false }).unwrap();
        assert_eq!(graph.outputs.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), outputs);
    }
}

#[test]
fn a_classifier_is_exported_in_every_format() {
    exports::<Classify>(&Files::new("task-export-classify").classifier(), &["logits"], "probs");
}

#[test]
fn an_obb_model_is_exported_in_every_format() {
    let f = Files::new("task-export-obb").obb("o2m");
    exports::<Obb>(&f, &["box_raw", "cls_raw", "angle_raw"], "detections");
}
