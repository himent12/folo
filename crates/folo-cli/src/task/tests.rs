//! Commands for models other than detectors, run in this process. `tests/task_*.rs` run the program itself.

use std::path::PathBuf;
use std::sync::LazyLock;

use clap::FromArgMatches;
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::ImageFormat;
use folo_data::dataset::classify::{SyntheticClassifyConfig, write_synthetic_image_folder};
use folo_data::dataset::obb::{SyntheticObbConfig, write_synthetic_obb};
use folo_nn::io::{FileKind, ModelConfig, TaskKind, safetensors};
use folo_test_support::TestDir;
use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_vision::depth::{DepthRange, FoloDepthModel};
use folo_vision::obb::FoloObbModel;
use folo_vision::semseg::FoloSemSegModel;
use folo_vision::{FoloModel, FoloV2Config, FoloV2Model};

use super::classify::Classify;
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

    fn at(&self, name: &str) -> PathBuf {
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
        let (config, mut rng) = (ModelConfig::new("n", 2).unwrap(), Rng::seed(1));
        let range = DepthRange { min_depth: 0.5, max_depth: 20.0 };
        FoloDepthModel::new(&config, range, &mut rng).unwrap().save(self.at("depth.folo")).unwrap();
        FoloSemSegModel::new(&config, &mut rng).unwrap().save(self.at("semseg.folo")).unwrap();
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
fn every_task_value_but_detect_has_its_commands() {
    let names: Vec<_> = TaskArg::value_variants()
        .iter()
        .filter(|t| **t != TaskArg::Detect)
        .map(|t| t.to_possible_value().unwrap().get_name().to_string())
        .collect();
    assert_eq!(names, TASKS.iter().map(|t| t.name).collect::<Vec<_>>());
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
    let f = Files::new("task-train-flags").shapes("shapes", &SHAPES).turned().obb("o2m");
    let train = |task: &str, flags: &str| {
        let data = if task == "obb" { "@turned" } else { "@shapes" };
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
    ] {
        f.refuses(ExitCode::Usage, "invalid_config", needle, &train(task, flags));
    }
    assert!(!f.at("runs").exists(), "a refused run leaves no folder");
}

#[test]
fn files_that_do_not_fit_a_task_are_refused() {
    let f = Files::new("task-files").shapes("shapes", &SHAPES).turned().classifier().obb("o2m");
    let obb = FoloFile::open(f.at("obb.folo")).unwrap();
    let (meta, tensors) =
        (obb.as_custom_metadata().unwrap(), [("other.weight".into(), Tensor::zeros([2, 3]))]);
    safetensors::write_file(&f.at("bare.folo"), Some(&meta.to_map()), &tensors).unwrap();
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
    for (name, rest) in [
        ("predict", image.to_str().unwrap()),
        ("val", "--data @turned"),
        ("export", "--output @no.folo"),
        ("profile", "--device cpu"),
        ("quantize", "--data @turned --output @no.folo"),
    ] {
        for (task, kind, python) in [
            ("depth", "a depth model", ").depth;"),
            ("semseg", "a semantic segmentation model", ").class_map;"),
        ] {
            let (message, hint) = error(&format!("{name} --model @{task}.folo {rest}"));
            assert!(
                message
                    .ends_with(&format!("{task}.folo is {kind}, which `folo {name}` does not support yet")),
                "{message}"
            );
            assert!(hint.contains(python) && hint.contains("docs/VISION.md#"), "{hint}");
        }
    }
    for start in ["--weights", "--model", "--resume"] {
        let data = if start == "--resume" { "" } else { "--data @turned --project @runs" };
        let (message, _) = error(&format!("train {start} @depth.folo {data}"));
        assert!(message.ends_with("is a depth model, which `folo train` does not support yet"), "{message}");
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
        &["--conf 0.1", "--classes ring", "--agnostic-nms", "--save @x --save-txt", "--track", "--tile 32"],
    );
    refused(
        &format!("predict --model @obb.folo {image}"),
        &["--track", "--tile 32", "--save @x --save-crop", "--save-txt", "--classes ring"],
    );
    assert!(!f.at("x").exists());
    refused("export --model @obb.folo --format onnx --output @no.onnx", &["--head o2m"]);
    refused("export --model @classify.folo --format onnx --output @no.onnx", &["--project-neck"]);
    assert!(!f.at("no.onnx").exists());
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
    let on = Evaluation { data: data.to_str().unwrap(), split: SplitArg::Val, imgsz: 32, batch: 1 };
    let found = Classify::evaluate(&model, &on).unwrap();
    let tested: Vec<_> = found.per_class.iter().map(|(class, _)| *class).collect();
    assert_eq!((found.images, tested), (2, vec![1, 2]));
    let val = "val --model @classify.folo --data @other";
    f.refuses(ExitCode::Runtime, "invalid_dataset", "star", val);
    f.refuses(ExitCode::Runtime, "invalid_dataset", "folo describe", val);
}

/// Exports `@<task>.folo` as every kind of `.folo` file and as both kinds of ONNX graph, whose outputs have the names
/// `raw` and `decoded`.
fn exports<T: Task>(f: &Files, raw: &[&str], decoded: &str) {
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
        let found = T::predict(model, &image, 32, &nms).unwrap().remove(0);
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
