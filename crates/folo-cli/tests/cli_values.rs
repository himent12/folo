//! Flags that take several values parse in every form their help documents, and single-value flags take exactly
//! one (regression: `--hsv 0,0.5,0.3`, the documented form, was previously rejected).

mod common;

use clap::Parser;
use folo_cli::cli::{Cli, Command as Sub, DatasetCommand, TrainArgs};

fn train(args: &[&str]) -> Result<TrainArgs, clap::Error> {
    let argv = ["folo", "train", "--data", "d"].into_iter().chain(args.iter().copied());
    Cli::try_parse_from(argv).map(|c| match c.command {
        Sub::Train(t) => t,
        _ => unreachable!(),
    })
}

/// `--hsv`: `h,s,v`, three separate values, `--hsv=h,s,v`, or the default.
#[test]
fn hsv_takes_the_comma_and_the_spaced_form() {
    for args in [&["--hsv", "0,0.5,0.3"][..], &["--hsv", "0", "0.5", "0.3"], &["--hsv=0,0.5,0.3"]] {
        assert_eq!(train(args).unwrap().hsv, [0.0, 0.5, 0.3], "{args:?}");
    }
    assert_eq!(train(&[]).unwrap().hsv, [0.015, 0.7, 0.4]);
    assert!(train(&["--hsv", "0,x,0.3"]).is_err(), "not numbers");
}

/// A gain count other than three is refused as a usage error before opening anything.
#[test]
fn hsv_needs_three_gains() {
    for hsv in ["0.1,0.2", "0.1,0.2,0.3,0.4"] {
        let e = common::folo_err(&["train", "--json", "--data", "does-not-exist", "--hsv", hsv], 2, "usage");
        assert!(e["message"].as_str().unwrap().contains("three gains"), "{hsv}: {e}");
    }
}

/// The other numeric train flags take one value each: no comma lists, no second value.
#[test]
fn scalar_train_flags_take_one_value() {
    type Field = fn(&TrainArgs) -> f64;
    let get: [(&str, Field); 8] = [
        ("--mosaic", |t| t.mosaic as f64),
        ("--mixup", |t| t.mixup as f64),
        ("--fliplr", |t| t.fliplr as f64),
        ("--scale", |t| t.scale as f64),
        ("--translate", |t| t.translate as f64),
        ("--lr0", |t| t.lr0 as f64),
        ("--lrf", |t| t.lrf),
        ("--warmup-epochs", |t| t.warmup_epochs),
    ];
    for (flag, value) in get {
        let t = train(&[flag, "0.25"]).unwrap_or_else(|e| panic!("{flag}: {e}"));
        assert_eq!(value(&t), 0.25, "{flag}");
        assert!(train(&[flag, "0.25,0.5"]).is_err(), "{flag} takes no list");
        assert!(train(&[flag, "0.25", "0.5"]).is_err(), "{flag} takes one value");
    }
}

/// `folo dataset synth --classes`: a comma list (the only multi-value flag besides `--hsv`).
#[test]
fn synth_classes_take_a_comma_list() {
    let classes = |args: &[&str]| {
        let argv = ["folo", "dataset", "synth", "out"].into_iter().chain(args.iter().copied());
        match Cli::try_parse_from(argv).unwrap().command {
            Sub::Dataset(DatasetCommand::Synth(s)) => s.classes,
            _ => unreachable!(),
        }
    };
    assert_eq!(classes(&["--classes", "a,b,c"]), ["a", "b", "c"]);
    assert_eq!(classes(&["--classes", "solo"]), ["solo"]);
    assert_eq!(classes(&[]), ["circle", "square", "triangle"]);
}
