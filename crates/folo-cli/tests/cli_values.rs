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

#[test]
fn multi_value_and_scalar_flag_parsing() {
    // `--hsv`: comma list, spaced values, `--hsv=...`, default, and wrong counts.
    for args in [&["--hsv", "0,0.5,0.3"][..], &["--hsv", "0", "0.5", "0.3"], &["--hsv=0,0.5,0.3"]] {
        assert_eq!(train(args).unwrap().hsv, [0.0, 0.5, 0.3], "{args:?}");
    }
    assert!(train(&[]).unwrap().hsv == [0.015, 0.7, 0.4] && train(&["--hsv", "0,x,0.3"]).is_err());
    for hsv in ["0.1,0.2", "0.1,0.2,0.3,0.4"] {
        common::Cli::bare().err_msg(2, "usage", "three gains", &format!("train --data none --hsv {hsv}"));
    }

    // Scalar numeric train flags take one value only.
    type Getter = fn(&TrainArgs) -> f64;
    let get: [(&str, Getter); 2] = [("--mosaic", |t| t.mosaic as f64), ("--lr0", |t| t.lr0 as f64)];
    for (flag, value) in get {
        assert_eq!(value(&train(&[flag, "0.25"]).unwrap()), 0.25, "{flag}");
        assert!(train(&[flag, "0.25,0.5"]).is_err() && train(&[flag, "0.25", "0.5"]).is_err(), "{flag}");
    }

    // `folo dataset synth --classes`: comma list.
    let classes = |args: &[&str]| match Cli::try_parse_from(
        ["folo", "dataset", "synth", "out"].into_iter().chain(args.iter().copied()),
    )
    .unwrap()
    .command
    {
        Sub::Dataset(DatasetCommand::Synth(s)) => s.classes,
        _ => unreachable!(),
    };
    assert_eq!(
        (classes(&["--classes", "a,b,c"]), classes(&[])),
        (vec!["a".into(), "b".into(), "c".into()], vec!["circle".into(), "square".into(), "triangle".into()])
    );
}
