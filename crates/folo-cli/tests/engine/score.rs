//! `--score consensus` through the CLI: `val` records the rule, `predict` keeps the boxes and only lowers scores.

use super::common::s;
use super::{run_ok, tiny_run};

#[test]
fn score_consensus_on_val_and_predict() {
    let tiny = tiny_run();
    let (data, best) = (&tiny.data, tiny.run.join("weights/best.folo"));
    assert_eq!(
        run_ok(&["val", "--model", s(&best), "--data", s(data)], "--workers 1 --score consensus")[0]["score"],
        "consensus"
    );

    let images = data.join("images/val");
    let boxes_of = |extra: &str| {
        let mut out: Vec<(String, f64)> =
            run_ok(&["predict", "--model", s(&best), s(&images)], &format!("--conf 0.001 {extra}"))
                .iter()
                .filter(|l| l["event"] == "prediction")
                .flat_map(|p| {
                    let file = p["file"].to_string();
                    p["boxes"].as_array().unwrap().iter().map(move |b| {
                        let edges = ["x1", "y1", "x2", "y2", "class"].map(|k| b[k].to_string()).join(",");
                        (format!("{file} {edges}"), b["score"].as_f64().unwrap())
                    })
                })
                .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    };
    let (plain, consensus) = (boxes_of(""), boxes_of("--score consensus"));
    assert!(!plain.is_empty() && plain.len() == consensus.len());
    for (p, c) in plain.iter().zip(&consensus) {
        assert!(p.0 == c.0 && c.1 <= p.1, "{c:?} against {p:?}");
    }
    assert!(plain.iter().zip(&consensus).any(|(p, c)| c.1 < p.1));
}
