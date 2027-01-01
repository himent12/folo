//! What `folo train` says about the step weights of an optimizer that is named.

use super::*;

#[test]
fn musgd_named_through_set_gets_the_hint_and_a_model_file_does_not() {
    let t = Cli::new("cli-engine-step-weights").cpu();
    write_synth_yolo(&t.join("shapes"), 8, 32, &["circle", "square"], 3, 0.5);
    save_tiny_model(&t.join("m.folo"), &["circle", "square"], Some(32), 1);
    let hints = |spec: &str| {
        let (code, lines, stderr) =
            t.run(&format!("train --data @shapes --project @runs --imgsz 64 --epochs 1 --workers 1 {spec}"));
        assert_eq!(code, 0, "{spec}: {stderr}");
        let logs = events_of(&lines, "log");
        logs.iter().filter(|l| vs(&l["message"]).contains("--set musgd.muon=0.5")).count()
    };
    assert_eq!(hints("--name set --optimizer adamw --set optimizer=musgd"), 1);
    assert_eq!(hints("--name file --model @m.folo --optimizer musgd"), 0);
}
