//! The time of each diagnostic plot of a large run, drawing only. Fails when a median reaches 100 ms. Run with
//! `cargo bench -p folo-vision --bench plots`.

mod common;
// The tests read more of it.
#[allow(dead_code)]
#[path = "../tests/detect/plot_inputs.rs"]
mod plot_inputs;

const LIMIT_MS: f64 = 100.0;

fn main() {
    let large = plot_inputs::Large::new();
    let mut slow = vec![];
    for (name, draw) in large.plots() {
        let s = common::time_ms(3, 40, draw);
        println!("{name:<20} median {:>7.2} ms   p90 {:>7.2} ms   min {:>7.2} ms", s.median, s.p90, s.min);
        if s.median >= LIMIT_MS {
            slow.push(name);
        }
    }
    assert!(slow.is_empty(), "{LIMIT_MS} ms or more: {}", slow.join(", "));
}
