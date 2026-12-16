//! The same fixed readout supplies native RGB coefficients and WGSL literals.
//! The GPU needs no host upload during forward-plan recording.

use std::fmt::Write;

use super::weights::{HIDDEN, INPUT, OFFSET, OUTPUT};

/// CPU reference for the 32-feature temporal RGB readout. Returns one
/// multiplier per direction in the local correction basis.
#[inline]
pub fn motion_gains(features: [f32; 32]) -> [f32; 8] {
    let mut hidden = HIDDEN;
    for (x, row) in features.into_iter().zip(INPUT.iter()) {
        for (a, w) in hidden.iter_mut().zip(row) {
            *a += x * w;
        }
    }
    let mut output = OFFSET;
    for (x, row) in hidden.into_iter().zip(OUTPUT.iter()) {
        let active = x / (1. + (-x).exp());
        for (a, w) in output.iter_mut().zip(row) {
            *a += active * w;
        }
    }
    output
}

// Emit four independent lanes per accumulator. Each lane visits inputs
// in the same order as motion_gains. Debug formatting round-trips f32.
fn project<const I: usize, const O: usize>(
    out: &mut String,
    from: char,
    to: char,
    kernel: &[[f32; O]; I],
    bias: &[f32; O],
    silu: bool,
) {
    const {
        assert!(O.is_multiple_of(4));
    }
    for i in 0..O / 4 {
        let vec4 = |v: &[f32; O]| {
            let [x, y, z, w] = v.as_chunks::<4>().0[i];
            format!("vec4f({x:?}, {y:?}, {z:?}, {w:?})")
        };
        writeln!(out, "var {to}{i} = {};", vec4(bias)).unwrap();
        for (j, row) in kernel.iter().enumerate() {
            writeln!(out, "{to}{i} += {from}{}[{}] * {};", j / 4, j % 4, vec4(row)).unwrap();
        }
        if silu {
            writeln!(out, "{to}{i} /= vec4f(1.0) + exp(-{to}{i});").unwrap();
        }
    }
}

pub(super) fn shader() -> String {
    let mut readout = String::new();
    project(&mut readout, 'x', 'a', &INPUT, &HIDDEN, true);
    project(&mut readout, 'a', 'c', &OUTPUT, &OFFSET, false);
    include_str!("../../shaders/motion_feedback.wgsl").replace("// READOUT", &readout)
}
