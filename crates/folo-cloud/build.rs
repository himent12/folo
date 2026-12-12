//! A source-built worker must come from this exact public FOLO commit.
#[path = "../build_git.rs"]
mod build_git;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let revision = build_git::revision()
        .filter(|sha| sha.len() == 40 && sha.bytes().all(|c| c.is_ascii_hexdigit()))
        .unwrap_or_default();
    println!("cargo:rustc-env=FOLO_SOURCE_REVISION={revision}");
}
