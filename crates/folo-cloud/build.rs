//! A source-built worker must come from this exact public FOLO commit.
#[path = "../build_git.rs"]
mod build_git;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let revision = build_git::revision()
        .filter(|sha| sha.len() == 40 && sha.bytes().all(|c| c.is_ascii_hexdigit()))
        .unwrap_or_default();
    // A development checkout can have the same package version as an older release.
    let tag = format!("refs/tags/v{}^{{commit}}", env!("CARGO_PKG_VERSION"));
    let tagged = build_git::git(&["rev-parse", "--verify", &tag]).as_deref() == Some(revision.as_str());
    println!("cargo:rustc-env=FOLO_RELEASE_TAGGED={tagged}");
    println!("cargo:rustc-env=FOLO_SOURCE_REVISION={revision}");
}
