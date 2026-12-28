//! A source-built worker must come from this exact public FOLO commit.
#[path = "../build_git.rs"]
mod build_git;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=FOLO_RELEASE_TAG");
    let tag = concat!("v", env!("CARGO_PKG_VERSION"));
    let pinned_tag = std::env::var("FOLO_RELEASE_TAG").as_deref() == Ok(tag);
    let revision = build_git::revision(!pinned_tag)
        .filter(|sha| sha.len() == 40 && sha.bytes().all(|c| c.is_ascii_hexdigit()))
        .unwrap_or_default();
    // The release container has no git, and a draft's tag is only created on publish.
    // A development checkout can have the same package version as an older release.
    let tagged = pinned_tag
        || (!revision.is_empty()
            && build_git::git(&["rev-parse", "--verify", &format!("refs/tags/{tag}^{{commit}}")]).as_deref()
                == Some(revision.as_str()));
    println!("cargo:rustc-env=FOLO_RELEASE_TAGGED={tagged}");
    println!("cargo:rustc-env=FOLO_SOURCE_REVISION={revision}");
}
