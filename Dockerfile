# FOLO in a container: the `folo` program with FOLO Studio in it (docs/DOCKER.md).
#
#   docker build -t folo .
#   docker run --rm folo doctor
#   docker run --rm -p 127.0.0.1:7878:7878 -v folo-data:/data folo serve --host 0.0.0.0
#
# Build arguments:
#   FOLO_GIT_SHA   the commit `folo --version` reports (.git is not sent to the builder)
#   GPU_PACKAGES   more Debian packages for the runtime image, e.g. mesa-vulkan-drivers for AMD and Intel GPUs
#   CARGO_JOBS     parallel rustc processes; lower it when the build runs out of memory

ARG CARGO_JOBS=8

FROM rust:1-bookworm AS rust
# The image's own toolchain, instead of a second one that rust-toolchain.toml would make rustup download.
ENV RUSTUP_TOOLCHAIN=$RUST_VERSION
WORKDIR /src

# folo-wasm, so Studio's Playground can also run models in the browser (docs/WASM.md).
FROM rust AS wasm
ARG CARGO_JOBS
ENV CARGO_BUILD_JOBS=$CARGO_JOBS
RUN rustup target add wasm32-unknown-unknown
COPY Cargo.lock .
RUN cargo install --locked --root /usr/local wasm-bindgen-cli \
      --version "$(sed -n '/^name = "wasm-bindgen"$/{n;s/^version = "\(.*\)"$/\1/p;}' Cargo.lock)"
COPY Cargo.toml .
COPY .cargo .cargo
COPY crates crates
COPY scripts/build-wasm.sh scripts/
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/target,id=folo-wasm-target \
    sh scripts/build-wasm.sh --locked --out /wasm

FROM node:22-bookworm-slim AS web
WORKDIR /src/apps/studio
COPY apps/studio/package.json apps/studio/package-lock.json ./
RUN npm ci
COPY design /src/design
COPY tools/charts/leaderboard.mjs tools/charts/lib.mjs /src/tools/charts/
COPY apps/studio .
COPY --from=wasm /wasm public/folo-wasm
RUN npm run build

FROM rust AS build
ARG CARGO_JOBS
ENV CARGO_BUILD_JOBS=$CARGO_JOBS
COPY . .
COPY --from=web /src/apps/studio/dist apps/studio/dist
ARG FOLO_GIT_SHA=
# The target folder is a cache mount, so the program is copied out of it in the same step.
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/target,id=folo-target \
    CARGO_PROFILE_RELEASE_STRIP=debuginfo cargo build --release --locked -p folo-cli --features embed-web \
    && install -D target/release/folo /out/folo

FROM debian:bookworm-slim
ARG GPU_PACKAGES=
# libvulkan1 is the Vulkan loader; the GPU's driver comes from the host (NVIDIA) or from GPU_PACKAGES (Mesa).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libvulkan1 $GPU_PACKAGES \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 --shell /usr/sbin/nologin folo \
    && install -d -o folo -g folo /data \
    && install -d /usr/local/share/folo \
    && printf '%s\n' '{ "file_format_version": "1.0.0", "ICD": { "library_path": "libEGL_nvidia.so.0", "api_version": "1.3.0" } }' \
         > /usr/local/share/folo/nvidia_egl_icd.json
COPY LICENSE-MIT LICENSE-APACHE crates/folo-bench/NOTICE.md /usr/share/doc/folo/
COPY --from=build /out/folo /usr/local/bin/folo
# NVIDIA's container runtime mounts the Vulkan driver only when `graphics` is among the capabilities asked for.
ENV FOLO_HOME=/data NVIDIA_DRIVER_CAPABILITIES=all
USER folo
WORKDIR /data
# `folo serve` listens on 7878 by default.
EXPOSE 7878
# Ctrl+C, which stops `folo serve` cleanly and `folo train` after its current batch. Training ignores SIGTERM.
STOPSIGNAL SIGINT
ENTRYPOINT ["folo"]
CMD ["--help"]
