# scripts: install, build and weight conversion scripts

| file | what it does | who runs it |
|---|---|---|
| [`install.sh`](install.sh) | installs the `folo` CLI from a GitHub release on Linux x86_64 or macOS arm64 (when the release has a macOS archive, docs/RELEASE.md, Runners) | [Release installation](../docs/QUICKSTART.md#1-get-folo). The `release.yml` workflow ships it as an asset and runs it in the `install-test` job. |
| [`install.ps1`](install.ps1) | the same on Windows x64 (Windows PowerShell 5.1 or PowerShell 7), optionally with FOLO Desktop | the same |
| [`build_wheel.py`](build_wheel.py) | packs `python/folo`, the `folo-ffi` library and the `folo` program into a Python wheel, and checks one; tests in [`test_build_wheel.py`](test_build_wheel.py) | `release.yml`, job `wheel`; `wheels.yml` runs the tests |
| [`build-wasm.sh`](build-wasm.sh) | builds `folo-wasm` into `apps/studio/public/folo-wasm/` | `wasm.yml`; `release.yml`, job `web` (with `--locked`); developers before building Studio |
| [`build-wasm.ps1`](build-wasm.ps1) | the same for PowerShell on Windows | developers |
| [`convert_backbone.py`](convert_backbone.py) | converts a pretrained ConvNeXt or DINOv2 checkpoint into a `.folo` file for `folo train --weights` | anyone who trains `folo2-*` with `--recipe convnext` or `--recipe vit` |

Releases and what the workflow builds: [docs/RELEASE.md](../docs/RELEASE.md). The browser module:
[docs/WASM.md](../docs/WASM.md).

## install.sh and install.ps1

Both pick the archive for the platform (`folo-<target>.tar.gz`, or `folo-x86_64-pc-windows-msvc.zip`), download it
and its `.sha256` file, refuse it when the SHA-256 does not match, and install the binary. The binary embeds FOLO
Studio, so `folo serve` works at once. A release ships both scripts as assets, so they can run without a checkout:

```sh
curl -fsSL https://github.com/himent12/folo/releases/latest/download/install.sh | sh
sh scripts/install.sh --version v0.2.0 --dir ~/bin
powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -Version v0.2.0 -Desktop
```

| `install.sh` | `install.ps1` | environment | default |
|---|---|---|---|
| `--version TAG` | `-Version` | `FOLO_VERSION` | `latest` |
| `--dir DIR` | `-InstallDir` | `FOLO_INSTALL_DIR` | `~/.local/bin`; `%LOCALAPPDATA%\Programs\folo\bin` |
| `--repo OWNER/NAME` | `-Repo` | `FOLO_REPO` | `himent12/folo` |
| `--base-url URL` | `-BaseUrl` | `FOLO_BASE_URL` | GitHub; else `<URL>/<asset>` from a mirror, a `file://` URL or a local folder |
| `--target TRIPLE` | | `FOLO_TARGET` | detected from `uname` |
| | `-Desktop` | | also install `folo-desktop.exe` |
| | `-NoModifyPath` | | leave the user `PATH` alone (by default the install folder is added to it) |

- `install.sh` stops on any other platform (and on Windows shells, pointing to `install.ps1`) and needs `curl`, `tar`
  and `sha256sum` or `shasum`. It copies the binary next to the destination and renames it, so an update never
  leaves a half-written file, and runs `folo --version`. When the folder is not on `PATH`, it prints a line to paste
  that adds it to `~/.zshrc` if `SHELL` is zsh, and otherwise to `~/.profile`.
- `install.ps1` installs the x64 build on ARM64 Windows too (which runs it emulated). It moves a running `folo.exe`
  aside before replacing it, and adds the folder to the user `PATH` unless `-NoModifyPath` is given.
- A token from `GH_TOKEN` or `GITHUB_TOKEN`, else `gh auth token` when `gh` is logged in, makes both read the GitHub
  release through the GitHub API, so a private repository or fork works. Downloads from `--base-url` / `-BaseUrl`
  never send it, and with a base URL neither script asks `gh` for a token.

## build_wheel.py

Makes the self-contained wheel of the [Python SDK](../docs/PYTHON.md#install-a-release-wheel) with nothing but the
standard library (Python 3.11 or newer). For your own machine:

```sh
export RUSTFLAGS="-C target-feature=+crt-static"       # on Windows only (PowerShell: $env:RUSTFLAGS="...")
cargo build --release -p folo-ffi -p folo-cli
python scripts/build_wheel.py --platform win_amd64 --bin-dir target/release --verify       # dist/folo-<version>-py3-none-win_amd64.whl
python scripts/build_wheel.py --verify dist/folo-0.1.0-py3-none-win_amd64.whl              # check a wheel you have
```

| option | what it does |
|---|---|
| `--platform TAG` | `win_amd64`, `manylinux_X_Y_x86_64`, `manylinux_X_Y_aarch64`, `macosx_X_Y_arm64` or `macosx_X_Y_x86_64` |
| `--bin-dir DIR` | cargo's output folder; `--lib FILE` and `--cli FILE` name the binaries one by one |
| `--no-cli` | leaves out the `folo` program and its command |
| `--out DIR` | the output folder, `dist` by default |
| `--verify [WHEEL]` | checks the wheel just built, or `WHEEL` (then Python 3.9 is enough): names, metadata, the hash of every file and the binaries. Then installs it offline into a fresh venv, imports `folo`, lists the devices and runs `folo --version` and `folo doctor` |
| `--boxes DIR` | with `--verify`: also predicts on the CPU with the installed wheel, which has to find the recorded boxes. `node crates/folo-wasm/tests/native_model.mjs DIR` writes the model, the picture and the boxes into a new folder. Without them, or with an empty record, the check fails |
| `--no-install` | stops `--verify` before the venv, for a wheel of another system |

It prints one JSON line about the wheel, and exits with 1 when something is wrong. In the wheel, the library is
`folo/_libs/<library>`, where `python/folo/_ffi.py` looks first, and the program is `folo/_bin/folo`, started by a
small launcher that pip installs as `folo`. On Linux and macOS the launcher becomes the program; on Windows it waits for
it, passes the exit code on, and takes the program with it when it is killed.

**The tag is checked, not trusted.** A binary that needs a newer glibc or macOS than the tag says, another
architecture, or a shared library that is not on the packager's list of what every such system has is refused. On Windows
the usual one is the Visual C++ runtime (`VCRUNTIME140.dll`), which `+crt-static` links into the binaries. A build on a current Linux needs that
system's glibc, so there use the tag of the message (e.g. `manylinux_2_39_x86_64`) or build in a manylinux container
as [`release.yml`](../.github/workflows/release.yml) does. Add `CARGO_PROFILE_RELEASE_STRIP=debuginfo` on Linux, or
debug info makes up most of the wheel.

The same inputs give the same bytes: files are dated 1980, or `SOURCE_DATE_EPOCH`.

```sh
python -m unittest discover -s scripts -p "test_*.py"      # about a second, no Rust build
```

## build-wasm.sh and build-wasm.ps1

Both build `folo-wasm` for `wasm32-unknown-unknown` with `-C target-feature=+simd128` added to `RUSTFLAGS`, run
`wasm-bindgen --target web`, and run `wasm-opt -O3` on release builds when it is on `PATH`. The output is
`folo_wasm.js` (an ES module), `folo_wasm_bg.wasm` and their TypeScript declarations in `apps/studio/public/folo-wasm/`
(ignored by git), which Studio's `vite build` copies into `apps/studio/dist/`.

```sh
sh scripts/build-wasm.sh                 # release build into apps/studio/public/folo-wasm
sh scripts/build-wasm.sh --out DIR       # somewhere else      (PowerShell: -Out DIR)
sh scripts/build-wasm.sh --dev           # unoptimised, faster (PowerShell: -Dev)
sh scripts/build-wasm.sh --locked        # fail instead of updating Cargo.lock (PowerShell: -Locked)
```

They need the `wasm32-unknown-unknown` target (added with `rustup` when it is missing) and `wasm-bindgen-cli` at
exactly the `wasm-bindgen` version in `Cargo.lock`, on `PATH` or in `$FOLO_TOOLS/bin`; otherwise they stop and print
the `cargo install wasm-bindgen-cli --version <version> --locked` command. `CARGO_TARGET_DIR` is honoured.

## convert_backbone.py

Writes the backbone tensors of a pretrained network under their FOLO names. `folo train --weights` loads them and starts
the rest of the detector fresh.

```sh
python scripts/convert_backbone.py --backbone convnext_s --output convnext_s.folo      # downloads the default model
python scripts/convert_backbone.py --backbone dinov2_b_reg4 --scale l --output dinov2_b_reg4.folo
python scripts/convert_backbone.py --backbone convnext_t --checkpoint model.safetensors --license Apache-2.0 --output t.folo
folo train --data coco.yaml --recipe convnext --weights convnext_s.folo
```

- `--backbone`: `convnext_t`, `convnext_s`, `convnext_b`, or a ViT backbone such as `dinov2_s_reg4`, `dinov2_b_reg4` or
  `dinov2_l_reg4`.
- `--scale` (`n`, `s`, `m`, `l`, `x`) picks the `folo2` detector that `folo train --weights` builds around the backbone.
  The default is `s` for `convnext_t`, `l` for `convnext_s` and `x` for `convnext_b`.
- ConvNeXt files may use the names of HuggingFace `transformers` or of `timm`. ViT files go through
  [`bench/distill/convert_dinov2_backbone.py`](../bench/distill/convert_dinov2_backbone.py), which also resamples the
  patch and position embeddings.
- A tensor that is missing, unexpected or has another shape stops the conversion. Downloads must have an Apache-2.0 or
  MIT model card; for a local file, `--license` records the licence (default `unknown`).
- The ImageNet normalisation is folded into the first convolution, because FOLO feeds RGB in `[0, 1]`.
  `--no-fold-imagenet-norm` turns that off. The mean and std come from the configs beside `model.safetensors` or
  `pytorch_model.bin`; a file with another name gets the backbone's default unless you pass `--norm-mean` and
  `--norm-std`. The converter prints what it used.
- Needs NumPy. A download also needs `huggingface_hub`, and a `.bin` or `.pth` file needs PyTorch.

Tests: `python -m unittest discover -s scripts -p "test_*.py"`.

[Back to the repository README](../README.md)
