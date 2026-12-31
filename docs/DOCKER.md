# FOLO in Docker

The [Dockerfile](../Dockerfile) at the root of the repository builds an image with the `folo` program, FOLO Studio
embedded in it. The build needs Docker with BuildKit (the default since Docker 23) and nothing else: Rust, Node and
wasm-bindgen stay in the build stages. No image is published; build it from a checkout.

```sh
docker build -t folo .
docker run --rm folo doctor
```

The image is `debian:bookworm-slim` with the CA certificates and the Vulkan loader. It runs as the user `folo`
(uid 1000), keeps its data in `/data` (`FOLO_HOME`) and has `folo` as its entrypoint, so everything after the image
name is a [`folo` command](CLI.md).

| build argument | default | what it does |
|---|---|---|
| `FOLO_GIT_SHA` | none | the commit that `folo --version` reports: `--build-arg FOLO_GIT_SHA=$(git rev-parse HEAD)`. The builder does not get `.git` |
| `GPU_PACKAGES` | none | more Debian packages for the final image, for AMD and Intel GPUs (below) |
| `CARGO_JOBS` | `8` | parallel compiler processes. Lower it when the build runs out of memory |

## Studio and the API

```sh
docker run --rm -p 127.0.0.1:7878:7878 -v folo-data:/data folo serve --host 0.0.0.0
```

Open <http://127.0.0.1:7878>. Inside the container the server has to listen on `0.0.0.0` to be reachable at all. What
keeps it private is the `127.0.0.1:` in `-p`: without it Docker opens the port to your whole network.

To serve other machines, set a token and turn on TLS ([Securing a server](CLOUD.md#securing-a-server---token-and-native-tls)).
Studio does not sign in to a server with a token yet, so that is for API clients:

```sh
docker run --rm -p 7878:7878 -v folo-data:/data -e FOLO_TOKEN folo serve --host 0.0.0.0
```

`-e FOLO_TOKEN` without a value passes the variable from your shell, so the token does not end up in its history.

## Training and prediction

Mount what the command reads and writes. A named volume such as `folo-data` belongs to the image's user from the
start. A folder of your own must be writable for uid 1000, or run the container as yourself:

```sh
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/data" folo \
  train --data datasets/shapes --model folo-n --epochs 30
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/data" folo \
  predict --model runs/shapes-n/weights/best.folo photo.jpg
```

`docker stop` sends Ctrl+C: `folo serve` shuts down cleanly, and `folo train` stops after its current batch and keeps
the last epoch's checkpoint. Docker kills the process after 10 seconds, so give a training run more time: `docker stop --time 120 <name>`.

## GPUs

FOLO's GPU backend is wgpu on Vulkan, not CUDA. A container needs the Vulkan loader, which the image has, and the
driver of your GPU. `docker run ... folo doctor` lists the adapters FOLO finds; without one it uses the CPU.

**NVIDIA**, with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
on the host:

```sh
docker run --rm --gpus all -e VK_DRIVER_FILES=/usr/local/share/folo/nvidia_egl_icd.json folo doctor
```

The toolkit mounts the host's driver. It includes the Vulkan part only when `graphics` is among the
`NVIDIA_DRIVER_CAPABILITIES`, which the image sets to `all`. The manifest it mounts names the driver's GLX library,
which finds no GPU without an X server, so `VK_DRIVER_FILES` points the loader at the driver's EGL library instead.
FOLO's [cloud workers](CLOUD.md#runpod) use the same setting.

**AMD and Intel**: put Mesa's Vulkan drivers into the image and pass the render device through, with the group that
owns it:

```sh
docker build --build-arg GPU_PACKAGES=mesa-vulkan-drivers -t folo:mesa .
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" folo:mesa doctor
```

Mesa also brings `llvmpipe`, a software renderer that runs on the CPU. FOLO prefers any real GPU to it, but uses it when
it is the only adapter. If `folo doctor` lists nothing else, the GPU did not reach the container; pass `--device cpu` to
run on FOLO's own CPU kernels.

The release workflow builds the image and runs it on a CPU ([RELEASE.md](RELEASE.md#what-the-workflow-builds)). The
GPU commands above are not part of that check.
