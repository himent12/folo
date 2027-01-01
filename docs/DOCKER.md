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

## Memory limits

With a memory limit, such as `docker run --memory 512m` or `resources.limits.memory` in Kubernetes, FOLO keeps less
memory for reuse. On the CPU it holds on to the buffers of finished pictures and training steps, because asking the
system for new ones takes time. Without a limit that can be up to 1 GiB. With one it is at most a quarter of the
limit, but never less than 64 MiB and never more than 1 GiB. `folo` reads the limit when it starts, and the Python
package and the C library when they load or export their first model.

- **Several processes** in one container share its limit, but each takes its own quarter. Four workers with a model each
  can keep as much as the whole limit, so give such a container more memory or start fewer workers.
- **Limits of a group above** count too where FOLO can see them, such as a systemd slice. The smallest one decides, also
  when other programs in that group already use most of it. With cgroup v2, a container usually sees only its own group.
  A limit set only on the Kubernetes pod then goes unnoticed, so set it on the container as well.
- **There is no setting** for it in `folo` and in Python. A Rust program decides for itself: it keeps up to 1 GiB unless
  it calls `folo_core::cpu::set_buffer_cache_limit`, or `fit_buffer_cache` with the result of `folo_data::memory_limit`.

The smaller amount can cost time, because FOLO asks the system for new memory more often. That happens when a single
picture needs more than FOLO may keep: in a 512 MB container (128 MiB) not at the default 640, but at 960. We measured
60 pictures of many shapes at 960 in such a container with eight cores:

- **`folo predict` with a detector** finished every time and used at most 323 MiB. When it kept up to 1 GiB, the system
  stopped it every time.
- **A segmentation model in Python** took 18% longer, about 8 ms per picture, and needed hardly less memory: 303 to
  317 MiB instead of 317 to 325 MiB.

That is one Nano segmentation model, one picture at a time. When we counted its requests for new memory on eight
threads, 256 MiB, as in a container with 1 GB, avoided most of them at 960. A larger model, a larger size or more cores
need more.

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

Mesa also brings `llvmpipe`, a software renderer that runs on the CPU. FOLO prefers any real GPU to it. If `folo doctor`
lists nothing else, the GPU did not reach the container, and `--device auto` runs on FOLO's own CPU kernels.

The release workflow builds the image and runs it on a CPU ([RELEASE.md](RELEASE.md#what-the-workflow-builds)). The
GPU commands above are not part of that check.
