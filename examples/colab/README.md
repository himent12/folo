# Google Colab worker notebook

[`folo_worker.ipynb`](folo_worker.ipynb) turns any Google Colab GPU runtime (T4, L4, A100, H100, or RTX PRO 6000) into
a FOLO cloud training worker using your **Google AI Ultra / Colab Pro+** compute units — with no Google Cloud OAuth
setup required.

For fully automated, headless provisioning from FOLO Studio, Desktop, CLI, or MCP, use the built-in `colab` or `gcp`
providers instead ([docs/CLOUD.md](../../docs/CLOUD.md)).

## Quick start

1. Upload [`folo_worker.ipynb`](folo_worker.ipynb) to [Google Colab](https://colab.research.google.com/) (or open it
   from GitHub).
2. Choose **Runtime → Change runtime type → GPU** and select your accelerator (for Google AI Ultra / Colab Pro+, pick
   A100, H100, or L4 and enable background execution for long runs).
3. In Cell 1:
   - Leave `INSTALL_MODE = "release"` to install a published Linux release (or set `WORKER_BASE_URL` to your own build
     mirror), **or**
   - Pick `INSTALL_MODE = "source"` and set `GIT_REF` to build any branch directly on the Colab VM before training.
4. *(Recommended)* Add a Colab Secret named `FOLO_TOKEN` (key icon in the left sidebar) so your bearer token is never
   printed into notebook output; otherwise Cell 1 generates an ephemeral 256-bit token in `/tmp/folo-worker.token`
   (mode `0600`, hidden from cell output unless you explicitly set `SHOW_TOKEN = True`).
5. Run Cell 1. It configures the NVIDIA Vulkan loader (`/usr/lib64-nvidia` + headless EGL fallback), verifies the GPU
   with `folo doctor --tensor-cores`, opens an encrypted `cloudflared` HTTPS tunnel, and prints the Server URL.
6. Connect the worker from your local machine:
   - **CLI:** run `folo cloud connect remote --name colab-gpu --set url=<Server URL> --secret token=-` (reads the token
     from stdin so it stays out of shell history), then `folo train --cloud <connection_id> …`
   - **Studio / Desktop:** **Settings → Cloud → Connect → Remote FOLO server**, paste the Server URL and Token, then
     select it under **New run → Run on**.

Because the worker runs on `127.0.0.1:7878` with `--allow-host <tunnel-host>` and a random 256-bit `FOLO_TOKEN`, every
`/api` call is encrypted over HTTPS and authenticated. Datasets uploaded to the Colab session are fingerprinted and
reused across runs on that runtime, and checkpoints (`weights/last.folo` and `weights/best.folo`) sync back to your
local data dir automatically.

[Back to examples](../README.md) · [Cloud compute docs](../../docs/CLOUD.md)
