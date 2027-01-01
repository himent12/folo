# Cloud compute

FOLO can train a run on a GPU that is not in this machine: one rented from a cloud provider for the length of the
run, or another machine of yours that runs `folo serve`. The run stays a normal run of this server: the same
`Run`, events, metrics, logs, samples and models, in Studio, Desktop, the API and MCP. Only where the trainer
executes changes.

```
   this machine (control plane)                                 the instance (worker)
 ┌──────────────────────────────┐   provider API (HTTPS)   ┌───────────────────────────────┐
 │ folo serve                   │ ───── launch / poll ───▶ │ provider: RunPod, ...         │
 │  cloud run executor          │ ◀──── terminate ──────── │                               │
 │   ├ dataset → tar → uploads  │                          │  folo serve --token …         │
 │   ├ POST /api/runs           │ ═══ docs/API.md over ══▶ │   uploads, runs, metrics,     │
 │   ├ poll metrics / logs      │     HTTPS + bearer token │   logs, samples, weights      │
 │   └ weights → runs/<id>/     │ ◀══════════════════════  │                               │
 └──────────────────────────────┘                          └───────────────────────────────┘
```

The worker is an ordinary `folo serve`: the control plane talks to it with the public API of docs/API.md and nothing
else. Everything a worker needs beyond a local server is three small API features, useful on their own: a token
(`folo serve --token`), uploads (`/api/uploads`) and cursors on a run's history. So any reachable FOLO server can
be a worker, and a provider only has to start one.

## Concepts
- **Provider**: a kind of compute FOLO knows how to use (`GET /api/cloud/providers`). `runpod` rents GPU pods from
  [RunPod](https://www.runpod.io); `colab` provisions GPU runtimes through the Google Colaboratory API using your
  Colab Pro / Pro+ / Google AI Ultra compute units; `gcp` launches on-demand or Spot GPU VMs on Google Compute Engine
  using your GCP project and credits; `remote` uses a `folo serve` that already runs somewhere (a workstation, a VM,
  or a browser Colab notebook started with [examples/colab/folo_worker.ipynb](https://github.com/himent12/folo-examples/blob/main/colab/README.md)). A
  provider that *provisions* launches an instance per run and terminates it afterwards; `remote` does not.
- **Connection**: a provider plus your credentials for it (`/api/cloud/connections`): an API key for RunPod, refreshable
  Google OAuth `authorized_user` ADC credentials for Colab, GCP credentials (`authorized_user` ADC, service account JSON
  key, or OAuth2 access token plus project/zone) for Compute Engine, or a URL and token for a remote server. Credentials
  are checked when the connection is made, kept in the data dir (`cloud/connections.json`, readable by the owner only)
  and never returned by the API, logged or sent anywhere but the provider.
- **Offer**: something a connection can run on right now (`…/connections/{id}/offers`): a GPU type with its memory,
  price per hour and availability. A remote server has one offer, its own GPU, at no price.
- **Instance**: a machine FOLO launched (`/api/cloud/instances`), with what it costs so far. FOLO terminates every
  instance it launches; the list is where you check, and where you terminate one by hand.
- **Cloud run**: a detector run (`TrainConfig.compute`) or world-model run (`WorldTrainConfig.compute`) naming a
  connection and an offer. `Run.cloud` / `WorldRun.cloud` says where it is in its lifecycle.

## Cloud world-model runs
`POST /api/world/runs` accepts the same `compute` object (`connection_id`, `offer_id`, `max_hours`, `disk_gb`) as
detector runs (`WorldTrainConfig.device` must be omitted or `"auto"`). World cloud runs share the same provider
connections, offer catalogs, instance ledger, cost tracking, watchdog self-termination, and panic-safe RAII instance
release:

- **Worker check:** Verifies `/api/system` advertises `world_models` in addition to `uploads` (plus a usable GPU on
  provisioned instances and `capabilities.amp.available` when `amp: true`).
- **World dataset upload:** Streams the dataset via `/api/uploads` with `kind: "world_dataset"` as a fingerprinted tar
  archive produced on the fly by `folo_data::world::pack_world`, so already-uploaded world datasets on a `remote`
  worker are reused automatically.
- **Live SSE mirroring & weight collection:** Starts `POST /api/world/runs` on the worker, mirrors live SSE events
  (`GET /api/world/runs/{id}/events`: `status`, `step`, `epoch`, `sample`, `log`) plus filmstrip sample PNGs into the
  local run directory, broadcasts `WorldEvent::Cloud` updates, and downloads `best.folo` / `last.folo` via ETag-checked
  range requests on completion or stop — immediately exposing the trained checkpoint in World Models & Playground.
- **Studio & Desktop UI:** Both FOLO Studio and FOLO Desktop expose a **Run on** cloud compute selector (connection,
  GPU offer, and **Stop after** hour cap) directly inside the **New World Run** form and surface `WorldRun.cloud`
  phase/GPU/cost status in the World Runs table and diagnostics header.

## A cloud run, step by step
`POST /api/runs` with `compute` answers at once with the run (`queued`); a thread of its own drives it from there
(cloud runs do not wait in the local training queue). Omit `TrainConfig.device` or use `"auto"` to train
entirely on rented GPUs. Only `"hybrid"` also uses GPU 0 here, as described below. `compute.max_hours` defaults to `12` (valid range
`0.25..=720`, i.e. 15 minutes to 30 days) and `compute.disk_gb` is optional (`10..=4096` GB; when omitted, sized to
twice the packed dataset size plus 20 GB, capped at 4096 GB). `Run.cloud.phase` and the SSE `cloud` event follow the
lifecycle, and `Run.cloud.ended_in` records the phase the run was in when it entered `releasing` (so a failed or
stopped run shows exactly where it stopped):

| phase | what happens | `Run.status` |
|---|---|---|
| `provisioning` | the provider is asked for an instance of the offer (a `remote` connection skips this) | `queued` |
| `booting` | wait for the instance, then for its worker to answer; check it (below) | `queued` |
| `syncing` | upload the dataset (and the weights or checkpoint to start from) | `queued` |
| `training` | the worker trains; metrics, logs and samples are mirrored; checkpoints are copied back | the worker's: `queued` while it waits there, then `running` |
| `collecting` | the run ended on the worker: copy `best.folo` and `last.folo` | unchanged (`running` / `stopping`) |
| `releasing` | terminate the instance | unchanged |
| `released` | done; the final status is published | `completed` / `stopped` / `failed` |

- **Worker check (booting).** The worker must answer `/api/system` with the token and list the features
  `uploads`, `run_cursors` and `run_checkpoint` there; a provisioned instance must also resolve `device: auto` to
  a GPU (a rented GPU that FOLO cannot use would train on the CPU at GPU prices; a `remote` server is used as it
  is), and a run with `amp` needs `capabilities.amp.available`. Otherwise the run fails with `cloud_boot_failed`
  before anything is uploaded, and the message says which check failed (a worker that is too old, an instance
  without a usable GPU adapter with the adapters it reported, mixed precision without tensor cores). A
  provisioned instance gets 15 minutes to pass the check; a `remote` server one minute to answer. While the worker
  does not answer yet, the provider is asked about the instance every few seconds: one that is gone (its setup
  failed and it terminated itself) fails the run at once, with where it installs FOLO from, instead of at the end
  of the 15 minutes.
- **Dataset and starting weights.** The dataset is sent as FOLO reads it, not as it lies on disk: a tar stream in the
  canonical YOLO layout (`data.yaml`, `images/<split>/<n>.<ext>`, `labels/<split>/<n>.txt`, files numbered in dataset
  order; images byte for byte, labels written from the parsed boxes), produced on the fly by `folo_data::pack` and
  cut into upload parts. So datasets of any format and layout travel the same way, images the loader skips stay home,
  and image ids are the same on both sides (validation samples line up). Both the dataset upload and any starting
  weights or resume checkpoint upload (`weights/last.folo`) carry an upload fingerprint: a worker that already has
  that dataset or weights file (such as a `remote` server on later runs) answers with the existing resource and
  nothing is sent.
- **Mirroring.** While the worker trains, the control plane polls it (about once a second; backing off exponentially
  up to 30 s while it does not answer, which the run's log says once, and again when it answers): the run, new steps
  and epochs (`/metrics?after_step=&after_epoch=`), new log lines (`/logs?after=`, up to 5,000 lines per page) and
  each new epoch's samples. While the worker does not answer, `Run.cloud.unanswered_since` says since when (Studio:
  "Worker not answering"), so a page whose numbers stand still says why. They go through the same sink as a local
  trainer's events, so `metrics.jsonl`, `log.jsonl`, `samples/`, SSE and `Run` behave as for a local run (subscribers
  get every epoch and at most the newest step of each poll). Polling, not SSE, because provider proxies cut long
  connections; every request is short (10 s connect, 90 s request timeout) and retried.
- **Checkpoints.** `weights/last.folo` is copied to the run folder after an epoch when the last copy is older than
  10 minutes (`Run.cloud.synced` is when), and both `last.folo` and `best.folo` at the end. While the run trains, the
  copy runs on its own thread (`folo-cloud-copy-<id>`), so the live view, a stop and the collection at the end never
  wait for it (a large checkpoint takes minutes on a slow link). It fetches into a staging file that only the run's
  own thread moves into place, so a copy that outlives its run cannot put an old checkpoint over a newer one. One
  that fails is tried again at least a minute later, not at every epoch. Every copy is opened, and its checksum
  compared, before it replaces the one before it; `last.folo` must also have a training state. A damaged copy is
  thrown away and the earlier one stays; the log says so once, and after three early retries the file is fetched only
  as often as a good one. A copy that this version of FOLO cannot read, but whose checksum is right, is kept; as
  `last.folo` only if it is marked as a checkpoint. At the end of the run a damaged copy is not fetched again, so it
  does not keep the instance: the run fails with `cloud_sync_failed`. It can be resumed if an incomplete `last.folo`
  remains. A completed run that loses only `best.folo`, damaged or not copied for another reason, still ends
  `completed`: its model is then `last.folo`, and a warning in its log names both epochs. The run still fails
  if `last.folo` is not from its last epoch, or if a `best.folo` from before a resume is in the folder: that one would
  be the model, although it can be older than the lost one. A world run fails when either file is lost.
- **Stopping.** `POST /api/runs/{id}/stop` stops the worker's run, collects its checkpoint and releases the
  instance; before `training` it releases at once. `Run.model_id` is set as for a local run, and a stop after the
  worker's last batch changes nothing, as for a local run: the run ends `completed` with all its results.
- **Deadline.** At `compute.max_hours` (default 12), FOLO requests a stop, collects the checkpoint and asks
  the provider to release the instance. A stopped run can resume from its checkpoint. The price at this time is
  an estimate. Billing can continue while release is pending. Providers with `self_terminates` also ask the
  instance to terminate itself 10 minutes after the deadline, even if the coordinating machine is off.
- **Failure.** Anything that fails after an instance exists still releases it (also a bug: the release runs
  while the panic unwinds). A worker that stops answering for 10 minutes while the provider says the instance is
  gone (for `remote`: while it does not answer at all) fails the run with `cloud_instance_lost`, and so does an
  instance terminated by hand; the checkpoints copied so far stay, so it can be resumed. So does a copy of the final
  weights that fails while the provider says the instance is gone (or stopped): whichever request noticed it, a
  gone instance is a lost one; `cloud_sync_failed` is a copy that failed from an instance that is still there. Neither
  applies to a completed run that lost only `best.folo` (*Checkpoints*). A launch request that fails as
  `cloud_unavailable` may have gone through: the instance is looked up by its name, and one that exists is used. One
  that is not listed may only be listed later: the run fails, and the reaper keeps looking for its instance by its
  name (*Instances are never left behind*). A failure code is in `Run.error_code`:
  `cloud_auth_failed`, `cloud_refused` (no capacity, no balance),
  `cloud_unavailable`, `cloud_boot_failed` (the worker check, an instance whose setup failed, or a worker that
  cannot be downloaded: nothing is rented then), `cloud_sync_failed`, `cloud_instance_lost`.
- **Preemption and automatic resume.** When a provisioned instance (`provisions: true`) is preempted or unexpectedly
  disappears mid-training (the worker stops answering while the provider reports `stopped` or `gone` for `lost_grace`,
  the worker restarts and answers `run_not_found`, a replacement worker vanishes while syncing or starting the run, or
  the instance vanishes before final weights are collected after completion) and an incomplete synced checkpoint
  (`weights/last.folo`) is on disk, FOLO automatically recovers instead of failing the run: it releases the dead
  instance, folds its cost into `Run.cloud.cost_usd`, rolls local `metrics.jsonl` and `Run` progress back to the synced
  checkpoint epoch, logs the preemption and retry attempt (`attempt N/3`), transitions `Run.cloud.phase` back to
  `provisioning`, waits with bounded exponential backoff (`preemption_backoff`, default `10 s`, scaling `1× / 2× / 4×`
  across retries), launches a replacement worker under the run's remaining `max_hours` deadline, and continues training
  from `weights/last.folo`. Up to 3 automatic recoveries (`max_preemption_retries`) are attempted per run by default,
  and callers can override the per-run limit in `0..=20` (`0` disables automatic spot recovery). In Studio and Desktop,
  open **New run**, select a provisioned connection and choose **Spot auto-resume** or **Swarm retries**. Set
  the value to zero (**Off** in Desktop) to disable recovery. These settings also apply through
  `folo train --cloud <CONNECTION_ID> --max-preempt-retries N`, MCP `train` (`max_preempt_retries`), or
  `POST /api/runs` (`max_preempt_retries`, advertised by `cloud_spot_resume` in `/api/health` `features`; rejected on
  local runs with `invalid_config`). Recovery state (`retries`, `max_retries`, `recovering`, `preempted_instances`) is
  persisted in `runs/<id>/cloud.json` across restarts. Desktop reads the saved limit from run detail,
  shows **Off** for zero, and updates when a replacement worker starts. The same recovery state is
  available as `cloud_preemption` on `GET /api/runs/{id}`, in
  MCP `run_status`, and in `folo train --cloud` progress output; a server crash during preemption recovery backoff
  resumes automatically on restart. Automatic resume never runs after a manual termination (`DELETE /api/cloud/instances/{id}` / `folo cloud
  terminate`), a user stop request (`POST /api/runs/{id}/stop` — a stop requested during recovery backoff cancels
  recovery immediately and ends the run `stopped` without launching a replacement), an expired `max_hours` deadline, on
  `remote` servers, or before any checkpoint has been synced. Once the retry budget is exhausted, the run fails with
  `cloud_instance_lost` and keeps `weights/last.folo` on disk so it can still be resumed manually. If that file is
  damaged, nothing is rented: the run fails with `cloud_instance_lost`, and `Run.error` names the damaged file.
- **Resuming.** `POST /api/runs` with `resume_run_id` resumes a stopped or failed cloud run on a new instance of
  its `compute` (which may change, like `device`), with a new `Run.cloud`: the copied `weights/last.folo` is
  uploaded and the worker continues it (`checkpoint`, docs/API.md), so the step numbers go on. The file is opened and
  checked first: a damaged checkpoint (`422 invalid_weights`) or a finished one (`409 run_not_resumable`) is refused
  before anything is rented, and the run stays as it was. With `"compute":
  null` the run resumes on this machine instead and is a local run from then on (no `Run.cloud`; what its
  instances cost stays in its log).
- **Restarts.** Once it trains, a cloud run does not need this server: close the laptop and it keeps training. A
  server that shuts down lets go of the runs that train, with a log line saying so (`folo mcp` does the same at the
  end of its session), and the next start picks each one up again and fetches the history it missed from the
  worker's cursors. A run that does not train yet has nothing to lose: a shutdown stops it and releases its
  instance, and a start does the same for one a crash left in that state. One process follows a run at a time: the
  one that holds `runs/<id>/cloud.lock`; another shows the run as it was last persisted and refuses to stop it
  (`409 run_active`).

### Chunked transfer reliability
All large transfers between the control plane and a worker go through `folo_client::transfer` in short, retried
requests so provider proxies (such as RunPod's 100 s timeout) and transient drops cost a retry rather than the whole
transfer, while keeping client memory around one part:

- **Chunked uploads (`POST /api/uploads`, `PUT /api/uploads/{id}/parts/{n}`, `POST /api/uploads/{id}/complete`).**
  The stream is cut into parts of at most `min(Upload.max_part_bytes, 8 MiB)` sent in order. Transient errors retry
  up to 6 attempts with exponential backoff (`500 ms` doubling up to `8 s`, polling cancellation every `50 ms` so stops
  take effect promptly). After a failed part `PUT`, the client
  queries `GET /api/uploads/{id}` to see the server's next expected part index: if the part actually landed and only
  its response was lost (`part == n + 1`), the client advances without resending; if still at `n`, it resends; any
  other mismatch fails with `upload_conflict`. On `complete`, if a transient error lost the response and the retry
  sees `404 upload_not_found`, a fingerprinted upload re-posts `POST /api/uploads` to recover the `existing` dataset
  or model instead of failing. On cancellation or final failure, the session is deleted best-effort
  (`DELETE /api/uploads/{id}`).
- **ETag-validated ranged downloads (`GET /api/models/{id}/weights`).** Downloads use `Range` requests with
  `If-Match` pinned to the first part's `ETag`, so a checkpoint overwritten mid-download (`412 Precondition Failed`)
  restarts cleanly from byte 0 rather than mixing two epochs (up to 3 restarts — 4 attempts in all — before failing).
  Each range response streams directly into the hidden temporary file (`*.download`) next to the destination rather
  than buffering the part in memory, checking cancellation while streaming; on a transient error while fetching an
  `8 MiB` part, the temporary file is truncated and rewound back to the last completed byte offset before retrying with
  the same stop-checked backoff so partial bytes from a dropped connection never corrupt the file. The first request
  fetches `8 MiB` and measures link speed: if the remaining bytes are at most `192 MiB` and fit within `30 s` at that
  rate, the rest is fetched in one streamed request (on a transient error, it rewinds and immediately falls back to
  `8 MiB` parts without sleeping).
  Because a single request streams one open file version, a file rewritten between the first and second request (a
  small model finishing epochs every second) is retried whole in one request when the full file fits those same
  bounds. Once complete, the temporary file is flushed with `sync_all` and atomically renamed into place (retrying
  briefly if another process holds the local file open, e.g. on Windows); leftover `.download` files from a crash are
  swept up when the run is next followed.

## Instances are never left behind
Rented GPUs cost money by the hour, so the ledger is written before the provider is called and survives crashes:
- `cloud/instances/<id>.json` is created (`launching`, with the unique instance name `folo-<run id>-<nonce>`)
  *before* the launch request. A server that dies in between finds the record on start, asks the provider for
  instances of that name and terminates them. The reaper leaves alone the instances of runs a process follows (it
  holds their `cloud.lock`), so a launch in flight is never touched.
- An instance whose launch was never confirmed (the answer was lost, or a crash came first) has no provider id, and
  a provider may list a new instance late, so not finding it by its name proves little. For 5 minutes after its
  record was written it stays `terminating` and is looked for at every pass of the reaper. After that it ends:
  `terminated`, with `ended` at its `created` and so no cost (nobody saw it), and its connection can be removed.
  The reaper still looks for it: every 10 minutes until its watchdog is due (the later of the run's `deadline`
  and its time limit from the launch, plus 15 minutes for its setup to start, the 10 minutes and the few it keeps
  trying), then every hour, for 7 days from the launch (or until the watchdog is due, if that is later), and once
  more at the end. The watchdog normally stops the instance itself, but it can fail: it gives up after five failed
  calls, and a container that restarts counts again; that is why FOLO keeps looking. One that shows up is
  terminated like any other (`terminating`, then `terminated` with the time it ran from its launch, a warning in
  the server's log naming it). A look that cannot be made (the connection was removed, the provider does not
  answer) is the record's `error` and does not count: the next pass of the reaper looks again, also for the last
  look, so the watch only ends with a look that got its answer. After that, an instance the provider never listed
  in all that time is not looked for again (the record goes as ended records do), and the provider's console is the
  place to check. A record whose `created` cannot be read, or lies in the future (a clock that went back), skips
  the 5 minutes.
- Terminating is idempotent and retried: a request that fails leaves the instance `terminating`, and a reaper
  thread retries every 30 s (and on every start) until the provider confirms. Studio and Desktop show such an
  instance with its error, and a run does not wait for more than a minute of that: it finishes with a warning in
  its log.
- An instance whose run is no longer active is terminated on start. `DELETE /api/cloud/instances/{id}` (and
  `folo cloud terminate`, which works without a server) terminates one by hand; its run then fails with
  `cloud_instance_lost`.
- A connection cannot be removed while it has live instances (`409 connection_in_use`).

FOLO estimates cost by multiplying the offer's `price_per_hour` by the time from launch to confirmed termination.
An instance that was gone when FOLO looked again (this machine was off, the server crashed) ended at a time nobody
saw. When its provider arms it to terminate itself (`self_terminates`) and its worker had answered, its cost is
counted to when it should have done so: its time limit, the 10 minutes and the few it keeps trying, after that
answer (the ledger keeps when). An instance that was still there, or whose worker never answered, is counted to
the moment its end is confirmed; one that was never found costs nothing until it is. `Run.cloud.cost_usd` follows the estimate at every phase and once a minute while
the run trains. The provider's bill is the truth.

## Providers

### `runpod`
Rents a GPU pod per run through RunPod's REST API v2 (`https://api.runpod.io/v2`) and reaches the worker through
RunPod's HTTPS proxy (`https://<pod id>-7878.proxy.runpod.net`), so the token and the data are encrypted in
transit. The proxy cuts connections after 100 seconds, which is why uploads, downloads and mirroring are all
short requests. It also answers `404` itself while it cannot reach the pod's port, sometimes for a moment after
the worker has already answered: a `404` that is not FOLO's own counts as a failure of the moment and is tried
again (as Cloudflare's `52x` are).
- **Credentials**: an API key (`api_key`; RunPod console → Settings → API Keys, with write access to pods).
  Checking it reads the account's email and balance (GraphQL `myself`).
- **Offers**: every NVIDIA GPU type of the catalog once per cloud it is available in (`<gpu type id>@secure`,
  `<gpu type id>@community`), with the on-demand price and RunPod's stock level as availability. The Secure Cloud and
  Community Cloud catalogs are fetched concurrently (falling back inline if a helper thread cannot be spawned,
  preserving Secure-first error precedence and deterministic sorting). Spot
  (interruptible) pods are not offered, and neither are other vendors' GPUs (the worker finds its GPU through the
  NVIDIA container runtime). Provider API calls retry `429 Too Many Requests` for all methods and transient
  `502`/`503`/`504` responses for idempotent methods (`GET`, `DELETE`, `HEAD`, `PUT` — never `POST`, so a launch is
  never duplicated) up to 3 attempts, honoring `Retry-After` up to `10 s` per wait (`20 s` cumulative; default `2 s`).
  Pre-launch worker URL probes share a pooled HTTP client draining up to 16 KiB to reuse keep-alive connections.
- **Instance**: an on-demand pod of the offer's GPU type with one GPU, a container disk sized for the dataset
  (`compute.disk_gb`, `10..=4096`, default: twice the packed dataset plus 20 GB), port `7878/http`, and the
  bootstrap script as its command. The script arms a watchdog before anything else: 10 minutes after the run's time
  limit, counted from boot, the pod terminates itself with its pod-scoped key (`self_terminates`, up to 5 attempts
  30 s apart, falling back to `runpodctl`), and it does the same 60 s after the script ends on any error or exit
  (leaving time to read the tail of its log in RunPod's console), so a broken pod does not idle at GPU prices. One
  gap remains: a pod whose package install fails has no `curl` to call RunPod with; it exits, and this server
  terminates it when the boot times out.
- **Worker**: the pod starts from `ubuntu:22.04` (overridable via `FOLO_CLOUD_RUNPOD_IMAGE` for experiments — any
  image with `bash` and `apt-get` whose entrypoint can be replaced), installs `folo` for Linux from the release of
  this server's version with `install.sh` (checksum verified) and runs `folo serve --host 0.0.0.0 --port 7878
  --tensor-cores` with its token in `FOLO_TOKEN` (set on the pod, never written into the script). `worker_base_url`
  (a connection field, taking precedence over `FOLO_CLOUD_WORKER_BASE_URL`; must be `http://` or `https://` with a
  host and no spaces or control characters) names another place to download `install.sh` and the release archive
  from: a mirror, or your own build (`<url>/install.sh`, `<url>/folo-x86_64-unknown-linux-gnu.tar.gz` and its
  `.sha256`).
- **The download is checked before a pod is rented.** FOLO asks that place for `install.sh` and the archive's
  `.sha256` as a pod would, without credentials. When it answers that they are not there (`404` for a release
  that is not published or a private repository), the run fails with `cloud_boot_failed` before anything is
  rented, and the connection's check says so in its `note` (Settings → Cloud, `folo cloud connections`). For a
  development version FOLO knows this without asking. No
  answer, a server error and a refusal of the moment (`408`, `425`, `429`) are not that: the pod may reach what
  this machine cannot.
- **The GPU.** FOLO's GPU backend is wgpu on Vulkan. The script installs the Vulkan loader and asks the NVIDIA
  runtime for its graphics libraries (`NVIDIA_DRIVER_CAPABILITIES=all`). The manifest that runtime mounts names
  the driver's GLX library, which gives Vulkan no device in a container without an X server, so the script asks
  `folo doctor` for the GPU and, when there is none, points the loader at the driver's EGL library instead (the
  same driver's headless entry; on the pods checked, this is what finds the GPU). A pod where neither does fails
  the worker check within minutes.

### `colab`
Provisions a GPU runtime per run through the Google Colaboratory REST API (`https://colaboratory.googleapis.com/v1beta`)
using your **Google AI Ultra / Colab Pro+** (or Colab Pro) compute units, and deletes the runtime (`DeleteRuntime`)
when the run ends.
- **Credentials**: `credentials_key` (required) — the contents of `application_default_credentials.json` (`type: "authorized_user"`) created with a Google Cloud project where the Colaboratory API (`colaboratory.googleapis.com`) is enabled and a **Desktop OAuth 2.0 client ID** (`client_secret.json` from Google Cloud Console → APIs & Services → Credentials):
  ```sh
  gcloud services enable colaboratory.googleapis.com --project=my-gcp-project
  gcloud auth application-default login \
    --client-id-file=client_secret.json \
    --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
  ```
  In Desktop’s Colab connection dialog, **Show command** expands the login example. **Copy command**
  copies the public example on one line even when the preview is closed.
  Enable the API separately, then run the command where you saved `client_secret.json`. Paste the contents
  of the resulting `application_default_credentials.json` into the credentials field.

  Refreshable user credentials (`authorized_user` ADC JSON) are required so FOLO can always refresh its token and
  delete the runtime (`DeleteRuntime`) when a long run finishes; service account keys and short-lived (~1 hour) static
  access tokens are rejected with an actionable hint. Optional `quota_project` sets the `x-goog-user-project` header
  (auto-detected from `quota_project_id` in ADC JSON when omitted), and optional `worker_base_url` overrides where the
  runtime downloads `install.sh` and the Linux release archive.
- **Offers**: queries `GET /v1beta/runtimespecs` and exposes every eligible NVIDIA GPU runtime spec (`T4`, `L4`,
  `V100`, `A100`, `A100_80GB` / `A100-80GB`, `H100`, and Blackwell GPUs including `G4` / `RTX_PRO_6000` /
  `RTX_PRO_6000_BLACKWELL` / `BLACKWELL`, `B100`, `B200` / `NVIDIA_B200`, and `GB200`) with `price_per_hour: null` and
  `detail: "Colab Compute Units"` (plus `· High-RAM` or `· Standard RAM` when a `SHAPE_HIGHMEM` / `SHAPE_STANDARD`
  shape is reported, since Colab debits compute units from your subscription rather than USD/hour).
- **Instance & worker**: `POST /v1beta/runtimes` provisions the runtime and polls its long-running operation to obtain
  its Jupyter `connectionInfo`. FOLO validates the HTTPS proxy URL, uploads a 256-bit `FOLO_TOKEN` and the Colab
  bootstrap script under `/content/` (`content/folo-token`, `content/folo-worker.sh`, avoiding hidden dotfiles that
  Jupyter rejects by default), starts it in a Jupyter terminal over an RFC 6455-validated WebSocket
  (`X-Colab-Runtime-Proxy-Token`), and confirms execution started via `content/folo-worker-started`. Inside the
  runtime, the script immediately removes the token file after loading `FOLO_TOKEN` into memory, exposes
  `/usr/lib64-nvidia` and configures the NVIDIA Vulkan ICD (with EGL fallback), installs `folo` via `install.sh`,
  opens an HTTPS `cloudflared` quick tunnel (`https://<slug>.trycloudflare.com`), starts `folo serve --host 127.0.0.1
  --port 7878 --allow-host <tunnel-host> --tensor-cores`, verifies `/api/health`, and publishes the tunnel URL to
  `content/folo-worker-url`. Because Cloudflare Quick Tunnels do not support SSE, cloud world-model runs automatically
  fall back to REST status/metrics/samples polling when SSE is unavailable. If the worker fails or exits, the script
  removes the URL marker and writes `content/folo-worker-failed` (which `state()` checks first) so FOLO fails fast and
  deletes the runtime.
- **Browser notebook option (zero OAuth setup)**: if you prefer launching Colab from the browser UI (including building
  unreleased dev branches from source directly on the Colab GPU), run
  [`examples/colab/folo_worker.ipynb`](https://github.com/himent12/folo-examples/blob/main/colab/README.md) and connect the printed HTTPS URL and token with
  the `remote` provider.

### Train one detector on a Colab GPU swarm

Start with **two GPUs** and a sufficiently long run. A swarm trains one model, produces one validation curve and
saves one set of weights. The default is one GPU. The manual notebook and `remote` connection above are for
single workers. Swarms use the **Google Colab** connection, with one account and one GPU offer.

1. Use the [Colab setup](#colab) above to enable the API and make the connection. Check that the account has a
   **positive paid compute-unit balance** and allows simultaneous GPU runtimes. The
   [Colab usage rules](https://research.google.com/colaboratory/faq.html) restrict distributed workers without
   paid units. FOLO never pools free sessions or rotates accounts to get past a quota.
2. In **New run** in Studio or Desktop, choose a detector and a dataset, select the Colab connection under
   **Run on**, choose a GPU and set **GPU swarm** to **2**. Set the batch that fits **one GPU**. Two 16 GB
   cards each have to fit the model and that batch. Set **Stop after** to a wall-clock limit for the group.
3. Or use the CLI. Replace `cc_example` and `L4` with the connection and offer IDs shown by the first two
   commands, and `./data` with your dataset or its registered ID.

   ```sh
   folo cloud connections
   folo cloud offers cc_example
   folo train --data ./data --model folo-n --epochs 50 --batch 16 --imgsz 640 \
     --cloud cc_example --offer L4 --swarm-size 2 --max-hours 2 --max-preempt-retries 0
   ```

4. Watch the run log. It reports the number of images each worker owns, synchronization time, MiB sent in each
   direction per peer and whole-epoch images/s including validation. Live batch loss and step rate are for the
   leader. Find all runtimes by the same `run_id` in **Settings → Cloud** or `GET /api/cloud/instances`.
   Stop the run to release the entire group. The CLI also handles Ctrl+C.

**One local GPU and one Colab GPU.** If Colab only grants one concurrent assignment, use
`--hybrid` in place of `--swarm-size 2` in the command above. FOLO uses GPU 0 on the controller as the
leader and rents one paid Colab GPU. Both train different shards. The local GPU validates and writes
`weights/last.folo` and `weights/best.folo` directly. No incoming port is required on the controller.
This mode uses the cloud executor, so leave GPU 0 free and keep the controller running. Stopping it
interrupts both workers. After a crash, reopen the same data directory for cleanup and resume the run
from its last completed epoch. If the final checkpoint was already written, recovery recognizes the completed
run and a resume request cannot rent another GPU for it.

Keep the dataset unchanged until training ends. FOLO hashes the packed upload and checks the local
images, labels and split order against that hash before the local trainer starts. This requires one extra
local read. Each model block gets a size-based transfer allowance for both the download and the return
upload, within the run deadline. A slow link can make this much slower than either GPU alone. Compare the
logged synchronization time with the time to train a full epoch on one GPU before scheduling a long run.

On a test with one RTX 4080 SUPER and one Colab L4, the first `folo-n` epoch took **412.9 seconds**.
Waiting for the peer and averaging 39.6 MiB in each direction took 409.0 seconds of that time.
An L4 alone took 59.6 seconds for its first epoch and the 4080 SUPER alone took 9.4 seconds.
These are single observations with 2,048 synthetic training images, 128 validation images, 640 px input,
FP32 and batch 16 per GPU. Times include validation and exclude provisioning and dataset upload.
The hybrid run completed one epoch. No steady-state hybrid rate or accuracy comparison was measured.

**Billing and startup.** Each runtime consumes units during setup, upload, training, validation and waiting.
Two runtimes for two hours can consume four runtime-hours, with the rate in units set by Colab. Deletion can take
additional time. An absent USD price does not mean free compute. FOLO checks the balance using the same
[usage endpoint as Google's CLI](https://github.com/googlecolab/google-colab-cli/blob/main/src/colab_cli/client.py)
before allocating, again before training and about once a minute while following training. A missing or
empty balance blocks startup. During training FOLO retries temporary errors up to three times while still
following the run. These checks continue even if a metrics download stalls. If the balance stays unknown
or is empty, FOLO asks the leader to stop. Once the leader stops, FOLO queues the followers for deletion
and tries to save both `last.folo` and `best.folo` independently, even if final metrics are unavailable.
Each file has a 90-second download budget including retries. Stop, collection and deletion can extend
billing past the training limit. Keep the controller online to enforce that limit and confirm deletion.
If it goes offline, an all-cloud group can keep training. Restart it on the same data directory to resume supervision.
Check Colab's runtime manager if the controller cannot reconnect.

The fastest startup uses a tagged Linux release or a trusted `worker_base_url` mirror of a matching release.
For a development checkout or missing release, FOLO checks that its exact Git revision is public in
`himent12/folo`, even when an older release has the same package version. Each swarm runtime can build
that revision with Rust stable and the locked dependencies.
Cold builds can take many minutes and count toward the time limit. Unpublished local changes are excluded.
If neither build is available, supply a worker download URL. Every worker must report a usable GPU and the
matching exchange protocol. If Colab grants only part of the request, FOLO releases the group and reports
the failure. Try fewer GPUs or a different offer.

**When it helps.** Each worker receives the entire dataset and any starting weights. The workers train disjoint
parts of the same shuffled epoch using local SGD. They average model parameters and BatchNorm statistics every
128 full accumulation windows on long epochs. At epoch end they combine the live model, EMA, optimizer buffers,
loss state and metrics weighted by the size of each shard. Only the leader validates and saves checkpoints.
The leader and followers communicate directly through authenticated HTTPS tunnels. The controller never
relays the model updates. Training data, starting weights and updates therefore pass through the cloud and
tunnel providers. Use datasets you can send there.

For example, the loopback test below measured **39.6 MiB per peer in each direction** at the end of an
epoch with a two-class `folo-n`, the default optimizer choice and batch 8. With four workers the leader
would send about 119 MiB and receive about 119 MiB at that boundary, plus protocol overhead. Larger models
can transfer much more. Check the actual size and time in the run log.

Run the same model, seed, batch per GPU and dataset once with one GPU and once with two. Compare elapsed time
to reach the same validation score, and check units used. Long compute-heavy epochs with a fast uplink are
the best candidates. Small datasets, slow peers, large models or a slow upload can make a swarm slower.
The time estimate is a single-GPU reference. Local SGD changes the number of optimizer steps and the
learning trajectory. Check validation accuracy and adjust the number of epochs if needed.

**Recovery.** Exchanges retry temporary tunnel errors for up to 30 seconds. The controller checks follower
health with the periodic balance check and confirms a suspected disappearance before interrupting the leader.
With retries enabled, an unexpected runtime loss can replace the group from the last synchronized
`last.folo` within the original deadline. Set `--max-preempt-retries 0` to avoid automatic replacement, as in
the example. Manual termination of a member ends the run. A continuation must keep the same swarm size. To
change the count, start a fresh run using the saved weights. For local acceptance without an account or charges,
`cargo test -p folo-server --test cloud swarm -- --include-ignored --test-threads=1` exercises real HTTP workers,
quota and balance refusal, checkpoint collection during balance exhaustion, manual termination, controller
restart, stop, resume and replacement over loopback. Add `--nocapture` to see the
`swarm_loopback_overhead` measurements for one and two CPU workers sharing the same host. Set
`FOLO_TEST_CLOUD_WORKERS=8` to test the largest group. These measurements isolate communication overhead
on a small model. To exercise GPU transfers as well, run
`FOLO_TEST_CLOUD_GPU=1 cargo test -p folo-server --test cloud swarm::swarm_loopback_overhead -- --exact --ignored --nocapture`.
Add `FOLO_TEST_CLOUD_AMP=1` to exercise mixed-precision training and inspect the saved loss scaler on a
supported GPU. All workers use the same physical GPU in this test. Measure speedup on separate Colab GPUs.

### `gcp`
Launches an on-demand (`@standard`) or Spot (`@spot`) GPU VM per run on **Google Compute Engine**
(`https://compute.googleapis.com/compute/v1`) using your GCP project and billing credits (including monthly Google
Cloud credits from Google AI Ultra / Google Developer Program), and deletes the VM when the run ends.
- **Credentials**: `project` (required; also auto-detected from ADC/service-account JSON if omitted via CLI/API
  defaults), optional `zone` (defaults to `us-central1-a`), `credentials_key` (required) — accepts Application Default
  Credentials JSON (`type: "authorized_user"` from `gcloud auth application-default login`), a GCP Service Account JSON
  key (`type: "service_account"`, signed locally with RS256 via `ring` and auto-refreshed), or a direct OAuth2 access
  token — and optional `worker_base_url`.
- **Offers**: queries `GET /projects/{project}/zones/{zone}/acceleratorTypes` and offers `@spot` and `@standard`
  variants of every supported NVIDIA GPU available in that zone (`nvidia-tesla-t4`, `nvidia-l4`, `nvidia-tesla-v100`,
  `nvidia-tesla-a100`, `nvidia-a100-80gb`, and Blackwell `nvidia-rtx-pro-6000`), plus `@spot` for `nvidia-h100-80gb`
  (`a3-highgpu-1g`, which Google Cloud restricts to Spot / Flex-start), paired with the matching GCE machine type
  (`n1-standard-4/8`, `g2-standard-4`, `a2-highgpu-1g`, `a2-ultragpu-1g`, `a3-highgpu-1g`, `g4-standard-48`). Spot
  offers pair naturally with FOLO's automatic preemption
  checkpoint recovery (*Preemption and automatic resume*).
- **Networking & native per-instance TLS**: before launch, FOLO ensures the `folo-worker-allow-7878` ingress firewall
  rule exists on `global/networks/default` for tag `folo-worker` and polls the GCE operation to completion (propagating
  firewall creation failures unless a concurrent caller installed the rule; if the account lacks firewall IAM
  permissions, create that rule manually). N1/A2/A3 VMs boot Google's Deep Learning VM image and G2 (L4) / G4
  (RTX PRO 6000 Blackwell) VMs boot Google's public Ubuntu 22.04 LTS image (`ubuntu-os-cloud`, where the startup script
  installs prebuilt `-gcp` NVIDIA open kernel modules and Vulkan/EGL driver packages automatically; overridable via
  `FOLO_CLOUD_GCP_IMAGE`) with a boot disk (`autoDelete: true`, minimum 50 GB; `hyperdisk-balanced` + `GVNIC` for G4
  and `pd-balanced` for N1/G2/A2/A3), generate an ephemeral per-instance CA (`CA:TRUE`) and leaf
  server certificate (`CA:FALSE`, `SAN=IP:<ext-ip>`, valid for at least 35 days) compatible with `rustls-webpki`,
  publish only the CA certificate PEM to GCE Guest Attributes (`folo/tls-cert`), read their 256-bit `FOLO_TOKEN` from
  instance metadata (`folo-token`), and serve HTTPS directly with `folo serve --tls-cert --tls-key --tensor-cores`. The
  control plane polls GCE insert/delete operations to completion, fetches the per-instance CA from GCE Guest Attributes,
  verifies TLS strictly against it (persisted in `runs/<id>/cloud.json` across restarts), and transfers datasets and
  weights over a direct encrypted connection with no intermediate proxy.
- **Self-termination (`self_terminates: true`)**: every VM is launched with Compute Engine's native
  `scheduling.maxRunDuration` (`max_hours + 10 min`) and `instanceTerminationAction: "DELETE"` (for both Standard and
  Spot VMs) with **no default service account attached** (least privilege). On worker exit or failure, the startup
  script publishes `folo/worker-failed` in Guest Attributes (causing `state()` to report `Stopped` immediately so the
  control plane deletes the VM right away) without calling `poweroff`, preserving Compute Engine's scheduled deletion
  timestamp so both the VM and its `autoDelete: true` boot disk are guaranteed to be deleted even if this machine is
  offline; orphan discovery (`find`) also includes stopped (`TERMINATED`) VMs.

### `remote`
A FOLO server you run yourself: `folo serve --host 0.0.0.0 --token <secret> --tensor-cores` on the machine with the
GPU (add `--tensor-cores` if you want to train with `amp: true`, and `--tls-cert <cert.pem> --tls-key <key.pem>` to
serve HTTPS natively).
- **Credentials**: its `url` (required) and `token` (optional; required when the remote server runs with `--token` /
  `FOLO_TOKEN`). `url` must start with `https://` or `http://`, contain no embedded `user:password@`, no query string
  or `#fragment`, and no spaces or control characters. Use `https://` across networks you do not control (serve TLS
  natively with `--tls-cert` / `--tls-key`, or put the server behind a TLS proxy or a tunnel); for self-signed or
  private-CA `https://` workers, set `FOLO_TLS_CA=<ca.pem>` in the control plane's environment (honored by `folo cloud`
  and by `folo serve` when running jobs on `remote` workers). When `FOLO_TLS_CA` is set, it replaces the bundled web
  PKI roots for every `https://` `remote` connection in that process, so if you connect to both private-CA and publicly
  signed `remote` workers from the same control plane, include all required CA roots in that PEM bundle (provisioned
  RunPod workers continue to use the bundled public roots).
  `http://` is accepted, with a warning in the connection's `note` unless the host is `localhost`, loopback
  (`127.0.0.0/8`, `::1`), RFC 1918 private IPv4, IPv4 link-local, or IPv6 unique-local (`fc00::/7`) / link-local
  (`fe80::/10`). Scheme and certificate mismatches fail with actionable hints: `https://` against a plain-HTTP
  `folo serve` recommends `http://` or enabling TLS, `http://` against a TLS `folo serve` recommends `https://`, and
  untrusted certificates point to `FOLO_TLS_CA`.
- **Offers**: one offer — id `"gpu"` for the GPU `device: auto` selects, or `"cpu"` when the remote server has no
  usable GPU — with no price.
- No instance is launched or terminated; runs wait in that server's own queue. What a run leaves there stays
  there: the uploaded dataset (reused by later runs of the same files) and the worker's own copy of the run, named
  `<name> (<run id>)`. A server that is too old to be a worker is refused when the connection is made
  (`cloud_refused`, naming its version).
- A start request whose answer was lost is found again as the new run of that name on the server, so two FOLO
  servers that share one `remote` worker and have a run of the same name and id (ids are short) can take each
  other's run for their own in that moment. Give each control plane its own worker, or distinct run names, until
  the worker keeps an identity of each attempt.

### Adding a provider
A provider is one type implementing `folo_cloud::Provider` (check credentials, list offers, launch, look up, find
by name, terminate) plus an entry in `folo_cloud::providers()`. The lifecycle above is provider-agnostic
(`folo_server::cloud`), and tests run it against an in-process worker. `folo serve` now supports native TLS
(`--tls-cert` / `--tls-key`); providers that expose a raw TCP port instead of an HTTPS endpoint (Vast.ai, Lambda) are
not included yet. A new id
also goes into the provider lists that tests assert (`crates/folo-cloud/src/lib.rs`, `crates/folo-cli/tests/cloud.rs`
and `crates/folo-server/tests/api/runs.rs`), and its mock offers into `MockStore::offers_of`
(`crates/folo-server/src/mock/cloud.rs`).

## Securing a server (`--token` and native TLS)
`folo serve --token <secret>` (or `FOLO_TOKEN`) requires `Authorization: Bearer <secret>` on every `/api` request
except `GET /api/health`, and on `GET /metrics`; anything else is `401 unauthorized`. The probes `/healthz` and
`/readyz` stay open and say nothing about the machine. Use it whenever the server listens beyond loopback.
To encrypt traffic natively without an external proxy, pass `--tls-cert <cert.pem>` (`FOLO_TLS_CERT`) and
`--tls-key <key.pem>` (`FOLO_TLS_KEY`): `folo serve` validates the PEM certificate chain and matching private key
upfront (never falling back to plaintext HTTP) and serves HTTPS + SSE directly via `rustls` (`aws-lc-rs`).
A server on loopback answers only loopback `Host` names (docs/API.md, Conventions); one reached through a tunnel
that keeps its own `Host` needs `--allow-host <name>`, and `--token` too.
The comparison is constant-time and the token is never logged. `folo mcp --server <url> --token <secret>` (plus
`--tls-ca <ca.pem>` / `FOLO_TLS_CA` for self-signed or private-CA servers) and the
`remote` provider send it. Studio and Desktop do not sign in to a token-protected server yet: such a server is for
API clients (Studio served by one says "Not connected" and why, instead of failing on every screen).

### Security hygiene
- **Owner-only storage**: `cloud/connections.json` (provider credentials) and `runs/<id>/cloud.json` (each provisioned
  run's generated 256-bit random hex worker token) are written atomically with mode `0600` on Unix (and inherit the
  user-private profile ACL under `~/.folo` on Windows). Neither file is ever served by the HTTP API.
- **Redaction and log scrubbing**: API and CLI records return every secret field as `••••` plus its last 4 characters
  (or `••••` alone when shorter than 8 characters). `Debug` implementations omit secret values, and provider or worker
  responses are scrubbed (`[redacted]`) for any secret of at least 8 characters before reaching error messages, logs
  or offer names.
- **No secrets on the command line or in scripts**: `folo cloud connect` rejects literal secrets in `--secret` or
  `--set` (shell history and process listings are readable) and requires `--secret KEY=env:VAR`, `--secret
  KEY=file:PATH` (for multi-line JSON credentials such as Google ADC or Service Account keys), or `--secret KEY=-`
  (one line from stdin). Provisioned workers receive their token via the pod's `FOLO_TOKEN` environment variable
  (RunPod), GCE instance metadata (`folo-token`), or a mode-`0600` file immediately deleted on read (Colab) — never
  embedded in the bootstrap script or on `folo serve`'s argv.
- **No credentials through MCP**: `folo mcp` exposes read/inspect/terminate tools and `train` with `compute`, but
  intentionally has no tool to create connections so API keys and tokens never enter an agent's transcript.

## Using it

### CLI workflow
`folo cloud` operates directly on the data dir (`cloud/connections.json`, `cloud/instances/`) under `cloud/.lock`,
so it works with or without `folo serve` running and a running server sees its changes immediately (docs/CLI.md,
*Cloud*).

**Connect RunPod and inspect offers:**
```sh
folo cloud providers
RUNPOD_API_KEY=rpa_... folo cloud connect runpod --secret api_key=env:RUNPOD_API_KEY
folo cloud offers cc_4d2a              # pick an offer id, e.g. NVIDIA RTX A4000@secure
folo cloud instances                   # monitor live & recent instances and estimated cost
folo cloud terminate ci_8a2f           # manual kill switch if needed
```

**Connect Google Colab (compute units via Colab API):**
```sh
gcloud services enable colaboratory.googleapis.com --project=my-gcp-project
gcloud auth application-default login \
  --client-id-file=client_secret.json \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
folo cloud connect colab \
  --secret credentials_key=file:"$HOME/.config/gcloud/application_default_credentials.json"
folo cloud offers <connection_id>       # e.g. T4@SHAPE_STANDARD, L4, A100@SHAPE_HIGHMEM, G4@SHAPE_HIGHMEM, B200
```

**Connect Google Cloud (Compute Engine GPU VMs):**
```sh
folo cloud connect gcp --set project=my-folo-project --set zone=us-central1-a \
  --secret credentials_key=file:"$HOME/.config/gcloud/application_default_credentials.json"
folo cloud offers <connection_id>       # e.g. nvidia-l4@spot, nvidia-rtx-pro-6000@spot, nvidia-l4@standard
```

**Connect a remote FOLO server (or a browser Colab notebook):**
```sh
# On the remote GPU machine (native TLS with --tls-cert / --tls-key across untrusted networks):
FOLO_TOKEN="$(openssl rand -hex 32)" folo serve --host 0.0.0.0 --port 7878 --tensor-cores \
  --tls-cert /etc/folo/fullchain.pem --tls-key /etc/folo/privkey.pem

# On your local machine:
folo cloud connect remote --name lab-4090 \
  --set url=https://gpu-box.example.com:7878 \
  --secret token=- < token.txt
folo cloud check cc_9b1c               # re-verify reachability, token and worker features
```

### Studio, Desktop, API and MCP
- **Studio / Desktop**: **Settings → Cloud** adds connections (with masked secret inputs, live balance/status and any
  connection `note`) and lists live/recent instances with a manual Terminate button. **New run → Run on** lets you
  pick a connection and offer, shows the reference-based cost estimate (`est_usd` and `max_usd` from `max_hours`),
  and launches the cloud run. Desktop keeps the selected model, image size, batch size and compute target in
  view as you scroll through the form. The run detail page tracks `Run.cloud.phase`, upload/download `progress`,
  `unanswered_since` ("Worker not answering"), `ended_in`, instance status and running cost.
  Desktop gives the scheduled stop request its own local date and time. Open the instance link to go to
  **Settings → Cloud**. When the matching instance is listed, Desktop focuses its run link.
  While the worker is silent, Studio and Desktop identify the last reported throughput and hide the time
  remaining. The ETA returns when the worker responds and there is enough progress to estimate it.
- **API**: docs/API.md, *Cloud compute*, *Uploads* and `TrainConfig.compute`.
- **MCP**: `cloud_connections`, `cloud_offers`, `cloud_instances`, `cloud_terminate`, and `train` takes `compute`
  (docs/MCP.md). Credentials are never entered through MCP.

## Troubleshooting and error recovery

| error code / symptom | likely cause | what to do |
|---|---|---|
| `cloud_auth_failed` (`422`) | Invalid/revoked RunPod API key or missing pod write permissions, invalid/expired Colab OAuth ADC JSON (or non-refreshable service-account/static token on Colab), expired/invalid GCP credentials or missing Compute Engine IAM roles, or wrong/missing `--token` on a `remote` server. | For RunPod, verify key permissions in RunPod Console → Settings → API Keys; for Colab, regenerate `authorized_user` ADC with the `colaboratory` scope; for GCP, verify ADC/service-account JSON and Compute Engine permissions; for `remote`, verify `--token` / `FOLO_TOKEN`. Re-test with `folo cloud check <id>`. |
| `cloud_refused` (`409`) | RunPod out of stock (`low` stock often means none), low account balance (`402`), or pool restriction (`403`); Colab empty/missing paid compute-unit balance or concurrent-runtime limit; GCP zone stockout or GPU quota exhaustion; or a `remote` server too old (missing `uploads`, `run_cursors` or `run_checkpoint`). | Pick another offer or zone (`folo cloud offers <id>`), top up RunPod balance / Colab compute units or request GCP GPU quota, reduce `--swarm-size`, or upgrade the `remote` `folo` binary. |
| `cloud_unavailable` (`502`) | Provider API unreachable, or `remote` server down, scheme mismatch (`https://` against plain HTTP or `http://` against TLS), or untrusted self-signed / private-CA certificate. | Check network / server status. Follow the scheme hint (`http://` vs `https://`), or set `FOLO_TLS_CA=<ca.pem>` for a self-signed or private-CA `remote` server. |
| `cloud_boot_failed` (`502`) | Worker download URL answered `404` (unpublished dev version or private repo, checked before renting), RunPod pod failed setup and self-terminated, Colab wrote `content/folo-worker-failed` or GCP published Guest Attribute `folo/worker-failed`, GCP worker unreachable on TCP 7878 because the `folo-worker-allow-7878` firewall rule was absent and IAM lacked firewall permissions, worker lacked a usable Vulkan GPU (`llvmpipe` / no adapter), or `amp: true` requested without tensor cores. | For dev builds, set `worker_base_url` or `FOLO_CLOUD_WORKER_BASE_URL` to a hosted `install.sh` + archive; inspect the provider's instance/serial log (RunPod console, Colab runtime, or GCE serial console); on GCP, create the `folo-worker-allow-7878` ingress firewall rule manually if IAM disallows automatic firewall management; for `amp` on a `remote` server, start it with `--tensor-cores`. |
| `cloud_sync_failed` (`502`) | Dataset/weights upload or final weight download failed after retries while the instance was still alive (e.g. prolonged network outage or worker disk full). | Check `compute.disk_gb` and link stability, then resume (`resume_run_id`) or start again; `remote` servers reuse already-uploaded fingerprinted datasets. |
| `cloud_instance_lost` (`502`) | Instance was terminated by hand, preempted/lost before any checkpoint was synced or after automatic resume exhausted its 3 retries (`max_preemption_retries`), `remote` worker was unreachable for 10 min, or a stopped worker vanished before collection. | Checkpoints already synced to `runs/<id>/weights/last.folo` stay on disk. Resume the run (`resume_run_id`) on a new instance or locally (`"compute": null`). |
| `offer_not_found` (`404`) | Offer ID is stale or no longer in the provider catalog. | Refresh offers (`GET /api/cloud/connections/{id}/offers?refresh=true` or `folo cloud offers <id>`). |
| `connection_in_use` (`409`) | Tried to disconnect a connection that still has live instances or active cloud runs. | Stop active runs and wait for `folo cloud instances` to show all instances `terminated` (or terminate them manually). |
| `invalid_config` (`400`) | `device` set to something other than `auto` (or `hybrid` for two-GPU Colab hybrid swarms), `max_hours` outside `0.25..=720`, or `disk_gb` outside `10..=4096`. | Omit `device` (or pass `"auto"`, or `"hybrid"` with Colab `swarm_size: 2`) and keep limits in range. |
| `Worker not answering` (`unanswered_since` set) | Temporary proxy blip or network drop while training continues on the worker. | Wait — the worker keeps training and polling backs off up to 30 s, then catches up gap-free via cursors when reachable again. |
| Instance stuck `terminating` | Provider API failed to confirm termination. | The server's reaper retries every 30 s (and on restart) until confirmed; run `folo cloud terminate <ci_id>` to retry immediately or verify in the provider console. |
| `cloud/connections.json` malformed (`internal`) | File was hand-edited into invalid JSON. FOLO never overwrites it. | Fix the JSON syntax or move the file aside so FOLO can create a fresh one. |

## Limits
- One GPU per run by default. [Colab swarms](#train-one-detector-on-a-colab-gpu-swarm) support up to eight
  runtimes for detector training, subject to account limits. Provisioned runs can recover from worker loss once a checkpoint
  has synced (up to 3 retries by default), while RunPod's catalog currently launches on-demand Secure/Community pods.
- Validation (`/api/val`, `/eval`), inference and export of a cloud run's models run on this machine, as for any
  model.
- A cloud run does not feed this server's throughput table, and its time estimate is the reference machine's
  (docs/BENCHMARKS.md), so the cost estimate is a rough one.
- The dataset always travels from this machine, at the speed of its uplink: a 174 MB dataset is two minutes from a
  home line, COCO's 20 GB would be an hour or more of a rented GPU waiting. A worker cannot fetch a public dataset
  itself yet. For the folo-s COCO weights (examples/coco, 2026-11-11) the pod was therefore set up by hand: COCO
  straight from cocodataset.org (three minutes in a datacentre) and `folo train` on the pod.
- A RunPod worker installs the release of this server's version. When that version has no published release or comes
  from a private fork, give the connection a worker download URL; FOLO says so before it rents anything. A build of
  `main` has a development version (`0.2.0-dev`), which never has a release, so it always needs that URL.

## Checking a provider against the real service
The provider's tests run against a fixture of its API. Two things check it against the service itself:
- `cargo test -p folo-cloud --test runpod_live -- --ignored` with `RUNPOD_API_KEY` set: the key, the account and
  the catalog, and with `FOLO_LIVE_LAUNCH=1` a pod that is launched, found by its name, seen running and
  terminated (a few cents).
- A real run. Build the worker's archive from the commit under test (the `release` workflow run by hand makes
  `folo-x86_64-unknown-linux-gnu.tar.gz` and its `.sha256` without releasing anything), serve it with
  `scripts/install.sh` at a URL the pod can reach, connect with that as the worker download URL, and start a run
  with `compute`.

RunPod was checked this way on 2026-11-10 (REST v2; A40 pods on Secure Cloud, NVIDIA driver 595.91; folo-n on
600 images at 320 px and on 3,000 at 640 px, in f32 and with `amp`):
- A pod trains 40 to 90 seconds after the launch request when its host has the image (the install, the upload),
  about four minutes when it has to pull it. `folo doctor` on it finds the GPU with tensor cores, mixed precision
  trains on them, and metrics, logs, samples and both weights files arrive in the local run folder.
- A 174 MB dataset goes up in 8 MiB parts in two minutes from a home line; `weights/last.folo` (42 MB) comes back
  in two to four seconds, also while the worker rewrites it every second.
- A run stopped by hand is collected and released within 20 seconds, and resumes on a new pod. An instance
  terminated by hand fails its run with `cloud_instance_lost` within seconds; resumed, the run finishes on a new
  pod from the checkpoint copied here.
- A server killed while a run trained follows it again at its next start and fetches what it missed. A pod whose
  server never came back terminated itself 10 minutes after its time limit.
- An offer without capacity is refused as `cloud_refused` at once (RunPod's `low` stock often means none), and a
  pod whose setup fails terminates itself within a minute.
