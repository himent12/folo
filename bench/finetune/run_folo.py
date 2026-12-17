"""Fine-tune a FOLO detector through `folo serve` (local or cloud) and score every run with the common scorer."""

from __future__ import annotations

import hashlib, json, os, signal, subprocess, sys, threading, time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parent),) if p not in sys.path]

import common, datasets, folo_api, holdout, run_state, scorer  # noqa: E402
from folo_api import Api  # noqa: E402
from run_cleanup import TERMINAL, Ownership, ended  # noqa: E402,F401


def parse_compute(text: str | None, max_hours: float, disk_gb: int | None) -> dict | None:
    if not text:
        return None
    conn, sep, offer = text.partition(":")
    if not sep or not conn or not offer:
        raise SystemExit(f"--compute {text!r}: want <connection id>:<offer id>")
    return {"connection_id": conn, "offer_id": offer, "max_hours": max_hours, **({"disk_gb": disk_gb} if disk_gb is not None else {})}


def train_config(key: common.RunKey, dataset_id: str, args, compute: dict | None, name: str, weights_id: str | None = None) -> dict:
    return {
        "name": name, "dataset_id": dataset_id, "arch": key.model, "epochs": args.epochs, "batch": args.batch,
        "imgsz": args.imgsz, "seed": key.seed, "device": "auto" if compute else args.device,
        **({"weights": weights_id or args.weights} if common.from_weights(key.variant) else {}),
        **({"compute": compute} if compute else {}),
    }


def wall_seconds(run: dict) -> float | None:
    a, b = (datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None for s in (run.get("started"), run.get("finished")))
    return (b - a).total_seconds() if a and b else None


class Matrix(Ownership):
    def __init__(self, args, api=None):
        self.args, self.api = args, api or Api(args.server, args.token)
        self.results, self.work = Path(args.results), Path(args.work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.work_lock = run_state.lock_work_dir(self.work)
        self.state = run_state.State(self.work / "state.json")
        self.compute = parse_compute(args.compute, args.max_hours, args.disk_gb)
        self.stop, self.lock = threading.Event(), threading.Lock()
        self.pause, self.closing, self.unsettled = self.stop.wait, False, False
        self.active, self.tracked, self.inflight, self.discarded = {}, {}, {}, {}
        self.reserved, self.spent, self.dataset_ids, self.layouts, self.holdouts = {}, {}, {}, {}, {}
        self.restop, self.finished, self.last_reconcile, self.base = set(), set(), time.monotonic(), None

    def release(self) -> None:
        if self.unsettled:
            self.log("a worker has not returned: the work dir stays locked until this process ends")
            return
        run_state.unlock_work_dir(self.work_lock)

    def base_model(self) -> dict:
        if self.base is None:
            want = self.args.weights
            if not (hits := [m for m in self.api.get("/api/models")["models"] if want in (m["id"], m["name"])]):
                raise SystemExit(f"--weights {want!r}: no such model on the server (folo weights pull {want}?)")
            m = dict(next((entry for entry in hits if entry["id"] == want), hits[0]))
            # The API's legacy arch field identifies the scale. arch_name also
            # records the family, which must match the control trained from scratch.
            m["arch_name"] = m.get("arch_name") or m["arch"]
            if self.args.arch and m["arch_name"] != self.args.arch:
                raise SystemExit(f"--weights {want!r} requires --arch {m['arch_name']} (or omit --arch)")
            # A stable catalog name can point to new bytes. Hash the stored file
            # on the selected server, even if its path also exists on this host.
            digest = hashlib.sha256()
            with self.api.s.get(f"{self.api.base}/api/models/{m['id']}/weights", stream=True, timeout=600) as response:
                response.raise_for_status()
                for chunk in response.iter_content(1 << 20):
                    digest.update(chunk)
            m["sha256"] = digest.hexdigest()
            self.base = m
        return self.base

    def data_dir(self, name: str) -> Path:
        return (Path(self.args.data_root) / name).resolve()

    def _cached(self, cache: dict, key: str, build):
        with self.lock:
            if key in cache:
                return cache[key]
        val = build()
        with self.lock:
            cache[key] = val
        return val

    def holdout_meta(self, name: str) -> dict:
        return self._cached(self.holdouts, name, lambda: holdout.carve(
            datasets.SPECS[name], self.data_dir(name), self.work / "holdout", self.args.holdout_seed, self.args.holdout_fraction))

    def train_dir(self, key: common.RunKey) -> Path:
        return (self.work / "holdout" / self.holdout_meta(key.dataset)["name"]).resolve() if key.variant == "holdout" else self.data_dir(key.dataset)

    def layout(self, name: str) -> str:
        return self._cached(self.layouts, name, lambda: datasets.verify_layout(datasets.SPECS[name], self.data_dir(name)))

    def run_spec(self, key: common.RunKey) -> dict:
        spec = {
            "dataset": key.dataset, "dataset_layout_sha256": self.layout(key.dataset), "arch": key.model,
            "variant": key.variant, "seed": key.seed, "epochs": self.args.epochs, "imgsz": self.args.imgsz,
            "batch": self.args.batch, "device": "auto" if self.compute else self.args.device, "compute": self.compute, "weights": None,
        }
        if key.variant == "holdout":
            h = self.holdout_meta(key.dataset)
            spec["selection"] = {"seed": h["seed"], "fraction": h["fraction"], "layout_sha256": h["layout_sha256"]}
        if common.from_weights(key.variant):
            b = self.base_model()
            spec["weights"] = {"name": self.args.weights, "sha256": b["sha256"]}
        return spec

    def log(self, msg: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    def spent_usd(self) -> float:
        with self.lock:
            return sum(self.spent.values())

    def reserve(self, stem: str) -> bool:
        if self.args.budget_usd is None:
            return True
        with self.lock:
            if self.closing:
                return False
            done = [c for rid, c in self.spent.items() if rid in self.finished]
            per_run = sum(done) / len(done) if done else self.args.run_cost_usd
            active = [rid for rid in self.active if rid not in self.finished]
            spent_active = sum(self.spent.get(rid, 0.0) for rid in active)
            projected = (sum(self.spent.values()) + sum(max(0.0, per_run - self.spent.get(rid, 0.0)) for rid in active)
                         + sum(self.reserved.values()) + per_run)
            if ok := projected <= self.args.budget_usd:
                self.reserved[stem] = per_run
        if not ok:
            self.log(f"budget: ${sum(self.spent.values()):.3f} spent (${spent_active:.3f} on {len(active)} active runs, "
                     f"{len(self.reserved)} launching), ${projected:.3f} projected with one more run at ${per_run:.3f} > ${self.args.budget_usd:.2f}")
        return ok

    def register(self, run_id: str, stem: str, name: str) -> None:
        with self.lock:
            self.active[run_id], self.tracked[name] = stem, run_id
            self.reserved.pop(stem, None); self.inflight.pop(name, None)

    def release_reservation(self, stem: str) -> None:
        with self.lock:
            self.reserved.pop(stem, None)

    def dataset_id(self, key: common.RunKey) -> str:
        path = self.train_dir(key)
        label = f"ft-{key.dataset}" if key.variant != "holdout" else f"ft-{path.name}"

        def reg():
            ds = self.api.post("/api/datasets", {"name": label, "path": str(path), "format": "yolo"})
            if ds["classes"] != (want := list(datasets.SPECS[key.dataset].classes)):
                raise RuntimeError(f"{key.dataset}: the server reads classes {ds['classes']}, expected {want}")
            return ds["id"]

        return self._cached(self.dataset_ids, str(path), reg)

    def adoptable(self, key: common.RunKey, name: str, preferred: str | None = None) -> dict | None:
        runs = [r for r in self.api.get("/api/runs")["runs"] if r.get("name") == name and r["status"] not in ("failed", "stopped")]
        if not runs:
            return None
        keep = next((r for r in runs if r["id"] == preferred), None) or next((r for r in runs if r["status"] == "completed"), None) or runs[-1]
        for r in runs:
            if r["id"] != keep["id"]:
                self.discard(r, key.stem)
        return keep

    def resume(self, key: common.RunKey, name: str, fp: str, spec: dict) -> dict | None:
        if (entry := self.state.entry(key.stem)) is None:
            if legacy := self.state.legacy_run(key.stem):
                raise RuntimeError(f"{key.stem}: state.json lists run {legacy} of a run_folo.py before owner ids, which this version does not adopt: let it finish with the version that started it, or use another --work-dir")
            return None
        if entry["fingerprint"] != fp:
            old, diff = self.adoptable(key, entry["name"], entry.get("run_id")), run_state.differences(entry.get("config") or {}, spec)
            if old is not None:
                raise RuntimeError(f"{key.stem}: this work dir has run {old['id']} ({entry['name']}, {old['status']}) of another configuration than the one requested ({name}); they differ in {diff} (stored, requested). Use another --work-dir, or stop that run and remove its entry from state.json")
            self.log(f"{key.stem}: {entry['name']} (another configuration: {diff}) ended without a result")
            return None
        return self.adoptable(key, name, entry.get("run_id"))

    def submit(self, key: common.RunKey, name: str, cfg: dict) -> dict:
        attempts = max(1, self.args.create_attempts)
        for attempt in range(1, attempts + 1):
            with self.lock:
                if self.closing:
                    raise KeyboardInterrupt
                self.inflight[name] = key.stem
            try:
                return self.api.call("POST", "/api/runs", cfg, retries=1)
            except Exception as e:
                if not folo_api.ambiguous(e):
                    raise
                self.log(f"{key.stem}: creating {name} got no clear answer ({e}); looking it up by name")
            self.pause(min(30, 2**attempt))
            if (run := self.adoptable(key, name)) is not None:
                self.log(f"{key.stem}: the server had created it: {run['id']}")
                return run
            if self.stop.is_set():
                raise KeyboardInterrupt
        raise RuntimeError(f"{key.stem}: {name} was not created in {attempts} attempts (each looked up by name)")

    def launch(self, key: common.RunKey, name: str, fp: str, spec: dict) -> dict | None:
        with self.lock:
            if self.closing:
                raise KeyboardInterrupt
        if not self.reserve(key.stem):
            self.log(f"{key.stem}: not started: the budget would not cover it")
            return None
        try:
            cfg = train_config(key, self.dataset_id(key), self.args, self.compute, name,
                               self.base_model()["id"] if common.from_weights(key.variant) else None)
            self.state.set_intent(key.stem, name, fp, spec)
            run = self.submit(key, name, cfg)
            self.register(run["id"], key.stem, name)
        finally:
            self.release_reservation(key.stem)
            with self.lock:
                self.inflight.pop(name, None)
        self.state.set_run(key.stem, run["id"])
        self.log(f"{key.stem}: started {run['id']} ({name})")
        try:
            self.adoptable(key, name, preferred=run["id"])
        except Exception as e:
            self.log(f"{key.stem}: looking {name} up again failed (the next reconciliation does it): {e}")
        if self.stop.is_set():
            self.request_stop(run["id"], key.stem)
        return run

    def follow(self, run: dict, key: common.RunKey, name: str) -> dict:
        rid, last_line = run["id"], None
        self.register(rid, key.stem, name)
        try:
            while True:
                run = self.api.get(f"/api/runs/{rid}")
                cloud = run.get("cloud") or {}
                if cloud.get("cost_usd") is not None:
                    with self.lock:
                        self.spent[rid] = float(cloud["cost_usd"])
                phase = f" ({cloud.get('phase')})" if cloud else ""
                best = f" best mAP50-95 {run['best']['map50_95']:.3f}" if run.get("best") else ""
                line = f"{key.stem}: {run['status']}{phase} epoch {run.get('epoch')}/{run.get('epochs')}{best}"
                if line != last_line:
                    self.log(line); last_line = line
                if ended(run):
                    if run["status"] == "completed":
                        with self.lock:
                            self.finished.add(rid)
                    return run
                if self.stop.is_set():
                    raise KeyboardInterrupt
                if self.args.budget_hard_usd is not None and self.spent_usd() > self.args.budget_hard_usd:
                    self.log(f"hard budget of ${self.args.budget_hard_usd:.2f} spent (${self.spent_usd():.2f}): stopping")
                    self.stop.set(); raise KeyboardInterrupt
                self.stop.wait(self.args.poll_s)
        finally:
            with self.lock:
                if "status" in run and ended(run):
                    self.active.pop(rid, None)

    def evaluate(self, key: common.RunKey, run: dict, trained_on: str) -> dict:
        spec, data_dir = datasets.SPECS[key.dataset], self.data_dir(key.dataset)
        if (layout := datasets.verify_layout(spec, data_dir)) != trained_on:
            raise RuntimeError(f"{key.stem}: {data_dir} has layout {layout} now, the run trained on {trained_on}")
        model = self.api.get(f"/api/models/{run['model_id']}")
        trained_arch = model.get("arch_name") or model.get("arch")
        if trained_arch != key.model:
            raise RuntimeError(f"{key.stem}: the run trained a {trained_arch}, not {key.model}")
        out_dir = self.work / key.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        gt = json.loads((data_dir / "annotations" / f"instances_{spec.eval_split}.json").read_text())
        det_path = out_dir / f"detections-{spec.eval_split}.json"
        val, metrics = self.score_weights(self.model_file(model, key.stem, "best.folo"), data_dir, spec.eval_split, det_path, gt)
        metrics_last, last_id = None, f"m_{run['id'].removeprefix('run_')}-last"
        if run["model_id"] == last_id:
            metrics_last = metrics
        else:
            try:
                last_model = self.api.get(f"/api/models/{last_id}")
            except folo_api.ApiError as e:
                if e.status != 404:
                    raise
                last_model = None
            if last_model is not None:
                if (last_model.get("arch_name") or last_model.get("arch")) != key.model:
                    raise RuntimeError(f"{key.stem}: last checkpoint architecture differs from {key.model}")
                _, metrics_last = self.score_weights(self.model_file(last_model, key.stem, "last.folo"), data_dir,
                                                     spec.eval_split, out_dir / f"detections-last-{spec.eval_split}.json", gt)
        system, cloud, best = self.api.get("/api/system"), run.get("cloud"), run.get("best") or {}
        rec = common.result_record(
            key, epochs_planned=run["config"]["epochs"], epochs_run=run.get("epoch"), imgsz=run["config"]["imgsz"],
            batch=run["config"]["batch"], eval_split=spec.eval_split, metrics=metrics, metrics_last=metrics_last,
            weights={"name": self.args.weights, "sha256": self.base_model()["sha256"]} if common.from_weights(key.variant) else None,
            tool_reported={"map50_95": val["map50_95"], "map50": val["map50"], "source": "folo val of best.folo (FOLO's own metric)",
                           "best_epoch": best.get("epoch"), "train_best_map50_95": best.get("map50_95")},
            train_wall_s=wall_seconds(run), gpu=run.get("device"),
            versions={"folo_server": self.api.get("/api/health").get("version"),
                      "folo_cli": subprocess.run([self.args.folo, "--version"], capture_output=True, text=True).stdout.strip(),
                      "dataset_layout_sha256": layout, "resolved": run.get("resolved"),
                      "run_fingerprint": run_state.fingerprint(self.run_spec(key)),
                      **({"selection": self.run_spec(key)["selection"]} if key.variant == "holdout" else {})},
            compute=({"where": "cloud", "provider": cloud.get("provider"), "offer": cloud.get("offer"),
                      "cost_usd": cloud.get("cost_usd"), "max_hours": cloud.get("max_hours"), "val_device": val.get("device")}
                     if cloud else {"where": "local", "server_data_dir": system.get("data_dir"), "val_device": val.get("device")}),
        )
        rec["run_id"], rec["detections_file"] = run["id"], str(det_path)
        return rec

    def model_file(self, model: dict, stem: str, file_name: str) -> Path:
        weights = Path(model.get("path") or "")
        if not weights.is_file():
            weights = self.work / stem / file_name
            weights.parent.mkdir(parents=True, exist_ok=True)
            r = self.api.s.get(f"{self.api.base}/api/models/{model['id']}/weights", timeout=600)
            r.raise_for_status()
            weights.write_bytes(r.content)
        return weights

    def score_weights(self, weights: Path, data_dir: Path, split: str, det_path: Path, gt: dict) -> tuple[dict, dict]:
        val = common.run_folo_val(self.args.folo, weights, data_dir, split, det_path, self.args.val_device, ("--conf", "0.001", "--iou", "0.7"))
        return val, scorer.score(gt, json.loads(det_path.read_text()))

    def one(self, key: common.RunKey) -> str:
        if self.stop.is_set():
            return "skipped"
        spec = self.run_spec(key)
        fp = run_state.fingerprint(spec)
        name = run_state.run_name(key.stem, self.state.owner, fp)
        run = self.resume(key, name, fp, spec)
        for attempt in range(self.args.refused_retries + 1):
            if run is None:
                if (run := self.launch(key, name, fp, spec)) is None:
                    return "skipped: the budget would not cover it"
            else:
                self.register(run["id"], key.stem, name)
                self.state.set_run(key.stem, run["id"])
                self.log(f"{key.stem}: following {run['id']} ({run['status']})")
            run = self.follow(run, key, name)
            if run["status"] == "failed" and run.get("error_code") == "cloud_refused" and attempt < self.args.refused_retries:
                self.log(f"{key.stem}: refused ({run.get('error')}); trying again in {self.args.refused_wait_s:.0f} s")
                if self.stop.wait(self.args.refused_wait_s):
                    return "interrupted"
                run = None
                continue
            break
        if run["status"] != "completed" or not run.get("model_id"):
            msg = f"{run['status']} ({run.get('error_code')}: {run.get('error')})"
            self.log(f"{key.stem}: {msg}")
            return msg
        rec = self.evaluate(key, run, spec["dataset_layout_sha256"])
        common.write_json_atomic(key.result_path(self.results), rec)
        m, ml = rec["metrics"], rec["metrics_last"]
        last = f", last.folo AP {ml['ap']:.4f}" if ml else ""
        self.log(f"{key.stem}: AP {m['ap']:.4f} AP50 {m['ap50']:.4f}{last} (folo val {rec['tool_reported']['map50_95']:.4f})")
        return "completed"


_CLI_ARGS = (
    ("--server", {"required": True}), ("--token", {"default": None}), ("--data-root", {"required": True}),
    ("--work-dir", {"required": True}), ("--results", {"required": True}),
    ("--arch", {"help": "Architecture of the weights, defaults to the server's arch_name or folo-n for scratch-only runs"}),
    ("--weights", {"default": "folo-n"}), ("--device", {"default": None}), ("--datasets", {"default": ",".join(datasets.SPECS)}),
    ("--variants", {"default": "pretrained,scratch"}), ("--seeds", {"default": "0,1,2"}),
    ("--holdout-seed", {"type": int, "default": 0}), ("--holdout-fraction", {"type": float, "default": holdout.DEFAULT_FRACTION}),
    ("--scratch-seeds", {"default": "0"}), ("--epochs", {"type": int, "default": 100}),
    ("--imgsz", {"type": int, "default": 640}), ("--batch", {"type": int, "default": 16}),
    ("--compute", {"default": None}), ("--max-hours", {"type": float, "default": 0.5}), ("--disk-gb", {"type": int, "default": None}),
    ("--parallel", {"type": int, "default": 1}), ("--budget-usd", {"type": float, "default": None}),
    ("--budget-hard-usd", {"type": float, "default": None}), ("--run-cost-usd", {"type": float, "default": 0.15}),
    ("--refused-retries", {"type": int, "default": 40}), ("--refused-wait-s", {"type": float, "default": 60}),
    ("--create-attempts", {"type": int, "default": 5}), ("--reconcile-s", {"type": float, "default": 30}),
    ("--settle-s", {"type": float, "default": 180}), ("--stop-wait-s", {"type": float, "default": 600}),
    ("--folo", {"default": "folo"}), ("--val-device", {"default": "auto"}), ("--poll-s", {"type": float, "default": 10}),
)


def main(argv: list[str] | None = None) -> int:
    args = common.cli(_CLI_ARGS, "Fine-tune a FOLO detector through folo serve", argv)
    args.token = args.token or os.environ.get("FOLO_TOKEN")
    names, variants = [s.name for s in datasets.pick(args.datasets)], [v.strip() for v in args.variants.split(",") if v.strip()]
    if args.compute and args.device not in (None, "auto"):
        raise SystemExit("--device is for local runs; a cloud run trains on its pod's GPU (device auto)")
    if not args.compute and args.device is None:
        raise SystemExit("local runs need --device (cpu, gpu:<n> or auto); cloud runs need --compute")
    scorer.require()
    m = Matrix(args)
    try:
        arch = m.base_model()["arch_name"] if any(common.from_weights(v) for v in variants) else args.arch or "folo-n"
        keys = [
            common.RunKey("folo", arch, name, v, seed, holdout.split_label(args.holdout_seed, args.holdout_fraction) if v == "holdout" else "")
            for v in variants for seed in common.parse_seeds(args.scratch_seeds if v == "scratch" else args.seeds) for name in names
        ]
        return run_matrix(m, keys)
    finally:
        m.release()


def check_results(m: Matrix, keys: list[common.RunKey]) -> None:
    for key in keys:
        if not (path := key.result_path(m.results)).is_file():
            continue
        try:
            r = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            raise SystemExit(f"{path}: not a readable result file ({e}): remove it to run {key.stem} again") from None
        ap = (r.get("metrics") or {}).get("ap") if isinstance(r, dict) and isinstance(r.get("metrics"), dict) else None
        if not isinstance(r, dict) or r.get("version") != common.RESULT_VERSION or not (isinstance(ap, (int, float)) and not isinstance(ap, bool)):
            raise SystemExit(f"{path}: not a result file of this harness: remove it to run {key.stem} again")
        spec = m.run_spec(key)
        versions = r.get("versions") or {}
        if (not isinstance(versions, dict) or versions.get("run_fingerprint") != run_state.fingerprint(spec)
                or versions.get("selection") != spec.get("selection") or r.get("weights") != spec["weights"]):
            raise SystemExit(f"{path}: missing or mismatched run configuration. Use a fresh --results folder.")


def run_matrix(m: Matrix, keys: list[common.RunKey]) -> int:
    check_results(m, keys)
    todo = [k for k in keys if not k.result_path(m.results).is_file()]
    live = {r["id"] for r in m.api.get("/api/runs")["runs"] if r["status"] not in TERMINAL}
    todo.sort(key=lambda k: m.state.run_id(k.stem) not in live)
    for k in keys:
        if k not in todo:
            m.log(f"{k.stem}: done already, skipped")
    if not todo:
        return 0
    for sig in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    outcome, problems, futures, pool = {}, [], {}, ThreadPoolExecutor(max_workers=max(1, m.args.parallel))
    try:
        futures = {pool.submit(m.one, k): k for k in todo}
        pending = set(futures)
        while pending:
            done, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for f in done:
                k = futures[f]
                try:
                    outcome[k.stem] = f.result()
                except KeyboardInterrupt:
                    outcome[k.stem] = "interrupted"
                except Exception as e:
                    outcome[k.stem] = f"error: {e}"; m.log(f"{k.stem}: error: {e}")
            if m.stop.is_set():
                break
            m.maybe_reconcile()
    except KeyboardInterrupt:
        m.log("interrupted: stopping the active runs")
    finally:
        m.close(); pool.shutdown(wait=False, cancel_futures=True); m.settle(futures, m.args.settle_s)
        problems = m.clean_up()
        if live_inst := m.live_instances():
            m.log(f"live cloud instances on the server: {[(i['id'], i['name'], i['status']) for i in live_inst]}")
        if m.spent:
            m.log(f"cloud cost of the runs followed (estimate): ${m.spent_usd():.3f}")
    return finish(m, todo, outcome, problems)


def finish(m: Matrix, todo: list[common.RunKey], outcome: dict[str, str], problems: list[str]) -> int:
    for stem, o in sorted(outcome.items()):
        m.log(f"{stem}: {o}")
    if missing := {k.stem: outcome.get(k.stem, "not run") for k in todo if not k.result_path(m.results).is_file()}:
        m.log(f"FAILED: {len(missing)} of {len(todo)} runs have no result: " + "; ".join(f"{s}: {o}" for s, o in missing.items()))
    if problems:
        m.unconfirmed(problems)
    return 1 if missing or problems else 0


if __name__ == "__main__":
    sys.exit(main())
