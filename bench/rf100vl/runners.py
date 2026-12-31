"""Fine-tune FOLO variants on RF100-VL datasets, test each on its held-out split and explain the errors.

python bench/rf100vl/runners.py --data datasets/rf100-vl --out runs-bench/rf100vl --variants s,s-transfer --datasets probe12 --sweep

Every (variant, dataset) pair is a job with its own folder, `<out>/<variant>/<dataset>/`. Run the same command again
after an interruption: finished jobs are skipped and a half-trained one continues from its last epoch.
"""

from __future__ import annotations

import contextlib, ctypes, functools, gzip, hashlib, json, os, shutil, signal, subprocess, sys, time
from dataclasses import dataclass
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import acquire_file_lock, cli, read_json, release_file_lock, sha256_file, write_json_atomic  # noqa: E402
import scoring, suite as suites  # noqa: E402
from suite import Dataset, Suite  # noqa: E402
from variants import CONF, VARIANTS, Folo, Variant, choose, load_variants  # noqa: E402

RESULT_FORMAT = 1
# FOLO's own COCO AP and this scorer read the same boxes, so they may differ only by rounding.
AP_TOLERANCE = 1e-4


class JobFailed(Exception):
    """One job cannot finish. The others still run."""


class Interrupted(Exception):
    """Training was stopped from outside and can continue later."""


def fingerprint(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def shard(datasets: list[Dataset], index: int, count: int) -> list[Dataset]:
    """Part `index` of `count` with about the same number of training images in each. Parts never overlap."""
    if not 0 <= index < count:
        raise SystemExit(f"--shard must be I/N with 0 <= I < N, got {index}/{count}")
    load, parts = [0] * count, [[] for _ in range(count)]
    for d in sorted(datasets, key=lambda d: (-cost(d), d.name)):
        i = load.index(min(load))
        load[i] += cost(d)
        parts[i].append(d)
    return sorted(parts[index], key=lambda d: d.name)


def cost(d: Dataset) -> int:
    """Images per epoch: every training image, and the validation images, which only need a forward pass."""
    return d.images[0] + d.images[1] // 3


@dataclass(frozen=True)
class Options:
    data: Path
    out: Path
    device: str = "auto"
    workers: int | None = None
    cache: str = "none"
    keep_last: bool = False
    redo: bool = False


def json_lines(path: Path) -> list[dict]:
    """The JSON records of a log. A line cut off by a crash is skipped."""
    out = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            with contextlib.suppress(ValueError):
                if isinstance(row := json.loads(line), dict):
                    out.append(row)
    return out


def _tail(path: Path, start: int = 0, lines: int = 6) -> str:
    """The end of what was written to a log after byte `start`."""
    return " | ".join(path.read_bytes()[start:].decode("utf-8", "replace").strip().splitlines()[-lines:])[-1200:] if path.is_file() else ""


def run_logged(command: list[str], out: Path, err: Path) -> int:
    """Run `command` and append its output to files. An interrupted folo gets time to write its checkpoint."""
    # folo stops cleanly at the first interrupt and aborts at the second. In its own session on Unix it gets only the
    # one sent below; on Windows Ctrl+C reaches it through the shared console.
    with out.open("ab") as o, err.open("ab") as e, subprocess.Popen(command, stdout=o, stderr=e, stdin=subprocess.DEVNULL, start_new_session=os.name != "nt") as child:
        try:
            return child.wait()
        except BaseException:
            with contextlib.suppress(Exception):
                if os.name != "nt":
                    child.send_signal(signal.SIGINT)
                child.wait(120)
            if child.poll() is None:
                child.kill()
            raise


class Job:
    """One variant on one dataset."""

    def __init__(self, folo: Folo, suite: Suite, variants: dict[str, Variant], variant: Variant, dataset: Dataset, options: Options):
        self.folo, self.suite, self.variants, self.variant, self.dataset, self.options = folo, suite, variants, variant, dataset, options
        self.home = options.out / variant.name / dataset.name
        self.state_file, self.result_file, self.boxes_file = self.home / "job.json", self.home / "result.json", self.home / "predictions.json.gz"

    @property
    def label(self) -> str:
        return f"{self.variant.name}/{self.dataset.name}"

    @functools.cached_property
    def source(self) -> Job:
        """The job that trains this job's checkpoint."""
        return Job(self.folo, self.suite, self.variants, self.variants[self.variant.source], self.dataset, self.options) if self.variant.source else self

    def train_identity(self) -> dict:
        """Everything that decides the trained weights, except the folo build, which every result records."""
        v = self.source.variant
        start = {"weights_sha256": self.folo.weights(v.weights)[1]} if v.weights else {"model": v.model}
        return {"dataset": self.dataset.name, "sha256": self.dataset.sha256, **start, "epochs": v.epochs, "imgsz": v.imgsz, "batch": v.batch, "seed": v.seed, "args": list(v.train)}

    def identity(self) -> dict:
        v = self.variant
        return {"train": self.train_identity(), "test": {"split": "test", "conf": CONF, "imgsz": v.imgsz, "max_det": v.max_det, "args": list(v.val)}}

    def labels(self) -> dict[str, str] | None:
        """Hashes of the local labels that training reads, or None when the dataset is not here. The manifest only has
        the hash of the test labels, so the first training records these."""
        paths = {split: self.dataset.truth(self.options.data, split) for split in ("train", "valid")}
        return {split: sha256_file(p) for split, p in paths.items()} if all(p.is_file() for p in paths.values()) else None

    def result(self) -> dict | None:
        """The finished result, or None. A result made with other settings or labels is refused, not mixed in."""
        if not self.result_file.is_file():
            return None
        found = read_json(self.result_file)
        if found.get("format") != RESULT_FORMAT or found["fingerprint"] != fingerprint(self.identity()):
            other = "was made with other settings"
        elif (labels := self.labels()) and labels != found["training"]["labels"]:
            other = "was made with other labels"
        elif self.source is self and self.replaced():
            other = "belongs to another best.folo than the one that is there now"
        else:
            # Training the source again gives other weights even with the same settings. Test those instead.
            return found if self.source is self or self.source.trained_last() in (None, found["training"]["best_sha256"]) else None
        if self.options.redo:
            return None
        raise JobFailed(f"{self.result_file} {other}; use another --out, or --redo to replace it")

    def state(self) -> dict:
        return read_json(self.state_file) if self.state_file.is_file() else {}

    def trained_last(self) -> str | None:
        """The hash of the checkpoint this job trained last, empty while it trains, None if that is not known here."""
        if "best_sha256" in (state := self.state()):
            return state["best_sha256"]
        return read_json(self.result_file)["training"]["best_sha256"] if self.result_file.is_file() else None

    def replaced(self) -> bool:
        """Whether best.folo is here but is not the file that this job trained."""
        mine, best = self.state().get("best_sha256"), self.checkpoint("best")
        return bool(mine and best and sha256_file(best) != mine)

    def _state(self, **changes) -> dict:
        state = {**self.state(), **changes, "updated": int(time.time())}
        write_json_atomic(self.state_file, state, indent=1)
        return state

    # Training

    def checkpoint(self, name: str) -> Path | None:
        found = sorted((self.home / "train").glob(f"*/weights/{name}.folo"), key=lambda p: p.stat().st_mtime)
        return found[-1] if found else None

    def earlier(self) -> dict:
        """The state of an earlier training that this one can build on, empty if there is none."""
        state, other = self.state(), None
        if state.get("train_fingerprint") not in (None, fingerprint(self.train_identity())):
            other = "was trained with other settings"
        elif state.get("labels") and (labels := self.labels()) and labels != state["labels"]:
            other = "was trained on other labels"
        elif self.replaced():
            other = "has another best.folo than the one it trained"
        if other is None:
            return state
        if self.options.redo:
            return {}
        raise JobFailed(f"{self.home} {other}; use another --out, or --redo to replace it")

    def trained(self) -> dict | None:
        """FOLO's summary of the finished training, if its checkpoint is still here and nothing has changed."""
        # The log is the source of truth: it also covers a runner that was killed right after training.
        done = next((r for r in reversed(json_lines(self.home / "train.jsonl")) if r.get("event") == "done"), None)
        return done if self.earlier() and done and done.get("status") == "completed" and self.checkpoint("best") else None

    def train_command(self, last: Path | None) -> list[str]:
        v, o = self.variant, self.options
        how = ["--device", o.device, "--cache", o.cache, *(["--workers", str(o.workers)] if o.workers is not None else []), "--json", "--json-events", "epoch"]
        data = ["--data", str(self.dataset.folder(o.data)), "--format", "coco"]
        if last:
            return [self.folo.exe, "train", "--resume", str(last), *data, *how]
        start = ["--weights", self.folo.weights(v.weights)[0]] if v.weights else ["--model", v.model]
        return [self.folo.exe, "train", *start, *data, "--epochs", str(v.epochs), "--imgsz", str(v.imgsz), "--batch", str(v.batch), "--seed", str(v.seed), *v.train,
                "--project", str(self.home / "train"), "--name", "run", *how]

    def train(self) -> dict:
        if done := self.trained():
            return done if self.state().get("best_sha256") else self._trained(done)
        mine, log, err = fingerprint(self.train_identity()), self.home / "train.jsonl", self.home / "train.log"
        state = self.earlier()
        # FOLO refuses to resume a finished run. If the best.folo of one was deleted, a last.folo that --keep-last left is of no use.
        lost = state.get("best_sha256") and not self.checkpoint("best")
        last = self.checkpoint("last") if state.get("train_fingerprint") == mine and not lost else None
        if last is None:
            for stale in (self.home / "train", self.home / "val", log, err):
                shutil.rmtree(stale) if stale.is_dir() else stale.unlink(missing_ok=True)
        # Two entries here mean that a later build continued the run.
        builds = list(dict.fromkeys([*(state.get("folo", []) if last else []), self.folo.version()]))
        self._state(status="training", train_fingerprint=mine, labels=self.labels(), folo=builds, error=None, best_sha256="")
        if log.is_file() and not log.read_bytes().endswith(b"\n"):
            with log.open("ab") as f:
                f.write(b"\n")  # a crash cut the last line; the next record must not join it
        # The logs also hold earlier attempts. Only what this one adds says how it ended.
        before, noise = len(json_lines(log)), err.stat().st_size if err.is_file() else 0
        code = run_logged(self.train_command(last), log, err)
        if done := self.trained():
            return self._trained(done)
        records = json_lines(log)
        final = records[-1] if len(records) > before else {}
        if final.get("status") == "stopped":
            raise Interrupted(f"{self.label}: training was stopped")
        why = final.get("error") or {}
        if last and why.get("code") == "run_not_resumable" and self.checkpoint("best"):
            # The last process died after its final epoch and before its summary. Write the summary it owed.
            epochs = [r for r in records if r.get("event") == "epoch"]
            measured = [r for r in epochs if (r.get("val") or {}).get("map50_95") is not None]
            best = max(measured, key=lambda r: r["val"]["map50_95"], default=None)
            done = {"event": "done", "status": "completed", "recovered": True, "epochs_completed": epochs[-1]["epoch"] if epochs else None,
                    "best": best and {"epoch": best["epoch"], "map50_95": best["val"]["map50_95"]}}
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(done) + "\n")
            return self._trained(done)
        if final.get("status") == "completed" or why.get("code") == "run_not_resumable":
            # FOLO writes no best.folo when no validation score was a number. Training again by itself could repeat that forever.
            raise JobFailed(f"the training is complete but has no best.folo; delete {self.home / 'train'} to train it again")
        raise JobFailed(f"folo train ended with exit code {code}: {why.get('message') or _tail(err, noise)}")

    def _trained(self, done: dict) -> dict:
        self._state(status="trained", best_sha256=sha256_file(self.checkpoint("best")))
        return done

    # Testing

    def test_command(self, best: Path, predictions: Path) -> list[str]:
        v, o = self.variant, self.options
        return [self.folo.exe, "val", "--model", str(best), "--data", str(self.dataset.folder(o.data)), "--split", "test", "--conf", str(CONF), "--max-det", str(v.max_det), "--imgsz", str(v.imgsz),
                "--device", o.device, *(["--workers", str(o.workers)] if o.workers is not None else []), *v.val, "--coco", "--save-json", str(predictions), "--diagnostics", "--worst", "20", "--json"]

    def test_settings(self) -> dict:
        """What `folo val` must report for test_command(). An option that the variant leaves out has folo's default:
        the balanced preset and a square canvas. `val` has no option to keep only the best class of an anchor."""
        v, preset = self.variant, "balanced"
        for i, arg in enumerate(v.val):
            flag, _, value = arg.partition("=")
            if flag == "--preset":
                preset = value or v.val[i + 1]
        return {"imgsz": v.imgsz, "preset": preset, "rect": "--rect" in v.val or "--fit-area" in v.val, "multi_label": True, "max_det": v.max_det, "conf": CONF}

    def test(self, training: dict) -> dict:
        """Run the held-out split once and score the saved boxes."""
        source = self.source.state()
        best, work = self.source.checkpoint("best"), self.home / "val"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        predictions, packed = work / "predictions.json", work / self.boxes_file.name
        self._state(status="testing", error=None)
        code = run_logged(self.test_command(best, predictions), work / "val.jsonl", work / "val.log")
        report = next(iter(json_lines(work / "val.jsonl")[-1:]), {})
        if code or "effective" not in report:
            raise JobFailed(f"folo val ended with exit code {code}: {(report.get('error') or {}).get('message') or _tail(work / 'val.log')}")
        # trained() compared the checkpoint with its recorded hash before the test. Another runner may have replaced it since.
        if sha256_file(best) != source["best_sha256"]:
            raise JobFailed(f"{best} changed while it was tested")
        effective, settings = report["effective"], self.test_settings()
        used = {**effective, "split": report["split"], "images": report["images"], "missing images": report["coco"]["missing_images"]}
        # folo keeps the confidence as a 32-bit number and may print it with more digits.
        if isinstance(conf := used.get("conf"), float) and ctypes.c_float(conf).value == ctypes.c_float(CONF).value:
            used["conf"] = CONF
        want = {**settings, "split": "test", "images": self.dataset.images[2], "missing images": 0}
        if wrong := [k for k in want if used.get(k) != want[k]]:
            why = f"folo val reports {'; '.join(f'{k} {used.get(k)}, not {want[k]}' for k in wrong)}. "
            if settings.keys() & wrong:
                why += "This build does not test as the variant asks: use another one with --folo. The checkpoint is kept. "
            raise JobFailed(f"{why}The report is in {work / 'val.jsonl'}")
        epochs = {r["epoch"]: r.get("duration_s", 0.0) for r in json_lines(self.source.home / "train.jsonl") if r.get("event") == "epoch"}
        with predictions.open("rb") as src, gzip.GzipFile(packed, "wb", 6, mtime=0) as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        diagnostics = report.get("diagnostics") or {}
        result = self._score(packed, {
            "folo": {"train": source["folo"], "test": self.folo.version()},
            "training": {**{k: training.get(k) for k in ("best", "epochs_completed", "resolved")}, "seconds": round(sum(epochs.values()), 1), "labels": source["labels"], "best_sha256": source["best_sha256"]},
            "test": {"effective": effective, "seconds": report.get("seconds"), "device": report.get("device"), "folo_coco_ap": report["coco"]["ap"],
                     "diagnostics": {k: diagnostics[k] for k in ("conf", "tp_iou", "bg_iou", "images_diagnosed", "failing_images", "summary") if k in diagnostics}},
        })
        # The result comes last: whoever sees it also sees its boxes.
        os.replace(packed, self.boxes_file)
        write_json_atomic(self.result_file, result, indent=1)
        shutil.rmtree(work)
        return result

    def _score(self, packed: Path, facts: dict) -> dict:
        path = self.dataset.truth(self.options.data)
        truth = path.read_bytes()
        if (digest := hashlib.sha256(truth).hexdigest()) != self.dataset.truth_sha256:
            raise JobFailed(f"{path} has sha256 {digest}, the manifest has {self.dataset.truth_sha256}")
        with gzip.open(packed, "rt", encoding="utf-8") as f:
            boxes = json.load(f)
        scores = scoring.score(json.loads(truth), boxes, imgsz=self.variant.imgsz)
        # Written so that a value that is not a number fails too.
        if not abs(scores["coco100"]["ap"] - (theirs := facts["test"]["folo_coco_ap"])) <= AP_TOLERANCE:
            raise JobFailed(f"pycocotools gives AP {scores['coco100']['ap']:.6f} at 100 boxes, folo val --coco {theirs:.6f}")
        identity = self.identity()
        return {"format": RESULT_FORMAT, "variant": self.variant.name, "from": self.variant.source, "about": self.variant.about, "dataset": self.dataset.name, "domain": self.dataset.domain,
                "fingerprint": fingerprint(identity), "identity": identity, **facts, **scores}

    def rescore(self) -> dict:
        """Score the saved boxes again after a change to the scorer."""
        with self._locked():
            if (old := self.result()) is None or not self.boxes_file.is_file():
                raise JobFailed("there is no result to score again")
            result = self._score(self.boxes_file, {k: old[k] for k in ("folo", "training", "test")})
            write_json_atomic(self.result_file, result, indent=1)
            return result

    @contextlib.contextmanager
    def _locked(self):
        self.home.mkdir(parents=True, exist_ok=True)
        with (self.home / ".lock").open("a+b") as lock:
            try:
                acquire_file_lock(lock)
            except BlockingIOError as e:
                raise JobFailed("another runner is working on it") from e
            except OSError:
                pass  # some network drives have no locks; there, give each runner its own --shard
            try:
                yield
            finally:
                release_file_lock(lock)

    def run(self) -> dict:
        with self._locked():
            try:
                if done := self.result():
                    return done
                # The old numbers are void from here on. If the new test fails, they must not stay beside new boxes.
                self.result_file.unlink(missing_ok=True)
                self.boxes_file.unlink(missing_ok=True)
                training = self.train() if self.source is self else self.source.trained()
                if training is None or not self.source.trained_last():
                    lost = self.source.result_file.is_file() and not self.source.checkpoint("best")
                    raise JobFailed(f"{self.source.label} has a result but no best.folo here; delete its result.json to train it again" if lost else f"{self.source.label} is not trained yet")
                result = self.test(training)
                self._state(status="done")
                # FOLO refuses to resume a finished run, so its optimizer state is of no more use.
                if not self.options.keep_last and (last := self.checkpoint("last")):
                    last.unlink()
                return result
            except Interrupted:
                raise
            except Exception as e:  # whatever went wrong here, the other jobs of a long sweep must still run
                why = _reason(e)
                self._state(status="failed", error=why)
                raise JobFailed(why) from e


def _reason(e: BaseException) -> str:
    return str(e) if isinstance(e, (JobFailed, SystemExit)) else f"{type(e).__name__}: {e}"


def run_all(jobs: list[Job], suite: Suite, *, fetch: bool, evict: bool, say=print) -> int:
    """Run `jobs`, which are grouped by dataset. Returns how many failed."""
    failed = []
    for n, job in enumerate(jobs, 1):
        prefix, d = f"[{n}/{len(jobs)}] {job.label}", job.dataset
        try:
            if (result := job.result()) is None:
                if fetch:
                    suites.fetch(suite, d, job.options.data)
                elif bad := suites.problems(d, job.options.data):  # fetch() checks too
                    raise JobFailed(f"{'; '.join(bad)} (--fetch downloads datasets)")
                say(f"{prefix}: running")
                result = job.run()
            say(f"{prefix}: AP {result['metrics']['ap'] * 100:.1f}, AP50 {result['metrics']['ap50'] * 100:.1f}")
        except Interrupted:
            raise
        except (Exception, SystemExit) as e:  # a full disk or a damaged file costs one job, not the sweep
            failed.append(job.label)
            say(f"{prefix}: FAILED: {_reason(e)}")
        if evict and (n == len(jobs) or jobs[n].dataset != d) and not any(f.endswith(f"/{d.name}") for f in failed):
            try:
                why = "" if suites.evict(suite, d, job.options.data) else "it is not an unchanged copy from --fetch"
            except (OSError, ValueError) as e:
                why = _reason(e)
            if why and d.folder(job.options.data).exists():
                say(f"{d.name}: the dataset stays on disk: {why}")
    if failed:
        say(f"{len(failed)} of {len(jobs)} jobs failed: {', '.join(failed)}. Run the same command again to retry them.")
    return len(failed)


def _terminated(*_):
    raise KeyboardInterrupt


def parse_shard(text: str) -> tuple[int, int]:
    try:
        index, count = map(int, text.split("/"))
    except ValueError:
        raise SystemExit(f"--shard must be I/N, for example 0/4, got {text!r}") from None
    return index, count


def main(argv: list[str] | None = None) -> int:
    args = cli([
        ("--data", {"type": Path, "required": True, "help": "folder with one folder per dataset"}),
        ("--out", {"type": Path, "default": Path("runs-bench/rf100vl"), "help": "results, checkpoints and logs [%(default)s]"}),
        ("--variants", {"required": True, "help": "comma list of names from --variants-file"}),
        ("--variants-file", {"type": Path, "default": VARIANTS}),
        ("--datasets", {"default": "probe12", "help": "probe12, full100, domain:NAME, names, or a comma list; ! before a part removes it [%(default)s]"}),
        ("--shard", {"default": "0/1", "help": "run part I of N, for example 0/4"}),
        ("--folo", {"default": "folo", "help": "the folo program"}),
        ("--weights-dir", {"type": Path, "help": "folder with the .folo files that variants name"}),
        ("--device", {"default": "auto"}), ("--workers", {"type": int}),
        ("--cache", {"default": "none", "choices": ("none", "ram"), "help": "keep decoded images in memory"}),
        ("--fetch", {"action": "store_true", "help": "download missing datasets"}),
        ("--evict", {"action": "store_true", "help": "delete a downloaded dataset once its jobs are done"}),
        ("--sweep", {"action": "store_true", "help": "allow more than one training run; this keeps the GPU busy for hours"}),
        ("--keep-last", {"action": "store_true", "help": "keep last.folo of finished runs"}),
        ("--redo", {"action": "store_true", "help": "replace results that were made with other settings"}),
        ("--rescore", {"action": "store_true", "help": "only score the saved boxes again, without a GPU"}),
        ("--dry-run", {"action": "store_true", "help": "print what would run"}),
    ], __doc__, argv, raw=True)
    if not args.dry_run:
        scoring.require()
    suite, table = suites.load_suite(), load_variants(args.variants_file)
    chosen, datasets = choose(table, args.variants), shard(suite.select(args.datasets), *parse_shard(args.shard))
    folo = Folo(args.folo, args.weights_dir)
    options = Options(args.data, args.out, args.device, args.workers, args.cache, args.keep_last, args.redo)
    if unknown := {v.name: bad for v in chosen if (bad := folo.check(v))}:
        raise SystemExit(f"{folo.version()} cannot run these variants:\n" + "\n".join(f"  {name}: {'; '.join(bad)}" for name, bad in unknown.items()))
    jobs = [Job(folo, suite, table, v, d, options) for d in datasets for v in chosen]
    if args.rescore:
        try:
            for job in (j for j in jobs if j.result_file.is_file()):
                print(f"{job.label}: AP {job.rescore()['metrics']['ap'] * 100:.1f}", flush=True)
        except (JobFailed, OSError, ValueError) as e:
            raise SystemExit(f"{job.label}: {_reason(e)}") from e
        return 0
    to_train = []
    for job in jobs:
        with contextlib.suppress(Exception):  # the run below reports it for that job
            if not job.variant.source and job.result() is None and job.trained() is None:
                to_train.append(job)
    images = sum(cost(j.dataset) * j.variant.epochs for j in to_train)
    print(f"{len(jobs)} jobs on {len(datasets)} datasets; {len(to_train)} need training ({images / 1e6:.2f} million images)", flush=True)
    if args.dry_run:
        for job in to_train:
            print(subprocess.list2cmdline(job.train_command(None)))
        return 0
    if len(to_train) > 1 and not args.sweep:
        raise SystemExit("This trains more than one model, which keeps the GPU busy for hours. Add --sweep to start it, or rent a GPU with cloud_run.py.")
    # A cloud machine is shut down with SIGTERM. Treat it like Ctrl+C, so that folo writes its checkpoint.
    signal.signal(signal.SIGTERM, _terminated)
    try:
        return 1 if run_all(jobs, suite, fetch=args.fetch, evict=args.evict, say=lambda line: print(line, flush=True)) else 0
    except (KeyboardInterrupt, Interrupted) as e:
        print(f"{e or 'interrupted'}. Run the same command again to continue.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
