"""Fake FOLO server and test base class for run_folo.py tests (test_run_folo*.py, test_holdout.py)."""

from __future__ import annotations

import json, sys, threading, time
from pathlib import Path
from types import SimpleNamespace

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _test_support import TempDirCase  # noqa: E402
import common, datasets, run_folo, run_state  # noqa: E402
from folo_api import ApiError, TransportError  # noqa: E402

KEY, OTHER, LAYOUT = common.RunKey("folo", "folo-n", "bccd", "scratch", 0), common.RunKey("folo", "folo-n", "signature", "scratch", 0), "ab" * 32


def toy_spec(classes=("thing",), eval_split="val", sha256="0" * 64, layout_sha256="") -> datasets.Spec:
    return datasets.Spec("toy", "Toy", "test", "https://example.invalid/toy.zip", sha256, "MIT", "", "",
                         "yolo_zip", classes, eval_split, layout_sha256)


def make_toy_src(root: Path, splits=(("train", 2), ("val", 1))) -> None:
    from PIL import Image
    for split, n in splits:
        (root / "images" / split).mkdir(parents=True); (root / "labels" / split).mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (40, 20), (i * 50, 0, 0)).save(root / "images" / split / f"{i:04d}.jpg")
            if i == 0:
                (root / "labels" / split / f"{i:04d}.txt").write_text("0 0.5 0.5 0.5 0.5\n0 0.5 0.5 0.5 0.5\n")


def make_toy_layout(root: Path, spec: datasets.Spec, train: int = 5, test_box=(0, 0.25, 0.25, 0.5, 0.5)) -> None:
    """Create a laid-out toy dataset with train/val/test splits, data.yaml, and COCO test GT."""
    from PIL import Image
    for split, names in (("train", [f"{i:03d}.jpg" for i in range(train)]), ("val", ["v00.jpg"]), ("test", ["t00.jpg"])):
        (root / "images" / split).mkdir(parents=True); (root / "labels" / split).mkdir(parents=True)
        for i, name in enumerate(names):
            Image.new("RGB", (40, 20), (i * 40, 0, 0)).save(root / "images" / split / name)
            if not (split == "train" and i == 1):
                row = test_box if split == "test" else (0, 0.5, 0.5, 0.5, 0.5)
                (root / "labels" / split / (name[:-4] + ".txt")).write_text(" ".join(str(v) for v in row) + "\n")
    (root / "data.yaml").write_text(datasets.data_yaml(list(spec.classes), ["train", "val", "test"]))
    (root / "annotations").mkdir()
    (root / "annotations" / "instances_test.json").write_text(json.dumps(datasets.coco_ground_truth([("t00.jpg", 40, 20, [test_box])], list(spec.classes))))


class FakeServer:
    """In-memory mock of run_folo.py's run and cloud endpoints with configurable failure injection."""

    def __init__(self):
        self.lock, self.runs, self.instances, self.pending = threading.Lock(), [], [], []
        self.posts = self.lose = self.late = self.fail_create_5xx = 0
        self.late_commits_on_post, self.create_gate, self.list_fails, self.create_delay_s = True, None, False, 0.0
        self.fail_stop, self.fail_get, self.stops, self.deleted = {}, set(), [], []

    def add_run(self, name, status="running", cloud=True, cost=None):
        with self.lock:
            rid = f"run_{len(self.runs) + 1}"
            run = {"id": rid, "name": name, "status": status, "config": {}, "epoch": 0, "epochs": 1}
            if cloud:
                run["cloud"] = {"phase": "training" if status not in run_folo.TERMINAL else "released",
                                **({"cost_usd": cost} if cost is not None else {})}
                self.instances.append({"id": f"ci_{rid}", "name": f"pod-{rid}", "run_id": rid, "status": "running"})
            self.runs.append(run)
            return run

    def commit_late(self, cost=None) -> list[dict]:
        with self.lock:
            pending, self.pending = self.pending, []
        return [self.add_run(b["name"], cost=cost) for b in pending]

    def run(self, rid): return next(r for r in self.runs if r["id"] == rid)
    def live(self, name) -> list[dict]: return [r for r in self.runs if r["name"] == name and not run_folo.ended(r)]

    def call(self, method, path, body=None, ok=(200, 201, 204), retries=5):
        if method == "POST" and path == "/api/runs":
            if self.late_commits_on_post:
                self.commit_late()
            if self.create_gate is not None:
                self.create_gate.wait(10)
            time.sleep(self.create_delay_s)
            with self.lock:
                self.posts += 1
                if self.fail_create_5xx:
                    self.fail_create_5xx -= 1; raise ApiError(502, "bad gateway")
                if self.late:
                    self.late -= 1; self.pending.append(body); raise TransportError("POST /api/runs: no answer: read timed out")
                lose = self.lose > 0; self.lose -= lose
            run = self.add_run(body["name"])
            if lose:
                raise TransportError("POST /api/runs: no answer: read timed out")
            return dict(run)
        if method == "POST" and path == "/api/datasets":
            return {"id": f"ds_{body['name']}", "classes": ["RBC", "WBC", "Platelets"] if "bccd" in body["name"] else ["signature"]}
        if method == "POST" and path.endswith("/stop"):
            rid = path.split("/")[3]
            with self.lock:
                if left := self.fail_stop.get(rid, 0):
                    self.fail_stop[rid] = left - 1 if left > 0 else left
                    raise TransportError(f"POST {path}: no answer: connection refused")
                run = self.run(rid)
                if run["status"] in run_folo.TERMINAL:
                    raise ApiError(409, '{"error":{"code":"run_not_active"}}')
                self.stops.append(rid); run["status"] = "stopped"
                if "cloud" in run:
                    run["cloud"]["phase"] = "released"
                return dict(run)
        if method == "GET" and path == "/api/runs":
            if self.list_fails:
                raise TransportError("GET /api/runs: no answer")
            with self.lock:
                return {"runs": [dict(r) for r in reversed(self.runs)]}
        if method == "GET" and path.startswith("/api/runs/"):
            if (rid := path.split("/")[3]) in self.fail_get:
                raise TransportError(f"GET {path}: no answer")
            return dict(self.run(rid))
        if method == "GET" and path == "/api/cloud/instances":
            return {"instances": [dict(i) for i in self.instances]}
        if method == "DELETE" and path.startswith("/api/cloud/instances/"):
            iid = path.rsplit("/", 1)[1]
            inst = next(i for i in self.instances if i["id"] == iid)
            inst["status"] = "terminated"; self.deleted.append(iid)
            return dict(inst)
        if method == "GET" and path == "/api/system":
            return {"data_dir": "D:/fake-data"}
        raise AssertionError(f"unexpected {method} {path}")

    def get(self, path): return self.call("GET", path)
    def post(self, path, body=None): return self.call("POST", path, body)


def args(work: Path, **over) -> SimpleNamespace:
    return SimpleNamespace(**{
        "server": "http://fake", "token": None, "results": str(work / "results"), "work_dir": str(work), "data_root": str(work / "data"),
        "compute": "cc_1:NVIDIA A40@secure", "max_hours": 0.5, "disk_gb": None, "arch": "folo-n", "weights": "folo-n",
        "device": None, "epochs": 100, "imgsz": 640, "batch": 16, "budget_usd": None, "budget_hard_usd": None, "run_cost_usd": 0.15,
        "refused_retries": 0, "refused_wait_s": 0, "poll_s": 0, "create_attempts": 3, "folo": "folo", "val_device": "cpu", "parallel": 1,
        "reconcile_s": 30, "settle_s": 5, "stop_wait_s": 1, **over,
    })


def identity(m: run_folo.Matrix, key=KEY):
    spec = m.run_spec(key)
    fp = run_state.fingerprint(spec)
    return run_state.run_name(key.stem, m.state.owner, fp), fp, spec


class Case(TempDirCase):
    prefix = "folo-ft-"

    def setUp(self):
        super().setUp()
        self.server = FakeServer()

    def matrix(self, work: Path | str = "a", server: FakeServer | None = None, **over) -> run_folo.Matrix:
        m = run_folo.Matrix(args(self.root / work, **over), api=server or self.server)
        self.addCleanup(m.release)
        m.layouts, m.pause, m.logged = {"bccd": LAYOUT, "signature": LAYOUT}, lambda s: None, []
        m.log = m.logged.append
        return m
