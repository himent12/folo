"""A stand-in for the `folo` program that runs inside the test process, so a test takes milliseconds.

It "trains" by writing the records and files of a real run and "predicts" the ground truth with small, repeatable
mistakes. Tests set its behaviour through the FAKE dictionary:
  calls    list that gets the arguments of every call
  home     folder for downloaded weights
  version  what --version prints
  crash    stop training after this many epochs, as a killed process does
  stop     like crash, but end cleanly as `folo stop` does
  fail     dataset names whose training fails
  die      dataset names whose training ends without a word, as when the system runs out of memory
  blind    epochs come without a validation score
  salt     goes into the trained weights, so another value gives another checkpoint
  drop     leave out every n-th object
  shift    move every box by this share of its width
  extra    boxes with the image's last class added per image
  ap       function of the ground truth and the boxes that gives the COCO AP to report
  effective  settings that val reports instead of the ones it was given; None leaves one out
"""

from __future__ import annotations

import contextlib, io, json, sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

FAKE: dict = {}
OPTIONS = {
    "train": {"--amp": "boolean", "--optimizer": ("auto", "sgd", "adamw", "musgd"), "--recipe": ("standard", "frontier", "vit", "convnext"), "--lr0": "number", "--lrf": "number", "--cos-lr": "boolean", "--mosaic": "number", "--close-mosaic": "integer", "--set": "string"},
    "val": {"--preset": ("fast", "balanced", "accurate"), "--tta-hflip": "boolean", "--rect": "boolean", "--fit-area": "boolean", "--paired-imgsz": "integer", "--edge-table": "string"},
}


def say(record: dict) -> None:
    print(json.dumps(record), flush=True)


def fail(code: str, message: str) -> int:
    say({"error": {"code": code, "message": message}})
    print(f"error: {message}", file=sys.stderr)
    return 1


def parse(argv: list[str]) -> dict:
    out: dict = {}
    for i, a in enumerate(argv):
        if a.startswith("--"):
            follows = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else True
            name, eq, value = a[2:].partition("=")
            out.setdefault(name, value if eq else follows)
    return out


def train(a: dict) -> int:
    name = Path(a["data"]).name
    if name in FAKE.get("fail", []):
        return fail("out_of_memory", "not enough GPU memory")
    if name in FAKE.get("die", []):
        return 137
    if "resume" in a:
        last = Path(a["resume"])
        state = json.loads(last.read_text(encoding="utf-8"))
        if state["epoch"] >= state["epochs"]:
            return fail("run_not_resumable", "the run already completed")
        weights = last.parent
    else:
        weights = Path(a["project"]) / a["name"] / "weights"
        weights.mkdir(parents=True)
        state = {"epoch": 0, "epochs": int(a["epochs"])}
    say({"event": "status", "status": "running", "error": None, "epochs": state["epochs"]})
    first = state["epoch"] + 1
    for epoch in range(first, state["epochs"] + 1):
        state["epoch"] = epoch
        (weights / "last.folo").write_text(json.dumps(state), encoding="utf-8")
        (weights / "best.folo").write_text(json.dumps({"epoch": epoch, "from": a.get("weights") or a.get("model"), "salt": FAKE.get("salt")}), encoding="utf-8")
        say({"event": "epoch", "epoch": epoch, "val": None if FAKE.get("blind") else {"map50_95": epoch / 100}, "duration_s": 1.5})
        if epoch - first + 1 == FAKE.get("crash"):
            print('{"event":"epo', end="", flush=True)
            return 9
        if epoch - first + 1 == FAKE.get("stop"):
            break
    done = state["epoch"] == state["epochs"]
    say({"event": "done", "status": "completed" if done else "stopped", "run_dir": str(weights.parent), "epochs": state["epochs"], "epochs_completed": state["epoch"],
         "best": {"epoch": state["epoch"], "map50_95": state["epoch"] / 100}, "resolved": {"optimizer": "musgd"}})
    return 0


def predict(gt: dict, limit: int) -> list[dict]:
    drop, shift, extra = FAKE.get("drop", 0), FAKE.get("shift", 0.0), FAKE.get("extra", 0)
    out, per = [], {}
    for i, t in enumerate(gt["annotations"], 1):
        if drop and i % drop == 0:
            continue
        x, y, w, h = t["bbox"]
        per.setdefault(t["image_id"], []).append({"image_id": t["image_id"], "category_id": t["category_id"], "bbox": [x + shift * w, y, w, h], "score": round(0.9 - 0.0001 * i, 6)})
    for im in gt["images"]:
        rows = per.setdefault(im["id"], [])
        rows += [{"image_id": im["id"], "category_id": gt["categories"][-1]["id"], "bbox": [2.0 * n, 0, 1, 1], "score": 0.05} for n in range(extra)]
        out += rows[:limit]
    return out


def val(a: dict) -> int:
    gt = json.loads((Path(a["data"]) / a["split"] / "_annotations.coco.json").read_text(encoding="utf-8"))
    boxes = predict(gt, int(a["max-det"]))
    Path(a["save-json"]).write_text(json.dumps(boxes), encoding="utf-8")
    # As folo 0.1.0 reports them: a canvas fitted to the image counts as rectangular, and val has no single-label mode.
    effective = {"imgsz": int(a["imgsz"]), "preset": a.get("preset", "balanced"), "rect": "rect" in a or "fit-area" in a, "multi_label": True, "max_det": int(a["max-det"]), "conf": float(a["conf"]), **FAKE.get("effective", {})}
    say({"split": a["split"], "images": len(gt["images"]), "device": "cpu", "seconds": 0.0, "coco": {"ap": FAKE["ap"](gt, boxes), "missing_images": 0},
         "effective": {k: v for k, v in effective.items() if v is not None},
         "diagnostics": {"conf": 0.25, "tp_iou": 0.5, "bg_iou": 0.1, "images_diagnosed": len(gt["images"]), "failing_images": 0, "summary": {"tp": len(boxes), "fp": 0, "fn_count": 0}, "worst_images": []}})
    return 0


def main(argv: list[str]) -> int:
    FAKE.setdefault("calls", []).append(argv)
    if argv == ["--version"]:
        print(FAKE.get("version", "folo 0.0.0 (fake)")); return 0
    if argv[0] == "describe":
        say({"args": [{"long": k, "type": t if isinstance(t, str) else "enum", "possible_values": [] if isinstance(t, str) else [{"value": v} for v in t]} for k, t in OPTIONS[argv[1]].items()]}); return 0
    if argv[:2] == ["weights", "pull"]:
        path = Path(FAKE["home"]) / f"{argv[2]}.folo"
        path.write_text(argv[2], encoding="utf-8")
        say({"event": "done", "name": argv[2], "path": str(path)}); return 0
    return {"train": train, "val": val}[argv[0]](parse(argv[1:]))



def run_logged(command: list[str], out: Path, err: Path) -> int:
    """Takes the place of runners.run_logged."""
    with out.open("a", encoding="utf-8") as o, err.open("a", encoding="utf-8") as e, contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
        return main(command[1:])


def ask(_folo, *args: str) -> str:
    """Takes the place of variants.Folo._run."""
    with contextlib.redirect_stdout(io.StringIO()) as o:
        main(list(args))
    return o.getvalue().strip()
