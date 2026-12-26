"""Shared bookkeeping for the fine-tuning harness: run keys, atomic JSON, summaries, and file/val helpers."""

from __future__ import annotations

import argparse, contextlib, json, os, shutil, statistics, subprocess, tempfile, time
from dataclasses import dataclass
from pathlib import Path

TOOLS, VARIANTS, RESULT_VERSION = ("folo", "ultralytics"), ("pretrained", "scratch", "holdout"), 1


def cli(spec, desc: str | None = None, argv: list[str] | None = None, *, raw: bool = False):
    """Build an ArgumentParser from `spec` and parse `argv` (standalone pod safe)."""
    kw = {"formatter_class": argparse.RawDescriptionHelpFormatter} if raw else {}
    ap = argparse.ArgumentParser(description=desc, **kw)
    for item in spec:
        flags, opt = (item, {}) if isinstance(item, str) else item
        ap.add_argument(*(flags if isinstance(flags, tuple) else (flags,)), **opt)
    return ap.parse_args(argv)


def link_or_copy(src: str | Path, dst: str | Path, *, copy_meta: bool = False) -> None:
    """Hardlink `src` to `dst`, falling back to copying if hardlinking fails."""
    dst_p = Path(dst)
    if dst_p.exists() or dst_p.is_symlink():
        return
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst_p)
    except OSError:
        (shutil.copy2 if copy_meta else shutil.copyfile)(src, dst_p)


@dataclass(frozen=True)
class RunKey:
    tool: str; model: str; dataset: str; variant: str; seed: int; split: str = ""

    def __post_init__(self):
        if self.tool not in TOOLS:
            raise ValueError(f"tool {self.tool!r} is not one of {TOOLS}")
        if self.variant not in VARIANTS:
            raise ValueError(f"variant {self.variant!r} is not one of {VARIANTS}")
        if (self.variant == "holdout") != bool(self.split):
            raise ValueError(f"variant {self.variant!r} with split {self.split!r}: a split is the holdout variant's")
        if (self.tool == "folo") != self.model.startswith(("folo-", "folo2-")) or not self.model:
            raise ValueError(f"model {self.model!r} does not belong to tool {self.tool!r}")

    @property
    def stem(self) -> str:
        return f"{self.model}-{self.dataset}-{self.variant}{f'-{self.split}' if self.split else ''}-s{self.seed}"

    def result_path(self, results_dir: Path) -> Path:
        return Path(results_dir) / f"{self.stem}.json"


def from_weights(variant: str) -> bool: return variant != "scratch"
def size_of(model: str) -> str: return model[-1] if model and model[-1] in "nsmlx" else model


def parse_seeds(text: str) -> list[int]:
    seeds: set[int] = set()
    for part in (p.strip() for p in text.split(",") if p.strip()):
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            if b < a:
                raise ValueError(f"bad seed range {part!r}")
            seeds.update(range(a, b + 1))
        else:
            seeds.add(int(part))
    if not seeds:
        raise ValueError("no seeds given")
    return sorted(seeds)


def write_json_atomic(path: Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    handle = None
    try:
        handle = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        with handle:
            json.dump(obj, handle, indent=2)
            handle.write("\n")
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, p)
    except BaseException:
        if handle is None:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            Path(tmp_name).unlink(missing_ok=True)
        raise


def run_folo_val(folo: str, model: str | Path, data_dir: Path, split: str, det_path: Path, device: str, extra: tuple[str, ...] = ()) -> dict:
    p = subprocess.run([folo, "val", "--model", str(model), "--data", str(data_dir), "--split", split, *extra,
                        "--device", device, "--save-json", str(det_path), "--json"], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"folo val failed ({p.returncode}): {p.stderr[-2000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def now_iso() -> str: return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


_RESULT_DEFAULTS = dict.fromkeys((
    "epochs_planned", "epochs_run", "imgsz", "batch", "weights", "eval_split",
    "metrics", "metrics_last", "tool_reported", "train_wall_s", "gpu", "versions", "compute",
))


def result_record(key: RunKey, **fields) -> dict:
    rec = {"version": RESULT_VERSION, "tool": key.tool, "model": key.model, "dataset": key.dataset,
           "variant": key.variant, "seed": key.seed, **_RESULT_DEFAULTS, "created": now_iso()}
    if unknown := set(fields) - set(rec):
        raise ValueError(f"unknown result fields {sorted(unknown)}")
    return {**rec, **fields}


def load_results(results_dir: Path) -> list[dict]:
    out = []
    for p in sorted(Path(results_dir).glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and r.get("version") == RESULT_VERSION and r.get("tool") in TOOLS:
            out.append(r)
    return out


def _stat(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"mean": statistics.fmean(values), "min": min(values), "max": max(values),
            "n": len(values), "stdev": statistics.stdev(values) if len(values) > 1 else None}


def shared(r: dict) -> bool: return ((r.get("compute") or {}).get("concurrent_jobs") or 1) > 1


def selection_of(r: dict) -> tuple | None:
    s = (r.get("versions") or {}).get("selection") if r.get("variant") == "holdout" else None
    return (s.get("seed"), s.get("fraction"), s.get("layout_sha256")) if s else None


def summarize(results: list[dict], expected_seeds: int = 3) -> dict:
    groups: dict[tuple, list[dict]] = {}
    for r in results:
        groups.setdefault((r["dataset"], r["tool"], r["model"], r["variant"], selection_of(r)), []).append(r)
    rows = []
    for (dataset, tool, model, variant, selection), rs in sorted(groups.items(), key=lambda kv: repr(kv[0])):
        rs = sorted(rs, key=lambda r: r["seed"])
        metric = lambda k: [r["metrics"][k] for r in rs if r.get("metrics") and r["metrics"].get(k) is not None]
        rows.append({
            "dataset": dataset, "tool": tool, "model": model, "variant": variant,
            **({"selection": dict(zip(("seed", "fraction", "layout_sha256"), selection))} if selection else {}),
            "seeds": [r["seed"] for r in rs], "complete": len(rs) >= (1 if variant == "scratch" else expected_seeds),
            "eval_split": rs[0].get("eval_split"), "ap": _stat(metric("ap")), "ap50": _stat(metric("ap50")), "ap75": _stat(metric("ap75")),
            "ap_last": _stat([r["metrics_last"]["ap"] for r in rs if (r.get("metrics_last") or {}).get("ap") is not None]),
            "train_wall_s": _stat([r["train_wall_s"] for r in rs if r.get("train_wall_s") is not None and not shared(r)]),
            "train_wall_shared_s": _stat([r["train_wall_s"] for r in rs if r.get("train_wall_s") is not None and shared(r)]),
            "epochs_run": sorted({r.get("epochs_run") for r in rs if r.get("epochs_run") is not None}),
            "epochs_planned": sorted({r.get("epochs_planned") for r in rs if r.get("epochs_planned") is not None}),
            "gpus": sorted({r.get("gpu") for r in rs if r.get("gpu")}),
        })
    return {"version": RESULT_VERSION, "created": now_iso(), "runs": len(results), "groups": rows}
