"""The FOLO variants the harness compares: what each one trains, and how it is tested. See variants.json."""

from __future__ import annotations

import json, re, subprocess, sys
from dataclasses import dataclass, field
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import read_json, sha256_file  # noqa: E402

VARIANTS = _HERE / "variants.json"
CONF = 0.001
_NUMBERS = ("epochs", "imgsz", "batch", "seed", "max_det")
_TRAIN_ONLY = ("epochs", "batch", "seed", "train")
# The runner sets these itself, so that every variant is trained and tested on the same data in the same way.
_RESERVED = {
    "train": {"--data", "--format", "--weights", "--model", "--epochs", "--imgsz", "--batch", "--seed", "--device", "--workers", "--cache", "--project", "--name", "--resume", "--json", "--json-events", "--cloud"},
    "val": {"--data", "--model", "--split", "--conf", "--max-det", "--imgsz", "--batch", "--device", "--workers", "--coco", "--save-json", "--diagnostics", "--worst", "--diag-conf", "--diag-tp-iou", "--diag-bg-iou", "--json"},
}

# `folo describe` does not list the keys of --set. A build with this other option, which it does list, has the key too.
_KEY_NEEDS = {"lora_rank": ("--recipe", "convnext"), "v2_sta_rich": ("--recipe", "convnext")}


@dataclass(frozen=True)
class Variant:
    name: str
    about: str
    weights: str | None
    model: str | None
    source: str | None
    epochs: int
    imgsz: int
    batch: int
    seed: int
    max_det: int
    train: tuple[str, ...]
    val: tuple[str, ...]

    def training(self) -> dict:
        """The training settings as a result records them. A variant that only tests has those of its source."""
        return {"epochs": self.epochs, "imgsz": self.imgsz, "batch": self.batch, "seed": self.seed, "args": list(self.train)}

    def testing(self) -> dict:
        """The test settings as a result records them. Split and confidence are the same for every variant; `args` are its extra options of `folo val`."""
        return {"split": "test", "conf": CONF, "imgsz": self.imgsz, "max_det": self.max_det, "args": list(self.val)}


def load_variants(path: Path = VARIANTS) -> dict[str, Variant]:
    raw = read_json(path)

    def bad(why: str):
        raise SystemExit(f"{path}: {why}")

    if raw.get("format") != 1:
        bad(f"variants format {raw.get('format')!r} is not supported")
    base, rows, out = raw["base"], raw["variants"], {}
    for name, row in rows.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            bad(f"{name!r} is not a usable variant name")
        if unknown := set(row) - {"about", "weights", "model", "from", "train", "val", *_NUMBERS}:
            bad(f"variant {name} has unknown keys {sorted(unknown)}")
        if sum(k in row for k in ("weights", "model", "from")) != 1:
            bad(f"variant {name} needs exactly one of weights, model and from")
        source = row.get("from")
        if source is not None:
            if source not in rows or "from" in rows[source]:
                bad(f"variant {name} is `from` {source!r}, which is not a variant that trains")
            if set_too := [k for k in _TRAIN_ONLY if k in row]:
                bad(f"variant {name} reuses the checkpoints of {source}, so it cannot set {', '.join(set_too)}")
        merged = {**base, **(rows[source] if source else {}), **row}
        merged["val"] = row.get("val", base["val"])
        for kind in ("train", "val"):
            if not all(isinstance(a, str) for a in merged[kind]):
                bad(f"variant {name}: every {kind} argument must be a string")
            if taken := sorted({a.split("=", 1)[0] for a in merged[kind]} & _RESERVED[kind]):
                bad(f"variant {name}: the runner sets {', '.join(taken)} itself")
        for key in _NUMBERS:
            if type(merged[key]) is not int or merged[key] < (0 if key == "seed" else 1):
                bad(f"variant {name}: {key} must be a whole number, got {merged[key]!r}")
        if merged["max_det"] > 500:
            bad(f"variant {name}: the protocol allows at most 500 boxes per image")
        out[name] = Variant(name=name, about=merged.get("about", ""), weights=None if source else row.get("weights"), model=None if source else row.get("model"), source=source,
                            train=tuple(merged["train"]), val=tuple(merged["val"]), **{k: merged[k] for k in _NUMBERS})
    return out


def choose(variants: dict[str, Variant], spec: str) -> list[Variant]:
    """The variants of a comma list, each after the variant whose checkpoints it reuses."""
    out: dict[str, Variant] = {}
    for name in filter(None, (n.strip() for n in spec.split(","))):
        if name not in variants:
            raise SystemExit(f"{name!r} is not a variant; there are: {', '.join(variants)}")
        v = variants[name]
        if v.source:
            out.setdefault(v.source, variants[v.source])
        out.setdefault(name, v)
    if not out:
        raise SystemExit("--variants selects nothing")
    return list(out.values())


def _choices(option: dict) -> list[str]:
    return [p["value"] for p in option.get("possible_values") or []]


@dataclass
class Folo:
    """The `folo` program: its version, the options it knows and where its weights are."""

    exe: str
    weights_dir: Path | None = None
    _options: dict[str, dict] = field(default_factory=dict)
    _weights: dict[str, tuple[str, str]] = field(default_factory=dict)

    def _run(self, *args: str) -> str:
        try:
            done = subprocess.run([self.exe, *args], capture_output=True, text=True, encoding="utf-8", check=False)
        except OSError as e:
            raise SystemExit(f"cannot run {self.exe}: {e}. Pass the program with --folo.") from e
        if done.returncode:
            raise SystemExit(f"`folo {' '.join(args)}` failed: {(done.stderr or done.stdout).strip()[-800:]}")
        return done.stdout.strip()

    def version(self) -> str:
        return self._run("--version")

    def options(self, command: str) -> dict:
        if command not in self._options:
            self._options[command] = {a["long"]: a for a in json.loads(self._run("describe", command, "--json"))["args"] if a.get("long")}
        return self._options[command]

    def check(self, variant: Variant) -> list[str]:
        """Options of `variant` this build does not know. Finding out here is better than after hours of training."""
        out = []
        for command, args in (("train", variant.train), ("val", variant.val)):
            known, i = self.options(command), 0
            while i < len(args):
                flag, eq, value = args[i].partition("=")
                i += 1
                if (option := known.get(flag)) is None:
                    out.append(f"`folo {command}` has no {flag}"); continue
                if option.get("type") == "boolean" and not eq:
                    continue
                if not eq:
                    if i == len(args):
                        out.append(f"`folo {command} {flag}` needs a value"); break
                    value, i = args[i], i + 1
                allowed = _choices(option)
                if allowed and value not in allowed:
                    out.append(f"`folo {command} {flag}` takes {', '.join(allowed)}, not {value}")
                key = value.partition("=")[0].strip()
                if flag == "--set" and key in _KEY_NEEDS:
                    other, choice = _KEY_NEEDS[key]
                    if choice not in _choices(known.get(other, {})):
                        out.append(f"`folo {command} --set {key}` needs a newer build, one with {other} {choice}")
        return out

    def weights(self, name: str) -> tuple[str, str]:
        """Path and SHA-256 of a weights file in --weights-dir, or of a published one, which is downloaded if needed."""
        if name not in self._weights:
            local = self.weights_dir / name if self.weights_dir else None
            if local and local.is_file():
                path = str(local.resolve())
            elif name.endswith(".folo"):
                raise SystemExit(f"{name} is not a published model: put the file in --weights-dir" + (f" ({self.weights_dir})" if self.weights_dir else ""))
            else:
                path = json.loads(self._run("weights", "pull", name, "--json").splitlines()[-1])["path"]
            self._weights[name] = path, sha256_file(path)
        return self._weights[name]
