"""Run RF100-VL on rented GPUs: split the work, write each machine's start script and merge the results.

python bench/rf100vl/cloud_run.py plan   --variants s,s-transfer --datasets full100 --shards 8
python bench/rf100vl/cloud_run.py script --variants s,s-transfer --datasets full100 --shards 8 --shard 0 > shard0.sh
python bench/rf100vl/cloud_run.py merge  --into runs-bench/rf100vl shard0.tgz shard1.tgz

Nothing here rents or stops a machine. The script runs on any Linux box with an NVIDIA GPU, a RunPod pod or Colab.
"""

from __future__ import annotations

import argparse, gzip, io, json, math, os, re, shlex, sys, tarfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import add_args, md_table, write_json_atomic  # noqa: E402
from runners import RESULT_FORMAT, cost, shard  # noqa: E402
from suite import Suite, load_suite  # noqa: E402
from variants import VARIANTS, choose, load_variants  # noqa: E402

REPO = "himent12/folo"
KEPT = ("result.json", "predictions.json.gz")

SCRIPT = r"""#!/usr/bin/env bash
# FOLO on RF100-VL, part @INDEX@ of @COUNT@. Written by bench/rf100vl/cloud_run.py.
# Run it again on the same WORK folder after an interruption: finished jobs are skipped, training continues.
set -euo pipefail

WORK="${WORK:-@WORK@}"   # keep this on a volume that outlives the machine
DATA="${DATA:-@DATA@}"   # datasets are downloaded here and deleted when they are done
OUT="$WORK/results"
log() { printf '[rf100vl %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
@ON_EXIT@
for dir in "$WORK" "$DATA"; do
  case "$dir" in
    /*[!/]*) ;;
    *) log "error: WORK and DATA must be absolute folders and not /, got '$dir'"; exit 1 ;;
  esac
done
# WORK is for this script alone. It may start with a weights folder, but nothing else.
if [ ! -e "$WORK/.rf100vl" ] && [ -n "$(ls -A "$WORK" 2> /dev/null | grep -vx weights)" ]; then
  log "error: $WORK already holds other files; set WORK to a new folder"; exit 1
fi
mkdir -p "$WORK/bin" "$WORK/weights" "$OUT" "$DATA"
touch "$WORK/.rf100vl"

log "system packages"
export DEBIAN_FRONTEND=noninteractive
as_root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo "$@"; fi; }
as_root apt-get update -q
as_root apt-get install -y -q --no-install-recommends ca-certificates curl libvulkan1 python3 python3-pip

# FOLO needs the driver's Vulkan library. Containers often have it without the file that announces it.
if [ ! -e /etc/vulkan/icd.d/nvidia_icd.json ] && [ ! -e /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
  as_root mkdir -p /etc/vulkan/icd.d
  echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}}' | as_root tee /etc/vulkan/icd.d/nvidia_icd.json > /dev/null
fi

# The program and the harness stay in WORK, so a restart continues with the same build. They run from a local copy
# because mounted drives, such as Google Drive in Colab, do not allow running files.
LOCAL="$(mktemp -d)"
if [ ! -f "$WORK/bin/folo" ]; then
  log "installing folo @VERSION@"
  curl -fsSL --retry 3 -o "$WORK/install.sh" "https://raw.githubusercontent.com/@REPO@/@REF@/scripts/install.sh"
  sh "$WORK/install.sh" --version @VERSION@ --dir "$WORK/bin"
fi
RUNNER="$WORK/src/bench/rf100vl/runners.py"
if [ ! -f "$RUNNER" ]; then
  log "fetching the harness at @REF@"
  STAGE="$(mktemp -d "$WORK/src.XXXXXX")"
  curl -fsSL --retry 3 "https://codeload.github.com/@REPO@/tar.gz/@REF@" | tar -xz -C "$STAGE" --strip-components=1 --anchored --wildcards --no-wildcards-match-slash '*/bench'
  # This never replaces a folder with files in it. Another machine on the same volume may have been faster.
  mv -T "$STAGE" "$WORK/src" || [ -f "$RUNNER" ]
fi
cp "$WORK/bin/folo" "$LOCAL/folo"; chmod 755 "$LOCAL/folo"
export PATH="$LOCAL:$PATH" PYTHONPATH="$LOCAL/python"
python3 -c 'import numpy, pycocotools.cocoeval' 2> /dev/null || python3 -m pip install -q --target "$LOCAL/python" numpy pycocotools

has_gpu() { case "$(folo doctor --json 2> /dev/null || true)" in *'"vendor":4318'*) return 0 ;; *) return 1 ;; esac; }
if ! has_gpu; then
  # Machines without a display may only have the EGL library.
  echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0", "api_version": "1.3.0"}}' > "$LOCAL/nvidia_egl_icd.json"
  export VK_DRIVER_FILES="$LOCAL/nvidia_egl_icd.json" VK_ICD_FILENAMES="$LOCAL/nvidia_egl_icd.json"
  has_gpu || { log "error: folo finds no NVIDIA GPU. In a container, set NVIDIA_DRIVER_CAPABILITIES=all."; exit 1; }
fi

log "running"
code=0
@LIMIT@python3 "$RUNNER" @RUN@ \
  --data "$DATA" --out "$OUT" --weights-dir "$WORK/weights" --device gpu:0 --fetch --evict --sweep || code=$?

# Small enough to copy: scores and boxes, not checkpoints. tar refuses to make an empty archive.
if [ -z "$(find "$OUT" -name result.json -print -quit)" ]; then
  log "no job has finished yet, so there is no archive"
elif (cd "$OUT" && find . \( -name result.json -o -name predictions.json.gz \) -print0 | tar -cz --null -T - -f "$WORK/@NAME@.tgz.part") && mv "$WORK/@NAME@.tgz.part" "$WORK/@NAME@.tgz"; then
  log "results are in $WORK/@NAME@.tgz"
else
  log "error: packing failed; the results are in $OUT"; [ "$code" != 0 ] || code=1
fi
log "exit code $code. This machine costs money until you stop it."
exit "$code"
"""


def script(*, variants: str, datasets: str, index: int, count: int, work: str, data: str, version: str, ref: str, repo: str = REPO,
           max_hours: float | None = None, on_exit: str | None = None) -> str:
    word = r"[A-Za-z0-9._-]+"
    for what, value, pattern in (("--folo-version", version, word), ("--ref", ref, r"[A-Za-z0-9._/-]+"), ("--repo", repo, f"{word}/{word}")):
        if not re.fullmatch(pattern, value):
            raise SystemExit(f"{what} {value!r} is not usable")
    for what, value in (("--work", work), ("--data-dir", data)):
        # These go inside double quotes in the script, where ${...} defaults stay editable.
        if not re.fullmatch(r"/[A-Za-z0-9._/ -]*", value) or not value.strip("/"):
            raise SystemExit(f"{what} must be an absolute path of plain characters and not /, got {value!r}")
    # `timeout 0` would mean no limit at all.
    if max_hours is not None and not (math.isfinite(max_hours) and round(max_hours * 3600) >= 1):
        raise SystemExit("--max-hours must be a number of at least one second")
    run = shlex.join([f"--variants={variants}", f"--datasets={datasets}", f"--shard={index}/{count}"])
    values = {"INDEX": index, "COUNT": count, "NAME": f"rf100vl-{index}-of-{count}", "RUN": run,
              "WORK": work.rstrip("/"), "DATA": data.rstrip("/"), "VERSION": version, "REF": ref, "REPO": repo,
              # SIGTERM makes the runner stop folo cleanly, so the time limit loses at most one epoch.
              "LIMIT": f"timeout --signal=TERM --kill-after=300 {round(max_hours * 3600)} " if max_hours else "",
              "ON_EXIT": f"trap {shlex.quote(on_exit)} EXIT\n" if on_exit else ""}
    return re.sub(r"@([A-Z_]+)@", lambda m: str(values[m[1]]), SCRIPT)


def plan(suite: Suite, variants: list, datasets: list, count: int, speed: float | None) -> str:
    trained = [v for v in variants if v.source is None]
    rows, hours = [], 0.0
    for i in range(count):
        part = shard(datasets, i, count)
        images = sum(cost(d) * v.epochs for d in part for v in trained)
        hours += images / speed / 3600 if speed else 0
        rows.append([i, len(part), len(part) * len(trained), f"{images / 1e6:.2f}", f"{max((d.bytes for d in part), default=0) / 1e9:.1f}", f"{images / speed / 3600:.1f}" if speed else "-"])
    note = f"\n\n{hours:.1f} GPU hours at {speed:g} images/s." if speed else "\n\nPass --images-per-second, measured on your GPU, to see hours."
    return md_table(["shard", "datasets", "trainings", "million images", "largest download, GB", "hours"], rows, "rrrrrr") + note + "\nHours cover training images only, not start-up, downloads and scoring."


def _members(source: Path):
    """(variant, dataset, file name, reader) of every result file in a folder or a .tgz."""
    if source.is_dir():
        for path in sorted(source.glob("*/*/*")):
            if path.name in KEPT:
                yield (*path.parts[-3:], path.read_bytes)
        return
    # Members are read one by one and never unpacked, so a path inside the archive cannot escape.
    with tarfile.open(source, "r:*") as tar:
        for m in tar:
            parts = Path(m.name).parts
            if m.isfile() and len(parts) == 3 and parts[-1] in KEPT:
                yield (*parts, lambda m=m: tar.extractfile(m).read())


def _scores(row: dict) -> dict:
    """A result without what may differ between two tests of one checkpoint: builds, device and times."""
    return {k: v for k, v in row.items() if k not in ("folo", "training", "test", "about")}


def _same_boxes(mine: Path, theirs: bytes | None) -> bool:
    if theirs is None or not mine.is_file() or (here := mine.read_bytes()) == theirs:
        return True
    return gzip.decompress(here) == gzip.decompress(theirs)  # two versions of zlib pack the same boxes differently


def merge(suite: Suite, sources: list[Path], into: Path) -> dict[str, int]:
    """Copy finished results together. Two different results of one job are an error."""
    count = {"added": 0, "already there": 0}
    for source in sources:
        if not source.exists():
            raise SystemExit(f"{source} does not exist")
        found: dict[tuple[str, str], dict[str, bytes]] = {}
        for variant, dataset, name, read in _members(source):
            if dataset not in suite.datasets or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", variant):
                raise SystemExit(f"{source}: {variant}/{dataset} is not an RF100-VL result")
            files = found.setdefault((variant, dataset), {})
            if name in files:
                raise SystemExit(f"{source} holds {variant}/{dataset}/{name} twice")
            files[name] = read()
        if not any("result.json" in files for files in found.values()):
            raise SystemExit(f"{source} has no results")
        for (variant, dataset), files in sorted(found.items()):
            if "result.json" not in files:
                continue  # interrupted between the test and its score
            row = json.loads(files["result.json"])
            if row.get("format") != RESULT_FORMAT or (row["variant"], row["dataset"]) != (variant, dataset):
                raise SystemExit(f"{source}: {variant}/{dataset}/result.json is not a result of that job")
            home = into / variant / dataset
            if (home / "result.json").is_file():
                mine = json.loads((home / "result.json").read_text(encoding="utf-8"))
                if mine["fingerprint"] != row["fingerprint"]:
                    raise SystemExit(f"{home} already has a result with other settings than {source}; merge into another folder")
                if mine["training"]["best_sha256"] != row["training"]["best_sha256"]:
                    raise SystemExit(f"{home} already has a result of another training run than {source}; keep one of them")
                if _scores(mine) != _scores(row) or not _same_boxes(home / "predictions.json.gz", files.get("predictions.json.gz")):
                    raise SystemExit(f"{home} already has other scores or boxes of the same checkpoint than {source}; keep one of them")
                count["already there"] += 1; continue
            home.mkdir(parents=True, exist_ok=True)
            if boxes := files.get("predictions.json.gz"):
                (home / "predictions.json.gz.tmp").write_bytes(boxes)
                os.replace(home / "predictions.json.gz.tmp", home / "predictions.json.gz")
            write_json_atomic(home / "result.json", row, indent=1)
            count["added"] += 1
    return count


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    what = [("--variants", {"required": True}), ("--datasets", {"default": "full100"}), ("--shards", {"type": int, "default": 1, "help": "number of machines"})]
    add_args(sub.add_parser("plan", help="show how the work splits"), [*what, ("--images-per-second", {"type": float, "help": "training speed measured on that GPU"})])
    add_args(sub.add_parser("script", help="print one machine's start script"), [
        *what, ("--shard", {"type": int, "default": 0, "help": "which machine, from 0"}),
        ("--work", {"default": "/workspace/rf100vl", "help": "folder on a persistent volume [%(default)s]"}),
        ("--data-dir", {"default": "/tmp/rf100-vl", "help": "fast local disk for the datasets [%(default)s]"}),
        ("--folo-version", {"default": "latest", "help": "release tag to install [%(default)s]"}),
        ("--ref", {"default": "main", "help": "commit or branch with this harness; it must be pushed [%(default)s]"}),
        ("--repo", {"default": REPO}), ("--max-hours", {"type": float, "help": "stop cleanly after this long"}),
        ("--on-exit", {"help": "shell command to run at the end, for example one that stops the pod"}),
    ])
    add_args(sub.add_parser("merge", help="combine results from several machines"), [
        ("--into", {"type": Path, "required": True}), ("sources", {"type": Path, "nargs": "+", "help": ".tgz files or result folders"}),
    ])
    args = ap.parse_args(argv)
    suite = load_suite()
    if args.command == "merge":
        print(", ".join(f"{n} {what}" for what, n in merge(suite, args.sources, args.into).items()))
        return 0
    chosen, datasets = choose(load_variants(VARIANTS), args.variants), suite.select(args.datasets)
    if not 1 <= args.shards <= len(datasets):
        raise SystemExit(f"--shards must be 1 to {len(datasets)} for these datasets")
    if args.command == "plan" and args.images_per_second is not None and not 0 < args.images_per_second < math.inf:
        raise SystemExit("--images-per-second must be above 0")
    if args.command == "plan":
        print(plan(suite, chosen, datasets, args.shards, args.images_per_second))
        return 0
    if not 0 <= args.shard < args.shards:
        raise SystemExit(f"--shard must be 0 to {args.shards - 1}")
    text = script(variants=args.variants, datasets=args.datasets, index=args.shard, count=args.shards, work=args.work, data=args.data_dir,
                  version=args.folo_version, ref=args.ref, repo=args.repo, max_hours=args.max_hours, on_exit=args.on_exit)
    # Bash needs LF line ends, also when this runs on Windows.
    out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="\n") if hasattr(sys.stdout, "buffer") else sys.stdout
    out.write(text); out.flush()
    if out is not sys.stdout:
        out.detach()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
