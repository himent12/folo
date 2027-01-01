"""Render the 'Fine-tuning on small datasets' tables of docs/BENCHMARKS.md from run results."""

from __future__ import annotations

import collections, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (HERE, HERE.parent) if str(p) not in sys.path]

from _common import md_table as table, replace_between_markers  # noqa: E402
import common  # noqa: E402

BEGIN, END = "<!-- finetune:begin -->", "<!-- finetune:end -->"


def cell(stat: dict | None, want: int) -> str:
    if not stat: return "not run"
    s = f"{stat['mean']:.3f}" if stat["n"] == 1 else f"{stat['mean']:.3f} ({stat['min']:.3f}–{stat['max']:.3f})"
    return s + (f", {stat['n']} of {want} seeds" if stat["n"] < want else "")


def minutes(stat: dict | None) -> str: return "" if not stat else f"{stat['mean'] / 60:.1f}"


SETTINGS = {
    "image size": lambda r: r.get("imgsz"), "batch": lambda r: r.get("batch"), "epochs run": lambda r: r.get("epochs_run"),
    "split": lambda r: r.get("eval_split"), "scored images": lambda r: (r.get("metrics") or {}).get("images"),
    "dataset files": lambda r: (r.get("versions") or {}).get("dataset_layout_sha256"),
}


def has_planned_seed(r: dict, seeds: int) -> bool:
    """The protocol's seeds count from 0, and a run from scratch has seed 0. Another seed must not stand in for a missing one."""
    return r["variant"] == "holdout" or r["seed"] in range(1 if r["variant"] == "scratch" else seeds)


def run_name(r: dict) -> str:
    return f"{r['model']}-{r['dataset']}-{r['variant']}-s{r['seed']}"


def refuse_repeats(results: list[dict]) -> None:
    """Two files for one run would count it twice in the mean and hide a seed that is missing."""
    runs = collections.Counter(run_name(r) for r in results if r["variant"] != "holdout")
    if twice := [name for name, n in sorted(runs.items()) if n > 1]:
        raise SystemExit(f"more than one result file for {', '.join(twice)}: keep one file per run")


def unequal(results: list[dict], names: list[str], fm: str, um: str) -> list[str]:
    """One line for each setting that is not the same in all scored runs of a dataset's row. Values a file does not hold are skipped."""
    shown = {(fm, "pretrained"), (um, "pretrained"), (fm, "scratch")}
    out = []
    for n in names:
        row = [r for r in results if r["dataset"] == n and (r["model"], r["variant"]) in shown and (r.get("metrics") or {}).get("ap") is not None]
        for what, get in SETTINGS.items():
            by_model = {m: sorted({v for r in row if r["model"] == m and (v := get(r)) is not None}, key=str) for m in (fm, um)}
            if len({v for vs in by_model.values() for v in vs}) > 1:
                out.append(f"{n}: {what} " + ", ".join(f"{m} {'/'.join(str(v)[:8] for v in vs)}" for m, vs in by_model.items() if vs))
    return out


def render(results: list[dict], metas: list[dict], epochs: int, seeds: int) -> tuple[str, dict]:
    kept = [r for r in results if r.get("epochs_planned") == epochs]
    refuse_repeats(kept)
    other_seeds = sorted(run_name(r) for r in kept if not has_planned_seed(r, seeds))
    kept = [r for r in kept if has_planned_seed(r, seeds)]
    ignored = sum(1 for r in results if r.get("variant") != "holdout" and r.get("epochs_planned") != epochs)
    summary = {**common.summarize(kept, expected_seeds=seeds), "epochs": epochs, "ignored_other_epochs": ignored, "ignored_other_seeds": other_seeds}
    groups = {(g["dataset"], g["tool"], g["model"], g["variant"]): g for g in summary["groups"] if g["variant"] != "holdout"}
    names, by_name, lines = [m["name"] for m in metas] or sorted({g[0] for g in groups}), {m["name"]: m for m in metas}, []
    if rows := [
        [f"[{m['title']}]({m['source']})", m["domain"], m["licence"], len(m["classes"]),
         m["splits"]["train"]["images"], m["splits"]["train"]["boxes"],
         f"{m['eval_split']}: {m['splits'][m['eval_split']]['images']} / {m['splits'][m['eval_split']]['boxes']}"]
        for n in names if (m := by_name.get(n))
    ]:
        lines += [table(["dataset", "domain", "licence", "classes", "train images", "train boxes", "scored on: images / boxes"], rows, "lllrrrl"), ""]
    sizes = sorted({common.size_of(g[2]) for g in groups} | {"n"}, key=lambda z: ("nsmlx".find(z), z))
    for size in sizes:
        models = {t: sorted({g[2] for g in groups if g[1] == t and common.size_of(g[2]) == size}) for t in common.TOOLS}
        um = (models["ultralytics"] or [f"yolo26{size}"])[0]
        for fm in models["folo"] or [f"folo-{size}"]:
            lines.extend(results_table(groups, names, fm, um, seeds, epochs, *((ignored, other_seeds) if size == sizes[0] else (0, [])), unequal(kept, names, fm, um)))
    if gpus := sorted({gpu for grp in groups.values() for gpu in grp["gpus"]}):
        lines.append("Trained on: " + "; ".join(gpus) + ".")
    return "\n".join(lines).rstrip("\n") + "\n", summary


def results_table(groups: dict, names: list[str], fm: str, um: str, seeds: int, epochs: int, ignored: int, other_seeds: list[str], differ: list[str]) -> list[str]:
    planned, title = len(names) * (2 * seeds + 1), f"{fm} against {um}"
    shown = [(n, *k, want) for n in names for *k, want in (("folo", fm, "pretrained", seeds), ("ultralytics", um, "pretrained", seeds), ("folo", fm, "scratch", 1))]
    n_runs = sum(min(g["ap"]["n"], want) for *k, want in shown if (g := groups.get(tuple(k))) and g["ap"])
    status = (f"**{title}: no {epochs}-epoch run has been measured yet**: the table below is empty until the matrix ({planned} runs) has run."
              if n_runs == 0 else f"**{title}, partial**: {n_runs} of the {planned} runs of the matrix have been measured."
              if n_runs < planned else f"**{title}**: all {planned} runs of the matrix measured.")
    lines = [status] + ([f"({ignored} result files of runs with another epoch count, such as smoke runs, are left out.)"] if ignored else [])
    lines += ([f"(Left out, because the seed is not planned: {', '.join(other_seeds)}.)"] if other_seeds else []) + [""]
    g = lambda grp, k: grp.get(k) if grp else None
    rows = []
    for n in names:
        fp, up, fs = groups.get((n, "folo", fm, "pretrained")), groups.get((n, "ultralytics", um, "pretrained")), groups.get((n, "folo", fm, "scratch"))
        delta = f"{fp['ap']['mean'] - up['ap']['mean']:+.3f}" if fp and up and fp["ap"] and up["ap"] else ""
        rows.append([n, cell(g(fp, "ap"), seeds), cell(g(fp, "ap50"), seeds), cell(g(up, "ap"), seeds), cell(g(up, "ap50"), seeds),
                     delta, cell(g(fs, "ap"), 1), cell(g(fs, "ap50"), 1), minutes(g(fp, "train_wall_s")), minutes(g(up, "train_wall_s"))])
    head = ["dataset", f"{fm} fine-tuned AP", "AP50", f"{um} fine-tuned AP", "AP50", "FOLO − Ultralytics (AP)",
            f"{fm} from scratch AP", "AP50", f"{fm} min / run", f"{um} min / run"]
    lines.append(table(head, rows, "lllllrllrr"))
    if differ: lines += ["", "**Not an equal comparison**: " + "; ".join(differ) + "."]
    for model in sorted({k[2] for k, gr in groups.items() if k[2] in (fm, um) and gr.get("train_wall_shared_s")}):
        alone = any(k[2] == model and gr.get("train_wall_s") for k, gr in groups.items())
        lead = "only the runs that had the GPU to themselves; the others" if alone else "blank, because every one of its runs"
        lines += ["", f"Minutes per run of {model}: {lead} trained side by side with other runs on one GPU (their accuracy counts, their time does not)."]
    return lines + [""]


def update(doc: Path, text: str) -> None: replace_between_markers(doc, BEGIN, END, text)


def main(argv: list[str] | None = None) -> int:
    args = common.cli((
        ("results", {"type": Path}), ("--datasets-meta", {"type": Path, "default": HERE / "datasets.json"}),
        ("--epochs", {"type": int, "default": 100, "help": "the protocol's epoch count; other runs are left out"}),
        ("--seeds", {"type": int, "default": 3, "help": "seeds per fine-tuned group in the protocol"}),
        ("--update", {"type": Path, "default": None, "help": "docs/BENCHMARKS.md"}),
        ("--no-summary", {"action": "store_true", "help": "do not write summary.json"}),
    ), "Render the fine-tuning tables", argv)
    metas = json.loads(args.datasets_meta.read_text()) if args.datasets_meta.is_file() else []
    text, summary = render(common.load_results(args.results), metas, args.epochs, args.seeds)
    if not args.no_summary: common.write_json_atomic(args.results / "summary.json", summary)
    if args.update: update(args.update, text)
    else: sys.stdout.reconfigure(encoding="utf-8"); print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
