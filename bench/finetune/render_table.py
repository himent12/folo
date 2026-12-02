"""Render the 'Fine-tuning on small datasets' tables of docs/BENCHMARKS.md from run results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] if str(HERE) not in sys.path else []

import common  # noqa: E402

BEGIN, END = "<!-- finetune:begin -->", "<!-- finetune:end -->"


def table(head: list[str], rows: list[list], align: str | None = None) -> str:
    sep = ["---:" if a == "r" else "---" for a in (align or "l" * len(head))]
    return "\n".join(
        ["| " + " | ".join(head) + " |", "|" + "|".join(sep) + "|"]
        + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    )


def cell(stat: dict | None, want: int) -> str:
    if not stat:
        return "not run"
    s = f"{stat['mean']:.3f}" if stat["n"] == 1 else f"{stat['mean']:.3f} ({stat['min']:.3f}–{stat['max']:.3f})"
    return s + (f", {stat['n']} of {want} seeds" if stat["n"] < want else "")


def minutes(stat: dict | None) -> str:
    return "" if not stat else f"{stat['mean'] / 60:.1f}"


def render(results: list[dict], metas: list[dict], epochs: int, seeds: int) -> tuple[str, dict]:
    kept = [r for r in results if r.get("epochs_planned") == epochs]
    ignored = sum(1 for r in results if r.get("variant") != "holdout" and r.get("epochs_planned") != epochs)
    summary = common.summarize(kept, expected_seeds=seeds)
    summary["epochs"], summary["ignored_other_epochs"] = epochs, ignored
    groups = {(g["dataset"], g["tool"], g["model"], g["variant"]): g for g in summary["groups"] if g["variant"] != "holdout"}
    names, by_name, lines = [m["name"] for m in metas] or sorted({g[0] for g in groups}), {m["name"]: m for m in metas}, []
    rows = [
        [f"[{m['title']}]({m['source']})", m["domain"], m["licence"], len(m["classes"]),
         m["splits"]["train"]["images"], m["splits"]["train"]["boxes"],
         f"{m['eval_split']}: {m['splits'][m['eval_split']]['images']} / {m['splits'][m['eval_split']]['boxes']}"]
        for n in names if (m := by_name.get(n))
    ]
    if rows:
        lines += [table(["dataset", "domain", "licence", "classes", "train images", "train boxes", "scored on: images / boxes"], rows, "lllrrrl"), ""]
    sizes = sorted({common.size_of(g[2]) for g in groups} | {"n"}, key=lambda z: ("nsmlx".find(z), z))
    for size in sizes:
        models = {t: sorted({g[2] for g in groups if g[1] == t and common.size_of(g[2]) == size}) for t in common.TOOLS}
        fm, um = (models["folo"] or [f"folo-{size}"])[0], (models["ultralytics"] or [f"yolo26{size}"])[0]
        lines.extend(results_table(groups, names, fm, um, seeds, epochs, ignored if size == sizes[0] else 0))
    if gpus := sorted({gpu for grp in groups.values() for gpu in grp["gpus"]}):
        lines.append("Trained on: " + "; ".join(gpus) + ".")
    return "\n".join(lines).rstrip("\n") + "\n", summary


def results_table(groups: dict, names: list[str], fm: str, um: str, seeds: int, epochs: int, ignored: int) -> list[str]:
    n_runs, planned, title = sum(len(g["seeds"]) for k, g in groups.items() if k[2] in (fm, um)), len(names) * (2 * seeds + 1), f"{fm} against {um}"
    if n_runs == 0:
        status = f"**{title}: no {epochs}-epoch run has been measured yet**: the table below is empty until the matrix ({planned} runs) has run."
    elif n_runs < planned:
        status = f"**{title}, partial**: {n_runs} of the {planned} runs of the matrix have been measured."
    else:
        status = f"**{title}**: all {planned} runs of the matrix measured."
    lines = [status] + ([f"({ignored} result files of runs with another epoch count, such as smoke runs, are left out.)"] if ignored else []) + [""]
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
    for model in sorted({k[2] for k, gr in groups.items() if k[2] in (fm, um) and gr.get("train_wall_shared_s")}):
        alone = any(k[2] == model and gr.get("train_wall_s") for k, gr in groups.items())
        msg = (
            f"Minutes per run of {model}: only the runs that had the GPU to themselves; the others trained side by side with other runs on one GPU (their accuracy counts, their time does not)."
            if alone else
            f"Minutes per run of {model}: blank, because every one of its runs trained side by side with other runs on one GPU (their accuracy counts, their time does not)."
        )
        lines += ["", msg]
    return lines + [""]


def update(doc: Path, text: str) -> None:
    s = doc.read_text(encoding="utf-8")
    a, b = s.find(BEGIN), s.find(END)
    if a < 0 or b < a:
        raise SystemExit(f"{doc}: markers {BEGIN} / {END} not found")
    doc.write_text(s[: a + len(BEGIN)] + "\n" + text + s[b:], encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render the fine-tuning tables")
    ap.add_argument("results", type=Path)
    ap.add_argument("--datasets-meta", type=Path, default=HERE / "datasets.json")
    ap.add_argument("--epochs", type=int, default=100, help="the protocol's epoch count; other runs are left out")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per fine-tuned group in the protocol")
    ap.add_argument("--update", type=Path, default=None, help="docs/BENCHMARKS.md")
    ap.add_argument("--no-summary", action="store_true", help="do not write summary.json")
    args = ap.parse_args(argv)
    metas = json.loads(args.datasets_meta.read_text()) if args.datasets_meta.is_file() else []
    text, summary = render(common.load_results(args.results), metas, args.epochs, args.seeds)
    if not args.no_summary:
        common.write_json_atomic(args.results / "summary.json", summary)
    if args.update:
        update(args.update, text)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
