"""Compare FOLO variants over RF100-VL: accuracy, domains, crowded images and what kinds of errors cost AP.

python bench/rf100vl/report.py --results runs-bench/rf100vl --baseline s --datasets probe12 --out runs-bench/rf100vl/report
"""

from __future__ import annotations

import argparse, csv, io, json, math, random, sys
from pathlib import Path
from statistics import fmean

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import cli, md_table, write_json_atomic  # noqa: E402
from suite import Dataset, load_suite  # noqa: E402
from variants import VARIANTS, Variant, load_variants  # noqa: E402

KINDS = ("class", "loose", "both", "duplicate", "background", "missed")
METRICS = {"AP": "ap", "AP50": "ap50", "AP75": "ap75", "AP small": "ap_small", "AP medium": "ap_medium", "AP large": "ap_large", "recall": "ar"}
# Changes smaller than this, in AP points, count as a tie for one dataset.
TIE = 0.5
DRAWS = 4000
Results = dict[str, dict[str, dict]]


def _refuse(name: str):
    raise ValueError(f"{name} is not a number")


def load_results(root: Path) -> Results:
    """Every result under `root`. A comparison with NaN is never true, so one such AP would pass any check."""
    out: Results = {}
    for path in sorted(Path(root).glob("*/*/result.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"), parse_constant=_refuse)
            if not 0 <= row["metrics"]["ap"] <= 1:
                raise ValueError(f"AP {row['metrics']['ap']} is not between 0 and 1")
        except (ValueError, KeyError, TypeError) as e:
            raise SystemExit(f"{path} is damaged: {type(e).__name__}: {e}") from e
        if (path.parent.parent.name, path.parent.name) != (row["variant"], row["dataset"]):
            raise SystemExit(f"{path} is the result of {row['variant']}/{row['dataset']}; it is in the wrong folder")
        out.setdefault(row["variant"], {})[row["dataset"]] = row
    if not out:
        raise SystemExit(f"{root} has no results")
    return out


def mismatches(results: Results, everything: Results, names: list[str], baseline: str) -> list[str]:
    """Results that must not be compared: made from other data than the baseline's, or from a checkpoint that is gone.
    A variant that only tests cannot be checked without the result of the one that trains, so that counts too."""
    def data(row: dict) -> tuple:
        return row["identity"]["train"]["sha256"], row["training"].get("labels")

    out = []
    for v, rows in results.items():
        if other := [n for n in names if data(rows[n]) != data(results[baseline][n])]:
            out.append(f"{v} and {baseline} used different data for {_some(other)}")
        sources = {n: everything.get(rows[n]["from"], {}).get(n) for n in names if rows[n].get("from")}
        if unknown := [n for n, source in sources.items() if source is None]:
            out.append(f"{v} cannot be checked: {rows[unknown[0]]['from']}, whose checkpoint it tests, has no result on {_some(unknown)}")
        if old := [n for n, source in sources.items() if source and source["training"]["best_sha256"] != rows[n]["training"]["best_sha256"]]:
            out.append(f"{v} tested an older checkpoint of {rows[old[0]]['from']} on {_some(old)}; run it again")
    return out


def other_builds(results: Results, names: list[str]) -> list[str]:
    """Which variants were made with which folo builds, if not all with the same."""
    found: dict[str, list[str]] = {}
    for part, used in (("trained", lambda row: row["folo"]["train"]), ("tested", lambda row: [row["folo"]["test"]])):
        groups: dict[str, list[str]] = {}
        for v, rows in results.items():
            groups.setdefault(" and ".join(sorted({b for n in names for b in used(rows[n])})), []).append(v)
        if len(groups) > 1:
            found.setdefault("; ".join(f"{b} ({', '.join(vs)})" for b, vs in groups.items()), []).append(part)
    return [f"{' and '.join(parts)} with different folo builds: {groups}" for groups, parts in found.items()]


def undeclared(results: Results, names: list[str], variants: dict[str, Variant], file: str) -> list[str]:
    """What results were made with, if the variants file says something else: the settings, the model that was trained from
    scratch, and the variant whose checkpoints were tested. Differences that the file asks for are not listed.
    It cannot tell whether the weights are the right ones: the file only has their name, a result only their hash. So
    `weights_files` compares the hashes of variants that share a name."""
    found: dict[tuple, list[str]] = {}
    for v in (v for v in results if v in variants):
        wrong: dict[str, list[str]] = {}
        for n in names:
            row, source = results[v][n], variants[variants[v].source or v]
            train, test = row["identity"]["train"], row["identity"]["test"]
            for did, used, want, start, wanted in (
                ("trained", train, source.training(), _start(train.get("model")), _start(source.model)),
                ("tested", test, variants[v].testing(), _checkpoints(row.get("from")), _checkpoints(variants[v].source)),
            ):
                other = [f"{start}, not {wanted}"] if start != wanted else []
                if other := other + [f"{k} {_value(used.get(k))}, not {_value(x)}" for k, x in want.items() if used.get(k) != x]:
                    wrong.setdefault(f"{did} with {'; '.join(other)}", []).append(n)
        for what, where in wrong.items():
            found.setdefault((what, "" if len(where) == len(names) else f" on {_some(where)}"), []).append(v)
    out = [f"{', '.join(vs)} {what}{where} ({file} says otherwise)" for (what, where), vs in found.items()]
    if unknown := [v for v in results if v not in variants]:
        out.append(f"{', '.join(unknown)}: not in {file}, so the settings are not checked")
    return out


def weights_files(results: Results, names: list[str], variants: dict[str, Variant]) -> list[str]:
    """Names of pretrained weights that stood for different files. Variants without such a name are left out: they start
    from scratch or test the checkpoints of another one. So are results that tested another variant's checkpoints although
    the file says otherwise: their hash belongs to that variant's weights."""
    groups: dict[str, list[str]] = {}
    for v in results:
        if v in variants and variants[v].weights:
            groups.setdefault(variants[v].weights, []).append(v)
    out = []
    for weights, vs in groups.items():
        found: dict[str, list[str]] = {}
        for n in names:
            files: dict[str, list[str]] = {}
            for v in vs:
                r = results[v][n]
                if not r.get("from") and (sha := r["identity"]["train"].get("weights_sha256")):
                    files.setdefault(sha, []).append(v)
            if len(files) > 1:
                found.setdefault("; ".join(f"{sha[:12]} ({', '.join(which)})" for sha, which in files.items()), []).append(n)
        out += [f"{weights} was not the same file for every variant{'' if len(where) == len(names) else f' on {_some(where)}'}: {files}" for files, where in found.items()]
    return out


def _start(model: str | None) -> str:
    return f"model {model} from scratch" if model else "pretrained weights"


def _checkpoints(source: str | None) -> str:
    return f"checkpoints of {source}" if source else "own checkpoints"


def _value(setting) -> str:
    return (" ".join(setting) or "none") if isinstance(setting, list) else str(setting)


def _some(names: list[str]) -> str:
    return ", ".join(names[:8]) + (" ..." if len(names) > 8 else "")


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return fmean(values) if values else None


def points(value: float | None) -> float | None:
    return None if value is None else value * 100


def interval(values: list[float]) -> tuple[float | None, float | None]:
    """The 95% interval of a mean over datasets. It resamples datasets: it covers which data one tests on, not the seed."""
    if len(values) < 2:
        return None, None
    rng = random.Random(0)
    draws = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(DRAWS))
    return draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS) - 1]


def paired(base: dict[str, dict], other: dict[str, dict], names: list[str]) -> dict:
    """AP change on the same datasets."""
    delta = {n: (other[n]["metrics"]["ap"] - base[n]["metrics"]["ap"]) * 100 for n in names}
    values = list(delta.values())
    low, high = interval(values)
    return {"mean": fmean(values), "low": low, "high": high,
            "better": sum(d > TIE for d in values), "worse": sum(d < -TIE for d in values), "by_dataset": delta}


def by_domain(names: list[str], table: dict[str, Dataset]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for n in sorted(names, key=lambda n: (table[n].domain, n)):
        out.setdefault(table[n].domain, []).append(n)
    return out


def summarize(rows: dict[str, dict], names: list[str], table: dict[str, Dataset]) -> dict:
    domains = by_domain(names, table)

    def over(some: list[str], *keys: str | int) -> float | None:
        return points(mean(_get(rows[n], keys) for n in some))

    sizes = {}
    for i, side in enumerate(s["side"] for s in rows[names[0]]["input_sizes"]):
        # A dataset with a handful of such objects says little about them.
        buckets = [b for n in names if (b := rows[n]["input_sizes"][i])["boxes"] >= 20]
        sizes[side] = {"datasets": len(buckets), **{k: points(mean(b[k] / b["boxes"] for b in buckets)) for k in ("found50", "found75", "covered50")}}
    clean = [n for n in names if not table[n].leaked]
    return {
        "about": rows[names[0]]["about"], "datasets": len(names),
        **{label: over(names, "metrics", key) for label, key in METRICS.items()}, "AP90": over(names, "ap_by_iou", 8),
        "recall ceiling": over(names, "metrics", "recall50"), "covered": over(names, "covered50"),
        "AP at 100 per class": over(names, "coco100", "ap"), "AP at 100 per image": over(names, "image100", "ap"),
        "AP without twins": over(clean, "metrics", "ap"), "datasets without twins": len(clean),
        "domain mean": mean(over(some, "metrics", "ap") for some in domains.values()),
        "domains": {d: {"datasets": len(some), "AP": over(some, "metrics", "ap"), "AP50": over(some, "metrics", "ap50"), "AP small": over(some, "metrics", "ap_small"), "recall ceiling": over(some, "metrics", "recall50"),
                        "errors": {k: over(some, "errors", "ap50_gain", k) for k in KINDS}} for d, some in domains.items()},
        "errors": {k: over(names, "errors", "ap50_gain", k) for k in KINDS}, "input_sizes": sizes,
    }


def _get(row: dict, keys: tuple):
    for k in keys:
        row = row[k]
    return row


def build(results: Results, wanted: list[str], table: dict[str, Dataset], baseline: str, everything: Results, variants: dict[str, Variant], file: str) -> dict:
    """Everything the report says, as data. Means only use datasets that every variant has finished."""
    if baseline not in results:
        raise SystemExit(f"the baseline {baseline!r} has no results; there are: {', '.join(results)}")
    common = [n for n in wanted if all(n in rows for rows in results.values())]
    if not common:
        raise SystemExit("no dataset is finished for every variant; leave variants out with --variants")
    warnings = []
    for v, rows in results.items():
        if gone := [n for n in wanted if n not in rows]:
            warnings.append(f"{v} has {len(wanted) - len(gone)} of {len(wanted)} datasets; missing: {_some(gone)}")
        builds = {b for n in common for b in (*rows[n]["folo"]["train"], rows[n]["folo"]["test"])}
        if len(builds) > 1:
            warnings.append(f"{v} mixes folo builds: {', '.join(sorted(builds))}")
        for part, what in (("train", "training"), ("test", "test")):
            kinds = {json.dumps({k: x for k, x in rows[n]["identity"][part].items() if k not in ("dataset", "sha256")}, sort_keys=True) for n in common}
            if len(kinds) > 1:
                warnings.append(f"{v} mixes {len(kinds)} different {what} settings")
    warnings += other_builds(results, common) + undeclared(results, common, variants, file) + weights_files(results, common, variants)
    return {"format": 1, "baseline": baseline, "wanted": wanted, "common": common, "mismatches": mismatches(results, everything, common, baseline), "warnings": warnings,
            "variants": {v: summarize(rows, common, table) for v, rows in results.items()},
            "paired": {v: paired(results[baseline], rows, common) for v, rows in results.items() if v != baseline}}


def gate(data: dict, results: Results, limit: float, domain_limit: float | None) -> list[str]:
    """Why the comparison fails. An unfinished sweep fails too: a crash must not pass as "no regression"."""
    out = [f"{v} is not finished: {len(gone)} of {len(data['wanted'])} datasets are missing" for v, rows in results.items() if (gone := [n for n in data["wanted"] if n not in rows])]
    out += data["mismatches"]
    if not data["paired"]:
        out.append(f"there is nothing to compare with {data['baseline']}")
    base = data["variants"][data["baseline"]]["domains"]
    for v, change in data["paired"].items():
        if change["mean"] < -limit:
            out.append(f"{v} is {-change['mean']:.2f} AP below {data['baseline']} (limit {limit:g})")
        for d, row in data["variants"][v]["domains"].items():
            if domain_limit is not None and row["AP"] - base[d]["AP"] < -domain_limit:
                out.append(f"{v} is {base[d]['AP'] - row['AP']:.2f} AP below {data['baseline']} on {d} (limit {domain_limit:g})")
    return out


def _n(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _signed(value: float | None) -> str:
    return "-" if value is None else f"{value:+.1f}"


def _worst(errors: dict[str, float | None]) -> str:
    kind = max(KINDS, key=lambda k: errors[k] or 0.0)
    return f"{kind} ({errors[kind]:.1f})" if (errors[kind] or 0) > 0 else "-"


def markdown(data: dict, results: Results, table: dict[str, Dataset]) -> str:
    base, variants, common = data["baseline"], data["variants"], data["common"]
    domains = list(variants[base]["domains"])
    parts = [f"# RF100-VL: {len(variants)} FOLO variant{'s' * (len(variants) > 1)} on {len(common)} datasets",
             f"All numbers are on the held-out test splits, in points (0-100), averaged over datasets with equal weight. The baseline is `{base}`."]
    if notes := data["mismatches"] + data["warnings"]:
        parts.append("**Check before use:**\n\n" + "\n".join(f"- {w}" for w in notes))
    head = ["AP", "AP50", "AP75", "AP90", "AP small", "AP medium", "AP large", "recall ceiling", "domain mean", "AP without twins"]
    parts += ["## Accuracy", md_table(["variant", *head], [[f"`{v}`", *(_n(s[h]) for h in head)] for v, s in variants.items()], "l" + "r" * len(head)),
              "Recall ceiling is the share of objects found at IoU 0.5 with all 500 boxes. Domain mean gives each domain equal weight. "
              f"The last column leaves out the {len(common) - variants[base]['datasets without twins']} datasets where over half of the test images have a near-copy in train."]
    if data["paired"]:
        rows = []
        for v, p in data["paired"].items():
            low, high = min(p["by_dataset"].items(), key=lambda r: r[1]), max(p["by_dataset"].items(), key=lambda r: r[1])
            rows.append([f"`{v}`", _signed(p["mean"]), f"{_signed(p['low'])} to {_signed(p['high'])}", p["better"], p["worse"], f"{high[0]} {_signed(high[1])}", f"{low[0]} {_signed(low[1])}"])
        parts += [f"## Change against `{base}`", md_table(["variant", "AP", "95% interval", "better", "worse", "largest gain", "largest loss"], rows, "lrrrrll"),
                  f"Better and worse count datasets that moved by more than {TIE} AP. The interval comes from resampling datasets. It does not cover the training seed."]
    here = variants[base]["domains"]
    parts += ["## Domains", md_table(["domain", "datasets", *(f"`{v}`" for v in variants)], [
        [d, here[d]["datasets"], *(_n(s["domains"][d]["AP"]) + ("" if v == base else f" ({_signed(s['domains'][d]['AP'] - here[d]['AP'])})") for v, s in variants.items())] for d in domains
    ], "lr" + "r" * len(variants))]
    parts += ["## What costs AP50", md_table(["variant", *KINDS], [[f"`{v}`", *(_n(s["errors"][k]) for k in KINDS)] for v, s in variants.items()], "l" + "r" * len(KINDS)),
              "Points of AP50 gained if that kind of error did not exist. The columns do not add up, because one error can hide another.",
              md_table(["largest error", *(f"`{v}`" for v in variants)], [[d, *(_worst(s["domains"][d]["errors"]) for s in variants.values())] for d in domains])]
    sides = list(variants[base]["input_sizes"])
    parts += ["## Object size at the network input", md_table(["variant", *sides], [
        [f"`{v}`", *(" / ".join(_n(s["input_sizes"][x][k], 0) for k in ("found50", "found75", "covered50")) for x in sides)] for v, s in variants.items()
    ], "l" + "r" * len(sides)),
              "Percent of objects found at IoU 0.5, found at IoU 0.75, and covered at IoU 0.5 by a box of any class. A gap between the first two means loose boxes; one between the first and the last means wrong classes."]
    dense = [n for n in common if any(r[n]["metrics"]["ap"] - r[n]["image100"]["ap"] >= 0.0005 for r in results.values())]
    if dense:
        parts += ["## Crowded images", md_table(["dataset", "most boxes of a class", *(f"`{v}`" for v in variants)],
                  [[n, table[n].max_per_class, *(" / ".join(_n(points(r[n][k]["ap"])) for k in ("metrics", "coco100", "image100")) for r in results.values())] for n in dense], "lr" + "r" * len(variants)),
                  "AP with 500 boxes per image, with COCO's limit of 100 per class, and with only the 100 best boxes of each image."]
    parts += ["## Datasets", md_table(["dataset", "domain", *(f"`{v}`" for v in variants), f"largest error of `{base}`", f"most confused by `{base}`"],
              [[n, table[n].domain, *(_n(points(r[n]["metrics"]["ap"])) for r in results.values()), _worst({k: points(results[base][n]["errors"]["ap50_gain"][k]) for k in KINDS}), _confused(results[base][n])]
               for n in sorted(common, key=lambda n: results[base][n]["metrics"]["ap"])], "ll" + "r" * len(variants) + "ll"), f"Sorted by the AP of `{base}`, lowest first."]
    return "\n\n".join(parts) + "\n"


def _confused(row: dict) -> str:
    # Class names come from the datasets and may hold characters that break a table.
    return next((f"{c['truth']} as {c['predicted']} ({c['count']})".replace("|", "/").replace("\n", " ") for c in row["confusions"]), "-")


def csv_text(results: Results, names: list[str], table: dict[str, Dataset]) -> str:
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    summary = ("tp", "fp", "fn_count", "localization_errors", "class_confusions", "duplicate_errors", "background_fp", "mean_f1", "mean_tp_iou")
    w.writerow(["variant", "dataset", "domain", "test_images", "test_boxes", *METRICS.values(), "recall50", "covered50", "coco100_ap", "image100_ap", *(f"gain_{k}" for k in KINDS), *(f"diag_{k}" for k in summary), "best_epoch", "train_seconds", "twins", "fingerprint"])
    for v, rows in results.items():
        for n in (n for n in names if n in rows):
            r = rows[n]
            values = [*(r["metrics"][k] for k in METRICS.values()), r["metrics"]["recall50"], r["covered50"], r["coco100"]["ap"], r["image100"]["ap"], *(r["errors"]["ap50_gain"][k] for k in KINDS)]
            counts = r["test"]["diagnostics"].get("summary", {})
            w.writerow([v, n, r["domain"], r["images"], r["boxes"], *("" if x is None else f"{x:.6f}" for x in values), *(counts.get(k, "") for k in summary),
                        (r["training"]["best"] or {}).get("epoch", ""), r["training"]["seconds"], table[n].twins, r["fingerprint"]])
    return f.getvalue()


def limit(text: str) -> float:
    if not (math.isfinite(value := float(text)) and value >= 0):
        raise argparse.ArgumentTypeError("must be 0 or a positive number")
    return value


def main(argv: list[str] | None = None) -> int:
    args = cli([
        ("--results", {"type": Path, "default": Path("runs-bench/rf100vl"), "help": "the --out folder of runners.py [%(default)s]"}),
        ("--variants", {"help": "comma list; default: all with results"}),
        ("--variants-file", {"type": Path, "default": VARIANTS, "help": "the file the results were made with; other settings get a warning"}),
        ("--baseline", {"required": True, "help": "variant the others are compared with"}),
        ("--datasets", {"help": "datasets that must be there, as for runners.py; default: all with results"}),
        ("--out", {"type": Path, "help": "folder for report.md, report.json and report.csv; default: print the Markdown"}),
        ("--fail-on-regression", {"type": limit, "metavar": "POINTS", "help": "exit 1 if a variant's mean AP is more than POINTS below the baseline or a result is missing; needs --variants and --datasets"}),
        ("--fail-on-domain-regression", {"type": limit, "metavar": "POINTS", "help": "with --fail-on-regression, also check the mean AP of each domain"}),
    ], __doc__, argv, raw=True)
    if args.fail_on_domain_regression is not None and args.fail_on_regression is None:
        raise SystemExit("--fail-on-domain-regression needs --fail-on-regression")
    if args.fail_on_regression is not None and not (args.variants and args.datasets):
        raise SystemExit("--fail-on-regression needs --variants and --datasets: without them, a run that left no result would not be missed")
    suite = load_suite()
    names = [n.strip() for n in args.variants.split(",") if n.strip()] if args.variants is not None else None
    if names == []:
        raise SystemExit("--variants selects nothing")
    if names and args.baseline not in names:
        names.insert(0, args.baseline)
    everything = load_results(args.results)
    if gone := [n for n in names or [] if n not in everything]:
        raise SystemExit(f"{args.results} has no results of {', '.join(gone)}")
    results = {n: everything[n] for n in names or sorted(everything)}
    wanted = [d.name for d in suite.select(args.datasets)] if args.datasets else sorted({n for rows in results.values() for n in rows})
    if unknown := [n for n in wanted if n not in suite.datasets]:
        raise SystemExit(f"{args.results} has results of unknown datasets: {', '.join(unknown)}")
    data = build(results, wanted, suite.datasets, args.baseline, everything, load_variants(args.variants_file), args.variants_file.name)
    if not args.datasets:
        data["warnings"].append("The list of datasets comes from the results, so one that failed for every variant is not mentioned. Name them with --datasets.")
    text = markdown(data, results, suite.datasets)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text(text, encoding="utf-8", newline="\n")
        (args.out / "report.csv").write_text(csv_text(results, wanted, suite.datasets), encoding="utf-8", newline="\n")
        write_json_atomic(args.out / "report.json", data, indent=1)
        print(f"wrote {args.out / 'report.md'}, report.csv and report.json")
    else:
        print(text)
    if args.fail_on_regression is not None and (why := gate(data, results, args.fail_on_regression, args.fail_on_domain_regression)):
        print("regression check failed:\n" + "\n".join(f"  {w}" for w in why), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
