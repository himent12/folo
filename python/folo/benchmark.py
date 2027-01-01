"""Exports a model, runs every format on the same images, and compares accuracy, size and speed (`Folo.benchmark`)."""

from __future__ import annotations

import statistics
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from ._ffi import PathLike, _is_strict_int
from .errors import FoloError, FoloMissingToolError, _invalid_config
from .export_formats import _size, get_format
from .types import ValMetrics

if TYPE_CHECKING:
    from .model import Folo

#: The formats that this package can run, and the packages that each of them needs.
RUNNABLE: Dict[str, Tuple[str, ...]] = {
    "folo": (), "onnx": ("numpy", "PIL", "onnxruntime"), "openvino": ("numpy", "PIL", "openvino"),
    "tensorrt": ("numpy", "PIL", "tensorrt", "polygraphy"),
}
_WARMUP, _SAMPLES = 3, 8


@dataclass(frozen=True)
class BenchmarkRow:
    """What one format measured. A format that could not run has an ``error`` and no numbers.

    One that ran on other images or labels than the split has keeps its numbers, and the ``error`` says so.
    """

    format: str
    #: Size of the exported file or folder in millions of bytes.
    size_mb: Optional[float] = None
    #: Median time of one image from pixels to boxes, and the part of it that the network took.
    latency_ms: Optional[float] = None
    inference_ms: Optional[float] = None
    map50: Optional[float] = None
    map50_95: Optional[float] = None
    #: ``map50_95`` minus that of the ``.folo`` weights. Negative means that the export lost accuracy.
    delta_map_vs_folo: Optional[float] = None
    #: Whether the format ran on every image and label of the split, and its accuracy is within the tolerance of the weights.
    validated: bool = False
    device: str = ""
    #: Where the export is, when it was kept.
    path: Optional[str] = None
    error: Optional[str] = None
    metrics: Optional[ValMetrics] = field(default=None, repr=False)


_COLUMNS = ("format", "size_mb", "latency_ms", "inference_ms", "map50", "map50_95", "delta_map_vs_folo", "validated", "device", "error")


@dataclass(frozen=True)
class BenchmarkReport:
    """The table that :meth:`folo.Folo.benchmark` returns, with one row per format and the weights first."""

    rows: Tuple[BenchmarkRow, ...]
    data: str
    split: str
    imgsz: int
    images: int
    tolerance: float

    def __iter__(self) -> Iterator[BenchmarkRow]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, key: Union[int, str]) -> BenchmarkRow:
        """A row by its position or by the name of its format."""
        if isinstance(key, int):
            return self.rows[key]
        name = get_format(key).name
        for row in self.rows:
            if row.format == name:
                return row
        raise KeyError(key)

    @property
    def passed(self) -> bool:
        """Whether every format ran and kept its accuracy, for a check before a deployment."""
        return all(row.validated for row in self.rows)

    def summary(self) -> List[Dict[str, Any]]:
        """One dictionary per format, ready for JSON."""
        rows = [asdict(replace(row, metrics=None)) for row in self.rows]
        for row in rows:
            del row["metrics"]
        return rows

    def to_df(self) -> Any:
        """The table as a ``pandas.DataFrame``."""
        try:
            import pandas
        except ImportError as exc:
            raise FoloMissingToolError("BenchmarkReport.to_df() needs pandas: pip install pandas") from exc
        return pandas.DataFrame(self.summary())

    def __str__(self) -> str:
        head = f"{self.data} ({self.split}, {self.images} images, {self.imgsz} px, tolerance {self.tolerance:g} mAP50-95)"
        table = [_COLUMNS, *(tuple(_cell(name, getattr(row, name)) for name in _COLUMNS) for row in self.rows)]
        # A column that says nothing in any row is left out.
        used = [i for i, name in enumerate(_COLUMNS) if any(row[i] for row in table[1:])]
        widths = [max(len(row[i]) for row in table) for i in used]
        lines = ("  ".join(row[i].ljust(width) for i, width in zip(used, widths)).rstrip() for row in table)
        return "\n".join((head, *lines))


def _cell(name: str, value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:+.4f}" if name == "delta_map_vs_folo" else f"{value:.4f}" if name.startswith("map") else f"{value:.2f}"
    return " ".join(str(value).split())


def run_benchmark(
    model: Folo, weights: Path, data: PathLike, *, formats: Optional[Sequence[str]], split: Optional[str], imgsz: Optional[int],
    batch: Optional[int], half: bool, runs: int, tolerance: float, output: Optional[PathLike], verbose: bool,
) -> BenchmarkReport:
    """See :meth:`folo.Folo.benchmark`."""
    from ._dataset import load_split
    from ._draw import _pillow

    names = _formats(formats)
    if not _is_strict_int(runs) or runs < 1:
        raise _invalid_config(f"runs must be an integer of at least 1, got {runs!r}")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0.0 <= tolerance <= 1.0:
        raise _invalid_config(f"tolerance must be a number in 0..=1, got {tolerance!r}")
    _pillow()  # Pictures are decoded before they are timed. Without it, this fails here and not after a long validation.
    chosen = split if split is not None else "val"
    dataset = load_split(data, chosen, cli=model._program)
    whole = len(dataset.images), sum(len(image.classes) for image in dataset.images)
    if not whole[1]:
        raise _invalid_config(f"the {chosen} split of {data} has no labels, so there is no accuracy to compare")
    pictures = [image.path for image in dataset.images[:_SAMPLES]]
    side = imgsz if imgsz is not None else model._imgsz if model._imgsz is not None else model.info.imgsz

    # The weights run as the exports do: whole square canvas, plain suppression. So a difference is the runtime's.
    metrics = model.val(data, split=chosen, imgsz=side, batch=batch, preset="fast", verbose=verbose)
    detector: Any = model.detector
    total, network = _time(lambda image: detector.predict(image, preset="fast", rect=False, imgsz=side), pictures, runs)
    rows = [_judged(BenchmarkRow(
        "folo", _size(weights) / 1e6, total, network, metrics.map50, metrics.map50_95, device=model.info.device, path=str(weights),
        metrics=metrics,
    ), metrics, whole, tolerance)]
    with tempfile.TemporaryDirectory(prefix="folo-benchmark-") as temporary:
        folder = Path(output) if output is not None else Path(temporary)
        for name in names[1:]:
            try:
                row = _measure(model, name, folder, weights, data, chosen, side, batch, half, pictures, runs, verbose)
            except (FoloError, OSError) as exc:  # One format that does not work leaves the others to compare.
                rows.append(BenchmarkRow(name, error=str(exc)))
                continue
            rows.append(_judged(replace(row, path=row.path if output is not None else None), metrics, whole, tolerance))
    return BenchmarkReport(tuple(rows), str(data), chosen, side, len(dataset.images), float(tolerance))


def _judged(row: BenchmarkRow, weights: ValMetrics, whole: Tuple[int, int], tolerance: float) -> BenchmarkRow:
    """The row with its difference to the weights, and whether that counts: only if both saw the ``whole`` split."""
    assert row.metrics is not None
    seen, theirs = ((metrics.raw.get("images"), metrics.raw.get("boxes")) for metrics in (row.metrics, weights))
    delta = row.metrics.map50_95 - weights.map50_95
    if seen != whole:
        why = f"measured on {seen[0]} images with {seen[1]} labels, but the split has {whole[0]} with {whole[1]}"
        return replace(row, delta_map_vs_folo=delta, error=why)
    return replace(row, delta_map_vs_folo=delta, validated=theirs == whole and abs(delta) <= tolerance)


def _formats(formats: Optional[Sequence[str]]) -> List[str]:
    """The formats to compare, with the weights first because the others are compared with them."""
    from ._converters import _has_module

    if formats is None:
        return [name for name, needs in RUNNABLE.items() if all(map(_has_module, needs)) and get_format(name).available]
    if isinstance(formats, str):
        raise _invalid_config(f"formats must be a list of names, such as [{formats!r}]")
    names = [get_format(name).name for name in formats]
    if unable := sorted(set(names) - set(RUNNABLE)):
        raise _invalid_config(f"{', '.join(unable)} cannot run in Python here: benchmark() takes {', '.join(RUNNABLE)}")
    return list(dict.fromkeys(("folo", *names)))


def _measure(
    model: Folo, name: str, folder: Path, weights: Path, data: PathLike, split: str, imgsz: int, batch: Optional[int], half: bool,
    pictures: Sequence[str], runs: int, verbose: bool,
) -> BenchmarkRow:
    from .runtimes import ExportedDetector

    target = folder / f"{weights.stem}{get_format(name).suffix}"
    exported = model.export(name, target, half=half, imgsz=imgsz, verbose=verbose)
    with ExportedDetector(target, model.device, names=model.names) as detector:
        record = detector.validate(data, split=split, batch=batch, cli=model._program)
        total, network = _time(lambda image: detector.predict(image, preset="fast"), pictures, runs)
        device = detector.info.device
    metrics = ValMetrics.from_dict(record)
    size = sum(_size(Path(file)) for file in getattr(exported, "files", ()) or (target,))
    return BenchmarkRow(name, size / 1e6, total, network, metrics.map50, metrics.map50_95, device=device, path=str(target), metrics=metrics)


def _time(predict: Callable[[Any], Any], pictures: Sequence[str], runs: int) -> Tuple[float, float]:
    """The median milliseconds of a call, and of the network in it. Files are decoded before, and the first calls dropped."""
    from ._draw import open_rgb

    images = [open_rgb(path) for path in pictures]
    totals, networks = [], []
    for i in range(-_WARMUP, runs):
        started = time.perf_counter()
        result = predict(images[i % len(images)])
        if i >= 0:
            totals.append((time.perf_counter() - started) * 1e3)
            networks.append(result.timing.inference_ms)
    return statistics.median(totals), statistics.median(networks)


__all__ = ("BenchmarkReport", "BenchmarkRow")
