"""Follows a training run from Python: a base class for your own callbacks, and ready ones for W&B, MLflow, ClearML and CSV.

>>> from folo import Folo
>>> from folo.callbacks import TrainCallback, WandbCallback
>>> class Best(TrainCallback):
...     def on_epoch_end(self, run, epoch):
...         print(epoch.epoch, epoch.metrics.map50_95, "new best" if epoch is run.best else "")
>>> Folo("folo-n").train("data.yaml", callbacks=[Best(), WandbCallback("shapes")])      # doctest: +SKIP
"""

from __future__ import annotations

import contextlib
import csv
import logging
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from ._converters import load_package
from .errors import FoloMissingToolError, _invalid_config
from .types import ValMetrics, _number

if TYPE_CHECKING:
    from ._ffi import PathLike
    from .types import TrainResult

# The loss terms of every model, and what YOLO tools call them. Others are those of a task, or `aux` of a v2 detector.
_LOSSES = ("box", "cls", "dfl", "total")
_LOSS_NAMES = {"mask_bce": "seg", "mask_dice": "dice", "keypoint": "pose", "visibility": "kobj"}
# How many failures in a row a logger reports. A service that is gone for good would fill the screen.
_MAX_WARNINGS = 3


def _losses(record: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    return {name: _number((record or {}).get(name)) for name in dict.fromkeys((*_LOSSES, *(record or ())))}


@dataclass(frozen=True)
class TrainStep:
    """One batch of training images. A fast run reports only some of them, about ten per second.

    It is not always an update of the weights: the optimizer waits for about 64 images (the training key ``nbs``), which are
    four batches of 16. So do not count steps to drive a schedule of your own.
    """

    #: The epoch that the batch belongs to, from 1.
    epoch: int
    #: Number of the batch in the whole run, from 1.
    step: int
    lr: float
    #: Losses of this batch: ``box``, ``cls``, ``dfl`` and their weighted sum ``total``.
    loss: Mapping[str, float]
    images_per_second: float
    #: Estimated seconds until the run ends.
    eta_s: float

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> TrainStep:
        """Reads a ``step`` record of ``folo train --json``."""
        return cls(
            int(record.get("epoch", 0)), int(record.get("step", 0)), _number(record.get("lr")), _losses(record.get("loss")),
            _number(record.get("imgs_per_s")), _number(record.get("eta_s")),
        )


@dataclass(frozen=True)
class TrainEpoch:
    """One finished epoch with its validation. Its checkpoint is on disk."""

    #: Number of the epoch, from 1.
    epoch: int
    #: Mean losses of the training images: ``box``, ``cls``, ``dfl`` and their weighted sum ``total``. A segmentation model
    #: also has ``mask_bce`` and ``mask_dice``, and a pose model ``keypoint`` and ``visibility``.
    train_loss: Mapping[str, float]
    #: Accuracy on the validation images, with ``masks`` or ``keypoints`` for such a model. ``per_class`` has class ids and no
    #: names yet.
    metrics: ValMetrics
    #: Seconds for training and validation.
    duration_s: float
    #: Learning rate of the last batch that the run reported in this epoch, if any.
    lr: Optional[float] = None

    @classmethod
    def from_dict(cls, record: Mapping[str, Any], lr: Optional[float] = None) -> TrainEpoch:
        """Reads an ``epoch`` record of ``folo train --json``."""
        return cls(
            int(record["epoch"]), _losses(record.get("train_loss")), ValMetrics.from_dict(record["val"]), _number(record.get("duration_s")), lr,
        )

    def scalars(self) -> Dict[str, float]:
        """Every number under the name that YOLO tools use, such as ``train/box_loss`` and ``metrics/mAP50-95``.

        Those of masks end in ``(M)`` and those of keypoints in ``(P)``, as in ``metrics/mAP50-95(M)``.
        """
        val = self.metrics
        named = {f"train/{_LOSS_NAMES.get(name, name)}_loss": value for name, value in self.train_loss.items() if name != "total"}
        named.update({
            "metrics/precision": val.precision, "metrics/recall": val.recall, "metrics/mAP50": val.map50, "metrics/mAP50-95": val.map50_95,
        })
        for tag, own in (("(M)", val.masks), ("(P)", val.keypoints)):
            if own is not None:  # YOLO tools have no average recall. Their `recall` is another number.
                named.update({f"metrics/mAP50{tag}": own.map50, f"metrics/mAP50-95{tag}": own.map50_95, f"metrics/AR50-95{tag}": own.recall})
        return named if self.lr is None else {**named, "lr": self.lr}


class TrainRun:
    """What is known about a run. Every call of every callback gets the same object, and it grows with the run."""

    def __init__(self, *, model: str = "", name: Optional[str] = None, settings: Optional[Mapping[str, Any]] = None, resumed: bool = False) -> None:
        """:meth:`folo.Folo.train` makes one per run."""
        #: The architecture, such as ``folo-n``. Empty if the weights file does not say.
        self.model = model
        #: The ``name`` that was given to the run.
        self.name = name
        #: The numbers, switches and choices that ``train`` was called with. Paths, addresses and the dataset are left out.
        self.settings: Dict[str, Any] = dict(settings or {})
        #: Whether the run continues a checkpoint.
        self.resumed = resumed
        #: Epochs of the whole run, and batches per epoch. Known from the start of training.
        self.epochs = self.steps_per_epoch = 0
        #: The epochs so far. A resumed run starts with the first one that it trains.
        self.history: List[TrainEpoch] = []
        #: The newest batch that was reported.
        self.last_step: Optional[TrainStep] = None
        #: ``running``, then ``completed``, ``stopped`` or ``failed``.
        self.status = "running"
        #: Why the run failed.
        self.error: Optional[BaseException] = None
        #: What :meth:`folo.Folo.train` returns, once the run has ended without an error.
        self.result: Optional[TrainResult] = None

    @property
    def best(self) -> Optional[TrainEpoch]:
        """The epoch with the highest mAP50-95 so far, the first one of equals. An epoch without that number is never the best.

        For a segmentation or pose model that is the number of its masks or keypoints, which also picks the best weights.
        """
        measured = (epoch for epoch in self.history if math.isfinite(epoch.metrics.fitness))
        return max(measured, key=lambda epoch: epoch.metrics.fitness, default=None)


class TrainCallback:
    """Gets called while :meth:`folo.Folo.train` runs. Override the methods that you need.

    The calls come from the thread that called ``train``, in the order of the list of callbacks. Training goes on
    meanwhile, but waits when a callback stays far behind.

    An exception from a callback stops the run after its current batch, and ``train`` raises it. ``on_train_end`` is
    called in every case for each callback whose ``on_train_start`` returned.
    """

    def on_train_start(self, run: TrainRun) -> None:
        """The dataset and the model are ready, and training starts."""

    def on_step_end(self, run: TrainRun, step: TrainStep) -> None:
        """A batch was trained. Called up to about ten times per second, so a fast run skips some.

        Runs of segmentation and pose models only report their epochs, so they never call it.
        """

    def on_val_end(self, run: TrainRun, metrics: ValMetrics) -> None:
        """The validation of an epoch ended. ``on_epoch_end`` follows at once."""

    def on_epoch_end(self, run: TrainRun, epoch: TrainEpoch) -> None:
        """An epoch was trained, validated and saved. ``run.history`` has it already."""

    def on_train_end(self, run: TrainRun) -> None:
        """The run ended. ``run.status`` says how, and ``run.result`` or ``run.error`` has the outcome."""


class _Followers:
    """The callbacks of one run, fed with the records of ``folo train --json``."""

    def __init__(self, callbacks: Iterable[TrainCallback], run: TrainRun) -> None:
        self.callbacks, self.run = tuple(callbacks), run
        for callback in self.callbacks:
            if not isinstance(callback, TrainCallback):
                hint = "make an object of it with ()" if isinstance(callback, type) else "derive its class from folo.callbacks.TrainCallback"
                raise _invalid_config(f"callbacks holds {callback!r}: {hint}")
        self._begun = False
        self._started: List[TrainCallback] = []

    def handle(self, record: Mapping[str, Any]) -> None:
        """Passes one record on."""
        if not self.callbacks:
            return
        run, kind = self.run, record.get("event")
        if kind == "status" and record.get("status") == "running":
            run.epochs, run.steps_per_epoch = int(record.get("epochs") or 0), int(record.get("steps_per_epoch") or 0)
            self._begin()
        elif kind == "step":
            self._begin()
            run.last_step = step = TrainStep.from_dict(record)
            for callback in self.callbacks:
                callback.on_step_end(run, step)
        elif kind == "epoch":
            self._begin()
            step_of_it = run.last_step if run.last_step is not None and run.last_step.epoch == int(record["epoch"]) else None
            epoch = TrainEpoch.from_dict(record, None if step_of_it is None else step_of_it.lr)
            run.history.append(epoch)
            for callback in self.callbacks:
                callback.on_val_end(run, epoch.metrics)
                callback.on_epoch_end(run, epoch)

    def _begin(self) -> None:
        if self._begun:
            return
        self._begun = True
        for callback in self.callbacks:
            callback.on_train_start(self.run)
            self._started.append(callback)

    def finish(self, result: TrainResult) -> None:
        """Ends every callback, and then raises the first exception of one. Ctrl+C goes before errors, which a caller may catch."""
        self.run.status, self.run.result = result.status, result
        if errors := self._end():
            raise next((error for error in errors if not isinstance(error, Exception)), errors[0])

    def fail(self, error: BaseException) -> None:
        """Ends every callback after an error, which the caller raises. So an exception of a callback is only a warning."""
        self.run.status, self.run.error = "stopped" if isinstance(error, KeyboardInterrupt) else "failed", error
        for problem in self._end():
            _warn(f"a callback failed at the end of the run: {problem!r}", stacklevel=5)

    def _end(self) -> List[BaseException]:
        started, self._started = self._started, []
        errors: List[BaseException] = []
        for callback in started:
            try:
                callback.on_train_end(self.run)
            except BaseException as exc:  # Also Ctrl+C: the others still have to close what they opened.
                errors.append(exc)
        return errors


def _warn(message: str, stacklevel: int) -> None:
    """Warns, and never raises. A program can turn warnings into errors, but these come while something else is finished."""
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=stacklevel)
    except RuntimeWarning:
        logging.getLogger("folo").warning("%s", message)


# --- Loggers --------------------------------------------------------------------------------------------------------

class _Logger(TrainCallback):
    """Passes the epochs on to somewhere else.

    It has to work when training starts, so that no long run goes unrecorded by mistake. After that a failure is only a
    warning, and the epoch is tried again after the next one: a broken connection must not end the training.
    """

    _upload = False

    def on_train_start(self, run: TrainRun) -> None:
        """Opens the log. An exception stops the run."""
        self._logged = 0  # How many epochs of `run.history` are done.
        self._failures = 0
        self._own = False
        try:
            self._open(run)
        except BaseException:  # `on_train_end` will not be called, so what was opened has to end here.
            if self._own:
                with contextlib.suppress(Exception):
                    self._stop("failed")
            raise

    def on_epoch_end(self, run: TrainRun, epoch: TrainEpoch) -> None:
        """Logs the losses, the accuracy and the learning rate."""
        self._try(lambda: self._catch_up(run))

    def on_train_end(self, run: TrainRun) -> None:
        """Logs what is still missing, also an epoch at which a callback before this one stopped the run, and closes the log."""
        self._failures = 0  # The last report counts, however many there were.
        try:
            self._try(lambda: self._catch_up(run))
        finally:  # Also after Ctrl+C.
            self._try(lambda: self._close(run))

    def _catch_up(self, run: TrainRun) -> None:
        while self._logged < len(run.history):
            self._log(run.history[self._logged])
            self._logged += 1

    def _try(self, action: Callable[[], None]) -> None:
        try:
            action()
            self._failures = 0
        except Exception as exc:
            self._failures += 1
            if self._failures <= _MAX_WARNINGS:
                more = "" if self._failures < _MAX_WARNINGS else " More failures in a row are not reported."
                _warn(f"{type(self).__name__} failed, and training goes on: {exc!r}.{more}", stacklevel=3)

    def _open(self, run: TrainRun) -> None:
        raise NotImplementedError

    def _log(self, epoch: TrainEpoch) -> None:
        raise NotImplementedError

    def _upload_weights(self, path: str) -> None:
        raise NotImplementedError

    def _close(self, run: TrainRun) -> None:
        try:
            if self._upload and run.result is not None and run.result.best_weights:
                self._upload_weights(run.result.best_weights)
        finally:
            if self._own:
                self._stop(run.status)

    def _stop(self, status: str) -> None:
        """Ends what `_open` has started. It sets `_own` as soon as there is something to end."""
        raise NotImplementedError


def _package(name: str, needs: str, user: _Logger) -> Any:
    cause: Optional[ImportError] = None
    try:
        # A folder `wandb` with the logs of earlier runs can be imported too, and is empty.
        if hasattr(package := load_package(name), needs):
            return package
    except ImportError as exc:
        if exc.name is not None and exc.name.split(".")[0] != name:
            raise  # It is installed, but something that it needs is not.
        cause = exc
    raise FoloMissingToolError(f"{type(user).__name__} needs {name}: pip install {name}", code="missing_tool") from cause


def _refuse(options: Mapping[str, Any], **ours: str) -> None:
    """Options of a package that have another name here. They would be replaced without a word."""
    for name, our in ours.items():
        if name in options:
            raise _invalid_config(f"give {our}= instead of {name}=")


def _finite(epoch: TrainEpoch) -> Dict[str, float]:
    """The numbers that a service can draw."""
    return {name: value for name, value in epoch.scalars().items() if math.isfinite(value)}


class WandbCallback(_Logger):
    """Logs a run to Weights & Biases. Needs ``wandb`` and its login.

    A W&B run that is active already is used and stays open. Otherwise the callback starts one, and ends it with the training.

    It sends the settings, losses and accuracy, but no path, dataset name or error message. The weights are only sent with
    ``upload_weights=True``. W&B itself also records the machine and the output of the program, unless its settings say no.
    """

    def __init__(
        self, project: str = "folo", *, name: Optional[str] = None, config: Optional[Mapping[str, Any]] = None,
        upload_weights: bool = False, **init: Any,
    ) -> None:
        """``name`` is by default that of the training run. ``config`` adds to the settings. ``init`` goes to ``wandb.init``."""
        self._wandb = _package("wandb", "init", self)
        self._init = {**init, "project": project, "name": name}
        self._config, self._upload = dict(config or {}), upload_weights

    def _open(self, run: TrainRun) -> None:
        config = {"model": run.model, **run.settings, **self._config}
        if self._wandb.run is None:
            self._run = self._wandb.init(**{**self._init, "name": self._init["name"] or run.name}, config=config)
            self._own = True
        else:
            self._run = self._wandb.run
            self._try(lambda: self._run.config.update(config, allow_val_change=True))
        # Epochs are the x axis. The run's own step counts every call of `log`, also those of others.
        self._run.define_metric("epoch")
        for group in ("train/*", "metrics/*", "lr"):
            self._run.define_metric(group, step_metric="epoch")

    def _log(self, epoch: TrainEpoch) -> None:
        self._run.log({"epoch": epoch.epoch, **_finite(epoch)})

    def _upload_weights(self, path: str) -> None:
        artifact = self._wandb.Artifact(f"{self._run.id}-weights", type="model")
        artifact.add_file(path)
        self._run.log_artifact(artifact)

    def _stop(self, status: str) -> None:
        self._run.finish(exit_code=1 if status == "failed" else 0)


class MlflowCallback(_Logger):
    """Logs a run to MLflow. Needs ``mlflow``, and without a ``tracking_uri`` its own settings say where to.

    An MLflow run that is active already is used and stays open. Otherwise the callback starts one, and ends it with the training.

    It sends the settings, losses and accuracy, but no path, dataset name or error message. The weights are only sent with
    ``upload_weights=True``. MLflow itself also records the path of the program, its git repository and commit, and your
    login name, unless ``tags`` has other values: ``MlflowCallback(tags={"mlflow.source.name": "train", "mlflow.user": "me"})``.
    """

    def __init__(
        self, experiment: Optional[str] = None, *, name: Optional[str] = None, tracking_uri: Optional[str] = None,
        params: Optional[Mapping[str, Any]] = None, upload_weights: bool = False, **start: Any,
    ) -> None:
        """``name`` is by default that of the training run. ``params`` adds to the settings. ``start`` goes to ``mlflow.start_run``."""
        _refuse(start, run_name="name")
        self._mlflow = _package("mlflow", "start_run", self)
        self._experiment, self._name, self._uri, self._start = experiment, name, tracking_uri, start
        self._params, self._upload = dict(params or {}), upload_weights

    def _open(self, run: TrainRun) -> None:
        params = {"model": run.model, **run.settings, **self._params}
        if self._mlflow.active_run() is None:
            if self._uri is not None:
                self._mlflow.set_tracking_uri(self._uri)
            if self._experiment is not None:
                self._mlflow.set_experiment(self._experiment)
            self._mlflow.start_run(**{**self._start, "run_name": self._name or run.name})
            self._own = True
            self._mlflow.log_params(params)
        else:  # It may have a parameter of the same name, which MLflow does not change.
            self._try(lambda: self._mlflow.log_params(params))

    def _log(self, epoch: TrainEpoch) -> None:
        # MLflow refuses names with parentheses. YOLO tools leave them out here too: `metrics/mAP50-95M`.
        self._mlflow.log_metrics({name.replace("(", "").replace(")", ""): v for name, v in _finite(epoch).items()}, step=epoch.epoch)

    def _upload_weights(self, path: str) -> None:
        self._mlflow.log_artifact(path, "weights")

    def _stop(self, status: str) -> None:
        self._mlflow.end_run({"completed": "FINISHED", "stopped": "KILLED"}.get(status, "FAILED"))


class ClearmlCallback(_Logger):
    """Logs a run to ClearML. Needs ``clearml`` and its settings (``clearml-init``).

    A ClearML task that is active already is used and stays open. Otherwise the callback starts one, and ends it with the training.

    It sends the settings, losses and accuracy, but no path, dataset name or error message. The weights are only sent with
    ``upload_weights=True``. ClearML itself also records the program, its arguments and its output, unless ``init`` says no.
    """

    def __init__(
        self, project: str = "folo", *, name: Optional[str] = None, config: Optional[Mapping[str, Any]] = None,
        upload_weights: bool = False, **init: Any,
    ) -> None:
        """``name`` is by default that of the training run. ``config`` adds to the settings. ``init`` goes to ``Task.init``."""
        _refuse(init, project_name="project", task_name="name")
        self._task_type = _package("clearml", "Task", self).Task
        self._init = {**init, "project_name": project, "task_name": name}
        self._config, self._upload = dict(config or {}), upload_weights

    def _open(self, run: TrainRun) -> None:
        config = {"model": run.model, **run.settings, **self._config}
        self._task = self._task_type.current_task()
        if self._task is None:
            self._task = self._task_type.init(**{**self._init, "task_name": self._init["task_name"] or run.name or run.model or "folo"})
            self._own = True
        self._task.connect(config, name="FOLO")

    def _log(self, epoch: TrainEpoch) -> None:
        logger = self._task.get_logger()
        for name, value in _finite(epoch).items():
            title, _, series = name.partition("/")
            logger.report_scalar(title=title, series=series or title, value=value, iteration=epoch.epoch)

    def _upload_weights(self, path: str) -> None:
        self._task.upload_artifact("best", artifact_object=path)

    def _stop(self, status: str) -> None:
        try:
            if status == "failed":
                self._task.mark_failed(force=True)
        finally:
            self._task.close()


class CsvCallback(_Logger):
    """Writes one row per epoch to a CSV file of your choice, with the column names that YOLO tools use.

    ``epoch`` and ``time`` come first, where ``time`` is the training time so far in seconds. The file is complete after
    every epoch. For a ``results.csv`` in the folder of the run, use ``train(..., csv=True)`` instead.
    """

    def __init__(self, path: PathLike) -> None:
        """A new run replaces a file of an earlier one. A resumed run keeps the rows of the epochs that it continues from."""
        self._path = Path(os.fsdecode(path))

    def _open(self, run: TrainRun) -> None:
        self._rows: List[Tuple[int, float, Dict[str, str]]] = []
        self._earlier: List[Tuple[int, float, Dict[str, str]]] = []
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            return
        with open(self._path, newline="", encoding="utf-8", errors="replace") as file:
            table = csv.DictReader(file)
            try:
                known = list(table.fieldnames or ["epoch", "time"])[:2] == ["epoch", "time"]
                rows = list(table) if known else []
            except csv.Error:
                known = False
            if not known:
                raise _invalid_config(f"{self._path} exists and is not a log of a training run: choose another name")
            for row in rows:
                try:
                    self._earlier.append((int(row["epoch"]), float(row["time"]), {k: v for k, v in row.items() if k and v is not None}))
                except (TypeError, ValueError):
                    continue  # Half a row, of a program that was killed.

    def _log(self, epoch: TrainEpoch) -> None:
        if not self._rows:  # Only now it is known where the run begins: at 1, or after its checkpoint.
            self._rows = [row for row in self._earlier if row[0] < epoch.epoch]
        if not self._rows or self._rows[-1][0] != epoch.epoch:  # Else the last try has added it.
            seconds = (self._rows[-1][1] if self._rows else 0.0) + (epoch.duration_s if math.isfinite(epoch.duration_s) else 0.0)
            self._rows.append((epoch.epoch, seconds, {name: str(value) for name, value in epoch.scalars().items()}))
        columns = list(dict.fromkeys(["epoch", "time", *(name for *_, values in self._rows for name in values)]))
        # Written next to it and then moved, so that the file is never half there, also while something reads it.
        partial = self._path.with_name(f"{self._path.name}.{os.getpid()}.part")
        try:
            with open(partial, "w", newline="", encoding="utf-8") as file:
                table = csv.DictWriter(file, columns, lineterminator="\n")
                table.writeheader()
                table.writerows({**values, "epoch": number, "time": round(seconds, 3)} for number, seconds, values in self._rows)
            os.replace(partial, self._path)
        finally:
            partial.unlink(missing_ok=True)


__all__ = (
    "TrainCallback", "TrainRun", "TrainStep", "TrainEpoch", "WandbCallback", "MlflowCallback", "ClearmlCallback", "CsvCallback",
)
