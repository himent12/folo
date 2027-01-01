"""Training callbacks: their order, what they are told, and the loggers against stand-ins for W&B, MLflow and ClearML."""

from __future__ import annotations

import json, sys, types, unittest, warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import _helpers
import folo
from folo._training import _CHOICES, public_settings
from folo.callbacks import (
    ClearmlCallback, CsvCallback, MlflowCallback, TrainCallback, TrainEpoch, TrainRun, WandbCallback, _Followers,
)

VAL = {"map50": 0.5, "map50_95": 0.25, "precision": 0.75, "recall": 0.5, "per_class": [], "best_f1_conf": 0.4}
SCALARS = {
    "train/box_loss": 1.5, "train/cls_loss": 0.5, "train/dfl_loss": 0.25, "metrics/precision": 0.75, "metrics/recall": 0.5,
    "metrics/mAP50": 0.5, "metrics/mAP50-95": 0.25,
}


def started(epochs: int = 3) -> Dict[str, Any]: return {"event": "status", "status": "running", "error": None, "epochs": epochs, "steps_per_epoch": 2}


def step(number: int, epoch: int = 1) -> Dict[str, Any]:
    loss = {"box": 1.0, "cls": None, "dfl": 0.5, "total": 2.0}
    return {"event": "step", "epoch": epoch, "step": number, "lr": 0.01 / number, "loss": loss, "imgs_per_s": 9.0, "eta_s": 4.0}


def epoch(number: int, score: Optional[float] = 0.25, **changes: Any) -> Dict[str, Any]:
    loss = {"box": 1.5, "cls": 0.5, "dfl": 0.25, "total": 9.0}
    return {"event": "epoch", "epoch": number, "train_loss": loss, "val": {**VAL, "map50_95": score}, "duration_s": 2.5, **changes}


def task_epoch(number: int, task: str, score: Optional[float] = 0.125) -> Dict[str, Any]:
    """What a run of a segmentation or pose model reports. Its boxes get worse with every epoch."""
    record, own = epoch(number, 0.5 / number), {"map50": 0.375, "map50_95": score, "map_per_iou": [0.375, 0.0], "recall": 0.625, "per_class": []}
    record["train_loss"].update({"mask_bce": 0.75, "mask_dice": 0.875} if task == "masks" else {"keypoint": 3.0, "visibility": 0.0625})
    record["val"][task] = own
    return record


# The numbers of a task next to those of its boxes, by the key of its record: losses, then accuracy.
TASK_SCALARS = {
    "masks": ({"train/seg_loss": 0.75, "train/dice_loss": 0.875}, {"metrics/mAP50(M)": 0.375, "metrics/mAP50-95(M)": 0.125, "metrics/AR50-95(M)": 0.625}),
    "keypoints": ({"train/pose_loss": 3.0, "train/kobj_loss": 0.0625}, {"metrics/mAP50(P)": 0.375, "metrics/mAP50-95(P)": 0.125, "metrics/AR50-95(P)": 0.625}),
}


def outcome(status: str = "completed", weights: Optional[Path] = None) -> folo.TrainResult:
    return folo.TrainResult("run", None if weights is None else str(weights), None, None, status, 3, 3)


class Diary(TrainCallback):
    """Writes down what it is told, and fails where it is asked to."""

    def __init__(self, name: str = "", log: Optional[List[Any]] = None, fails: str = "") -> None:
        self.name, self.log, self.fails = name, [] if log is None else log, fails

    def note(self, what: str, *details: Any) -> None:
        self.log.append((self.name + what, *details))
        if what == self.fails: raise KeyError(self.name + what)

    def on_train_start(self, run: TrainRun) -> None: self.note("start", run.epochs, run.steps_per_epoch)
    def on_step_end(self, run: TrainRun, step: Any) -> None: self.note("step", step.step)
    def on_val_end(self, run: TrainRun, metrics: folo.ValMetrics) -> None: self.note("val", metrics.map50_95)
    def on_epoch_end(self, run: TrainRun, epoch: TrainEpoch) -> None: self.note("epoch", epoch.epoch, len(run.history))
    def on_train_end(self, run: TrainRun) -> None: self.note("end", run.status)


def feed(callbacks: List[TrainCallback], *records: Dict[str, Any], run: Optional[TrainRun] = None) -> _Followers:
    followers = _Followers(callbacks, run or TrainRun(model="folo-n", name="exp", settings={"epochs": 3, "lr0": 0.01}))
    for record in records: followers.handle(record)
    return followers


class TestOrder(unittest.TestCase):
    def test_every_call_in_order(self) -> None:
        log: List[Any] = []
        run = TrainRun()
        followers = feed([Diary("a.", log), Diary("b.", log)], {"event": "log", "message": "hi"}, started(), step(1), epoch(1, 0.3), run=run)
        self.assertEqual(log, [
            ("a.start", 3, 2), ("b.start", 3, 2), ("a.step", 1), ("b.step", 1), ("a.val", 0.3), ("a.epoch", 1, 1), ("b.val", 0.3), ("b.epoch", 1, 1),
        ])
        for record in (epoch(2, 0.4), epoch(3, 0.4)): followers.handle(record)
        self.assertEqual((run.best.epoch if run.best else None, run.status, run.result), (2, "running", None))
        del log[:]
        followers.finish(outcome())
        self.assertEqual((log, run.status), ([("a.end", "completed"), ("b.end", "completed")], "completed"))

    def test_what_a_step_and_an_epoch_hold(self) -> None:
        run = TrainRun()
        feed([TrainCallback()], started(), step(2), epoch(1), run=run)
        last, first = run.last_step, run.history[0]
        assert last is not None
        self.assertEqual((last.epoch, last.step, last.lr, last.images_per_second, last.eta_s), (1, 2, 0.005, 9.0, 4.0))
        self.assertNotEqual(last.loss["cls"], last.loss["cls"], "a loss that is no number")
        self.assertEqual((first.train_loss["total"], first.duration_s, first.scalars()), (9.0, 2.5, {**SCALARS, "lr": 0.005}))
        self.assertEqual(TrainEpoch.from_dict(epoch(1)).scalars(), SCALARS)

    def test_an_epoch_without_accuracy_is_never_the_best(self) -> None:
        run = TrainRun()
        followers = feed([Diary()], started(), epoch(1, None), run=run)
        self.assertIsNone(run.best)
        for number, score in ((2, 0.1), (3, None), (4, 0.3)): followers.handle(epoch(number, score))
        self.assertIs(run.best, run.history[3])

    def test_the_learning_rate_is_from_the_same_epoch(self) -> None:
        run = TrainRun()
        feed([Diary()], started(), epoch(1), step(4, epoch=2), epoch(2), epoch(3), run=run)
        self.assertEqual([e.lr for e in run.history], [None, 0.0025, None])
        self.assertNotIn("lr", run.history[2].scalars())

    def test_an_exception_ends_those_that_have_started(self) -> None:
        for fails, ended in (("start", ["a.end"]), ("epoch", ["a.end", "b.end"])):
            log: List[Any] = []
            followers = feed([Diary("a.", log), Diary("b.", log, fails)])
            with self.subTest(fails):
                with self.assertRaises(KeyError) as caught:
                    for record in (started(), epoch(1)): followers.handle(record)
                followers.fail(caught.exception)
                self.assertEqual([entry for entry in log if "end" in entry[0]], [(name, "failed") for name in ended])
                self.assertIs(followers.run.error, caught.exception)
        followers = feed([Diary()], started())
        followers.fail(KeyboardInterrupt())
        self.assertEqual(followers.callbacks[0].log[-1], ("end", "stopped"))  # type: ignore[attr-defined]

    def test_a_run_that_never_started_ends_nothing(self) -> None:
        diary = Diary()
        feed([diary], {"event": "log"}).fail(folo.FoloCliError("no dataset", exit_code=2))
        self.assertEqual(diary.log, [])

    def test_all_are_ended_when_one_fails_at_the_end(self) -> None:
        log: List[Any] = []
        callbacks: List[TrainCallback] = [Diary("a.", log, "end"), Diary("b.", log)]
        with self.assertRaisesRegex(KeyError, "a.end"): feed(callbacks, started()).finish(outcome())
        self.assertEqual(log[-1], ("b.end", "completed"))
        with self.assertWarnsRegex(RuntimeWarning, "failed at the end of the run: KeyError"): feed(callbacks, started()).fail(OSError())

    def test_an_interrupt_at_the_end_does_not_skip_the_others(self) -> None:
        class Interrupted(TrainCallback):
            def on_train_end(self, run: TrainRun) -> None: raise KeyboardInterrupt

        diary = Diary()
        with self.assertRaises(KeyboardInterrupt): feed([Interrupted(), diary], started()).finish(outcome())
        # A program may catch the error of the first one and go on, but not the interrupt.
        with self.assertRaises(KeyboardInterrupt): feed([Diary(fails="end"), Interrupted()], started()).finish(outcome())
        with self.assertWarnsRegex(RuntimeWarning, "KeyboardInterrupt"): feed([Interrupted(), diary], started()).fail(OSError())
        self.assertEqual([entry for entry in diary.log if entry[0] == "end"], [("end", "completed"), ("end", "failed")])

    def test_wrong_callbacks_are_refused(self) -> None:
        for wrong, why in ((Diary, r"make an object of it with \(\)"), (print, "derive its class")):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, why): _Followers([wrong], TrainRun())  # type: ignore[list-item]


_PROGRAM = f'''
import json, pathlib, sys
here = pathlib.Path(__file__).resolve().parent
say = lambda record: print(json.dumps(record), flush=True)
if "--name=broken" in sys.argv: say({started()!r}); say(dict(error=dict(code="invalid_config", message="bad data"))); sys.exit(2)
for record in ({started(1)!r}, {step(1)!r}, {epoch(1)!r}): say(record)
say(dict(event="done", status="completed", run_dir=str(here), weights=dict(best=str(here / "best.folo"))))
'''


class TestTraining(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("callbacks")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)
        _helpers.write_folo_header(self.tmp / "best.folo")
        self.model = folo.Folo(_helpers.write_folo_header(self.tmp / "mine.folo"), device="cpu", cli=_helpers.write_program(self.tmp / "folo", _PROGRAM))

    def test_train_calls_them_and_returns_the_same_result(self) -> None:
        diary, events, seen = Diary(), [], []

        class Last(TrainCallback):
            def on_train_end(self, run: TrainRun) -> None: seen.append((run, self_model.weights))

        self_model = self.model
        result = self.model.train(
            "secret.yaml", epochs=1, name="exp", lora_rank=8, lora_target=["neck", "http://10.0.0.1/key"], csv=True, webhook="http://10.0.0.1/key", optimizer="musgd", patience=5,
            token="t0ken", overrides={"momentum": 0.9, "distill": {"teacher": "a/b.folo"}, "note": "private"}, callbacks=iter([diary, Last()]),
            on_event=events.append, verbose=False,
        )
        self.assertEqual([entry[0] for entry in diary.log], ["start", "step", "val", "epoch", "end"])
        self.assertEqual(len(events), 4)
        run, weights = seen[0]
        self.assertIs(run.result, result)
        self.assertEqual((weights, result.lora_adapter), (self.tmp / "best.folo", None))  # It has switched to the new weights already.
        # No path, address, password or name of a dataset.
        self.assertEqual((run.model, run.name, run.resumed, run.settings), ("", "exp", False, {
            "epochs": 1, "device": "cpu", "lora_rank": 8, "lora_target": "custom", "csv": True, "optimizer": "musgd", "patience": 5,
            "momentum": 0.9,
        }))

    def test_only_known_layers_of_lora_are_shown(self) -> None:
        for target, want in (
            ("all_linear", {"lora_target": "all_linear"}), ("a/b", {"lora_target": "custom"}), (["neck"], {"lora_target": "custom"}),
            ({"custom_patterns": ["a/b"]}, {"lora_target": "custom"}), (None, {}),
        ):
            self.assertEqual(public_settings({"lora_target": target, "head": {"a": "b"}, "webhook": "http://10.0.0.1"}), want)

    def test_only_known_choices_are_shown(self) -> None:
        for device in ("auto", "cpu", "gpu", "gpu:all", "gpu:0,1"): self.assertEqual(public_settings({"device": device}), {"device": device})
        address = "http://10.0.0.1/key"
        self.assertEqual(public_settings({**dict.fromkeys(_CHOICES, address), "device": address, f"project={address}": 5}), {"lora_target": "custom"})
        self.assertEqual(public_settings({"device": "gpu:0\nkey", "optimizer": "sgd ", "batch": "auto", "epochs": 3}), {"batch": "auto", "epochs": 3})

    def test_the_known_choices_are_those_of_the_program(self) -> None:
        if (cli := _helpers.find_folo_cli()) is None: self.skipTest("no built folo program")
        args = {arg["name"]: arg["possible_values"] for arg in folo._cli.run_cli(["train"], cli=str(cli), prefix=("describe",))[-1]["args"]}
        for name in ("recipe", "optimizer", "head", "lr_schedule", "cache"):
            self.assertEqual(sorted(_CHOICES[name]), sorted(text for value in args[name] for text in (value["value"], *value["aliases"])), name)

    def test_a_resumed_run_shows_no_device_that_it_does_not_use(self) -> None:
        diaries = [Diary(), Diary(), Diary()]
        runs: List[TrainRun] = []
        for diary in diaries: diary.on_train_end = runs.append  # type: ignore[method-assign]
        self.model.train(resume="last.folo", callbacks=[diaries[0]], verbose=False)
        self.model.train(resume="last.folo", device="gpu:1", callbacks=[diaries[1]], verbose=False)
        self.model.train("data.yaml", callbacks=[diaries[2]], verbose=False)
        self.assertEqual([run.settings for run in runs], [{}, {"device": "gpu:1"}, {"device": "cpu"}])

    def test_a_resumed_run_names_its_model_from_the_folder_too(self) -> None:
        run = self.tmp / "run"
        (run / "weights").mkdir(parents=True)
        _helpers.write_folo_header(run / "weights" / "last.folo", arch="folo-s")
        runs: List[TrainRun] = []
        diary = Diary()
        diary.on_train_end = runs.append  # type: ignore[method-assign]
        for resume in (run, run / "weights" / "last.folo", self.tmp / "missing"): self.model.train(resume=resume, callbacks=[diary], verbose=False)
        self.assertEqual([run.model for run in runs], ["folo-s", "folo-s", ""])

    def test_a_failed_run_ends_them_and_raises_its_error(self) -> None:
        diary = Diary(fails="end")
        with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(folo.FoloCliError, "bad data"):
            self.model.train("data.yaml", name="broken", callbacks=[diary], verbose=False)
        self.assertEqual(diary.log, [("start", 3, 2), ("end", "failed")])
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "make an object"): self.model.train("data.yaml", callbacks=[Diary])  # type: ignore[list-item]


class TestARealRun(unittest.TestCase):
    def test_a_lora_run_that_a_callback_stops_goes_on_after_its_checkpoint(self) -> None:
        if (made := _helpers.synthetic_run()) is None: self.skipTest("no built folo program")
        tmp = _helpers.make_temp_dir("lora")
        self.addCleanup(_helpers.remove_temp_dir, tmp)
        weights, first, second = tmp / "run" / "weights", Diary(fails="epoch"), Diary(fails="epoch")
        log = CsvCallback(tmp / "log.csv")
        with folo.Folo(made.model, device="cpu", cli=_helpers.find_folo_cli()) as model:
            # Far more epochs than it can finish until it is asked to stop.
            with self.assertRaisesRegex(KeyError, "epoch"):
                model.train(made.dataset, epochs=500, batch=2, imgsz=64, project=tmp, name="run", lora_rank=2, lora_alpha=4.0, lora_target=["neck"],
                            csv=True, callbacks=[log, first], verbose=False)
            self.assertTrue((weights / "best.lora.folo").is_file())
            with self.assertRaisesRegex(KeyError, "epoch"): model.train(resume=weights / "last.folo", callbacks=[log, second], verbose=False)
            self.assertEqual(model.weights, made.model)
        for diary in (first, second): self.assertEqual([diary.log[0][:2], diary.log[-1]], [("start", 500), ("end", "failed")])
        self.assertEqual(first.log[-2], ("epoch", 1, 1))
        self.assertGreater(second.log[-2][1], 1)
        settings = json.loads((tmp / "run" / "config.json").read_text(encoding="utf-8"))
        settings = settings.get("train", settings)
        self.assertEqual([settings[key] for key in ("lora_rank", "lora_alpha", "lora_target")], [2, 4.0, {"custom_patterns": ["neck"]}])
        # The callback has the numbers that the program writes, apart from the time, and the learning rate of each group.
        mine, theirs = ([line.split(",") for line in path.read_text().splitlines()] for path in (tmp / "log.csv", tmp / "run" / "results.csv"))
        self.assertEqual((mine[0][:9], [row[0] for row in mine]), (theirs[0][:9], ["epoch", "1", str(second.log[-2][1])]))
        rows = {row[0]: row for row in theirs}
        for row in mine[1:]:
            for a, b in zip(row[2:9], rows[row[0]][2:9]): self.assertAlmostEqual(float(a), float(b), places=5)


class Packages(unittest.TestCase):
    """``mock`` stands in for the packages, so nothing is installed, sent or written."""

    def package(self, name: str, **contents: Any) -> Any:
        module = types.ModuleType(name)
        for key, value in contents.items(): setattr(module, key, value)
        patch = mock.patch.dict(sys.modules, {name: module})
        patch.start()
        self.addCleanup(patch.stop)
        return module

    def mlflow(self, active: Any = None) -> Any:
        names = ("set_tracking_uri", "set_experiment", "start_run", "log_params", "log_metrics", "log_artifact", "end_run")
        return self.package("mlflow", active_run=mock.Mock(return_value=active), **{name: mock.Mock() for name in names})


class TestLoggers(Packages):
    """What the packages get."""

    def test_a_missing_package_says_how_to_install_it(self) -> None:
        for name, make in (("wandb", WandbCallback), ("mlflow", MlflowCallback), ("clearml", ClearmlCallback)):
            with mock.patch.dict(sys.modules, {name: None}), self.assertRaisesRegex(folo.FoloMissingToolError, f"needs {name}: pip install {name}"): make()
            # The folder that W&B writes its logs to can be imported like a package.
            with mock.patch.dict(sys.modules, {name: types.ModuleType(name)}), self.assertRaisesRegex(folo.FoloMissingToolError, name): make()

    def test_wandb(self) -> None:
        run = mock.Mock(id="r1")
        wandb = self.package("wandb", run=None, init=mock.Mock(return_value=run), Artifact=mock.Mock())
        logger = WandbCallback("shapes", config={"note": "x"}, upload_weights=True, mode="offline")
        wandb.init.assert_not_called()
        feed([logger], started(), step(1), epoch(1), epoch(2, train_loss={"box": None})).finish(outcome(weights=Path("best.folo")))
        wandb.init.assert_called_once_with(
            project="shapes", name="exp", mode="offline", config={"model": "folo-n", "epochs": 3, "lr0": 0.01, "note": "x"})
        self.assertEqual(run.define_metric.call_args_list[-1], mock.call("lr", step_metric="epoch"))
        self.assertEqual(run.log.call_args_list[0], mock.call({"epoch": 1, **SCALARS, "lr": 0.01}))
        self.assertNotIn("train/box_loss", run.log.call_args_list[1].args[0])  # Not a number.
        wandb.Artifact.return_value.add_file.assert_called_once_with("best.folo")
        run.finish.assert_called_once_with(exit_code=0)
        feed([WandbCallback()], started()).fail(OSError())
        self.assertEqual(run.finish.call_args, mock.call(exit_code=1))

    def test_wandb_uses_a_run_that_is_active(self) -> None:
        run = mock.Mock()
        wandb = self.package("wandb", run=run, init=mock.Mock())
        feed([WandbCallback()], started(), epoch(1)).finish(outcome())
        wandb.init.assert_not_called()
        run.finish.assert_not_called()
        run.log_artifact.assert_not_called()
        self.assertEqual((run.config.update.call_count, run.log.call_count), (1, 1))

    def test_mlflow(self) -> None:
        mlflow = self.mlflow()
        for status, want in (("completed", "FINISHED"), ("stopped", "KILLED")):
            feed([MlflowCallback("shapes", tracking_uri="file:x")], started(), step(1, epoch=4), epoch(4)).finish(outcome(status, Path("best.folo")))
            self.assertEqual(mlflow.end_run.call_args, mock.call(want))
        feed([MlflowCallback(name="mine", upload_weights=True, tags={"mlflow.user": "me"})], started()).fail(OSError())
        self.assertEqual((mlflow.end_run.call_args, mlflow.start_run.call_args), (mock.call("FAILED"), mock.call(run_name="mine", tags={"mlflow.user": "me"})))
        self.assertEqual((mlflow.set_experiment.call_args, mlflow.set_tracking_uri.call_args), (mock.call("shapes"), mock.call("file:x")))
        self.assertEqual(mlflow.log_params.call_args, mock.call({"model": "folo-n", "epochs": 3, "lr0": 0.01}))
        self.assertEqual(mlflow.log_metrics.call_args, mock.call({**SCALARS, "lr": 0.01}, step=4))
        mlflow.log_artifact.assert_not_called()  # Not asked for, or there are no weights.
        mlflow.log_params.side_effect = OSError("full")
        ended = mlflow.end_run.call_count
        with self.assertRaisesRegex(OSError, "full"): feed([MlflowCallback()], started())
        self.assertEqual(mlflow.end_run.call_count, ended + 1)

    def test_mlflow_uses_a_run_that_is_active(self) -> None:
        mlflow = self.mlflow(active=object())
        mlflow.log_params.side_effect = ValueError("epochs is 5 already")
        with self.assertWarnsRegex(RuntimeWarning, "epochs is 5 already"):
            feed([MlflowCallback("other", upload_weights=True)], started(), epoch(1)).finish(outcome(weights=Path("best.folo")))
        self.assertEqual([f.call_count for f in (mlflow.start_run, mlflow.set_experiment, mlflow.end_run, mlflow.log_metrics)], [0, 0, 0, 1])
        mlflow.log_artifact.assert_called_once_with("best.folo", "weights")

    def test_clearml(self) -> None:
        for active in (False, True):
            task, kind = mock.Mock(), mock.Mock()
            kind.current_task.return_value, kind.init.return_value = task if active else None, task
            self.package("clearml", Task=kind)
            feed([ClearmlCallback("shapes", upload_weights=True)], started(), epoch(1)).finish(outcome(weights=Path("best.folo")))
            self.assertEqual(task.connect.call_args, mock.call({"model": "folo-n", "epochs": 3, "lr0": 0.01}, name="FOLO"))
            points = [tuple(c.kwargs.values()) for c in task.get_logger().report_scalar.call_args_list]
            self.assertEqual((points[0], points[-1], len(points)), (("train", "box_loss", 1.5, 1), ("metrics", "mAP50-95", 0.25, 1), 7))
            task.upload_artifact.assert_called_once_with("best", artifact_object="best.folo")
            self.assertEqual((kind.init.call_count, task.close.call_count, task.mark_failed.call_count), (0, 0, 0) if active else (1, 1, 0))
        kind.current_task.return_value = None
        feed([ClearmlCallback(name="mine", auto_connect_frameworks=False)], started()).fail(OSError())
        kind.init.assert_called_with(project_name="folo", task_name="mine", auto_connect_frameworks=False)
        task.mark_failed.assert_called_once_with(force=True)

    def test_other_names_of_our_options_are_refused(self) -> None:
        self.mlflow()
        self.package("clearml", Task=mock.Mock())
        for make, options, why in (
            (MlflowCallback, {"run_name": "mine"}, "give name= instead of run_name="), (ClearmlCallback, {"task_name": "mine"}, "give name= instead of task_name="),
            (ClearmlCallback, {"project_name": "mine"}, "give project= instead of project_name="),
        ):
            with self.subTest(why), self.assertRaisesRegex(folo.FoloInvalidConfigError, why): make(**options)

    def test_a_logger_that_breaks_does_not_end_the_training(self) -> None:
        run = mock.Mock()
        self.package("wandb", run=None, init=mock.Mock(return_value=run))
        run.log.side_effect = [OSError("offline")] * 5 + [None] * 9
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            followers = feed([WandbCallback()], started(), *(epoch(n) for n in range(1, 8)))
        self.assertEqual(len(caught), 3)
        self.assertRegex(str(caught[2].message), "WandbCallback failed, and training goes on: OSError.*not reported")
        # The epochs that are missing come first, in their order.
        self.assertEqual([c.args[0]["epoch"] for c in run.log.call_args_list], [1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7])
        run.log.side_effect = OSError("offline")
        with self.assertWarnsRegex(RuntimeWarning, "offline"):
            for n in range(8, 13): followers.handle(epoch(n))
        with self.assertWarnsRegex(RuntimeWarning, "offline"): followers.finish(outcome())  # However many there were before.
        run.finish.assert_called_once()  # It is closed all the same.

    def test_warnings_that_are_errors_change_nothing(self) -> None:
        run = mock.Mock()
        self.package("wandb", run=None, init=mock.Mock(return_value=run))
        run.log.side_effect = [OSError("offline"), OSError("offline"), None, None]
        with warnings.catch_warnings(), self.assertLogs("folo", "WARNING") as logs:
            warnings.simplefilter("error")
            feed([Diary(fails="end"), WandbCallback()], started(), epoch(1), epoch(2)).fail(OSError())
        self.assertEqual([record.getMessage().split(":")[0] for record in logs.records], [
            "WandbCallback failed, and training goes on", "WandbCallback failed, and training goes on", "a callback failed at the end of the run"])
        run.finish.assert_called_once_with(exit_code=1)

    def test_an_interrupt_in_the_last_report_still_closes_the_run(self) -> None:
        run = mock.Mock()
        self.package("wandb", run=None, init=mock.Mock(return_value=run))
        run.log.side_effect = [OSError("offline"), KeyboardInterrupt]
        with self.assertWarns(RuntimeWarning): followers = feed([WandbCallback()], started(), epoch(1))
        with self.assertRaises(KeyboardInterrupt): followers.finish(outcome())
        run.finish.assert_called_once_with(exit_code=0)

    def test_a_logger_that_cannot_start_stops_the_run(self) -> None:
        self.package("wandb", run=None, init=mock.Mock(side_effect=PermissionError("not logged in")))
        with self.assertRaisesRegex(PermissionError, "not logged in"): feed([WandbCallback()], started())

    def test_a_run_that_cannot_be_set_up_is_ended(self) -> None:
        run, task, mlflow = mock.Mock(), mock.Mock(), self.mlflow()
        self.package("wandb", run=None, init=mock.Mock(return_value=run))
        self.package("clearml", Task=mock.Mock(current_task=mock.Mock(return_value=None), init=mock.Mock(return_value=task)))
        for broken in (run.define_metric, task.connect, mlflow.log_params): broken.side_effect = OSError("full")
        for ending in (run.finish, task.mark_failed, mlflow.end_run): ending.side_effect = OSError("gone")  # The first error counts.
        for make in (WandbCallback, ClearmlCallback, MlflowCallback):
            with self.assertRaisesRegex(OSError, "full"): feed([make()], started())
        run.finish.assert_called_once_with(exit_code=1)
        task.mark_failed.assert_called_once_with(force=True)
        task.close.assert_called_once_with()  # Although it could not be marked.
        mlflow.end_run.assert_called_once_with("FAILED")

    def test_a_run_of_the_user_stays_open_when_it_cannot_be_set_up(self) -> None:
        run, task = mock.Mock(), mock.Mock()
        self.package("wandb", run=run, init=mock.Mock())
        self.package("clearml", Task=mock.Mock(current_task=mock.Mock(return_value=task)))
        run.define_metric.side_effect = task.connect.side_effect = OSError("full")
        for make in (WandbCallback, ClearmlCallback):
            with self.assertRaisesRegex(OSError, "full"): feed([make()], started())
        self.assertEqual((run.finish.call_count, task.mark_failed.call_count, task.close.call_count), (0, 0, 0))


class TestTaskRuns(Packages):
    """Runs of segmentation and pose models: every logger gets the numbers of the masks or keypoints next to those of the boxes."""

    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("task-runs")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)

    def each(self) -> List[Tuple[Dict[str, Any], Dict[str, float]]]:
        """The first epoch of a run of each task, and every number of it: first the losses, then the accuracy."""
        boxes = {**SCALARS, "metrics/mAP50-95": 0.5}
        parts = [{name: value for name, value in boxes.items() if name.startswith(kind)} for kind in ("train", "metrics")]
        return [(task_epoch(1, task), {**parts[0], **losses, **parts[1], **accuracy}) for task, (losses, accuracy) in TASK_SCALARS.items()]

    def test_the_numbers_of_an_epoch(self) -> None:
        for record, scalars in self.each():
            run, metrics = TrainRun(), []
            diary = Diary()
            diary.on_val_end = lambda run, own: metrics.append(own)  # type: ignore[method-assign]
            feed([diary], {**started(), "steps_per_epoch": None}, record, run=run)
            self.assertEqual((run.history[0].scalars(), run.last_step, run.history[0].train_loss["total"]), (scalars, None, 9.0))
            own = folo.TaskMetrics(0.375, 0.125, 0.625, (0.375, 0.0))
            self.assertEqual((metrics[0].masks, metrics[0].keypoints), (own, None) if "masks" in record["val"] else (None, own))
            self.assertEqual((metrics[0].map50_95, metrics[0].fitness), (0.5, 0.125))
            record["train_loss"]["aux"] = 0.5  # Only models on a v2 detector have it.
            self.assertEqual(TrainEpoch.from_dict(record).scalars(), {**scalars, "train/aux_loss": 0.5})

    def test_the_best_epoch_is_that_of_the_masks_or_keypoints(self) -> None:
        for task in TASK_SCALARS:
            run = TrainRun()
            feed([Diary()], started(), task_epoch(1, task, None), *(task_epoch(n, task, score) for n, score in ((2, 0.1), (3, 0.3), (4, 0.2))), run=run)
            self.assertEqual(run.best and run.best.epoch, 3, "the boxes of the second epoch are better")

    def test_wandb(self) -> None:
        for record, scalars in self.each():
            wandb = self.package("wandb", run=None, init=mock.Mock(), Artifact=mock.Mock())
            feed([WandbCallback()], started(), record).finish(outcome())
            wandb.init.return_value.log.assert_called_once_with({"epoch": 1, **scalars})

    def test_mlflow_gets_names_that_it_takes(self) -> None:
        for record, scalars in self.each():
            mlflow = self.mlflow()
            feed([MlflowCallback()], started(), record).finish(outcome())
            sent = mlflow.log_metrics.call_args.args[0]
            self.assertEqual(sent, {name.translate({40: None, 41: None}): value for name, value in scalars.items()})
            self.assertIn("metrics/mAP50-95M" if "masks" in record["val"] else "metrics/mAP50-95P", sent)
            for name in sent: self.assertRegex(name, r"^[/\w.\- ]*$")  # The rule of MLflow.

    def test_clearml(self) -> None:
        for record, scalars in self.each():
            task = mock.Mock()
            self.package("clearml", Task=mock.Mock(**{"current_task.return_value": None, "init.return_value": task}))
            feed([ClearmlCallback()], started(), record).finish(outcome())
            points = [tuple(c.kwargs.values()) for c in task.get_logger().report_scalar.call_args_list]
            self.assertEqual(points, [(*name.split("/"), value, 1) for name, value in scalars.items()])

    def test_csv(self) -> None:
        for record, scalars in self.each():
            path = self.tmp / "run.csv"
            feed([CsvCallback(path)], started(), record, {**record, "epoch": 2})
            rows = [line.split(",") for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows, [["epoch", "time", *scalars], ["1", "2.5", *map(str, scalars.values())], ["2", "5.0", *map(str, scalars.values())]])

    def test_the_settings_name_the_task(self) -> None:
        cli = _helpers.write_program(self.tmp / "folo", _PROGRAM)
        _helpers.write_folo_header(self.tmp / "best.folo")
        for weights, options, want in (("segment", {}, "segment"), ("pose", {}, "pose"), (None, {"task": "pose"}, "pose"), (None, {}, None), (None, {"task": "http://10.0.0.1/key"}, None)):
            with self.subTest(weights, **options):
                diary, runs = Diary(), []
                diary.on_train_end = runs.append  # type: ignore[method-assign]
                source = "folo2-n" if weights is None else _helpers.write_folo_header(self.tmp / f"{weights}.folo", task=weights)
                folo.Folo(source, pretrained=weights is not None, device="cpu", cli=cli).train("data.yaml", callbacks=[diary], verbose=False, **options)  # type: ignore[arg-type]
                self.assertEqual(runs[0].settings.get("task"), want)


class TestCsv(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("csv")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)
        self.path = self.tmp / "logs" / "run.csv"

    def rows(self) -> List[List[str]]: return [line.split(",") for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_one_row_per_epoch(self) -> None:
        followers = feed([CsvCallback(self.path)], started(), step(1), epoch(1))
        self.assertEqual(self.rows(), [["epoch", "time", *SCALARS, "lr"], ["1", "2.5", *map(str, SCALARS.values()), "0.01"]])
        followers.handle(epoch(2, train_loss={"box": None, "cls": 1, "dfl": 1}))
        followers.finish(outcome())
        self.assertEqual((self.rows()[2][:3], len(self.rows())), (["2", "5.0", "nan"], 3))
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["run.csv"])

    def test_the_epoch_that_another_callback_stops_at_is_not_missing(self) -> None:
        stop, logger = Diary(fails="epoch"), CsvCallback(self.path)
        followers = feed([stop, logger], started())
        with self.assertRaises(KeyError) as caught: followers.handle(epoch(1))
        followers.fail(caught.exception)
        self.assertEqual([row[0] for row in self.rows()], ["epoch", "1"])

    def test_a_new_run_starts_over_and_a_resumed_one_goes_on(self) -> None:
        feed([CsvCallback(self.path)], started(), *(epoch(n) for n in (1, 2, 3)))
        with open(self.path, "a", encoding="utf-8") as file: file.write("4,x")  # Cut off.
        feed([CsvCallback(self.path)], started(), epoch(3, 0.9), epoch(4), run=TrainRun(resumed=True))
        self.assertEqual([(row[0], row[1], row[8]) for row in self.rows()[1:]], [("1", "2.5", "0.25"), ("2", "5.0", "0.25"), ("3", "7.5", "0.9"), ("4", "10.0", "0.25")])
        feed([CsvCallback(self.path)], started(), epoch(1))
        self.assertEqual(len(self.rows()), 2)

    def test_a_locked_file_gets_its_rows_later(self) -> None:
        followers = feed([CsvCallback(self.path)], started(), epoch(1))
        with mock.patch("folo.callbacks.os.replace", side_effect=PermissionError("open in another program")), self.assertWarns(RuntimeWarning):
            followers.handle(epoch(2))
        self.assertEqual((len(self.rows()), len(list(self.path.parent.iterdir()))), (2, 1))
        followers.finish(outcome())
        self.assertEqual([row[0] for row in self.rows()], ["epoch", "1", "2"])

    def test_another_file_is_not_replaced(self) -> None:
        self.path.parent.mkdir()
        for text in (b"image,label\na.jpg,1\n", b"\x00\x01\x02", b"\xff\xfe,\n"):
            self.path.write_bytes(text)
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "not a log of a training run"): feed([CsvCallback(self.path)], started())
            self.assertEqual(self.path.read_bytes(), text)


if __name__ == "__main__":
    unittest.main()
