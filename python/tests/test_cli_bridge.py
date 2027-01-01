"""``val``, ``train``, downloads and int8 export through a stub ``folo`` program that speaks the ``--json`` protocol."""

from __future__ import annotations

import contextlib, json, os, subprocess, sys, unittest, warnings
from itertools import product
from typing import Any, Dict, List, cast
from unittest import mock

import _helpers
import folo
from folo import _cli
from folo._ffi import _platform_lib_name
from folo._video import track_flags
from folo._weights import resolve_weights
from folo.benchmark import _measure
from folo.model import _tracker_settings

# Logs its arguments, then answers like the real program. `--name` picks what a training run does.
_STUB = r'''
import json, os, pathlib, signal, sys, time
here, args = pathlib.Path(__file__).resolve().parent, sys.argv[1:]
with open(here / "calls.jsonl", "a") as log: log.write(json.dumps(args) + "\n")
say = lambda **record: print(json.dumps(record), flush=True)
flags = dict(a[2:].split("=", 1) for a in args if a.startswith("--") and "=" in a)
METRICS = dict(map50=0.5, map50_95=0.25, precision=0.75, recall=0.5)
if args[0] == "describe":
    say(args=[dict(name="cos_lr", long="--cos-lr", type="boolean"), dict(name="mosaic_p", long="--mosaic", type="number"),
              dict(name="square", long="--square", type="boolean")])
elif args[0] == "val":
    print("not a record")
    print("reading labels", file=sys.stderr)
    say(**METRICS, best_f1_conf=0.4, per_class=[{"class": 1, "name": "dog", **METRICS}], images=4)
elif args[:2] == ["weights", "pull"]:
    if args[2] != "folo-n":
        say(error=dict(code="weights_not_found", message="no such weights", hint="see the list"))
        sys.exit(3)
    path = pathlib.Path(os.environ["FOLO_WEIGHTS_DIR"]) / "folo-n.folo"
    path.write_bytes((here / "model.folo").read_bytes())
    say(event="progress", bytes=1)
    say(event="done", path=str(path))
elif args[0] == "quantize":
    pathlib.Path(flags["output"]).write_bytes(b"int8")
    say(source=flags["model"], arch="folo-n")
elif args[0] == "predict":
    stopped, endless, frame = [], args[1].endswith("endless.mp4"), 0
    if endless: signal.signal(signal.SIGINT, lambda *_: stopped.append(1))
    box = dict(x1=1, y1=2, x2=11, y2=22, score=0.5, name="dog", **{"class": 1})
    while not stopped and (endless or frame < 2):
        say(event="prediction", frame=frame, source_frame=frame * 2, source=args[1], width=40, height=30, device="cpu", dtype="f32",
            timing=dict(total_ms=2.0), boxes=[dict(box, track_id=7, age=frame, hits=1)] if "--track" in args else [box],
            **(dict(frame_index=frame) if "--track" in args else {}),
            **(dict(dropped=3) if args[1].startswith("https:") and "--every-frame" not in args else {}))
        frame += 1
        if not endless: say(event="error", source=args[1], source_frame=frame, error=dict(code="image_decode_failed", message="bad frame"))
    if stopped: (here / "stopped").touch()
    say(event="done", frames=frame)
elif args[0] == "train":
    mode, run = flags.get("name"), here / "run"
    if mode == "crash":
        print("note: some advice\nout of memory", file=sys.stderr)
        sys.exit(1)
    if mode == "silent": sys.exit(0)
    stopped = []
    if mode == "long": signal.signal(signal.SIGINT, lambda *_: stopped.append(1))
    say(event="step", epoch=1, step=1, group=getattr(os, "getpgrp", int)())
    if mode == "long":
        while not stopped: time.sleep(0.005)
        # More than a pipe holds: a parent that stops reading would leave this waiting.
        for step in range(3000): say(event="step", epoch=1, step=step, padding="x" * 60)
        (here / "stopped").write_text(str(len(stopped)))
        sys.exit(0)
    run.mkdir(exist_ok=True)
    for name in ("best.folo", "last.folo"): (run / name).write_bytes((here / "model.folo").read_bytes())
    say(event="epoch", epoch=1, val=METRICS)
    say(event="done", status="completed", run_dir=str(run), epochs=1, epochs_completed=1, early_stopped=False,
        best=dict(epoch=1, map50_95=0.25), best_metrics={**METRICS, "per_class": [{"class": 0, **METRICS}]},
        weights=dict(best=str(run / "best.folo"), last=str(run / "last.folo")))
'''


# The stub is a batch file there, and those ask whether to end instead of passing the signal on.
needs_signals = unittest.skipIf(sys.platform == "win32", "a batch file does not pass signals on")


class TestCliBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("cli")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)
        self.addCleanup(_cli._switches.cache_clear)
        self.weights = _helpers.write_folo_header(self.tmp / "model.folo")
        self.cli = _helpers.write_program(self.tmp / "folo", _STUB)
        self.model = folo.Folo(self.weights, device="cpu", cli=self.cli)

    def calls(self) -> List[List[str]]:
        return [json.loads(line) for line in (self.tmp / "calls.jsonl").read_text().splitlines()]

    def test_val_passes_the_model_settings_and_reads_the_metrics(self) -> None:
        metrics = self.model.val("data.yaml", imgsz=320, conf=0.01, coco=True, split=None)
        self.assertIsInstance(metrics, folo.ValMetrics)
        self.assertEqual((metrics.map50, metrics.map50_95, metrics.precision, metrics.recall), (0.5, 0.25, 0.75, 0.5))
        self.assertEqual((metrics.per_class[0].class_id, metrics.per_class[0].name, metrics.raw["images"]), (1, "dog", 4))
        self.assertEqual(self.calls(), [[
            "val", f"--model={self.weights}", "--data=data.yaml", "--device=cpu", "--precision=f32", "--imgsz=320", "--conf=0.01",
            "--coco", "--json",
        ]])

    def test_train_reports_events_and_switches_to_the_best_weights(self) -> None:
        events: List[Dict[str, Any]] = []
        result = self.model.train("data.yaml", epochs=1, batch="auto", recipe="finetune", cos_lr=True, on_event=events.append,
                                  overrides={"mosaic": 0.5, "note": "a b", "freeze": True, "scales": [1, 2]}, verbose=False)
        self.assertEqual([e["event"] for e in events], ["step", "epoch", "done"])
        self.assertEqual((result.status, result.epochs_completed, result.best_epoch, len(result.history)), ("completed", 1, 1, 1))
        self.assertEqual((result.run_dir, result.best_weights), (str(self.tmp / "run"), str(self.tmp / "run" / "best.folo")))
        # The run names no classes in its metrics, so they come from the weights.
        assert result.metrics is not None
        self.assertEqual((result.metrics.map50, result.metrics.per_class[0].name), (0.5, "cat"))
        self.assertEqual(self.model.weights, self.tmp / "run" / "best.folo")
        self.assertEqual(self.calls(), [[
            "train", f"--weights={self.weights}", "--data=data.yaml", "--epochs=1", "--batch=auto", "--recipe=finetune",
            "--device=cpu", "--set=mosaic=0.5", "--set=note=a b", "--set=freeze=true", "--set=scales=[1, 2]", "--cos-lr", "--json",
        ]])

    def test_lora_and_trackers_are_training_keys(self) -> None:
        train = lambda **options: self.model.train("data.yaml", verbose=False, **options)
        (self.tmp / "run").mkdir()
        (self.tmp / "run" / "best.lora.folo").touch()
        result = train(lora_rank=8, lora_alpha=4, lora_target=["neck", "backbone.*.cv1"], lora_train_bn=True, lora_save_adapter=False,
                       csv=True, tensorboard=False, jsonl=True, webhook="http://127.0.0.1:9000/folo", overrides={"momentum": 0.9})
        self.assertEqual(result.lora_adapter, str(self.tmp / "run" / "best.lora.folo"))
        train(lora_target="all_conv1x1", overrides={"lora_rank": 4})
        train(lora_rank=0)
        self.assertEqual([[a[6:] for a in call if a.startswith("--set=")] for call in self.calls()], [
            ["lora_rank=8", "lora_alpha=4", 'lora_target={"custom_patterns": ["neck", "backbone.*.cv1"]}', "lora_train_bn=true",
             "lora_save_adapter=false", "trackers.csv=true", "trackers.tensorboard=false", "trackers.jsonl=true",
             "trackers.webhook=http://127.0.0.1:9000/folo", "momentum=0.9"],
            ["lora_target=all_conv1x1", "lora_rank=4"], ["lora_rank=0"],
        ])
        for options, why in (
            ({"lora_alpha": 4, "lora_target": "all_linear"}, "`lora_alpha`, `lora_target` only applies with a lora_rank"),
            ({"lora_alpha": 4, "lora_rank": 0}, "`lora_alpha` only applies"), ({"csv": 1}, "csv must be a bool"),
            ({"lora_train_bn": "yes", "lora_rank": 8}, "lora_train_bn must be a bool"),
            ({"lora_rank": 8, "csv": True, "overrides": {"trackers.csv": False, "lora_rank": 4}}, "`lora_rank`, `trackers.csv` is set twice"),
            ({"csv": True, "overrides": {"trackers": {"csv": False, "jsonl": True}}}, "^`trackers.csv` is set twice"),
            ({"webhook": "http://127.0.0.1:9", "lora_rank": 8, "overrides": {" trackers": {"webhook": ""}, "lora_rank ": 0}}, "^`lora_rank`, `trackers.webhook` is set twice"),
            ({"lora_rank": 8, "lora_target": ["neck"], "overrides": {"lora_target": {"custom_patterns": ["a"]}}}, "^`lora_target` is set twice"),
            ({"csv": True, "overrides": {"trackers": '{"csv": false}'}}, "^`trackers.csv` is set twice"),
            ({"csv": True, "overrides": {"trackers": None}}, "^`trackers.csv` is set twice"),
            ({"overrides": {"optimizer": "a/b", " optimizer ": "auto"}}, "^`optimizer` is set twice in overrides"),
            ({"overrides": {"trackers.csv": True, "trackers": {"csv": False}}}, "^`trackers.csv` is set twice in overrides"),
            ({"overrides": {"trackers.webhook=http://a/?b": "c"}}, "cannot contain `=`"),
        ):
            with self.subTest(why), self.assertRaisesRegex(folo.FoloInvalidConfigError, why): train(**options)
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "a resumed run keeps its settings: leave `lora_rank`, `csv` out"):
            self.model.train(resume="run/last.folo", lora_rank=8, csv=True)
        self.assertEqual(len(self.calls()), 3)

    def test_train_from_scratch_and_resume_pick_their_start(self) -> None:
        scratch = folo.Folo("folo2-n", device="cpu", pretrained=False, cli=self.cli)
        self.assertIsNone(scratch.weights)
        for use in (lambda: scratch.val("data.yaml"), lambda: scratch.export("onnx"), lambda: scratch.info):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "call train\\(\\) first"): use()
        scratch.train("data.yaml", verbose=False)
        self.model.train(resume="run/last.folo", verbose=False)
        self.assertEqual(self.calls(), [
            ["train", "--model=folo2-n", "--data=data.yaml", "--device=cpu", "--json"], ["train", "--resume=run/last.folo", "--json"],
        ])
        self.assertIsNotNone(scratch.weights)
        for wrong in ({}, {"data": "data.yaml", "resume": "run"}):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "data=, or resume="): self.model.train(**wrong)
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "architecture such as"): folo.Folo("best.folo", pretrained=False)

    def test_the_weights_of_a_task_are_trained_for_it(self) -> None:
        weights = _helpers.write_folo_header(self.tmp / "seg.folo", task="segment")
        folo.Folo(weights, device="cpu", cli=self.cli).train("data.yaml", verbose=False)
        folo.Folo(weights, device="cpu", cli=self.cli).train("data.yaml", task="pose", verbose=False)  # The program says why not.
        self.model.train("data.yaml", task="segment", verbose=False)
        self.assertEqual([[a for a in call if a.startswith("--task")] for call in self.calls()], [["--task=segment"], ["--task=pose"], ["--task=segment"]])

    @needs_signals
    def test_an_exception_from_the_hook_stops_the_run_cleanly(self) -> None:
        for kind in (KeyError, KeyboardInterrupt):
            def stop(record: Dict[str, Any]) -> None:
                # Ctrl+C in a terminal reaches this program's group: the run must only get the interrupt that is sent to it.
                self.assertNotEqual(record["group"], os.getpgrp())
                raise kind("enough")

            with self.subTest(kind.__name__):
                with self.assertRaisesRegex(kind, "enough"): self.model.train("data.yaml", name="long", on_event=stop, verbose=False)
                self.assertEqual((self.tmp / "stopped").read_text(), "1", "the run could not finish its batch, or was asked twice")
                self.assertEqual(self.model.weights, self.weights)
                (self.tmp / "stopped").unlink()

    @needs_signals
    def test_a_second_interrupt_does_not_wait_for_the_run(self) -> None:
        with mock.patch.object(subprocess.Popen, "wait", side_effect=KeyboardInterrupt), mock.patch.object(subprocess.Popen, "kill", autospec=True) as kill:
            with self.assertRaises(KeyboardInterrupt): self.model.train("data.yaml", name="long", on_event=mock.Mock(side_effect=KeyError), verbose=False)
        kill.assert_called_once()
        process = kill.call_args.args[0]
        self.assertEqual(process.wait(10), 0)

    def test_failures_carry_the_code_hint_and_output(self) -> None:
        with self.assertRaisesRegex(folo.FoloCliError, "exit code 1:\nout of memory") as crash:
            self.model.train("data.yaml", name="crash", verbose=False)
        self.assertEqual(crash.exception.exit_code, 1)
        with self.assertRaisesRegex(folo.FoloError, "without a summary"): self.model.train("data.yaml", name="silent", verbose=False)
        with self.assertRaisesRegex(folo.FoloCliError, "no such weights") as missing: _cli.run_cli(["weights", "pull", "other"], cli=self.cli)
        self.assertEqual((missing.exception.code, missing.exception.hint, missing.exception.exit_code), ("weights_not_found", "see the list", 3))

    def test_false_is_only_for_switches(self) -> None:
        self.assertEqual(_cli.build_flags("train", {"cos_lr": False, "names": ["a", "b"], "gone": None}, cli=str(self.cli)), ["--names=a,b"])
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "takes a value"): _cli.build_flags("train", {"mosaic": False}, cli=str(self.cli))
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "is not an option"): _cli.build_flags("train", {"typo": False}, cli=str(self.cli))
        self.assertEqual(self.calls(), [["describe", "train", "--json"]])  # Asked once.
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "`model` is set by the model"): self.model.val("data.yaml", model="x.folo")

    def test_names_download_only_when_asked(self) -> None:
        cache = self.tmp / "cache"
        cache.mkdir()
        with mock.patch.dict(os.environ, {"FOLO_WEIGHTS_DIR": str(cache)}):
            with self.assertRaisesRegex(folo.FoloIoError, "auto_download=True"): folo.Folo("folo-n", cli=self.cli)
            self.assertFalse((self.tmp / "calls.jsonl").exists())
            self.assertEqual(folo.Folo("folo-n", auto_download=True, cli=self.cli).weights, cache / "folo-n.folo")
            # Cached now, with or without the suffix.
            self.assertEqual([resolve_weights(name) for name in ("folo-n", "folo-n.folo")], [cache / "folo-n.folo"] * 2)
            with self.assertRaisesRegex(folo.FoloCliError, "no pretrained weights") as unpublished:
                folo.Folo("folo2-s", auto_download=True, cli=self.cli)
            self.assertIn("pretrained=False", str(unpublished.exception.hint))
            for bad in ("runs/none.folo", "--help", str(self.tmp)):
                with self.assertRaises(folo.FoloIoError): folo.Folo(bad, auto_download=True, cli=self.cli)
        self.assertEqual(self.calls(), [["weights", "pull", name, "--json"] for name in ("folo-n", "folo2-s")])

    def test_a_video_is_tracked_by_the_program(self) -> None:
        with self.assertWarnsRegex(RuntimeWarning, "skipped frame 1 of clip.mp4: bad frame"):
            frames = self.model.track("clip.mp4", tracker={"track_buffer": 9, "class_aware": False}, vid_stride=2, rect=True)
        assert isinstance(frames, list)
        self.assertEqual([(f.boxes.id, f.boxes.xyxy, f.orig_shape, f.path) for f in frames], [([7], [(1.0, 2.0, 11.0, 22.0)], (30, 40), "clip.mp4")] * 2)
        self.assertIsNone(frames[1]._offered)  # The program only reports the boxes that it follows.
        self.assertEqual((frames[1].tracks.frame_id, frames[1].prediction.raw_json["source_frame"], frames[1].names), (2, 2, {0: "cat", 1: "dog"}))
        with self.assertRaisesRegex(ValueError, "save=True for an annotated video"): frames[0].plot()
        self.assertEqual(self.calls()[-1], [
            "predict", "clip.mp4", f"--model={self.weights}", "--device=cpu", "--precision=f32", "--batch=1", "--vid-stride=2",
            "--preset=balanced", "--track", "--track-buffer=9", "--track-low-thresh=0.1", "--track-new-thresh=0.6",
            "--track-class-agnostic", "--json",
        ])

    def test_video_options_mean_the_same_as_for_frames(self) -> None:
        with self.assertWarns(RuntimeWarning):
            self.model.track("rtsp://camera/1", conf=0.7, max_frames=2, save_dir=self.tmp / "out", preset=None)
            found = self.model.predict(self.tmp / "clip.MKV", conf=0.4, refine_edges=False, rect=False, save_dir=self.tmp / "out")
        assert isinstance(found, list)
        # A box under `conf` must not reach the tracker, so the thresholds move up with it.
        self.assertEqual({a for a in self.calls()[0] if "thresh" in a or "conf" in a or "save" in a}, {
            # The next 32-bit number: a box has to score over `conf`.
            "--conf=0.7", *(f"--track-{name}-thresh=0.7000000476837158" for name in ("low", "high", "new")),
            f"--save-video={self.tmp / 'out' / 'stream.mp4'}",
        })
        self.assertEqual((found[0].boxes.id, found[0].save_path), (None, str(self.tmp / "out" / "clip.mp4")))
        self.assertTrue({"--conf=0.4", "--no-refine-edges", "--square", "--preset=balanced"} <= set(self.calls()[-1]))

    def test_a_camera_that_is_faster_than_the_model_is_named_once(self) -> None:
        for options, times in (({}, 1), ({"every_frame": True}, 0)):
            with self.subTest(options), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.model.track("https://camera/mjpeg", max_frames=2, **options)
                self.assertEqual(sum("its newest frame" in str(w.message) for w in caught), times)
                self.assertEqual("--every-frame" in self.calls()[-1], bool(options))

    def test_a_video_does_not_need_the_native_library(self) -> None:
        with mock.patch("folo._ffi.FoloLib", side_effect=AssertionError("loaded")), self.assertWarns(RuntimeWarning):
            self.assertEqual(len(folo.Folo(self.weights, cli=self.cli, lib=self.tmp / "none").track("clip.mp4", conf=1.0)), 2)
        # Thresholds end at 1, so no track may ever be shown.
        self.assertTrue({"--track-low-thresh=1.0", "--track-min-hits=4294967295"} <= set(self.calls()[-1]))

    @needs_signals
    def test_leaving_a_video_early_stops_the_program(self) -> None:
        frames = self.model.track("endless.mp4", stream=True)
        self.assertFalse((self.tmp / "calls.jsonl").exists(), "nothing runs before the first frame is asked for")
        self.assertEqual([next(frames).tracks.frame_id, next(frames).tracks.frame_id], [1, 2])  # type: ignore[arg-type,union-attr]
        frames.close()  # type: ignore[union-attr]
        self.assertTrue((self.tmp / "stopped").exists())

    def test_video_calls_that_cannot_work_are_refused(self) -> None:
        for call, why in (
            (lambda: self.model.track("rtsp://camera/1"), "has no end"), (lambda: self.model.track("a.mp4", persist=True), "in one call"),
            (lambda: self.model.predict("http://camera/live?file=a.mp4"), "has no end"),
            (lambda: self.model.track("RTSP://camera/stream.mp4"), "has no end"), (lambda: self.model.predict("rtsps://camera/a.mkv"), "has no end"),
            (lambda: self.model.predict("https://camera/mjpeg"), "has no end"),
            # What the tracker refuses for frames, also when `conf` would lift both thresholds.
            (lambda: self.model.track("a.mp4", conf=0.7, tracker={"low_thresh": 0.3, "high_thresh": 0.2}), "low_thresh .* must not exceed"),
            (lambda: self.model.track("a.mp4", conf=1.5), "conf must be"),
            (lambda: self.model.predict("a.mp4", nms_kind="soft"), "`nms_kind` is not available"),
            # Whatever the value is, also one that means "off" for a switch.
            *((lambda name=name, value=value: self.model.track("a.mp4", tracker={name: value}), f"`{name}` is not available")
              for name in ("second_match_iou", "tentative_match_iou") for value in (0.3, 0, False, "x")),
            *((lambda name=name, value=value: self.model.predict("a.mp4", **{name: value}), f"`{name}` is not available")
              for name in ("nms_kind", "nms_sigma", "iou_alpha", "per_class_conf") for value in (0, False)),
            *((lambda name=name, value=value: self.model.predict("a.mp4", **{name: value}), f"`{name}` is not available")
              for name in ("conf_inclusive", "detailed_timing") for value in (True, 0, "false")),
            *((lambda source=source, value=value: self.model.track(source, tracker={"typo": value}), "unknown tracker option `typo`")
              for source in ("a.mp4", (bytes(3), 1, 1)) for value in (1, False, None)),
            (lambda: self.model.predict("a.mp4", rect="false"), "rect must be a bool"),
            (lambda: self.model.predict("a.mp4", device_id=1, save_video="x.mp4"), "`save_video` is set by"),
            (lambda: self.model.predict("a.mp4", batch=0), "batch must be"),
        ):
            with self.subTest(why), self.assertRaisesRegex(folo.FoloInvalidConfigError, why): call()
        with self.assertRaisesRegex(ValueError, "replace the input"): self.model.predict(self.tmp / "a.mp4", save_dir=self.tmp)
        with self.assertRaisesRegex(folo.FoloInvalidImageError, "as the only source") as mixed: self.model.predict(["rtsp://me:secret@camera/1"])
        self.assertNotIn("secret", str(mixed.exception))
        self.assertFalse((self.tmp / "calls.jsonl").exists())

    def test_int8_weights_are_calibrated_by_the_program(self) -> None:
        plan = self.model.export("folo", int8=True, data="data.yaml", images=16, split="val", dry_run=True)
        result = self.model.export("folo", int8=True, data="data.yaml", images=16, split="val")
        self.assertEqual((result.path, result.dtype, result.format, result.bytes), (str(self.tmp / "model-int8.folo"), "int8", "folo", 4))
        self.assertEqual(self.calls(), [[
            "quantize", f"--model={self.weights}", "--data=data.yaml", "--images=16", "--split=val", "--imgsz=64", f"--output={result.path}",
            "--json",
        ]])
        self.assertEqual(([*plan.steps[0].command[1:], "--json"], plan.ready), (self.calls()[0], True))
        wide = folo.Folo(self.weights, imgsz=1280, cli=self.cli)
        self.assertIn("--imgsz=1280", wide.export("folo", int8=True, data="data.yaml", dry_run=True).steps[0].command)
        wide._cli = self.tmp / "none"
        plan = wide.export("folo", int8=True, data="data.yaml", dry_run=True)
        self.assertEqual((plan.ready, plan.missing), (False, ("the folo program",)))
        with self.assertRaises(folo.FoloCliNotFoundError): wide.export("folo", int8=True, data="data.yaml")

    def test_finding_the_program(self) -> None:
        with self.assertRaises(folo.FoloCliNotFoundError): _cli.find_cli(self.tmp / "none")
        with mock.patch.dict(os.environ, {"FOLO_CLI": str(self.cli)}): self.assertEqual(_cli.find_cli(), str(self.cli.resolve()))
        with mock.patch.dict(os.environ, {"FOLO_CLI": "", "FOLO_LIB": "", "PATH": str(self.tmp)}), mock.patch.object(_cli, "_candidate_paths", lambda name: []), \
                mock.patch.object(_cli, "_exe_name", lambda: self.cli.name):
            self.assertEqual(_cli.find_cli(), str(self.cli.resolve()))
            self.addCleanup(os.chdir, os.getcwd())
            os.chdir(self.tmp.parent)
            os.environ["PATH"] = self.tmp.name  # A relative entry would run what the current folder holds.
            with self.assertRaisesRegex(folo.FoloCliNotFoundError, "FOLO_CLI"): _cli.find_cli()

    def test_the_program_is_from_the_build_of_the_named_library(self) -> None:
        def program(folder: str) -> str:
            path = self.tmp / folder / _cli._exe_name()
            path.parent.mkdir(parents=True)
            path.touch(0o755)
            return str(path.resolve())

        old, cargo, package = program("old"), program("new/debug"), program("package/_bin")
        for folder in ("new/debug/deps", "package/_libs", "alone"): (self.tmp / folder).mkdir()
        env = {"FOLO_CLI": "", "FOLO_LIB": "", "PATH": ""}
        with mock.patch.dict(os.environ, env), mock.patch.object(_cli, "_candidate_paths", lambda name: [self.tmp / "old" / name]):
            self.assertEqual(_cli.find_cli(), old)
            for folder, expected in (("new/debug", cargo), ("new/debug/deps", cargo), ("package/_libs", package), ("alone", old), ("missing/too", old)):
                for lib in (self.tmp / folder, self.tmp / folder / "libfolo_ffi.so"):  # Whether it exists is for the library to say.
                    with self.subTest(lib=lib):
                        self.assertEqual(_cli.find_cli(lib=lib), expected)
                        self.assertEqual(_cli.find_cli(folo.Folo(self.weights, lib=lib)._cli), expected)
                        with mock.patch.dict(os.environ, {"FOLO_LIB": str(lib)}): self.assertEqual(_cli.find_cli(), expected)
            if os.name == "posix":  # Windows needs a privilege for links.
                program("links")
                link = self.tmp / "links" / _platform_lib_name()
                link.symlink_to(self.tmp / "new" / "debug" / link.name)
                for lib in (link, link.parent):  # The library is loaded from new/debug, so the program beside the link is another.
                    with self.subTest(lib=lib): self.assertEqual(_cli.find_cli(lib=lib), cargo)
            os.environ["FOLO_LIB"] = str(self.tmp / "package" / "_libs")
            self.assertEqual(_cli.find_cli(lib=self.tmp / "new" / "debug"), cargo)
            self.assertEqual(_cli.find_cli(self.cli, self.tmp / "new" / "debug"), str(self.cli.resolve()))
            self.assertEqual(folo.Folo(self.weights, lib=self.tmp / "new" / "debug", cli=self.cli)._cli, self.cli)
            os.environ["FOLO_CLI"] = str(self.cli)
            self.assertEqual(_cli.find_cli(lib=self.tmp / "new" / "debug"), str(self.cli.resolve()))

    def test_everything_runs_the_program_of_the_named_library(self) -> None:
        programs = {}
        for name in ("new", "old", "cache"): (self.tmp / name).mkdir()
        for name in ("new", "old"):
            programs[name] = _helpers.write_program(self.tmp / name / "folo", _STUB)
            (self.tmp / name / "model.folo").write_bytes(self.weights.read_bytes())
        masks, exported = _helpers.write_folo_header(self.tmp / "masks.folo", task="segment"), self.tmp / "model.onnx"
        exported.touch()
        lib = self.tmp / "new"
        model = lambda weights=self.weights, **options: folo.Folo(weights, device="cpu", **options)
        runs = {
            "predict": lambda **o: model(**o).predict("clip.mp4"), "val": lambda **o: model(**o).val("data.yaml"),
            "train": lambda **o: model(**o).train("data.yaml", verbose=False), "export": lambda **o: model(masks, **o).export("onnx"),
            "quantize": lambda **o: model(**o).export("folo", int8=True, data="data.yaml"),
            "weights": lambda **o: model("folo-n", auto_download=True, **o),
        }
        if _helpers.optional_import("PIL.Image"): runs["dataset"] = lambda **o: model(**o).benchmark("data.yaml")
        env = {"FOLO_CLI": "", "FOLO_LIB": "", "FOLO_WEIGHTS_DIR": str(self.tmp / "cache")}
        with mock.patch.dict(os.environ, env), mock.patch.object(_cli, "_exe_name", lambda: programs["new"].name), \
                mock.patch.object(_cli, "_candidate_paths", lambda name: [programs["old"]]), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # The stub skips a frame.
            for command, run in runs.items():
                for named, options, environment in (("new", {"lib": lib}, ""), ("new", {}, str(lib)), ("old", {}, "")):
                    with self.subTest(command=command, options=options, environment=environment):
                        for file in (*self.tmp.glob("*/calls.jsonl"), *self.tmp.glob("cache/*")): file.unlink()
                        os.environ["FOLO_LIB"] = environment
                        with contextlib.suppress(folo.FoloError, IndexError): run(**options)  # The stub has no answer to some of them.
                        calls = {path.parent.name: json.loads(path.read_text().splitlines()[-1])[0] for path in self.tmp.glob("*/calls.jsonl")}
                        self.assertEqual(calls, {named: command})
            # These two look for it later, to read the labels.
            expected, later = str(programs["new"].resolve()), mock.Mock(side_effect=EOFError)
            with mock.patch.object(folo.Folo, "detector", mock.Mock(validate=later, classes=["dog"])), mock.patch.object(folo.Folo, "export"):
                with self.assertRaises(EOFError): model(exported, lib=lib).val("data.yaml")
                self.assertEqual(os.fspath(later.call_args[1]["cli"]), expected)
                if _helpers.optional_import("numpy"):
                    later.reset_mock()
                    with mock.patch("folo.runtimes.ExportedDetector") as detector, self.assertRaises(EOFError):
                        detector.return_value.__enter__.return_value.validate = later
                        _measure(model(lib=lib), "onnx", self.tmp, self.weights, "data.yaml", "val", 640, None, False, (), 1, False)
                    self.assertEqual(os.fspath(later.call_args[1]["cli"]), expected)

    def test_a_library_without_a_program_never_runs_the_one_of_another_library(self) -> None:
        (self.tmp / "alone").mkdir()
        (self.tmp / "other").mkdir()
        program = _helpers.write_program(self.tmp / "other" / "stand-in", _STUB)
        masks = _helpers.write_folo_header(self.tmp / "masks.folo", task="segment")
        env = {"FOLO_CLI": "", "FOLO_LIB": str(self.tmp / "other"), "PATH": "", "FOLO_WEIGHTS_DIR": str(self.tmp / "cache")}
        with mock.patch.dict(os.environ, env), mock.patch.object(_cli, "_candidate_paths", lambda name: []), \
                mock.patch.object(_cli, "_exe_name", lambda: program.name):
            # Without a program, a model still opens, and an export that needs none is still planned.
            model, other = (folo.Folo(path, device="cpu", lib=self.tmp / "alone") for path in (self.weights, masks))
            self.assertTrue(cast(folo.ExportPlan, model.export("onnx", dry_run=True)).ready)
            self.assertFalse(cast(folo.ExportPlan, other.export("onnx", dry_run=True)).ready)
            for run in (
                lambda: model.val("data.yaml"), lambda: model.predict("clip.mp4"), lambda: model.train("data.yaml", verbose=False),
                lambda: model.export("folo", int8=True, data="data.yaml"), lambda: other.export("onnx"),
                lambda: folo.Folo("folo-n", auto_download=True, lib=self.tmp / "alone"),
            ):
                with self.assertRaises(folo.FoloCliNotFoundError): run()
        self.assertFalse((self.tmp / "other" / "calls.jsonl").exists())


class TestStopping(unittest.TestCase):
    """The same on every system, as a plain Python script needs no shebang line."""

    def test_a_command_is_asked_once_and_may_finish(self) -> None:
        tmp = _helpers.make_temp_dir("stop")
        self.addCleanup(_helpers.remove_temp_dir, tmp)
        script = tmp / "program.py"
        script.write_text(
            "import json, pathlib, signal, time\n"
            "asked, end = [], time.monotonic() + 30\n"
            "for name in ('SIGINT', 'SIGBREAK'):\n"
            "    if hasattr(signal, name): signal.signal(getattr(signal, name), lambda number, frame: asked.append(signal.Signals(number).name))\n"
            "print(json.dumps(dict(event='step')), flush=True)\n"
            "while not asked and time.monotonic() < end: time.sleep(0.005)\n"
            "time.sleep(0.05)\n"
            "pathlib.Path(__file__).with_name('asked').write_text(' '.join(asked))\n", encoding="utf-8")
        records = _cli.stream_cli([], cli=sys.executable, prefix=(str(script),))
        self.assertEqual(next(records), {"event": "step"})
        records.close()  # type: ignore[attr-defined]
        self.assertEqual((tmp / "asked").read_text(), "SIGBREAK" if sys.platform == "win32" else "SIGINT")


class TestTrackerOptions(unittest.TestCase):
    @_helpers.needs_library
    def test_a_video_refuses_what_the_tracker_refuses(self) -> None:
        thresholds = [dict(zip(("low_thresh", "high_thresh", "new_track_thresh"), v)) for v in product((0.0, 0.5, 0.500000001, 0.7, 1, 1.5, -0.1), repeat=3)]
        others = [{name: value} for name in ("high_thresh", "match_iou", "track_buffer", "min_hits", "class_aware")
                  for value in (0, 1, 7, 2**32 - 1, 2**32, -1, 0.5, 2.0, True, False, "x", float("nan"), [1])]
        accepted = 0
        for options in thresholds + others:
            outcomes = []
            for check in (lambda s: folo.Tracker(**s).close(), lambda s: track_flags(s, None)):
                try:
                    check(_tracker_settings(options))
                    outcomes.append(True)
                except folo.FoloInvalidConfigError:
                    outcomes.append(False)
            with self.subTest(options): self.assertEqual(outcomes[0], outcomes[1])
            accepted += all(outcomes)
        self.assertTrue(20 < accepted < len(thresholds + others) - 20)


if __name__ == "__main__":
    unittest.main()
