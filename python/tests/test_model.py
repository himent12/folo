"""``Folo`` itself: sources, batches, saving and tracking on a scripted detector, then the same calls on a real model."""

from __future__ import annotations

import ctypes, gc, os, shutil, struct, subprocess, unittest
from pathlib import Path
from typing import Any, Dict, Iterator, List
from unittest import mock

import _helpers
import folo
from folo._images import normalize_source
from folo._sources import Item, own_frame
from folo.types import EffectiveInference, Timing


class _Detector:
    """Stands in for the native detector: one box per image, moving right by a pixel per call."""

    classes = ("cat", "dog")
    score_rule = "dfl-loop"
    score = 0.9

    def __init__(self, *args: Any, **options: Any) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.batches: List[int] = []
        self.closed = False
        self.info = mock.Mock(task="detect", classes=self.classes)

    def predict(self, source: Any, **options: Any) -> folo.PredictionResult:
        self.calls.append({"source": source, **options})
        x = float(len(self.calls))
        effective = EffectiveInference.from_dict({"score": self.score_rule, "head": "o2m"})
        return folo.PredictionResult(8, 6, (folo.DetectionBox(x, 1.0, x + 4, 5.0, self.score, 1, "dog"),), Timing(0, 0, 0, 1), "cpu", "f32", effective)

    def predict_batch(self, sources: List[Any], **options: Any) -> List[folo.PredictionResult]:
        self.batches.append(len(sources))
        return [self.predict(source, **options) for source in sources]

    def close(self) -> None: self.closed = True


FRAME = (bytes(8 * 6 * 3), 8, 6)


class _ForeignArray:
    """An array of another library: it shows its 8 x 6 pixels, but has no ``copy``."""

    def __init__(self, buffer: Any, turned: bool = False) -> None:
        self.memory = (ctypes.c_uint8 * len(buffer)).from_buffer(buffer)
        first, strides = (2, (24, 3, -1)) if turned else (0, None)  # `turned`: the colors from the last to the first.
        self.__array_interface__ = {
            "shape": (6, 8, 3), "typestr": "|u1", "data": (ctypes.addressof(self.memory) + first, False), "strides": strides, "version": 3,
        }


class TestFolo(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("model")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)
        for patch in (mock.patch("folo.model.Detector", _Detector), mock.patch("folo.model.inspect_task", return_value="detect")):
            patch.start()
            self.addCleanup(patch.stop)
        self.model = folo.Folo(_helpers.write_folo_header(self.tmp / "m.folo"), device="cpu")
        self.addCleanup(self.model.close)

    @property
    def native(self) -> Any: return self.model.detector

    def images(self, *names: str) -> Path:
        for name in names:
            (self.tmp / "in" / name).parent.mkdir(parents=True, exist_ok=True)
            _helpers.write_rgb_png(self.tmp / "in" / name, FRAME[0], 8, 6)
        return self.tmp / "in"

    def test_one_image_gives_one_result_and_loads_the_network_once(self) -> None:
        self.assertIs(folo.YOLO, folo.Folo)
        self.assertIsNone(self.model._detector)
        result = self.model(FRAME, conf=0.3, max_det=5)
        self.assertIsInstance(result, folo.Results)
        self.assertEqual((result.boxes.xyxy, result.names, result.task, result.boxes.id), ([(1.0, 1.0, 5.0, 5.0)], {0: "cat", 1: "dog"}, "detect", None))
        native = self.native
        self.assertEqual({k: native.calls[0][k] for k in ("conf", "max_det", "preset", "bgr")}, {"conf": 0.3, "max_det": 5, "preset": "balanced", "bgr": False})
        self.model(FRAME)
        self.assertIs(self.native, native)

    def test_folders_lists_and_missing_files(self) -> None:
        folder = self.images("b.png", "a.png", "sub/c.PNG")
        (folder / "notes.txt").touch()
        try: os.symlink(folder, folder / "sub" / "loop")
        except OSError: pass  # Windows only allows it with a privilege. The rest holds without the loop.
        results = self.model(folder)
        self.assertEqual([os.path.relpath(r.path, folder) for r in results], ["a.png", "b.png", os.path.join("sub", "c.PNG")])
        self.assertEqual(len(self.model([folder / "a.png", FRAME])), 2)
        self.assertIsInstance(self.model([FRAME]), list)
        self.assertEqual(self.model([]), [])
        (self.tmp / "empty").mkdir()
        with self.assertRaisesRegex(folo.FoloInvalidImageError, "no images found"): self.model(self.tmp / "empty")
        for name, value in (("batch", 0), ("batch", True), ("stream", 1), ("save", "yes")):
            with self.subTest(name), self.assertRaises(folo.FoloInvalidConfigError): self.model(FRAME, **{name: value})

    def test_streams_hold_one_batch_at_a_time(self) -> None:
        read = []

        def frames() -> Iterator[Any]:
            for i in range(5):
                read.append(i)
                yield FRAME

        results = self.model(frames(), batch=2, stream=True)
        self.assertEqual(read, [])
        next(results)
        self.assertEqual(read, [0, 1])
        self.assertEqual((len(list(results)), self.native.batches), (4, [2, 2, 1]))

    def test_a_reused_frame_of_an_iterator_is_kept_for_each_result(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None: self.skipTest("Pillow not installed")

        def frames() -> Iterator[Any]:  # Like PIL.ImageSequence, which changes one image in place.
            image = Image.new("RGB", (8, 6))
            for colour in ((255, 0, 0), (0, 255, 0), (0, 0, 255)):
                image.paste(colour, (0, 0, 8, 6))
                yield image

        for batch in (1, 2):
            with self.subTest(batch=batch):
                self.assertEqual([r.orig_img.getpixel((0, 0)) for r in self.model(frames(), batch=batch)], [(255, 0, 0), (0, 255, 0), (0, 0, 255)])

    def test_a_reused_buffer_of_an_iterator_is_read_before_it_changes(self) -> None:
        def raw() -> Iterator[Any]:
            buffer = bytearray(FRAME[0])
            for value in (15, 72, 213):
                buffer[:] = bytes([value]) * len(buffer)
                yield wrap(buffer)

        first = lambda source: (source.data if isinstance(source, folo.ImageInput) else source[0])[0]
        kinds = {"tuple": lambda b: (b, 8, 6), "view": lambda b: (memoryview(b), 8, 6), "ImageInput": lambda b: folo.ImageInput(b, 8, 6)}
        # Half of the bytes, so half as wide. Rows that are skipped take their stride with them.
        kinds["stepped view"] = lambda b: (memoryview(b)[::2], 4, 6)
        kinds["stepped ImageInput"] = lambda b: folo.ImageInput(memoryview(b)[::2], 4, 6)
        kinds["skipped rows"] = lambda b: (memoryview(b).cast("B", (6, 24))[::2], 7, 3, 3, 48)
        kinds["foreign array"] = lambda b: _ForeignArray(b)
        if np := _helpers.optional_import("numpy"):
            kinds["array"] = lambda b: np.frombuffer(b, dtype="uint8").reshape(6, 8, 3)
        for kind, wrap in kinds.items():
            for options in ({"batch": 1}, {"batch": 2}, {"batch": 3, "stream": True}):
                with self.subTest(kind, **options):
                    self.native.calls.clear()
                    results = list(self.model(raw(), **options))
                    values = [15, 72, 213]
                    if kind == "array": self.assertEqual([int(r.orig_img[0, 0, 0]) for r in results], values)
                    else: self.assertEqual(([first(c["source"]) for c in self.native.calls], [first(r.orig_img) for r in results]), (values, values))

    def test_a_kept_frame_shows_the_same_pixels(self) -> None:
        pixels = bytes(range(144))
        view = memoryview(pixels)
        for source in (
            (view[::2], 4, 6), (view.cast("B", (6, 24))[::2], 7, 3, 3, 48), (view.cast("B", (6, 24))[::2], 8, 3, 3, 48), (view[::-1], 8, 6),
            folo.ImageInput(view.cast("B", (6, 24))[::2], 5, 3, 4, 48, bgr=True), (view, 7, 6, 3, 24), _ForeignArray(bytearray(pixels)),
            _ForeignArray(bytearray(pixels), turned=True),
        ):
            for bgr in (False, True):
                want, got = (normalize_source(s, bgr=bgr).to_tight_rgb_bytes() for s in (source, own_frame(Item(source)).source))
                self.assertEqual(want, got)
        with self.assertRaisesRegex(folo.FoloInvalidImageError, "must be positive"): self.model(iter([(view.cast("B", (6, 24))[::2], 8, 0, 3, 48)]))

    def test_bgr_applies_to_frames_and_never_to_files(self) -> None:
        path = self.images("a.png") / "a.png"
        self.model([path, FRAME], bgr=True, batch=2)
        self.assertEqual([call["bgr"] for call in self.native.calls], [False, True])

    @_helpers.needs_library
    def test_saving_keeps_names_and_inputs(self) -> None:
        if _helpers.optional_import("PIL.Image") is None: self.skipTest("Pillow not installed")
        folder, out = self.images("a.png", "sub/a.png"), self.tmp / "out"
        saved = [Path(r.save_path) for r in self.model(folder, save_dir=out)]
        self.assertEqual([p.relative_to(out).as_posix() for p in saved], ["a.png", "sub/a.png"])
        self.assertEqual([Path(r.save_path).name for r in self.model([FRAME, FRAME, folder / "a.png", folder / "sub/a.png"], save_dir=out)],
                         ["image_000000.jpg", "image_000001.jpg", "a_2.png", "a_3.png"])
        with self.assertRaisesRegex(ValueError, "replace the input"): self.model(folder, save_dir=folder)
        before = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, before)
        # Frames that come one call at a time end up in one folder, and the next model gets its own.
        names = [self.model(FRAME, save=True).save_path for _ in range(2)]
        other = folo.Folo(self.tmp / "m.folo", device="cpu")
        self.addCleanup(other.close)
        names += [other(FRAME, save=True).save_path, self.model.track(FRAME, save=True, persist=True).save_path]
        self.assertEqual([Path(n).as_posix() for n in names], [
            "runs/predict/image_000000.jpg", "runs/predict/image_000001.jpg", "runs/predict-2/image_000000.jpg", "runs/track/image_000000.jpg",
        ])

    @_helpers.needs_library
    def test_frames_never_replace_a_file(self) -> None:
        if _helpers.optional_import("PIL.Image") is None: self.skipTest("Pillow not installed")
        out = self.images("image_000001.jpg", "a.jpg", "a.bmp")
        photos = {p.name: p.read_bytes() for p in out.iterdir()}
        calls = [self.model.track(FRAME, persist=True, save_dir=out).save_path for _ in range(2)]
        self.assertEqual([Path(p).name for p in calls], ["image_000000.jpg", "image_000002.jpg"])
        # The iterator hands out a photo only after the drawing that would have taken its name.
        for source in ([out / "a.bmp", out / "a.jpg"], [FRAME, out / "image_000001.jpg"]):
            self.model(iter(source), save_dir=out)
        self.assertEqual({name: (out / name).read_bytes() for name in photos}, photos)
        self.assertEqual(len(list(out.iterdir())), 3 + 2 + 4)

    @_helpers.needs_library
    def test_tracking_gives_every_box_an_id(self) -> None:
        results = self.model.track([FRAME] * 3, imgsz=64)
        self.assertEqual([r.boxes.id for r in results], [[1]] * 3)
        self.assertEqual([r.tracks.frame_id for r in results], [1, 2, 3])
        # The first frame is asked twice: once to learn the score rule. dfl-loop moves scores, so the floor is under 0.1.
        self.assertEqual([round(call["conf"], 4) for call in self.native.calls], [0.1, 0.0242, 0.0242, 0.0242])
        self.assertTrue(all(call["conf_inclusive"] for call in self.native.calls))
        self.model.track(FRAME, imgsz=64)
        self.assertEqual(len(self.native.calls), 5)
        self.model.track(FRAME, conf=0.4)
        self.assertEqual((len(self.native.calls), round(self.native.calls[-1]["conf"], 4)), (7, 0.1295))

    @_helpers.needs_library
    def test_tracked_boxes_score_over_conf(self) -> None:
        # dfl-loop moves scores after the detector's own cut, so the tracker's input is cut again: over `conf`, not at it.
        with mock.patch.object(_Detector, "score", 0.75):
            self.assertEqual([len(self.model.track(FRAME, conf=conf).boxes) for conf in (0.74, 0.75, 0.76, 1.0)], [1, 0, 0, 0])
            self.assertEqual(len(self.model.track(FRAME, conf=0.75, conf_inclusive=True).boxes), 1)
        # No box scores over 1, and as for the detector 0.6 is the 32-bit number next to it, which this box scores.
        for score, conf in ((1.0, 1.0), (struct.unpack("<f", struct.pack("<f", 0.6))[0], 0.6), (struct.unpack("<f", struct.pack("<f", 0.7))[0], 0.7), (0.0, -0.0)):
            with self.subTest(score), mock.patch.object(_Detector, "score", score):
                tracker = {"low_thresh": 0.0, "high_thresh": 0.0, "new_track_thresh": 0.0}
                self.assertEqual([len(self.model.track(FRAME, conf=conf, conf_inclusive=i, tracker=tracker).boxes) for i in (False, True)], [0, 1])
        for options in ({}, {"conf": 0.5}):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "conf_inclusive must be a bool"): self.model.track(FRAME, conf_inclusive="false", **options)
        # A solution that covers every detection takes those that reached the tracker, whether it follows them or not.
        offered = [self.model.track(FRAME, **given)._offered for given in ({}, {"conf": 0.5}, {"tracker": {"low_thresh": 0.3}})]
        for got, want in zip(offered, (0.1, 0.5, 0.3)): self.assertAlmostEqual(got, want, places=6)
        self.model.track(FRAME, persist=True, conf=0.5)
        self.assertEqual(self.model.track(FRAME, persist=True, conf=0.6).tracks.frame_id, 2)
        for bad in (-0.1, 1.5, True, "x"):
            for inclusive in (False, True):
                with self.subTest(bad), self.assertRaisesRegex(folo.FoloInvalidConfigError, "conf must be"): self.model.track(FRAME, conf=bad, conf_inclusive=inclusive)
        with mock.patch.object(_Detector, "score_rule", "none"):
            self.model.track(FRAME, imgsz=96, tracker={"low_thresh": 0.2})
        self.assertEqual([call["conf"] for call in self.native.calls[-2:]], [0.2, 0.2])

    @_helpers.needs_library
    def test_persist_continues_tracks_between_calls(self) -> None:
        self.assertEqual([self.model.track(FRAME, persist=True).tracks.frame_id for _ in range(3)], [1, 2, 3])
        self.assertEqual(self.model.track(FRAME).tracks.frame_id, 1)  # A call of its own leaves them alone.
        self.assertEqual(self.model.track(FRAME, persist=True).tracks.frame_id, 4)
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "reset_tracker"): self.model.track(FRAME, persist=True, tracker={"track_buffer": 5})
        self.model.reset_tracker()
        self.assertEqual(self.model.track(FRAME, persist=True, tracker={"track_buffer": 5}).tracks.frame_id, 1)
        for bad in ({"lib": "x"}, {"high_thresh": "x"}):
            with self.assertRaises(folo.FoloInvalidConfigError): self.model.track(FRAME, tracker=bad)

    def test_closing_frees_the_network_and_ends_the_object(self) -> None:
        with self.model as model:
            model(FRAME)
            native = model.detector
        self.assertTrue(native.closed and model.closed)
        model.close()
        for use in (lambda: model(FRAME), lambda: model.track(FRAME), lambda: model.val("d"), lambda: model.train("d"),
                    lambda: model.export("onnx"), lambda: model.info, model.__enter__):
            with self.assertRaisesRegex(folo.FoloError, "closed"): use()

    def test_an_unfinished_stream_does_not_leak_its_tracker(self) -> None:
        with mock.patch("folo.model.Tracker") as tracker:
            tracker.return_value.update.return_value = folo.TrackResult(1, 0, 0, ())
            results = self.model.track([FRAME] * 3, conf=0.5, stream=True)
            next(results)
            tracker.return_value.close.assert_not_called()
            del results
            gc.collect()
            tracker.return_value.close.assert_called_once_with()


class TestFoloOnARealModel(unittest.TestCase):
    """The same calls on the tiny model that ``Folo.train`` makes for the end-to-end tests."""

    run_: _helpers.SyntheticRun

    @classmethod
    def setUpClass(cls) -> None:
        if (run := _helpers.synthetic_run()) is None: raise unittest.SkipTest("no built folo program")
        cls.run_, cls.images = run, sorted((run.dataset / "images" / "val").iterdir()) or sorted((run.dataset / "images" / "train").iterdir())
        cls.model = folo.Folo(run.model, device="cpu", imgsz=64, cli=_helpers.find_folo_cli())
        cls.addClassCleanup(cls.model.close)

    def test_training_reported_its_run(self) -> None:
        result, events = self.run_.result, self.run_.events
        self.assertEqual((result.status, result.epochs_completed, Path(result.best_weights)), ("completed", 1, self.run_.model))
        self.assertTrue({"step", "epoch", "done"} <= {e["event"] for e in events})
        self.assertEqual((len(result.history), len(result.metrics.per_class)), (1, len(self.model.names)))

    def test_predictions_are_those_of_the_detector(self) -> None:
        with folo.Detector(self.run_.model, device="cpu", imgsz=64) as detector:
            want = detector.predict(self.images[0], conf=0.001)
        got = self.model(self.images[0], conf=0.001)
        self.assertGreater(len(want), 0)
        self.assertEqual(got.boxes.xyxy, [box.xyxy for box in want])
        self.assertEqual([r.boxes.xyxy for r in self.model(self.images[:2], conf=0.001, batch=2)], [self.model(i, conf=0.001).boxes.xyxy for i in self.images[:2]])

    def test_validation_metrics(self) -> None:
        metrics = self.model.val(self.run_.dataset, batch=2, verbose=False)
        self.assertTrue(0.0 <= metrics.map50_95 <= metrics.map50 <= 1.0)
        self.assertEqual([c.name for c in metrics.per_class], [self.model.names[c.class_id] for c in metrics.per_class])

    def test_a_video_gives_the_tracks_of_its_frames(self) -> None:
        if shutil.which("ffmpeg") is None: self.skipTest("ffmpeg not installed")
        tmp = _helpers.make_temp_dir("video"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        frames = [(_helpers.synthetic_rgb_bytes(64, 48), 64, 48)] * 3
        # Lossless RGB, so that both sides see the same pixels.
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x48", "-r", "5", "-i", "-",
                        "-c:v", "ffv1", "-pix_fmt", "bgr0", str(tmp / "clip.mkv")], input=b"".join(f[0] for f in frames), check=True)
        tracker = {"high_thresh": 0.0002, "low_thresh": 0.0001, "new_track_thresh": 0.0002}
        scores = sorted(self.model(frames[0], conf=0.0001, preset="fast").boxes.conf)
        # Also with a box that scores exactly `conf`, and with a preset that moves scores after the detector's own cut.
        for preset, conf in (("fast", scores[len(scores) // 2]), ("accurate", None)):
            settings: Dict[str, Any] = {"tracker": tracker, "preset": preset, "conf": conf}
            want, got = self.model.track(frames, **settings), self.model.track(tmp / "clip.mkv", **settings)
            self.assertEqual((len(got), got[0].orig_shape), (3, (48, 64)))
            self.assertGreater(len(want[0].boxes), 0)
            self.assertTrue(conf is None or min(want[0].boxes.conf) > conf)
            for frame, (a, b) in enumerate(zip(got, want)):
                with self.subTest(preset, frame=frame):
                    self.assertEqual((a.boxes.id, a.boxes.cls), (b.boxes.id, b.boxes.cls))
                    for one, other in zip(a.boxes.xyxy, b.boxes.xyxy):
                        for x, y in zip(one, other): self.assertAlmostEqual(x, y, places=3)
        # What `conf=1` asks of the program, on boxes that would be tracked without it.
        self.assertEqual([len(r.boxes) for r in self.model.track(tmp / "clip.mkv", tracker={**tracker, "min_hits": 2**32 - 1})], [0] * 3)


if __name__ == "__main__":
    unittest.main()
