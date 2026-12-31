"""``folo.Tracker`` as ByteTrack, BoT-SORT and OC-SORT: options, frames with pixels in every layout, and ``Folo.track``."""

from __future__ import annotations

import random, struct, sys, unittest
from typing import Any, List, Sequence, Tuple
from unittest import mock

import _helpers
import folo
from folo._decode import DETECTION
from folo._video import track_flags
from folo.errors import FoloInvalidConfigError, FoloInvalidHandleError, FoloInvalidImageError, FoloMissingToolError
from folo.model import _tracker_settings
from folo.tracker import _tell_apart

WIDTH, HEIGHT = 240, 180
Boxes = Sequence[Tuple[float, float, float, float, float, int]]


def wall(left: int) -> bytes:
    """What a camera sees at ``left`` of a wall of random tiles."""
    rows = []
    for y in range(0, HEIGHT, 6):
        colors = random.Random(y)
        tiles = b"".join(bytes(colors.choices(range(256), k=3)) * 6 for _ in range(110))
        rows.append(tiles[left * 3 : (left + WIDTH) * 3] * 6)
    return b"".join(rows)


def layouts(rgb: bytes) -> List[Tuple[str, Any, bool]]:
    """One frame in every channel order, with and without padding, and whether it is BGR."""
    bgr = bytearray(rgb); bgr[0::3], bgr[2::3] = rgb[2::3], rgb[0::3]
    bgra = bytearray(b"\x07" * (WIDTH * HEIGHT * 4)); bgra[0::4], bgra[1::4], bgra[2::4] = bgr[0::3], bgr[1::3], bgr[2::3]
    padded = _helpers.pad_rows(bytes(bgr), WIDTH * 3, HEIGHT, WIDTH * 3 + 8)
    return [("rgb", (rgb, WIDTH, HEIGHT), False), ("bgr", (bytes(bgr), WIDTH, HEIGHT), True), ("bgra", (bytes(bgra), WIDTH, HEIGHT, 4), True),
            ("padded bgr", folo.ImageInput(padded, WIDTH, HEIGHT, stride_bytes=WIDTH * 3 + 8, bgr=True), False)]


def boxes(*lefts: float) -> Boxes:
    return [(x, 60.0, x + 24.0, 100.0, 0.9, 0) for x in lefts]


class TestTrackerKinds(unittest.TestCase):
    @_helpers.needs_library
    def test_every_kind_follows_a_moving_box(self) -> None:
        for kind in ("bytetrack", "botsort", "ocsort"):
            with self.subTest(kind), folo.Tracker(kind) as tracker:
                self.assertEqual((tracker.kind, tracker.uses_frames), (kind, kind == "botsort"))
                seen = [tracker.update(boxes(40.0 + 6 * i), class_names=["person"]) for i in range(4)]
                self.assertEqual([[(t.track_id, t.hits, t.class_name) for t in frame] for frame in seen], [[(1, i, "person")] for i in (1, 2, 3, 4)])
                tracker.reset()
                self.assertEqual((tracker.update(boxes(9.0)).frame_id, tracker.update([]).lost_count), (1, 1))
            with self.assertRaises(FoloInvalidHandleError): tracker.update([])
        with folo.Tracker() as tracker: self.assertEqual(tracker.kind, "bytetrack")

    @_helpers.needs_library
    def test_options_belong_to_a_kind(self) -> None:
        shared = {"high_thresh": 0.4, "low_thresh": 0.1, "new_track_thresh": 0.5, "match_iou": 0.3, "second_match_iou": 0.4,
                  "tentative_match_iou": 0.3, "track_buffer": 9, "min_hits": 2, "class_aware": False}
        own = {"bytetrack": {}, "ocsort": {"delta_t": 2, "inertia": 0.1, "use_low_scores": True},
               "botsort": {"fuse_score": False, "with_reid": True, "proximity_iou": 0.4, "appearance_dist": 0.2, "appearance_momentum": 0.8, "duplicate_iou": 1.0}}
        for kind, options in own.items():
            folo.Tracker(kind, **shared, **options).close()
            for name, value in {k: v for other, o in own.items() if other != kind for k, v in o.items()}.items():
                with self.subTest(kind, option=name), self.assertRaisesRegex(FoloInvalidConfigError, name): folo.Tracker(kind, **{name: value})
        with self.assertRaisesRegex(FoloInvalidConfigError, "gmc"): folo.Tracker("bytetrack", gmc="none")
        with self.assertRaisesRegex(FoloInvalidConfigError, "sparse_block_flow"): folo.Tracker("botsort", gmc="optical")
        uses = [folo.Tracker(kind, **options).uses_frames for kind, options in (
            ("botsort", {}), ("botsort", {"gmc": "none"}), ("botsort", {"gmc": "none", "with_reid": True}),
            ("ocsort", {}), ("ocsort", {"gmc": "sparse_block_flow"}), ("ocsort", {"gmc": "none"}),
        )]
        self.assertEqual(uses, [True, False, True, False, True, False])

    def test_the_kind_is_checked_before_anything_is_loaded(self) -> None:
        for kind in ("BoT-SORT", "deepsort", "", None, 1, True, ["botsort"]):
            with self.subTest(kind), self.assertRaisesRegex(FoloInvalidConfigError, "bytetrack, botsort, ocsort"):
                folo.Tracker(kind, lib="/nonexistent")  # type: ignore[arg-type]


def with_points(*found: Tuple[float, float, float, float, float]) -> folo.PoseResult:
    """Objects of one class. The only keypoint of each is its number."""
    return folo.PoseResult(
        200, 200, tuple(folo.DetectionBox(*box, 0) for box in found), folo.Timing(0, 0, 0, 0), "cpu", "f32", folo.EffectiveInference.from_dict({}),
        keypoints=tuple(((float(i), 0.0, 1.0),) for i in range(len(found))), kpt_shape=(1, 3),
    )


class TestWhichDetectionATrackHas(unittest.TestCase):
    def test_equal_scores_are_told_apart(self) -> None:
        def after(score: float, steps: int) -> float: return FLOAT.unpack(INTEGER.pack(INTEGER.unpack(FLOAT.pack(score))[0] + steps))[0]
        FLOAT, INTEGER = struct.Struct("=f"), struct.Struct("=I")
        close = after(0.5, 1)
        for given, want in (
            # The trackers take the best first, then the lowest class, then the leftmost. That order has to stay.
            ([(0.5, 0), (0.5, 0), (0.5, 1), (0.25, 0), (0.75, 1)], [after(0.5, 2), after(0.5, 1), 0.5, 0.25, 0.75]),
            ([(0.5, 0), (0.5, 0), (close, 0)], [after(0.5, 1), 0.5, after(0.5, 2)]), ([(0.0, 0), (0.0, 0)], [after(0.0, 1), 0.0]),
            ([(1.0, 1), (1.0, 0), (1.0, 0)], [after(1.0, -2), 1.0, after(1.0, -1)]), ([(0.5, 0), (0.25, 0)], [0.5, 0.25]), ([], []),
        ):
            found = [folo.DetectionBox(float(i), 0.0, 9.0, 9.0, *row) for i, row in enumerate(given)]
            packed = [DETECTION.pack(*box.xyxy, box.conf, box.class_id) for box in found]
            known, rows = _tell_apart(packed, found), [DETECTION.unpack(row) for row in packed]
            with self.subTest(given):
                self.assertEqual([row[4] for row in rows], want)
                self.assertEqual([(*box.xyxy, box.class_id) for box in found], [(*row[:4], row[5]) for row in rows])
                self.assertEqual([known[row[4]] for row in rows], found)

    @_helpers.needs_library
    def test_objects_with_equal_scores_keep_their_own_keypoints(self) -> None:
        start = with_points((50, 50, 150, 150, 0.875), (120, 50, 150, 150, 0.875))
        # Here the closest smoothed box is that of the other detection. A second score that no one shares shows what is right.
        apart, tied = (with_points((75, 50, 160, 180, 0.875), (70, 70, 140, 190, score)) for score in (0.8125, 0.875))
        for kind in ("bytetrack", "botsort", "ocsort"):
            seen = []
            for last in (apart, tied):
                with folo.Tracker(kind, gmc=None if kind == "bytetrack" else "none") as tracker:
                    for _ in range(3): tracker.update(start)
                    tracks = tracker.update(last)
                points = folo.Results(last, {0: "a"}, tracks=tracks).keypoints
                assert points is not None
                seen.append(([track.track_id for track in tracks], [track.xyxy for track in tracks], points.data))
                self.assertEqual([track.conf for track in tracks], [last.boxes[int(rows[0][0])].conf for rows in points.data])
            with folo.Tracker(kind, gmc=None if kind == "bytetrack" else "none") as tracker:  # Only the boxes, as they are.
                for _ in range(3): tracker.update(start.boxes)
                self.assertEqual(tracker.update(tied.boxes).tracks, tracks.tracks)
            with self.subTest(kind):
                self.assertEqual(seen[0], seen[1])
                self.assertEqual(len(seen[0][0]), 2)

    @_helpers.needs_library
    def test_folo_offers_only_boxes_over_conf(self) -> None:
        found = with_points((10, 10, 50, 50, 0.3), (60, 60, 90, 90, 0.9), (61, 100, 91, 130, 0.9))
        model = object.__new__(folo.PoseEstimator)
        folder = _helpers.make_temp_dir("tracker-over"); self.addCleanup(_helpers.remove_temp_dir, folder)
        with mock.patch.object(folo.PoseEstimator, "predict", return_value=found), mock.patch.object(folo.PoseEstimator, "classes", ("a",)), \
                mock.patch.object(folo.PoseEstimator, "info", folo.DetectorInfo.from_dict({"task": "pose", "classes": ["a"]})), \
                mock.patch.object(folo.PoseEstimator, "close"), folo.Folo(_helpers.write_folo_header(folder / "m.folo", task="pose")) as whole:
            whole._detector = model
            result: Any = whole.track((bytes(200 * 200 * 3), 200, 200), conf=0.5)
        self.assertEqual((sorted(rows[0][0] for rows in result.keypoints.data), result.boxes.conf), ([1.0, 2.0], [found.boxes[1].conf] * 2))


@_helpers.needs_library
class TestFrames(unittest.TestCase):
    # The camera jumps further than the objects are wide, and back.
    LEFTS = (300, 340, 300, 345, 310, 350)

    def follow(self, tracker: folo.Tracker, frames: Sequence[Any], bgr: bool = False) -> List[List[Tuple[int, float]]]:
        found = [boxes(*(x - left for x in (340.0, 440.0))) for left in self.LEFTS]
        with tracker:
            return [[(t.track_id, t.x1) for t in tracker.update(seen, frame=frame, bgr=bgr)] for seen, frame in zip(found, frames)]

    def test_pixels_keep_the_tracks_of_a_moving_camera_in_every_layout(self) -> None:
        views = [layouts(wall(left)) for left in self.LEFTS]
        for kind, options in (("botsort", {}), ("ocsort", {"gmc": "sparse_block_flow"})):
            make = lambda: folo.Tracker(kind, **options)
            want = self.follow(make(), [view[0][1] for view in views])
            self.assertEqual([[i for i, _ in frame] for frame in want], [[1, 2]] * len(views))
            self.assertNotEqual([[i for i, _ in frame] for frame in self.follow(make(), [None] * len(views))], [[1, 2]] * len(views))
            for at in range(1, len(views[0])):
                name, _, bgr = views[0][at]
                with self.subTest(kind, layout=name): self.assertEqual(self.follow(make(), [view[at][1] for view in views], bgr), want)
            if (np := _helpers.optional_import("numpy")) is not None:
                arrays = [np.frombuffer(view[1][1][0], np.uint8).reshape(HEIGHT, WIDTH, 3) for view in views]
                self.assertEqual(self.follow(make(), arrays, True), want)

    def test_appearance_tells_red_from_blue(self) -> None:
        def picture(red: int, blue: int) -> bytes:
            pixels = bytearray(b"\x5a" * (WIDTH * HEIGHT * 3))
            for left, color in ((red, (220, 20, 30)), (blue, (30, 20, 220))):
                for y in range(60, 100): pixels[(y * WIDTH + left) * 3 : (y * WIDTH + left + 24) * 3] = bytes(color) * 24
            return bytes(pixels)

        frames = [layouts(picture(*at)) for at in ((100, 116), (116, 100), (100, 116))]
        def follow(at: Sequence[int], mixed_up: bool = False) -> List[List[Tuple[int, float]]]:
            with folo.Tracker("botsort", with_reid=True, proximity_iou=0.1, gmc="none") as tracker:
                return [[(t.track_id, round(t.x1)) for t in tracker.update(boxes(100.0, 116.0), frame=frame[i][1], bgr=frame[i][2] and not mixed_up)]
                        for frame, i in zip(frames, at)]

        want = follow((0, 0, 0))
        self.assertGreater(want[1][0][1], want[1][1][1], "the objects trade places, and their ids with them")
        self.assertEqual((follow((1, 2, 3)), follow((2, 0, 1))), (want, want))
        # Otherwise this would also pass if nobody looked at the order of the channels.
        self.assertNotEqual(follow((0, 1, 0), mixed_up=True), want)

    def test_files_are_read_with_pillow(self) -> None:
        folder = _helpers.make_temp_dir("tracker-files"); self.addCleanup(_helpers.remove_temp_dir, folder)
        frames, paths = [wall(left) for left in self.LEFTS], [folder / f"{i}.png" for i in range(len(self.LEFTS))]
        for frame, path in zip(frames, paths): _helpers.write_rgb_png(path, frame, WIDTH, HEIGHT)
        # A tracker without a use for pixels does not even open the file.
        with folo.Tracker("ocsort") as tracker: self.assertEqual(len(tracker.update(boxes(9.0), frame=folder / "missing.png")), 1)
        with folo.Tracker("botsort") as tracker, mock.patch.dict(sys.modules, {"PIL": None}):
            with self.assertRaisesRegex(FoloMissingToolError, "botsort reads frames from files, which needs Pillow"): tracker.update(boxes(9.0), frame=paths[0])
            self.assertEqual(tracker.update(boxes(9.0)).frame_id, 1)
        if _helpers.optional_import("PIL.Image") is None: return
        self.assertEqual(self.follow(folo.Tracker("botsort"), paths), self.follow(folo.Tracker("botsort"), [(f, WIDTH, HEIGHT) for f in frames]))

    def test_a_bad_frame_leaves_the_tracker_as_it_was(self) -> None:
        found = folo.PredictionResult(8, 6, (folo.DetectionBox(1.0, 1.0, 5.0, 5.0, 0.9, 0),), folo.Timing(0, 0, 0, 0), "cpu", "f32", folo.EffectiveInference.from_dict({}))
        with folo.Tracker("botsort") as tracker:
            self.assertEqual(tracker.update(found, frame=(bytes(8 * 6 * 3), 8, 6)).frame_id, 1)
            for error, options in ((FoloInvalidImageError, {"frame": (b"123", 8, 6)}), (FoloInvalidImageError, {"frame": 7}),
                                   (FoloInvalidConfigError, {"frame": (bytes(6 * 8 * 3), 6, 8)}), (FoloInvalidConfigError, {"bgr": 1})):
                with self.subTest(options), self.assertRaises(error): tracker.update(found, **options)
            self.assertEqual([(t.track_id, t.hits) for t in tracker.update(found, frame=(bytes(8 * 6 * 3), 8, 6))], [(1, 2)])


class TestFoloTrackers(unittest.TestCase):
    def test_a_name_or_options_with_a_kind(self) -> None:
        defaults = {"low_thresh": 0.1, "new_track_thresh": 0.6}
        self.assertEqual(_tracker_settings(None), {"kind": "bytetrack", **defaults})
        self.assertEqual(_tracker_settings("ocsort"), {"kind": "ocsort", **defaults})
        self.assertEqual(_tracker_settings({"kind": "botsort", "with_reid": True, "gmc": None}), {"kind": "botsort", "with_reid": True, **defaults})
        self.assertEqual(_tracker_settings({"high_thresh": 0.7}), {"kind": "bytetrack", "high_thresh": 0.7, "low_thresh": 0.1, "new_track_thresh": 0.7})
        for bad in ("sort", {"kind": "sort"}, {"kind": 1}, {"tracker": "botsort"}, 5, ["botsort"]):
            with self.subTest(bad), self.assertRaises(FoloInvalidConfigError): _tracker_settings(bad)  # type: ignore[arg-type]

    def test_videos_only_have_bytetrack(self) -> None:
        self.assertEqual(track_flags(_tracker_settings("bytetrack"), None), track_flags(_tracker_settings({}), None))
        self.assertNotIn("kind", track_flags(_tracker_settings("bytetrack"), None))
        for kind in ("botsort", "ocsort"):
            with self.assertRaisesRegex(FoloInvalidConfigError, f"decode the frames and pass them instead for {kind}"): track_flags(_tracker_settings(kind), None)

    def test_the_tracker_gets_the_frame_when_it_has_a_use_for_it(self) -> None:
        folder = _helpers.make_temp_dir("tracker-model"); self.addCleanup(_helpers.remove_temp_dir, folder)
        _helpers.write_rgb_png(folder / "a.png", bytes(8 * 6 * 3), 8, 6)
        frame = (bytes(8 * 6 * 3), 8, 6)
        effective = folo.EffectiveInference.from_dict({"score": "none"})
        detector = mock.Mock(info=mock.Mock(task="detect"), classes=("cat",))
        detector.predict.return_value = folo.PredictionResult(8, 6, (), folo.Timing(0, 0, 0, 0), "cpu", "f32", effective)
        with mock.patch("folo.model.Detector", return_value=detector), mock.patch("folo.model.inspect_task", return_value="detect"), \
                mock.patch("folo.model.Tracker") as tracker, folo.Folo(_helpers.write_folo_header(folder / "m.folo")) as model:
            tracker.return_value.update.return_value = folo.TrackResult(1, 0, 0, ())
            for uses, wanted in ((True, [(frame, True), (str(folder / "a.png"), False)]), (False, [(None, True), (None, False)])):
                tracker.return_value.uses_frames = uses
                tracker.return_value.update.reset_mock()
                model.track([frame, folder / "a.png"], tracker={"kind": "botsort", "gmc": "none"}, bgr=True)
                self.assertEqual([(call.kwargs["frame"], call.kwargs["bgr"]) for call in tracker.return_value.update.call_args_list], wanted)
            tracker.assert_called_with(kind="botsort", gmc="none", low_thresh=0.1, new_track_thresh=0.6, lib=None)

    def test_persist_keeps_one_kind(self) -> None:
        if (run := _helpers.synthetic_run()) is None: self.skipTest("no built folo program")
        frame = (_helpers.synthetic_rgb_bytes(64, 48), 64, 48)
        low = {"high_thresh": 0.0002, "low_thresh": 0.0001, "new_track_thresh": 0.0002, "fuse_score": False}
        with folo.Folo(run.model, device="cpu", imgsz=64) as model:
            seen = [model.track(frame, persist=True, tracker={"kind": "botsort", **low}) for _ in range(3)]
            self.assertEqual([r.tracks.frame_id for r in seen], [1, 2, 3])  # type: ignore[union-attr]
            self.assertGreater(len(seen[0].boxes), 0)  # type: ignore[union-attr]
            self.assertEqual(seen[2].boxes.id, seen[0].boxes.id)  # type: ignore[union-attr]
            with self.assertRaisesRegex(FoloInvalidConfigError, "reset_tracker"): model.track(frame, persist=True, tracker="ocsort")
            model.reset_tracker()
            self.assertEqual(model.track(frame, persist=True, tracker="ocsort").tracks.frame_id, 1)  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
