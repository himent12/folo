"""``folo.Tracker`` as ByteTrack, BoT-SORT and OC-SORT: options, frames with pixels in every layout, and ``Folo.track``."""

from __future__ import annotations

import random, sys, unittest
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterator, List, Sequence, Tuple
from unittest import mock

import _helpers
import folo
from folo._decode import decode_tracks
from folo._ffi import FoloLib
from folo._video import track_flags
from folo.errors import (
    FoloInvalidConfigError, FoloInvalidHandleError, FoloInvalidImageError, FoloLibraryNotFoundError, FoloMissingToolError,
)
from folo.model import _tracker_settings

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


def reporting(sources: bytes) -> Any:
    """Patches the library: this is what it says about the detections of the tracks, or nothing, as an older one."""
    def decode(address: int, count: int, frame_id: int, raw: bytes, *names: Any) -> folo.TrackResult:
        return decode_tracks(address, count, frame_id, raw.partition(b',"sources":')[0].rstrip(b"}") + sources + b"}", *names)
    return mock.patch("folo.tracker.decode_tracks", decode)


@_helpers.needs_library
class TestWhichDetectionATrackHas(unittest.TestCase):
    def follow(self, kind: str, *frames: Any, **options: Any) -> folo.TrackResult:
        """The tracks of the last frame. They have to be those of the boxes alone."""
        last = []
        for seen in (frames, [frame.boxes for frame in frames]):
            with folo.Tracker(kind, **options, **({} if kind == "bytetrack" else {"gmc": "none"})) as tracker:
                last.append([tracker.update(found) for found in seen][-1])
        self.assertEqual((last[0].tracks, last[0].raw_json), (last[1].tracks, last[1].raw_json))
        mine, other = (folo.Results(frames[-1], {0: "a"}, tracks=tracks) for tracks in last)
        self.assertEqual((mine.keypoints is None) or mine.keypoints.data, (other.keypoints is None) or other.keypoints.data)
        return last[0]

    def test_equal_scores(self) -> None:
        start = with_points((50, 50, 150, 150, 0.875), (120, 50, 150, 150, 0.875))
        # Here the smoothed box of each track is closer to the detection of the other one.
        apart, tied = (with_points((75, 50, 160, 180, 0.875), (70, 70, 140, 190, score)) for score in (0.8125, 0.875))
        twice = with_points(*[(10, 10, 60, 60, 0.875)] * 2)
        missing = [(0.0, 0.0, 0.0)]
        for kind in ("bytetrack", "botsort", "ocsort"):
            with self.subTest(kind):
                tracks = self.follow(kind, start, start, start, apart)
                points = folo.Results(apart, {0: "a"}, tracks=tracks).keypoints.data  # type: ignore[union-attr]
                self.assertEqual([apart.boxes[int(rows[0][0])].conf for rows in points], [track.conf for track in tracks])
                for frames, want in (((start, start, start, tied), points), ((twice,), [[(0.0, 0.0, 1.0)], [(1.0, 0.0, 1.0)]])):
                    tracks = self.follow(kind, *frames)
                    self.assertEqual((len(tracks), tracks.sources), (2, tuple(int(rows[0][0]) for rows in want)))
                    self.assertEqual(folo.Results(frames[-1], {0: "a"}, tracks=tracks).keypoints.data, want)  # type: ignore[union-attr]
                    # An older library does not say which detection it was, and then it is not guessed.
                    with reporting(b""): tracks = self.follow(kind, *frames)
                    self.assertEqual((len(tracks), tracks.sources), (2, None))
                    self.assertEqual(folo.Results(frames[-1], {0: "a"}, tracks=tracks).keypoints.data, [missing] * 2)  # type: ignore[union-attr]

    def test_plain_boxes_keep_the_keypoints_of_another_result(self) -> None:
        pose = with_points((10, 10, 60, 60, 0.875), (80, 10, 130, 60, 0.875), (10, 80, 60, 130, 0.75))
        plain = folo.PredictionResult(pose.width, pose.height, pose.boxes, pose.timing, pose.device, pose.precision, pose.effective)
        own, nothing = [[(float(i), 0.0, 1.0)] for i in range(3)], [(0.0, 0.0, 0.0)]
        for end, want in ((b"", [nothing, nothing, own[2]]), (b',"sources":[0,1,2]', own), (b',"sources":[0,1,99]', [nothing] * 3), (b',"sources":null', [nothing] * 3)):
            for given in (plain, pose, list(pose.boxes)):
                with self.subTest(end, given=type(given)), reporting(end), folo.Tracker() as tracker:
                    self.assertEqual(folo.Results(pose, {0: "a"}, tracks=tracker.update(given)).keypoints.data, want)  # type: ignore[union-attr]

    def test_sources_are_indexes_into_what_the_tracker_got(self) -> None:
        # Weak and unusable boxes come first, and the frames have the objects in another order each.
        strong = [(x, 50.0, x + 30.0, 110.0, 0.9, 0) for x in (10.0, 80.0, 150.0)]
        weak, broken = (200.0, 10.0, 230.0, 40.0, 0.05, 0), (float("nan"), 0.0, 10.0, 10.0, 0.9, 0)
        for kind in ("bytetrack", "botsort", "ocsort"):
            with self.subTest(kind), folo.Tracker(kind) as tracker:
                first = tracker.update([weak, broken, *strong])
                self.assertEqual(first.sources, (2, 3, 4))
                again = tracker.update([strong[2], broken, strong[0], weak, strong[1]])
                self.assertEqual(([box.track_id for box in again], again.sources), ([box.track_id for box in first], (2, 4, 0)))
                gone = tracker.update([broken, strong[1]])
                self.assertEqual(([box.track_id for box in gone], gone.sources), ([first[1].track_id], (1,)))
                if kind == "bytetrack":  # A box that is too weak for a track of its own can continue one that is not lost.
                    self.assertEqual(tracker.update([weak, (*strong[1][:4], 0.2, 0)]).sources, (1,))
                self.assertEqual((tracker.update([]).sources, tracker.update([broken]).sources), ((), ()))

    def test_a_generator_may_change_one_mapping_and_yield_it_again(self) -> None:
        def boxes() -> Iterator[Dict[str, float]]:
            one: Dict[str, float] = dict(y1=0, y2=20, score=0.9, class_id=0)
            for x in (0, 50, 100):
                one.update(x1=x, x2=x + 20)
                yield one
        with folo.Tracker() as tracker: self.assertEqual([round(track.x1) for track in tracker.update(boxes())], [0, 50, 100])

    def test_masks_and_keypoints_change_nothing_for_the_tracker(self) -> None:
        # Two equal scores just below the one that a new track needs, and two at the highest one.
        below = 0.5999999642372131
        for kind in ("bytetrack", "botsort", "ocsort"):
            for score, options, want in ((below, {}, 0), (1.0, {"high_thresh": 1.0, "new_track_thresh": 1.0}, 2)):
                with self.subTest(kind, score=score):
                    self.assertEqual(len(self.follow(kind, with_points((0, 0, 10, 10, score), (20, 0, 30, 10, score)), **options)), want)

    def test_folo_offers_only_boxes_over_conf(self) -> None:
        found = with_points((10, 10, 50, 50, 0.3), (60, 60, 90, 90, 0.9), (61, 100, 91, 130, 0.8))
        model = object.__new__(folo.PoseEstimator)
        folder = _helpers.make_temp_dir("tracker-over"); self.addCleanup(_helpers.remove_temp_dir, folder)
        with mock.patch.object(folo.PoseEstimator, "predict", return_value=found), mock.patch.object(folo.PoseEstimator, "classes", ("a",)), \
                mock.patch.object(folo.PoseEstimator, "info", folo.DetectorInfo.from_dict({"task": "pose", "classes": ["a"]})), \
                mock.patch.object(folo.PoseEstimator, "close"), folo.Folo(_helpers.write_folo_header(folder / "m.folo", task="pose")) as whole:
            whole._detector = model
            result: Any = whole.track((bytes(200 * 200 * 3), 200, 200), conf=0.5)
        self.assertEqual([rows[0][0] for rows in result.keypoints.data], [1.0, 2.0])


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


@_helpers.needs_library
class TestSkippedFrames(unittest.TestCase):
    KINDS = ("bytetrack", "botsort", "ocsort")

    def walk(self, kind: str, skip: Any = lambda tracker: None) -> Tuple[Any, ...]:
        """Somebody is seen for 20 frames and then 15 frames later, further on than they are wide. The ids and ages, and all of the JSON."""
        with folo.Tracker(kind) as tracker:
            for t in range(20): tracker.update(boxes(20.0 + 8 * t))
            skip(tracker)
            found = tracker.update(boxes(20.0 + 8 * 34))
            return [(track.track_id, track.age) for track in found], found.frame_id, found.raw_json

    def test_a_pause_costs_no_id_if_the_tracker_knows_of_it(self) -> None:
        for kind in self.KINDS:
            with self.subTest(kind):
                silent = self.walk(kind)
                self.assertEqual(silent[:2], ([(2, 1)], 21))
                self.assertEqual(self.walk(kind, lambda tracker: tracker.skip_frames(0)), silent)
                told = self.walk(kind, lambda tracker: tracker.skip_frames(14))
                self.assertEqual(told[:2], ([(1, 35)], 35))
                self.assertEqual(self.walk(kind, lambda tracker: [tracker.skip_frames(n) for n in (5, 0, 9)]), told)
                self.assertEqual(self.walk(kind, lambda tracker: tracker._lib.folo_tracker_skip_frames(tracker._handle, 14)), told)

    def test_wrong_numbers_are_errors_and_change_nothing(self) -> None:
        numbers: List[Any] = [14.0, float("nan"), float("inf")]
        if (np := _helpers.optional_import("numpy")) is not None: numbers += [np.int64(14), np.float32(14)]
        others: List[Any] = [-1, 2**31, 2**32 + 5, -(2**32) + 5, True, False, "14", None, [14]]
        with folo.Tracker() as tracker:
            tracker.update(boxes(9.0))
            for values, hint in ((numbers, ": convert it with int(...)"), (others, "")):
                for frames in values:
                    with self.subTest(frames), self.assertRaises(FoloInvalidConfigError) as caught: tracker.skip_frames(frames)
                    self.assertTrue(str(caught.exception).endswith(f"frames must be an integer in 0..=2147483647, got {frames!r}{hint}"), caught.exception)
            self.assertEqual(tracker.update(boxes(9.0)).frame_id, 2)
            tracker.skip_frames(2**31 - 1)
            self.assertEqual(tracker.update(boxes(9.0)).frame_id, 2**31 + 2)
        with self.assertRaises(FoloInvalidHandleError): tracker.skip_frames(1)

    def test_a_refused_frame_keeps_the_number_and_a_reset_clears_it(self) -> None:
        for kind in self.KINDS:
            with self.subTest(kind), folo.Tracker(kind) as tracker:
                tracker.update(boxes(9.0))
                tracker.skip_frames(4)
                with self.assertRaises(FoloInvalidConfigError): tracker.update([(1, 2, 3)])  # type: ignore[list-item]
                self.assertEqual(tracker.update(boxes(9.0)).frame_id, 6)
                tracker.skip_frames(4)
                tracker.reset()
                self.assertEqual(tracker.update(boxes(9.0)).frame_id, 1)

    def test_a_library_from_before_it_does_everything_else(self) -> None:
        with folo.Tracker() as tracker:
            library = tracker._lib._cdll

            class Older:
                def __getattr__(self, name: str) -> Any:
                    if name == "folo_tracker_skip_frames": raise AttributeError(name)
                    return getattr(library, name)

            older = object.__new__(FoloLib)
            older.path, older._cdll = "old.so", Older()  # type: ignore[assignment]
            older._bind_symbols()
            tracker._lib = older
            self.assertEqual(tracker.update(boxes(9.0)).frame_id, 1)
            with self.assertRaisesRegex(FoloLibraryNotFoundError, "old.so has no `folo_tracker_skip_frames`: it is older"): tracker.skip_frames(1)
            self.assertEqual(tracker.update(boxes(9.0)).frame_id, 2)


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

    def test_one_model_follows_several_cameras(self) -> None:
        if (models := _helpers.task_models()) is None: self.skipTest("no built folo program")
        picture = _helpers.synthetic_rgb_bytes(96, 48)
        def view(left: int) -> Any: return b"".join(picture[(y * 96 + left) * 3 : (y * 96 + left + 64) * 3] for y in range(48)), 64, 48
        cameras = [[view(left) for left in lefts] for lefts in ((0, 2, 4, 6, 8), (32, 28, 24, 20, 16))]
        # Far from the default thresholds, under which these models find nothing at all.
        thresholds = {"high_thresh": 0.0002, "low_thresh": 0.0001, "new_track_thresh": 0.0002}
        def rows(result: Any) -> Any: return result.boxes.id, result.boxes.data, result.keypoints.data
        for kind, options in (("bytetrack", {}), ("botsort", {"fuse_score": False}), ("ocsort", {})):
            low: Dict[str, Any] = {**thresholds, **options}
            with self.subTest(kind):
                want: List[Any] = []
                for frames in cameras:  # A model for each camera.
                    with folo.Folo(models["pose"], device="cpu", imgsz=64) as model:
                        want.append([rows(model.track(frame, persist=True, tracker={"kind": kind, **low}, max_det=8)) for frame in frames])
                self.assertTrue(all(ids for camera in want for ids, _, _ in camera))
                self.assertNotEqual(want[0], want[1])
                with folo.Folo(models["pose"], device="cpu", imgsz=64) as model:
                    def follow(tracker: folo.Tracker, frames: Sequence[Any]) -> List[Any]:
                        return [rows(model.track(frame, tracker=tracker, max_det=8)) for frame in frames]
                    with folo.Tracker(kind, **low) as one, folo.Tracker(kind, **low) as two:
                        turns = [(follow(one, [a])[0], follow(two, [b])[0]) for a, b in zip(*cameras)]
                    self.assertEqual([list(camera) for camera in zip(*turns)], want)
                    with folo.Tracker(kind, **low) as one, folo.Tracker(kind, **low) as two, ThreadPoolExecutor(2) as threads:
                        self.assertEqual(list(threads.map(follow, (one, two), cameras)), want)
                    # What the trackers are for: one that sees both cameras mixes them.
                    with folo.Tracker(kind, **low) as one:
                        mixed = [(follow(one, [a])[0], follow(one, [b])[0]) for a, b in zip(*cameras)]
                    self.assertNotEqual([list(camera) for camera in zip(*mixed)], want)

    def test_a_tracker_of_the_caller_stays_theirs(self) -> None:
        if (run := _helpers.synthetic_run()) is None: self.skipTest("no built folo program")
        frame = (_helpers.synthetic_rgb_bytes(64, 48), 64, 48)
        def number(result: Any) -> int: return int(result.tracks.frame_id)
        own = folo.Tracker(); self.addCleanup(own.close)
        with folo.Folo(run.model, device="cpu", imgsz=64) as model:
            self.assertEqual(number(model.track(frame, persist=True)), 1)
            self.assertEqual([number(model.track(frame, tracker=own, persist=persist)) for persist in (False, True)], [1, 2])
            self.assertEqual(number(model.track(frame, persist=True)), 2)  # The object's own tracker knows nothing of it.
            results: Any = model.track([frame] * 3, tracker=own, stream=True)
            self.assertEqual(number(next(results)), 3)
            results.close()
            model.reset_tracker()
            self.assertEqual(number(model.track(frame, tracker=own)), 4)
            def camera() -> Iterator[Any]:
                for dropped in (0, 3, 1):
                    own.skip_frames(dropped)
                    yield frame

            own.skip_frames(5)
            self.assertEqual(number(model.track(frame, tracker=own)), 10)
            self.assertEqual([number(result) for result in model.track(camera(), tracker=own, stream=True)], [11, 15, 17])
        self.assertFalse(own.closed)
        with folo.Folo(run.model, device="cpu", imgsz=64) as model, mock.patch.object(folo.Detector, "predict") as predict:
            with self.assertRaisesRegex(FoloInvalidConfigError, "decode the frames"): model.track("clip.mp4", tracker=own)
            own.close()
            with self.assertRaisesRegex(FoloInvalidHandleError, "tracker has been closed"): model.track(frame, tracker=own)
            with self.assertRaisesRegex(FoloInvalidConfigError, "or a folo.Tracker, got Folo"): model.track(frame, tracker=model)  # type: ignore[arg-type]
            predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
