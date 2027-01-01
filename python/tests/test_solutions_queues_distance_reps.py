"""Queues, distances and repetitions on boxes and keypoints that move as written down here."""

from __future__ import annotations

import math, random, unittest
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import _helpers
import folo
from folo import DetectionBox, Keypoints, PredictionResult, Results, Timing, TrackResult, solutions
from folo.solutions import DistanceCalculator, QueueManager, RegionCounter, RepCounter, RepStatus, Visit
from test_solutions import NAMES, SQUARE, box, pillow, result

RED = (255, 56, 56)


class TestQueueManager(unittest.TestCase):
    def test_the_order_and_the_wait(self) -> None:
        queue = QueueManager({"till": SQUARE}, fps=1)
        for ids in ([5], [5, 2], [2, 5, 9]):
            status = queue.update(result([box(50, 50, i) for i in ids]))["till"]
        self.assertEqual((list(status.waiting.items()), status.length, status.peak, status.visits), ([(5, 2.0), (2, 1.0), (9, 0.0)], 3, 3, 0))
        queue.update([box(50, 50, 2), box(50, 50, 9)])
        self.assertEqual(queue.update([box(50, 50, 2), box(50, 50, 9)])["till"].finished, (Visit("till", 5, "person", 0, 2),))
        status = queue.update([box(50, 50, 2), box(50, 50, 9), box(10, 10, 5)])["till"]
        self.assertEqual((status.waiting, status.finished, status.peak, status.visits, status.mean_wait, status.longest_wait), ({2: 4.0, 9: 3.0}, (), 3, 1, 2.0, 2.0))
        self.assertEqual({visit.track_id: visit.seconds for visit in queue.finish()}, {2: 4.0, 9: 3.0})

    def test_who_only_walks_through_is_not_in_the_queue(self) -> None:
        queue = QueueManager([SQUARE], fps=10, min_wait=1, patience=0)
        lengths = []
        for frame in range(25):
            people = [box(50, 50, 1)] if frame < 20 else []
            lengths.append(queue.update(people + [box(10 * frame, 50, 2)])["1"])  # Inside for six frames.
        self.assertEqual([status.length for status in lengths], [0] * 10 + [1] * 10 + [0] * 5)
        self.assertEqual([visit.track_id for status in lengths for visit in status.finished], [1])
        self.assertEqual((lengths[-1].visits, round(lengths[-1].mean_wait, 6), lengths[-1].peak), (1, 1.9, 1))
        queue.update([box(50, 50, 3)])
        self.assertEqual(queue.finish(), [])

    def test_a_missed_detection_keeps_the_place_and_the_time(self) -> None:
        queue = QueueManager([SQUARE], fps=2, patience=1)
        both, second = [box(50, 50, 1), box(40, 40, 2)], [box(40, 40, 2)]
        seen = [queue.update(boxes)["1"].waiting for boxes in (both, both, second, both)]
        self.assertEqual([list(waiting.items()) for waiting in seen], [
            [(1, 0.0), (2, 0.0)], [(1, 0.5), (2, 0.5)], [(1, 0.5), (2, 1.0)], [(1, 1.5), (2, 1.5)],
        ])
        for boxes in (second, second, both): status = queue.update(boxes)["1"]
        self.assertEqual(list(status.waiting.items()), [(2, 3.0), (1, 0.0)])  # Gone for too long, so back at the end.

    def test_who_is_seen_outside_is_not_waiting(self) -> None:
        inside, outside, other = box(50, 50, 1), box(150, 50, 1), box(40, 40, 2)
        queue = QueueManager([SQUARE], fps=10, max_length=1, max_wait=0.4)
        for _ in range(6): status = queue.update([inside])["1"]
        self.assertEqual((list(status.waiting), status.alert), ([1], True))
        for boxes in ([outside, other], [other], [other]):  # Also when the model misses them after they left.
            status = queue.update(boxes)["1"]
            self.assertEqual((list(status.waiting), status.length, status.peak, status.alert, status.finished), ([2], 1, 1, False, ()))
        status = queue.update([other, inside])["1"]
        self.assertEqual([(key, round(wait, 6)) for key, wait in status.waiting.items()], [(1, 0.9), (2, 0.3)])  # Back in time.
        self.assertEqual((status.peak, status.alert), (2, True))
        self.assertEqual(list(queue.update([other])["1"].waiting), [1, 2])  # Missed inside, and no longer outside.
        ended = [visit.track_id for _ in range(15) for visit in queue.update([other, outside])["1"].finished]
        self.assertEqual((ended, list(queue.update([other, inside])["1"].waiting)), ([1], [2, 1]))

    def test_an_alert_for_the_length_and_for_the_wait(self) -> None:
        for options, want in (({"max_length": 1}, [0, 0, 1, 1]), ({"max_wait": 0.2}, [0, 0, 0, 1]), ({"max_length": 0}, [1] * 4), ({}, [0] * 4)):
            queue = QueueManager([SQUARE], fps=10, **options)
            self.assertEqual([queue.update([box(50, 50, 1), box(x, 50, 2)])["1"].alert for x in (0, 0, 50, 50)], list(map(bool, want)), options)

    def test_it_needs_tracks_and_a_clock_and_a_refused_frame_changes_nothing(self) -> None:
        queue = QueueManager([SQUARE])
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "QueueManager needs the time"): queue.update([])
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, r"QueueManager .*model\.track\(\)"): queue.update([box(50, 50, None)], timestamp=1)
        queue.update([box(50, 50)], timestamp=5)
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "went back"): queue.update([], timestamp=4)
        self.assertEqual(queue.update([box(50, 50)], timestamp=7.5)["1"].waiting, {1: 2.5})
        queue.reset()
        self.assertEqual(queue.update([], timestamp=0)["1"], solutions.QueueStatus("1", 0, 0, {}, False, (), 0, 0.0, 0.0))

    def test_without_its_options_it_agrees_with_the_region_counter(self) -> None:
        rng = random.Random(3)
        zones = {"left": SQUARE, "all": [(0, 0), (100, 0), (100, 100), (0, 100)]}
        queue, region = QueueManager(zones, fps=5, patience=0.5), RegionCounter(zones, fps=5, patience=0.5)
        ended = 0
        last_seen_inside: Dict[str, Dict[Optional[int], bool]] = {name: {} for name in zones}
        for _ in range(300):
            boxes = [box(rng.uniform(0, 120), 50, i, rng.randrange(2)) for i in range(5) if rng.random() < 0.7]
            waiting, inside = queue.update(boxes), region.update(boxes)
            for name in zones:
                a, b = waiting[name], inside[name]
                self.assertEqual({key: a.waiting[key] for key in b.dwell}, b.dwell)
                last_seen_inside[name].update({one.track_id: one.track_id in b.dwell for one in boxes})
                self.assertTrue(all(last_seen_inside[name][key] for key in a.waiting))
                self.assertEqual((a.finished, a.visits, a.mean_wait, a.longest_wait), (b.finished, b.visits, b.mean_dwell, b.max_dwell))
                ended += len(a.finished)
        self.assertGreater(ended, 100)
        self.assertEqual(queue.finish(), region.finish())

    @unittest.skipIf(pillow is None, "Pillow is not installed")
    def test_draw(self) -> None:
        image = pillow.new("RGB", (200, 100), "white")
        queue = QueueManager({"a": SQUARE, "b": [(x + 100, y) for x, y in SQUARE]}, fps=1, max_length=0)
        plain = queue.draw(image)
        queue.update([box(150, 50)])
        out = queue.draw(image)
        self.assertEqual([[picture.getpixel((x, 20)) == RED for x in (30, 130)] for picture in (plain, out)], [[False, False], [False, True]])
        queue.reset()
        self.assertEqual(queue.draw(image).tobytes(), plain.tobytes())
        many = QueueManager([[(x + 5 * i, y) for x, y in SQUARE] for i in range(45)])
        self.assertNotIn(RED, [color for _, color in many.draw(image).getcolors(20000)])
        self.assertEqual(image.getcolors(), [(20000, (255, 255, 255))])


class TestDistanceCalculator(unittest.TestCase):
    def test_every_pair_from_the_closest(self) -> None:
        boxes = [box(0, 0, 1), box(30, 40, 2, 1), box(0, 10, 3)]
        pairs = DistanceCalculator().update(result(boxes))
        self.assertEqual([(p.first.track_id, p.second.track_id, round(p.value, 3)) for p in pairs], [(1, 3, 10.0), (2, 3, 42.426), (1, 2, 50.0)])
        self.assertEqual((pairs[0].points, pairs[0].close, pairs[0].alert), (((0, 0), (0, 10)), False, False))
        self.assertEqual([p.value for p in DistanceCalculator(classes=["person"], pixels_per_meter=4).update(result(boxes))], [2.5])
        self.assertEqual((DistanceCalculator().update(boxes[:1]), DistanceCalculator().unit, DistanceCalculator(pixels_per_meter=1).unit), ([], "px", "m"))

    def test_the_anchor_is_what_is_measured(self) -> None:
        boxes = [box(0, 0, 1, size=20), box(0, 40, 2, size=40)]
        self.assertEqual([DistanceCalculator(anchor=a).update(boxes)[0].value for a in ("center", "bottom", "top")], [40, 50, 30])

    def alerts(self, gaps: DistanceCalculator, places: Iterable[Optional[float]]) -> List[bool]:
        """Whether each frame has an alert, for two objects that are this far apart. None: the second one is not seen."""
        out = []
        for i, x in enumerate(places):
            pair = [box(0, 0, 1)] + ([box(x, 0, 2)] if x is not None else [])
            out.append(any(p.alert for p in gaps.update(pair[:: 1 if i % 2 else -1])))  # The order of the boxes does not matter.
        return out

    def test_one_encounter_is_one_alert(self) -> None:
        self.assertEqual(self.alerts(DistanceCalculator(min_distance=20), [30, 20, 19, 5, 19, 30, 10]), [False, False, True, False, False, False, False])
        for away in (30, None):
            for frames in range(5):
                gaps = DistanceCalculator(min_distance=20, cooldown=2)
                self.assertEqual(self.alerts(gaps, [5, *[away] * frames, 5])[-1], frames > 2, (away, frames))
        self.assertEqual(self.alerts(DistanceCalculator(min_distance=20, cooldown=0), [5, 5, 30, 5]), [True, False, False, True])

    def test_the_limit_has_the_unit_of_the_distance(self) -> None:
        near = DistanceCalculator(min_distance=2, pixels_per_meter=10)
        self.assertEqual([[p.close for p in near.update([box(0, 0, 1), box(x, 0, 2)])] for x in (21, 19)], [[False], [True]])

    def test_exactly_at_the_limit_is_not_too_close(self) -> None:
        for scale in range(1, 200):
            near = DistanceCalculator(min_distance=2, pixels_per_meter=scale)
            seen = [near.update([box(0, 0, 1), box(x, 0, 2)])[0] for x in (2 * scale, 2 * scale - 1)]
            self.assertEqual([(p.close, p.alert) for p in seen], [(False, False), (True, True)], scale)

    def test_without_tracks_every_close_frame_is_an_alert(self) -> None:
        gaps = DistanceCalculator(min_distance=20)
        for _ in range(3):
            pair, = gaps.update(result([box(0, 0, None), box(9, 0, None)], tracked=False))
            self.assertEqual((pair.close, pair.alert), (True, True))

    def test_reset_and_no_state_for_those_who_left(self) -> None:
        gaps = DistanceCalculator(min_distance=20, cooldown=3)
        for i in range(500): gaps.update([box(0, 0, i), box(5, 0, i + 1000)])
        self.assertLessEqual(len(gaps._close), 5)
        self.assertEqual(self.alerts(gaps, [5, 5]), [True, False])
        gaps.reset()
        self.assertEqual(self.alerts(gaps, [5]), [True])

    @unittest.skipIf(pillow is None, "Pillow is not installed")
    def test_draw_shows_every_pair_or_those_that_are_too_close(self) -> None:
        image = pillow.new("RGB", (200, 100), "white")
        boxes = [box(5, 5, 1), box(5, 95, 2), box(195, 5, 3)]
        for gaps, want in ((DistanceCalculator(), [False, True, True]), (DistanceCalculator(min_distance=100), [True, True, False]), (DistanceCalculator(min_distance=5), [False] * 3)):
            gaps.update(boxes)
            near, far = (gaps.draw(image).getpixel(at) for at in ((5, 20), (40, 5)))
            self.assertEqual([near == RED, near != (255, 255, 255), far != (255, 255, 255)], want)
        self.assertEqual(image.getcolors(), [(20000, (255, 255, 255))])

    @unittest.skipIf(pillow is None, "Pillow is not installed")
    def test_a_label_does_not_hide_a_short_line(self) -> None:
        def red(start: Tuple[float, float], end: Tuple[float, float], size: Tuple[int, int]) -> Any:
            gaps = DistanceCalculator(min_distance=200)
            gaps.update([box(*start, 1), box(*end, 2)])
            out = gaps.draw(pillow.new("RGB", size, "white"))
            return lambda x, y: 0 <= x < size[0] and 0 <= y < size[1] and out.getpixel((x, y)) == RED

        # Where the label is: below, above at the bottom, and beside the line in an image that is too low for both.
        for start, end, size, label in (
            ((100, 5), (112, 5), (200, 100), (0, 1)), ((100, 50), (112, 50), (200, 100), (0, 1)), ((100, 95), (112, 95), (200, 100), (0, -1)),
            ((100, 12), (112, 12), (200, 31), (1, 0)), ((185, 12), (197, 12), (200, 31), (-1, 0)), ((100, 50), (100, 50), (200, 100), (0, 1)),
        ):
            is_red, (x, y) = red(start, end, size), (round((start[0] + end[0]) / 2), start[1])
            self.assertEqual([is_red(x, y + d) for d in (-3, 0, 3)], [False, True, False], (start, size))
            sides = {(dx, dy) for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)) if any(is_red(x + dx * d, y + dy * d) for d in range(5 + 7 * abs(dx), 18))}
            self.assertEqual(sides, {label}, (start, size))

        # Around the length where the label starts to fit between the ends, which depends on the font, and with ends between
        # two pixels: some of the line is always outside the label, which is red in the rows above and below the line too.
        for upright in (False, True):
            for quarter in range(40, 320):
                near, far = 20.125, 20.125 + quarter / 4
                is_red = red((50, near), (50, far), (200, 200)) if upright else red((near, 50), (far, 50), (200, 200))
                above, line, below = ([v for v in range(200) if (is_red(50 + d, v) if upright else is_red(v, 50 + d))] for d in (-3, 0, 3))
                label = above + below or [200]
                self.assertGreaterEqual(sum(not min(label) <= v <= max(label) for v in line), 4, (upright, far - near))


Person = Tuple[int, Optional[float]]


def poses(people: Sequence[Person], *, conf: Optional[Sequence[float]] = (0.9, 0.9, 0.9), tracked: bool = True) -> Results:
    """A tracked frame with a joint per ``(track id, degrees)``. Without degrees nothing says where its keypoints are."""
    boxes = tuple(box(50, 50, key, key % 2) for key, _ in people)
    joints = []
    for _, degrees in people:
        turn = math.radians(degrees or 0)
        joints.append(((50.0, 20.0), (50.0, 50.0), (50 + 40 * math.sin(turn), 50 - 40 * math.cos(turn))) if degrees is not None else ())
    seen = tuple(tuple(conf) if joint else () for joint in joints) if conf is not None else None
    effective: Any = None
    return Results(PredictionResult(100, 100, boxes, Timing(0, 0, 0, 0), "cpu", "f32", effective), NAMES,
                   tracks=TrackResult(0, len(boxes), 0, boxes) if tracked else None, keypoints=Keypoints(tuple(joints), (100, 100), seen))


class TestRepCounter(unittest.TestCase):
    def follow(self, counter: RepCounter, angles: Iterable[Optional[float]], **options: Any) -> List[RepStatus]:
        return [counter.update(poses([(1, angle)], **options))[1] for angle in angles]

    def test_there_and_back_is_one(self) -> None:
        seen = self.follow(RepCounter((0, 1, 2), up_angle=150, down_angle=90), [120, 170, 120, 80, 100, 85, 120, 160, 175, 60, 150])
        self.assertEqual([s.stage for s in seen], [None, "up", "up", "down", "down", "down", "down", "up", "up", "down", "up"])
        self.assertEqual([s.count for s in seen], [0] * 7 + [1] * 3 + [2])
        self.assertEqual([i for i, s in enumerate(seen) if s.completed], [7, 10])
        self.assertAlmostEqual(seen[0].angle or 0, 120)

    def test_it_counts_in_the_stage_where_somebody_began(self) -> None:
        self.assertEqual([s.count for s in self.follow(RepCounter(range(3)), [30, 170, 30, 170, 30])], [0, 0, 1, 1, 2])

    def test_everybody_has_a_count_of_their_own(self) -> None:
        counter = RepCounter((0, 1, 2))
        for frame in range(40):
            counter.update(poses([(key, 170 if frame // key % 2 else 40) for key in (1, 2, 5)][:: 1 if frame % 2 else -1]))
        self.assertEqual((counter.counts, counter.total), ({1: 19, 2: 9, 5: 3}, 31))
        only = RepCounter((0, 1, 2), classes=["car"])
        self.assertEqual(list(only.update(poses([(1, 90), (2, 90), (3, 90)]))), [1, 3])
        counter.reset()
        self.assertEqual((counter.counts, counter.total, self.follow(counter, [170])[0].count), ({}, 0, 0))

    def test_a_joint_that_cannot_be_seen_changes_nothing(self) -> None:
        for hidden in ({"conf": (0.9, 0.9, 0.4)}, {"conf": (0.4, 0.9, 0.9)}):
            counter = RepCounter((0, 1, 2))
            self.follow(counter, [170, 40])
            self.assertEqual(self.follow(counter, [170], **hidden), [RepStatus(0, "down", None, False)])
            self.assertEqual(self.follow(counter, [None, 170])[1].count, 1)
        self.assertEqual([s.count for s in self.follow(RepCounter((0, 1, 2)), [170, None, 40, 170], conf=None)], [0, 0, 0, 1])  # No probabilities.
        self.assertEqual(self.follow(RepCounter((0, 1, 2), min_conf=0.3), [170], conf=(0.3, 0.3, 0.3))[0].stage, "up")

    def test_the_angle(self) -> None:
        for degrees in (0, 1, 45, 90, 135, 179, 180, 181, 270, 359):
            for order in ((0, 1, 2), (2, 1, 0)):
                angle = RepCounter(order).update(poses([(1, degrees)]))[1].angle
                self.assertAlmostEqual(angle or 0, min(degrees, 360 - degrees), places=5)
        same = Keypoints((((5.0, 5.0), (5.0, 5.0), (9.0, 9.0)),), (100, 100), ((1.0, 1.0, 1.0),))
        broken = [Keypoints((((5.0, bad), (5.0, 5.0), (9.0, 9.0)),), (100, 100), seen) for bad in (math.nan, math.inf) for seen in (None, ((1.0, 1.0, 1.0),))]
        for keypoints in (same, *broken):
            frame = poses([(1, 0)]); frame.keypoints = keypoints
            self.assertEqual(RepCounter((0, 1, 2)).update(frame)[1], RepStatus(0, None, None, False))  # No angle, and not "down".

    def test_it_says_what_it_needs(self) -> None:
        counter = RepCounter((0, 1, 2))
        for source in (result([box(5, 5)]), [box(5, 5)], [poses([(1, 90)])]):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "pose model"): counter.update(source)  # type: ignore[arg-type]
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, r"model\.track\(\)"): counter.update(poses([(1, 90)], tracked=False))
        far = RepCounter((0, 1, 7))
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "keypoints 0 to 2, so there is no keypoint 7"): far.update(poses([(1, 90)]))
        self.assertEqual((far._people.frame, counter._people.frame), (-1, -1))

    def test_who_is_gone_for_long_starts_again(self) -> None:
        counter = RepCounter((0, 1, 2), forget_after=2)
        self.follow(counter, [170, 40, 170])
        counter.update(poses([]))
        self.assertEqual(self.follow(counter, [40, 170])[1].count, 2)
        counter.update(poses([]))
        self.assertEqual(counter.counts, {1: 2})
        counter.update(poses([]))
        self.assertEqual(counter.counts, {})  # As the next frame will have it.
        self.assertEqual((self.follow(counter, [40])[0].count, counter.total), (0, 2))

    @unittest.skipIf(pillow is None, "Pillow is not installed")
    def test_draw(self) -> None:
        image, counter = pillow.new("RGB", (100, 100), "white"), RepCounter((0, 1, 2))
        counter.update(poses([(1, 90), (3, None)]))
        out = counter.draw(image)
        self.assertTrue(all(out.getpixel(at) != (255, 255, 255) for at in ((50, 22), (88, 50))))
        self.assertEqual((out.getpixel((95, 95)), image.getcolors()), ((255, 255, 255), [(10000, (255, 255, 255))]))

    @_helpers.needs_library
    def test_with_a_real_pose_model(self) -> None:
        if (models := _helpers.task_models()) is None: self.skipTest("no built folo program")
        frame = (_helpers.synthetic_rgb_bytes(96, 64), 96, 64)
        low: Dict[str, Any] = {"high_thresh": 0.0005, "low_thresh": 0.0001, "new_track_thresh": 0.0005}
        for name in ("pose", "pose2"):  # With and without probabilities.
            with folo.Folo(models[name], device="cpu", imgsz=192) as model:
                counter = RepCounter((0, 1, 2), min_conf=0)
                angles = 0
                for tracked in model.track([frame] * 3, conf=0.0005, tracker=low):
                    people = counter.update(tracked)
                    self.assertEqual(list(people), tracked.boxes.id)
                    angles += sum(status.angle is not None for status in people.values())
                self.assertGreater(angles, 0)


class TestSettings(unittest.TestCase):
    def test_bad_settings_are_refused(self) -> None:
        nan, joint = float("nan"), (0, 1, 2)
        for make in (
            lambda: QueueManager({}), lambda: QueueManager([[(0, 0), (9, 9)]]), lambda: QueueManager([SQUARE], fps=0), lambda: QueueManager([SQUARE], min_wait=-1),
            lambda: QueueManager([SQUARE], max_length=1.5), lambda: QueueManager([SQUARE], max_length=-1), lambda: QueueManager([SQUARE], max_wait=nan),
            lambda: QueueManager([SQUARE], patience=-1), lambda: DistanceCalculator(pixels_per_meter=0), lambda: DistanceCalculator(min_distance=0),
            lambda: DistanceCalculator(min_distance=True), lambda: DistanceCalculator(cooldown=-1), lambda: DistanceCalculator(anchor="feet"),
            lambda: RepCounter(joint[:2]), lambda: RepCounter((0, 1, 1)), lambda: RepCounter((0, 1, -1)), lambda: RepCounter((0, 1, True)), lambda: RepCounter("012"), lambda: RepCounter({0, 1, 2}),  # type: ignore[arg-type]
            lambda: RepCounter(5), lambda: RepCounter(joint, up_angle=90, down_angle=90), lambda: RepCounter(joint, up_angle=181), lambda: RepCounter(joint, down_angle=0),
            lambda: RepCounter(joint, min_conf=1.1), lambda: RepCounter(joint, forget_after=0), lambda: RepCounter(joint, classes=[]),
        ):
            with self.assertRaises(folo.FoloInvalidConfigError): make()


if __name__ == "__main__":
    unittest.main()
