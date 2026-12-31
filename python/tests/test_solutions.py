"""Counting, regions, speed, heat maps and anonymization on boxes that move as written down here."""

from __future__ import annotations

import dataclasses, math, unittest, warnings
from typing import Any, Iterable, List, Optional, Tuple

import _helpers
import folo
from folo import DetectionBox, PredictionResult, Results, Timing, TrackResult, solutions
from folo.solutions import Heatmap, ObjectBlurrer, ObjectCounter, RegionCounter, SpeedEstimator, _common

pillow = _helpers.optional_import("PIL.Image")
np = _helpers.optional_import("numpy")
NAMES = {0: "person", 1: "car", 2: "face"}
SQUARE = [(20, 20), (80, 20), (80, 80), (20, 80)]


def box(x: float, y: float, track: Optional[int] = 1, kind: int = 0, size: float = 10) -> DetectionBox:
    """A box with its middle at a point."""
    half = size / 2
    return DetectionBox(x - half, y - half, x + half, y + half, 0.9, kind, NAMES[kind], track)


def result(boxes: Iterable[DetectionBox], *, tracked: bool = True, image: Any = None, size: Tuple[int, int] = (100, 100), bgr: bool = False) -> Results:
    """What `track` or `predict` gives for one frame."""
    found = tuple(boxes)
    effective: Any = None
    prediction = PredictionResult(size[0], size[1], found, Timing(0, 0, 0, 0), "cpu", "f32", effective)
    return Results(prediction, NAMES, orig_img=image, tracks=TrackResult(0, len(found), 0, found) if tracked else None, bgr=bgr)


class TestInput(unittest.TestCase):
    def test_every_kind_of_result_works(self) -> None:
        boxes = (box(10, 10), box(50, 50, track=2, kind=1))
        for source in (result(boxes), TrackResult(0, 2, 0, boxes), result(boxes).prediction, list(boxes), iter(boxes)):
            counter = RegionCounter([SQUARE], fps=1)
            self.assertEqual(counter.update(source)["1"].per_class, {"car": 1})

    def test_classes_are_ids_or_names(self) -> None:
        for classes in ("car", 1, ["car"], [1, "face"]):
            status = RegionCounter([SQUARE], fps=1, classes=classes).update(result([box(50, 50), box(40, 40, 2, 1)]))
            self.assertEqual(status["1"].per_class, {"car": 1}, classes)

    def test_a_class_that_the_model_lacks_is_an_error_even_without_boxes(self) -> None:
        for classes in (["licence_plate"], [7]):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, r"has no class '?(licence_plate|7)'? \(it has person, car, face\)"):
                ObjectCounter(SQUARE, classes=classes).update(result([]))
        # The results of the native classes know the names too. Plain boxes do not.
        prediction = result([]).prediction
        for source in (dataclasses.replace(prediction, class_names=("person", "face")), TrackResult(0, 0, 0, (), class_names={0: "person", 2: "face"})):
            RegionCounter([SQUARE], fps=1, classes=["face"]).update(source)
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "has no class 'car' .it has person, face"): RegionCounter([SQUARE], fps=1, classes=["car"]).update(source)
        self.assertEqual(RegionCounter([SQUARE], fps=1, classes=["car"]).update([])["1"].count, 0)
        for classes in ([], [1.5], [True]):
            with self.assertRaises(folo.FoloInvalidConfigError): ObjectCounter(SQUARE, classes=classes)

    def test_what_follows_objects_needs_tracks(self) -> None:
        for solution in (ObjectCounter(SQUARE), SpeedEstimator(fps=1, pixels_per_meter=1)):
            for source in (result([], tracked=False), [box(1, 1, track=None)]):
                with self.assertRaisesRegex(folo.FoloInvalidConfigError, r"model\.track\(\)"): solution.update(source)
        with self.assertRaisesRegex(TypeError, "one by one"): ObjectCounter(SQUARE).update([result([])])

    def test_bad_settings_are_refused(self) -> None:
        nan, line = float("nan"), [(0, 0), (9, 9)]
        for make in (
            lambda: ObjectCounter([(1, 1)]), lambda: ObjectCounter([(1, 1), (1, 1)]), lambda: ObjectCounter([(0, 0), (1, 1), (2, 2)]),
            lambda: ObjectCounter([(0, nan), (1, 1)]), lambda: ObjectCounter("ab"), lambda: ObjectCounter(5), lambda: ObjectCounter(line, margin=-1),
            lambda: ObjectCounter(line, anchor="middle"), lambda: ObjectCounter(line, anchor=[]), lambda: ObjectCounter(line, forget_after=0),
            lambda: RegionCounter({}), lambda: RegionCounter([line]), lambda: RegionCounter([SQUARE], fps=0), lambda: RegionCounter([SQUARE], patience=-1),
            lambda: SpeedEstimator(fps=1), lambda: SpeedEstimator(pixels_per_meter=0), lambda: SpeedEstimator(lines=(line, line)),
            lambda: SpeedEstimator(lines=(line,), distance=1), lambda: SpeedEstimator(pixels_per_meter=1, lines=(line, line), distance=1),
            lambda: SpeedEstimator(pixels_per_meter=1, distance=1), lambda: SpeedEstimator(pixels_per_meter=1, unit="knots"),
            lambda: SpeedEstimator(pixels_per_meter=1, window=0), lambda: Heatmap(cell=0), lambda: Heatmap(decay=0), lambda: Heatmap(decay=1.1),
            lambda: Heatmap(size=(0, 5)), lambda: Heatmap(size=5), lambda: Heatmap(colormap="gray"), lambda: Heatmap(anchor="bottom"),
            lambda: ObjectBlurrer(mode="mosaic"), lambda: ObjectBlurrer(strength=0), lambda: ObjectBlurrer(padding=-1), lambda: ObjectBlurrer(hold=1.5),
        ):
            with self.assertRaises(folo.FoloInvalidConfigError): make()


class TestObjectCounter(unittest.TestCase):
    """The line goes from left to right at y=50, so down is in."""

    LINE = [(20, 50), (80, 50)]

    def walk(self, counter: ObjectCounter, path: Iterable[Tuple[float, float]], track: int = 1, kind: int = 0) -> List[str]:
        return [event.direction for at in path for event in counter.update([box(*at, track, kind)])]

    def test_directions_and_classes(self) -> None:
        counter = ObjectCounter(self.LINE)
        self.assertEqual(self.walk(counter, [(50, 40), (50, 60), (50, 70), (50, 30)]), ["in", "out"])
        self.assertEqual(self.walk(counter, [(30, 90), (30, 10)], track=2, kind=1), ["out"])
        self.assertEqual((counter.in_count, counter.out_count), (1, 2))
        self.assertEqual(counter.per_class, {"person": {"in": 1, "out": 1}, "car": {"in": 0, "out": 1}})
        self.assertEqual(self.walk(ObjectCounter(self.LINE[::-1]), [(50, 40), (50, 60)]), ["out"])

    def test_the_event_says_who_when_and_where(self) -> None:
        counter = ObjectCounter(self.LINE)
        counter.update([])
        counter.update([box(40, 45, 9, 1)])
        self.assertEqual(counter.update([box(42, 55, 9, 1)]), [solutions.Crossing(9, 1, "car", "in", 2, (42, 55))])

    def test_only_the_piece_between_the_points_counts(self) -> None:
        self.assertEqual(self.walk(ObjectCounter(self.LINE), [(10, 40), (10, 60)]), [])
        around = [(50, 40), (90, 40), (90, 60), (50, 60)]  # Past the end, and back under the line.
        self.assertEqual(self.walk(ObjectCounter(self.LINE), around), [])
        self.assertEqual(self.walk(ObjectCounter(self.LINE), [*around, (50, 40)]), ["out"])

    def test_stops_on_the_line(self) -> None:
        self.assertEqual(self.walk(ObjectCounter(self.LINE), [(50, 40), (50, 50), (50, 50), (50, 60)]), ["in"])
        self.assertEqual(self.walk(ObjectCounter(self.LINE), [(50, 40), (50, 50), (50, 40)]), [])
        self.assertEqual(self.walk(ObjectCounter(self.LINE), [(50, 50), (50, 60)]), [])  # Nobody saw where it came from.

    def test_a_margin_ignores_jitter(self) -> None:
        jitter = [(50, 40), (50, 51), (50, 49), (50, 52), (50, 48), (50, 60)]
        self.assertEqual(self.walk(ObjectCounter(self.LINE), jitter), ["in", "out", "in", "out", "in"])
        self.assertEqual(self.walk(ObjectCounter(self.LINE, margin=3), jitter), ["in"])
        self.assertEqual(self.walk(ObjectCounter(SQUARE, margin=3), [(50, 10), (50, 21), (50, 19), (50, 22), (50, 40), (50, 79), (50, 81), (50, 90)]), ["in", "out"])

    def test_a_gap_in_the_track_still_counts_until_it_is_forgotten(self) -> None:
        for gap, want in ((5, ["in"]), (6, [])):
            counter = ObjectCounter(self.LINE, forget_after=5)
            self.walk(counter, [(50, 40)])
            for _ in range(gap - 1): counter.update([])
            self.assertEqual(self.walk(counter, [(50, 60)]), want, gap)

    def test_an_object_that_is_first_seen_within_the_margin(self) -> None:
        walks = (([(50, 47), (50, 60)], ["in"]), ([(50, 47), (50, 52), (50, 40)], []), ([(50, 53), (50, 47), (50, 60)], []), ([(50, 50), (50, 60)], []))
        for path, want in walks: self.assertEqual(self.walk(ObjectCounter(self.LINE, margin=5), path), want, path)

    def test_turning_around_within_the_margin_is_no_crossing_later(self) -> None:
        around = [(90, 40), (90, 60), (50, 60)]
        for start in ([(50, 40), (50, 52), (50, 48)], [(50, 40), (50, 52), (50, 40)], [(50, 40), (50, 50), (50, 48)]):
            self.assertEqual(self.walk(ObjectCounter(self.LINE, margin=5), [*start, *around]), [], start)
        self.assertEqual(self.walk(ObjectCounter(self.LINE, margin=5), [(50, 40), (50, 52), (50, 48), (50, 53), (50, 60)]), ["in"])

    def test_region_counts_entering_and_leaving(self) -> None:
        counter = ObjectCounter(SQUARE)
        self.assertEqual(self.walk(counter, [(50, 50), (50, 90), (50, 50), (90, 50)]), ["out", "in", "out"])
        notched = [(0, 0), (100, 0), (100, 100), (50, 50), (0, 100)]  # The bottom has a notch.
        self.assertEqual(self.walk(ObjectCounter(notched), [(50, 40), (50, 90), (80, 70)]), ["out", "in"])

    def test_the_anchor_decides_when(self) -> None:
        path = [(50, y) for y in range(40, 61, 2)]
        frames = {}
        for anchor in ("top", "center", "bottom"):
            counter = ObjectCounter(self.LINE, anchor=anchor)
            frames[anchor] = [event.frame for at in path for event in counter.update([box(*at)])]
        self.assertEqual(frames, {"bottom": [3], "center": [6], "top": [8]})

    def test_many_tracks_leave_no_state_behind(self) -> None:
        counter = ObjectCounter(self.LINE, forget_after=10)
        for track in range(500): counter.update([box(50, 40, track)])
        self.assertLess(len(counter._tracks._states), 50)
        counter.reset()
        self.assertEqual((counter.in_count, counter.per_class, len(counter._tracks._states)), (0, {}, 0))

    @unittest.skipIf(pillow is None, "Pillow is not installed")
    def test_draw_leaves_the_image_alone(self) -> None:
        image = pillow.new("RGB", (100, 100))
        for region in (self.LINE, SQUARE):
            drawn = ObjectCounter(region).draw(image)
            self.assertEqual((image.getbbox(), drawn.size), (None, (100, 100)))
            self.assertNotEqual(drawn.getpixel((22, 50 if region is self.LINE else 20)), (0, 0, 0))


class TestRegionCounter(unittest.TestCase):
    def test_occupancy_without_tracks_needs_no_clock(self) -> None:
        zones = RegionCounter({"left": [(0, 0), (50, 0), (50, 100), (0, 100)], "all": [(0, 0), (100, 0), (100, 100), (0, 100)]})
        status = zones.update(result([box(20, 50, None), box(70, 50, None, 1), box(80, 50, None, 1)], tracked=False))
        self.assertEqual({name: (s.count, dict(s.per_class), dict(s.dwell)) for name, s in status.items()},
                         {"left": (1, {"person": 1}, {}), "all": (3, {"person": 1, "car": 2}, {})})
        self.assertEqual([(s.count, s.peak) for s in zones.update([]).values()], [(0, 1), (0, 3)])
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "pass fps="): zones.update([box(20, 50)])

    def test_dwell_and_visits(self) -> None:
        zones = RegionCounter({"till": SQUARE}, fps=10, patience=0.5)
        for _ in range(11): status = zones.update([box(50, 50, 1), box(5, 5, 2)])["till"]
        self.assertEqual((status.dwell, status.visits, status.finished), ({1: 1.0}, 0, ()))
        for _ in range(5): status = zones.update([box(5, 5, 1)])["till"]  # Not seen inside for as long as the patience.
        self.assertEqual((status.count, status.visits), (0, 0))
        status = zones.update([])["till"]
        self.assertEqual([(v.track_id, v.class_name, v.entered, v.left, v.seconds) for v in status.finished], [(1, "person", 0.0, 1.0, 1.0)])
        self.assertEqual((status.visits, status.mean_dwell, status.max_dwell, status.peak), (1, 1.0, 1.0, 1))

    def test_flicker_does_not_end_a_visit_and_a_return_starts_another(self) -> None:
        zones = RegionCounter([SQUARE], patience=1)
        for now, present in ((0, 1), (0.9, 0), (1, 1), (2, 1)): status = zones.update([box(50, 50)] * present, timestamp=now)["1"]
        self.assertEqual((status.dwell, status.visits), ({1: 2}, 0))
        self.assertEqual(zones.update([], timestamp=2.5)["1"].visits, 0)
        status = zones.update([box(50, 50)], timestamp=5)["1"]
        self.assertEqual((status.dwell, status.visits, status.finished[0].seconds), ({1: 0}, 1, 2))
        zones.update([box(50, 50)], timestamp=6)
        self.assertEqual([(v.region, v.seconds) for v in zones.finish()], [("1", 1)])
        self.assertEqual(zones.finish(), [])
        status = zones.update([], timestamp=6)["1"]
        self.assertEqual((status.visits, status.mean_dwell, status.max_dwell), (2, 1.5, 2))

    def test_only_a_frame_without_the_object_can_end_a_visit(self) -> None:
        for patience in (0, 0.1, 0.3):
            zones = RegionCounter([SQUARE], fps=10, patience=patience)
            for _ in range(11): status = zones.update([box(50, 50)])["1"]
            self.assertEqual((status.dwell, status.visits), ({1: 1.0}, 0), patience)
            missed = 0
            while not (status := zones.update([])["1"]).visits: missed += 1
            self.assertEqual((missed, status.finished[0].seconds), (round(patience * 10), 1.0))  # Up to and with the patience.
        for patience, ended in ((0, 1), (0.1, 0)):  # Two frames with the same time: only without patience is the visit over.
            zones = RegionCounter([SQUARE], patience=patience)
            for now in (0, 1): zones.update([box(50, 50, 1)], timestamp=now)
            self.assertEqual(zones.update([], timestamp=1)["1"].visits, ended, patience)
        zones = RegionCounter([SQUARE], patience=1)
        for now in (0, 10): status = zones.update([box(50, 50)], timestamp=now)["1"]  # The camera was away, not the object.
        self.assertEqual((status.dwell, status.visits), ({1: 10}, 0))

    def test_an_open_visit_needs_the_time_of_every_frame(self) -> None:
        zones = RegionCounter([SQUARE])
        zones.update([])
        zones.update([box(50, 50)], timestamp=0)
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "timestamp="): zones.update([])
        self.assertEqual([v.seconds for v in zones.update([], timestamp=2)["1"].finished], [0])
        zones.update([])

    def test_a_refused_time_leaves_the_clock_alone(self) -> None:
        zones = RegionCounter([SQUARE], fps=10)
        for _ in range(12): zones.update([box(50, 50)])
        for wrong in (0, math.nan):
            with self.assertRaises(folo.FoloInvalidConfigError): zones.update([], timestamp=wrong)
        self.assertAlmostEqual(zones.update([box(50, 50)])["1"].dwell[1], 1.2)

    def test_time_does_not_go_back(self) -> None:
        zones = RegionCounter([SQUARE])
        zones.update([], timestamp=5)
        zones.update([], timestamp=5)
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "went back"): zones.update([], timestamp=4)
        zones.reset()
        self.assertEqual(zones.update([box(50, 50)], timestamp=0)["1"].dwell, {1: 0})
        for wrong in ("1", math.inf, True):
            with self.assertRaises(folo.FoloInvalidConfigError): zones.update([], timestamp=wrong)

    @unittest.skipIf(pillow is None, "Pillow is not installed")
    def test_draw(self) -> None:
        zones = RegionCounter({"tür": SQUARE, "b": [(0, 0), (10, 0), (0, 10)]}, fps=1)
        zones.update([box(50, 50)])
        self.assertIsNotNone(zones.draw(pillow.new("RGB", (100, 100))).getbbox())


class TestSpeedEstimator(unittest.TestCase):
    def test_a_scale(self) -> None:
        for unit, want in (("m/s", 5.0), ("km/h", 18.0), ("mph", 11.184681)):
            speed = SpeedEstimator(fps=10, pixels_per_meter=20, unit=unit)
            seen = [speed.update([box(10 * i, 50), box(5, 5, 2)]) for i in range(20)]
            self.assertEqual(seen[4], {})  # Less than the window of half a second.
            for now in seen[5:]: self.assertAlmostEqual(now[1], want, places=5)
            self.assertEqual(seen[-1][2], 0.0)
            self.assertAlmostEqual(speed.speeds[1], want, places=5)

    def test_the_window_follows_a_change_and_smooths_jitter(self) -> None:
        speed = SpeedEstimator(fps=10, pixels_per_meter=1, unit="m/s", window=1)
        seen = [speed.update([box(x, 0)]).get(1) for x in (*range(0, 20), *([19] * 10))]
        self.assertAlmostEqual(seen[19], 10.0)
        self.assertAlmostEqual(seen[24], 5.0)
        self.assertEqual(seen[29], 0.0)
        shaky = SpeedEstimator(fps=10, pixels_per_meter=1, unit="m/s", window=1)
        steady = [shaky.update([box(i + (i % 2), 0)]).get(1) for i in range(30)]
        self.assertLessEqual(max(abs(v - 10) for v in steady if v is not None), 1.0)

    def test_a_tiny_window_takes_the_last_step(self) -> None:
        for window in (1e-9, 1e-6, 1e-3):
            speed = SpeedEstimator(fps=10, pixels_per_meter=1, unit="m/s", window=window)
            seen = [speed.update([box(x, 0)]) for x in (0, 1, 3)]
            self.assertEqual(seen[0], {})
            self.assertAlmostEqual(seen[1][1], 10.0)
            self.assertAlmostEqual(seen[2][1], 20.0)
        still = SpeedEstimator(pixels_per_meter=1, window=1e-9)
        self.assertEqual([still.update([box(x, 0)], timestamp=1) for x in (0, 5, 9)], [{}] * 3)  # Three frames of the same time.
        late = SpeedEstimator(pixels_per_meter=1, unit="m/s", window=0.1)
        for i in range(3): seen_late = late.update([box(i, 0)], timestamp=1.8e9 + i / 10)  # Seconds since 1970 have few digits left.
        self.assertAlmostEqual(seen_late[1], 10.0, places=4)

    def test_two_lines_with_times_between_the_frames(self) -> None:
        lines = ([(100, 0), (100, 100)], [(400, 0), (400, 100)])
        speed = SpeedEstimator(fps=1, lines=lines, distance=30, unit="m/s")
        seen = [speed.update([box(x, 50)]).get(1) for x in (50, 150, 250, 350, 450, 550)]  # 300 pixels in 3 seconds.
        self.assertEqual(seen[:4], [None] * 4)
        self.assertAlmostEqual(seen[4], 10.0)
        self.assertAlmostEqual(seen[5], 10.0)
        back = [speed.update([box(x, 50)])[1] for x in (450, 250, 50)]  # Twice as fast, and measured again.
        self.assertAlmostEqual(back[0], 10.0)
        self.assertAlmostEqual(back[2], 20.0)

    def test_both_lines_in_one_step(self) -> None:
        lines = ([(10, 0), (10, 100)], [(40, 0), (40, 100)])
        speed = SpeedEstimator(fps=1, lines=lines, distance=6, unit="m/s")
        speed.update([box(60, 50)])
        self.assertAlmostEqual(speed.update([box(0, 50)])[1], 12.0)  # Half of the way, so half a second.

    def test_turning_back_at_the_first_line_measures_from_the_last_time(self) -> None:
        lines = ([(10, 0), (10, 100)], [(40, 0), (40, 100)])
        speed = SpeedEstimator(fps=1, lines=lines, distance=6, unit="m/s")
        for x in (5, 15, 5): self.assertEqual(speed.update([box(x, 50)]), {})
        self.assertEqual(speed.update([box(15, 50)]), {})
        self.assertAlmostEqual(speed.update([box(65, 50)])[1], 6 / 1.0)

    def test_timestamps_and_the_missing_clock(self) -> None:
        speed = SpeedEstimator(pixels_per_meter=1, unit="m/s", window=1)
        for now, x in ((0, 0), (0.4, 4), (1.5, 15)): seen = speed.update([box(x, 0)], timestamp=now)
        self.assertAlmostEqual(seen[1], 10.0)
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "timestamp="): speed.update([])
        speed.reset()
        self.assertEqual((speed.speeds, speed.update([box(0, 0)], timestamp=0)), ({}, {}))

    @unittest.skipIf(pillow is None, "Pillow is not installed")
    def test_draw(self) -> None:
        black = pillow.new("RGB", (100, 100))
        speed = SpeedEstimator(fps=1, pixels_per_meter=1)
        speed.update([box(50, 50)])
        self.assertIsNone(speed.draw(black).getbbox())
        speed.update([box(50, 50)])
        self.assertIsNotNone(speed.draw(black).getbbox())


class TestHeatmap(unittest.TestCase):
    def test_cells_add_up(self) -> None:
        heat = Heatmap(cell=10)
        self.assertEqual((heat.grid, heat.size), ([], None))
        for _ in range(3): heat.update(result([DetectionBox(0, 0, 20, 10, 0.9, 0), DetectionBox(15, 5, 45, 15, 0.9, 0)], size=(45, 20)))
        self.assertEqual(heat.grid, [[3, 6, 3, 3, 3], [0, 3, 3, 3, 3]])
        self.assertEqual(heat.size, (45, 20))
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "is for 45x20"): heat.update(result([], size=(20, 45)))
        heat.reset()
        self.assertEqual(heat.grid, [])

    def test_the_sum_matches_a_plain_count(self) -> None:
        import random

        rng, heat = random.Random(4), Heatmap(size=(160, 96), cell=8)
        plain = [[0] * 20 for _ in range(12)]
        for _ in range(200):
            x1, y1 = rng.uniform(-40, 170), rng.uniform(-40, 100)
            x2, y2 = x1 + rng.uniform(0, 90), y1 + rng.uniform(0, 90)
            heat.update([DetectionBox(x1, y1, x2, y2, 0.5, 0)])
            for row in range(12):
                for column in range(20):
                    plain[row][column] += x1 < 8 * column + 8 and x2 > 8 * column and y1 < 8 * row + 8 and y2 > 8 * row
        self.assertEqual(heat.grid, plain)

    def test_a_spot_at_the_feet(self) -> None:
        heat = Heatmap(size=(40, 40), cell=10, radius=5, anchor="bottom")
        heat.update([DetectionBox(10, 0, 20, 25, 0.9, 0)])
        self.assertEqual(heat.grid, [[0] * 4, [0] * 4, [0, 1, 0, 0], [0] * 4])

    def test_old_visits_fade(self) -> None:
        heat = Heatmap(size=(20, 10), cell=10, decay=0.5)
        heat.update([DetectionBox(0, 0, 10, 10, 0.9, 0)])
        heat.update([DetectionBox(10, 0, 20, 10, 0.9, 0)])
        self.assertEqual(heat.grid, [[0.5, 1.0]])
        for _ in range(1000): heat.update([DetectionBox(0, 0, 10, 10, 0.9, 0)])  # The weight would not fit a float.
        self.assertAlmostEqual(heat.grid[0][0], 2.0)
        self.assertEqual(heat.grid[0][1], 0.0)

    def test_boxes_alone_do_not_say_the_size(self) -> None:
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "pass size="): Heatmap().update([])

    @unittest.skipIf(pillow is None, "Pillow is not installed")
    def test_draw(self) -> None:
        gray = pillow.new("RGB", (90, 50), (90, 90, 90))
        for colormap in ("turbo", "inferno", "jet"):
            heat = Heatmap(cell=8, colormap=colormap)
            heat.update(result([], size=(90, 50)))
            self.assertEqual(heat.draw(gray).tobytes(), gray.tobytes())
            for _ in range(2): heat.update(result([DetectionBox(0, 0, 32, 50, 0.9, 0)], size=(90, 50)))
            drawn = heat.draw(gray, opacity=1)
            self.assertEqual((drawn.size, drawn.getpixel((88, 25))), ((90, 50), (90, 90, 90)))
            hottest = tuple(int(heat._colors[-1][i : i + 2], 16) for i in (1, 3, 5))
            self.assertEqual(drawn.getpixel((8, 25)), hottest)
            self.assertEqual(heat.draw(gray, opacity=0).tobytes(), gray.tobytes())
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "this image is 50x90"): heat.draw(gray.resize((50, 90)))


@unittest.skipIf(pillow is None, "Pillow is not installed")
class TestObjectBlurrer(unittest.TestCase):
    """The image has stripes, so that anything that is still readable shows."""

    def setUp(self) -> None:
        self.image = pillow.new("RGB", (100, 100))
        self.image.putdata([(255, 255, 255) if x // 2 % 2 else (0, 0, 0) for y in range(100) for x in range(100)])

    def contrast(self, image: Any, area: Tuple[int, int, int, int]) -> int:
        low, high = image.crop(area).convert("L").getextrema()
        return high - low

    def test_modes_cover_the_box_and_nothing_else(self) -> None:
        before = self.image.tobytes()
        for mode, most in (("blur", 60), ("pixelate", 60), ("fill", 0)):
            out = ObjectBlurrer(mode=mode, padding=0).apply(result([box(50, 50, size=40)], tracked=False, image=self.image))
            self.assertLessEqual(self.contrast(out, (36, 36, 64, 64)), most, mode)  # At the edge a blur takes on its colour.
            for area in ((0, 0, 100, 30), (0, 70, 100, 100), (0, 0, 30, 100), (70, 0, 100, 100)):
                self.assertEqual(out.crop(area).tobytes(), self.image.crop(area).tobytes(), mode)
        self.assertEqual(self.image.tobytes(), before)

    def test_strength_grows_with_the_object(self) -> None:
        wide = pillow.new("RGB", (400, 400))
        wide.putdata([(255, 255, 255) if x // 40 % 2 else (0, 0, 0) for y in range(400) for x in range(400)])
        for mode in ("blur", "pixelate"):
            weak, strong = (ObjectBlurrer(mode=mode, strength=s, padding=0).apply([box(200, 200, size=400)], wide) for s in (0.05, 1.0))
            self.assertGreater(self.contrast(weak, (40, 100, 360, 300)), 200, mode)
            self.assertLess(self.contrast(strong, (100, 100, 300, 300)), 60, mode)

    def test_small_boxes_are_covered_too(self) -> None:
        self.image.putdata([(255, 255, 255) if (x + y) % 2 else (0, 0, 0) for y in range(100) for x in range(100)])
        for strength in (0.01, 0.25, 0.5):
            for mode in ("blur", "pixelate"):
                for size in (2, 3, 5, 8, 12, 31):
                    out = ObjectBlurrer(mode=mode, strength=strength, padding=0).apply([DetectionBox(10, 10, 10 + size, 10 + size, 0.9, 2, "face")], self.image)
                    pairs = [(out.getpixel((x, y))[0], self.image.getpixel((x, y))[0]) for x in range(10, 10 + size) for y in range(10, 10 + size)]
                    self.assertLess(sum(a == b for a, b in pairs), len(pairs) / 2, (mode, strength, size))

    def test_every_pixel_is_covered_once_by_the_largest_box(self) -> None:
        def cover(*boxes: DetectionBox) -> Any: return blurrer.apply(list(boxes), self.image)

        small, large, apart = box(48, 50, size=10), box(50, 50, size=40), box(66, 56, size=36)
        for mode in ("blur", "pixelate"):
            blurrer = ObjectBlurrer(mode=mode, strength=0.2, padding=0)
            alone = cover(large).tobytes()
            for boxes in ((large, large), (small, large), (large, small)): self.assertEqual(cover(*boxes).tobytes(), alone, mode)
            want = cover(apart)  # Where two boxes overlap, the larger one counts. The rest of both is covered too.
            want.paste(cover(large).crop((30, 30, 70, 70)), (30, 30, 70, 70))
            for boxes in ((apart, large), (large, apart)): self.assertEqual(cover(*boxes).tobytes(), want.tobytes(), mode)
            # A tracked object is among the detections too.
            frame = result([dataclasses.replace(large, track_id=1)], image=self.image)
            for hold in (0, 3):
                tracked = ObjectBlurrer(mode=mode, strength=0.2, padding=0, hold=hold)
                for _ in range(2): self.assertEqual(tracked.apply(frame).tobytes(), alone, (mode, hold))

    def test_padding_and_boxes_over_the_edge(self) -> None:
        red = ObjectBlurrer(mode="fill", color="red", padding=0.5)
        out = red.apply([box(50, 50, size=20), box(-5, 0, size=20), box(500, 500), box(80, 20, size=0)], self.image)
        painted = {(x, y) for x in range(100) for y in range(100) if out.getpixel((x, y)) == (255, 0, 0)}
        self.assertEqual(painted, {(x, y) for x in range(30, 70) for y in range(30, 70)} | {(x, y) for x in range(15) for y in range(20)})

    def test_classes_and_their_spelling(self) -> None:
        frame = result([box(20, 20), box(70, 70, 2, 2)], tracked=False, image=self.image)
        out = ObjectBlurrer("face", mode="fill").apply(frame)
        self.assertEqual((self.contrast(out, (66, 66, 74, 74)), self.contrast(out, (16, 16, 24, 24))), (0, 255))
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "no class 'faces'"): ObjectBlurrer("faces").apply(frame)

    def test_hold_covers_a_lost_track(self) -> None:
        blurrer = ObjectBlurrer(mode="fill", color="red", hold=2)
        frames = [[box(50, 50, 1)], [], [], [], [box(20, 20, 1)], [box(80, 80, 1)]]
        seen = []
        for boxes in frames:
            out = blurrer.apply(result(boxes, image=self.image))
            seen.append([x for x in (20, 50, 80) if out.getpixel((x, x)) == (255, 0, 0)])
        self.assertEqual(seen, [[50], [50], [50], [], [20], [80]])
        blurrer.reset()
        self.assertEqual(blurrer.apply(result([], image=self.image)).tobytes(), self.image.tobytes())
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, r"model\.track\(\)"): blurrer.apply(result([], tracked=False, image=self.image))

    def test_detections_that_the_tracker_does_not_follow_are_covered_too(self) -> None:
        weak, other, followed = box(20, 20, None, 2), box(50, 50, None, 1), box(80, 80, 1, 2)
        frame = result([weak, other, dataclasses.replace(followed, track_id=None)], image=self.image)
        frame.tracks = TrackResult(1, 1, 0, (followed,))
        frame.boxes = Results(frame.prediction, NAMES, tracks=frame.tracks).boxes
        def seen(source: Any, **options: Any) -> List[int]:
            out = ObjectBlurrer(["face"], mode="fill", color="red", **options).apply(source, self.image)
            return [x for x in (20, 50, 80) if out.getpixel((x, x)) == (255, 0, 0)]

        for hold in (0, 5): self.assertEqual(seen(frame, hold=hold), [20, 80])
        frame._offered = 0.95  # Over the score of all of them: only the track is left.
        self.assertEqual(seen(frame), [80])
        # The results of a video file, and those of the tracker itself, do not have the others. That is said once.
        frame._offered = None
        for source in (frame, frame.tracks):
            with self.assertWarnsRegex(RuntimeWarning, "other detections stay visible"): self.assertEqual(seen(source), [80])
        blurrer = ObjectBlurrer(mode="fill")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(3): blurrer.apply(frame)
        self.assertEqual(len(caught), 1)
        blurrer = ObjectBlurrer(mode="fill")
        with warnings.catch_warnings():  # A call that fails does not use up the warning.
            warnings.simplefilter("error")
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "wrong places"): blurrer.apply(frame, self.image.resize((50, 50)))
        with self.assertWarns(RuntimeWarning): blurrer.apply(frame)

    @unittest.skipIf(_helpers.find_folo_cli() is None, "no built folo library")
    def test_hold_covers_a_weak_face_only_with_lower_tracker_thresholds(self) -> None:
        for options, covered in (({}, False), ({"high_thresh": 0.3, "new_track_thresh": 0.3}, True)):
            blurrer = ObjectBlurrer(["face"], mode="fill", color="red", hold=5)
            with folo.Tracker(**options) as tracker:
                for i in range(8):
                    found = () if i == 6 else (DetectionBox(42, 42, 58, 58, 0.4, 2, "face"),)
                    prediction = dataclasses.replace(result(found).prediction, class_names=tuple(NAMES.values()))
                    out = blurrer.apply(Results(prediction, NAMES, orig_img=self.image, tracks=tracker.update(prediction)))
                    self.assertEqual(out.getpixel((50, 50)) == (255, 0, 0), covered or i != 6, (options, i))

    @unittest.skipIf(_helpers.find_folo_cli() is None, "no built folo library")
    def test_a_face_that_never_scores_well_with_the_real_tracker(self) -> None:
        for score in (0.3, 0.55, 0.7):
            blurrer = ObjectBlurrer(["face"], mode="fill", color="red", hold=10)
            with folo.Tracker() as tracker:
                for i in range(8):
                    x = 30 + 2 * i
                    found = (DetectionBox(x - 8, 42, x + 8, 58, score, 2, "face"),)
                    prediction = dataclasses.replace(result(found).prediction, class_names=tuple(NAMES.values()))
                    out = blurrer.apply(Results(prediction, NAMES, orig_img=self.image, tracks=tracker.update(prediction)))
                    self.assertEqual(out.getpixel((x, 50)), (255, 0, 0), (score, i))

    def test_a_failed_call_uses_up_no_frame_of_hold(self) -> None:
        blurrer = ObjectBlurrer(mode="fill", color="red", hold=1)
        blurrer.apply(result([box(50, 50)]), self.image)
        for _ in range(3):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "wrong places"): blurrer.apply(result([box(20, 20, 2)], size=(50, 50)), self.image)
        out = blurrer.apply(result([]), self.image)
        self.assertEqual([out.getpixel((x, x)) == (255, 0, 0) for x in (20, 50)], [False, True])

    def test_a_warning_as_an_error_uses_up_nothing(self) -> None:
        blurrer = ObjectBlurrer(mode="fill", color="red", hold=1)
        blurrer.apply(result([box(50, 50)]), self.image)
        lost = TrackResult(2, 0, 1, ())
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for _ in range(3):
                with self.assertRaises(RuntimeWarning): blurrer.apply(lost, self.image)
        with self.assertWarns(RuntimeWarning): out = blurrer.apply(lost, self.image)
        self.assertEqual(out.getpixel((50, 50)), (255, 0, 0))

    def test_a_cover_that_fails_uses_up_no_frame_of_hold(self) -> None:
        blurrer = ObjectBlurrer(mode="fill", color="no colour", hold=1)
        with self.assertRaises(ValueError): blurrer.apply(result([box(50, 50)]), self.image)
        self.assertEqual((blurrer._frame, blurrer._held), (0, {}))

    def test_the_image_must_be_there_and_fit(self) -> None:
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "pass it as the second"): ObjectBlurrer().apply([box(5, 5)])
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "wrong places"): ObjectBlurrer().apply(result([], size=(50, 50)), self.image)
        with self.assertRaisesRegex(ValueError, "has no image"): ObjectBlurrer().apply(result([]))

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_opencv_frames_come_out_as_rgb(self) -> None:
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[..., 0] = 255  # Blue in OpenCV's order.
        for out in (ObjectBlurrer().apply(result([], image=frame, bgr=True)), ObjectBlurrer().apply([], frame, bgr=True)):
            self.assertEqual(out.getpixel((5, 5)), (0, 0, 255))


class TestGeometry(unittest.TestCase):
    def test_crossing(self) -> None:
        a, b = (0.0, 0.0), (10.0, 0.0)
        for p, q, want in (((5, -1), (5, 3), 0.25), ((5, 3), (5, -1), 0.75), ((11, -1), (11, 1), None), ((0, -1), (0, 1), 0.5), ((2, 0), (4, 0), None), ((5, 0), (5, 4), 0.0)):
            self.assertEqual(_common.crossing(p, q, a, b), want, (p, q))

    def test_inside_counts_every_point_once_where_polygons_meet(self) -> None:
        left, right = [(0, 0), (50, 0), (50, 100), (0, 100)], [(50, 0), (100, 0), (100, 100), (50, 100)]
        for point in ((0, 0), (50, 0), (50, 50), (99, 99), (25, 99)):
            self.assertEqual(_common.inside(point, left) + _common.inside(point, right), 1, point)


if __name__ == "__main__":
    unittest.main()
