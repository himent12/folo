"""``Results``, its boxes and task containers, and drawing with Pillow (no native library needed)."""

from __future__ import annotations

import json, math, sys, unittest
from unittest import mock

import _helpers
import folo
from folo.types import EffectiveInference, Timing

NAMES = {0: "cat", 1: "dog"}


def prediction(*boxes: folo.DetectionBox, width: int = 100, height: int = 50) -> folo.PredictionResult:
    return folo.PredictionResult(width, height, boxes, Timing(1.0, 2.0, 3.0, 6.0), "cpu", "f32", EffectiveInference.from_dict({}))


CAT = folo.DetectionBox(10.0, 5.0, 30.0, 25.0, 0.9, 0, "cat")
DOG = folo.DetectionBox(50.0, 10.0, 90.0, 40.0, 0.5, 1, "dog")


class TestResults(unittest.TestCase):
    def test_boxes_columns_indexing_and_normalized_coordinates(self) -> None:
        boxes = folo.Results(prediction(CAT, DOG), NAMES).boxes
        self.assertEqual((len(boxes), boxes.cls, boxes.conf, boxes.id, boxes.is_track), (2, [0, 1], [0.9, 0.5], None, False))
        self.assertEqual(boxes.xyxy, [(10.0, 5.0, 30.0, 25.0), (50.0, 10.0, 90.0, 40.0)])
        self.assertEqual(boxes.xywh[0], (20.0, 15.0, 20.0, 20.0))
        # x is divided by the width and y by the height, also when they differ.
        self.assertEqual(boxes.xyxyn[1], (0.5, 0.2, 0.9, 0.8))
        self.assertEqual(boxes.xywhn[0], (0.2, 0.3, 0.2, 0.4))
        self.assertEqual((list(boxes), boxes[1], boxes[-1:].cls), ([CAT, DOG], DOG, [1]))
        self.assertEqual(boxes.data[0], (10.0, 5.0, 30.0, 25.0, 0.9, 0.0))

    def test_tracked_boxes_have_ids_everywhere(self) -> None:
        moved = folo.DetectionBox(11.0, 5.0, 31.0, 25.0, 0.9, 0, "cat", track_id=7, age=2, hits=2)
        result = folo.Results(prediction(CAT, DOG), NAMES, tracks=folo.TrackResult(1, 1, 0, (moved,)))
        self.assertEqual((result.boxes.id, result.boxes.xyxy, result.summary()[0]["track_id"]), ([7], [moved.xyxy], 7))
        self.assertEqual(result.boxes.data[0][4:], (7.0, 0.9, 0.0))
        # A frame that lost every track is still a tracked one, so a loop over the ids works on every frame.
        empty = folo.Results(prediction(CAT), NAMES, tracks=folo.TrackResult(2, 0, 1, ()))
        self.assertEqual((empty.boxes.is_track, empty.boxes.id, empty.boxes[:1].id), (True, [], []))
        self.assertEqual(folo.Boxes((moved,), (50, 100), NAMES).id, [7])
        if _helpers.optional_import("numpy"): self.assertEqual((empty.boxes.numpy().shape, result.boxes.numpy().shape), ((0, 7), (1, 7)))

    def test_summary_json_speed_and_one_line_text(self) -> None:
        result = folo.Results(prediction(CAT, CAT, DOG), NAMES, path="a.jpg")
        self.assertEqual(json.loads(result.to_json()), result.summary())
        self.assertEqual(result.summary()[2], {"name": "dog", "class": 1, "confidence": 0.5, "box": {"x1": 50.0, "y1": 10.0, "x2": 90.0, "y2": 40.0}})
        self.assertEqual(result.summary(normalize=True)[2]["box"]["y2"], 0.8)
        self.assertEqual((result.verbose(), result.orig_shape), ("2 cat, 1 dog, 6.0 ms", (50, 100)))
        self.assertEqual(result.speed, {"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0})

    def test_a_result_is_not_a_list_and_is_true_without_detections(self) -> None:
        empty = folo.Results(prediction(), NAMES)
        self.assertTrue(empty)
        self.assertEqual((len(empty), empty.to_json(), empty.boxes.is_track), (0, "[]", False))
        self.assertIn("no detections", empty.verbose())
        for use in (lambda: empty[0], lambda: iter(empty), lambda: [r for r in empty]):
            with self.assertRaisesRegex(TypeError, "one image gives one Results"): use()

    def test_numpy_rows(self) -> None:
        if _helpers.optional_import("numpy") is None: self.skipTest("NumPy not installed")
        self.assertEqual(folo.Results(prediction(CAT, DOG), NAMES).boxes.numpy().shape, (2, 6))
        self.assertEqual(folo.Results(prediction(), NAMES).boxes.numpy().shape, (0, 6))

    def test_yolo_labels(self) -> None:
        tmp = _helpers.make_temp_dir("txt"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        path = tmp / "labels" / "a.txt"
        self.assertEqual(folo.Results(prediction(CAT, DOG), NAMES).save_txt(path), str(path))
        self.assertEqual(path.read_text(), "0 0.200000 0.300000 0.200000 0.400000\n1 0.700000 0.500000 0.400000 0.600000\n")
        # Tracks may leave the image, and labels must not.
        half_out = folo.DetectionBox(-10.0, 0.0, 10.0, 50.0, 0.5, 1, "dog", track_id=4)
        gone = folo.DetectionBox(-20.0, 0.0, -10.0, 50.0, 0.5, 1, "dog", track_id=5)
        folo.Results(prediction(), NAMES, tracks=folo.TrackResult(1, 2, 0, (half_out, gone))).save_txt(path, save_conf=True)
        self.assertEqual(path.read_text(), "1 0.050000 0.500000 0.100000 1.000000 0.500000 4\n")
        folo.Results(prediction(), NAMES).save_txt(path)
        self.assertEqual(path.read_text(), "")

    def test_data_frame_rows_and_the_hint_without_pandas(self) -> None:
        result, frame = folo.Results(prediction(CAT), NAMES), mock.Mock()
        with mock.patch.dict(sys.modules, {"pandas": frame}): self.assertIs(result.to_df(), frame.DataFrame.return_value)
        frame.DataFrame.assert_called_once_with(
            [{"name": "cat", "class": 0, "confidence": 0.9, "x1": 10.0, "y1": 5.0, "x2": 30.0, "y2": 25.0}],
            columns=["name", "class", "confidence", "x1", "y1", "x2", "y2"],
        )
        with mock.patch.dict(sys.modules, {"pandas": None}), self.assertRaisesRegex(ImportError, "pip install pandas"): result.to_df()

    def test_task_containers(self) -> None:
        probs = folo.Probs((0.1, 0.6, 0.1, 0.2))
        self.assertEqual((probs.top1, probs.top1conf, probs.top5), (1, 0.6, [1, 3, 0, 2]))
        quarter = folo.ObbBoxes(((50.0, 50.0, 40.0, 20.0, math.pi / 2),), (0.9,), (0,))
        for got, want in zip(quarter.xyxy[0], (40.0, 30.0, 60.0, 70.0)): self.assertAlmostEqual(got, want)
        self.assertEqual(folo.Masks((((0.0, 0.0), (50.0, 25.0)),), (50, 100)).xyn, [((0.0, 0.0), (0.5, 0.5))])
        self.assertEqual(folo.Keypoints((((100.0, 50.0),),), (50, 100)).xyn, [((1.0, 1.0),)])
        with self.assertRaises(ValueError): folo.ObbBoxes(((0.0, 0.0, 1.0, 1.0, 0.0),), (), (0,))


class TestDrawing(unittest.TestCase):
    def test_missing_pillow_says_how_to_install_it(self) -> None:
        result = folo.Results(prediction(CAT), NAMES, orig_img=(bytes(100 * 50 * 3), 100, 50))
        with mock.patch.dict(sys.modules, {"PIL": None}), self.assertRaisesRegex(ImportError, "pip install pillow"):
            result.plot()

    def test_plot_draws_on_a_copy_and_save_keeps_the_input(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None: self.skipTest("Pillow not installed")
        tmp = _helpers.make_temp_dir("draw"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        source = tmp / "in.png"
        Image.new("RGB", (100, 50), "white").save(source)
        tracked = folo.DetectionBox(-5.0, 0.0, 130.0, 49.0, 0.5, 9, "", track_id=3)  # Past the edges, and a class without a name.
        for image in (str(source), Image.open(source), (b"\xff" * 15000, 100, 50)):
            result = folo.Results(prediction(CAT), NAMES, orig_img=image, tracks=folo.TrackResult(1, 1, 0, (CAT, tracked)))
            drawn = result.plot()
            self.assertEqual((drawn.size, drawn.mode), ((100, 50), "RGB"))
            self.assertNotEqual(drawn.getpixel((10, 15)), (255, 255, 255))
        with Image.open(source) as unchanged: self.assertEqual(unchanged.getpixel((10, 15)), (255, 255, 255))
        from_file = folo.Results(prediction(CAT), NAMES, orig_img=str(source))
        self.assertEqual(from_file.save(tmp / "new" / "out.jpg"), str(tmp / "new" / "out.jpg"))
        self.assertEqual(from_file.save_path, str(tmp / "new" / "out.jpg"))
        with Image.open(from_file.save_path) as saved: self.assertEqual(saved.size, (100, 50))
        with self.assertRaisesRegex(ValueError, "input image"): from_file.save(source)

    def test_crops_go_to_one_folder_per_class(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None: self.skipTest("Pillow not installed")
        tmp = _helpers.make_temp_dir("crop"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        # A class name comes from the weights file, so it must not be able to leave the folder.
        nasty = folo.DetectionBox(50.2, 10.0, 200.0, 40.0, 0.5, 2, "../up")
        outside = folo.DetectionBox(150.0, 10.0, 200.0, 40.0, 0.5, 0, "cat")
        result = folo.Results(prediction(CAT, CAT, nasty, outside), NAMES, orig_img=(bytes(15000), 100, 50))
        first, again = result.save_crop(tmp), result.save_crop(tmp)
        self.assertEqual(first, [str(tmp / "cat" / "image_1.jpg"), str(tmp / "cat" / "image_2.jpg"), str(tmp / "___up" / "image_1.jpg")])
        self.assertEqual(again[0], str(tmp / "cat" / "image_3.jpg"))
        with Image.open(first[0]) as crop: self.assertEqual(crop.size, (20, 20))
        with Image.open(first[2]) as crop: self.assertEqual(crop.size, (50, 30))

    def test_bgr_frames_are_drawn_in_their_real_colours(self) -> None:
        if _helpers.optional_import("PIL.Image") is None: self.skipTest("Pillow not installed")
        blue_in_bgr = bytes((255, 0, 0)) * (100 * 50)
        plain = folo.Results(prediction(), NAMES, orig_img=(blue_in_bgr, 100, 50), bgr=True).plot()
        self.assertEqual(plain.getpixel((3, 3)), (0, 0, 255))

    def test_jpegs_are_drawn_upright_like_the_detector_sees_them(self) -> None:
        if (Image := _helpers.optional_import("PIL.Image")) is None: self.skipTest("Pillow not installed")
        tmp = _helpers.make_temp_dir("exif"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        exif = Image.Exif()
        exif[0x0112] = 6  # Rotate by 90 degrees to view.
        Image.new("RGB", (50, 100), "white").save(tmp / "turned.jpg", exif=exif)
        self.assertEqual(folo.Results(prediction(CAT), NAMES, orig_img=str(tmp / "turned.jpg")).plot().size, (100, 50))


if __name__ == "__main__":
    unittest.main()
