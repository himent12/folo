"""``Folo.export`` of segmentation and pose models: plans, a stand-in for the ``folo`` program, and real graphs in ONNX Runtime."""

from __future__ import annotations

import json, sys, unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest import mock

import _helpers
import folo
from folo import _serving, export_formats

CLASSES = ("cat", "dog")
# What `folo export --json` says about its tensors, by task and `--decode`. Two classes, 32 prototypes, 5 keypoints with visibility.
_PROGRAM = r'''
import json, pathlib, sys
here, args = pathlib.Path(__file__).resolve().parent, sys.argv[1:]
with open(here / "calls.jsonl", "a") as log: log.write(json.dumps(args) + "\n")
flags = dict(a[2:].split("=", 1) if "=" in a else (a[2:], True) for a in args if a.startswith("--"))
target, task = pathlib.Path(flags["output"]), "pose" if "pose" in pathlib.Path(flags["model"]).stem else "segment"
if (here / "broken").exists():
    print(json.dumps({"error": {"code": "io_error", "message": "the disk is full"}}))
    sys.exit(1)
if target.exists():
    print(json.dumps({"error": {"code": "output_exists", "message": f"{target} exists; export never overwrites"}}))
    sys.exit(1)
target.write_bytes(b"new " + flags["format"].encode())
batch, size = "batch" if "dynamic-batch" in flags else int(flags.get("batch", 1)), int(flags.get("imgsz", 64))
height, width = {None: (size, size), "1280x480": (size // 2, size)}[flags.get("frame")]
tensor = lambda name, *shape: {"name": name, "dtype": "float16" if "half" in flags else "float", "shape": [batch, *shape]}
count, own = sum((height // s) * (width // s) for s in (8, 16, 32)), 32 if task == "segment" else 15
outputs = [tensor("det_out", count, 6 + own)] if "decode" in flags else [
    tensor("box_raw", 64, count), tensor("cls_raw", 2, count), tensor("coef_raw" if task == "segment" else "kpt_raw", own, count)]
if task == "segment": outputs.append(tensor("proto_out", 32, height // 4, width // 4))
print(json.dumps({
    "path": str(target), "bytes": target.stat().st_size, "format": flags["format"], "dtype": "f16" if "half" in flags or flags["format"] == "folo-f16" else "f32", "fused": True,
    "source": "ema", "arch": f"folo-n-{task}", "classes": ["cat", "dog"], "seconds": 0.5, "task": task, "opset": 17, "imgsz": size,
    "head": "o2m", "inputs": [tensor("images", 3, height, width)], "outputs": outputs}))
'''


def tensors(specs: Any) -> List[List[Tuple[str, str, List[Any]]]]:
    """Names, types and sizes. An open size is ``None``, whatever it is called."""
    return [[(t.name, t.dtype, [d if isinstance(d, int) else None for d in t.shape]) for t in side] for side in specs]


class TestTaskExport(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("task-export")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        for patch in (mock.patch("folo._converters._has_module", sys.modules.__contains__), mock.patch("folo._converters.shutil.which", return_value=None)):
            patch.start()
            self.addCleanup(patch.stop)
        self.cli = _helpers.write_program(self.bin / "folo", _PROGRAM)
        self.models = {task: self.model(task) for task in ("segment", "pose")}

    def tearDown(self) -> None:
        self.assertEqual(list(self.tmp.glob("**/.folo-*")), [], "a temporary folder was left behind")

    def model(self, task: str, **options: Any) -> folo.Folo:
        path = self.tmp / f"{task}.folo"
        head = {"segment": {"num_protos": 32}, "pose": {"kpt_shape": [5, 3]}}.get(task, {})
        config = {"classes": CLASSES, "imgsz": 64, "detector": {"strides": [8, 16, 32]}, **head}
        header = json.dumps({"__metadata__": {"folo.format": "1", "folo.task": task, "folo.config": json.dumps(config)}}).encode()
        path.write_bytes(len(header).to_bytes(8, "little") + header)
        return folo.Folo(path, device="cpu", **{"cli": self.cli, **options})

    def calls(self) -> List[List[str]]:
        return [json.loads(line) for line in (self.bin / "calls.jsonl").read_text().splitlines()]

    def test_plans(self) -> None:
        for task, model in self.models.items():
            for format, options, flags in (
                ("onnx", {}, "--format=onnx --output={} --decode --imgsz=64 --batch=1"), ("onnx", {"decode": False, "half": True, "imgsz": 96, "batch": 2}, None),
                ("onnx", {"dynamic": True}, "--format=onnx --output={} --dynamic-batch --dynamic-hw --imgsz=64 --decode"),
                ("onnx", {"frame": (1280, 480)}, "--format=onnx --output={} --decode --imgsz=64 --frame=1280x480 --batch=1"),
                ("folo", {}, "--format=folo --output={}"), ("folo", {"half": True}, "--format=folo-f16 --output={}"),
            ):
                with self.subTest(task, format=format, options=options):
                    plan: Any = model.export(format, dry_run=True, **options)
                    self.assertEqual((plan.ready, plan.validated, len(plan.steps)), (True, True, 1))
                    command = plan.steps[0].command
                    self.assertEqual(command[:3], ("folo", "export", f"--model={model.weights}"))
                    wanted = (flags or "--format=onnx --output={} --half --imgsz=96 --batch=2").format(plan.output)
                    self.assertEqual(sorted(command[3:]), sorted(wanted.split(" ")))
            self.assertIn("onnx2tf", str(model.export("tflite", dry_run=True)))
        self.assertFalse((self.bin / "calls.jsonl").exists(), "a plan runs nothing")

    def test_the_plan_names_the_tensors_that_the_export_has(self) -> None:
        for model in self.models.values():
            for options in ({}, {"decode": False}, {"half": True, "batch": 3, "imgsz": 96}, {"frame": (1280, 480)}):
                settings: Dict[str, Any] = {"half": False, "int8": False, "dynamic": False, "dynamic_batch": False, "imgsz": None, "batch": None, **options}
                decode = {"decode": settings.pop("decode")} if "decode" in settings else {}
                request = export_formats._Request(model.weights, "onnx", None, options=decode, **settings)  # type: ignore[arg-type]
                record = model.export("onnx", self.tmp / "a.onnx", **options).raw_json  # type: ignore[arg-type,union-attr]
                with self.subTest(model.weights, **options): self.assertEqual(tensors(request.expected_specs()), tensors(_serving.tensor_specs(record)))

    def test_the_plan_of_a_v2_model_has_its_iou_output(self) -> None:
        network, path = {"strides": [8, 16, 32], "reg_max": 8, "iou_head": True}, self.tmp / "v2.folo"
        for task, own in (("detect", []), ("segment", [("coef_raw", 8), ("proto_out", 8)]), ("pose", [("kpt_raw", 10)])):
            config = network if task == "detect" else {"classes": CLASSES, "detector": network, "num_protos": 8, "kpt_shape": [5, 2]}
            metadata = {"folo.format": "1", "folo.task": task, "folo.classes": json.dumps(CLASSES), "folo.config": json.dumps(config)}
            header = json.dumps({"__metadata__": metadata}).encode()
            path.write_bytes(len(header).to_bytes(8, "little") + header)
            request = export_formats._Request(
                path, "onnx", None, half=False, int8=False, dynamic=False, dynamic_batch=False, imgsz=64, batch=None, options={"decode": False})
            outputs = [(t.name, t.shape[1]) for t in request.expected_specs()[1]]
            self.assertEqual(outputs, [("box_raw", 32), ("cls_raw", 2), ("iou_raw", 1), *own])

    def test_what_is_only_for_detection_models(self) -> None:
        for task, model in self.models.items():
            for why, format, options in (
                ("`head` is", "onnx", {"head": "o2o"}), ("`max_det`, `project_neck` is", "openvino", {"max_det": 5, "project_neck": True}),
                ("DeepStream is", "deepstream", {}), ("int8 for folo is", "folo", {"int8": True, "data": "d"}),
            ):
                for dry_run in (True, False):
                    with self.subTest(task, why=why), self.assertRaisesRegex(folo.FoloInvalidConfigError, f"{why} for detection models.*`{task}` model"):
                        model.export(format, dry_run=dry_run, **options)  # type: ignore[arg-type]
        with self.assertRaisesRegex(folo.FoloInvalidConfigError, "is for detection, instance segmentation and pose models.*`depth` model"): self.model("depth").export()
        self.assertFalse((self.bin / "calls.jsonl").exists())

    def test_without_the_program(self) -> None:
        model = self.model("pose", cli=self.tmp / "none")
        plan: Any = model.export("onnx", dry_run=True)
        self.assertEqual((plan.ready, plan.missing), (False, ("the folo program",)))
        for format, tools, text in (("tflite", ("onnx2tf",), "onnx2tf"), ("ncnn", ("pnnx", "onnx2ncnn"), "pnnx or onnx2ncnn")):
            both: Any = model.export(format, dry_run=True)
            self.assertEqual(both.missing, ("the folo program", *tools))
            self.assertIn(f"missing: the folo program, and {text} (", str(both))
            for hint in (plan.install, self.models["pose"].export(format, dry_run=True).install): self.assertIn(hint, both.install)  # type: ignore[union-attr]
        with self.assertRaises(folo.FoloCliNotFoundError): model.export("onnx", self.tmp / "new" / "a.onnx")
        self.assertFalse((self.tmp / "new").exists())

    def test_a_file_is_replaced_only_by_a_finished_one(self) -> None:
        for task, model in self.models.items():
            for format, half, path in (("onnx", False, self.tmp / "new" / f"{task}.bin"), ("folo", True, self.tmp / f"{task}-f16.folo")):
                with self.subTest(task, format=format):
                    output = None if half else path
                    for _ in range(2): result: Any = model.export(format, output, half=half)
                    self.assertEqual((result.path, result.task, result.arch, result.files), (str(path), task, f"folo-n-{task}", ()))
                    self.assertEqual((result.format, result.dtype), ("folo-f16", "f16") if half else ("onnx", "f32"))
                    self.assertEqual((path.read_bytes(), result.raw_json["path"]), (b"new " + result.format.encode(), str(path)))
                    path.write_bytes(b"old")
                    (self.bin / "broken").touch()
                    with self.assertRaisesRegex(folo.FoloCliError, "the disk is full"): model.export(format, output, half=half)
                    (self.bin / "broken").unlink()
                    self.assertEqual(path.read_bytes(), b"old")

    def test_a_converter_gets_the_outputs_of_the_task(self) -> None:
        ov = SimpleNamespace(convert_model=lambda path: Path(path).read_bytes(), save_model=lambda model, xml, compress_to_fp16: Path(xml).write_bytes(model))
        with mock.patch.dict(sys.modules, {"openvino": ov}):  # type: ignore[dict-item]
            for task, model in self.models.items():
                result: Any = model.export("openvino", half=True)
                card = json.loads((Path(result.path) / "metadata.json").read_text())
                self.assertEqual((result.task, result.dtype, card["task"], card.get("kpt_shape")), (task, "f16", task, [5, 3] if task == "pose" else None))
                self.assertEqual([o["tensor"] for o in card["outputs"]], ["det_out", "proto_out"] if task == "segment" else ["det_out"])
                self.assertEqual((card["names"], card["strides"], card["end_to_end"]), ({"0": "cat", "1": "dog"}, [8, 16, 32], False))
                self.assertNotIn("--half", self.calls()[-1])  # The converter lowers the precision.
                repo = Path(model.export("triton", self.tmp / "repo", name=task, max_batch_size=4).path)  # type: ignore[union-attr]
                self.assertEqual((repo / task / "1" / "model.onnx").read_bytes(), b"new onnx")
                config = (repo / task / "config.pbtxt").read_text()
                self.assertIn('name: "det_out"\n    data_type: TYPE_FP32\n    dims: [ 84, %d ]' % (38 if task == "segment" else 21), config)
                self.assertEqual('name: "proto_out"\n    data_type: TYPE_FP32\n    dims: [ 32, 16, 16 ]' in config, task == "segment")
                self.assertIn("--dynamic-batch", self.calls()[-1])

    def test_an_exported_task_model_is_not_taken_for_a_detector(self) -> None:
        if _helpers.optional_import("numpy") is None: self.skipTest("NumPy not installed")
        from folo.runtimes import _file_card

        card = self.tmp / "metadata.json"
        card.write_text(json.dumps({"names": {"0": "a"}, "outputs": [{"name": "det_out", "tensor": "det_out"}], "end_to_end": False, "shape": [1, 3, 64, 64], "task": "pose"}))
        with self.assertRaisesRegex(folo.FoloNotSupportedError, "describes a pose model: only detection models run here"): _file_card(card)


@_helpers.needs_library
class TestRealTaskExports(unittest.TestCase):
    """The graphs of models with random heads give what the native models give."""

    SIDE = 96

    def setUp(self) -> None:
        if (models := _helpers.task_models()) is None: self.skipTest("no built folo program")
        self.models = {name: folo.Folo(models[name], device="cpu", imgsz=self.SIDE) for name in ("segment", "pose", "pose2")}
        for model in self.models.values(): self.addCleanup(model.close)
        self.tmp = _helpers.make_temp_dir("real-task-export")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)
        self.rgb = _helpers.synthetic_rgb_bytes(self.SIDE, self.SIDE)

    def test_fused_weights_find_the_same(self) -> None:
        for name in ("segment", "pose"):
            before: Any = self.models[name]((self.rgb, self.SIDE, self.SIDE), conf=0.0005).prediction
            result: Any = self.models[name].export("folo", self.tmp / f"{name}.folo")
            self.assertEqual((result.fused, result.dtype, result.task), (True, "f32", name))
            with folo.Folo(result.path, device="cpu", imgsz=self.SIDE) as fused:
                after: Any = fused((self.rgb, self.SIDE, self.SIDE), conf=0.0005).prediction
            self.assertGreater(len(before), 3)
            self.assertEqual((after.boxes, getattr(after, "masks", after.boxes)), (before.boxes, getattr(before, "masks", before.boxes)))
            half: Any = self.models[name].export("folo", half=True, output=self.tmp / f"{name}.folo")
            self.assertEqual(half.dtype, "f16")
            self.assertLess(half.bytes, 0.6 * result.bytes)

    def test_graphs_have_the_tensors_of_the_plan(self) -> None:
        for name, model in self.models.items():
            for options in ({}, {"decode": False}, {"dynamic": True}, {"half": True, "batch": 2}, {"frame": (1280, 720)}, {"frame": (480, 1280), "decode": False}):
                settings: Dict[str, Any] = {"half": False, "int8": False, "dynamic": False, "dynamic_batch": False, "imgsz": self.SIDE, "batch": None, **options}
                decode = {"decode": settings.pop("decode")} if "decode" in settings else {}
                request = export_formats._Request(model.weights, "onnx", None, options=decode, **settings)  # type: ignore[arg-type]
                record = model.export("onnx", self.tmp / "a.onnx", **options).raw_json  # type: ignore[arg-type,union-attr]
                with self.subTest(name, **options): self.assertEqual(tensors(request.expected_specs()), tensors(_serving.tensor_specs(record)))

    def test_graphs_find_the_same(self) -> None:
        ort, np = _helpers.optional_import("onnxruntime"), _helpers.optional_import("numpy")
        if ort is None or np is None: self.skipTest("onnxruntime or NumPy not installed")
        image = np.frombuffer(self.rgb, np.uint8).reshape(self.SIDE, self.SIDE, 3)
        for name, model in self.models.items():
            path = model.export("onnx", self.tmp / f"{name}.onnx").path  # type: ignore[union-attr]
            session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            rows, *others = session.run(None, {"images": image.transpose(2, 0, 1)[None].astype(np.float32) / 255})
            found: Any = model(image, conf=0.0005, max_det=20).prediction
            self.assertGreater(len(found), 3)
            classes, compared = len(found.class_names or model.names), 0
            at = np.clip((np.arange(self.SIDE) + 0.5) / 4 - 0.5, 0, self.SIDE // 4 - 1)
            centers = np.arange(self.SIDE) + 0.5

            def upsampled(small: Any) -> Any:
                wide = np.stack([np.interp(at, np.arange(small.shape[1]), line) for line in small])
                return np.stack([np.interp(at, np.arange(small.shape[0]), line) for line in wide.T]).T

            for i, box in enumerate(found.boxes):
                # Native boxes end at the image. Some anchors of an untrained head have the same score and box: one of them must fit.
                same = np.abs(rows[0, :, 4 + box.class_id] - box.conf) < 1e-7
                same &= np.abs(np.clip(rows[0, :, :4], 0, self.SIDE) - box.xyxy).max(1) < 0.05
                own = rows[0, same, 4 + classes :]
                with self.subTest(name, box=i):
                    self.assertTrue(same.any())
                    if name == "segment":  # The sigmoid at the size of the prototypes, then bilinear, inside the box.
                        inside = np.outer((centers >= box.y1) & (centers <= box.y2), (centers >= box.x1) & (centers <= box.x2))
                        window, mask = found.masks[i], np.zeros((self.SIDE, self.SIDE), bool)
                        mask[window.y : window.y + window.height, window.x : window.x + window.width] = window.numpy()
                        wrong = [(((upsampled(1 / (1 + np.exp(-np.tensordot(c, others[0][0], 1)))) > 0.5) & inside) != mask).sum() for c in own]
                        self.assertLessEqual(min(wrong), 0.002 * inside.sum())
                        compared += bool(mask.any() and not mask[inside].all())
                    else:
                        points, native = own.reshape(-1, *model.info.kpt_shape), np.array(found.keypoints[i])
                        points[..., :2] = points[..., :2].clip(0, self.SIDE)
                        self.assertLess(np.abs(points - native[:, : points.shape[2]]).max((1, 2)).min(), 0.05)
                        compared += 1
            self.assertGreater(compared, 3, "masks that are full or empty prove little")
            with self.assertRaisesRegex(folo.FoloNotSupportedError, f"is a {name.rstrip('2')} model"): folo.Folo(path, device="cpu").detector


if __name__ == "__main__":
    unittest.main()
