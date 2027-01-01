"""Every export format: its plan, what it refuses, its converter (stand-ins), and real ONNX, Triton and DeepStream output."""

from __future__ import annotations

import json, os, re, shutil, subprocess, sys, unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional
from unittest import mock

import _helpers
import folo
from folo import _serving, export_formats
from folo._serving import TensorSpec

IMAGES, DETECTIONS = TensorSpec("images", "float", ("batch", 3, 64, 64)), TensorSpec("detections", "float", ("batch", 84, 6))


def fake_onnx(weights: Any, format: str, output: Path, *, lib: Any = None, **options: Any) -> folo.ExportResult:
    """Stands in for the native ONNX export, and reports the tensors the way it does."""
    batch, dtype = "batch" if options.get("dynamic_batch") else options.get("batch", 1), "float16" if options.get("half") else "float"
    (height, width), places = {None: ((64, 64), 84), (1280, 480): ((32, 64), 42)}[options.get("frame")]
    Path(output).write_text("onnx float16" if options.get("half") else "onnx")
    o2o = options.get("head") == "o2o"
    # The final boxes of a one-to-one head stay in full precision.
    outputs = [{"name": "detections", "dtype": "float" if o2o else dtype, "shape": [batch, places, 6]}] if options.get("decode") else [
        {"name": "box_raw", "dtype": dtype, "shape": [batch, 64, places]}, {"name": "cls_raw", "dtype": dtype, "shape": [batch, 2, places]}]
    data = {"path": str(output), "format": "onnx", "opset": 17, "imgsz": options.get("imgsz"), "arch": "folo-n", "head": "o2o" if o2o else "o2m", "coco_fit": True,
            "inputs": [{"name": "images", "dtype": dtype, "shape": [batch, 3, height, width]}], "outputs": outputs, "height": height, "width": width}
    return folo.ExportResult.from_dict(data)


def posix(text: str) -> str:
    """A command, a path or its ``repr`` with the slashes that the expected texts have, also on Windows."""
    return text.replace("\\\\", "/").replace("\\", "/")


class _Case(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = _helpers.make_temp_dir("export")
        self.addCleanup(_helpers.remove_temp_dir, self.tmp)
        self.model = folo.Folo(_helpers.write_folo_header(self.tmp / "m.folo"), device="cpu")
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        # Only what a test installs is found, whatever this machine has.
        for patch in (mock.patch.dict(os.environ, {"PATH": str(self.bin)}), mock.patch("folo._converters._has_module", sys.modules.__contains__)):
            patch.start()
            self.addCleanup(patch.stop)

    def refused(self, why: str, *args: Any, **options: Any) -> None:
        with self.subTest(why), self.assertRaisesRegex(folo.FoloInvalidConfigError, why): self.model.export(*args, dry_run=True, **options)


class TestPlans(_Case):
    def plan(self, format: str, **options: Any) -> folo.ExportPlan:
        plan = self.model.export(format, dry_run=True, **options)
        assert isinstance(plan, folo.ExportPlan)
        return plan

    def test_every_format_plans_the_same_steps_twice_and_writes_nothing(self) -> None:
        names = ("folo", "onnx", "tensorrt", "openvino", "coreml", "tflite", "ncnn", "mnn", "rknn", "triton", "deepstream")
        self.assertEqual(tuple(folo.SUPPORTED_EXPORT_FORMATS), names)
        before = sorted(self.tmp.rglob("*"))
        for name in names:
            with self.subTest(name):
                plan, spec = self.plan(name), folo.SUPPORTED_EXPORT_FORMATS[name]
                self.assertEqual((str(plan), plan.format, plan.validated), (str(self.plan(name)), name, name in ("folo", "onnx")))
                self.assertEqual(plan.ready, name in ("folo", "onnx", "triton", "deepstream"))
                self.assertEqual((bool(plan.install), spec.available), (not plan.ready, plan.ready))
                self.assertTrue(plan.steps[0].code.startswith("folo.export("), plan.steps[0])
                self.assertEqual(Path(plan.output).parent, self.tmp)
                self.assertEqual("not validated" in str(plan), not plan.validated)
        self.assertEqual(sorted(self.tmp.rglob("*")), before)
        self.assertEqual([self.plan(a).format for a in ("engine", "LiteRT", "mlpackage")], ["tensorrt", "tflite", "coreml"])

    def test_converter_commands(self) -> None:
        def command(format: str, **options: Any) -> str: return posix(str(self.plan(format, **options).steps[1]))

        out = self.tmp.as_posix()
        self.assertEqual(command("tensorrt", half=True), f"trtexec --onnx=<work>/model.onnx --saveEngine={out}/m-f16.engine --fp16")
        self.assertEqual(command("tensorrt", dynamic=True, batch=4), f"trtexec --onnx=<work>/model.onnx --saveEngine={out}/m.engine "
                         "--minShapes=images:1x3x64x64 --optShapes=images:4x3x64x64 --maxShapes=images:4x3x64x64")
        self.assertEqual(command("tflite"), "onnx2tf -i <work>/model.onnx -o <work>/tflite -n")
        self.assertEqual(self.plan("ncnn").onnx["decode"], False)
        self.assertEqual(command("ncnn", imgsz=96), "pnnx <work>/model.onnx inputshape=[1,3,96,96] "
                         f"ncnnparam={out}/m_ncnn/model.ncnn.param ncnnbin={out}/m_ncnn/model.ncnn.bin fp16=0")
        self.assertEqual(command("mnn", int8=True), f"MNNConvert -f ONNX --modelFile <work>/model.onnx --MNNModel {out}/m-int8.mnn --bizCode folo --weightQuantBits 8")
        self.assertIn("for rk3576", command("rknn", target="rk3576"))
        self.assertEqual(self.plan("rknn", int8=True, data="images").onnx["decode"], False)
        self.assertEqual(posix(self.plan("rknn", target="rk3576").output), f"{out}/m-rk3576.rknn")
        self.assertIn("folo quantize", str(self.plan("folo", int8=True, data="d.yaml").steps[0]))

    def test_onnx_options(self) -> None:
        self.assertEqual(self.plan("onnx").onnx, {"imgsz": 64, "batch": 1, "decode": True})
        self.assertEqual(self.plan("onnx", dynamic=True, decode=False, half=True).onnx,
                         {"imgsz": 64, "dynamic_batch": True, "dynamic_hw": True, "decode": False, "half": True})
        # A converter lowers the precision itself, from a full precision graph.
        self.assertNotIn("half", self.plan("openvino", half=True).onnx)
        tmp = self.tmp.as_posix()
        self.assertEqual(posix(self.plan("folo", half=True).steps[0].code), f"folo.export('{tmp}/m.folo', 'folo-f16', '{tmp}/m-f16.folo')")
        self.assertEqual(folo.Folo(self.tmp / "m.folo", imgsz=96).export("folo", dry_run=True).onnx, {})

    def test_a_frame_gives_every_format_the_shape_of_the_camera(self) -> None:
        plan = self.plan("onnx", frame=(1280, 480))
        self.assertEqual(plan.onnx, {"imgsz": 64, "frame": (1280, 480), "batch": 1, "decode": True})
        self.assertIn("\n  input: 64x32 (width x height), for pictures of 1280x480\n", str(plan))
        self.assertIn("frame=(1280, 480)", str(plan.steps[0]))
        self.assertNotIn("input:", str(self.plan("onnx")))
        sizes: Any = {"half": False, "int8": False, "dynamic": False, "dynamic_batch": False, "imgsz": None, "batch": None, "options": {}}
        for name in folo.SUPPORTED_EXPORT_FORMATS:
            if name == "folo": continue
            for frame, shape, count in (((1280, 480), (32, 64), 42), ((480, 1280), (64, 32), 42), ((700, 700), (64, 64), 84), (None, (64, 64), 84)):
                with self.subTest(name, frame=frame):
                    request = export_formats._Request(self.model.weights, name, None, frame=frame, **sizes)
                    specs = request.expected_specs()
                    self.assertEqual((specs[0][0].shape[1:], count in specs[1][0].shape), ((3, *shape), True))
                    self.assertEqual(request.job(self.tmp, self.tmp, specs, False, {}).shape[1:], (3, *shape))
        self.assertIn(" inputshape=[1,3,32,64] ", str(self.plan("ncnn", frame=(1280, 480)).steps[1]))
        # Only the batch stays open here, so both fit together.
        self.assertIn("--maxShapes=images:4x3x32x64", str(self.plan("tensorrt", frame=(1280, 480), dynamic=True, batch=4).steps[1]))

    def test_a_frame_that_does_not_fit_is_refused(self) -> None:
        for format, options in (("onnx", {"dynamic": True}), ("openvino", {"dynamic": True}), ("onnx", {"dynamic_hw": True})):
            self.refused("frame fixes the height and width that dynamic leaves open", format, frame=(1280, 720), **options)
        self.refused("`frame` does not apply to folo", "folo", frame=(1280, 720))
        self.refused("`frame` does not apply to folo", "folo", frame=(1280, 720), int8=True, data="d.yaml")
        for frame in ("1280x720", 1280, (1280,), (1280, 720, 3), (0, 720), (1280, 8193), (1280.0, 720), (True, 720)):
            self.refused(r"frame must be \(width, height\)", "onnx", frame=frame)
        for imgsz in ((384, 640), [640, 384]):
            self.refused(r"imgsz must be .*export with frame=\(width, height\)", "onnx", imgsz=imgsz)
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, r"export with frame=\(width, height\)"):
                folo.export(self.tmp / "m.folo", "onnx", self.tmp / "no.onnx", imgsz=imgsz)  # type: ignore[arg-type]

    def test_options_that_do_not_fit_are_refused(self) -> None:
        self.refused("unknown export format 'pt'; supported: .*engine", "pt")
        self.refused("half and int8", "onnx", half=True, int8=True)
        self.refused("int8 is not available for onnx .*folo, mnn, rknn", "onnx", int8=True)
        self.refused("pass data=", "folo", int8=True)
        self.refused("`data` only applies with int8", "folo", data="d.yaml")
        self.refused("leave half out", "rknn", half=True)
        self.refused("fixed sizes", "coreml", dynamic=True)
        self.refused("fixed height and width", "tensorrt", dynamic_hw=True)
        self.refused("batch fixes", "onnx", dynamic=True, batch=4)
        self.refused("`batch` does not apply to folo", "folo", batch=2)
        self.refused("`conf` does not apply to onnx, which takes no options of its own", "onnx", conf=0.5)
        self.refused("leave decode out", "deepstream", decode=False)
        self.refused("decode step wrongly", "ncnn", decode=True)
        self.refused("one image at a time", "ncnn", batch=2)
        self.refused("mean the same for triton", "triton", batch=4, max_batch_size=8)
        self.refused("half must be", "onnx", half=1)
        for value in (0, -1, True, 2.0): self.refused("batch must be", "onnx", batch=value)
        for value in (0, 100, 16, 8224, True): self.refused("imgsz must be", "onnx", imgsz=value)
        self.refused("images must be", "folo", int8=True, data="d.yaml", images=False)
        self.refused("split must be", "folo", int8=True, data="d.yaml", split=False)
        self.refused("a version of at least 1", "triton", version=True)
        # A package is replaced as a whole, so a folder must be nothing but one.
        for name, files in (("mine", ["notes.txt"]), ("app", ["Manifest.json", "notes.txt"]), ("web", ["Manifest.json", "Data/a.js"])):
            for file in files:
                (self.tmp / name / file).parent.mkdir(parents=True, exist_ok=True)
                (self.tmp / name / file).write_text("{}")
            self.refused("not a Core ML package", "coreml", output=self.tmp / name)
        entries = {"id": {"path": "com.apple.CoreML/model.mlmodel"}}
        for number, (manifest, files) in enumerate((
            ({"rootModelIdentifier": "id"}, ["Data/com.apple.CoreML/model.mlmodel"]), ([], ["Data/a"]),
            ({"itemInfoEntries": entries}, ["Data/com.apple.CoreML/model.mlmodel"]),
            *(({"itemInfoEntries": entries, "rootModelIdentifier": root}, ["Data/com.apple.CoreML/model.mlmodel"]) for root in (None, "other", ["id"])),
            ({"itemInfoEntries": entries, "rootModelIdentifier": "id"}, ["Data"]),  # A file, not a folder.
            ({"itemInfoEntries": entries, "rootModelIdentifier": "id"}, ["Data/com.apple.CoreML/other.mlmodel"]),
            ({"itemInfoEntries": {"id": {"path": "../Manifest.json"}}, "rootModelIdentifier": "id"}, ["Data/a"]),
            ({"itemInfoEntries": {"id": {"path": 1}}, "rootModelIdentifier": "id"}, ["Data/1"]),
            ({"itemInfoEntries": entries, "rootModelIdentifier": "id"}, ["Data/com.apple.CoreML/model.mlmodel", "Data/notes.txt"]),
            # An entry for the whole folder does not list the notes.
            *(({"itemInfoEntries": {**entries, "all": {"path": path}}, "rootModelIdentifier": "id"},
               ["Data/com.apple.CoreML/model.mlmodel", "Data/notes.txt"]) for path in ("", ".", "./", "/", "..", "x/..")),
        )):
            folder = self.tmp / f"package{number}"
            for file in files:
                (folder / file).parent.mkdir(parents=True, exist_ok=True)
                (folder / file).write_text("mine")
            (folder / "Manifest.json").write_text(json.dumps(manifest))
            with self.subTest(manifest=manifest, files=files): self.refused("not a Core ML package", "coreml", output=folder)
        self.refused("would replace the weights", "folo", output=self.tmp / "m.folo")
        self.refused("is a folder, but onnx", "onnx", output=self.tmp)
        self.refused("is a file, but triton", "triton", output=self.tmp / "m.folo")
        (self.tmp / "bad.folo").write_bytes(b"not weights")
        with self.assertRaises(folo.FoloInvalidWeightsError): folo.Folo(self.tmp / "bad.folo").export("onnx", dry_run=True)

    def test_a_missing_tool_is_named_before_anything_is_written(self) -> None:
        before = sorted(self.tmp.rglob("*"))
        for name, hint in (("openvino", "pip install openvino"), ("ncnn", "pip install pnnx"), ("tensorrt", "trtexec"), ("coreml", "coremltools")):
            with self.subTest(name), self.assertRaisesRegex(folo.FoloMissingToolError, hint) as missing: self.model.export(name)
            self.assertIsInstance(missing.exception, ImportError)
        with self.assertRaisesRegex(folo.FoloMissingToolError, "trtexec"): self.model.export("triton", backend="tensorrt")
        self.assertEqual(sorted(self.tmp.rglob("*")), before)

    def test_exports_of_a_cached_model_go_to_the_current_folder(self) -> None:
        with mock.patch.dict(os.environ, {"FOLO_WEIGHTS_DIR": str(self.tmp)}): self.assertEqual(self.plan("onnx").output, "m.onnx")


class TestConverters(_Case):
    """Runs each driver against stand-ins, which shows what it asks for but not that the real tool accepts it."""

    def setUp(self) -> None:
        super().setUp()
        patch = mock.patch.object(export_formats, "export_native", fake_onnx)
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self) -> None:
        self.assertEqual(list(self.tmp.glob("**/.folo-*")), [], "a temporary folder was left behind")

    def modules(self, **modules: Any) -> None:
        patch = mock.patch.dict(sys.modules, {name.replace("__", "."): module for name, module in modules.items()})
        patch.start()
        self.addCleanup(patch.stop)

    def no_room_for(self, target: Path) -> Any:
        """Moving a new file or folder to ``target`` fails. Everything else moves."""
        def move(source: Any, to: Any, real: Any = os.replace) -> None:
            if Path(to) == target and "out" in Path(source).parts: raise OSError("no room")
            real(source, to)

        return mock.patch.object(export_formats.os, "replace", move)

    def program(self, name: str, body: str) -> None:
        _helpers.write_program(self.bin / name, f"import json, pathlib, sys\nargs = sys.argv[1:]\n{body}\n")

    def trtexec(self, *switches: str) -> None:
        """TensorRT's program, which lists ``switches`` in its help. Its engines hold the graph and the options it was given."""
        listed = "".join(f"  {name}    what it does\n" for name in ("--saveEngine=<file>", *switches))
        self.program("trtexec", f"if args == ['--help']: sys.exit(print({listed!r}))\n"
                     "graph, engine = (pathlib.Path(a.split('=')[1]) for a in args[:2])\nengine.write_text(' '.join((graph.read_text(), *args[2:])))")

    def test_programs(self) -> None:
        self.trtexec("--fp16")
        self.program("pnnx", "[pathlib.Path(a.split('=')[1]).write_text(a[:8]) for a in args[2:4]]")
        self.program("mnnconvert", "pathlib.Path(args[args.index('--MNNModel') + 1]).write_text(' '.join(args[6:]))")
        self.program("onnx2tf", "out = pathlib.Path(args[3]); out.mkdir()\nfor bits in (16, 32): (out / f'model_float{bits}.tflite').write_text(str(bits))")
        results = {name: self.model.export(name, half=True) for name in ("tensorrt", "ncnn", "mnn", "tflite")}
        read = {name: [Path(f).read_text() for f in r.files if not f.endswith("metadata.json")] for name, r in results.items()}
        self.assertEqual(read, {"tensorrt": ["onnx --fp16"], "ncnn": ["ncnnbin=", "ncnnpara"], "mnn": ["--bizCode folo --fp16"], "tflite": ["16"]})
        for name, result in results.items():
            self.assertEqual((result.format, result.dtype, result.validated, result.raw_json["validated"]), (name, "f16", False, False))
            self.assertEqual(result.bytes, sum(Path(f).stat().st_size for f in result.files))
        card = json.loads((Path(results["ncnn"].path) / "metadata.json").read_text())
        self.assertEqual(card, {"names": {"0": "cat", "1": "dog"}, "input": "in0", "shape": [1, 3, 64, 64], "end_to_end": False,
                                "imgsz": 64, "arch": "folo-n", "head": "o2m", "strides": [8, 16, 32], "dfl_margin": 0,
                                "reg_max": 16, "iou_head": False, "coco_fit": True,
                                "outputs": [{"name": "out0", "tensor": "box_raw"}, {"name": "out1", "tensor": "cls_raw"}]})

    def test_cards_and_configs_have_the_shape_of_the_camera(self) -> None:
        self.trtexec("--fp16")
        result = self.model.export("tensorrt", frame=(1280, 480))
        self.assertEqual((result.imgsz, result.height, result.width), (64, 32, 64))
        card = json.loads((self.tmp / "m.metadata.json").read_text())
        self.assertEqual((card["shape"], card["imgsz"]), ([1, 3, 32, 64], 64))
        folder = Path(self.model.export("deepstream", frame=(1280, 480)).path)
        self.assertIn("infer-dims=3;32;64\n", (folder / "config_infer_primary_folo.txt").read_text())
        folder = Path(self.model.export("triton", name="shapes", frame=(1280, 480)).path)
        config = (folder / "shapes" / "config.pbtxt").read_text()
        self.assertIn("dims: [ 3, 32, 64 ]", config)
        self.assertIn("dims: [ 42, 6 ]", config)

    def test_an_engine_has_a_card_next_to_it(self) -> None:
        self.trtexec("--fp16")
        result = self.model.export("tensorrt", head="o2o")
        card = Path(result.files[1])
        self.assertEqual([Path(f).name for f in result.files], ["m.engine", "m.metadata.json"])
        about = json.loads(card.read_text())
        self.assertEqual((about["names"], about["head"], about["end_to_end"], about["dfl_margin"]), ({"0": "cat", "1": "dog"}, "o2o", True, 0))
        self.assertEqual(about["input_type"], "float32")
        self.model.export("tensorrt")
        self.assertFalse(json.loads(card.read_text())["end_to_end"])
        card.write_text('{"mine": 1}')
        self.refused("m.metadata.json is not the model card", "tensorrt")
        self.assertEqual(card.read_text(), '{"mine": 1}')

    def test_a_relative_output_reaches_a_program_that_runs_elsewhere(self) -> None:
        self.program("pnnx", "for a in args[2:4]: pathlib.Path(a.split('=')[1]).write_bytes(pathlib.Path(args[0]).read_bytes())")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp)
        result = self.model.export("ncnn", "here/shapes")
        self.assertEqual([posix(f) for f in result.files], [f"here/shapes/{f}" for f in ("metadata.json", "model.ncnn.bin", "model.ncnn.param")])
        self.assertEqual((self.tmp / "here" / "shapes" / "model.ncnn.bin").read_bytes(), b"onnx")

    def test_onnx2ncnn_only_keeps_the_full_precision(self) -> None:
        self.program("onnx2ncnn", "[pathlib.Path(a).touch() for a in args[1:]]")
        self.assertEqual(self.model.export("ncnn").dtype, "f32")
        with self.assertRaisesRegex(folo.FoloMissingToolError, "needs pnnx,"): self.model.export("ncnn", half=True)

    def test_a_failing_program_reports_its_output_and_leaves_the_old_file(self) -> None:
        (self.tmp / "m.mnn").write_text("old")
        self.program("MNNConvert", "print('unsupported operator')\nsys.exit(3)")
        with self.assertRaisesRegex(folo.FoloError, "MNNConvert failed with exit code 3:\nunsupported operator"): self.model.export("mnn")
        self.assertEqual((self.tmp / "m.mnn").read_text(), "old")

    def test_openvino(self) -> None:
        ov = SimpleNamespace(convert_model=lambda path: Path(path).read_bytes(), save_model=lambda model, xml, compress_to_fp16: Path(xml).write_text(f"{model} {compress_to_fp16}"))
        self.modules(openvino=ov)
        result = self.model.export("openvino")
        self.assertEqual([Path(f).name for f in result.files], ["metadata.json", "model.xml"])
        self.assertEqual(Path(result.path, "model.xml").read_text(), "b'onnx' False")
        ov.convert_model = lambda path: {}["Gather"]
        with self.assertRaisesRegex(folo.FoloError, "could not convert to OpenVINO IR: KeyError: 'Gather'"): self.model.export("openvino")

    def test_coreml(self) -> None:
        def save(path: str) -> None:
            for name in ("model.mlmodel", "weights/weight.bin"):
                file = Path(path, "Data", "com.apple.CoreML", name)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"coreml")
            items = {"a": {"path": "com.apple.CoreML/weights"}, "b": {"path": "com.apple.CoreML/model.mlmodel"}}
            Path(path, "Manifest.json").write_text(json.dumps({"itemInfoEntries": items, "rootModelIdentifier": "b", "run": ct.convert.call_count}))

        ct, torch = mock.MagicMock(), mock.MagicMock()
        ct.convert.return_value = SimpleNamespace(user_defined_metadata={}, save=save)
        self.modules(coremltools=ct, torch=torch, onnx2torch=mock.MagicMock())
        package = self.tmp / "m-f16.mlpackage"
        for _ in range(2): self.assertEqual(self.model.export("coreml", half=True).files, (str(self.tmp / "m-f16.mlpackage"),))
        image = ct.ImageType.call_args.kwargs
        self.assertEqual((image["name"], image["shape"], image["scale"]), ("images", (1, 3, 64, 64), 1 / 255))
        self.assertIs(ct.convert.call_args.kwargs["compute_precision"], ct.precision.FLOAT16)
        self.model.export("coreml", self.tmp / "wide.mlpackage", frame=(1280, 480))
        self.assertEqual((ct.ImageType.call_args.kwargs["shape"], torch.rand.call_args.args), ((1, 3, 32, 64), (1, 3, 32, 64)))
        self.assertEqual(json.loads(ct.convert.return_value.user_defined_metadata["names"]), {"0": "cat", "1": "dog"})
        del torch.jit.trace
        torch.__version__ = "9.0"
        with self.assertRaisesRegex(folo.FoloError, 'torch 9.0 can no longer trace: pip install .*"torch==2.7'): self.model.export("coreml")
        torch.jit.trace = mock.Mock()
        self.assertEqual(json.loads((package / "Manifest.json").read_text())["run"], 2)
        # The old package stays when the new one cannot be moved into its place.
        with self.no_room_for(package), self.assertRaisesRegex(OSError, "no room"): self.model.export("coreml", half=True)
        self.assertEqual(json.loads((package / "Manifest.json").read_text())["run"], 2)
        if sys.platform != "win32":  # Links need a privilege there.
            (package / "Data" / "mine").symlink_to(self.tmp, target_is_directory=True)
            self.refused("not a Core ML package", "coreml", output=package)
            # A link to a folder is no model file, though the manifest names it.
            (package / "Data" / "mine").unlink()
            model = package / "Data" / "com.apple.CoreML" / "model.mlmodel"
            self.assertTrue(self.model.export("coreml", output=package, dry_run=True))
            model.unlink()
            model.symlink_to(self.tmp, target_is_directory=True)
            self.refused("not a Core ML package", "coreml", output=package)

    def test_rknn(self) -> None:
        converter, listed = mock.MagicMock(), []

        def build(do_quantization: bool, dataset: Optional[str] = None) -> int:
            self.assertEqual(do_quantization, dataset is not None)
            if dataset is not None: listed.extend(Path(dataset).read_text(encoding="utf-8").splitlines())
            return 0

        def write(path: str) -> int:
            Path(path).write_bytes(b"rknn")
            return 0

        converter.config.return_value = converter.load_onnx.return_value = 0
        converter.build.side_effect, converter.export_rknn.side_effect = build, write
        api = SimpleNamespace(RKNN=lambda verbose: converter)
        self.modules(rknn=SimpleNamespace(api=api), rknn__api=api)
        self.assertEqual(Path(self.model.export("rknn").path).name, "m-rk3588.rknn")
        (self.tmp / "images").mkdir()
        for i in range(300): (self.tmp / "images" / f"{i:03}.jpg").touch()
        self.model.export("rknn", int8=True, data=self.tmp / "images")
        self.assertEqual((len(listed), listed[1]), (150, str(self.tmp / "images" / "002.jpg")))
        (self.tmp / "data.yaml").write_text("train: images")
        for data in (self.tmp / "bin", self.tmp / "data.yaml"):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "folder of images"): self.model.export("rknn", int8=True, data=data)
        converter.load_onnx.return_value = -1
        with self.assertRaisesRegex(folo.FoloError, "could not read the ONNX model"): self.model.export("rknn")
        self.assertEqual(converter.release.call_count, 5)

    def tensorrt(self, **flags: str) -> Any:
        """TensorRT's Python package with these builder flags. A mock alone would seem to have every flag."""
        trt = mock.MagicMock(BuilderFlag=SimpleNamespace(**flags))
        trt.OnnxParser.return_value.parse.return_value = True
        trt.Builder.return_value.build_serialized_network.return_value = b"engine"
        trt.NetworkDefinitionCreationFlag = SimpleNamespace()  # TensorRT 10 and newer: explicit batches only.
        self.modules(tensorrt=trt)
        return trt

    def test_tensorrt_in_python(self) -> None:
        trt = self.tensorrt(FP16="fp16")
        result = self.model.export("tensorrt", dynamic=True, batch=4, half=True)
        self.assertEqual(Path(result.path).read_bytes(), b"engine")
        trt.Builder.return_value.create_builder_config.return_value.set_flag.assert_called_once_with("fp16")
        trt.OnnxParser.return_value.parse.assert_called_once_with(b"onnx")
        trt.Builder.return_value.create_network.assert_called_once_with()
        trt.Builder.return_value.create_optimization_profile.return_value.set_shape.assert_called_once_with("images", (1, 3, 64, 64), (4, 3, 64, 64), (4, 3, 64, 64))
        trt.OnnxParser.return_value.parse.return_value = False
        trt.OnnxParser.return_value.num_errors = 0
        with self.assertRaisesRegex(folo.FoloError, "cannot read the ONNX model"): self.model.export("tensorrt")

    def test_tensorrt_without_a_switch_for_fp16_gets_an_fp16_graph(self) -> None:
        """TensorRT 11 takes the types from the graph: an FP32 graph would silently give an FP32 engine called -f16."""
        self.trtexec()
        result = self.model.export("tensorrt", half=True)
        self.assertEqual((Path(result.path).name, Path(result.path).read_text()), ("m-f16.engine", "onnx float16"))
        self.assertEqual(json.loads(Path(result.files[1]).read_text())["input_type"], "float16")
        self.assertEqual(Path(self.model.export("tensorrt").path).read_text(), "onnx")
        root = Path(self.model.export("triton", backend="tensorrt", name="shapes", half=True, max_batch_size=0).path)
        self.assertEqual((root / "shapes/1/model.plan").read_text(), "onnx float16")
        self.assertEqual((root / "shapes/config.pbtxt").read_text().count("TYPE_FP16"), 2)
        root = Path(self.model.export("triton", self.tmp / "final", backend="tensorrt", name="shapes", half=True, head="o2o").path)
        self.assertEqual(re.findall("TYPE_FP[0-9]+", (root / "shapes/config.pbtxt").read_text()), ["TYPE_FP16", "TYPE_FP32"])
        # The program goes before the package, also when they are different versions.
        self.tensorrt(FP16="fp16")
        self.assertEqual(Path(self.model.export("tensorrt", half=True).path).read_text(), "onnx float16")

    def test_an_fp16_engine_shows_that_its_convolutions_run_in_fp16(self) -> None:
        trt = self.tensorrt()
        told = trt.Runtime.return_value.deserialize_cuda_engine.return_value.create_engine_inspector.return_value.get_engine_information
        def layer(name: str, *types: str, key: str = "Datatype", **kind: str) -> Dict[str, Any]:
            return {"Name": name, **kind, "Inputs": [{"Name": "x", key: t, "Format": "(NHWC) Channel major format"} for t in types]}

        # As TensorRT 11.2 lists them. The last step decodes the boxes and reads both types, and its name can say anything.
        conv, decode = layer("node_conv2d_myl0_2", "Half", LayerType="correlation"), layer("/head/Conv_myl0_9", "Float", "Half", LayerType="kgen")
        joined = "__myl_CorrMulTanhMulAdd_myl0_7"
        older = layer("a", "N FP16", key="Format/Datatype", LayerType="CaskConvolution", ParameterType="Convolution")
        other = layer("__myl_MulAdd_myl0_8", "Float", LayerType="fusion")
        for layers in ([conv, decode, "text"], [older, decode], [conv, layer(joined, "Half", LayerType="fusion"), other], [layer("__myl_conv_0", "Half"), layer("__myl_Convert_1", "Float")]):
            told.return_value = json.dumps({"Layers": layers})
            with self.subTest(layers): self.assertEqual(Path(self.model.export("tensorrt", half=True).path).read_bytes(), b"engine")
        trt.OnnxParser.return_value.parse.assert_called_with(b"onnx float16")
        trt.Builder.return_value.create_builder_config.return_value.set_flag.assert_not_called()
        wrong, unseen = layer("b", "Float", LayerType="correlation"), layer(joined, "Float", LayerType="fusion")
        for layers, found in (
            ([conv, wrong], "Float, Half"), ([conv, unseen], "Float, Half"), ([layer("Mul", "Half")], "no type at all"), (["Conv_0"], "no type at all"),
            ([layer("a", "BFloat16", LayerType="correlation")], "BFloat16"), ([layer("/decode/Conv", "Half", LayerType="kgen")], "no type at all"),
            ([conv, layer("b", LayerType="correlation")], "Half, no type at all"), ([conv, layer("__myl_conv_1", "Float")], "Float, Half"),
        ):
            told.return_value = json.dumps({"Layers": layers})
            with self.subTest(found), self.assertRaisesRegex(folo.FoloError, f"should read FP16, but it lists {found}"): self.model.export("tensorrt", half=True)

    def test_tensorrt_that_does_not_tell_how_it_builds_fp16(self) -> None:
        self.assertIn("(TensorRT 11 and newer: without --fp16, from an FP16 graph): trtexec", str(self.model.export("tensorrt", half=True, dry_run=True)))
        self.assertNotIn("FP16 graph", str(self.model.export("tensorrt", dry_run=True)))
        for broken in ("sys.exit('libcuda.so.1 is missing')", "print('  --saveEngine=<file>'); sys.exit('libcuda.so.1 is missing')"):
            self.program("trtexec", broken)
            with self.subTest(broken), self.assertRaisesRegex(folo.FoloError, r"does not list its options \(exit code 1\):\n(.|\n)*libcuda.so.1 is missing"):
                self.model.export("tensorrt", half=True)
        (self.bin / "trtexec").unlink(missing_ok=True)
        (self.bin / "trtexec.cmd").unlink(missing_ok=True)
        self.modules(tensorrt=SimpleNamespace())
        with self.assertRaisesRegex(folo.FoloError, "cannot load TensorRT"): self.model.export("tensorrt", half=True)

    def test_triton_runs_an_engine_with_the_tensorrt_backend(self) -> None:
        self.trtexec("--fp16")
        root = Path(self.model.export("triton", backend="tensorrt", name="shapes", version=3, half=True, max_batch_size=2).path)
        self.assertEqual(sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()),
                         ["shapes/3/model.plan", "shapes/config.pbtxt", "shapes/labels.txt"])
        self.assertIn("--fp16 --minShapes=images:1x3x64x64 --optShapes=images:2x3x64x64", (root / "shapes/3/model.plan").read_text())
        self.assertIn('backend: "tensorrt"\nmax_batch_size: 2', (root / "shapes/config.pbtxt").read_text())
        for bad in ({"name": "../up"}, {"version": 0}):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "folder name and a version"): self.model.export("triton", **bad)

    def test_a_folder_keeps_the_files_it_does_not_replace(self) -> None:
        self.model.export("triton", self.tmp / "repo", name="a")
        self.model.export("triton", self.tmp / "repo", name="a", version=2)
        repo = self.tmp / "repo" / "a"
        self.assertEqual(sorted(p.name for p in repo.iterdir()), ["1", "2", "config.pbtxt", "labels.txt"])
        # All files are replaced or none, whether the obstacle is seen before the first move or met on the last.
        (repo / "labels.txt").write_text("old")
        tree = lambda: {p.relative_to(repo).as_posix(): p.read_text() for p in repo.rglob("*") if p.is_file()}
        (repo / "3" / "model.onnx").mkdir(parents=True)
        (repo / "4").write_text("a file")
        before = tree()
        for version in (3, 4):
            with self.assertRaisesRegex(folo.FoloInvalidConfigError, "in the way"): self.model.export("triton", self.tmp / "repo", name="a", version=version)
        with self.no_room_for(repo / "labels.txt"), self.assertRaisesRegex(OSError, "no room"): self.model.export("triton", self.tmp / "repo", name="a", version=5)
        self.assertEqual(tree(), before)

    def test_a_one_to_one_head_needs_no_nms_in_deepstream(self) -> None:
        folder = Path(self.model.export("deepstream", head="o2o").path)
        self.assertIn("cluster-mode=4\n", (folder / "config_infer_primary_folo.txt").read_text())
        self.assertIn("-DFOLO_END_TO_END=1", (folder / "Makefile").read_text())
        self.assertNotIn("nms-iou", (folder / "config_infer_primary_folo.txt").read_text())


class TestServingFiles(unittest.TestCase):
    def test_triton_config(self) -> None:
        self.assertEqual(_serving.triton_config("shapes", [IMAGES], [DETECTIONS], max_batch_size=4, gpus=[0, 1], instances=2), '''\
name: "shapes"
backend: "onnxruntime"
max_batch_size: 4
input [
  {
    name: "images"
    data_type: TYPE_FP32
    dims: [ 3, 64, 64 ]
  }
]
output [
  {
    name: "detections"
    data_type: TYPE_FP32
    dims: [ 84, 6 ]
  }
]
instance_group [
  {
    count: 2
    kind: KIND_GPU
    gpus: [ 0, 1 ]
  }
]
dynamic_batching {
  preferred_batch_size: [ 4 ]
  max_queue_delay_microseconds: 2000
}
''')

    def test_triton_without_batching_keeps_the_batch_dimension(self) -> None:
        fixed = [TensorSpec("images", "float16", (1, 3, "height", "width"))]
        text = _serving.triton_config('q"\n', fixed, [], max_batch_size=0, cpu=True)
        self.assertIn('name: "q\\"\\012"\n', text)
        self.assertIn("data_type: TYPE_FP16\n    dims: [ 1, 3, -1, -1 ]", text)
        self.assertIn("kind: KIND_CPU", text)
        self.assertNotIn("dynamic_batching", text)
        self.assertIn('key: "precision_mode" value: "FP16"', _serving.triton_config("m", [IMAGES], [DETECTIONS], tensorrt=True, half=True))
        for why, inputs, options in (
            ("dynamic batch dimension", fixed, {}), ("CPU instance", [IMAGES], {"cpu": True, "gpus": [0]}), ("backend must be", [IMAGES], {"backend": "pytorch"}),
            ("over max_batch_size", [IMAGES], {"preferred_batch_sizes": [16]}), ("instances must be", [IMAGES], {"instances": 0}),
            ("max_batch_size must be", [IMAGES], {"max_batch_size": -1}), ("no type for the i64", [TensorSpec("x", "i64", ("b", 1))], {}),
        ):
            with self.subTest(why), self.assertRaisesRegex(folo.FoloInvalidConfigError, why): _serving.triton_config("m", inputs, [], **options)

    def test_deepstream_config(self) -> None:
        self.assertEqual(_serving.deepstream_config([IMAGES], [DETECTIONS], num_classes=2, end_to_end=False, batch=4, half=True, conf=0.3), '''\
[property]
gpu-id=0
net-scale-factor=0.0039215697906911373
model-color-format=0
onnx-file=model.onnx
model-engine-file=model.onnx_b4_gpu0_fp16.engine
labelfile-path=labels.txt
batch-size=4
infer-dims=3;64;64
network-mode=2
num-detected-classes=2
interval=0
gie-unique-id=1
process-mode=1
network-type=0
cluster-mode=2
maintain-aspect-ratio=1
symmetric-padding=1
output-blob-names=detections
parse-bbox-func-name=NvDsInferParseFolo
custom-lib-path=libnvdsinfer_folo_parser.so

[class-attrs-all]
pre-cluster-threshold=0.3
topk=300
nms-iou-threshold=0.7
''')
        raw, open_size = TensorSpec("box_raw", "float", (1, 64, 84)), TensorSpec("images", "float", (1, 3, "height", "width"))
        for why, image, output, options in (
            ("decode=True", IMAGES, raw, {}), ("fixed input height", open_size, DETECTIONS, {}), ("conf must be", IMAGES, DETECTIONS, {"conf": 1.5}),
        ):
            with self.subTest(why), self.assertRaisesRegex(folo.FoloInvalidConfigError, why):
                _serving.deepstream_config([image], [output], num_classes=2, end_to_end=False, **options)
        # One line per class, whatever is in a name.
        self.assertEqual(_serving.class_labels(["a\nb", "c;d", "é"]), "a b\nc,d\né\n")

    def test_the_deepstream_parser_reads_both_layouts(self) -> None:
        if (compiler := shutil.which("g++")) is None: self.skipTest("g++ not installed")
        tmp = _helpers.make_temp_dir("parser"); self.addCleanup(_helpers.remove_temp_dir, tmp)
        # The parts of NVIDIA's header that the parser uses, with the same names, types and order.
        (tmp / "nvdsinfer_custom_impl.h").write_text('''
#include <vector>
typedef struct { unsigned int numDims; unsigned int d[8]; unsigned int numElements; } NvDsInferDims;
typedef enum { FLOAT = 0, UINT8 = 1 } NvDsInferDataType;
typedef struct { NvDsInferDataType dataType; union { NvDsInferDims inferDims; }; int index; const char *layerName; void *buffer; bool isLinear; } NvDsInferLayerInfo;
typedef struct { unsigned int width, height, channels; } NvDsInferNetworkInfo;
typedef struct { unsigned int classId; float left, top, width, height, detectionConfidence; } NvDsInferObjectDetectionInfo;
typedef struct { unsigned int numClassesConfigured; std::vector<float> perClassPreclusterThreshold, perClassPostclusterThreshold; } NvDsInferParseDetectionParams;
typedef bool (*Parse)(std::vector<NvDsInferLayerInfo> const &, NvDsInferNetworkInfo const &, NvDsInferParseDetectionParams const &, std::vector<NvDsInferObjectDetectionInfo> &);
#define CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(f) static Parse check_##f [[maybe_unused]] = f
''')
        (tmp / _serving.PARSER_FILE).write_text(_serving.deepstream_parser())
        (tmp / "main.cpp").write_text(f'#include "{_serving.PARSER_FILE}"\n' + '''
#include <cstdio>
int main() {
    const float nan = std::nanf(""), inf = INFINITY;
    float raw[] = {nan, 2, 11, 22, 0.1f, 0.9f,  1, 2, inf, 22, 0.1f, 0.9f,  1, 2, 11, 22, 0.1f, 0.9f,  -5, 0, 70, 64, 0.8f, 0.2f,  1, 1, 9, 9, 0.1f, 0.2f,  5, 5, 5, 9, 0.9f, 0.1f};
    float final_[] = {1, nan, 11, 22, 0.9f, 1,  1, 2, 11, 22, 0.9f, inf,  1, 2, 11, 22, 0.9f, 1,  1, 2, 11, 22, 0.9f, 7,  1, 2, 11, 22, 0.9f, -1,  1, 2, 11, 22, 0.1f, 0};
    NvDsInferLayerInfo layer{};
    layer.layerName = "detections"; layer.buffer = FOLO_END_TO_END ? final_ : raw; layer.inferDims = {2, {6, 6}, 36};
    std::vector<NvDsInferObjectDetectionInfo> found;
    if (!NvDsInferParseFolo({layer}, {64, 64, 3}, {2, {0.25f, 0.25f}, {}}, found)) return 1;
    for (auto &o : found) std::printf("%u %g %g %g %g %g\\n", o.classId, o.left, o.top, o.width, o.height, o.detectionConfidence);
    layer.dataType = UINT8;
    return NvDsInferParseFolo({layer}, {64, 64, 3}, {2, {0.25f, 0.25f}, {}}, found) ? 1 : 0;
}''')
        jobs = [(end, subprocess.Popen([compiler, "-std=c++17", "-Wall", "-Werror", f"-DFOLO_END_TO_END={end}", "-I", str(tmp), str(tmp / "main.cpp"), "-o", str(tmp / f"p{end}")]))
                for end in (0, 1)]
        for end, job in jobs:
            self.assertEqual(job.wait(), 0)
            got = subprocess.run([str(tmp / f"p{end}")], check=True, capture_output=True, text=True).stdout
            self.assertEqual(got, "1 1 2 10 20 0.9\n" if end else "1 1 2 10 20 0.9\n0 0 0 64 64 0.8\n")


class TestRealExports(unittest.TestCase):
    """Exports of the tiny trained model with the native library."""

    @classmethod
    def setUpClass(cls) -> None:
        if (run := _helpers.synthetic_run()) is None: raise unittest.SkipTest("no built folo program")
        cls.tmp = _helpers.make_temp_dir("real-export")
        cls.addClassCleanup(_helpers.remove_temp_dir, cls.tmp)
        cls.model = folo.Folo(run.model, device="cpu", imgsz=64)
        cls.addClassCleanup(cls.model.close)
        cls.classes = list(cls.model.names.values())

    def check_onnx(self, path: Path, batch: Optional[int]) -> None:
        self.assertGreater(path.stat().st_size, 10_000)
        if (ort := _helpers.optional_import("onnxruntime")) is None: return
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.assertEqual([i.name for i in session.get_inputs()], ["images"])
        self.assertEqual(isinstance(session.get_inputs()[0].shape[0], str), batch is None)

    def test_onnx_and_weights(self) -> None:
        result = self.model.export("onnx", self.tmp / "new" / "m.onnx")
        self.assertEqual((result.format, result.opset, result.imgsz, result.validated), ("onnx", 17, 64, True))
        self.assertEqual([(t["name"], t["shape"]) for t in result.raw_json["inputs"]], [("images", [1, 3, 64, 64])])
        wide = self.model.export("onnx", self.tmp / "wide.onnx", frame=(1280, 480))
        self.assertEqual((wide.imgsz, wide.height, wide.width, wide.raw_json["inputs"][0]["shape"]), (64, 32, 64, [1, 3, 32, 64]))
        self.check_onnx(Path(wide.path), 1)
        self.assertEqual([(t["name"], t["shape"]) for t in result.raw_json["outputs"]], [("detections", [1, 84, 4 + len(self.classes)])])
        self.check_onnx(Path(result.path), 1)
        fused = self.model.export("folo", self.tmp / "m-f16.folo", half=True)
        with folo.Folo(fused.path, device="cpu") as again: self.assertEqual(list(again.names.values()), self.classes)

    def test_the_plan_names_the_tensors_that_the_export_has(self) -> None:
        frames: Any = ({"frame": (1280, 480)}, {"frame": (480, 1280), "decode": False})
        for options in ({}, {"dynamic": True}, {"decode": False, "batch": 2}, {"half": True}, *frames):
            with self.subTest(**options):
                request = export_formats._Request(self.model.weights, "onnx", None, **{
                    "half": False, "int8": False, "dynamic": False, "dynamic_batch": False, "imgsz": 64, "batch": None,
                    "options": {k: v for k, v in options.items() if k == "decode"}, **{k: v for k, v in options.items() if k != "decode"}})
                real = _serving.tensor_specs(self.model.export("onnx", self.tmp / "plan.onnx", **options).raw_json)
                shapes = lambda specs: [[(t.name, t.dtype, [d if isinstance(d, int) else None for d in t.shape]) for t in side] for side in specs]
                self.assertEqual(shapes(request.expected_specs()), shapes(real))

    def test_triton_repository(self) -> None:
        result = self.model.export("triton", self.tmp / "repo", name="shapes")
        root = self.tmp / "repo" / "shapes"
        self.assertEqual(sorted(Path(f).relative_to(root).as_posix() for f in result.files), ["1/model.onnx", "config.pbtxt", "labels.txt"])
        self.check_onnx(root / "1" / "model.onnx", None)
        config = (root / "config.pbtxt").read_text()
        self.assertIn('name: "shapes"\nbackend: "onnxruntime"\nmax_batch_size: 8\n', config)
        self.assertIn(f"dims: [ 84, {4 + len(self.classes)} ]", config)
        self.assertEqual((root / "labels.txt").read_text().splitlines(), self.classes)

    def test_deepstream_folder(self) -> None:
        folder = Path(self.model.export("deepstream", self.tmp / "ds", batch=2, conf=0.4).path)
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["Makefile", "config_infer_primary_folo.txt", "labels.txt", "model.onnx", "nvdsinfer_folo_parser.cpp"])
        self.check_onnx(folder / "model.onnx", None)
        config: Dict[str, str] = dict(line.split("=", 1) for line in (folder / "config_infer_primary_folo.txt").read_text().splitlines() if "=" in line)
        self.assertEqual((config["num-detected-classes"], config["infer-dims"], config["batch-size"], config["pre-cluster-threshold"]),
                         (str(len(self.classes)), "3;64;64", "2", "0.4"))


if __name__ == "__main__":
    unittest.main()
