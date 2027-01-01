"""Runs the Python examples of the docs, each in a folder of its own, so that a reader can copy them.

The models are tiny and the pictures few, so this shows that an example runs, not that its comments are true. ``LEFT_OPEN`` names
what an example leaves to the reader, and ``SHORTER`` what is not run as written. Nothing else is skipped or changed.
"""

from __future__ import annotations

import array, ast, builtins, hashlib, json, os, re, shutil, site, struct, subprocess, symtable, sys, time, unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, NamedTuple, Set, Tuple
from unittest import mock

import _helpers

DOCS = ("docs/PYTHON.md", "docs/QUICKSTART.md", "python/README.md")
HERE = "python/tests/test_docs_examples.py"
SIZE = (640, 480)  # of the pictures: one example reads the pixel at x=400, y=320
CLASSES = ("person", "ship", "dog", "forklift", "face", "license_plate")

#: What an example leaves to the reader because the text around it explains it: a piece of code that only this example has, and
#: the names. Any other name must come from the example itself or from an earlier one on the page.
LEFT_OPEN = {
    'tracker={"track_buffer": 60}, stream=True': {"frames"},
    "solutions.QueueManager(": {"area", "open_another_till"},
    "solutions.SpeedEstimator(": {"line_a", "line_b"},
    "solutions.RepCounter(": {"frames"},
    "solutions.ObjectBlurrer(": {"frames", "faces"},
    "folo.Tracker(track_buffer=30": {"frames"},
    "tracker.skip_frames(": {"numbered_frames"},
    "tracks.sources": {"notes"},
}

#: How each of these names is defined here, and those that an example takes over from an earlier one.
VALUES = {
    "folo": "import folo",
    "Folo": "from folo import Folo",
    "solutions": "from folo import solutions",
    "model": 'model = folo.Folo("folo-n")',
    "faces": 'faces = folo.Folo("folo-n")',
    "exported": 'folo.Folo("folo-n").export("onnx", "folo-n.onnx"); exported = folo.Folo("folo-n.onnx")',
    "frame": "import cv2; frame = cv2.VideoCapture(0).read()[1]",
    "frames": "import cv2; camera_ = cv2.VideoCapture(0); frames = [camera_.read()[1] for _ in range(3)]",
    "numbered_frames": "import cv2; numbered_frames = [(n, cv2.VideoCapture(0).read()[1]) for n in (7, 7, 12, 1)]",
    "result": 'result = folo.Folo("folo-n").track("photo.jpg")',
    "found": 'found = folo.Folo("folo-n")("photo.jpg").boxes',
    "notes": 'notes = ["a note"] * 300',
    "trk": "trk = folo.Tracker()",
    "area": "area = [(0, 0), (640, 0), (640, 400), (0, 400)]",
    "line_a": "line_a = [(0, 100), (640, 100)]",
    "line_b": "line_b = [(0, 300), (640, 300)]",
    "open_another_till": "def open_another_till(): pass",
}

#: What is not run as written: the pattern, what takes its place, and why.
SHORTER = (
    (r"epochs=[1-9]\d*", "epochs=1, imgsz=64, batch=2", "training takes hours"),
    (r'"openvino"\], imgsz=640', "], imgsz=64, runs=1", "CI has no OpenVINO, and 640 px take long"),
    (r'export\("openvino", half=True', r'export("openvino", half=True, dry_run=True', "CI has no OpenVINO"),
    (r', WandbCallback\("shapes"\)', "", "Weights & Biases needs an account"),
    (r"(?m)^(model\.track\(.*stream=True\))", r"next(\1)", "nothing is tracked until somebody takes a result"),
)

#: Stands in for OpenCV, which CI does not have. Like the real one, ``read`` returns a pair and ends with ``(False, None)``.
OPENCV = f"""
import numpy

class VideoCapture:
    def __init__(self, source): self.left = 3

    def read(self):
        if not self.left: return False, None
        self.left -= 1
        frame = numpy.full(({SIZE[1]}, {SIZE[0]}, 3), 90, numpy.uint8)
        frame[100:300, 100 + 10 * self.left : 300] = 200, 60, 30
        return True, frame
"""

#: Stands in for ffmpeg: three gray frames of a 64x64 video.
FFMPEG = """
import sys
if "-version" in sys.argv: print("ffmpeg version 6.0")
elif "pipe:1" in sys.argv:
    for gray in (60, 90, 120): sys.stdout.buffer.write(bytes([gray]) * (64 * 64 * 3))
else: sys.exit("Stream #0:0: Video: h264, yuv420p, 64x64, 25 fps, 25 tbr")
"""

#: Runs before each example. The program gets an address for downloads that nobody answers.
NO_NETWORK = """
import socket
def refuse(*_): raise OSError("an example of the docs must not use the network in this test")
socket.socket.connect = socket.socket.connect_ex = refuse
"""


class Example(NamedTuple):
    place: str  # the file and the line of its first line of code
    code: str
    needs: List[str]  # the names that it reads but does not define
    unknown: List[str]  # those that no earlier example of the page defines either


class OwnScopes(ast.NodeTransformer):
    """Makes every comprehension a generator. Since Python 3.12 the variables of the others count as names of the code around."""

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST: return self.generic_visit(ast.GeneratorExp(node.elt, node.generators))
    def visit_SetComp(self, node: ast.SetComp) -> ast.AST: return self.generic_visit(ast.GeneratorExp(node.elt, node.generators))
    def visit_DictComp(self, node: ast.DictComp) -> ast.AST: return self.generic_visit(ast.GeneratorExp(ast.Tuple([node.key, node.value], ast.Load()), node.generators))


def names_of(code: str, place: str) -> Tuple[Set[str], Set[str]]:
    """The names that the code defines for what comes after it, and those that it needs from elsewhere."""
    made, read = set(), set()
    tables = [symtable.symtable(ast.unparse(OwnScopes().visit(ast.parse(code, place))), place, "exec")]
    for table in tables:  # The code itself, then what is inside its functions, classes and comprehensions.
        tables += table.get_children()
        for name in table.get_symbols():
            if table is tables[0] or name.is_global():
                if name.is_assigned() or name.is_imported(): made.add(name.get_name())
                if name.is_referenced(): read.add(name.get_name())
    return made, read - made - set(dir(builtins))


def examples(text: str, name: str) -> Iterator[Example]:
    """The Python blocks of a page, from top to bottom, as people read it."""
    known: Set[str] = set()
    for block in re.finditer(r"^```python\n(.*?)^```", text, re.M | re.S):
        place = f"{name}:{text.count(chr(10), 0, block.start(1)) + 1}"
        made, needs = names_of(block[1], place)
        yield Example(place, block[1], sorted(needs), sorted(needs - known))
        known |= made


def all_examples() -> List[Example]:
    return [e for name in DOCS for e in examples((_helpers.REPO_ROOT / name).read_text(encoding="utf-8"), name)]


def unexplained(example: Example) -> List[str]:
    """The names that a reader of the page cannot know."""
    left_open = {name for piece, names in LEFT_OPEN.items() if piece in example.code for name in names}
    return [name for name in example.unknown if name not in left_open]


def runnable(example: Example) -> str:
    """The code with the changes of ``SHORTER``, after what it takes from elsewhere."""
    code = example.code
    for pattern, new, _ in SHORTER: code = re.sub(pattern, new, code)
    given = [VALUES["folo"], *(VALUES[name] for name in example.needs if name in VALUES)] if example.needs else []
    return "\n".join([NO_NETWORK, *given, code])


def isolated(computer: Mapping[str, str], home: Path) -> Dict[str, str]:
    """The environment of the computer without what could change an example or let it out: settings of FOLO, such as another
    folder for weights, a proxy, and the user's own folder. Packages that were installed for the user stay."""
    kept = {name: value for name, value in computer.items() if not name.startswith("FOLO_") and not name.lower().endswith("_proxy")}
    return {**kept, "HOME": str(home), "FOLO_HOME": str(home), "PYTHONUSERBASE": site.getuserbase(), "PYTHONPATH": str(_helpers.PYTHON_DIR)}


def surroundings(home: Path, cli: str) -> Dict[str, str]:
    """The environment of an example. Each one runs in another folder, so the path of the library must not depend on this one."""
    from folo._ffi import resolve_library_path

    return {**isolated(os.environ, home), "FOLO_LIB": resolve_library_path()[0], "FOLO_CLI": cli, "FOLO_WEIGHTS_BASE_URL": "http://127.0.0.1:9"}


def finds_something(model: Path) -> None:
    """Raises the bias of the first three classes, so that the barely trained model finds objects in every picture."""
    meta, table, data = _helpers.read_folo(model)
    raw = bytearray(data)
    for name, entry in table.items():
        if re.search(r"head\.cls\.p5\.out\.bias$", name):
            start, end = entry["data_offsets"]
            bias = array.array("f", raw[start:end])
            for i, value in enumerate((2.0, 1.0, 1.5)): bias[i] = value
            raw[start:end] = bias.tobytes()
    header = json.dumps({"__metadata__": _helpers.without_checksums(meta), **table}).encode()
    header += b" " * (-len(header) % 8)
    model.write_bytes(struct.pack("<Q", len(header)) + header + raw)


@unittest.skipIf(sys.platform == "win32", "the docs are the same on Windows, and the stand-in for ffmpeg is a script")
@unittest.skipIf(_helpers.find_folo_cli() is None, "no built folo program")
@unittest.skipIf(any(_helpers.optional_import(name) is None for name in ("numpy", "PIL", "onnxruntime")), "needs NumPy, Pillow and ONNX Runtime")
@_helpers.needs_library
class TestDocsExamples(unittest.TestCase):
    """Every Python block of ``DOCS``."""

    seconds: Dict[str, float] = {}  # how long each example took

    @classmethod
    def setUpClass(cls) -> None:
        import folo
        from PIL import Image

        cls.tmp = _helpers.make_temp_dir("docs")
        cls.addClassCleanup(_helpers.remove_temp_dir, cls.tmp)
        cls.user, home, cli = cls.tmp / "user", cls.tmp / "home", str(_helpers.find_folo_cli())
        cls.env = {**surroundings(home, cli), "FOLO_FFMPEG": str(_helpers.write_program(cls.tmp / "ffmpeg", FFMPEG))}
        synth = [cli, "dataset", "synth", str(cls.user), "--images", "4", "--imgsz", "64", "--classes", ",".join(CLASSES)]
        subprocess.run(synth, check=True, capture_output=True, env=cls.env)
        with mock.patch.dict(os.environ, cls.env, clear=True):
            trainer = folo.Folo("folo-n", device="cpu", pretrained=False, cli=cli)
            trained = trainer.train(cls.user, epochs=1, batch=2, imgsz=64, project=cls.tmp / "runs", name="docs", verbose=False).best_weights
        cls.env.update(RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1")  # As many examples as cores run at once.
        small = cls.user / "folo-n.folo"
        folo.export(trained, "weights", small)
        finds_something(small)
        best = cls.user / "runs/shapes-n/weights/best.folo"
        for copy in (cls.user / "folo-s.folo", best, home / "weights/folo-n.folo"):
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(small, copy)
        for task, name in (("segment", "shapes-seg"), ("classify", "scenes-cls"), ("obb", "harbor-obb"), ("semseg", "street-semseg"), ("depth", "street-depth")):
            _helpers.write_task_model(small, cls.user / f"{name}.folo", task)
        _helpers.write_task_model(small, cls.user / "people-pose.folo", "pose", (17, 3))

        picture = Image.open(next(iter(sorted(cls.user.glob("images/train/*"))))).resize(SIZE)
        for name in ("photo", "a", "b", "aerial"): picture.save(cls.user / f"{name}.jpg")
        (cls.user / "clip.mp4").write_bytes(b"read by the stand-in for ffmpeg")
        (cls.user / "cv2.py").write_text(OPENCV, encoding="utf-8")
        shutil.copytree(cls.user / "images", cls.user / "my-shapes/images")
        shutil.copy(cls.user / "data.yaml", cls.user / "my-shapes/data.yaml")
        for labels in cls.user.glob("labels/*/*.txt"):
            outlines = []
            for line in labels.read_text(encoding="utf-8").splitlines():
                cls_id, cx, cy, w, h = line.split()
                x1, x2 = (float(cx) + side * float(w) / 2 for side in (-1, 1))
                y1, y2 = (float(cy) + side * float(h) / 2 for side in (-1, 1))
                outlines.append(f"{cls_id} {x1} {y1} {x2} {y1} {x2} {y2} {x1} {y2}")
            outline = cls.user / "my-shapes" / labels.relative_to(cls.user)
            outline.parent.mkdir(parents=True, exist_ok=True)
            outline.write_text("\n".join(outlines), encoding="utf-8")
        cls.models = {path: hashlib.sha256(path.read_bytes()).digest() for folder in (cls.user, home) for path in folder.rglob("*.folo")}

    @classmethod
    def tearDownClass(cls) -> None:
        changed = [path.name for path, digest in cls.models.items() if hashlib.sha256(path.read_bytes()).digest() != digest]
        if changed: raise AssertionError(f"an example writes into {', '.join(changed)}, which all examples share: give each its own copy in run_example in {HERE}")

    def run_example(self, number: int, example: Example) -> str:
        """Runs one example and returns what is wrong with it, or nothing."""
        folder = self.tmp / f"example-{number}"
        # The models are large, and tearDownClass checks that nothing writes into them. An example may replace a picture, so each gets its own.
        shutil.copytree(self.user, folder, copy_function=lambda old, new: (os.link if old.endswith(".folo") else shutil.copy)(old, new))
        (folder / "example.py").write_text(runnable(example), encoding="utf-8")
        start = time.monotonic()
        try:
            ran = subprocess.run([sys.executable, "example.py"], cwd=folder, env=self.env, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return f"{example.place}: this example runs for more than 5 minutes. Shorten it in SHORTER in {HERE}."
        finally:
            self.seconds[example.place] = time.monotonic() - start
            shutil.rmtree(folder, ignore_errors=True)
        if ran.returncode == 0: return ""
        return f"{example.place}: this example stops with an error. Correct it, so that a reader can copy it.\n{ran.stderr[-1500:]}"

    def test_every_example_runs(self) -> None:
        import resource  # Windows, where this class is skipped, does not have it

        found = all_examples()
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        start = time.monotonic()
        with ThreadPoolExecutor(cores) as pool: wrong = list(filter(None, pool.map(self.run_example, range(len(found)), found)))
        # Of every process that the tests have started so far, so an example may have used less. macOS counts in bytes.
        most = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024 if sys.platform == "darwin" else 1) / 1024
        print(f"\n{len(found)} examples in {time.monotonic() - start:.0f} s, {cores} at once, each process with at most {most:.0f} MB:")
        for place, seconds in sorted(self.seconds.items(), key=lambda item: -item[1]): print(f"{seconds:6.1f} s  {place}")
        self.assertFalse(wrong, "\n\n" + "\n\n".join(wrong))

    def test_mistakes_are_found(self) -> None:
        """The first two were in the docs. The last two would use the network, from Python and from the program."""
        for number, (code, message) in enumerate((
            ("import cv2\ncamera = cv2.VideoCapture(0)\nwhile (frame := camera.read()) is not None: model.track(frame, bgr=True)", "FoloInvalidImageError"),
            ('solutions.ObjectBlurrer().apply(model.track(frames)[0]).save("out/0.jpg")', "FileNotFoundError"),
            ('import urllib.request\nurllib.request.urlopen("http://127.0.0.1:9")', "must not use the network"),
            ('folo.Folo("folo-s", auto_download=True)("photo.jpg")', "127.0.0.1:9"),
        )):
            with self.subTest(message): self.assertIn(message, self.run_example(1000 + number, next(examples(f"```python\n{code}\n```", "docs/X.md"))))


class TestNames(unittest.TestCase):
    """Without the library, so that the quick Python job runs it too."""

    def test_a_reader_knows_every_name(self) -> None:
        found = all_examples()
        self.assertGreater(len(found), 20)
        wrong = [
            f"{e.place}: who reads the page from the top does not know what {', '.join(names)} is. Define it in the example. If the "
            f"text explains it, add it to LEFT_OPEN in {HERE}." for e in found if (names := unexplained(e))
        ]
        self.assertFalse(wrong, "\n\n" + "\n".join(wrong))

    def test_a_missing_import_or_definition_is_found(self) -> None:
        page = "```python\nimport folo\nmodel = folo.Folo('folo-n')\n```\n```python\nwhile (frame := camera.read()) is not None: model(frame)\n```\n"
        self.assertEqual([unexplained(e) for e in examples(page, "docs/X.md")], [[], ["camera"]])
        self.assertEqual([unexplained(e) for e in examples(page.replace("import folo\n", ""), "docs/X.md")], [["folo"], ["camera"]])

    def test_only_names_of_the_page_itself_are_known_later(self) -> None:
        for first, later, want in (
            ("def draw(frame): pass", "draw(frame)", ["frame"]), ("[frame for frame in ()]", "frame", ["frame"]), ("{a: [b for b in a] for a in ()}", "a; b", ["a", "b"]), ("draw = lambda frame: 0", "frame", ["frame"]),
            ("class Mine:\n    size = 1\n    def draw(self): return self", "Mine(); size; self", ["self", "size"]),
            ("with open('x') as f, open('y') as g: pass", "f; g", []), ("for i, (x, y) in (): pass", "i; x; y", []), ("import a.b, c as d", "a; d; c", ["c"]),
            ("try: pass\nexcept OSError as err: print(err)", "", []), ("async def later(x): return x", "later", []), ("while (n := len('')): pass", "n", []),
            ("def set_up():\n    global area\n    area = 1", "area", []),
        ):
            with self.subTest(first): self.assertEqual([e.unknown for e in examples(f"```python\n{first}\n```\n```python\n{later}\n```\n", "docs/X.md")], [[], want])
        for code in ("def draw(frame): return frame\ndraw(frame)", "def draw(): return frame", "class A:\n    x = frame", "print([x for x in frame])", "f'{frame}'"):
            with self.subTest(code): self.assertEqual([e.unknown for e in examples(f"```python\n{code}\n```\n", "docs/X.md")], [["frame"]])

    def test_an_example_sees_nothing_of_the_computer(self) -> None:
        computer = {"PATH": "/bin", "HOME": "/me", "FOLO_WEIGHTS_DIR": "/me/w", "FOLO_CACHE_DIR": "/me/c", "HTTPS_PROXY": "http://p", "all_proxy": "http://p", "PYTHONPATH": "python"}
        home = Path("empty")
        got = isolated(computer, home)
        self.assertEqual({name: got.get(name) for name in computer}, {**dict.fromkeys(computer), "PATH": "/bin", "HOME": str(home), "PYTHONPATH": str(_helpers.PYTHON_DIR)})
        self.assertEqual(got["FOLO_HOME"], str(home))

    def test_an_example_finds_a_library_with_a_relative_path(self) -> None:
        """As on GitHub's machines. A runner of one's own has an absolute path, which would hide a mistake here."""
        tmp = _helpers.make_temp_dir("docs-lib").resolve()
        self.addCleanup(_helpers.remove_temp_dir, tmp)
        (tmp / "target").mkdir()
        (tmp / "target" / "folo_ffi").touch()
        (tmp / "example").mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp)
        with mock.patch.dict(os.environ, FOLO_LIB="target/folo_ffi"): env = surroundings(tmp / "home", "folo")
        code = "from folo._ffi import resolve_library_path; print(resolve_library_path()[0])"
        found = subprocess.run([sys.executable, "-c", code], cwd=tmp / "example", env=env, capture_output=True, text=True)
        self.assertEqual(found.stdout.strip(), str(tmp / "target" / "folo_ffi"), found.stderr)

    def test_nothing_is_listed_in_vain(self) -> None:
        found = all_examples()
        for piece, names in LEFT_OPEN.items():
            with self.subTest(piece):
                self.assertEqual([set(e.unknown) for e in found if piece in e.code], [names], f"correct this entry of LEFT_OPEN in {HERE}")
        taken_over = {name for e in found for name in e.needs if name not in unexplained(e)}
        self.assertEqual(taken_over, set(VALUES), f"VALUES in {HERE} needs exactly these names")
        for pattern, _, why in SHORTER:
            with self.subTest(pattern): self.assertTrue(any(re.search(pattern, e.code) for e in found), f"remove this entry ({why}) of SHORTER in {HERE}")


if __name__ == "__main__":
    unittest.main()
