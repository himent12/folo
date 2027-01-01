"""Processes that were forked from one that used FOLO. A fork copies no threads, so the library would wait for its own forever."""

from __future__ import annotations

import json, os, subprocess, sys, unittest
from typing import Dict
from unittest import mock

import _helpers
import folo
from folo import _ffi

# In a process of its own, since the other tests have used the library in this one. Every child has to end by itself.
SCRIPT = """
import json, os, select, signal, sys, threading, time
import folo

weights, busy, *before = sys.argv[1:]
frame, box = (bytes(range(256)) * 48, 64, 64), [(8.0, 8.0, 40.0, 40.0, 0.9, 0)]
model, tracker = folo.Folo(weights or "folo-n", device="cpu", pretrained=bool(weights)), folo.Tracker("botsort")

def boxes(): return [list(map(float, row)) for row in model(frame, conf=0.0, max_det=5).boxes.data]
def leave():
    with model: pass

calls = {
    "track pixels": lambda: len(tracker.update(box, frame=frame)), "track boxes": lambda: len(tracker.update(box)),
    "new tracker": lambda: folo.Tracker().close(), "reset": tracker.reset, "close tracker": tracker.close, "devices": lambda: len(folo.devices().devices) > 0,
}
if weights:
    calls.update({
        "predict": boxes, "track": lambda: len(model.track(frame)), "load": lambda: folo.Folo(weights, device="cpu").names[0],
        "export": lambda: folo.export(weights, "onnx", f"{weights}.{os.getpid()}.onnx").format, "task": lambda: model.task,
        "profile": lambda: model.profile(frame, repeats=1, warmup=0).recommended != "",
        "leave": leave, "close": model.close, "inspect": lambda: folo.inspect_task(weights),
    })
for name in before: calls[name]()
if busy:  # A thread that is in the middle of something during the fork.
    def work():
        with model._lock, model.detector._lock, tracker._lock, folo._ffi._LIB_LOCK: ready.set(); threading.Event().wait()
    ready = threading.Event(); threading.Thread(target=work, daemon=True).start(); ready.wait()
children = {}
for name, call in calls.items():
    out, into = os.pipe()
    if (child := os.fork()) == 0:
        try: answer = call()
        except folo.FoloError as exc: answer = f"{type(exc).__name__}: {exc}"
        os.write(into, json.dumps(answer).encode())
        sys.exit()
    os.close(into)
    children[name] = child, out
answers, end = {}, time.monotonic() + 60
for name, (child, out) in children.items():
    text = b""
    while select.select([out], [], [], max(0.0, end - time.monotonic()))[0] and (part := os.read(out, 1 << 16)): text += part
    done = select.select([out], [], [], 0)[0]  # The end of the pipe, which is the end of the child.
    os.kill(child, signal.SIGKILL)
    answers[name] = json.loads(text) if done and text else "NO ANSWER" if not text else "DID NOT END"
if weights and not busy: answers["here"] = boxes()
print(json.dumps(answers))
"""
REFUSED = "FoloNotSupportedError: this process was forked after FOLO had been used"
IN_USE = "FoloNotSupportedError: another thread used this tracker"


@unittest.skipUnless(hasattr(os, "fork"), "this system has no fork")
@_helpers.needs_library
class TestFork(unittest.TestCase):
    def answers(self, *before: str, weights: str = "", busy: bool = False) -> Dict[str, object]:
        """What each call answers in a child of its own, after ``before`` ran in the parent, where a thread has all locks if ``busy``."""
        env = {**os.environ, "PYTHONPATH": str(_helpers.PYTHON_DIR), "RAYON_NUM_THREADS": "2"}
        done = subprocess.run([sys.executable, "-W", "ignore", "-c", SCRIPT, weights, "busy" * busy, *before], env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def refused(self, answers: Dict[str, object], error: str = REFUSED) -> Dict[str, object]:
        """Takes the calls with the error out of ``answers``."""
        return {name: answers.pop(name) for name in list(answers) if str(answers[name]).startswith(error)}

    def test_a_tracker_that_reads_frames(self) -> None:
        works = {"track boxes": 1, "new tracker": None, "reset": None, "close tracker": None, "devices": True}
        self.assertEqual(self.answers("track boxes", "devices"), {"track pixels": 1, **works})
        after = self.answers("track pixels")
        self.assertEqual(list(self.refused(after)), ["track pixels"])
        self.assertEqual(after, works)

    def test_a_child_does_not_free_what_the_parent_made(self) -> None:
        for process, calls in ((os.getpid() + 1, 0), (os.getpid(), 1)):
            tracker = folo.Tracker()
            with mock.patch.object(tracker, "_free", wraps=tracker._free) as free, mock.patch("os.getpid", return_value=process):
                tracker.close()
            self.assertEqual((tracker.closed, free.call_count), (True, calls))

    def test_a_model(self) -> None:
        if (run := _helpers.synthetic_run()) is None: self.skipTest("no built folo program")
        first = self.answers(weights=str(run.model))
        self.assertEqual(self.refused(first), {})
        self.assertNotIn("NO ANSWER", first.values())
        self.assertEqual(len(first["here"]), 5)
        self.assertEqual(first["predict"], first["here"])
        for before, busy in (("load", False), ("export", True)):
            with self.subTest(before, busy=busy):
                after = self.answers(before, weights=str(run.model), busy=busy)
                in_use, refused = self.refused(after, IN_USE), self.refused(after)
                self.assertEqual(set(in_use), {"track pixels", "track boxes", "reset"} if busy else set())
                self.assertLessEqual({"track pixels", "predict", "track", "load", "export", "profile"}, {*refused, *in_use})
                self.assertIn('get_context("spawn")', str(refused["predict"]))
                self.assertEqual(after, {name: first[name] for name in after})
                self.assertLessEqual({"close", "inspect", "new tracker", "close tracker", "devices"}, set(after))
                self.assertEqual("here" in after, not busy)


class TestLocks(unittest.TestCase):
    """Without a fork, so on every system."""

    def test_models_that_are_equal_get_a_new_lock_each(self) -> None:
        class Mine(folo.Folo):  # Without a hash.
            def __eq__(self, other: object) -> bool: return True

        models = [Mine("folo-n", pretrained=False), Mine("folo-n", pretrained=False)]
        old = [model._lock for model in models]
        _ffi._free_locks()
        self.assertEqual([model._lock is lock for model, lock in zip(models, old)], [False, False])

    @_helpers.needs_library
    def test_the_same_library_under_two_names(self) -> None:
        lib = _ffi.get_lib()
        for wrapper in (lib, _ffi.FoloLib(lib.path)):
            with mock.patch.dict(_ffi._THREADS_OF, {lib._cdll._handle: os.getpid() + 1}), self.assertRaises(folo.FoloNotSupportedError):
                wrapper.folo_export(None, None, None, None, None)


if __name__ == "__main__":
    unittest.main()
