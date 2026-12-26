"""Matrix run identity: owner ids, fingerprints, unique run names, state.json, and OS work-dir lock."""

from __future__ import annotations

import hashlib, json, re, secrets, sys, threading
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import acquire_file_lock, release_file_lock  # noqa: E402
import common  # noqa: E402

VERSION, LOCK_NAME = 2, "run_folo.lock"


def lock_work_dir(work: Path):
    path = Path(work) / LOCK_NAME
    f = open(path, "a+b")
    try:
        acquire_file_lock(f, ensure_byte=False)
    except OSError:
        f.close()
        raise SystemExit(f"{work} is in use by another run_folo.py (it holds {path}): one runner per work dir; wait for that one to end, or use another --work-dir") from None
    return f


def unlock_work_dir(f) -> None:
    if f.closed:
        return
    release_file_lock(f)
    f.close()


def fingerprint(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_name(stem: str, owner: str, fp: str) -> str: return f"ft-{stem}-{owner}-{fp[:12]}"


def owned(name: str, owner: str) -> bool:
    return re.fullmatch(rf"ft-.+-{re.escape(owner)}-[0-9a-f]{{12}}", name or "") is not None


def differences(old: dict, new: dict) -> dict:
    return {k: [old.get(k), new.get(k)] for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)}


class State:
    """Thread-safe atomic `work-dir/state.json`."""

    def __init__(self, path: Path, new_owner=lambda: secrets.token_hex(5)):
        self.path, self.lock = path, threading.Lock()
        data = json.loads(path.read_text()) if path.is_file() else {}
        if data.get("version") != VERSION:
            legacy = {k: v for k, v in data.items() if isinstance(v, str)}
            data = {"version": VERSION, "owner": new_owner(), "runs": {}, **({"legacy": legacy} if legacy else {})}
            common.write_json_atomic(path, data)
        self.data = data

    @property
    def owner(self) -> str: return self.data["owner"]

    def entry(self, stem: str) -> dict | None:
        with self.lock:
            return dict(e) if (e := self.data["runs"].get(stem)) else None

    def run_id(self, stem: str) -> str | None: return (self.entry(stem) or {}).get("run_id")

    def entries(self) -> dict[str, dict]:
        with self.lock:
            return {k: dict(v) for k, v in self.data["runs"].items()}

    def stem_of(self, name: str) -> str:
        return next((k for k, v in self.entries().items() if v["name"] == name), name)

    def legacy_run(self, stem: str) -> str | None: return self.data.get("legacy", {}).get(stem)

    def set_intent(self, stem: str, name: str, fp: str, spec: dict) -> None:
        with self.lock:
            self.data["runs"][stem] = {"name": name, "fingerprint": fp, "config": spec, "run_id": None}
            common.write_json_atomic(self.path, self.data)

    def set_run(self, stem: str, run_id: str) -> None:
        with self.lock:
            self.data["runs"][stem]["run_id"] = run_id
            common.write_json_atomic(self.path, self.data)
