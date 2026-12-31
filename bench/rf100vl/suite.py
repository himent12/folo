"""The RF100-VL datasets: which ones exist, which subset to run, how to fetch them and how to check a copy.

python bench/rf100vl/suite.py list --datasets probe12
python bench/rf100vl/suite.py fetch --data datasets/rf100-vl --datasets probe12
python bench/rf100vl/suite.py check --data datasets/rf100-vl --datasets full100
"""

from __future__ import annotations

import hashlib, os, re, shutil, sys, tarfile, tempfile, time, urllib.error, urllib.request
from dataclasses import dataclass
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _common import cli, md_table, read_json, sha256_file, write_json_atomic  # noqa: E402

MANIFEST = _HERE / "manifest.json"
SPLITS = ("train", "valid", "test")
TRUTH = "_annotations.coco.json"
WORKSPACE = ".downloads"  # partial downloads, and one receipt for every copy that fetch() made
# More than half of the test images have the same photo, or a frame of the same video, in train.
TWINS_LIMIT = 0.5


@dataclass(frozen=True)
class Dataset:
    name: str
    domain: str
    version: int
    classes: int
    bytes: int
    sha256: str
    images: tuple[int, int, int]
    boxes: tuple[int, int, int]
    truth_sha256: str
    small: float
    max_per_class: int
    twins: float
    trait: str = ""

    @property
    def leaked(self) -> bool:
        return self.twins > TWINS_LIMIT

    def folder(self, root: Path) -> Path:
        return Path(root) / self.name

    def truth(self, root: Path, split: str = "test") -> Path:
        return self.folder(root) / split / TRUTH


@dataclass(frozen=True)
class Suite:
    source: str
    revision: str
    datasets: dict[str, Dataset]
    probe12: tuple[str, ...]

    @property
    def domains(self) -> list[str]:
        return sorted({d.domain for d in self.datasets.values()})

    def select(self, spec: str) -> list[Dataset]:
        """`probe12`, `full100`, `domain:NAME`, dataset names, or a comma list of those. `!` before a part removes it."""
        chosen: dict[str, Dataset] = {}
        dropped: set[str] = set()
        for part in filter(None, (p.strip() for p in spec.split(","))):
            if part.startswith("!"):
                dropped |= {d.name for d in self._group(part[1:])}
                continue
            chosen.update({d.name: d for d in self._group(part)})
        if not chosen and dropped:
            chosen = dict(self.datasets)
        out = [chosen[n] for n in sorted(chosen) if n not in dropped]
        if not out:
            raise SystemExit(f"--datasets {spec!r} selects no dataset")
        return out

    def _group(self, part: str) -> list[Dataset]:
        if part == "full100":
            return list(self.datasets.values())
        if part == "probe12":
            return [self.datasets[n] for n in self.probe12]
        if part.startswith("domain:"):
            want = part.removeprefix("domain:").casefold()
            if found := [d for d in self.datasets.values() if d.domain.casefold() == want]:
                return found
            raise SystemExit(f"no RF100-VL domain is called {part[7:]!r}; there are: {', '.join(self.domains)}")
        return [self._one(part)]

    def _one(self, name: str) -> Dataset:
        if name in self.datasets:
            return self.datasets[name]
        near = [n for n in self.datasets if name and name.casefold() in n.casefold()][:5]
        raise SystemExit(f"{name!r} is not an RF100-VL dataset" + (f"; did you mean {', '.join(near)}?" if near else ""))

    def url(self, dataset: Dataset) -> str:
        return f"{self.source}/resolve/{self.revision}/{dataset.name}.tar"


def load_suite(path: Path = MANIFEST) -> Suite:
    raw = read_json(path)
    if raw.get("format") != 1:
        raise SystemExit(f"{path}: manifest format {raw.get('format')!r} is not supported")
    traits, datasets = raw["probe12"], {}
    for name, row in raw["datasets"].items():
        # The name becomes a folder and a file name.
        if not re.fullmatch(r"[A-Za-z0-9._-]+", name) or name in (".", ".."):
            raise SystemExit(f"{path}: {name!r} is not a usable dataset name")
        datasets[name] = Dataset(name=name, trait=traits.get(name, ""), **{**row, "images": tuple(row["images"]), "boxes": tuple(row["boxes"])})
    if missing := set(traits) - set(datasets):
        raise SystemExit(f"{path}: probe12 names unknown datasets: {sorted(missing)}")
    return Suite(raw["source"].rstrip("/"), raw["revision"], datasets, tuple(traits))


def problems(dataset: Dataset, root: Path, *, images: bool = True) -> list[str]:
    """What is wrong with the local copy of `dataset`; empty when it matches the manifest."""
    out = []
    for i, split in enumerate(SPLITS):
        path = dataset.truth(root, split)
        if not path.is_file():
            out.append(f"{path} is missing"); continue
        if split == "test" and (digest := sha256_file(path)) != dataset.truth_sha256:
            out.append(f"{path} has sha256 {digest}, the manifest has {dataset.truth_sha256}")
        truth = read_json(path)
        found = len(truth["images"]), len(truth["annotations"])
        if found != (dataset.images[i], dataset.boxes[i]):
            out.append(f"{split} has {found[0]} images and {found[1]} boxes, the manifest has {dataset.images[i]} and {dataset.boxes[i]}")
        if images and (gone := {im["file_name"] for im in truth["images"]} - set(os.listdir(path.parent))):
            out.append(f"{split} misses {len(gone)} image files, e.g. {min(gone)}")
    return out


def _download(url: str, part: Path, size: int, *, opener=urllib.request.urlopen, tries: int = 5, pause: float = 5.0) -> None:
    """Download `url` to `part`, continuing a partial file."""
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            return
        if have > size:
            part.unlink(); have = 0
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with opener(request, timeout=60) as reply:
                # A server that ignores Range answers 200 with the whole file.
                with part.open("ab" if have and reply.status == 206 else "wb") as f:
                    shutil.copyfileobj(reply, f, 1 << 20)
            if part.stat().st_size == size:
                return
            error: Exception = OSError(f"{part.stat().st_size} of {size} bytes arrived")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise SystemExit(f"{url}: HTTP {e.code}") from e
            if e.code == 416:
                part.unlink(missing_ok=True)  # the server cannot continue this file, so start over
            error = e
        except OSError as e:
            error = e
        if attempt < tries:
            print(f"  {part.name}: {error}; trying again ({attempt} of {tries - 1})", file=sys.stderr, flush=True)
            time.sleep(pause * attempt)
    raise SystemExit(f"{url}: {error}")


def _extract(archive: Path, name: str, into: Path) -> Path:
    """Unpack `archive` under `into` and return the dataset folder. Links and paths outside `into` are refused."""
    if not hasattr(tarfile, "data_filter"):
        raise SystemExit("this Python cannot unpack archives safely (no tarfile.data_filter); use 3.10.12, 3.11.4 or 3.12 and later")
    try:
        with tarfile.open(archive, "r:") as tar:
            tar.extractall(into, filter="data")
    except tarfile.TarError as e:
        raise SystemExit(f"{archive} cannot be unpacked: {type(e).__name__}: {e}") from e
    if not (into / name).is_dir():
        raise SystemExit(f"{archive} has no top folder {name}")
    return into / name


def _receipt(dataset: Dataset, root: Path) -> Path:
    return Path(root) / WORKSPACE / f"{dataset.name}.json"


def _claim(suite: Suite, dataset: Dataset, root: Path, folder: Path) -> dict:
    """What makes `folder` the copy that fetch() put at `root`: its place, the folder itself and the contents of its files."""
    rows = []
    for at, folders, files in os.walk(folder):
        rows += [f"{os.path.relpath(os.path.join(at, name), folder)}/" for name in folders]
        for name in files:
            path = os.path.join(at, name)
            rows.append(f"{os.path.relpath(path, folder)}\0{f'to {os.readlink(path)}' if os.path.islink(path) else sha256_file(path)}")
    return {"revision": suite.revision, "sha256": dataset.sha256, "home": str(Path(root).resolve() / dataset.name), "folder": os.stat(folder).st_ino,
            "files": len(rows), "listing": hashlib.sha256("\n".join(sorted(rows)).encode("utf-8", "surrogatepass")).hexdigest()}


def fetch(suite: Suite, dataset: Dataset, root: Path, *, opener=urllib.request.urlopen, pause: float = 5.0) -> str:
    """Make sure `root` holds a checked copy of `dataset`. Returns `present`, or `fetched`."""
    root, home = Path(root), dataset.folder(root)
    if home.exists():
        # Checked every time: `folo train` skips missing images, so it would not notice a damaged copy.
        if bad := problems(dataset, root):
            raise SystemExit(f"{home} exists but does not match the manifest: {'; '.join(bad)}. Move it away to fetch a new copy.")
        return "present"
    downloads = root / WORKSPACE
    downloads.mkdir(parents=True, exist_ok=True)
    part = downloads / f"{dataset.name}.{dataset.sha256[:12]}.tar.part"
    _download(suite.url(dataset), part, dataset.bytes, opener=opener, pause=pause)
    if (digest := sha256_file(part)) != dataset.sha256:
        part.unlink()
        raise SystemExit(f"{suite.url(dataset)}: sha256 {digest}, the manifest has {dataset.sha256}; the download was removed")
    with tempfile.TemporaryDirectory(dir=downloads, prefix="unpack-") as tmp:
        unpacked = _extract(part, dataset.name, Path(tmp))
        if bad := problems(dataset, Path(tmp)):
            raise SystemExit(f"{dataset.name}: the archive does not match the manifest: {'; '.join(bad)}")
        write_json_atomic(_receipt(dataset, root), _claim(suite, dataset, root, unpacked))
        os.replace(unpacked, home)
    part.unlink()
    return "fetched"


def evict(suite: Suite, dataset: Dataset, root: Path) -> bool:
    """Delete the copy that fetch() made at `root`. Any other folder stays, also a fetched one with new or changed files."""
    home, receipt = dataset.folder(root), _receipt(dataset, root)
    if not receipt.is_file() or home.is_symlink() or not home.is_dir() or read_json(receipt) != _claim(suite, dataset, root, home):
        return False
    # Moved away first: an interrupted deletion must not leave half a dataset that looks usable.
    with tempfile.TemporaryDirectory(dir=receipt.parent, prefix="evict-", ignore_cleanup_errors=True) as tmp:
        os.replace(home, Path(tmp) / dataset.name)
        receipt.unlink()
    return True


def main(argv: list[str] | None = None) -> int:
    args = cli([
        ("command", {"choices": ("list", "fetch", "check")}),
        ("--datasets", {"default": "probe12", "help": "probe12, full100, domain:NAME, names, or a comma list; ! before a part removes it; write --datasets=-grccs for the name with a dash"}),
        ("--data", {"type": Path, "help": "folder with one folder per dataset"}),
    ], __doc__, argv, raw=True)
    suite = load_suite()
    chosen = suite.select(args.datasets)
    if args.command == "list":
        print(md_table(["dataset", "domain", "classes", "train / valid / test", "test boxes", "small", "twins", "GB", "why it is in probe12"],
                       [[d.name, d.domain, d.classes, " / ".join(map(str, d.images)), d.boxes[2], f"{d.small:.0%}", f"{d.twins:.0%}", f"{d.bytes / 1e9:.2f}", d.trait] for d in chosen], "llrrrrrrl"))
        print(f"\n{len(chosen)} datasets, {sum(d.images[0] for d in chosen):,} training images, {sum(d.bytes for d in chosen) / 1e9:.1f} GB")
        return 0
    if args.data is None:
        raise SystemExit(f"{args.command} needs --data")
    failed = 0
    for i, d in enumerate(chosen, 1):
        if args.command == "fetch":
            print(f"[{i}/{len(chosen)}] {d.name}: {fetch(suite, d, args.data)}", flush=True); continue
        bad = problems(d, args.data)
        failed += bool(bad)
        print(f"[{i}/{len(chosen)}] {d.name}: {'; '.join(bad) or 'ok'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
