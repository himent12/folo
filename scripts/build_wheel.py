#!/usr/bin/env python3
"""Packs python/folo, the folo-ffi shared library and the folo program into one platform wheel.

    cargo build --release -p folo-ffi -p folo-cli
    python scripts/build_wheel.py --platform win_amd64 --bin-dir target/release --verify
    python scripts/build_wheel.py --verify dist/folo-0.1.0-py3-none-win_amd64.whl
    python scripts/build_wheel.py --verify dist/folo-0.1.0-py3-none-win_amd64.whl --boxes DIR

The wheel is self-contained: `pip install <wheel>` needs no Rust, no compiler and no other package. Only the standard
library is used here (no `wheel`, `setuptools` or `maturin`). Building needs Python 3.11 or newer (`tomllib`),
`--verify` runs on every Python the SDK supports.

A platform tag is a promise about the machines a wheel runs on, so the tag is checked against the binaries: their
format and architecture, the newest glibc symbol and the system libraries a Linux one needs, and the macOS version
an Apple one was built for. docs/RELEASE.md (Python wheels) says how the release workflow uses this.
"""

from __future__ import annotations

import argparse
import base64
import configparser
import csv
import email.parser
import fnmatch
import hashlib
import io
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
LIB_DIR, BIN_DIR = "folo/_libs", "folo/_bin"  # python/folo/_ffi.py loads the library from folo/_libs first.
# Files of the program and library licenses that every binary release carries (release.yml, `package`).
LICENSES = {
    "LICENSE-MIT": "LICENSE-MIT",
    "LICENSE-APACHE": "LICENSE-APACHE",
    "NOTICE-IJG.md": "crates/folo-bench/NOTICE.md",
}
NATIVE_SUFFIXES = {".dll", ".so", ".dylib", ".pyd", ".exe", ".lib", ".pdb"}
# What a manylinux wheel may expect from the system: glibc, its loader and libgcc.
SYSTEM_LIBS = re.compile(r"(lib(c|m|dl|rt|pthread|util|resolv|gcc_s)|ld-linux-(x86-64|aarch64))\.so\.\d+")
# What every Mac has. Homebrew's libraries are elsewhere, and @rpath would mean a library the wheel does not carry.
MACOS_LIBS = re.compile(r"/(usr/lib|System/Library)/.+")
# Parts of every Windows since 10; add another one when FOLO starts to use it. The Universal CRT (api-ms-win-crt-*) is
# one of them, the Visual C++ runtime is not.
WINDOWS_LIBS = re.compile(
    r"((api|ext)-ms-win-[\w-]+|advapi32|bcrypt|bcryptprimitives|combase|crypt32|d3d11|d3d12|dbghelp|dwmapi|dwrite|dxgi|"
    r"gdi32|imm32|iphlpapi|kernel32|ncrypt|ntdll|ole32|oleaut32|opengl32|pdh|powrprof|propsys|psapi|rpcrt4|secur32|"
    r"setupapi|shell32|shlwapi|uiautomationcore|user32|userenv|version|winmm|ws2_32)\.dll", re.IGNORECASE)
VISUAL_CPP = re.compile(r"(vcruntime|msvcp|msvcr|concrt|vcomp)\d.*\.dll", re.IGNORECASE)

# `folo` on PATH, unless python/pyproject.toml has its own [project.scripts] entry for it.
LAUNCHER = '''"""Runs the `folo` program of this wheel (written by scripts/build_wheel.py)."""

import os
import signal
import struct
import subprocess
import sys

PROGRAM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "folo.exe" if os.name == "nt" else "folo")


def _job():
    """Has Windows end the program when this launcher is killed: both are in a job object that closes with the launcher.

    Call the result once the program has started: what it starts itself, such as a browser, then stays out of the job.
    Best effort: where Windows refuses the job (a restricted parent job), the program runs all the same, without this.
    """
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)

    def limit(flags):
        limits = struct.pack("<16xI124x", flags)  # a JOBOBJECT_EXTENDED_LIMIT_INFORMATION (9) with only the flags
        kernel32.SetInformationJobObject(job, 9, limits, len(limits))

    limit(0x2000)  # KILL_ON_JOB_CLOSE
    kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
    return lambda: limit(0x2000 | 0x1000)  # and SILENT_BREAKAWAY_OK


def main() -> int:
    command = [PROGRAM, *sys.argv[1:]]
    if os.name != "nt":
        os.execv(PROGRAM, command)
    # Windows cannot replace a process. Ctrl+C reaches the program too, which shuts down on its own terms.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    started = _job()
    process = subprocess.Popen(command)
    started()
    code = process.wait()
    return code - 2**32 if code > 0x7FFFFFFF else code  # sys.exit loses the code of a crash (0xC0000005) otherwise
'''

# Real paths, because the SDK resolves the library's: the temp dir may be a link (macOS) or a short name (RUNNER~1).
SMOKE = """
import json, os, folo, folo._ffi
report, lib = folo.devices(), os.path.realpath(folo._ffi.get_lib().path)
print(json.dumps({"lib": lib, "package": os.path.dirname(os.path.realpath(folo.__file__)), "python": folo.__version__,
                  "library": folo.library_version(), "devices": [d.id for d in report.devices]}))
"""
# The boxes that the installed wheel finds on the CPU, with the files of crates/folo-wasm/tests/native_model.mjs.
PREDICT = """
import json, pathlib, sys, folo
folder = pathlib.Path(sys.argv[1])
wanted = json.loads((folder / "boxes.json").read_text("utf-8"))
image = ((folder / "image.rgba").read_bytes(), wanted["width"], wanted["height"], 4)
with folo.Detector(folder / "model.folo", device="cpu") as detector:
    found = [detector.predict(image, preset="fast", rect=run["rect"]).boxes for run in wanted["runs"]]
print(json.dumps([[dict(zip(("x1", "y1", "x2", "y2"), b.xyxy), name=b.class_name, score=b.conf, **{"class": b.class_id})
                   for b in boxes] for boxes in found]))
"""
# How far a box may be from the recorded one, as in crates/folo-wasm/tests/native_boxes.mjs: CPUs round differently.
SCORE_LIMIT, PIXEL_LIMIT = 1e-4, 0.05


class WheelError(Exception):
    """A wheel that cannot be built, or that does not hold what it promises."""


class Platform(NamedTuple):
    tag: str
    system: str  # linux, windows or macos
    arch: str  # x86_64 or arm64
    floor: Optional[Tuple[int, int]]  # the oldest glibc or macOS the tag promises

    @property
    def library(self) -> str:
        return {"windows": "folo_ffi.dll", "macos": "libfolo_ffi.dylib"}.get(self.system, "libfolo_ffi.so")

    @property
    def program(self) -> str:
        return "folo.exe" if self.system == "windows" else "folo"


def parse_platform(tag: str) -> Platform:
    """Reads a wheel platform tag, e.g. `manylinux_2_28_x86_64`, `win_amd64` or `macosx_11_0_arm64`."""
    if tag == "win_amd64":
        return Platform(tag, "windows", "x86_64", None)
    if m := re.fullmatch(r"manylinux_(\d+)_(\d+)_(x86_64|aarch64)", tag):
        return Platform(tag, "linux", "arm64" if m[3] == "aarch64" else m[3], (int(m[1]), int(m[2])))
    if m := re.fullmatch(r"macosx_(\d+)_(\d+)_(arm64|x86_64)", tag):
        return Platform(tag, "macos", m[3], (int(m[1]), int(m[2])))
    raise WheelError(f"unsupported platform tag {tag!r} (manylinux_X_Y_x86_64, manylinux_X_Y_aarch64, win_amd64, "
                     "macosx_X_Y_arm64, macosx_X_Y_x86_64)")


# The binaries ------------------------------------------------------------------------------------------------------


class Binary(NamedTuple):
    system: str
    arch: str
    floor: Optional[Tuple[int, ...]]  # the glibc or macOS the binary needs, None when it needs none in particular
    needed: List[str]  # the shared libraries it links


def _cstr(data: bytes, at: int) -> str:
    return data[at:data.index(b"\0", at)].decode("ascii")


def _read_elf(data: bytes) -> Binary:
    if data[4:6] != b"\x02\x01":
        raise WheelError("not a 64-bit little-endian ELF file")
    arch = {0x3E: "x86_64", 0xB7: "arm64"}.get(struct.unpack_from("<H", data, 18)[0], "unknown")
    table, size, count = *struct.unpack_from("<Q", data, 40), *struct.unpack_from("<2H", data, 58)
    # (type, offset, size, link) of every section: .dynamic (6) names the libraries, .gnu.version_r the versions.
    sections = [(struct.unpack_from("<I", data, at + 4)[0], *struct.unpack_from("<2QI", data, at + 24))
                for at in range(table, table + size * count, size)]
    if not sections:
        raise WheelError("an ELF file without section headers: its glibc version cannot be checked")
    needed: List[str] = []
    versions: Set[Tuple[int, int]] = set()
    for kind, offset, length, link in sections:
        if kind == 6:
            for tag, value in struct.iter_unpack("<qQ", data[offset:offset + length]):
                if tag == 0: break
                if tag == 1: needed.append(_cstr(data, sections[link][1] + value))
        elif kind == 0x6FFFFFFE and length:
            strings, entry = sections[link][1], offset
            while True:
                n_aux, _, aux, following = struct.unpack_from("<H3I", data, entry + 2)
                aux += entry
                for _ in range(n_aux):
                    name, step = struct.unpack_from("<2I", data, aux + 8)
                    version = _cstr(data, strings + name)
                    if m := re.match(r"GLIBC_(\d+)\.(\d+)", version):
                        versions.add((int(m[1]), int(m[2])))
                    elif version == "GLIBC_ABI_DT_RELR":  # the loader must know packed relocations
                        versions.add((2, 36))
                    aux += step
                if not following: break
                entry += following
    return Binary("linux", arch, max(versions, default=None), needed)


def _read_macho(data: bytes) -> Binary:
    arch = {0x0100000C: "arm64", 0x01000007: "x86_64"}.get(struct.unpack_from("<I", data, 4)[0], "unknown")
    at, floor = 32, None
    needed: List[str] = []
    for _ in range(struct.unpack_from("<I", data, 16)[0]):
        command, size = struct.unpack_from("<2I", data, at)
        if size < 8:
            raise WheelError("a damaged Mach-O file (a load command without a size)")
        if command & 0x7FFFFFFF in (0x0C, 0x18, 0x1F, 0x20, 0x23):  # LC_LOAD_DYLIB; weak, re-exported, lazy, upward
            needed.append(_cstr(data, at + struct.unpack_from("<I", data, at + 8)[0]))
        if command == 0x32 and struct.unpack_from("<I", data, at + 8)[0] != 1:
            raise WheelError("a Mach-O file for another Apple system than macOS")
        if command in (0x32, 0x24):  # LC_BUILD_VERSION, LC_VERSION_MIN_MACOSX
            version = struct.unpack_from("<I", data, at + (12 if command == 0x32 else 8))[0]
            patch = version & 0xFF
            floor = (version >> 16, version >> 8 & 0xFF, *([patch] if patch else []))
        at += size
    if floor is None:
        raise WheelError("a Mach-O file that does not say which macOS it was built for")
    return Binary("macos", arch, floor, needed)


def _read_pe(data: bytes) -> Binary:
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise WheelError("not a Windows program or library")
    machine, sections = struct.unpack_from("<2H", data, pe + 4)
    size = struct.unpack_from("<H", data, pe + 20)[0]
    arch = {0x8664: "x86_64", 0xAA64: "arm64"}.get(machine, "unknown")
    if struct.unpack_from("<H", data, pe + 24)[0] != 0x20B:
        raise WheelError("not a 64-bit Windows binary")
    # (address, size in the file, offset in the file) of every section, to find addresses in the file.
    table = [struct.unpack_from("<3I", data, pe + 24 + size + 40 * i + 12) for i in range(sections)]

    def offset(address: int) -> int:
        return next(raw + address - start for start, stored, raw in table if start <= address < start + stored)

    needed: List[str] = []
    directories = struct.unpack_from("<I", data, pe + 24 + 108)[0]
    # (data directory, size of an entry, where it has the library's name) of the imports and the delay-loaded imports.
    for index, step, field in ((1, 20, 12), (13, 32, 4)):
        if index < directories and (imports := struct.unpack_from("<I", data, pe + 24 + 112 + 8 * index)[0]):
            at = offset(imports)
            while name := struct.unpack_from("<I", data, at + field)[0]:
                needed.append(_cstr(data, offset(name)))
                at += step
    return Binary("windows", arch, None, needed)


def read_binary(data: bytes) -> Binary:
    """The platform of an ELF, PE or Mach-O file, read from its headers."""
    try:
        if data[:4] == b"\x7fELF":
            return _read_elf(data)
        if data[:4] == b"\xcf\xfa\xed\xfe":
            return _read_macho(data)
        if data[:2] == b"MZ":
            return _read_pe(data)
    except (struct.error, ValueError, IndexError, StopIteration) as exc:
        raise WheelError(f"a damaged binary ({exc})") from exc
    raise WheelError("not an ELF, PE or 64-bit Mach-O file")


def check_binary(name: str, data: bytes, platform: Platform) -> None:
    """Fails when `data` cannot run on every machine that `platform` promises."""
    try:
        binary = read_binary(data)
    except WheelError as exc:
        raise WheelError(f"{name}: {exc}") from exc
    if (binary.system, binary.arch) != (platform.system, platform.arch):
        raise WheelError(f"{name} is a {binary.system} {binary.arch} binary, {platform.tag} needs "
                         f"{platform.system} {platform.arch}")
    if binary.floor and platform.floor and binary.floor > platform.floor:
        what = "glibc" if platform.system == "linux" else "macOS"
        raise WheelError(f"{name} needs {what} {'.'.join(map(str, binary.floor))}, newer than the "
                         f"{'.'.join(map(str, platform.floor))} that {platform.tag} promises")
    known = {"windows": WINDOWS_LIBS, "macos": MACOS_LIBS, "linux": SYSTEM_LIBS}[platform.system]
    if extra := [lib for lib in binary.needed if not known.fullmatch(lib)]:
        hint = "; build with RUSTFLAGS=-Ctarget-feature=+crt-static" if any(map(VISUAL_CPP.fullmatch, extra)) else ""
        raise WheelError(f"{name} links {', '.join(extra)}, which a clean machine may not have{hint}")


# The metadata ------------------------------------------------------------------------------------------------------


def wheel_version(version: str) -> str:
    """The PEP 440 form of a cargo version: `0.2.0-rc.1` is `0.2.0rc1` in a wheel's name and metadata.

    `0.2.0-dev`, the version of `main` between releases, is `0.2.0.dev0`: newer than 0.1.0, older than 0.2.0.
    """
    if m := re.fullmatch(r"(\d+(?:\.\d+)*)-dev", version):
        return f"{m[1]}.dev0"
    m = re.fullmatch(r"(\d+(?:\.\d+)*)(?:[-.]?(alpha|beta|a|b|rc)[-.]?(\d+))?", version)
    if not m:
        raise WheelError(f"version {version!r} has no PEP 440 form here (use X.Y.Z, X.Y.Z-dev or X.Y.Z-alpha.N, "
                         "-beta.N, -rc.N)")
    return m[1] + (m[2].replace("alpha", "a").replace("beta", "b") + str(int(m[3])) if m[2] else "")


def _requirement(text: str, extra: Optional[str]) -> str:
    requirement, _, marker = (part.strip() for part in text.partition(";"))
    parts = [f"({marker})" if marker and extra else marker, f'extra == "{extra}"' if extra else ""]
    marker = " and ".join(p for p in parts if p)
    return f"{requirement} ; {marker}" if marker else requirement


def metadata(project: Dict[str, Any], readme: str) -> str:
    """The METADATA file (core metadata 2.4) of a `[project]` table."""
    if project.get("dynamic"):
        raise WheelError("[project] dynamic fields are not supported")
    fields = [("Metadata-Version", "2.4"), ("Name", project["name"]), ("Version", wheel_version(project["version"])),
              ("Summary", project.get("description", ""))]
    for author in project.get("authors", []):
        name, mail = author.get("name"), author.get("email")
        fields.append(("Author-email", f"{name} <{mail}>" if name else mail) if mail else ("Author", name))
    license = project.get("license", {})
    fields.append(("License-Expression", license) if isinstance(license, str) else ("License", license.get("text", "")))
    fields += [("License-File", name) for name in LICENSES]
    fields.append(("Keywords", ",".join(project.get("keywords", []))))
    fields += [("Classifier", c) for c in project.get("classifiers", [])]
    fields += [("Project-URL", f"{label}, {url}") for label, url in project.get("urls", {}).items()]
    fields.append(("Requires-Python", project.get("requires-python", "")))
    fields += [("Requires-Dist", _requirement(r, None)) for r in project.get("dependencies", [])]
    for extra, requirements in project.get("optional-dependencies", {}).items():
        fields.append(("Provides-Extra", extra))
        fields += [("Requires-Dist", _requirement(r, extra)) for r in requirements]
    fields.append(("Description-Content-Type", "text/markdown"))
    if bad := [key for key, value in fields if "\n" in value or "\r" in value]:
        raise WheelError(f"line break in {', '.join(bad)}")
    return "".join(f"{key}: {value}\n" for key, value in fields if value) + "\n" + readme


def entry_points(project: Dict[str, Any], with_program: bool) -> str:
    """entry_points.txt: the project's own, plus `folo` for the bundled program."""
    groups = {"console_scripts": dict(project.get("scripts", {})), "gui_scripts": dict(project.get("gui-scripts", {}))}
    groups.update({name: dict(points) for name, points in project.get("entry-points", {}).items()})
    if with_program:
        groups["console_scripts"].setdefault("folo", "folo._bin:main")
    return "\n".join(f"[{name}]\n" + "".join(f"{key} = {value}\n" for key, value in points.items())
                     for name, points in groups.items() if points)


# Writing a wheel ---------------------------------------------------------------------------------------------------


def package_files(python_dir: Path, include: List[str]) -> Iterator[Tuple[str, bytes]]:
    """The packages under `python_dir`, without caches and without native files a developer left in them."""
    for top in sorted(python_dir.iterdir()):
        if not (top / "__init__.py").is_file() or not any(fnmatch.fnmatch(top.name, glob) for glob in include):
            continue
        for path in sorted(top.rglob("*")):
            name = path.relative_to(python_dir).as_posix()
            hidden = any(part == "__pycache__" or part.startswith(".") for part in PurePosixPath(name).parts)
            if hidden or not path.is_file() or path.suffix in NATIVE_SUFFIXES | {".pyc", ".pyo"}:
                continue
            if name.startswith((LIB_DIR + "/", BIN_DIR + "/")):
                continue
            yield name, path.read_bytes()


def _digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


def _timestamp() -> Tuple[int, int, int, int, int, int]:
    """SOURCE_DATE_EPOCH, else the oldest date a zip can hold, so the same inputs give the same wheel."""
    epoch = max(int(os.environ.get("SOURCE_DATE_EPOCH") or 0), 315532800)
    return time.gmtime(epoch)[:6]


def build_wheel(platform: Platform, library: Path, program: Optional[Path], out_dir: Path, root: Path = ROOT) -> Path:
    """Writes `folo-<version>-py3-none-<platform>.whl` into `out_dir` and returns its path."""
    try:
        import tomllib
    except ImportError as exc:
        raise WheelError("building a wheel needs Python 3.11 or newer (tomllib)") from exc
    pyproject = tomllib.loads((root / "python/pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    include = pyproject.get("tool", {}).get("setuptools", {}).get("packages", {}).get("find", {}).get("include", ["folo*"])
    stem = f"{re.sub(r'[-_.]+', '_', project['name']).lower()}-{wheel_version(project['version'])}"
    info = f"{stem}.dist-info"

    files = dict(package_files(root / "python", include))
    if "folo/__init__.py" not in files:
        raise WheelError(f"no folo package in {root / 'python'}")
    native = {f"{LIB_DIR}/{platform.library}": library}
    if program:
        native[f"{BIN_DIR}/{platform.program}"] = program
        files[f"{BIN_DIR}/__init__.py"] = LAUNCHER.encode()
    for name, path in native.items():
        if not path.is_file():
            raise WheelError(f"{path} does not exist; build it with: cargo build --release -p folo-ffi -p folo-cli")
        files[name] = path.read_bytes()
        check_binary(str(path), files[name], platform)

    readme = (root / "python" / project["readme"]).read_text(encoding="utf-8") if "readme" in project else ""
    files.update({f"{info}/licenses/{name}": (root / path).read_bytes() for name, path in LICENSES.items()})
    files[f"{info}/METADATA"] = metadata(project, readme).encode()
    files[f"{info}/WHEEL"] = (f"Wheel-Version: 1.0\nGenerator: folo-build-wheel\nRoot-Is-Purelib: false\n"
                              f"Tag: py3-none-{platform.tag}\n").encode()
    if points := entry_points(project, program is not None):
        files[f"{info}/entry_points.txt"] = points.encode()
    record = io.StringIO()
    rows = csv.writer(record, lineterminator="\n")
    rows.writerows((name, _digest(data), len(data)) for name, data in files.items())
    rows.writerow((f"{info}/RECORD", "", ""))
    files[f"{info}/RECORD"] = record.getvalue().encode()

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel = out_dir / f"{stem}-py3-none-{platform.tag}.whl"
    partial = wheel.with_suffix(".tmp")
    date = _timestamp()
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in files.items():
                entry = zipfile.ZipInfo(name, date)
                entry.create_system = 3  # Unix, so the mode below counts wherever the wheel is built
                entry.external_attr = (0o100755 if name in native else 0o100644) << 16
                entry.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(entry, data)
        os.replace(partial, wheel)
    finally:
        partial.unlink(missing_ok=True)
    return wheel


# Checking a wheel --------------------------------------------------------------------------------------------------


def check_command(points: str, files: Dict[str, bytes], program: str) -> bool:
    """Whether the wheel has a `folo` command. Fails when it would not start, or when the program has no command."""
    parser = configparser.ConfigParser(delimiters="=", interpolation=None)
    parser.optionxform = str  # names of commands are case-sensitive
    try:
        parser.read_string(points)
    except configparser.Error as exc:
        raise WheelError(f"entry_points.txt cannot be read: {exc}") from exc
    command = parser.get("console_scripts", "folo", fallback=None)
    if command is None:
        if program in files:
            raise WheelError("the wheel holds the folo program but no `folo` command")
        return False
    module = command.partition(":")[0].strip()
    path = module.replace(".", "/")
    if f"{path}.py" not in files and f"{path}/__init__.py" not in files:
        raise WheelError(f"the `folo` command runs {module}, which the wheel does not have")
    if path == BIN_DIR and program not in files:
        raise WheelError(f"the `folo` command runs {program}, which the wheel does not have")
    return True


def check_archive(wheel: Path) -> Dict[str, Any]:
    """Checks a wheel's name, metadata, RECORD, layout and binaries without installing it."""
    m = re.fullmatch(r"(folo)-([0-9a-z.]+)-py3-none-(\w+)\.whl", wheel.name)
    if not m:
        raise WheelError(f"{wheel.name} is not a folo wheel name")
    platform, info = parse_platform(m[3]), f"{m[1]}-{m[2]}.dist-info"
    try:
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            files = {name: archive.read(name) for name in names}
            modes = {entry.filename: entry.external_attr >> 16 for entry in archive.infolist()}
    except (OSError, zipfile.BadZipFile) as exc:
        raise WheelError(f"cannot read {wheel}: {exc}") from exc
    if len(files) != len(names):
        raise WheelError("the archive holds a file twice")

    required = [f"{info}/{name}" for name in ("METADATA", "WHEEL", "RECORD")] + ["folo/__init__.py"]
    library, program = f"{LIB_DIR}/{platform.library}", f"{BIN_DIR}/{platform.program}"
    if missing := [name for name in [*required, library] if name not in files]:
        raise WheelError(f"{wheel.name} has no {', '.join(missing)}")
    rows = [row for row in csv.reader(io.StringIO(files[f"{info}/RECORD"].decode())) if row]
    record = {row[0]: row[1:] for row in rows}
    if len(record) != len(rows):
        raise WheelError("RECORD lists a file twice")
    if odd := set(record) ^ set(files):
        raise WheelError(f"RECORD and the archive disagree about {', '.join(sorted(odd))}")
    for name, data in files.items():
        if name.startswith("/") or "\\" in name or ".." in name.split("/"):
            raise WheelError(f"unsafe path {name!r}")
        if record[name] != (["", ""] if name == f"{info}/RECORD" else [_digest(data), str(len(data))]):
            raise WheelError(f"RECORD has another hash or size for {name}")

    parse = email.parser.BytesParser().parsebytes
    meta, tags = parse(files[f"{info}/METADATA"]), parse(files[f"{info}/WHEEL"]).get_all("Tag")
    if (meta["Name"], meta["Version"]) != (m[1], m[2]):
        raise WheelError(f"METADATA is for {meta['Name']} {meta['Version']}")
    if tags != [f"py3-none-{platform.tag}"]:
        raise WheelError(f"WHEEL has the tags {tags}")
    for name in filter(files.__contains__, (library, program)):
        check_binary(name, files[name], platform)
        if not modes[name] & 0o100:
            raise WheelError(f"{name} is not executable")
    command = check_command(files.get(f"{info}/entry_points.txt", b"").decode(), files, program)
    return {"wheel": wheel.name, "version": m[2], "platform": platform.tag, "bytes": wheel.stat().st_size,
            "files": len(files), "program": program in files, "command": command}


def _run(command: List[str], cwd: str, env: Dict[str, str]) -> str:
    done = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300,
                          encoding="utf-8", errors="replace")
    if done.returncode:
        raise WheelError(f"`{' '.join(command)}` failed with exit code {done.returncode}:\n{done.stdout}{done.stderr}")
    return done.stdout


def compare_boxes(run: str, wanted: List[Dict[str, Any]], found: List[Dict[str, Any]]) -> Tuple[float, float]:
    """The largest difference in a score and in pixels. Fails unless each recorded box is there, and no other one."""
    if len(found) != len(wanted):
        raise WheelError(f"{run}: the wheel finds {len(found)} boxes instead of {len(wanted)}")
    for box in found:  # Before any max() or min(): they can drop a NaN.
        if not all(math.isfinite(box[key]) for key in ("score", "x1", "y1", "x2", "y2")):
            raise WheelError(f"{run}: the wheel finds {box}, with a value that is not finite")
    if any(a["score"] < b["score"] for a, b in zip(found, found[1:])):
        raise WheelError(f"{run}: the wheel's boxes do not start with the highest score")
    far = 0.0, 0.0
    for want in wanted:
        def pixels(box: Dict[str, Any], want: Dict[str, Any] = want) -> float:
            return max(abs(box[side] - want[side]) for side in ("x1", "y1", "x2", "y2"))
        same = [box for box in found if (box["class"], box["name"]) == (want["class"], want["name"])]
        if not same:
            raise WheelError(f"{run}: the wheel does not find {want}")
        box = min(same, key=pixels)
        score, px = abs(box["score"] - want["score"]), pixels(box)
        if score > SCORE_LIMIT or px > PIXEL_LIMIT:
            raise WheelError(f"{run}: the wheel finds {box} instead of {want}")
        far = max(far[0], score), max(far[1], px)
    return far


def recorded_boxes(folder: Path) -> List[Dict[str, Any]]:
    """The runs of a folder that crates/folo-wasm/tests/native_model.mjs wrote. Fails if there is nothing to compare."""
    try:
        runs = json.loads((folder / "boxes.json").read_text("utf-8"))["runs"]
        if not runs or not all(run["boxes"] for run in runs):
            raise WheelError(f"{folder} has a run without recorded boxes, so there is nothing to compare")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise WheelError(f"{folder} has no recorded boxes: {exc!r}. Write them into a new folder with "
                         "`node crates/folo-wasm/tests/native_model.mjs DIR`") from exc
    return runs


def check_boxes(python: str, folder: Path, cwd: str, env: Dict[str, str]) -> Dict[str, Any]:
    """Predicts with the installed wheel and compares its boxes with the recorded ones."""
    start, runs = time.monotonic(), recorded_boxes(folder)
    found = json.loads(_run([python, "-I", "-c", PREDICT, str(folder)], cwd, env))
    if len(found) != len(runs):
        raise WheelError(f"the wheel predicted {len(found)} times instead of {len(runs)}")
    far = [compare_boxes(run["name"], run["boxes"], boxes) for run, boxes in zip(runs, found)]
    return {"boxes": sum(len(boxes) for boxes in found), "score_difference": max(score for score, _ in far),
            "pixel_difference": max(px for _, px in far), "seconds": round(time.monotonic() - start, 2)}


def check_install(wheel: Path, report: Dict[str, Any], boxes: Optional[Path] = None) -> Dict[str, Any]:
    """Installs the wheel into a fresh venv, offline, then imports folo, lists the devices, runs `folo` and predicts."""
    with tempfile.TemporaryDirectory(prefix="folo-wheel-") as tmp:
        # Nothing of this checkout or the user's setup may help the wheel: no FOLO_LIB, target dir or PYTHONPATH.
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("FOLO_", "PYTHON", "PIP_")) and key != "CARGO_TARGET_DIR"}
        env["FOLO_HOME"] = os.path.join(tmp, "home")
        venv = os.path.join(tmp, "venv")
        _run([sys.executable, "-m", "venv", venv], tmp, env)
        scripts = os.path.join(venv, "Scripts" if os.name == "nt" else "bin")
        python = os.path.join(scripts, "python")
        _run([python, "-m", "pip", "install", "--no-index", "--disable-pip-version-check", str(wheel.resolve())], tmp, env)
        smoke = json.loads(_run([python, "-I", "-c", SMOKE], tmp, env))
        if Path(smoke["package"]) not in Path(smoke["lib"]).parents:
            raise WheelError(f"folo loaded {smoke['lib']}, not the library of the wheel")
        if "cpu" not in smoke["devices"]:
            raise WheelError(f"folo.devices() lists no CPU: {smoke['devices']}")
        for what in ("python", "library"):
            if wheel_version(smoke[what]) != report["version"]:
                raise WheelError(f"the wheel is {report['version']}, its {what} says {smoke[what]}")
        report["devices"] = smoke["devices"]
        if report["command"]:
            report["folo"] = _run([os.path.join(scripts, "folo"), "--version"], tmp, env).strip()
            if smoke["library"] not in report["folo"].split():
                raise WheelError(f"`folo --version` says {report['folo']!r}, the library is {smoke['library']}")
        if report["program"]:
            doctor = json.loads(_run([os.path.join(scripts, "folo"), "doctor", "--json"], tmp, env))
            report["studio"] = doctor["web_source"] == "embedded"
        if boxes is not None:
            report["prediction"] = check_boxes(python, boxes, tmp, env)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build or check a self-contained folo wheel (docs/RELEASE.md).")
    parser.add_argument("--platform", metavar="TAG", help="e.g. manylinux_2_28_x86_64, win_amd64, macosx_11_0_arm64")
    parser.add_argument("--bin-dir", type=Path, metavar="DIR", help="cargo's output folder with both binaries")
    parser.add_argument("--lib", type=Path, metavar="FILE", help="the folo-ffi shared library (default: in --bin-dir)")
    parser.add_argument("--cli", type=Path, metavar="FILE", help="the folo program (default: in --bin-dir)")
    parser.add_argument("--no-cli", action="store_true", help="leave the folo program out")
    parser.add_argument("--out", type=Path, default=Path("dist"), metavar="DIR", help="output folder (default: dist)")
    parser.add_argument("--verify", nargs="?", const=True, metavar="WHEEL",
                        help="check the wheel just built, or WHEEL, and install it into a fresh venv")
    parser.add_argument("--no-install", action="store_true", help="--verify: only check the archive, e.g. for another OS")
    parser.add_argument("--boxes", type=Path, metavar="DIR",
                        help="--verify: also predict, with what crates/folo-wasm/tests/native_model.mjs wrote to DIR")
    args = parser.parse_args(argv)
    building = args.platform is not None
    if building == isinstance(args.verify, str):
        parser.error("pass --platform to build a wheel, or --verify WHEEL to check one")
    if building and not (args.lib or args.bin_dir):
        parser.error("--platform needs --bin-dir or --lib")
    if building and not (args.cli or args.bin_dir or args.no_cli):
        parser.error("pass --cli, --bin-dir or --no-cli")
    if args.boxes and (args.no_install or not args.verify):
        parser.error("--boxes predicts with the installed wheel: pass --verify, without --no-install")
    try:
        if building:
            platform = parse_platform(args.platform)
            library = args.lib or args.bin_dir / platform.library
            program = None if args.no_cli else args.cli or args.bin_dir / platform.program
            wheel = build_wheel(platform, library, program, args.out)
        else:
            wheel = Path(args.verify)
        report = check_archive(wheel)
        if args.verify and not args.no_install:
            report = check_install(wheel, report, args.boxes and args.boxes.resolve())  # It runs in another folder.
    except (WheelError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"build_wheel.py: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
