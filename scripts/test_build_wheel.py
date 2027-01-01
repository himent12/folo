"""The wheel packager on synthetic binaries: no Rust build, no network and no installed package needed."""

import base64
import contextlib
import email.parser
import hashlib
import io
import itertools
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_wheel as bw  # noqa: E402

LINUX, WINDOWS, MACOS = "manylinux_2_28_x86_64", "win_amd64", "macosx_11_0_arm64"


def elf(versions=("GLIBC_2.2.5", "GLIBC_2.17"), needed=("libc.so.6", "libgcc_s.so.1"), machine=0x3E):
    """An ELF file with only the three sections the packager reads: strings, .dynamic and .gnu.version_r."""
    strings, at = b"\0", {}
    for text in (*needed, *versions):
        at[text], strings = len(strings), strings + text.encode() + b"\0"
    dynamic = b"".join(struct.pack("<qQ", 1, at[lib]) for lib in needed) + bytes(16)
    # Two libraries, so following vn_next is covered: the last one has every version but the first.
    verneed = b""
    for i, group in enumerate((versions[:1], versions[1:])):
        aux = b"".join(struct.pack("<I2H2I", 0, 0, 0, at[v], 16 if j + 1 < len(group) else 0)
                       for j, v in enumerate(group))
        verneed += struct.pack("<2H3I", 1, len(group), 1, 16, 0 if i else 16 + len(aux)) + aux
    offsets = [64, 64 + len(strings), 64 + len(strings) + len(dynamic)]
    table = offsets[2] + len(verneed)
    sections = [(0, 0, 0, 0), (3, offsets[0], len(strings), 0), (6, offsets[1], len(dynamic), 1),
                (0x6FFFFFFE, offsets[2], len(verneed), 1)]
    header = b"\x7fELF\x02\x01\x01".ljust(16, b"\0") + struct.pack("<2HI3QI6H", 3, machine, 1, 0, 0, table, 0, 64, 0,
                                                                  0, 64, len(sections), 1)
    body = b"".join(struct.pack("<2I4Q2I2Q", 0, kind, 0, 0, offset, size, link, 0, 0, 0)
                    for kind, offset, size, link in sections)
    return header + strings + dynamic + verneed + body


def pe(machine=0x8664, needed=("KERNEL32.dll", "api-ms-win-crt-heap-l1-1-0.dll")):
    """A Windows binary with one section, loaded at 0x1000 and stored right after the headers, that has the imports."""
    start, names = 20 * (len(needed) + 1), [lib.encode() + b"\0" for lib in needed]
    table = b"".join(struct.pack("<5I", 0, 0, 0, 0x1000 + start + sum(map(len, names[:i])), 0)
                     for i in range(len(names))) + bytes(20)
    body, optional = table + b"".join(names), struct.pack("<H106xI8xI116x", 0x20B, 16, 0x1000)
    raw = 0x40 + 24 + len(optional) + 40
    return (b"MZ".ljust(0x3C, b"\0") + struct.pack("<I", 0x40) + b"PE\0\0"
            + struct.pack("<2H12x2H", machine, 1, len(optional), 0) + optional
            + struct.pack("<8s4I16x", b".rdata", len(body), 0x1000, len(body), raw) + body)


def macho(minimum=(11, 0, 0), cpu=0x0100000C, legacy=False, system=1,
          needed=("/usr/lib/libSystem.B.dylib", "/System/Library/Frameworks/Metal.framework/Versions/A/Metal")):
    """A Mach-O file with its own name, the libraries (the last one linked weakly) and the oldest system."""
    version = minimum[0] << 16 | minimum[1] << 8 | minimum[2]
    commands = [struct.pack("<4I", 0x24, 16, version, 0) if legacy else struct.pack("<6I", 0x32, 24, system, version, 0, 0)]
    for i, lib in enumerate(("@rpath/libfolo_ffi.dylib", *needed)):
        kind = 0x0D if i == 0 else 0x80000018 if i == len(needed) else 0x0C
        name = lib.encode().ljust((len(lib) // 8 + 1) * 8, b"\0")
        commands.append(struct.pack("<6I", kind, 24 + len(name), 24, 0, 0, 0) + name)
    return struct.pack("<8I", 0xFEEDFACF, cpu, 0, 6, len(commands), sum(map(len, commands)), 0, 0) + b"".join(commands)


NATIVE = {LINUX: elf(), "manylinux_2_28_aarch64": elf(machine=0xB7), WINDOWS: pe(), MACOS: macho()}


class WheelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="folo-wheel-test-", dir=os.environ.get("FOLO_TEST_TMP") or None)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def write(self, name, data):
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def build(self, tag=LINUX, program=True, root=bw.ROOT, out="dist", binary=None):
        platform, data = bw.parse_platform(tag), binary or NATIVE[tag]
        library = self.write(f"in/{platform.library}", data)
        cli = self.write(f"in/{platform.program}", data) if program else None
        return bw.build_wheel(platform, library, cli, self.tmp / out, root)

    def rewrite(self, wheel, change):
        """The same wheel with `change(files)` applied to its {name: bytes}, modes and RECORD left alone."""
        with zipfile.ZipFile(wheel) as archive:
            entries, files = archive.infolist(), {name: archive.read(name) for name in archive.namelist()}
        modes = {entry.filename: entry.external_attr for entry in entries}
        change(files)
        with zipfile.ZipFile(wheel, "w") as archive:
            for name, data in files.items():
                entry = zipfile.ZipInfo(name)
                entry.external_attr = modes.get(name, 0o100644 << 16)
                archive.writestr(entry, data)
        return wheel


class BuildTest(WheelTest):
    def test_every_release_platform_gets_its_library_and_program(self):
        for tag, library, program in ((LINUX, "libfolo_ffi.so", "folo"), (WINDOWS, "folo_ffi.dll", "folo.exe"),
                                      ("manylinux_2_28_aarch64", "libfolo_ffi.so", "folo"),
                                      (MACOS, "libfolo_ffi.dylib", "folo")):
            with self.subTest(tag):
                wheel = self.build(tag)
                version = bw.check_archive(wheel)["version"]
                self.assertEqual(wheel.name, f"folo-{version}-py3-none-{tag}.whl")
                with zipfile.ZipFile(wheel) as archive:
                    modes = {e.filename: e.external_attr >> 16 for e in archive.infolist()}
                    self.assertEqual(archive.read(f"folo/_libs/{library}"), NATIVE[tag])
                    self.assertIn(f"Tag: py3-none-{tag}\n", archive.read(f"folo-{version}.dist-info/WHEEL").decode())
                self.assertEqual((modes[f"folo/_libs/{library}"], modes[f"folo/_bin/{program}"]), (0o100755,) * 2)
                self.assertEqual(modes["folo/__init__.py"], 0o100644)

    def test_the_library_goes_where_the_sdk_looks_first(self):
        source = (bw.ROOT / "python/folo/_ffi.py").read_text(encoding="utf-8")
        self.assertIn('candidates = [pkg_dir / "_libs" / lib_name', source)
        for tag in NATIVE:
            self.assertIn(f'"{bw.parse_platform(tag).library}"', source)

    def test_record_has_the_hash_and_size_of_every_file(self):
        with zipfile.ZipFile(self.build()) as archive:
            names = archive.namelist()
            record = next(n for n in names if n.endswith(".dist-info/RECORD"))
            rows = [line.rsplit(",", 2) for line in archive.read(record).decode().splitlines()]
            self.assertEqual([row[0] for row in rows], names)
            self.assertEqual(rows[-1], [record, "", ""])
            for name, digest, size in rows[:-1]:
                data = archive.read(name)
                want = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                self.assertEqual((digest, size), (f"sha256={want}", str(len(data))), name)

    def test_the_same_inputs_give_the_same_bytes(self):
        with mock.patch.dict(os.environ, {"SOURCE_DATE_EPOCH": "1700000000"}):
            first, second = self.build(out="a").read_bytes(), self.build(out="b").read_bytes()
        self.assertEqual(first, second)
        self.assertEqual(sorted(p.name for p in (self.tmp / "a").iterdir()), [next((self.tmp / "b").iterdir()).name])

    def test_metadata_and_licenses_come_from_the_repository(self):
        with zipfile.ZipFile(self.build()) as archive:
            info = next(n for n in archive.namelist() if n.endswith("/METADATA")).split("/")[0]
            meta = email.parser.Parser().parsestr(archive.read(f"{info}/METADATA").decode())
            notice = archive.read(f"{info}/licenses/NOTICE-IJG.md")
            self.assertEqual(archive.read(f"{info}/entry_points.txt"), b"[console_scripts]\nfolo = folo._bin:main\n")
        self.assertEqual((meta["Name"], meta["Requires-Python"], meta["License"]),
                         ("folo", ">=3.9", "MIT OR Apache-2.0"))
        self.assertEqual(meta.get_all("License-File"), ["LICENSE-MIT", "LICENSE-APACHE", "NOTICE-IJG.md"])
        self.assertIn('numpy>=1.21 ; extra == "numpy"', meta.get_all("Requires-Dist"))
        self.assertIn("# FOLO Python SDK", meta.get_payload())
        self.assertEqual(notice, (bw.ROOT / "crates/folo-bench/NOTICE.md").read_bytes())

    def test_only_package_files_are_packed(self):
        root = self.tmp / "repo"
        toml = b'[project]\nname = "folo"\nversion = "1.2.0-rc.3"\n[project.scripts]\nfolo = "folo.x:main"\n'
        for name, data in {"python/pyproject.toml": toml, "python/folo/__init__.py": b"", "python/tests/__init__.py": b"",
                           "python/folo/x.py": b"",
                           "python/folo/_templates/app.cpp": b"int main;", "python/folo/_libs/libfolo_ffi.so": b"stale",
                           "python/folo/old.dll": b"stale", "python/folo/__pycache__/a.pyc": b"", "LICENSE-MIT": b"",
                           "LICENSE-APACHE": b"", "crates/folo-bench/NOTICE.md": b""}.items():
            self.write(f"repo/{name}", data)
        wheel = self.build(program=False, root=root)
        self.assertEqual(wheel.name, f"folo-1.2.0rc3-py3-none-{LINUX}.whl")
        with zipfile.ZipFile(wheel) as archive:
            self.assertEqual([n for n in archive.namelist() if n.startswith(("folo/", "tests"))],
                             ["folo/__init__.py", "folo/_templates/app.cpp", "folo/x.py", "folo/_libs/libfolo_ffi.so"])
            self.assertEqual(archive.read("folo/_libs/libfolo_ffi.so"), NATIVE[LINUX])
            # The project's own `folo` command wins over the launcher.
            self.assertIn(b"folo = folo.x:main", archive.read("folo-1.2.0rc3.dist-info/entry_points.txt"))
        self.assertFalse(bw.check_archive(wheel)["program"])

    def test_versions_and_requirements(self):
        for cargo, python in (("0.1.0", "0.1.0"), ("1.2.3-rc.1", "1.2.3rc1"), ("1.0.0-beta.2", "1.0.0b2"),
                              ("0.2.0-dev", "0.2.0.dev0")):
            self.assertEqual(bw.wheel_version(cargo), python)
        for bad in ("1.0.0-nightly", "1.0.0+cpu", "", "1.0.0-dev.1", "1.0.0.dev", "1.0.0-rc.1-dev"):
            self.assertRaises(bw.WheelError, bw.wheel_version, bad)
        self.assertEqual(bw._requirement("a>1; python_version<'3.10' or x", "all"),
                         "a>1 ; (python_version<'3.10' or x) and extra == \"all\"")


class PlatformTest(WheelTest):
    def refused(self, tag, data, reason):
        with self.assertRaisesRegex(bw.WheelError, reason):
            bw.check_binary("x", data, bw.parse_platform(tag))

    def test_a_tag_must_not_promise_more_than_the_binary_keeps(self):
        self.refused(LINUX, elf(("GLIBC_2.4", "GLIBC_2.35", "GLIBC_2.9")), r"needs glibc 2\.35, newer than the 2\.28")
        bw.check_binary("x", elf(("GLIBC_2.4", "GLIBC_2.35")), bw.parse_platform("manylinux_2_35_x86_64"))
        self.refused(LINUX, elf(needed=("libc.so.6", "libssl.so.3")), r"links libssl\.so\.3")
        self.refused(LINUX, elf(("GLIBC_2.4", "GLIBC_2.17", "GLIBC_ABI_DT_RELR")), r"needs glibc 2\.36")
        self.refused(WINDOWS, pe(needed=("KERNEL32.dll", "VCRUNTIME140.dll")), r"links VCRUNTIME140\.dll.*crt-static")
        bw.check_binary("x", pe(needed=("dwrite.dll", "imm32.dll", "uiautomationcore.dll")), bw.parse_platform(WINDOWS))
        self.refused(WINDOWS, pe(needed=("libstdc++-6.dll", "ucrtbased.dll")), r"libstdc\+\+-6\.dll, ucrtbased\.dll.*have$")
        self.refused(MACOS, macho((14, 2, 0)), r"needs macOS 14\.2, newer than the 11\.0")
        self.refused(MACOS, macho((12, 0, 0), legacy=True), r"needs macOS 12\.0")
        self.refused(MACOS, macho((11, 0, 1)), r"needs macOS 11\.0\.1, newer than the 11\.0")
        self.refused(MACOS, macho(system=2), "another Apple system")
        for lib in ("/opt/homebrew/lib/libzstd.1.dylib", "/usr/local/lib/libz.dylib", "@rpath/libx.dylib"):
            for needed in ((lib, "/usr/lib/libSystem.B.dylib"), ("/usr/lib/libSystem.B.dylib", lib)):  # also linked weakly
                self.refused(MACOS, macho(needed=needed), f"links {lib}, which a clean machine may not have")
        self.refused(LINUX, elf(machine=0xB7), "is a linux arm64 binary")
        self.refused(WINDOWS, pe(0xAA64), "is a windows arm64 binary")
        self.refused(WINDOWS, elf(), "is a linux x86_64 binary")

    def test_damaged_and_unknown_files_are_refused(self):
        for data in (b"", b"#!/bin/sh\n", b"MZ", elf()[:70], macho()[:40], pe()[:-60]):
            self.refused(LINUX, data, "not an ELF|damaged")
        for tag in ("linux_x86_64", "win32", "any", "manylinux_2_28_riscv64"):
            self.assertRaises(bw.WheelError, bw.parse_platform, tag)

    def test_unusual_headers_are_read_as_what_they_say(self):
        windows = pe(needed=("VCRUNTIME140.dll",))
        few = windows[:0x40 + 24 + 108] + struct.pack("<I", 1) + windows[0x40 + 24 + 112:]
        self.assertEqual(bw.read_binary(few).needed, [])  # one data directory, so no import table
        # A section larger in memory than in the file: the rest is zeros, not whatever follows in the file.
        size = 0x40 + 24 + 240 + 16
        unbacked = windows[:size] + struct.pack("<I", 8) + windows[size + 4:]
        self.refused(WINDOWS, unbacked, "damaged")
        stuck = macho()[:32] + bytes(8) + macho()[40:]
        self.refused(MACOS, stuck, "a load command without a size")

    def test_no_wheel_is_left_behind_when_a_binary_is_refused(self):
        with self.assertRaises(bw.WheelError):
            self.build(binary=pe())
        self.assertFalse((self.tmp / "dist").exists())


class VerifyTest(WheelTest):
    def test_a_changed_wheel_is_refused(self):
        def edit(name, data):
            return lambda files: files.__setitem__(name, data)

        for change, reason in ((edit("folo/errors.py", b"x"), "another hash or size for folo/errors.py"),
                               (edit("folo/extra.py", b""), "disagree about folo/extra.py"),
                               (lambda files: files.pop("folo/_libs/libfolo_ffi.so"), "has no folo/_libs/libfolo_ffi.so")):
            with self.subTest(reason), self.assertRaisesRegex(bw.WheelError, reason):
                bw.check_archive(self.rewrite(self.build(), change))
        with zipfile.ZipFile(self.build()) as archive:
            info = next(n for n in archive.namelist() if n.endswith("/RECORD"))
            record = archive.read(info)
        with self.assertRaisesRegex(bw.WheelError, "RECORD lists a file twice"):
            bw.check_archive(self.rewrite(self.build(), edit(info, record.splitlines(True)[0] + record)))
        renamed = self.build().rename(self.tmp / f"folo-9.9.9-py3-none-{LINUX}.whl")
        with self.assertRaisesRegex(bw.WheelError, "has no folo-9.9.9.dist-info/METADATA"):
            bw.check_archive(renamed)

    def test_the_folo_command_must_have_what_it_runs(self):
        launcher, program = "folo/_bin/__init__.py", "folo/_bin/folo"
        ours = "[console_scripts]\nfolo = folo._bin:main\n"
        for points, names, reason in ((ours, [launcher, program], None), ("", [], None),
                                      ("[console_scripts]\nfolo = folo.cli:main\n", ["folo/cli.py"], None),
                                      ("", [launcher, program], "no `folo` command"),
                                      ("[other]\nfolo = folo._bin:main\n", [launcher, program], "no `folo` command"),
                                      (ours, [program], "runs folo._bin, which"), (ours, [launcher], f"runs {program}, which"),
                                      ("folo = folo._bin:main\n", [launcher, program], "cannot be read")):
            with self.subTest(points=points, names=names):
                files = dict.fromkeys(names, b"")
                if reason:
                    self.assertRaisesRegex(bw.WheelError, reason, bw.check_command, points, files, program)
                else:
                    bw.check_command(points, files, program)

    def test_a_temp_dir_behind_a_link_does_not_hide_the_library(self):
        # The SDK reports the library's real path; macOS's temp dir is a link, and CI's on Windows is a short name.
        self.write("real/folo/__init__.py", b"from types import SimpleNamespace as N\n__version__ = '0.1.0'\n"
                                            b"library_version = lambda: '0.1.0'\ndevices = lambda: N(devices=[])\n")
        self.write("real/folo/_ffi.py", b"from pathlib import Path\nfrom types import SimpleNamespace as N\n"
                                        b"get_lib = lambda: N(path=str(Path(__file__).resolve().parent / '_libs' / 'x'))\n")
        self.write("real/folo/_libs/x", b"")
        link = self.tmp / "link"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(self.tmp / "real"), str(link))
        else:
            link.symlink_to(self.tmp / "real", target_is_directory=True)
        code = f"import sys; sys.path.insert(0, {str(link)!r})\n{bw.SMOKE}"
        smoke = json.loads(subprocess.run([sys.executable, "-I", "-c", code], stdout=subprocess.PIPE, check=True).stdout)
        self.assertIn(Path(smoke["package"]), Path(smoke["lib"]).parents)

    def test_the_installed_wheel_must_use_its_own_library(self):
        package = os.path.join(os.sep, "venv", "folo")
        good = {"lib": os.path.join(package, "_libs", "x"), "package": package, "python": "0.1.0", "library": "0.1.0",
                "devices": ["cpu"]}
        report = {"version": "0.1.0", "program": True, "command": True}
        for change, folo, reason in (({}, "folo 0.1.0 (abc)", None), ({"lib": "/elsewhere/x"}, "", "not the library"),
                                     ({"devices": []}, "", "no CPU"), ({"library": "0.2.0"}, "", "library says 0.2.0"),
                                     ({}, "folo 0.2.0", "`folo --version` says")):
            answers = ["", "", json.dumps({**good, **change}), folo, '{"web_source": "embedded"}']
            with self.subTest(reason), mock.patch.object(bw, "_run", side_effect=answers) as run:
                if reason:
                    self.assertRaisesRegex(bw.WheelError, reason, bw.check_install, Path("w.whl"), dict(report))
                else:
                    with mock.patch.dict(os.environ, {"FOLO_LIB": "/elsewhere", "PYTHONPATH": "python"}):
                        checked = bw.check_install(Path("w.whl"), dict(report))
                    self.assertEqual((checked["folo"], checked["studio"]), (folo, True))
                    env = run.call_args.args[2]
                    self.assertFalse({"FOLO_LIB", "PYTHONPATH", "CARGO_TARGET_DIR"} & set(env))

    def launch(self, program, setup=""):
        """Starts the launcher, with Python code as its program: on Linux and macOS the program replaces the launcher."""
        code = (f"import os, subprocess, sys, build_wheel\nns = {{'__file__': 'x'}}\nexec(build_wheel.LAUNCHER, ns)\n"
                f"ns['PROGRAM'] = sys.executable\nsys.argv = ['folo', '-c', {program!r}, '7']\n{setup}\nsys.exit(ns['main']())")
        return subprocess.Popen([sys.executable, "-c", code], cwd=Path(bw.__file__).parent, stdout=subprocess.PIPE)

    def test_the_folo_command_passes_arguments_and_the_exit_code(self):
        cases = [("import sys; sys.exit(int(sys.argv[1]))", 7)]
        if os.name == "nt":
            cases.append(("import ctypes; ctypes.windll.kernel32.ExitProcess(0xC0000005)", 0xC0000005))
        for program, code in cases:
            with self.subTest(code), self.launch(program) as folo:
                self.assertEqual(folo.wait(timeout=20), code)

    def test_killing_the_folo_command_ends_the_program(self):
        with self.launch("import time; print('up', flush=True); time.sleep(30)") as folo:
            self.assertEqual(folo.stdout.readline().strip(), b"up")
            folo.kill()
            folo.communicate(timeout=20)  # the pipe closes when the program is gone too

    @unittest.skipUnless(os.name == "nt", "the program replaces the launcher")
    def test_a_kill_right_after_the_start_ends_the_program_too(self):
        setup = ("start = subprocess.Popen\ndef start_and_die(command):\n    start(command)\n    os.kill(os.getpid(), 9)\n"
                 "subprocess.Popen = start_and_die")
        with self.launch("import time; time.sleep(30)", setup) as folo:
            folo.communicate(timeout=20)
            self.assertEqual(folo.returncode, 9)

    def test_what_the_program_starts_outlives_the_folo_command(self):
        late = "import time; time.sleep(0.3); print('late')"
        with self.launch(f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {late!r}])") as folo:
            self.assertEqual(folo.communicate(timeout=20)[0].strip(), b"late")


class BoxesTest(WheelTest):
    """`--boxes`: the installed wheel has to find the recorded boxes, and a check without boxes is no check."""

    WANT = [{"class": 1, "name": "c1", "score": 0.8, "x1": 10.0, "y1": 20.0, "x2": 30.0, "y2": 40.0},
            {"class": 1, "name": "c1", "score": 0.6, "x1": 11.0, "y1": 20.0, "x2": 31.0, "y2": 40.0},
            {"class": 2, "name": "c2", "score": 0.5, "x1": 0.0, "y1": 0.0, "x2": 50.0, "y2": 60.0}]

    def found(self, **change):
        """The recorded boxes, the first one with `change`."""
        return [{**self.WANT[0], **change}, *self.WANT[1:]]

    def test_rounding_passes_and_is_reported(self):
        score, px = bw.compare_boxes("run", self.WANT, self.found(score=0.80005, x2=30.04))
        self.assertAlmostEqual(score, 0.00005)
        self.assertAlmostEqual(px, 0.04)

    def test_other_boxes_fail(self):
        for reason, found in (("moved", self.found(y1=20.06)), ("score", self.found(score=0.8002)),
                              ("class", self.found(**{"class": 2})), ("name", self.found(name="c2")),
                              ("missing", self.WANT[1:]), ("one too many", [*self.WANT, self.WANT[2]]),
                              ("one twice, one missing", [self.WANT[0], self.WANT[1], self.WANT[1]]), ("none", []),
                              ("lowest score first", self.WANT[::-1])):
            with self.subTest(reason):
                self.assertRaisesRegex(bw.WheelError, "run: the wheel", bw.compare_boxes, "run", self.WANT, found)

    def test_every_value_has_to_be_finite(self):
        # Each place on its own: max(0.0, nan) is 0.0, and max(nan, 0.0) is nan.
        for i, key in itertools.product(range(3), ("score", "x1", "y1", "x2", "y2")):
            for value in (float("nan"), float("inf"), float("-inf")):
                found = [dict(box) for box in self.WANT]
                found[i][key] = value
                with self.subTest(box=i, key=key, value=value):
                    self.assertRaisesRegex(bw.WheelError, "not finite", bw.compare_boxes, "run", self.WANT, found)

    def test_nothing_to_compare_fails(self):
        runs = [{"name": "a", "rect": True, "boxes": self.WANT}, {"name": "b", "rect": False, "boxes": []}]
        empty = self.write("empty/x", b"").parent
        for name, text in (("no runs", '{"runs": []}'), ("a run without boxes", json.dumps({"runs": runs})),
                           ("other content", "[]"), ("damaged", "{")):
            self.write(f"{name}/boxes.json", text.encode())
        others = (self.tmp / name for name in ("missing", "no runs", "a run without boxes", "other content", "damaged"))
        for folder in (empty, *others):
            with self.subTest(folder.name):
                self.assertRaisesRegex(bw.WheelError, "recorded boxes", bw.recorded_boxes, folder)


class CommandTest(WheelTest):
    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = bw.main([str(a) for a in args])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_build_then_verify(self):
        for name in ("libfolo_ffi.so", "folo"):
            self.write(f"release/{name}", NATIVE[LINUX])
        code, out, _ = self.run_main("--platform", LINUX, "--bin-dir", self.tmp / "release", "--out", self.tmp / "o")
        report = json.loads(out)
        self.assertEqual((code, report["platform"], report["program"]), (0, LINUX, True))
        wheel = self.tmp / "o" / report["wheel"]
        self.assertEqual(json.loads(self.run_main("--verify", wheel, "--no-install")[1]), report)

    def test_boxes_are_part_of_the_check(self):
        wheel, want = self.build(), BoxesTest.WANT
        version, package = wheel.name.split("-")[1].replace(".dev0", "-dev"), os.path.join(os.sep, "venv", "folo")
        smoke = {"lib": os.path.join(package, "x"), "package": package, "python": version, "library": version,
                 "devices": ["cpu"]}
        recorded = {"runs": [{"name": "a", "rect": True, "boxes": want}]}
        folder = self.write("files/boxes.json", json.dumps(recorded).encode()).parent
        # The install check runs in a folder of its own, so a path from here has to become an absolute one.
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir(self.tmp)
        for found, reason in (([want], None), ([want[1:]], "2 boxes instead of 3"), ([], "predicted 0 times"),
                              ([want, want], "predicted 2 times")):
            answers = ["", "", json.dumps(smoke), f"folo {version}", '{"web_source": "embedded"}', json.dumps(found)]
            with self.subTest(reason), mock.patch.object(bw, "_run", side_effect=answers) as run:
                got, out, err = self.run_main("--verify", wheel, "--boxes", "files")
                self.assertEqual(got, 1 if reason else 0, err)
                self.assertEqual(run.call_args.args[0][-1], str(folder.resolve()))
                if reason:
                    self.assertIn(reason, err)
                else:
                    self.assertEqual(json.loads(out)["prediction"]["boxes"], 3)

    def test_mistakes_say_what_to_do(self):
        code, _, err = self.run_main("--platform", LINUX, "--bin-dir", self.tmp)
        self.assertEqual(code, 1)
        self.assertIn("cargo build --release -p folo-ffi -p folo-cli", err)
        for args in ((), ("--platform", LINUX), ("--platform", LINUX, "--lib", "x"), ("--platform", LINUX, "--verify", "w"),
                     ("--verify", "w", "--no-install", "--boxes", "b"),
                     ("--platform", LINUX, "--bin-dir", "x", "--boxes", "b")):
            self.assertEqual(self.run_main(*args)[0], 2, args)


if __name__ == "__main__":
    unittest.main()
