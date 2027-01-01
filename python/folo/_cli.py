"""Runs the ``folo`` command-line program with ``--json`` and reads its records while it works."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from collections import deque
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Generator, Iterator, List, Mapping, NoReturn, Optional, Sequence, Tuple, cast

from ._ffi import PathLike, _candidate_paths, _platform_lib_name
from .errors import FoloCliError, FoloCliNotFoundError, _invalid_config

Record = Dict[str, Any]
EventHook = Callable[[Record], Any]

# How long a command that is asked to stop may take to finish its batch and write its files, and then to die.
_STOP_GRACE_S, _KILL_GRACE_S = 60.0, 5.0
_STDERR_LINES = 40
# Ctrl+C in a terminal goes to every program of its group. In a group of its own the command only gets the interrupt that
# `_stop` sends, which may not come twice: the second one makes `folo` abort. Windows has no other way to send one at all.
_OWN_GROUP: Dict[str, Any] = (
    {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)} if sys.platform == "win32" else {"start_new_session": True}
)
_INTERRUPT: int = getattr(signal, "CTRL_BREAK_EVENT", signal.SIGINT)


def _exe_name() -> str:
    return "folo.exe" if sys.platform == "win32" else "folo"


def find_cli(cli: Optional[PathLike] = None, lib: Optional[PathLike] = None) -> str:
    """Locates the ``folo`` program: ``cli``, ``FOLO_CLI``, the one built with the library that ``lib`` or ``FOLO_LIB`` names,
    the package's ``_bin/``, a checkout's ``target/``, then ``PATH``."""
    exe = _exe_name()
    explicit = os.fspath(cli) if cli is not None else os.environ.get("FOLO_CLI", "").strip()
    if cli is not None or explicit:
        if not Path(explicit).is_file():
            source = "cli" if cli is not None else "FOLO_CLI"
            raise FoloCliNotFoundError(f"{source} points to a missing folo program: {explicit}")
        return str(Path(explicit).resolve())
    # Only absolute PATH entries: a relative one would run whatever the current folder holds.
    on_path = [Path(d) / exe for d in os.environ.get("PATH", "").split(os.pathsep) if os.path.isabs(d)]
    same_build: List[Path] = []
    if library := (os.fspath(lib) if lib is not None else os.environ.get("FOLO_LIB", "").strip()):
        named = Path(library)
        # As it is loaded: a link leads to its build, also one inside a folder.
        folder = (named / _platform_lib_name() if named.is_dir() else named).resolve().parent
        # Cargo puts both in one folder, and a copy of the library in `deps`. A package has a folder for each.
        same_build = [{"deps": folder.parent, "_libs": folder.parent / "_bin"}.get(folder.name, folder) / exe]
    for candidate in (*same_build, Path(__file__).resolve().parent / "_bin" / exe, *_candidate_paths(exe), *on_path):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.resolve())
    raise FoloCliNotFoundError(
        "this needs the `folo` command-line program, and none was found. Build it with "
        "`cargo build --release -p folo-cli`, or set FOLO_CLI=/path/to/folo"
    )


class ProgramOf(os.PathLike[str]):
    """The ``folo`` program that fits ``lib``. It is looked up, and may be missing, only where a program is run."""

    def __init__(self, lib: PathLike) -> None:
        self.lib = lib

    def __fspath__(self) -> str:
        return find_cli(lib=self.lib)


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return os.fsdecode(value) if isinstance(value, (str, bytes, os.PathLike)) else str(value)


@lru_cache(maxsize=16)
def _switches(cli: str, command: str) -> Dict[str, bool]:
    """Every option name of ``folo <command>``, and whether it is a switch that takes no value."""
    args = run_cli([command], cli=cli, prefix=("describe",))[-1].get("args") or ()
    return {str(a.get("long") or "").lstrip("-").replace("-", "_"): a.get("type") == "boolean" for a in args}


def build_flags(command: str, options: Mapping[str, Any], *, cli: str) -> List[str]:
    """Python keyword options as flags of ``folo <command>``: ``cos_lr=True`` is ``--cos-lr``, ``None`` is left out.

    ``False`` leaves a switch off. For an option that takes a value it is an error, because leaving the option out
    would silently use its default (``mosaic=False`` would train with mosaic).
    """
    flags: List[str] = []
    for name, value in options.items():
        if value is None:
            continue
        flag = "--" + name.replace("_", "-")
        if value is False:
            if (switch := _switches(cli, command).get(name)) is not True:
                why = "is not an option" if switch is None else "takes a value, not False"
                raise _invalid_config(f"`{name}` {why} of `folo {command}` (see `folo {command} --help`)")
        elif value is True:
            flags.append(flag)
        elif isinstance(value, Mapping):
            flags.extend(f"{flag}={key}={_setting(item)}" for key, item in value.items())
        elif isinstance(value, (list, tuple)):
            flags.append(f"{flag}={','.join(map(_text, value))}")
        else:
            flags.append(f"{flag}={_text(value)}")
    return flags


def _setting(value: Any) -> str:
    """A ``--set KEY=VALUE`` value: JSON, except that a plain string stays as it is."""
    if isinstance(value, (str, os.PathLike)):
        return _text(value)
    try:
        return json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise _invalid_config(f"override value {value!r} is not JSON: {exc}") from exc


def _drain(stream: Any, tail: Deque[str], echo: bool) -> None:
    with stream:
        for line in stream:
            tail.append(line.rstrip("\n"))
            if echo:
                sys.stderr.write(line)
                sys.stderr.flush()


def _stop(process: "subprocess.Popen[str]") -> None:
    """Ends a command early. It gets the chance to finish its batch, so a training run keeps its checkpoints."""
    # It still writes records while it finishes, and must neither wait for a reader nor find the pipe closed.
    threading.Thread(target=_drain, args=(process.stdout, deque(maxlen=1), False), daemon=True).start()
    try:
        for end, grace in (
            (lambda: process.send_signal(_INTERRUPT), _STOP_GRACE_S), (process.terminate, _KILL_GRACE_S), (process.kill, _KILL_GRACE_S),
        ):
            try:
                end()
                process.wait(grace)
                return
            except (OSError, subprocess.TimeoutExpired):  # OSError: a Windows program without a console.
                continue
    except BaseException:  # Ctrl+C again: the caller does not want to wait.
        process.kill()
        raise


def stream_cli(
    args: Sequence[str], *, cli: Optional[PathLike] = None, verbose: bool = False, prefix: Tuple[str, ...] = (),
) -> Iterator[Record]:
    """Runs ``folo ARGS --json`` and yields each record as it arrives. Closing the iterator early stops the command."""
    command = [find_cli(cli), *prefix, *args, "--json"]
    failure: Optional[Record] = None
    tail: Deque[str] = deque(maxlen=_STDERR_LINES)
    try:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            encoding="utf-8", errors="replace", **_OWN_GROUP,
        )
    except OSError as exc:
        raise FoloCliNotFoundError(f"cannot run {command[0]}: {exc}") from exc
    assert process.stdout is not None and process.stderr is not None
    reader = threading.Thread(target=_drain, args=(process.stderr, tail, verbose), daemon=True)
    reader.start()
    try:
        for line in process.stdout:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            if isinstance(record.get("error"), dict) and "event" not in record:
                failure = record["error"]
                continue
            yield record
        process.stdout.close()
        code = process.wait()
    except BaseException:
        _stop(process)
        raise
    finally:
        reader.join(1.0)  # The reader closes stderr. It can only outlive the command through a process that one left behind.
    if code != 0 or failure is not None:
        _raise_failure(command, code, failure, tail)


def run_cli(
    args: Sequence[str], *, cli: Optional[PathLike] = None, on_event: Optional[EventHook] = None,
    verbose: bool = False, keep: Callable[[Record], bool] = lambda record: True, prefix: Tuple[str, ...] = (),
) -> List[Record]:
    """Runs ``folo ARGS --json``, calls ``on_event`` with each record as it arrives, and returns those ``keep`` wants.

    An exception from ``on_event``, or Ctrl+C, stops the command and then propagates.
    """
    records: List[Record] = []
    with closing(cast(Generator[Record, None, None], stream_cli(args, cli=cli, verbose=verbose, prefix=prefix))) as stream:
        for record in stream:
            if keep(record):
                records.append(record)
            if on_event is not None:
                on_event(record)
    return records


def _raise_failure(command: Sequence[str], code: int, failure: Optional[Record], tail: Deque[str]) -> NoReturn:
    if failure is not None:
        message, name = str(failure.get("message") or "the command failed"), failure.get("code")
        raise FoloCliError(message, code=str(name) if name else None, hint=failure.get("hint"), exit_code=code)
    # A "note:" is advice from the start of a command, not the reason why it ended.
    detail = "\n".join(line for line in tail if line.strip() and not line.startswith("note: "))[-2000:]
    how = f"was ended by signal {-code}" if code < 0 else f"failed with exit code {code}"
    raise FoloCliError(f"`folo {command[1]}` {how}" + (f":\n{detail}" if detail else ""), exit_code=code)
