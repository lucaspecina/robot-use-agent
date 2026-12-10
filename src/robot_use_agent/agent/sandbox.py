"""Where the model's code runs.

The model writes Python one cell at a time, like a notebook. Each cell runs in
the same namespace, so a variable defined in cell 3 is still there in cell 7.
The cell's printed output (and nothing else) goes back to the model.

This is a *soft* sandbox: it keeps the model honest (a fixed set of imports, no
files, no shell), it is not a security boundary. The real isolation is that the
simulator lives in another process: the `robo` object here only talks to it
through the benchmark's protocol, so there is no handle to cheat with.
"""

from __future__ import annotations

import builtins
import functools
import io
import linecache
import math
import time
import traceback
from dataclasses import dataclass

import numpy as np

#: Modules a cell may import. Pure computation only: no os, sys, subprocess, socket...
ALLOWED_MODULES = frozenset({
    "math", "cmath", "numpy", "time", "json", "re", "random", "itertools",
    "functools", "collections", "statistics", "dataclasses", "typing", "copy",
    "heapq", "bisect", "string", "textwrap", "enum", "fractions", "decimal",
    "operator",
})

#: Builtins removed from the cell's namespace.
BLOCKED_BUILTINS = frozenset({
    "open", "input", "exit", "quit", "breakpoint", "help", "compile",
    "exec", "eval", "globals", "locals", "vars", "memoryview", "__loader__",
})

CELL_FILENAME = "<cell>"


class FinishRequested(Exception):
    """Raised inside a cell when the code itself decides the episode is over."""


@dataclass
class CellResult:
    output: str          # what the cell printed (truncated), plus the error if any
    error: str | None    # the exception's short form, or None
    seconds: float


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if level != 0 or root not in ALLOWED_MODULES:
        raise ImportError(
            f"import of {name!r} is not allowed here; allowed: {', '.join(sorted(ALLOWED_MODULES))}"
        )
    return builtins.__import__(name, globals, locals, fromlist, level)


def _print_to(buffer, *args, sep=" ", end="\n", file=None, flush=False):
    builtins.print(*args, sep=sep, end=end, file=buffer)


def _safe_builtins() -> dict:
    safe = {k: v for k, v in vars(builtins).items() if k not in BLOCKED_BUILTINS}
    safe["__import__"] = _guarded_import
    return safe


def _truncate(text: str, limit: int) -> str:
    """Keep the head and the tail: the end of a long log is usually where the answer is."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    skipped = len(text) - limit
    return f"{text[:head]}\n... [{skipped} characters cut] ...\n{text[-tail:]}"


def _cell_traceback(exc: BaseException) -> str:
    """The traceback restricted to the cell's own lines: library internals are noise to the model."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == CELL_FILENAME]
    lines = [f"  line {f.lineno}: {f.line}" for f in frames]
    head = "Traceback (cell lines only):\n" + "\n".join(lines) + "\n" if lines else ""
    return head + f"{type(exc).__name__}: {exc}"


class Sandbox:
    def __init__(self, robo, max_output_chars: int = 6000):
        self.max_output_chars = max_output_chars
        self.namespace: dict = {
            "__builtins__": _safe_builtins(),
            "__name__": "__cell__",
            "robo": robo,
            "np": np,
            "math": math,
            "time": time,
        }
        self.cells_run = 0

    def run(self, code: str) -> CellResult:
        self.cells_run += 1
        buffer = io.StringIO()
        error = None
        start = time.monotonic()
        try:
            compiled = builtins.compile(code, CELL_FILENAME, "exec")
            # the source lines are needed for tracebacks to show the cell's code
            linecache.cache[CELL_FILENAME] = (len(code), None, code.splitlines(True), CELL_FILENAME)
            # print() writes to this cell's buffer. Not redirect_stdout: that swaps sys.stdout
            # for the whole process, and the policy server's own threads print logs meanwhile.
            self.namespace["__builtins__"]["print"] = functools.partial(_print_to, buffer)
            builtins.exec(compiled, self.namespace)
        except FinishRequested:
            raise
        except SyntaxError as exc:
            error = f"SyntaxError: {exc.msg} (line {exc.lineno})"
            buffer.write(error + "\n")
        except Exception as exc:  # the model's bug, reported back to it
            error = f"{type(exc).__name__}: {exc}"
            buffer.write(_cell_traceback(exc) + "\n")
        seconds = time.monotonic() - start
        output = _truncate(buffer.getvalue(), self.max_output_chars)
        if not output.strip():
            output = "(the cell printed nothing)"
        return CellResult(output=output, error=error, seconds=seconds)
