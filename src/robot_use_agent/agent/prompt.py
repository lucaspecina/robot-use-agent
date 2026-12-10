"""What the model reads at the start of an episode.

Four parts, in this order (the same structure as PyRUA-Lean):

1. the contract: how the code is run and how the episode is judged,
2. the API reference of `robo`, generated from the robot class's docstrings,
3. the knowledge text: frames, units, how the primitives behave (same for every task),
4. the task card: the instruction and the robot's starting state.

Why generate the API reference instead of writing it by hand: a hand-written
reference drifts from the code (a renamed argument, a new field) and the model
then calls things that don't exist. Generating it from the class makes the
docstrings the single source of truth. Rule that follows: anything the model
must not see starts with `_`.
"""

from __future__ import annotations

import dataclasses
import inspect
import textwrap
from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"

CONTRACT = """\
# How you control the robot

You control {robot_description} through ONE tool, `python(code)`. Each call runs
your code in a persistent Python session (like a notebook): `robo` (the robot),
`np`, `math` and `time` are predefined, and every variable, function or import you
create stays available in later calls.

The tool returns exactly what your code printed, plus the error if it raised.
Nothing else is added: print what you want to know (for example
`print(robo.state())` or the result of a motion call).

Images are NOT attached automatically: call `robo.show(camera)` to see a current
camera view before your next turn. Prefer cells that carry out several steps with
in-code checks (locate, gripper opening, Move.reached) and look only when a
decision depends on the picture.

The session is sandboxed: you may import `numpy`, `math`, `time`, `json`, `re` and
other pure-computation modules, but not `os`, `sys`, `subprocess` or networking,
and there is no file access.

# How the episode is scored

- Success is judged by the benchmark from the final scene, after the episode has
  ended. Nothing reports it while you work, so judge progress from the images and
  the robot state.
- The number of `python` calls is limited, and the episode also ends after the
  native action budget in the task card is spent. At either limit the scene is
  judged as it is, so make every call do purposeful work and verify results in code.
- When the scene shows the instruction is satisfied, call `finish(status="success",
  ...)` and stop. If you cannot make progress, call `finish` with `failure` or `stuck`.
"""


def _signature(name: str, member) -> str:
    try:
        sig = str(inspect.signature(member))
    except (TypeError, ValueError):
        sig = "(...)"
    sig = sig.replace("(self, ", "(").replace("(self)", "()").replace("'", "")
    return f"robo.{name}{sig}"


def _doc(obj, indent: int = 4) -> str:
    doc = inspect.getdoc(obj) or ""
    return textwrap.indent(doc, " " * indent) if doc else ""


def api_reference(robot_cls, result_types: tuple[type, ...] = ()) -> str:
    """The `robo` API as the model sees it: class docs, constants, methods, result types."""

    parts = ["# API reference (the `robo` object)", ""]
    if robot_cls.__doc__:
        parts += [inspect.cleandoc(robot_cls.__doc__), ""]

    constants = [
        (name, value) for name, value in vars(robot_cls).items()
        if name.isupper() and not name.startswith("_")
    ]
    if constants:
        parts.append("Constants:")
        parts += [f"    robo.{name} = {value!r}" for name, value in constants]
        parts.append("")

    # public methods and properties, base classes first, in definition order
    seen: set[str] = set()
    for klass in reversed(robot_cls.__mro__):
        if klass is object:
            continue
        for name, member in vars(klass).items():
            if name.startswith("_") or name.isupper() or name in seen:
                continue
            final = getattr(robot_cls, name, None)  # the override, if any
            if isinstance(inspect.getattr_static(robot_cls, name), property):
                seen.add(name)
                parts += [f"robo.{name}", _doc(inspect.getattr_static(robot_cls, name)), ""]
            elif callable(final):
                seen.add(name)
                parts += [_signature(name, final), _doc(final), ""]

    if result_types:
        parts += ["Result types (frozen dataclasses; print them to see every field):", ""]
        for rtype in result_types:
            fields = ", ".join(f.name for f in dataclasses.fields(rtype))
            parts += [f"{rtype.__name__}({fields})", _doc(rtype), ""]

    return "\n".join(line.rstrip() for line in parts).rstrip() + "\n"


def knowledge_text(name: str) -> str:
    return (KNOWLEDGE_DIR / f"{name}.md").read_text()


def build_prompt(robot_description: str, robot_cls, result_types, knowledge: str,
                 task_card: str) -> str:
    return "\n\n".join([
        CONTRACT.format(robot_description=robot_description).rstrip(),
        api_reference(robot_cls, result_types).rstrip(),
        knowledge.rstrip(),
        task_card.rstrip(),
    ]) + "\n"
