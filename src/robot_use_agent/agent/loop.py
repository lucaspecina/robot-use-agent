"""The agent loop: the model writes a cell, we run it, it reads what printed, repeat.

Before tool calling, the obvious way to drive a robot with an LLM was one call per
small step: "move here" → result + images → "now close the gripper" → ... Every
step re-sends the whole history and three pictures, so a task costs dozens of
calls and most of the tokens are images the model didn't need.

The PyRUA-Lean idea (which this loop follows) is to give the model ONE tool,
`python(code)`, over a persistent session that holds `robo`. A single cell can
find an object, move above it, grasp, check the gripper and retry, all without
asking the model anything. The model only gets back what the code printed, and
sees a camera only when its code calls `robo.show(...)`.

Settings follow PyRUA-Lean's RoboDojo deploy.yml (docs/research/pyrua-lean-agent-loop.md):
100 cells, 5400 s, 20 nudges, images on demand, feedback = printed output only.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from ..llm.client import LLMClient
from .record import EpisodeRecorder
from .sandbox import Sandbox

PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "python",
        "description": (
            "Run Python code in a persistent session where `robo` (the robot), `np`, `math` and "
            "`time` are defined. Variables, functions and imports persist between calls. "
            "Returns only what the code printed (and the error, if any). Images are attached "
            "only when the code calls robo.show(camera)."
        ),
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source"}},
            "required": ["code"],
        },
    },
}

FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": (
            "End the episode: call it when the scene shows the task is done, or when you "
            "cannot make progress. The benchmark then judges the final scene."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["success", "failure", "stuck"]},
                "summary": {"type": "string", "description": "one or two sentences"},
            },
            "required": ["status", "summary"],
        },
    },
}

NUDGE_TEXT = (
    "The episode is not over: you have not called `finish`. Continue by calling the "
    "`python` tool, or call `finish`."
)
IMAGES_NOTE = "Images requested by tool call {sources}; they are not part of the text result."


@dataclass
class LoopConfig:
    max_cells: int = 100        # python calls per episode (finish is not counted)
    budget_s: float = 5400.0    # wall-clock safety ceiling
    nudges: int = 20            # text-only replies tolerated before giving up


@dataclass
class EpisodeResult:
    status: str                 # finished | text_only | cell_budget | timeout | stopped | llm_error
    finish_status: str | None   # what the model said in finish(), if it called it
    finish_summary: str | None
    cells: int
    seconds: float
    usage: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _user_with_images(text: str, images: list[tuple[str, bytes]]) -> dict:
    """A user message: the text, then each image as a PNG data URI."""
    from .images import png_data_uri

    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for _, png in images:
        content.append({"type": "image_url", "image_url": {"url": png_data_uri(png)}})
    return {"role": "user", "content": content}


def run_episode(
    robo,
    llm: LLMClient,
    prompt: str,
    first_images: list[tuple[str, bytes]],
    recorder: EpisodeRecorder,
    config: LoopConfig | None = None,
    should_stop: Callable[[], bool] = lambda: False,
) -> EpisodeResult:
    """Run one episode. `robo` must offer `_take_shown_images()` -> list[(name, png_bytes)]."""

    config = config or LoopConfig()
    sandbox = Sandbox(robo)
    messages: list[dict] = [_user_with_images(prompt, first_images)]
    recorder.write_prompt(prompt, first_images)

    start = time.monotonic()
    cells = 0
    nudges_left = config.nudges
    extra_reply_after_budget = True  # one more reply so the model can call finish
    finish: dict | None = None
    status = "stopped"
    errors: list[str] = []

    while True:
        if should_stop():
            status = "stopped"  # the benchmark ended the episode (step budget, or solved)
            break
        if time.monotonic() - start > config.budget_s:
            status = "timeout"
            break
        if cells >= config.max_cells:
            if not extra_reply_after_budget:
                status = "cell_budget"
                break
            extra_reply_after_budget = False

        try:
            reply = llm.chat(messages, tools=[PYTHON_TOOL, FINISH_TOOL])
        except Exception as exc:  # the endpoint failed for good: not the method's fault
            errors.append(f"{type(exc).__name__}: {exc}")
            status = "llm_error"
            break

        assistant = {"role": "assistant", "content": reply.text or ""}
        if reply.tool_calls:
            assistant["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.name, "arguments": tc.arguments}}
                for tc in reply.tool_calls
            ]
        messages.append(assistant)
        recorder.write_turn(len(messages), reply)

        if not reply.tool_calls:
            if nudges_left <= 0:
                status = "text_only"
                break
            nudges_left -= 1
            messages.append({"role": "user", "content": NUDGE_TEXT})
            continue

        shown: list[tuple[str, list[tuple[str, bytes]]]] = []
        for tc in reply.tool_calls:
            try:
                args = json.loads(tc.arguments or "{}")
            except json.JSONDecodeError as exc:
                content = f"error: tool arguments are not valid JSON: {exc}"
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})
                continue

            if tc.name == "finish":
                finish = {"status": args.get("status"), "summary": args.get("summary")}
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": "ok"})
                continue
            if tc.name != "python":
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": f"error: unknown tool {tc.name!r}"})
                continue
            if cells >= config.max_cells:
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": "error: the cell budget is spent; call finish"})
                continue

            cells += 1
            code = str(args.get("code", ""))
            result = sandbox.run(code)
            images = robo._take_shown_images()
            text = f"[cell {cells}, {result.seconds:.1f}s]\n{result.output}"
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": text})
            recorder.write_cell(cells, code, result, [name for name, _ in images])
            if images:
                recorder.write_cell_images(cells, images)
                shown.append((tc.id, images))

        # Tool messages can't carry images in the chat schema, and nothing may sit
        # between an assistant's tool_calls and their tool replies: so all images
        # of this turn go in one user message after the last tool reply.
        if shown:
            sources = "; ".join(f"{cid} ({', '.join(n for n, _ in imgs)})" for cid, imgs in shown)
            all_images = [img for _, imgs in shown for img in imgs]
            messages.append(_user_with_images(IMAGES_NOTE.format(sources=sources), all_images))

        if finish is not None:
            status = "finished"
            break

    result = EpisodeResult(
        status=status,
        finish_status=(finish or {}).get("status"),
        finish_summary=(finish or {}).get("summary"),
        cells=cells,
        seconds=round(time.monotonic() - start, 1),
        usage={k: v for k, v in asdict(llm.usage).items() if k != "history"},
        errors=errors,
    )
    recorder.write_messages(messages)
    recorder.write_result(asdict(result), llm.usage.history)
    return result
