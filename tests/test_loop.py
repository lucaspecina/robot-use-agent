"""The agent loop with a scripted model and a fake robot: no network, no simulator."""

import json

import numpy as np

from robot_use_agent.agent.images import to_png
from robot_use_agent.agent.loop import LoopConfig, run_episode
from robot_use_agent.agent.record import EpisodeRecorder
from robot_use_agent.llm.client import Reply, ToolCall, Usage


class FakeRobo:
    def __init__(self):
        self.moves = []
        self._shown = []

    def move_to(self, xyz):
        self.moves.append(xyz)
        return f"Move(reached=True, xyz={xyz})"

    def show(self, camera="cam_head"):
        self._shown.append((camera, to_png(np.zeros((4, 4, 3), np.uint8))))

    def _take_shown_images(self):
        shown, self._shown = self._shown, []
        return shown


class ScriptedLLM:
    """Replies from a list; records the messages it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []
        self.usage = Usage()

    def chat(self, messages, tools=None):
        self.seen.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        self.usage.add(reply)
        return reply


def reply(text="", calls=()):
    return Reply(text=text, tool_calls=list(calls), raw_message={}, prompt_tokens=10,
                 completion_tokens=5, reasoning_tokens=0, seconds=0.1)


def call(i, name, **args):
    return ToolCall(id=f"call_{i}", name=name, arguments=json.dumps(args))


def test_cells_run_images_attach_and_finish_ends(tmp_path):
    robo = FakeRobo()
    llm = ScriptedLLM([
        reply(calls=[call(1, "python", code="r = robo.move_to([0.1, 0.0, 0.9])\nprint(r)")]),
        reply(calls=[call(2, "python", code="robo.show('cam_head')")]),
        reply(calls=[call(3, "finish", status="success", summary="done")]),
    ])
    result = run_episode(robo, llm, "PROMPT", [], EpisodeRecorder(tmp_path), LoopConfig())

    assert result.status == "finished" and result.finish_status == "success"
    assert result.cells == 2
    assert robo.moves == [[0.1, 0.0, 0.9]]
    # the third request carries: user, assistant, tool, assistant, tool, user(images)
    roles = [m["role"] for m in llm.seen[2]]
    assert roles == ["user", "assistant", "tool", "assistant", "tool", "user"]
    assert "reached=True" in llm.seen[2][2]["content"]
    assert llm.seen[2][-1]["content"][1]["type"] == "image_url"
    assert (tmp_path / "cells" / "cell_002_cam_head.png").exists()
    assert json.loads((tmp_path / "result.json").read_text())["status"] == "finished"


def test_text_only_replies_are_nudged_then_stop(tmp_path):
    llm = ScriptedLLM([reply("thinking..."), reply("still thinking")])
    result = run_episode(FakeRobo(), llm, "P", [], EpisodeRecorder(tmp_path), LoopConfig(nudges=1))
    assert result.status == "text_only"


def test_cell_budget_allows_one_reply_to_finish(tmp_path):
    llm = ScriptedLLM([
        reply(calls=[call(1, "python", code="print(1)")]),
        reply(calls=[call(2, "finish", status="failure", summary="out of cells")]),
    ])
    result = run_episode(FakeRobo(), llm, "P", [], EpisodeRecorder(tmp_path),
                         LoopConfig(max_cells=1))
    assert result.status == "finished" and result.cells == 1


def test_benchmark_stop_ends_loop(tmp_path):
    llm = ScriptedLLM([reply(calls=[call(1, "python", code="print(1)")])] * 5)
    calls = iter([False, True])
    result = run_episode(FakeRobo(), llm, "P", [], EpisodeRecorder(tmp_path),
                         should_stop=lambda: next(calls))
    assert result.status == "stopped" and result.cells == 1


def test_history_translates_to_responses_items():
    from robot_use_agent.llm.client import to_responses_input

    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"},
                                     {"type": "image_url", "image_url": {"url": "data:x"}}]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "python", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "out"},
        {"role": "user", "content": "nudge"},
    ]
    items = to_responses_input(messages)
    assert items[0]["content"][1] == {"type": "input_image", "image_url": "data:x"}
    assert items[1] == {"type": "function_call", "call_id": "c1", "name": "python", "arguments": "{}"}
    assert items[2] == {"type": "function_call_output", "call_id": "c1", "output": "out"}
    assert items[3]["content"] == [{"type": "input_text", "text": "nudge"}]
