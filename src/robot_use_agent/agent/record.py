"""Everything an episode leaves on disk, so a failure can be read afterwards.

runs/<episode>/
  prompt.txt              the full prompt the model read
  first_images/*.png      the camera images attached to it
  cells/cell_001.py       each cell's code ...
  cells/cell_001.out.txt  ... and what it printed
  cells/cell_001_*.png    images the cell asked to show
  turns.jsonl             one line per model reply: text, tool calls, tokens, seconds
  messages.json           the whole conversation, images replaced by file names
  result.json             status, cells, tokens
  verdict.json            the benchmark's verdict (success, steps)
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path


class EpisodeRecorder:
    def __init__(self, out_dir: str | Path):
        self.dir = Path(out_dir)
        (self.dir / "cells").mkdir(parents=True, exist_ok=True)
        self._pending_images: dict[int, list[tuple[str, bytes]]] = {}

    def write_prompt(self, prompt: str, images: list[tuple[str, bytes]]) -> None:
        (self.dir / "prompt.txt").write_text(prompt)
        folder = self.dir / "first_images"
        folder.mkdir(exist_ok=True)
        for name, png in images:
            (folder / f"{name}.png").write_bytes(png)

    def write_turn(self, index: int, reply) -> None:
        line = {
            "message_index": index,
            "text": reply.text,
            "tool_calls": [asdict(tc) for tc in reply.tool_calls],
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "reasoning_tokens": reply.reasoning_tokens,
            "seconds": round(reply.seconds, 2),
        }
        with open(self.dir / "turns.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")

    def write_cell(self, n: int, code: str, result, image_names: list[str]) -> None:
        stem = self.dir / "cells" / f"cell_{n:03d}"
        stem.with_suffix(".py").write_text(code)
        stem.with_suffix(".out.txt").write_text(
            f"# {result.seconds:.2f}s  error={result.error}  images={image_names}\n{result.output}"
        )

    def write_cell_images(self, n: int, images: list[tuple[str, bytes]]) -> None:
        for name, png in images:
            (self.dir / "cells" / f"cell_{n:03d}_{name}.png").write_bytes(png)

    def write_messages(self, messages: list[dict]) -> None:
        def strip(message: dict) -> dict:
            content = message.get("content")
            if isinstance(content, list):
                content = [
                    {"type": "image", "note": "PNG omitted"} if part.get("type") == "image_url"
                    else part
                    for part in content
                ]
                return {**message, "content": content}
            return message

        (self.dir / "messages.json").write_text(
            json.dumps([strip(m) for m in messages], indent=1)
        )

    def write_result(self, result: dict, usage_history: list[dict]) -> None:
        payload = {**result, "llm_calls": usage_history}
        (self.dir / "result.json").write_text(json.dumps(payload, indent=2))

    def add_verdict(self, verdict: dict) -> None:
        """The benchmark's judgement arrives after the loop is over (its own file: the
        episode thread may still be writing result.json when it comes)."""
        (self.dir / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str))
