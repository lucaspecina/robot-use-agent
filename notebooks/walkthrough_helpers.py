"""Helpers for notebooks/episode-walkthrough.ipynb.

They read one recorded GPT_6_Astra_Direct_EEF episode (the trace the agent writes to
$L4_INSPECT_TRACE_DIR, plus a dump of the head camera's pose) and draw on its frames.
Nothing here talks to the simulator.

Where the agent's own code defines something (the 14 named dimensions, the grasp-point
offset, the text it sends), these helpers load and call that code from
third_party/robodojo/XPolicyLab/policy/GPT_6_Astra_Direct_EEF instead of re-deriving it.
"""

from __future__ import annotations

import importlib.util
import json
import textwrap
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "third_party/robodojo/XPolicyLab/policy/GPT_6_Astra_Direct_EEF"
HEAD_CAMERA = "/World/envs/env_0/Camera_0/cam_head"
CAMERAS = ("head", "left_wrist", "right_wrist")
ARMS = ("left", "right")
STEP_LIMIT = 800  # stack_bowls' step_lim: env steps before RoboDojo ends the episode

RED = (230, 40, 40)
BLUE = (40, 110, 255)
YELLOW = (255, 210, 0)
WHITE = (255, 255, 255)


def load_pose_module() -> ModuleType:
    """The agent's own pose.py: names, grasp-point offset, pose <-> named values."""
    spec = importlib.util.spec_from_file_location("eef_pose", ADAPTER / "pose.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pose = load_pose_module()


def _font(size: int) -> ImageFont.ImageFont:
    from matplotlib import font_manager  # matplotlib ships DejaVu Sans, which has accents and ñ

    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)


def _signed(v: float) -> str:
    return "0" if abs(v) < 1e-9 else f"{v:+.1f}"


SCALE = 2  # frames are 640x480; drawn at 2x so labels stay readable


@dataclass
class Episode:
    dir: Path
    transcript: dict[str, Any]
    camera: dict[str, Any]

    @classmethod
    def load(cls, trace_dir: str | Path) -> "Episode":
        trace_dir = Path(trace_dir)
        transcript = json.loads((trace_dir / "layout-0/l4_inspect_transcript.json").read_text())
        dump = json.loads((trace_dir / "scene_dump.json").read_text())
        return cls(trace_dir, transcript, dump["cameras"][HEAD_CAMERA])

    # ---------------------------------------------------------------- data
    @property
    def turns(self) -> list[dict[str, Any]]:
        return self.transcript["turns"]

    def turn(self, i: int) -> dict[str, Any]:
        return self.turns[i]

    def calls(self, i: int) -> list[dict[str, Any]]:
        """Every model call made in turn i (more than one if a move was refused and retried)."""
        return [c for c in self.turn(i).get("llm_calls") or [] if isinstance(c, dict)]

    def frame(self, camera: str, index: int) -> Image.Image:
        img = Image.open(self.dir / f"layout-0/frames/{camera}/{index:06d}.jpg").convert("RGB")
        return img.resize((img.width * SCALE, img.height * SCALE), Image.LANCZOS)

    def observation_frames(self, i: int) -> dict[str, Image.Image]:
        cams = self.turn(i)["observation"]["cameras"]
        return {cam: self.frame(cam, cams[cam]["frame"]) for cam in CAMERAS}

    def execution_frames(self, i: int, camera: str = "head", count: int = 6) -> list[tuple[int, Image.Image]]:
        span = self.turn(i)["execution"]["cameras"][camera]
        idx = np.unique(np.linspace(span["start"], span["end"] - 1, count).round().astype(int))
        return [(int(k), self.frame(camera, int(k))) for k in idx]

    def flange(self, i: int, arm: str) -> np.ndarray:
        return np.asarray(self.turn(i)["observation"]["flange"][f"{arm}_ee_pose"], dtype=float)

    def grasp_values(self, i: int, arm: str) -> dict[str, float]:
        """Named values of one arm at the start of turn i (what the model is told)."""
        values = pose.pose_to_values(self.flange(i, arm))
        values["gripper"] = float(self.turn(i)["observation"]["state"][f"{arm}_gripper"])
        return values

    # ---------------------------------------------------------- the message
    def state_text(self, i: int) -> str:
        """The text part of turn i's message to the model, rebuilt with the agent's own formatting.

        Mirrors EefAgentPolicy._state_block + the remaining-steps line +
        _arrival_text (policy.py and inspect/policy.py of the adapter).
        """
        obs = self.turn(i)["observation"]
        lines = [
            f"Instruction: {self.transcript['instruction']}",
            "World-frame grasp-point state, named as move_eef takes them "
            "(metres; degrees from the straight-down reference):",
        ]
        for label in pose.labels():
            arm, _, axis = label.partition("_")
            value = self.grasp_values(i, arm)[axis]
            if axis == "gripper":
                lines.append(f"{label}={value:.2f}")
            elif axis in pose.ANGLE_AXES:
                lines.append(f"{label}={value:.1f}")
            else:
                lines.append(f"{label}={value:.4f}")
        lines.append("Arm joint angles, radians, for context; not commandable:")
        for name, value in obs["state"].items():
            if not name.endswith("_gripper"):
                lines.append(f"{name}={value:.4f}")
        text = "\n".join(lines)
        text += f"\nEnv steps remaining before the episode ends: {STEP_LIMIT - obs['env_step']}"
        arrival = self.arrival_text(i)
        if arrival:
            text += "\n" + arrival
        return text

    def arrival_text(self, i: int) -> str:
        """How far the previous turn's accepted move landed from its target (sent at the start of turn i)."""
        if i == 0:
            return ""
        decision = self.turn(i - 1).get("decision") or {}
        parts = []
        for arm, info in sorted((decision.get("arms") or {}).items()):
            target = info.get("target_pose")
            if target is None:
                continue
            target = np.asarray(target, dtype=float)
            measured = self.flange(i, arm)
            reached, wanted = pose.pose_to_values(measured), pose.pose_to_values(target)
            offset = float(np.linalg.norm([reached[a] - wanted[a] for a in pose.POSITION_AXES]))
            angle = pose.orientation_error_deg(measured[3:7], target[3:7])
            parts.append(f"{arm} {offset * 1000:.0f} mm and {angle:.1f} deg away")
        if not parts:
            return ""
        return "Arrival check for the previous move_eef target: " + "; ".join(parts) + "."

    # ------------------------------------------------------------- tables
    def targets_table(self, i: int, call: dict[str, Any]) -> str:
        """Markdown table: every one of the 14 dimensions, before, asked, and the resulting target."""
        targets = (call.get("arguments") or {}).get("targets") or {}
        rows = ["| dimensión | antes | el modelo pide | objetivo final |", "|---|---|---|---|"]
        for label in pose.labels():
            arm, _, axis = label.partition("_")
            before = self.grasp_values(i, arm)[axis]
            asked = targets.get(label)
            fmt = (lambda v: f"{v:.2f}") if axis == "gripper" else (
                (lambda v: f"{v:.1f}°") if axis in pose.ANGLE_AXES else (lambda v: f"{v:.3f} m"))
            if asked is None:
                rows.append(f"| {label} | {fmt(before)} | — | {fmt(before)} (queda igual) |")
            else:
                rows.append(f"| **{label}** | {fmt(before)} | **{fmt(float(asked))}** | **{fmt(float(asked))}** |")
        return "\n".join(rows)

    # --------------------------------------------------------- projection
    def project(self, xyz) -> tuple[float, float] | None:
        """World point (metres) -> pixel (u, v) in the head image (640x480, times SCALE).

        Uses the head camera's pose and lens read from the live stage (scene_dump.json).
        USD cameras look along their local -Z axis with +Y up; pixels are square.
        """
        m = np.asarray(self.camera["world_matrix_rowvec"], dtype=float)
        rot, origin = m[:3, :3], m[3, :3]
        local = (np.asarray(xyz, dtype=float) - origin) @ np.linalg.inv(rot)
        x, y, z = local
        if z >= -1e-6:
            return None  # behind the camera
        width, height = 640 * SCALE, 480 * SCALE
        f = width * self.camera["focal_length"] / self.camera["horizontal_aperture"]
        return width / 2 + f * x / -z, height / 2 - f * y / -z

    # ------------------------------------------------------------ drawing
    def draw_table_grid(self, img: Image.Image, step: float = 0.1) -> Image.Image:
        """Overlay the table-surface grid (z = 0.765) with x/y labels every 10 cm."""
        img = img.copy()
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        font = _font(20)
        z = pose.TABLE_SURFACE_Z
        xs = np.round(np.arange(-0.5, 0.5001, step), 3)
        ys = np.round(np.arange(-0.3, 0.3001, step), 3)
        for x in xs:
            a, b = self.project((x, ys[0], z)), self.project((x, ys[-1], z))
            if a and b:
                d.line([a, b], fill=(255, 255, 255, 170 if x == 0 else 80), width=3 if x == 0 else 2)
                d.text((a[0] - 22, a[1] + 4), f"x={_signed(x)}", fill=(255, 255, 255, 235), font=font)
        for y in ys:
            a, b = self.project((xs[0], y, z)), self.project((xs[-1], y, z))
            if a and b:
                d.line([a, b], fill=(255, 255, 255, 170 if y == 0 else 80), width=3 if y == 0 else 2)
                d.text((a[0] - 78, a[1] - 12), f"y={_signed(y)}", fill=(255, 255, 255, 235), font=font)
        return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    def mark(self, img: Image.Image, xyz, label: str, color=RED, kind: str = "dot", size: int = 12) -> Image.Image:
        """Draw one world point on a head image: dot (where it is), cross (where it should go)."""
        uv = self.project(xyz)
        if uv is None:
            return img
        img = img.copy()
        d = ImageDraw.Draw(img)
        u, v = uv
        if kind == "cross":
            d.line([(u - size, v - size), (u + size, v + size)], fill=color, width=5)
            d.line([(u - size, v + size), (u + size, v - size)], fill=color, width=5)
        else:
            d.ellipse([u - size, v - size, u + size, v + size], outline=color, width=5)
        if label:
            font = _font(22)
            w = d.textlength(label, font=font)
            x0 = u + size + 6 if u + size + 6 + w < img.width - 4 else u - size - 6 - w
            y0 = v - 14
            b = d.textbbox((x0, y0), label, font=font)
            d.rectangle([b[0] - 4, b[1] - 3, b[2] + 4, b[3] + 3], fill=(0, 0, 0))
            d.text((x0, y0), label, fill=color, font=font)
        return img

    def shadow(self, img: Image.Image, xyz, color=WHITE) -> Image.Image:
        """Dashed vertical line from a point down to the table, ending in a small cross.

        A photo flattens height: a point 10 cm above the table and one on the table
        farther back can land on the same pixel. The shadow shows where the point
        sits over the table, so its x/y can be read on the grid.
        """
        top = np.asarray(xyz, dtype=float)
        floor = np.array([top[0], top[1], pose.TABLE_SURFACE_Z])
        a, b = self.project(top), self.project(floor)
        if a is None or b is None:
            return img
        img = img.copy()
        d = ImageDraw.Draw(img)
        n = 14
        for k in range(0, n, 2):
            p0 = np.add(a, np.subtract(b, a) * k / n)
            p1 = np.add(a, np.subtract(b, a) * (k + 1) / n)
            d.line([tuple(p0), tuple(p1)], fill=color, width=3)
        u, v = b
        d.line([(u - 8, v), (u + 8, v)], fill=color, width=3)
        d.line([(u, v - 5), (u, v + 5)], fill=color, width=3)
        return img

    def arrow(self, img: Image.Image, start, end, color=YELLOW) -> Image.Image:
        a, b = self.project(start), self.project(end)
        if a is None or b is None:
            return img
        img = img.copy()
        d = ImageDraw.Draw(img)
        d.line([a, b], fill=color, width=5)
        vec = np.subtract(b, a)
        n = np.linalg.norm(vec)
        if n > 1:
            vec = vec / n
            side = np.array([-vec[1], vec[0]])
            tip = np.array(b)
            d.polygon([tuple(tip), tuple(tip - 24 * vec + 12 * side), tuple(tip - 24 * vec - 12 * side)], fill=color)
        return img


# ------------------------------------------------------------------ display
def show(images: list[tuple[str, Image.Image]], width: float = 5.5, cols: int | None = None) -> None:
    """Show images side by side with titles."""
    cols = cols or len(images)
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, width * 0.75 * rows + 0.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, img) in zip(axes.flat, images):
        ax.imshow(img)
        ax.set_title(title, fontsize=12)
    plt.tight_layout()
    plt.show()


def box(text: str, width: int = 100) -> None:
    """Print text as a framed block (for prompts and messages)."""
    lines = []
    for para in text.splitlines():
        lines.extend(textwrap.wrap(para, width) or [""])
    bar = "─" * (width + 2)
    print("┌" + bar + "┐")
    for line in lines:
        print("│ " + line.ljust(width) + " │")
    print("└" + bar + "┘")


def joint_chart(before: dict[str, float], after: dict[str, float], title: str) -> None:
    """Bar chart of the 12 arm joint angles before and after a move."""
    names = [k for k in before if not k.endswith("_gripper")]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.bar(x - 0.2, [before[k] for k in names], 0.4, label="antes", color="#9aa5b1")
    ax.bar(x + 0.2, [after[k] for k in names], 0.4, label="después", color="#2f6fdf")
    ax.set_xticks(x, [n.replace("_joint", " j") for n in names], rotation=0, fontsize=9)
    ax.set_ylabel("ángulo (radianes)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(title)
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    plt.tight_layout()
    plt.show()
