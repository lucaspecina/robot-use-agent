"""Build a post-mortem viewer for one recorded GPT_6_Astra_Direct_EEF episode.

Usage (scripts/view-episode.sh wraps this and also fetches the episode from the VM):
    .venv/bin/python tools/episode_viewer/build_viewer.py <trace_dir> [<out_dir>]

<trace_dir> is what the agent wrote to $L4_INSPECT_TRACE_DIR (layout-0/ with the
transcript and frames), optionally with scene_dump.json (the head camera's pose, from
tools/scene_dump/dump_scene.py); without it, head_camera_stack_bowls.json is used.

Two outputs:
- <out_dir>/ with index.html, episode.json and the images (to publish as an artifact);
- <out_dir>.html, the same page in one self-contained file that opens with a double click.

Nothing here talks to the simulator: everything comes from the recording.
"""

from __future__ import annotations

import base64
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notebooks"))
import walkthrough_helpers as wh  # noqa: E402  (Episode, projection, the agent's own pose.py)

pose = wh.pose
HERE = Path(__file__).resolve().parent
EXEC_FRAMES = 10  # frames kept from each movement for the playback
EXEC_SIZE = {"head": (480, 360), "left_wrist": (320, 240), "right_wrist": (320, 240)}


def num(v: float, digits: int = 3) -> str:
    v = round(v, digits) or 0.0  # no "−0,000"
    return f"{v:.{digits}f}".replace(".", ",").replace("-", "−")


def wrap180(v: float) -> float:
    return (v + 180) % 360 - 180


AXIS_NAME = {"x": "x (izq./der.)", "y": "y (cerca/lejos)", "z": "z (altura)", "pitch_deg": "pitch",
             "roll_deg": "roll", "yaw_deg": "yaw", "gripper": "pinza"}
DIRECTION = {"x": ("a la derecha", "a la izquierda"), "y": ("hacia adelante", "hacia atrás"),
             "z": ("hacia arriba", "hacia abajo")}


def rows(now: dict[str, float], named: dict[str, float]) -> list[dict[str, str]]:
    """One row per dimension the model named: where it was, what the model asked for, and the
    difference in words. The model's numbers are absolute; the difference is computed here.
    Directions as seen from the head camera (verified by projection: +x goes right in the
    image, +y goes away from the robot, +z goes up)."""
    out = []
    for axis in AXIS_NAME:
        if axis not in named:
            continue
        before, asked = now[axis], named[axis]
        if axis in DIRECTION:
            d = asked - before
            change = ("igual (menos de 5 mm)" if abs(d) < 0.005 else
                      f"{num(abs(d) * 100, 1)} cm {DIRECTION[axis][0 if d > 0 else 1]}")
            out.append({"dim": AXIS_NAME[axis], "before": num(before), "asked": num(asked), "change": change})
        elif axis == "gripper":
            state = lambda v: "1 (abierta)" if v > 0.9 else "0 (cerrada)" if v < 0.1 else num(v, 2)
            d = asked - before
            change = "cierra" if d <= -0.1 else "abre" if d >= 0.1 else "igual"
            out.append({"dim": "pinza", "before": state(before), "asked": state(asked), "change": change})
        else:
            d = wrap180(asked - before)
            change = "igual" if abs(d) < 2 else f"{'+' if d > 0 else '−'}{abs(d):.0f}°"
            out.append({"dim": AXIS_NAME[axis], "before": f"{num(before, 0)}°", "asked": f"{num(asked, 0)}°",
                        "change": change})
    return out


def px(ep: wh.Episode, xyz) -> list[float] | None:
    uv = ep.project(xyz)
    return None if uv is None else [round(uv[0] / wh.SCALE, 1), round(uv[1] / wh.SCALE, 1)]


def grid(ep: wh.Episode) -> list[dict]:
    """Table-surface grid every 10 cm, as segments in 640x480 pixels."""
    z = pose.TABLE_SURFACE_Z
    xs = np.round(np.arange(-0.5, 0.5001, 0.1), 2)
    ys = np.round(np.arange(-0.3, 0.3001, 0.1), 2)
    segs = []
    for x in xs:
        segs.append({"a": px(ep, (x, ys[0], z)), "b": px(ep, (x, ys[-1], z)), "t": f"x={x:+.1f}", "main": bool(x == 0)})
    for y in ys:
        segs.append({"a": px(ep, (xs[0], y, z)), "b": px(ep, (xs[-1], y, z)), "t": f"y={y:+.1f}", "main": bool(y == 0)})
    return [s for s in segs if s["a"] and s["b"]]


def arrival_check(ep: wh.Episode, i: int) -> list[dict]:
    """How far turn i's accepted move landed from its target, measured at turn i+1.
    Same numbers as the "Arrival check" line the agent sends (wh.Episode.arrival_text)."""
    decision = ep.turn(i).get("decision") or {}
    result = []
    for arm, info in sorted((decision.get("arms") or {}).items()):
        if info.get("target_pose") is None:
            continue
        target = np.asarray(info["target_pose"], dtype=float)
        measured = ep.flange(i + 1, arm)
        reached, wanted = pose.pose_to_values(measured), pose.pose_to_values(target)
        mm = float(np.linalg.norm([reached[a] - wanted[a] for a in pose.POSITION_AXES])) * 1000
        result.append({"arm": arm, "mm": round(mm),
                       "deg": round(float(pose.orientation_error_deg(measured[3:7], target[3:7])), 1)})
    return result


def raw_call(call: dict) -> str:
    args = call.get("arguments") or {}
    targets = args.get("targets") or {}
    inner = ", ".join(f"{k}={v}" for k, v in targets.items())
    return f"{call.get('tool')}({inner})"


def sprite(ep: wh.Episode, camera: str, start: int, end: int, out: Path) -> int:
    idx = np.unique(np.linspace(start, end - 1, min(EXEC_FRAMES, end - start)).round().astype(int))
    w, h = EXEC_SIZE[camera]
    sheet = Image.new("RGB", (w * len(idx), h))
    for k, i in enumerate(idx):
        img = Image.open(ep.dir / f"layout-0/frames/{camera}/{int(i):06d}.jpg").convert("RGB")
        sheet.paste(img.resize((w, h), Image.LANCZOS), (k * w, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=78)
    return len(idx)


def load_episode(trace_dir: Path) -> wh.Episode:
    transcript = json.loads((trace_dir / "layout-0/l4_inspect_transcript.json").read_text())
    dump = trace_dir / "scene_dump.json"
    if not dump.exists():
        dump = HERE / "head_camera_stack_bowls.json"
        print(f"note: {trace_dir.name} has no scene_dump.json; using the head camera measured on stack_bowls")
    camera = json.loads(dump.read_text())["cameras"][wh.HEAD_CAMERA]
    return wh.Episode(trace_dir, transcript, camera)


def standalone(out: Path, data: dict, dest: Path) -> None:
    """The page with the data and every image inlined, as one file."""
    def inline(v):
        if isinstance(v, str) and v.endswith(".jpg") and (out / v).is_file():
            return "data:image/jpeg;base64," + base64.b64encode((out / v).read_bytes()).decode()
        if isinstance(v, dict):
            return {k: inline(x) for k, x in v.items()}
        if isinstance(v, list):
            return [inline(x) for x in v]
        return v
    payload = json.dumps(inline(data), ensure_ascii=False).replace("</", "<\\/")
    html = (out / "index.html").read_text()
    marker = "<!-- episode data -->"
    assert html.count(marker) == 1
    dest.write_text(html.replace(marker, f"<script>window.EPISODE = {payload};</script>"))


def build(trace_dir: Path, out: Path) -> None:
    ep = load_episode(trace_dir)
    t = ep.transcript
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "index.html", out / "index.html")

    turns, calls = [], []
    for i, turn in enumerate(ep.turns):
        obs = turn["observation"]
        frames = {}
        for cam in wh.CAMERAS:
            k = obs["cameras"][cam]["frame"]
            rel = f"obs/{cam}/{k:06d}.jpg"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ep.dir / f"layout-0/frames/{rel.split('/', 1)[1]}", out / rel)
            frames[cam] = rel

        ex = turn.get("execution") or None
        execution = None
        if ex:
            sprites, n = {}, 0
            for cam in wh.CAMERAS:
                span = ex["cameras"][cam]
                rel = f"exec/{cam}/turn{i:02d}.jpg"
                n = sprite(ep, cam, span["start"], span["end"], out / rel)
                sprites[cam] = rel
            dec = turn.get("decision") or {}
            execution = {
                "start": ex["env_step_start"], "end": ex["env_step_end"],
                "waypoints": ex["executed_waypoints"], "planned": ex["planned_waypoints"],
                "arm_wp": dec.get("arm_waypoints"), "grip_wp": dec.get("gripper_waypoints"),
                "stopped_early": ex["stopped_early"], "end_mid": ex["episode_end_mid_chunk"],
                "sprites": sprites, "n": n,
            }
        arrival = arrival_check(ep, i) if i + 1 < len(ep.turns) else []
        turns.append({"env_step": obs["env_step"], "frames": frames, "exec": execution, "arrival": arrival})

        for call in ep.calls(i):
            targets = (call.get("arguments") or {}).get("targets") or {}
            result = call.get("tool_result") or ""
            moved = result.startswith("Accepted")
            arms = []
            for arm in wh.ARMS:
                named = {k.split("_", 1)[1]: float(v) for k, v in targets.items() if k.startswith(arm + "_")}
                if not named:
                    continue
                now = ep.grasp_values(i, arm)
                target = {**now, **named}
                p0 = (now["x"], now["y"], now["z"])
                p1 = (target["x"], target["y"], target["z"])
                arms.append({
                    "arm": arm, "rows": rows(now, named),
                    "now": px(ep, p0), "target": px(ep, p1),
                    "now_floor": px(ep, (p0[0], p0[1], pose.TABLE_SURFACE_Z)),
                    "target_floor": px(ep, (p1[0], p1[1], pose.TABLE_SURFACE_Z)),
                    "now_xyz": [round(v, 3) for v in p0], "target_xyz": [round(v, 3) for v in p1],
                })
            usage = call.get("usage") or {}
            calls.append({
                "n": call["call_index"], "turn": i, "tool": call.get("tool"),
                "raw": raw_call(call), "targets": targets,
                "note": (call.get("arguments") or {}).get("note") or call.get("content") or "",
                "result": result, "moved": moved,
                "latency": round(call.get("latency_s") or 0, 1),
                "tokens_in": usage.get("input_tokens"),
                "tokens_cached": (usage.get("input_tokens_details") or {}).get("cached_tokens"),
                "tokens_out": usage.get("output_tokens"),
                "tokens_reasoning": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
                "arms": arms,
            })

    last_exec = next(tu["exec"] for tu in reversed(turns) if tu["exec"])
    data = {
        "task": t["task"], "instruction": t["instruction"],
        # RoboDojo's per-task step limit is not in the trace; only stack_bowls' is known here
        "step_limit": wh.STEP_LIMIT if t["task"] == "stack_bowls" else None,
        "success": bool(t["official_success"] and t["official_success"][0]),
        "end_step": last_exec["end"],
        "model": t["policy_config"].get("model"),
        "reasoning_effort": t["policy_config"]["policy_config"].get("reasoning_effort"),
        "prompt_system": t["policy_config"]["prompt"]["system"],
        "prompt_goal": t["policy_config"]["prompt"]["goal"],
        "grid": grid(ep), "turns": turns, "calls": calls,
    }
    (out / "episode.json").write_text(json.dumps(data, ensure_ascii=False))
    single = out.parent / f"{out.name}.html"
    standalone(out, data, single)
    files = sum(1 for _ in out.rglob("*") if _.is_file())
    print(f"{len(calls)} model calls, {len(turns)} turns")
    print(f"folder (to publish): {out}  ({files} files)")
    print(f"single file:         {single}  ({single.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    trace = Path(sys.argv[1])
    build(trace, Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "logs/episode-viewer" / trace.name)
