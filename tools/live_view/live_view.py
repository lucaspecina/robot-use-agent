"""Clean live view of a RoboDojo episode, for watching it over Isaac Sim's WebRTC stream.

Isaac Sim runs this file at startup (kit argument `--exec`). It:
- looks through env 0's head camera (cam_head) instead of the free "Perspective" camera,
- hides menus and panels so only the image is left,
- draws a small box with: task, episode n of N, step x of the limit, elapsed time,
  and the result (success / score) of each finished episode,
- for agents that keep a transcript (GPT_6_Astra_Direct_EEF writes one to
  $L4_INSPECT_TRACE_DIR after every turn), also the instruction and the model's latest note.

RoboDojo is not edited: the box reads RoboDojo's eval-env object, found at runtime.
If anything here fails it only logs a warning; the evaluation itself is unaffected.
"""

import builtins
import gc
import json
import os
import time
from pathlib import Path

import carb
import omni.kit.app
import omni.ui as ui
import omni.usd
from pxr import UsdGeom

_UPDATE_EVERY = 10  # frames between box refreshes
_SCAN_EVERY_S = 5.0  # seconds between searches for the eval env, until found
_HEAD_CAM_ROOT = "/World/envs/env_0/Camera_0"  # cam_head is the first camera of env 0 (RoboDojo camera_manager)


class _LiveView:
    def __init__(self):
        self.frame = 0
        self.env = None
        self.last_scan = 0.0
        self.camera_set = False
        self.ui_hidden_at = None
        self.labels = None
        self.ep_start = None
        self.ep_end = None
        self.last_step = 0
        self.last_finished = 0
        self.started_at = time.time()
        self.sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._on_update, name="robodojo_live_view"
        )

    # -- helpers -----------------------------------------------------------
    def _viewport_window(self):
        from omni.kit.viewport.utility import get_active_viewport_window

        return get_active_viewport_window()

    def _hide_ui(self):
        vw = self._viewport_window()
        if vw is None:
            return
        for w in ui.Workspace.get_windows():
            if w.title not in (vw.title, "DockSpace") and getattr(w, "visible", False):
                w.visible = False
        try:
            import omni.kit.mainwindow

            mw = omni.kit.mainwindow.get_main_window()
            mw.get_main_menu_bar().visible = False
            mw.get_status_bar_frame().visible = False
        except Exception as e:  # noqa: BLE001
            carb.log_warn(f"[live_view] main window: {e}")
        settings = carb.settings.get_settings()
        for key in ("showSettingMenu", "showCameraMenu", "showRendererMenu", "showHideMenu", "showLayerMenu"):
            settings.set(f"/app/viewport/{key}", False)
        settings.set("/exts/omni.kit.viewport.menubar.core/visible", False)
    def _set_head_camera(self):
        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath(_HEAD_CAM_ROOT) if stage else None
        if not root or not root.IsValid():
            return False
        cam = next((p for p in [root, *root.GetAllChildren()] if p.IsA(UsdGeom.Camera)), None)
        if cam is None:
            from pxr import Usd

            cam = next((p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Camera)), None)
        if cam is None:
            return False
        from omni.kit.viewport.utility import get_active_viewport

        get_active_viewport().camera_path = str(cam.GetPath())
        carb.log_warn(f"[live_view] viewport camera = {cam.GetPath()}")
        return True

    def _find_env(self):
        for o in gc.get_objects():
            d = getattr(o, "__dict__", None) if "Env" in type(o).__name__ else None
            # step_lim is not stored on the instance itself, so it is read with getattr later
            if isinstance(d, dict) and "take_action_cnt" in d and "eval_result" in d:
                return o
        return None

    def _build_box(self):
        vw = self._viewport_window()
        if vw is None:
            return None
        labels = {}
        text = {"font_size": 22, "color": 0xFFFFFFFF}
        with vw.get_frame("robodojo_live_info"):
            with ui.VStack():
                ui.Spacer(height=12)
                with ui.HStack(height=0):
                    ui.Spacer(width=12)
                    with ui.ZStack(width=0, height=0):
                        ui.Rectangle(style={"background_color": 0xB0000000, "border_radius": 8})
                        with ui.HStack(width=0, height=0):
                            ui.Spacer(width=12)
                            with ui.VStack(width=0, height=0, spacing=4):
                                ui.Spacer(height=8)
                                for key in ("task", "episode", "step", "time", "results"):
                                    labels[key] = ui.Label("", style=text, height=0)
                                small = {"font_size": 18, "color": 0xFFDDDDDD}
                                for key in ("instruction", "calls", "command", "note"):
                                    labels[key] = ui.Label("", style=small, height=0, width=760, word_wrap=True)
                                ui.Spacer(height=8)
                            ui.Spacer(width=12)
                    ui.Spacer()
                ui.Spacer()
        return labels

    def _refresh_box(self):
        env, lb = self.env, self.labels
        step = int(env.take_action_cnt[0]) if env.take_action_cnt else 0
        limit = int(getattr(env, "step_lim", 0) or 0)
        details = (env.eval_result or {}).get("details", {}) or {}
        finished = len(details)
        total = int(os.environ.get("EVAL_NUM") or getattr(env, "eval_num", 0) or 0)
        now = time.time()
        if step > 0 and (self.ep_start is None or step < self.last_step):
            self.ep_start, self.ep_end = now, None  # a new episode started
        if self.ep_start is not None and self.ep_end is None and (step >= limit or finished > self.last_finished):
            self.ep_end = now  # hit the step limit, or the episode was scored early
        self.last_finished = finished
        self.last_step = step
        elapsed = ((self.ep_end or now) - self.ep_start) if self.ep_start else 0.0

        lb["task"].text = f"Tarea: {env.task_name}"
        current = min(finished + 1, total) if total else finished + 1
        lb["episode"].text = f"Episodio {current} de {total}" if total else f"Episodio {current}"
        lb["step"].text = f"Paso {step} / {limit}"
        lb["time"].text = f"Tiempo: {int(elapsed // 60)}:{int(elapsed % 60):02d}"
        marks = []
        for _, rec in sorted(details.items(), key=lambda kv: int(kv[0])):
            ok = bool(rec.get("success"))
            marks.append(("OK" if ok else "falló") + f" ({100 * float(rec.get('score', 0.0)):.0f})")
        lb["results"].text = "Resultados: " + (", ".join(marks) if marks else "-")

    def _maybe_screenshot(self):
        # Debug aid: LIVE_VIEW_SCREENSHOT=/path.png saves the whole streamed window once.
        path = os.environ.get("LIVE_VIEW_SCREENSHOT")
        if not path or getattr(self, "shot_done", False):
            return
        self.shot_wait = getattr(self, "shot_wait", 0) + 1
        if self.shot_wait < 60:  # ~600 frames after the box appears
            return
        import omni.renderer_capture

        omni.renderer_capture.acquire_renderer_capture_interface().capture_next_frame_swapchain(path)
        self.shot_done = True
        carb.log_warn(f"[live_view] screenshot requested: {path}")

    def _latest_transcript(self):
        trace_dir = os.environ.get("L4_INSPECT_TRACE_DIR")
        if not trace_dir or not os.path.isdir(trace_dir):
            return None
        files = list(Path(trace_dir).glob("**/l4_inspect_transcript.json"))
        if not files:
            return None
        newest = max(files, key=lambda f: f.stat().st_mtime)
        if newest.stat().st_mtime < getattr(self, "started_at", 0):
            return None  # from an earlier run
        try:
            return json.loads(newest.read_text())
        except (OSError, ValueError):
            return None  # being rewritten

    @staticmethod
    def _last_note(obj):
        found = None
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "note" and isinstance(v, str) and v.strip():
                    found = v.strip()
                else:
                    found = _LiveView._last_note(v) or found
        elif isinstance(obj, list):
            for v in obj:
                found = _LiveView._last_note(v) or found
        elif isinstance(obj, str) and '"note"' in obj:
            try:
                found = _LiveView._last_note(json.loads(obj)) or found
            except ValueError:
                pass
        return found

    def _refresh_agent(self):
        now = time.time()
        if now - getattr(self, "agent_read_at", 0) < 2.0:
            return
        self.agent_read_at = now
        t = self._latest_transcript()
        if not t:
            return
        lb = self.labels
        instr = t.get("instruction") or ""
        lb["instruction"].text = f"Instrucción: {instr}" if instr else ""
        lb["calls"].text = f"Llamadas al modelo: {t.get('llm_calls', 0)}"
        turns = t.get("turns") or []
        last = turns[-1] if turns else {}
        call = next((c for c in reversed(last.get("llm_calls") or []) if isinstance(c, dict) and c.get("arguments")), None)
        if call:
            args = call["arguments"]
            targets = args.get("targets") if isinstance(args, dict) else None
            if isinstance(targets, dict):
                raw = "  ".join(f"{k}={v}" for k, v in targets.items())
                lb["command"].text = f"Orden: {call.get('tool') or 'move_eef'}  {raw}"
            else:
                lb["command"].text = f"Orden: {json.dumps(args)[:200]}"
        note = self._last_note(last) if last else None
        lb["note"].text = f"Nota: {note}" if note else "Nota: (pensando...)"

    # -- main loop ---------------------------------------------------------
    def _on_update(self, _event):
        self.frame += 1
        if self.frame % _UPDATE_EVERY:
            return
        try:
            if self.ui_hidden_at is None and self._viewport_window() is not None:
                self._hide_ui()
                self.ui_hidden_at = self.frame
            elif self.ui_hidden_at is not None and self.frame % 300 == 0:
                self._hide_ui()  # panels that dock late (e.g. Isaac Lab's) get hidden on a later pass
            if not self.camera_set:
                self.camera_set = self._set_head_camera()
            if self.env is None:
                now = time.time()
                if now - self.last_scan >= _SCAN_EVERY_S:
                    self.last_scan = now
                    self.env = self._find_env()
                return
            if self.labels is None:
                self.labels = self._build_box()
            if self.labels is not None:
                self._refresh_box()
                self._refresh_agent()
                self._maybe_screenshot()
        except Exception as e:  # noqa: BLE001
            carb.log_warn(f"[live_view] {type(e).__name__}: {e}")


# Keep a reference so the update subscription is not garbage-collected after --exec returns.
builtins._robodojo_live_view = _LiveView()
carb.log_warn("[live_view] loaded")
