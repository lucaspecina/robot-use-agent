"""Hooks for watching GPT_6_Astra_Direct_EEF live, loaded into the sim process with Kit's `--exec`.

The agent's code is not edited; two of its functions are wrapped once its module is imported.

1. Keep drawing while the model thinks. The agent calls the model from the simulator's own
   loop, so during the 5-20 s each call takes, Isaac Sim draws no frames and the WebRTC
   client goes black. The wrapper runs the call in a worker thread and, meanwhile, redraws
   the scene ~30 times a second with physics paused (Isaac Lab's `SimulationContext.render()`).
   Physics time does not advance, so the episode, its step count and its score are unchanged.
   The episode video is written per step from the observations, so it gets no extra frames.

2. Log the provider's full error. The agent reports a failed call only as "HTTP 400 ...
   param=input" (it drops the provider's message on purpose, since some providers quote the key
   back). The raw message is appended to $PROVIDER_ERROR_LOG.
"""

import builtins
import os
import sys
import threading
import time

import carb
import omni.kit.app

_MODULE = "XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy"
_LOG = os.environ.get("PROVIDER_ERROR_LOG", os.path.expanduser("~/provider-errors.log"))
_FRAME_S = 1 / 30


def _log_error(error):
    try:
        with open(_LOG, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {type(error).__name__} status={getattr(error, 'status_code', None)}\n")
            f.write(f"  message: {getattr(error, 'message', str(error))[:2000]}\n")
            f.write(f"  body: {str(getattr(error, 'body', None))[:2000]}\n")
    except Exception:  # noqa: BLE001
        pass


def _render_while(worker):
    """Redraw (physics paused) until the worker thread finishes."""
    try:
        from isaaclab.sim import SimulationContext

        sim = SimulationContext.instance()
    except Exception:  # noqa: BLE001
        sim = None
    while worker.is_alive():
        worker.join(_FRAME_S)
        if worker.is_alive() and sim is not None:
            try:
                sim.render()
            except Exception as e:  # noqa: BLE001
                carb.log_warn(f"[gpt_hooks] render while waiting failed, stop redrawing: {e}")
                sim = None


def _install(_event):
    mod = sys.modules.get(_MODULE)
    if mod is None or getattr(mod, "_rua_hooked", False):
        return
    mod._rua_hooked = True

    classify = mod.classify_openai_error

    def logged_classify(error):
        _log_error(error)
        return classify(error)

    mod.classify_openai_error = logged_classify

    complete = mod.AzureAgentClient.complete

    def complete_while_rendering(self, messages, tools):
        if threading.current_thread() is not threading.main_thread():
            return complete(self, messages, tools)
        out = {}

        def run():
            try:
                out["value"] = complete(self, messages, tools)
            except BaseException as e:  # noqa: BLE001  (InfrastructureFailure is a BaseException)
                out["error"] = e

        worker = threading.Thread(target=run, name="rua-llm-call", daemon=True)
        worker.start()
        _render_while(worker)
        if "error" in out:
            raise out["error"]
        return out["value"]

    mod.AzureAgentClient.complete = complete_while_rendering
    carb.log_warn(f"[gpt_hooks] installed: redraw while the model thinks; provider errors -> {_LOG}")


builtins._rua_gpt_hooks_sub = (
    omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(_install, name="rua_gpt_hooks")
)
