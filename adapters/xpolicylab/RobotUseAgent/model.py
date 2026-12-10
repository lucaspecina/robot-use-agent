"""Policy-server side of the RobotUseAgent adapter (runs in our policy env).

There are no weights. The "model" is an episode of our agent, run in a thread:
XPolicyLab's calls reach it through a Bridge (robot_use_agent/benchmarks/robodojo/bridge.py).
`reset` ends whatever was running; the first observation after it starts the next episode.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from XPolicyLab.model_template import ModelTemplate

from robot_use_agent.agent.loop import LoopConfig
from robot_use_agent.benchmarks.robodojo.bridge import Bridge
from robot_use_agent.llm.client import LLMClient


def _hold(obs: dict) -> dict:
    """An action that keeps every joint and gripper where the observation has them."""
    state = obs.get("state") or {}
    return {k: [float(v) for v in getattr(val, "tolist", lambda val=val: val)()]
            for k, val in state.items() if k.endswith(("arm_joint_state", "ee_joint_state"))}


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict) -> None:
        super().__init__()
        self.cfg = dict(model_cfg or {})
        if self.cfg.get("action_type") not in (None, "joint"):
            raise ValueError("RobotUseAgent sends joint targets: action_type must be 'joint'")
        self.poll_s = float(self.cfg.get("poll_s") or 20.0)
        self.wrap_up_s = float(self.cfg.get("wrap_up_s") or 30.0)
        self.result_dir = Path(self.cfg.get("result_dir") or "results").resolve()
        # XPolicyLab's wiring check (EVAL_ENV_TYPE=debug): no simulator, no task: hold still
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
        self.bridge = Bridge(self.poll_s)
        self._episode: threading.Thread | None = None
        self._out: Path | None = None
        self._seen: dict = {}
        self._segmenter = None if self.debug else self._load_segmenter()

    def _load_segmenter(self):
        if str(self.cfg.get("segmenter") or "sam3") == "none":
            return None
        from robot_use_agent.perception.sam3 import Sam3Segmenter

        return Sam3Segmenter(device=str(self.cfg.get("sam3_device") or "cuda"))

    # --- what XPolicyLab's policy server calls ------------------------------------------------

    def reset(self) -> None:
        if self.debug:
            self._seen = {}
            return
        self.bridge.abandon()           # whatever ran belongs to an episode that's gone
        self.bridge = Bridge(self.poll_s)
        self._episode = None

    def update_obs(self, obs: dict) -> None:
        if self.debug:
            self._seen = obs
            return
        first = self._episode is None
        self.bridge.update_obs(obs)
        if first:
            info = (obs.get("additional_info") or {}).get("rua") or {}
            name = f"{info.get('task_name', 'task')}_l{info.get('layout', 0)}_s{info.get('eval_seed', 0)}"
            self._out = self.result_dir / f"{name}-{int(time.time())}"
            self._episode = threading.Thread(target=self._play, args=(self.bridge, self._out),
                                             name="rua-episode", daemon=True)
            self._episode.start()

    def get_action(self) -> list[dict]:
        if self.debug:
            return [_hold(self._seen)]
        return self.bridge.get_action()

    def on_trial_end(self, result: dict | None = None) -> bool:
        """The benchmark's verdict (sent by deploy.py once the episode is over)."""
        if self.debug:
            return True
        bridge, episode = self.bridge, self._episode
        bridge.episode_end(result)
        if episode is not None and episode is not threading.current_thread():
            episode.join(self.wrap_up_s)   # keep far below the client's 120 s timeout
        if self._out is not None:
            from robot_use_agent.agent.record import EpisodeRecorder
            try:
                EpisodeRecorder(self._out).add_verdict(result or {})
            except Exception as exc:  # noqa: BLE001 - the trial stands either way
                print(f"[RobotUseAgent] could not record the verdict: {exc}", flush=True)
        return True

    def update_obs_batch(self, obs_list):
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    def get_action_batch(self, env_idx_list=None):
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    # --- the episode --------------------------------------------------------------------------

    def _play(self, bridge: Bridge, out: Path) -> None:
        from robot_use_agent.benchmarks.robodojo.episode import play, play_program

        try:
            program = self.cfg.get("program") or os.environ.get("RUA_PROGRAM")
            if program:  # a fixed program instead of the model (no LLM calls)
                text = Path(program).expanduser().read_text()
                summary = play_program(bridge, out, text, segmenter=self._segmenter)
                print(f"[RobotUseAgent] program done: {summary} ({out})", flush=True)
                return
            llm = LLMClient(model=self.cfg.get("model") or None,
                            max_completion_tokens=int(self.cfg.get("max_completion_tokens") or 8192),
                            reasoning_effort=self.cfg.get("reasoning_effort") or None)
            config = LoopConfig(max_cells=int(self.cfg.get("max_cells") or 100),
                                budget_s=float(self.cfg.get("budget_s") or 5400),
                                nudges=int(self.cfg.get("nudges") or 20))
            summary = play(bridge, out, llm, config, segmenter=self._segmenter)
            print(f"[RobotUseAgent] episode done: {summary} ({out})", flush=True)
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"[RobotUseAgent] episode failed: {exc}", flush=True)
        finally:
            bridge.finish()   # the client must never wait for an action that won't come
