"""The bridge between a model that thinks for minutes and a simulator that asks every second.

The problem. RoboDojo's client is a simple loop: send an observation, ask for an
action, execute it, repeat. Each request has a fixed 120 s timeout. Our policy is
the opposite shape: a model writes a cell (that can take minutes), the cell calls
`robo.move_to`, which needs ~20 actions executed one by one, each followed by the
new observation, and only then does the model think again.

The fix: run the episode (the agent loop) in its own thread, and meet the
client halfway through this object:

    client (RoboDojo)                       episode thread (our agent)
    update_obs(obs)  ───────────────►  robo reads it
    get_action()     ◄── action ─────  robo.move_to -> env.step(action), blocks
    (executes it)
    update_obs(obs') ───────────────►  env.step returns obs'
    get_action()     ◄── "wait" ─────  (model thinking: nothing to send yet)
    get_action()     ◄── "wait" ─────  ... asked again every <= 20 s ...
    get_action()     ◄── []      ────  episode finished: client ends it

So the simulator only steps when a primitive sends an action: while the model
thinks, physics is frozen. Same design as PyRUA-Lean's xpolicylab_bridge.py.
"""

from __future__ import annotations

import threading

from .env import EpisodeOver

WAIT = {"rua": "wait"}


class Bridge:
    def __init__(self, poll_s: float = 20.0):
        self.poll_s = poll_s
        self._cond = threading.Condition()
        self._obs: dict | None = None
        self._obs_count = 0
        self._outbox: list[dict] = []
        self._finished = False   # our side is done: answer [] to get_action
        self._over = False       # the benchmark's side is done (or abandoned)
        self.verdict: dict | None = None

    # --- called by the policy server (client requests) -------------------------------------------

    def update_obs(self, obs: dict) -> None:
        with self._cond:
            self._obs = obs
            self._obs_count += 1
            self._cond.notify_all()

    def get_action(self) -> list[dict]:
        """One action, or [] when the episode is finished, or [WAIT] after poll_s seconds."""
        with self._cond:
            self._cond.wait_for(lambda: self._outbox or self._finished or self._over,
                                timeout=self.poll_s)
            if self._outbox:
                return [self._outbox.pop(0)]
            if self._finished or self._over:
                return []
            return [dict(WAIT)]

    def episode_end(self, verdict: dict | None) -> None:
        """The benchmark's verdict arrived (trial_end): the episode is over."""
        with self._cond:
            self.verdict = verdict
            self._over = True
            self._cond.notify_all()

    def abandon(self) -> None:
        """The client reset: whatever runs belongs to an episode that is gone."""
        with self._cond:
            self._over = True
            self._cond.notify_all()

    # --- called by the episode thread (the Env protocol robo uses) -------------------------------

    @property
    def over(self) -> bool:
        return self._over

    def wait_first_observation(self, timeout: float | None = None) -> dict:
        with self._cond:
            self._cond.wait_for(lambda: self._obs is not None or self._over, timeout=timeout)
            if self._obs is None:
                raise EpisodeOver("no observation arrived")
            return self._obs

    def observation(self) -> dict:
        with self._cond:
            if self._obs is None:
                raise EpisodeOver("no observation yet")
            return self._obs

    def step(self, action: dict) -> dict:
        """Hand one action to the client; block until the observation after it arrives."""
        with self._cond:
            if self._over:
                raise EpisodeOver("the episode is over")
            seen = self._obs_count
            self._outbox.append(action)
            self._cond.notify_all()
            self._cond.wait_for(lambda: self._obs_count > seen or self._over)
            if self._obs_count > seen:
                return self._obs
            raise EpisodeOver("the episode ended during the action")

    def finish(self) -> None:
        """Our side is done: the next get_action answers [] and the client ends the episode."""
        with self._cond:
            self._finished = True
            self._cond.notify_all()
