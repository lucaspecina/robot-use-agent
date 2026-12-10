"""Client side of the RobotUseAgent adapter: runs INSIDE RoboDojo's eval client (Isaac Sim env).

Keep this file stdlib-only: it is imported in the simulator's environment, not ours.

The loop is demo_policy's, with three changes, all because our policy is a program
a model writes while the episode runs (same as PyRUA-Lean's deploy.py):

- `get_action` is asked again while it answers "wait" (the model is thinking; each
  request must stay under the client's fixed 120 s timeout);
- an empty answer means the program finished: the episode ends there;
- every observation carries the step count and limit (`additional_info["rua"]`),
  which the robot needs to budget its motions. The verdict goes back via `trial_end`.

What we read from the simulator object: the step count, the step limit, the task
name, the eval seed and the layout index. Nothing else: no object poses, no success
flag during the episode.
"""

from __future__ import annotations


def _status(task_env, env_idx: int = 0) -> dict:
    info: dict = {}
    taken = getattr(task_env, "take_action_cnt", None)
    try:
        info["step"] = int(taken[env_idx])
    except (TypeError, IndexError, ValueError):
        if isinstance(getattr(task_env, "episode_step", None), int):
            info["step"] = task_env.episode_step
    for name in ("step_lim", "episode_step_limit"):
        try:
            info["step_limit"] = int(getattr(task_env, name))
            break
        except (TypeError, ValueError, AttributeError):
            continue
    for name in ("task_name", "eval_seed"):
        value = getattr(task_env, name, None)
        if value is not None:
            info[name] = value
    seeds = getattr(task_env, "env_seeds", None)
    try:
        info["layout"] = int(seeds[env_idx])
    except (TypeError, IndexError, ValueError):
        pass
    return info


def _waiting(actions) -> bool:
    return (isinstance(actions, (list, tuple)) and len(actions) == 1
            and isinstance(actions[0], dict) and actions[0].get("rua") == "wait")


def _end_as_it_stands(task_env) -> None:
    """End an episode the program finished early: RoboDojo then records it.

    If the success check already fired, the episode is already over (a success).
    Otherwise clearing the flag makes is_episode_end() close it as a failure, keeping
    the partial-progress score: stopping early is never better than solving it.
    """
    if task_env.is_episode_end() or not hasattr(task_env, "success"):
        return
    running = (task_env.get_running_env_idx_list()
               if hasattr(task_env, "get_running_env_idx_list") else [0])
    for env_idx in running:
        task_env.success[env_idx] = False
    task_env.is_episode_end()


def eval_one_episode(TASK_ENV, model_client) -> None:
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            info = dict(obs.get("additional_info") or {})
            info["rua"] = _status(TASK_ENV)
            obs["additional_info"] = info
            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            while _waiting(actions):
                actions = model_client.call(func_name="get_action")
            if not actions:
                break  # the program finished
            for action in actions:
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end():
                    break
    finally:
        _end_as_it_stands(TASK_ENV)
        verdict = dict(_status(TASK_ENV))
        try:
            verdict["success"] = bool(TASK_ENV.success[0])
        except (TypeError, IndexError, AttributeError):
            verdict["success"] = False
        try:
            model_client.call(func_name="trial_end", obs=verdict)
        except Exception as exc:  # noqa: BLE001 - the trial stands whether or not it was heard
            print(f"[RobotUseAgent] the verdict did not reach the policy server: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV, model_client) -> None:
    if int(getattr(TASK_ENV, "num_envs", 1) or 1) > 1:
        raise RuntimeError("RobotUseAgent drives one environment: keep eval_batch: false")
    eval_one_episode(TASK_ENV, model_client)
