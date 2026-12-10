"""Scene snapshot "policy": saves the first camera frames of each episode and holds still.

Not a real policy. It exists to look at RoboDojo task layouts: RoboDojo has no preview
tool, so we run an episode with this adapter and keep the first observation's images.
Copied from XPolicyLab's demo_policy; only update_obs / reset changed.
Images go to $SNAPSHOT_DIR (default ~/snapshots) as <task>_<camera>.png.
"""
import os

import cv2
import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_batch_size, get_action_dim, get_robot_state_schema


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.model_cfg = model_cfg
        self.task_name = model_cfg.get("task_name") or "task"
        self.action_type = model_cfg["action_type"]
        self.env_cfg_type = model_cfg["env_cfg_type"]
        self.action_dim = get_action_dim(self.env_cfg_type, self.action_type)
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.batch_size = get_batch_size(self.env_cfg_type)
        self.out_dir = os.path.expanduser(os.environ.get("SNAPSHOT_DIR", "~/snapshots"))
        os.makedirs(self.out_dir, exist_ok=True)
        self.saved = False

    def _save(self, obs):
        for cam, data in obs.get("vision", {}).items():
            rgb = np.asarray(data["color"])
            # cv2.imwrite expects BGR; the observation is RGB (XPolicyLab decodes to RGB).
            cv2.imwrite(os.path.join(self.out_dir, f"{self.task_name}_{cam}.png"), rgb[..., ::-1])
        open(os.path.join(self.out_dir, f"{self.task_name}.done"), "w").close()
        print(f"[snapshot] saved {self.task_name} to {self.out_dir}", flush=True)

    def update_obs(self, obs):
        if not self.saved:
            self._save(obs)
            self.saved = True

    def update_obs_batch(self, obs_list):
        if not self.saved and obs_list:
            self._save(obs_list[0])
            self.saved = True

    def get_action(self):
        schema = get_robot_state_schema(self.action_type, self.robot_action_dim_info)
        action = {key: np.zeros(width, dtype=np.float32) for key, width in schema.items()}
        return [action]

    def get_action_batch(self, env_idx_list=None):
        batch_size = len(env_idx_list) if env_idx_list is not None else self.batch_size
        return [self.get_action() for _ in range(batch_size)]

    def reset(self):
        self.saved = False
