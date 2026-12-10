"""Dump the head camera and object poses of a running RoboDojo episode, via Kit's `--exec`.

Used to draw world points (grasp targets, bowls) on recorded head-camera frames offline.
Reads the USD stage only; writes $SCENE_DUMP (default ~/scene_dump.json) every ~2 s,
so the last write reflects the scene after the episode's reset.

Camera convention (USD): the camera looks along its local -Z axis, with +Y up in the image.
"""

import builtins
import json
import os
import time

import carb
import omni.kit.app
import omni.usd
from pxr import Usd, UsdGeom

_OUT = os.environ.get("SCENE_DUMP", os.path.expanduser("~/scene_dump.json"))
_ENV = "/World/envs/env_0"


def _matrix(prim):
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return [[m[i][j] for j in range(4)] for i in range(4)]  # row-vector convention: p_world = p_local @ M


class _Dump:
    def __init__(self):
        self.last = 0.0
        self.sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(self._tick, name="rua_scene_dump")

    def _tick(self, _e):
        if time.time() - self.last < 2.0:
            return
        self.last = time.time()
        try:
            stage = omni.usd.get_context().get_stage()
            if stage is None or not stage.GetPrimAtPath(_ENV):
                return
            out = {"time": time.time(), "cameras": {}, "objects": {}}
            for prim in Usd.PrimRange(stage.GetPrimAtPath(_ENV)):
                path = str(prim.GetPath())
                if prim.IsA(UsdGeom.Camera):
                    cam = UsdGeom.Camera(prim)
                    out["cameras"][path] = {
                        "world_matrix_rowvec": _matrix(prim),
                        "focal_length": cam.GetFocalLengthAttr().Get(),
                        "horizontal_aperture": cam.GetHorizontalApertureAttr().Get(),
                        "vertical_aperture": cam.GetVerticalApertureAttr().Get(),
                    }
                rel = path[len(_ENV) + 1 :]
                if rel.count("/") == 0 and rel and prim.IsA(UsdGeom.Xformable):
                    out["objects"][rel] = _matrix(prim)[3][:3]
            with open(_OUT + ".tmp", "w") as f:
                json.dump(out, f, indent=1)
            os.replace(_OUT + ".tmp", _OUT)
        except Exception as e:  # noqa: BLE001
            carb.log_warn(f"[scene_dump] {e}")


builtins._rua_scene_dump = _Dump()
carb.log_warn(f"[scene_dump] writing {_OUT}")
