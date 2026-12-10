"""Our kinematics must give the same answers as PyRUA-Lean's (the baseline copies it).

Loads their module straight from the clone in third_party/ (skipped when it isn't there).
"""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from robot_use_agent.kinematics import arx_x5 as ours

THEIRS = (Path(__file__).resolve().parents[1]
          / "third_party/pyrua-lean/src/pyrualean/hosts/robodojo_kinematics.py")


@pytest.fixture(scope="module")
def theirs():
    if not THEIRS.exists():
        pytest.skip("PyRUA-Lean is not cloned in third_party/")
    names = ("pyrualean", "pyrualean.hosts", "pyrualean.robodojo", "pyrualean.hosts.robodojo_kinematics")
    saved = {k: sys.modules.get(k) for k in names}
    for name in ("pyrualean", "pyrualean.hosts"):   # their one package import: TCP_OFFSET
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        sys.modules[name] = pkg
    stub = types.ModuleType("pyrualean.robodojo")
    stub.TCP_OFFSET = ours.TCP_OFFSET
    sys.modules["pyrualean.robodojo"] = stub
    spec = importlib.util.spec_from_file_location("pyrualean.hosts.robodojo_kinematics", THEIRS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module   # dataclasses look their module up here
    spec.loader.exec_module(module)
    yield module
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


def _cases(n=60):
    rng = np.random.default_rng(1)
    lo, hi = ours.JOINT_LIMITS[:, 0], ours.JOINT_LIMITS[:, 1]
    for i in range(n):
        current = rng.uniform(lo, hi)
        goal = np.clip(current + rng.normal(0, 0.5, 6), lo, hi)
        yield ("left", "right")[i % 2], current, goal


def _pose(xyz, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def test_same_ik_answers(theirs):
    for arm, current, goal in _cases():
        T = ours.fk(arm, goal)
        assert np.allclose(T, theirs.fk(arm, goal), atol=1e-12)
        xyz, R = ours.tcp(T), T[:3, :3]
        a = ours.best_solution(arm, xyz, R, current)
        b = theirs.best_solution(arm, _pose(xyz, R), current)
        assert np.allclose(a.q, b.q, atol=1e-9)
        assert (a.ok, a.collides) == (b.ok, b.collides)


def test_same_straight_lines(theirs):
    for arm, _, start in _cases():
        T = ours.fk(arm, start)
        target = ours.tcp(T) + [0, 0, 0.05]
        wa, why_a = ours.line_path(arm, start, target, T[:3, :3])
        wb, why_b = theirs.line_path(arm, start, _pose(target, T[:3, :3]))
        assert len(wa) == len(wb) and (why_a is None) == (why_b is None)
        if wa:
            assert np.allclose(wa, wb, atol=1e-6)
