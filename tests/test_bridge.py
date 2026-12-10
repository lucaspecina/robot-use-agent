"""The bridge between the episode thread and RoboDojo's client loop, with a fake simulator.

`client_loop` mirrors our deploy.py: update_obs, ask for actions (again while told to
wait), execute, until the policy answers [] or the episode ends.
"""

import threading

from robot_use_agent.benchmarks.robodojo.bridge import WAIT, Bridge
from robot_use_agent.benchmarks.robodojo.env import EpisodeOver, FakeEnv
from robot_use_agent.benchmarks.robodojo.robot import RoboDojoRobot


def client_loop(bridge, sim, log):
    while not sim.over:
        bridge.update_obs(sim.observation())
        actions = bridge.get_action()
        while actions == [WAIT]:
            log.append("wait")
            actions = bridge.get_action()
        if not actions:
            log.append("finished")
            break
        for a in actions:
            sim.step(a)
    bridge.episode_end({"success": False, "step": sim.step_count})


def run(program, sim, poll_s=0.05):
    bridge = Bridge(poll_s=poll_s)
    log, out = [], {}
    client = threading.Thread(target=client_loop, args=(bridge, sim, log))
    client.start()

    def episode():
        bridge.wait_first_observation(timeout=5)
        robo = RoboDojoRobot(bridge)
        try:
            out["result"] = program(robo)
        except EpisodeOver as exc:
            out["over"] = str(exc)
        bridge.finish()

    worker = threading.Thread(target=episode)
    worker.start()
    worker.join(30)
    client.join(30)
    assert not worker.is_alive() and not client.is_alive()
    return out, log, bridge


def test_motion_through_the_bridge_moves_the_simulator():
    sim = FakeEnv()
    out, log, bridge = run(lambda robo: robo.move_to([0.15, -0.1, 0.9], arm="right", pitch=90), sim)
    m = out["result"]
    assert m.reached and m.steps_used == sim.step_count > 0
    assert log[-1] == "finished" and bridge.verdict["step"] == sim.step_count


def test_thinking_produces_waits_and_freezes_the_simulator():
    import time

    sim = FakeEnv()

    def program(robo):
        before = sim.step_count
        time.sleep(0.3)   # "the model is thinking"
        assert sim.step_count == before   # nothing moved meanwhile
        return robo.set_gripper("left", robo.CLOSE)

    out, log, _ = run(program, sim)
    assert "wait" in log and out["result"].commanded == "closed"


def test_budget_end_reaches_the_episode_thread():
    sim = FakeEnv(step_limit=5)
    out, log, bridge = run(lambda robo: robo.move_to([0.15, -0.1, 0.9], arm="right", pitch=90), sim)
    assert sim.step_count == 5 and bridge.over
    assert not out["result"].reached


def test_probe_program_runs_through_the_bridge(tmp_path):
    from pathlib import Path

    from robot_use_agent.benchmarks.robodojo.episode import play_program

    sim = FakeEnv(step_limit=1000)
    bridge = Bridge(poll_s=0.05)
    client = threading.Thread(target=client_loop, args=(bridge, sim, []))
    client.start()
    program = (Path(__file__).parents[1] / "scripts/programs/probe_motion.py").read_text()
    summary = play_program(bridge, tmp_path, program)
    client.join(30)
    assert summary["cells"] == 3 and summary["steps"] > 50
    out1 = (tmp_path / "cells" / "cell_001.out.txt").read_text()
    assert "fk vs sim at start (mm, deg): (0.0, 0.0) (0.0, 0.0)" in out1
    out2 = (tmp_path / "cells" / "cell_002.out.txt").read_text()
    assert "error=None" in out2 and "line down: True" in out2
    assert "reached=True" in (tmp_path / "cells" / "cell_003.out.txt").read_text()
