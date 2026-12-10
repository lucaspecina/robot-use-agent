# A fixed program to check our kinematics and gripper in the real simulator (no model).
# Run it with:  RUA_PROGRAM=<this file> bash eval.sh ... (see docs/status.md)
# For each arm: move to a top-down pose, compare OUR forward kinematics with the pose
# the SIMULATOR reports, close and open the gripper, then go home.
# %%
import numpy as np


def fk_vs_sim(arm):
    """mm and deg between our FK of the measured joints and the reported ee_pose."""
    from_obs = robo._obs()["state"]
    q = np.asarray(from_obs[f"{arm}_arm_joint_state"], float)
    pose = np.asarray(from_obs[f"{arm}_ee_pose"], float)
    T = KIN.fk(arm, q)
    mm = float(np.linalg.norm(T[:3, 3] - pose[:3]) * 1000)
    deg = KIN.rotation_error_deg(T[:3, :3], KIN.rot_from_quat(pose[3:]))
    return round(mm, 2), round(deg, 2)


print("task:", robo.task)
print(robo.state())
print("fk vs sim at start (mm, deg):", fk_vs_sim("left"), fk_vs_sim("right"))
robo.show("cam_head")
# %%
for arm, x in (("left", -0.20), ("right", 0.20)):
    m = robo.move_to([x, -0.15, 0.86], arm=arm, pitch=90, yaw=0)
    print(m)
    print("fk vs sim after move (mm, deg):", fk_vs_sim(arm))
    m = robo.move_to([x, -0.15, 0.82], arm=arm, path="line")
    print("line down:", m.reached, m.dist_to_target_m, m.path, m.blocked, m.steps_used)
    print(robo.set_gripper(arm, robo.CLOSE))
    print(robo.set_gripper(arm, robo.OPEN))
    robo.show(f"cam_{arm}_wrist")
# %%
print(robo.home("both"))
print(robo.state())
