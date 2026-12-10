import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from synthetic import box_mask

from robot_use_agent.perception.camera import TABLE_Z, head_camera, wrist_camera
from robot_use_agent.perception.locate import View, measure

LEFT_HOME_EE = [-0.2995, -0.3523, 0.9215, 0.7071068, 0, 0, 0.7071068]


def test_ee_pose_convention_matches_home():
    # at home the grasp point is 0.145 m ahead of the link, pointing away from the robot
    pose = ee_pose_for([-0.2995, -0.3523 + 0.145, 0.9215], pitch=0.0)
    np.testing.assert_allclose(pose, LEFT_HOME_EE, atol=1e-6)


def ee_pose_for(grasp_xyz, pitch=90.0, yaw=0.0, roll=0.0, tcp=0.145):
    """The end-effector link pose that puts the grasp point at grasp_xyz.

    Orientation R = Rz(90 + yaw) Ry(pitch) Rx(roll) (PyRUA-Lean's convention); the
    grasp point is 0.145 m along the link's x axis.
    """
    R = Rotation.from_euler("ZYX", [90 + yaw, pitch, roll], degrees=True)
    link = np.asarray(grasp_xyz) - tcp * R.as_matrix()[:, 0]
    x, y, z, w = R.as_quat()
    return [*link, w, x, y, z]


def views_of_box(center, size, yaw=0.0, wrist_above=True):
    """Head view, plus the left wrist camera 9 cm above the box pointing down."""
    cams = [head_camera()]
    if wrist_above:
        grasp = [center[0], center[1], TABLE_Z + size[2] + 0.09]
        cams.append(wrist_camera("left", ee_pose_for(grasp)))
    return [View(c, box_mask(c, center, size, yaw)) for c in cams]


@pytest.mark.parametrize("center,size,yaw", [
    ((0.05, 0.0), (0.04, 0.04, 0.05), 0.0),
    ((-0.10, 0.10), (0.08, 0.03, 0.03), 30.0),
    ((0.15, -0.05), (0.05, 0.05, 0.12), 0.0),
])
def test_box_with_several_views(center, size, yaw):
    head, *wrists = views_of_box(center, size, yaw)
    assert head.mask.sum() > 50 and all(w.mask.sum() > 50 for w in wrists)
    m = measure(head, wrists)
    assert m is not None and m.views >= 2
    assert abs(m.height_m - size[2]) < 0.006
    np.testing.assert_allclose(m.center_xyz[:2], center, atol=0.005)
    assert abs(m.length_m - max(size[:2])) < 0.008
    assert abs(m.width_m - min(size[:2])) < 0.008
    if size[0] != size[1]:
        assert abs(((m.long_axis_deg - yaw) + 90) % 180 - 90) < 5


def test_one_view_gives_a_height_guess_close_for_a_box():
    head, = views_of_box((0.05, 0.0), (0.04, 0.04, 0.05), wrist_above=False)
    m = measure(head, [])
    assert m is not None and m.views == 1 and m.match is None
    assert abs(m.height_m - 0.05) < 0.01
    np.testing.assert_allclose(m.center_xyz[:2], (0.05, 0.0), atol=0.008)


def test_flat_object_on_table():
    head, *wrists = views_of_box((0.0, 0.05), (0.06, 0.06, 0.004))
    m = measure(head, wrists)
    assert m is not None
    assert m.height_m < 0.01
    np.testing.assert_allclose(m.center_xyz[:2], (0.0, 0.05), atol=0.005)


def test_empty_mask_is_none():
    head = View(head_camera(), np.zeros((480, 640), bool))
    assert measure(head, []) is None
