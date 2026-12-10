import numpy as np

from robot_use_agent.perception.camera import TABLE_Z, head_camera, wrist_camera

LEFT_HOME_EE = [-0.2995, -0.3523, 0.9215, 0.7071068, 0, 0, 0.7071068]


def test_head_camera_looks_forward_and_60_degrees_down():
    cam = head_camera()
    axis = -cam.rotation[:, 2]
    np.testing.assert_allclose(axis, [0, 0.5, -np.sin(np.radians(60))], atol=1e-9)


def test_wrist_camera_matches_simulator_at_home():
    # values PyRUA-Lean read from the simulator (tests/test_robodojo_sight.py:117-124)
    cam = wrist_camera("left", LEFT_HOME_EE)
    np.testing.assert_allclose(cam.position, [-0.299554, -0.267458, 0.97244], atol=2e-4)
    np.testing.assert_allclose(cam.rotation, [[1, 0, 0], [0, 0.5, -0.866], [0, 0.866, 0.5]],
                               atol=1e-3)


def test_project_and_back_project_round_trip():
    cam = head_camera()
    point = np.array([[0.05, 0.10, TABLE_Z]])
    rows, cols, depth = cam.project(point)
    assert depth[0] > 0
    back, valid = cam.on_plane(rows, cols)
    assert valid[0]
    np.testing.assert_allclose(back, point, atol=1e-9)


def test_principal_point_ray_is_optical_axis():
    cam = head_camera()
    d = cam.rays(np.array([240.0]), np.array([320.0]))[0]
    np.testing.assert_allclose(d / np.linalg.norm(d), -cam.rotation[:, 2], atol=1e-12)
