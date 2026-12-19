"""Unit tests for baybot_tasks.geometry_utils (no ROS needed: `python3 -m pytest baybot_tasks/test`).

A small ray caster builds a fake LaserScan of the practice world, so the whole
LiDAR pipeline (points -> clusters -> segments -> bay) is tested end to end.
"""
import math

import numpy as np
import pytest

from baybot_tasks import geometry_utils as gu

# Practice world walls as 2D segments (inner faces are enough for a 2D scan)
BAY_X0, BAY_DEPTH, BAY_W, T = 1.6, 1.0, 1.2, 0.05
WALLS = [
    # arena (inner faces)
    ((-3, -2.5), (3, -2.5)), ((3, -2.5), (3, 2.5)), ((3, 2.5), (-3, 2.5)), ((-3, 2.5), (-3, -2.5)),
    # bay back wall (front face) and side walls (both faces + end caps)
    ((BAY_X0 + BAY_DEPTH, -BAY_W / 2), (BAY_X0 + BAY_DEPTH, BAY_W / 2)),
    ((BAY_X0, BAY_W / 2), (BAY_X0 + BAY_DEPTH, BAY_W / 2)),
    ((BAY_X0, BAY_W / 2 + T), (BAY_X0 + BAY_DEPTH + T, BAY_W / 2 + T)),
    ((BAY_X0, BAY_W / 2), (BAY_X0, BAY_W / 2 + T)),
    ((BAY_X0, -BAY_W / 2), (BAY_X0 + BAY_DEPTH, -BAY_W / 2)),
    ((BAY_X0, -BAY_W / 2 - T), (BAY_X0 + BAY_DEPTH + T, -BAY_W / 2 - T)),
    ((BAY_X0, -BAY_W / 2), (BAY_X0, -BAY_W / 2 - T)),
]


def ray_cast(pose, n=360, rmax=8.0, noise=0.01, seed=0):
    """Ranges a 360-beam LiDAR at pose (x, y, yaw) would return."""
    rng = np.random.default_rng(seed)
    x, y, yaw = pose
    angles = -math.pi + 2 * math.pi * np.arange(n) / n
    out = np.full(n, np.inf)
    for i, a in enumerate(angles):
        d = np.array([math.cos(yaw + a), math.sin(yaw + a)])
        for p, q in WALLS:
            p, q = np.array(p, float), np.array(q, float)
            e = q - p
            m = np.array([[d[0], -e[0]], [d[1], -e[1]]])
            if abs(np.linalg.det(m)) < 1e-9:
                continue
            t, s = np.linalg.solve(m, p - np.array([x, y]))
            if t > 0.12 and 0 <= s <= 1 and t < out[i]:
                out[i] = t
    out = out + rng.normal(0, noise, n)
    out[out > rmax] = np.inf
    return out, -math.pi, 2 * math.pi / n


def detect(pose):
    ranges, amin, ainc = ray_cast(pose)
    pts, _ = gu.scan_to_points(ranges, amin, ainc, 0.12, 8.0)
    segs = []
    clusters = gu.cluster_points(pts, 0.10, angle_increment=ainc)
    for idx in clusters:
        segs += [s for s in gu.split_and_merge(pts[idx], 0.03) if np.linalg.norm(s[1] - s[0]) >= 0.3]
    return gu.find_bay(segs, free_points=gu.free_ends(pts, clusters))


def test_wrap_and_frames():
    assert gu.wrap_angle(3 * math.pi) == pytest.approx(-math.pi)
    pose = (1.0, 2.0, math.pi / 2)
    wx, wy = gu.to_world(pose, 1.0, 0.0)
    assert (wx, wy) == pytest.approx((1.0, 3.0))
    assert gu.to_local(pose, wx, wy) == pytest.approx((1.0, 0.0))


def test_circle_fit_on_partial_arc():
    a = np.linspace(-0.8, 0.8, 15) + math.pi          # the side facing the sensor
    pts = np.column_stack((2.0 + 0.08 * np.cos(a), 0.5 + 0.08 * np.sin(a)))
    cx, cy, r, rms = gu.fit_circle(pts)
    assert (cx, cy, r) == pytest.approx((2.0, 0.5, 0.08), abs=1e-6)


def test_split_and_merge_finds_corner():
    leg1 = np.column_stack((np.linspace(0, 1, 30), np.zeros(30)))
    leg2 = np.column_stack((np.ones(30), np.linspace(0, 1, 30)))
    segs = gu.split_and_merge(np.vstack((leg1, leg2[1:])), 0.02)
    assert len(segs) == 2


@pytest.mark.parametrize('pose', [(-1.5, -1.0, 0.0), (-0.5, 1.0, -0.3), (0.5, -1.0, 1.5), (-2.5, 2.0, 3.0)])
def test_bay_found_from_several_poses(pose):
    bay = detect(pose)
    assert bay is not None
    wx, wy = gu.to_world(pose, *bay['centre'])
    assert wx == pytest.approx(BAY_X0, abs=0.12)
    assert wy == pytest.approx(0.0, abs=0.12)
    inward_world = gu.wrap_angle(pose[2] + bay['inward_yaw'])
    assert abs(inward_world) < math.radians(8)            # the bay opens towards -x, so inward is +x
    assert bay['width'] == pytest.approx(BAY_W, abs=0.15)


def test_no_false_bay_anywhere():
    """Across a grid of poses the detector is either silent or right - never fooled by room corners."""
    for x in (-2.5, -1.5, -0.5, 0.5):
        for y in (-2.0, -1.0, 0.0, 1.0, 2.0):
            for yaw in (0.0, 1.5, 3.0, -1.5):
                bay = detect((x, y, yaw))
                if bay is None:
                    continue
                wx, wy = gu.to_world((x, y, yaw), *bay['centre'])
                assert abs(wx - BAY_X0) < 0.12 and abs(wy) < 0.12, (x, y, yaw, wx, wy)


def test_find_bay_rejects_walls_seen_from_behind():
    """Outer faces of two bay walls (seen from behind the bay) are not a bay.

    The robot is at the origin, west of a wall at x = 1; a second wall runs east
    from its north end and ends in the open. The 'opening' would face away from
    the robot, so we are behind it.
    """
    back = (np.array([1.0, 0.0]), np.array([1.0, 1.2]), 20)
    side = (np.array([1.0, 1.2]), np.array([2.2, 1.2]), 20)
    free = np.array([[2.2, 1.2]])
    assert gu.find_bay([back, side], free_points=free) is None


def test_find_bay_accepts_same_walls_from_inside():
    """The same corner seen from the open side is still a (one-sided) bay."""
    back = (np.array([1.0, 0.0]), np.array([1.0, 1.2]), 20)
    side = (np.array([1.0, 1.2]), np.array([2.2, 1.2]), 20)
    free = np.array([[2.2, 1.2]])
    # robot moved to the east, in front of the opening
    shift = np.array([3.0, 0.6])
    segs = [(a - shift, b - shift, n) for a, b, n in (back, side)]
    assert gu.find_bay(segs, free_points=free - shift) is not None
