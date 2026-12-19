"""Unit tests for baybot_tasks.vision_utils (no ROS needed).

A tiny ray tracer renders what BayBot's camera would see (floor, yellow strip,
coloured spheres and a cylinder), so the floor-projection maths is checked
against known positions.
"""
import math

import cv2
import numpy as np
import pytest

from baybot_tasks import vision_utils as vu

W, H, HFOV = 640, 480, 1.396
CAM = vu.GroundCamera.from_fov(W, H, HFOV, cam_x=0.13, cam_z=0.37, pitch=0.45)   # as mounted in the URDF


def render(spheres=(), cylinders=(), strip=None):
    """RGB image. spheres: (x, y, r, rgb); cylinders: (x, y, r, h, rgb); strip: (x0, x1, y0, y1)."""
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    d = CAM.rays(us.ravel(), vs.ravel())
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = np.array([CAM.cam_x, 0.0, CAM.cam_z])
    img = np.full((d.shape[0], 3), 200, np.uint8)        # sky / walls: unsaturated grey
    depth = np.full(d.shape[0], np.inf)

    t = np.where(d[:, 2] < 0, -o[2] / d[:, 2], np.inf)  # floor
    hit = np.isfinite(t)
    depth[hit] = t[hit]
    img[hit] = (215, 215, 205)
    if strip is not None:
        p = o + d * np.where(hit, t, 0.0)[:, None]
        x0, x1, y0, y1 = strip
        s = hit & (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)
        img[s] = (255, 217, 0)

    for x, y, r, rgb in spheres:
        c = np.array([x, y, r]) - o
        b = d @ c
        disc = b * b - (c @ c - r * r)
        tt = np.where(disc > 0, b - np.sqrt(np.maximum(disc, 0)), np.inf)
        m = (tt > 0) & (tt < depth)
        depth[m], img[m] = tt[m], rgb
    for x, y, r, h, rgb in cylinders:
        # infinite vertical cylinder intersection, then clip by height
        ox, oy = o[0] - x, o[1] - y
        a = d[:, 0] ** 2 + d[:, 1] ** 2
        b = 2 * (ox * d[:, 0] + oy * d[:, 1])
        cc = ox * ox + oy * oy - r * r
        disc = b * b - 4 * a * cc
        tt = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
        z = o[2] + tt * d[:, 2]
        m = (tt > 0) & (z >= 0) & (z <= h) & (tt < depth)
        depth[m], img[m] = tt[m], rgb
    return img.reshape(H, W, 3)


def test_pixel_ground_roundtrip():
    for x, y in [(0.5, 0.0), (1.2, 0.4), (2.5, -0.8)]:
        u, v = CAM.ground_to_pixel(x, y)
        gx, gy = CAM.pixel_to_ground(u, v)[0]
        assert (gx, gy) == pytest.approx((x, y), abs=1e-6)


def test_red_hue_wraps():
    hsv = cv2.cvtColor(np.array([[[230, 20, 20], [20, 20, 230]]], np.uint8), cv2.COLOR_RGB2HSV)
    m = vu.colour_mask(hsv, [170, 120, 50, 10, 255, 255])
    assert m[0, 0] == 255 and m[0, 1] == 0


def test_image_msg_conversion_bgr():
    rgb = np.random.default_rng(0).integers(0, 255, (4, 5, 3), dtype=np.uint8)
    out = vu.image_msg_to_rgb(rgb[:, :, ::-1].tobytes(), 5, 4, 'bgr8', 15)
    assert np.array_equal(out, rgb)


def test_sphere_position_and_class():
    img = render(spheres=[(1.5, 0.3, 0.15, (217, 25, 25))])
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    blobs = vu.find_blobs(vu.clean_mask(vu.colour_mask(hsv, [170, 120, 50, 10, 255, 255])))
    assert len(blobs) == 1
    gx, gy = CAM.pixel_to_ground(*blobs[0]['bottom'])[0]
    assert gx == pytest.approx(1.5 - 0.0, abs=0.08)          # floor contact is under the centre
    assert gy == pytest.approx(0.3, abs=0.05)
    width = blobs[0]['bbox'][2] * CAM.depth_of(gx, gy) / CAM.fx
    height = CAM.height_at(blobs[0]['bbox'][1], gx, gy)
    assert width == pytest.approx(0.30, abs=0.05)
    assert vu.classify_object(width, height) == 'large_sphere'


def test_small_sphere_and_cylinder_classes():
    img = render(spheres=[(1.0, -0.3, 0.07, (25, 64, 230))],
                 cylinders=[(1.3, 0.4, 0.08, 0.35, (25, 178, 51))])
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    for rng, want in (([100, 120, 40, 130, 255, 255], 'small_sphere'),
                      ([45, 100, 40, 85, 255, 255], 'cylinder')):
        b = vu.find_blobs(vu.clean_mask(vu.colour_mask(hsv, rng)))[0]
        gx, gy = CAM.pixel_to_ground(*b['bottom'])[0]
        width = b['bbox'][2] * CAM.depth_of(gx, gy) / CAM.fx
        height = CAM.height_at(b['bbox'][1], gx, gy)
        assert vu.classify_object(width, height) == want, (want, width, height)


def test_strip_fit():
    img = render(strip=(1.95, 2.05, -0.6, 0.6))             # strip across the view, 2 m ahead
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask = vu.clean_mask(vu.colour_mask(hsv, [20, 120, 100, 35, 255, 255]), kernel=3)
    vs, us = np.nonzero(mask)
    fit = vu.fit_strip(CAM.pixel_to_ground(us, vs))
    assert fit['centre'][0] == pytest.approx(2.0, abs=0.05)
    assert fit['centre'][1] == pytest.approx(0.0, abs=0.05)
    assert abs(math.sin(fit['direction'])) == pytest.approx(1.0, abs=0.02)   # runs along y
    assert fit['length'] == pytest.approx(1.2, abs=0.1)
