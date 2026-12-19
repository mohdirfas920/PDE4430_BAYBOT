"""Pure vision helpers for BayBot (OpenCV + numpy, no ROS), so they can be unit tested.

Contents
    image_msg_to_rgb      - sensor_msgs/Image bytes -> numpy RGB array (no cv_bridge needed)
    colour_mask           - HSV threshold, including hue ranges that wrap past red
    find_blobs            - connected regions of a mask with their pixel geometry
    GroundCamera          - pinhole camera tilted down over a flat floor:
                            pixel <-> point on the floor in base_link
    classify_object       - large sphere / small sphere / cylinder from size and shape
    fit_strip             - centre and direction of the floor strip from its floor points
"""
import math

import cv2
import numpy as np


def image_msg_to_rgb(data, width, height, encoding, step):
    """Convert the raw bytes of a sensor_msgs/Image into an (h, w, 3) RGB uint8 array."""
    buf = np.frombuffer(bytes(data), dtype=np.uint8)
    channels = 4 if encoding in ('rgba8', 'bgra8') else 3
    img = buf.reshape(height, step)[:, :width * channels].reshape(height, width, channels)
    if encoding == 'bgr8':
        img = img[:, :, ::-1]
    elif encoding == 'rgba8':
        img = img[:, :, :3]
    elif encoding == 'bgra8':
        img = img[:, :, 2::-1]
    elif encoding != 'rgb8':
        raise ValueError(f'unsupported image encoding {encoding}')
    return np.ascontiguousarray(img)


def colour_mask(hsv, rng):
    """Binary mask for an OpenCV HSV image (H 0-180, S and V 0-255).

    rng = [h_min, s_min, v_min, h_max, s_max, v_max]. If h_min > h_max the hue
    range wraps around 180 (needed for red).
    """
    h0, s0, v0, h1, s1, v1 = [int(v) for v in rng]
    if h0 <= h1:
        return cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
    a = cv2.inRange(hsv, (h0, s0, v0), (180, s1, v1))
    b = cv2.inRange(hsv, (0, s0, v0), (h1, s1, v1))
    return cv2.bitwise_or(a, b)


def clean_mask(mask, kernel=5):
    """Remove speckle noise and fill small holes (open, then close)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def find_blobs(mask, min_area=150):
    """Connected regions of a binary mask, largest first.

    Each blob is a dict: area, bbox (u0, v0, w, h), centroid (u, v),
    bottom (u, v) = lowest pixel row at the blob's centre column (the floor contact),
    touches_bottom / touches_side flags (blob is cut by the image border).
    """
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h_img, w_img = mask.shape[:2]
    blobs = []
    for i in range(1, n):
        u0, v0, w, h, area = stats[i]
        if area < min_area:
            continue
        cu = int(round(cents[i][0]))
        col = np.where(labels[v0:v0 + h, cu] == i)[0]
        v_bottom = int(v0 + col.max()) if col.size else int(v0 + h - 1)
        blobs.append({
            'area': int(area),
            'bbox': (int(u0), int(v0), int(w), int(h)),
            'centroid': (float(cents[i][0]), float(cents[i][1])),
            'bottom': (float(cu), float(v_bottom)),
            'touches_bottom': v0 + h >= h_img - 2,
            'touches_side': u0 <= 1 or u0 + w >= w_img - 1,
        })
    blobs.sort(key=lambda b: -b['area'])
    return blobs


class GroundCamera:
    """A pinhole camera at (cam_x, 0, cam_z) in base_link, pitched down by `pitch`.

    base_link here means the frame on the floor under the axle (base_footprint):
    cam_z is the camera height above the floor.
    """

    def __init__(self, fx, fy, cx, cy, cam_x, cam_z, pitch):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.cam_x, self.cam_z, self.pitch = cam_x, cam_z, pitch
        c, s = math.cos(pitch), math.sin(pitch)
        # Rotation from the camera "body" frame (x fwd, y left, z up) to base_link
        self.R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    @classmethod
    def from_fov(cls, width, height, hfov, cam_x, cam_z, pitch):
        """Square pixels, principal point in the middle, horizontal field of view hfov."""
        f = (width / 2.0) / math.tan(hfov / 2.0)
        return cls(f, f, width / 2.0, height / 2.0, cam_x, cam_z, pitch)

    def rays(self, u, v):
        """Unit-free ray directions in base_link for pixel arrays u, v (shape (N, 3))."""
        u = np.atleast_1d(np.asarray(u, float))
        v = np.atleast_1d(np.asarray(v, float))
        d_cam = np.column_stack((np.ones_like(u), -(u - self.cx) / self.fx, -(v - self.cy) / self.fy))
        return d_cam @ self.R.T

    def pixel_to_ground(self, u, v):
        """Floor point (x, y) in base_link for each pixel; NaN where the ray misses the floor."""
        d = self.rays(u, v)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(d[:, 2] < -1e-6, self.cam_z / -d[:, 2], np.nan)
        x = self.cam_x + t * d[:, 0]
        y = t * d[:, 1]
        return np.column_stack((x, y))

    def ground_to_pixel(self, x, y, z=0.0):
        """Project a point in base_link (height z above the floor) to pixel (u, v)."""
        p = np.array([x - self.cam_x, y, z - self.cam_z])
        q = self.R.T @ p                     # into the camera body frame
        if q[0] <= 1e-6:
            return None
        return self.cx - self.fx * q[1] / q[0], self.cy - self.fy * q[2] / q[0]

    def depth_of(self, x, y, z=0.0):
        """Distance along the optical axis to a point in base_link."""
        q = self.R.T @ np.array([x - self.cam_x, y, z - self.cam_z])
        return float(q[0])

    def height_at(self, v_top, x, y):
        """Height above the floor where pixel row v_top meets a vertical line at (x, y)."""
        d = self.rays(self.cx, v_top)[0]
        horiz = math.hypot(x - self.cam_x, y)
        slope = d[2] / math.hypot(d[0], d[1])
        return self.cam_z + slope * horiz


def classify_object(width, height, large_min_width=0.20, cylinder_aspect=1.5):
    """Name an object from its estimated width and height (metres).

    Upright cylinders are taller than they are wide; spheres are about as tall
    as wide, and are split into large/small by width.
    """
    if width <= 0:
        return 'object'
    if height / width >= cylinder_aspect:
        return 'cylinder'
    return 'large_sphere' if width >= large_min_width else 'small_sphere'


def fit_strip(points):
    """Centre, direction (rad) and visible length of a strip from its floor points (N, 2)."""
    pts = points[np.all(np.isfinite(points), axis=1)]
    if len(pts) < 10:
        return None
    c = pts.mean(axis=0)
    _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    d = vt[0]
    t = (pts - c) @ d
    length = float(t.max() - t.min())
    # How line-like it is: ratio of spread along vs across
    elongation = float(s[0] / max(s[1], 1e-6))
    return {'centre': (float(c[0]), float(c[1])), 'direction': math.atan2(d[1], d[0]),
            'length': length, 'elongation': elongation}
