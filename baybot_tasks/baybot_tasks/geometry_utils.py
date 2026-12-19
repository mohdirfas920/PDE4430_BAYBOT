"""Pure geometry helpers for BayBot (no ROS imports, so they can be unit tested).

Contents
    wrap_angle, yaw_from_quaternion, to_world, to_local   - frames and angles
    scan_to_points                                         - LaserScan -> 2D points
    cluster_points                                         - split a scan into objects
    fit_line, split_and_merge                              - straight wall segments
    free_ends                                              - ends of walls we can see past
    fit_circle                                             - round objects in the scan
    find_bay                                               - three walls with one opening
"""
import math

import numpy as np


# ---------------------------------------------------------------- angles / frames

def wrap_angle(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quaternion(x, y, z, w):
    """Heading (rotation about z) of a quaternion."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def to_world(pose, px, py):
    """Point (px, py) in the robot frame -> world (odom) frame. pose = (x, y, yaw)."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * px - s * py, y + s * px + c * py


def to_local(pose, wx, wy):
    """Point (wx, wy) in the world frame -> robot frame. pose = (x, y, yaw)."""
    x, y, yaw = pose
    dx, dy = wx - x, wy - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


# ---------------------------------------------------------------- LiDAR

def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max, x_offset=0.0):
    """Convert LaserScan ranges into an (N, 2) array of x, y points.

    Invalid returns (inf, nan, outside [range_min, range_max]) are dropped.
    Returns (points, angles) with the angle of each kept beam, in scan order.
    """
    r = np.asarray(ranges, dtype=float)
    a = angle_min + angle_increment * np.arange(r.size)
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    r, a = r[ok], a[ok]
    pts = np.column_stack((r * np.cos(a) + x_offset, r * np.sin(a)))
    return pts, a


def cluster_points(points, gap=0.10, wrap=True, angle_increment=None, k=3.0):
    """Group consecutive scan points: a new cluster starts where neighbours are far apart.

    The allowed jump is `gap`, widened with range when `angle_increment` is given
    (neighbouring beams on a distant wall are further apart: gap + k * r * dtheta).
    With wrap=True the last and first clusters are joined if they touch
    (a 360 degree scan starts and ends behind the robot).
    Returns a list of index arrays into `points`.
    """
    n = len(points)
    if n == 0:
        return []
    d = np.linalg.norm(np.diff(points, axis=0), axis=1)
    limit = np.full(d.shape, gap)
    if angle_increment is not None:
        r = np.linalg.norm(points, axis=1)
        limit = gap + k * np.minimum(r[:-1], r[1:]) * abs(angle_increment)
    breaks = np.where(d > limit)[0] + 1
    groups = np.split(np.arange(n), breaks)
    if wrap and len(groups) > 1 and np.linalg.norm(points[-1] - points[0]) <= gap:
        groups[0] = np.concatenate((groups[-1], groups[0]))
        groups.pop()
    return groups


def fit_line(points):
    """Total-least-squares line through points.

    Returns (centroid, unit direction, rms perpendicular error).
    """
    c = points.mean(axis=0)
    q = points - c
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]])
    rms = float(np.sqrt(np.mean((q @ normal) ** 2)))
    return c, direction, rms


def _point_line_distance(points, a, b):
    """Perpendicular distance of each point to the infinite line through a and b."""
    ab = b - a
    n = np.linalg.norm(ab)
    if n < 1e-9:
        return np.linalg.norm(points - a, axis=1)
    return np.abs(ab[0] * (points[:, 1] - a[1]) - ab[1] * (points[:, 0] - a[0])) / n


def split_and_merge(points, threshold=0.03, min_points=5, merge_angle_deg=6.0):
    """Split an ordered cluster into straight segments, then merge collinear neighbours.

    Split: a piece is cut at the point farthest from the chord between its ends
    until every piece is within `threshold` of a straight line.
    Merge: neighbouring pieces whose directions differ by less than
    `merge_angle_deg` and that still fit one line are joined again (noise can
    cause needless splits on a long wall).
    Each segment is returned as (start_xy, end_xy, n_points), with the ends
    projected onto the best-fit line so corners are clean.
    """
    pieces = []     # (first, last) indices into points, inclusive

    def split(i0, i1):
        if i1 - i0 + 1 < min_points:
            return
        p = points[i0:i1 + 1]
        dist = _point_line_distance(p, p[0], p[-1])
        k = int(np.argmax(dist))
        if dist[k] > threshold and 0 < k < len(p) - 1:
            split(i0, i0 + k)
            split(i0 + k, i1)
        else:
            pieces.append((i0, i1))

    split(0, len(points) - 1)

    def direction(i0, i1):
        return fit_line(points[i0:i1 + 1])[1]

    merged = []
    cos_merge = math.cos(math.radians(merge_angle_deg))
    for piece in pieces:
        if merged and merged[-1][1] >= piece[0] - 1:
            prev = merged[-1]
            if abs(direction(*prev) @ direction(*piece)) > cos_merge:
                _, _, rms = fit_line(points[prev[0]:piece[1] + 1])
                if rms < threshold:
                    merged[-1] = (prev[0], piece[1])
                    continue
        merged.append(piece)

    segments = []
    for i0, i1 in merged:
        p = points[i0:i1 + 1]
        c, d, _ = fit_line(p)
        t0, t1 = (p[0] - c) @ d, (p[-1] - c) @ d
        segments.append((c + t0 * d, c + t1 * d, len(p)))
    return segments


def free_ends(points, clusters, jump=0.3):
    """Cluster end points where the scan jumps FARTHER away (we can see past them).

    These are the visible free ends of objects and walls, e.g. the open end of a
    bay side wall. An end hidden behind something nearer is not free.
    Returns an (M, 2) array.
    """
    if len(clusters) < 2:
        return np.zeros((0, 2))
    r = np.linalg.norm(points, axis=1)
    out = []
    n = len(clusters)
    for k, idx in enumerate(clusters):
        first, last = idx[0], idx[-1]
        prev_last = clusters[(k - 1) % n][-1]
        next_first = clusters[(k + 1) % n][0]
        if r[prev_last] > r[first] + jump:
            out.append(points[first])
        if r[next_first] > r[last] + jump:
            out.append(points[last])
    return np.array(out).reshape(-1, 2)


def fit_circle(points):
    """Algebraic (Kasa) circle fit. Works on the partial arc a LiDAR sees.

    Returns (cx, cy, radius, rms) or None if the fit is degenerate.
    """
    if len(points) < 3:
        return None
    x, y = points[:, 0], points[:, 1]
    a = np.column_stack((x, y, np.ones_like(x)))
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    rms = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2)))
    return cx, cy, r, rms


# ---------------------------------------------------------------- bay finder

def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def find_bay(segments, min_width=0.6, max_width=2.5, min_side=0.3,
             corner_tol=0.25, perp_tol_deg=20.0, single_side_penalty=0.3,
             free_points=None, free_tol=0.15, max_depth=2.0):
    """Look for a loading bay: a back wall with two side walls perpendicular to it.

    segments: list of (start_xy, end_xy, n) from split_and_merge (robot frame).
    The side walls must start near opposite ends of the back wall and both
    point the same way; that way is out of the bay, towards the opening.
    One side wall is accepted too (with a score penalty): seen from an angle,
    the far side wall is usually hidden, and seen head-on both are edge-on.

    free_points (from free_ends) rejects room corners: a bay side wall ENDS in
    the open, so its far end must be a free end of the scan.

    Returns None, or a dict with
        centre      (x, y) of the opening (middle of the gap between the side walls' far ends)
        inward_yaw  heading that points INTO the bay
        width       back wall length (~ opening width)
        depth       longest visible side wall
        walls       the segments used (back wall first, then one or two side walls)
        score       smaller is better (corner gaps + angle errors)
    """
    segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b, *_ in segments]
    lengths = [np.linalg.norm(b - a) for a, b in segs]
    cos_perp = math.sin(math.radians(perp_tol_deg))    # |cos| of angle to back wall must be below this
    best = None

    for i, (a, b) in enumerate(segs):
        width = lengths[i]
        if not (min_width <= width <= max_width):
            continue
        u = _unit(b - a)
        sides = []   # (index, near_end_is_a, near_point, far_point, gap)
        for j, (c, d) in enumerate(segs):
            if j == i or lengths[j] < min_side:
                continue
            if abs(_unit(d - c) @ u) > cos_perp:
                continue    # not perpendicular to the back wall
            # Which end of the side wall touches which end of the back wall?
            options = []
            for near, far in ((c, d), (d, c)):
                for end_is_a, corner in ((True, a), (False, b)):
                    options.append((np.linalg.norm(near - corner), end_is_a, near, far))
            gap, end_is_a, near, far = min(options, key=lambda o: o[0])
            if gap <= corner_tol:
                sides.append((j, end_is_a, near, far, gap))

        # Candidate wall pairs: one side at each end of the back wall (best case),
        # or a single side wall (the other one can be hidden when viewed head-on).
        combos = [(s1, s2) for s1 in sides for s2 in sides if s1[0] < s2[0] and s1[1] != s2[1]]
        combos += [(s1, None) for s1 in sides]
        for s1, s2 in combos:
            if free_points is not None:
                used = [s1] if s2 is None else [s1, s2]
                if not any(len(free_points) and
                           np.min(np.linalg.norm(free_points - s[3], axis=1)) < free_tol for s in used):
                    continue    # no side wall ends in the open -> a corner of the room, not a bay
            v1 = _unit(s1[3] - s1[2])
            if s2 is not None:
                v2 = _unit(s2[3] - s2[2])
                if v1 @ v2 < 0.9:
                    continue    # side walls must point the same way
                outward = _unit(v1 + v2)
                depth = max(np.linalg.norm(s1[3] - s1[2]), np.linalg.norm(s2[3] - s2[2]))
                score = s1[4] + s2[4] + abs(v1 @ u) + abs(v2 @ u)
            else:
                outward = v1
                depth = np.linalg.norm(s1[3] - s1[2])
                score = s1[4] + abs(v1 @ u) + single_side_penalty
            if depth > max_depth:
                continue
            mid_back = (a + b) / 2.0
            # The robot (origin) must be on the open side of the back wall: we see a bay's
            # walls from inside or from in front. Seen from behind or beside the bay, the
            # outer faces of two walls also make a corner with a free end, which once gave
            # a false "bay" behind the real one.
            if (-mid_back) @ outward < 0.05:
                continue
            centre = mid_back + outward * depth
            w_open = width
            # Refine with the opening's two edges: both are wall ends we can see past.
            # Edge 1 = far end of a side wall; edge 2 = a free end at the same depth,
            # one bay width across (often the end cap of the side wall that hides
            # the rest of the bay from this viewpoint).
            if free_points is not None and len(free_points):
                f1 = s1[3]
                across = u if (mid_back - s1[2]) @ u > 0 else -u     # towards the other side
                rel = free_points - f1
                lat, dep = rel @ across, rel @ outward
                ok = (np.abs(dep) < 0.2) & (lat > min_width) & (lat < max_width)
                if ok.any():
                    k = int(np.argmin(np.where(ok, np.abs(dep), np.inf)))
                    edge2 = free_points[k]
                    if edge2 @ outward > f1 @ outward:     # the deeper-reaching edge marks the opening
                        f1 = f1 + outward * ((edge2 - f1) @ outward)
                    centre = f1 + across * (lat[k] / 2.0)
                    w_open = float(lat[k])
                    score -= 0.2
            if best is None or score < best['score']:
                inward = -outward
                best = {
                    'centre': (float(centre[0]), float(centre[1])),
                    'inward_yaw': math.atan2(inward[1], inward[0]),
                    'width': float(w_open),
                    'depth': float(depth),
                    'walls': ((a, b),) + tuple((s[2], s[3]) for s in (s1, s2) if s is not None),
                    'score': float(score),
                }
    return best
