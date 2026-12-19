"""auto_push: autonomous "find an object, cage it, push it into the bay" behaviour.

Runs only while /baybot/mode is "auto" (press m in teleop_keyboard). A human
can take over at any time: any teleop key switches the mode back to manual.

Inputs (sensors only - no Gazebo ground truth):
    /camera/detections  objects + floor strip      (camera_detector)
    /lidar/detections   bay opening from the walls (lidar_detector)
    /odom               wheel odometry (diff_drive_controller)
    /scan               free space straight ahead, for the final push
    /gate/state         gate progress (gate_commander)
Outputs:
    /cmd_vel_auto  (Twist)   -> cmd_mux_safety -> /cmd_vel
    /gate/command  (String)  -> gate_commander
    /auto/state    (String)  current state, for the monitor and the video
    /auto/markers  (MarkerArray) what the robot believes (bay, target, staging point)

State machine
    IDLE -> OPEN_GATES -> SEARCH_OBJECT -> APPROACH_OBJECT -> CAPTURE
         -> SEARCH_BAY -> GOTO_STAGING -> ALIGN -> PUSH_IN -> RELEASE -> BACK_OUT
         -> (next object: OPEN_GATES) | DONE
    any state -> FAILED on timeout (robot stops, mode back to manual)

The bay is remembered in the odom frame once seen (LiDAR opening preferred,
camera strip otherwise) and refined every time it is seen again, so the robot
can still drive to it when it is out of view. Objects already delivered (inside
the remembered bay) are ignored when looking for the next one.

Planning for the assessment_bay world (1.0 m wide bay, 0.6 m large sphere):
small objects are delivered first, into the back corners of the bay
(plan_slot); the large sphere goes last, in the middle, in front of them.
All driving outside the bay steers round obstacles seen by the LiDAR
(free_heading: the heading nearest the goal whose corridor is clear).
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from baybot_interfaces.msg import DetectionArray
from baybot_tasks import geometry_utils as gu
from baybot_tasks import ros_utils as ru

OBJECT_LABELS = ('large_sphere', 'small_sphere', 'cylinder', 'object')


class BayEstimate:
    """Opening of the bay in the odom frame, smoothed over many sightings."""

    def __init__(self):
        self.x = self.y = self.yaw = self.width = None
        self.source = ''
        self.count = 0
        self.rejects = 0

    @property
    def known(self):
        return self.x is not None

    def update(self, x, y, yaw, width, source, alpha):
        """Blend a new sighting in. LiDAR sightings replace strip-only estimates."""
        if not self.known or (source == 'lidar' and self.source != 'lidar'):
            self.x, self.y, self.yaw, self.width, self.source = x, y, yaw, width, source
            self.count = 1
            return
        # Once the estimate is settled, ignore sightings that disagree a lot with it:
        # seen from inside the bay or past an obstacle, the walls can fool the detector.
        jump = math.hypot(x - self.x, y - self.y)
        turn = abs(math.atan2(math.sin(yaw - self.yaw), math.cos(yaw - self.yaw)))
        if self.count >= 5 and (jump > 0.4 or turn > 0.4):
            self.rejects += 1
            if self.rejects > 40:      # consistently different: the old estimate was wrong
                self.x, self.y, self.yaw, self.width, self.source = x, y, yaw, width, source
                self.count, self.rejects = 1, 0
            return
        self.rejects = 0
        if source != self.source:
            # Keep the LiDAR position; let the strip only nudge the direction
            self.yaw = math.atan2((1 - 0.1) * math.sin(self.yaw) + 0.1 * math.sin(yaw),
                                  (1 - 0.1) * math.cos(self.yaw) + 0.1 * math.cos(yaw))
            return
        self.x += alpha * (x - self.x)
        self.y += alpha * (y - self.y)
        self.yaw = math.atan2((1 - alpha) * math.sin(self.yaw) + alpha * math.sin(yaw),
                              (1 - alpha) * math.cos(self.yaw) + alpha * math.cos(yaw))
        self.width += alpha * (width - self.width)
        self.count += 1

    def to_bay_frame(self, wx, wy):
        """(along, lateral) of a world point: along > 0 is inside the opening."""
        dx, dy = wx - self.x, wy - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * dx + s * dy, -s * dx + c * dy

    def contains(self, wx, wy, depth=1.3, margin=0.05):
        along, lat = self.to_bay_frame(wx, wy)
        return -margin < along < depth and abs(lat) < self.width / 2.0 + margin


class AutoPush(Node):
    """The autonomy state machine (see module docstring)."""

    def __init__(self):
        super().__init__('auto_push')
        p = self.declare_parameter
        # speeds
        self.v_search_w = p('search_turn_speed', 0.4).value
        self.v_approach = p('approach_speed', 0.22).value
        self.v_carry = p('carry_speed', 0.18).value
        self.w_carry = p('carry_turn_speed', 0.6).value
        self.v_push = p('push_speed', 0.15).value
        self.v_back = p('back_speed', 0.15).value
        # geometry
        self.capture_dist = p('capture_distance', 0.45).value
        self.capture_creep = p('capture_creep', 0.04).value
        self.funnel_back_x = p('funnel_back_x', 0.165).value
        self.funnel_tip_x = p('funnel_tip_x', 0.30).value
        self.mouth_half = p('funnel_mouth_half_width', 0.22).value
        # v8 claw: how far ahead of base_link the finger tips reach (limits push depth)
        self.reach_small = p('claw_reach_small', 0.66).value
        self.reach_large = p('claw_reach_large', 0.82).value
        self.settle_time = p('settle_time', 1.0).value        # s still before/after letting go
        self.line_up_enabled = p('line_up_large', False).value
        self.lineup_gap = p('lineup_gap', 0.6).value          # m between ball surface and robot centre when lined up
        self.segment_len = p('segment_length', 1.0).value     # m per off-line push segment
        self.max_segments = p('max_segments', 4).value
        self.staging_dist = p('staging_distance', 0.8).value
        self.bay_depth = p('bay_depth', 1.2).value
        self.bay_wall = p('bay_wall_thickness', 0.1).value
        self.detour_margin = p('detour_margin', 0.45).value   # m kept from the bay's outer walls when going round it
        self.detour_side = 0
        self.max_relocates = p('max_relocates', 2).value     # fresh bay fixes per delivery
        self.locate_look = p('locate_look', 1.05).value      # rad; look past the object either side
        self.locate_dwell = p('locate_dwell', 1.2).value     # s collecting sightings per heading
        self.locate_min = p('locate_min_sightings', 4).value
        self.max_retries = p('max_push_retries', 2).value
        self.relocates = self.retries = self.bay_resets = 0
        self.locate_phase, self.locate_t, self.fresh_bay = None, None, []
        self.slot_lateral = p('slot_lateral', 0.18).value
        self.slot_margin = p('slot_margin', 0.05).value
        self.large_size = p('large_object_size', 0.4).value
        self.bay_width_inside = p('bay_width', 1.0).value
        self.prefer_small = p('deliver_small_first', True).value
        self.stall_time = p('stall_time', 3.0).value
        self.back_out_dist = p('back_out_distance', 0.8).value
        self.push_stop_front = p('push_stop_front', 0.50).value
        self.payload_x = p('payload_zone_x', 0.45).value
        self.goal_tol = p('goal_tolerance', 0.10).value
        self.yaw_tol = p('yaw_tolerance', 0.05).value
        # behaviour
        self.target_labels = list(p('target_labels', list(OBJECT_LABELS)).value)
        self.max_objects = p('max_objects', 3).value
        self.state_timeout = p('state_timeout', 60.0).value
        self.bay_alpha = p('bay_filter_alpha', 0.3).value
        self.bay_default_width = p('bay_default_width', 1.0).value
        # obstacle avoidance (LiDAR)
        self.avoid_half = p('avoid_half_width', 0.33).value
        self.avoid_look = p('avoid_lookahead', 1.0).value
        self.avoid_max = math.radians(p('avoid_max_deg', 110.0).value)

        self.mode = 'manual'
        self.state = 'IDLE'
        self.state_since = 0.0
        self.pose = None                    # (x, y, yaw) in odom
        self.cam = []                       # latest camera detections (with odom positions)
        self.cam_time = -1.0
        self.front_min = math.inf
        self.gate_state = ''
        self.bay = BayEstimate()
        self.target = None                  # (x, y) of the object being approached, odom
        self.target_size = 0.2              # its estimated diameter (m)
        self.seen_count = 0
        self.turned = 0.0                   # accumulated rotation while searching
        self.last_yaw = None
        self.mark = None                    # pose when a distance-based move started
        self.delivered = 0
        self.explore_tries = 0
        self.seen_time = 0.0               # last time the target was seen
        self.gate_sent = False               # gate command already sent in this state
        self.gate_time = 0.0
        self.progress = []                 # (time, front distance) while pushing in
        self.scan_pts = np.zeros((0, 2))   # LiDAR points (robot frame), payload zone removed
        self.occupied = []                 # delivered objects in the bay frame: (lateral, depth, radius)
        self.slot = (0.0, 0.0)             # planned (lateral offset, base_link depth) for this delivery
        self.large_memory = None           # where a large object was seen while looking for small ones
        self.small_delivered = 0
        self.explore_goal = None
        self.bay_tries = 0
        self.push_dir, self.push_dev, self.lineup_pt = 0.0, 0.0, (0.0, 0.0)
        self.segments = 0                  # push-and-re-plan segments used on the big sphere
        self.lined_up = False
        self.scan_polar = (np.zeros(0), np.zeros(0))
        self.ball_seen_time = 0.0
        self.gates_wide = False
        self.released_at = None
        self.watch = None                  # (time, x, y, yaw) for the stuck watchdog
        self.resume_state = 'SEARCH_OBJECT'
        self.lidar_objs = []               # round objects seen by the LiDAR (odom frame)
        self.lidar_time = -1.0
        self.delivered_pos = []            # where delivered objects were left (odom frame)

        self.pub_cmd = self.create_publisher(Twist, ru.TOPIC_CMD_AUTO, 10)
        self.pub_gate = self.create_publisher(String, ru.TOPIC_GATE_CMD, 10)
        self.pub_state = self.create_publisher(String, ru.TOPIC_AUTO_STATE, ru.LATCHED_QOS)
        self.pub_mode_req = self.create_publisher(String, ru.TOPIC_MODE_REQ, 10)
        self.pub_mrk = self.create_publisher(MarkerArray, '/auto/markers', 2)

        self.create_subscription(String, ru.TOPIC_MODE, self.on_mode, ru.LATCHED_QOS)
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(DetectionArray, '/camera/detections', self.on_camera, 10)
        self.create_subscription(DetectionArray, '/lidar/detections', self.on_lidar, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, ru.SENSOR_QOS)
        self.create_subscription(String, ru.TOPIC_GATE_STATE, self.on_gate, ru.LATCHED_QOS)

        self.create_timer(0.1, self.tick)
        self.set_state('IDLE', 'waiting for mode=auto')
        self.get_logger().info('auto_push ready (press m in teleop_keyboard to start)')

    # ================================================================ inputs
    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_mode(self, msg):
        old, self.mode = self.mode, msg.data
        if self.mode == 'auto' and old != 'auto':
            self.delivered = 0
            self.small_delivered = 0
            self.occupied = []
            self.delivered_pos = []
            self.explore_tries = 0
            self.set_state('OPEN_GATES', 'auto mode started')
        elif self.mode != 'auto' and self.state != 'IDLE':
            self.set_state('IDLE', 'manual mode')

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                     gu.yaw_from_quaternion(q.x, q.y, q.z, q.w))

    def on_gate(self, msg):
        self.gate_state = msg.data

    def on_scan(self, msg):
        """Nearest return straight ahead beyond the funnel (for stopping at the back wall)."""
        r = np.asarray(msg.ranges, dtype=float)
        a = msg.angle_min + msg.angle_increment * np.arange(r.size)
        ok = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        x, y = r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])
        self.scan_polar = (a[ok], r[ok])
        payload = self.payload_x
        if self.state in ('CAPTURE', 'SEARCH_BAY', 'MOVE_FOR_BAY', 'GOTO_STAGING', 'ALIGN', 'PUSH_IN',
                          'PUSH_SEGMENT') \
                and self.is_large():
            payload = self.seat_x(self.target_size) + 0.05     # the hugged sphere reaches further out
        sel = (np.abs(y) < 0.22) & (x > payload)     # ignore the carried object itself
        if payload > self.payload_x:
            # the hugged sphere: its own returns form an arc ahead, drop everything inside it
            sel &= np.hypot(x - self.seat_x(self.target_size), y) > self.target_size / 2.0 + 0.06
        self.front_min = float(x[sel].min()) if sel.any() else math.inf
        mine = (x < max(self.payload_x, payload)) & (x > -0.2) & (np.abs(y) < 0.32)   # robot + carried object
        self.scan_pts = np.column_stack((x[~mine], y[~mine]))

    def on_camera(self, msg):
        """Store camera detections; feed the strip into the bay estimate."""
        if self.pose is None:
            return
        self.cam = []
        strip = next((d for d in msg.detections if d.label == 'bay_strip' and d.confidence >= 0.4), None)
        if strip is not None and self.bay_updates_allowed():
            wx, wy = gu.to_world(self.pose, strip.x, strip.y)
            self.bay.update(wx, wy, gu.wrap_angle(self.pose[2] + strip.orientation),
                            self.bay_default_width, 'strip', self.bay_alpha)
        for d in msg.detections:
            if d.label not in OBJECT_LABELS:
                continue
            if strip is not None and self.beyond_strip(d, strip):
                continue    # seen through the opening, past the strip: already delivered
            wx, wy = gu.to_world(self.pose, d.x, d.y)
            self.cam.append((d, wx, wy))
        self.cam_time = self.now_s()

    @staticmethod
    def beyond_strip(d, strip):
        """True if a detection lies on the far (bay) side of the strip seen in the same image."""
        nx, ny = math.cos(strip.orientation), math.sin(strip.orientation)   # into the bay
        dx, dy = d.x - strip.x, d.y - strip.y
        along = dx * nx + dy * ny
        lateral = -dx * ny + dy * nx
        return along > 0.05 and abs(lateral) < strip.size / 2.0 + 0.4

    def bay_updates_allowed(self):
        """Keep the bay estimate fixed while working in or right next to the bay
        (LOCATE_BAY replaces it with a fresh measurement instead)."""
        return self.state not in ('LOCATE_BAY', 'ALIGN', 'PUSH_IN', 'RELEASE', 'BACK_OUT', 'RETRY_BACK')

    def on_lidar(self, msg):
        if self.pose is None:
            return
        objs = []
        for d in msg.detections:
            wx, wy = gu.to_world(self.pose, d.x, d.y)
            if d.label == 'bay_opening' and d.confidence >= 0.3 and self.state == 'LOCATE_BAY':
                # fresh sightings only, judged on their own (no blending with the memory)
                self.fresh_bay.append((wx, wy, gu.wrap_angle(self.pose[2] + d.orientation), d.size))
            elif d.label == 'bay_opening' and d.confidence >= 0.3 and self.bay_updates_allowed():
                self.bay.update(wx, wy, gu.wrap_angle(self.pose[2] + d.orientation),
                                d.size, 'lidar', self.bay_alpha)
            elif d.label == 'object':
                objs.append((wx, wy, d.size))
        self.lidar_objs = objs
        self.lidar_time = self.now_s()

    def lidar_fix(self, wx, wy, max_dist=0.6):
        """Snap a camera estimate to the LiDAR circle it belongs to (if any).

        The camera places a big sphere poorly (its floor contact is hidden behind
        its own bulge), but the LiDAR sees the 0.6 m sphere at 0.45 m height and
        its circle fit gives the centre to a few cm. Used for large objects only.
        """
        if self.now_s() - self.lidar_time > 0.5 or not self.lidar_objs:
            return wx, wy
        best = min(self.lidar_objs, key=lambda o: math.hypot(o[0] - wx, o[1] - wy))
        if math.hypot(best[0] - wx, best[1] - wy) < max_dist:
            return best[0], best[1]
        return wx, wy

    # ================================================================ helpers
    def set_state(self, state, why=''):
        if state != self.state:
            self.get_logger().info(f'{self.state} -> {state}  ({why})')
        if state == 'APPROACH_OBJECT':
            self.lined_up = self.state == 'FACE_PUSH'   # an approach that follows a line-up
        self.state = state
        self.state_since = self.now_s()
        self.turned = 0.0
        self.last_yaw = self.pose[2] if self.pose else None
        self.mark = self.pose
        self.seen_count = 0
        if state == 'SEARCH_BAY' and self.state == 'CAPTURE':
            self.relocates = self.retries = 0       # a new delivery
            self.bay_resets = 0
        if state == 'LOCATE_BAY':
            self.locate_phase = None
        if state == 'APPROACH_OBJECT':
            self.gates_wide = False
        self.seen_time = self.state_since
        self.gate_sent = False
        self.progress = []
        self.pub_state.publish(String(data=f'{state}: {why}'))

    def elapsed(self):
        return self.now_s() - self.state_since

    def gate(self, cmd):
        self.pub_gate.publish(String(data=cmd))

    def gate_once(self, cmd, done_states, timeout):
        """Send a gate command once per state; True when the gates report done (or timeout)."""
        if not self.gate_sent:
            self.gate(cmd)
            self.gate_sent = True
            self.gate_time = self.now_s()
        waited = self.now_s() - self.gate_time
        settled = waited > 0.5     # ignore the report from before the command
        return (settled and self.gate_state.startswith(done_states)) or waited > timeout

    def travelled(self):
        """Signed distance moved along the heading held when the state started."""
        if self.mark is None or self.pose is None:
            return 0.0
        dx, dy = self.pose[0] - self.mark[0], self.pose[1] - self.mark[1]
        return dx * math.cos(self.mark[2]) + dy * math.sin(self.mark[2])

    def track_rotation(self):
        """Accumulate |yaw change| since the state started (to detect a full turn)."""
        if self.last_yaw is not None:
            self.turned += abs(gu.wrap_angle(self.pose[2] - self.last_yaw))
        self.last_yaw = self.pose[2]

    def candidates(self):
        """Camera objects worth chasing: wanted label, recent, not already delivered."""
        if self.now_s() - self.cam_time > 0.5:
            return []
        out = []
        for d, wx, wy in self.cam:
            if d.label not in self.target_labels and d.label != 'object':
                continue
            if self.bay.known and self.bay.contains(wx, wy, depth=self.bay_depth + 0.3, margin=0.2):
                continue    # already in the bay
            if any(math.hypot(wx - px, wy - py) < 0.7 for px, py in self.delivered_pos):
                continue    # one we delivered earlier
            out.append((d, wx, wy))
        return out

    def free_heading(self, goal_bearing, goal_dist, half_width=None, ignore=None, ignore_r=0.0):
        """Obstacle avoidance: the heading (robot frame) closest to goal_bearing whose
        corridor (half_width either side) is free of LiDAR points up to the lookahead.

        ignore = (x, y) in the robot frame: points within ignore_r of it are not
        obstacles (the object being approached). Returns None if every heading is blocked.
        """
        pts = self.scan_pts
        if ignore is not None and len(pts):
            pts = pts[np.hypot(pts[:, 0] - ignore[0], pts[:, 1] - ignore[1]) > ignore_r]
        half = half_width or self.avoid_half
        look = min(goal_dist, self.avoid_look)
        steps = np.radians(np.arange(0, math.degrees(self.avoid_max) + 1, 10))
        for off in sorted(set(np.concatenate((steps, -steps))), key=abs):
            th = goal_bearing + off
            if abs(gu.wrap_angle(th)) > self.avoid_max + 0.3:
                continue
            if not len(pts):
                return th
            c, s = math.cos(th), math.sin(th)
            along = pts @ np.array([c, s])
            perp = np.abs(pts @ np.array([-s, c]))
            if not np.any((along > 0.0) & (along < look) & (perp < half)):
                return th
        return None

    def steer(self, bearing, dist, v_max, w_max):
        """Turn-then-go towards a robot-frame bearing. Returns (v, w)."""
        w = ru.clamp(2.0 * bearing, -w_max, w_max)
        if abs(bearing) > 0.4:
            return 0.0, w              # turn on the spot first
        return ru.clamp(0.8 * dist, 0.05, v_max) * math.cos(bearing), w

    # ------------------------------------------------------------ bay detour
    def _bay_frame(self, x, y):
        """(lateral, depth) of an odom point in the bay frame (depth 0 at the opening, + inwards)."""
        c, s = math.cos(self.bay.yaw), math.sin(self.bay.yaw)
        dx, dy = x - self.bay.x, y - self.bay.y
        return -dx * s + dy * c, dx * c + dy * s

    def _from_bay_frame(self, lat, dep):
        c, s = math.cos(self.bay.yaw), math.sin(self.bay.yaw)
        return self.bay.x + dep * c - lat * s, self.bay.y + dep * s + lat * c

    def _crosses_bay(self, p, q, grow):
        """Does the segment p-q (bay frame) cross the bay's outline grown by `grow`?"""
        half = (self.bay.width or self.bay_default_width) / 2.0 + self.bay_wall + grow
        d0, d1 = -grow, self.bay_depth + self.bay_wall + grow
        t0, t1 = 0.0, 1.0
        for a, b, lo, hi in ((p[0], q[0], -half, half), (p[1], q[1], d0, d1)):
            d = b - a
            if abs(d) < 1e-9:
                if a < lo or a > hi:
                    return False
                continue
            u0, u1 = sorted(((lo - a) / d, (hi - a) / d))
            t0, t1 = max(t0, u0), min(t1, u1)
            if t0 > t1:
                return False
        return True

    def bay_detour(self, gx, gy):
        """The bay is a remembered obstacle (v9b). If the straight line to the goal runs
        through it, return a waypoint just outside one of its corners instead (along the
        side, from the robot's end of the bay to the goal's end), then the goal. The LiDAR avoidance only looks ~1 m ahead, so on
        its own it kept steering into the back wall when the goal was on the far side.
        Stateless (recomputed every tick) apart from the side, which is kept until the
        way is clear so the robot does not dither when it is right behind the bay."""
        if not self.bay.known or self.pose is None:
            return gx, gy
        r = self._bay_frame(self.pose[0], self.pose[1])
        g = self._bay_frame(gx, gy)
        m = self.detour_margin
        if not self._crosses_bay(r, g, 0.5 * m):
            self.detour_side = 0
            return gx, gy
        half = (self.bay.width or self.bay_default_width) / 2.0 + self.bay_wall + m
        back, front = self.bay_depth + self.bay_wall + m, -m

        def route(side):
            # walk along that side from the robot's end of the bay to the goal's end
            corners = [(side * half, back), (side * half, front)]
            if r[1] < g[1]:
                corners.reverse()
            # first corner we can see from here without crossing the bay
            for i in range(len(corners) - 1, -1, -1):
                if not self._crosses_bay(r, corners[i], 0.5 * m):
                    path = [r] + corners[i:] + [g]
                    return corners[i], sum(math.dist(a, b) for a, b in zip(path, path[1:]))
            return corners[0], math.dist(r, corners[0]) + 10.0
        if self.detour_side == 0:
            (wa, la), (wb, lb) = route(1), route(-1)
            self.detour_side = 1 if la <= lb else -1
        wp, _ = route(self.detour_side)
        return self._from_bay_frame(*wp)

    def drive_to(self, gx, gy, v_max, w_max, avoid=True, half_width=None):
        """Go to (gx, gy) in odom, steering round obstacles seen by the LiDAR (and round the
        remembered bay). Returns (v, w, distance to the goal)."""
        goal_dist = math.hypot(gx - self.pose[0], gy - self.pose[1])
        if avoid and self.state not in ('ALIGN', 'PUSH_IN', 'RELEASE', 'BACK_OUT'):
            gx, gy = self.bay_detour(gx, gy)
        lx, ly = gu.to_local(self.pose, gx, gy)
        dist, bearing = math.hypot(lx, ly), math.atan2(ly, lx)
        if avoid and dist > 0.25:
            th = self.free_heading(bearing, dist, half_width)
            if th is None and half_width:
                th = self.free_heading(bearing, dist, 0.85 * half_width)   # squeeze through a tight gap
            if th is None:
                return 0.0, math.copysign(0.4, bearing or 1.0), dist   # boxed in: turn and look again
            bearing = gu.wrap_angle(th)
        # no slowing down at a detour waypoint, only at the real goal
        v, w = self.steer(bearing, max(dist, min(goal_dist, 0.6)), v_max, w_max)
        return v, w, goal_dist

    def is_large(self):
        return self.target_size >= self.large_size

    def carry_w(self):
        """Turn a little more gently with the big sphere (heavy, held by the claw)."""
        return self.w_carry * (0.75 if self.is_large() else 1.0)

    def reach(self, size):
        """Finger tips ahead of base_link while pushing an object of this size."""
        return self.reach_large if size >= self.large_size else self.reach_small

    def seat_x(self, size):
        """Where an object of this diameter sits ahead of base_link when pushed by the funnel.

        Small objects reach the back plate; objects wider than the mouth rest on the
        wing tips (circle touching both tips) and the claw fingers hold them there.
        """
        r = size / 2.0
        if r <= self.mouth_half:
            return self.funnel_back_x + r
        return self.funnel_tip_x + math.sqrt(max(r * r - self.mouth_half ** 2, 0.0))

    def plan_slot(self, size):
        """Choose where in the bay this object goes: (lateral offset, base_link depth).

        Objects are circles in the bay frame (depth measured from the opening).
        For each candidate lateral position, the object is placed as deep as it
        can go without touching the back wall or an object already delivered;
        the deepest option wins. Small objects try the sides first so the middle
        stays free for the large sphere.
        """
        r = size / 2.0
        if size >= self.large_size:
            # middle if it can go deep there, otherwise shifted to the side with more room
            off = max(0.0, self.bay_width_inside / 2.0 - r - 0.03)
            lats = [0.0, off, -off]
        else:
            lats = [self.slot_lateral, -self.slot_lateral, 0.0]
        best = None
        # the finger tips stick out beyond the object: they reach the back wall first
        ahead = max(r, self.reach(size) - self.seat_x(size))
        inside = 0.10 if size >= self.large_size else 0.15   # past the opening, with room for error
        for lat in lats:
            centre = self.bay_depth - self.slot_margin - ahead
            # keep the whole object past the strip
            while centre > r + inside and not self.slot_free(lat, centre, size):
                centre -= 0.02
            if best is None or centre > best[1] + 1e-6:
                best = (lat, centre)
        lat, centre = best
        return lat, centre - self.seat_x(size)

    def slot_free(self, lat, centre, size):
        """Can an object of this size be pushed straight in to (lat, centre)?

        It must not overlap a delivered object, nothing may stand in its lane
        between the opening and the slot, and the funnel's corners must clear
        the objects next to it.
        """
        r = size / 2.0
        lane = max(r, 0.39 if size >= self.large_size else 0.23)   # claw width when holding it
        base = centre - self.seat_x(size)
        corners = [(lat + s * self.mouth_half, base + self.funnel_tip_x) for s in (-1, 1)]
        for o_lat, o_c, o_r in self.occupied:
            if math.hypot(lat - o_lat, centre - o_c) < r + o_r + self.slot_margin:
                return False                      # overlaps
            if o_c < centre and abs(lat - o_lat) < lane + o_r:
                return False                      # in the way on the way in
            if any(math.hypot(cl - o_lat, cd - o_c) < o_r + 0.03 for cl, cd in corners):
                return False                      # funnel corner would hit it
        return True

    def staging_point(self):
        d, lat = self.staging_dist, self.slot[0]
        c, s = math.cos(self.bay.yaw), math.sin(self.bay.yaw)
        return self.bay.x - d * c - lat * s, self.bay.y - d * s + lat * c

    # ================================================================ main loop
    def tick(self):
        if self.mode != 'auto' or self.pose is None:
            return
        if self.state not in ('IDLE', 'DONE', 'FAILED') and self.elapsed() > self.state_timeout:
            self.fail(f'timeout in {self.state}')
        handler = getattr(self, 'do_' + self.state.lower(), None)
        v, w = handler() if handler else (0.0, 0.0)
        if self.stuck(v, w):
            self.resume_state = self.state if self.state != 'CAPTURE' else 'SEARCH_OBJECT'
            self.set_state('RECOVER', f'no progress in {self.resume_state}: backing off')
            v, w = 0.0, 0.0
        self.pub_cmd.publish(ru.twist(v, w))
        self.publish_markers()

    def stuck(self, v, w, window=8.0):
        """Watchdog: commanded to move but the pose has hardly changed for `window` s
        (wedged against an obstacle or a wall end)."""
        moving_states = ('APPROACH_OBJECT', 'GOTO_STAGING', 'MOVE_FOR_BAY', 'EXPLORE', 'SEARCH_BAY',
                         'LINE_UP', 'PUSH_SEGMENT')
        now = self.now_s()
        if self.state not in moving_states or (abs(v) < 0.03 and abs(w) < 0.1):
            self.watch = None
            return False
        x, y, yaw = self.pose
        if self.watch is None:
            self.watch = (now, x, y, yaw)
            return False
        t0, x0, y0, yaw0 = self.watch
        if math.hypot(x - x0, y - y0) > 0.08 or abs(gu.wrap_angle(yaw - yaw0)) > 0.25:
            self.watch = (now, x, y, yaw)
            return False
        return now - t0 > window

    def do_recover(self):
        """Reverse a little, turn away, then carry on with what we were doing."""
        if self.elapsed() < 2.5 and self.travelled() > -0.35:
            return -0.15, 0.0
        if self.elapsed() < 5.0:
            return 0.0, 0.6
        self.watch = None
        self.set_state(self.resume_state, 'recovered')
        return 0.0, 0.0

    def fail(self, why):
        self.get_logger().error(f'FAILED: {why}')
        self.set_state('FAILED', why)
        self.pub_cmd.publish(ru.twist())
        self.pub_mode_req.publish(String(data='manual'))

    # ---------------------------------------------------------------- states
    def do_idle(self):
        return 0.0, 0.0

    def do_done(self):
        return 0.0, 0.0

    def do_failed(self):
        return 0.0, 0.0

    def do_open_gates(self):
        """Claw folded back along the sides while searching (v9): the camera sees the
        whole floor ahead and the robot is no wider than at spawn. It unfolds only
        near a target."""
        if self.gate_once('stow', ('stowed',), 6.0):
            self.set_state('SEARCH_OBJECT', 'gates ready')
        return 0.0, 0.0

    def do_search_object(self):
        self.segments = 0 if self.elapsed() < 0.15 else self.segments
        """Spin until the camera sees a wanted object in 3 frames in a row.

        With deliver_small_first, a large object only becomes the target after a full
        turn without small ones (it goes in last, in front of the others).
        """
        self.track_rotation()
        cands = self.candidates()
        small = [c for c in cands if c[0].size < self.large_size]
        large = [c for c in cands if c[0].size >= self.large_size]
        smalls_possible = self.prefer_small and self.small_delivered < 2
        if large:
            d, wx, wy = large[0]
            self.large_memory = (wx, wy, d.size)
        if small:
            pick = small
        elif not smalls_possible:
            pick = large
        else:
            pick = []      # only a large object in view: remember it, keep looking for small ones
        if pick:
            self.seen_count += 1
            if self.seen_count >= 3:
                d, wx, wy = min(pick, key=lambda c: abs(c[0].bearing))
                return self.start_approach(wx, wy, d.size, f'{d.label} ({d.colour}) at {d.distance:.2f} m')
            return 0.0, 0.1     # slow down while confirming
        self.seen_count = 0
        if self.turned > 2.0 * math.pi + 0.3:
            if self.large_memory is not None and (not smalls_possible or self.explore_tries >= 3):
                wx, wy, size = self.large_memory
                return self.start_approach(wx, wy, size, 'no small objects found: large one next')
            if self.explore_tries < 3:
                self.explore_tries += 1
                self.set_state('EXPLORE', 'nothing seen in a full turn')
            else:
                self.fail('no objects found')
        return 0.0, self.v_search_w

    def start_approach(self, wx, wy, size, why):
        if size >= self.large_size:
            wx, wy = self.lidar_fix(wx, wy)
        self.target = (wx, wy)
        self.target_size = size if size > 0 else 0.2
        if self.is_large() and self.line_up_enabled and self.segments < self.max_segments:
            if not self.bay.known:
                self.set_state('SCAN_FOR_BAY', f'{why}; finding the bay first to plan the push')
                return 0.0, 0.0
            self.plan_push()
            self.set_state('LINE_UP', f'{why}; getting behind it '
                           f'(push heading {math.degrees(self.push_dir):.0f} deg, '
                           f'{math.degrees(self.push_dev):.0f} deg off the bay line)')
            return 0.0, 0.0
        self.set_state('APPROACH_OBJECT', why)
        return 0.0, 0.0

    # ---------------------------------------------------------------- big sphere: line up, then push
    # A 0.6 m sphere cannot be caged, only pushed. Pushing it is reliable only in a
    # straight line, so the robot first drives round to the far side of the ball
    # (ball between robot and bay) and pushes from there. If a wall or obstacle is
    # in the way, it pushes it a short way in the best free direction first, backs
    # off, and plans again ("push and re-plan").

    def plan_push(self):
        """Choose the push heading and the line-up point behind the ball (odom frame)."""
        bx, by = self.target
        r = self.target_size / 2.0
        self.slot = self.plan_slot(self.target_size)
        sx, sy = self.staging_point()
        ideal = math.atan2(sy - by, sx - bx)
        pts = self.scan_world()
        best = None
        for off_deg in (0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120):
            th = ideal + math.radians(off_deg)
            c, s_ = math.cos(th), math.sin(th)
            ax, ay = bx - (r + self.lineup_gap) * c, by - (r + self.lineup_gap) * s_
            if not self.visible_free(ax, ay):
                continue        # behind a wall (or outside the arena)
            if len(pts):
                # room for the robot at the line-up point
                if np.min(np.hypot(pts[:, 0] - ax, pts[:, 1] - ay)) < 0.38:
                    continue
                # room to push the ball forward along th (ignore the ball's own LiDAR points)
                rel = pts - np.array([bx, by])
                along = rel @ np.array([c, s_])
                perp = np.abs(rel @ np.array([-s_, c]))
                own = np.hypot(rel[:, 0], rel[:, 1]) < r + 0.12
                ahead = (~own) & (along > 0) & (along < self.segment_len + r) & (perp < r + 0.05)
                if np.any(ahead):
                    continue
            best = (th, (ax, ay), abs(math.radians(off_deg)))
            break
        if best is None:
            th = ideal
            best = (th, (bx - (r + self.lineup_gap) * math.cos(th), by - (r + self.lineup_gap) * math.sin(th)), 0.0)
        self.push_dir, self.lineup_pt, self.push_dev = best

    def visible_free(self, wx, wy, margin=0.35):
        """True if the LiDAR can see past (wx, wy): it lies in open space, not behind a wall."""
        ang, rng = self.scan_polar
        if not len(ang):
            return True
        lx, ly = gu.to_local(self.pose, wx, wy)
        d, b = math.hypot(lx, ly), math.atan2(ly, lx)
        diff = np.abs(np.arctan2(np.sin(ang - b), np.cos(ang - b)))
        near = diff < math.radians(6)
        if not near.any():
            return True
        return d < float(rng[near].min()) - margin

    def ball_in_claw(self):
        """The LiDAR still sees the big sphere where the claw should hold it."""
        sx, sy = gu.to_world(self.pose, self.seat_x(self.target_size), 0.0)
        if self.now_s() - self.lidar_time > 0.5:
            return True     # no fresh data: do not jump to conclusions
        if any(math.hypot(ox - sx, oy - sy) < 0.3 for ox, oy, _ in self.lidar_objs):
            self.ball_seen_time = self.now_s()
        return self.now_s() - self.ball_seen_time < 2.0

    def scan_world(self):
        """Current LiDAR points in the odom frame (robot and carried object removed)."""
        if not len(self.scan_pts):
            return np.zeros((0, 2))
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        p = self.scan_pts
        return np.column_stack((x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]))

    def do_scan_for_bay(self):
        """Spin until the bay is seen (needed to plan the push), then line up."""
        self.track_rotation()
        if self.bay.known:
            return self.start_approach(*self.target, self.target_size, 'bay found')
        if self.turned > 2.0 * math.pi + 0.3:
            self.set_state('APPROACH_OBJECT', 'bay not seen: approaching the ball directly')
            return 0.0, 0.0
        return 0.0, self.v_search_w

    def do_line_up(self):
        """Drive round the ball to the line-up point (the ball counts as an obstacle)."""
        self.target = self.lidar_fix(*self.target, max_dist=0.4)   # the ball may have moved a bit
        lx, ly = gu.to_local(self.pose, *self.lineup_pt)
        if math.hypot(lx, ly) < 0.12:
            self.set_state('FACE_PUSH', 'behind the ball')
            return 0.0, 0.0
        if self.elapsed() > 45.0:
            self.set_state('APPROACH_OBJECT', 'could not reach the line-up point: approaching directly')
            return 0.0, 0.0
        gx, gy = self.orbit_waypoint()
        v, w, _ = self.drive_to(gx, gy, self.v_approach, 0.8)
        return v, w

    def orbit_waypoint(self):
        """Next point on the way to the line-up point, going AROUND the ball.

        Driving straight at a point behind the ball would mean pushing it. If the
        ball is in the way, the robot circles it at a safe radius, 50 degrees at a
        time, on the side where the remaining arc is shorter."""
        bx, by = self.target
        R = self.target_size / 2.0 + self.lineup_gap
        x, y, _ = self.pose
        a_robot = math.atan2(y - by, x - bx)
        a_goal = math.atan2(self.lineup_pt[1] - by, self.lineup_pt[0] - bx)
        diff = gu.wrap_angle(a_goal - a_robot)
        # Is the ball between us and the goal? (straight segment passes close to it)
        px, py = self.lineup_pt
        dx, dy = px - x, py - y
        L2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((bx - x) * dx + (by - y) * dy) / L2)) if L2 > 1e-6 else 0.0
        clear = math.hypot(x + t * dx - bx, y + t * dy - by) > self.target_size / 2.0 + 0.4
        if clear or abs(diff) < math.radians(50):
            return self.lineup_pt
        step = math.copysign(math.radians(50), diff)
        a = a_robot + step
        return bx + R * math.cos(a), by + R * math.sin(a)

    def do_face_push(self):
        """Turn to the push heading, then let the camera guide the final approach."""
        err = gu.wrap_angle(self.push_dir - self.pose[2])
        if abs(err) < 0.08:
            self.set_state('APPROACH_OBJECT', 'lined up with the ball and the bay')
            return 0.0, 0.0
        return 0.0, ru.clamp(1.5 * err, -0.6, 0.6)

    def do_push_segment(self):
        """Push the ball a short way along a free (but off-line) direction, holding the heading."""
        err = gu.wrap_angle(self.push_dir - self.pose[2])
        if self.travelled() > self.segment_len or (self.front_min < 0.95 and self.elapsed() > 1.5) \
                or self.elapsed() > 15.0:
            self.target = self.lidar_fix(*gu.to_world(self.pose, self.seat_x(self.target_size), 0.0), 0.5)
            self.set_state('BACK_OFF', 'segment pushed, backing off to plan again')
            return 0.0, 0.0
        return self.v_push, ru.clamp(1.5 * err, -0.3, 0.3)

    def do_back_off(self):
        """Reverse away from the ball, then plan the next push from where it is now."""
        if self.travelled() > -0.45 and self.elapsed() < 5.0:
            return -0.15, 0.0
        self.segments += 1
        self.gates_wide = False
        self.gate('stow')
        return self.start_approach(*self.target, self.target_size,
                                   f'ball moved, re-planning (push {self.segments}/{self.max_segments})')

    def do_explore(self):
        """Drive about 1.2 m towards open space (the longest free LiDAR direction), then search again."""
        if self.elapsed() < 0.15 or self.explore_goal is None:
            self.explore_goal = self.open_space_goal()
        lx, ly = gu.to_local(self.pose, *self.explore_goal)
        if math.hypot(lx, ly) < 0.15 or self.elapsed() > 12.0:
            self.set_state('SEARCH_OBJECT', 'explored')
            return 0.0, 0.0
        v, w, _ = self.drive_to(*self.explore_goal, 0.2, 0.6)
        return v, w

    def open_space_goal(self, step=1.2):
        """A point `step` ahead in the direction with the most free space (odom frame)."""
        best, best_th = -1.0, 0.0
        for th in np.radians(np.arange(-180, 180, 15)):
            pts = self.scan_pts
            c, s = math.cos(th), math.sin(th)
            if len(pts):
                along = pts @ np.array([c, s])
                perp = np.abs(pts @ np.array([-s, c]))
                hit = (along > 0) & (perp < self.avoid_half)
                free = float(along[hit].min()) if hit.any() else 8.0
            else:
                free = 8.0
            if free > best + 0.05:
                best, best_th = free, th
        return gu.to_world(self.pose, step * math.cos(best_th), step * math.sin(best_th))

    def do_approach_object(self):
        """Steer at the object (round obstacles); slow down near it; CAPTURE when it is at the funnel."""
        tx, ty = gu.to_local(self.pose, *self.target)
        tb = math.atan2(ty, tx)                       # bearing to the remembered target
        target_close = math.hypot(tx, ty) < 0.8
        best = None
        for d, wx, wy in self.candidates():
            ranged = d.distance > 0
            if not ranged and not target_close and abs(d.bearing) < 0.25:
                # Something else is already in the funnel (scooped up on the way): deliver it first
                self.target = gu.to_world(self.pose, self.funnel_back_x + 0.1, 0.0)
                self.target_size = 0.2
                self.set_state('CAPTURE', f'{d.colour} object picked up on the way')
                return 0.0, 0.0
            near = (math.hypot(wx - self.target[0], wy - self.target[1]) < 0.6 if ranged
                    else target_close and abs(gu.wrap_angle(d.bearing - tb)) < 0.35)
            if near and (best is None or abs(d.bearing - tb) < abs(best[0].bearing - tb)):
                best = (d, wx, wy)
        if best is not None:
            d, wx, wy = best
            self.seen_time = self.now_s()
            if d.distance > 0:
                if d.size > 0:
                    self.target_size = d.size
                if self.target_size >= self.large_size:
                    wx, wy = self.lidar_fix(wx, wy)
                self.target = (wx, wy)
            if d.distance < 0 or d.distance < self.capture_dist + self.target_size / 2.0:
                if abs(d.bearing) < 0.25:
                    self.set_state('CAPTURE', 'object at the funnel')
                    return 0.0, 0.0
                return 0.0, ru.clamp(1.5 * d.bearing, -0.5, 0.5)   # line it up first
            if d.distance < 1.3 and not self.gates_wide:
                # final approach: unfold the claw (extra wide round the big sphere),
                # standing still so the swinging arms cannot clip anything
                large = self.is_large()
                if not self.gate_once('wide' if large else 'open',
                                      ('wide',) if large else ('open',), 6.0):
                    return 0.0, ru.clamp(1.5 * d.bearing, -0.4, 0.4)
                self.gates_wide = True
            bearing = d.bearing
            if d.distance > 0.9 and self.bay_detour(*self.target) != tuple(self.target):
                # the object is on the far side of the bay: go round it first
                v, w, _ = self.drive_to(*self.target, self.v_approach, 0.8)
                return v, w
            if d.distance > 0.9:
                # Round obstacles between us and the object (the object itself is not an obstacle)
                lx, ly = gu.to_local(self.pose, *self.target)
                th = self.free_heading(d.bearing, d.distance - 0.5, ignore=(lx, ly),
                                       ignore_r=self.target_size / 2.0 + 0.25)
                if th is None:
                    return 0.0, 0.4
                bearing = gu.wrap_angle(th)
            v = ru.clamp(0.6 * (d.distance - 0.3), 0.06, self.v_approach)
            if abs(bearing) > 0.35:
                v = 0.0
            return v, ru.clamp(1.5 * bearing, -0.8, 0.8)
        # Lost from view: a large object is still tracked by the LiDAR
        if self.target_size >= self.large_size:
            self.target = self.lidar_fix(*self.target, max_dist=0.4)
            tx, ty = gu.to_local(self.pose, *self.target)
            tb = math.atan2(ty, tx)
        # If it was close it is probably just below the image
        if math.hypot(tx, ty) < 0.7 + self.target_size / 2.0 and abs(tb) < 0.4:
            self.set_state('CAPTURE', 'object close, below the image')
            return 0.0, 0.0
        # Going round the bay, the object is hidden behind its walls for a while:
        # keep heading for the last sighting instead of giving up
        detouring = self.bay_detour(*self.target) != tuple(self.target)
        if self.now_s() - self.seen_time > (40.0 if detouring else 6.0):
            self.set_state('SEARCH_OBJECT', 'lost the object')
            return 0.0, 0.0
        v, w, _ = self.drive_to(*self.target, self.v_approach if detouring else 0.12, 0.5)
        return v, w

    def do_capture(self):
        """Creep until the object sits in the funnel, then close the claw around it.

        The camera cannot see the floor contact any more, so this uses the last
        ranged sighting (self.target, odom frame) and odometry.
        """
        large = self.is_large()
        if not self.gates_wide:
            self.gate('wide' if large else 'open')
            self.gates_wide = True
        lx, ly = gu.to_local(self.pose, *self.target)
        if not self.gate_sent and lx > self.seat_x(self.target_size) - self.capture_creep and \
                self.travelled() < 0.6 and self.elapsed() < 10.0:
            return 0.08, ru.clamp(0.8 * math.atan2(ly, max(lx, 0.05)), -0.3, 0.3)
        if large:
            self.ball_seen_time = self.now_s()
            if self.lined_up and self.push_dev > 0.35 and self.segments < self.max_segments:
                self.set_state('PUSH_SEGMENT', 'ball at the funnel; pushing it clear of the wall/obstacle first')
                return 0.0, 0.0
            # Hook the fingers round the front of the sphere (they stop on it = 'gripping')
            if self.gate_once('hug', ('hugging', 'gripping'), 6.0):
                self.bay_tries = 0
                self.slot = self.plan_slot(self.target_size)
                self.set_state('SEARCH_BAY', f'big sphere held by the claw '
                               f'({(self.gate_state or "?").split()[0]}), slot lateral {self.slot[0]:+.2f} m')
            return 0.0, 0.0
        if self.gate_once('close', ('closed', 'gripping'), 8.0):
            self.bay_tries = 0
            self.slot = self.plan_slot(self.target_size)
            self.set_state('SEARCH_BAY', f'object caged ({(self.gate_state or "?").split()[0]}), '
                           f'slot lateral {self.slot[0]:+.2f} m')
        return 0.0, 0.0

    def do_search_bay(self):
        """If the bay is already known, go; otherwise spin slowly until it is seen."""
        if self.bay.known:
            self.slot = self.plan_slot(self.target_size)
            self.set_state('GOTO_STAGING', f'bay known from {self.bay.source}')
            return 0.0, 0.0
        self.track_rotation()
        if self.turned > 2.0 * math.pi + 0.3:
            if self.bay_tries < 3:
                # Obstacles can hide the bay: move to open space (object still caged) and look again
                self.bay_tries += 1
                self.explore_goal = self.open_space_goal()
                self.set_state('MOVE_FOR_BAY', f'bay not seen, moving to look again ({self.bay_tries}/3)')
                return 0.0, 0.0
            self.fail('bay not found')
            return 0.0, 0.0
        return 0.0, 0.5 * self.carry_w()

    def do_move_for_bay(self):
        """Carry the object to more open space, then search for the bay again."""
        lx, ly = gu.to_local(self.pose, *self.explore_goal)
        if math.hypot(lx, ly) < 0.15 or self.elapsed() > 12.0:
            self.set_state('SEARCH_BAY', 'moved')
            return 0.0, 0.0
        half = max(self.avoid_half, self.target_size / 2.0 + 0.1)
        v, w, _ = self.drive_to(*self.explore_goal, self.v_carry, self.carry_w(), half_width=half)
        return v, w

    def do_goto_staging(self):
        """Drive (object caged) to a point in front of the planned slot, round obstacles."""
        sx, sy = self.staging_point()
        half = max(self.avoid_half, self.target_size / 2.0 + 0.05)
        if self.is_large() and not self.ball_in_claw():
            self.set_state('SEARCH_OBJECT', 'lost the big sphere while carrying it')
            return 0.0, 0.0
        if self.elapsed() > 40.0:
            # Probably boxed in by obstacles: carry it to open space and come back
            self.explore_goal = self.open_space_goal()
            self.set_state('MOVE_FOR_BAY', 'no way through to the staging point, trying from elsewhere')
            return 0.0, 0.0
        v, w, dist = self.drive_to(sx, sy, self.v_carry, self.carry_w(), half_width=half)
        if dist < self.goal_tol:
            if self.relocates < self.max_relocates:
                self.set_state('LOCATE_BAY', 'at staging point: measuring the bay again')
            else:
                self.set_state('ALIGN', 'at staging point')
            return 0.0, 0.0
        return v, w

    # ------------------------------------------------------------ fresh bay fix (v11)
    def do_locate_bay(self):
        """Measure the bay again from live LiDAR before pushing (v11).

        The bay is remembered in the odom frame, and wheel odometry drifts (in Gazebo
        the wheels slip, most of all while carrying the big sphere), so after a long
        carry the memory can be 0.5 m out: the robot then pushed into a side wall end
        or 'delivered' the sphere outside the bay. Here the robot faces the bay and
        collects fresh sightings; with the big sphere in front (it hides the middle of
        the scan) it also turns ~60 deg each way to see the walls past it. The bay
        estimate is then replaced by the median of the fresh sightings."""
        if self.is_large() and not self.ball_in_claw():
            self.set_state('SEARCH_OBJECT', 'lost the big sphere before pushing it in')
            return 0.0, 0.0
        if self.locate_phase is None:
            self.fresh_bay, self.locate_phase, self.locate_t = [], 0, None
        # headings relative to the remembered bay: straight at it, past the object either
        # side, then (memory badly off) further round, up to a full look-around
        looks = [0.0, self.locate_look, -self.locate_look, 2.1, -2.1, math.pi]
        heading = gu.wrap_angle(self.bay.yaw + looks[self.locate_phase])
        err = gu.wrap_angle(heading - self.pose[2])
        if abs(err) > 0.12 and self.locate_t is None:
            return 0.0, ru.clamp(1.5 * err, -self.carry_w(), self.carry_w())
        if self.locate_t is None:
            self.locate_t = self.now_s()                          # facing it: start looking
        if self.now_s() - self.locate_t < self.locate_dwell:
            return 0.0, ru.clamp(1.0 * err, -0.2, 0.2)
        enough = len(self.fresh_bay) >= self.locate_min
        if not enough and self.locate_phase < len(looks) - 1:
            self.locate_phase += 1                                # look past the object
            self.locate_t = None
            return 0.0, 0.0
        return self.finish_locate()

    def finish_locate(self):
        self.relocates += 1
        self.locate_phase = None
        near = [f for f in self.fresh_bay if math.hypot(f[0] - self.bay.x, f[1] - self.bay.y) < 2.5]
        if len(near) < 2:
            if self.bay_resets < 1:
                # Not where we remember it at all: the memory is badly out. Forget it and
                # search for the bay from scratch (spin, then move and look again)
                self.bay_resets += 1
                self.relocates = 0
                self.bay = BayEstimate()
                self.bay_tries = 0
                self.get_logger().warn('bay not seen from the staging point: forgetting it and searching again')
                self.set_state('SEARCH_BAY', 'remembered bay position is wrong, searching again')
                return 0.0, 0.0
            self.get_logger().warn('bay not seen again from the staging point: using the remembered position')
            self.set_state('ALIGN', 'bay not re-measured (kept the memory)')
            return 0.0, 0.0
        arr = np.array(near)
        old = (self.bay.x, self.bay.y, self.bay.yaw)
        self.bay.x, self.bay.y = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        self.bay.yaw = math.atan2(float(np.mean(np.sin(arr[:, 2]))), float(np.mean(np.cos(arr[:, 2]))))
        self.bay.width = float(np.median(arr[:, 3]))
        self.bay.source, self.bay.count, self.bay.rejects = 'lidar', 5, 0
        shift = math.hypot(self.bay.x - old[0], self.bay.y - old[1])
        turn = math.degrees(abs(gu.wrap_angle(self.bay.yaw - old[2])))
        sx, sy = self.staging_point()
        off = math.hypot(sx - self.pose[0], sy - self.pose[1])
        why = f'bay re-measured from {len(near)} sightings: moved {shift:.2f} m, turned {turn:.0f} deg'
        if off > self.goal_tol + 0.05:
            self.set_state('GOTO_STAGING', why + ', going to the corrected staging point')
        else:
            self.set_state('ALIGN', why)
        return 0.0, 0.0

    def do_retry_back(self):
        """The push was blocked while the object was still outside the bay (we were off
        line): back up, then measure the bay again and retry instead of letting go."""
        if self.travelled() > -0.5 and self.elapsed() < 6.0:
            return -0.12, 0.0
        self.set_state('LOCATE_BAY', 'blocked outside the bay: measuring it again')
        return 0.0, 0.0

    def do_align(self):
        """Face straight into the bay."""
        if self.is_large() and not self.ball_in_claw():
            self.set_state('SEARCH_OBJECT', 'lost the big sphere before pushing it in')
            return 0.0, 0.0
        err = gu.wrap_angle(self.bay.yaw - self.pose[2])
        if abs(err) < self.yaw_tol:
            self.set_state('PUSH_IN', 'aligned')
            return 0.0, 0.0
        return 0.0, ru.clamp(1.5 * err, -self.carry_w(), self.carry_w())

    def do_push_in(self):
        """Follow the slot's line through the opening to the planned depth (or the wall, or a stall)."""
        along, lat = self.bay.to_bay_frame(self.pose[0], self.pose[1])
        target = self.slot[1]
        stalled = self.push_stalled()
        # the finger tips (and the big sphere) stick out in front of the robot
        stop_front = max(self.push_stop_front, self.reach(self.target_size) + 0.05,
                         self.seat_x(self.target_size) + self.target_size / 2.0 + 0.05)
        if along > target or self.front_min < stop_front or stalled:
            why = 'stalled' if stalled else f'depth {along:.2f}/{target:.2f} m, front {self.front_min:.2f} m'
            centre = along + self.seat_x(self.target_size)       # object centre, bay frame
            outside = centre < self.target_size / 2.0 + 0.10
            if along <= target and outside and self.retries < self.max_retries:
                # something in the way and the object is not in yet: never let go out here
                self.retries += 1
                self.relocates = 0
                self.set_state('RETRY_BACK', f'blocked before the bay ({why}), retry {self.retries}/{self.max_retries}')
                return 0.0, 0.0
            self.set_state('RELEASE', f'pushed in ({why})')
            return 0.0, 0.0
        # Line following: head back towards the slot line, more strongly the further off it
        want = gu.wrap_angle(self.bay.yaw - math.atan(2.0 * (lat - self.slot[0])))
        w = ru.clamp(2.0 * gu.wrap_angle(want - self.pose[2]), -0.5, 0.5)
        # ease in: a ball that hits the back wall hard bounces back out of the bay
        v = self.v_push if target - along > 0.25 else 0.06
        return v, w

    def push_stalled(self):
        """True if the wall ahead has not come closer for stall_time seconds (wheels slipping)."""
        now = self.now_s()
        if not math.isfinite(self.front_min):
            return False
        self.progress.append((now, self.front_min))
        self.progress = [(t, d) for t, d in self.progress if now - t <= self.stall_time]
        if now - self.state_since < self.stall_time + 0.5 or len(self.progress) < 5 \
                or self.front_min > 0.6:
            return False
        return self.progress[0][1] - self.progress[-1][1] < 0.02

    def do_release(self):
        """Let go without disturbing the object.

        1. stand still for settle_time so a ball stops rolling against the claw
        2. open the fingers ('release' folds them back for small objects,
           'let_go' points them straight ahead round the big sphere; neither
           swings out into the bay walls)
        3. stand still again before backing out
        """
        if self.elapsed() < self.settle_time:
            return 0.0, 0.0
        if not self.gate_sent:
            along, lat = self.bay.to_bay_frame(self.pose[0], self.pose[1])
            centre = along + self.seat_x(self.target_size)
            self.occupied.append((lat, centre, self.target_size / 2.0))
            self.delivered_pos.append(gu.to_world(self.pose, self.seat_x(self.target_size), 0.0))
        cmd, done = ('let_go', ('let_go',)) if self.is_large() else ('release', ('released',))
        if self.gate_once(cmd, done, 4.0):
            if self.released_at is None:
                self.released_at = self.now_s()
            if self.now_s() - self.released_at >= self.settle_time:
                self.released_at = None
                self.set_state('BACK_OUT', 'object released and settled')
        return 0.0, 0.0

    def do_back_out(self):
        """Reverse straight out until clear of the opening."""
        along, _ = self.bay.to_bay_frame(self.pose[0], self.pose[1])
        if along < -self.back_out_dist or self.elapsed() > 15.0:
            self.delivered += 1
            if self.target_size < self.large_size:
                self.small_delivered += 1
            else:
                self.large_memory = None
            if self.delivered >= self.max_objects:
                self.gate('stow')
                self.set_state('DONE', f'{self.delivered} object(s) delivered')
                self.pub_mode_req.publish(String(data='manual'))
            else:
                self.explore_tries = 0
                self.set_state('OPEN_GATES', f'{self.delivered} delivered, looking for the next')
            return 0.0, 0.0
        # back away gently at first so the object is not dragged or set rolling
        return (-0.08 if self.travelled() > -0.3 else -self.v_back), 0.0

    def publish_markers(self):
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        if self.bay.known:
            arr.markers.append(ru.make_marker('odom', stamp, 'bay', 0, Marker.ARROW, (1, 0.5, 0, 1),
                                              (0.6, 0.08, 0.08), self.bay.x, self.bay.y, 0.05, self.bay.yaw))
            sx, sy = self.staging_point()
            arr.markers.append(ru.make_marker('odom', stamp, 'staging', 0, Marker.SPHERE, (1, 1, 0, 0.8),
                                              0.12, sx, sy, 0.06))
        if self.target is not None and self.state in ('APPROACH_OBJECT', 'CAPTURE'):
            arr.markers.append(ru.make_marker('odom', stamp, 'target', 0, Marker.SPHERE, (1, 0, 1, 0.8),
                                              0.15, self.target[0], self.target[1], 0.1))
        if self.pose is not None:
            arr.markers.append(ru.make_marker('odom', stamp, 'state', 0, Marker.TEXT_VIEW_FACING,
                                              (1, 1, 1, 1), (0, 0, 0.12), self.pose[0], self.pose[1], 0.6,
                                              text=self.state))
        self.pub_mrk.publish(arr)


def main():
    rclpy.init()
    node = AutoPush()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub_cmd.publish(ru.twist())
        node.destroy_node()
        rclpy.try_shutdown()
