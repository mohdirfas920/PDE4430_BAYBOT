"""cmd_mux_safety: the only node that drives the wheels.

Picks a velocity source, applies safety limits and publishes the
TwistStamped the diff_drive_controller expects.

    teleop  (/cmd_vel_teleop, Twist) --\
                                        >-- select --> limit --> /cmd_vel (TwistStamped)
    auto    (/cmd_vel_auto,   Twist) --/        ^          ^
                                                |          |
                  /baybot/mode, /baybot/estop --+    /scan (distances front / rear)

Rules
  * E-stop (/baybot/estop true) always wins: zero velocity.
  * A non-zero teleop command always overrides autonomy and switches the
    mode back to "manual" (a human can take over at any time).
  * In "auto" mode the auto_push command is used.
  * A source that has gone quiet for longer than `cmd_timeout` counts as zero.
  * Forward speed is reduced as the nearest LiDAR return in the corridor ahead
    gets close. Inside `front_stop_dist` the robot may only CREEP forward
    (`creep_speed`): pushing is its job, so contact is allowed, but only slowly.
    Returns inside the funnel ("payload zone") are ignored, so a caged cylinder
    does not block the robot. Reversing is stopped if something is close behind.
  * If no LiDAR scan has arrived recently, speed is capped at `blind_speed`.

Owns the mode: publishes /baybot/mode (latched) and listens to
/baybot/mode_request from teleop, auto_push or the command line:
    ros2 topic pub --once /baybot/mode_request std_msgs/String "{data: auto}"
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String

from baybot_tasks import ros_utils as ru


class CmdMuxSafety(Node):
    """Velocity multiplexer + safety filter (see module docstring)."""

    def __init__(self):
        super().__init__('cmd_mux_safety')
        p = self.declare_parameter
        self.rate = p('rate', 20.0).value
        self.cmd_timeout = p('cmd_timeout', 0.5).value
        self.max_v = p('max_linear', 0.35).value
        self.max_w = p('max_angular', 1.2).value
        # Corridor the robot sweeps: |y| < corridor_half (m), in the LiDAR frame
        self.corridor_half = p('corridor_half_width', 0.24).value
        # Behind, only the chassis + wheels sweep (the claw is in front): narrower, so bay
        # walls alongside the robot never block backing out of the bay
        self.rear_half = p('rear_half_width', 0.21).value
        # Anything closer than this in front is inside the funnel = the payload
        self.payload_x = p('payload_zone_x', 0.45).value
        self.front_stop = p('front_stop_dist', 0.55).value    # x distance ahead
        self.front_slow = p('front_slow_dist', 1.00).value
        self.creep = p('creep_speed', 0.06).value
        self.rear_stop = p('rear_stop_dist', 0.30).value      # -x distance behind
        self.scan_timeout = p('scan_timeout', 1.0).value
        self.blind_speed = p('blind_speed', 0.10).value
        self.frame_id = p('frame_id', 'base_footprint').value

        self.mode = 'manual'
        self.estop = False
        self.teleop = (Twist(), None)   # (command, receive time)
        self.auto = (Twist(), None)
        self.front_min = math.inf
        self.rear_min = math.inf
        self.last_scan = None
        # v8 claw: while the arms are splayed round the big sphere, LiDAR returns
        # inside this disk ahead of the robot are the sphere itself, not an obstacle
        self.ball_disk = (p('ball_seat_x', 0.504).value, p('ball_disk_radius', 0.36).value)
        self.claw_around_ball = False

        self.pub_cmd = self.create_publisher(TwistStamped, ru.TOPIC_CMD_OUT, 10)
        self.pub_mode = self.create_publisher(String, ru.TOPIC_MODE, ru.LATCHED_QOS)
        self.pub_status = self.create_publisher(String, ru.TOPIC_SAFETY, 10)

        self.create_subscription(String, ru.TOPIC_GATE_STATE, self.on_gate, ru.LATCHED_QOS)
        self.create_subscription(Twist, ru.TOPIC_CMD_TELEOP, self.on_teleop, 10)
        self.create_subscription(Twist, ru.TOPIC_CMD_AUTO, self.on_auto, 10)
        self.create_subscription(String, ru.TOPIC_MODE_REQ, self.on_mode_request, 10)
        self.create_subscription(Bool, ru.TOPIC_ESTOP, self.on_estop, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, ru.SENSOR_QOS)

        self.set_mode('manual')
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info('cmd_mux_safety ready: teleop on /cmd_vel_teleop, auto on /cmd_vel_auto')

    # ------------------------------------------------------------ inputs
    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_teleop(self, msg):
        self.teleop = (msg, self.now_s())
        if self.mode == 'auto' and (abs(msg.linear.x) > 1e-3 or abs(msg.angular.z) > 1e-3):
            self.get_logger().warn('Teleop input: taking over from autonomy (mode -> manual)')
            self.set_mode('manual')

    def on_auto(self, msg):
        self.auto = (msg, self.now_s())

    def on_mode_request(self, msg):
        req = msg.data.strip().lower()
        if req in ('manual', 'auto'):
            self.set_mode(req)
        else:
            self.get_logger().warn(f'Ignoring unknown mode request "{msg.data}"')

    def on_estop(self, msg):
        if msg.data != self.estop:
            self.get_logger().warn(f'E-STOP {"ENGAGED" if msg.data else "released"}')
        self.estop = msg.data
        if self.estop:
            self.set_mode('manual')

    def on_gate(self, msg):
        """Arms splayed (open/wide/hug/let_go targets) = something big may sit between them."""
        try:
            arm_target = float(msg.data.split('a=')[1].split('/')[1].split()[0])
        except (IndexError, ValueError):
            self.claw_around_ball = False
            return
        self.claw_around_ball = 2.3 < arm_target < 2.9

    def on_scan(self, msg):
        """Distance to the nearest return in the corridor ahead of / behind the robot."""
        r = np.asarray(msg.ranges, dtype=float)
        a = msg.angle_min + msg.angle_increment * np.arange(r.size)
        ok = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        x, y = r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])
        in_corridor = np.abs(y) < self.corridor_half
        ahead = in_corridor & (x > self.payload_x)
        if self.claw_around_ball:
            bx, br = self.ball_disk
            ahead &= np.hypot(x - bx, y) > br
        behind = (np.abs(y) < self.rear_half) & (x < -0.12)      # behind the chassis, not walls alongside it
        self.front_min = float(x[ahead].min()) if ahead.any() else math.inf
        self.rear_min = float((-x[behind]).min()) if behind.any() else math.inf
        self.last_scan = self.now_s()

    # ------------------------------------------------------------ logic
    def set_mode(self, mode):
        self.mode = mode
        self.pub_mode.publish(String(data=mode))

    def fresh(self, stamped):
        """Return the command if it arrived within cmd_timeout, else None."""
        cmd, t = stamped
        if t is None or self.now_s() - t > self.cmd_timeout:
            return None
        return cmd

    def select(self):
        """Choose the active command and name its source."""
        if self.estop:
            return ru.twist(), 'estop'
        tele = self.fresh(self.teleop)
        if tele is not None and (abs(tele.linear.x) > 1e-3 or abs(tele.angular.z) > 1e-3):
            return tele, 'teleop'
        if self.mode == 'auto':
            auto = self.fresh(self.auto)
            if auto is not None:
                return auto, 'auto'
            return ru.twist(), 'auto(waiting)'
        return ru.twist(), 'idle'

    def limit(self, v, w):
        """Apply speed caps and the distance-based safety rules. Returns (v, w, note)."""
        note = []
        v = ru.clamp(v, -self.max_v, self.max_v)
        w = ru.clamp(w, -self.max_w, self.max_w)
        blind = self.last_scan is None or self.now_s() - self.last_scan > self.scan_timeout
        if blind:
            v = ru.clamp(v, -self.blind_speed, self.blind_speed)
            note.append('NO_SCAN')
        if v > 0.0 and not blind:
            if self.front_min <= self.front_stop:
                if v > self.creep:
                    v = self.creep
                    note.append('FRONT_CREEP')
            elif self.front_min < self.front_slow:
                k = (self.front_min - self.front_stop) / (self.front_slow - self.front_stop)
                cap = max(self.creep, k * self.max_v)
                if v > cap:
                    v = cap
                    note.append('FRONT_SLOW')
        if v < 0.0 and not blind and self.rear_min <= self.rear_stop:
            v = 0.0
            note.append('REAR_STOP')
        return v, w, ','.join(note) or 'ok'

    def tick(self):
        cmd, source = self.select()
        v, w, note = self.limit(cmd.linear.x, cmd.angular.z)

        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.frame_id
        out.twist.linear.x = v
        out.twist.angular.z = w
        self.pub_cmd.publish(out)

        self.pub_status.publish(String(data=(
            f'mode={self.mode} src={source} v={v:+.2f} w={w:+.2f} '
            f'front={self.front_min:.2f} rear={self.rear_min:.2f} {note}')))


def main():
    rclpy.init()
    node = CmdMuxSafety()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
