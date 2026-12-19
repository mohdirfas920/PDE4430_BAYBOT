"""Small ROS helpers shared by the BayBot nodes (messages, markers, QoS)."""
import math

from geometry_msgs.msg import Point, Twist
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker

# Topic names in one place, so every node agrees
TOPIC_CMD_TELEOP = '/cmd_vel_teleop'     # geometry_msgs/Twist from a human
TOPIC_CMD_AUTO = '/cmd_vel_auto'         # geometry_msgs/Twist from auto_push
TOPIC_CMD_OUT = '/cmd_vel'               # geometry_msgs/TwistStamped to diff_drive_controller
TOPIC_MODE = '/baybot/mode'              # std_msgs/String "manual" | "auto" (latched)
TOPIC_MODE_REQ = '/baybot/mode_request'  # std_msgs/String requests to change mode
TOPIC_ESTOP = '/baybot/estop'            # std_msgs/Bool
TOPIC_SAFETY = '/safety/status'          # std_msgs/String
TOPIC_GATE_CMD = '/gate/command'         # std_msgs/String "stow" | "open" | "close" | "<rad>"
TOPIC_GATE_STATE = '/gate/state'         # std_msgs/String
TOPIC_AUTO_STATE = '/auto/state'         # std_msgs/String

# Sensor data: newest sample matters, a dropped one does not
SENSOR_QOS = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
# State topics: late subscribers still get the last value
LATCHED_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)


def twist(v=0.0, w=0.0):
    """A Twist with forward speed v (m/s) and turn rate w (rad/s)."""
    t = Twist()
    t.linear.x = float(v)
    t.angular.z = float(w)
    return t


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def yaw_to_quaternion(yaw):
    """(x, y, z, w) for a rotation of yaw about z."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def make_marker(frame, stamp, ns, mid, mtype, rgba, scale, x=0.0, y=0.0, z=0.0, yaw=0.0,
                points=None, text='', lifetime_s=0.5):
    """Build a visualization_msgs/Marker in one call."""
    m = Marker()
    m.header.frame_id = frame
    m.header.stamp = stamp
    m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
    m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
    q = yaw_to_quaternion(yaw)
    m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q
    sx, sy, sz = scale if isinstance(scale, (tuple, list)) else (scale, scale, scale)
    m.scale.x, m.scale.y, m.scale.z = float(sx), float(sy), float(sz)
    m.color.r, m.color.g, m.color.b, m.color.a = [float(c) for c in rgba]
    m.text = text
    m.lifetime.sec = int(lifetime_s)
    m.lifetime.nanosec = int((lifetime_s % 1.0) * 1e9)
    for p in points or []:
        m.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2]) if len(p) > 2 else 0.0))
    return m
