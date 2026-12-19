"""status_monitor: a one-screen terminal dashboard for BayBot.

    ros2 run baybot_tasks status_monitor

Shows, refreshed twice a second: mode, safety filter output, gate state,
autonomy state, odometry pose and speed, and what the camera and LiDAR
currently detect. Handy during teleoperation and in the demo video.
"""
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

from baybot_interfaces.msg import DetectionArray
from baybot_tasks import geometry_utils as gu
from baybot_tasks import ros_utils as ru


class StatusMonitor(Node):
    """Collect the latest status messages and print them as a dashboard."""

    def __init__(self):
        super().__init__('status_monitor')
        self.data = {'mode': '?', 'safety': '-', 'gate': '-', 'auto': '-'}
        self.odom = None
        self.cam = []
        self.lidar = []
        self.create_subscription(String, ru.TOPIC_MODE, lambda m: self.put('mode', m), ru.LATCHED_QOS)
        self.create_subscription(String, ru.TOPIC_SAFETY, lambda m: self.put('safety', m), 10)
        self.create_subscription(String, ru.TOPIC_GATE_STATE, lambda m: self.put('gate', m), ru.LATCHED_QOS)
        self.create_subscription(String, ru.TOPIC_AUTO_STATE, lambda m: self.put('auto', m), ru.LATCHED_QOS)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(DetectionArray, '/camera/detections',
                                 lambda m: setattr(self, 'cam', m.detections), 10)
        self.create_subscription(DetectionArray, '/lidar/detections',
                                 lambda m: setattr(self, 'lidar', m.detections), 10)
        self.create_timer(0.5, self.draw)

    def put(self, key, msg):
        self.data[key] = msg.data

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        self.odom = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                     gu.yaw_from_quaternion(q.x, q.y, q.z, q.w),
                     msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    @staticmethod
    def fmt(d):
        dist = f'{d.distance:4.2f} m' if d.distance >= 0 else ' close'
        extra = f' size {d.size:.2f}' if d.size > 0 else ''
        return (f'  {d.label:<13} {d.colour:<6} {dist} @ {math.degrees(d.bearing):+6.1f} deg'
                f'{extra}  conf {d.confidence:.1f}')

    def draw(self):
        lines = ['\033[2J\033[H=== BayBot status ===',
                 f'mode   : {self.data["mode"]}',
                 f'safety : {self.data["safety"]}',
                 f'gates  : {self.data["gate"]}',
                 f'auto   : {self.data["auto"]}']
        if self.odom:
            x, y, yaw, v, w = self.odom
            lines.append(f'odom   : x={x:+.2f} y={y:+.2f} yaw={math.degrees(yaw):+6.1f} deg   '
                         f'v={v:+.2f} m/s w={w:+.2f} rad/s')
        lines.append(f'camera : {len(self.cam)} detection(s)')
        lines += [self.fmt(d) for d in self.cam]
        lines.append(f'lidar  : {len(self.lidar)} detection(s)')
        lines += [self.fmt(d) for d in self.lidar]
        print('\n'.join(lines), flush=True)


def main():
    rclpy.init()
    node = StatusMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
