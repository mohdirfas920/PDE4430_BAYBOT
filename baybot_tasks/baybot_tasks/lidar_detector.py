"""lidar_detector: find the loading bay (and tall round objects) in the 2D LiDAR scan.

    /scan (sensor_msgs/LaserScan) --> /lidar/detections (baybot_interfaces/DetectionArray)
                                  --> /lidar/markers    (visualization_msgs/MarkerArray)

Pipeline (geometry in baybot_tasks/geometry_utils.py, unit tested)
  1. ranges -> 2D points in the LiDAR frame
  2. cluster consecutive points (a jump > cluster_gap starts a new object);
     cluster ends we can see past are "free ends" (open ends of walls)
  3. split each cluster into straight segments (split-and-merge)
  4. walls  = long, straight segments
     bay    = a back wall with perpendicular side wall(s) at its ends, ending
              in the open (free end) -> the opening lies between the two free
              wall ends; room corners are rejected because their walls do not
              end in the open
     objects = short clusters that fit a circle of plausible radius
              (only tall objects reach the scan plane, e.g. the cylinder)
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker, MarkerArray

from baybot_interfaces.msg import Detection, DetectionArray
from baybot_tasks import geometry_utils as gu
from baybot_tasks import ros_utils as ru


class LidarDetector(Node):
    """Wall/bay and round-object detection from a single scan."""

    def __init__(self):
        super().__init__('lidar_detector')
        p = self.declare_parameter
        self.lidar_x = p('lidar_x', 0.0).value          # LiDAR position in base_link
        self.cluster_gap = p('cluster_gap', 0.10).value
        self.split_threshold = p('split_threshold', 0.03).value
        self.min_wall = p('min_wall_length', 0.30).value
        self.bay_min_width = p('bay_min_width', 0.6).value
        self.bay_max_width = p('bay_max_width', 2.5).value
        self.corner_tol = p('corner_tolerance', 0.25).value
        self.obj_min_r = p('object_min_radius', 0.03).value
        self.obj_max_r = p('object_max_radius', 0.30).value
        self.frame_id = p('frame_id', 'base_footprint').value

        self.pub_det = self.create_publisher(DetectionArray, '/lidar/detections', 10)
        self.pub_mrk = self.create_publisher(MarkerArray, '/lidar/markers', 2)
        self.create_subscription(LaserScan, '/scan', self.on_scan, ru.SENSOR_QOS)
        self.get_logger().info('lidar_detector ready')

    def on_scan(self, msg):
        pts, _ = gu.scan_to_points(msg.ranges, msg.angle_min, msg.angle_increment,
                                   msg.range_min, msg.range_max, self.lidar_x)
        clusters = gu.cluster_points(pts, self.cluster_gap, angle_increment=msg.angle_increment)
        free = gu.free_ends(pts, clusters)

        segments, objects = [], []
        for idx in clusters:
            cpts = pts[idx]
            extent = np.linalg.norm(cpts[-1] - cpts[0]) if len(cpts) > 1 else 0.0
            segs = gu.split_and_merge(cpts, self.split_threshold)
            long_segs = [s for s in segs if np.linalg.norm(s[1] - s[0]) >= self.min_wall]
            segments.extend(long_segs)
            if not long_segs and 4 <= len(cpts) and extent < 2 * self.obj_max_r:
                obj = self.round_object(cpts)
                if obj is not None:
                    objects.append(obj)

        out = DetectionArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.frame_id
        bay = gu.find_bay(segments, self.bay_min_width, self.bay_max_width,
                          self.min_wall, self.corner_tol, free_points=free)
        if bay is not None:
            cx, cy = bay['centre']
            out.detections.append(Detection(
                label='bay_opening', source='lidar', x=cx, y=cy,
                bearing=math.atan2(cy, cx), distance=math.hypot(cx, cy),
                size=bay['width'], orientation=bay['inward_yaw'],
                confidence=float(max(0.1, 1.0 - bay['score']))))
        out.detections.extend(objects)
        self.pub_det.publish(out)
        self.publish_markers(segments, bay, objects)

    def round_object(self, cpts):
        """Circle fit on a short cluster; Detection if the radius is plausible."""
        fit = gu.fit_circle(cpts)
        if fit is None:
            return None
        cx, cy, r, rms = fit
        if not (self.obj_min_r <= r <= self.obj_max_r) or rms > 0.02:
            return None
        return Detection(label='object', source='lidar', x=float(cx), y=float(cy),
                         bearing=math.atan2(cy, cx), distance=math.hypot(cx, cy),
                         size=float(2 * r), confidence=float(max(0.1, 1.0 - rms * 30)))

    def publish_markers(self, segments, bay, objects):
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        line_pts = []
        for a, b, _ in segments:
            line_pts += [(a[0], a[1], 0.31), (b[0], b[1], 0.31)]
        arr.markers.append(ru.make_marker(self.frame_id, stamp, 'walls', 0, Marker.LINE_LIST,
                                          (0.3, 0.8, 1.0, 1.0), (0.03, 0, 0), points=line_pts))
        if bay is not None:
            cx, cy = bay['centre']
            pts = []
            for a, b in bay['walls']:     # back wall + one or two side walls
                pts += [(a[0], a[1], 0.35), (b[0], b[1], 0.35)]
            arr.markers.append(ru.make_marker(self.frame_id, stamp, 'bay', 0, Marker.LINE_LIST,
                                              (1.0, 0.6, 0.0, 1.0), (0.06, 0, 0), points=pts))
            arr.markers.append(ru.make_marker(self.frame_id, stamp, 'bay', 1, Marker.ARROW,
                                              (1.0, 0.6, 0.0, 1.0), (0.5, 0.06, 0.06),
                                              cx, cy, 0.05, bay['inward_yaw']))
        for i, o in enumerate(objects):
            arr.markers.append(ru.make_marker(self.frame_id, stamp, 'lidar_objects', i, Marker.CYLINDER,
                                              (0.8, 0.8, 0.2, 0.8), (o.size, o.size, 0.3),
                                              o.x, o.y, 0.15))
        self.pub_mrk.publish(arr)


def main():
    rclpy.init()
    node = LidarDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
