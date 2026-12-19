"""camera_detector: find the objects and the bay's floor strip in the camera image.

No ground-truth topics are used: everything comes from the image, the camera
intrinsics and the known mounting of the camera on the robot.

    /camera/image_raw   (sensor_msgs/Image)       --\
    /camera/camera_info (sensor_msgs/CameraInfo)  ---+--> /camera/detections  (baybot_interfaces/DetectionArray)
                                                     +--> /camera/debug_image (sensor_msgs/Image, annotated)
                                                     +--> /camera/markers     (visualization_msgs/MarkerArray)

Method
  1. Convert to HSV and threshold each configured colour (perception.yaml).
  2. Objects: each blob's lowest pixel is where it touches the floor. Because the
     camera height and tilt are known, that pixel's ray hits the floor at one
     point -> position in base_link (flat-floor assumption). Width and height in
     metres follow from the pixel size and the depth, and the shape is classified
     as large sphere / small sphere / cylinder.
  3. Strip: every strip pixel is projected to the floor; a line fit gives the
     strip's centre and direction, and the normal pointing away from the robot
     is the direction INTO the bay.
"""
import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from visualization_msgs.msg import Marker, MarkerArray

from baybot_interfaces.msg import Detection, DetectionArray
from baybot_tasks import ros_utils as ru
from baybot_tasks import vision_utils as vu

LABEL_COLOURS = {   # RViz marker colours
    'large_sphere': (1.0, 0.2, 0.2, 0.9), 'small_sphere': (0.2, 0.4, 1.0, 0.9),
    'cylinder': (0.2, 0.9, 0.3, 0.9), 'object': (0.9, 0.9, 0.9, 0.9),
}


class CameraDetector(Node):
    """Colour + geometry based detector for objects and the bay strip."""

    def __init__(self):
        super().__init__('camera_detector')
        p = self.declare_parameter
        self.cam_x = p('camera_x', 0.13).value
        self.cam_z = p('camera_z', 0.27).value
        self.pitch = p('camera_pitch', 0.35).value
        self.hfov = p('hfov', 1.396).value
        self.colours = list(p('object_colours', ['red', 'blue', 'green']).value)
        self.ranges = {c: list(p(f'hsv_{c}', [0, 0, 0, 0, 0, 0]).value) for c in self.colours}
        self.strip_range = list(p('strip_hsv', [20, 120, 120, 35, 255, 255]).value)
        self.min_area = p('min_area', 120).value
        self.strip_min_area = p('strip_min_area', 250).value
        self.max_range = p('max_range', 5.0).value
        self.large_min_width = p('large_min_width', 0.20).value
        self.cylinder_aspect = p('cylinder_aspect', 1.5).value
        self.publish_debug = p('publish_debug', True).value
        # Optional prior knowledge (from the brief): colour -> label and diameter.
        # Used when a colour is listed, because the floor-contact estimate of size
        # goes wrong when an object's bottom is hidden behind an obstacle. The
        # shape classifier is still used for unlisted colours.
        known = list(p('known_colours', ['']).value)
        labels = list(p('known_labels', ['']).value)
        sizes = list(p('known_sizes', [0.0]).value)
        self.known = {c: (l, float(z)) for c, l, z in zip(known, labels, sizes) if c}
        self.frame_id = p('frame_id', 'base_footprint').value

        self.camera = None   # GroundCamera, built from camera_info (or hfov on the first image)

        self.pub_det = self.create_publisher(DetectionArray, '/camera/detections', 10)
        self.pub_dbg = self.create_publisher(Image, '/camera/debug_image', 2)
        self.pub_mrk = self.create_publisher(MarkerArray, '/camera/markers', 2)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.on_info, ru.SENSOR_QOS)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, ru.SENSOR_QOS)
        self.get_logger().info(f'camera_detector ready: colours {self.colours}, strip {self.strip_range}')

    # ------------------------------------------------------------ camera model
    def on_info(self, msg):
        """Use the real intrinsics once they arrive (K = [fx 0 cx; 0 fy cy; 0 0 1])."""
        if msg.k[0] <= 0.0:
            return
        if self.camera is None or self.camera.fx != msg.k[0]:
            self.camera = vu.GroundCamera(msg.k[0], msg.k[4], msg.k[2], msg.k[5],
                                          self.cam_x, self.cam_z, self.pitch)
            self.get_logger().info(f'Camera intrinsics: fx={msg.k[0]:.1f} cx={msg.k[2]:.1f} cy={msg.k[5]:.1f}')

    # ------------------------------------------------------------ main callback
    def on_image(self, msg):
        try:
            rgb = vu.image_msg_to_rgb(msg.data, msg.width, msg.height, msg.encoding, msg.step)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        if self.camera is None:
            self.camera = vu.GroundCamera.from_fov(msg.width, msg.height, self.hfov,
                                                   self.cam_x, self.cam_z, self.pitch)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        debug = rgb.copy() if self.publish_debug else None

        out = DetectionArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.frame_id

        strip = self.detect_strip(hsv, debug)
        if strip is not None:
            out.detections.append(strip)
        for colour in self.colours:
            out.detections.extend(self.detect_objects(hsv, colour, debug))

        self.pub_det.publish(out)
        self.publish_markers(out)
        if debug is not None:
            self.publish_debug_image(debug, msg)

    # ------------------------------------------------------------ strip
    def detect_strip(self, hsv, debug):
        """Fit a line to the strip's floor points. Returns a Detection or None."""
        # Small kernel: far away the strip is only a few pixels tall
        mask = vu.clean_mask(vu.colour_mask(hsv, self.strip_range), kernel=3)
        vs, us = np.nonzero(mask)
        if us.size < self.strip_min_area:
            return None
        if us.size > 3000:   # subsample: plenty for a line fit
            pick = np.linspace(0, us.size - 1, 3000).astype(int)
            us, vs = us[pick], vs[pick]
        pts = self.camera.pixel_to_ground(us, vs)
        ok = np.all(np.isfinite(pts), axis=1) & (pts[:, 0] > 0) & (np.hypot(pts[:, 0], pts[:, 1]) < self.max_range)
        fit = vu.fit_strip(pts[ok])
        if fit is None or fit['length'] < 0.15 or fit['elongation'] < 2.5:
            return None
        cx, cy = fit['centre']
        d = fit['direction']
        # Normal to the strip that points away from the robot = into the bay
        nx, ny = -math.sin(d), math.cos(d)
        if nx * cx + ny * cy < 0:
            nx, ny = -nx, -ny
        det = Detection(label='bay_strip', source='camera', colour='strip',
                        x=float(cx), y=float(cy), bearing=math.atan2(cy, cx),
                        distance=math.hypot(cx, cy), size=float(fit['length']),
                        orientation=math.atan2(ny, nx),
                        confidence=float(min(1.0, fit['length'] / 0.8)))
        if debug is not None:
            debug[mask > 0] = (0.5 * debug[mask > 0] + [127, 127, 0]).astype(np.uint8)
        return det

    # ------------------------------------------------------------ objects
    def detect_objects(self, hsv, colour, debug):
        """All blobs of one colour -> Detections with position, size and shape label."""
        mask = vu.clean_mask(vu.colour_mask(hsv, self.ranges[colour]))
        dets = []
        for blob in vu.find_blobs(mask, self.min_area):
            u0, v0, w, h = blob['bbox']
            cu = blob['centroid'][0]
            det = Detection(source='camera', colour=colour)
            if blob['touches_bottom']:
                # Floor contact hidden (object right in front of / inside the funnel):
                # bearing from the image column only, distance unknown.
                ray = self.camera.rays(cu, self.camera.cy)[0]
                det.bearing = math.atan2(ray[1], ray[0])
                det.distance = -1.0
                det.x, det.y = 0.30 * math.cos(det.bearing), 0.30 * math.sin(det.bearing)
                det.label = 'object'
                det.confidence = 0.6
                if colour in self.known:
                    det.label, det.size = self.known[colour][0], self.known[colour][1]
            else:
                gp = self.camera.pixel_to_ground(*blob['bottom'])[0]
                if not np.all(np.isfinite(gp)) or gp[0] <= 0 or math.hypot(*gp) > self.max_range:
                    continue
                depth = max(self.camera.depth_of(gp[0], gp[1]), 0.05)
                width = w * depth / self.camera.fx
                height = self.camera.height_at(v0, gp[0], gp[1])
                det.label = vu.classify_object(width, height, self.large_min_width, self.cylinder_aspect)
                if colour in self.known:
                    det.label, width = self.known[colour]
                # Contact point is the near edge; the object's centre is about half a width further
                rng = math.hypot(gp[0], gp[1])
                k = (rng + width / 2.0) / rng
                det.x, det.y = float(gp[0] * k), float(gp[1] * k)
                det.bearing = math.atan2(det.y, det.x)
                det.distance = math.hypot(det.x, det.y)
                det.size = float(width)
                det.confidence = 0.5 if blob['touches_side'] else 0.9
            dets.append(det)
            if debug is not None:
                cv2.rectangle(debug, (u0, v0), (u0 + w, v0 + h), (255, 255, 255), 2)
                txt = f'{det.label} {det.distance:.2f}m' if det.distance > 0 else f'{colour} close'
                cv2.putText(debug, txt, (u0, max(12, v0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)
        return dets

    # ------------------------------------------------------------ outputs
    def publish_markers(self, out):
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for i, d in enumerate(out.detections):
            if d.label == 'bay_strip':
                arr.markers.append(ru.make_marker(self.frame_id, stamp, 'camera', i, Marker.ARROW,
                                                  (1.0, 0.85, 0.0, 0.9), (0.4, 0.05, 0.05),
                                                  d.x, d.y, 0.02, d.orientation))
            else:
                rgba = LABEL_COLOURS.get(d.label, LABEL_COLOURS['object'])
                s = d.size if d.size > 0 else 0.1
                arr.markers.append(ru.make_marker(self.frame_id, stamp, 'camera', i, Marker.CYLINDER,
                                                  rgba, (s, s, 0.02), d.x, d.y, 0.01))
            arr.markers.append(ru.make_marker(self.frame_id, stamp, 'camera_text', i,
                                              Marker.TEXT_VIEW_FACING, (1, 1, 1, 1), (0, 0, 0.08),
                                              d.x, d.y, 0.25, text=d.label))
        self.pub_mrk.publish(arr)

    def publish_debug_image(self, rgb, src):
        img = Image()
        img.header = src.header
        img.height, img.width = rgb.shape[:2]
        img.encoding = 'rgb8'
        img.step = img.width * 3
        img.data = rgb.tobytes()
        self.pub_dbg.publish(img)


def main():
    rclpy.init()
    node = CameraDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
