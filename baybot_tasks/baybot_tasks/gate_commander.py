"""gate_commander: named poses for the two-link claw (v8).

Each side has an ARM (hinged at the funnel wing tip, joint *_gate_joint) and a
FINGER (hinged at the arm tip, joint *_finger_joint). A pose is (arm, finger).

    /gate/command (std_msgs/String)
        "stow" | "tuck" | "open" | "close" | "release" | "wide" | "hug" | "let_go"
        or two numbers "<arm> <finger>" in radians
        -> /gate_controller/commands (Float64MultiArray [l_arm, r_arm, l_finger, r_finger])

    /joint_states -> /gate/state (std_msgs/String, latched), e.g.
        "closed a=3.14/3.14 f=1.92/1.92"   reached the pose
        "gripping a=... f=1.40/1.52"       stopped short because an object is in the way
        "moving ..."

Angle conventions (baybot.urdf.xacro; the right side is mirrored in the URDF,
so both sides always get the same numbers):
    arm    0 = folded back along the side (spawn)   pi = straight ahead
           pi - a = splayed a radians outwards
    finger 0 = in line with the arm                 positive = bent inwards
           pi = folded back onto the arm (spawn, and 'release')

Poses (defaults; override in baybot_params.yaml):
    stow     (0,    pi)    spawn pose, fits 0.5 m x 0.5 m
    tuck     (pi,   1.92)  closed box ahead; used while driving around empty
    open     (2.62, 0.52)  arms 30 deg out, fingers straight ahead: 0.8 m mouth for small objects
    close    (pi,   1.92)  arms straight, fingers across the front: cages a small object
    release  (pi,   pi)    fingers folded back onto the arms: nothing in front, back away
    wide     (2.44, 0.70)  arms 40 deg out, fingers straight: 0.89 m mouth for the 0.6 m sphere
    hug      (2.67, 1.52)  arms 27 deg out round the sphere, fingers hooked in front of it
    let_go   (2.67, 0.47)  fingers straight ahead: the sphere is free, arms still clear the bay walls
"""
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from baybot_tasks import ros_utils as ru

DONE_WORD = {'stow': 'stowed', 'tuck': 'tucked', 'open': 'open', 'close': 'closed',
             'release': 'released', 'wide': 'wide', 'hug': 'hugging', 'let_go': 'let_go',
             # v7 names still accepted (old teleop habits)
             'cradle': 'hugging'}
GRIP_POSES = ('close', 'hug', 'tuck', 'cradle')


class GateCommander(Node):
    """Translate named claw poses into joint targets and report progress."""

    def __init__(self):
        super().__init__('gate_commander')
        p = self.declare_parameter

        def pose(name, arm, finger):
            v = p(f'{name}_pose', [arm, finger]).value
            return float(v[0]), float(v[1])

        self.named = {
            'stow': pose('stow', 0.0, math.pi),
            'tuck': pose('tuck', math.pi, 1.92),
            'open': pose('open', 2.618, 0.524),
            'close': pose('close', math.pi, 1.92),
            'release': pose('release', math.pi, math.pi),
            'wide': pose('wide', 2.443, 0.698),
            'hug': pose('hug', 2.670, 1.518),
            'let_go': pose('let_go', 2.670, 0.471),
        }
        self.named['cradle'] = self.named['hug']
        self.arm_lim = (0.0, p('max_arm', 3.60).value)
        self.finger_lim = (0.0, p('max_finger', 3.20).value)
        self.tolerance = p('tolerance', 0.08).value
        self.stall_speed = p('stall_speed', 0.05).value      # rad/s
        self.stall_time = p('stall_time', 0.6).value         # s below stall_speed = blocked

        self.target = None
        self.target_name = 'none'
        self.q = None            # (arm, finger) means of both sides
        self.slow_since = None
        self.stalled = False

        self.pub_cmd = self.create_publisher(Float64MultiArray, '/gate_controller/commands', 10)
        self.pub_state = self.create_publisher(String, ru.TOPIC_GATE_STATE, ru.LATCHED_QOS)
        self.create_subscription(String, ru.TOPIC_GATE_CMD, self.on_command, 10)
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10)
        self.create_timer(0.2, self.report)
        self.get_logger().info('gate_commander ready (claw), poses: ' +
                               ', '.join(f'{k}=({a:.2f}, {f:.2f})' for k, (a, f) in self.named.items()))

    def on_command(self, msg):
        """Accept a named pose or two numbers 'arm finger' (radians)."""
        name = msg.data.strip().lower()
        if name in self.named:
            arm, finger = self.named[name]
        else:
            try:
                vals = [float(v) for v in name.replace(',', ' ').split()]
                arm, finger = vals[0], (vals[1] if len(vals) > 1 else (self.q or (0, 0))[1])
                name = f'{arm:.2f}/{finger:.2f}'
            except (ValueError, IndexError):
                self.get_logger().warn(f'Unknown claw command "{msg.data}" '
                                       f'(use {"/".join(self.named)} or "<arm> <finger>")')
                return
        arm = ru.clamp(arm, *self.arm_lim)
        finger = ru.clamp(finger, *self.finger_lim)
        self.target, self.target_name = (arm, finger), name
        self.slow_since = None
        self.pub_cmd.publish(Float64MultiArray(data=[arm, arm, finger, finger]))
        self.get_logger().info(f'Claw -> {name} (arm {arm:.2f}, finger {finger:.2f} rad)')

    def on_joints(self, msg):
        """Track the mean arm and finger angles and detect a stall (claw blocked by an object)."""
        try:
            idx = [msg.name.index(n) for n in ('left_gate_joint', 'right_gate_joint',
                                              'left_finger_joint', 'right_finger_joint')]
        except ValueError:
            return
        pos = [msg.position[i] for i in idx]
        self.q = (0.5 * (pos[0] + pos[1]), 0.5 * (pos[2] + pos[3]))
        speed = 0.0
        if msg.velocity:
            speed = max(abs(msg.velocity[i]) for i in idx)
        now = self.get_clock().now().nanoseconds * 1e-9
        if speed < self.stall_speed:
            self.slow_since = self.slow_since or now
        else:
            self.slow_since = None
        self.stalled = self.slow_since is not None and now - self.slow_since > self.stall_time

    def report(self):
        if self.q is None:
            self.pub_state.publish(String(data='unknown (no /joint_states)'))
            return
        a, f = self.q
        if self.target is None:
            sa, sf = self.named['stow']
            state = 'stowed' if abs(a - sa) < self.tolerance and abs(f - sf) < self.tolerance else 'idle'
            self.pub_state.publish(String(data=f'{state} a={a:.2f} f={f:.2f}'))
            return
        ta, tf = self.target
        if abs(a - ta) < self.tolerance and abs(f - tf) < self.tolerance:
            state = DONE_WORD.get(self.target_name, 'at_target')
        elif self.stalled:
            state = 'gripping' if self.target_name in GRIP_POSES else 'blocked'
        else:
            state = 'moving'
        self.pub_state.publish(String(data=f'{state} a={a:.2f}/{ta:.2f} f={f:.2f}/{tf:.2f}'))


def main():
    rclpy.init()
    node = GateCommander()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
