"""teleop_keyboard: drive BayBot, work the gates and switch modes from one terminal.

Run it in its own terminal (it reads the keyboard directly):
    ros2 run baybot_tasks teleop_keyboard

Publishes
    /cmd_vel_teleop      geometry_msgs/Twist (10 Hz; cmd_mux_safety applies the safety rules)
    /gate/command        std_msgs/String
    /baybot/mode_request std_msgs/String
    /baybot/estop        std_msgs/Bool

Keys are "latched": a motion key sets the velocity until you press another
motion key or stop. That works well for pushing, where you want a steady speed.
"""
import select
import sys
import termios
import threading
import tty

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Bool, String

from baybot_tasks import ros_utils as ru

HELP = """
BayBot teleop ------------------------------------------------
 Drive (latched)    Claw: small objects     big ball       Mode / safety
   q   w   e        o : open                g : wide open  m : AUTO
   a   s   d        c : close (cage)        v : hug        n : MANUAL
       x            r : release             l : let go     b : E-STOP on/off
                    t : tuck (driving)      f : fold (stow)
 w/x fwd/back  a/d spin  q/e arc  s/SPACE stop
 u/j linear speed +/-   i/k turn speed +/-   h help   Ctrl-C quit
--------------------------------------------------------------
"""


def say(text):
    """Print in raw terminal mode (needs explicit carriage returns)."""
    sys.stdout.write(text.replace('\n', '\r\n'))
    sys.stdout.flush()


# key -> (linear factor, angular factor)
MOTION = {
    'w': (1, 0), 'x': (-1, 0), 'a': (0, 1), 'd': (0, -1),
    'q': (1, 1), 'e': (1, -1), 's': (0, 0), ' ': (0, 0),
}
GATES = {'o': 'open', 'c': 'close', 'r': 'release', 't': 'tuck', 'f': 'stow',
         'g': 'wide', 'v': 'hug', 'l': 'let_go'}


class TeleopKeyboard(Node):
    """Keyboard -> Twist / gate / mode messages."""

    def __init__(self):
        super().__init__('teleop_keyboard')
        self.v_step = self.declare_parameter('linear_speed', 0.15).value
        self.w_step = self.declare_parameter('angular_speed', 0.6).value
        self.v_max = self.declare_parameter('max_linear', 0.35).value
        self.w_max = self.declare_parameter('max_angular', 1.2).value

        self.pub_cmd = self.create_publisher(Twist, ru.TOPIC_CMD_TELEOP, 10)
        self.pub_gate = self.create_publisher(String, ru.TOPIC_GATE_CMD, 10)
        self.pub_mode = self.create_publisher(String, ru.TOPIC_MODE_REQ, 10)
        self.pub_estop = self.create_publisher(Bool, ru.TOPIC_ESTOP, 10)

        self.lin, self.ang = 0, 0     # current motion factors (-1, 0, 1)
        self.estop = False
        self.lock = threading.Lock()
        self.create_timer(0.1, self.publish_cmd)

    def publish_cmd(self):
        with self.lock:
            self.pub_cmd.publish(ru.twist(self.lin * self.v_step, self.ang * self.w_step))

    def status(self):
        return (f'\rspeed v={self.v_step:.2f} m/s  w={self.w_step:.2f} rad/s   '
                f'cmd=({self.lin:+d},{self.ang:+d})  estop={"ON " if self.estop else "off"}   ')

    def handle_key(self, k):
        """Act on one key press. Returns False to quit."""
        with self.lock:
            if k in MOTION:
                self.lin, self.ang = MOTION[k]
            elif k in GATES:
                self.pub_gate.publish(String(data=GATES[k]))
            elif k == 'u':
                self.v_step = min(self.v_max, self.v_step + 0.05)
            elif k == 'j':
                self.v_step = max(0.05, self.v_step - 0.05)
            elif k == 'i':
                self.w_step = min(self.w_max, self.w_step + 0.1)
            elif k == 'k':
                self.w_step = max(0.1, self.w_step - 0.1)
            elif k == 'm':
                self.lin, self.ang = 0, 0     # hand over cleanly: no teleop motion
                self.pub_mode.publish(String(data='auto'))
                say('\n-> AUTO requested\n')
            elif k == 'n':
                self.pub_mode.publish(String(data='manual'))
                say('\n-> MANUAL requested\n')
            elif k == 'b':
                self.estop = not self.estop
                self.lin, self.ang = 0, 0
                self.pub_estop.publish(Bool(data=self.estop))
            elif k == 'h':
                say(HELP)
            elif k == '\x03':     # Ctrl-C
                return False
        sys.stdout.write(self.status())
        sys.stdout.flush()
        return True


def read_key(timeout=0.1):
    """One key from stdin in raw mode, or '' after timeout."""
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if ready else ''


def main():
    if not sys.stdin.isatty():
        print('teleop_keyboard needs an interactive terminal: run it with `ros2 run`, not in a launch file.')
        return
    rclpy.init()
    node = TeleopKeyboard()
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()

    settings = termios.tcgetattr(sys.stdin)
    print(HELP)
    try:
        tty.setraw(sys.stdin.fileno())
        while rclpy.ok():
            k = read_key()
            if k and not node.handle_key(k.lower()):
                break
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        # Stop the robot before leaving
        node.lin, node.ang = 0, 0
        node.pub_cmd.publish(ru.twist())
        node.destroy_node()
        rclpy.try_shutdown()
        print('\nteleop stopped')
