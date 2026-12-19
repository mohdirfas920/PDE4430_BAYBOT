"""Start the BayBot nodes (run this with the simulation already up):

    ros2 launch baybot_tasks tools.launch.py
    ros2 launch baybot_tasks tools.launch.py perception:=false autonomy:=false   # teleop tools only

Always:     cmd_mux_safety (the only publisher on /cmd_vel), gate_commander
perception: camera_detector, lidar_detector
autonomy:   auto_push (idle until the mode is switched to auto)

Keyboard control and the dashboard need their own terminals:
    ros2 run baybot_tasks teleop_keyboard
    ros2 run baybot_tasks status_monitor
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('baybot_tasks'), 'config', 'baybot_params.yaml')
    perception = LaunchConfiguration('perception')
    autonomy = LaunchConfiguration('autonomy')

    def node(name, condition=None):
        return Node(package='baybot_tasks', executable=name, name=name, output='screen',
                    parameters=[params, {'use_sim_time': True}], condition=condition)

    return LaunchDescription([
        DeclareLaunchArgument('perception', default_value='true', description='Start the detectors'),
        DeclareLaunchArgument('autonomy', default_value='true', description='Start auto_push'),
        node('cmd_mux_safety'),
        node('gate_commander'),
        node('camera_detector', IfCondition(perception)),
        node('lidar_detector', IfCondition(perception)),
        node('auto_push', IfCondition(autonomy)),
    ])
