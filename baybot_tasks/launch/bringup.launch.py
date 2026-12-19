"""Everything except the keyboard: simulation + BayBot nodes, in one command.

    ros2 launch baybot_tasks bringup.launch.py
    ros2 launch baybot_tasks bringup.launch.py world:=/path/to/assessment_bay.sdf x:=0.0 y:=0.0 yaw:=0.0

Then, in other terminals:
    ros2 run baybot_tasks teleop_keyboard
    ros2 run baybot_tasks status_monitor
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    gz_launch = os.path.join(get_package_share_directory('baybot_gazebo'), 'launch', 'sim.launch.py')
    tools_launch = os.path.join(get_package_share_directory('baybot_tasks'), 'launch', 'tools.launch.py')
    args = ['world', 'x', 'y', 'yaw', 'rviz', 'render_engine', 'headless']
    defaults = {'world': 'practice_bay.sdf', 'x': '-2.0', 'y': '0.0', 'yaw': '0.0',
                'rviz': 'true', 'render_engine': 'ogre2', 'headless': 'false'}

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_launch),
        launch_arguments={a: LaunchConfiguration(a) for a in args}.items())
    tools = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(tools_launch),
        launch_arguments={'perception': LaunchConfiguration('perception'),
                          'autonomy': LaunchConfiguration('autonomy')}.items())

    return LaunchDescription(
        [DeclareLaunchArgument(a, default_value=defaults[a]) for a in args] + [
            DeclareLaunchArgument('perception', default_value='true'),
            DeclareLaunchArgument('autonomy', default_value='true'),
            sim,
            # Give Gazebo a few seconds to spawn the robot and start the controllers
            TimerAction(period=5.0, actions=[tools]),
        ])
