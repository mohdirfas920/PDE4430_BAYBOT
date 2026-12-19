"""View BayBot in RViz without Gazebo.

Use this while editing the URDF: the joint_state_publisher_gui window
lets you turn the wheels and swing the gates by hand to check the joint axes.

    ros2 launch baybot_description display.launch.py
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg = get_package_share_directory('baybot_description')
    xacro_file = os.path.join(pkg, 'urdf', 'baybot.urdf.xacro')
    rviz_config = os.path.join(pkg, 'rviz', 'display.rviz')

    gui = LaunchConfiguration('gui')

    # Run xacro at launch time so edits are picked up after a rebuild
    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true',
                              description='Show the joint_state_publisher_gui sliders'),

        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
            output='screen',
        ),
        Node(
            package='joint_state_publisher_gui',
            executable='joint_state_publisher_gui',
            condition=IfCondition(gui),
        ),
        Node(
            package='joint_state_publisher',
            executable='joint_state_publisher',
            condition=UnlessCondition(gui),
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', rviz_config],
        ),
    ])
