"""Start Gazebo Harmonic with a world, spawn BayBot, start its ros2_control
controllers and bridge the clock and sensors to ROS 2.

    ros2 launch baybot_gazebo sim.launch.py
    ros2 launch baybot_gazebo sim.launch.py world:=/path/to/assessment_bay.sdf x:=0 y:=0 yaw:=0
    ros2 launch baybot_gazebo sim.launch.py rviz:=false
    ros2 launch baybot_gazebo sim.launch.py headless:=true          # no Gazebo window
    ros2 launch baybot_gazebo sim.launch.py render_engine:=ogre     # virtual machines
    ros2 launch baybot_gazebo sim.launch.py start_gazebo:=false     # Gazebo already running (e.g. assessment_bay):
                                                                    # only spawn the robot, controllers, bridge, RViz

Controllers started after the robot is spawned:
    joint_state_broadcaster  -> /joint_states
    diff_drive_controller    <- /cmd_vel (TwistStamped), -> /odom and odom->base_footprint TF
    gate_controller          <- /gate_controller/commands (Float64MultiArray [left, right])
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    desc_pkg = get_package_share_directory('baybot_description')
    gz_pkg = get_package_share_directory('baybot_gazebo')
    ros_gz_sim_pkg = get_package_share_directory('ros_gz_sim')

    xacro_file = os.path.join(desc_pkg, 'urdf', 'baybot.urdf.xacro')
    bridge_config = os.path.join(gz_pkg, 'config', 'bridge.yaml')
    rviz_config = os.path.join(gz_pkg, 'rviz', 'sim.rviz')

    # world:=name.sdf (a file in this package's worlds/ folder) or a full path
    world_arg = LaunchConfiguration('world')
    world = PythonExpression([
        "'", world_arg, "' if '/' in '", world_arg, "' else '",
        os.path.join(gz_pkg, 'worlds', ''), "' + '", world_arg, "'"
    ])
    rviz = LaunchConfiguration('rviz')
    headless = LaunchConfiguration('headless')
    render_engine = LaunchConfiguration('render_engine')
    x, y, yaw = LaunchConfiguration('x'), LaunchConfiguration('y'), LaunchConfiguration('yaw')

    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    # -r: start running; -s --headless-rendering: server only (sensors still render)
    gz_args = PythonExpression([
        "'-r -s --headless-rendering ' if '", headless, "' == 'true' else '-r '",
        " + '--render-engine ", render_engine, " '"
    ])

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ros_gz_sim_pkg, 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': [gz_args, world], 'on_exit_shutdown': 'true'}.items(),
        condition=IfCondition(LaunchConfiguration('start_gazebo')),
    )

    # /robot_description + TF for every fixed and moving joint
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        output='screen',
    )

    # Ask Gazebo to create the robot from /robot_description
    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', 'robot_description', '-name', 'baybot',
                   '-x', x, '-y', y, '-z', '0.01', '-Y', yaw],
        output='screen',
    )

    def spawner(name, extra=None):
        """A controller_manager spawner for one controller."""
        return Node(
            package='controller_manager',
            executable='spawner',
            arguments=[name] + (extra or []),
            output='screen',
        )

    joint_state_broadcaster = spawner('joint_state_broadcaster')
    # Remap the controller's own topics to the usual /cmd_vel and /odom
    diff_drive_controller = spawner('diff_drive_controller', [
        '--controller-ros-args',
        '-r /diff_drive_controller/cmd_vel:=/cmd_vel '
        '-r /diff_drive_controller/odom:=/odom'])
    gate_controller = spawner('gate_controller')

    # The controller_manager lives in Gazebo, so wait until the robot exists
    start_controllers = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn,
            on_exit=[joint_state_broadcaster, diff_drive_controller, gate_controller],
        )
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': bridge_config, 'use_sim_time': True}],
        output='screen',
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(rviz),
    )

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='practice_bay.sdf',
                              description='World: a file in baybot_gazebo/worlds or a full path'),
        DeclareLaunchArgument('start_gazebo', default_value='true',
                              description='false = Gazebo is already running; only add the robot'),
        DeclareLaunchArgument('rviz', default_value='true', description='Start RViz'),
        DeclareLaunchArgument('headless', default_value='false',
                              description='Run Gazebo without its GUI window'),
        DeclareLaunchArgument('render_engine', default_value='ogre2',
                              description='Gazebo render engine: ogre2 (default) or ogre (VMs)'),
        DeclareLaunchArgument('x', default_value='-2.0', description='Spawn x (m)'),
        DeclareLaunchArgument('y', default_value='0.0', description='Spawn y (m)'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Spawn heading (rad)'),
        gazebo,
        robot_state_publisher,
        spawn,
        start_controllers,
        bridge,
        rviz_node,
    ])
