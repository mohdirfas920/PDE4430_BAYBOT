"""BayBot in the official assessment_bay world (package assessment_bay must be in the workspace).

    ros2 launch baybot_tasks assessment.launch.py
    ros2 launch baybot_tasks assessment.launch.py layout:=random seed:=42
    ros2 launch baybot_tasks assessment.launch.py render_engine:=ogre2     # native Ubuntu, nicer graphics
    ros2 launch baybot_tasks assessment.launch.py autonomy:=false          # teleop tools only

Order of events
    0 s  assessment_bay.launch.py: Gazebo + world (objects spawn 5 s later)
    3 s  baybot_gazebo/sim.launch.py with start_gazebo:=false: BayBot on the start pad
         (0, -2.6) facing the bay (yaw 1.5708), controllers, bridge, RViz
    9 s  baybot_tasks/tools.launch.py: safety mux, gates, detectors, auto_push

Then, in other terminals:
    ros2 run baybot_tasks teleop_keyboard
    ros2 run baybot_tasks status_monitor
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    def launch_file(pkg, name):
        return PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare(pkg), 'launch', name]))

    world = IncludeLaunchDescription(
        launch_file('assessment_bay', 'assessment_bay.launch.py'),
        launch_arguments={a: LaunchConfiguration(a) for a in
                          ('render_engine', 'spawn_objects', 'layout', 'seed', 'headless')}.items())

    robot = IncludeLaunchDescription(
        launch_file('baybot_gazebo', 'sim.launch.py'),
        launch_arguments={'start_gazebo': 'false', 'x': '0.0', 'y': '-2.6', 'yaw': '1.5708',
                          'rviz': LaunchConfiguration('rviz')}.items())

    tools = IncludeLaunchDescription(
        launch_file('baybot_tasks', 'tools.launch.py'),
        launch_arguments={'perception': LaunchConfiguration('perception'),
                          'autonomy': LaunchConfiguration('autonomy')}.items())

    return LaunchDescription([
        DeclareLaunchArgument('render_engine', default_value='ogre2', description='ogre2 (needed by the GPU LiDAR) or ogre'),
        DeclareLaunchArgument('spawn_objects', default_value='true'),
        DeclareLaunchArgument('layout', default_value='fixed', description='fixed or random'),
        DeclareLaunchArgument('seed', default_value='-1'),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('perception', default_value='true'),
        DeclareLaunchArgument('autonomy', default_value='true'),
        world,
        TimerAction(period=3.0, actions=[robot]),     # let Gazebo load the world first
        TimerAction(period=9.0, actions=[tools]),     # controllers are up by now
    ])
