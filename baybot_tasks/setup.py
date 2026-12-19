import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'baybot_tasks'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mohammed Irfas M',
    maintainer_email='mohdirfas920@users.noreply.github.com',
    description='BayBot nodes: teleop, safety multiplexer, gates, perception, autonomy, monitor',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'teleop_keyboard = baybot_tasks.teleop_keyboard:main',
            'cmd_mux_safety = baybot_tasks.cmd_mux_safety:main',
            'gate_commander = baybot_tasks.gate_commander:main',
            'camera_detector = baybot_tasks.camera_detector:main',
            'lidar_detector = baybot_tasks.lidar_detector:main',
            'auto_push = baybot_tasks.auto_push:main',
            'status_monitor = baybot_tasks.status_monitor:main',
        ],
    },
)
