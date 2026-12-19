#!/usr/bin/env python3
"""Generate baybot_gazebo/worlds/practice_bay.sdf.

A small, obstacle-free practice world for quick tests: the same bay size,
strip and objects as the official `assessment_bay` world, in a 6 m x 5 m
arena with the bay opening facing -x. Use the official world
(baybot_tasks/launch/assessment.launch.py) for real testing.

Edit the numbers below and run:
    python3 tools/gen_practice_world.py baybot_gazebo/worlds/practice_bay.sdf

When the official world is released, launch it with
    ros2 launch baybot_gazebo sim.launch.py world:=/full/path/to/assessment_bay.sdf
"""
import sys

# ---------------- Layout (metres) ----------------
ARENA_X, ARENA_Y = 6.0, 5.0          # inner size of the arena
WALL_T, WALL_H = 0.15, 0.5           # arena wall thickness / height

BAY_OPEN_X = 1.6                     # x of the opening (the bay extends towards +x)
BAY_DEPTH = 1.2                      # inside depth   (same as assessment_bay)
BAY_WIDTH = 1.0                      # inside width (= opening width, same as assessment_bay)
BAY_T, BAY_H = 0.05, 0.4             # bay wall thickness / height
STRIP_W = 0.10                       # width of the floor strip
STRIP_RGB = (1.0, 0.8, 0.0)          # yellow

OBJECTS = [
    # name, type, x, y, radius, length, mass, rgb
    # sizes, masses and colours as in the official assessment_bay world
    ('large_sphere', 'sphere', -0.5, 1.3, 0.30, 0.0, 1.0, (0.1, 0.3, 0.9)),
    ('small_sphere', 'sphere', 0.2, -1.3, 0.10, 0.0, 0.3, (0.9, 0.1, 0.1)),
    ('cylinder', 'cylinder', -1.0, -0.8, 0.10, 0.40, 0.5, (0.1, 0.7, 0.2)),
]


def box_model(name, x, y, z, sx, sy, sz, rgb, static=True, collide=True):
    """A static box model (walls, strip)."""
    col = (f'<collision name="collision"><geometry><box><size>{sx} {sy} {sz}</size></box>'
           f'</geometry></collision>') if collide else ''
    c = f'{rgb[0]} {rgb[1]} {rgb[2]} 1'
    return f'''
    <model name="{name}">
      <static>{'true' if static else 'false'}</static>
      <pose>{x} {y} {z} 0 0 0</pose>
      <link name="link">
        {col}
        <visual name="visual">
          <geometry><box><size>{sx} {sy} {sz}</size></box></geometry>
          <material><ambient>{c}</ambient><diffuse>{c}</diffuse></material>
        </visual>
      </link>
    </model>'''


def object_model(name, kind, x, y, r, length, m, rgb):
    """A dynamic sphere or upright cylinder with correct inertia."""
    if kind == 'sphere':
        z = r
        geom = f'<sphere><radius>{r}</radius></sphere>'
        i = 2.0 * m * r * r / 5.0
        ixx = iyy = izz = i
    else:
        z = length / 2.0
        geom = f'<cylinder><radius>{r}</radius><length>{length}</length></cylinder>'
        ixx = iyy = m * (3 * r * r + length * length) / 12.0
        izz = m * r * r / 2.0
    c = f'{rgb[0]} {rgb[1]} {rgb[2]} 1'
    return f'''
    <model name="{name}">
      <pose>{x} {y} {z + 0.001} 0 0 0</pose>
      <link name="link">
        <inertial>
          <mass>{m}</mass>
          <inertia><ixx>{ixx:.6f}</ixx><iyy>{iyy:.6f}</iyy><izz>{izz:.6f}</izz>
                   <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
        </inertial>
        <collision name="collision">
          <geometry>{geom}</geometry>
          <surface>
            <friction><ode><mu>0.6</mu><mu2>0.6</mu2></ode></friction>
          </surface>
        </collision>
        <visual name="visual">
          <geometry>{geom}</geometry>
          <material><ambient>{c}</ambient><diffuse>{c}</diffuse></material>
        </visual>
      </link>
    </model>'''


def build():
    hx, hy = ARENA_X / 2.0, ARENA_Y / 2.0
    grey = (0.7, 0.7, 0.7)
    parts = [
        box_model('wall_north', 0, hy + WALL_T / 2, WALL_H / 2, ARENA_X + 2 * WALL_T, WALL_T, WALL_H, grey),
        box_model('wall_south', 0, -hy - WALL_T / 2, WALL_H / 2, ARENA_X + 2 * WALL_T, WALL_T, WALL_H, grey),
        box_model('wall_east', hx + WALL_T / 2, 0, WALL_H / 2, WALL_T, ARENA_Y, WALL_H, grey),
        box_model('wall_west', -hx - WALL_T / 2, 0, WALL_H / 2, WALL_T, ARENA_Y, WALL_H, grey),
    ]
    # Loading bay: back wall + two side walls, open towards -x
    bay = (0.45, 0.45, 0.55)
    back_x = BAY_OPEN_X + BAY_DEPTH + BAY_T / 2
    side_len = BAY_DEPTH + BAY_T
    side_cx = BAY_OPEN_X + side_len / 2
    side_y = BAY_WIDTH / 2 + BAY_T / 2
    parts += [
        box_model('bay_back', back_x, 0, BAY_H / 2, BAY_T, BAY_WIDTH + 2 * BAY_T, BAY_H, bay),
        box_model('bay_left', side_cx, side_y, BAY_H / 2, side_len, BAY_T, BAY_H, bay),
        box_model('bay_right', side_cx, -side_y, BAY_H / 2, side_len, BAY_T, BAY_H, bay),
        # Floor strip across the opening: visual only, so it never trips the robot
        box_model('bay_strip', BAY_OPEN_X - STRIP_W / 2, 0, 0.001, STRIP_W, BAY_WIDTH, 0.002,
                  STRIP_RGB, collide=False),
    ]
    parts += [object_model(*o) for o in OBJECTS]

    return f'''<?xml version="1.0"?>
<!--
  BayBot practice world: a stand-in for the official assessment_bay world.
  Generated by tools/gen_practice_world.py - edit that script, not this file.
  Arena {ARENA_X} x {ARENA_Y} m. Loading bay opening at x = {BAY_OPEN_X}, facing -x.
-->
<sdf version="1.9">
  <world name="practice_bay">

    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <!-- Sensors is required for the LiDAR and camera. The render engine is set at launch. -->
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"/>

    <scene>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.8 0.85 0.9 1</background>
      <grid>false</grid>
    </scene>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.4 0.2 -0.9</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry>
          <material><ambient>0.85 0.85 0.8 1</ambient><diffuse>0.85 0.85 0.8 1</diffuse></material>
        </visual>
      </link>
    </model>
{''.join(parts)}

  </world>
</sdf>
'''


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'practice_bay.sdf'
    with open(out, 'w') as f:
        f.write(build())
    print(f'wrote {out}')
