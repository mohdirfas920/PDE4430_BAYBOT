# BayBot: PDE4430 Mobile Robotics Coursework

**▶ Video demonstration (4 min 39 s): https://youtu.be/FHXvl4EiLY0**

[![BayBot video](https://img.youtube.com/vi/FHXvl4EiLY0/hqdefault.jpg)](https://youtu.be/FHXvl4EiLY0)

<p align="center"><img src="docs/baybot_robot.png" alt="BayBot in Gazebo with its claw open" width="420"></p>
<p align="center"><em>BayBot in Gazebo with its two-link claw opened: the arms and fingers, the funnel, the LiDAR on its mast and the camera.</em></p>

A differential-drive robot that pushes a **large sphere (0.6 m), a small sphere (0.2 m) and an upright cylinder (0.2 × 0.4 m)** through the 1.0 m opening of the three-walled loading bay in the official **`assessment_bay`** world, in **ROS 2 Jazzy + Gazebo Harmonic**.
It can be driven by keyboard teleop with a safety filter, or run in an **autonomous mode**. In that mode it finds an object with the camera, cages it, finds the bay with the LiDAR and camera, plans where in the bay the object should go, steers round the obstacles, and pushes the object in.

Author: Mohammed Irfas M, MSc Robotics, Middlesex University Dubai

---

## 1. Quick start

```bash
# Dependencies (once)
sudo apt update
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz ros-jazzy-xacro \
  ros-jazzy-joint-state-publisher-gui ros-jazzy-ros2-control ros-jazzy-ros2-controllers \
  ros-jazzy-gz-ros2-control python3-opencv python3-numpy python3-pytest

# Workspace: this repo + the official world package (assessment_bay)
mkdir -p ~/pde4430_ws/src && cd ~/pde4430_ws/src
git clone https://github.com/mohdirfas920/PDE4430_BAYBOT.git pde4430_baybot
git clone https://github.com/sameerkishore/ros2_assessment_world.git
cd ~/pde4430_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

> If another Python (e.g. in `~/.local/bin`) shadows Ubuntu's, build with
> `colcon build --symlink-install --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DPYTHON_EXECUTABLE=/usr/bin/python3`.

| Terminal | Command | What it does |
|---|---|---|
| 1 | `ros2 launch baybot_tasks assessment.launch.py` | assessment_bay world + objects, BayBot on the start pad, controllers, RViz, all BayBot nodes |
| 2 | `ros2 run baybot_tasks teleop_keyboard` | Drive, gates, switch to AUTO (`m`) |
| 3 | `ros2 run baybot_tasks status_monitor` | Live dashboard (optional) |

Useful variants:

```bash
# Random object layout (repeatable with a seed)
ros2 launch baybot_tasks assessment.launch.py layout:=random seed:=42
# Nicer graphics on native Ubuntu (default ogre is safest in VMs)
ros2 launch baybot_tasks assessment.launch.py render_engine:=ogre2
# Teleop tools only (no autonomy node)
ros2 launch baybot_tasks assessment.launch.py autonomy:=false
# Reset the objects between trials (Gazebo running)
ros2 launch assessment_bay spawn_objects.launch.py
# Ground-truth checker - TESTING ONLY, never used by the robot
ros2 launch assessment_bay bay_checker.launch.py   # then: ros2 topic echo /assessment/bay_status
# Small obstacle-free practice world (no assessment_bay package needed)
ros2 launch baybot_tasks bringup.launch.py
# The robot model on its own in RViz, with sliders for the wheels and gates
ros2 launch baybot_description display.launch.py
```

### Teleop keys

| Drive (latched) | Gates | Mode / safety |
|---|---|---|
| `w`/`x` forward/back, `a`/`d` spin, `q`/`e` arc, `s` or SPACE stop | Small objects: `o` open, `c` close (cage), `r` release, `t` tuck. Big ball: `g` wide open, `v` hug, `l` let go. `f` fold (stow) | `m` AUTO, `n` MANUAL, `b` E-STOP on/off |
| `u`/`j` linear speed ±, `i`/`k` turn speed ± | | `h` help, Ctrl-C quit |

Any motion key during AUTO takes control back immediately (the mode switches to MANUAL).

---

## 2. Approach and robot design

The task rewards **consistent, efficient pushing of three different shapes** (few corrections and repositioning moves). The design follows from that:

| Feature | Why |
|---|---|
| **V-shaped funnel** (back plate + two angled wings) | A round object pushed into a V always slides to the centre line. Spheres of any size and the cylinder are pushed straight instead of rolling off sideways, so fewer corrections are needed. |
| **A two-link claw on each side (v8)**: a 0.35 m arm hinged at the wing tip plus a 0.20 m finger on an elbow joint | Folded back at spawn (footprint 0.454 m × 0.452 m, inside the 0.5 m × 0.5 m rule). For small objects the arms point straight ahead and the fingers turn inward to close a box. For the 0.6 m sphere the arms splay round it and the fingers hook **in front of its widest point**, so it is held from all sides: it cannot squeeze out when the robot turns, and reversing drags it off a wall or out of a corner. Nothing is attached or teleported; the claw only touches the object. |
| **Tall funnel walls** (1 cm to 33 cm above the floor) | Low enough to catch the small sphere, and above the large sphere's centre (0.30 m), so it cannot climb over. The cylinder (centre of mass 0.20 m) is pushed along its whole side, so the push acts at about 0.17 m, below its centre of mass, and it does not tip. |
| **Low-friction funnel surfaces** (μ = 0.15) | Objects slide into the V rather than sticking to a wing. |
| **Two casters** (front one 2 mm off the floor) | The funnel makes the robot nose-heavy; the front caster stops it tipping, and the gap stops it rocking on four points. |
| **360° LiDAR on a mast** (scan plane 45 cm) | Above the funnel (so it doesn't see the robot's own plates) and below the 0.5 m bay walls (so it does see them). It also sees the 1 m obstacles and the large sphere. Used to find the bay, avoid obstacles and stop safely. |
| **Forward camera tilted 26° down** (37 cm high) | Sees the objects and the yellow floor strip. Because the camera height and tilt are known, an image pixel on the floor maps to one floor position. |

Key numbers (all in `baybot_description/urdf/baybot.urdf.xacro`, as xacro properties):

| | |
|---|---|
| Footprint at spawn | 0.454 m × 0.452 m |
| Mass | 5.1 kg |
| Wheels | r = 0.05 m, separation 0.345 m |
| Funnel | back plate 0.20 m wide, mouth 0.44 m wide (0.63 m with gates open), 0.33 m tall |
| Claw | arms 0.35 m, fingers 0.20 m, folded along the sides at spawn. `open`: 0.8 m mouth. `close`: fingers across the front (cages the 0.2 m objects). `wide`: 0.89 m mouth. `hug`: 0.77 m wide, finger tips 0.41 m apart, 0.21 m ahead of the big sphere's centre. `let_go`: fingers straight, still inside the 1 m bay |
| Max speed (controller) | 0.4 m/s, 1.5 rad/s, with gentle acceleration so a pushed sphere is not left behind |

Claw convention: each pose is `[arm, finger]` in rad. Arm `0` folded back (spawn), `3.14` straight ahead, smaller = splayed out. Finger `0` in line with the arm, positive = bent inward, `3.14` folded back onto the arm. Poses live in `baybot_params.yaml` (`gate_commander`). A straight gate hinged at the wing tips can only touch the big sphere *behind* its widest point, so squeezing pushes the sphere out forwards (the v5–v7 problem); the finger reaching round the front is what fixes it. Both sides take the same command because the right-hand axes are mirrored in the URDF.

---

## 3. Architecture

```mermaid
flowchart LR
  subgraph Gazebo["Gazebo Harmonic"]
    GZ[(world + BayBot)]
    CM[controller_manager<br/>gz_ros2_control]
  end
  BR[ros_gz_bridge]
  GZ -- /scan, /camera/image_raw,<br/>/camera/camera_info, /clock --> BR
  CM -- /odom, /tf, /joint_states --> ROS((ROS 2))

  TK[teleop_keyboard] -- /cmd_vel_teleop --> MUX
  TK -- /gate/command --> GC
  TK -- /baybot/mode_request, /baybot/estop --> MUX
  AP[auto_push] -- /cmd_vel_auto --> MUX
  AP -- /gate/command --> GC
  AP -- /baybot/mode_request --> MUX
  MUX[cmd_mux_safety] -- /cmd_vel TwistStamped --> CM
  MUX -- /baybot/mode --> AP
  MUX -- /safety/status --> SM
  GC[gate_commander] -- /gate_controller/commands --> CM
  GC -- /gate/state --> AP
  BR -- /scan --> LD[lidar_detector]
  BR -- /scan --> MUX
  BR -- /camera/image_raw --> CD[camera_detector]
  CD -- /camera/detections --> AP
  LD -- /lidar/detections --> AP
  CM -- /odom --> AP
  CM -- /joint_states --> GC
  SM[status_monitor]
  AP -- /auto/state --> SM
```

### Nodes

| Node | Package | Role |
|---|---|---|
| `robot_state_publisher` | ROS | URDF → `/robot_description` and the TF of every fixed and moving joint |
| `controller_manager` (in Gazebo) | gz_ros2_control | Runs `joint_state_broadcaster`, `diff_drive_controller` and `gate_controller` (`position_controllers/JointGroupPositionController`) |
| `parameter_bridge` | ros_gz_bridge | Clock, LiDAR and camera from Gazebo to ROS |
| **`cmd_mux_safety`** | baybot_tasks | **The only publisher on `/cmd_vel`.** It chooses between teleop and autonomy, owns the mode, applies the e-stop and speed caps, slows down near obstacles and only creeps into contact, ignores the object caged in the funnel, blocks reversing into things, and caps speed if the LiDAR goes quiet. |
| **`gate_commander`** | baybot_tasks | Named gate positions (`stow`/`open`/`close`/angle). Reports `open`, `closed`, `moving` or `gripping` (stalled on an object) from `/joint_states`. |
| **`teleop_keyboard`** | baybot_tasks | Keyboard driving, gate keys, mode and e-stop keys |
| **`camera_detector`** | baybot_tasks | HSV colour segmentation, then floor projection with the known camera pose. Gives object position, width, height and class (large sphere, small sphere or cylinder), and the floor strip's centre and inward direction. Publishes an annotated debug image. |
| **`lidar_detector`** | baybot_tasks | Scan → clusters → straight segments (split and merge). The bay is a back wall plus perpendicular side wall(s) whose far ends are free ends of the scan; corners of the room are rejected. Round tall objects are found with a circle fit. |
| **`auto_push`** | baybot_tasks | The autonomy state machine (section 4) |
| **`status_monitor`** | baybot_tasks | One-screen terminal dashboard |

### Topics and messages

| Topic | Type | From → To |
|---|---|---|
| `/cmd_vel_teleop` | `geometry_msgs/Twist` | teleop → mux |
| `/cmd_vel_auto` | `geometry_msgs/Twist` | auto_push → mux |
| `/cmd_vel` | `geometry_msgs/TwistStamped` | mux → diff_drive_controller |
| `/baybot/mode` | `std_msgs/String` (latched) | mux → all (`manual`/`auto`) |
| `/baybot/mode_request` | `std_msgs/String` | teleop, auto_push → mux |
| `/baybot/estop` | `std_msgs/Bool` | teleop → mux |
| `/safety/status` | `std_msgs/String` | mux → monitor |
| `/gate/command` | `std_msgs/String` | teleop, auto_push → gate_commander |
| `/gate_controller/commands` | `std_msgs/Float64MultiArray` | gate_commander → gate_controller |
| `/gate/state` | `std_msgs/String` (latched) | gate_commander → auto_push, monitor |
| `/camera/detections` | **`baybot_interfaces/DetectionArray`** | camera_detector → auto_push, monitor |
| `/lidar/detections` | **`baybot_interfaces/DetectionArray`** | lidar_detector → auto_push, monitor |
| `/camera/debug_image` | `sensor_msgs/Image` | camera_detector → RViz / rqt_image_view |
| `/camera/markers`, `/lidar/markers`, `/auto/markers` | `visualization_msgs/MarkerArray` | → RViz |
| `/auto/state` | `std_msgs/String` (latched) | auto_push → monitor |
| `/scan`, `/camera/image_raw`, `/camera/camera_info`, `/clock` | sensor types | Gazebo → bridge |
| `/odom`, `/tf`, `/joint_states` | standard | ros2_control |

**Custom messages** (`baybot_interfaces`): `Detection` has a `label`, `source`, `colour`, position (`x`, `y` in base_footprint and `bearing`/`distance`), `size`, `orientation` (direction into the bay, for strip and opening detections) and `confidence`. `DetectionArray` is a header plus `Detection[]`. One message type serves both detectors, so `auto_push` can treat camera and LiDAR evidence the same way.

### RQT graph

![RQT graph of the running system (Nodes/Topics, all)](docs/rqt_graph.png)

Captured with `rqt_graph` (Nodes/Topics, all) while the assessment world, the robot and all BayBot nodes were running. Reading it left to right:

- **Sensors in:** `ros_gz_bridge` brings `/scan`, `/camera/image_raw` and `/camera/camera_info` from Gazebo (the only bridged topics apart from `/clock`).
- **Perception:** `camera_detector` publishes `/camera/detections` (objects and the yellow strip), `/camera/debug_image` and markers; `lidar_detector` publishes `/lidar/detections` (bay opening and round objects) and markers.
- **Decisions:** `auto_push` subscribes to both detection topics, `/scan`, `/odom`, `/gate/state` and `/baybot/mode`; it publishes `/cmd_vel_auto`, `/gate/command`, `/auto/markers` and requests mode changes on `/baybot/mode_request`.
- **Safety and driving:** `cmd_mux_safety` is the only publisher of `/cmd_vel`. It picks `/cmd_vel_teleop` or `/cmd_vel_auto` (teleop always wins), applies the e-stop and the LiDAR checks, and drives `diff_drive_controller`, which publishes `/odom`.
- **Claw:** `gate_commander` turns named poses on `/gate/command` into four joint angles on `/gate_controller/commands` and reports `/gate/state` from `/joint_states`.
- **Operator:** `teleop_keyboard` publishes `/cmd_vel_teleop`, `/gate/command`, `/baybot/estop` and `/baybot/mode_request`.

`/object_spawn_bridge` belongs to the assessment world and has **no connection to any BayBot node**: the robot does not use Gazebo's object or bay positions; everything comes from the LiDAR, the camera and wheel odometry.

To capture it again: `ros2 run rqt_graph rqt_graph`, choose "Nodes/Topics (all)", press refresh, then use the *Save as image* button.

---

## 4. Autonomy (`auto_push`)

```mermaid
stateDiagram-v2
  [*] --> IDLE
  IDLE --> OPEN_GATES: mode = auto
  OPEN_GATES --> SEARCH_OBJECT
  SEARCH_OBJECT --> APPROACH_OBJECT: object seen 3 frames
  SEARCH_OBJECT --> EXPLORE: full turn, nothing
  EXPLORE --> SEARCH_OBJECT
  APPROACH_OBJECT --> CAPTURE: at the funnel
  APPROACH_OBJECT --> SEARCH_OBJECT: lost
  CAPTURE --> SEARCH_BAY: gates closed / gripping
  SEARCH_BAY --> GOTO_STAGING: bay known
  GOTO_STAGING --> ALIGN: 0.8 m in front of the slot
  ALIGN --> PUSH_IN: facing into the bay
  PUSH_IN --> RELEASE: deep enough / back wall / stalled
  RELEASE --> BACK_OUT: gates straight
  BACK_OUT --> OPEN_GATES: more objects
  BACK_OUT --> DONE: all delivered
```

- **Sensors only.** Gazebo's model-pose topics are never used. Objects come from the camera, the bay from the LiDAR walls and the camera strip, and motion from wheel odometry.
- **Memory.** The bay opening is stored in the `odom` frame and smoothed over sightings. LiDAR estimates are preferred because they give the full opening; strip-only estimates are used until a LiDAR one arrives. So the robot can drive to the bay while it is out of view.
- **Capture.** The camera loses the object's floor contact when it is right in front of the funnel. The robot then creeps on using the last ranged sighting and odometry until the back plate reaches the object, then closes the gates.
- **Opportunism.** If a different object is scooped into the funnel on the way, it is delivered first.
- **Order and placement (`plan_slot`).** Small objects are delivered first, into the back corners of the bay (±0.18 m from the centre line). The large sphere goes last, in the middle, in front of them. Each object is placed as deep as it can go without overlapping a delivered object, without one standing in its lane on the way in, and without the funnel's corners touching a neighbour. All three delivery orders fit in the 1.0 × 1.2 m bay.
- **Delivery order.** Small objects go first, deep in the bay 0.18 m either side of the centre; the big sphere goes last, in the middle in front of them. The robot with its claw (0.45 m) and the 0.6 m sphere cannot fit side by side in the 1 m bay, so delivering the sphere first would block the other lanes. If only the big sphere is in view, the robot explores up to three times for the small ones before taking it.
- **Measuring the bay again before every push (v11).** The bay is remembered in the odom frame, and wheel odometry drifts: in Gazebo the wheels slip, most of all while carrying the big sphere. In one run the memory was so far out that the robot released the cylinder 0.6 m in front of the bay (it had pushed into the end of a side wall) and 'delivered' the big sphere next to the pillar outside the bay. Now, at the staging point, the robot stops (`LOCATE_BAY`), collects fresh LiDAR sightings of the bay and replaces its memory with their median before lining up. A carried big sphere hides the middle of the scan, so the robot also turns about 60° each way to see the bay walls past it. If the bay is not where it is remembered at all, the memory is cleared and the robot searches for the bay from scratch. And if a push is blocked while the object is still outside the bay, the robot backs up and tries again (`RETRY_BACK`, up to twice) instead of letting go.
- **Going round the bay (v10).** Once found, the bay is remembered in the odometry frame and treated as a known obstacle. If the straight line to the goal (an object behind the bay, or the staging point when the robot is behind it) passes through the bay, the robot drives to a point 0.45 m outside the bay's corner on the shorter side, then the next corner, then the goal. This is needed because the LiDAR avoidance only looks about 1 m ahead: with the goal straight through the back wall, it kept steering into the wall (seen in Gazebo). While going round, the object is hidden behind the walls, so the robot keeps heading for its last sighting for up to 40 s instead of the usual 6 s. This is simple waypoint routing, not a planner: there is still no map or SLAM.
- **Claw folded while searching (v9).** While searching and exploring, the claw folds back along the sides as at spawn, so the camera sees the whole floor ahead (closed in front, it hid about two-thirds of the image) and the robot is no wider than at spawn. It unfolds, with the robot standing still, once the target is within 1.3 m.
- **The big sphere.** The robot opens the claw `wide`, drives straight at the ball until it sits against the wing tips, then closes to `hug`: the fingers stop on the ball (`gripping`). It can now turn and drive to the bay with the ball, and because the fingers are in front of the ball, reversing (for example in `RECOVER`) brings the ball back with the robot instead of leaving it against a wall. At the bay it pushes in, waits for the ball to settle, opens to `let_go` and reverses. (The v7 line-up manoeuvre is still in the code, `line_up_large: false`, but is no longer needed.)
- **Obstacle avoidance (`free_heading`).** Outside the bay, the robot drives towards the heading nearest its goal whose 0.66 m-wide corridor is clear of LiDAR points for 1 m (wider when carrying the large sphere). The object being approached is not counted as an obstacle.
- **Pushing in.** The robot follows its slot's line through the opening, with a heading correction proportional to the lateral error, then eases in. It eases in for the last 0.25 m so a ball does not bounce off the back wall, stands still to let it settle, opens the fingers (folded back for small objects, straight for the big sphere, so nothing swings into the 1 m bay walls), waits again, then reverses out slowly for the first 0.3 m. It stops early if the back wall is close or the push stalls.
- **Human override.** Any teleop key returns control; every state has a timeout that stops the robot and returns to manual.

---

## 5. Perception details

**Camera floor projection.** For pixel (u, v) the ray in the camera frame is (1, −(u−cₓ)/f, −(v−c_y)/f). This is rotated by the camera pitch and intersected with the floor plane z = 0 from the camera height h. An object's lowest pixel is its floor contact, which gives its position. Its width is pixel width × depth / f. Its height comes from where the top pixel's ray meets a vertical line at that position. The class follows: height / width ≥ 1.5 is a cylinder, otherwise width ≥ 0.35 m is a large sphere and anything narrower a small sphere.
For the assessment world the brief gives each object's colour and size (blue 0.6 m sphere, red 0.2 m sphere, green 0.2 m cylinder). These are in `known_colours/labels/sizes` and take priority, because the floor-contact estimate goes wrong when an obstacle hides an object's bottom. Remove a colour from the list and the shape classifier is used instead.

**Floor strip.** Every strip pixel is projected to the floor. A line fit (SVD) gives the centre, direction and visible length. The normal pointing away from the robot is the way into the bay.

**LiDAR bay.** The pipeline is cluster (range-adaptive gap) → split and merge → segments ≥ 0.3 m. A bay is a back wall (0.6–2.5 m) with a perpendicular side wall at one or both ends, pointing the same way. A side wall must **end in the open** (a "free end": the next beam is farther away), which rejects room corners. The opening is set by the two free wall ends. The robot must also be on the **open side of the back wall** (v9): a bay's walls are seen from inside or from in front. Without this check, the outer faces of the bay's west and back walls, seen from the gap behind the bay, made a corner that looked like a bay opening east, and the robot once pushed the cylinder against the outside of the back wall. Tested from 772 poses (every 0.5 m, four headings) in a ray-cast copy of the assessment world: 88 found the real bay, the rest reported nothing, and there were **0 false detections** (before the fix: 12 false, all from behind the bay). Unit tests in `test_geometry.py`.

---

## 6. Package layout

```
pde4430_baybot/
├── baybot_description/  URDF/xacro (robot, funnel, claw, sensors), display launch, RViz
├── baybot_control/      ros2_control controllers (diff drive, joint states, claw)
├── baybot_gazebo/       practice_bay world, sim launch, ROS–Gazebo bridge, RViz
├── baybot_interfaces/   Detection.msg, DetectionArray.msg
├── baybot_tasks/        Python nodes, parameters (config/baybot_params.yaml), launch, unit tests
├── docs/                rqt_graph.png, baybot_robot.png
└── tools/
    └── gen_practice_world.py   regenerates baybot_gazebo/worlds/practice_bay.sdf
```

**The assessment world** comes from the separate `assessment_bay` package ([ros2_assessment_world](https://github.com/sameerkishore/ros2_assessment_world)). It is an 8 m × 8 m arena with nine cylindrical obstacles. The bay is 1.0 m wide and 1.2 m deep, with 0.5 m walls; its opening faces south at y = 1.6, marked by a yellow strip. The start pad is at (0, −2.6), facing +y. `assessment.launch.py` starts it unchanged and adds BayBot. `practice_bay.sdf` is a small obstacle-free world with the same bay and objects, for quick tests.

---

## 7. Tuning

1. Run the sim and the tools, then open the **CameraDebug** image in RViz (or `ros2 run rqt_image_view rqt_image_view /camera/debug_image`).
2. If an object or the strip is not boxed, find its colour: take a screenshot of the camera image and read its HSV with any colour picker. OpenCV uses H 0–180 (half the usual degrees) and S, V 0–255. Then edit `hsv_*` / `strip_hsv` and `object_colours` in `baybot_tasks/config/baybot_params.yaml`. With `--symlink-install` you only need to restart the nodes.
3. Speeds and distances for pushing are in the `auto_push` section of `baybot_params.yaml` (for example `approach_speed`, `push_speed`, `slot_lateral`, `staging_distance`). Change one at a time and test the change with `bay_checker`.

---

## 8. Testing

```bash
# Unit tests (pure Python: geometry, LiDAR bay finder, camera projection, classifier)
cd ~/pde4430_ws && colcon test --packages-select baybot_tasks && colcon test-result --verbose
# or directly
cd src/pde4430_baybot/baybot_tasks && python3 -m pytest -q test
```

The robot was tested in Gazebo in the assessment world over many runs. Each failure seen there (the large sphere slipping out of straight gates, a false bay behind the real one, driving into the back wall, releasing an object outside the bay after odometry drift) led to one of the design changes described in section 4. The results of the final runs are below.

Checks in Gazebo:
- `ros2 control list_controllers`: three controllers active
- `ros2 topic echo /gate/state` while pressing `o` / `c` / `f`
- `ros2 topic echo /safety/status` while driving at a wall
- `ros2 run tf2_tools view_frames`: TF tree with no broken links

---

## Results in Gazebo (assessment world)

Final recorded run with v11 (fully autonomous after pressing `m`, no teleop), from the `auto_push` log:

| Object | Delivery time (wall clock) | What happened |
|---|---|---|
| Red small sphere | 3 min 23 s | Caged, carried to the bay, bay re-measured (memory off by 0.10 m), pushed in first time |
| Green cylinder | 4 min 31 s | First push blocked 0.24 m before the opening (slightly off line). Robot backed up, re-measured the bay and pushed it in on the second try, instead of releasing outside |
| Blue large sphere | 3 min 27 s | Hooked by the claw. At the staging point the remembered bay was **1.14 m and 30° off** (wheel slip while carrying it); corrected from fresh LiDAR sightings, then pushed in |
| **Total** | **11 min 21 s** | **3 of 3 objects in the bay.** A second full run earlier the same day also delivered all three (blue: memory off by 1.36 m, corrected) |

The laptop ran Gazebo at about 30–50 % of real time, so the simulated time is roughly half of these figures. Most of the time goes on careful driving round the pillars and on the checks at the bay. Without the re-measuring (v10), the same drift made the robot release the cylinder 0.6 m in front of the bay and leave the big sphere outside next to the pillar.

## 9. Rules compliance

- Robot spawns inside 0.5 m × 0.5 m (gates folded): 0.454 m × 0.452 m, on the start pad.
- Objects move only by contact with the funnel or gates. There are no attach or detachable-joint plugins and no set-pose services.
- No Gazebo ground-truth topics in the running system. Only `/scan`, `/camera/*` and wheel odometry are used. `bay_checker` (ground truth) is only for measuring results.
- External ROS components used: `ros2_control` (`diff_drive_controller`, `JointGroupPositionController`, `joint_state_broadcaster`), `gz_ros2_control`, `ros_gz_bridge`, `robot_state_publisher` and RViz. They are standard, well-tested ways to drive a simulated robot exactly as a real one would be driven. The rest is in this repository.

## 10. Known limitations / future work

- The camera floor projection assumes a flat floor and a known, fixed camera pose.
- The LiDAR cannot see objects lower than its scan plane (45 cm), so the small sphere and the cylinder are found with the camera only.
- Odometry drift is only corrected locally, by measuring the bay again before each push. Using `slam_toolbox` with AMCL would give a map-frame bay pose; the worksheet's Nav2 stack could replace `drive_to` for longer routes.
- Obstacle avoidance is reactive (it picks a free heading), not a planner. In a dead end it turns and looks again; Nav2 would plan globally.

---

## 11. AI use declaration

I used Claude, an AI assistant, during this project:

- **Code:** helped me design and write most of the ROS 2 code (the Python nodes, robot model, controller settings and launch files) and debug it. It helped fix these errors:
  - build failing with a missing `catkin_pkg` module (the wrong Python version was being used)
  - duplicate package names in the workspace
  - `baybot_tasks` not being found (the terminal was loading a different workspace)
  - LiDAR returning no readings (wrong Gazebo render engine)
  - robot picking delivered objects back up out of the bay
  - false bay detected behind the real bay
  - robot driving into the back wall of the bay
  - objects released outside the bay because of odometry drift
  - large sphere slipping out of the gripper, which led to the claw redesign
- **README:** helped structure this README and format the results from my log files into tables.
- **GitHub:** helped set up the repository and commits.

**My own work:** I set up ROS 2 Jazzy, Gazebo Harmonic and the workspace on my laptop, and built and ran the robot in the assessment world. I tested every version, found the errors and problems from the robot's behaviour and its log files, and recorded videos and logs of them so they could be fixed. I chose the final version, and recorded the final autonomous run and the voiceover.

**Understanding:** I have studied the design and understand how the robot works: the claw, the camera and LiDAR perception, the state machine and the safety multiplexer. While fixing the errors with the help of AI, I followed each step and understood the reason for each change.
