# ApexNav Real-world Test Example

This release contains trajectory-generation and MPC control code. Using the supplied scripts, you can perform a real-world test within the Habitat simulator, and the implementation is readily portable to a physical mobile robot.

## Dependencies

Please follow [the main README](../README.md) to set up the ApexNav
environment and the Habitat simulator before running this example.

## Quick Start

Run the two perception servers in the Lite model environment. For the other four terminals use a ROS 2 environment with the required Python and Habitat packages. Launch the controller only in an isolated simulation or after reviewing the robot-specific safety settings.

### ROS2 Build
```bash
source /opt/ros/jazzy/setup.bash
colcon build
source install/setup.bash
```

### Step 1: Run VLM Servers
Use one terminal per model, from the repository root. The commands below use the cache created by `tools/setup_python.py --models`.

```bash
# In each of terminals 1 and 2
ROOT="${APEXNAV_HOME:-$HOME/.cache/apexnav-dev}"
export PYTHONPATH="$PWD:$ROOT/CLIP"
# Terminal 1
"$ROOT/liteenv/bin/python" -m vlm.itm.clipitm --model-name "$ROOT/data/ViT-B-32.pt"
# Terminal 2
"$ROOT/liteenv/bin/python" -m vlm.detector.yoloe --weights "$ROOT/data/yoloe-11l-seg.pt"
```

### Step 2: Launch RViz Visualization
```bash
# Terminal 3
ros2 launch exploration_manager rviz_traj.launch.py
```

### Step 3: Launch ApexNav Main Algorithm
```bash
# Terminal 4
ros2 launch exploration_manager exploration_traj.launch.py
```

### Step 4: Run Habitat Simulator
```bash
# Terminal 5
python habitat_vel_control.py
```

### Step 5: Run Real-world Test Node
```bash
# Terminal 6
python ./real_world_test_example/real_world_test_habitat.py
```

### Camera inputs and checks

Use the simulation on an isolated ROS network. The supplied velocity controller
moves the agent on the Habitat navigation mesh and does not require Bullet.
Wait for the initial sweep, the map and the detection image before starting
exploration. The demo stops applying a command after 0.5 seconds without an
update (`cmd_vel_timeout`). Odometry reports the measured motion after collision
filtering. The detector reads `llm/answers/llm_answer_hm3d.txt` by default.
Set `use_llm=false` to use `fallback_threshold` without looking up a target.

For a physical camera, stop the simulator first. Start the perception node
with `metric_depth_topic=/camera/depth/image_raw`, replacing the topic with
your registered depth stream. The node converts `16UC1` millimetres or
`32FC1` metres to normalized `32FC1` on `/habitat/camera_depth` once, retaining
the acquisition timestamp. Both mapping and detection subscribe to this output.
Do not also remap raw depth directly to the mapper. Use the same resolution,
intrinsics and range for both consumers. The example assumes a 640 × 480
centred pinhole camera with square pixels, 79° horizontal field of view and
a 0–5 m range. Check that a 2 m surface produces a normalized depth of 0.4.
Provide aligned RGB8 or BGR8 and world-frame optical poses within 10 ms of
each depth frame. Check the extrinsics and the robot's own stop mechanism
before connecting a base controller.

## Navigation Modes

### Manual Point-to-Point Navigation

After the initial sweep, select **2D Pose Estimate** (`/initialpose`).
Click a clear spot on the map more than 0.2 m from the robot and drag
to set the final heading. Leave autonomous exploration off for this test.

<p align="center" style="font-size: 1.0em;">
  <a href="">
    <img src="../assets/point2point.gif" alt="apexnav_demo1" width="80%">
  </a>
  <br>
</p>

### Autonomous Exploration

Select **2D Goal Pose** (`/move_base_simple/goal`) and drag on the map
to start autonomous exploration. The planner chooses the destination.

<p align="center" style="font-size: 1.0em;">
  <a href="">
    <img src="../assets/auto_search.gif" alt="apexnav_demo2" width="80%">
  </a>
  <br>
</p>

### Object Goal Navigation

The simulator retains the episode default on `/detector/episode_label`.
Override it once before triggering exploration, for example with
```bash
ros2 topic pub /detector/label std_msgs/msg/String "data: 'chair'" --once
```

<p align="center" style="font-size: 1.0em;">
  <a href="">
    <img src="../assets/rviz_show.jpg" alt="rviz_visualization" width="80%">
  </a>
</p>

## Acknowledgment

We would like to acknowledge the contributions of the following projects:
- **[REMANI-Planner](https://github.com/Robotics-STAR-Lab/REMANI-Planner)**: Real-time Whole-body Motion Planning for Mobile Manipulators.
