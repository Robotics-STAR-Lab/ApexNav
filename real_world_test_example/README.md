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

## Navigation Modes

### Manual Point-to-Point Navigation

Use RViz's *<strong>"2D Pose Estimate"</strong>* tool to set a target pose for direct navigation.

<p align="center" style="font-size: 1.0em;">
  <a href="">
    <img src="../assets/point2point.gif" alt="apexnav_demo1" width="80%">
  </a>
  <br>
</p>

### Autonomous Exploration

Use RViz's *<strong>"2D Goal Pose"</strong>* tool to start autonomous exploration.

<p align="center" style="font-size: 1.0em;">
  <a href="">
    <img src="../assets/auto_search.gif" alt="apexnav_demo2" width="80%">
  </a>
  <br>
</p>

### Object Goal Navigation

Set a target object for the robot to find and navigate to:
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
