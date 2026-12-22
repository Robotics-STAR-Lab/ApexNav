# ApexNav Real-world Test Example

This release contains trajectory-generation and MPC control code. Using the supplied scripts, you can perform a real-world test within the Habitat simulator, and the implementation is readily portable to a physical mobile robot.

## Dependencies

Please follow [the main README](../README.md) to set up the ApexNav
environment and the Habitat simulator before running this example.

## Quick Start

> All following commands should be run in the `apexnav` conda environment

### ROS Compilation
```bash
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

### Run VLM servers
Run each of the following commands in a separate terminal:
```bash
python -m vlm.detector.grounding_dino --port 12181
python -m vlm.itm.blip2itm --port 12182
python -m vlm.segmentor.sam --port 12183
python -m vlm.detector.yolov7 --port 12184
```

### Launch visualization and main algorithm
```bash
source ./devel/setup.bash && roslaunch exploration_manager rviz_traj.launch   # RViz visualization
source ./devel/setup.bash && roslaunch exploration_manager exploration_traj.launch   # ApexNav main algorithm
```

### Run Habitat simulator (velocity-control version)
```bash
source ./devel/setup.bash && python habitat_vel_control.py
```

### Run the real-world example node
```bash
source ./devel/setup.bash && python ./real_world_test_example/real_world_test_habitat.py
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

### Visualization with RViz

<p align="center" style="font-size: 1.0em;">
  <a href="">
    <img src="../assets/rviz_show.jpg" alt="piperviz_showline" width="80%">
  </a>
</p>

#### Manually Set Goal in RViz

After the initial sweep, select **2D Pose Estimate** (`/initialpose`).
Click a clear spot on the map more than 0.2 m from the robot and drag
to set the final heading. Leave autonomous exploration off for this test.

<p align="center" style="font-size: 1.0em;">
  <a href="">
    <img src="../assets/point2point.gif" alt="apexnav_demo1" width="80%">
  </a>
  <br>
</p>

#### Autonomous Object Navigation

Select **2D Nav Goal** (`/move_base_simple/goal`) and drag on the map
to start autonomous exploration. The planner chooses the destination.

<p align="center" style="font-size: 1.0em;">
  <a href="">
    <img src="../assets/auto_search.gif" alt="apexnav_demo2" width="80%">
  </a>
  <br>
</p>

## Acknowledgment

We would like to acknowledge the contributions of the following projects:
- **[REMANI-Planner](https://github.com/Robotics-STAR-Lab/REMANI-Planner)**: Real-time Whole-body Motion Planning for Mobile Manipulators.
