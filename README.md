<div align="center">
    <img src="assets/apexnav_logo_white.png" alt="ApexNav Logo" width="200">
    <h2>ApexNav Lite for ROS 2 Jazzy</h2>
    <h4>An Adaptive Exploration Strategy for Zero-Shot Object Navigation with Target-centric Semantic Fusion</h4>
    <strong>
      <em>ROS2 Jazzy Migration of <a href="https://github.com/Robotics-STAR-Lab/ApexNav">ApexNav</a></em>
    </strong>
    <br>
    <br>
    <a href="https://ieeexplore.ieee.org/document/11150727"><img alt="Paper" src="https://img.shields.io/badge/Paper-IEEE-blue"/></a>
    <a href="https://arxiv.org/abs/2504.14478"><img alt="Paper" src="https://img.shields.io/badge/Paper-arXiv-red"/></a>
    <a href='https://robotics-star.com/ApexNav'><img src='https://img.shields.io/badge/Project_Page-ApexNav-green' alt='Project Page'></a>
    <a href='https://github.com/Robotics-STAR-Lab/ApexNav'><img src='https://img.shields.io/badge/Original-ROS1_Version-orange' alt='Original'></a>

<br>
<br>

<p align="center" style="font-size: 1.0em;">
  <a href="">
    <img src="assets/video_plant.gif" alt="apexnav_demo" width="80%">
  </a>
  <br>
  <em>
    ApexNav ensures highly <strong>reliable</strong> object navigation by leveraging <strong>Target-centric Semantic Fusion</strong>, and boosts <strong>efficiency</strong> with its <strong>Adaptive Exploration Strategy</strong>.
  </em>
</p>

</div>

## Lite perception for ROS 2 Jazzy and Habitat ObjectNav

[中文安装与运行指南](docs/jazzy_zh.md)

This branch combines [TracyLucia’s Lite perception pipeline](https://github.com/Robotics-STAR-Lab/ApexNav/pull/42) with [ApexNav for ROS 2 Jazzy](https://github.com/Robotics-STAR-Lab/ApexNav/tree/ros2-jazzy-latest), which builds on [romaster93’s community port](https://github.com/Robotics-STAR-Lab/ApexNav/tree/1ec9d155fc972fb8a139bd57f43b65247237601e). The [ROS 1 Lite branch](https://github.com/Robotics-STAR-Lab/ApexNav/tree/Lite-Apexnav) uses Noetic.

YOLOE-11L detects and segments prompted categories. MobileCLIP encodes the class names. CLIP ViT-B/32 provides the image-text cosine score. The default HM3Dv2 evaluation uses cached hints, a 500-action limit and a strict 0.2 m success radius.

For Habitat ObjectNav, the planner receives a single `PlanStep` request per observation. It checks the episode ID, step number and sensor timestamps before updating the map. Repeating the last request with the same observation returns the cached action. The evaluator records completed episodes and can verify their actions and scores after a run.

The supported test path uses Ubuntu 24.04 on x86-64, Docker with BuildKit, Git, curl, Python 3, uv and an NVIDIA GPU with EGL and a CUDA-compatible driver. The ROS container needs no GPU or network access at runtime. Habitat and the two local inference services run in separate Python environments on the host.

### Run a complete HM3Dv2 episode

From the root of this checkout, prepare the dependencies and public example. Check [Matterport's terms](https://github.com/matterport/habitat-matterport-3dresearch) before using the data. The setup downloads several GB of software, model weights and data.

```bash
docker build -t apexnav-jazzy:local docker/jazzy
python3 tools/setup_python.py --models
python3 tools/prepare_hm3dv2.py --check
python3 tools/jazzy.py test
"$HOME/.cache/apexnav-dev/simenv/bin/python" -m unittest discover -s tests
python3 tools/jazzy.py run --no-build --perception models --start 2 --episodes 1 \
  --trace --output outputs/smoke need_video=true
python3 -m apexnav_eval.verify outputs/smoke
```

The setup script creates separate `simenv` and `liteenv` environments, fetches a pinned CLIP revision and verifies three model files in the cache. It uses `~/.cache/apexnav-dev` unless `APEXNAV_HOME` is set. The runner waits for the local `clipitm` service on port 12182 and `yoloe` on port 12184. Use `--reuse-models` only with these Lite services.

The default scene is `GLAQ4DNUx5U`. Index 2 is a zero-based position in the selected episodes. A video contains the initial observation, the subsequent observations and the final frame. Use a new output directory for a new experiment. Run `python3 tools/jazzy.py build` after editing C++ sources, or drop `--no-build` to rebuild automatically.

### Run all 28 public example episodes

```bash
python3 tools/jazzy.py run --no-build --perception models --trace --output outputs/example-models
python3 -m apexnav_eval.verify outputs/example-models
```

Rerun the same command with `--resume` to continue after an interruption. The default path uses YOLOE segmentation and CLIP image-text matching with cached language hints. The optional `--perception semantic` mode uses ground-truth masks and disables image-text matching. Use it exclusively for diagnosing the planner. Report the two modes separately. The default HM3Dv2 configuration reads `llm/answers/llm_answer_hm3d.txt` offline.

The [ObjectNav val metadata](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md) describes 1,000 episodes across 36 scenes. For the other scenes, obtain [HM3D v0.2 access](https://matterport.com/habitat-matterport-3d-research-dataset), then import the three official validation archives described in the [guide](docs/jazzy_zh.md). Run `python3 tools/prepare_hm3dv2.py --check --require-all` before using `--all-scenes`.

### Architecture

| Area | Responsibility |
| --- | --- |
| `habitat_evaluation.py` and `apexnav_eval/` | Dataset selection, RGB-D projection, perception, action names, checkpoints and validation |
| `habitat2ros/` | Bounded local socket protocol and the Jazzy client for the `PlanStep` service |
| `src/planner/exploration_manager/` | Episode state machine, frontier policy and per-step planning |
| `src/planner/plan_env/` and `path_searching/` | Occupancy, object association, value maps and path search |
| `src/planner/trajectory_manager/` | Continuous trajectories, MPC and stop handling |
| `vlm/` and `llm/` | Lightweight inference clients, model servers and language hints |
| `tools/`, `docker/jazzy/` and `tests/` | Setup, isolated launch, tests and comparisons |

The synchronous simulation path sends one complete observation per step. In topic mode the CLIP score is published on `/clip/cosine_score`. In a sourced Jazzy workspace, the default topic interface remains available through `ros2 launch exploration_manager exploration.launch.py`. Continuous control uses `exploration_traj.launch.py`. The latter can publish velocity commands. Test it in isolation before connecting a robot. Legacy GUI and robot examples require their own ROS-aware Python environment.

## License

This repository is a derivative work of [ApexNav](https://github.com/Robotics-STAR-Lab/ApexNav), licensed under the [GNU General Public License v3.0](./LICENSE). The original code and algorithm were developed by:

> Mingjie Zhang, Yuheng Du, Chengkai Wu, Jinni Zhou, Zhenchao Qi, Jun Ma, Boyu Zhou
> **Robotics-STAR Lab** — HKUST(GZ) & SUSTech

The original authors retain credit for the ApexNav algorithm. Datasets and external model weights are distributed separately under their respective terms.

## Acknowledgment

- **[ApexNav](https://github.com/Robotics-STAR-Lab/ApexNav)**: The original ROS1 implementation by Robotics-STAR Lab.
- **[VLFM](https://github.com/bdaiinstitute/vlfm)**: For the concept of Vision-Language Frontier Maps.
- **[FUEL](https://github.com/HKUST-Aerial-Robotics/FUEL)**: For the TSP-based efficient frontier exploration framework.

## Citation

```bibtex
@ARTICLE{zhang2025apexnav,
  author={Zhang, Mingjie and Du, Yuheng and Wu, Chengkai and Zhou, Jinni and Qi, Zhenchao and Ma, Jun and Zhou, Boyu},
  journal={IEEE Robotics and Automation Letters},
  title={ApexNAV: An Adaptive Exploration Strategy for Zero-Shot Object Navigation With Target-Centric Semantic Fusion},
  year={2025},
  volume={10},
  number={11},
  pages={11530-11537},
  keywords={Semantics;Navigation;Training;Robustness;Detectors;Noise measurement;Geometry;Three-dimensional displays;Object recognition;Faces;Search and rescue robots;vision-based navigation;autonomous agents},
  doi={10.1109/LRA.2025.3606388}}
```
