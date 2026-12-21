# Ubuntu 24.04 上运行 ApexNav Lite

本分支将 [TracyLucia 的轻量感知实现](https://github.com/Robotics-STAR-Lab/ApexNav/pull/42) 接入 [ROS 2 Jazzy 版 ApexNav](https://github.com/Robotics-STAR-Lab/ApexNav/tree/ros2-jazzy-latest)。Jazzy 最初由 [romaster93](https://github.com/romaster93) 移植。ROS 1 Noetic 轻量版见 [Lite-Apexnav](https://github.com/Robotics-STAR-Lab/ApexNav/tree/Lite-Apexnav)。

## 1. 环境分工

| 部分 | 使用环境 | 职责 |
| --- | --- | --- |
| ROS 2 | Ubuntu 24.04、Jazzy、Python 3.12、C++17 | 地图、规划、消息服务和控制器 |
| Habitat | 宿主机的独立 Python 3.9 环境 | Habitat-Sim 0.3.1 和 Habitat-Lab，执行动作并计算结果 |
| 模型 | 宿主机的独立 Python 3.10 环境 | YOLOE-11L 实例分割、MobileCLIP 类别编码与 CLIP ViT-B/32 图文匹配 |

这套分工让各进程分别使用自己适配的 Python 扩展。ROS 2 容器运行时使用独立网络，仿真通过挂载的本地套接字与容器通信。仿真和模型需要宿主机上的 NVIDIA 驱动、CUDA 兼容性及 EGL 渲染支持。实际验证设备为桌面 RTX 4080 16 GB。无显示器模式也需要可用的渲染设备。

以下命令均在本分支根目录执行。首次安装需要 Linux x86-64、Docker BuildKit、Git、curl、Python 3、tar 和 [uv](https://docs.astral.sh/uv/)。镜像、权重和软件包会占用数十 GB。普通用户需要能正常运行 Docker。

## 2. 第一次准备

先查看 [HM3D 使用条件](https://github.com/matterport/habitat-matterport-3dresearch)。公开场景也应遵循相应条款。需要完整场景时，使用第 5 节的授权流程。

```bash
docker build -t apexnav-jazzy:local docker/jazzy
python3 tools/setup_python.py --models
python3 tools/prepare_hm3dv2.py --check
python3 tools/jazzy.py test
"$HOME/.cache/apexnav-dev/simenv/bin/python" -m unittest discover -s tests
```

- 已有对应镜像和完整缓存时，可用 `python3 tools/setup_python.py --offline --models` 复核已有缓存和依赖。重新准备模型时应先关闭本项目的推理服务。
- `APEXNAV_HOME` 默认指向 `~/.cache/apexnav-dev`。改用其他缓存根目录时，在环境准备和运行中保持相同设置。已有 `data` 会被保留，检查它是否指向预期目录。可用 `python3 tools/prepare_hm3dv2.py --data data` 单独安装公开样例。
- 只运行语义诊断时，环境准备可以省略 `--models`。离线方式依赖已有的 Python 解释器、uv 缓存或本地 wheel、Git 检出目录和数据包。uv 使用的镜像源要与填充缓存时一致。
- `tools/setup_python.py` 固定 Habitat 及模型仓库的版本，校验公开数据和权重的 SHA-256。Lite 模型使用独立的 `liteenv`。三个权重文件分别是 `yoloe-11l-seg.pt`、`mobileclip_blt.ts` 和 `ViT-B-32.pt`。模型仓库、权重和场景均不提交到 Git。
- `tools/jazzy.py test` 会编译并运行 C++ 和 ROS 2 集成测试。单独构建用 `python3 tools/jazzy.py build`。修改 C++、ROS 消息或启动配置后先重新构建，再使用 `--no-build`。若目录曾在不同路径直接运行 colcon，使用干净工作区避免复用旧的绝对路径缓存。

## 3. 完整回合与录像

以下命令选取公开场景中从零开始计数的第 2 号找床任务。一次执行会启动 ROS 2 规划器、本地通信桥和两个模型服务，等待就绪后运行 Habitat，并在结束时关闭本次启动的服务。

```bash
python3 tools/jazzy.py run --no-build --perception models \
  --start 2 --episodes 1 --trace --output outputs/smoke need_video=true
python3 -m apexnav_eval.verify outputs/smoke
```

打开 `outputs/smoke/00002.mp4` 查看录像。视频帧数应比动作数多一。默认场景为 `GLAQ4DNUx5U`。指定其他场景时传入 `--scene 场景ID`，可重复使用。索引取决于选中的任务列表，跨场景对比时同时检查场景、类别、任务 ID 和起点指纹。

HM3Dv2 默认使用 `cache_only`，直接从 `llm/answers/llm_answer_hm3d.txt` 读取六类目标对应的房间和易混淆物体提示，无需在线大语言模型。服务只监听本机，CLIP 用 12182 端口，YOLOE 用 12184 端口。已有自管服务时用 `--reuse-models` 校验服务类型并复用，运行脚本只会关闭自己启动的服务。

YOLOE 与 CLIP 接收同一帧的 RGB 图像。进入 YOLOE 的 NumPy 接口前转换为 BGR，分割掩码直接还原到相机图像大小。目标别名共享编号 0，去重后的相似物体使用编号 1 至 4。默认最多执行 500 个动作，只有主动 STOP 且距目标严格小于 0.2 米才记成功。

## 4. 运行整个公开场景并对照

```bash
python3 tools/jazzy.py run --no-build --perception models --trace --output outputs/public-models
python3 tools/jazzy.py run --no-build --perception semantic --trace --output outputs/public-semantic
python3 -m apexnav_eval.verify outputs/public-models outputs/public-semantic
python3 -m tools.compare_runs outputs/public-models outputs/public-semantic \
  --csv outputs/public-diagnosis.csv
```

`models` 模式使用真实检测、分割与图文匹配。模型输入为 RGB、深度、位姿、目标类别和语言提示。环境的真实距离仅供统计。没有主动停止而到达 500 步上限的任务计为超时。

`semantic` 模式会读取标注和目标实例 ID，关闭图文匹配。它能帮助区分感知和规划问题，但不能用作真实模型成绩。两种输入下的轨迹不同，两者的成功率之差不能直接当作检测器造成的损失。

**中断后续跑**时，用原命令追加 `--resume`。运行配置、源码指纹和任务身份不匹配会报错。换版本比较请另选输出目录，勿把两个版本的成绩拼接起来。统计只使用已经结束的回合。原子写入确保未完成的当前回合会在恢复时重新执行。默认每次使用独立输出目录，重复指定已有目录需明确选择续跑。

| 结果文件 | 内容 |
| --- | --- |
| `run.json` | 数据版本、选取范围、感知模式、终止条件、配置与源码指纹 |
| `episodes/00002.json` | 单回合成功、SPL、碰撞、最近距离、最后动作和结束原因 |
| `00002.trace.json` | 开启 `--trace` 后逐步记录动作前位姿、检测数、动作后距离、碰撞和各阶段耗时 |
| `summary.json` | 已完成数量、预期数量、按类别统计和结束原因分布 |
| `$APEXNAV_HOME/runs/` | 每次启动单独存放的 ROS 和模型进程日志 |

`tools.compare_runs` 也可用于两个版本的同模式对照。CSV 中 `first_different_action` 从 1 计数，0 表示序列一致，空白表示至少一侧缺少动作记录。时间项包含进程通信和共享硬件等待，默认不用于性能排名。

## 5. 补齐完整验证集

[Habitat-Lab 的任务定义](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md)和[场景几何及语义文件](https://github.com/matterport/habitat-matterport-3dresearch)分开发放。公开下载脚本会校验 36 个场景、1,000 条验证任务，安装其中与官方示例重合的 1 个场景、28 条可运行任务。其余 35 个场景需通过 [Matterport](https://matterport.com/habitat-matterport-3d-research-dataset) 获取访问权限。请勿将令牌、凭据、带签名的下载链接或授权数据加入仓库。

取得许可后，将以下三个官方文件放入同一目录，文件名保持不变。

- `hm3d-val-habitat-v0.2.tar`
- `hm3d-val-semantic-annots-v0.2.tar`
- `hm3d-val-semantic-configs-v0.2.tar`

```bash
python3 tools/prepare_hm3dv2.py --val-archives /path/to/approved/archives
python3 tools/prepare_hm3dv2.py --check --require-all
python3 tools/jazzy.py run --no-build --all-scenes --perception models --trace --output outputs/val
python3 -m apexnav_eval.verify outputs/val
```

导入程序从任务定义计算所需文件清单，只读取清单内的普通文件。若发现同名异内容文件，先核对下载的场景版本和目录。检查输出应达到 `36/36` 和 `1000/1000` 再启动全量评测。

## 6. 开发接口和发布边界

- 评测脚本通过 `PlanStep` 按回合和步号发送观测。每步包含位姿、相机参数、归一化深度、目标点云、检测阈值和图文匹配分数。重试最后一步时，只有观测相同才会返回缓存的动作。服务会拒绝同一步号下内容不同的观测、跳号、旧回合或同一回合停止后的新请求。
- 旧接口继续使用 `ros2 launch exploration_manager exploration.launch.py` 的话题模式。离散仿真由运行脚本设置 `synchronous_steps:=true`。当前测试以单个规划器服务单个仿真实例为单位。并行实验需独立容器、套接字和输出目录。
- `exploration_traj.launch.py` 会发布速度。自动测试用隔离的 ROS 域和模拟里程计，不连接实体底盘。实机需要单独检查相机标定、时间戳、控制限幅、碰撞距离和急停。
- 旧键盘操作、连续速度仿真和实机示例使用额外的 Python/ROS 依赖。本文的验证范围是 Jazzy 与 HM3Dv2 仿真，未覆盖上述交互式程序、真实机器人、HM3Dv1、MP3D 或在线语言模型。
