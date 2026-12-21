<div align="center">
    <img src="assets/apexnav_logo_white.png" alt="ApexNav Logo" width="200">
    <h2>An Adaptive Exploration Strategy for Zero-Shot Object Navigation with Target-centric Semantic Fusion (Lightweight Version)</h2>

</div>

> Built on ApexNav.

ApexNav Lite combines [TracyLucia’s lightweight perception pipeline](https://github.com/Robotics-STAR-Lab/ApexNav/pull/42) with the [ROS 1 Noetic navigation and evaluation updates](https://github.com/Robotics-STAR-Lab/ApexNav/commit/e987fd85c734a5021c1d383378621bc415a058f1). YOLOE-11L produces instance masks. CLIP ViT-B/32 scores the current image against the target and room description. The planner receives cosine similarity on `/clip/cosine_score`.

HM3Dv2 uses `llm/answers/llm_answer_hm3d.txt` offline by default. The evaluation budget is 500 actions, including STOP. A successful episode requires STOP at a distance strictly below 0.2 m. Keep these settings fixed when comparing runs. The older Lite configuration allowed 1,000 actions.

## 🛠️ Installation

> The native instructions use Ubuntu 20.04, ROS Noetic and Python 3.10. The planner can also run in a Noetic container on a newer Linux host.

Please install [ROS](https://www.ros.org/) first. It is also recommended to use [Anaconda](https://www.anaconda.com/) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) to manage the Python environment.

### 1. Prerequisites

#### 1.1 System Dependencies

```bash
sudo apt update
sudo apt-get install libarmadillo-dev libompl-dev

# OSQP
git clone --recursive -b v0.6.3 https://github.com/osqp/osqp.git
cd osqp && mkdir build && cd build
cmake .. -DBUILD_SHARED_LIBS=ON && make -j && sudo make install
cd ../..

# OSQP-Eigen
git clone -b v0.8.1 https://github.com/robotology/osqp-eigen.git
cd osqp-eigen && mkdir build && cd build
cmake .. && make -j && sudo make install
cd ../..
```

#### 1.2 Optional language model

The cached HM3Dv2 prompts cover all six target categories. In `cache_only` mode, a missing label raises an error. To use a live backend for other targets, install `pip install -e '.[llm]'` after setup and select `ollama` or `deepseek` in the corresponding dataset configuration. Supply `DEEPSEEK_API_KEY` through the environment if needed.

### 2. Setup Python Environment

#### 2.1 Clone Repository

```bash
git clone -b Lite-Apexnav git@github.com:Robotics-STAR-Lab/ApexNav.git
cd ApexNav
```

#### 2.2 Create Conda Environment

```bash
conda create -n apexnav python=3.10 -y
conda activate apexnav
```

#### 2.3 PyTorch

```bash
# You can use 'nvcc --version' to check your CUDA version.
# CUDA 11.8
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
# CUDA 12.1
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
# CUDA 12.4
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

#### 2.4 Habitat Simulator

We recommend using `habitat-sim v0.3.1` and `habitat-lab v0.3.1`.

```bash
# habitat-sim v0.3.1
git clone --branch stable https://github.com/facebookresearch/habitat-sim.git
cd habitat-sim
git checkout tags/v0.3.1
pip install -r requirements.txt
export CUDACXX=/usr/local/cuda/bin/nvcc
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH
python setup.py install --bullet --with-cuda
cd ..
```

```bash
# habitat-lab / habitat-baselines v0.3.1
git clone https://github.com/facebookresearch/habitat-lab.git
cd habitat-lab
git checkout tags/v0.3.1
pip install -e habitat-lab
pip install -e habitat-baselines
cd ..
```

Check the environment with `python -m pip check` after installation.

#### 2.5 Install This Repository

```bash
pip install -e .
```

#### 2.6 Lite weights

YOLOE uses `yoloe-11l-seg.pt` for segmentation and `mobileclip_blt.ts` for encoding class names. The second service uses `ViT-B-32.pt` for image-text matching. Keep the three weights together under `data/`. Run these commands from the repository root after cloning.

```bash
python3 tools/model_assets.py
python3 tools/model_assets.py --offline
```

The second command checks the SHA-256 of each file without downloading anything. Model weights and scene data are distributed separately under their respective terms.

## 📥 Datasets Download
> Official Reference: https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md

### 🏠 Scene Datasets
**Note:** Both HM3D and MP3D scene datasets require applying for official permission first. You can refer to my commands below, and if you encounter any issues, please refer to the official documentation at https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md.

#### HM3D Scene Dataset
1. Apply for permission at https://matterport.com/habitat-matterport-3d-research-dataset.
2. Download https://api.matterport.com/resources/habitat/hm3d-val-habitat-v0.2.tar.
3. Save `hm3d-val-habitat-v0.2.tar` to the `ApexNav/` directory, and the following commands will help you extract and place it in the correct location:
``` bash
mkdir -p data/scene_datasets/hm3d/val
mv hm3d-val-habitat-v0.2.tar data/scene_datasets/hm3d/val/
cd data/scene_datasets/hm3d/val
tar -xvf hm3d-val-habitat-v0.2.tar
rm hm3d-val-habitat-v0.2.tar
cd ../..
ln -s hm3d hm3d_v0.2 # Create a symbolic link for hm3d_v0.2
```

#### MP3D Scene Dataset
1. Apply for download access at https://niessner.github.io/Matterport/.
2. After successful application, you will receive a `download_mp.py` script, which should be run with `python2.7` to download the dataset.
3. After downloading, place the files in `ApexNav/data/scene_datasets`.

### 🎯 Task Datasets
``` bash
# Create necessary directory structure
mkdir -p data/datasets/objectnav/hm3d
mkdir -p data/datasets/objectnav/mp3d

# HM3D-v0.1
wget -O data/datasets/objectnav/hm3d/v1.zip https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v1/objectnav_hm3d_v1.zip
unzip data/datasets/objectnav/hm3d/v1.zip -d data/datasets/objectnav/hm3d && mv data/datasets/objectnav/hm3d/objectnav_hm3d_v1 data/datasets/objectnav/hm3d/v1 && rm data/datasets/objectnav/hm3d/v1.zip

# HM3D-v0.2
wget -O data/datasets/objectnav/hm3d/v2.zip https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip
unzip data/datasets/objectnav/hm3d/v2.zip -d data/datasets/objectnav/hm3d && mv data/datasets/objectnav/hm3d/objectnav_hm3d_v2 data/datasets/objectnav/hm3d/v2 && rm data/datasets/objectnav/hm3d/v2.zip

# MP3D
# Note: the upstream download URL uses "m3d", while the local dataset path is "mp3d".
wget -O data/datasets/objectnav/mp3d/v1.zip https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/m3d/v1/objectnav_mp3d_v1.zip
mkdir -p data/datasets/objectnav/mp3d/v1
unzip data/datasets/objectnav/mp3d/v1.zip -d data/datasets/objectnav/mp3d/v1 && rm data/datasets/objectnav/mp3d/v1.zip
```

<details>
<summary>Make sure that the folder <code>data</code> structure has the following structure:</summary>

```
data
├── datasets
│   └── objectnav
│       ├── hm3d
│       │   ├── v1
│       │   │   ├── train
│       │   │   ├── val
│       │   │   └── val_mini
│       │   └── v2
│       │       ├── train
│       │       ├── val
│       │       └── val_mini
│       └── mp3d
│           └── v1
│               ├── train
│               ├── val
│               └── val_mini
├── scene_datasets
│   ├── hm3d
│   │   └── val
│   │       ├── 00800-TEEsavR23oF
│   │       ├── 00801-HaxA7YrQdEC
│   │       ├── .....
│   ├── hm3d_v0.2 -> hm3d
│   └── mp3d
│       ├── 17DRP5sb8fy
│       ├── 1LXtFkjw3qL
│       ├── .....
├── mobileclip_blt.ts
├── ViT-B-32.pt
└── yoloe-11l-seg.pt
```

Note that `train` and `val_mini` are not required and you can choose to delete them.
</details>

## 🚀 Usage

> All commands below should be run in the `apexnav` conda environment.

### 1. Build the ROS workspace

```bash
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

This uses the system Python expected by ROS Noetic. Keep the `apexnav` conda environment active for the Python VLM and Habitat commands below.

### 2. Start VLM servers

Run each command in a separate terminal:

```bash
python -m vlm.itm.clipitm --port 12182
python -m vlm.detector.yoloe --port 12184
```

Check `http://127.0.0.1:12182/health` and `http://127.0.0.1:12184/health` for the `clipitm` and `yoloe` services before starting Habitat.

### 3. Launch RViz and the main planner

```bash
source ./devel/setup.bash && roslaunch exploration_manager rviz.launch
source ./devel/setup.bash && roslaunch exploration_manager exploration.launch
```

### 4. Evaluate datasets in Habitat

```bash
source ./devel/setup.bash

python habitat_evaluation.py --dataset hm3dv1
python habitat_evaluation.py --dataset hm3dv2
python habitat_evaluation.py --dataset mp3d

# Evaluate one specific episode. Index 10 selects the eleventh task.
python habitat_evaluation.py --dataset hm3dv2 test_epi_num=10

# Save evaluation videos
python habitat_evaluation.py --dataset hm3dv2 need_video=true
```

The default HM3Dv2 directory is `videos/lite_hm3dv2_val/`. Check `metrics/summary.json` and `metrics/episodes/` for the results, action sequences and model timings. Reuse the same directory and configuration to resume completed episodes. Choose a new directory when changing weights or settings.

Run `python -m unittest discover -s tests` in the evaluation environment to check action handling, projection, model responses and saved results.

### 5. Manual control in Habitat

```bash
source ./devel/setup.bash

python habitat_manual_control.py --dataset hm3dv1
python habitat_manual_control.py --dataset hm3dv2
python habitat_manual_control.py --dataset mp3d

# Run one specific episode
python habitat_manual_control.py --dataset hm3dv2 test_epi_num=10
```
