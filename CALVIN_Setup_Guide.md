# CALVIN Google Colab Setup Guide 🚀

This guide will help you set up and run the CALVIN (Composing Actions from Language and Vision) repository in Google Colab. CALVIN is a benchmark for learning long-horizon language-conditioned robotic manipulation tasks.

## 📋 Quick Start

### Option 1: Use the Pre-made Notebook (Recommended)
1. Open the `CALVIN_Google_Colab_Setup.ipynb` notebook in Google Colab
2. Follow the step-by-step instructions in the notebook
3. Run each cell sequentially

### Option 2: Manual Setup
Follow the detailed instructions below.

## 🔧 Prerequisites

- Google Colab account
- GPU runtime (recommended for training)
- At least 25GB of free storage for full dataset

## 📦 Installation Steps

### Step 1: Environment Setup

```bash
# Set up working directory
CALVIN_ROOT="/content/calvin"
export CALVIN_ROOT=$CALVIN_ROOT

# Create directory and clone repository
mkdir -p $CALVIN_ROOT
cd $CALVIN_ROOT
git clone --recurse-submodules https://github.com/mees/calvin.git .
```

### Step 2: Install Dependencies

```bash
# Install system dependencies
apt-get update -qq
apt-get install -y -qq cmake build-essential

# Install Python dependencies in correct order
pip install wheel cmake==3.18.4
pip install setuptools==57.5.0

# Install tacto (tactile simulation)
cd $CALVIN_ROOT/calvin_env/tacto
pip install -e .

# Install calvin_env
cd $CALVIN_ROOT/calvin_env
pip install -e .

# Install calvin_models
cd $CALVIN_ROOT/calvin_models
pip install -e .
```

### Step 3: Verify Installation

```python
# Test imports
from calvin_env.envs.play_table_env import PlayTableSimEnv
import calvin_agent
import hydra
import torch
import pytorch_lightning as pl

print("✅ Installation successful!")
```

## 📊 Dataset Download

CALVIN provides different dataset splits:

- **debug**: Small debug dataset (~1.3GB) - recommended for testing
- **D**: Single environment (~7GB)
- **ABC**: Three environments (~21GB)
- **ABCD**: Four environments (~28GB)

```bash
cd $CALVIN_ROOT/dataset

# Download debug dataset (recommended for first-time users)
bash download_data.sh debug

# Or download full datasets (choose one):
# bash download_data.sh D      # Single environment
# bash download_data.sh ABC    # Three environments
# bash download_data.sh ABCD   # Four environments
```

## 🏋️ Training

### Basic Training

```bash
cd $CALVIN_ROOT/calvin_models/calvin_agent

# Train with debug dataset
python training.py \
    datamodule.root_data_dir=$CALVIN_ROOT/dataset/task_D_D \
    datamodule/datasets=vision_lang \
    trainer.max_epochs=10

# For faster training, use shared memory dataset
python training.py \
    datamodule.root_data_dir=$CALVIN_ROOT/dataset/task_D_D \
    datamodule/datasets=vision_lang_shm
```

### Advanced Training Options

```bash
# Multi-GPU training
python training.py trainer.gpus=-1

# Different observation spaces
python training.py \
    datamodule/observation_space=lang_rgb_static_gripper_rel_act \
    model/perceptual_encoder=gripper_cam

# RGB-D from both cameras
python training.py \
    datamodule/observation_space=lang_rgbd_both \
    model/perceptual_encoder=RGBD_both
```

## 🔮 Evaluation

### Download Pre-trained Model

```bash
cd $CALVIN_ROOT
wget http://calvin.cs.uni-freiburg.de/model_weights/D_D_static_rgb_baseline.zip
unzip D_D_static_rgb_baseline.zip
```

### Run Evaluation

```bash
cd $CALVIN_ROOT/calvin_models/calvin_agent

# Evaluate pre-trained model
python evaluation/evaluate_policy.py \
    --dataset_path $CALVIN_ROOT/dataset/task_D_D \
    --train_folder $CALVIN_ROOT/D_D_static_rgb_baseline

# Debug mode with visualization
python evaluation/evaluate_policy.py \
    --dataset_path $CALVIN_ROOT/dataset/task_D_D \
    --train_folder $CALVIN_ROOT/D_D_static_rgb_baseline \
    --debug
```

## 🎮 Reinforcement Learning

### Install RL Dependencies

```bash
pip install stable-baselines3 gymnasium
```

### Create Custom RL Environment

```python
from calvin_env.envs.play_table_env import PlayTableSimEnv
from gym import spaces
import numpy as np

class CalvinRLEnv(PlayTableSimEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action_space = spaces.Box(low=-1, high=1, shape=(7,))
        self.observation_space = spaces.Box(low=-1, high=1, shape=(7,))
    
    def reset(self):
        obs = super().reset()
        return self.get_obs()
    
    def get_obs(self):
        robot_obs, _ = self.robot.get_observation()
        return robot_obs[:7]  # End effector pose
    
    def step(self, action):
        # Apply action and return obs, reward, done, info
        env_action = action.copy()
        env_action[-1] = (int(action[-1] >= 0) * 2) - 1
        
        self.robot.apply_action(env_action)
        for i in range(self.action_repeat):
            self.p.stepSimulation(physicsClientId=self.cid)
        
        obs = self.get_obs()
        reward = 0.0  # Define your reward function
        done = False   # Define termination condition
        info = {}
        
        return obs, reward, done, info
```

### Train RL Agent

```python
from stable_baselines3 import SAC

# Create environment
env = CalvinRLEnv(**env_config)

# Train agent
model = SAC("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)
```

## 📊 Data Visualization

```bash
cd $CALVIN_ROOT

# Visualize dataset
python scripts/visualize_dataset.py --dataset_path $CALVIN_ROOT/dataset/task_D_D
```

## 🔧 Configuration

CALVIN uses Hydra for configuration management. Key configuration files:

- `calvin_models/conf/config.yaml` - Main training config
- `calvin_models/conf/model/` - Model architectures
- `calvin_models/conf/datamodule/` - Dataset configurations
- `calvin_env/conf/` - Environment configurations

### Common Overrides

```bash
# Change model architecture
python training.py model=mcil_transformer

# Modify dataset settings
python training.py datamodule.batch_size=32

# Adjust training parameters
python training.py trainer.max_epochs=50 trainer.gpus=1
```

## 🎯 Key Features

### Observation Spaces
- **Static camera RGB**: 200x200x3 images
- **Gripper camera RGB**: 84x84x3 images
- **Depth maps**: Available for both cameras
- **Tactile images**: 120x160x6
- **Proprioceptive state**: End effector pose, joint positions, gripper state

### Action Spaces
- **Absolute cartesian pose**: Position (3) + orientation (3) + gripper (1)
- **Relative cartesian displacement**: Position (3) + orientation (3) + gripper (1)
- **Joint actions**: Joint positions (7) + gripper (1)

### Tasks
CALVIN includes 34 different manipulation tasks:
- Object manipulation (pick, place, push, pull)
- Drawer and door operations
- Light switch operations
- Slider movements
- And more...

## 🔧 Troubleshooting

### Common Issues

1. **Installation Errors**
   - Ensure setuptools version is 57.5.0: `pip install setuptools==57.5.0`
   - Install packages in the correct order
   - Restart runtime if needed

2. **Memory Issues**
   - Use smaller batch sizes
   - Disable rollout callbacks during training: `~callbacks/rollout ~callbacks/rollout_lh`
   - Use CPU for data loading if GPU memory is limited

3. **Dataset Issues**
   - Verify download completed successfully
   - Check dataset path is correct
   - Ensure sufficient disk space

4. **Environment Issues**
   - Disable GUI: `use_egl=False, show_gui=False`
   - Check PyBullet installation
   - Verify environment configuration

### Performance Tips

1. **Faster Training**
   - Use shared memory dataset: `datamodule/datasets=vision_lang_shm`
   - Enable multi-GPU training: `trainer.gpus=-1`
   - Disable evaluation callbacks during training

2. **Memory Optimization**
   - Reduce batch size: `datamodule.batch_size=16`
   - Use gradient checkpointing
   - Clear cache regularly

3. **Data Loading**
   - Use SSD storage when possible
   - Increase number of workers: `datamodule.num_workers=4`
   - Use shared memory for faster access

## 📚 Resources

- **Paper**: [CALVIN: A benchmark for Language-Conditioned Policy Learning](https://arxiv.org/pdf/2112.03227.pdf)
- **GitHub**: https://github.com/mees/calvin
- **Leaderboard**: http://calvin.cs.uni-freiburg.de/
- **Environment**: https://github.com/mees/calvin_env
- **Documentation**: Check README files in each subdirectory

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details.

## 🙋 Getting Help

- Check GitHub issues: https://github.com/mees/calvin/issues
- Read the documentation thoroughly
- Join community discussions
- Contact the authors for research collaborations

---

**Happy coding with CALVIN! 🤖🎯**