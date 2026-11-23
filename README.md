# Legged Gym: MuJoCo + rsl_rl

**English** | [한국어](README.ko.md)

![MuJoCo rough terrain overview](resources/images/terrain_teaser.png)

Train **Unitree Go2** and **G1 (29 DoF)** to walk on flat or rough terrain. **MuJoCo 4.0.1** runs physics on the CPU. Training selects the first available device in the order **CUDA → MPS → CPU**.

Tasks are based on [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab), following the [legged_gym](https://github.com/leggedrobotics/legged_gym) project structure.

## Installation

Use an activated **Python 3.11–3.13** environment. For NVIDIA GPUs, install a CUDA-enabled [PyTorch](https://pytorch.org/get-started/locally/) build first.

PPO and SAC share the same **rsl-rl 6.0.0** environment.

```bash
python -m pip install -e '.[ppo,sac]'
```

Robot models and meshes are included in [resources/robots](resources/robots).

### FlashSAC and legacy SAC

Use a separate virtual environment for each of these backends.

- For FlashSAC training with rsl-rl 5.5.2, run `python -m pip install -e '.[flashsac]'`.
- For checkpoints trained with the [legacy SAC fork](https://github.com/leggedrobotics/rsl_rl_sac), run `python -m pip install -e '.[sac-legacy]'`.

## Training

```bash
python -m legged_gym.scripts.train --task go2
python -m legged_gym.scripts.train --task g1

python -m legged_gym.scripts.train --task go2 --algorithm sac --num_envs 64 --headless

# Run in an environment with FlashSAC installed
python -m legged_gym.scripts.train --task g1 --algorithm flashsac --num_envs 64 --headless
```

Training defaults to **go2, PPO, 10 CPU workers, and 10,001 iterations**. Flat tasks (`go2`, `g1`) use 4,096 environments by default. Rough tasks (`go2_rough`, `g1_rough`) use 64. Override these settings with `--num_envs`, `--num_threads`, `--max_iterations`, or `--rl_device`.

The Viser monitor shows the robot and tracking velocities during training. Its default address is **http://127.0.0.1:8080**; the actual URL is printed at startup. Use `--headless` to disable the monitor and **Ctrl-C** to stop training.

For SAC and FlashSAC, use `--replay_buffer_size`, `--batch_size`, and `--start_training` to set replay capacity, batch size, and warmup iterations. Run `python -m legged_gym.scripts.train --help` for all options.

## Checkpoints and resuming

Checkpoints, settings, and TensorBoard logs are saved under `logs/<task>/` by default. Separate experiments with names such as `--experiment_name go2_sac`.

```bash
python -m legged_gym.scripts.train --task g1 --resume --max_iterations 1000
tensorboard --logdir logs
```

`--resume` loads the latest checkpoint in the selected experiment; `--max_iterations` specifies **additional training iterations**. Use `--checkpoint_path PATH` to select a file. Keep `run_config.json` with the checkpoint and use the same task and backend as during training. The algorithm is restored from the saved settings.

SAC/FlashSAC refill their replay buffers when resuming, so this is not an exact continuation of the interrupted training state. Older FlashSAC checkpoints require the original `run_config.json` to restore the learning-rate schedule.

## Playback and evaluation

FlashSAC playback and evaluation currently skip the joint-range scaling used during training.

On macOS, launch the interactive viewer with `mjpython`. On Linux, use `python`.

```bash
mjpython -m legged_gym.scripts.play --task g1 --velocity 0.5 0 0
```

Playback loads the latest checkpoint by default. Select a file with `--checkpoint_path PATH`. The `--velocity VX VY WZ` values set forward and lateral velocity (m/s) and yaw rate (rad/s). A command vector with magnitude 0.1 or less becomes a stop command. For headless playback, use `python` with `--headless --steps 500`.

Evaluate fixed commands across multiple seeds:

```bash
python -m legged_gym.scripts.play --task go2 --evaluate --checkpoint_path PATH
```

Tracking errors, failure rates, and settling times are saved as JSON/CSV beside the checkpoint under `evaluations/`. Defaults are 16 environments and seeds 0/1/2. Adjust with `--eval_seeds`, `--num_envs`, `--steps`, and `--eval_output`; use identical evaluation settings when comparing checkpoints.

## Configuration and licenses

Shared settings: [legged_robot_config.py](legged_gym/envs/base/legged_robot_config.py). Robot settings: [go2_config.py](legged_gym/envs/go2/go2_config.py), [g1_config.py](legged_gym/envs/g1/g1_config.py).

Licenses: [project](LICENSE) · [third-party](licenses).
