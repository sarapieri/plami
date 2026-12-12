# RoboVoLo setup

RoboVoLo runs on Isaac Sim and requires NVIDIA GPUs. The site settings and the agent set-up are the ones of [setup.md](setup.md), in a separate work folder (`ROOT`). The experiments used this stack:

| Component | Version |
|---|---|
| [RoboLab](https://github.com/NVlabs/RoboLab) | 0.3.2 |
| [RoboVoLo](https://github.com/NVlabs/RoboVoLo) task pack | initial release |
| Isaac Lab container | `nvcr.io/nvidia/isaac-lab:3.0.0-beta2` (Isaac Sim 6.0.1) |
| Policy | pi0.5 DROID (`pi05_droid_jointpos`), served with the [openpi fork](https://github.com/xuningy/openpi) that RoboLab's client targets |

## Steps

1. Clone RoboLab and RoboVoLo with their Git LFS objects:

   ```bash
   git clone https://github.com/NVlabs/RoboLab && git -C RoboLab checkout 9cce00c
   git clone https://github.com/NVlabs/RoboVoLo && git -C RoboVoLo checkout 69b5394
   ```
2. In the RoboVoLo folder, run `git apply <this repository>/scripts/setup/robovolo/installer_stack.patch`, which adapts the installer to this stack, then follow the RoboVoLo README: download the SimReady assets into RoboLab and install the task pack (`install.py`).
3. Pull the Isaac Lab image and set the RoboVoLo block of `scripts/slurm/env.sh` (`ISAAC_SIF`, `ROBOLAB_DIR`, `PLAMI_VENV_HOST`, `BOX_EXTRA_BIND`).
4. Put `uv` at `$ROOT/bin/uv`, clone the openpi fork to `$ROOT/openpi` (`git clone https://github.com/xuningy/openpi $ROOT/openpi && git -C $ROOT/openpi checkout aa64205`) and install it with `uv sync --no-install-package evdev --no-install-package pynput` (two input-device packages the policy server does not use; `evdev` needs kernel headers to build), and download the `pi05_droid_jointpos` checkpoint to `$ROOT/checkpoints/pi05_droid_jointpos`.
5. Apply the five fixes below.
6. Run `scripts/setup/setup_robovolo_tools.sh` to build the tool-server environment.

The results were obtained on this stack; the backend has not been tested with other RoboLab versions.

## Fixes applied to the benchmark release

Five fixes are required on this stack. Run them from this repository, with `ROBOLAB_DIR` set to the RoboLab folder:

```bash
# Coffee-cup asset, rejected by Isaac Lab 3 (run inside the Isaac container)
python.sh scripts/setup/robovolo/fix_cup_asset.py $ROBOLAB_DIR/assets/objects/simready/food_and_drink/coffee_cup_e01
# SimReady material references
python3 scripts/setup/robovolo/fix_simready_materials.py $ROBOLAB_DIR/assets/objects/simready
# Success checks of two tasks
git -C $ROBOLAB_DIR apply $PWD/scripts/setup/robovolo/split_tower_halves_termination.patch
git -C $ROBOLAB_DIR apply $PWD/scripts/setup/robovolo/recover_nonfood_termination.patch
# Periodic recorder flush, which aborts the episode at simulation step 500 on this image
git -C $ROBOLAB_DIR apply $PWD/scripts/setup/robovolo/recorder_flush.patch
```

## Run

```bash
BENCH=robovolo MODEL=claude-opus-4-6 TOOLSET=plami CFG=test TASK=KitCanFruitPairTask SEED=0 \
  scripts/slurm/sbatch.sh --mem=64G scripts/slurm/claude/episode.sbatch
```

The RoboVoLo results in the paper use Claude Opus 4.6 (`MODEL=claude-opus-4-6`).
