<h1 align="center">
  <img src="./assets/plami_icon.png" alt="" height="32"> PLAMI: Efficient Robot Agents for Long-Horizon Manipulation
</h1>

<div align="center">

<a href="https://arxiv.org/abs/2612.19034"><img src="https://img.shields.io/badge/arXiv-2612.19034-b31b1b" alt="arXiv"></a>
<a href="https://www.di.ens.fr/willow/research/plami/"><img src="https://img.shields.io/badge/Web-Page-purple" alt="Website"></a>
<a href="https://www.di.ens.fr/willow/research/plami/#video"><img src="https://img.shields.io/badge/Project-Video-blue" alt="Video"></a>

</div> 

### TL;DR

This repository contains the implementation of **[PLAMI: Efficient Robot Agents for Long-Horizon Manipulation](https://www.di.ens.fr/willow/research/plami/)**, an agentic framework that **PLA**ns, **M**onitors, and **I**ntervenes with a frozen vision-language-action (VLA) policy. The agent delegates subtasks to the policy, assesses each execution from structured reports and compact visual summaries, and, when the policy fails, either retries it or takes direct control of the robot. All decisions rely only on information available on a real robot.

<p align="center">
  <img src="./assets/plami_overview.png" alt="Overview of PLAMI: the agent plans, monitors and intervenes with a frozen VLA policy" width="100%">
</p>

---
## Latest Updates
- The paper is on arXiv: [2612.19034](https://arxiv.org/abs/2612.19034).
- The [project page](https://www.di.ens.fr/willow/research/plami/) is online, with a video and robot episodes.
- Code released: the agent tools, the RoboCasa365 and RoboVoLo simulator servers, the policy servers and the launchers.

---
## Installation

The launchers target a Slurm cluster with Singularity or Apptainer and one GPU per job; a single-machine runner without Slurm is also included. Running an agent requires access to Claude Code or another supported agent (Codex, Gemini through the Antigravity CLI, or a local Qwen model). All site-specific values (paths, Slurm account, container images) live in one file, `scripts/slurm/env.sh`, created from the template `scripts/slurm/env.example.sh`.

```bash
git clone https://github.com/sarapieri/plami.git $ROOT/plami     # the scripts expect the repository at $ROOT/plami
cd $ROOT/plami
cp scripts/slurm/env.example.sh scripts/slurm/env.sh             # then fill in the values

scripts/slurm/sbatch.sh scripts/setup/build_container.sbatch     # image with headless OpenGL
scripts/setup/setup_robocasa.sh                                  # RoboCasa365 and its assets
scripts/setup/setup_xr1.sh                                       # Xiaomi-Robotics-1 policy and checkpoint
```

The full steps, the other policies and the agent set-up are in [docs/setup.md](docs/setup.md); RoboVoLo (Isaac Sim, NVIDIA GPUs) is in [docs/robovolo.md](docs/robovolo.md).

---
## Quick Start

One RoboCasa365 episode with PLAMI:

```bash
TOOLSET=plami CFG=test TASK=OpenDrawer SEED=0 \
  scripts/slurm/sbatch.sh scripts/slurm/claude/episode.sbatch
```

The 50 target tasks, four episodes at a time:

```bash
LIST=plami/sim/robocasa/tasks/target50.txt TOOLSET=plami CFG=test K=4 \
  scripts/slurm/sbatch.sh scripts/slurm/claude/batch.sbatch
```

`TOOLSET` selects the configuration (PLAMI, agent alone, no direct control, basic tools); the table, the task lists, seeds and budgets are in [docs/protocol.md](docs/protocol.md). Without Slurm, `scripts/run_episode_local.sh` runs one episode on a single machine, without the agent sandbox.

Each run is written to `$ROOT/runs/<run>/`, with one folder per episode holding the verdict, the agent transcript and the tool calls with their images. `python -m plami.stats.results --root $ROOT/runs --run <run>` prints the success table of a run, and `python -m plami.stats.run_stats $ROOT/runs/<run>` writes `stats.md` with turns, tokens, cost and time; batch jobs run both when they finish. Agent usage varies widely across tasks: it is advisable to check the usage of a single episode in `stats.md` before launching a full task list.

---
## Reproducing the Results

All commands go through `scripts/slurm/sbatch.sh`; `CFG` is a free label for the run.

| Result in the paper | Command |
|---|---|
| RoboCasa365, PLAMI (50 tasks, 10 trials) | `LIST=plami/sim/robocasa/tasks/target50.txt TOOLSET=plami CFG=<label> scripts/slurm/sbatch.sh scripts/slurm/claude/batch.sbatch` |
| RoboCasa365, policy alone | `LIST=plami/sim/robocasa/tasks/target50.txt scripts/slurm/sbatch.sh scripts/slurm/policy_only/batch.sbatch` |
| RoboVoLo, PLAMI (126 tasks, 3 trials) | `BENCH=robovolo MODEL=claude-opus-4-6 LIST=plami/sim/robolab/tasks/all126.txt TOOLSET=plami CFG=<label> scripts/slurm/sbatch.sh scripts/slurm/claude/batch.sbatch` |
| Ablations (15 tasks, 10 trials) | as the first row with `LIST=plami/sim/robocasa/tasks/abl15.txt` and `TOOLSET=plami-nopolicy`, `plami-nomanual`, `plami-privileged` or `basic-tools` |
| Other policies | add `POLICY_NAME=rldx1`, `gr00t15` or `pi05_rc365` on the ablation list |
| Other agents | `MODEL=claude-opus-4-6` or `claude-fable-5-2` with the Claude launcher; `scripts/slurm/codex/batch.sbatch`; `scripts/slurm/qwen/batch.sbatch`, on the ablation list |

---
## Repository Structure

```
plami/
  agent/        prompt composer and the agent runners (Claude Code, Codex, Gemini, Qwen, policy only)
  tools/        the tools the agent calls, and the toolset table
  mcp_server/   the tool server
  sim/          simulator servers for RoboCasa365 and RoboVoLo, robot and benchmark tables
  policy/       policy servers and client
  stats/        run registry and result tables
scripts/
  setup/        installation scripts
  slurm/        launchers
docs/           setup, RoboVoLo setup, evaluation protocol
```

---
## Benchmark Results

Success rate (%) of the frozen policy alone and of the same policy within PLAMI.

<details open>
<summary><b>Main results</b></summary>
<br>

| Benchmark | Policy | Agent | Policy alone | PLAMI |
|:--|:--|:--|:-:|:-:|
| RoboCasa365 | Xiaomi-Robotics-1 | Claude Opus 5.5 | 53.8 | **71.4** |
| RoboVoLo | π<sub>0.5</sub> | Claude Opus 4.6 | 12.6 | **55.6** |
| Real UR5 robot | π<sub>0.5</sub>, fine-tuned | Claude Opus 5.5 | 12.0 | **94.0** |

<sub>RoboCasa365: 50 target tasks. RoboVoLo: four suites, policy-alone result as reported by the benchmark authors. Real UR5 robot: five tasks.</sub>

</details>

<details>
<summary><b>Other policies</b></summary>
<br>

| Policy | Policy alone | PLAMI |
|:--|:-:|:-:|
| Xiaomi-Robotics-1 | 41.3 | **80.0** |
| RLDX-1 | 24.0 | **66.7** |
| GR00T N1.5 | 8.7 | **67.3** |
| π<sub>0.5</sub> | 6.7 | **76.0** |

<sub>15 RoboCasa365 tasks. Agent: Claude Opus 5.5.</sub>

</details>

<details>
<summary><b>Other agent models</b></summary>
<br>

| Agent | PLAMI | Cost per episode ($) |
|:--|:-:|:-:|
| Claude Opus 5.5 | 80.0 | 2.16 |
| Claude Fable 5.2 | 86.7 | 1.81 |
| Claude Opus 4.6 | 58.7 | 13.46 |
| GPT-6.2 Astra | 79.3 | 1.24 |
| Qwen3.8-27B | 52.7 | – |

<sub>15 RoboCasa365 tasks. Policy: Xiaomi-Robotics-1. Cost is the agent inference cost at API prices as of November 2026; Qwen3.8-27B runs locally.</sub>

</details>

---
## License
This repository is released under the
[Creative Commons Attribution-NonCommercial 4.0 International License](LICENSE) (CC BY-NC 4.0),
i.e. for **research and non-commercial use only**.

This repository builds on existing simulators, benchmarks and policies, which are not redistributed here: the setup scripts download them from their own sources, under their own licenses.

---
## Citation

If you find PLAMI useful for your research, please cite our paper:

```bibtex
@article{pieri2026plami,
  title   = {PLAMI: Efficient Robot Agents for Long-Horizon Manipulation},
  author  = {Pieri, Sara and Pacaud, Paul and Sivic, Josef and Chen, Shizhe and Schmid, Cordelia},
  journal = {arXiv preprint arXiv:2612.19034},
  year    = {2026}
}
```
