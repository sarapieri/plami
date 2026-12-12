# Setup

The launchers in `scripts/slurm/` are the ones used for the experiments. They assume a Slurm cluster with Singularity or Apptainer. All site-specific values live in one file, `scripts/slurm/env.sh`.

## 1. Site settings

```bash
git clone https://github.com/sarapieri/plami.git $ROOT/plami     # the scripts expect the repository at $ROOT/plami
cd $ROOT/plami
cp scripts/slurm/env.example.sh scripts/slurm/env.sh             # then fill in the values
```

`env.example.sh` documents each value. The container images must provide Python 3.12 and a PyTorch build matching the GPU, built for a CUDA version that the GPU driver of the compute nodes supports; the scripts create virtual environments on top of them.

## 2. RoboCasa365

```bash
scripts/slurm/sbatch.sh scripts/setup/build_container.sbatch     # image with headless OpenGL, built on the base image `BASE_SIF` of env.sh
scripts/setup/setup_robocasa.sh                                  # robosuite, robocasa and its assets (about 23 GB)
scripts/setup/setup_xr1.sh                                       # Xiaomi-Robotics-1 environment and checkpoint
```

If the site requires a module for unprivileged container builds, it must be loaded before submitting the first command. Optional policies: `setup_rldx.sh` (RLDX-1), `setup_gr00t.sh` (GR00T N1.5), `setup_pi05rc.sh` (pi0.5; requires `JAX_SIF`). Xiaomi-Robotics-1 and GR00T N1.5 use FlashAttention 2, which requires an NVIDIA GPU of the Ampere generation or newer, or an AMD GPU with ROCm; RLDX-1 also runs on older GPUs with `RLDX_ATTN_IMPL=sdpa`, much more slowly.

## 3. Agent

Each agent is configured in its own block of `env.sh`:

| Agent | Launchers | Set-up |
|---|---|---|
| Claude Code | `scripts/slurm/claude/` | Install the Claude Code CLI (`CLAUDE_BIN`), create a token with `claude setup-token` and save it in a file readable from the compute nodes; `CLAUDE_TOKEN` is the path of that file (`~/.claude/plami_token` in the template). |
| Codex | `scripts/slurm/codex/` | Unpack the Codex CLI package (`CODEX_PKG`) and log in once; `CODEX_AUTH_DIR` is the folder holding the login. |
| Gemini | `scripts/slurm/gemini/` | Install the Antigravity CLI and set the `AGY_*` values; `MODEL` and `MODEL_TAG` are required at submission. |
| Qwen | `scripts/slurm/qwen/` | An open-weight model served with vLLM, which `BASE_SIF` must provide; run `scripts/slurm/qwen/download_weights.sh` once, the jobs then run offline. |

The Qwen and Gemini runners support RoboCasa365 only.

During an episode the agent runs inside a container that sees only the tool server, its own guide and its screenshot folder. It cannot read the simulator code, the simulator state or the verdict. The launcher checks this before every episode and does not start the agent if the check fails.

## 4. Run

One episode:

```bash
TOOLSET=plami CFG=test TASK=OpenDrawer SEED=0 \
  scripts/slurm/sbatch.sh scripts/slurm/claude/episode.sbatch
```

A task list, `K` episodes at a time. Each line of a list is one episode, `Task seed`, so the list fixes the seeds (`target50.txt`: 50 tasks with seeds 0 to 9):

```bash
LIST=plami/sim/robocasa/tasks/target50.txt TOOLSET=plami CFG=test K=4 \
  scripts/slurm/sbatch.sh scripts/slurm/claude/batch.sbatch
```

- `TOOLSET` selects the agent configuration; the configurations, task lists, seeds and budgets are in [protocol.md](protocol.md).
- `CFG` is a free label that becomes part of the run folder name. A label is tied to one committed state of the code: the run registry refuses to start from a working tree with uncommitted changes.
- The policy server starts inside the job when the toolset uses the policy.
- `POLICY_NAME` selects the policy (`xr1` by default; `rldx1`, `gr00t15`, `pi05_rc365`).

Without Slurm, `scripts/run_episode_local.sh` runs one RoboCasa365 episode on a single machine. It does not sandbox the agent; see the header of the script.

## 5. RoboVoLo

RoboVoLo runs on Isaac Sim and requires NVIDIA GPUs. Its setup, including five fixes to the benchmark release, is described in [robovolo.md](robovolo.md). Runs use the Claude and policy-only launchers with `BENCH=robovolo`. RoboVoLo requires its own work folder (`ROOT`): its tool environment is built differently from the RoboCasa365 one.
