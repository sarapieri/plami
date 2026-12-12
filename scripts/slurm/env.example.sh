# Site settings. Copy to env.sh (same folder) and fill in; env.sh is not tracked.

ROOT="/path/to/workdir"              # holds this repository (as $ROOT/plami), environments, checkpoints, runs/ and logs/
ACCOUNT="<slurm account>"
PARTITION="<slurm gpu partition>"    # used unless --partition is given on the command line
BIND="-B /path/to/workdir"           # container options: binds for the paths above, plus --nv (NVIDIA) or --rocm (AMD) if your site needs it

# Container images. The scripts install into virtual environments on top of these images
# and keep the image's own PyTorch / JAX build, so pick images built for your GPU vendor.
BASE_SIF=/path/to/pytorch.sif        # Python 3.12 with PyTorch (and vLLM for the Qwen agent)
JAX_SIF=/path/to/jax.sif             # Python 3.12 with JAX, for the pi0.5 RoboCasa365 policy only

# GPU selection: the variable your GPU runtime reads.
GPU_VISIBLE_VAR=CUDA_VISIBLE_DEVICES # NVIDIA; use HIP_VISIBLE_DEVICES on AMD (ROCm)

# MuJoCo rendering backend for RoboCasa365: osmesa (software, default) or egl (GPU).
# MUJOCO_GL=osmesa

# Claude Code (the agent runs through its CLI)
CLAUDE_BIN=~/.local/bin/claude
CLAUDE_TOKEN=~/.claude/plami_token   # file holding a token from `claude setup-token`
CLAUDE_CREDENTIALS=~/.claude/.credentials.json

# RoboVoLo (Isaac Sim, NVIDIA GPUs only)
# ISAAC_SIF=/path/to/isaac-lab.sif
# ROBOLAB_DIR=$ROOT/RoboLab
# PLAMI_VENV_HOST=1                   # the tool environment runs on the host (it starts the Isaac container itself)
# BOX_EXTRA_BIND="-B $ROOT/tools:$ROOT/tools:ro"   # lets the agent sandbox see the Python of the tool environment

# Codex agent (optional)
# CODEX_PKG=$ROOT/tools/codex/0.171.0/package   # unpacked Codex CLI package
# CODEX_AUTH_DIR=~/.codex                       # folder holding the Codex login

# Gemini agent through the Antigravity CLI (optional)
# AGY_BIN=$ROOT/tools/agy/1.5.18/bin/agy        # Antigravity CLI binary
# AGY_AUTH=login                                # login (account sign-in) or key (a Gemini API key)
# AGY_LOGIN_DIR=~/agy_login                     # HOME used for the interactive sign-in (AGY_AUTH=login)
# GEMINI_KEY=~/.gemini/plami_key                # file holding the API key (AGY_AUTH=key)
