#!/bin/bash
# Run a command inside one of the environments: venv.sh [-e sim|policy|rldx|gr00t|pi05rc] <command...>   (default: sim)
source "$(dirname "$0")/env.sh"
# Model files and the transformers module cache stay in the work folder, whatever HF_HOME the login shell sets.
export HF_HOME="$ROOT/hf"
E=sim
[ "${1:-}" = -e ] && {
  E=$2
  shift 2
}
case $E in
  sim)
    [ "${PLAMI_VENV_HOST:-0}" = 1 ] && {
      unset PYTHONPATH
      source "$ROOT/venv/bin/activate"
      cd "$ROOT/plami"
      exec "$@"
    }
    SIF=$BASE_SIF
    [ -f "$ROOT/plami_gl.sif.ok" ] && SIF=$ROOT/plami_gl.sif
    SIF=${PLAMI_SIF:-$SIF}
    ASSETS=$ROOT/src/robocasa/robocasa/models/assets
    [ -f "$ROOT/assets_robocasa.sqsh.ok" ] && BIND="$BIND -B $ROOT/assets_robocasa.sqsh:$ASSETS:image-src=/"
    exec singularity exec $BIND "$SIF" bash -c \
      'unset PYTHONPATH; source '"$ROOT"'/venv/bin/activate; cd '"$ROOT"'/plami; exec "$@"' bash "$@"
    ;;
  policy)
    exec singularity exec $BIND $ROOT/plami_gl.sif bash -c \
      'unset PYTHONPATH; source '"$ROOT"'/venv_policy/bin/activate; cd '"$ROOT"'/plami; exec "$@"' bash "$@"
    ;;
  rldx | gr00t)
    exec singularity exec $BIND $ROOT/plami_gl.sif bash -c \
      'unset PYTHONPATH; source '"$ROOT"'/venv_'"$E"'/bin/activate; export HF_HOME='"$ROOT"'/hf; cd '"$ROOT"'/plami; exec "$@"' bash \
      "$@"
    ;;
  pi05rc)
    : "${JAX_SIF:?set JAX_SIF in env.sh: a container image with JAX for your GPU}"

    # MIOpen cache: used on AMD GPUs only, ignored elsewhere.
    MIOPEN=/tmp/$USER-miopen-${SLURM_JOB_ID:-local}
    mkdir -p $MIOPEN
    exec singularity exec $BIND "$JAX_SIF" bash -c 'unset PYTHONPATH; source '"$ROOT"'/venv_openpi/bin/activate
      export PYTHONPATH='"$ROOT"'/src/rc_openpi/src:'"$ROOT"'/src/rc_openpi/packages/openpi-client/src HF_HOME='"$ROOT"'/hf OPENPI_DATA_HOME='"$ROOT"'/tmp/openpi_data \
        MIOPEN_USER_DB_PATH='"$MIOPEN"' MIOPEN_CUSTOM_CACHE_DIR='"$MIOPEN"' XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 JAX_COMPILATION_CACHE_DIR='"$ROOT"'/tmp/jax_cache
      cd '"$ROOT"'/plami; exec "$@"' bash "$@"
    ;;
  *)
    echo "unknown environment $E"
    exit 2
    ;;
esac
