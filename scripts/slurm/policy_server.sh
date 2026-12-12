#!/bin/bash
: "${ROOT:?source scripts/slurm/env.sh first (the job scripts get it through PLAMI_ENV)}"
# Start the policy server for POLICY_NAME on GPU $1, logging to $2. Sets POLICY (host:port) and POLICY_PID.
GPU_VISIBLE_VAR=${GPU_VISIBLE_VAR:-CUDA_VISIBLE_DEVICES}
POLICY_PORT=${POLICY_PORT:-10086}
POLICY_NAME=${POLICY_NAME:-xr1}
case $POLICY_NAME in
  xr1)
    # FlashAttention 2 requires an NVIDIA Ampere or newer GPU, or a ROCm build.
    env "$GPU_VISIBLE_VAR=$1" $ROOT/plami/scripts/slurm/venv.sh -e policy python -u -m plami.policy.xr1_server \
      --model $ROOT/hf/xiaomi_rc365 --port $POLICY_PORT > $2 2>&1 &
    ;;
  rldx1)
    # FlashAttention 2 requires an NVIDIA Ampere or newer GPU (or a ROCm build); on older GPUs set RLDX_ATTN_IMPL=sdpa.
    env "$GPU_VISIBLE_VAR=$1" RLDX_ATTN_IMPL=${RLDX_ATTN_IMPL:-flash_attention_2} $ROOT/plami/scripts/slurm/venv.sh -e \
      rldx python -u -m plami.policy.rldx_server --model $ROOT/hf/rldx1_rc365 --port $POLICY_PORT > $2 2>&1 &
    ;;
  gr00t15)
    # FlashAttention 2 requires an NVIDIA Ampere or newer GPU, or a ROCm build.
    env "$GPU_VISIBLE_VAR=$1" $ROOT/plami/scripts/slurm/venv.sh -e gr00t python -u -m plami.policy.gr00t_server \
      --model $ROOT/hf/gr00t15_rc365 --port $POLICY_PORT > $2 2>&1 &
    ;;
  pi05_rc365)
    env "$GPU_VISIBLE_VAR=$1" $ROOT/plami/scripts/slurm/venv.sh -e pi05rc python -u -m plami.policy.pi05rc_server \
      --model $ROOT/hf/pi05rc_75000 --port $POLICY_PORT > $2 2>&1 &
    ;;
  pi05_droid)
    export PATH=$ROOT/bin:$PATH UV_CACHE_DIR=$ROOT/uv_cache UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
    cd $ROOT/openpi && env "$GPU_VISIBLE_VAR=$1" XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_FRACTION:-0.5} \
      OPENPI_DATA_HOME=$ROOT/openpi_cache uv run --no-sync scripts/serve_policy.py \
      --port=$POLICY_PORT policy:checkpoint --policy.config=pi05_droid_jointpos \
      --policy.dir=$ROOT/checkpoints/pi05_droid_jointpos > $2 2>&1 &
    cd - > /dev/null
    ;;
  *)
    echo "no policy server recipe for policy $POLICY_NAME (scripts/slurm/policy_server.sh)"
    POLICY=""
    return 2
    ;;
esac

# Wait until the server reports ready.
POLICY_PID=$!
READY="server ready"
[ "$POLICY_NAME" = pi05_droid ] && READY="server listening"
for i in $(seq 1 120); do
  grep -q "$READY" $2 2> /dev/null && break
  kill -0 $POLICY_PID 2> /dev/null || break
  sleep 5
done
if grep -q "$READY" $2; then
  echo "policy server up after $((i*5)) s on GPU $1 ($(grep -E 'model loaded|falling back' $2 | head -2 | tr '\n' ' '))"
  POLICY=localhost:$POLICY_PORT
else
  echo "policy server did not start:"
  tail -30 $2
  kill $POLICY_PID 2> /dev/null
  POLICY=""
fi
