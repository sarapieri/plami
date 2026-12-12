#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --gpus-per-node=1 --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=plami_build_gl
# Build plami_gl.sif: the base image BASE_SIF with headless OpenGL added (plami_gl.def).
set -euo pipefail
source "${PLAMI_ENV:?submit with scripts/slurm/sbatch.sh, which sets this to the site file}"
export SINGULARITY_CACHEDIR=$ROOT/tmp/sing_cache SINGULARITY_TMPDIR=$ROOT/tmp/sing_tmp TMPDIR=$ROOT/tmp
mkdir -p $SINGULARITY_CACHEDIR $SINGULARITY_TMPDIR
cd $ROOT
sed "s#__BASE_SIF__#$BASE_SIF#" plami/scripts/setup/plami_gl.def > $ROOT/tmp/plami_gl.def
singularity build --force plami_gl.sif $ROOT/tmp/plami_gl.def
ls -la plami_gl.sif
singularity exec plami_gl.sif bash -c \
  'ls /usr/lib/x86_64-linux-gnu | grep -i -E "libEGL|OSMesa|libgbm" | head; python -c "import torch; print(\"torch\", torch.__version__)"'
touch plami_gl.sif.ok
echo "== BUILD_DONE $(date)"
