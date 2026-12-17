export ROOT="$SCRATCH/vla_vs_wam/abc_130k"
export PATH="$ROOT/tools/ffmpeg/binaries:$SCRATCH/vla_vs_wam/abc/.venv/bin:$PATH"
export HF_HOME="${HF_HOME:-$WORK/.cache}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$(dirname "${BASH_SOURCE[0]}")/.."
