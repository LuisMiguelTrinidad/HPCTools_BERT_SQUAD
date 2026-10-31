#!/bin/bash
#SBATCH -J bert-dist-fabric
#SBATCH -p a100
#SBATCH --gres=gpu:a100:2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o slurm-fabric-%j.out

set -euo pipefail

# 1. Configuración de rutas y entorno
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
if [ -f "${SCRIPT_DIR}/d3_ddp_fabric.py" ]; then
  ROOT="$SCRIPT_DIR"
else
  ROOT="${SLURM_SUBMIT_DIR}"
fi
VENV_ACTIVATE="${STORE}/mypython/bin/activate"

if [ -f "$VENV_ACTIVATE" ]; then
  set +u; source "$VENV_ACTIVATE"; set -u
else
  echo "ERROR: No existe el script de activación en: $VENV_ACTIVATE" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

# 2. Hiperparámetros fijos
NGPUS=2
NW=16
BS=128

OUT="${ROOT}/results/a100_fabric_2gpus"
mkdir -p "$OUT" && cd "$OUT"
echo "Config: GPU=a100 | NGPUS=$NGPUS | NW=$NW | BS=$BS"

# 3. Helper de ejecución local con torchrun
run_fabric() {
  local script="$1"
  local log_name="$2"

  env -u SLURM_JOB_ID -u SLURM_PROCID -u SLURM_LOCALID -u SLURM_NTASKS -u SLURM_NODEID \
    torchrun --standalone --nproc-per-node="$NGPUS" \
    "${ROOT}/${script}" --num_workers "$NW" --batch_size "$BS" \
    2>&1 | tee "${OUT}/${log_name}_nw${NW}_bs${BS}.log"
}

export OMP_NUM_THREADS=2

# --- Experimentos ---

# 1. Lightning Fabric con DDP (2 GPUs)
run_fabric d3_ddp_fabric.py "d3_fabric_ddp_ws2"

# 2. Lightning Fabric con FSDP - ZeRO-2 (SHARD_GRAD_OP) (2 GPUs)
export FSDP_STRATEGY="SHARD_GRAD_OP"
run_fabric d4_fsdp_fabric.py "d4_fabric_fsdp_shard_grad_op_ws2"

# 3. Lightning Fabric con FSDP - ZeRO-3 (FULL_SHARD) (2 GPUs)
export FSDP_STRATEGY="FULL_SHARD"
run_fabric d4_fsdp_fabric.py "d4_fabric_fsdp_full_shard_ws2"
