#!/bin/bash
#SBATCH -J bert-dist-native
#SBATCH -p a100
#SBATCH --gres=gpu:a100:2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o slurm-native-%j.out

set -euo pipefail

# 1. Configuración de rutas y entorno
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
if [ -f "${SCRIPT_DIR}/d1_ddp_native.py" ]; then
  ROOT="$SCRIPT_DIR"
else
  ROOT="${SLURM_SUBMIT_DIR}"
fi
VENV_ACTIVATE="${STORE}/mypython/bin/activate"

if [ -f "$VENV_ACTIVATE" ]; then
  # Se deshabilita set -u temporalmente; activate usa variables no inicializadas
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

OUT="${ROOT}/results/a100_native_2gpus"
mkdir -p "$OUT" && cd "$OUT"
echo "Config: GPU=a100 | NGPUS=$NGPUS | NW=$NW | BS=$BS"

# 3. Helper de ejecución
run_torchrun() {
  local script="$1"
  local log_name="$2"

  torchrun --standalone --nproc-per-node="$NGPUS" \
    "${ROOT}/${script}" --num_workers "$NW" --batch_size "$BS" \
    2>&1 | tee "${OUT}/${log_name}_nw${NW}_bs${BS}.log"
}

export OMP_NUM_THREADS=2

# --- Experimentos ---

# 1. DDP Nativo (2 GPUs)
run_torchrun d1_ddp_native.py "d1_ddp_ws2"

#2. FSDP Nativo - ZeRO-2 (SHARD_GRAD_OP) (2 GPUs)
export FSDP_STRATEGY="SHARD_GRAD_OP"
run_torchrun d2_fsdp_native.py "d2_fsdp_shard_grad_op_ws2"

#3. FSDP Nativo - ZeRO-3 (FULL_SHARD) (2 GPUs)
export FSDP_STRATEGY="FULL_SHARD"
run_torchrun d2_fsdp_native.py "d2_fsdp_full_shard_ws2"
