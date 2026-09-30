#!/bin/bash
#SBATCH -J bert-baseline
#SBATCH -p a100                 # TODO: ajustar particion/QoS/gres a FT3
#SBATCH --gres=gpu:a100:2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=64      # -> num_workers = 32
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o slurm-%j.out

set -u
ROOT=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

BS0=${1:-16}
if [ -n "${2:-}" ]; then
	[ -f "$2/bin/activate" ] || { echo "ERROR: no existe $2/bin/activate"; exit 1; }
	set +u; source "$2/bin/activate"; set -u 
fi
NW=$(( ${SLURM_CPUS_PER_TASK:-$(nproc)} / 2 ))
GPU=$(python -c "import torch; print(torch.cuda.get_device_name().replace(' ', '_'))")
OUT="$ROOT/results/$GPU"
[ -n "$GPU" ] || { echo "ERROR: no se pudo detectar la GPU"; exit 1; }
rm -rf "$OUT"
mkdir -p "$OUT" && cd "$OUT"
echo "GPU=$GPU  NW=$NW  BS0=$BS0"

run() {
	python "$ROOT/$1" --num_workers "$2" --batch_size "$3" 2>&1 | tee "$OUT/${1%.py}_nw$2_bs$3.log"
	return ${PIPESTATUS[0]}
}

run a0_naive.py   0     "$BS0"
run a1_in-pip.py  "$NW" "$BS0"
run a2-bf16.py    "$NW" "$BS0"

BEST=$BS0
BS=$((BS0 * 2))
while [ "$BS" -le 512 ] && run a3-bs.py "$NW" "$BS"; do
	BEST=$BS
	BS=$((BS * 2))
done
echo "Mayor batch size que cabe: $BEST"

run a4-compile.py "$NW" "$BEST"

python "$ROOT/summarize.py"
