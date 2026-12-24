#!/usr/bin/env bash
# Usage: bash run_orfd_ablation.sh A|B|C|D|E|H1|H2|all [gpu_id] [seed]
# The existing "all" preset runs A-E only.
# Optional RGB_CKPT: the same ORFD binary RGB checkpoint for every experiment.
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-}" in
    [A-E]|H1|H2) experiments=("$1") ;;
    all) experiments=(A B C D E) ;;
    *) echo "Usage: bash run_orfd_ablation.sh A|B|C|D|E|H1|H2|all [gpu_id] [seed]" >&2; exit 2 ;;
esac

seed=${3:-1}
common=(
    --dataset segorfd --data_root ./segorfd
    --model deeplabv3plus_dual_mobilenet --input_channels 4 --output_stride 16
    --total_itrs 13120 --val_interval 164 --batch_size 8 --val_batch_size 4
    --gpu_id "${2:-0}" --random_seed "$seed"
)
if [[ -n "${RGB_CKPT:-}" ]]; then
    common+=(--init_rgb_ckpt "$RGB_CKPT")
fi

for experiment in "${experiments[@]}"; do
    name="orfd_ablation_${experiment}${RGB_CKPT:+_rgbinit}_seed${seed}"
    if [[ "$experiment" == A ]]; then
        fusion=(--fusion_type add)
    else
        fusion=(--fusion_type se_reliable_add --reliability_variant "ablation_${experiment,,}" --se_reduction 16)
    fi
    echo "Training $name with ${fusion[*]}"
    python main.py "${common[@]}" "${fusion[@]}" --ckpt_name "$name" --results_dir "./results/$name"
done
