#!/usr/bin/env bash
# AutoDL: bash run_orfd_lr001.sh 0 H1    /    bash run_orfd_lr001.sh 1 H2
set -euo pipefail
cd "$(dirname "$0")"

if (( $# < 2 )) || [[ ! "${*:2}" =~ ^([A-E]|H[12])([[:space:]]([A-E]|H[12]))*$ ]]; then
    echo "Usage: bash run_orfd_lr001.sh GPU_ID EXPERIMENT [EXPERIMENT ...]  (A-E, H1, H2)" >&2
    exit 2
fi

gpu=$1
shift
lr=0.001
common=(
    --dataset segorfd --data_root ./segorfd
    --model deeplabv3plus_dual_mobilenet --input_channels 4 --output_stride 16
    --init_rgb_ckpt "${RGB_CKPT:-./checkpoints/best_orfd_city_rgb.pth}"
    --lr "$lr" --total_itrs 13120 --val_interval 164 --batch_size 8 --val_batch_size 4
    --gpu_id "$gpu" --random_seed 1
)
for experiment in "$@"; do
    name="orfd_ablation_${experiment}_rgbinit_seed1_lr${lr}"
    if [[ "$experiment" == A ]]; then
        fusion=(--fusion_type add)
    else
        fusion=(--fusion_type se_reliable_add --reliability_variant "ablation_${experiment,,}" --se_reduction 16)
    fi
    echo "Training $name on GPU $gpu with ${fusion[*]}"
    python main.py "${common[@]}" "${fusion[@]}" --ckpt_name "$name" --results_dir "./results/$name"
done
