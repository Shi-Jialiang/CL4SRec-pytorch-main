#!/usr/bin/env bash
set -euo pipefail

PYTHON=/home/kazu/miniconda3/envs/hhcbr/bin/python
BUNDLE_ITEM=/home/kazu/DuoRec-master/dataset/Foodcom/bundle-item.txt

COMMON_ARGS=(
  --dataset foodcom
  --model CL4SRec
  --gpu_id 0
  --batch_size 256
  --lr 0.001
  --max_epoch 500
  --patience 40
  --test_epoch 1
  --loss_type BCE
  --aug_type mcr
  --cl_embs concat
  --w_clloss 0.1
  --temp 1
  --mask_p 0.5
  --crop_p 0.6
  --reorder_p 0.2
  --bundle_item_path "$BUNDLE_ITEM"
)

run_exp() {
  local name=$1
  shift
  echo "========== ${name} =========="
  "$PYTHON" main.py "${COMMON_ARGS[@]}" --filename "$name" "$@"
}

# Baseline: original CL4SRec augmented-view contrast.
run_exp "sweep_original_aug" \
  --contrast aug \
  --use_component_fusion 0 \
  --init_item_with_bundle 0 \
  --init_item_from_components 0 \
  --bundle_cl_mode sequence \
  --w_bundle_clloss 0.0

# Post contrast: SASRec final sequence representation vs component mean view.
# Sweep smaller weights first, because 0.01 improves top-5 but slightly hurts top-20.
for weight in 0.001 0.003 0.005 0.01 0.02; do
  safe_weight=${weight/./p}
  run_exp "sweep_post_contrast_w${safe_weight}" \
    --contrast aug_bundle \
    --use_component_fusion 0 \
    --init_item_with_bundle 0 \
    --init_item_from_components 0 \
    --bundle_cl_mode post \
    --bundle_cl_target component \
    --w_bundle_clloss "$weight"
done
