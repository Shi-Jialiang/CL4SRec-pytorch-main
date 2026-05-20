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
  --temp 1
  --mask_p 0.5
  --crop_p 0.6
  --reorder_p 0.2
  --use_component_fusion 0
  --init_item_with_bundle 0
  --init_item_from_components 0
  --bundle_cl_mode cross_view
  --bundle_cl_target component
  --bundle_item_path "$BUNDLE_ITEM"
  --cross_view_alpha 0.1
  --w_bundle_clloss 0.005
)

run_exp() {
  local name=$1
  shift
  echo "========== ${name} =========="
  "$PYTHON" main.py "${COMMON_ARGS[@]}" --filename "$name" "$@"
}

# B: recommendation + bundle/component sequence-view contrast.
# No original crop/mask/reorder contrastive loss.
run_exp "cross_view_no_aug" \
  --contrast bundle \
  --w_clloss 0.0

# C: recommendation + original CL4SRec aug contrast + bundle/component sequence-view contrast.
run_exp "cross_view_with_aug" \
  --contrast aug_bundle \
  --w_clloss 0.1
