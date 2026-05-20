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
  --w_bundle_clloss 0.01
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

# 1. Original CL4SRec: recommendation loss + original aug-vs-aug CL.
run_exp "original_aug" \
  --contrast aug \
  --use_component_fusion 0 \
  --init_item_with_bundle 0 \
  --init_item_from_components 0 \
  --bundle_cl_mode sequence

# 2. Input fusion: bundle embedding + mean(component/item embedding) enters SASRec.
#    Contrastive learning is still the original aug-vs-aug CL.
run_exp "input_fusion" \
  --contrast aug \
  --use_component_fusion 1 \
  --init_item_with_bundle 0 \
  --init_item_from_components 0 \
  --bundle_cl_mode sequence

# 3. Post contrast: SASRec final sequence representation vs target component mean.
#    No component fusion in the input, so the two views stay cleaner.
run_exp "post_contrast" \
  --contrast aug_bundle \
  --use_component_fusion 0 \
  --init_item_with_bundle 0 \
  --init_item_from_components 0 \
  --bundle_cl_mode post \
  --bundle_cl_target component
