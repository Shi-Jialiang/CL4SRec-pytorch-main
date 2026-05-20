#!/usr/bin/env bash

# Run CL4SRec with bundle/component fusion plus bundle-vs-component CL.
# contrast:
#   aug        original CL4SRec augmented-view contrast
#   bundle     augmented sequence vs bundle vector
#   aug_bundle both losses

/home/kazu/miniconda3/envs/hhcbr/bin/python main.py \
  --dataset foodcom \
  --model CL4SRec \
  --gpu_id 0 \
  --batch_size 256 \
  --lr 0.001 \
  --max_epoch 500 \
  --patience 40 \
  --test_epoch 1 \
  --loss_type BCE \
  --aug_type mcr \
  --cl_embs concat \
  --contrast aug_bundle \
  --init_item_with_bundle 0 \
  --init_item_from_components 0 \
  --use_component_fusion 1 \
  --bundle_cl_mode item \
  --bundle_cl_target bundle \
  --bundle_item_path /home/kazu/DuoRec-master/dataset/Foodcom/bundle-item.txt \
  --w_clloss 0.1 \
  --w_bundle_clloss 0.001 \
  --temp 1 \
  --mask_p 0.5 \
  --crop_p 0.6 \
  --reorder_p 0.2 \
  --bundle_embedding_path /home/kazu/RecBole-master/saved/Foodcom_item_SASRec_bundle_embeddings/bundle_embedding.npy \
  --bundle_id_map_path /home/kazu/RecBole-master/saved/Foodcom_item_SASRec_bundle_embeddings/bundle_id_map.csv

# Allrecipes paths:
#   --dataset allrecipes \
#   --bundle_embedding_path /home/kazu/RecBole-master/saved/Allrecipes_item_SASRec_bundle_embeddings/bundle_embedding.npy \
#   --bundle_id_map_path /home/kazu/RecBole-master/saved/Allrecipes_item_SASRec_bundle_embeddings/bundle_id_map.csv
