#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  python main_pretrain.py --help
  exit 0
fi

torchrun --nproc_per_node="3" --master_port="12346" main_pretrain.py \
  --model CoREModel \
  --num_workers "10" \
  --batch_size "64" \
  --epochs "10" \
  --save_freq 1 \
  --init_logit_bias -10 \
  --data_path "data/raw_dataset/MIMIC-CXR-JPG/files" \
  --report_root "data/core_training/reports_extract_concepts" \
  --metadata_csv "data/core_training/mimic_core_training.csv" \
  --concepts_path "data/core_training/concepts.json" \
  --yes_expressions_dir "data/core_training/yes_expressions" \
  --no_expressions_dir "data/core_training/no_expressions" \
  --vision_model_path "external/rad-dino-maira-2" \
  --text_model_path "external/BiomedVLP-CXR-BERT-specialized" \
  --nli_model_path "cross-encoder/nli-deberta-v3-small" \
  --is_augmentation \
  --warmup_iterations 2000 \
  --use_vision_cls_token \
  --special_class_sampling_prob 0.2 \
  --proj_dim 768 \
  --num_hidden_layers 2 \
  --aug_degrees 20 \
  --aug_shear 0 \
  --aug_scale 0.8 1.0 \
  --all_view \
  --use_counterfactual \
  --hard_negative_mining \
  --note "core" \
  --script "train.sh" \
  --global_suppression_mode "core" \
  --spatial_loss_weight "0.2" \
  --spatial_positive_loss_weight "1.0" \
  --spatial_absence_loss_weight "1.0" \
  --spatial_pool_temperature "0.07" \
  --spatial_loss_warmup_iterations "2000" \
  --spatial_score_source "patch" \
  --spatial_patch_pool "smoothmax" \
  --spatial_negative_policy "core_absence" \
  "$@"
