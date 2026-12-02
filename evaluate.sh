#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python evaluation/evaluate_gr_ms_cxr.py
python evaluation/compute_metrics.py --output-dir results
python evaluation/evaluate_cls_chexpert.py
python evaluation/compute_metrics.py --output-dir results --classification-only
