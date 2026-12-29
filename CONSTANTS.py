"""Portable defaults for the review repository."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
VISION_MODEL_PATH = REPO_ROOT / "external/rad-dino-maira-2"
TEXT_MODEL_PATH = REPO_ROOT / "external/BiomedVLP-CXR-BERT-specialized"
CORE_CHECKPOINT = REPO_ROOT / "trained_models/core.pth"
MS_CXR_CSV = REPO_ROOT / "data/MS-CXR/MS_CXR_Local_Alignment_v1.1.0.csv"
MS_CXR_TEST_PTH = MS_CXR_CSV.parent / "MS_CXR_test.pth"
MS_CXR_MIMIC_IMAGE_ROOT = REPO_ROOT / "data/raw_dataset/MIMIC-CXR-JPG/files"
CHEXPERT_ROOT = REPO_ROOT / "data/CheXpert"
CHEXPERT_TEST_CSV = CHEXPERT_ROOT / "test_labels.csv"
