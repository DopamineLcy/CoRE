# CoRE

Code for reviewing the manuscript *Learning from Radiological Concept Records Improves Zero-Shot Grounding and Classification of Chest X-Ray Findings*.

## Environment

The code was checked with Python 3.10, PyTorch 2.7.0 and CUDA 12.8. To create an environment:

```bash
conda create -n core python=3.10 -y
conda activate core
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install packaging ninja wheel
pip install flash-attn==2.8.2 --no-build-isolation
pip install -r requirements.txt
```

## External models

```bash
huggingface-cli download microsoft/rad-dino-maira-2 --local-dir external/rad-dino-maira-2
```
```bash
huggingface-cli download microsoft/BiomedVLP-CXR-BERT-specialized --local-dir external/BiomedVLP-CXR-BERT-specialized
```

Training additionally loads `cross-encoder/nli-deberta-v3-small` from Hugging Face
for hard negative mining. Evaluation does not load this model.

Place [CoRE weights](https://drive.google.com/file/d/1jqFq6ygn6DmVGiH-3sVxCS24DJ0_JHoa/view?usp=sharing) at `trained_models/core.pth` for direct inference.

## Prepare training data

Obtain [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.1.0/), its
corresponding [MIMIC-CXR reports](https://physionet.org/content/mimic-cxr/2.1.0/),
and the [MS-CXR alignment metadata](https://physionet.org/content/ms-cxr/1.1.0/)
under their original access conditions. Arrange them as follows:

```text
data/raw_dataset/MIMIC-CXR-JPG/
  files/p10/...
  reports/p10/p10000032/s50414267.txt
  mimic-cxr-2.0.0-metadata.csv.gz
  mimic-cxr-2.0.0-split.csv.gz
data/MS-CXR/MS_CXR_Local_Alignment_v1.1.0.csv
```

The CSV preparation retains all views and the official train/validation/test
split, excluding subjects overlapping MS-CXR.

```bash
python data_preparation/training/create_mimic_core_training.py
```

Concept records are extracted with
[Llama-3.3-70B-Instruct-AWQ](https://huggingface.co/kosbu/Llama-3.3-70B-Instruct-AWQ).
Serve it with an OpenAI-compatible LLM server (for example,
`vllm serve kosbu/Llama-3.3-70B-Instruct-AWQ`), then extract the concept records
using the provided prompt. Adjust `--base-url` and `--model` to match your server:

```bash
python data_preparation/training/extract_entities.py \
  --input-dir data/raw_dataset/MIMIC-CXR-JPG/reports \
  --output-dir data/core_training/reports_extract_concepts \
  --base-url http://localhost:8000/v1 \
  --model kosbu/Llama-3.3-70B-Instruct-AWQ \
  --workers 16 --skip-existing
python data_preparation/training/build_expression_stats.py
```

## Start training

```bash
bash train.sh
```

## Classification on CheXpert

Place the CheXpert test images and `test_labels.csv` under `data/CheXpert/`.
Image paths in the CSV are relative to this directory.

Run classification and metric computation:
```bash
python evaluation/evaluate_cls_chexpert.py
python evaluation/compute_metrics.py --output-dir results --classification-only
```

## Grounding on MS-CXR

Obtain [MS-CXR v1.1.0](https://physionet.org/content/ms-cxr/1.1.0/) and the
corresponding MIMIC-CXR-JPG images under their original access conditions.
Download the [MedRPG test split released by Chen et al.](https://github.com/eraserNut/MedRPG/blob/master/data/MS_CXR/MS_CXR_test.pth)
and save it as `data/MS-CXR/MS_CXR_test.pth`. It specifies the 167 image/text
pairs in evaluation order. Bounding boxes come from the MS-CXR v1.1.0 CSV.

```text
data/MS-CXR/MS_CXR_Local_Alignment_v1.1.0.csv
data/MS-CXR/MS_CXR_test.pth
data/raw_dataset/MIMIC-CXR-JPG/files/p10/...
```

Run grounding and metric computation:

```bash
bash evaluate.sh
```

## Acknowledgements

Some code is borrowed from the amazing projects: [RadZero](https://github.com/deepnoid-ai/RadZero) and
[CARZero](https://github.com/laihaoran/CARZero/).
