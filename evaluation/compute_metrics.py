"""Compute MS-CXR grounding metrics from saved inference artifacts."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

try:
    from grounding_common import load_grounding_map, point_in_boxes
except ModuleNotFoundError:
    from evaluation.grounding_common import load_grounding_map, point_in_boxes


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.metrics import compute_cnr, compute_miou


BIOVIL_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def classification_metrics(score_path):
    with score_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    target_fields = [name for name in fieldnames if name.startswith("target::")]
    score_fields = [name for name in fieldnames if name.startswith("score::")]
    class_names = [name.removeprefix("target::") for name in target_fields]
    if not rows or [name.removeprefix("score::") for name in score_fields] != class_names:
        raise ValueError(f"Invalid classification score file: {score_path}")

    targets = np.asarray([[float(row[name]) for name in target_fields] for row in rows])
    scores = np.asarray([[float(row[name]) for name in score_fields] for row in rows])
    per_class = {}
    aucs = []
    for index, class_name in enumerate(class_names):
        if np.unique(targets[:, index]).size < 2:
            per_class[class_name] = None
            continue
        auc = float(roc_auc_score(targets[:, index], scores[:, index]))
        per_class[class_name] = auc
        aucs.append(auc)

    return {
        "records": len(rows),
        "classes": class_names,
        "per_class_auroc": per_class,
        "mean_auroc": float(np.mean(aucs)) if aucs else None,
        "source": str(score_path),
    }


def boxes_to_mask(boxes, shape, device):
    height, width = shape
    mask = torch.zeros((height, width), dtype=torch.bool, device=device)
    for box in boxes:
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = (float(value) for value in box)
        left = max(0, min(width, int(np.floor(min(x1, x2)))))
        top = max(0, min(height, int(np.floor(min(y1, y2)))))
        right = max(0, min(width, int(np.ceil(max(x1, x2)))))
        bottom = max(0, min(height, int(np.ceil(max(y1, y2)))))
        if right > left and bottom > top:
            mask[top:bottom, left:right] = True
    return mask


def heatmap_metrics(heatmap, boxes, thresholds=BIOVIL_THRESHOLDS):
    heatmap = heatmap.float()
    valid = torch.isfinite(heatmap)
    target = boxes_to_mask(boxes, heatmap.shape, heatmap.device)
    target_valid = target & valid
    background = ~target & valid
    if not target_valid.any() or not background.any():
        raise ValueError("Grounding sample must contain valid foreground and background pixels")

    heatmap_np = heatmap.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy().astype(np.float32)
    nan_np = ~valid.detach().cpu().numpy()
    signed_cnr = float(compute_cnr(target_np, heatmap_np, nan_np))
    miou_metrics = compute_miou(target_np, heatmap_np, nan_np, thresholds=thresholds)

    return {
        "cnr": abs(float(signed_cnr)),
        "signed_cnr": float(signed_cnr),
        "miou": miou_metrics["miou"],
        "iou_by_threshold": miou_metrics["iou_by_threshold"],
    }


def mean_or_none(values):
    finite = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def aggregate_grounding(records):
    metric_names = ("pointing_score", "cnr", "signed_cnr", "miou")
    micro = {name: mean_or_none(record[name] for record in records) for name in metric_names}
    micro["hits"] = int(sum(record["hit"] for record in records))
    micro["total"] = len(records)

    grouped = defaultdict(list)
    for record in records:
        grouped[record.get("class") or record["prompt"]].append(record)

    per_class = {}
    for class_name, class_records in sorted(grouped.items()):
        values = {name: mean_or_none(record[name] for record in class_records) for name in metric_names}
        values["hits"] = int(sum(record["hit"] for record in class_records))
        values["total"] = len(class_records)
        per_class[class_name] = values
    macro = {name: mean_or_none(values[name] for values in per_class.values()) for name in metric_names}
    return micro, macro, per_class


def grounding_metrics(inference_dir, dataset):
    sample_path = inference_dir / f"{dataset}_grounding_samples.jsonl"
    samples = read_jsonl(sample_path)
    if not samples:
        raise ValueError(f"No grounding samples found: {sample_path}")

    records = []
    for sample in samples:
        map_relpath = sample.get("similarity_map")
        if not map_relpath:
            raise ValueError(f"Grounding sample has no similarity_map: {sample}")
        heatmap = load_grounding_map(inference_dir / map_relpath)
        point = sample.get("predicted_point")
        boxes = sample.get("boxes", [])
        hit = point_in_boxes(point, boxes)
        spatial = heatmap_metrics(heatmap, boxes)
        records.append(
            {
                "image": sample.get("image"),
                "prompt": sample.get("prompt"),
                "class": sample.get("class"),
                "similarity_map": map_relpath,
                "hit": bool(hit),
                "pointing_score": float(hit),
                **spatial,
            }
        )

    micro, macro, per_class = aggregate_grounding(records)
    return {
        "records": len(records),
        "thresholds": list(BIOVIL_THRESHOLDS),
        "cnr_definition": "abs(mu_inside-mu_outside)/sqrt(var_inside+var_outside)",
        "miou_definition": "mean IoU after per-map min-max scaling to [-1,1] at listed thresholds",
        "mean_pointing_score": micro["pointing_score"],
        "micro_pointing_score": micro["pointing_score"],
        "mean_cnr": micro["cnr"],
        "micro_cnr": micro["cnr"],
        "mean_miou": micro["miou"],
        "micro_miou": micro["miou"],
        "micro": micro,
        "macro": macro,
        "per_class": per_class,
        "source": str(sample_path),
    }, records


def _format_metric(value):
    return "n/a" if value is None else f"{value:.4f}"






def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-dir", "--output-dir", dest="inference_dir", required=True)
    parser.add_argument("--results-dir")
    parser.add_argument("--classification-only", action="store_true", help="Compute CheXpert AUROC from saved scores.")
    args = parser.parse_args()
    inference_dir = resolve_path(args.inference_dir)
    results_dir = resolve_path(args.results_dir) if args.results_dir else inference_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.classification_only:
        metrics = classification_metrics(inference_dir / "chexpert_classification_scores.csv")
        write_json(results_dir / "chexpert_classification_metrics.json", metrics)
        lines = ["# CheXpert Classification Results", "", f"Images: {metrics['records']}", "", "| Finding | AUROC (%) |", "| --- | ---: |"]
        for name, value in metrics["per_class_auroc"].items():
            lines.append(f"| {name} | {value * 100:.2f} |" if value is not None else f"| {name} | n/a |")
        mean_auc = metrics["mean_auroc"]
        lines.append(f"| **Mean** | **{mean_auc * 100:.2f}** |" if mean_auc is not None else "| Mean | n/a |")
        report = "\n".join(lines) + "\n"
        (results_dir / "chexpert_classification_report.md").write_text(report, encoding="utf-8")
        print(report)
        return
    metrics, records = grounding_metrics(inference_dir, "ms_cxr")
    write_json(results_dir / "ms_cxr_grounding_metrics.json", metrics)
    write_jsonl(results_dir / "ms_cxr_grounding_sample_metrics.jsonl", records)
    write_json(results_dir / "metrics.json", {"inference_dir": str(inference_dir), "grounding": {"MS-CXR": metrics}})
    values = metrics["micro"]
    with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "aggregation", *values])
        writer.writeheader()
        writer.writerow({"dataset": "MS-CXR", "aggregation": "micro", **values})
    report = (
        "# MS-CXR Grounding Results\n\n"
        "| Aggregation | PG (%) | CNR | mIoU (%) | Hits | Pairs |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        f"| micro | {values['pointing_score'] * 100:.1f} | {values['cnr']:.2f} | "
        f"{values['miou'] * 100:.1f} | {values['hits']} | {values['total']} |\n\n"
        "CNR uses the absolute inside/outside contrast. mIoU averages IoU at thresholds "
        "0.1, 0.2, 0.3, 0.4, and 0.5 after per-map min-max scaling to [-1, 1].\n"
    )
    (results_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Computed metrics: {results_dir}")


if __name__ == "__main__":
    main()
