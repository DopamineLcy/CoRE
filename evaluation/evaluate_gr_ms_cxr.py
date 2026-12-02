from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from common import autocast_context, base_parser, ensure_output_dir, load_model_and_processors, repo_path, require_path, tokenize, write_json, write_jsonl
from grounding_common import compute_shift_tta_similarity_scores, get_interpolated_map, max_point, save_grounding_map, save_grounding_overlay
from CONSTANTS import MS_CXR_CSV, MS_CXR_MIMIC_IMAGE_ROOT, MS_CXR_TEST_PTH


def parse_args():
    parser = base_parser("Zero-shot grounding on MS-CXR.")
    parser.add_argument("--csv", default=str(MS_CXR_CSV))
    parser.add_argument("--test-pth", default=str(MS_CXR_TEST_PTH))
    parser.add_argument("--mimic-image-root", default=str(MS_CXR_MIMIC_IMAGE_ROOT))
    parser.add_argument("--tta-shift-patches", type=int, default=0)
    return parser.parse_args()


def bbox_from_csv_dims(box, orig_size, csv_size):
    orig_w, orig_h = orig_size
    csv_w, csv_h = csv_size
    scale_x = orig_w / csv_w
    scale_y = orig_h / csv_h
    x1, y1, x2, y2 = box
    return [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]


def relative_mimic_path(path):
    return str(path).replace("files/", "", 1)


def main():
    args = parse_args()
    if args.tta_shift_patches < 0:
        raise ValueError("--tta-shift-patches must be non-negative")
    csv_path = require_path(args.csv, "MS-CXR CSV")
    test_pth = require_path(args.test_pth, "MedRPG test split")
    mimic_root = require_path(args.mimic_image_root, "MIMIC-CXR-JPG files directory")
    out_dir = ensure_output_dir(args.output_dir)
    model, image_processor, tokenizer, device = load_model_and_processors(args)

    annotations = pd.read_csv(csv_path).groupby(["dicom_id", "label_text"])
    split = torch.load(test_pth, map_location="cpu", weights_only=True)

    samples = []
    overlay_dir = out_dir / "grounding_ms_cxr_overlays"
    map_dir = out_dir / "grounding_ms_cxr_similarity_maps"
    with torch.no_grad():
        for _, _, _, path, _, _, _, prompt in tqdm(split):
            matches = annotations.get_group((Path(path).stem, prompt))
            row = matches.iloc[0]
            image_path = mimic_root / relative_mimic_path(row.path)
            if not image_path.exists():
                continue

            image = Image.open(image_path).convert("RGB")
            orig_w, orig_h = image.size
            boxes = [
                bbox_from_csv_dims(
                    (r.x, r.y, r.x + r.w, r.y + r.h), image.size, (r.image_width, r.image_height)
                )
                for r in matches.itertuples()
            ]
            pixel_values = image_processor(image, return_tensors="pt")["pixel_values"].to(device)
            tokenized = tokenize(tokenizer, [prompt], max_length=128)
            sim_scores = compute_shift_tta_similarity_scores(
                model, pixel_values, tokenized, device, autocast_context, args.tta_shift_patches
            )

            heatmap = get_interpolated_map(
                sim_scores[0], (orig_h, orig_w), processed_size=pixel_values.shape[-2:]
            )
            point = max_point(heatmap)
            overlay_path = overlay_dir / f"{len(samples):06d}_{image_path.stem}_0.png"
            map_path = map_dir / f"{len(samples):06d}_{image_path.stem}_0.npz"
            save_grounding_overlay(image, heatmap, boxes, point, overlay_path)
            save_grounding_map(
                sim_scores[0], (orig_h, orig_w), pixel_values.shape[-2:], map_path
            )
            samples.append(
                {
                    "image": str(image_path.relative_to(mimic_root)),
                    "prompt": prompt,
                    "class": row.category_name,
                    "boxes": boxes,
                    "predicted_point": list(point),
                    "overlay": str(overlay_path.relative_to(out_dir)),
                    "similarity_map": str(map_path.relative_to(out_dir)),
                }
            )

    if not samples:
        raise RuntimeError(f"No valid MS-CXR grounding samples found under {repo_path(args.mimic_image_root)}")

    manifest = {
        "dataset": "ms_cxr",
        "records": len(samples),
        "samples_file": "ms_cxr_grounding_samples.jsonl",
        "overlays_dir": overlay_dir.name,
        "similarity_maps_dir": map_dir.name,
        "similarity_map_format": "npz-v1-raw-patch-similarity",
        "tta": {
            "enabled": args.tta_shift_patches > 0,
            "views": 5 if args.tta_shift_patches > 0 else 1,
            "shift_patches": args.tta_shift_patches,
            "aggregation": "median" if args.tta_shift_patches > 0 else "none",
        },
    }
    write_json(out_dir / "ms_cxr_grounding_predictions.json", manifest)
    write_jsonl(out_dir / "ms_cxr_grounding_samples.jsonl", samples)
    print(f"Saved {len(samples)} MS-CXR grounding predictions to {out_dir}")


if __name__ == "__main__":
    main()
