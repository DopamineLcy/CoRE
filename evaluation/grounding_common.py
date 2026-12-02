import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


def _shift_tensor(tensor, dx, dy, fill):
    """Translate BCHW tensor without wraparound; positive offsets move content right/down."""
    _, _, height, width = tensor.shape
    shifted = fill.expand_as(tensor).clone()
    src_x0, src_x1 = max(-dx, 0), min(width - dx, width)
    src_y0, src_y1 = max(-dy, 0), min(height - dy, height)
    dst_x0, dst_x1 = max(dx, 0), min(width + dx, width)
    dst_y0, dst_y1 = max(dy, 0), min(height + dy, height)
    shifted[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = tensor[:, :, src_y0:src_y1, src_x0:src_x1]
    return shifted


def _shift_map_with_nan(score_map, dx, dy):
    """Translate NHW maps without wraparound and mark unsupported pixels as NaN."""
    _, height, width = score_map.shape
    shifted = torch.full_like(score_map, float("nan"))
    src_x0, src_x1 = max(-dx, 0), min(width - dx, width)
    src_y0, src_y1 = max(-dy, 0), min(height - dy, height)
    dst_x0, dst_x1 = max(dx, 0), min(width + dx, width)
    dst_y0, dst_y1 = max(dy, 0), min(height + dy, height)
    shifted[:, dst_y0:dst_y1, dst_x0:dst_x1] = score_map[:, src_y0:src_y1, src_x0:src_x1]
    return shifted


def compute_shift_tta_similarity_scores(
    model, pixel_values, encoded_prompts, device, autocast_context, shift_patches
):
    """Return N x patch scores after five-view translation TTA and median alignment."""
    if shift_patches <= 0:
        with autocast_context(device):
            return model.compute_logits(
                pixel_values=pixel_values, encoded_key_phrases=[encoded_prompts]
            )["similarity_scores"][0]

    patch_pixels = pixel_values.shape[-1] // 37
    shifts = [(0, 0), (shift_patches, 0), (-shift_patches, 0), (0, shift_patches), (0, -shift_patches)]
    border = torch.cat(
        (
            pixel_values[:, :, 0, :],
            pixel_values[:, :, -1, :],
            pixel_values[:, :, :, 0],
            pixel_values[:, :, :, -1],
        ),
        dim=-1,
    )
    fill = border.median(dim=-1).values[:, :, None, None]
    views = torch.cat(
        [
            _shift_tensor(pixel_values, dx * patch_pixels, dy * patch_pixels, fill)
            for dx, dy in shifts
        ],
        dim=0,
    )
    with autocast_context(device):
        view_scores = model.compute_logits(
            pixel_values=views, encoded_key_phrases=[encoded_prompts]
        )["similarity_scores"]

    prompt_count, patch_count = view_scores.shape[1:]
    grid_size = int(np.sqrt(patch_count))
    if grid_size * grid_size != patch_count:
        raise ValueError(f"Patch count must form a square grid, got {patch_count}")
    aligned = []
    for scores, (dx, dy) in zip(view_scores, shifts):
        score_map = scores.reshape(prompt_count, grid_size, grid_size)
        aligned.append(_shift_map_with_nan(score_map, -dx, -dy))
    return torch.nanmedian(torch.stack(aligned), dim=0).values.flatten(1)


def _normalize_size(size):
    if isinstance(size, int):
        return size, size
    if len(size) != 2:
        raise ValueError(f"Expected a 2D size, got: {size}")
    return int(size[0]), int(size[1])


def get_interpolated_map(
    similarity_score,
    image_size,
    processed_size=518,
    fill_value=None,
    mapping_mode="aspect_ratio_center_crop",
    geometry=None,
):
    """Map a square patch grid back to the source image.

    The CoRE image processor uses a square resize followed by a center crop.
    Baselines whose image processor performs a direct square resize can persist
    ``mapping_mode='direct_resize'`` and use the same shared reconstruction code.
    """
    height, width = image_size
    n_patches = similarity_score.shape[0]
    grid_size = int(np.sqrt(n_patches))
    if grid_size * grid_size != n_patches:
        raise ValueError(f"Patch count must form a square grid, got {n_patches}")

    geometry = geometry or {}

    if mapping_mode == "direct_resize":
        return F.interpolate(
            similarity_score.view(grid_size, grid_size).unsqueeze(0).unsqueeze(0),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze()
    if mapping_mode == "long_side_letterbox":
        model_size = int(geometry.get("model_size", _normalize_size(processed_size)[0]))
        if model_size <= 0:
            raise ValueError(f"Invalid letterbox model size: {model_size}")
        crop_size = int(geometry.get("crop_size", model_size))
        crop_top = int(geometry.get("crop_top", 0))
        crop_left = int(geometry.get("crop_left", 0))
        crop_map = F.interpolate(
            similarity_score.view(grid_size, grid_size).unsqueeze(0).unsqueeze(0),
            size=(crop_size, crop_size),
            mode="bilinear",
            align_corners=False,
        ).float()
        if crop_size != model_size:
            crop_canvas = torch.zeros(
                (1, 1, model_size, model_size), dtype=crop_map.dtype, device=crop_map.device
            )
            crop_canvas[:, :, crop_top : crop_top + crop_size, crop_left : crop_left + crop_size] = crop_map
            crop_map = crop_canvas
        if height >= width:
            scaled_width = int(geometry.get("scaled_width", round(model_size * width / height)))
            pad_left = int(geometry.get("pad_left", (model_size - scaled_width) // 2))
            valid = crop_map[:, :, :, pad_left : pad_left + scaled_width]
        else:
            scaled_height = int(geometry.get("scaled_height", round(model_size * height / width)))
            pad_top = int(geometry.get("pad_top", (model_size - scaled_height) // 2))
            valid = crop_map[:, :, pad_top : pad_top + scaled_height, :]
        return F.interpolate(
            valid,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze()
    if mapping_mode == "long_side_pad_center_crop":
        # GLoRIA first resizes the long side to ``model_size``, pads the short
        # side to a square, and finally takes a centered ``crop_size`` crop.
        # Keep the crop validity mask so pixels discarded by that final crop
        # do not participate in CNR/mIoU.
        model_size = int(geometry.get("model_size", 256))
        crop_size = int(geometry.get("crop_size", _normalize_size(processed_size)[0]))
        crop_top = int(geometry.get("crop_top", (model_size - crop_size) // 2))
        crop_left = int(geometry.get("crop_left", (model_size - crop_size) // 2))
        if model_size <= 0 or crop_size <= 0 or crop_size > model_size:
            raise ValueError(
                f"Invalid long-side pad/crop geometry: model_size={model_size}, crop_size={crop_size}"
            )
        crop_map = F.interpolate(
            similarity_score.view(grid_size, grid_size).unsqueeze(0).unsqueeze(0),
            size=(crop_size, crop_size),
            mode="bilinear",
            align_corners=False,
        ).float()
        value_canvas = torch.zeros(
            (1, 1, model_size, model_size), dtype=crop_map.dtype, device=crop_map.device
        )
        valid_canvas = torch.zeros_like(value_canvas)
        value_canvas[:, :, crop_top : crop_top + crop_size, crop_left : crop_left + crop_size] = crop_map
        valid_canvas[:, :, crop_top : crop_top + crop_size, crop_left : crop_left + crop_size] = 1.0
        if height >= width:
            scaled_width = int(geometry.get("scaled_width", model_size * width // height))
            pad_left = int(geometry.get("pad_left", (model_size - scaled_width) // 2))
            values = value_canvas[:, :, :, pad_left : pad_left + scaled_width]
            validity = valid_canvas[:, :, :, pad_left : pad_left + scaled_width]
        else:
            scaled_height = int(geometry.get("scaled_height", model_size * height // width))
            pad_top = int(geometry.get("pad_top", (model_size - scaled_height) // 2))
            values = value_canvas[:, :, pad_top : pad_top + scaled_height, :]
            validity = valid_canvas[:, :, pad_top : pad_top + scaled_height, :]
        values = F.interpolate(values, size=(height, width), mode="bilinear", align_corners=False).squeeze()
        validity = F.interpolate(validity, size=(height, width), mode="bilinear", align_corners=False).squeeze()
        valid = validity > 0.5
        mapped = values / validity.clamp_min(1e-6)
        return mapped.masked_fill(~valid, float("nan"))
    if mapping_mode == "short_side_center_crop":
        resize_short = int(geometry.get("resize_short", 512))
        crop_size = int(geometry.get("crop_size", _normalize_size(processed_size)[0]))
        if resize_short <= 0 or crop_size <= 0 or crop_size > resize_short:
            raise ValueError(
                f"Invalid short-side crop geometry: resize_short={resize_short}, crop_size={crop_size}"
            )
        resized_height = int(
            geometry.get("resized_height", round(height * resize_short / min(height, width)))
        )
        resized_width = int(
            geometry.get("resized_width", round(width * resize_short / min(height, width)))
        )
        crop_top = int(geometry.get("crop_top", (resized_height - crop_size) // 2))
        crop_left = int(geometry.get("crop_left", (resized_width - crop_size) // 2))
        crop_map = F.interpolate(
            similarity_score.view(grid_size, grid_size).unsqueeze(0).unsqueeze(0),
            size=(crop_size, crop_size),
            mode="bilinear",
            align_corners=False,
        ).float()
        value_canvas = torch.zeros(
            (1, 1, resized_height, resized_width), dtype=crop_map.dtype, device=crop_map.device
        )
        valid_canvas = torch.zeros_like(value_canvas)
        value_canvas[:, :, crop_top : crop_top + crop_size, crop_left : crop_left + crop_size] = crop_map
        valid_canvas[:, :, crop_top : crop_top + crop_size, crop_left : crop_left + crop_size] = 1.0
        values = F.interpolate(
            value_canvas, size=(height, width), mode="bilinear", align_corners=False
        ).squeeze()
        validity = F.interpolate(
            valid_canvas, size=(height, width), mode="bilinear", align_corners=False
        ).squeeze()
        valid = validity > 0.5
        mapped = values / validity.clamp_min(1e-6)
        return mapped.masked_fill(~valid, float("nan"))
    if mapping_mode != "aspect_ratio_center_crop":
        raise ValueError(f"Unsupported grounding map geometry: {mapping_mode}")

    crop_h, crop_w = _normalize_size(processed_size)
    if crop_h != crop_w:
        raise ValueError(f"Grounding expects a square center crop, got {(crop_h, crop_w)}")

    similarity_score = similarity_score.view(grid_size, grid_size)
    crop_map = F.interpolate(
        similarity_score.unsqueeze(0).unsqueeze(0),
        size=(crop_h, crop_w),
        mode="bilinear",
        align_corners=False,
    ).float()

    scale = crop_h / min(height, width)
    # Use floor-based offsets when explicit crop geometry is absent, while
    # allowing processors such as torchvision/OpenCLIP to persist their exact
    # intermediate geometry.  The latter computes the long edge as
    # ``int(target_short * long / short)`` and CenterCrop uses round-to-nearest
    # for an odd offset; recomputing with ``long * scale`` can lose a pixel due
    # to floating-point order, and ``// 2`` disagrees with CenterCrop.
    resized_h = max(crop_h, int(geometry.get("resized_height", int(height * scale))))
    resized_w = max(crop_w, int(geometry.get("resized_width", int(width * scale))))
    crop_y = int(geometry.get("crop_top", (resized_h - crop_h) // 2))
    crop_x = int(geometry.get("crop_left", (resized_w - crop_w) // 2))

    value_canvas = torch.zeros(
        (1, 1, resized_h, resized_w), dtype=crop_map.dtype, device=crop_map.device
    )
    valid_canvas = torch.zeros_like(value_canvas)
    value_canvas[:, :, crop_y : crop_y + crop_h, crop_x : crop_x + crop_w] = crop_map
    valid_canvas[:, :, crop_y : crop_y + crop_h, crop_x : crop_x + crop_w] = 1.0

    values = F.interpolate(value_canvas, size=(height, width), mode="bilinear", align_corners=False).squeeze()
    validity = F.interpolate(valid_canvas, size=(height, width), mode="bilinear", align_corners=False).squeeze()
    valid = validity > 0.5
    mapped = values / validity.clamp_min(1e-6)
    mapped = mapped.masked_fill(~valid, float("nan"))

    return mapped


def save_grounding_map(
    similarity_score,
    image_size,
    processed_size,
    output_path,
    mapping_mode="aspect_ratio_center_crop",
    boxes=None,
    image_id=None,
    prompt=None,
    class_name=None,
    geometry=None,
):
    """Save raw patch similarities and the geometry needed to reconstruct the heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = _normalize_size(image_size)
    processed_height, processed_width = _normalize_size(processed_size)
    scores = similarity_score.detach().float().cpu().numpy()
    grid_size = int(np.sqrt(scores.size))
    if grid_size * grid_size != scores.size:
        raise ValueError(f"Patch count must form a square grid, got {scores.size}")

    payload = {
        "similarity": scores.reshape(grid_size, grid_size),
        "image_size": np.asarray([height, width], dtype=np.int32),
        "processed_size": np.asarray([processed_height, processed_width], dtype=np.int32),
        "format_version": np.asarray(1, dtype=np.int32),
        "mapping_mode": np.asarray(mapping_mode),
    }
    for key, value in (geometry or {}).items():
        if isinstance(value, (bool, int, np.integer)):
            payload[key] = np.asarray(value, dtype=np.int32)
        elif isinstance(value, (float, np.floating)):
            payload[key] = np.asarray(value, dtype=np.float32)
        elif isinstance(value, (list, tuple)):
            payload[key] = np.asarray(value, dtype=np.int32)
        else:
            payload[key] = np.asarray(str(value))
    if boxes is not None:
        payload["boxes"] = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if image_id is not None:
        payload["image_id"] = np.asarray(str(image_id))
    if prompt is not None:
        payload["prompt"] = np.asarray(str(prompt))
    if class_name is not None:
        payload["class_name"] = np.asarray(str(class_name))
    np.savez_compressed(output_path, **payload)


def load_grounding_map(path, device="cpu"):
    """Load a saved raw similarity map and reconstruct its pixel-space heatmap."""
    with np.load(path, allow_pickle=False) as payload:
        version = int(payload["format_version"])
        if version != 1:
            raise ValueError(f"Unsupported grounding map format version: {version}")
        similarity = torch.from_numpy(payload["similarity"].copy()).to(device=device)
        image_size = tuple(int(value) for value in payload["image_size"])
        processed_size = tuple(int(value) for value in payload["processed_size"])
        mapping_value = payload.get("mapping_mode", np.asarray("aspect_ratio_center_crop"))
        mapping_mode = str(mapping_value.item())
        geometry = {}
        for key in (
            "model_size",
            "scaled_width",
            "scaled_height",
            "pad_left",
            "pad_top",
            "resize_short",
            "crop_size",
            "resized_height",
            "resized_width",
            "crop_top",
            "crop_left",
        ):
            if key in payload:
                value = payload[key]
                geometry[key] = value.item() if value.ndim == 0 else value.tolist()

    return get_interpolated_map(
        similarity.flatten(),
        image_size,
        processed_size,
        mapping_mode=mapping_mode,
        geometry=geometry,
    )


def max_point(interpolated_map):
    valid = torch.isfinite(interpolated_map)
    if not valid.any():
        raise ValueError("Interpolated heatmap contains no valid pixels")
    searchable = interpolated_map.masked_fill(~valid, float("-inf"))
    _, indices = searchable.view(-1).max(dim=0)
    y, x = torch.unravel_index(indices, interpolated_map.shape)
    return x.item(), y.item()


def point_in_boxes(point, boxes):
    x, y = point
    for box in boxes:
        x1, y1, x2, y2 = box
        if x1 <= x <= x2 and y1 <= y <= y2:
            return True
    return False


def save_grounding_overlay(image, heatmap, boxes, point, output_path, hit=None):
    """Save a heatmap overlay with ground-truth boxes and the predicted point."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base = image.convert("RGB")
    values = heatmap.detach().float().cpu().numpy()
    finite = np.isfinite(values)
    normalized = np.zeros(values.shape, dtype=np.float32)
    if finite.any():
        low, high = np.percentile(values[finite], (5.0, 99.0))
        if high > low:
            normalized[finite] = np.clip((values[finite] - low) / (high - low), 0.0, 1.0)

    anchors = np.array(
        [[18, 26, 74], [20, 112, 160], [43, 190, 144], [244, 213, 63], [218, 55, 42]],
        dtype=np.float32,
    )
    positions = normalized * (len(anchors) - 1)
    lower = np.floor(positions).astype(np.int32)
    upper = np.minimum(lower + 1, len(anchors) - 1)
    weight = (positions - lower)[..., None]
    colors = anchors[lower] * (1.0 - weight) + anchors[upper] * weight
    colors[~finite] = 0.0

    color_map = Image.fromarray(np.uint8(colors), mode="RGB")
    alpha_values = np.zeros(values.shape, dtype=np.uint8)
    alpha_values[finite] = np.uint8((normalized[finite] ** 1.5) * 170)
    alpha = Image.fromarray(alpha_values, mode="L")
    rendered = Image.composite(color_map, base, alpha)
    draw = ImageDraw.Draw(rendered)
    for box in boxes:
        draw.rectangle(tuple(float(value) for value in box), outline=(255, 214, 10), width=3)
    x, y = point
    radius = max(4, min(base.size) // 100)
    color = (0, 128, 255) if hit is None else ((0, 255, 0) if hit else (0, 128, 255))
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=3)
    rendered.save(output_path, format="PNG")
