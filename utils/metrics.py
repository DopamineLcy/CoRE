import copy
import numpy as np

def norm_heatmap(heatmap_, nan, mode=0):
    # mode: 0 -> "[-1,1]"
    #       1 -> "[0, 1]"
    heatmap = copy.deepcopy(heatmap_)
    heatmap_wo_nan = heatmap[~nan]

    if heatmap_wo_nan.max() - heatmap_wo_nan.min() == 0:
        print(f"heatmap max == min == {heatmap_wo_nan.max()}")
        return heatmap_wo_nan
    
    heatmap_wo_nan = (heatmap_wo_nan - heatmap_wo_nan.min()) / (heatmap_wo_nan.max() - heatmap_wo_nan.min())

    if mode == 0:
        heatmap_wo_nan  = heatmap_wo_nan * 2 - 1 
    heatmap[~nan] = heatmap_wo_nan

    # # sigmoid numpy
    # heatmap = 1 / (1 + np.exp(-heatmap_))
    # if mode == 0:
    #     heatmap = (heatmap - 0.5) * 2
    # elif mode == 1:
    #     heatmap = heatmap - 0.5
    # else:
    #     raise ValueError(f"Invalid mode: {mode}")
    return heatmap


def compute_cnr(gtmask_, heatmap_, nan):
    """
    Compute contrast-to-noise ratio (CNR) between ground truth mask and heatmap.
    For CNR, let A and A_ denote the interior and exterior of the bounding box, respectively.
    CNR = |meanA - meanA_| / pow((varA_ + varA), 0.5)
    
    Inputs:
        - gtmask_ (np.ndarray): shape=(H, W), ground truth mask
        - heatmap_ (np.ndarray): shape=(H, W), heatmap
        - nan (np.ndarray): shape=(H, W), True if the pixel is NaN

    Returns:
        - CNR (float): contrast-to-noise ratio
    """
    heatmap = norm_heatmap(heatmap_, nan)
    heatmap_wo_nan = heatmap[~nan]
    gtmask_wo_nan = gtmask_[~nan]
    # assert (gtmask_wo_nan == 1).sum() > 0, 'gtmask_wo_nan == 1 is empty'
    A = heatmap_wo_nan[gtmask_wo_nan == 1]
    A_ = heatmap_wo_nan[gtmask_wo_nan == 0]
    meanA = A.mean()
    meanA_ = A_.mean()
    varA = A.var()
    varA_ = A_.var()
    if varA + varA_ == 0:
        CNR = 0
    else:
        CNR = (meanA - meanA_) / pow((varA + varA_), 0.5)
    return CNR


def compute_miou(gtmask_, heatmap_, nan, thresholds=(0.1, 0.2, 0.3, 0.4, 0.5)):
    """Compute threshold-sweep mIoU from a heatmap and a box-derived mask.

    Similarity maps are normalized independently to ``[-1, 1]`` before the
    threshold sweep, matching the BioViL-style grounding analysis used by the
    shared CoRE evaluator.
    """
    heatmap = np.asarray(heatmap_, dtype=np.float32)
    nan = np.asarray(nan, dtype=bool)
    gtmask = np.asarray(gtmask_, dtype=bool)
    if heatmap.shape != nan.shape or heatmap.shape != gtmask.shape:
        raise ValueError("Ground-truth mask, heatmap, and NaN mask must have the same shape")

    valid = ~nan & np.isfinite(heatmap)
    if not valid.any():
        raise ValueError("Heatmap contains no valid pixels")

    values = heatmap[valid]
    low, high = values.min(), values.max()
    normalized = np.full_like(heatmap, -np.inf, dtype=np.float32)
    if high > low:
        normalized[valid] = ((heatmap[valid] - low) / (high - low)) * 2.0 - 1.0

    target = gtmask & valid
    iou_by_threshold = {}
    for threshold in thresholds:
        prediction = normalized >= threshold
        intersection = np.logical_and(prediction, target).sum()
        union = np.logical_or(prediction, target).sum()
        iou_by_threshold[str(threshold)] = float(intersection / union) if union else 0.0

    return {
        "miou": float(np.mean(list(iou_by_threshold.values())))
        if iou_by_threshold
        else 0.0,
        "iou_by_threshold": iou_by_threshold,
    }
