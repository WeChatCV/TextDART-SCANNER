"""Measure localization by matching per-image polygon unions."""
from shapely.geometry import Polygon
from shapely.ops import unary_union


def shapes(regions):
    return [Polygon(zip(region["quad"][::2], region["quad"][1::2])) for region in regions]


def union_iou(reference, prediction):
    gt, pred = shapes(reference), shapes(prediction)
    if any(not shape.is_valid or shape.area <= 0 for shape in gt):
        raise ValueError("Invalid ground-truth polygon")
    valid = [shape for shape in pred if shape.is_valid and shape.area > 0]
    invalid_count = len(pred) - len(valid)
    if not gt or not valid:
        return bool(gt), bool(valid), invalid_count, 0.0
    gt_union, pred_union = unary_union(gt), unary_union(valid)
    union_area = gt_union.union(pred_union).area
    iou = gt_union.intersection(pred_union).area / union_area if union_area else 0.0
    return True, True, invalid_count, iou


def score(pairs):
    values = [union_iou(gt, pred) for gt, pred in pairs]
    gt_count = sum(gt for gt, _, _, _ in values)
    pred_count = sum(pred + invalid for _, pred, invalid, _ in values)
    metrics = {}
    for threshold, prefix in ((0.5, "trl05"), (0.75, "trl075")):
        tp = sum(gt and pred and iou >= threshold for gt, pred, _, iou in values)
        metrics.update({f"{prefix}_p": tp / pred_count if pred_count else 0.0,
                        f"{prefix}_r": tp / gt_count if gt_count else None,
                        f"{prefix}_f1": 2 * tp / (gt_count + pred_count) if gt_count + pred_count else None})
    return metrics
