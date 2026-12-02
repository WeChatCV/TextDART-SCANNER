"""Count explicit anomaly units per image and aggregate micro statistics."""
MARKERS = ("<#>", "<###>", "<#####>")


def score(pairs):
    tp = gt = pred = 0
    for reference, prediction in pairs:
        reference_count = sum(reference.count(marker) for marker in MARKERS)
        prediction_count = sum(prediction.count(marker) for marker in MARKERS)
        tp += min(reference_count, prediction_count)
        gt += reference_count
        pred += prediction_count
    return dict(tsap_p=tp / pred if pred else 0.0,
                tsap_r=tp / gt if gt else 0.0,
                tsap_f1=2 * tp / (gt + pred) if gt + pred else 0.0)
