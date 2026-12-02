"""Canonical text recognition metrics and supplemental prediction-side precision."""
from collections import Counter

from benchmark import language


def units(text):
    """Extract readable units using the TextPecker preprocessing rules."""
    for word in text.replace("<", "").replace(">", "").split(" "):
        if language(word) == "zh":
            yield from (char for char in word if "\u4e00" <= char <= "\u9fff")
        elif "#" not in word:
            yield word


def normalized_edit_distance(a, b):
    length = max(len(a), len(b))
    if not length:
        return 0.0
    previous = list(range(len(b) + 1))
    for index, left in enumerate(a, 1):
        current = [index]
        for offset, right in enumerate(b, 1):
            current.append(min(previous[offset] + 1, current[-1] + 1,
                               previous[offset - 1] + (left != right)))
        previous = current
    return previous[-1] / length


def score(pairs):
    reference_count = prediction_count = recall_hits = precision_hits = 0
    edit = 0.0
    for reference, prediction in pairs:
        gt = Counter(units(reference))
        pred = Counter(units(prediction))
        reference_count += gt.total()
        recall_hits += sum(count for unit, count in gt.items() if unit in pred)
        # Preserve the legacy empty-string token for Recall/NED only.
        if prediction:
            prediction_count += pred.total()
            precision_hits += sum(count for unit, count in pred.items() if unit in gt)
        # Accumulate in reference order, matching the original scorer.
        for unit in units(reference):
            if unit not in pred:
                edit += (1.0 if language(unit) == "zh" else
                         min((normalized_edit_distance(unit, candidate) for candidate in pred),
                             default=1.0))
    return dict(ctr_p=precision_hits / prediction_count if prediction_count else 0.0,
                ctr_r=recall_hits / reference_count if reference_count else 0.0,
                ctr_ned=edit / reference_count if reference_count else 0.0)
