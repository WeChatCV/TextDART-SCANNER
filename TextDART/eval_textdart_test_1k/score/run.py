"""Score a prediction JSONL against the released TextDART test Parquet."""
import argparse
from collections import Counter

from benchmark import joined, language, parse_response, prediction_regions, read_predictions, read_test, write_json
from score import ctr, trl, tsap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--text-only", action="store_true")
    geometry.add_argument("--layout-predictions")
    args = parser.parse_args()

    predictions = read_predictions(args.predictions)
    layout = read_predictions(args.layout_predictions) if args.layout_predictions else predictions
    references = {row["id"]: parse_response(row["conversations"][-1]["content"])["regions"]
                  for row in read_test(args.dataset)}
    if references.keys() != predictions.keys() or references.keys() != layout.keys():
        raise ValueError("Ground-truth and prediction IDs must match exactly")
    output = {"status_counts": dict(Counter(row["status"] for row in predictions.values())), "metrics": {}}
    for lang in ("en", "zh"):
        ids = [key for key, gt in references.items() if language(joined(gt)) == lang]
        pairs = [(joined(references[key]), joined(prediction_regions(predictions[key]))) for key in ids]
        results = dict(images=len(ids), **ctr.score(pairs), **tsap.score(pairs))
        if args.text_only:
            results.update({f"{prefix}_{metric}": None for prefix in ("trl05", "trl075")
                            for metric in ("p", "r", "f1")})
        else:
            results.update(trl.score((references[key], prediction_regions(layout[key])) for key in ids))
        output["metrics"][lang] = results
    write_json(args.output, output)


if __name__ == "__main__":
    main()
