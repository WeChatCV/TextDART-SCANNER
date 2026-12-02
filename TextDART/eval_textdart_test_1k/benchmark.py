"""Shared TextDART Parquet and prediction JSONL format."""
import json
import re
from pathlib import Path


def parse_response(text):
    return json.loads(re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", text.strip()))


def read_test(path, images=False):
    import pyarrow.parquet as pq

    columns = ["id", "conversations"]
    if images:
        columns.append("images")
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=8):
        yield from batch.to_pylist()


def read_predictions(path):
    rows = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError(f"Duplicate prediction ID: {row['id']}")
            rows[row["id"]] = row
    return rows


def prediction_regions(row):
    return row["regions"] if row["status"] == "ok" else []


def joined(regions):
    return " ".join(" ".join(region["recognized_text"] for region in regions).split())


def language(text):
    return "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"


def write_json(path, result):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
