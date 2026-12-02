"""Generate one prediction record per test image."""
import argparse
import io
import json
import math
from pathlib import Path

from PIL import Image

from benchmark import read_test
from ocr import closed, native, vlm

ADAPTERS = {
    "ppocr": native.ppocr, "monkey-layout": native.monkey_layout,
    **dict.fromkeys(vlm.MODELS, vlm.build), **dict.fromkeys(closed.PROVIDERS, closed.build),
}
TEXT_ONLY = {"monkeyocr", "got-ocr", "textpecker"}


def validate(regions, localization):
    for region in regions:
        if not isinstance(region["recognized_text"], str):
            raise ValueError("Expected a transcription string")
        if localization:
            quad = region["quad"]
            if len(quad) != 8 or not all(isinstance(value, (int, float)) and math.isfinite(value)
                                         and 0 <= value <= 1000 for value in quad):
                raise ValueError("Expected eight coordinates in the 0–1000 frame")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ADAPTERS, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--device")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--pixel-coordinates", action="store_true", help="For Astra endpoints returning pixel quads")
    args = parser.parse_args()
    if args.pixel_coordinates and args.model != "gpt6-astra":
        parser.error("--pixel-coordinates is only supported for gpt6-astra")
    if args.device is None:
        args.device = {"ppocr": "gpu:0", "monkey-layout": "0"}.get(args.model, "cuda:0")
    predict = ADAPTERS[args.model](args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for row in read_test(args.dataset, images=True):
            result = {"id": row["id"], "status": "ok", "regions": []}
            try:
                with Image.open(io.BytesIO(row["images"][0]["bytes"])) as source:
                    regions = predict(source.convert("RGB"), row)
                validate(regions, args.model not in TEXT_ONLY)
                result["regions"] = regions
            except Exception as exc:
                result.update(status="error", error_type=type(exc).__name__)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
