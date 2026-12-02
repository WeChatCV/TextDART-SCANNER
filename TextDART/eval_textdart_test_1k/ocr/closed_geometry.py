"""Normalize closed-model coordinates without ground-truth information."""
import json
import math
import re

def parse_payload(text: str) -> dict:
    """Recover the JSON object or a complete regions list from model output."""
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    decoder = json.JSONDecoder()
    object_start = body.find("{")
    if object_start >= 0:
        try:
            parsed, _ = decoder.raw_decode(body[object_start:])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    regions_match = re.search(r'"regions"\s*:\s*', body)
    if regions_match is None:
        raise ValueError("could not find a JSON object or regions list")
    regions, _ = decoder.raw_decode(body[regions_match.end() :])
    return {"regions": regions}

def parse_astra(text: str, image_size: tuple[int, int] | None = None) -> list:
    """Parse and deterministically canonicalize a TextDART response."""
    parsed = parse_payload(text)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("regions"), list):
        raise ValueError("expected a JSON object with a regions list")
    regions = parsed["regions"]
    for index, region in enumerate(regions):
        if not isinstance(region, dict):
            raise TypeError(f"expected dict at regions[{index}], got {type(region).__name__}")
        quad = region.get("quad")
        if isinstance(quad, list) and len(quad) == 4:
            left, top, right, bottom = quad
            left, right = sorted((left, right))
            top, bottom = sorted((top, bottom))
            quad = [left, top, right, top, right, bottom, left, bottom]
            region["quad"] = quad
        elif isinstance(quad, list) and len(quad) >= 6 and len(quad) % 2 == 0:
            if len(quad) != 8:
                xs, ys = quad[::2], quad[1::2]
                quad = [
                    min(xs),
                    min(ys),
                    max(xs),
                    min(ys),
                    max(xs),
                    max(ys),
                    min(xs),
                    max(ys),
                ]
                region["quad"] = quad
        else:
            raise ValueError(f"expected an even coordinate list at regions[{index}], got {quad!r}")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            for value in quad
        ):
            raise TypeError(f"expected numeric quad at regions[{index}], got {quad!r}")
        if image_size is not None:
            width, height = image_size
            quad = [
                round(
                    min(max(value, 0), width if offset % 2 == 0 else height)
                    * 1000
                    / (width if offset % 2 == 0 else height),
                    6,
                )
                for offset, value in enumerate(quad)
            ]
            region["quad"] = quad
        else:
            quad = [min(max(value, 0), 1000) for value in quad]
            region["quad"] = quad
        points = list(zip(quad[::2], quad[1::2]))
        twice_area = abs(
            sum(
                x1 * y2 - x2 * y1
                for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
            )
        )
        if len(set(points)) < 3 or twice_area == 0:
            xs, ys = quad[::2], quad[1::2]
            if min(xs) == max(xs) or min(ys) == max(ys):
                raise ValueError(f"irrecoverable line or point at regions[{index}]: {quad!r}")
            quad = [
                min(xs),
                min(ys),
                max(xs),
                min(ys),
                max(xs),
                max(ys),
                min(xs),
                max(ys),
            ]
            region["quad"] = quad
        if not isinstance(region.get("recognized_text"), str):
            raise TypeError(f"expected recognized_text string at regions[{index}]")
    return regions

MARKER_PATTERN = re.compile(r"<#+>")

HAN_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

LATIN_PATTERN = re.compile(r"[A-Za-z0-9]")

ALGORITHM = "argon_bbox_order_text_aspect_conservative_v2"

CONFIDENCE_THRESHOLD = 2.0

def rectangle(left: float, top: float, right: float, bottom: float) -> list[float]:
    """Return a clipped normalized rectangle as a canonical quadrilateral."""
    left, right = sorted((min(max(left, 0), 1000), min(max(right, 0), 1000)))
    top, bottom = sorted((min(max(top, 0), 1000), min(max(bottom, 0), 1000)))
    if left == right or top == bottom:
        raise ValueError(
            f"expected positive rectangle, got left={left}, top={top}, "
            f"right={right}, bottom={bottom}"
        )
    return [left, top, right, top, right, bottom, left, bottom]

def optional_rectangle(
    left: float, top: float, right: float, bottom: float
) -> list[float] | None:
    """Return a rectangle, or None when clipping makes it degenerate."""
    left_value, right_value = sorted(
        (min(max(left, 0), 1000), min(max(right, 0), 1000))
    )
    top_value, bottom_value = sorted(
        (min(max(top, 0), 1000), min(max(bottom, 0), 1000))
    )
    if left_value == right_value or top_value == bottom_value:
        return None
    return rectangle(left_value, top_value, right_value, bottom_value)

def candidate_boxes(values: list[float]) -> dict[str, list[float] | None]:
    """Return standard and last-two-swapped interpretations of four values."""
    if len(values) != 4:
        raise ValueError(f"expected four coordinates, got {values!r}")
    first, second, third, fourth = values
    boxes = {
        "ltrb": optional_rectangle(first, second, third, fourth),
        "ltbr": optional_rectangle(first, second, fourth, third),
    }
    if all(quad is None for quad in boxes.values()):
        raise ValueError(f"both four-coordinate interpretations are degenerate: {values!r}")
    return boxes

def expected_aspects(text: str) -> list[float]:
    """Return plausible text-box aspect ratios from recognized text alone."""
    clean = MARKER_PATTERN.sub("", text)
    visible = [character for character in clean if not character.isspace()]
    if not visible:
        return []
    latin_count = len(LATIN_PATTERN.findall(clean))
    han_count = len(HAN_PATTERN.findall(clean))
    count = len(visible)
    horizontal = min(max(0.52 * count, 1.25), 24.0)
    if latin_count:
        return [horizontal]
    if han_count:
        vertical = 1.0 / min(max(float(han_count), 1.25), 16.0)
        return [horizontal, vertical]
    return [horizontal]

def aspect_score(
    quad: list[float] | None, expected: list[float]
) -> float | None:
    """Return log-distance from a candidate box to plausible text aspects."""
    if quad is None:
        return 1_000_000_000.0
    if not expected:
        return None
    width = quad[2] - quad[0]
    height = quad[5] - quad[1]
    aspect = width / height
    return min(abs(math.log(aspect / target)) for target in expected)

def canonicalize_quad(values: list[float]) -> list[float]:
    """Canonicalize a non-ambiguous coordinate sequence."""
    if len(values) == 8:
        clipped = [
            min(max(value, 0), 1000)
            for value in values
        ]
        points = list(zip(clipped[::2], clipped[1::2]))
        twice_area = abs(
            sum(
                x_first * y_second - x_second * y_first
                for (x_first, y_first), (x_second, y_second) in zip(
                    points, points[1:] + points[:1]
                )
            )
        )
        if len(set(points)) >= 3 and twice_area > 0:
            return clipped
    if len(values) >= 6 and len(values) % 2 == 0:
        return rectangle(
            min(values[::2]),
            min(values[1::2]),
            max(values[::2]),
            max(values[1::2]),
        )
    raise ValueError(f"expected 4 or an even coordinate list >= 6, got {values!r}")

def choose_four_coordinate_orders(regions: list[dict]) -> tuple[list[str], list[dict]]:
    """Choose four-coordinate conventions using text aspect and response consensus."""
    analyses = []
    vote = 0.0
    for index, region in enumerate(regions):
        values = region.get("quad")
        if not isinstance(values, list) or len(values) != 4:
            analyses.append({"index": index, "ambiguous": False})
            continue
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in values
        ):
            raise TypeError(f"expected numeric quad at regions[{index}], got {values!r}")
        boxes = candidate_boxes(values)
        expected = expected_aspects(region.get("recognized_text", ""))
        scores = {
            name: aspect_score(quad, expected)
            for name, quad in boxes.items()
        }
        valid_names = [name for name, quad in boxes.items() if quad is not None]
        if len(valid_names) == 1:
            preferred = valid_names[0]
            confidence = 1_000_000_000.0
            vote += 2.0 * (1.0 if preferred == "ltbr" else -1.0)
        elif scores["ltrb"] is None:
            preferred = None
            confidence = 0.0
        else:
            preferred = min(scores, key=scores.get)
            confidence = abs(scores["ltrb"] - scores["ltbr"])
            vote += min(confidence, 2.0) * (1.0 if preferred == "ltbr" else -1.0)
        analyses.append(
            {
                "index": index,
                "ambiguous": True,
                "raw_quad": values,
                "boxes": boxes,
                "expected_aspects": expected,
                "scores": scores,
                "valid_names": valid_names,
                "preferred": preferred,
                "confidence": confidence,
            }
        )
    consensus = "ltbr" if vote > 0.5 else "ltrb"
    choices = []
    for analysis in analyses:
        if not analysis["ambiguous"]:
            choices.append("quad")
        elif (
            analysis["preferred"] is not None
            and analysis["confidence"] >= CONFIDENCE_THRESHOLD
        ):
            choices.append(analysis["preferred"])
            analysis["reason"] = (
                "validity"
                if len(analysis["valid_names"]) == 1
                else "text_aspect"
            )
        else:
            choice = (
                "ltrb"
                if analysis["boxes"]["ltrb"] is not None
                else "ltbr"
            )
            choices.append(choice)
            analysis["reason"] = "conservative_standard"
        analysis["response_vote"] = vote
        analysis["response_consensus"] = consensus
    return choices, analyses

def postprocess_record(record: dict) -> dict:
    """Rebuild one prediction record from its preserved raw response."""
    raw_response = record.get("raw_response")
    if not isinstance(raw_response, str):
        raise TypeError(
            f"expected raw_response string for id={record.get('id')}, "
            f"got {type(raw_response).__name__}"
        )
    payload = parse_payload(raw_response)
    regions = payload.get("regions")
    if not isinstance(regions, list):
        raise TypeError(
            f"expected regions list for id={record.get('id')}, got {type(regions).__name__}"
        )
    choices, analyses = choose_four_coordinate_orders(regions)
    canonical_regions = []
    for index, (region, choice) in enumerate(zip(regions, choices)):
        if not isinstance(region, dict):
            raise TypeError(
                f"expected dict at id={record.get('id')} regions[{index}], "
                f"got {type(region).__name__}"
            )
        text = region.get("recognized_text")
        if not isinstance(text, str):
            raise TypeError(
                f"expected recognized_text string at id={record.get('id')} "
                f"regions[{index}], got {type(text).__name__}"
            )
        values = region.get("quad")
        if not isinstance(values, list):
            raise TypeError(
                f"expected quad list at id={record.get('id')} regions[{index}], "
                f"got {type(values).__name__}"
            )
        quad = (
            analyses[index]["boxes"][choice]
            if choice in ("ltrb", "ltbr")
            else canonicalize_quad(values)
        )
        canonical_regions.append({"quad": quad, "recognized_text": text})
    output = dict(record)
    output["regions"] = canonical_regions
    output["status"] = "ok"
    output.pop("error", None)
    output["geometry_postprocess"] = {
        "algorithm": ALGORITHM,
        "uses_ground_truth": False,
        "choices": choices,
        "analyses": analyses,
    }
    return output
