"""Image-only adapters for provider-authorized OpenAI-compatible endpoints."""
import base64
import io
import os

from ocr.closed_geometry import parse_astra, postprocess_record
from ocr.vlm import dataset_messages

PROVIDERS = {"gpt6-astra": "ASTRA", "gemini4-argon": "ARGON"}


def build(args):
    from openai import OpenAI

    prefix = PROVIDERS[args.model]
    # TODO: Set the endpoint, deployment name, and API key from your authorized provider.
    api_key = os.environ.get(f"{prefix}_API_KEY", "xxx")
    base_url = os.environ.get(f"{prefix}_BASE_URL")
    model = os.environ.get(f"{prefix}_MODEL_ID")
    if api_key == "xxx" or not base_url or not model:
        raise ValueError(f"Set {prefix}_API_KEY, {prefix}_BASE_URL, and {prefix}_MODEL_ID")
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0)

    def predict(image, row):
        source = row["images"][0]["bytes"]
        mime = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
        from PIL import Image

        with Image.open(io.BytesIO(source)) as file:
            content_type = mime.get(file.format)
        if content_type is None:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            source, content_type = buffer.getvalue(), "image/png"
        encoded = base64.b64encode(source).decode("ascii")
        messages = dataset_messages(row, image)
        messages[1]["content"][0] = {"type": "image_url",
                                     "image_url": {"url": f"data:{content_type};base64,{encoded}"}}
        reply = client.chat.completions.create(model=model, messages=messages,
                                               max_tokens=args.max_tokens, temperature=0)
        choice = reply.choices[0]
        if choice.finish_reason == "length":
            raise ValueError("Generation reached its token budget")
        if args.model == "gemini4-argon":
            return postprocess_record({"id": row["id"], "raw_response": choice.message.content})["regions"]
        return parse_astra(choice.message.content, image.size if args.pixel_coordinates else None)

    return predict
