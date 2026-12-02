"""Hugging Face full-image recognition adapters."""
from pathlib import Path

from benchmark import parse_response
from ocr.native import rectangle

PROMPTS = Path(__file__).resolve().parent
MODELS = {
    "got-ocr": "stepfun-ai/GOT-OCR-2.0-hf",
    "monkeyocr": "echo840/MonkeyOCR",
    "qwen3-vl": "Qwen/Qwen3-VL-8B-Instruct",
    "textpecker": "CIawevy/TextPecker-8B-Qwen3VL",
    "textdart": "SujieHu/TextDART-8B-Qwen3VL",
}


def dataset_messages(row, image):
    system, user = row["conversations"][:2]
    return [
        {"role": "system", "content": system["content"]},
        {"role": "user", "content": [{"type": "image", "image": image},
                                      {"type": "text", "text": user["content"].removeprefix("<image>\n")}]},
    ]


def regions_from_text(text, mode):
    if mode in {"got-ocr", "monkeyocr"}:
        return [dict(recognized_text=text.strip())]
    payload = parse_response(text)
    if mode == "textpecker":
        return [dict(recognized_text=payload["recognized_text"])]
    regions = []
    for region in payload["regions"]:
        if "bbox_2d" in region:
            quad = rectangle(region["bbox_2d"])
        else:
            quad = region["quad"]
        regions.append(dict(recognized_text=region["recognized_text"], quad=quad))
    return regions


def build(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    mode = args.model
    path = args.model_path or MODELS[mode]
    if mode == "monkeyocr" and not args.model_path:
        from huggingface_hub import snapshot_download

        path = str(Path(snapshot_download(path, allow_patterns="Recognition/*")) / "Recognition")
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(path, torch_dtype=dtype).to(args.device).eval()
    processor = AutoProcessor.from_pretrained(path)
    instructions = {
        "monkeyocr": "Please output the text content from the image.",
        "qwen3-vl": (PROMPTS / "qwen3vl_region_prompt.txt").read_text().strip(),
        "textpecker": (PROMPTS / "textpecker_native_prompt.txt").read_text().strip(),
    }

    def predict(image, row):
        generation = dict(do_sample=False, max_new_tokens=args.max_tokens)
        if mode == "got-ocr":
            inputs = processor(image, return_tensors="pt")
            generation.update(tokenizer=processor.tokenizer, stop_strings="<|im_end|>")
        else:
            messages = (dataset_messages(row, image) if mode == "textdart" else
                        [{"role": "user", "content": [{"type": "image", "image": image},
                         {"type": "text", "text": instructions[mode]}]}])
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=[image], return_tensors="pt")
            if mode == "monkeyocr":
                generation["repetition_penalty"] = 1.05
        with torch.inference_mode():
            output = model.generate(**inputs.to(device=args.device, dtype=dtype), **generation)
        tokens = output[0, inputs["input_ids"].shape[1]:]
        if len(tokens) >= args.max_tokens:
            raise ValueError("Generation reached its token budget")
        return regions_from_text(processor.decode(tokens, skip_special_tokens=True,
                                                  clean_up_tokenization_spaces=False), mode)

    return predict
