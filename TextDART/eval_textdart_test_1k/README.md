# Evaluate TextDART-123K test

This package evaluates full-image OCR on the released TextDART-123K test split. Inference lives in `ocr/`. Scoring lives in `score/`.

## Download the test set

Download `textdart_test_1k.parquet` from [SujieHu/TextDART-123K on Hugging Face](https://huggingface.co/datasets/SujieHu/TextDART-123K).

```sh
python -m pip install -r requirements.txt huggingface_hub
hf download SujieHu/TextDART-123K textdart_test_1k.parquet --repo-type dataset --local-dir data
```

Run commands from this directory with Python 3.10 or later.

## Open-weight OCR

The runner downloads the official model weights on first use. To work offline, download them beforehand with `hf download <repo-id> --local-dir <directory>`, then give the runner `--model-path` as described below. Use a compatible PyTorch/CUDA environment. Paddle and PyTorch adapters can run in separate environments.

| Runner ID | Official Hugging Face weights | Runtime |
| --- | --- | --- |
| `ppocr` | [PP-OCRv5 server detection](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det), [PP-OCRv5 server recognition](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec) | [PaddlePaddle](https://www.paddlepaddle.org.cn/en/install) and `paddleocr` |
| `monkeyocr`, `monkey-layout` | [echo840/MonkeyOCR](https://huggingface.co/echo840/MonkeyOCR) | Transformers recognition and `doclayout-yolo` layout |
| `got-ocr` | [stepfun-ai/GOT-OCR-2.0-hf](https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf) | Transformers |
| `textpecker` | [CIawevy/TextPecker-8B-Qwen3VL](https://huggingface.co/CIawevy/TextPecker-8B-Qwen3VL) | Transformers |
| `qwen3-vl` | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Transformers |
| `textdart` | [SujieHu/TextDART-8B-Qwen3VL](https://huggingface.co/SujieHu/TextDART-8B-Qwen3VL) | Transformers |

```sh
# Transformers recognition models
python -m pip install 'transformers>=4.57,<5' torch torchvision pillow
# Install each optional runtime only where needed
python -m pip install doclayout-yolo
python -m pip install 'paddleocr>=3,<4'
```

For PP-OCRv5, place the two model snapshots in a common parent as `PP-OCRv5_server_det/` and `PP-OCRv5_server_rec/` and pass the parent as `--model-path`. For MonkeyOCR recognition, pass the downloaded `Recognition/` directory. For MonkeyOCR layout, pass `Structure/doclayout_yolo_docstructbench_imgsz1280_2501.pt`. For the other open models, pass the downloaded model directory.

```sh
DATA=data/textdart_test_1k.parquet
python -m ocr.run --model qwen3-vl --dataset "$DATA" --output predictions/qwen3-vl.jsonl
python -m ocr.run --model monkeyocr --dataset "$DATA" --output predictions/monkeyocr.jsonl
python -m ocr.run --model monkey-layout --dataset "$DATA" --output predictions/monkey-layout.jsonl
```

## Closed-model OCR

GPT-6 Astra and Gemini 4 Argon require provider-authorized endpoints with OpenAI-compatible Chat Completions, image input, and the requested deployments. Set the endpoint and model aliases provided by your account. The aliases below are benchmark labels, so endpoint model IDs must come from your provider. If a provider requires different generation parameters, adapt `ocr/closed.py`.

```sh
python -m pip install openai pillow
# TODO Set these in your local environment or secret manager.
export ASTRA_API_KEY=xxx
export ASTRA_BASE_URL=xxx
export ASTRA_MODEL_ID=xxx
export ARGON_API_KEY=xxx
export ARGON_BASE_URL=xxx
export ARGON_MODEL_ID=xxx

python -m ocr.run --model gpt6-astra --dataset "$DATA" --pixel-coordinates --output predictions/astra.jsonl
python -m ocr.run --model gemini4-argon --dataset "$DATA" --output predictions/argon.jsonl
```

Use `--pixel-coordinates` for Astra responses expressed in image pixels. Omit it for a deployment returning 0–1000 coordinates. Argon geometry normalization uses the response and text aspect estimates. The two adapters send the image and instruction, without the reference transcription. Live inference may differ from the archived snapshots due to model revisions, retries, and decoding behavior.

## OCR outputs

- PP-OCRv5, Qwen3-VL-8B, TextDART, GPT-6 Astra, Gemini 4 Argon, and the independent MonkeyOCR layout model save four-point polygons as eight numbers in the 0–1000 image coordinate frame. Qwen3-VL-8B emits rectangles, which the adapter expands to four corners.
- GOT-OCR-2.0, TextPecker, and MonkeyOCR recognition save text only. MonkeyOCR layout supplies its localization separately.
- TextDART, GPT-6 Astra, Gemini 4 Argon, and Qwen3-VL-8B are prompted to use `<#>`, `<###>`, and `<#####>` for character, word, and block defects. TextPecker's prompt requests `<#>` and `<###>`. PP-OCRv5, GOT-OCR-2.0, and MonkeyOCR use their native recognition paths without an explicit defect-marking instruction.

## Score predictions

Each prediction JSONL row contains `id`, `status`, and `regions`. Regions contain `recognized_text` and, when available, `quad` as eight normalized coordinates `[x1,y1,x2,y2,x3,y3,x4,y4]`. Each prediction file must cover every dataset ID exactly once. CTR and TSAP use all test images, including clean images. TRL also uses all test images when localization predictions are available. Error predictions are scored as empty.

```sh
python -m score.run --dataset "$DATA" --predictions predictions/qwen3-vl.jsonl --output scores/qwen3-vl.json
python -m score.run --dataset "$DATA" --predictions predictions/monkeyocr.jsonl \
  --layout-predictions predictions/monkey-layout.jsonl --output scores/monkeyocr.json
python -m score.run --dataset "$DATA" --predictions predictions/textpecker.jsonl \
  --text-only --output scores/textpecker.json
```

Use `--text-only` for GOT-OCR-2.0 and TextPecker. Use the independent MonkeyOCR layout predictions for its TRL results. The output reports English and Chinese separately, classified from the reference transcription. The metrics CTR and TSAP are designed in [TextPecker](https://huggingface.co/papers/2602.20903).

- **CTR** scores readable units on all images. Recall counts reference units present in the prediction. NED averages the normalized edit distances from reference units to their closest predicted units. Supplemental Precision counts each predicted readable unit that occurs in the same image's reference and divides by the total predicted readable units.
- **TSAP** counts explicit `<#>`, `<###>`, and `<#####>` markers as one unit each. The per-image count overlap contributes to micro precision, recall, and F1.
- **TRL** compares the unions of the reference and predicted polygons per image. It reports micro precision, recall, and F1 at IoU thresholds of 0.50 and 0.75. JSON uses `null` for unsupported localization.
