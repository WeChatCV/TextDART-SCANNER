"""Native OCR adapters for PP-OCRv5 and MonkeyOCR Structure."""
from pathlib import Path


def pixel_quad(values, image_size):
    return [min(1000.0, max(0.0, 1000 * float(value) / image_size[i % 2]))
            for i, value in enumerate(values)]


def rectangle(values):
    x1, y1, x2, y2 = values
    if not x1 < x2 or not y1 < y2:
        raise ValueError("Expected a positive-area xyxy rectangle")
    return [x1, y1, x2, y1, x2, y2, x1, y2]


def ppocr(args):
    from huggingface_hub import snapshot_download
    from paddleocr import PaddleOCR

    def checkpoint(name):
        return str(Path(args.model_path) / name) if args.model_path else snapshot_download(f"PaddlePaddle/{name}")

    model = PaddleOCR(
        device=args.device, lang="ch",
        text_detection_model_name="PP-OCRv5_server_det",
        text_detection_model_dir=checkpoint("PP-OCRv5_server_det"),
        text_recognition_model_name="PP-OCRv5_server_rec",
        text_recognition_model_dir=checkpoint("PP-OCRv5_server_rec"),
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False, text_det_limit_side_len=960,
        text_det_limit_type="max", text_det_thresh=0.5, text_det_box_thresh=0.6,
    )

    def predict(image, _):
        import numpy as np

        (result,) = list(model.predict(np.asarray(image)[:, :, ::-1].copy()))
        return [dict(recognized_text=text, quad=pixel_quad(poly.ravel(), image.size))
                for text, poly in zip(result["rec_texts"], result["rec_polys"], strict=True)]

    return predict


def monkey_layout(args):
    from doclayout_yolo import YOLOv10
    from huggingface_hub import hf_hub_download

    filename = "Structure/doclayout_yolo_docstructbench_imgsz1280_2501.pt"
    path = args.model_path or hf_hub_download("echo840/MonkeyOCR", filename)
    model = YOLOv10(path)
    text_categories = {0, 1, 2, 4, 6, 7, 9}

    def predict(image, _):
        (result,) = model.predict(image, imgsz=1280, conf=0.10, iou=0.45,
                                  verbose=False, device=args.device)
        return [dict(recognized_text="", quad=pixel_quad(rectangle(box), image.size))
                for box, category in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), strict=True)
                if int(category) in text_categories]

    return predict
