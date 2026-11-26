"""Single-image inference for the Community Fish Detector RF-DETR Nano model.

Usage:
    .venv\\Scripts\\python.exe predict.py --image repo\\test-images\\<name>.jpg

The official 0.005 confidence threshold is kept as the detection threshold.
Boxes drawn on the image (and the separately labelled "readable" count) use
0.25, matching the official visualization script; at 0.005 the 300-query head
saturates and the image becomes unreadable.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cfd_common import (
    OFFICIAL_THRESHOLD,
    OUTPUTS_DIR,
    VISUALIZATION_THRESHOLD,
    count_at_threshold,
    detections_to_records,
    ensure_directories,
    load_cfd_model,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect fish in one image with the official CFD RF-DETR Nano model."
    )
    parser.add_argument("--image", required=True, help="Path to one image file")
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to the local .pth checkpoint (default: models/<official name>)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=OFFICIAL_THRESHOLD,
        help=f"Detection threshold (official default: {OFFICIAL_THRESHOLD})",
    )
    parser.add_argument(
        "--display-threshold",
        type=float,
        default=VISUALIZATION_THRESHOLD,
        help=f"Threshold for drawn boxes/readable count (default: {VISUALIZATION_THRESHOLD})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUTS_DIR),
        help="Directory for annotated image and JSON",
    )
    return parser.parse_args()


def draw_annotations(
    image_bgr: np.ndarray,
    records: list[dict],
    display_threshold: float,
    official_threshold: float,
    raw_count: int,
) -> np.ndarray:
    canvas = image_bgr.copy()
    shown = [record for record in records if record["confidence"] >= display_threshold]

    for record in sorted(shown, key=lambda item: item["confidence"]):
        x1, y1, x2, y2 = (int(round(v)) for v in record["bbox_xyxy_px"])
        confidence = record["confidence"]
        if confidence >= 0.5:
            color = (0, 220, 0)
        elif confidence >= 0.35:
            color = (0, 220, 220)
        else:
            color = (0, 140, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"fish {confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1 - 6, th + 4)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    banner = (
        f"fish (>={display_threshold:g}): {len(shown)}   "
        f"raw (>={official_threshold:g}): {raw_count}"
    )
    (bw, bh), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(canvas, (0, 0), (bw + 20, bh + 18), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        banner,
        (10, bh + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def main() -> None:
    args = parse_args()
    ensure_directories()
    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    model, metadata = load_cfd_model(args.weights)
    model_load_sec = time.time() - started

    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    infer_started = time.time()
    detections = model.predict(image, threshold=args.threshold)
    infer_sec = time.time() - infer_started

    records = detections_to_records(detections, image.width, image.height)
    raw_count = count_at_threshold(records, args.threshold)
    display_count = count_at_threshold(records, args.display_threshold)

    annotated = draw_annotations(
        cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR),
        records,
        args.display_threshold,
        args.threshold,
        raw_count,
    )

    stem = image_path.stem
    annotated_path = output_dir / f"{stem}_annotated.jpg"
    json_path = output_dir / f"{stem}_detections.json"
    if not cv2.imwrite(str(annotated_path), annotated):
        raise RuntimeError(f"Failed to write annotated image: {annotated_path}")

    payload = {
        "schema_version": "1.0",
        "image": {
            "path": str(image_path),
            "filename": image_path.name,
            "width": int(width),
            "height": int(height),
        },
        "model": metadata,
        "thresholds": {
            "official_inference": args.threshold,
            "visualization": args.display_threshold,
        },
        "fish_count": raw_count,
        "fish_count_official_threshold": raw_count,
        "fish_count_visualized": display_count,
        "detections_total": len(records),
        "detections": records,
        "timing": {
            "model_load_sec": round(model_load_sec, 3),
            "inference_sec": round(infer_sec, 3),
            "total_sec": round(time.time() - started, 3),
        },
        "outputs": {
            "annotated_image": str(annotated_path),
            "detections_json": str(json_path),
        },
        "notes": {
            "single_class": "Only the class 'fish' exists. No species classification.",
            "threshold_caveat": (
                "At the official 0.005 threshold the 300-query detector saturates; "
                "fish_count_official_threshold is therefore not a usable fish "
                "population count. fish_count_visualized uses 0.25, matching the "
                "official visualization script."
            ),
        },
    }
    write_json(json_path, payload)

    print(f"Image: {image_path}")
    print(f"Size: {width} x {height}")
    print(f"Model: {metadata['model_type']} @ {metadata['image_size']} on {metadata['device']}")
    print(f"Threshold {args.threshold:g}: {raw_count} detections")
    print(f"Threshold {args.display_threshold:g} (drawn): {display_count} boxes")
    print(f"Annotated image: {annotated_path}")
    print(f"Detections JSON: {json_path}")
    print(f"Model load: {model_load_sec:.2f}s, inference: {infer_sec:.2f}s")


if __name__ == "__main__":
    main()
