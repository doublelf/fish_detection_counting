"""Shared inference helpers for the Community Fish Detector (CFD) RF-DETR Nano.

This project is inference-only.  It intentionally wraps the official
``repo/rf_detr_batch_inference.py`` module instead of reimplementing model
loading, preprocessing, or MegaDetector-format conversion.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

# Keep the project usable from any current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
REPO_DIR = PROJECT_ROOT / "repo"
WEIGHTS_DIR = PROJECT_ROOT / "models"
DEFAULT_WEIGHTS = (
    WEIGHTS_DIR
    / "cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth"
)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_DIR = PROJECT_ROOT / "results"
FRAMES_DIR = RESULTS_DIR / "frames"
FRAMES_ALL_DIR = RESULTS_DIR / "frames_allframes"

# Official defaults from repo/rf_detr_batch_inference.py.
OFFICIAL_THRESHOLD = 0.005
OFFICIAL_SECONDS_PER_VIDEO_FRAME = 1.0

# The official test/visualization script uses 0.25 when drawing boxes
# (test_community_fish_detector.py, visualize_detector_output).  At the official
# 0.005 inference threshold the 300-query head saturates, so 0.25 is also used
# for a separately-labelled "readable" count.  It never replaces the official
# 0.005 result.
VISUALIZATION_THRESHOLD = 0.25

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

# Ensure no Hugging Face / Transformers network access happens during load.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def resolve_weights(path: str | Path | None = None) -> Path:
    """Resolve and validate the manually-downloaded local checkpoint."""
    candidate = Path(path).expanduser() if path else DEFAULT_WEIGHTS
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    if not candidate.is_file():
        raise FileNotFoundError(
            "Local RF-DETR Nano checkpoint not found:\n"
            f"  {candidate}\n"
            "Place the manually downloaded 116 MB .pth file there. "
            "This project never downloads weights."
        )
    size_mb = candidate.stat().st_size / (1024 * 1024)
    if size_mb < 50:
        raise ValueError(
            f"Checkpoint looks too small ({size_mb:.1f} MB): {candidate}. "
            "Expected approximately 116 MB."
        )
    return candidate


@contextmanager
def no_weight_download() -> Iterator[None]:
    """Hard-disable rfdetr's weight downloader for the duration of model load.

    ``rfdetr`` calls ``download_pretrain_weights()`` during construction.  When
    the checkpoint already exists that function returns without network access,
    but we replace ``_download_file`` with a raising stub so an accidental
    download is loud and impossible.
    """
    from rfdetr.assets import model_weights as mw

    original = getattr(mw, "_download_file", None)
    if original is None:
        raise RuntimeError("Unexpected rfdetr version: _download_file is missing")

    def _blocked_download(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(
            "Automatic weight download is disabled by this project. "
            "Use the local checkpoint passed to load_cfd_model()."
        )

    mw._download_file = _blocked_download
    try:
        yield
    finally:
        mw._download_file = original


def load_cfd_model(
    weights: str | Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load the official RF-DETR Nano detector through the official loader.

    Returns ``(model, metadata)`` where metadata is JSON-serializable and is
    reused in output files.
    """
    checkpoint = resolve_weights(weights)

    # Imported lazily so importing this module stays cheap.
    from rf_detr_batch_inference import load_model  # official repo module

    with no_weight_download():
        info = load_model(
            str(checkpoint),
            image_size=None,
            optimize_for_inference=False,
            batch_size=1,
        )

    class_names = list(info["model"].class_names)
    if class_names != ["fish"]:
        raise RuntimeError(
            f"Expected the single class ['fish'], got {class_names!r}. "
            "This project must not be used for species classification."
        )

    metadata = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "model_type": info["model_type"],
        "image_size": int(info["image_size"]),
        "class_names": class_names,
        "optimized_for_inference": bool(info["optimized_for_inference"]),
        "device": str(info["model"].model.device),
        "official_inference_threshold": OFFICIAL_THRESHOLD,
        "visualization_threshold": VISUALIZATION_THRESHOLD,
    }
    return info["model"], metadata


def detections_to_records(
    detections: Any,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    """Convert a supervision Detections object to JSON-friendly records.

    Both pixel ``xyxy`` and the official normalized ``xywh`` are stored.  The
    normalized values come from the official converter so the coordinate
    convention is identical to MegaDetector output.
    """
    from rf_detr_batch_inference import convert_detections_to_md_format

    md = convert_detections_to_md_format(detections, image_width, image_height)
    records: list[dict[str, Any]] = []
    for index, (item, xyxy, conf) in enumerate(
        zip(md, detections.xyxy, detections.confidence)
    ):
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        records.append(
            {
                "index": index,
                "category": "fish",
                "class_id": 0,
                "confidence": round(float(conf), 6),
                "bbox_xyxy_px": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2),
                ],
                "bbox_norm_xywh": item["bbox"],
            }
        )
    records.sort(key=lambda record: record["confidence"], reverse=True)
    for rank, record in enumerate(records):
        record["rank"] = rank
    return records


def count_at_threshold(records: list[dict[str, Any]], threshold: float) -> int:
    return sum(1 for record in records if record["confidence"] >= threshold)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def ensure_directories() -> None:
    for directory in (OUTPUTS_DIR, RESULTS_DIR, FRAMES_DIR, FRAMES_ALL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
