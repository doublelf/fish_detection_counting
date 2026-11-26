"""Video inference for the Community Fish Detector RF-DETR Nano model.

Two selectable modes:

* ``--mode sampled`` (default): the official Community Fish Detector default.
  One sample per ``--time-sample`` seconds (1.0 s), converted by the official
  MegaDetector logic to ``int(seconds * fps)`` frames.  For a 29.97 fps video
  this is every 29th frame.
* ``--mode all``: detect every decoded frame, for users who explicitly want a
  full-frame scan.  This is *not* the official default and is slower.

Both modes stream frames through OpenCV and never load the whole video into
memory.  Outputs are separated by mode so one run cannot overwrite the other.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from cfd_common import (
    FRAMES_ALL_DIR,
    FRAMES_DIR,
    OFFICIAL_SECONDS_PER_VIDEO_FRAME,
    OFFICIAL_THRESHOLD,
    OUTPUTS_DIR,
    RESULTS_DIR,
    VISUALIZATION_THRESHOLD,
    count_at_threshold,
    detections_to_records,
    ensure_directories,
    load_cfd_model,
    write_json,
)
from predict import draw_annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect and count fish in a video. Default: official 1 fps sampling; "
            "use --mode all for every-frame detection."
        )
    )
    parser.add_argument(
        "--video",
        default=str(
            Path("repo")
            / "test-images"
            / "3883897-hd_1920_1080_30fps.mp4"
        ),
        help="Path to the input video",
    )
    parser.add_argument("--weights", default=None, help="Local .pth checkpoint")
    parser.add_argument(
        "--mode",
        choices=("sampled", "all"),
        default="sampled",
        help=(
            "sampled = official 1-second sampling (default); "
            "all = detect every frame (not the official default)"
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=OFFICIAL_THRESHOLD,
        help=f"Official detection threshold (default: {OFFICIAL_THRESHOLD})",
    )
    parser.add_argument(
        "--display-threshold",
        type=float,
        default=VISUALIZATION_THRESHOLD,
        help=f"Box/readable-count threshold (default: {VISUALIZATION_THRESHOLD})",
    )
    parser.add_argument(
        "--time-sample",
        type=float,
        default=OFFICIAL_SECONDS_PER_VIDEO_FRAME,
        help=(
            "Sampling interval in seconds for --mode sampled "
            f"(official default: {OFFICIAL_SECONDS_PER_VIDEO_FRAME})"
        ),
    )
    parser.add_argument(
        "--save-frames",
        type=int,
        default=5,
        help="Number of evenly spaced annotated frames to save (default: 5)",
    )
    parser.add_argument(
        "--output-video",
        default=None,
        help=(
            "Optional annotated video path. Defaults: "
            "outputs/<stem>_annotated.mp4 (sampled) or "
            "outputs/<stem>_annotated_allframes.mp4 (all)"
        ),
    )
    return parser.parse_args()


def probe_video(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(
            f"Invalid video metadata: fps={fps}, frames={frame_count}, "
            f"size={width}x{height}"
        )
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": frame_count / fps,
    }


def choose_saved_positions(total: int, requested: int) -> set[int]:
    if requested <= 0 or total <= 0:
        return set()
    requested = min(requested, total)
    return {int(round(value)) for value in np.linspace(0, total - 1, requested)}


def add_video_banner(
    canvas: np.ndarray,
    sequence_index: int,
    sequence_total: int,
    time_sec: float,
    readable_count: int,
    raw_count: int,
    mode: str,
) -> np.ndarray:
    label = "sample" if mode == "sampled" else "frame"
    text = (
        f"{label} {sequence_index}/{sequence_total}  t={time_sec:.3f}s  "
        f"fish(>={VISUALIZATION_THRESHOLD:g})={readable_count}  "
        f"raw(>={OFFICIAL_THRESHOLD:g})={raw_count}"
    )
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y0 = canvas.shape[0] - th - 20
    cv2.rectangle(canvas, (0, y0 - 8), (tw + 20, canvas.shape[0]), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        text,
        (10, canvas.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def summarize(counts: list[int], elapsed: list[float]) -> dict[str, Any]:
    processed = len(counts)
    frames_with_fish = sum(1 for value in counts if value > 0)
    if processed == 0:
        return {
            "processed_frames": 0,
            "sampled_frames": 0,
            "frames_with_fish": 0,
            "frames_with_fish_ratio": 0.0,
            "fish_count_mean": 0.0,
            "fish_count_max": 0,
            "total_elapsed_sec": 0.0,
            "mean_elapsed_per_frame_sec": 0.0,
        }
    return {
        "processed_frames": processed,
        # Kept as a compatibility alias for the original sampled-mode schema.
        "sampled_frames": processed,
        "frames_with_fish": frames_with_fish,
        "frames_with_fish_ratio": round(frames_with_fish / processed, 4),
        "fish_count_mean": round(sum(counts) / processed, 3),
        "fish_count_max": max(counts),
        "total_elapsed_sec": round(sum(elapsed), 3),
        "mean_elapsed_per_frame_sec": round(sum(elapsed) / processed, 3),
    }


def main() -> None:
    args = parse_args()
    ensure_directories()
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if args.mode == "sampled" and args.time_sample <= 0:
        raise ValueError("--time-sample must be > 0 in sampled mode")
    if args.mode == "all" and args.time_sample != OFFICIAL_SECONDS_PER_VIDEO_FRAME:
        print("Note: --time-sample is ignored in --mode all.")

    metadata = probe_video(video_path)

    from megadetector.detection.video_utils import (
        _filename_to_frame_number,
        run_callback_on_frames,
    )

    if args.mode == "sampled":
        # Official conversion: int(seconds * fps), minimum 1.  Pass a negative
        # interval so MegaDetector itself performs the conversion.
        every_n_frames = max(1, int(args.time_sample * metadata["fps"]))
        processed_frame_numbers = list(
            range(0, metadata["frame_count"], every_n_frames)
        )
        callback_every_n_frames: int | float = -float(args.time_sample)
        output_fps = 1.0 / args.time_sample
        time_sample_effective = args.time_sample
        output_video = (
            Path(args.output_video).expanduser().resolve()
            if args.output_video
            else OUTPUTS_DIR / f"{video_path.stem}_annotated.mp4"
        )
        frames_dir = FRAMES_DIR
        csv_path = RESULTS_DIR / "video_counts.csv"
        summary_path = RESULTS_DIR / "video_summary.json"
        frame_label = "sample"
        interval_note = (
            f"official {args.time_sample:g}s sampling -> every "
            f"{every_n_frames} frames"
        )
    else:
        every_n_frames = 1
        processed_frame_numbers = list(range(metadata["frame_count"]))
        callback_every_n_frames = 1
        output_fps = metadata["fps"]
        time_sample_effective = 1.0 / metadata["fps"]
        output_video = (
            Path(args.output_video).expanduser().resolve()
            if args.output_video
            else OUTPUTS_DIR / f"{video_path.stem}_annotated_allframes.mp4"
        )
        frames_dir = FRAMES_ALL_DIR
        csv_path = RESULTS_DIR / "video_counts_allframes.csv"
        summary_path = RESULTS_DIR / "video_summary_allframes.json"
        frame_label = "frame"
        interval_note = "every decoded frame (--mode all, not the official default)"

    processed_total = len(processed_frame_numbers)
    saved_positions = choose_saved_positions(processed_total, args.save_frames)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (metadata["width"], metadata["height"]),
    )
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter could not create {output_video}")

    started = time.time()
    model, model_metadata = load_cfd_model(args.weights)
    model_load_sec = time.time() - started

    rows: list[dict[str, Any]] = []
    frame_times: list[float] = []
    saved_paths: list[str] = []

    def callback(image_rgb: np.ndarray, frame_id: str) -> dict[str, Any]:
        frame_started = time.time()
        frame_number = _filename_to_frame_number(frame_id)
        sequence_index = len(rows) + 1
        time_sec = frame_number / metadata["fps"]

        image = Image.fromarray(image_rgb)
        detections = model.predict(image, threshold=args.threshold)
        records = detections_to_records(detections, image.width, image.height)
        raw_count = count_at_threshold(records, args.threshold)
        readable_count = count_at_threshold(records, args.display_threshold)

        canvas = draw_annotations(
            cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
            records,
            args.display_threshold,
            args.threshold,
            raw_count,
        )
        canvas = add_video_banner(
            canvas,
            sequence_index,
            processed_total,
            time_sec,
            readable_count,
            raw_count,
            args.mode,
        )
        writer.write(canvas)

        saved_frame = None
        if (sequence_index - 1) in saved_positions:
            saved_frame = (
                frames_dir
                / (
                    f"{frame_label}_{sequence_index:02d}_f{frame_number:06d}_"
                    f"t{time_sec:.3f}s_fish{readable_count}.png"
                )
            )
            if not cv2.imwrite(str(saved_frame), canvas):
                raise RuntimeError(f"Failed to write sample frame: {saved_frame}")
            saved_paths.append(str(saved_frame))

        elapsed = time.time() - frame_started
        frame_times.append(elapsed)
        row = {
            "sample_index": sequence_index,
            "frame_number": frame_number,
            "time_sec": round(time_sec, 3),
            "fish_count": raw_count,
            "fish_count_conf_ge_0.25": readable_count,
            "elapsed_sec": round(elapsed, 3),
            "saved_frame": str(saved_frame) if saved_frame else "",
        }
        rows.append(row)
        print(
            f"[{sequence_index}/{processed_total}] {frame_label} {frame_number} "
            f"t={time_sec:.3f}s raw={raw_count} readable={readable_count} "
            f"({elapsed:.2f}s)",
            flush=True,
        )
        return row

    try:
        run_callback_on_frames(
            input_video_file=str(video_path),
            frame_callback=callback,
            every_n_frames=callback_every_n_frames,
            verbose=False,
            allow_empty_videos=False,
        )
    finally:
        writer.release()

    if not output_video.is_file() or output_video.stat().st_size == 0:
        raise RuntimeError(f"Annotated video was not written: {output_video}")

    total_elapsed = time.time() - started
    raw_counts = [row["fish_count"] for row in rows]
    readable_counts = [row["fish_count_conf_ge_0.25"] for row in rows]
    raw_summary = summarize(raw_counts, frame_times)
    readable_summary = summarize(readable_counts, frame_times)

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "sample_index",
            "frame_number",
            "time_sec",
            "fish_count",
            "fish_count_conf_ge_0.25",
            "elapsed_sec",
            "saved_frame",
        ]
        csv_writer = csv.DictWriter(handle, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    summary = {
        "schema_version": "1.1",
        "mode": args.mode,
        "video": {
            "path": str(video_path),
            "filename": video_path.name,
            **metadata,
        },
        "sampling": {
            "mode": args.mode,
            "interval_note": interval_note,
            "official_default_time_sample_sec": OFFICIAL_SECONDS_PER_VIDEO_FRAME,
            "requested_time_sample_sec": args.time_sample,
            "effective_time_sample_sec": round(time_sample_effective, 6),
            "every_n_frames": every_n_frames,
            "formula": (
                "int(time_sample_sec * fps), minimum 1"
                if args.mode == "sampled"
                else "every frame (mode=all; not the official default)"
            ),
            "processed_frames": raw_summary["processed_frames"],
            "first_frame_number": processed_frame_numbers[0],
            "last_frame_number": processed_frame_numbers[-1],
            "sampling_is_not_tracking": (
                "Counts are per processed frame. The same fish can be counted in "
                "multiple frames; this is not a unique fish population count."
            ),
        },
        "thresholds": {
            "official_inference": args.threshold,
            "visualization_and_readable_count": args.display_threshold,
        },
        "model": model_metadata,
        "processed_frames": raw_summary["processed_frames"],
        # Compatibility alias: in sampled mode this equals the sample count;
        # in all mode it equals every decoded frame count.
        "sampled_frames": raw_summary["sampled_frames"],
        "frames_with_fish": raw_summary["frames_with_fish"],
        "frames_with_fish_ratio": raw_summary["frames_with_fish_ratio"],
        "fish_count_mean": raw_summary["fish_count_mean"],
        "fish_count_max": raw_summary["fish_count_max"],
        "total_elapsed_sec": round(total_elapsed, 3),
        "mean_elapsed_per_frame_sec": raw_summary["mean_elapsed_per_frame_sec"],
        "timing": {
            "model_load_sec": round(model_load_sec, 3),
            "sum_per_frame_sec": raw_summary["total_elapsed_sec"],
            "total_wall_sec": round(total_elapsed, 3),
            "mean_per_frame_sec": raw_summary["mean_elapsed_per_frame_sec"],
        },
        "counts_at_official_threshold": raw_summary,
        "counts_readable_0.25": readable_summary,
        "outputs": {
            "annotated_video": str(output_video),
            "counts_csv": str(csv_path),
            "sample_frames": saved_paths,
        },
        "notes": {
            "single_class": "Only 'fish' exists; no species classification.",
            "mode": (
                "sampled = official 1-second interval; all = every decoded frame. "
                "Both are detection counts, not tracking."
            ),
            "threshold_caveat": (
                "The official 0.005 threshold is retained as fish_count. At this "
                "threshold the 300-query head saturates, so fish_count is a raw "
                "detection count, not a usable fish population estimate. "
                "fish_count_conf_ge_0.25 is the separately-labelled readable count "
                "used for drawn boxes."
            ),
            "video_count_meaning": (
                "Per-frame detection count, not tracking, not unique fish total."
            ),
        },
    }
    write_json(summary_path, summary)

    print(f"Video: {video_path}")
    print(f"Mode: {args.mode} ({interval_note})")
    print(f"Processed frames: {processed_total}")
    print(
        f"Official-threshold counts: mean={raw_summary['fish_count_mean']}, "
        f"max={raw_summary['fish_count_max']}"
    )
    print(
        f"Readable (>=0.25) counts: mean={readable_summary['fish_count_mean']}, "
        f"max={readable_summary['fish_count_max']}"
    )
    print(f"Annotated video: {output_video}")
    print(f"Counts CSV: {csv_path}")
    print(f"Summary JSON: {summary_path}")
    print(f"Saved sample frames: {len(saved_paths)}")
    print(f"Total wall time: {total_elapsed:.2f}s")


if __name__ == "__main__":
    main()
