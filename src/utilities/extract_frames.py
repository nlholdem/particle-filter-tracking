#!/usr/bin/env python3
"""
extract_frames.py - Split video files into individual image frames.

Requires OpenCV:
    pip install opencv-python

Examples:
    # Every frame of one video -> ./frames/<video_name>/frame_000001.png
    python extract_frames.py video.mp4

    # Several videos, JPEG output, custom folder
    python extract_frames.py a.mp4 b.mov -o out --format jpg

    # Every 10th frame, only between 5s and 20s
    python extract_frames.py video.mp4 --every 10 --start 5 --end 20

    # Roughly 2 frames per second, whatever the source frame rate
    python extract_frames.py video.mp4 --fps 2

    # Every video in a folder
    python extract_frames.py ./videos/
"""

import argparse
import sys
from pathlib import Path

try:
    import cv2
except ImportError:
    sys.exit("OpenCV is not installed. Run: pip install opencv-python")

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg"}


def collect_videos(inputs):
    """Expand the input arguments into a list of video files."""
    videos = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            videos.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTS))
        elif p.is_file():
            videos.append(p)
        else:
            print(f"Skipping '{item}': not found", file=sys.stderr)
    return videos


def extract_frames(video_path, out_dir, fmt="png", every=1, target_fps=None,
                   start=None, end=None, quality=95, quiet=False):
    """Extract frames from one video. Returns the number of frames saved."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open {video_path}", file=sys.stderr)
        return 0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    # --fps overrides --every: pick a step that approximates the target rate
    if target_fps:
        every = max(1, round(src_fps / target_fps))

    start_frame = int(start * src_fps) if start else 0
    end_frame = int(end * src_fps) if end else None
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    out_dir.mkdir(parents=True, exist_ok=True)

    params = []
    if fmt in ("jpg", "jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif fmt == "webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]

    idx = start_frame
    saved = 0
    pad = max(6, len(str(total)))

    while True:
        if end_frame is not None and idx >= end_frame:
            break
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - start_frame) % every == 0:
            name = out_dir / f"frame_{idx:0{pad}d}.{fmt}"
            if cv2.imwrite(str(name), frame, params):
                saved += 1
            else:
                print(f"Failed to write {name}", file=sys.stderr)
        idx += 1
        if not quiet and total and idx % 100 == 0:
            print(f"\r  {video_path.name}: {idx}/{total} frames read, {saved} saved",
                  end="", flush=True)

    cap.release()
    if not quiet:
        print(f"\r  {video_path.name}: done - {saved} frames saved to {out_dir}" + " " * 10)
    return saved


def main():
    ap = argparse.ArgumentParser(description="Split video files into individual frames.")
    ap.add_argument("inputs", nargs="+", help="Video files and/or folders containing videos")
    ap.add_argument("-o", "--output", default="frames",
                    help="Output folder (default: ./frames). Each video gets its own subfolder.")
    ap.add_argument("-f", "--format", default="png", choices=["png", "jpg", "jpeg", "bmp", "webp", "tiff"],
                    help="Image format (default: png)")
    ap.add_argument("-n", "--every", type=int, default=1, help="Save every Nth frame (default: 1)")
    ap.add_argument("--fps", type=float, help="Save roughly this many frames per second (overrides --every)")
    ap.add_argument("--start", type=float, help="Start time in seconds")
    ap.add_argument("--end", type=float, help="End time in seconds")
    ap.add_argument("-q", "--quality", type=int, default=95, help="JPEG/WebP quality 1-100 (default: 95)")
    ap.add_argument("--flat", action="store_true",
                    help="Write frames straight into the output folder instead of per-video subfolders")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = ap.parse_args()

    if args.every < 1:
        ap.error("--every must be 1 or more")

    videos = collect_videos(args.inputs)
    if not videos:
        sys.exit("No video files found.")

    out_root = Path(args.output)
    grand_total = 0
    for v in videos:
        out_dir = out_root if args.flat and len(videos) == 1 else out_root / v.stem
        grand_total += extract_frames(v, out_dir, args.format, args.every, args.fps,
                                      args.start, args.end, args.quality, args.quiet)

    print(f"Finished: {grand_total} frames from {len(videos)} video(s).")


if __name__ == "__main__":
    main()