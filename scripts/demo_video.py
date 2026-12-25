"""Stream a tennis reconstruction demo from a source clip and results.json."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from tennis3d.demo import _title_banner, _zoom_inset, compose_frame, make_context


def _frame_range(value):
    try:
        begin, end = value.split(":")
        begin, end = int(begin or 0), int(end) if end else None
        if begin >= 0 and (end is None or end > begin):
            return begin, end
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected start:stop with 0 <= start < stop")


def _size(value):
    try:
        width, height = map(int, value.lower().split("x"))
        if min(width, height) >= 2 and not (width % 2 or height % 2):
            return width, height
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT with positive even dimensions")


def _slowmo(value):
    try:
        start, stop, repeats = value.split(":")
        start, stop, repeats = float(start), float(stop), int(repeats)
        if 0 <= start < stop and math.isfinite(stop) and repeats >= 1:
            return start, stop, repeats
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected t0:t1:k with 0 <= t0 < t1 and integer k >= 1")


def _mux(ffmpeg, video, wav, output, audio_start, duration):
    command = [
        ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(video),
        "-ss", str(audio_start), "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-t", str(duration), str(output),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)


def _write_frames(capture, writer, fps, args, ctx):
    begin, end = args.frames
    for _ in range(begin):
        if not capture.grab():
            return 0
    index, written = begin, 0
    title_frames = math.ceil(3 * fps) if args.title else 0
    while end is None or index < end:
        ok, source = capture.read()
        if not ok:
            break
        src_rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
        frame = compose_frame(src_rgb, index, ctx)
        repeats = 1
        t = index / fps
        if args.slowmo and args.slowmo[0] <= t < args.slowmo[1]:
            _zoom_inset(frame, src_rgb, index, ctx)
            repeats = args.slowmo[2]
        titled = min(repeats, max(0, title_frames - written))
        if titled:
            banner_frame = frame.copy() if titled < repeats else frame
            _title_banner(banner_frame, args.title, ctx)
            encoded = cv2.cvtColor(banner_frame, cv2.COLOR_RGB2BGR)
            for _ in range(titled):
                writer.write(encoded)
        if titled < repeats:
            encoded = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            for _ in range(repeats - titled):
                writer.write(encoded)
        written += repeats
        index += 1
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--method", choices=("B", "C", "H"), default="H")
    parser.add_argument("--frames", type=_frame_range, default=(0, None),
                        help="half-open zero-based source frame range")
    parser.add_argument("--size", type=_size, default=(1920, 1080))
    parser.add_argument("--slowmo", type=_slowmo, help="t0:t1:k in source seconds")
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--title")
    args = parser.parse_args(argv)

    for path in (args.video, args.results, args.wav):
        if path is not None and (
            args.out.resolve() == path.resolve()
            or (args.out.exists() and path.exists() and args.out.samefile(path))
        ):
            parser.error("--out must be different from the input files")
    if not args.out.suffix:
        parser.error("--out needs a video container extension such as .mp4")
    if args.wav and args.slowmo:
        print("Audio dropped because --slowmo is active.", flush=True)
    ffmpeg = shutil.which("ffmpeg") if args.wav and not args.slowmo else None
    if args.wav and not args.slowmo and ffmpeg is None:
        print("ffmpeg unavailable. Writing video only.", flush=True)
    if ffmpeg and not args.wav.is_file():
        parser.error(f"could not open WAV {args.wav}")

    started = perf_counter()
    cv2.setNumThreads(2)
    try:
        results = json.loads(args.results.read_text(encoding="utf-8"))
        ctx = make_context(results, args.method, args.size)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(args.video))
        try:
            if not capture.isOpened():
                parser.error(f"could not open video {args.video}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                parser.error("source video must have a positive finite frame rate")
            with TemporaryDirectory(prefix=".demo-", dir=args.out.parent) as work:
                video = Path(work) / ("video" + args.out.suffix)
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, args.size)
                try:
                    if not writer.isOpened():
                        parser.error(f"could not open video writer for {args.out}")
                    written = _write_frames(capture, writer, fps, args, ctx)
                finally:
                    writer.release()
                if not written:
                    parser.error("the selected video range has no decodable frames")
                if ffmpeg:
                    muxed = Path(work) / ("audio" + args.out.suffix)
                    try:
                        _mux(ffmpeg, video, args.wav, muxed, args.frames[0] / fps, written / fps)
                    except (OSError, subprocess.CalledProcessError) as error:
                        detail = getattr(error, "stderr", None) or str(error)
                        print(f"Audio mux failed. Writing video only. {detail.strip()}",
                              file=sys.stderr)
                    else:
                        video = muxed
                video.replace(args.out)
        finally:
            capture.release()
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        parser.error(str(error))
    print(f"Wrote {written} frames in {perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
