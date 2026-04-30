#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

import cv2
import numpy as np

RAW_DEVICE = "/dev/video0"
RAW_PIXFMT = "BG10"
SENSOR_SUBDEV_DEFAULT = "/dev/v4l-subdev2"
MODE5_SENSOR_FPS = 800
MODE5_VBLANK = 31
MODE5_W = 160
MODE5_H = 100


def kill_stale_capture():
    subprocess.run(["pkill", "-f", "v4l2-ctl.*stream-to"], capture_output=True)
    time.sleep(0.2)


def find_ov9281_subdev() -> str:
    import glob
    for name_path in sorted(glob.glob("/sys/class/video4linux/v4l-subdev*/name")):
        try:
            with open(name_path, "r", encoding="utf-8") as f:
                if "ov9281" in f.read().strip().lower():
                    node = os.path.basename(os.path.dirname(name_path))
                    return f"/dev/{node}"
        except OSError:
            continue
    return ""


def set_sensor_mode(sensor_subdev: str, sensor_fps: int, vblank: int):
    subprocess.run(["v4l2-ctl", "-d", sensor_subdev, f"--set-subdev-fps=pad=0,fps={sensor_fps}"], capture_output=True)
    subprocess.run(["v4l2-ctl", "-d", sensor_subdev, f"--set-ctrl=vertical_blanking={vblank}"], capture_output=True)


def query_video_layout(device: str, pixfmt: str, width: int, height: int):
    min_stride = (width * 10 + 7) // 8
    min_size = min_stride * height
    try:
        out = subprocess.check_output([
            "v4l2-ctl", "-d", device,
            f"--set-fmt-video=width={width},height={height},pixelformat={pixfmt}",
            "--get-fmt-video",
        ], text=True, timeout=5)
        m_stride = re.search(r"Bytes per Line\s*:\s*(\d+)", out)
        m_size = re.search(r"Size Image\s*:\s*(\d+)", out)
        m_wh = re.search(r"Width/Height\s*:\s*(\d+)\s*/\s*(\d+)", out)
        stride = int(m_stride.group(1)) if m_stride else min_stride
        sizeimage = int(m_size.group(1)) if m_size else min_size
        cap_w = int(m_wh.group(1)) if m_wh else width
        cap_h = int(m_wh.group(2)) if m_wh else height
        return max(stride, min_stride), max(sizeimage, min_size), cap_w, cap_h
    except Exception:
        return min_stride, min_size, width, height


def start_capture(device: str, pixfmt: str, width: int, height: int) -> subprocess.Popen:
    return subprocess.Popen([
        "v4l2-ctl", "-d", device,
        f"--set-fmt-video=width={width},height={height},pixelformat={pixfmt}",
        "--stream-mmap", "--stream-to=-",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)


def read_exact_fd(fd: int, nbytes: int) -> bytes:
    chunks = []
    rem = nbytes
    while rem > 0:
        c = os.read(fd, rem)
        if not c:
            break
        chunks.append(c)
        rem -= len(c)
    return b"".join(chunks)


def unpack_raw10(data: bytes, width: int, height: int, stride: int) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8).reshape(height, stride)
    line_bytes = width * 10 // 8
    groups = raw[:, :line_bytes].reshape(height, width // 4, 5)
    b0, b1, b2, b3, b4 = [groups[:, :, i].astype(np.uint16) for i in range(5)]
    p0 = ((b0 | ((b1 & 0x03) << 8)) >> 2).astype(np.uint8)
    p1 = (((b1 >> 2) | ((b2 & 0x0F) << 6)) >> 2).astype(np.uint8)
    p2 = (((b2 >> 4) | ((b3 & 0x3F) << 4)) >> 2).astype(np.uint8)
    p3 = (((b3 >> 6) | (b4 << 2)) >> 2).astype(np.uint8)
    return np.stack([p0, p1, p2, p3], axis=-1).reshape(height, width)


def load_tau(args) -> float:
    if args.tau_file:
        with open(args.tau_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return float(data["tau"])
    if args.tau is None:
        raise ValueError("Provide either --tau or --tau-file")
    return float(args.tau)


def apply_adaptive_coring(frame, tau, small_kernel=3, large_kernel=7):
    blur_small = cv2.GaussianBlur(frame, (small_kernel, small_kernel), 0)
    blur_large = cv2.GaussianBlur(frame, (large_kernel, large_kernel), 0)
    energy = cv2.absdiff(blur_small, blur_large).astype(np.float32)
    mask = np.clip((energy - tau) / (energy + 1e-5), 0.0, 1.0)
    filtered = frame.astype(np.float32) * mask
    return filtered, energy, mask


def summarize_pairs(pair_rows):
    if not pair_rows:
        return {
            "pair_count": 0,
            "x_mean": None,
            "x_variance": None,
            "x_stddev": None,
            "y_mean": None,
            "y_variance": None,
            "y_stddev": None,
            "response_mean": None,
            "response_median": None,
            "response_stddev": None,
            "response_min": None,
            "response_max": None,
        }
    xs = np.array([r["dx"] for r in pair_rows], dtype=np.float64)
    ys = np.array([r["dy"] for r in pair_rows], dtype=np.float64)
    rs = np.array([r["response"] for r in pair_rows], dtype=np.float64)
    return {
        "pair_count": int(len(pair_rows)),
        "x_mean": float(np.mean(xs)),
        "x_variance": float(np.var(xs)),
        "x_stddev": float(np.std(xs)),
        "x_p95": float(np.percentile(xs, 95)),
        "x_p99": float(np.percentile(xs, 99)),
        "abs_x_p95": float(np.percentile(np.abs(xs), 95)),
        "abs_x_p99": float(np.percentile(np.abs(xs), 99)),
        "y_mean": float(np.mean(ys)),
        "y_variance": float(np.var(ys)),
        "y_stddev": float(np.std(ys)),
        "y_p95": float(np.percentile(ys, 95)),
        "y_p99": float(np.percentile(ys, 99)),
        "abs_y_p95": float(np.percentile(np.abs(ys), 95)),
        "abs_y_p99": float(np.percentile(np.abs(ys), 99)),
        "response_mean": float(np.mean(rs)),
        "response_median": float(np.median(rs)),
        "response_stddev": float(np.std(rs)),
        "response_min": float(np.min(rs)),
        "response_max": float(np.max(rs)),
    }


def main():
    p = argparse.ArgumentParser(description="Run adaptive noise prefilter + phase correlation")
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--tau-file", type=str, default="")
    p.add_argument("--active-frames", type=int, default=10)
    p.add_argument("--duration-seconds", type=float, default=0.0,
                   help="If >0, capture for approximately this many seconds instead of fixed active-frames.")
    p.add_argument("--warmup-frames", type=int, default=16)
    p.add_argument("--dog-small-kernel", type=int, default=3)
    p.add_argument("--dog-large-kernel", type=int, default=7)
    p.add_argument("--use-hanning-window", action="store_true", default=False)
    p.add_argument("--anchor-first-frame", action="store_true", default=True,
                   help="Use first captured frame as fixed anchor for all phase correlation pairs.")
    p.add_argument("--mean-anchor-frames", type=int, default=0,
                   help="If >0, use mean of first N frames as anchor and correlate subsequent frames against it.")
    p.add_argument("--no-prefilter", action="store_true",
                   help="Bypass adaptive coring; run phase correlation directly on raw frames.")
    p.add_argument("--no-save-frames", action="store_true",
                   help="Do not save per-frame debug images (recommended for timed benchmarking).")
    p.add_argument("--output-dir", type=str, default="artifacts/noise_prefilter_phasecorr")
    args = p.parse_args()

    if args.dog_small_kernel % 2 == 0 or args.dog_large_kernel % 2 == 0:
        raise ValueError("DoG kernels must be odd")
    if args.dog_small_kernel >= args.dog_large_kernel:
        raise ValueError("dog-small-kernel must be < dog-large-kernel")

    tau = 0.0 if args.no_prefilter else load_tau(args)
    os.makedirs(args.output_dir, exist_ok=True)
    sensor = find_ov9281_subdev() or SENSOR_SUBDEV_DEFAULT

    kill_stale_capture()
    set_sensor_mode(sensor, MODE5_SENSOR_FPS, MODE5_VBLANK)
    time.sleep(0.05)

    stride, sizeimage, cap_w, cap_h = query_video_layout(RAW_DEVICE, RAW_PIXFMT, MODE5_W, MODE5_H)
    decode_payload = stride * cap_h
    stream_chunk = max(sizeimage, decode_payload)

    proc = start_capture(RAW_DEVICE, RAW_PIXFMT, MODE5_W, MODE5_H)
    fd = proc.stdout.fileno()
    raw_frames = []
    try:
        for _ in range(args.warmup_frames):
            if len(read_exact_fd(fd, stream_chunk)) < stream_chunk:
                raise RuntimeError("stream ended during warmup")
        if args.duration_seconds > 0:
            t_end = time.perf_counter() + args.duration_seconds
            idx = 0
            while time.perf_counter() < t_end:
                data = read_exact_fd(fd, stream_chunk)
                if len(data) < stream_chunk:
                    raise RuntimeError(f"incomplete active frame {idx}")
                raw_frames.append(unpack_raw10(data[:decode_payload], cap_w, cap_h, stride))
                idx += 1
        else:
            for i in range(args.active_frames):
                data = read_exact_fd(fd, stream_chunk)
                if len(data) < stream_chunk:
                    raise RuntimeError(f"incomplete active frame {i}")
                raw_frames.append(unpack_raw10(data[:decode_payload], cap_w, cap_h, stride))
    finally:
        proc.terminate()
        proc.wait(timeout=2)

    hanning = cv2.createHanningWindow((cap_w, cap_h), cv2.CV_32F) if args.use_hanning_window else None

    filtered_frames = []
    pair_rows = []
    for i, frame in enumerate(raw_frames, start=1):
        if args.no_prefilter:
            filtered = frame.astype(np.float32)
            mask = np.ones_like(frame, dtype=np.float32)
        else:
            filtered, _energy, mask = apply_adaptive_coring(frame, tau, args.dog_small_kernel, args.dog_large_kernel)
        filtered_frames.append(filtered)

        if not args.no_save_frames:
            cv2.imwrite(os.path.join(args.output_dir, f"active_frame_{i:02d}_raw.png"), frame)
            cv2.imwrite(os.path.join(args.output_dir, f"active_frame_{i:02d}_filtered.png"), np.clip(filtered, 0, 255).astype(np.uint8))
            cv2.imwrite(os.path.join(args.output_dir, f"active_frame_{i:02d}_mask.png"), np.clip(mask * 255.0, 0, 255).astype(np.uint8))

    if len(filtered_frames) >= 2:
        if args.mean_anchor_frames > 0:
            n_anchor = min(max(1, int(args.mean_anchor_frames)), len(filtered_frames) - 1)
            anchor = np.ascontiguousarray(np.mean(
                np.stack(filtered_frames[:n_anchor], axis=0).astype(np.float32), axis=0
            ).astype(np.float32))
            for i in range(n_anchor, len(filtered_frames)):
                curr = np.ascontiguousarray(filtered_frames[i].astype(np.float32))
                if hanning is not None:
                    (dx, dy), response = cv2.phaseCorrelate(anchor, curr, hanning)
                else:
                    (dx, dy), response = cv2.phaseCorrelate(anchor, curr)
                pair_rows.append({
                    "pair": f"mean[1..{n_anchor}]->{i+1}",
                    "dx": float(dx),
                    "dy": float(dy),
                    "response": float(response),
                })
        elif args.anchor_first_frame:
            anchor = np.ascontiguousarray(filtered_frames[0].astype(np.float32))
            for i in range(1, len(filtered_frames)):
                curr = np.ascontiguousarray(filtered_frames[i].astype(np.float32))
                if hanning is not None:
                    (dx, dy), response = cv2.phaseCorrelate(anchor, curr, hanning)
                else:
                    (dx, dy), response = cv2.phaseCorrelate(anchor, curr)
                pair_rows.append({
                    "pair": f"1->{i+1}",
                    "dx": float(dx),
                    "dy": float(dy),
                    "response": float(response),
                })
        else:
            for i in range(len(filtered_frames) - 1):
                a = np.ascontiguousarray(filtered_frames[i].astype(np.float32))
                b = np.ascontiguousarray(filtered_frames[i + 1].astype(np.float32))
                if hanning is not None:
                    (dx, dy), response = cv2.phaseCorrelate(a, b, hanning)
                else:
                    (dx, dy), response = cv2.phaseCorrelate(a, b)
                pair_rows.append({
                    "pair": f"{i+1}->{i+2}",
                    "dx": float(dx),
                    "dy": float(dy),
                    "response": float(response),
                })

    stats = summarize_pairs(pair_rows)

    csv_path = os.path.join(args.output_dir, "phasecorr_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["pair", "dx", "dy", "response"])
        wr.writeheader()
        for r in pair_rows:
            wr.writerow(r)

    report = {
        "capture": {
            "device": RAW_DEVICE,
            "pixfmt": RAW_PIXFMT,
            "sensor_subdev": sensor,
            "mode": 5,
            "size": [cap_w, cap_h],
            "stride": stride,
            "active_frames": args.active_frames,
            "warmup_frames": args.warmup_frames,
        },
        "prefilter": {
            "enabled": bool(not args.no_prefilter),
            "tau": tau,
            "dog_small_kernel": args.dog_small_kernel,
            "dog_large_kernel": args.dog_large_kernel,
            "use_hanning_window": bool(args.use_hanning_window),
        },
        "phasecorrelate": {
            "mode": (
                "mean_anchor" if args.mean_anchor_frames > 0 else
                ("anchor_first_frame" if args.anchor_first_frame else "adjacent_frames")
            ),
            "mean_anchor_frames": int(args.mean_anchor_frames),
            "pair_count": len(pair_rows),
            "pairs": pair_rows,
            "stats": stats,
        },
    }
    report_path = os.path.join(args.output_dir, "noise_prefilter_phasecorr_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"tau={tau:.6f}")
    print(f"phase correlation pairs: {len(pair_rows)}")
    print(f"x variance/stddev: {stats['x_variance']} / {stats['x_stddev']}")
    print(f"y variance/stddev: {stats['y_variance']} / {stats['y_stddev']}")
    print(f"x p95/p99: {stats['x_p95']} / {stats['x_p99']}")
    print(f"y p95/p99: {stats['y_p95']} / {stats['y_p99']}")
    print(f"csv: {csv_path}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)
