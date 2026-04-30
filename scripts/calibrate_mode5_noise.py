#!/usr/bin/env python3
import argparse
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


def isolate_pure_noise_regions(mean_frame, window_size=7, flat_percentile=5.0):
    img_f = mean_frame.astype(np.float32)
    img_sq = img_f ** 2
    mean_img = cv2.blur(img_f, (window_size, window_size))
    mean_sq = cv2.blur(img_sq, (window_size, window_size))
    variance_map = np.maximum(mean_sq - (mean_img ** 2), 0.0)
    th = np.percentile(variance_map, flat_percentile)
    return (variance_map <= th), variance_map, float(th)


def save_norm_u8(path: str, img: np.ndarray):
    arr = img.astype(np.float32)
    mn, mx = float(np.min(arr)), float(np.max(arr))
    if mx <= mn:
        out = np.zeros_like(arr, dtype=np.uint8)
    else:
        out = np.clip((arr - mn) * (255.0 / (mx - mn)), 0, 255).astype(np.uint8)
    cv2.imwrite(path, out)


def main():
    p = argparse.ArgumentParser(description="Calibrate mode-5 noise and output tau")
    p.add_argument("--calibration-frames", type=int, default=30)
    p.add_argument("--warmup-frames", type=int, default=16)
    p.add_argument("--window-size", type=int, default=7)
    p.add_argument("--flat-percentile", type=float, default=5.0)
    p.add_argument("--tau-percentile", type=float, default=95.0)
    p.add_argument("--output-dir", type=str, default="artifacts/noise_calibration")
    p.add_argument("--tau-out", type=str, default="")
    args = p.parse_args()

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
    frames = []
    try:
        for _ in range(args.warmup_frames):
            if len(read_exact_fd(fd, stream_chunk)) < stream_chunk:
                raise RuntimeError("stream ended during warmup")
        for i in range(args.calibration_frames):
            data = read_exact_fd(fd, stream_chunk)
            if len(data) < stream_chunk:
                raise RuntimeError(f"incomplete calibration frame {i}")
            frames.append(unpack_raw10(data[:decode_payload], cap_w, cap_h, stride))
    finally:
        proc.terminate()
        proc.wait(timeout=2)

    tile_volume = np.stack(frames, axis=0).astype(np.float32)
    mean_tile = np.mean(tile_volume, axis=0)
    mask, variance_map, var_threshold = isolate_pure_noise_regions(mean_tile, args.window_size, args.flat_percentile)
    temporal_spread = np.ptp(tile_volume, axis=0)
    background_noise_spread = temporal_spread[mask]
    if background_noise_spread.size == 0:
        raise RuntimeError("true_flat_mask produced no pixels; adjust window/percentile")
    tau = float(np.percentile(background_noise_spread, args.tau_percentile))

    mean_u8 = np.clip(mean_tile, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(args.output_dir, "mean_tile.png"), mean_u8)
    cv2.imwrite(os.path.join(args.output_dir, "true_flat_mask.png"), (mask.astype(np.uint8) * 255))
    save_norm_u8(os.path.join(args.output_dir, "variance_map.png"), variance_map)
    save_norm_u8(os.path.join(args.output_dir, "temporal_spread.png"), temporal_spread)

    report = {
        "capture": {
            "device": RAW_DEVICE,
            "pixfmt": RAW_PIXFMT,
            "sensor_subdev": sensor,
            "mode": 5,
            "size": [cap_w, cap_h],
            "stride": stride,
            "calibration_frames": args.calibration_frames,
            "warmup_frames": args.warmup_frames,
        },
        "calibration": {
            "window_size": args.window_size,
            "flat_percentile": args.flat_percentile,
            "tau_percentile": args.tau_percentile,
            "variance_threshold": var_threshold,
            "true_flat_pixel_count": int(np.count_nonzero(mask)),
            "true_flat_ratio": float(np.mean(mask)),
            "tau": tau,
        }
    }
    report_path = os.path.join(args.output_dir, "noise_calibration_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    tau_path = args.tau_out or os.path.join(args.output_dir, "tau.json")
    with open(tau_path, "w", encoding="utf-8") as f:
        json.dump({"tau": tau}, f, indent=2)

    print(f"tau={tau:.6f}")
    print(f"calibration report: {report_path}")
    print(f"tau file: {tau_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)
