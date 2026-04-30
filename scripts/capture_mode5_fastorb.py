#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

RAW_DEVICE = "/dev/video0"
RAW_PIXFMT = "BG10"
SENSOR_SUBDEV_DEFAULT = "/dev/v4l-subdev2"

# Mode 5 from examples/test_rk3588.py
MODE5_CAPTURE_W = 160
MODE5_CAPTURE_H = 100
MODE5_SENSOR_FPS = 800
MODE5_VBLANK = 31
MODE5_DISPLAY_W = 160
MODE5_DISPLAY_H = 100

MODE_SWITCH_SETTLE_S = 0.05
MODE_SWITCH_WARMUP_TINY_RAW_FRAMES = 16


def kill_stale_capture():
    subprocess.run(["pkill", "-f", "v4l2-ctl.*stream-to"], capture_output=True)
    time.sleep(0.2)


def find_ov9281_subdev() -> str:
    import glob
    for name_path in sorted(glob.glob("/sys/class/video4linux/v4l-subdev*/name")):
        try:
            with open(name_path, "r", encoding="utf-8") as f:
                name = f.read().strip().lower()
        except OSError:
            continue
        if "ov9281" in name:
            node = os.path.basename(os.path.dirname(name_path))
            return f"/dev/{node}"
    return ""


def set_sensor_mode(sensor_subdev: str, sensor_fps: int, vblank: int):
    subprocess.run(
        ["v4l2-ctl", "-d", sensor_subdev, f"--set-subdev-fps=pad=0,fps={sensor_fps}"],
        capture_output=True,
    )
    subprocess.run(
        ["v4l2-ctl", "-d", sensor_subdev, f"--set-ctrl=vertical_blanking={vblank}"],
        capture_output=True,
    )


def query_video_layout(device: str, pixfmt: str, width: int, height: int):
    min_stride = (width * 10 + 7) // 8
    min_size = min_stride * height
    try:
        out = subprocess.check_output(
            [
                "v4l2-ctl", "-d", device,
                f"--set-fmt-video=width={width},height={height},pixelformat={pixfmt}",
                "--get-fmt-video",
            ],
            text=True,
            timeout=5,
        )
        m_stride = re.search(r"Bytes per Line\s*:\s*(\d+)", out)
        m_size = re.search(r"Size Image\s*:\s*(\d+)", out)
        m_wh = re.search(r"Width/Height\s*:\s*(\d+)\s*/\s*(\d+)", out)
        stride = int(m_stride.group(1)) if m_stride else min_stride
        sizeimage = int(m_size.group(1)) if m_size else min_size
        fmt_w = int(m_wh.group(1)) if m_wh else width
        fmt_h = int(m_wh.group(2)) if m_wh else height
        return max(stride, min_stride), max(sizeimage, min_size), fmt_w, fmt_h
    except Exception:
        return min_stride, min_size, width, height


def frame_payload_size(stride: int, height: int) -> int:
    return stride * height


def negotiate_layout_with_guard(device: str, pixfmt: str, req_w: int, req_h: int):
    for attempt in (1, 2):
        stride, sizeimage, cap_w, cap_h = query_video_layout(device, pixfmt, req_w, req_h)
        payload = frame_payload_size(stride, cap_h)
        if (cap_w, cap_h) == (req_w, req_h):
            return stride, sizeimage, cap_w, cap_h, payload
        if attempt == 1:
            time.sleep(0.05)
    print(f"WARNING: negotiated mismatch requested={req_w}x{req_h}, got={cap_w}x{cap_h}")
    return stride, sizeimage, cap_w, cap_h, payload


def start_capture(device: str, pixfmt: str, width: int, height: int) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "v4l2-ctl", "-d", device,
            f"--set-fmt-video=width={width},height={height},pixelformat={pixfmt}",
            "--stream-mmap", "--stream-to=-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )


def read_exact_fd(fd: int, nbytes: int) -> bytes:
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def unpack_raw10(data: bytes, width: int, height: int, stride: int) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8).reshape(height, stride)
    data_bytes_per_line = width * 10 // 8
    groups = raw[:, :data_bytes_per_line].reshape(height, width // 4, 5)

    b0 = groups[:, :, 0].astype(np.uint16)
    b1 = groups[:, :, 1].astype(np.uint16)
    b2 = groups[:, :, 2].astype(np.uint16)
    b3 = groups[:, :, 3].astype(np.uint16)
    b4 = groups[:, :, 4].astype(np.uint16)

    p0 = ((b0 | ((b1 & 0x03) << 8)) >> 2).astype(np.uint8)
    p1 = (((b1 >> 2) | ((b2 & 0x0F) << 6)) >> 2).astype(np.uint8)
    p2 = (((b2 >> 4) | ((b3 & 0x3F) << 4)) >> 2).astype(np.uint8)
    p3 = (((b3 >> 6) | (b4 << 2)) >> 2).astype(np.uint8)

    return np.stack([p0, p1, p2, p3], axis=-1).reshape(height, width)


def create_orb(args):
    score_type = cv2.ORB_FAST_SCORE if args.score_type.upper() == "FAST" else cv2.ORB_HARRIS_SCORE
    return cv2.ORB_create(
        nfeatures=args.nfeatures,
        scaleFactor=args.scale_factor,
        nlevels=args.nlevels,
        edgeThreshold=args.edge_threshold,
        firstLevel=args.first_level,
        WTA_K=args.wta_k,
        scoreType=score_type,
        patchSize=args.patch_size,
        fastThreshold=args.fast_threshold,
    )


def serialize_keypoints_and_descriptors(kps, desc):
    rows = []
    for i, kp in enumerate(kps):
        descriptor_bytes = []
        descriptor_hex = ""
        if desc is not None and i < len(desc):
            descriptor_bytes = [int(v) for v in desc[i].tolist()]
            descriptor_hex = bytes(descriptor_bytes).hex()
        rows.append({
            "index": i,
            "x": float(kp.pt[0]),
            "y": float(kp.pt[1]),
            "size": float(kp.size),
            "angle": float(kp.angle),
            "response": float(kp.response),
            "octave": int(kp.octave),
            "class_id": int(kp.class_id),
            "descriptor_bytes": descriptor_bytes,
            "descriptor_hex": descriptor_hex,
        })
    return rows


def match_pair(desc_a, desc_b, wta_k):
    if desc_a is None or desc_b is None or len(desc_a) == 0 or len(desc_b) == 0:
        return []
    norm = cv2.NORM_HAMMING2 if wta_k > 2 else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(normType=norm, crossCheck=True)
    matches = bf.match(desc_a, desc_b)
    return sorted(matches, key=lambda m: m.distance)


def analyze_tracks(frame_features, wta_k):
    # anchor on frame 0
    if not frame_features:
        return {"track_count": 0, "mean_xy_variance": None, "median_xy_variance": None, "max_xy_variance": None, "rms_jitter": None}

    anchor = frame_features[0]
    if anchor["descriptors"] is None or len(anchor["descriptors"]) == 0:
        return {"track_count": 0, "mean_xy_variance": None, "median_xy_variance": None, "max_xy_variance": None, "rms_jitter": None}

    # index map: anchor idx -> list[(frame_index, x, y)]
    tracks = {}
    for idx, kp in enumerate(anchor["keypoints"]):
        tracks[idx] = [(0, float(kp.pt[0]), float(kp.pt[1]))]

    for fi in range(1, len(frame_features)):
        matches = match_pair(anchor["descriptors"], frame_features[fi]["descriptors"], wta_k)
        kps_b = frame_features[fi]["keypoints"]
        for m in matches:
            a_idx = int(m.queryIdx)
            b_idx = int(m.trainIdx)
            if b_idx < len(kps_b):
                kp = kps_b[b_idx]
                tracks.setdefault(a_idx, []).append((fi, float(kp.pt[0]), float(kp.pt[1])))

    variances = []
    jitters = []
    per_track = []
    for tidx, obs in tracks.items():
        if len(obs) < 2:
            continue
        arr = np.array([[o[1], o[2]] for o in obs], dtype=np.float64)
        vxy = np.var(arr, axis=0)
        v = float(vxy[0] + vxy[1])
        rms = float(np.sqrt(np.mean((arr - np.mean(arr, axis=0)) ** 2)))
        variances.append(v)
        jitters.append(rms)
        per_track.append({
            "anchor_keypoint_index": int(tidx),
            "observations": [{"frame_index": int(o[0]), "x": float(o[1]), "y": float(o[2])} for o in obs],
            "xy_variance": v,
            "rms_jitter": rms,
        })

    if not variances:
        return {
            "track_count": 0,
            "mean_xy_variance": None,
            "median_xy_variance": None,
            "max_xy_variance": None,
            "rms_jitter": None,
            "tracks": [],
        }
    return {
        "track_count": len(variances),
        "mean_xy_variance": float(np.mean(variances)),
        "median_xy_variance": float(np.median(variances)),
        "max_xy_variance": float(np.max(variances)),
        "rms_jitter": float(np.mean(jitters)),
        "tracks": per_track,
    }


def main():
    parser = argparse.ArgumentParser(description="Capture mode-5 OV9281 frames and run ORB/FAST analysis")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--warmup-frames", type=int, default=MODE_SWITCH_WARMUP_TINY_RAW_FRAMES)
    parser.add_argument("--output-dir", type=str, default="artifacts")

    parser.add_argument("--nfeatures", type=int, default=200)
    parser.add_argument("--scale-factor", type=float, default=1.2)
    parser.add_argument("--nlevels", type=int, default=4)
    parser.add_argument("--edge-threshold", type=int, default=10)
    parser.add_argument("--first-level", type=int, default=0)
    parser.add_argument("--wta-k", type=int, choices=[2, 3, 4], default=2)
    parser.add_argument("--score-type", type=str, choices=["FAST", "HARRIS"], default="FAST")
    parser.add_argument("--patch-size", type=int, default=10)
    parser.add_argument("--fast-threshold", type=int, default=12)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    sensor_subdev = find_ov9281_subdev() or SENSOR_SUBDEV_DEFAULT
    print(f"Using sensor subdev: {sensor_subdev}")

    kill_stale_capture()
    set_sensor_mode(sensor_subdev, MODE5_SENSOR_FPS, MODE5_VBLANK)
    time.sleep(MODE_SWITCH_SETTLE_S)

    stride, sizeimage, cap_w, cap_h, decode_payload = negotiate_layout_with_guard(
        RAW_DEVICE, RAW_PIXFMT, MODE5_DISPLAY_W, MODE5_DISPLAY_H
    )
    stream_chunk_size = max(sizeimage, decode_payload)
    print(f"Layout: cap={cap_w}x{cap_h}, stride={stride}, decode_payload={decode_payload}, sizeimage={sizeimage}")

    proc = start_capture(RAW_DEVICE, RAW_PIXFMT, MODE5_DISPLAY_W, MODE5_DISPLAY_H)

    frames = []
    fd = proc.stdout.fileno()
    try:
        # warmup
        for _ in range(args.warmup_frames):
            data = read_exact_fd(fd, stream_chunk_size)
            if len(data) < stream_chunk_size:
                raise RuntimeError("Stream ended during warmup")

        for i in range(args.frames):
            data = read_exact_fd(fd, stream_chunk_size)
            if len(data) < stream_chunk_size:
                raise RuntimeError(f"Incomplete frame at index {i}")
            frame8 = unpack_raw10(data[:decode_payload], cap_w, cap_h, stride)
            frames.append(frame8)
    finally:
        proc.terminate()
        proc.wait(timeout=2)

    orb = create_orb(args)

    frame_features = []
    for i, frame in enumerate(frames, start=1):
        raw_path = os.path.join(args.output_dir, f"mode5_frame_{i:02d}.png")
        cv2.imwrite(raw_path, frame)

        keypoints, descriptors = orb.detectAndCompute(frame, None)
        overlay = cv2.drawKeypoints(
            frame,
            keypoints,
            None,
            color=(0, 255, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        overlay_path = os.path.join(args.output_dir, f"mode5_frame_{i:02d}_orb_overlay.png")
        cv2.imwrite(overlay_path, overlay)

        frame_features.append({
            "frame_index": i,
            "raw_path": raw_path,
            "overlay_path": overlay_path,
            "keypoints": keypoints,
            "descriptors": descriptors,
            "serialized_features": serialize_keypoints_and_descriptors(keypoints, descriptors),
        })

    pair_matches = []
    # adjacent matches
    for i in range(len(frame_features) - 1):
        a = frame_features[i]
        b = frame_features[i + 1]
        matches = match_pair(a["descriptors"], b["descriptors"], args.wta_k)
        distances = [float(m.distance) for m in matches]
        pair_matches.append({
            "pair": f"{a['frame_index']}->{b['frame_index']}",
            "count": len(matches),
            "distance_mean": float(np.mean(distances)) if distances else None,
            "distance_median": float(np.median(distances)) if distances else None,
        })

    # anchor-to-all matches
    if frame_features:
        base = frame_features[0]
        for i in range(1, len(frame_features)):
            other = frame_features[i]
            matches = match_pair(base["descriptors"], other["descriptors"], args.wta_k)
            distances = [float(m.distance) for m in matches]
            pair_matches.append({
                "pair": f"1->{other['frame_index']}",
                "count": len(matches),
                "distance_mean": float(np.mean(distances)) if distances else None,
                "distance_median": float(np.median(distances)) if distances else None,
            })

    track_report = analyze_tracks(frame_features, args.wta_k)

    # full json
    report = {
        "capture": {
            "device": RAW_DEVICE,
            "pixfmt": RAW_PIXFMT,
            "sensor_subdev": sensor_subdev,
            "mode": 5,
            "capture_size": [MODE5_CAPTURE_W, MODE5_CAPTURE_H],
            "display_size": [MODE5_DISPLAY_W, MODE5_DISPLAY_H],
            "sensor_fps": MODE5_SENSOR_FPS,
            "vblank": MODE5_VBLANK,
            "negotiated_size": [cap_w, cap_h],
            "stride": stride,
            "decode_payload": decode_payload,
            "stream_chunk_size": stream_chunk_size,
            "frames": args.frames,
            "warmup_frames": args.warmup_frames,
        },
        "orb_parameters": {
            "nfeatures": args.nfeatures,
            "scaleFactor": args.scale_factor,
            "nlevels": args.nlevels,
            "edgeThreshold": args.edge_threshold,
            "firstLevel": args.first_level,
            "WTA_K": args.wta_k,
            "scoreType": args.score_type,
            "patchSize": args.patch_size,
            "fastThreshold": args.fast_threshold,
        },
        "frames": [
            {
                "frame_index": ff["frame_index"],
                "raw_path": ff["raw_path"],
                "overlay_path": ff["overlay_path"],
                "keypoint_count": len(ff["keypoints"]),
                "features": ff["serialized_features"],
            }
            for ff in frame_features
        ],
        "match_summary": pair_matches,
        "variance_report": track_report,
    }

    json_path = os.path.join(args.output_dir, "mode5_orb_features.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    csv_path = os.path.join(args.output_dir, "mode5_orb_match_report.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pair", "count", "distance_mean", "distance_median"])
        writer.writeheader()
        for row in pair_matches:
            writer.writerow(row)

    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")
    print("Per-frame keypoints:", [len(ff["keypoints"]) for ff in frame_features])
    print("Variance report:", {
        "track_count": track_report.get("track_count"),
        "mean_xy_variance": track_report.get("mean_xy_variance"),
        "median_xy_variance": track_report.get("median_xy_variance"),
        "max_xy_variance": track_report.get("max_xy_variance"),
        "rms_jitter": track_report.get("rms_jitter"),
    })


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)
