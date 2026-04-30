#!/usr/bin/env python3
"""
OV9281 camera test for RK3588 — live display via OpenCV.

Two capture pipelines are supported:

  RAW mode (default, --raw):
    v4l2-ctl reads MIPI BG10 from rkcif (/dev/video0) and unpacks to 8-bit.
    Fast, no ISP processing; visible vertical column FPN stripes.

  ISP mode (--isp):
    Reads GREY (Y8) frames from rkisp (/dev/videoN, auto-detected).
    Requires the updated overlay (rk3588-ov9281-csi.dtbo) with ISP fragments
    and rkaiq_3A_server running.  No RAW10 unpacking needed — 1 byte/pixel.
    Hardware BLC and defect pixel correction remove FPN stripes.

Supported modes:
  1: 1280x800 @ 30 fps   (sensor mode 0, vblank=2856)
  2: 1280x800 @ ~120 fps (sensor mode 1, vblank=110)
  3: 640x400  @ ~239 fps (sensor mode 2, 2x2 subsample, full FOV)
  4: 160x100  @ ~250 fps (sensor mode 3, center crop, native readout)
  5: 160x100  @ ~886 fps (sensor mode 4, 8x8 uniform-step RAW, native 160x100, bypasses ISP)
  6: 160x96   @ ~886 fps (sensor mode 5, 8x8 uniform-step subsample, full FOV, ISP)
  7: 316x200  @ ~250 fps (sensor mode 6, 4x4 subsample, temporary test width, ISP)
  8: 160x100  @ ~250 fps (sensor mode 6, 4x4 subsample + ISP MRSZ 2x downscale)

Controls:
  1-8 : switch mode
  +/- : adjust exposure (step 1 line; overlay shows calculated us)
  [/] : analog gain -/+ 8 (range 16-248)
  ,/. : brightness -/+ 1 (range 1-228, shifts black level)
  b   : apply "sharpness baseline" preset (short exposure, low gain)
  k   : save current frame + capture metadata for RK vs RPi A/B comparison
  t   : cycle test pattern (0=off, 1-4=sensor bars)
  n   : toggle per-frame column normalization (removes stripes, no calibration)
  c   : calibrate FPN (point at uniform surface, captures 64 frames)
  C   : clear all correction
  p   : pause/unpause (freeze frame for inspection)
  q or Esc : quit

Prerequisites:
  - OV9281 kernel patches applied (see apply_kernel_patches.sh)
  - ISP mode requires updated dtbo with ISP fragments and reboot
  - ISP mode requires rkaiq_3A_server running with OV9281 IQ file
"""

import argparse
import collections
import cv2
import fcntl
import json
import mmap as _mmap
import numpy as np
import os
import re
import struct as _struct
import subprocess
import sys
import threading
import time
import glob
import math
import queue
import termios
from dataclasses import dataclass
from datetime import datetime

RAW_DEVICE = "/dev/video0"
SENSOR_SUBDEV_DEFAULT = "/dev/v4l-subdev2"
SENSOR_SUBDEV = SENSOR_SUBDEV_DEFAULT
RAW_PIXFMT = "BG10"

# rkisp hardware SHARP block configuration via V4L2 meta output device.
# Running kernel uses isp3x_isp_params_cfg (not isp32), sizeof=10921.
# Struct offsets computed with gcc offsetof (packed, aarch64):
#   offsetof(module_en_update)       = 0   (u64)
#   offsetof(module_ens)             = 8   (u64)
#   offsetof(module_cfg_update)      = 16  (u64)
#   offsetof(others.sharp_cfg)       = 10617
#   offsetof(sharp_cfg.bypass)       = +0
#   offsetof(sharp_cfg.sharp_ratio)  = +3
#   offsetof(sharp_cfg.bf_ratio)     = +4
#   offsetof(sharp_cfg.gaus_ratio)   = +5
#   offsetof(sharp_cfg.pbf_ratio)    = +6
#   ISP3X_MODULE_SHARP = BIT_ULL(40) = 1 << 40
_ISP3X_PARAMS_SIZE    = 10921  # sizeof(isp3x_isp_params_cfg)
_ISP3X_SHARP_CFG_OFF  = 10617
_ISP3X_MODULE_SHARP   = 1 << 40
# V4L2 ioctl numbers (aarch64, little-endian)
_VIDIOC_S_FMT         = 0xC0D05605   # _IOWR('V',  5, 208)  sizeof(v4l2_format)=208
_VIDIOC_REQBUFS       = 0xC0145608   # _IOWR('V',  8,  20)  sizeof(v4l2_requestbuffers)=20
_VIDIOC_QUERYBUF      = 0xC0585609   # _IOWR('V',  9,  88)  sizeof(v4l2_buffer)=88
_VIDIOC_QBUF          = 0xC058560F   # _IOWR('V', 15,  88)  sizeof(v4l2_buffer)=88
_VIDIOC_DQBUF         = 0xC0585611   # _IOWR('V', 17,  88)  sizeof(v4l2_buffer)=88
_VIDIOC_STREAMON      = 0x40045612   # _IOW ('V', 18,   4)
_VIDIOC_STREAMOFF     = 0x40045613   # _IOW ('V', 19,   4)
_V4L2_BUF_TYPE_META_OUTPUT = 14  # kernel 6.1: SDR=11/12, META_CAPTURE=13, META_OUTPUT=14
_V4L2_MEMORY_MMAP     = 1
_NUM_PARAMS_BUFS      = 4            # enough to keep ISP params pipeline fed
# v4l2_fourcc('R','K','1','P') — used by rkisp-input-params for all ISP versions
_V4L2_META_FMT_RK_ISP1_PARAMS = 0x50314B52
_params_fd = -1       # kept open during capture
_params_buf_len = 0   # buffer length for recycler
_params_stop = None   # threading.Event to stop the recycler thread
_params_thread = None  # recycler thread handle

# (capture_w, capture_h, sensor_fps, vblank, display_w, display_h)
# sensor_fps selects the driver mode via s_frame_interval;
# vblank is then set explicitly to control the actual frame rate.
# When display size differs from capture size, software resize is used
# to preserve the full field of view (vs hardware crop which loses FOV).
SUPPORTED_MODES = [
    (1280, 800,   30, 2856, 1280, 800),  # mode 1: 30 fps, full res
    (1280, 800,  120,  110, 1280, 800),  # mode 2: ~120 fps
    (640,  400,  239,   20,  640, 400),  # mode 3: ~239 fps, 2x2 subsample (full FOV, unique selector)
    (640,  400,  250,   20,  640, 400),  # mode 4: ~250 fps rollback baseline
    (160,  100,  800,   31,  160, 100),  # mode 5: ~800 fps, 8x8 uniform-step RAW (160x100, bypasses ISP), VTS=131->vblank=31
    (160,   96,  886,   22,  160,  96),  # mode 6: ~886 fps, pair-step (+1/+15) subsample (4,5,20,21...), full FOV (ISP), VTS=118->vblank=22
    (316,  200,  250,  220,  316, 200),  # mode 7: ~250 fps, 4x4 subsample, TEMP 316x200 test (ISP), VTS=420->vblank=220
    (320,  200,  250,  220,  160, 100),  # mode 8: ~250 fps, 4x4 subsample + ISP 2x downscale → 160x100
]

# Modes that always use the RAW rkcif path regardless of --isp flag.
# Mode 1 (index 0): 1280x800 @30 currently shows crop/low-fps issues via ISP; force RAW.
# Mode 4 (index 3): 160x100 @~250 center-crop mode for direct RAW geometry validation.
# Mode 5 (index 4): 160x100 @~886 via RAW to avoid ISP demosaic column-32 artifact.
RAW_FORCED_MODES: frozenset = frozenset([0, 3, 4])

WINDOW_NAME = "OV9281 Camera Test"

# rkisp hardware minimum input/output dimensions (lowered to 32 in rkisp.h)
ISP_MIN_W = 32
ISP_MIN_H = 32
EXPOSURE_MARGIN_LINES = 4        # driver limit is typically VTS - 4
EXPOSURE_MAX_HEADROOM_US = 100   # keep max exposure 100us below absolute mode max
EXPOSURE_STEP_LINES = 1          # exposure key step per +/- press (hardware line units)
# Mode-switch stabilization timing.
MODE_SWITCH_STOP_SETTLE_S = 0.20   # allow async STREAMOFF teardown to complete
MODE_SWITCH_SETTLE_S = 0.05        # allow sensor timing to settle after fps/vblank switch
MODE_SWITCH_RETRY_SETTLE_S = 0.05  # single retry settle before refusing mismatched layout
# Post-restart warmup to avoid transient startup corruption entering display/save.
MODE_SWITCH_WARMUP_DEFAULT_FRAMES = 4
MODE_SWITCH_WARMUP_TINY_RAW_FRAMES = 16


def is_tiny_highfps_mode(cw: int, ch: int, sensor_fps: int) -> bool:
    """Modes prone to aggressive ISP artifacts (e.g., 160x96/160x100 near 900fps)."""
    return cw <= 160 and ch <= 100 and sensor_fps >= 800


def warmup_frames_for_mode(cw: int, ch: int, sensor_fps: int, active_isp: bool) -> int:
    """Return number of startup frames to drop after each stream (re)start."""
    if not active_isp and cw <= 160 and ch <= 100 and sensor_fps >= 300:
        return MODE_SWITCH_WARMUP_TINY_RAW_FRAMES
    return MODE_SWITCH_WARMUP_DEFAULT_FRAMES


def read_subdev_fps_string() -> str:
    """Read current subdev frame interval/fps text for mode-selection diagnostics."""
    r = subprocess.run(
        ["v4l2-ctl", "-d", SENSOR_SUBDEV, "--get-subdev-fps=pad=0"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return "unavailable"
    text = r.stdout.strip().replace("\n", " | ")
    return text if text else "unavailable"


def apply_sharpness_baseline(active_isp: bool) -> tuple[int, int, int, float]:
    """
    Apply a conservative sensor operating point for crispness debugging.

    Goal: reduce motion blur (shorter exposure) and noise-smear (low gain)
    before evaluating optics/focus quality.
    """
    exposure_us = 120
    gain = 16
    brightness = 200
    digital_gain = 1.0
    set_ctrl("analogue_gain", gain)
    set_ctrl("brightness", brightness)
    if active_isp:
        # Keep software luma boost neutral for fair sharpness comparisons.
        digital_gain = 1.0
    return exposure_us, gain, brightness, digital_gain


def save_ab_frame(frame: np.ndarray, mode_idx: int, capture_w: int, capture_h: int,
                  display_w: int, display_h: int, exposure_us: int, exposure_lines: int, gain: int,
                  brightness: int, active_isp: bool, isp_digital_gain: float,
                  sharp_ratio: int, test_pat: int):
    """Save a frame and sidecar metadata for reproducible RK-vs-RPi A/B checks."""
    out_dir = os.path.join(os.getcwd(), "captures", "sharpness_ab")
    os.makedirs(out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    pipeline = "isp" if active_isp else "raw"
    stem = (
        f"rk_{ts}_m{mode_idx + 1}_{display_w}x{display_h}_"
        f"cap{capture_w}x{capture_h}_{pipeline}_exp{exposure_us}us_g{gain}_b{brightness}"
    )
    img_path = os.path.join(out_dir, stem + ".png")
    meta_path = os.path.join(out_dir, stem + ".txt")
    cv2.imwrite(img_path, frame)
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"timestamp={ts}\n")
        f.write(f"mode_index={mode_idx + 1}\n")
        f.write(f"capture_size={capture_w}x{capture_h}\n")
        f.write(f"display_size={display_w}x{display_h}\n")
        f.write(f"pipeline={pipeline}\n")
        f.write(f"exposure_us={exposure_us}\n")
        f.write(f"exposure_lines={exposure_lines}\n")
        f.write(f"analogue_gain={gain}\n")
        f.write(f"brightness={brightness}\n")
        f.write(f"isp_digital_gain={isp_digital_gain:.2f}\n")
        f.write(f"sharp_ratio={sharp_ratio}\n")
        f.write(f"test_pattern={test_pat}\n")
    print(f"Saved A/B frame: {img_path}")
    print(f"Saved metadata: {meta_path}")


def kill_stale_capture():
    """Kill any v4l2-ctl processes left over from a previous crashed session."""
    subprocess.run(["pkill", "-f", "v4l2-ctl.*stream-to"], capture_output=True)
    time.sleep(0.3)


def find_ov9281_subdev() -> str:
    """Locate the OV9281 subdev dynamically."""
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


def find_isp_devices() -> tuple[str, str]:
    """
    Find the rkisp media device and main-path capture node.

    Returns (media_dev, video_dev), e.g. ("/dev/media1", "/dev/video11").
    Returns ("", "") if not found.
    """
    import glob
    for media_dev in sorted(glob.glob("/dev/media*")):
        try:
            out = subprocess.check_output(
                ["media-ctl", "-d", media_dev, "--print-topology"],
                text=True, timeout=5, stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired,
                FileNotFoundError):
            continue
        if "rkisp" not in out:
            continue
        lines = out.splitlines()
        for i, line in enumerate(lines):
            if "rkisp_mainpath" in line:
                for j in range(i + 1, min(i + 4, len(lines))):
                    m = re.search(r"device node name\s+(/dev/video\d+)", lines[j])
                    if m:
                        return media_dev, m.group(1)
                    m = re.search(r"/dev/video(\d+)", lines[j])
                    if m:
                        return media_dev, f"/dev/video{m.group(1)}"
    return "", ""


def find_isp_params_dev(media_dev: str) -> str:
    """Find /dev/videoN for the rkisp-input-params entity."""
    try:
        out = subprocess.check_output(
            ["media-ctl", "-d", media_dev, "--print-topology"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
        in_params = False
        for line in out.splitlines():
            # Match only the entity definition line, not pad back-references like
            # '<- "rkisp-input-params":0' which appear inside other entities.
            if re.match(r"^-\s+entity\s+\d+:\s+rkisp-input-params", line):
                in_params = True
            if in_params:
                m = re.search(r"device node name\s+(/dev/video\d+)", line)
                if m:
                    return m.group(1)
    except Exception:
        pass
    return ""


def _params_recycler(fd, buf_len, stop_event):
    """Background thread: DQBUF used params buffers and QBUF them back.

    The rkisp driver requires a continuous stream of params buffers while
    the params device is streaming.  Without recycling, the ISP stalls
    after consuming all queued buffers.
    """
    import select as _sel
    while not stop_event.is_set():
        try:
            r, _, _ = _sel.select([fd], [], [], 0.5)
        except (OSError, ValueError):
            break
        if not r:
            continue
        # DQBUF
        dqb = bytearray(88)
        _struct.pack_into('<II', dqb, 0, 0, _V4L2_BUF_TYPE_META_OUTPUT)
        _struct.pack_into('<I',  dqb, 60, _V4L2_MEMORY_MMAP)
        try:
            fcntl.ioctl(fd, _VIDIOC_DQBUF, dqb)
        except OSError:
            continue
        idx = _struct.unpack_from('<I', dqb, 0)[0]
        # Re-QBUF the same buffer
        qb = bytearray(88)
        _struct.pack_into('<II', qb, 0, idx, _V4L2_BUF_TYPE_META_OUTPUT)
        _struct.pack_into('<I',  qb, 8, buf_len)
        _struct.pack_into('<I',  qb, 60, _V4L2_MEMORY_MMAP)
        try:
            fcntl.ioctl(fd, _VIDIOC_QBUF, qb)
        except OSError:
            break


def stop_isp_sharpening():
    """Stop/shutdown rkisp-input-params streaming and recycler thread safely."""
    global _params_fd, _params_stop, _params_thread
    stop_ev = _params_stop
    th = _params_thread
    if stop_ev is not None:
        stop_ev.set()
    if th is not None and th.is_alive():
        th.join(timeout=1.0)
    _params_stop = None
    _params_thread = None
    if _params_fd >= 0:
        try:
            fcntl.ioctl(_params_fd, _VIDIOC_STREAMOFF,
                        _struct.pack('<I', _V4L2_BUF_TYPE_META_OUTPUT))
        except OSError:
            pass
        try:
            os.close(_params_fd)
        finally:
            _params_fd = -1


def configure_isp_sharpening(media_dev: str, sharp_ratio: int = 16):
    """
    Enable the rkisp hardware SHARP block via the V4L2 meta output params device.

    Allocates multiple buffers on rkisp-input-params, writes identical SHARP
    params to each, starts streaming, and spawns a background thread that
    continuously recycles (DQBUF → QBUF) buffers so the ISP never stalls.

    sharp_ratio: 0–255 overall sharpening strength (default 16 = moderate).
    """
    global _params_fd, _params_buf_len
    # Ensure previous params pipeline is fully torn down first.
    stop_isp_sharpening()

    params_dev = find_isp_params_dev(media_dev)
    if not params_dev:
        print("ISP sharp: params device not found")
        return
    try:
        fd = os.open(params_dev, os.O_RDWR)
    except OSError as e:
        print(f"ISP sharp: open {params_dev} failed: {e}")
        return
    try:
        # S_FMT
        fmt = bytearray(208)
        _struct.pack_into('<I', fmt,  0, _V4L2_BUF_TYPE_META_OUTPUT)
        _struct.pack_into('<I', fmt,  8, _V4L2_META_FMT_RK_ISP1_PARAMS)
        _struct.pack_into('<I', fmt, 12, _ISP3X_PARAMS_SIZE)
        fcntl.ioctl(fd, _VIDIOC_S_FMT, fmt)

        # Free stale buffers, then allocate N
        rb0 = bytearray(20)
        _struct.pack_into('<III', rb0, 0, 0, _V4L2_BUF_TYPE_META_OUTPUT, _V4L2_MEMORY_MMAP)
        try:
            fcntl.ioctl(fd, _VIDIOC_REQBUFS, rb0)
        except OSError:
            pass
        rb = bytearray(20)
        _struct.pack_into('<III', rb, 0, _NUM_PARAMS_BUFS,
                          _V4L2_BUF_TYPE_META_OUTPUT, _V4L2_MEMORY_MMAP)
        fcntl.ioctl(fd, _VIDIOC_REQBUFS, rb)
        n_bufs = _struct.unpack_from('<I', rb, 0)[0]

        # Build the params payload once
        params_data = bytearray(_ISP3X_PARAMS_SIZE)
        mask = _ISP3X_MODULE_SHARP
        _struct.pack_into('<Q', params_data,  0, mask)  # module_en_update
        _struct.pack_into('<Q', params_data,  8, mask)  # module_ens
        _struct.pack_into('<Q', params_data, 16, mask)  # module_cfg_update
        off = _ISP3X_SHARP_CFG_OFF
        params_data[off + 0] = 0            # bypass = off
        params_data[off + 3] = sharp_ratio  # sharp_ratio
        params_data[off + 4] = 32           # bf_ratio
        params_data[off + 5] = 32           # gaus_ratio
        params_data[off + 6] = 32           # pbf_ratio
        # luma_dx[7] — luma segment widths
        for i in range(7):
            params_data[off + 7 + i] = 32
        params_data[off + 14] = 2   # bf_sigma_shift
        params_data[off + 15] = 2   # pbf_sigma_shift
        # pbf_coef[3]
        params_data[off + 16] = 16; params_data[off + 17] = 32; params_data[off + 18] = 16
        # bf_coef[3]
        params_data[off + 19] = 16; params_data[off + 20] = 32; params_data[off + 21] = 16
        # gaus_coef[6]
        for i, v in enumerate([8, 16, 24, 24, 16, 8]):
            params_data[off + 22 + i] = v
        # u16 fields (packed, start at off+28):
        # pbf_sigma_inv[8], bf_sigma_inv[8], clip_hf[8]
        for i in range(8):
            _struct.pack_into('<H', params_data, off + 28 + i * 2, 256)   # pbf_sigma_inv
        for i in range(8):
            _struct.pack_into('<H', params_data, off + 44 + i * 2, 256)   # bf_sigma_inv
        for i in range(8):
            _struct.pack_into('<H', params_data, off + 60 + i * 2, 1023)  # clip_hf

        # Write params to each buffer, QUERYBUF + mmap + write + QBUF
        buf_len = 0
        for idx in range(n_bufs):
            qb = bytearray(88)
            _struct.pack_into('<II', qb, 0, idx, _V4L2_BUF_TYPE_META_OUTPUT)
            fcntl.ioctl(fd, _VIDIOC_QUERYBUF, qb)
            moff = _struct.unpack_from('<I', qb, 64)[0]
            blen = _struct.unpack_from('<I', qb, 72)[0]
            buf_len = blen

            buf = _mmap.mmap(fd, blen, _mmap.MAP_SHARED,
                             _mmap.PROT_READ | _mmap.PROT_WRITE, offset=moff)
            buf.seek(0)
            buf.write(bytes(params_data[:blen]))
            buf.close()

            qb2 = bytearray(88)
            _struct.pack_into('<II', qb2,  0, idx, _V4L2_BUF_TYPE_META_OUTPUT)
            _struct.pack_into('<I',  qb2,  8, blen)
            _struct.pack_into('<I',  qb2, 60, _V4L2_MEMORY_MMAP)
            fcntl.ioctl(fd, _VIDIOC_QBUF, qb2)

        # Store fd globally — STREAMON is deferred until after capture starts
        # (calling STREAMON on params before capture causes ISP to hang).
        _params_fd = fd
        _params_buf_len = buf_len
        fd = -1
        print(f"ISP sharpening configured (ratio={sharp_ratio}) via {params_dev}")
    except OSError as e:
        print(f"ISP sharp: config failed: {e}")
    finally:
        if fd >= 0:
            os.close(fd)  # only reached on failure; success path stores fd in _params_fd


def activate_isp_sharpening():
    """Start streaming on the params device and spawn the recycler thread.

    MUST be called AFTER start_capture() — the ISP hangs if params STREAMON
    happens before the main capture path is streaming.
    """
    global _params_stop, _params_thread
    if _params_fd < 0:
        return
    try:
        fcntl.ioctl(_params_fd, _VIDIOC_STREAMON,
                     _struct.pack('<I', _V4L2_BUF_TYPE_META_OUTPUT))
    except OSError as e:
        print(f"ISP sharp: STREAMON failed: {e}")
        return
    stop_ev = threading.Event()
    t = threading.Thread(target=_params_recycler,
                         args=(_params_fd, _params_buf_len, stop_ev), daemon=True)
    t.start()
    _params_stop = stop_ev
    _params_thread = t
    print("ISP sharpening activated")


def active_pipeline(isp_requested: bool, isp_dev: str,
                    cw: int, ch: int) -> tuple[str, str, bool]:
    """
    Return (device, pixfmt, active_isp) for the given mode dimensions.

    ISP minimum lowered to 32x32 in rkisp.h — all sensor modes can use ISP.
    """
    if isp_requested and cw >= ISP_MIN_W and ch >= ISP_MIN_H:
        return isp_dev, "NV12", True
    return RAW_DEVICE, RAW_PIXFMT, False


def configure_isp_pipeline(media_dev: str, width: int, height: int):
    """
    Set rkisp-isp-subdev input and output pad formats for the given resolution.

    Must be called before start_capture() whenever the sensor resolution changes.
    Without this, the ISP subdev retains the previous format and produces
    incomplete/corrupt frames at the new size.

    Pad :2 is always set to the same size as pad :0 (the ISP driver forces this
    via out_crop anyway).  Hardware downscaling is triggered by requesting a
    smaller format on the capture device S_FMT — the mainpath resizer (MRSZ)
    activates automatically when stream->out_fmt < stream->dcrop.

    The rkcif format-prime (setting /dev/video0 format WITHOUT streaming) is
    required to re-activate the SDITF bridge after a sensor mode change.
    Without it, the ISP gets zero frames and rkisp_stream_stop times out.
    """
    # Prime rkcif to re-activate the SDITF bridge (no stream is started)
    subprocess.run(
        ["v4l2-ctl", "-d", RAW_DEVICE,
         f"--set-fmt-video=width={width},height={height},pixelformat={RAW_PIXFMT}"],
        capture_output=True,
    )
    subprocess.run(
        ["media-ctl", "-d", media_dev, "--set-v4l2",
         f'"rkisp-isp-subdev":0[fmt:Y10_1X10/{width}x{height}]'],
        capture_output=True,
    )
    # Crop must also be reset — stale crop from a prior mode causes CIF_ISP_PIC_SIZE_ERROR
    subprocess.run(
        ["media-ctl", "-d", media_dev, "--set-v4l2",
         f'"rkisp-isp-subdev":0[crop:(0,0)/{width}x{height}]'],
        capture_output=True,
    )
    subprocess.run(
        ["media-ctl", "-d", media_dev, "--set-v4l2",
         f'"rkisp-isp-subdev":2[fmt:YUYV8_2X8/{width}x{height}]'],
        capture_output=True,
    )


def query_stride(device: str, pixfmt: str, width: int, height: int) -> int:
    """Query the actual bytes-per-line from the driver for a given resolution."""
    if pixfmt in ("GREY", "NV12", "NV21"):
        min_stride = width
    else:
        min_stride = (width * 10 + 7) // 8
    fallback = (min_stride + 255) & ~255
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", "-d", device,
             f"--set-fmt-video=width={width},height={height},pixelformat={pixfmt}",
             "--get-fmt-video"],
            text=True,
            timeout=5,
        )
        m = re.search(r"Bytes per Line\s*:\s*(\d+)", out)
        queried = int(m.group(1)) if m else 0
        return queried if queried >= min_stride else fallback
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return fallback


def query_video_layout(device: str, pixfmt: str, width: int, height: int) -> tuple[int, int, int, int]:
    """
    Query driver-negotiated bytesperline and sizeimage for robust frame parsing.
    """
    min_stride = width if pixfmt in ("GREY", "NV12", "NV21") else (width * 10 + 7) // 8
    min_size = min_stride * height if pixfmt != "NV12" else (min_stride * height * 3) // 2
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", "-d", device,
             f"--set-fmt-video=width={width},height={height},pixelformat={pixfmt}",
             "--get-fmt-video"],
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
        stride = max(stride, min_stride)
        sizeimage = max(sizeimage, min_size)
        return stride, sizeimage, fmt_w, fmt_h
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return min_stride, min_size, width, height


def frame_payload_size(pixfmt: str, stride: int, height: int) -> int:
    """
    Return expected per-frame payload bytes in v4l2-ctl stdout stream.

    For this script, stream framing is safest when derived from negotiated
    bytesperline + pixel format, rather than trusting sizeimage blindly.
    """
    if pixfmt == "NV12":
        return (stride * height * 3) // 2
    return stride * height


_raw10_debug_done = False

def unpack_raw10(data: bytes, width: int, height: int, stride: int) -> np.ndarray:
    """
    Unpack a Rockchip rkcif RAW10 frame to 8-bit grayscale.

    The rkcif stores RAW10 as a continuous little-endian bitstream:
    10 bits per pixel packed sequentially across bytes, NOT in the
    standard MIPI CSI-2 format ([MSB0,MSB1,MSB2,MSB3,LSBs]).

    For each group of 5 bytes (40 bits = 4 × 10-bit pixels):
      P0 = bits  0–9  = byte0[7:0] | byte1[1:0]<<8
      P1 = bits 10–19 = byte1[7:2] | byte2[3:0]<<6
      P2 = bits 20–29 = byte2[7:4] | byte3[5:0]<<4
      P3 = bits 30–39 = byte3[7:6] | byte4[7:0]<<2

    Each 10-bit value is then >>2 to produce 8-bit output.
    """
    global _raw10_debug_done
    raw = np.frombuffer(data, dtype=np.uint8).reshape(height, stride)
    data_bytes_per_line = width * 10 // 8
    groups = raw[:, :data_bytes_per_line].reshape(height, width // 4, 5)

    b0 = groups[:, :, 0].astype(np.uint16)
    b1 = groups[:, :, 1].astype(np.uint16)
    b2 = groups[:, :, 2].astype(np.uint16)
    b3 = groups[:, :, 3].astype(np.uint16)
    b4 = groups[:, :, 4].astype(np.uint16)

    # Extract 10-bit pixels from LE continuous bitstream, then >>2 for 8-bit
    P0 = ((b0 | ((b1 & 0x03) << 8)) >> 2).astype(np.uint8)
    P1 = (((b1 >> 2) | ((b2 & 0x0F) << 6)) >> 2).astype(np.uint8)
    P2 = (((b2 >> 4) | ((b3 & 0x3F) << 4)) >> 2).astype(np.uint8)
    P3 = (((b3 >> 6) | (b4 << 2)) >> 2).astype(np.uint8)

    frame = np.stack([P0, P1, P2, P3], axis=-1).reshape(height, width)

    if not _raw10_debug_done:
        _raw10_debug_done = True
        n_dump = min(8, groups.shape[1])
        print(f"\n=== RAW10 DIAGNOSTIC (row 0, first {n_dump} groups) ===")
        print(f"    width={width}  height={height}  stride={stride}")
        print(f"    Format: LE continuous bitstream (rkcif compact RAW10)")
        for g in range(n_dump):
            b = groups[0, g]
            p = [P0[0, g], P1[0, g], P2[0, g], P3[0, g]]
            print(f"    group[{g}]: bytes=[{b[0]:02x} {b[1]:02x} {b[2]:02x} {b[3]:02x} {b[4]:02x}]"
                  f"  → pixels=[{p[0]:3d} {p[1]:3d} {p[2]:3d} {p[3]:3d}]")
        col_means = frame.mean(axis=0)[:16]
        print(f"    LE bitstream col means [0:16]: {[f'{v:.1f}' for v in col_means]}")
        print("=== END RAW10 DIAGNOSTIC ===\n")

    return frame


def unpack_nv12_y(data: bytes, width: int, height: int, y_stride: int) -> np.ndarray:
    """Extract Y plane from NV12 with proper stride handling."""
    y_size = y_stride * height
    y_plane = np.frombuffer(data[:y_size], dtype=np.uint8).reshape(height, y_stride)
    return y_plane[:, :width]


def set_sensor_mode(sensor_fps: int, vblank: int):
    """Switch the sensor mode via s_frame_interval and set vblank."""
    subprocess.run(
        ["v4l2-ctl", "-d", SENSOR_SUBDEV,
         f"--set-subdev-fps=pad=0,fps={sensor_fps}"],
        capture_output=True,
    )
    subprocess.run(
        ["v4l2-ctl", "-d", SENSOR_SUBDEV,
         f"--set-ctrl=vertical_blanking={vblank}"],
        capture_output=True,
    )


def prime_video_format(device: str, pixfmt: str, width: int, height: int):
    """One-shot format re-prime to sync CIF receiver expectations after mode switch."""
    subprocess.run(
        ["v4l2-ctl", "-d", device,
         f"--set-fmt-video=width={width},height={height},pixelformat={pixfmt}"],
        capture_output=True,
    )


def negotiate_layout_with_guard(device: str, pixfmt: str,
                                req_w: int, req_h: int) -> tuple[int, int, int, int, int]:
    """
    Query negotiated layout with a strict dimension guard.

    Performs one-shot format re-prime and a single retry. Returns
    (stride, sizeimage, cap_w, cap_h, payload).

    If requested and negotiated dimensions still differ after retry, this
    emits a warning and continues with the negotiated layout.
    """
    for attempt in (1, 2):
        prime_video_format(device, pixfmt, req_w, req_h)
        stride, sizeimage, cap_w, cap_h = query_video_layout(device, pixfmt, req_w, req_h)
        payload = frame_payload_size(pixfmt, stride, cap_h)
        if (cap_w, cap_h) == (req_w, req_h):
            return stride, sizeimage, cap_w, cap_h, payload
        if attempt == 1:
            print(f"Guard retry: requested {req_w}x{req_h}, negotiated {cap_w}x{cap_h} (attempt 1)")
            time.sleep(MODE_SWITCH_RETRY_SETTLE_S)

    print(f"WARNING: continuing with mismatched negotiated size "
          f"(requested {req_w}x{req_h}, got {cap_w}x{cap_h})")
    return stride, sizeimage, cap_w, cap_h, payload


def log_mode_runtime(mode_idx: int,
                     req_cw: int, req_ch: int,
                     req_sensor_fps: int, req_vblank: int,
                     cap_w: int, cap_h: int,
                     stride: int, payload: int, sizeimage: int,
                     active_isp: bool):
    """Print requested vs negotiated mode state to catch silent mode mismatches."""
    dw, dh = SUPPORTED_MODES[mode_idx][4], SUPPORTED_MODES[mode_idx][5]
    subdev_fps = read_subdev_fps_string()
    mrsz_note = ""
    if active_isp and (req_cw, req_ch) != (dw, dh):
        mrsz_note = f" (ISP MRSZ {req_cw}x{req_ch}->{dw}x{dh})"
    print(f"Runtime mode check [{mode_idx+1}]: requested={req_cw}x{req_ch}@{req_sensor_fps} vblank={req_vblank} "
          f"negotiated={cap_w}x{cap_h} stride={stride} payload={payload} size={sizeimage} "
          f"path={'ISP' if active_isp else 'RAW'}{mrsz_note}")
    print(f"  subdev fps: {subdev_fps}")
    # For MRSZ modes, negotiated should match dw x dh (not cw x ch)
    if (cap_w, cap_h) != (dw, dh):
        print(f"  WARNING: negotiated {cap_w}x{cap_h} differs from expected output {dw}x{dh}."
              " This can indicate a mode-selection mismatch.")


def set_ctrl(name: str, value: int):
    """Set a named V4L2 control on the sensor subdev."""
    subprocess.run(
        ["v4l2-ctl", "-d", SENSOR_SUBDEV, f"--set-ctrl={name}={value}"],
        capture_output=True,
    )


def get_ctrl(name: str, default: int) -> int:
    """Read a named V4L2 control from the sensor subdev."""
    r = subprocess.run(
        ["v4l2-ctl", "-d", SENSOR_SUBDEV, f"--get-ctrl={name}"],
        capture_output=True, text=True,
    )
    m = re.search(rf"{name}:\s*(\d+)", r.stdout)
    return int(m.group(1)) if m else default


def get_ctrl_meta(name: str) -> tuple[int, int, int, int, int] | None:
    """
    Parse --list-ctrls output for one control.
    Returns (min, max, step, default, value), or None if unavailable.
    """
    r = subprocess.run(
        ["v4l2-ctl", "-d", SENSOR_SUBDEV, "--list-ctrls"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return None
    pat = (rf"^\s*{re.escape(name)}\b.*?:\s*min=(\d+)\s+max=(\d+)\s+step=(\d+)\s+"
           rf"default=(\d+)\s+value=(\d+)")
    for line in r.stdout.splitlines():
        m = re.search(pat, line)
        if m:
            return tuple(int(m.group(i)) for i in range(1, 6))
    return None


def compute_line_time_us(sensor_fps: int, capture_h: int, vblank: int) -> float:
    """Estimate line time from selected mode fps and total frame lines."""
    total_lines = max(1, capture_h + vblank)
    return 1_000_000.0 / max(1.0, float(sensor_fps) * float(total_lines))


def lines_to_us(lines: int, line_time_us: float) -> int:
    return max(1, int(round(lines * line_time_us)))


def us_to_lines(exposure_us: int, line_time_us: float) -> int:
    return max(1, int(round(exposure_us / max(line_time_us, 1e-6))))


def apply_exposure_us(request_us: int, line_time_us: float,
                      exp_min: int, exp_max: int) -> tuple[int, int, bool]:
    """
    Apply requested exposure in microseconds, with line-based hardware clamp.
    Returns (applied_us, applied_lines, clamped).
    """
    req_lines = us_to_lines(request_us, line_time_us)
    target_lines = min(max(req_lines, exp_min), exp_max)
    clamped = target_lines != req_lines
    set_ctrl("exposure", target_lines)
    applied_lines = get_ctrl("exposure", target_lines)
    applied_us = lines_to_us(applied_lines, line_time_us)
    return applied_us, applied_lines, clamped


def apply_exposure_lines(request_lines: int, line_time_us: float,
                         exp_min: int, exp_max: int) -> tuple[int, int, bool]:
    """
    Apply requested exposure in line units directly.
    Returns (applied_us, applied_lines, clamped).
    """
    target_lines = min(max(request_lines, exp_min), exp_max)
    clamped = target_lines != request_lines
    set_ctrl("exposure", target_lines)
    applied_lines = get_ctrl("exposure", target_lines)
    applied_us = lines_to_us(applied_lines, line_time_us)
    return applied_us, applied_lines, clamped


def compute_effective_exposure_limits(
    sensor_h: int,
    vblank_now: int,
    ctrl_min: int,
    ctrl_max: int,
    line_time_us: float,
) -> tuple[int, int, int, int]:
    """
    Build a mode-aware exposure range.

    Returns (effective_min, effective_max, mode_max, startup_lines).
    """
    mode_max = max(ctrl_min, sensor_h + vblank_now - EXPOSURE_MARGIN_LINES)
    absolute_max = max(ctrl_min, min(ctrl_max, mode_max))
    headroom_lines = max(1, int(math.ceil(EXPOSURE_MAX_HEADROOM_US / max(line_time_us, 1e-6))))
    effective_max = max(ctrl_min, absolute_max - headroom_lines)
    startup_lines = effective_max
    return ctrl_min, effective_max, mode_max, startup_lines


def start_capture(device: str, pixfmt: str, width: int, height: int,
                  capture_stderr: bool = False) -> subprocess.Popen:
    """Start v4l2-ctl streaming to stdout."""
    return subprocess.Popen(
        [
            "v4l2-ctl", "-d", device,
            f"--set-fmt-video=width={width},height={height},pixelformat={pixfmt}",
            "--stream-mmap", "--stream-to=-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE if capture_stderr else subprocess.DEVNULL,
        bufsize=0,
    )


@dataclass
class DrainMetrics:
    """Runtime metrics for drain_to_latest behavior."""
    mode: str
    skip_initial_calls: int = 10
    calls_total: int = 0
    calls_with_frame: int = 0
    frames_delivered: int = 0
    latency_calls: int = 0
    latency_total_time_s: float = 0.0
    best_time_s: float = float("inf")
    worst_time_s: float = 0.0

    def record(self, elapsed_s: float, frames_read: int):
        self.calls_total += 1
        if frames_read <= 0:
            return
        self.calls_with_frame += 1
        self.frames_delivered += frames_read
        # Ignore the first N startup drain calls for latency stats.
        if self.calls_total <= self.skip_initial_calls:
            return
        self.latency_calls += 1
        self.latency_total_time_s += elapsed_s
        if elapsed_s < self.best_time_s:
            self.best_time_s = elapsed_s
        if elapsed_s > self.worst_time_s:
            self.worst_time_s = elapsed_s

    def frames_per_second(self, app_runtime_s: float) -> float:
        if app_runtime_s <= 0:
            return 0.0
        return self.frames_delivered / app_runtime_s

    def avg_call_time_ms(self) -> float:
        if self.latency_calls <= 0:
            return 0.0
        return (self.latency_total_time_s / self.latency_calls) * 1000.0

    def worst_time_ms(self) -> float:
        if self.latency_calls <= 0:
            return 0.0
        return self.worst_time_s * 1000.0

    def best_time_ms(self) -> float:
        if self.latency_calls <= 0:
            return 0.0
        return self.best_time_s * 1000.0


@dataclass
class PerSecondTelemetry:
    """Per-second runtime telemetry bucket for pipeline diagnosis."""
    second_index: int
    wall_duration_s: float = 0.0
    frames_delivered: int = 0
    frames_displayed: int = 0
    drain_calls: int = 0
    drain_total_s: float = 0.0
    drain_best_s: float = float("inf")
    drain_worst_s: float = 0.0
    unpack_calls: int = 0
    unpack_total_s: float = 0.0
    unpack_best_s: float = float("inf")
    unpack_worst_s: float = 0.0
    display_wait_calls: int = 0
    display_wait_total_s: float = 0.0
    display_wait_best_s: float = float("inf")
    display_wait_worst_s: float = 0.0
    pipe_bytes_samples: int = 0
    pipe_bytes_sum: int = 0
    pipe_bytes_max: int = 0
    producer_stderr_lines: int = 0
    producer_warn_error_lines: int = 0
    producer_drop_like_lines: int = 0
    no_frame_timeouts: int = 0

    def record_drain(self, elapsed_s: float, frames_read: int):
        self.drain_calls += 1
        self.frames_delivered += max(0, frames_read)
        self.drain_total_s += elapsed_s
        if elapsed_s < self.drain_best_s:
            self.drain_best_s = elapsed_s
        if elapsed_s > self.drain_worst_s:
            self.drain_worst_s = elapsed_s

    def record_unpack(self, elapsed_s: float):
        self.unpack_calls += 1
        self.unpack_total_s += elapsed_s
        if elapsed_s < self.unpack_best_s:
            self.unpack_best_s = elapsed_s
        if elapsed_s > self.unpack_worst_s:
            self.unpack_worst_s = elapsed_s

    def record_display_wait(self, elapsed_s: float):
        self.display_wait_calls += 1
        self.display_wait_total_s += elapsed_s
        if elapsed_s < self.display_wait_best_s:
            self.display_wait_best_s = elapsed_s
        if elapsed_s > self.display_wait_worst_s:
            self.display_wait_worst_s = elapsed_s

    def record_pipe_bytes(self, queued_bytes: int):
        q = max(0, int(queued_bytes))
        self.pipe_bytes_samples += 1
        self.pipe_bytes_sum += q
        if q > self.pipe_bytes_max:
            self.pipe_bytes_max = q

    def to_dict(self, cpu_util_percent: float) -> dict:
        avg_ms = (self.drain_total_s / self.drain_calls) * 1000.0 if self.drain_calls > 0 else 0.0
        worst_ms = self.drain_worst_s * 1000.0 if self.drain_calls > 0 else 0.0
        best_ms = self.drain_best_s * 1000.0 if self.drain_calls > 0 else 0.0
        unpack_avg_ms = (self.unpack_total_s / self.unpack_calls) * 1000.0 if self.unpack_calls > 0 else 0.0
        unpack_worst_ms = self.unpack_worst_s * 1000.0 if self.unpack_calls > 0 else 0.0
        unpack_best_ms = self.unpack_best_s * 1000.0 if self.unpack_calls > 0 else 0.0
        display_wait_avg_ms = (self.display_wait_total_s / self.display_wait_calls) * 1000.0 if self.display_wait_calls > 0 else 0.0
        display_wait_worst_ms = self.display_wait_worst_s * 1000.0 if self.display_wait_calls > 0 else 0.0
        display_wait_best_ms = self.display_wait_best_s * 1000.0 if self.display_wait_calls > 0 else 0.0
        return {
            "second_index": self.second_index,
            "wall_duration_s": self.wall_duration_s,
            "frames_delivered_second": self.frames_delivered,
            "frames_displayed_second": self.frames_displayed,
            "drain_calls_second": self.drain_calls,
            "drain_frames_per_call_avg": (
                self.frames_delivered / self.drain_calls if self.drain_calls > 0 else 0.0
            ),
            "drain_avg_ms": avg_ms,
            "drain_worst_ms": worst_ms,
            "drain_best_ms": best_ms,
            "unpack_ms_avg": unpack_avg_ms,
            "unpack_ms_worst": unpack_worst_ms,
            "unpack_ms_best": unpack_best_ms,
            "display_wait_ms_avg": display_wait_avg_ms,
            "display_wait_ms_worst": display_wait_worst_ms,
            "display_wait_ms_best": display_wait_best_ms,
            "pipe_bytes_available_avg": (
                self.pipe_bytes_sum / self.pipe_bytes_samples if self.pipe_bytes_samples > 0 else 0.0
            ),
            "pipe_bytes_available_max": self.pipe_bytes_max,
            "pipe_bytes_samples": self.pipe_bytes_samples,
            "producer_stderr_lines_second": self.producer_stderr_lines,
            "producer_warn_error_lines_second": self.producer_warn_error_lines,
            "producer_drop_like_lines_second": self.producer_drop_like_lines,
            "cpu_util_percent": cpu_util_percent,
            "no_frame_timeouts_second": self.no_frame_timeouts,
        }


def print_drain_metrics(metrics: DrainMetrics, app_runtime_s: float):
    """Print drain mode performance summary after app exit."""
    print("\n=== drain_to_latest metrics ===")
    print(f"  drain mode: {metrics.mode}")
    print(f"  app runtime: {app_runtime_s:.3f} s")
    print(f"  calls total: {metrics.calls_total}")
    print(f"  calls with frame: {metrics.calls_with_frame}")
    print(f"  startup drain calls excluded from latency stats: {metrics.skip_initial_calls}")
    print(f"  latency-sampled calls: {metrics.latency_calls}")
    print(f"  frames delivered (after draining): {metrics.frames_delivered}")
    print(f"  1) frames delivered/sec (frames/app_runtime): {metrics.frames_per_second(app_runtime_s):.2f}")
    print(f"  2) avg drain call time:                    {metrics.avg_call_time_ms():.3f} ms")
    print(f"  3) worst drain call time:                  {metrics.worst_time_ms():.3f} ms")
    print(f"  4) best drain call time:                   {metrics.best_time_ms():.3f} ms")


def pipe_bytes_available(fd: int) -> int:
    """Return unread byte count currently queued in a pipe fd (best effort)."""
    try:
        req = _struct.pack("I", 0)
        out = fcntl.ioctl(fd, termios.FIONREAD, req)
        return int(_struct.unpack("I", out)[0])
    except OSError:
        return 0


def read_exact_fd(fd: int, nbytes: int) -> bytes:
    """Read exactly nbytes from fd unless EOF; may return short on EOF."""
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def discard_exact_fd(fd: int, nbytes: int) -> int:
    """Discard up to nbytes from fd and return bytes actually discarded."""
    remaining = nbytes
    chunk_size = 1 << 20
    while remaining > 0:
        chunk = os.read(fd, min(remaining, chunk_size))
        if not chunk:
            break
        remaining -= len(chunk)
    return nbytes - remaining


FPN_FRAMES = 64  # number of frames averaged for calibration


def calibrate_fpn(proc: subprocess.Popen, frame_size: int,
                  width: int, height: int, stride: int,
                  isp_mode: bool) -> np.ndarray:
    """
    Capture FPN_FRAMES frames of a uniform surface and return per-pixel
    gain correction factors (float32, shape=(height, width)).

    This corrects 2D fixed-pattern noise: both the 4-phase column amplifier
    gain mismatch AND individual pixel offset/gain variation. Requires the
    camera to be pointed at a uniformly illuminated surface (white paper, etc).
    """
    acc = np.zeros((height, width), dtype=np.float64)
    fd = proc.stdout.fileno()
    for _ in range(FPN_FRAMES):
        data = read_exact_fd(fd, frame_size)
        if len(data) < frame_size:
            break
        if isp_mode:
            frame = unpack_nv12_y(data, width, height, stride).astype(np.float64)
        else:
            frame = unpack_raw10(data, width, height, stride).astype(np.float64)
        acc += frame
    pixel_mean = acc / FPN_FRAMES
    global_mean = float(pixel_mean.mean())
    # Per-pixel gain: multiply pixels by this to equalize all FPN
    return (global_mean / np.maximum(pixel_mean, 1.0)).astype(np.float32)


def apply_fpn(frame: np.ndarray, fpn: np.ndarray) -> np.ndarray:
    """Apply per-column gain correction from FPN calibration."""
    corrected = frame.astype(np.float32) * fpn
    return np.clip(corrected, 0, 255).astype(np.uint8)


def column_normalize(frame: np.ndarray) -> np.ndarray:
    """
    Per-frame multiplicative column normalization — no calibration required.

    For each column, scale pixel values so the column mean matches the
    global image mean.  This corrects both DC offset and gain mismatch
    (e.g. 4-phase Bayer channel gain differences in subsampled RAW modes).

    Limitation: vertical features spanning the full frame height will be
    partially suppressed.
    """
    col_mean = frame.mean(axis=0, keepdims=True).astype(np.float32)
    global_mean = float(frame.mean())
    corrected = frame.astype(np.float32) * (global_mean / np.maximum(col_mean, 1.0))
    return np.clip(corrected, 0, 255).astype(np.uint8)


def drain_to_latest_legacy(proc: subprocess.Popen, frame_size: int) -> tuple[bytes, int]:
    """
    Read frames until the pipe has less than one frame buffered.
    Returns (latest_frame_data, total_frames_read), or (b'', 0) if no frame
    arrives within 200 ms (keeps the UI responsive even if the stream stalls).
    """
    import select
    fd = proc.stdout.fileno()
    ready, _, _ = select.select([fd], [], [], 0.2)
    if not ready:
        return b"", 0
    data = read_exact_fd(fd, frame_size)
    if len(data) < frame_size:
        return data, 1
    count = 1
    while True:
        ready, _, _ = select.select([fd], [], [], 0)
        if not ready:
            break
        chunk = read_exact_fd(fd, frame_size)
        if len(chunk) < frame_size:
            break
        data = chunk  # discard previous, keep latest
        count += 1
    return data, count


def drain_to_latest_fionread(proc: subprocess.Popen, frame_size: int) -> tuple[bytes, int]:
    """
    Optimized drain: use FIONREAD backlog estimate, floor to full frames,
    bulk-discard stale frames, then read one latest full frame.

    Returns (latest_frame_data, total_frames_read), or (b'', 0) if no frame
    arrives within 200 ms.
    """
    import select
    fd = proc.stdout.fileno()
    ready, _, _ = select.select([fd], [], [], 0.2)
    if not ready:
        return b"", 0

    data = read_exact_fd(fd, frame_size)
    if len(data) < frame_size:
        return data, 1
    count = 1

    while True:
        queued_bytes = pipe_bytes_available(fd)
        queued_full_frames = queued_bytes // frame_size  # floor => full frames only
        if queued_full_frames <= 0:
            break

        stale_frames = queued_full_frames - 1
        if stale_frames > 0:
            to_discard = stale_frames * frame_size
            discarded = discard_exact_fd(fd, to_discard)
            discarded_full = discarded // frame_size
            count += discarded_full
            if discarded_full < stale_frames:
                break

        latest = read_exact_fd(fd, frame_size)
        if len(latest) < frame_size:
            break
        data = latest
        count += 1

    return data, count


def drain_to_latest(proc: subprocess.Popen, frame_size: int,
                    mode: str = "legacy") -> tuple[bytes, int]:
    """Dispatch to selected drain strategy."""
    if mode == "fionread":
        return drain_to_latest_fionread(proc, frame_size)
    return drain_to_latest_legacy(proc, frame_size)


def main():
    global SENSOR_SUBDEV
    parser = argparse.ArgumentParser(description="OV9281 camera test (RK3588)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--isp", action="store_true",
                       help="Use rkisp pipeline (GREY/Y8, hardware FPN correction)")
    group.add_argument("--raw", action="store_true",
                       help="Use rkcif pipeline (BG10 raw, default)")
    parser.add_argument(
        "--drain-mode",
        choices=["legacy", "fionread"],
        default="fionread",
        help=("Frame drain strategy: legacy=sequential reads/discards, "
              "fionread=queue-size based bulk stale-frame skip."),
    )
    parser.add_argument(
        "--mode",
        type=int,
        choices=range(1, len(SUPPORTED_MODES) + 1),
        default=1,
        help="Startup capture mode index (1-8) from SUPPORTED_MODES.",
    )
    parser.add_argument(
        "--exposure-us",
        type=int,
        default=None,
        help=("Startup exposure override in microseconds. Converted to exposure lines/register "
              "value per-mode and clamped only to exposure ctrl min/max (bypasses mode effective cap)."),
    )
    parser.add_argument(
        "--gain",
        type=int,
        default=None,
        help="Startup analogue gain override (sensor register units, e.g. 16=1x, 32=2x). Clamped to ctrl range.",
    )
    parser.add_argument(
        "--telemetry-seconds",
        type=int,
        default=0,
        help="Run for N seconds and auto-exit while recording per-second telemetry (0=disabled).",
    )
    parser.add_argument(
        "--telemetry-json",
        type=str,
        default="",
        help="Write per-second telemetry to this JSON file path.",
    )
    args = parser.parse_args()
    if args.exposure_us is not None and args.exposure_us <= 0:
        parser.error("--exposure-us must be > 0")
    if args.gain is not None and args.gain <= 0:
        parser.error("--gain must be > 0")
    if args.telemetry_seconds < 0:
        parser.error("--telemetry-seconds must be >= 0")
    isp_mode = args.isp
    drain_mode = args.drain_mode
    startup_mode = args.mode
    exposure_override_us = args.exposure_us
    gain_override = args.gain
    telemetry_seconds = args.telemetry_seconds
    telemetry_json_path = args.telemetry_json
    telemetry_enabled = telemetry_seconds > 0 or bool(telemetry_json_path)

    isp_media_dev = ""
    isp_dev = ""
    if isp_mode:
        isp_media_dev, isp_dev = find_isp_devices()
        if not isp_dev:
            print("ERROR: rkisp device not found. Is the updated dtbo installed?")
            print("  sudo reboot  (if dtbo was just updated)")
            sys.exit(1)
        pipeline_label = (f"ISP ({isp_dev}, NV12→Y for eligible modes;"
                          f" RAW forced for modes 1/4/5; modes 6/7/8 use ISP natively)")
    else:
        pipeline_label = f"RAW ({RAW_DEVICE}, BG10)"

    print("OV9281 camera test (RK3588)\n")
    print(f"Pipeline: {pipeline_label}\n")
    print(f"Drain mode: {drain_mode}\n")
    print(f"Startup mode: {startup_mode}\n")
    if exposure_override_us is not None:
        print(f"Startup exposure override: {exposure_override_us} us (mode cap bypass enabled)\n")
    print("Modes:")
    for i, (cw, ch, sfps, vb, dw, dh) in enumerate(SUPPORTED_MODES, start=1):
        label = f"{dw}x{dh} @ ~{sfps} fps  (vblank={vb})"
        if (cw, ch) != (dw, dh):
            label += f"  [capture {cw}x{ch}, scaled]"
        print(f"  {i}: {label}")
    print("\nControls:")
    print("  1-8 : switch mode")
    print(f"  +/- : adjust exposure (step {EXPOSURE_STEP_LINES} line, mode-dependent us)")
    print("  [/] : analog gain -/+ 8  (range 16-248)")
    print("  ,/. : brightness -/+ 1   (range 1-228, shifts black level)")
    print("  b   : apply sharpness baseline (exp=120, gain=16, br=200, dg=1.0)")
    print("  k   : save current frame + metadata (captures/sharpness_ab)")
    print("  g/f : ISP digital gain +/-0.5  (software Y multiplier, ISP mode only)")
    print("  s/a : ISP sharpening +/-8      (hardware SHARP ratio 0-255, ISP mode only)")
    print("  t   : cycle test pattern (0=off, 1-4=sensor bars)")
    print("  n   : toggle per-frame column normalization (removes stripes instantly)")
    print("  c   : calibrate FPN correction (point at uniform surface)")
    print("  C   : clear all correction")
    print("  p   : pause/unpause (freeze frame for inspection)")
    print("  q or Esc : quit\n")

    kill_stale_capture()
    SENSOR_SUBDEV = find_ov9281_subdev()
    if not SENSOR_SUBDEV:
        print("ERROR: OV9281 subdev not found in /sys/class/video4linux/v4l-subdev*/name")
        print("  This indicates sensor probe/bind failed; aborting instead of using fallback node.")
        print("  Check:")
        print("    - dmesg | grep -Ei 'ov9281|rkcif|csi2|probe|error'")
        print("    - v4l2-ctl --list-devices")
        print("    - media-ctl -d /dev/media0 -p")
        sys.exit(1)
    print(f"Using OV9281 subdev: {SENSOR_SUBDEV}\n")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    current_idx = startup_mode - 1
    sharp_ratio = 16         # ISP hardware sharpening strength (0-255)
    cw, ch, sensor_fps, vblank, dw, dh = SUPPORTED_MODES[current_idx]
    set_sensor_mode(sensor_fps, vblank)   # must be first: subdev mode sets capture dims
    time.sleep(MODE_SWITCH_SETTLE_S)
    device, pixfmt, active_isp = active_pipeline(
                    isp_mode and current_idx not in RAW_FORCED_MODES, isp_dev, cw, ch)
    if active_isp:
        if is_tiny_highfps_mode(cw, ch, sensor_fps):
            sharp_ratio = 0
        configure_isp_pipeline(isp_media_dev, cw, ch)
        configure_isp_sharpening(isp_media_dev, sharp_ratio)
    negotiated = negotiate_layout_with_guard(device, pixfmt, dw, dh)
    # For ISP downscale modes: S_FMT sets dcrop=out_fmt (160x100), but MRSZ needs
    # dcrop=ISP input (320x200).  Reset crop via V4L2_SEL_TGT_CROP.
    if active_isp and (cw, ch) != (dw, dh):
        subprocess.run(
            ["v4l2-ctl", "-d", device,
             f"--set-selection=crop,left=0,top=0,width={cw},height={ch}"],
            capture_output=True,
        )
    stride, sizeimage, cap_w, cap_h, decode_payload = negotiated
    stream_chunk_size = max(sizeimage, decode_payload)
    if sizeimage != decode_payload:
        print(f"Layout note: stream_chunk(sizeimage)={sizeimage}, decode_payload={decode_payload} (stride={stride})")
    if sizeimage < decode_payload:
        print(f"WARNING: sizeimage ({sizeimage}) < decode payload ({decode_payload}); using {stream_chunk_size}")
    if (cap_w, cap_h) != (dw, dh):
        print(f"Layout warning: requested {dw}x{dh}, negotiated {cap_w}x{cap_h}")
    log_mode_runtime(current_idx, cw, ch, sensor_fps, vblank,
                     cap_w, cap_h, stride, decode_payload, sizeimage, active_isp)
    exp_info = get_ctrl_meta("exposure")
    if exp_info is not None:
        ctrl_min, ctrl_max, _, _, _ = exp_info
    else:
        ctrl_min, ctrl_max = 4, 3652
    vblank_now = get_ctrl("vertical_blanking", vblank)
    # Exposure timing must use sensor readout geometry (ch), not negotiated
    # ISP output geometry (cap_h). In mode 8, cap_h=100 but sensor_h=200.
    line_time_us = compute_line_time_us(sensor_fps, ch, vblank_now)
    exp_min, exp_max, mode_max, startup_lines = compute_effective_exposure_limits(
        ch, vblank_now, ctrl_min, ctrl_max, line_time_us
    )
    if exposure_override_us is not None:
        req_lines = us_to_lines(exposure_override_us, line_time_us)
        exposure_us, exposure_lines, clamped = apply_exposure_lines(
            req_lines,
            line_time_us,
            ctrl_min,
            ctrl_max,
        )
        print(f"Exposure override startup: requested={exposure_override_us}us ({req_lines}L) "
              f"applied={exposure_us}us ({exposure_lines}L) "
              f"ctrl=[{ctrl_min}..{ctrl_max}] mode_cap_bypassed"
              f"{' [clamped to ctrl range]' if clamped else ''}")
    else:
        exposure_us, exposure_lines, _ = apply_exposure_us(
            lines_to_us(startup_lines, line_time_us),
            line_time_us,
            exp_min,
            exp_max,
        )
    exposure_default_us = exposure_us
    gain        = get_ctrl("analogue_gain",   16)
    brightness  = get_ctrl("brightness",     200)
    # ISP mode starts dark by default (no rkaiq 3A); boost analogue gain immediately
    if active_isp:
        gain = 64
        set_ctrl("analogue_gain", gain)
    if gain_override is not None:
        gain = gain_override
        set_ctrl("analogue_gain", gain)
        print(f"Gain override startup: analogue_gain={gain}")
    # Keep ISP startup neutral to avoid edge-only look in tiny high-fps modes.
    isp_digital_gain = 1.0
    test_pat    = 0
    proc = start_capture(device, pixfmt, dw, dh, capture_stderr=telemetry_enabled)
    warmup_remaining = warmup_frames_for_mode(cw, ch, sensor_fps, active_isp)
    if warmup_remaining > 0:
        print(f"Warmup: dropping first {warmup_remaining} frame(s) after stream start")
    if active_isp:
        activate_isp_sharpening()
    print(f"Exposure timing: line={line_time_us:.3f}us ctrl=[{ctrl_min}..{ctrl_max}] "
          f"mode_max={mode_max} effective=[{exp_min}..{exp_max}] startup={startup_lines} lines "
          f"(max-100us clamp) "
          f"({lines_to_us(exp_min, line_time_us)}..{lines_to_us(exp_max, line_time_us)}us)")
    if active_isp and (cap_w, cap_h) != (cw, ch):
        print(f"ISP scale path: sensor={cw}x{ch} -> output={cap_w}x{cap_h}")
    print(f"Mode {current_idx+1}: {dw}x{dh} capture={cw}x{ch} negotiated={cap_w}x{cap_h} sensor_fps={sensor_fps} "
          f"vblank={vblank} stride={stride} decode_payload={decode_payload} stream_chunk={stream_chunk_size} size={sizeimage} "
          f"exp={exposure_us}us({exposure_lines}L) exp_default={exposure_default_us}us gain={gain} br={brightness} "
          f"{'ISP' if active_isp else 'RAW'}\n")

    fpn: np.ndarray | None = None  # per-column FPN correction from calibration, or None
    col_norm = False               # per-frame column normalization (no calibration needed)
    paused = False                 # freeze display when True
    frame_count = 0
    t_start = time.monotonic()
    drain_metrics = DrainMetrics(mode=drain_mode)
    app_start_s = time.perf_counter()

    telemetry_records: list[dict] = []
    telemetry_bucket = PerSecondTelemetry(second_index=0)
    telemetry_bucket_start_s = app_start_s
    telemetry_cpu_last_t = time.process_time()
    telemetry_cpu_last_wall = app_start_s
    telemetry_stop_due_to_duration = False

    producer_stderr_queue: queue.SimpleQueue[str] = queue.SimpleQueue()
    producer_stderr_thread: threading.Thread | None = None
    producer_stderr_tail: collections.deque[str] = collections.deque(maxlen=200)
    dmesg_start_mark = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    producer_drop_keywords = ("drop", "timeout", "overflow", "error", "miss", "lost")
    producer_warn_keywords = ("warn", "error")

    def start_producer_stderr_reader(p: subprocess.Popen):
        nonlocal producer_stderr_thread
        if not telemetry_enabled or p.stderr is None:
            return

        def _reader(stream):
            for raw in iter(stream.readline, b""):
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\n")
                producer_stderr_queue.put(line)

        producer_stderr_thread = threading.Thread(target=_reader, args=(p.stderr,), daemon=True)
        producer_stderr_thread.start()

    start_producer_stderr_reader(proc)

    def drain_producer_stderr_into_bucket():
        if not telemetry_enabled:
            return
        while True:
            try:
                line = producer_stderr_queue.get_nowait()
            except queue.Empty:
                break
            lower = line.lower()
            telemetry_bucket.producer_stderr_lines += 1
            if any(k in lower for k in producer_warn_keywords):
                telemetry_bucket.producer_warn_error_lines += 1
            if any(k in lower for k in producer_drop_keywords):
                telemetry_bucket.producer_drop_like_lines += 1
            producer_stderr_tail.append(line)

    def maybe_telemetry_tick(now_s: float) -> bool:
        nonlocal telemetry_stop_due_to_duration
        if not telemetry_enabled:
            return False
        drain_producer_stderr_into_bucket()
        while now_s - telemetry_bucket_start_s >= 1.0:
            flush_telemetry_bucket(telemetry_bucket_start_s + 1.0)
        if telemetry_seconds > 0 and now_s - app_start_s >= telemetry_seconds:
            telemetry_stop_due_to_duration = True
            return True
        return False

    def flush_telemetry_bucket(flush_wall_s: float, force_partial: bool = False):
        nonlocal telemetry_bucket, telemetry_bucket_start_s
        nonlocal telemetry_cpu_last_t, telemetry_cpu_last_wall
        if not telemetry_enabled:
            return
        bucket_dt = flush_wall_s - telemetry_bucket_start_s
        if bucket_dt <= 0:
            return
        if not force_partial and bucket_dt < 1.0:
            return
        cpu_now = time.process_time()
        cpu_dt = max(0.0, cpu_now - telemetry_cpu_last_t)
        wall_dt = max(1e-9, flush_wall_s - telemetry_cpu_last_wall)
        cpu_util = (cpu_dt / wall_dt) * 100.0
        telemetry_bucket.wall_duration_s = bucket_dt
        telemetry_records.append(telemetry_bucket.to_dict(cpu_util_percent=cpu_util))
        telemetry_bucket = PerSecondTelemetry(second_index=telemetry_bucket.second_index + 1)
        telemetry_bucket_start_s = flush_wall_s
        telemetry_cpu_last_t = cpu_now
        telemetry_cpu_last_wall = flush_wall_s

    try:
        while True:
            if paused:
                # Keep UI responsive while frozen; only process key events
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("p"):
                    paused = False
                    print("Unpaused.")
                continue

            t_drain0 = time.perf_counter()
            data, frames_read = drain_to_latest(proc, stream_chunk_size, mode=drain_mode)
            drain_elapsed = time.perf_counter() - t_drain0
            drain_metrics.record(drain_elapsed, frames_read)
            if telemetry_enabled:
                telemetry_bucket.record_drain(drain_elapsed, frames_read)
                telemetry_bucket.record_pipe_bytes(pipe_bytes_available(proc.stdout.fileno()))
            if frames_read == 0:
                if telemetry_enabled:
                    telemetry_bucket.no_frame_timeouts += 1
                # No frame within timeout — keep UI responsive, check keys
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue
            if len(data) < stream_chunk_size:
                print("Warning: incomplete frame or stream ended.")
                break

            if len(data) < decode_payload:
                print(f"Warning: stream chunk shorter than decode payload ({len(data)} < {decode_payload}).")
                break
            frame_bytes = data[:decode_payload]

            if warmup_remaining > 0:
                warmup_remaining = max(0, warmup_remaining - frames_read)
                if warmup_remaining > 0:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    continue
                print("Warmup complete: displaying/saving frames now.")

            t_unpack0 = time.perf_counter()
            if active_isp:
                frame8 = unpack_nv12_y(frame_bytes, cap_w, cap_h, stride)
            else:
                frame8 = unpack_raw10(frame_bytes, cap_w, cap_h, stride)
            if telemetry_enabled:
                telemetry_bucket.record_unpack(time.perf_counter() - t_unpack0)
            frame_count += frames_read
            if telemetry_enabled:
                telemetry_bucket.frames_displayed += 1

            if col_norm:
                frame8 = column_normalize(frame8)
            elif fpn is not None:
                frame8 = apply_fpn(frame8, fpn)

            if isp_digital_gain != 1.0:
                lut = np.clip(np.arange(256) * isp_digital_gain, 0, 255).astype(np.uint8)
                frame8 = cv2.LUT(frame8, lut)

            # Software resize if display size differs from capture
            if (cap_w, cap_h) != (dw, dh):
                interp = cv2.INTER_LINEAR if dw > cap_w else cv2.INTER_AREA
                display = cv2.resize(frame8, (dw, dh), interpolation=interp)
            else:
                display = frame8

            # FPS overlay — scale text for smaller frames
            elapsed = time.monotonic() - t_start
            measured_fps = frame_count / elapsed if elapsed > 0 else 0
            fpn_tag = " NORM" if col_norm else (" FPN" if fpn is not None else "")
            pat_tag = f" pat={test_pat}" if test_pat else ""
            pause_tag = " [PAUSED]" if paused else ""
            gain_tag = f"×{isp_digital_gain:.1f}" if isp_digital_gain != 1.0 else ""
            isp_tag = (f" ISP{gain_tag} sh={sharp_ratio}" if active_isp
                       else f" RAW{gain_tag}")
            mean_luma = int(round(float(frame8.mean())))
            text = (f"{dw}x{dh} {measured_fps:.1f}fps "
                    f"exp={exposure_us}us gain={gain} br={brightness} mu={mean_luma}"
                    f"{pat_tag}{fpn_tag}{isp_tag} [{current_idx+1}]{pause_tag}")
            if dw >= 640:
                font_scale, thickness, y_pos = 0.7, 2, 30
            else:
                font_scale, thickness, y_pos = 0.35, 1, 15
            cv2.putText(
                display, text, (4, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, 255, thickness,
                cv2.LINE_AA,
            )

            t_display0 = time.perf_counter()
            cv2.imshow(WINDOW_NAME, display)

            if telemetry_enabled:
                now_s = time.perf_counter()
                while now_s - telemetry_bucket_start_s >= 1.0:
                    flush_telemetry_bucket(telemetry_bucket_start_s + 1.0)
                if telemetry_seconds > 0 and now_s - app_start_s >= telemetry_seconds:
                    print(f"Telemetry duration reached ({telemetry_seconds}s), stopping run.")
                    break

            key = cv2.waitKey(1) & 0xFF
            if telemetry_enabled:
                telemetry_bucket.record_display_wait(time.perf_counter() - t_display0)
            if key in (ord("q"), 27):
                break
            elif key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6"), ord("7"), ord("8")):
                new_idx = key - ord("1")
                if 0 <= new_idx < len(SUPPORTED_MODES) and new_idx != current_idx:
                    old_cw, old_ch, old_sensor_fps, old_vblank, old_dw, old_dh = SUPPORTED_MODES[current_idx]
                    old_active_isp = active_isp

                    new_cw, new_ch, new_sensor_fps, new_vblank, new_dw, new_dh = SUPPORTED_MODES[new_idx]
                    new_active_isp = bool(isp_mode and new_idx not in RAW_FORCED_MODES
                                          and new_cw >= ISP_MIN_W and new_ch >= ISP_MIN_H)

                    same_running_stream = (
                        old_active_isp == new_active_isp
                        and old_sensor_fps == new_sensor_fps
                        and old_vblank == new_vblank
                        and old_dw == new_dw
                        and old_dh == new_dh
                    )

                    if same_running_stream:
                        current_idx = new_idx
                        cw, ch, sensor_fps, vblank, dw, dh = SUPPORTED_MODES[current_idx]
                        print(f"Fast switch: mode {current_idx}->{current_idx+1} "
                              f"without stream restart (stream={dw}x{dh})")
                        continue

                    prev_idx = current_idx
                    if active_isp:
                        stop_isp_sharpening()
                    proc.terminate()
                    proc.wait()
                    time.sleep(MODE_SWITCH_STOP_SETTLE_S)
                    current_idx = new_idx
                    cw, ch, sensor_fps, vblank, dw, dh = SUPPORTED_MODES[current_idx]
                    # Skip set_sensor_mode if sensor config unchanged (e.g. mode 7↔8)
                    same_sensor = (old_cw == cw and old_ch == ch
                                   and old_sensor_fps == sensor_fps
                                   and old_vblank == vblank)
                    if not same_sensor:
                        set_sensor_mode(sensor_fps, vblank)
                        time.sleep(MODE_SWITCH_SETTLE_S)
                    device, pixfmt, active_isp = active_pipeline(
                        isp_mode and current_idx not in RAW_FORCED_MODES, isp_dev, cw, ch)
                    if active_isp:
                        if is_tiny_highfps_mode(cw, ch, sensor_fps):
                            sharp_ratio = 0
                        configure_isp_pipeline(isp_media_dev, cw, ch)
                        configure_isp_sharpening(isp_media_dev, sharp_ratio)
                    negotiated = negotiate_layout_with_guard(device, pixfmt, dw, dh)
                    stride, sizeimage, cap_w, cap_h, decode_payload = negotiated
                    stream_chunk_size = max(sizeimage, decode_payload)
                    if sizeimage != decode_payload:
                        print(f"Layout note: stream_chunk(sizeimage)={sizeimage}, decode_payload={decode_payload} (stride={stride})")
                    if sizeimage < decode_payload:
                        print(f"WARNING: sizeimage ({sizeimage}) < decode payload ({decode_payload}); using {stream_chunk_size}")
                    if (cap_w, cap_h) != (dw, dh):
                        print(f"Layout warning: requested {dw}x{dh}, negotiated {cap_w}x{cap_h}")
                    log_mode_runtime(current_idx, cw, ch, sensor_fps, vblank,
                                     cap_w, cap_h, stride, decode_payload, sizeimage, active_isp)
                    exp_info = get_ctrl_meta("exposure")
                    if exp_info is not None:
                        ctrl_min, ctrl_max, _, _, _ = exp_info
                    else:
                        ctrl_min, ctrl_max = 4, 3652
                    vblank_now = get_ctrl("vertical_blanking", vblank)
                    # Exposure timing must track sensor geometry, even when ISP
                    # outputs a different downscaled size (e.g. mode 8).
                    line_time_us = compute_line_time_us(sensor_fps, ch, vblank_now)
                    exp_min, exp_max, mode_max, startup_lines = compute_effective_exposure_limits(
                        ch, vblank_now, ctrl_min, ctrl_max, line_time_us
                    )
                    if exposure_override_us is not None:
                        req_lines = us_to_lines(exposure_override_us, line_time_us)
                        exposure_us, exposure_lines, clamped = apply_exposure_lines(
                            req_lines,
                            line_time_us,
                            ctrl_min,
                            ctrl_max,
                        )
                        print(f"Exposure override mode-switch: requested={exposure_override_us}us ({req_lines}L) "
                              f"applied={exposure_us}us ({exposure_lines}L) "
                              f"ctrl=[{ctrl_min}..{ctrl_max}] mode_cap_bypassed"
                              f"{' [clamped to ctrl range]' if clamped else ''}")
                    else:
                        exposure_us, exposure_lines, _ = apply_exposure_us(
                            lines_to_us(startup_lines, line_time_us),
                            line_time_us,
                            exp_min,
                            exp_max,
                        )
                    # Reset UI exposure counter to this mode's default.
                    exposure_default_us = exposure_us
                    gain       = get_ctrl("analogue_gain",  16)
                    if active_isp:
                        gain = 64
                        set_ctrl("analogue_gain", gain)
                    if gain_override is not None:
                        gain = gain_override
                        set_ctrl("analogue_gain", gain)
                    brightness = get_ctrl("brightness",    200)
                    isp_digital_gain = 1.0
                    test_pat   = 0
                    proc = start_capture(device, pixfmt, dw, dh, capture_stderr=telemetry_enabled)
                    start_producer_stderr_reader(proc)
                    warmup_remaining = warmup_frames_for_mode(cw, ch, sensor_fps, active_isp)
                    if warmup_remaining > 0:
                        print(f"Warmup: dropping first {warmup_remaining} frame(s) after stream restart")
                    if active_isp:
                        activate_isp_sharpening()
                    fpn = None
                    col_norm = False
                    frame_count = 0
                    t_start = time.monotonic()
                    print(f"Exposure timing: line={line_time_us:.3f}us ctrl=[{ctrl_min}..{ctrl_max}] "
                          f"mode_max={mode_max} effective=[{exp_min}..{exp_max}] startup={startup_lines} lines "
                          f"(max-100us clamp) "
                          f"({lines_to_us(exp_min, line_time_us)}..{lines_to_us(exp_max, line_time_us)}us)")
                    if active_isp and (cap_w, cap_h) != (cw, ch):
                        print(f"ISP scale path: sensor={cw}x{ch} -> output={cap_w}x{cap_h}")
                    print(f"Mode {current_idx+1}: {dw}x{dh} capture={cw}x{ch} "
                          f"negotiated={cap_w}x{cap_h} "
                          f"sensor_fps={sensor_fps} vblank={vblank} "
                          f"exp={exposure_us}us({exposure_lines}L) exp_default={exposure_default_us}us gain={gain} br={brightness} "
                          f"stride={stride} decode_payload={decode_payload} stream_chunk={stream_chunk_size} size={sizeimage} "
                          f"{'ISP' if active_isp else 'RAW'}\n")
            elif key == ord("c"):
                print(f"Calibrating FPN ({FPN_FRAMES} frames)...")
                fpn = calibrate_fpn(proc, stream_chunk_size, cap_w, cap_h, stride, active_isp)
                frame_count = 0
                t_start = time.monotonic()
                print("FPN calibration done.")
            elif key == ord("C"):
                fpn = None
                col_norm = False
                print("FPN correction cleared.")
            elif key == ord("n"):
                col_norm = not col_norm
                fpn = None  # mutually exclusive with calibration
                print(f"Per-frame column normalization: {'ON' if col_norm else 'OFF'}")
            elif key == ord("+") or key == ord("="):
                req_lines = exposure_lines + EXPOSURE_STEP_LINES
                exposure_us, exposure_lines, clamped = apply_exposure_lines(
                    req_lines, line_time_us, exp_min, exp_max)
                if clamped:
                    print(f"Exposure clamp: requested={req_lines}L "
                          f"applied={exposure_us}us ({exposure_lines}L) "
                          f"range=[{exp_min}..{exp_max}] lines")
            elif key == ord("-") or key == ord("_"):
                req_lines = max(1, exposure_lines - EXPOSURE_STEP_LINES)
                exposure_us, exposure_lines, clamped = apply_exposure_lines(
                    req_lines, line_time_us, exp_min, exp_max)
                if clamped:
                    print(f"Exposure clamp: requested={req_lines}L "
                          f"applied={exposure_us}us ({exposure_lines}L) "
                          f"range=[{exp_min}..{exp_max}] lines")
            elif key == ord("]"):
                gain = min(gain + 8, 248)
                set_ctrl("analogue_gain", gain)
                print(f"gain={gain}")
            elif key == ord("["):
                gain = max(gain - 8, 16)
                set_ctrl("analogue_gain", gain)
                print(f"gain={gain}")
            elif key == ord("."):
                brightness = min(brightness + 1, 228)
                set_ctrl("brightness", brightness)
                print(f"brightness={brightness}")
            elif key == ord(","):
                brightness = max(brightness - 1, 1)
                set_ctrl("brightness", brightness)
                print(f"brightness={brightness}")
            elif key == ord("b"):
                baseline_us, gain, brightness, isp_digital_gain = apply_sharpness_baseline(active_isp)
                exposure_us, exposure_lines, _ = apply_exposure_us(
                    baseline_us, line_time_us, exp_min, exp_max)
                print(f"sharpness baseline applied: exp={exposure_us}us ({exposure_lines}L) "
                      f"gain={gain} br={brightness} dg={isp_digital_gain:.1f}")
            elif key == ord("k"):
                if warmup_remaining > 0:
                    print(f"save blocked during warmup: {warmup_remaining} frame(s) remaining")
                    continue
                save_ab_frame(
                    display, current_idx, cw, ch, dw, dh,
                    exposure_us, exposure_lines, gain, brightness, active_isp,
                    isp_digital_gain, sharp_ratio, test_pat,
                )
            elif key == ord("g"):
                isp_digital_gain = min(isp_digital_gain + 0.5, 8.0)
                print(f"digital_gain={isp_digital_gain:.1f}")
            elif key == ord("f"):
                isp_digital_gain = max(isp_digital_gain - 0.5, 0.5)
                print(f"digital_gain={isp_digital_gain:.1f}")
            elif key == ord("t"):
                test_pat = (test_pat + 1) % 5
                set_ctrl("test_pattern", test_pat)
                label = ["off", "bar1", "bar2", "bar3", "bar4"][test_pat]
                print(f"test_pattern={test_pat} ({label})")
            elif key == ord("s") and active_isp:
                sharp_ratio = min(sharp_ratio + 8, 255)
                configure_isp_sharpening(isp_media_dev, sharp_ratio)
                activate_isp_sharpening()
                print(f"sharp_ratio={sharp_ratio}")
            elif key == ord("a") and active_isp:
                sharp_ratio = max(sharp_ratio - 8, 0)
                configure_isp_sharpening(isp_media_dev, sharp_ratio)
                activate_isp_sharpening()
                print(f"sharp_ratio={sharp_ratio}")
            elif key == ord("p"):
                paused = True
                print("Paused. Press 'p' to unpause.")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        stop_isp_sharpening()
        proc.terminate()
        proc.wait()
        if producer_stderr_thread is not None and producer_stderr_thread.is_alive():
            producer_stderr_thread.join(timeout=0.5)
        cv2.destroyAllWindows()
        if telemetry_enabled:
            drain_producer_stderr_into_bucket()
            flush_telemetry_bucket(time.perf_counter(), force_partial=True)
            if telemetry_json_path:
                telemetry_dir = os.path.dirname(telemetry_json_path)
                if telemetry_dir:
                    os.makedirs(telemetry_dir, exist_ok=True)

                dmesg_relevant_lines: list[str] = []
                dmesg_drop_like_lines = 0
                try:
                    dmesg_out = subprocess.check_output(
                        ["dmesg", "--color=never", "--since", dmesg_start_mark],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    )
                    for line in dmesg_out.splitlines():
                        lower = line.lower()
                        if any(k in lower for k in ("ov9281", "rkcif", "rkisp", "csi", "v4l2", "drop", "timeout", "overflow", "error")):
                            dmesg_relevant_lines.append(line)
                            if any(k in lower for k in producer_drop_keywords):
                                dmesg_drop_like_lines += 1
                except Exception:
                    pass

                payload = {
                    "command_profile": {
                        "mode": current_idx + 1,
                        "drain_mode": drain_mode,
                        "pipeline": "ISP" if active_isp else "RAW",
                        "exposure_us": exposure_us,
                        "telemetry_seconds": telemetry_seconds,
                        "telemetry_stop_due_to_duration": telemetry_stop_due_to_duration,
                    },
                    "notes": [
                        "frames_delivered_second is sum(frames_read) from drain_to_latest per second",
                        "frames_displayed_second is rendered frame count per second",
                        "cpu_util_percent is this Python process CPU utilization over the bucket window",
                    ],
                    "producer_stderr_tail": list(producer_stderr_tail),
                    "dmesg_delta": {
                        "since": dmesg_start_mark,
                        "dmesg_relevant_lines_total": len(dmesg_relevant_lines),
                        "dmesg_drop_like_lines_total": dmesg_drop_like_lines,
                        "dmesg_relevant_tail": dmesg_relevant_lines[-50:],
                    },
                    "per_second": telemetry_records,
                }
                with open(telemetry_json_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                print(f"Telemetry JSON written: {telemetry_json_path}")
        app_runtime_s = max(0.0, time.perf_counter() - app_start_s)
        print_drain_metrics(drain_metrics, app_runtime_s)


if __name__ == "__main__":
    main()
