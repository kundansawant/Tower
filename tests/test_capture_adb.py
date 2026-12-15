"""Unit tests for ADB screencap capture (phone) — no live device required."""

from __future__ import annotations

import subprocess

import cv2
import numpy as np
import pytest

from src.capture import AdbScreenCapture, create_capture
from src.config import load_config


def _completed(args, stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess(
        args=list(args), returncode=returncode, stdout=stdout, stderr=stderr
    )


def test_create_capture_uses_adb_mode_from_config() -> None:
    cfg = load_config()
    capture = create_capture(cfg)
    try:
        assert isinstance(capture, AdbScreenCapture)
    finally:
        capture.close()


def test_adb_capture_decodes_synthetic_png_and_resizes_to_canonical() -> None:
    cfg = load_config()
    cap = AdbScreenCapture(cfg)
    cap._serial = "TESTSERIAL"
    cap._device_size = (270, 480)

    synthetic = np.full((480, 270, 3), (10, 20, 200), dtype=np.uint8)
    ok, png = cv2.imencode(".png", synthetic)
    assert ok
    cap._run_screencap_png = lambda: png.tobytes()  # type: ignore[method-assign]

    frame = cap.grab(pace=False)
    assert frame.image_bgr.shape == (cfg.emulator.target_height, cfg.emulator.target_width, 3)
    assert frame.capture_ms >= 0.0


def test_adb_capture_lock_queries_device_size() -> None:
    cfg = load_config()
    cap = AdbScreenCapture(cfg)
    cap._serial = "TESTSERIAL"

    def fake_text(*args: str):
        if "get-state" in args:
            return _completed(args, stdout="device\n")
        if args[-2:] == ("wm", "size"):
            return _completed(args, stdout="Physical size: 1080x2400\n")
        return _completed(args)

    cap._run_adb_text = fake_text  # type: ignore[method-assign]
    assert cap.lock_window() == (1080, 2400)
    assert cap.device_size == (1080, 2400)


def test_adb_capture_lock_fails_when_device_not_online() -> None:
    cfg = load_config()
    cap = AdbScreenCapture(cfg)
    cap._serial = "TESTSERIAL"
    cap._run_adb_text = lambda *args: _completed(  # type: ignore[method-assign]
        args, stderr="error: device offline", returncode=1
    )

    with pytest.raises(RuntimeError, match="not online"):
        cap.lock_window()
