"""Module A: Screen capture — ADB screencap (phone) or legacy emulator window."""

from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from src.config import AppConfig
from src.controller.adb_input import (
    find_adb_executable,
    is_network_serial,
    parse_adb_devices,
    parse_wm_size_output,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowRegion:
    """Screen-space rectangle of the target Android viewport."""

    left: int
    top: int
    width: int
    height: int
    title: str

    def as_mss_monitor(self) -> dict[str, int]:
        """Return monitor dict expected by mss.grab()."""
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class CapturedFrame:
    """Single captured BGR frame at canonical 540x960 resolution."""

    image_bgr: np.ndarray
    timestamp: float
    capture_ms: float


def find_emulator_window(
    title_substrings: Sequence[str],
    target_width: int = 540,
    target_height: int = 960,
) -> Optional[WindowRegion]:
    """Locate the Android emulator client viewport using Win32 API (with pygetwindow fallback)."""
    target_ratio = target_width / max(1, target_height)
    lowered_targets = [t.lower() for t in title_substrings]

    try:
        import win32gui  # type: ignore[import-not-found]

        matches: list[Tuple[float, WindowRegion]] = []

        def _enum_cb(hwnd: int, _: object) -> None:
            if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                return
            title = win32gui.GetWindowText(hwnd) or ""
            title_l = title.lower()
            if not any(sub in title_l for sub in lowered_targets):
                return

            rect = win32gui.GetClientRect(hwnd)
            w, h = rect[2] - rect[0], rect[3] - rect[1]
            if w <= 100 or h <= 100:
                return
            left, top = win32gui.ClientToScreen(hwnd, (0, 0))
            ratio_err = abs((w / h) - target_ratio)
            matches.append((ratio_err, WindowRegion(left=left, top=top, width=w, height=h, title=title)))

        win32gui.EnumWindows(_enum_cb, None)
        if matches:
            matches.sort(key=lambda item: item[0])
            return matches[0][1]
    except ImportError:
        logger.debug("win32gui unavailable; falling back to pygetwindow.")

    try:
        import pygetwindow as gw  # type: ignore[import-not-found]

        for win in gw.getAllWindows():
            title = getattr(win, "title", "") or ""
            if any(sub in title.lower() for sub in lowered_targets):
                if win.width > 100 and win.height > 100 and not getattr(win, "isMinimized", False):
                    return WindowRegion(
                        left=int(win.left),
                        top=int(win.top),
                        width=int(win.width),
                        height=int(win.height),
                        title=title,
                    )
    except ImportError:
        logger.warning("Neither win32gui nor pygetwindow is installed.")

    return None


class ScreenCapture:
    """Captures 540x960 BGR frames from the locked emulator window at a target Hz."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._sct = None
        self._region: Optional[WindowRegion] = None
        self._last_tick: float = 0.0
        self._tick_interval = 1.0 / max(1, config.emulator.decision_hz)

    @property
    def region(self) -> Optional[WindowRegion]:
        """Return currently locked emulator window region, if any."""
        return self._region

    def lock_window(self) -> WindowRegion:
        """Find and lock onto the emulator window, raising if not found."""
        region = find_emulator_window(
            self.config.emulator.window_titles,
            target_width=self.config.emulator.target_width,
            target_height=self.config.emulator.target_height,
        )
        if region is None:
            raise RuntimeError(
                f"Emulator window not found matching titles {self.config.emulator.window_titles}. "
                "Ensure BlueStacks/LDPlayer is visible (not minimized)."
            )
        self._region = region
        logger.info(
            "Locked onto emulator window '%s' (%dx%d at %d,%d)",
            region.title,
            region.width,
            region.height,
            region.left,
            region.top,
        )
        return region

    def _ensure_sct(self):
        if self._sct is None:
            import mss  # type: ignore[import-not-found]

            self._sct = mss.mss()
        return self._sct

    def grab(self, pace: bool = True, relock_if_missing: bool = True) -> CapturedFrame:
        """Grab one BGR frame, optionally pacing to decision_hz (10 Hz default)."""
        if pace and self._last_tick > 0.0:
            elapsed = time.perf_counter() - self._last_tick
            remaining = self._tick_interval - elapsed
            if remaining > 0.0:
                time.sleep(remaining)

        if self._region is None and relock_if_missing:
            self.lock_window()
        if self._region is None:
            raise RuntimeError("No emulator window locked.")

        t0 = time.perf_counter()
        sct = self._ensure_sct()
        raw = sct.grab(self._region.as_mss_monitor())
        # mss returns BGRA; drop alpha channel without extra full-frame copy where possible
        frame_bgr = np.asarray(raw, dtype=np.uint8)[:, :, :3]

        tw = self.config.emulator.target_width
        th = self.config.emulator.target_height
        if frame_bgr.shape[1] != tw or frame_bgr.shape[0] != th:
            frame_bgr = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        else:
            frame_bgr = np.ascontiguousarray(frame_bgr)

        now = time.perf_counter()
        self._last_tick = now
        return CapturedFrame(
            image_bgr=frame_bgr,
            timestamp=now,
            capture_ms=(now - t0) * 1000.0,
        )

    def close(self) -> None:
        """Release mss handle."""
        if self._sct is not None:
            self._sct.close()
            self._sct = None

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class AdbScreenCapture:
    """Captures frames from a real phone/emulator via `adb exec-out screencap -p`.

    Implements the same FrameSource protocol as `ScreenCapture`
    (`lock_window`/`grab`/`close`), so the env/vision/training code is
    unchanged. Frames are resized to the canonical config size exactly like
    window capture; `capture_ms` measures real screencap + decode latency
    (use it to decide if the 10 Hz decision tick is sustainable, and whether
    `decision_hz` should be lowered).
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._adb_path: Optional[str] = None
        self._serial: Optional[str] = None
        self._device_size: Optional[Tuple[int, int]] = None
        self._last_tick: float = 0.0
        self._tick_interval = 1.0 / max(1, config.emulator.decision_hz)

    @property
    def adb_path(self) -> str:
        if self._adb_path is None:
            self._adb_path = find_adb_executable(self.config.adb.executable_path)
        return self._adb_path

    @property
    def serial(self) -> Optional[str]:
        """Resolved device serial, or None before `lock_window()`."""
        return self._serial

    @property
    def device_size(self) -> Optional[Tuple[int, int]]:
        """Native device display size (width, height), if known."""
        return self._device_size

    def _run_adb_text(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self.adb_path, *args],
            capture_output=True,
            text=True,
            timeout=self.config.adb.command_timeout_s,
            check=False,
        )

    def resolve_serial(self) -> str:
        """Resolve target serial: pinned config > first authorized device > host:port."""
        if self._serial:
            return self._serial
        if self.config.adb.explicit_serial:
            self._serial = self.config.adb.explicit_serial
            return self._serial

        res = self._run_adb_text("devices")
        for serial, state in parse_adb_devices(res.stdout or ""):
            if state == "device":
                self._serial = serial
                return serial
        return self.config.adb.serial

    def _query_device_size(self, serial: str) -> Optional[Tuple[int, int]]:
        res = self._run_adb_text("-s", serial, "shell", "wm", "size")
        return parse_wm_size_output(res.stdout or "")

    def lock_window(self) -> Tuple[int, int]:
        """Verify the ADB device is online (replaces emulator window lock).

        Returns the device's native (width, height) if it can be queried,
        otherwise the canonical config size.
        """
        serial = self.resolve_serial()
        if is_network_serial(serial):
            self._run_adb_text("connect", serial)

        state = self._run_adb_text("-s", serial, "get-state")
        if state.returncode != 0 or "device" not in (state.stdout or ""):
            self._serial = None
            raise RuntimeError(
                f"ADB device {serial!r} is not online (get-state: "
                f"{(state.stdout + state.stderr).strip()!r}). "
                "Connect the phone by USB, enable USB debugging, accept the "
                "authorization prompt, and check `adb devices`."
            )

        self._device_size = self._query_device_size(serial)
        size = self._device_size or (
            self.config.emulator.target_width,
            self.config.emulator.target_height,
        )
        logger.info("ADB capture locked onto device %s (%dx%d)", serial, size[0], size[1])
        return size

    def _run_screencap_png(self) -> bytes:
        """Run one `adb exec-out screencap -p` and return raw PNG bytes."""
        serial = self._serial or self.resolve_serial()
        cmd = [self.adb_path]
        if serial:
            cmd += ["-s", serial]
        cmd += ["exec-out", "screencap", "-p"]
        res = subprocess.run(
            cmd,
            capture_output=True,
            timeout=max(self.config.adb.command_timeout_s, 5.0),
            check=False,
        )
        if res.returncode != 0 or not res.stdout:
            detail = (res.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"`adb exec-out screencap -p` failed (serial={serial!r}, "
                f"rc={res.returncode}): {detail}"
            )
        return res.stdout

    def grab(self, pace: bool = True, relock_if_missing: bool = True) -> CapturedFrame:
        """Grab one frame via ADB screencap, optionally pacing to decision_hz."""
        if pace and self._last_tick > 0.0:
            remaining = self._tick_interval - (time.perf_counter() - self._last_tick)
            if remaining > 0.0:
                time.sleep(remaining)

        if self._serial is None and relock_if_missing:
            self.lock_window()
        if self._serial is None:
            raise RuntimeError("No ADB device locked for capture.")

        t0 = time.perf_counter()
        png = self._run_screencap_png()
        frame_bgr = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise RuntimeError("Failed to decode screencap PNG from ADB device.")

        if self._device_size is None:
            self._device_size = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))

        tw = self.config.emulator.target_width
        th = self.config.emulator.target_height
        if frame_bgr.shape[1] != tw or frame_bgr.shape[0] != th:
            frame_bgr = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        else:
            frame_bgr = np.ascontiguousarray(frame_bgr)

        now = time.perf_counter()
        self._last_tick = now
        return CapturedFrame(
            image_bgr=frame_bgr,
            timestamp=now,
            capture_ms=(now - t0) * 1000.0,
        )

    def close(self) -> None:
        """No persistent resources to release for per-grab screencap processes."""

    def __enter__(self) -> "AdbScreenCapture":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def create_capture(config: AppConfig) -> ScreenCapture | AdbScreenCapture:
    """Build the capture source selected by `capture.mode` in config."""
    mode = (config.capture.mode or "window").lower()
    if mode == "adb":
        return AdbScreenCapture(config)
    if mode == "window":
        return ScreenCapture(config)
    raise ValueError(f"Unknown capture.mode {mode!r}; expected 'adb' or 'window'.")
