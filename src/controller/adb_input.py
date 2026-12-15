"""ADB input controller and 18x32 arena coordinate mapper for RoyaleRL."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple

from src.config import AppConfig, LayoutConfig

logger = logging.getLogger(__name__)

_COMMON_ADB_PATHS = (
    r"C:\platform-tools\adb.exe",
    r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe",
    r"C:\Program Files\BlueStacks\HD-Adb.exe",
    r"C:\LDPlayer\LDPlayer9\adb.exe",
    r"D:\LDPlayer\LDPlayer9\adb.exe",
)


def find_adb_executable(configured_path: str = "") -> str:
    """Locate the ADB executable from config, PATH, or standard Windows locations."""
    if configured_path:
        path = Path(configured_path)
        if path.is_file():
            return str(path)
        raise FileNotFoundError(f"Configured ADB executable not found: {configured_path}")

    for name in ("adb", "HD-Adb"):
        found = shutil.which(name)
        if found:
            return found

    local_sdk = Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk" / "platform-tools" / "adb.exe"
    if local_sdk.is_file():
        return str(local_sdk)

    winget_pkgs = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget_pkgs.is_dir():
        for match in winget_pkgs.glob("Google.PlatformTools*/platform-tools/adb.exe"):
            if match.is_file():
                return str(match)

    for candidate in _COMMON_ADB_PATHS:
        if Path(candidate).is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate adb.exe or HD-Adb.exe. Install Android platform-tools or set adb.executable_path in configs/default.yaml."
    )


def parse_adb_devices(output: str) -> List[Tuple[str, str]]:
    """Parse `adb devices` output into (serial, state) pairs."""
    devices: List[Tuple[str, str]] = []
    for line in (output or "").splitlines():
        line = line.strip()
        if not line or line.startswith("List of devices"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            devices.append((parts[0], parts[1]))
    return devices


def is_network_serial(serial: str) -> bool:
    """Return True for TCP/IP ADB targets like `192.168.1.20:5555`."""
    return ":" in (serial or "")


def parse_wm_size_output(output: str) -> Optional[Tuple[int, int]]:
    """Parse `adb shell wm size` output, preferring an override size."""
    text = output or ""
    for label in ("Override size", "Physical size"):
        match = re.search(rf"{label}:\s*(\d+)x(\d+)", text)
        if match:
            return int(match.group(1)), int(match.group(2))
    return None


class CoordinateMapper:
    """Maps normalized [0, 1] ROIs and 18x32 arena tiles to emulator pixels."""

    def __init__(self, layout: LayoutConfig, width: int = 540, height: int = 960) -> None:
        self.layout = layout
        self.width = width
        self.height = height

    def norm_to_pixel(self, nx: float, ny: float) -> Tuple[int, int]:
        """Convert normalized [0, 1] viewport coordinates to clamped integer pixels."""
        px = round(max(0.0, min(1.0, nx)) * (self.width - 1))
        py = round(max(0.0, min(1.0, ny)) * (self.height - 1))
        return px, py

    def card_slot_to_pixel(self, card_slot: int) -> Tuple[int, int]:
        """Return screen pixel center for active hand card slot 0..3."""
        if not 0 <= card_slot < len(self.layout.card_slots):
            raise ValueError(f"Invalid card_slot {card_slot}; expected 0..{len(self.layout.card_slots) - 1}")
        nx, ny = self.layout.card_slots[card_slot]
        return self.norm_to_pixel(nx, ny)

    def tile_to_pixel(self, tile_x: int, tile_y: int) -> Tuple[int, int]:
        """Convert canonical arena tile (0..17, 0..31) to pixel center."""
        cols = self.layout.grid_cols
        rows = self.layout.grid_rows
        tx = max(0, min(cols - 1, int(tile_x)))
        ty = max(0, min(rows - 1, int(tile_y)))

        ab = self.layout.arena_box
        nx = ab.x_min + ((tx + 0.5) / cols) * (ab.x_max - ab.x_min)
        ny = ab.y_min + ((ty + 0.5) / rows) * (ab.y_max - ab.y_min)
        return self.norm_to_pixel(nx, ny)

    def pixel_to_tile(self, px: float, py: float) -> Tuple[int, int]:
        """Convert pixel coordinates inside the 540x960 viewport to nearest arena tile."""
        ab = self.layout.arena_box
        nx = px / max(1, self.width - 1)
        ny = py / max(1, self.height - 1)
        rel_x = (nx - ab.x_min) / max(1e-6, ab.x_max - ab.x_min)
        rel_y = (ny - ab.y_min) / max(1e-6, ab.y_max - ab.y_min)

        tx = int(rel_x * self.layout.grid_cols)
        ty = int(rel_y * self.layout.grid_rows)
        tx = max(0, min(self.layout.grid_cols - 1, tx))
        ty = max(0, min(self.layout.grid_rows - 1, ty))
        return tx, ty

    def clamp_troop_tile(
        self,
        tile_x: int,
        tile_y: int,
        enemy_left_destroyed: bool = False,
        enemy_right_destroyed: bool = False,
    ) -> Tuple[int, int]:
        """Clamp troop/building placement to the legal friendly or unlocked pocket zone."""
        tx = max(0, min(self.layout.grid_cols - 1, int(tile_x)))
        ty = max(0, min(self.layout.grid_rows - 1, int(tile_y)))

        half_cols = self.layout.grid_cols // 2
        min_y = self.layout.river_row

        # Once an enemy Princess tower falls, Clash Royale unlocks the forward pocket on that lane
        pocket_row = max(0, self.layout.river_row - 5)
        if tx < half_cols and enemy_left_destroyed:
            min_y = pocket_row
        elif tx >= half_cols and enemy_right_destroyed:
            min_y = pocket_row

        return tx, max(min_y, ty)

    def menu_tap_to_pixel(self, key: str) -> Tuple[int, int]:
        """Resolve a named menu button key to pixel coordinates."""
        if key not in self.layout.menu_taps:
            raise KeyError(f"Unknown menu tap key: {key}")
        nx, ny = self.layout.menu_taps[key]
        return self.norm_to_pixel(nx, ny)


class ADBController:
    """Sends low-latency background touch events to a phone/emulator via ADB."""

    def __init__(self, config: AppConfig, dry_run: bool = False) -> None:
        self.config = config
        self.dry_run = dry_run
        self.mapper = CoordinateMapper(
            layout=config.layout,
            width=config.emulator.target_width,
            height=config.emulator.target_height,
        )
        # Device-native tap resolution; refreshed from `wm size` on connect.
        # Starts at the canonical vision size so dry-runs stay deterministic.
        self.device_width = config.emulator.target_width
        self.device_height = config.emulator.target_height
        self._resolved_serial: Optional[str] = None
        self._adb_path: Optional[str] = None
        self._shell_proc: Optional[subprocess.Popen[str]] = None

    @property
    def adb_path(self) -> str:
        """Lazily resolve the ADB binary path when live commands are issued."""
        if self._adb_path is None:
            self._adb_path = find_adb_executable(self.config.adb.executable_path)
        return self._adb_path

    def _run_adb(self, *args: str) -> subprocess.CompletedProcess[str]:
        cmd = [self.adb_path, *args]
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.config.adb.command_timeout_s,
            check=False,
        )

    def resolve_serial(self) -> str:
        """Resolve the target device serial.

        Priority: pinned `adb.serial` config > first `device` from
        `adb devices` (USB phone/emulator) > configured host:port fallback.
        The TCP/IP fallback is not cached, so replugging a phone and
        retrying `connect()` can still discover it.
        """
        if self._resolved_serial:
            return self._resolved_serial
        if self.config.adb.explicit_serial:
            self._resolved_serial = self.config.adb.explicit_serial
            return self._resolved_serial
        if self.dry_run:
            return self.config.adb.serial

        res = self._run_adb("devices")
        for serial, state in parse_adb_devices(res.stdout or ""):
            if state == "device":
                self._resolved_serial = serial
                logger.info("Resolved ADB device serial: %s", serial)
                return serial
        logger.warning(
            "No authorized ADB device found in `adb devices` output: %r. "
            "Connect the phone by USB, enable USB debugging, and accept the prompt.",
            (res.stdout or "").strip(),
        )
        return self.config.adb.serial

    @property
    def resolved_serial(self) -> str:
        """The serial this controller will target (see `resolve_serial`)."""
        return self.resolve_serial()

    def get_device_size(self, serial: Optional[str] = None) -> Optional[Tuple[int, int]]:
        """Query the device's native display size via `adb shell wm size`."""
        if self.dry_run:
            return None
        serial = serial or self.resolve_serial()
        res = self._run_adb("-s", serial, "shell", "wm", "size")
        return parse_wm_size_output(res.stdout or "")

    def _refresh_device_size(self, serial: str) -> Optional[Tuple[int, int]]:
        """Update tap coordinate space to the device's native resolution."""
        size = self.get_device_size(serial)
        if size:
            self.device_width, self.device_height = size
            # Mutate in place so previously fetched mapper references stay valid.
            self.mapper.width, self.mapper.height = size
            logger.info("ADB device %s display size: %dx%d", serial, size[0], size[1])
        return size

    def connect(self) -> bool:
        """Connect to the resolved device and verify it is online."""
        if self.dry_run:
            logger.info("[DRY-RUN] Connected to %s", self.config.adb.serial)
            return True

        serial = self.resolve_serial()
        if is_network_serial(serial):
            res = self._run_adb("connect", serial)
            output = (res.stdout + res.stderr).strip()
            logger.debug("adb connect %s -> %s", serial, output)
        else:
            logger.debug("Skipping `adb connect` for USB/emulator serial %s", serial)

        state = self._run_adb("-s", serial, "get-state")
        online = state.returncode == 0 and "device" in state.stdout
        if online:
            self._refresh_device_size(serial)
            self._ensure_shell(serial)
        else:
            logger.warning(
                "ADB device %s not ready: %s. Hint: run `adb devices`, enable USB "
                "debugging on the phone, and accept the authorization prompt.",
                serial,
                (state.stdout + state.stderr).strip(),
            )
        return online

    def _ensure_shell(self, serial: Optional[str] = None) -> subprocess.Popen[str]:
        """Keep an open `adb shell` stdin pipe so two-tap deploys avoid process spawn lag."""
        if self._shell_proc is not None and self._shell_proc.poll() is None:
            return self._shell_proc

        serial = serial or self.resolve_serial()
        self._shell_proc = subprocess.Popen(
            [self.adb_path, "-s", serial, "shell"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self._shell_proc

    def _send_shell_command(self, shell_cmd: str) -> None:
        if self.dry_run:
            logger.info("[DRY-RUN] adb shell: %s", shell_cmd)
            return

        for attempt in range(2):
            proc = self._ensure_shell()
            try:
                assert proc.stdin is not None
                proc.stdin.write(shell_cmd + "\n")
                proc.stdin.flush()
                return
            except (BrokenPipeError, OSError) as exc:
                logger.warning("ADB shell pipe error (attempt %d): %s", attempt + 1, exc)
                self.close()
                if attempt == 0:
                    self.connect()
                else:
                    raise

    def tap(self, px: int, py: int) -> None:
        """Send a single background tap at exact device pixel coordinates."""
        self._send_shell_command(f"input tap {int(px)} {int(py)}")

    def deploy_card(
        self,
        card_slot: int,
        tile_x: int,
        tile_y: int,
        is_spell: bool = False,
        enemy_left_destroyed: bool = False,
        enemy_right_destroyed: bool = False,
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Execute a two-tap card deployment (<40ms target between card and arena tap)."""
        if not is_spell:
            tile_x, tile_y = self.mapper.clamp_troop_tile(
                tile_x,
                tile_y,
                enemy_left_destroyed=enemy_left_destroyed,
                enemy_right_destroyed=enemy_right_destroyed,
            )

        card_px = self.mapper.card_slot_to_pixel(card_slot)
        arena_px = self.mapper.tile_to_pixel(tile_x, tile_y)

        self.tap(*card_px)
        time.sleep(self.config.adb.tap_delay_ms / 1000.0)
        self.tap(*arena_px)
        return card_px, arena_px

    def tap_menu(self, key: str) -> Tuple[int, int]:
        """Tap a configured UI menu button by name."""
        px, py = self.mapper.menu_tap_to_pixel(key)
        self.tap(px, py)
        return px, py

    def close(self) -> None:
        """Terminate the persistent ADB shell process if active."""
        if self._shell_proc is not None:
            try:
                if self._shell_proc.stdin:
                    self._shell_proc.stdin.close()
                self._shell_proc.terminate()
                self._shell_proc.wait(timeout=1.0)
            except Exception:
                self._shell_proc.kill()
            finally:
                self._shell_proc = None

    def __enter__(self) -> "ADBController":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
