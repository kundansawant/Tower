"""Typed configuration loader for RoyaleRL."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Tuple

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


@dataclass(frozen=True)
class CardSpec:
    """Metadata for a single card in the fixed training deck."""

    name: str
    cost: int
    kind: Literal["troop", "spell", "building"]


@dataclass(frozen=True)
class EmulatorConfig:
    """Android emulator window and timing configuration."""

    window_titles: Tuple[str, ...]
    target_width: int
    target_height: int
    target_fps: int
    decision_hz: int


@dataclass(frozen=True)
class ADBConfig:
    """ADB bridge connection and tap timing settings."""

    executable_path: str
    host: str
    port: int
    tap_delay_ms: int
    command_timeout_s: float
    # Pinned device serial from YAML `adb.serial` (USB serial or IP:port).
    # Empty means auto-detect the first USB device at runtime.
    explicit_serial: str = ""

    @property
    def serial(self) -> str:
        """Return the configured ADB target: pinned serial or TCP/IP fallback."""
        return self.explicit_serial or f"{self.host}:{self.port}"


@dataclass(frozen=True)
class CaptureConfig:
    """Screen capture source selection."""

    # "adb" = phone/emulator via `adb exec-out screencap`;
    # "window" = legacy emulator-window capture via mss.
    mode: str = "window"


@dataclass(frozen=True)
class ArenaBox:
    """Normalized arena bounding box inside the 540x960 viewport."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass(frozen=True)
class ElixirBarConfig:
    """Normalized horizontal span and y-center of the 10-segment elixir bar."""

    x_start: float
    x_end: float
    y_center: float


@dataclass(frozen=True)
class LayoutConfig:
    """All normalized [0, 1] viewport coordinates and grid dimensions."""

    arena_box: ArenaBox
    grid_cols: int
    grid_rows: int
    river_row: int
    card_slots: Tuple[Tuple[float, float], ...]
    next_card_box: Tuple[float, float, float, float]
    elixir_bar: ElixirBarConfig
    tower_hp_bars: Dict[str, Tuple[float, float, float, float]]
    menu_taps: Dict[str, Tuple[float, float]]


@dataclass(frozen=True)
class VisionConfig:
    """Vision engine configuration."""

    entity_detector: str
    onnx_model_path: str
    onnx_threads: int
    template_match_threshold: float


@dataclass(frozen=True)
class TrainingConfig:
    """RL training and checkpointing settings."""

    algorithm: str
    net_arch: Tuple[int, ...]
    checkpoint_every_episodes: int
    replay_buffer_path: str
    checkpoint_dir: str
    log_dir: str


@dataclass(frozen=True)
class AppConfig:
    """Root application configuration."""

    emulator: EmulatorConfig
    capture: CaptureConfig
    adb: ADBConfig
    layout: LayoutConfig
    deck: Tuple[CardSpec, ...]
    vision: VisionConfig
    training: TrainingConfig


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load and validate YAML configuration into typed dataclasses."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    emu_raw = raw["emulator"]
    emulator = EmulatorConfig(
        window_titles=tuple(emu_raw["window_titles"]),
        target_width=int(emu_raw["target_width"]),
        target_height=int(emu_raw["target_height"]),
        target_fps=int(emu_raw["target_fps"]),
        decision_hz=int(emu_raw["decision_hz"]),
    )

    capture_raw = raw.get("capture") or {}
    capture = CaptureConfig(mode=str(capture_raw.get("mode", "window")).lower())

    adb_raw = raw["adb"]
    adb = ADBConfig(
        executable_path=str(adb_raw.get("executable_path", "")),
        host=str(adb_raw["host"]),
        port=int(adb_raw["port"]),
        tap_delay_ms=int(adb_raw["tap_delay_ms"]),
        command_timeout_s=float(adb_raw["command_timeout_s"]),
        explicit_serial=str(adb_raw.get("serial", "") or ""),
    )

    lay_raw = raw["layout"]
    ab_raw = lay_raw["arena_box"]
    eb_raw = lay_raw["elixir_bar"]
    layout = LayoutConfig(
        arena_box=ArenaBox(
            x_min=float(ab_raw["x_min"]),
            y_min=float(ab_raw["y_min"]),
            x_max=float(ab_raw["x_max"]),
            y_max=float(ab_raw["y_max"]),
        ),
        grid_cols=int(lay_raw["grid_cols"]),
        grid_rows=int(lay_raw["grid_rows"]),
        river_row=int(lay_raw["river_row"]),
        card_slots=tuple((float(x), float(y)) for x, y in lay_raw["card_slots"]),
        next_card_box=tuple(float(v) for v in lay_raw["next_card_box"]),  # type: ignore[arg-type]
        elixir_bar=ElixirBarConfig(
            x_start=float(eb_raw["x_start"]),
            x_end=float(eb_raw["x_end"]),
            y_center=float(eb_raw["y_center"]),
        ),
        tower_hp_bars={
            k: tuple(float(v) for v in coords)  # type: ignore[misc]
            for k, coords in lay_raw["tower_hp_bars"].items()
        },
        menu_taps={
            k: (float(coords[0]), float(coords[1]))
            for k, coords in lay_raw["menu_taps"].items()
        },
    )

    deck = tuple(
        CardSpec(
            name=str(c["name"]),
            cost=int(c["cost"]),
            kind=c["kind"],
        )
        for c in raw["deck"]
    )

    vis_raw = raw["vision"]
    vision = VisionConfig(
        entity_detector=str(vis_raw["entity_detector"]),
        onnx_model_path=str(vis_raw["onnx_model_path"]),
        onnx_threads=int(vis_raw["onnx_threads"]),
        template_match_threshold=float(vis_raw["template_match_threshold"]),
    )

    trn_raw = raw["training"]
    training = TrainingConfig(
        algorithm=str(trn_raw["algorithm"]),
        net_arch=tuple(int(n) for n in trn_raw["net_arch"]),
        checkpoint_every_episodes=int(trn_raw["checkpoint_every_episodes"]),
        replay_buffer_path=str(trn_raw["replay_buffer_path"]),
        checkpoint_dir=str(trn_raw["checkpoint_dir"]),
        log_dir=str(trn_raw["log_dir"]),
    )

    return AppConfig(
        emulator=emulator,
        capture=capture,
        adb=adb,
        layout=layout,
        deck=deck,
        vision=vision,
        training=training,
    )
