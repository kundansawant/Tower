"""Unit tests for config loading, coordinate mapping, and ADB controller dry-run."""

from __future__ import annotations

import subprocess
from dataclasses import replace

import pytest

from src.config import load_config
from src.controller.adb_input import (
    ADBController,
    CoordinateMapper,
    is_network_serial,
    parse_adb_devices,
    parse_wm_size_output,
)


def _fake_run(stdout: str, returncode: int = 0):
    def fake(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=list(args), returncode=returncode, stdout=stdout, stderr=""
        )

    return fake


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg.emulator.target_width == 540
    assert cfg.emulator.target_height == 960
    assert cfg.capture.mode == "adb"
    assert cfg.adb.explicit_serial == ""
    assert cfg.adb.serial == "127.0.0.1:5555"
    assert cfg.layout.grid_cols == 18
    assert cfg.layout.grid_rows == 32
    assert len(cfg.layout.card_slots) == 4
    assert len(cfg.deck) == 8


def test_card_slot_mapping_bounds() -> None:
    cfg = load_config()
    mapper = CoordinateMapper(cfg.layout, cfg.emulator.target_width, cfg.emulator.target_height)

    xs = []
    for slot in range(4):
        px, py = mapper.card_slot_to_pixel(slot)
        assert 0 <= px < 540
        assert 0 <= py < 960
        xs.append(px)

    assert xs == sorted(xs)
    with pytest.raises(ValueError):
        mapper.card_slot_to_pixel(4)


def test_tile_pixel_round_trip() -> None:
    cfg = load_config()
    mapper = CoordinateMapper(cfg.layout, cfg.emulator.target_width, cfg.emulator.target_height)

    for tx in (0, 8, 17):
        for ty in (0, 15, 16, 31):
            px, py = mapper.tile_to_pixel(tx, ty)
            assert 0 <= px < 540
            assert 0 <= py < 960
            rt_x, rt_y = mapper.pixel_to_tile(px, py)
            assert (rt_x, rt_y) == (tx, ty)


def test_clamp_troop_tile_respects_bridge_and_pocket() -> None:
    cfg = load_config()
    mapper = CoordinateMapper(cfg.layout, cfg.emulator.target_width, cfg.emulator.target_height)

    # With both enemy towers alive, troops cannot be placed above river_row (16)
    assert mapper.clamp_troop_tile(3, 5, False, False) == (3, 16)
    assert mapper.clamp_troop_tile(14, 24, False, False) == (14, 24)

    # With enemy left tower down, left lane unlocks forward pocket (row 11)
    assert mapper.clamp_troop_tile(3, 5, enemy_left_destroyed=True, enemy_right_destroyed=False) == (3, 11)
    # Right lane stays locked at river_row
    assert mapper.clamp_troop_tile(14, 5, enemy_left_destroyed=True, enemy_right_destroyed=False) == (14, 16)


def test_dry_run_adb_deploy_clamps_troop_but_allows_spell() -> None:
    cfg = load_config()
    with ADBController(cfg, dry_run=True) as adb:
        assert adb.connect() is True

        # Troop targeting enemy king tile (8, 2) gets clamped to (8, 16)
        _, troop_px = adb.deploy_card(card_slot=0, tile_x=8, tile_y=2, is_spell=False)
        assert troop_px == adb.mapper.tile_to_pixel(8, 16)

        # Spell targeting enemy king tile (8, 2) stays at (8, 2)
        _, spell_px = adb.deploy_card(card_slot=1, tile_x=8, tile_y=2, is_spell=True)
        assert spell_px == adb.mapper.tile_to_pixel(8, 2)


def test_parse_wm_size_output() -> None:
    assert parse_wm_size_output("Physical size: 1080x2400\n") == (1080, 2400)
    # An override size wins over the physical size.
    assert parse_wm_size_output("Physical size: 1080x2400\nOverride size: 720x1600\n") == (720, 1600)
    assert parse_wm_size_output("no size here") is None


def test_parse_adb_devices() -> None:
    output = (
        "List of devices attached\n"
        "emulator-5554\tunauthorized\n"
        "R58TEST123\tdevice product:panther model:Pixel_7 device:panther\n"
        "\n"
    )
    assert parse_adb_devices(output) == [
        ("emulator-5554", "unauthorized"),
        ("R58TEST123", "device"),
    ]
    assert parse_adb_devices("") == []


def test_is_network_serial() -> None:
    assert is_network_serial("192.168.1.20:5555") is True
    assert is_network_serial("127.0.0.1:5555") is True
    assert is_network_serial("R58TEST123") is False
    assert is_network_serial("emulator-5554") is False


def test_resolve_serial_uses_first_authorized_device() -> None:
    cfg = load_config()
    adb = ADBController(cfg, dry_run=False)
    adb._run_adb = _fake_run(  # type: ignore[method-assign]
        "List of devices attached\n"
        "emulator-5554\tunauthorized\n"
        "R58TEST123\tdevice product:x model:y\n"
    )
    assert adb.resolve_serial() == "R58TEST123"
    assert adb.resolved_serial == "R58TEST123"


def test_resolve_serial_prefers_pinned_serial() -> None:
    cfg = load_config()
    cfg = replace(cfg, adb=replace(cfg.adb, explicit_serial="PINNED123"))
    adb = ADBController(cfg, dry_run=False)

    def _boom(*args: str):
        raise AssertionError("pinned serial must not query ADB")

    adb._run_adb = _boom  # type: ignore[method-assign]
    assert adb.resolve_serial() == "PINNED123"


def test_dry_run_resolve_serial_never_queries_adb() -> None:
    cfg = load_config()
    adb = ADBController(cfg, dry_run=True)

    def _boom(*args: str):
        raise AssertionError("dry-run must not query ADB")

    adb._run_adb = _boom  # type: ignore[method-assign]
    assert adb.resolve_serial() == "127.0.0.1:5555"


def test_connect_refreshes_mapper_to_device_resolution() -> None:
    cfg = load_config()
    adb = ADBController(cfg, dry_run=False)
    mapper_before = adb.mapper

    def fake_run(*args: str) -> subprocess.CompletedProcess[str]:
        if args == ("devices",):
            stdout = "List of devices attached\nR58TEST123\tdevice\n"
        elif "get-state" in args:
            stdout = "device\n"
        elif args[-2:] == ("wm", "size"):
            stdout = "Physical size: 1080x2400\n"
        else:
            stdout = ""
        return subprocess.CompletedProcess(args=list(args), returncode=0, stdout=stdout, stderr="")

    adb._run_adb = fake_run  # type: ignore[method-assign]
    adb._ensure_shell = lambda serial=None: None  # type: ignore[method-assign]

    assert adb.connect() is True
    assert adb.resolved_serial == "R58TEST123"
    assert (adb.device_width, adb.device_height) == (1080, 2400)
    # Mapper is mutated in place, so earlier references stay valid.
    assert adb.mapper is mapper_before
    assert (mapper_before.width, mapper_before.height) == (1080, 2400)
