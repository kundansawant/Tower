"""FR-B4: Arena entity detector (ONNX YOLOv8n + zero-training OpenCV local fallback)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Protocol, Tuple

import cv2
import numpy as np

from src.config import AppConfig
from src.controller.adb_input import CoordinateMapper

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectedEntity:
    """Single troop, building, or spell detected on the 18x32 arena grid."""

    unit_type_id: int
    team: int  # +1 = friendly, -1 = enemy
    tile_x: int
    tile_y: int
    bbox_px: Tuple[int, int, int, int]
    hp_est: float
    confidence: float


class EntityDetector(Protocol):
    """Interface implemented by local ONNX and OpenCV entity detectors."""

    def detect(self, frame_bgr: np.ndarray) -> List[DetectedEntity]:
        """Detect active entities in a 540x960 BGR frame."""
        ...


class OpenCVEntityDetector:
    """Zero-training local entity detector using friendly/enemy health-bar HSV contours."""

    def __init__(self, config: AppConfig, min_area: int = 12, max_area: int = 900) -> None:
        self.config = config
        self.mapper = CoordinateMapper(
            config.layout,
            width=config.emulator.target_width,
            height=config.emulator.target_height,
        )
        self.min_area = min_area
        self.max_area = max_area

    def _build_tower_exclusion_mask(self, height: int, width: int) -> np.ndarray:
        """Mask out static tower HP bar strips so towers aren't misreported as moving units."""
        mask = np.full((height, width), 255, dtype=np.uint8)
        pad = 6
        for nx0, ny0, nx1, ny1 in self.config.layout.tower_hp_bars.values():
            x0 = max(0, round(nx0 * (width - 1)) - pad)
            x1 = min(width, round(nx1 * (width - 1)) + pad)
            y0 = max(0, round(ny0 * (height - 1)) - pad)
            y1 = min(height, round(ny1 * (height - 1)) + pad)
            mask[y0:y1, x0:x1] = 0
        return mask

    def detect(self, frame_bgr: np.ndarray) -> List[DetectedEntity]:
        """Detect friendly (+1) and enemy (-1) units via colored health-bar indicators."""
        h, w = frame_bgr.shape[:2]
        ab = self.config.layout.arena_box
        ax0 = max(0, round(ab.x_min * (w - 1)))
        ax1 = min(w, round(ab.x_max * (w - 1)))
        ay0 = max(0, round(ab.y_min * (h - 1)))
        ay1 = min(h, round(ab.y_max * (h - 1)))

        arena = frame_bgr[ay0:ay1, ax0:ax1]
        if arena.size == 0:
            return []

        hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)
        excl_full = self._build_tower_exclusion_mask(h, w)
        excl = excl_full[ay0:ay1, ax0:ax1]

        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # Friendly blue/cyan bars vs. enemy crimson/red bars
        friendly_mask = ((hue >= 92) & (hue <= 126) & (sat >= 110) & (val >= 95)).astype(np.uint8) * 255
        enemy_mask = (((hue <= 10) | (hue >= 168)) & (sat >= 110) & (val >= 95)).astype(np.uint8) * 255

        friendly_mask = cv2.bitwise_and(friendly_mask, excl)
        enemy_mask = cv2.bitwise_and(enemy_mask, excl)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        entities: List[DetectedEntity] = []

        for team, mask in ((1, friendly_mask), (-1, enemy_mask)):
            cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if not (self.min_area <= area <= self.max_area):
                    continue
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if bw < 6 or bh > 35:
                    continue

                gx0 = ax0 + bx
                gy0 = ay0 + by
                gx1 = gx0 + bw
                gy1 = gy0 + bh
                # Units stand slightly below their overhead health bar
                foot_x = gx0 + bw * 0.5
                foot_y = min(ay1 - 1, gy1 + max(4, bh))
                tx, ty = self.mapper.pixel_to_tile(foot_x, foot_y)

                hp_est = min(1.0, bw / 36.0)
                conf = min(0.95, 0.45 + (area / 200.0))
                entities.append(
                    DetectedEntity(
                        unit_type_id=0,
                        team=team,
                        tile_x=tx,
                        tile_y=ty,
                        bbox_px=(gx0, gy0, gx1, gy1),
                        hp_est=round(hp_est, 2),
                        confidence=round(conf, 2),
                    )
                )

        entities.sort(key=lambda e: e.confidence, reverse=True)
        return entities


class ONNXEntityDetector:
    """Runs quantized/exported YOLOv8n via ONNX Runtime on CPUExecutionProvider."""

    def __init__(
        self,
        config: AppConfig,
        model_path: str | Path,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]

        self.config = config
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.mapper = CoordinateMapper(
            config.layout,
            width=config.emulator.target_width,
            height=config.emulator.target_height,
        )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, config.vision.onnx_threads)
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        self.input_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 640

    def detect(self, frame_bgr: np.ndarray) -> List[DetectedEntity]:
        """Run YOLOv8n ONNX inference and map detections onto 18x32 arena tiles."""
        fh, fw = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        tensor = resized.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]

        outputs = self.session.run(None, {self.input_name: tensor})
        preds = np.squeeze(outputs[0])
        if preds.ndim != 2:
            return []
        # YOLOv8 output is typically (4 + num_classes, num_boxes); transpose if needed
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes: List[List[int]] = []
        scores: List[float] = []
        class_ids: List[int] = []

        scale_x = fw / float(self.input_w)
        scale_y = fh / float(self.input_h)

        for row in preds:
            cls_scores = row[4:]
            if cls_scores.size == 0:
                continue
            cls_id = int(np.argmax(cls_scores))
            conf = float(cls_scores[cls_id])
            if conf < self.conf_threshold:
                continue
            cx, cy, bw, bh = row[:4]
            x0 = int((cx - bw * 0.5) * scale_x)
            y0 = int((cy - bh * 0.5) * scale_y)
            w_px = max(1, int(bw * scale_x))
            h_px = max(1, int(bh * scale_y))
            boxes.append([x0, y0, w_px, h_px])
            scores.append(conf)
            class_ids.append(cls_id)

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.iou_threshold)
        entities: List[DetectedEntity] = []
        for idx in np.asarray(indices).flatten():
            x0, y0, w_px, h_px = boxes[int(idx)]
            x1, y1 = x0 + w_px, y0 + h_px
            cls_id = class_ids[int(idx)]
            # Convention: even class IDs -> friendly (+1), odd -> enemy (-1) unless remapped
            team = 1 if (cls_id % 2 == 0) else -1
            tx, ty = self.mapper.pixel_to_tile(x0 + w_px * 0.5, y1)
            entities.append(
                DetectedEntity(
                    unit_type_id=cls_id + 1,
                    team=team,
                    tile_x=tx,
                    tile_y=ty,
                    bbox_px=(max(0, x0), max(0, y0), min(fw, x1), min(fh, y1)),
                    hp_est=1.0,
                    confidence=round(scores[int(idx)], 3),
                )
            )
        return entities


def create_entity_detector(config: AppConfig) -> EntityDetector:
    """Instantiate ONNX YOLOv8n detector when weights exist, else local OpenCV fallback."""
    onnx_path = Path(config.vision.onnx_model_path)
    if config.vision.entity_detector.lower() == "onnx" and onnx_path.is_file():
        logger.info("Using ONNXEntityDetector (%s)", onnx_path)
        return ONNXEntityDetector(config, onnx_path)

    if config.vision.entity_detector.lower() == "onnx" and not onnx_path.is_file():
        logger.warning("ONNX weights missing at %s; falling back to OpenCVEntityDetector.", onnx_path)
    else:
        logger.info("Using zero-training local OpenCVEntityDetector.")
    return OpenCVEntityDetector(config)
