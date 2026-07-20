from __future__ import annotations

import base64
import csv
import json
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from soccer_video_analysis.detector import DetectionResult
from soccer_video_analysis.utils import Detection, LOGGER, SampledFrame, ensure_dir


@dataclass
class FieldPosition:
    frame_index: int
    timestamp_seconds: float
    timestamp_hhmmss: str
    object_type: str
    object_id: str
    team_color: str
    field_x: float
    field_y: float
    confidence: float
    note: str = ""


class OllamaFieldPositionInferer:
    """Infer approximate normalized field positions from an annotated sampled frame.

    This is not a calibrated homography. The VLM estimates positions on a normalized
    field canvas from a moving/partial side-camera view, so outputs should be read
    as approximate spatial summaries.
    """

    def __init__(
        self,
        model_name: str = "gemma4:latest",
        endpoint: str = "http://127.0.0.1:11434/api/chat",
        timeout_seconds: float = 180.0,
        keep_alive: str = "10m",
        min_confidence: float = 0.25,
        num_predict: int = 1600,
    ):
        self.model_name = model_name
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive
        self.min_confidence = min_confidence
        self.num_predict = num_predict

    def infer(self, sampled_frame: SampledFrame, detections: DetectionResult) -> list[FieldPosition]:
        image, object_lines = self._annotate_frame(sampled_frame.image, detections)
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            return []

        prompt = self._prompt(object_lines)
        try:
            body = self._call_ollama(prompt, base64.b64encode(encoded.tobytes()).decode("ascii"))
        except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            LOGGER.warning("Ollama field-position inference failed with %s: %s", self.model_name, exc)
            return []

        LOGGER.debug("Field-position response keys: %s", list(body.keys()))
        if isinstance(body.get("message"), dict):
            LOGGER.debug("Field-position message keys: %s", list(body["message"].keys()))
        raw_response = self._response_text(body)
        LOGGER.debug("Field-position raw response: %s", raw_response[:1200])
        return self._parse_response(raw_response, sampled_frame)

    def _call_ollama(self, prompt: str, image_b64: str) -> dict:
        if self.endpoint.endswith("/api/chat"):
            payload = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
                "stream": False,
                "keep_alive": self.keep_alive,
                "think": False,
                "options": {"temperature": 0, "num_predict": self.num_predict},
            }
        else:
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "images": [image_b64],
                "stream": False,
                "keep_alive": self.keep_alive,
                "think": False,
                "options": {"temperature": 0, "num_predict": self.num_predict},
            }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _response_text(body: dict) -> str:
        if "message" in body and isinstance(body["message"], dict):
            content = str(body["message"].get("content", "")).strip()
            if content:
                return content
            return str(body["message"].get("thinking", "")).strip()
        return str(body.get("response", "")).strip()

    def _annotate_frame(self, frame, detections: DetectionResult) -> tuple[Any, list[str]]:
        image = frame.copy()
        object_lines: list[str] = []
        for index, player in enumerate(detections.players, start=1):
            object_id = f"P{index}"
            self._draw_detection(image, player, object_id, (0, 180, 255))
            object_lines.append(f"{object_id}: player bbox={player.bbox.to_list()}")
        for index, ball in enumerate(detections.balls, start=1):
            object_id = f"B{index}"
            self._draw_detection(image, ball, object_id, (0, 255, 0))
            object_lines.append(f"{object_id}: ball bbox={ball.bbox.to_list()}")
        return image, object_lines

    @staticmethod
    def _draw_detection(image, detection: Detection, object_id: str, color: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = [int(v) for v in detection.bbox.to_list()]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, object_id, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    def _prompt(self, object_lines: list[str]) -> str:
        objects_text = "\n".join(object_lines) if object_lines else "No detector objects were found."
        return f"""
You are analyzing a sampled soccer match frame. The image includes detector boxes labeled P1, P2, ...
for players and B1 for the ball when visible.

Infer approximate locations on a normalized top-down soccer field canvas:
- field_x is 0.0 at the left goal line and 1.0 at the right goal line.
- field_y is 0.0 at the far/top sideline and 1.0 at the near/bottom sideline.
- Use visible field markings, goals, penalty boxes, halfway line, and perspective cues.
- This is approximate because the camera may move and only part of the field may be visible.

For each player, identify the dominant jersey/team color from the visible kit.
Use plain color names like red, white, blue, black, yellow, orange, green, gray.
For the ball, return null if it is not clearly visible.

Detector objects:
{objects_text}

Return only JSON in this exact shape:
{{
  "players": [
    {{
      "object_id": "P1",
      "team_color": "red",
      "field_x": 0.50,
      "field_y": 0.50,
      "confidence": 0.75
    }}
  ],
  "ball": {{
    "object_id": "B1",
    "field_x": 0.50,
    "field_y": 0.50,
    "confidence": 0.75
  }}
}}
Do not invent objects that are not labeled in the image.
""".strip()

    def _parse_response(self, response: str, sampled_frame: SampledFrame) -> list[FieldPosition]:
        match = re.search(r"\{.*\}", response, flags=re.DOTALL)
        if not match:
            LOGGER.debug("No JSON object found in field-position response: %s", response[:300])
            return []
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            LOGGER.debug("Could not parse field-position response: %s", response[:300])
            return []

        positions: list[FieldPosition] = []
        for player in parsed.get("players", []) or []:
            position = self._position_from_dict(sampled_frame, "player", player)
            if position is not None:
                positions.append(position)

        ball = parsed.get("ball")
        if isinstance(ball, dict):
            position = self._position_from_dict(sampled_frame, "ball", ball)
            if position is not None:
                positions.append(position)
        return positions

    def _position_from_dict(
        self,
        sampled_frame: SampledFrame,
        object_type: str,
        item: dict,
    ) -> FieldPosition | None:
        try:
            field_x = max(0.0, min(1.0, float(item.get("field_x"))))
            field_y = max(0.0, min(1.0, float(item.get("field_y"))))
            confidence = max(0.0, min(1.0, float(item.get("confidence", 0.5))))
        except (TypeError, ValueError):
            return None
        if confidence < self.min_confidence:
            return None
        return FieldPosition(
            frame_index=sampled_frame.frame_index,
            timestamp_seconds=sampled_frame.timestamp_seconds,
            timestamp_hhmmss=sampled_frame.timestamp_hhmmss,
            object_type=object_type,
            object_id=str(item.get("object_id", "")).strip(),
            team_color=normalize_color(str(item.get("team_color", ""))) if object_type == "player" else "ball",
            field_x=field_x,
            field_y=field_y,
            confidence=confidence,
            note=f"ollama_field_vlm_{self.model_name}",
        )


class FieldHeatmapWriter:
    def __init__(self, canvas_width: int = 1200, canvas_height: int = 800, heat_radius: int = 45):
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.heat_radius = heat_radius
        self.positions: list[FieldPosition] = []

    def add_positions(self, positions: list[FieldPosition]) -> None:
        self.positions.extend(positions)

    def write(self, output_dir: str | Path) -> dict[str, Path]:
        output = ensure_dir(output_dir)
        paths: dict[str, Path] = {}
        paths["field_canvas"] = output / "field_canvas.png"
        cv2.imwrite(str(paths["field_canvas"]), self._field_canvas())

        positions_csv = output / "field_positions.csv"
        self._write_positions_csv(positions_csv)
        paths["field_positions"] = positions_csv

        team_groups = self._top_two_team_groups()
        for index, (team_color, positions) in enumerate(team_groups, start=1):
            path = output / f"team_{index}_{team_color}_heatmap.png"
            self._write_heatmap(
                positions,
                path=path,
                title=f"Team {index}: {team_color}",
            )
            paths[f"team_{index}_{team_color}_heatmap"] = path

        ball_positions = [position for position in self.positions if position.object_type == "ball"]
        ball_path = output / "ball_heatmap.png"
        self._write_heatmap(ball_positions, path=ball_path, title="Ball")
        paths["ball_heatmap"] = ball_path
        return paths

    def _write_positions_csv(self, path: Path) -> None:
        columns = [
            "frame_index",
            "timestamp_seconds",
            "timestamp_hhmmss",
            "object_type",
            "object_id",
            "team_color",
            "field_x",
            "field_y",
            "confidence",
            "note",
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for position in self.positions:
                writer.writerow(
                    {
                        "frame_index": position.frame_index,
                        "timestamp_seconds": f"{position.timestamp_seconds:.3f}",
                        "timestamp_hhmmss": position.timestamp_hhmmss,
                        "object_type": position.object_type,
                        "object_id": position.object_id,
                        "team_color": position.team_color,
                        "field_x": f"{position.field_x:.4f}",
                        "field_y": f"{position.field_y:.4f}",
                        "confidence": f"{position.confidence:.4f}",
                        "note": position.note,
                    }
                )

    def _top_two_team_groups(self) -> list[tuple[str, list[FieldPosition]]]:
        players = [position for position in self.positions if position.object_type == "player"]
        counts = Counter(position.team_color for position in players if position.team_color)
        team_colors = [color for color, _ in counts.most_common(2)]
        grouped: dict[str, list[FieldPosition]] = defaultdict(list)
        for position in players:
            if position.team_color in team_colors:
                grouped[position.team_color].append(position)
        return [(color, grouped[color]) for color in team_colors]

    def _write_heatmap(
        self,
        positions: list[FieldPosition],
        path: Path,
        title: str,
    ) -> None:
        canvas = self._field_canvas()
        heat = np.zeros((self.canvas_height, self.canvas_width), dtype=np.float32)
        for position in positions:
            x, y = self._to_pixel(position.field_x, position.field_y)
            cv2.circle(heat, (x, y), self.heat_radius, float(position.confidence), -1)
        if positions:
            heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=self.heat_radius / 2.0)
            heat *= self._field_mask()
            heat = heat / max(float(heat.max()), 1e-6)
            overlay = self._green_yellow_red_colormap(heat)
            alpha = np.clip((heat ** 0.65) * 0.85, 0, 0.85)
            canvas = (canvas * (1.0 - alpha[..., None]) + overlay * alpha[..., None]).astype(np.uint8)
        cv2.putText(canvas, title, (36, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (35, 35, 35), 3)
        cv2.imwrite(str(path), canvas)

    def _field_canvas(self):
        canvas = np.zeros((self.canvas_height, self.canvas_width, 3), dtype=np.uint8)
        canvas[:, :] = (255, 255, 255)
        line_color = (85, 85, 85)
        thickness = 3
        x1, y1, x2, y2 = self._field_bounds()
        cv2.rectangle(canvas, (x1, y1), (x2, y2), line_color, thickness)
        mid_x = (x1 + x2) // 2
        cv2.line(canvas, (mid_x, y1), (mid_x, y2), line_color, thickness)
        cv2.circle(canvas, (mid_x, (y1 + y2) // 2), 75, line_color, thickness)
        box_w = 160
        box_h = 330
        small_w = 60
        small_h = 160
        center_y = (y1 + y2) // 2
        cv2.rectangle(canvas, (x1, center_y - box_h // 2), (x1 + box_w, center_y + box_h // 2), line_color, thickness)
        cv2.rectangle(canvas, (x2 - box_w, center_y - box_h // 2), (x2, center_y + box_h // 2), line_color, thickness)
        cv2.rectangle(canvas, (x1, center_y - small_h // 2), (x1 + small_w, center_y + small_h // 2), line_color, thickness)
        cv2.rectangle(canvas, (x2 - small_w, center_y - small_h // 2), (x2, center_y + small_h // 2), line_color, thickness)
        return canvas

    def _field_mask(self):
        mask = np.zeros((self.canvas_height, self.canvas_width), dtype=np.float32)
        x1, y1, x2, y2 = self._field_bounds()
        mask[y1 : y2 + 1, x1 : x2 + 1] = 1.0
        return mask

    def _field_bounds(self) -> tuple[int, int, int, int]:
        margin_x = 70
        margin_y = 60
        return margin_x, margin_y, self.canvas_width - margin_x, self.canvas_height - margin_y

    @staticmethod
    def _green_yellow_red_colormap(heat):
        heat = np.clip(heat, 0.0, 1.0).astype(np.float32)
        low = np.array([0, 170, 30], dtype=np.float32)
        mid = np.array([0, 230, 255], dtype=np.float32)
        high = np.array([35, 35, 230], dtype=np.float32)

        overlay = np.zeros((*heat.shape, 3), dtype=np.float32)
        lower_mask = heat <= 0.5
        upper_mask = ~lower_mask

        lower_t = np.zeros_like(heat)
        lower_t[lower_mask] = heat[lower_mask] / 0.5
        upper_t = np.zeros_like(heat)
        upper_t[upper_mask] = (heat[upper_mask] - 0.5) / 0.5

        overlay[lower_mask] = low * (1.0 - lower_t[lower_mask, None]) + mid * lower_t[lower_mask, None]
        overlay[upper_mask] = mid * (1.0 - upper_t[upper_mask, None]) + high * upper_t[upper_mask, None]
        return overlay.astype(np.uint8)

    def _to_pixel(self, field_x: float, field_y: float) -> tuple[int, int]:
        x1, y1, x2, y2 = self._field_bounds()
        x = int(x1 + field_x * (x2 - x1))
        y = int(y1 + field_y * (y2 - y1))
        return x, y


def normalize_color(color: str) -> str:
    clean = color.lower().strip()
    aliases = {
        "grey": "gray",
        "navy": "blue",
        "dark blue": "blue",
        "light blue": "blue",
        "maroon": "red",
        "burgundy": "red",
        "crimson": "red",
        "gold": "yellow",
    }
    return aliases.get(clean, clean or "unknown")
