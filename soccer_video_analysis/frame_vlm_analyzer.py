from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from typing import Any

import cv2

from soccer_video_analysis.cloud_vlm import CloudVLMClient
from soccer_video_analysis.detector import DetectionResult
from soccer_video_analysis.field_heatmap import FieldPosition, normalize_color
from soccer_video_analysis.touch_detector import TouchCandidate
from soccer_video_analysis.utils import Detection, LOGGER, SampledFrame


@dataclass
class JerseyRead:
    jersey_number: str = "unknown"
    confidence: float = 0.0
    visible: bool = False
    note: str = ""


@dataclass
class FrameVLMAnalysis:
    field_positions: list[FieldPosition] = field(default_factory=list)
    jersey_reads: dict[int, JerseyRead] = field(default_factory=dict)


class CloudFrameVLMAnalyzer:
    def __init__(
        self,
        client: CloudVLMClient,
        min_confidence: float = 0.75,
        visibility_min_confidence: float = 0.75,
        field_min_confidence: float = 0.25,
        unknown_label: str = "unknown",
        max_output_tokens: int = 2200,
    ):
        self.client = client
        self.min_confidence = min_confidence
        self.visibility_min_confidence = visibility_min_confidence
        self.field_min_confidence = field_min_confidence
        self.unknown_label = unknown_label
        self.max_output_tokens = max_output_tokens

    def analyze(
        self,
        sampled_frame: SampledFrame,
        detections: DetectionResult,
        touch_candidates: list[TouchCandidate],
        include_field_positions: bool,
    ) -> FrameVLMAnalysis:
        if not include_field_positions and not touch_candidates:
            return FrameVLMAnalysis()

        image, object_lines, touch_lines = self._annotate_frame(
            sampled_frame.image,
            detections,
            touch_candidates,
        )
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            return FrameVLMAnalysis()

        prompt = self._prompt(
            object_lines=object_lines,
            touch_lines=touch_lines,
            include_field_positions=include_field_positions,
            include_jerseys=bool(touch_candidates),
        )
        image_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        try:
            response = self.client.generate(
                prompt=prompt,
                image_b64=image_b64,
                operation="frame_analysis",
                frame_index=sampled_frame.frame_index,
                timestamp_hhmmss=sampled_frame.timestamp_hhmmss,
                max_output_tokens=self.max_output_tokens,
            )
        except Exception as exc:
            LOGGER.warning(
                "Cloud VLM frame analysis failed with %s/%s: %s",
                self.client.provider,
                self.client.model,
                exc,
            )
            return FrameVLMAnalysis()
        LOGGER.debug("Cloud VLM raw response: %s", response.text[:1200])
        return self._parse_response(response.text, sampled_frame)

    def _annotate_frame(
        self,
        frame,
        detections: DetectionResult,
        touch_candidates: list[TouchCandidate],
    ) -> tuple[Any, list[str], list[str]]:
        image = frame.copy()
        object_lines: list[str] = []
        touch_lines: list[str] = []
        player_ids = {id(player): f"P{index}" for index, player in enumerate(detections.players, start=1)}

        for index, player in enumerate(detections.players, start=1):
            object_id = f"P{index}"
            self._draw_detection(image, player, object_id, (0, 180, 255))
            object_lines.append(f"{object_id}: player bbox={player.bbox.to_list()}")

        for index, ball in enumerate(detections.balls, start=1):
            object_id = f"B{index}"
            self._draw_detection(image, ball, object_id, (0, 255, 0))
            object_lines.append(f"{object_id}: ball bbox={ball.bbox.to_list()}")

        for index, candidate in enumerate(touch_candidates, start=1):
            touch_id = f"T{index}"
            player_id = player_ids.get(id(candidate.player), "")
            x1, y1, x2, y2 = [int(v) for v in candidate.player.bbox.to_list()]
            cv2.putText(image, touch_id, (x1, min(image.shape[0] - 8, y2 + 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            touch_lines.append(
                f"{touch_id}: touched-player candidate is {player_id}, player bbox={candidate.player.bbox.to_list()}"
            )

        return image, object_lines, touch_lines

    @staticmethod
    def _draw_detection(image, detection: Detection, object_id: str, color: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = [int(v) for v in detection.bbox.to_list()]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, object_id, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    def _prompt(
        self,
        object_lines: list[str],
        touch_lines: list[str],
        include_field_positions: bool,
        include_jerseys: bool,
    ) -> str:
        objects_text = "\n".join(object_lines) if object_lines else "No detector objects were found."
        touch_text = "\n".join(touch_lines) if touch_lines else "No touched-player jersey reads are requested."
        field_instruction = (
            """
For field_positions, infer approximate locations on a normalized top-down soccer field:
- field_x is 0.0 at the left goal line and 1.0 at the right goal line.
- field_y is 0.0 at the far/top sideline and 1.0 at the near/bottom sideline.
- Use visible field markings, goals, penalty boxes, halfway line, and perspective cues.
- For each player, identify dominant jersey/team color using plain names like red, white, blue, black, yellow, orange, green, gray.
- For the ball, return null if it is not clearly visible.
""".strip()
            if include_field_positions
            else "For field_positions, return an empty players array and null ball."
        )
        jersey_instruction = (
            f"""
For touch_jerseys, read only the jersey number for each requested touched-player candidate.
Use the whole frame context, but do not read numbers from nearby players, signs, field markings, clocks, or shorts.
First decide if the shirt number is clearly visible. If no full shirt digit is visible, if it is blurry, side-on, occluded, too small, or guessed, set number_visible false and jersey_number "{self.unknown_label}".
Only when the shirt number is clearly visible should jersey_number be a string "0" through "99".
""".strip()
            if include_jerseys
            else "For touch_jerseys, return an empty array."
        )
        return f"""
You are analyzing one soccer match frame. The image includes detector boxes labeled P1, P2, ... for players, B1 for the ball when visible, and T1/T2/... under touched-player candidates when jersey reads are requested.

Detector objects:
{objects_text}

Touched-player jersey read requests:
{touch_text}

{field_instruction}

{jersey_instruction}

Return only JSON in this exact shape:
{{
  "field_positions": {{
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
  }},
  "touch_jerseys": [
    {{
      "touch_id": "T1",
      "object_id": "P1",
      "number_visible": false,
      "jersey_number": "{self.unknown_label}",
      "confidence": 0.0
    }}
  ]
}}
Do not invent detector objects that are not labeled in the image.
""".strip()

    def _parse_response(self, response: str, sampled_frame: SampledFrame) -> FrameVLMAnalysis:
        parsed = self._parse_json_object(response)
        if not isinstance(parsed, dict):
            return FrameVLMAnalysis()

        analysis = FrameVLMAnalysis()
        field_positions = parsed.get("field_positions", {})
        if isinstance(field_positions, dict):
            for player in field_positions.get("players", []) or []:
                position = self._position_from_dict(sampled_frame, "player", player)
                if position is not None:
                    analysis.field_positions.append(position)
            ball = field_positions.get("ball")
            if isinstance(ball, dict):
                position = self._position_from_dict(sampled_frame, "ball", ball)
                if position is not None:
                    analysis.field_positions.append(position)

        for item in parsed.get("touch_jerseys", []) or []:
            if not isinstance(item, dict):
                continue
            touch_index = self._touch_index(item.get("touch_id"))
            if touch_index is None:
                continue
            analysis.jersey_reads[touch_index] = self._jersey_from_dict(item)
        return analysis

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
        if confidence < self.field_min_confidence:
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
            note=f"cloud_field_vlm_{self.client.provider}_{self.client.model}",
        )

    def _jersey_from_dict(self, item: dict) -> JerseyRead:
        visible = item.get("number_visible", False)
        if isinstance(visible, str):
            visible = visible.strip().lower() == "true"
        try:
            confidence = max(0.0, min(1.0, float(item.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0

        number = str(item.get("jersey_number", self.unknown_label)).strip()
        if not visible:
            return JerseyRead(self.unknown_label, confidence, False, "cloud_vlm_number_not_visible")
        if confidence < self.visibility_min_confidence:
            return JerseyRead(self.unknown_label, confidence, True, "cloud_vlm_visibility_below_confidence")
        if not re.fullmatch(r"\d{1,2}", number):
            return JerseyRead(self.unknown_label, confidence, True, "cloud_vlm_unknown")
        if confidence < self.min_confidence:
            return JerseyRead(self.unknown_label, confidence, True, "cloud_vlm_below_confidence")
        return JerseyRead(number, confidence, True, f"cloud_vlm_{self.client.provider}_{self.client.model}")

    @staticmethod
    def _touch_index(value: Any) -> int | None:
        match = re.fullmatch(r"T(\d+)", str(value or "").strip(), flags=re.IGNORECASE)
        if not match:
            return None
        return int(match.group(1))

    @staticmethod
    def _parse_json_object(response: str) -> dict | None:
        match = re.search(r"\{.*\}", response, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
