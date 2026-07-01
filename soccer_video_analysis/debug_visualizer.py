from __future__ import annotations

from pathlib import Path

import cv2

from soccer_video_analysis.touch_detector import TouchCandidate
from soccer_video_analysis.utils import Detection, ensure_dir


class DebugVisualizer:
    def __init__(self, output_dir: str | Path, enabled: bool = False):
        self.enabled = enabled
        self.output_dir = ensure_dir(output_dir) if enabled else Path(output_dir)

    def save(
        self,
        frame,
        frame_index: int,
        timestamp_hhmmss: str,
        players: list[Detection],
        balls: list[Detection],
        touch: TouchCandidate,
        event_id: str,
    ) -> str:
        if not self.enabled:
            return ""

        image = frame.copy()
        for player in players:
            color = (0, 255, 255) if player is touch.player else (80, 180, 255)
            self._draw_box(image, player.bbox, color, self._player_label(player))
        for ball in balls:
            self._draw_box(image, ball.bbox, (0, 255, 0), f"ball {ball.confidence:.2f}")

        label = "AMBIGUOUS" if touch.is_ambiguous else "TOUCH"
        cv2.putText(image, label, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

        safe_time = timestamp_hhmmss.replace(":", "-")
        path = self.output_dir / f"touch_frame_{event_id}_{frame_index}_{safe_time}.jpg"
        cv2.imwrite(str(path), image)
        return str(path)

    @staticmethod
    def _player_label(player: Detection) -> str:
        if player.jersey_number == "unknown":
            return ""
        return player.jersey_number

    @staticmethod
    def _draw_box(image, bbox, color, label: str) -> None:
        x1, y1, x2, y2 = [int(v) for v in bbox.to_list()]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        if not label:
            return
        y_text = max(18, y1 - 6)
        cv2.putText(image, label, (x1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
