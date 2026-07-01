from __future__ import annotations

from dataclasses import dataclass

from soccer_video_analysis.utils import Detection, bbox_overlap_ratio, point_distance


@dataclass
class TouchCandidate:
    player: Detection
    ball: Detection
    confidence: float
    reason: str
    is_ambiguous: bool = False


class TouchDetector:
    def __init__(
        self,
        distance_threshold_pixels: float = 50,
        overlap_threshold: float = 0.05,
        ambiguity_margin: float = 0.12,
    ):
        self.distance_threshold_pixels = float(distance_threshold_pixels)
        self.overlap_threshold = float(overlap_threshold)
        self.ambiguity_margin = float(ambiguity_margin)

    def detect(self, players: list[Detection], balls: list[Detection]) -> list[TouchCandidate]:
        if not players or not balls:
            return []

        candidates: list[TouchCandidate] = []
        for ball in balls:
            per_ball = [
                candidate
                for player in players
                if (candidate := self._score(player, ball)) is not None
            ]
            if not per_ball:
                continue
            per_ball.sort(key=lambda item: item.confidence, reverse=True)
            if len(per_ball) > 1 and per_ball[1].confidence >= per_ball[0].confidence - self.ambiguity_margin:
                for item in per_ball:
                    item.is_ambiguous = True
                candidates.extend(per_ball[:2])
            else:
                candidates.append(per_ball[0])
        return candidates

    def _score(self, player: Detection, ball: Detection) -> TouchCandidate | None:
        overlap = bbox_overlap_ratio(player.bbox.expand(5), ball.bbox)
        foot_distance = point_distance(player.bbox.foot_point, ball.bbox.center)
        center_distance = point_distance(player.bbox.center, ball.bbox.center)

        reasons: list[str] = []
        confidence = 0.0
        if overlap >= self.overlap_threshold:
            confidence = max(confidence, min(1.0, 0.65 + overlap))
            reasons.append(f"bbox_overlap={overlap:.3f}")
        if foot_distance <= self.distance_threshold_pixels:
            proximity = 1.0 - (foot_distance / self.distance_threshold_pixels)
            confidence = max(confidence, 0.45 + 0.45 * proximity)
            reasons.append(f"foot_distance={foot_distance:.1f}px")
        elif center_distance <= self.distance_threshold_pixels * 0.75:
            proximity = 1.0 - (center_distance / (self.distance_threshold_pixels * 0.75))
            confidence = max(confidence, 0.35 + 0.35 * proximity)
            reasons.append(f"center_distance={center_distance:.1f}px")

        if confidence == 0.0:
            return None

        detection_confidence = (player.confidence + ball.confidence) / 2.0
        confidence = max(0.0, min(1.0, confidence * detection_confidence))
        return TouchCandidate(
            player=player,
            ball=ball,
            confidence=confidence,
            reason="; ".join(reasons),
        )

