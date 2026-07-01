from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from soccer_video_analysis.utils import BBox, Detection, LOGGER


@dataclass
class DetectionResult:
    players: list[Detection]
    balls: list[Detection]
    notes: list[str]


class ObjectDetector(ABC):
    @abstractmethod
    def detect(self, frame) -> DetectionResult:
        raise NotImplementedError


class EmptyDetector(ObjectDetector):
    def detect(self, frame) -> DetectionResult:
        return DetectionResult(players=[], balls=[], notes=["detector_unavailable"])


class YoloObjectDetector(ObjectDetector):
    """YOLO detector using COCO person and sports-ball classes.

    This prototype treats COCO "person" as soccer players and "sports ball" as the
    soccer ball. A domain-specific soccer detector can replace this class later.
    """

    PERSON_CLASS_ID = 0
    SPORTS_BALL_CLASS_ID = 32

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        device: str = "cpu",
        player_confidence: float = 0.4,
        ball_confidence: float = 0.3,
        image_size: int = 1280,
    ):
        self.device = device
        self.player_confidence = player_confidence
        self.ball_confidence = ball_confidence
        self.image_size = image_size
        try:
            from ultralytics import YOLO

            self.model = YOLO(model_name)
            LOGGER.info("Loaded YOLO model %s on %s", model_name, device)
        except Exception as exc:
            self.model = None
            LOGGER.exception("Could not load YOLO model %s: %s", model_name, exc)

    def detect(self, frame) -> DetectionResult:
        if self.model is None:
            return DetectionResult(players=[], balls=[], notes=["detector_unavailable"])

        result = self.model.predict(
            frame,
            device=self.device,
            verbose=False,
            imgsz=self.image_size,
        )[0]

        players: list[Detection] = []
        balls: list[Detection] = []
        notes: list[str] = []

        if result.boxes is None:
            return DetectionResult(players=players, balls=balls, notes=["no_boxes"])

        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            bbox = BBox(x1=x1, y1=y1, x2=x2, y2=y2)

            if class_id == self.PERSON_CLASS_ID and confidence >= self.player_confidence:
                players.append(Detection(bbox=bbox, confidence=confidence, label="player", class_id=class_id))
            elif class_id == self.SPORTS_BALL_CLASS_ID and confidence >= self.ball_confidence:
                balls.append(Detection(bbox=bbox, confidence=confidence, label="ball", class_id=class_id))

        if not players:
            notes.append("no_players_detected")
        if len(balls) > 1:
            balls.sort(key=lambda item: item.confidence, reverse=True)
            notes.append(f"multiple_balls_detected_kept_highest_{len(balls)}")
            balls = balls[:1]
        if not balls:
            notes.append("no_ball_detected")
        return DetectionResult(players=players, balls=balls, notes=notes)


def build_detector(config: dict, device: str) -> ObjectDetector:
    model_cfg = config.get("model", {})
    detector_type = model_cfg.get("detector_type", "yolo").lower()
    if detector_type == "empty":
        return EmptyDetector()
    return YoloObjectDetector(
        model_name=model_cfg.get("model_name", "yolo11n.pt"),
        device=device,
        player_confidence=float(model_cfg.get("player_detection_confidence", 0.4)),
        ball_confidence=float(model_cfg.get("ball_detection_confidence", 0.3)),
        image_size=int(model_cfg.get("image_size", 1280)),
    )
