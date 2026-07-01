from __future__ import annotations

import base64
import json
import re
import sys
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path

from soccer_video_analysis.utils import Detection, LOGGER


class JerseyNumberReader(ABC):
    @abstractmethod
    def read(self, frame, player: Detection) -> tuple[str, float, str]:
        raise NotImplementedError


class UnknownJerseyNumberReader(JerseyNumberReader):
    def read(self, frame, player: Detection) -> tuple[str, float, str]:
        return "unknown", 0.0, "jersey_reader_placeholder"


class UpperBodyCropMixin:
    def __init__(
        self,
        upper_body_y_start_ratio: float = 0.15,
        upper_body_y_end_ratio: float = 0.62,
        upper_body_x_padding_ratio: float = 0.08,
    ):
        self.upper_body_y_start_ratio = upper_body_y_start_ratio
        self.upper_body_y_end_ratio = upper_body_y_end_ratio
        self.upper_body_x_padding_ratio = upper_body_x_padding_ratio

    def _upper_body_box(self, frame, player: Detection) -> tuple[int, int, int, int]:
        height, width = frame.shape[:2]
        bbox_width = max(1.0, player.bbox.width)
        bbox_height = max(1.0, player.bbox.height)
        x_padding = bbox_width * self.upper_body_x_padding_ratio
        x1 = max(0, int(player.bbox.x1 + x_padding))
        x2 = min(width, int(player.bbox.x2 - x_padding))
        y1 = max(0, int(player.bbox.y1 + bbox_height * self.upper_body_y_start_ratio))
        y2 = min(height, int(player.bbox.y1 + bbox_height * self.upper_body_y_end_ratio))
        if x2 <= x1:
            x1 = max(0, int(player.bbox.x1))
            x2 = min(width, int(player.bbox.x2))
        if y2 <= y1:
            y1 = max(0, int(player.bbox.y1))
            y2 = min(height, int(player.bbox.y2))
        return x1, y1, x2, y2

    @staticmethod
    def _player_box(frame, player: Detection) -> tuple[int, int, int, int]:
        height, width = frame.shape[:2]
        return (
            max(0, int(player.bbox.x1)),
            max(0, int(player.bbox.y1)),
            min(width, int(player.bbox.x2)),
            min(height, int(player.bbox.y2)),
        )


class OptionalTesseractJerseyNumberReader(UpperBodyCropMixin, JerseyNumberReader):
    """Small optional OCR adapter.

    It is intentionally conservative: only one- or two-digit OCR results above the
    configured confidence are accepted. Install pytesseract and the tesseract binary
    to use it; otherwise the reader returns unknown.
    """

    def __init__(
        self,
        min_confidence: float = 0.5,
        unknown_label: str = "unknown",
        upper_body_y_start_ratio: float = 0.15,
        upper_body_y_end_ratio: float = 0.62,
        upper_body_x_padding_ratio: float = 0.08,
        ocr_scale: float = 3.0,
    ):
        super().__init__(
            upper_body_y_start_ratio=upper_body_y_start_ratio,
            upper_body_y_end_ratio=upper_body_y_end_ratio,
            upper_body_x_padding_ratio=upper_body_x_padding_ratio,
        )
        self.min_confidence = min_confidence
        self.unknown_label = unknown_label
        self.ocr_scale = ocr_scale
        try:
            import cv2
            import pytesseract

            self.cv2 = cv2
            self.pytesseract = pytesseract
            tesseract_path = Path(sys.executable).resolve().parent / "tesseract"
            if tesseract_path.exists():
                self.pytesseract.pytesseract.tesseract_cmd = str(tesseract_path)
            self.available = True
        except Exception:
            self.cv2 = None
            self.pytesseract = None
            self.available = False
            LOGGER.info("pytesseract is not available; jersey numbers will be marked unknown.")

    def read(self, frame, player: Detection) -> tuple[str, float, str]:
        if not self.available:
            return self.unknown_label, 0.0, "ocr_unavailable"

        x1, y1, x2, y2 = self._upper_body_box(frame, player)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return self.unknown_label, 0.0, "empty_upper_body_crop"

        candidates: list[tuple[str, float]] = []
        for image in self._preprocess_crop(crop):
            candidates.extend(self._read_digits(image))

        if not candidates:
            return self.unknown_label, 0.0, "upper_body_no_readable_digits"
        number, score = max(candidates, key=lambda item: item[1])
        if score < self.min_confidence:
            return self.unknown_label, score, "upper_body_ocr_below_confidence"
        return number, score, "upper_body_ocr_digits"

    def _preprocess_crop(self, crop) -> list:
        gray = self.cv2.cvtColor(crop, self.cv2.COLOR_BGR2GRAY)
        gray = self.cv2.resize(
            gray,
            None,
            fx=self.ocr_scale,
            fy=self.ocr_scale,
            interpolation=self.cv2.INTER_CUBIC,
        )
        gray = self.cv2.GaussianBlur(gray, (3, 3), 0)
        _, otsu = self.cv2.threshold(gray, 0, 255, self.cv2.THRESH_BINARY + self.cv2.THRESH_OTSU)
        adaptive = self.cv2.adaptiveThreshold(
            gray,
            255,
            self.cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            self.cv2.THRESH_BINARY,
            31,
            5,
        )
        return [gray, otsu, self.cv2.bitwise_not(otsu), adaptive, self.cv2.bitwise_not(adaptive)]

    def _read_digits(self, image) -> list[tuple[str, float]]:
        candidates: list[tuple[str, float]] = []
        for psm in (7, 8, 6):
            data = self.pytesseract.image_to_data(
                image,
                config=f"--psm {psm} -c tessedit_char_whitelist=0123456789",
                output_type=self.pytesseract.Output.DICT,
            )
            for text, conf in zip(data.get("text", []), data.get("conf", [])):
                clean = re.sub(r"\D", "", text or "")
                if not re.fullmatch(r"\d{1,2}", clean):
                    continue
                try:
                    score = max(0.0, float(conf) / 100.0)
                except ValueError:
                    continue
                candidates.append((clean, score))
        return candidates


class OllamaVLMJerseyNumberReader(UpperBodyCropMixin, JerseyNumberReader):
    def __init__(
        self,
        model_name: str = "glm-ocr:latest",
        endpoint: str = "http://127.0.0.1:11434/api/generate",
        min_confidence: float = 0.5,
        unknown_label: str = "unknown",
        crop_mode: str = "player",
        timeout_seconds: float = 120.0,
        keep_alive: str = "10m",
        upper_body_y_start_ratio: float = 0.15,
        upper_body_y_end_ratio: float = 0.62,
        upper_body_x_padding_ratio: float = 0.08,
    ):
        super().__init__(
            upper_body_y_start_ratio=upper_body_y_start_ratio,
            upper_body_y_end_ratio=upper_body_y_end_ratio,
            upper_body_x_padding_ratio=upper_body_x_padding_ratio,
        )
        self.model_name = model_name
        self.endpoint = endpoint
        self.min_confidence = min_confidence
        self.unknown_label = unknown_label
        self.crop_mode = crop_mode
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive

        try:
            import cv2

            self.cv2 = cv2
        except Exception:
            self.cv2 = None

    def read(self, frame, player: Detection) -> tuple[str, float, str]:
        if self.cv2 is None:
            return self.unknown_label, 0.0, "opencv_unavailable_for_vlm_crop"

        if self.crop_mode == "player":
            x1, y1, x2, y2 = self._player_box(frame, player)
        else:
            x1, y1, x2, y2 = self._upper_body_box(frame, player)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return self.unknown_label, 0.0, f"empty_{self.crop_mode}_crop"

        ok, encoded = self.cv2.imencode(".jpg", crop)
        if not ok:
            return self.unknown_label, 0.0, "vlm_crop_encode_failed"

        image_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        prompt = (
            "You are reading a soccer player's jersey number from this cropped image. "
            "Return only JSON with keys jersey_number and confidence. "
            "jersey_number must be a one or two digit string, or \"unknown\" if the number is not clearly readable. "
            "confidence must be a number from 0 to 1. Do not guess from context."
        )
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "num_predict": 48},
        }
        try:
            request = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            LOGGER.warning("Ollama VLM jersey read failed with %s: %s", self.model_name, exc)
            return self.unknown_label, 0.0, "ollama_vlm_unavailable"

        raw_response = str(body.get("response", "")).strip()
        number, confidence = self._parse_response(raw_response)
        if number == self.unknown_label:
            return self.unknown_label, confidence, "ollama_vlm_unknown"
        if confidence < self.min_confidence:
            return self.unknown_label, confidence, "ollama_vlm_below_confidence"
        return number, confidence, f"ollama_vlm_{self.model_name}"

    def _parse_response(self, response: str) -> tuple[str, float]:
        json_match = re.search(r"\{.*\}", response, flags=re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                number = str(parsed.get("jersey_number", self.unknown_label)).strip()
                confidence = float(parsed.get("confidence", 0.5))
                if re.fullmatch(r"\d{1,2}", number):
                    return number, max(0.0, min(1.0, confidence))
                return self.unknown_label, max(0.0, min(1.0, confidence))
            except (TypeError, ValueError, json.JSONDecodeError):
                pass

        lowered = response.lower()
        if "unknown" in lowered or "unclear" in lowered or "not readable" in lowered:
            return self.unknown_label, 0.0
        digit_match = re.search(r"\b(\d{1,2})\b", response)
        if digit_match:
            return digit_match.group(1), 0.5
        return self.unknown_label, 0.0


def build_jersey_reader(config: dict) -> JerseyNumberReader:
    jersey_cfg = config.get("jersey_number", {})
    reader_type = jersey_cfg.get("reader_type", "tesseract_optional").lower()
    if reader_type == "unknown":
        return UnknownJerseyNumberReader()
    if reader_type in {"ollama", "ollama_vlm", "vlm"}:
        return OllamaVLMJerseyNumberReader(
            model_name=jersey_cfg.get("ollama_model", "glm-ocr:latest"),
            endpoint=jersey_cfg.get("ollama_endpoint", "http://127.0.0.1:11434/api/generate"),
            min_confidence=float(jersey_cfg.get("min_confidence", 0.5)),
            unknown_label=jersey_cfg.get("unknown_label", "unknown"),
            crop_mode=jersey_cfg.get("vlm_crop_mode", "player"),
            timeout_seconds=float(jersey_cfg.get("ollama_timeout_seconds", 120.0)),
            keep_alive=jersey_cfg.get("ollama_keep_alive", "10m"),
            upper_body_y_start_ratio=float(jersey_cfg.get("upper_body_y_start_ratio", 0.15)),
            upper_body_y_end_ratio=float(jersey_cfg.get("upper_body_y_end_ratio", 0.62)),
            upper_body_x_padding_ratio=float(jersey_cfg.get("upper_body_x_padding_ratio", 0.08)),
        )
    return OptionalTesseractJerseyNumberReader(
        min_confidence=float(jersey_cfg.get("min_confidence", 0.5)),
        unknown_label=jersey_cfg.get("unknown_label", "unknown"),
        upper_body_y_start_ratio=float(jersey_cfg.get("upper_body_y_start_ratio", 0.15)),
        upper_body_y_end_ratio=float(jersey_cfg.get("upper_body_y_end_ratio", 0.62)),
        upper_body_x_padding_ratio=float(jersey_cfg.get("upper_body_x_padding_ratio", 0.08)),
        ocr_scale=float(jersey_cfg.get("ocr_scale", 3.0)),
    )
