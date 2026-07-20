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
        model_name: str = "gemma4:latest",
        endpoint: str = "http://127.0.0.1:11434/api/chat",
        min_confidence: float = 0.5,
        visibility_min_confidence: float = 0.75,
        unknown_label: str = "unknown",
        crop_mode: str = "player",
        timeout_seconds: float = 120.0,
        keep_alive: str = "10m",
        num_predict: int = 96,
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
        self.visibility_min_confidence = visibility_min_confidence
        self.unknown_label = unknown_label
        self.crop_mode = crop_mode
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive
        self.num_predict = num_predict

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
        visible, visibility_confidence = self._check_visibility(image_b64)
        if not visible:
            return self.unknown_label, visibility_confidence, "ollama_vlm_number_not_visible"
        if visibility_confidence < self.visibility_min_confidence:
            return self.unknown_label, visibility_confidence, "ollama_vlm_visibility_below_confidence"

        number, confidence = self._read_number(image_b64)
        if number == self.unknown_label:
            return self.unknown_label, confidence, "ollama_vlm_unknown"
        if confidence < self.min_confidence:
            return self.unknown_label, confidence, "ollama_vlm_below_confidence"
        return number, confidence, f"ollama_vlm_{self.model_name}"

    def _check_visibility(self, image_b64: str) -> tuple[bool, float]:
        prompt = (
            "Look only at this cropped image of one soccer player. Determine whether a jersey number is clearly visible "
            "on the player's shirt. A number is clearly visible only if at least one full digit on the shirt can be read. "
            "If the player is facing away from the camera but the number is too small/blurry, if the player is side-on, "
            "if the number is occluded, or if you would need to guess, visible must be false. "
            "Return only JSON: {\"visible\": true/false, \"confidence\": 0.0-1.0}."
        )
        response = self._call_ollama(prompt, image_b64, num_predict=64)
        return self._parse_visibility(response)

    def _read_number(self, image_b64: str) -> tuple[str, float]:
        prompt = (
            "The jersey number has already been judged visible in this cropped image. "
            "Read the number printed on the player's shirt. Do not use shorts, field markings, signs, timestamps, "
            "nearby players, common soccer numbers, or roster guesses. If the visible shirt number is still not clear, "
            "return unknown. Return only JSON: {\"jersey_number\": \"unknown\" or \"0\"-\"99\", \"confidence\": 0.0-1.0}."
        )
        response = self._call_ollama(prompt, image_b64, num_predict=self.num_predict)
        return self._parse_number(response)

    def _call_ollama(self, prompt: str, image_b64: str, num_predict: int) -> str:
        if self.endpoint.endswith("/api/chat"):
            payload = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
                "stream": False,
                "keep_alive": self.keep_alive,
                "think": False,
                "options": {"temperature": 0, "num_predict": num_predict},
            }
        else:
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "images": [image_b64],
                "stream": False,
                "keep_alive": self.keep_alive,
                "think": False,
                "options": {"temperature": 0, "num_predict": num_predict},
            }

        payload = {
            key: value
            for key, value in payload.items()
            if value is not None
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
            return ""

        if "message" in body and isinstance(body["message"], dict):
            content = str(body["message"].get("content", "")).strip()
            if content:
                return content
            return str(body["message"].get("thinking", "")).strip()
        return str(body.get("response", "")).strip()

    def _parse_visibility(self, response: str) -> tuple[bool, float]:
        parsed = self._parse_json_object(response)
        if parsed is None:
            return False, 0.0
        visible = parsed.get("visible", False)
        if isinstance(visible, str):
            visible = visible.strip().lower() == "true"
        try:
            confidence = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        return bool(visible), max(0.0, min(1.0, confidence))

    def _parse_number(self, response: str) -> tuple[str, float]:
        parsed = self._parse_json_object(response)
        if parsed is None:
            return self.unknown_label, 0.0
        try:
            number = str(parsed.get("jersey_number", self.unknown_label)).strip()
            confidence = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            return self.unknown_label, 0.0

        confidence = max(0.0, min(1.0, confidence))
        if re.fullmatch(r"\d{1,2}", number):
            return number, confidence
        if number.lower() == self.unknown_label:
            return self.unknown_label, 0.0
        return self.unknown_label, 0.0

    @staticmethod
    def _parse_json_object(response: str) -> dict | None:
        json_match = re.search(r"\{.*\}", response, flags=re.DOTALL)
        if not json_match:
            return None
        try:
            parsed = json.loads(json_match.group(0))
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        return parsed if isinstance(parsed, dict) else None


def build_jersey_reader(config: dict) -> JerseyNumberReader:
    jersey_cfg = config.get("jersey_number", {})
    reader_type = jersey_cfg.get("reader_type", "tesseract_optional").lower()
    if reader_type == "unknown":
        return UnknownJerseyNumberReader()
    if reader_type in {"ollama", "ollama_vlm", "vlm"}:
        return OllamaVLMJerseyNumberReader(
            model_name=jersey_cfg.get("ollama_model", "gemma4:latest"),
            endpoint=jersey_cfg.get("ollama_endpoint", "http://127.0.0.1:11434/api/chat"),
            min_confidence=float(jersey_cfg.get("min_confidence", 0.5)),
            visibility_min_confidence=float(jersey_cfg.get("visibility_min_confidence", 0.75)),
            unknown_label=jersey_cfg.get("unknown_label", "unknown"),
            crop_mode=jersey_cfg.get("vlm_crop_mode", "player"),
            timeout_seconds=float(jersey_cfg.get("ollama_timeout_seconds", 120.0)),
            keep_alive=jersey_cfg.get("ollama_keep_alive", "10m"),
            num_predict=int(jersey_cfg.get("ollama_num_predict", 96)),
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
