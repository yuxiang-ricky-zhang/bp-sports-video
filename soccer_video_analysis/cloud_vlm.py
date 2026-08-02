from __future__ import annotations

import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from soccer_video_analysis.utils import LOGGER, ensure_dir


@dataclass
class VLMResponse:
    text: str
    usage: dict[str, Any]


class TokenUsageTracker:
    def __init__(self):
        self.records: list[dict[str, Any]] = []

    def add(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        usage: dict[str, Any],
        frame_index: int | None = None,
        timestamp_hhmmss: str | None = None,
    ) -> None:
        record = {
            "recorded_at_seconds": time.time(),
            "provider": provider,
            "model": model,
            "operation": operation,
            "frame_index": frame_index,
            "timestamp_hhmmss": timestamp_hhmmss,
            "prompt_tokens": _number_or_zero(
                usage.get("prompt_tokens")
                or usage.get("promptTokenCount")
                or usage.get("input_tokens")
            ),
            "completion_tokens": _number_or_zero(
                usage.get("completion_tokens")
                or usage.get("candidatesTokenCount")
                or usage.get("output_tokens")
            ),
            "total_tokens": _number_or_zero(
                usage.get("total_tokens")
                or usage.get("totalTokenCount")
            ),
        }
        if record["total_tokens"] == 0:
            record["total_tokens"] = record["prompt_tokens"] + record["completion_tokens"]
        self.records.append(record)

    def write_reports(self, output_dir: str | Path) -> dict[str, Path]:
        if not self.records:
            return {}
        output = ensure_dir(output_dir)
        samples_path = output / "token_usage_samples.csv"
        summary_path = output / "token_usage_summary.json"
        columns = [
            "recorded_at_seconds",
            "provider",
            "model",
            "operation",
            "frame_index",
            "timestamp_hhmmss",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        ]
        with samples_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.records)

        totals: dict[str, Any] = {
            "num_requests": len(self.records),
            "prompt_tokens": sum(item["prompt_tokens"] for item in self.records),
            "completion_tokens": sum(item["completion_tokens"] for item in self.records),
            "total_tokens": sum(item["total_tokens"] for item in self.records),
            "by_provider_model_operation": {},
        }
        grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
        for item in self.records:
            key = (item["provider"], item["model"], item["operation"])
            group = grouped.setdefault(
                key,
                {
                    "num_requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            )
            group["num_requests"] += 1
            group["prompt_tokens"] += item["prompt_tokens"]
            group["completion_tokens"] += item["completion_tokens"]
            group["total_tokens"] += item["total_tokens"]

        for (provider, model, operation), group in grouped.items():
            totals["by_provider_model_operation"][f"{provider}/{model}/{operation}"] = group

        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(totals, handle, indent=2)
        return {"token_usage_samples": samples_path, "token_usage_summary": summary_path}


class CloudVLMClient:
    def __init__(
        self,
        provider: str = "gemini",
        model: str = "gemini-3.6-flash",
        api_key: str | None = None,
        api_base: str | None = None,
        timeout_seconds: float = 180.0,
        max_output_tokens: int = 1800,
        temperature: float = 0.0,
        tracker: TokenUsageTracker | None = None,
    ):
        self.provider = provider.lower().strip()
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.tracker = tracker or TokenUsageTracker()

    def generate(
        self,
        *,
        prompt: str,
        image_b64: str,
        operation: str,
        mime_type: str = "image/jpeg",
        frame_index: int | None = None,
        timestamp_hhmmss: str | None = None,
        max_output_tokens: int | None = None,
    ) -> VLMResponse:
        if self.provider == "gemini":
            response = self._generate_gemini(prompt, image_b64, mime_type, max_output_tokens)
        elif self.provider in {"openai", "openai_compatible"}:
            response = self._generate_openai_compatible(prompt, image_b64, mime_type, max_output_tokens)
        else:
            raise ValueError(f"Unsupported VLM provider: {self.provider}")
        self.tracker.add(
            provider=self.provider,
            model=self.model,
            operation=operation,
            usage=response.usage,
            frame_index=frame_index,
            timestamp_hhmmss=timestamp_hhmmss,
        )
        return response

    def validate_configuration(self) -> None:
        if self.provider == "gemini":
            api_key = self.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("Cloud VLM mode needs GEMINI_API_KEY or GOOGLE_API_KEY in .env")
        elif self.provider in {"openai", "openai_compatible"}:
            api_key = self.api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY") or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("Cloud VLM mode needs OPENAI_COMPATIBLE_API_KEY or OPENAI_API_KEY in .env")
        else:
            raise ValueError(f"Unsupported VLM provider: {self.provider}")

    def _generate_gemini(
        self,
        prompt: str,
        image_b64: str,
        mime_type: str,
        max_output_tokens: int | None,
    ) -> VLMResponse:
        api_key = self.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Gemini cloud VLM mode needs GEMINI_API_KEY or GOOGLE_API_KEY in the environment/.env")
        base = self.api_base or "https://generativelanguage.googleapis.com"
        model_path = self.model if self.model.startswith("models/") else f"models/{self.model}"
        url = f"{base.rstrip('/')}/v1beta/{urllib.parse.quote(model_path, safe='/')}:generateContent?key={urllib.parse.quote(api_key)}"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": mime_type, "data": image_b64}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": max_output_tokens or self.max_output_tokens,
                "responseMimeType": "application/json",
            },
        }
        body = self._post_json(url, payload, headers={"Content-Type": "application/json"})
        parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict)).strip()
        return VLMResponse(text=text, usage=body.get("usageMetadata", {}))

    def _generate_openai_compatible(
        self,
        prompt: str,
        image_b64: str,
        mime_type: str,
        max_output_tokens: int | None,
    ) -> VLMResponse:
        api_key = self.api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI-compatible VLM mode needs OPENAI_COMPATIBLE_API_KEY or OPENAI_API_KEY")
        base = self.api_base or os.getenv("VLM_API_BASE") or "https://api.openai.com/v1"
        url = base.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}},
                    ],
                }
            ],
            "temperature": self.temperature,
            "max_tokens": max_output_tokens or self.max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        body = self._post_json(
            url,
            payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        text = str(body.get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
        return VLMResponse(text=text, usage=body.get("usage", {}))

    def _post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{self.provider} VLM request failed: HTTP {exc.code}: {detail[:500]}") from exc


def build_cloud_vlm_client(config: dict, tracker: TokenUsageTracker | None = None) -> CloudVLMClient:
    load_env_file(config.get("vlm", {}).get("env_file", ".env"))
    vlm_cfg = config.get("vlm", {})
    return CloudVLMClient(
        provider=os.getenv("VLM_PROVIDER") or vlm_cfg.get("provider", "gemini"),
        model=os.getenv("VLM_MODEL") or vlm_cfg.get("model", "gemini-3.6-flash"),
        api_key=os.getenv("VLM_API_KEY") or vlm_cfg.get("api_key"),
        api_base=os.getenv("VLM_API_BASE") or vlm_cfg.get("api_base"),
        timeout_seconds=float(vlm_cfg.get("timeout_seconds", 180.0)),
        max_output_tokens=int(vlm_cfg.get("max_output_tokens", 1800)),
        temperature=float(vlm_cfg.get("temperature", 0.0)),
        tracker=tracker,
    )


def load_env_file(path: str | Path | None) -> None:
    if not path:
        return
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
    LOGGER.info("Loaded VLM environment from %s", env_path)


def _number_or_zero(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
