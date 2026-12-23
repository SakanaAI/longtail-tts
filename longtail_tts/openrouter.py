"""Text-only OpenRouter speech requests with the benchmark's fixed voice settings."""

import os
import time
import wave
from email.message import Message
from pathlib import Path
from typing import Any

import requests

from .io_utils import atomic_path

_URL = "https://openrouter.ai/api/v1/audio/speech"
_RETRIES = 6
_TIMEOUT_S = 180
_MAX_BACKOFF_S = 60
_REFUSAL_MARKERS = ("content moderation", "prohibited_content")
_RETRYABLE_STATUSES = frozenset({408, 409, 425, 429})
_GEMINI: dict[str, Any] = {
    "voice": "Kore",
    "provider": {
        "data_collection": "deny",
        "options": {
            "google-vertex": {"speech_config": {"language_code": "ja-JP"}},
            "google-ai-studio": {"speechConfig": {"languageCode": "ja-JP"}},
        },
    },
}
MODELS: dict[str, dict[str, Any]] = {
    "gemini-flash": {"model": "google/gemini-3.8-flash-tts", **_GEMINI},
    "gemini-lite": {"model": "google/gemini-3.8-flash-lite-tts", **_GEMINI},
    "fish-drama3": {
        "model": "fish-audio/drama-3",
        "instructions": "日本語で読み上げてください。",
        "provider": {"data_collection": "deny"},
    },
    "eleven-v4-turbo": {
        "model": "elevenlabs/eleven-v4-turbo",
        "voice": "george",
        "provider": {
            "data_collection": "deny",
            "zdr": True,
            "options": {"elevenlabs": {"language_code": "ja"}},
        },
    },
}


class RefusedError(RuntimeError):
    """The provider explicitly blocked an input through content moderation."""


def _is_refusal(response: requests.Response) -> bool:
    if response.status_code not in (400, 403):
        return False
    lowered = response.text.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def _is_retryable(status: int) -> bool:
    return status in _RETRYABLE_STATUSES or status >= 500


def _write_wav(output: Path, response: requests.Response) -> None:
    header = Message()
    header["Content-Type"] = response.headers.get("Content-Type", "")
    rate = header.get_param("rate", "")
    pcm = response.content
    if (
        header.get_content_type() != "audio/pcm"
        or header.get_param("channels", "1") != "1"
        or not isinstance(rate, str)
        or not rate.isdecimal()
        or int(rate) <= 0
        or not pcm
        or len(pcm) % 2
    ):
        raise ValueError("Expected nonempty 16-bit mono PCM with a sample rate")

    with atomic_path(output, suffix=".tmp.wav") as tmp:
        with wave.open(str(tmp), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(int(rate))
            wav.writeframes(pcm)


def _read_dotenv_key(name: str, path: Path = Path(".env")) -> str:
    if not path.is_file():
        return ""
    value = ""
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("export ", "export\t")):
            line = line[6:].lstrip()
        key, sep, raw_value = line.partition("=")
        if not sep or key.strip() != name:
            continue
        raw_value = raw_value.strip()
        if raw_value[:1] in ("'", '"'):
            quote = raw_value[0]
            end = raw_value.find(quote, 1)
            if end != -1:
                raw_value = raw_value[1:end]
        else:
            raw_value = raw_value.split(" #", 1)[0]
        value = raw_value.strip()
    return value


class OpenRouter:
    def __init__(self, model: str) -> None:
        self._settings = MODELS[model]
        key = os.environ.get("OPENROUTER_API_KEY", "").strip() or _read_dotenv_key(
            "OPENROUTER_API_KEY"
        )
        if not key:
            raise ValueError(
                "Set OPENROUTER_API_KEY (in the environment or .env) to use OpenRouter"
            )
        self._headers = {"Authorization": f"Bearer {key}"}

    def synthesize(self, text: str, output: Path) -> None:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected nonempty text")
        output.parent.mkdir(parents=True, exist_ok=True)
        body = {**self._settings, "input": text, "response_format": "pcm"}
        for attempt in range(_RETRIES + 1):
            try:
                response = requests.post(
                    _URL,
                    headers=self._headers,
                    json=body,
                    timeout=_TIMEOUT_S,
                    allow_redirects=False,
                )
            except (
                requests.ConnectionError,
                requests.Timeout,
                requests.exceptions.ChunkedEncodingError,
            ):
                if attempt == _RETRIES:
                    raise RuntimeError("OpenRouter connection failed after retries") from None
            else:
                status = response.status_code
                if status == 200:
                    _write_wav(output, response)
                    return
                if _is_refusal(response):
                    raise RefusedError("Provider blocked the request through content moderation")
                if not _is_retryable(status) or attempt == _RETRIES:
                    raise RuntimeError(f"OpenRouter speech request failed (HTTP {status})")
            time.sleep(min(_MAX_BACKOFF_S, 2 ** (attempt + 1)))
