"""Benchmark definitions, downloads, and parsers."""

import csv
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import yaml
from huggingface_hub import cached_assets_path, hf_hub_download, snapshot_download

from .io_utils import write_bytes
from .resources import RESOURCES

_KATAKANA = {i: i + 0x60 for i in range(ord("ぁ"), ord("ゖ") + 1)}
_DOWNLOAD_TIMEOUT_S = 180


def speechfreq_items(data: bytes) -> dict[str, dict[str, Any]]:
    """Parse the item labels and frequency estimates."""
    items = {}
    for item in csv.DictReader(data.decode().splitlines()):
        freq = item["zipf_podcast_half_a"]
        items[item["item_id"]] = {
            "targeted": bool(int(item["targeted"])),
            "stratum": item["stratum"],
            "zipf_podcast_half_a": float(freq) if freq else None,
        }
    return items


def parse_speechfreq_rows(data: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in data.splitlines()]


def parse_joyo_rows(data: bytes) -> list[dict[str, Any]]:
    """The reading of the target kanji is marked with <> in `pron`."""
    rows = [json.loads(line) for line in data.splitlines()]
    return [
        {"id": r["key"], "text": r["normalized_text"], "pron": r["normalized_pron"]} for r in rows
    ]


def parse_jsut_rows(data: bytes) -> list[dict[str, Any]]:
    """Use level 2: the sentence as read by the speaker, with its verified pronunciation."""
    labels = yaml.load(data, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(labels, dict) or not labels:
        raise ValueError("Expected JSUT labels keyed by sentence ID")
    return [
        {
            "id": key,
            "text": label["text_level2"].strip(),
            # Kana-Whisper writes katakana and spells the particle を as オ.
            "pron": re.sub(r"\s", "", label["kana_level2"].translate(_KATAKANA)).replace(
                "ヲ", "オ"
            ),
        }
        for key, label in sorted(labels.items())
    ]


def _load_speechfreq(spec: dict[str, str]) -> list[dict[str, Any]]:
    """Fetch both files from one dataset snapshot and join by item ID."""
    folder = Path(
        snapshot_download(
            spec["repo_id"], repo_type="dataset", allow_patterns=["benchmark.jsonl", "items.csv"]
        )
    )
    rows = parse_speechfreq_rows((folder / "benchmark.jsonl").read_bytes())
    items = speechfreq_items((folder / "items.csv").read_bytes())
    for row in rows:
        item_id = row["id"].rsplit("-", 1)[0]
        row.update(item_id=item_id, **items[item_id])
    return rows


def _load_joyo(spec: dict[str, str]) -> list[dict[str, Any]]:
    path = hf_hub_download(spec["repo_id"], spec["filename"], repo_type="dataset")
    return parse_joyo_rows(Path(path).read_bytes())


def _load_jsut(spec: dict[str, str]) -> list[dict[str, Any]]:
    """Fetch the jsut-label transcripts, which are not hosted on the Hugging Face Hub."""
    folder = cached_assets_path("longtail_tts", namespace="jsut-label")
    path = folder / Path(spec["filename"]).name
    if path.is_file():
        return parse_jsut_rows(path.read_bytes())

    url = f"https://raw.githubusercontent.com/{spec['repo_id']}/HEAD/{spec['filename']}"
    response = requests.get(url, timeout=_DOWNLOAD_TIMEOUT_S)
    response.raise_for_status()
    rows = parse_jsut_rows(response.content)
    write_bytes(path, response.content)
    return rows


@dataclass(frozen=True)
class BenchmarkSpec:
    """The Joyo and JSUT protocol uses chunked kana and text ASR for CER."""

    resource_key: str
    load: Callable[[dict[str, str]], list[dict[str, Any]]]
    use_kana_cer: bool

    @property
    def resource(self) -> dict[str, str]:
        return RESOURCES[self.resource_key]


BENCHMARKS: dict[str, BenchmarkSpec] = {
    "speechfreq-yomi": BenchmarkSpec("benchmark", _load_speechfreq, use_kana_cer=False),
    "joyo": BenchmarkSpec("joyo", _load_joyo, use_kana_cer=True),
    "jsut": BenchmarkSpec("jsut", _load_jsut, use_kana_cer=True),
}


def load_benchmark(name: str = "speechfreq-yomi") -> list[dict[str, Any]]:
    """Load benchmark rows and check that sentence IDs are unique."""
    spec = BENCHMARKS[name]
    rows = spec.load(spec.resource)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate benchmark IDs")
    return rows
