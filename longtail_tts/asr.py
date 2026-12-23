"""Whisper-based ASR transcription and verified transcript cache handling."""

import hashlib
import io
import json
from collections.abc import Callable
from itertools import batched
from pathlib import Path
from typing import Any

from .io_utils import sha256, wav_path
from .resources import RESOURCES

ASR_BATCH_SIZE = 16
ASR_SAMPLE_RATE = 16000


def read_transcripts(path: Path, wav: Path, field: str = "kana") -> dict[str, str]:
    """Load cached transcripts and verify each entry against its source WAV."""
    transcripts: dict[str, str] = {}
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {number}: {exc.msg}") from exc
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or not isinstance(item.get(field), str)
            ):
                raise ValueError(f"Expected string id and {field} in {path} at line {number}")
            key = item["id"]
            if key in transcripts:
                raise ValueError(f"Duplicate transcript for {key} in {path} at line {number}")
            audio = wav_path(wav, key)
            if not audio.is_file() or item.get("wav_sha256") != sha256(audio):
                raise ValueError(f"Audio changed for {key}. Choose a fresh --output-dir.")
            transcripts[key] = item[field]
    return transcripts


def load_recognizer(
    spec: dict[str, Any], device: str, chunked: bool
) -> Callable[[list[Any]], list[str]]:
    """Return a function that transcribes a batch of 16 kHz mono recordings."""
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(spec["repo_id"])
    model = (
        AutoModelForSpeechSeq2Seq.from_pretrained(
            spec["repo_id"], dtype=dtype, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    if chunked:
        # Same settings as the Joyo toolkit. Audio beyond 30 s is transcribed too, so
        # repetitions and other runaway speech count as errors.
        recognize = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            dtype=dtype,
            device=device,
            batch_size=ASR_BATCH_SIZE,
            chunk_length_s=30.0,
            generate_kwargs={"language": "ja", "task": "transcribe"},
        )
        return lambda audio: [result["text"] for result in recognize(audio)]

    def recognize_window(audio: list[Any]) -> list[str]:
        features = processor.feature_extractor(
            audio, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt"
        )
        with torch.inference_mode():
            tokens = model.generate(
                input_features=features.input_features.to(device, dtype),
                language="ja",
                task="transcribe",
                max_new_tokens=440,
            )
        return processor.batch_decode(tokens, skip_special_tokens=True)

    return recognize_window


def transcribe(
    rows: list[dict[str, Any]],
    wav: Path,
    output: Path,
    device: str,
    asr: str = "asr",
    field: str = "kana",
    chunked: bool = False,
) -> dict[str, str]:
    """Run Whisper on available WAVs, retaining completed batches for resumption."""
    transcripts = read_transcripts(output, wav, field) if output.exists() else {}
    paths = {row["id"]: wav_path(wav, row["id"]) for row in rows}
    available = {key for key, path in paths.items() if path.is_file()}
    if not transcripts.keys() <= available:
        raise ValueError("Cached transcripts do not match available audio")
    if not available:
        if all(path.with_suffix(".refused").is_file() for path in paths.values()):
            output.touch()
            return {}
        raise ValueError(f"No matching WAVs in {wav}")
    pending = sorted(available - transcripts.keys())
    if not pending:
        return transcripts

    import librosa

    recognize = load_recognizer(RESOURCES[asr], device, chunked)
    with output.open("a+b") as file:
        # A valid last JSONL record may lack its trailing newline.
        if file.tell():
            file.seek(-1, io.SEEK_END)
            if file.read(1) != b"\n":
                file.write(b"\n")
        for keys in batched(pending, ASR_BATCH_SIZE):
            audio, digests = [], {}
            for key in keys:
                # Hash the same bytes we decode, even if a WAV changes during recognition.
                data = paths[key].read_bytes()
                digests[key] = hashlib.sha256(data).hexdigest()
                audio.append(librosa.load(io.BytesIO(data), sr=ASR_SAMPLE_RATE, mono=True)[0])
            batch = dict(zip(keys, recognize(audio), strict=True))
            for key, text in batch.items():
                record = {"id": key, field: text, "wav_sha256": digests[key]}
                file.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
            file.flush()
            transcripts.update(batch)
    return transcripts
