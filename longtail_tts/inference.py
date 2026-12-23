"""Generate speech with the registered LongTail voice or a Qwen3-TTS Base model."""

import argparse
import json
import os
from collections.abc import Callable, Iterable
from itertools import batched
from pathlib import Path
from typing import Any

from .io_utils import atomic_path, sha256
from .resources import LOCAL_MODELS, QWEN_XVECTORS, RESOURCES, download_model

REF_AUDIO_HELP = "Optional reference WAV for Qwen Base. Defaults to the bundled speaker x-vector."
SAMPLING = dict(seed=42, temperature=0.9, top_k=50, top_p=1.0, repetition_penalty=1.05)
MAX_NEW_TOKENS = 2048
OUTPUT_SAMPLE_RATE = 24000


def voice_options(
    model: str, language: str | None = None, ref_audio: Path | None = None
) -> dict[str, Any]:
    """Use the demo voice by default, with an optional WAV override for Qwen Base."""
    if model == "longtail-tts":
        if ref_audio is not None:
            raise ValueError("LongTail-TTS uses its registered speaker. Omit --ref-audio.")
        return {
            "task_type": "CustomVoice",
            "speaker": RESOURCES["model"]["speaker"],
            "language": language or "Auto",
            "instruct": "",
        }
    voice: dict[str, Any] = {
        "task_type": "Base",
        "language": language or "Japanese",
        "x_vector_only_mode": True,
    }
    if ref_audio is not None:
        if not ref_audio.is_file():
            raise ValueError("--ref-audio must point to a reference WAV.")
        return {**voice, "ref_audio": str(ref_audio.resolve())}

    import torch
    from safetensors.torch import load_file

    vector = load_file(QWEN_XVECTORS[model])[RESOURCES["model"]["speaker"]]
    if vector.ndim != 1 or not torch.isfinite(vector).all():
        raise ValueError(f"Invalid speaker x-vector for {model}")
    # A flat float list survives vLLM-Omni's worker serialization inside voice_clone_prompt.
    return {**voice, "voice_clone_prompt": {"ref_spk_embedding": vector.tolist()}}


def voice_manifest(model: str, voice: dict[str, Any]) -> dict[str, Any]:
    """Return a compact, content-addressed copy of `voice` suitable for run.json."""
    manifest = dict(voice)
    if "ref_audio" in manifest:
        manifest["ref_sha256"] = sha256(Path(manifest.pop("ref_audio")))
    elif "voice_clone_prompt" in manifest:
        manifest.pop("voice_clone_prompt")
        manifest["x_vector_sha256"] = sha256(QWEN_XVECTORS[model])
    return manifest


def make_prompt(
    text: str,
    voice: dict[str, Any],
    talker: dict[str, Any],
    tokenize: Callable[[str], list[int]],
    estimate_length: Callable[..., int],
) -> dict[str, Any]:
    """vLLM substitutes audio/text embeddings for this exact number of placeholders."""
    fields = {**voice, "text": text, "non_streaming_mode": True, "max_new_tokens": MAX_NEW_TOKENS}
    info = {key: [value] for key, value in fields.items()}
    length = estimate_length(
        additional_information=info,
        task_type=voice["task_type"],
        tokenize_prompt=tokenize,
        codec_language_id=talker["codec_language_id"],
        spk_is_dialect=talker["spk_is_dialect"],
    )
    return {"prompt_token_ids": [0] * length, "additional_information": info}


def save_audio(output: dict[str, Any], path: Path) -> None:
    """Validate synthesized 24 kHz mono audio and atomically save as 16-bit PCM WAV."""
    import numpy as np
    import soundfile as sf
    import torch

    samples, rate = output["audio"], output["sr"]
    rates = rate if isinstance(rate, list) else [rate]
    if not rates or any(
        (torch.is_tensor(sr) and sr.numel() != 1) or sr != OUTPUT_SAMPLE_RATE for sr in rates
    ):
        raise ValueError(f"Invalid audio sample rate for {path.name}")

    # Omni may add singleton batch and channel dimensions before the time axis.
    chunks = samples if isinstance(samples, list) else [samples]
    if not chunks or any(
        not torch.is_tensor(chunk) or chunk.ndim == 0 or chunk.shape[:-1] not in ((), (1,), (1, 1))
        for chunk in chunks
    ):
        raise ValueError(f"Invalid audio shape for {path.name}")
    audio = torch.cat([chunk.reshape(-1) for chunk in chunks]).float().cpu().numpy()
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio for {path.name}")
    with atomic_path(path, suffix=".tmp.wav") as tmp:
        sf.write(tmp, audio, OUTPUT_SAMPLE_RATE, format="WAV", subtype="PCM_16")


def _validate_checkpoint(config: dict[str, Any], voice: dict[str, Any]) -> dict[str, Any]:
    """Verify checkpoint compatibility with the requested voice configuration."""
    talker = config["talker_config"]
    custom = voice["task_type"] == "CustomVoice"
    expected_type = "custom_voice" if custom else "base"
    if config["tts_model_type"] != expected_type:
        raise ValueError("Checkpoint does not match the requested TTS task")
    if custom and voice["speaker"] not in talker["spk_id"]:
        raise ValueError(f"Unregistered speaker: {voice['speaker']}")
    if "voice_clone_prompt" in voice:
        size = len(voice["voice_clone_prompt"]["ref_spk_embedding"])
        if size != talker["hidden_size"]:
            raise ValueError(f"Expected a {talker['hidden_size']}-element x-vector, got {size}")
    return talker


def synthesize(
    directory: Path,
    voice: dict[str, Any],
    prompts: Iterable[tuple[str, Path]],
    batch_size: int = 1,
) -> None:
    """Load one local checkpoint for all text/output pairs. Requires the local extra."""
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from transformers import AutoTokenizer
    from vllm_omni import Omni
    from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import (
        Qwen3TTSTalkerForConditionalGeneration as Talker,
    )

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    talker = _validate_checkpoint(config, voice)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, padding_side="left")

    def tokenize(text: str) -> list[int]:
        return tokenizer(text, padding=False)["input_ids"]

    engine = Omni(model=str(directory), log_stats=False, stage_init_timeout=360)
    try:
        params = engine.resolve_sampling_params_list(None)
        params[0].max_tokens = MAX_NEW_TOKENS
        for key, value in SAMPLING.items():
            setattr(params[0], key, value)
        done = 0
        for batch in batched(prompts, batch_size):
            requests = [
                make_prompt(
                    text,
                    voice,
                    talker,
                    tokenize,
                    Talker.estimate_prompt_len_from_additional_information,
                )
                for text, _ in batch
            ]
            pending = set(range(len(batch)))
            for result in engine.generate(requests, sampling_params_list=params, use_tqdm=False):
                # Omni 0.18 prefixes each request ID with its input index. Results may reorder.
                index = int(result.request_id.split("_", 1)[0])
                pending.remove(index)
                save_audio(result.request_output.outputs[0].multimodal_output, batch[index][1])
            if pending:
                raise RuntimeError(f"No output for batch indices {sorted(pending)}")
            done += len(batch)
            if done == len(batch) or done % 100 < len(batch):
                print(f"Synthesized {done} sentences", flush=True)
    finally:
        engine.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=LOCAL_MODELS, default="longtail-tts")
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, default=Path("sample.wav"))
    parser.add_argument("--ref-audio", type=Path, help=REF_AUDIO_HELP)
    parser.add_argument("--language", choices=["Auto", "Japanese"])
    args = parser.parse_args(argv)
    voice = voice_options(args.model, args.language, args.ref_audio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    synthesize(download_model(args.model), voice, [(args.text, args.output)])


if __name__ == "__main__":
    main()
