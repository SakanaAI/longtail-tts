"""Model, ASR, benchmark, and asset locations."""

from pathlib import Path

from huggingface_hub import snapshot_download

RESOURCES: dict[str, dict[str, str]] = {
    "model": {"repo_id": "SakanaAI/longtail-tts", "speaker": "ref_audio"},
    "benchmark": {"repo_id": "SakanaAI/speechfreq-yomi-bench"},
    "asr": {"repo_id": "sbintuitions/kana-whisper"},
    "qwen-1.7b": {"repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"},
    "qwen-0.6b": {"repo_id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base"},
    "text_asr": {"repo_id": "openai/whisper-large-v3-turbo"},
    "joyo": {
        "repo_id": "sbintuitions/joyo-kanji-yomi-benchmark",
        "filename": "common_kanji_source.jsonl",
    },
    "jsut": {
        "repo_id": "sarulab-speech/jsut-label",
        "filename": "text_kana/basic5000.yaml",
    },
}
LOCAL_MODELS: dict[str, dict[str, str]] = {
    "longtail-tts": RESOURCES["model"],
    **{key: value for key, value in RESOURCES.items() if key.startswith("qwen-")},
}
ASSETS = Path(__file__).resolve().parents[1] / "assets"
QWEN_XVECTORS: dict[str, Path] = {
    "qwen-1.7b": ASSETS / "ref_audio_xvector.safetensors",
    "qwen-0.6b": ASSETS / "ref_audio_xvector_0.6b.safetensors",
}


def download_model(model: str) -> Path:
    """Download the TTS checkpoint and return its local directory."""
    return Path(snapshot_download(LOCAL_MODELS[model]["repo_id"]))
