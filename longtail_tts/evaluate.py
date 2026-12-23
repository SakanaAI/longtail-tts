"""Evaluate Japanese pronunciation on SpeechFreq-Yomi, Joyo Kanji Yomi or JSUT."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from . import benchmarks, kana_cer, openrouter
from .asr import transcribe
from .inference import (
    MAX_NEW_TOKENS,
    REF_AUDIO_HELP,
    SAMPLING,
    synthesize,
    voice_manifest,
    voice_options,
)
from .io_utils import atomic_path, wav_path, write_json, write_jsonl
from .resources import LOCAL_MODELS, RESOURCES, download_model
from .scoring import score

BY_FREQUENCY_FIELDS = ("bin", "zipf_median", "sentences", "correct", "missing", "accuracy")


def prepare_run(out: Path, settings: dict[str, Any]) -> None:
    """Reusing generated speech with different model or speaker settings spoils comparisons."""
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError("Settings changed. Choose a fresh --output-dir.")
    elif any(out.iterdir()):
        raise ValueError("Unrecognized output directory. Choose an empty --output-dir.")
    else:
        write_json(manifest, settings)


def render(
    rows: list[dict[str, Any]],
    out: Path,
    model: str,
    voice: dict[str, Any] | None,
    batch_size: int,
) -> None:
    """Synthesize any missing WAV files into `out / 'wav'`."""
    wav = out / "wav"
    wav.mkdir(exist_ok=True)
    is_openrouter = model in openrouter.MODELS
    pending = []
    for row in rows:
        path = wav_path(wav, row["id"])
        if path.is_file() or (is_openrouter and path.with_suffix(".refused").is_file()):
            continue
        pending.append((row["text"], path))
    if not pending:
        return
    if model in LOCAL_MODELS:
        assert voice is not None
        synthesize(download_model(model), voice, pending, batch_size)
        return
    client = openrouter.OpenRouter(model)
    print(f"Sending {len(pending)} texts to OpenRouter. API charges apply.", flush=True)
    for text, path in pending:
        try:
            client.synthesize(text, path)
        except openrouter.RefusedError:
            path.with_suffix(".refused").touch()
            print(f"Provider refused {path.stem}. Counting as missing.", flush=True)


def report(
    rows: list[dict[str, Any]],
    transcripts: dict[str, str],
    out: Path,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Write SpeechFreq-Yomi per-sentence scores, frequency bins CSV, and summary JSON."""
    results, summary, bins = score(rows, transcripts)
    write_jsonl(out / "scores.jsonl", results)
    with atomic_path(out / "by_frequency.csv") as tmp:
        with tmp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=BY_FREQUENCY_FIELDS)
            writer.writeheader()
            writer.writerows(bins)
    summary["settings"] = settings
    write_json(out / "summary.json", summary)
    accuracy = f"{summary['accuracy']:.2%}" if summary["accuracy"] is not None else "N/A"
    print(
        f"{summary['correct']}/{summary['sentences']} correct ({accuracy}), "
        f"{summary['missing']} missing. Results in {out}"
    )
    return summary


def report_cer(
    rows: list[dict[str, Any]],
    kana: dict[str, str],
    texts: dict[str, str],
    out: Path,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Write Joyo/JSUT per-sentence CER scores and summary JSON."""
    results, summary = kana_cer.score(rows, kana, texts)
    write_jsonl(out / "scores.jsonl", results)
    summary["settings"] = settings
    write_json(out / "summary.json", summary)
    for name, metric in summary["metrics"].items():
        if metric["scored"]:
            print(f"{name}: {metric['mean']:.2%} ({metric['scored']} sentences)")
    print(f"{summary['missing']} of {summary['sentences']} missing. Results in {out}")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=benchmarks.BENCHMARKS, default="speechfreq-yomi")
    parser.add_argument(
        "--model", choices=[*LOCAL_MODELS, *openrouter.MODELS], default="longtail-tts"
    )
    parser.add_argument("--limit", type=int, help="Evaluate the first N sentences")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=8, help="Local synthesis batch size")
    parser.add_argument("--language", choices=["Auto", "Japanese"])
    parser.add_argument("--ref-audio", type=Path, help=REF_AUDIO_HELP)
    parser.add_argument("--asr-device", choices=["cpu", "cuda"])
    args = parser.parse_args(argv)
    if (args.limit is not None and args.limit < 1) or args.batch_size < 1:
        parser.error("--limit and --batch-size must be positive")

    model = args.model
    local = model in LOCAL_MODELS
    if (args.language or args.ref_audio) and not local:
        parser.error("--language and --ref-audio require local synthesis")

    spec = benchmarks.BENCHMARKS[args.benchmark]
    subdir = "" if args.benchmark == "speechfreq-yomi" else args.benchmark
    out = args.output_dir or Path("results") / subdir / model
    device = args.asr_device or ("cuda" if local else "cpu")
    settings = {
        "benchmark": spec.resource,
        "model": model,
        "limit": args.limit,
        "asr": {**RESOURCES["asr"], "device": device},
    }
    if spec.use_kana_cer:
        settings["text_asr"] = {**RESOURCES["text_asr"], "device": device}

    voice = None
    if local:
        voice = voice_options(model, args.language, args.ref_audio)
        settings.update(
            checkpoint=LOCAL_MODELS[model],
            voice=voice_manifest(model, voice),
            sampling=SAMPLING,
            max_new_tokens=MAX_NEW_TOKENS,
            batch_size=args.batch_size,
        )
    else:
        settings["api"] = openrouter.MODELS[model]

    rows = benchmarks.load_benchmark(args.benchmark)[: args.limit]
    prepare_run(out, settings)
    render(rows, out, model, voice, args.batch_size)
    wav = out / "wav"
    kana = transcribe(rows, wav, out / "transcripts.jsonl", device, chunked=spec.use_kana_cer)
    if spec.use_kana_cer:
        texts = transcribe(
            rows,
            wav,
            out / "text_transcripts.jsonl",
            device,
            asr="text_asr",
            field="text",
            chunked=True,
        )
        report_cer(rows, kana, texts, out, settings)
    else:
        report(rows, kana, out, settings)


if __name__ == "__main__":
    main()
