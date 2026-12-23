# LongTail-TTS

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-LongTail--TTS-yellow)](https://huggingface.co/SakanaAI/longtail-tts)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-SpeechFreq--Yomi-yellow)](https://huggingface.co/datasets/SakanaAI/speechfreq-yomi-bench)
[![arXiv](https://img.shields.io/badge/arXiv-2611.37197-b31b1b?logo=arxiv)](https://arxiv.org/abs/2611.37197)
[![Official Blog](https://img.shields.io/badge/Official%20Blog-Sakana%20AI-blue)](https://pub.sakana.ai/j-tts/)

**LongTail-TTS** is a Japanese text-to-speech model that reads kanji words common in
writing but rarely spoken, such as 時鳥 (*hototogisu*) and 山茶花 (*sazanka*). This
repository runs the model and benchmarks TTS reading accuracy. See
[our paper](https://arxiv.org/abs/2611.37197) for details.

## Highlights

- **Accurate on rare words:** 92% sentence accuracy on words absent from podcast
  transcripts, vs. 77% for the best other plain-text system tested and 50% with real
  speech alone.
- **Plain-text input:** No ruby or reading hints required at inference.
- **Targeted training data:** Trained with the HardToRead (HTR) Dataset (139k hours of
  verified synthetic speech across 126k word–reading pairs).

<p align="center">
  <a href="assets/accuracy_by_frequency.png"><img src="assets/accuracy_by_frequency.png" width="640" alt="Sentence accuracy on SpeechFreq-Yomi by podcast frequency group. Real data + HTR Dataset (Ours) reaches 92% on absent words, against 77% for Gemini 3.8 Flash TTS, 50% for real data only and 42% for the base model."></a>
</p>

Sentence accuracy by target-word frequency in podcast transcripts (95% CIs).

## How it works

<p align="center">
  <a href="assets/pipeline.png"><img src="assets/pipeline.png" alt="Three steps: train a ruby-guided teacher on real data, synthesize and verify the HTR Dataset with the teacher, then fine-tune a plain-text student on both datasets."></a>
</p>

1. **Teacher training:** Infer readings from real speech, annotate them as ruby, and train
   a ruby-guided teacher.
2. **Targeted synthesis:** Synthesize rare-word sentences with the teacher and filter by a
   pronunciation check to build the HTR Dataset.
3. **Plain-text training:** Fine-tune a plain-text student
   ([Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 1.7B) on real speech plus the HTR
   Dataset without ruby.

## Quick start

Requires Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU for local
synthesis (tested on H200, CUDA 12.9).

```bash
uv sync --frozen --extra local   # omit --extra local if you only use OpenRouter
source .venv/bin/activate

python -m longtail_tts.inference --text '大人気ない二人が、大人気の菓子を奪い合う。' --output sample.wav
python -m longtail_tts.inference --text '四面楚歌の武将は、甲冑のまま獣道を抜け、蹄の轟きを背に聞いた。' --output date.wav
python -m longtail_tts.evaluate --limit 10 --output-dir results/smoke
```

Models and benchmarks download automatically on first use. See
[Hugging Face](https://huggingface.co/SakanaAI/longtail-tts/blob/main/LICENSE) for the
LongTail-TTS model license.

Local inference and evaluation use the demo voice by default.
LongTail-TTS uses its built-in `ref_audio` speaker. Qwen3-TTS 1.7B
loads the [same x-vector](assets/ref_audio_xvector.safetensors) (2,048 dimensions).
Qwen3-TTS 0.6B uses a
[1,024-dimensional x-vector](assets/ref_audio_xvector_0.6b.safetensors) extracted from the
same recording with its own speaker encoder. For either Qwen Base model, pass
`--ref-audio reference.wav` to use a different voice.

## Evaluation

Choose any combination of the seven models and three benchmarks below. The default
command runs LongTail-TTS on SpeechFreq-Yomi.

| Model | `--model` | Synthesis |
| --- | --- | --- |
| LongTail-TTS | `longtail-tts` (default) | Local GPU |
| Qwen3-TTS Base | `qwen-1.7b`, `qwen-0.6b` | Local GPU |
| OpenRouter | `gemini-flash`, `gemini-lite`, `fish-drama3`, `eleven-v4-turbo` | Paid API |

| Benchmark (`--benchmark`) | Sentences | Primary metrics (`summary.json`) |
| --- | ---: | --- |
| `speechfreq-yomi` ([SpeechFreq-Yomi](https://huggingface.co/datasets/SakanaAI/speechfreq-yomi-bench), default) | 15,150 (5,050 items) | Target exact-match accuracy (overall, by bin, `targeted`), Spearman's ρ |
| `joyo` ([Joyo Kanji Yomi](https://github.com/sbintuitions/Joyo-Kanji-Yomi-Benchmark)) | 13,095 | `target_accuracy`, `kana_cer`, `kana_cer_capped`, `exact_match`, `sent_kana_cer`, `cer` |
| `jsut` ([JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut) basic5000 via [jsut-label](https://github.com/sarulab-speech/jsut-label)) | 5,000 | `sent_kana_cer`, `cer` |

### Run an evaluation

```bash
# LongTail-TTS on all 15,150 SpeechFreq-Yomi sentences
python -m longtail_tts.evaluate

# Qwen3-TTS Base on Joyo and JSUT
python -m longtail_tts.evaluate --model qwen-1.7b --benchmark joyo --batch-size 1
python -m longtail_tts.evaluate --model qwen-0.6b --benchmark jsut --batch-size 1
```

**OpenRouter sends benchmark text to the provider and incurs API charges.**
Export `OPENROUTER_API_KEY` or set it in `.env` (see [.env.example](.env.example)).
Start with a small run in its own output directory. ASR runs locally on the CPU by
default for OpenRouter and on the GPU for local models.

```bash
python -m longtail_tts.evaluate --model gemini-flash --benchmark jsut --limit 3 --output-dir results/gemini-smoke
```

### Outputs and resuming

Results are written to `results/<model>/` (or `results/<benchmark>/<model>/`) with
`run.json`, `wav/`, `transcripts.jsonl`, `scores.jsonl`, `summary.json`, and
`by_frequency.csv` (SpeechFreq-Yomi) or `text_transcripts.jsonl` (Joyo/JSUT). Re-run the
same command to reuse completed audio and transcripts. Choose a new `--output-dir`
when changing settings, including `--limit`, or after a model or benchmark changes
upstream.

For LongTail-TTS on SpeechFreq-Yomi, compare `accuracy` and
`subgroups.<group>.accuracy` in `results/longtail-tts/summary.json` with the release
run (96.6% overall, 91.6% targeted, 92.0% absent and 92.1% rarest). Sampling and
hardware can affect the results.

### Scoring

- **ASR** resamples audio to 16 kHz mono and transcribes it with
  [Kana-Whisper](https://huggingface.co/sbintuitions/kana-whisper) (plus Whisper
  `large-v3-turbo` for `cer` on Joyo/JSUT). Override the device with
  `--asr-device cpu|cuda`.
- **SpeechFreq-Yomi** uses only `text` for synthesis. The dataset provides
  `prefix_kana` and `suffix_kana` precomputed with Sudachi in `benchmark.jsonl`.
  The scorer inserts `reading` between them, normalizes kana, aligns by edit
  distance and checks the target span for an exact match.
  No local Sudachi installation is needed. Missing outputs count as errors.
  The evaluator downloads `benchmark.jsonl` and `items.csv` together and joins
  subgroup labels and Zipf frequencies by item ID. Bins 0–99 run from rare to
  frequent and bin 100 is for absent words.
- **Joyo and JSUT** use the Joyo toolkit's error metrics. For Joyo,
  `target_accuracy` counts missing or dropped targets as errors, while `exact_match`
  averages only scored targets.

## Tests

Run `python -m pytest -q` for offline tests (set `LONGTAIL_TEST_MODEL` to also verify the
downloaded checkpoint against the standalone x-vector).

## License

The [MIT License](LICENSE) covers the code. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party notices.

For the model weights, `ref_audio` speaker, bundled x-vectors, derivative models and
generated audio, see the
[Sakana AI LongTail-TTS Non-Commercial License on Hugging Face](https://huggingface.co/SakanaAI/longtail-tts/blob/main/LICENSE).

The [SpeechFreq-Yomi Evaluation License](https://huggingface.co/datasets/SakanaAI/speechfreq-yomi-bench/blob/main/LICENSE)
covers the benchmark's original materials. Third-party texts retain their
[upstream licenses](https://huggingface.co/datasets/SakanaAI/speechfreq-yomi-bench/blob/main/NOTICE.md).

## Acknowledgments

We thank the creators of the
[JVS corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus)
for making the recordings available; with the author's permission, we used a JVS recording
to create the `ref_audio` x-vectors. We also thank the Qwen team for
[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
([Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)).

## Citation

If you use LongTail-TTS or SpeechFreq-Yomi, please cite
[our paper](https://arxiv.org/abs/2611.37197).

```bibtex
@misc{asano2026quantifying,
  title         = {Quantifying and Bridging the Spoken--Written Vocabulary Gap in {Japanese} {TTS} with Large-Scale Ruby-Guided Speech Synthesis},
  author        = {Hikaru Asano and Yotaro Kubo and So Kuroki},
  year          = {2026},
  eprint        = {2611.37197},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.37197}
}
```
