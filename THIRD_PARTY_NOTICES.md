# Third-party notices

## Joyo Kanji Yomi Benchmark toolkit

The target alignment and CER metrics in `longtail_tts/kana_cer.py` are adapted from the
[Joyo Kanji Yomi Benchmark toolkit](https://github.com/sbintuitions/Joyo-Kanji-Yomi-Benchmark)
at commit `6a79976`, distributed under the following license.

```text
MIT License

Copyright (c) 2026 SB Intuitions

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Qwen3-TTS

LongTail-TTS is fine-tuned from
[Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base),
and the bundled `ref_audio` speaker x-vectors (`assets/ref_audio_xvector.safetensors` and
`assets/ref_audio_xvector_0.6b.safetensors`) are extracted using the speaker encoders of
`Qwen/Qwen3-TTS-12Hz-1.7B-Base` and
[Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base).
Qwen3-TTS is distributed under the
[Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## JVS corpus

The `ref_audio` speaker embeddings (both the built-in speaker in LongTail-TTS and the
bundled `assets/ref_audio_xvector*.safetensors` files) were created from a recording in the
[JVS corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus)
(Shinnosuke Takamichi et al.) with the author's permission. The JVS corpus audio data is
subject to its original non-commercial research and personal use terms.
