import json
import sys
from unittest.mock import Mock

import pytest

from longtail_tts import asr, benchmarks, evaluate
from longtail_tts.io_utils import sha256
from longtail_tts.resources import QWEN_XVECTORS, RESOURCES
from longtail_tts.scoring import score

SENTENCE = dict(
    id="b000-i01-s2",
    bin=0,
    text="山を登る。",
    target_start=0,
    target_end=1,
    surface="山",
    reading="やま",
    prefix_kana="",
    suffix_kana="おのぼる",
)


def _mock_synthesis(monkeypatch, tmp_path):
    def render(text, path):
        if text == "海":
            raise evaluate.openrouter.RefusedError()
        assert text == SENTENCE["text"]
        path.touch()

    def synthesize(directory, voice, pending, batch_size):
        assert directory == tmp_path
        for text, path in pending:
            render(text, path)

    client = Mock()
    client.return_value.synthesize.side_effect = render
    download = Mock(return_value=tmp_path)
    local = Mock(side_effect=synthesize)
    monkeypatch.setattr(evaluate.openrouter, "OpenRouter", client)
    monkeypatch.setattr(evaluate, "download_model", download)
    monkeypatch.setattr(evaluate, "synthesize", local)
    return client, download, local


def _mock_recognizers(monkeypatch):
    loaded = []

    def load(spec, device, chunked):
        loaded.append((spec, device, chunked))
        transcript = "ヤマオノボル" if spec == RESOURCES["asr"] else SENTENCE["text"]
        return lambda audio: [transcript] * len(audio)

    monkeypatch.setattr(asr, "load_recognizer", load)
    monkeypatch.setitem(sys.modules, "librosa", Mock(load=Mock(return_value=([0.0], 16000))))
    return loaded


@pytest.mark.parametrize("benchmark", ["speechfreq-yomi", "joyo", "jsut"])
@pytest.mark.parametrize(
    "model",
    [
        "longtail-tts",
        "qwen-1.7b",
        "qwen-0.6b",
        "gemini-flash",
        "gemini-lite",
        "fish-drama3",
        "eleven-v4-turbo",
    ],
)
def test_evaluate_and_resume(tmp_path, monkeypatch, benchmark, model):
    if benchmark == "speechfreq-yomi":
        row = dict(
            SENTENCE, item_id="b000-i01", targeted=True, stratum="regular", zipf_podcast_half_a=1.0
        )
    else:
        pron = "<ヤマ>オノボル" if benchmark == "joyo" else "ヤマオノボル"
        row = dict(id="a", text=SENTENCE["text"], pron=pron)
    hosted = model in evaluate.openrouter.MODELS
    rows = [row]
    if hosted:
        rows.append(dict(row, id="b", text="海"))
    load_data = Mock(return_value=rows)
    monkeypatch.setattr(benchmarks, "load_benchmark", load_data)
    client, download, local = _mock_synthesis(monkeypatch, tmp_path)
    loaded = _mock_recognizers(monkeypatch)

    out = tmp_path / "run"
    args = ["--benchmark", benchmark, "--output-dir", str(out)]
    if model != "longtail-tts":
        args += ["--model", model]
    evaluate.main(args)
    load_data.assert_called_once_with(benchmark)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["settings"]["model"] == model
    assert summary["sentences"] == len(rows)
    assert summary["missing"] == int(hosted)
    assert len((out / "scores.jsonl").read_text().splitlines()) == len(rows)

    # A second run should reuse both the audio and the transcripts.
    evaluate.main(args)
    assert json.loads((out / "summary.json").read_text()) == summary
    device = "cpu" if hosted else "cuda"
    if benchmark == "speechfreq-yomi":
        assert loaded == [(RESOURCES["asr"], device, False)]
        assert summary["accuracy"] == 1 / len(rows)
        assert len((out / "by_frequency.csv").read_text().splitlines()) == 2
    else:
        assert loaded == [(RESOURCES[k], device, True) for k in ("asr", "text_asr")]
        metrics = summary["metrics"]
        assert metrics["cer"] == metrics["sent_kana_cer"] == {"mean": 0.0, "scored": 1}
        assert ("target_accuracy" in metrics) == (benchmark == "joyo")

    if hosted:
        client.assert_called_once_with(model)
        assert client.return_value.synthesize.call_count == len(rows)
        assert (out / "wav/b.refused").is_file()
        download.assert_not_called()
        local.assert_not_called()
    else:
        client.assert_not_called()
        download.assert_called_once_with(model)
        local.assert_called_once()
    if model in QWEN_XVECTORS:
        assert "voice_clone_prompt" in local.call_args.args[1]
        voice = json.loads((out / "run.json").read_text())["voice"]
        assert "voice_clone_prompt" not in voice
        assert voice["x_vector_sha256"] == sha256(QWEN_XVECTORS[model])
        ref = tmp_path / "ref.wav"
        ref.touch()
        with pytest.raises(ValueError, match="Settings changed"):
            evaluate.main([*args, "--ref-audio", str(ref)])
    with pytest.raises(ValueError, match="Settings changed"):
        evaluate.main([*args, "--limit", "1"])


def test_speechfreq_downloads_contexts_and_item_labels(tmp_path, monkeypatch):
    data = tmp_path / "benchmark.jsonl"
    data.write_text(json.dumps(SENTENCE))
    items = tmp_path / "items.csv"
    items.write_text(
        "item_id,targeted,stratum,zipf_podcast_half_a\n"
        "b100-i01,0,proper,\n"
        "b000-i01,1,regular,-0.11182472\n"
    )
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(benchmarks, "snapshot_download", download)
    rows = benchmarks.load_benchmark()
    download.assert_called_once_with(
        "SakanaAI/speechfreq-yomi-bench",
        repo_type="dataset",
        allow_patterns=["benchmark.jsonl", "items.csv"],
    )
    assert rows[0]["item_id"] == "b000-i01"
    assert rows[0]["targeted"] is True
    results, summary, bins = score(rows, {SENTENCE["id"]: "ヤマオノボル"})
    assert results[0]["sent_cer"] == 0
    assert summary["subgroups"]["targeted"]["correct"] == 1
    assert bins[0]["zipf_median"] == pytest.approx(-0.11182472)

    data.write_text((json.dumps(SENTENCE) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate benchmark IDs"):
        benchmarks.load_benchmark()


def test_all_refused_inputs_skip_asr(tmp_path):
    (tmp_path / "a.refused").touch()
    transcript = tmp_path / "transcripts.jsonl"
    assert evaluate.transcribe([{"id": "a"}], tmp_path, transcript, "cpu") == {}
    assert transcript.read_text() == ""


def test_empty_report_has_undefined_accuracy(tmp_path):
    summary = evaluate.report([], {}, tmp_path, {})
    assert summary["sentences"] == 0 and summary["accuracy"] is None
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    assert (tmp_path / "by_frequency.csv").read_text().splitlines() == [
        "bin,zipf_median,sentences,correct,missing,accuracy"
    ]


def test_prepare_run_rejects_unrecognized_nonempty_dir(tmp_path):
    (tmp_path / "stray.txt").write_text("x")
    with pytest.raises(ValueError, match="Unrecognized output directory"):
        evaluate.prepare_run(tmp_path, {"model": "longtail-tts"})


def test_cli_rejects_invalid_arguments():
    with pytest.raises(SystemExit):
        evaluate.main(["--limit", "0"])
    with pytest.raises(SystemExit):
        evaluate.main(["--batch-size", "0"])
    with pytest.raises(SystemExit):
        evaluate.main(["--model", "gemini-flash", "--language", "Japanese"])
