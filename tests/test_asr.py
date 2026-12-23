"""Transcript cache validation and resumption without loading an ASR model."""

import json
import sys
from unittest.mock import Mock

import pytest

from longtail_tts import asr
from longtail_tts.io_utils import sha256


def test_resume_checks_audio_contents(tmp_path, monkeypatch):
    wav = tmp_path / "wav"
    wav.mkdir()
    source = wav / "a.wav"
    source.write_bytes(b"first")
    output = tmp_path / "transcripts.jsonl"
    rows = [{"id": "a"}]
    recognize = Mock(return_value=["ヤマ"])
    monkeypatch.setattr(asr, "load_recognizer", Mock(return_value=recognize))
    monkeypatch.setitem(sys.modules, "librosa", Mock(load=Mock(return_value=([0.0], 16000))))

    for _ in range(2):
        assert asr.transcribe(rows, wav, output, "cpu") == {"a": "ヤマ"}
    recognize.assert_called_once()
    cached = output.read_bytes()
    source.write_bytes(b"second")
    with pytest.raises(ValueError, match="Audio changed"):
        asr.transcribe(rows, wav, output, "cpu")
    assert output.read_bytes() == cached


def test_resume_appends_to_last_record_and_hashes_decoded_bytes(tmp_path, monkeypatch):
    first = tmp_path / "a.wav"
    first.write_bytes(b"first")
    second = tmp_path / "b.wav"
    second.write_bytes(b"second")
    original_digest = sha256(second)
    output = tmp_path / "transcripts.jsonl"
    output.write_text(json.dumps({"id": "a", "kana": "ヤマ", "wav_sha256": sha256(first)}))
    rows = [{"id": "a"}, {"id": "b"}]

    def recognize(audio):
        assert len(audio) == 1
        second.write_bytes(b"replacement")
        return ["ウミ"]

    monkeypatch.setattr(asr, "load_recognizer", Mock(return_value=recognize))
    monkeypatch.setitem(sys.modules, "librosa", Mock(load=Mock(return_value=([0.0], 16000))))
    assert asr.transcribe(rows, tmp_path, output, "cpu") == {"a": "ヤマ", "b": "ウミ"}
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert records == [
        {"id": "a", "kana": "ヤマ", "wav_sha256": sha256(first)},
        {"id": "b", "kana": "ウミ", "wav_sha256": original_digest},
    ]
    with pytest.raises(ValueError, match="Audio changed for b"):
        asr.transcribe(rows, tmp_path, output, "cpu")


@pytest.mark.parametrize("key", ["../escape", "nested/../escape", "./escape", "/escape"])
def test_reject_path_components_before_loading_or_resuming(tmp_path, key):
    wav = tmp_path / "wav"
    wav.mkdir()
    outside = tmp_path / "escape.wav"
    outside.write_bytes(b"secret")
    output = tmp_path / "transcripts.jsonl"
    with pytest.raises(ValueError, match="Invalid audio ID"):
        asr.transcribe([{"id": key}], wav, output, "cpu")

    record = {"id": key, "kana": "ヤマ", "wav_sha256": sha256(outside)}
    output.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="Invalid audio ID"):
        asr.read_transcripts(output, wav)


@pytest.fixture
def valid_record(tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"first")
    return json.dumps({"id": "a", "kana": "ヤマ", "wav_sha256": sha256(audio)}) + "\n"


def test_transcript_requires_audio_digest(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"first")
    path = tmp_path / "transcripts.jsonl"
    path.write_text('{"id":"a","kana":"ヤマ"}\n')
    with pytest.raises(ValueError, match="Audio changed for a"):
        asr.read_transcripts(path, tmp_path)


def test_duplicate_transcripts_rejected(tmp_path, valid_record):
    path = tmp_path / "transcripts.jsonl"
    path.write_text(valid_record * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        asr.read_transcripts(path, tmp_path)


@pytest.mark.parametrize("invalid", [None, {"id": "b"}, {"id": "b", "kana": 42}])
def test_invalid_transcript_identifies_line(tmp_path, valid_record, invalid):
    path = tmp_path / "transcripts.jsonl"
    path.write_text(valid_record + json.dumps(invalid))
    with pytest.raises(ValueError, match="transcripts.jsonl at line 2"):
        asr.read_transcripts(path, tmp_path)


def test_malformed_json_identifies_line(tmp_path, valid_record):
    path = tmp_path / "transcripts.jsonl"
    path.write_text(valid_record + '{"id":')
    with pytest.raises(ValueError, match="Invalid JSON in .*transcripts.jsonl at line 2"):
        asr.read_transcripts(path, tmp_path)
