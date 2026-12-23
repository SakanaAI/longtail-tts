"""Tests for atomic file writes and checksums."""

import hashlib
import json

import pytest

from longtail_tts.io_utils import atomic_path, sha256, write_bytes, write_json, write_jsonl


def test_atomic_path_preserves_target_and_cleans_up_on_error(tmp_path):
    target = tmp_path / "data.txt"
    target.write_text("original", encoding="utf-8")
    with pytest.raises(RuntimeError, match="boom"):
        with atomic_path(target) as tmp:
            tmp.write_text("partial", encoding="utf-8")
            raise RuntimeError("boom")
    assert target.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [target]


def test_write_helpers_and_sha256(tmp_path):
    raw = tmp_path / "raw.bin"
    write_bytes(raw, b"hello")
    assert sha256(raw) == hashlib.sha256(b"hello").hexdigest()

    json_file = tmp_path / "nested" / "obj.json"
    write_json(json_file, {"a": 1, "b": "日本語"})
    assert json.loads(json_file.read_text(encoding="utf-8")) == {"a": 1, "b": "日本語"}

    jsonl_file = tmp_path / "rows.jsonl"
    write_jsonl(jsonl_file, [{"id": "1"}, {"id": "2"}])
    lines = jsonl_file.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [{"id": "1"}, {"id": "2"}]


def test_invalid_jsonl_preserves_previous_results(tmp_path):
    path = tmp_path / "scores.jsonl"
    write_jsonl(path, [{"score": 1}])
    with pytest.raises(ValueError):
        write_jsonl(path, [{"score": 0}, {"score": float("nan")}])
    assert json.loads(path.read_text()) == {"score": 1}
    assert list(tmp_path.iterdir()) == [path]
