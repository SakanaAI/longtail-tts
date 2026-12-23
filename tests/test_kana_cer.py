"""Kana-CER on Joyo Kanji Yomi and JSUT. Expected spans come from the official toolkit."""

import json
from unittest.mock import Mock

import pytest

from longtail_tts import benchmarks, kana_cer
from longtail_tts.resources import RESOURCES

JOYO = {
    "key": "魚_さかな_0",
    "normalized_text": "魚は新鮮でした。",
    "normalized_pron": "<サカナ>ワシンセンデシタ。",
}
JSUT = """
BASIC5000_0002: {text_level2: 水を買う。, kana_level2: みずヲ、 かう}
BASIC5000_0001: {text_level2: "山だ。 ", kana_level2: やまだ}
"""


@pytest.mark.parametrize(
    "ref, hyp, heard",
    [
        (
            "オモッテイタヨリモ<サカナ>ハシンセンデシタ",
            "今日は雨。オモテイタヨリモギョハシンセンデシター",
            "ギョ",
        ),
        (
            "オモッテイタヨリモ<サカナ>ハシンセンデシタ",
            "今日は雨。オモテイタヨリモサカナハシンセンデシター",
            "サカナ",
        ),
        ("カレラワ<ケ>ッキョセーカツ", "カレラワケッキョセーカツ", "ケ"),
        ("アノ<ヤマ>ダ", "アノダ", ""),
    ],
)
def test_locate_target(ref, hyp, heard):
    assert kana_cer._heard(ref, hyp) == heard


def test_score_joyo():
    rows = benchmarks.parse_joyo_rows(json.dumps(JOYO, ensure_ascii=False).encode())
    rows += [dict(rows[0], id=key) for key in ("wrong", "dropped", "missing")]
    kana = {
        "魚_さかな_0": "サカナワ、シンセンデシタ",
        "wrong": "サカナサカナサカナワシンセンデシタ",
        "dropped": "ワシンセンデシタ",
    }
    results, summary = kana_cer.score(rows, kana, {"魚_さかな_0": "魚は新鮮でした"})
    assert results[0]["kana_cer"] == results[0]["sent_kana_cer"] == results[0]["cer"] == 0
    assert results[2]["target_hyp"] == "" and results[2]["kana_cer"] is None
    assert summary["sentences"] == 4 and summary["missing"] == 1
    metrics = summary["metrics"]
    # Dropped targets and missing audio are left out of the means, as in the toolkit.
    assert metrics["kana_cer"]["scored"] == 2 and metrics["sent_kana_cer"]["scored"] == 3
    # Both scored spans contain the correct target, even in the repeated phrase.
    assert metrics["exact_match"] == {"mean": 1.0, "scored": 2}
    assert metrics["target_accuracy"] == {"mean": 0.5, "scored": 4}
    assert metrics["cer"] == {"mean": 0.0, "scored": 1}
    assert metrics["kana_cer_capped"]["mean"] <= metrics["kana_cer"]["mean"]


def test_cer_ignores_punctuation_and_caps_only_the_capped_mean():
    row = {"id": "a", "text": "Ａ！", "pron": "ア<イ>ウ"}
    _, summary = kana_cer.score([row], {"a": "アエエエウ"}, {"a": "A"})
    assert summary["metrics"]["cer"]["mean"] == 0
    assert summary["metrics"]["kana_cer"]["mean"] == 3
    assert summary["metrics"]["kana_cer_capped"]["mean"] == 1
    assert summary["metrics"]["exact_match"]["mean"] == 0
    assert kana_cer._cer("。。。", "あ") is None


def test_jsut_rows_and_score():
    rows = benchmarks.parse_jsut_rows(JSUT.encode())
    assert rows == [
        {"id": "BASIC5000_0001", "text": "山だ。", "pron": "ヤマダ"},
        {"id": "BASIC5000_0002", "text": "水を買う。", "pron": "ミズオ、カウ"},
    ]
    results, summary = kana_cer.score(rows, {"BASIC5000_0002": "ミズオカウ"}, {})
    assert set(summary["metrics"]) == {"sent_kana_cer", "cer"}
    assert "kana_cer" not in results[0]
    assert summary["metrics"]["sent_kana_cer"] == {"mean": 0.0, "scored": 1}
    assert summary["metrics"]["cer"] == {"mean": None, "scored": 0}


def test_jsut_is_downloaded_once_and_cached(tmp_path, monkeypatch):
    get = Mock(return_value=Mock(content=JSUT.encode()))
    monkeypatch.setattr(benchmarks.requests, "get", get)
    monkeypatch.setattr(benchmarks, "cached_assets_path", lambda *args, **kwargs: tmp_path)
    spec = RESOURCES["jsut"]
    for _ in range(2):
        assert len(benchmarks.load_benchmark("jsut")) == 2
    get.assert_called_once_with(
        f"https://raw.githubusercontent.com/{spec['repo_id']}/HEAD/{spec['filename']}",
        timeout=benchmarks._DOWNLOAD_TIMEOUT_S,
    )
    assert (tmp_path / "basic5000.yaml").read_bytes() == JSUT.encode()


def test_invalid_jsut_download_does_not_poison_cache(tmp_path, monkeypatch):
    get = Mock(side_effect=[Mock(content=b"truncated"), Mock(content=JSUT.encode())])
    monkeypatch.setattr(benchmarks.requests, "get", get)
    monkeypatch.setattr(benchmarks, "cached_assets_path", lambda *args, **kwargs: tmp_path)
    with pytest.raises(ValueError, match="Expected JSUT labels"):
        benchmarks.load_benchmark("jsut")
    assert not list(tmp_path.iterdir())
    assert len(benchmarks.load_benchmark("jsut")) == 2
    assert get.call_count == 2


def test_joyo_download_and_parse(tmp_path, monkeypatch):
    data = tmp_path / "joyo.jsonl"
    data.write_text(json.dumps(JOYO, ensure_ascii=False))
    spec = RESOURCES["joyo"]
    download = Mock(return_value=data)
    monkeypatch.setattr(benchmarks, "hf_hub_download", download)
    assert benchmarks.load_benchmark("joyo") == [
        {"id": JOYO["key"], "text": JOYO["normalized_text"], "pron": JOYO["normalized_pron"]}
    ]
    download.assert_called_once_with(spec["repo_id"], spec["filename"], repo_type="dataset")
