"""Handcrafted examples of SpeechFreq-Yomi alignment and aggregation."""

import json

import pytest

from longtail_tts.scoring import edit_distance, levenshtein_matrix, score


def _row(key="1", number=0, **changes):
    return {
        "id": key,
        "item_id": key,
        "bin": number,
        "zipf_podcast_half_a": None if number == 100 else float(number),
        "stratum": "regular",
        "targeted": False,
        "text": "藤山が",
        "target_start": 1,
        "target_end": 2,
        "surface": "山",
        "prefix_kana": "ふじ",
        "suffix_kana": "が",
        "reading": "やま",
        **changes,
    }


@pytest.mark.parametrize(
    "transcript, heard, matched",
    [
        ("ﾌﾁﾞﾔﾏｶﾞ。", "やま", "やま"),
        ("フジサンガ", "さん", None),
        ("ふじやが", "や", None),
        ("ふじやんまが", "やんま", None),
        ("ふじやまなが", "やま", "やま"),
        ("ふじのやまが", "やま", "やま"),
        ("", "", None),
    ],
)
def test_align_target(transcript, heard, matched):
    results, _, _ = score([_row()], {"1": transcript})
    result = results[0]
    assert not result["missing"]
    assert result["target_hyp"] == heard
    assert result["matched"] == matched
    assert result["correct"] == (matched is not None)


def test_normalize_long_vowel_in_context():
    row = _row(
        text="ね、映画だ",
        target_start=2,
        target_end=4,
        surface="映画",
        prefix_kana="ね",
        reading="えいが",
        suffix_kana="だ",
    )
    results, _, _ = score([row], {"1": "ネーイガダ"})
    assert results[0]["matched"] == "えいが"
    assert results[0]["target_hyp"] == "いいが"
    assert results[0]["correct"]


def test_span_and_sentence_cer_use_different_references():
    results, _, _ = score([_row()], {"1": "フジヤガ"})
    assert results[0]["span_cer"] == 1 / 2
    assert results[0]["sent_cer"] == 1 / 5


def test_empty_prefix_and_suffix_are_valid():
    row = _row(text="山", target_start=0, target_end=1, prefix_kana="", suffix_kana="")
    results, _, _ = score([row], {"1": "ヤマ"})
    assert results[0]["correct"]
    assert results[0]["sent_cer"] == 0


def test_score_checks_the_marked_occurrence():
    row = _row(
        "first",
        text="海から海へ行く。",
        target_start=3,
        target_end=4,
        surface="海",
        reading="うみ",
        prefix_kana="うみから",
        suffix_kana="えいく",
    )
    rows = [row, dict(row, id="second")]
    results, _, _ = score(rows, {"first": "ウミカラカイエイク", "second": "カイカラウミエイク"})
    assert not results[0]["correct"]
    assert results[1]["correct"]


def test_zipf_median_counts_each_item_once_even_in_a_partial_bin():
    rows = [
        _row("a1", 9, item_id="a", zipf_podcast_half_a=1),
        _row("a2", 9, item_id="a", zipf_podcast_half_a=1),
        _row("b1", 9, item_id="b", zipf_podcast_half_a=2),
    ]
    _, _, bins = score(rows, {"a1": "フジヤマガ"})
    assert bins[0]["zipf_median"] == 1.5
    assert bins[0]["accuracy"] == 1 / 3


def test_score_rejects_incorrect_text_offsets():
    row = _row("bad", target_start=0)
    with pytest.raises(ValueError, match="bad has an invalid target span"):
        score([row], {"bad": "フジヤマガ"})


@pytest.mark.parametrize("field", ["prefix_kana", "suffix_kana"])
def test_score_requires_both_context_readings(field):
    row = _row()
    del row[field]
    with pytest.raises(ValueError, match="prefix_kana and suffix_kana"):
        score([row], {"1": "フジヤマガ"})


def test_empty_target_reading_is_invalid():
    with pytest.raises(ValueError, match="empty target reading"):
        score([_row(reading="。")], {"1": "フジヤマガ"})


def test_missing_counts_as_an_error_and_absent_bin_is_excluded_from_spearman():
    rows = [
        _row("rare", 9, targeted=True),
        _row("common", 81, stratum="proper"),
        _row("absent", 100, stratum="minority_reading"),
    ]
    results, summary, bins = score(rows, {"common": "ふじやまが", "absent": "ふじやが"})
    assert results[0]["missing"] and results[0]["span_cer"] is None
    assert summary["sentences"] == 3
    assert summary["correct"] == summary["missing"] == 1
    assert summary["accuracy"] == 1 / 3
    assert summary["spearman"] == 1
    groups = summary["subgroups"]
    assert groups["targeted"]["missing"] == groups["rarest"]["missing"] == 1
    assert groups["minority_reading"]["accuracy"] == groups["absent"]["accuracy"] == 0
    assert groups["proper"]["accuracy"] == 1
    assert groups["non_targeted"]["accuracy"] == 0.5
    assert [b["zipf_median"] for b in bins] == [9.0, 81.0, None]


@pytest.mark.parametrize("rows", [[], [_row()], [_row("a"), _row("b", 1)]])
def test_undefined_metrics_are_json_null(rows):
    _, summary, bins = score(rows, {})
    assert summary["spearman"] is None
    assert summary["subgroups"]["absent"]["accuracy"] is None
    json.dumps([summary, bins], allow_nan=False)


@pytest.mark.parametrize(
    "left, right, expected",
    [
        ("", "", 0),
        ("abc", "", 3),
        ("", "xyz", 3),
        ("kitten", "sitting", 3),
        ("ふじやま", "ふじさん", 2),
        ("やま", "やま", 0),
        ("ab", "ba", 2),
    ],
)
def test_levenshtein_distance(left, right, expected):
    assert edit_distance(left, right) == expected
    assert levenshtein_matrix(left, right)[-1][-1] == expected


def test_long_repetitive_asr_output():
    assert edit_distance("かな", "かな" * 5000) == 9998


def test_levenshtein_matrix_preserves_prefix_costs_for_alignment():
    assert levenshtein_matrix("やま", "やんま") == [
        [0, 1, 2, 3],
        [1, 0, 1, 2],
        [2, 1, 1, 1],
    ]
