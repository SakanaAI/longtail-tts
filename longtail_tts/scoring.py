"""Score target-word pronunciation against SpeechFreq-Yomi kana references."""

import re
import unicodedata
from collections import defaultdict, deque
from collections.abc import Iterator
from statistics import StatisticsError, correlation, median
from typing import Any

# Each group maps a preceding kana to possible lengthenings. The first is canonical.
_LENGTHENINGS = {
    kana: endings
    for row, endings in (
        ("あかがさざただなはばぱまやらわぁゃゎ", "あー"),
        ("いきぎしじちぢにひびぴみりゐぃ", "いー"),
        ("うくぐすずつづぬふぶぷむゆるぅゅゔ", "うー"),
        ("えけげせぜてでねへべぺめれゑぇ", "いえー"),
        ("おこごそぞとどのほぼぽもよろをぉょ", "うおー"),
    )
    for kana in row
}
_HIRAGANA = {i: i - 0x60 for i in range(ord("ァ"), ord("ヶ") + 1)}
_SUBGROUPS = {
    "targeted": lambda row: row["targeted"],
    "non_targeted": lambda row: not row["targeted"],
    "absent": lambda row: row["bin"] == 100,
    "rarest": lambda row: 0 <= row["bin"] < 10,
    "proper": lambda row: row["stratum"] == "proper",
    "minority_reading": lambda row: row["stratum"] == "minority_reading",
}


def _distance_rows(ref: str, hyp: str) -> Iterator[list[int]]:
    """Yield one row per reference prefix, starting with the empty prefix."""
    previous = list(range(len(hyp) + 1))
    yield previous
    for i, source in enumerate(ref, 1):
        row = [i]
        for j, target in enumerate(hyp, 1):
            row.append(min(previous[j - 1] + (source != target), previous[j] + 1, row[-1] + 1))
        previous = row
        yield row


def levenshtein_matrix(ref: str, hyp: str) -> list[list[int]]:
    """Return Levenshtein distances between all prefixes, for backtracking alignments."""
    return list(_distance_rows(ref, hyp))


def edit_distance(ref: str, hyp: str) -> int:
    """Return the Levenshtein distance using space linear in the shorter string."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    (last_row,) = deque(_distance_rows(ref, hyp), maxlen=1)
    return last_row[-1]


def _kana(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_HIRAGANA)
    return re.sub("[^ぁ-ゖー]", "", text)


def _normalize(kana: str) -> str:
    """Unify spelling while preserving offsets. Long vowels can cross target boundaries."""
    result = []
    endings = ""
    for char in kana.replace("ぢ", "じ").replace("づ", "ず"):
        if char in endings:
            result.append(endings[0])
            endings = ""
        else:
            result.append(char)
            endings = _LENGTHENINGS.get(char, "")
    return "".join(result)


def _align(ref: str, hyp: str, start: int, end: int) -> tuple[str, float]:
    """Extract the target and sentence CER. Prefer diagonals, then deletions, on ties."""
    costs = levenshtein_matrix(ref, hyp)
    i, j = len(ref), len(hyp)
    span = []
    while i > start and j:
        if costs[i][j] == costs[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i -= 1
            j -= 1
            if i < end:
                span.append(hyp[j])
        elif costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
            if i < end:  # Only insertions strictly inside the target count.
                span.append(hyp[j])
    return "".join(reversed(span)), costs[-1][-1] / len(ref)


def _score_one(row: dict[str, Any], transcript: str | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": row["id"],
        "missing": transcript is None,
        "correct": False,
        "matched": None,
        "target_hyp": None,
        "span_cer": None,
        "sent_cer": None,
    }
    if transcript is None:
        return result

    text, left, right = row["text"], row["target_start"], row["target_end"]
    if not 0 <= left < right <= len(text) or text[left:right] != row["surface"]:
        raise ValueError(f"{row['id']} has an invalid target span")
    if not all(isinstance(row.get(key), str) for key in ("prefix_kana", "suffix_kana")):
        raise ValueError(f"{row['id']} needs prefix_kana and suffix_kana from SpeechFreq-Yomi")
    target = _kana(row["reading"])
    if not target:
        raise ValueError(f"{row['id']} has an empty target reading")

    # SpeechFreq-Yomi supplies both contexts as [ぁ-ゖー]*.
    start = len(row["prefix_kana"])
    end = start + len(target)
    ref = _normalize(row["prefix_kana"] + target + row["suffix_kana"])
    heard, sent_cer = _align(ref, _normalize(_kana(transcript)), start, end)
    expected = ref[start:end]
    correct = heard == expected
    result.update(
        correct=correct,
        matched=target if correct else None,  # Keep the reading before contextual normalization.
        target_hyp=heard,
        span_cer=0.0 if correct else edit_distance(expected, heard) / len(target),
        sent_cer=sent_cer,
    )
    return result


def _counts(results: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(r["correct"] for r in results)
    return {
        "sentences": len(results),
        "correct": correct,
        "missing": sum(r["missing"] for r in results),
        "accuracy": correct / len(results) if results else None,
    }


def _summarize_by_frequency(
    rows: list[dict[str, Any]], results: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    # Zipf medians weight each item once even if only part of the set was evaluated.
    bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    frequencies: dict[int, dict[str, float]] = defaultdict(dict)
    for row, result in zip(rows, results, strict=True):
        number = row["bin"]
        bins[number].append(result)
        if row["zipf_podcast_half_a"] is not None:
            frequencies[number][row["item_id"]] = row["zipf_podcast_half_a"]
    return [
        {
            "bin": number,
            "zipf_median": median(values) if (values := frequencies[number].values()) else None,
            **_counts(group),
        }
        for number, group in sorted(bins.items())
    ]


def _spearman(by_frequency: list[dict[str, Any]]) -> float | None:
    observed = [b for b in by_frequency if b["zipf_median"] is not None]
    try:
        return correlation(
            [b["zipf_median"] for b in observed], [b["accuracy"] for b in observed], method="ranked"
        )
    except StatisticsError:  # Fewer than two observed bins or no variation.
        return None


def score(
    rows: list[dict[str, Any]], transcripts: dict[str, str]
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Score every requested ID, including missing predictions in the denominator."""
    results = [_score_one(row, transcripts.get(row["id"])) for row in rows]
    summary = _counts(results)
    summary["subgroups"] = {
        name: _counts([r for row, r in zip(rows, results, strict=True) if include(row)])
        for name, include in _SUBGROUPS.items()
    }
    by_frequency = _summarize_by_frequency(rows, results)
    summary["spearman"] = _spearman(by_frequency)
    return results, summary, by_frequency
