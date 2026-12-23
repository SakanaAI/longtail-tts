"""Kana-CER on the Joyo Kanji Yomi Benchmark and JSUT basic5000.

The metrics follow the official toolkit at commit 6a79976, so scores are comparable to it:
https://github.com/sbintuitions/Joyo-Kanji-Yomi-Benchmark (MIT, see THIRD_PARTY_NOTICES.md)
"""

import re
import unicodedata
from typing import Any

from diff_match_patch import diff_match_patch

from .scoring import edit_distance

_FULLWIDTH = {i: i + 0xFEE0 for i in range(0x21, 0x7F)}


def _clean(text: str) -> str:
    kept = (c for c in text if unicodedata.category(c)[0] not in "PS" and not c.isspace())
    return "".join(kept).translate(_FULLWIDTH)


def _cer(ref: str, hyp: str | None) -> float | None:
    """The toolkit leaves empty predictions unscored instead of counting them as errors."""
    if not hyp:
        return None
    cleaned_ref = _clean(ref)
    if not cleaned_ref:
        return None
    return edit_distance(cleaned_ref, _clean(hyp)) / len(cleaned_ref)


def _heard(ref: str, hyp: str) -> str:
    """Find the part of the transcript that corresponds to the tagged reference span."""
    left, right = ref.index("<"), ref.index(">") - 1
    engine = diff_match_patch()
    engine.Diff_Timeout = 60  # The default of 1 s could change results on a busy machine.
    diffs = engine.diff_main(re.sub("[<>]", "", ref), hyp)
    engine.diff_cleanupSemantic(diffs)
    i = j = 0  # Positions in the reference and the transcript.
    start = end = None
    replacing = False
    for op, text in diffs:
        size = len(text)
        low, high = max(i, left), min(i + size, right)
        span = None
        if op == engine.DIFF_EQUAL:
            if low < high:
                span = j + low - i, j + high - i
            replacing = False
        elif op == engine.DIFF_DELETE:
            replacing = low < high
            if replacing:
                span = j, j
        else:
            if replacing or left < i < right:
                span = j, j + size
            replacing = False
        if span:
            start = span[0] if start is None else start
            end = span[1]
        i += size * (op != engine.DIFF_INSERT)
        j += size * (op != engine.DIFF_DELETE)
    return "" if start is None else hyp[start:end]


def _score_one(row: dict[str, Any], kana: str | None, text: str | None) -> dict[str, Any]:
    result: dict[str, Any] = {"id": row["id"], "missing": kana is None}
    if "<" in row["pron"]:
        target = row["pron"][row["pron"].index("<") + 1 : row["pron"].index(">")]
        heard = None if kana is None else _heard(row["pron"], kana)
        result.update(target=target, target_hyp=heard, kana_cer=_cer(target, heard))
    result.update(sent_kana_cer=_cer(row["pron"], kana), cer=_cer(row["text"], text))
    return result


def _mean(values: list[float | None]) -> dict[str, Any]:
    scored = [v for v in values if v is not None]
    return {"mean": sum(scored) / len(scored) if scored else None, "scored": len(scored)}


def score(
    rows: list[dict[str, Any]], kana: dict[str, str], texts: dict[str, str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Average sentence-level CERs. Each metric reports how many sentences it covers."""
    results = [_score_one(row, kana.get(row["id"]), texts.get(row["id"])) for row in rows]
    metrics: dict[str, dict[str, Any]] = {}
    targets = [r["kana_cer"] for r in results if "kana_cer" in r]
    if targets:
        metrics["kana_cer"] = _mean(targets)
        metrics["kana_cer_capped"] = _mean([None if v is None else min(v, 1.0) for v in targets])
        metrics["exact_match"] = _mean([None if v is None else float(v == 0) for v in targets])
        # Paper accuracy counts dropped targets as errors, including missing audio.
        metrics["target_accuracy"] = _mean([float(v == 0) for v in targets])
    for name in ("sent_kana_cer", "cer"):
        metrics[name] = _mean([r[name] for r in results])
    summary = {
        "sentences": len(results),
        "missing": sum(r["missing"] for r in results),
        "metrics": metrics,
    }
    return results, summary
