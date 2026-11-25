"""통과 기준 정하기: 사람이 통과/탈락으로 본 문항에 맞는 점수 기준을 찾습니다."""
from __future__ import annotations

import math
from typing import Mapping

from .schema import EvalReport


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """비율의 95% 구간(Wilson). 문항이 서로 독립이라고 볼 때의 값입니다."""
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def suggest_cut(report: EvalReport, metric: str, labels: Mapping[str, bool], *, max_wrong_pass: float = 0.1) -> dict:
    """몇 점 이상을 통과로 할지 - 사람 판정(labels)과 맞춰 봅니다.

    labels : {문항 번호: True(통과) / False(탈락)} - **사람이** 지표 점수를 보지 않고 정한 것
    max_wrong_pass : 사람이 탈락으로 본 문항을 통과시켜도 되는 비율의 상한
    반환: {"cut": 추천 기준(없으면 None), "table": 기준마다의 결과, "n", "note"}
        wrong_pass = 탈락 문항 가운데 통과시킨 비율, wrong_fail = 통과 문항 가운데 떨어뜨린 비율, agree = 사람과 같은 비율
    추천 = wrong_pass 가 상한 이하인 기준 가운데 agree 가 가장 높은 것(같으면 낮은 기준).
    기준을 찾은 문항으로 다시 재면 실제보다 좋게 나옵니다. 다른 문항에서 한 번 더 확인하세요.
    """
    if isinstance(max_wrong_pass, bool) or not isinstance(max_wrong_pass, (int, float)) or not 0 <= max_wrong_pass <= 1:
        raise ValueError(f"max_wrong_pass 는 0 과 1 사이의 비율입니다(예: 10% 는 0.1): {max_wrong_pass!r}")
    if metric not in report.summary:
        raise KeyError(f"지표가 없습니다: {metric} (있는 지표: {list(report.summary)})")
    bad = {k: v for k, v in labels.items() if not isinstance(v, bool)}
    if bad:
        raise ValueError(f"labels 값은 True · False 입니다: {list(bad.items())[:3]}")
    known = {str(r["sample_id"]): r[metric] for r in report.rows}
    lost = [k for k in labels if str(k) not in known]
    if lost:
        raise KeyError(f"report 에 없는 문항 번호입니다: {lost[:5]}")
    pairs = [(known[str(k)], v) for k, v in labels.items() if known[str(k)] is not None]
    n_pass, n_fail = sum(v for _, v in pairs), sum(not v for _, v in pairs)
    if not n_pass or not n_fail:
        raise ValueError(f"통과와 탈락이 모두 있어야 합니다(점수가 있는 문항: 통과 {n_pass}, 탈락 {n_fail}).")
    table = []
    for cut in sorted({s for s, _ in pairs if s > 0} | {1.0}):
        passed = [(s >= cut - 1e-9, v) for s, v in pairs]
        wrong_pass = sum(p and not v for p, v in passed)
        wrong_fail = sum(not p and v for p, v in passed)
        table.append({"cut": cut, "agree": 1 - (wrong_pass + wrong_fail) / len(pairs), "wrong_pass": wrong_pass / n_fail,
                      "wrong_pass_high": wilson(wrong_pass, n_fail)[1], "wrong_fail": wrong_fail / n_pass})
    good = [r for r in table if r["wrong_pass"] <= max_wrong_pass + 1e-9]
    best = max(good, key=lambda r: (r["agree"], -r["cut"])) if good else None
    note = f"통과 {n_pass} · 탈락 {n_fail} 문항으로 정함. 이 문항들에 맞춘 값이니 다른 문항에서 다시 확인하세요"
    if min(n_pass, n_fail) < 20:
        note += " - 문항이 적어 기준이 크게 흔들릴 수 있습니다(각 20개 이상 권함)"
    if len(pairs) < len(labels):
        note += f", 점수가 없어 뺀 문항 {len(labels) - len(pairs)}"
    return {"cut": best["cut"] if best else None, "table": table, "n": len(pairs), "note": note}
