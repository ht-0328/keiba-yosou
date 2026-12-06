"""予想の JSON から、全頭の直した1着の確率（公開ルールの判定が残した ``public_rule`` の ``corrected``）を読む。"""

from __future__ import annotations

from typing import Any

from 今週の予想.forecast_columns import HORSE_NO, PUBLIC_RULE, WIN_ODDS

#: 公開ルールの判定の辞書の、全頭の直した1着の確率の鍵（馬番の文字 → 確率）。
_CORRECTED = "corrected"


def corrected_win(forecast: dict[str, Any]) -> dict[int, float]:
    """馬番 → 直した1着の確率（モデルが出したままの値）。判定が無い・できなかった予想は空。"""
    judged = forecast.get(PUBLIC_RULE) or {}
    return {int(number): float(probability) for number, probability in (judged.get(_CORRECTED) or {}).items()}


def corrected_shares(forecast: dict[str, Any]) -> dict[int, float]:
    """馬番 → 直した1着の確率を、レースの中で合計 1 にそろえた値。空か合計が 0 なら空。"""
    raw = corrected_win(forecast)
    total = sum(raw.values())
    return {number: probability / total for number, probability in raw.items()} if total > 0 else {}


def corrected_values(forecast: dict[str, Any]) -> dict[int, float]:
    """馬番 → 期待値（直した1着の確率 × 単勝オッズ）。直した確率か単勝オッズの無い馬は入らない。"""
    raw = corrected_win(forecast)
    odds = {int(horse[HORSE_NO]): horse.get(WIN_ODDS) for horse in forecast.get("horses") or [] if horse.get(HORSE_NO) is not None}
    return {number: probability * float(odds[number]) for number, probability in raw.items()
            if isinstance(odds.get(number), (int, float)) and not isinstance(odds.get(number), bool)}


def by_probability(forecast: dict[str, Any]) -> list[int]:
    """馬番を、直した1着の確率の高い順に（同じ確率は馬番の小さい順）。"""
    raw = corrected_win(forecast)
    return sorted(raw, key=lambda number: (-raw[number], number))
