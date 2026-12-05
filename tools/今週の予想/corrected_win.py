"""予想の JSON から、全頭の直した1着の確率（公開ルールの判定が残した ``public_rule`` の ``corrected``）を読む。"""

from __future__ import annotations

from typing import Any

from 今週の予想.forecast_columns import PUBLIC_RULE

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


def by_probability(forecast: dict[str, Any]) -> list[int]:
    """馬番を、直した1着の確率の高い順に（同じ確率は馬番の小さい順）。"""
    raw = corrected_win(forecast)
    return sorted(raw, key=lambda number: (-raw[number], number))
