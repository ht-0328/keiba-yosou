"""予想の JSON から、見立て（オッズを見ない予想）の順を読む。"""

from __future__ import annotations

from typing import Any

from 今週の予想.forecast_columns import HORSE_NO, OWN_PROBABILITY, OWN_WIN_PROBABILITY


def own_win_order(forecast: dict[str, Any]) -> list[int]:
    """馬番を、見立ての1着の確率の高い順に（同じ確率は馬番の小さい順）。見立ての無い予想は空。"""
    return _order(forecast, OWN_WIN_PROBABILITY)


def own_top3_rank(forecast: dict[str, Any]) -> dict[int, int]:
    """馬番 → 見立ての3着以内の確率のレース内順位（1 が最上位）。見立ての無い予想は空。"""
    return {number: place + 1 for place, number in enumerate(_order(forecast, OWN_PROBABILITY))}


def own_win_rank(forecast: dict[str, Any]) -> dict[int, int]:
    """馬番 → 見立ての1着の確率のレース内順位（1 が最上位）。見立ての無い予想は空。"""
    return {number: place + 1 for place, number in enumerate(own_win_order(forecast))}


def _order(forecast: dict[str, Any], column: str) -> list[int]:
    """馬番を ``column`` の値の高い順に。値の無い馬が1頭でもいれば（見立てのモデルが無い予想）空。"""
    values: dict[int, float] = {}
    for horse in forecast.get("horses") or []:
        if horse.get(HORSE_NO) is None:
            continue
        value = horse.get(column)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return []
        values[int(horse[HORSE_NO])] = float(value)
    return sorted(values, key=lambda number: (-values[number], number))
