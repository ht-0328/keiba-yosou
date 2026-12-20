"""大穴の線: 単勝オッズがこの倍率以上の馬を大穴と呼ぶ（☆、☆ の買い方をする ◎、大荒れの買い目に入れる馬、超荒れの買い目の3頭目）。"""

from __future__ import annotations

from typing import Any

from 今週の予想.forecast_columns import HORSE_NO, WIN_ODDS

#: 大穴の線（単勝の倍率。この倍率以上の馬が大穴）。人気の順位では決めない（頭数や上位の馬の売れ方で、同じ人気でも倍率が大きく違うため）。
#: 線の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2。
LONGSHOT_ODDS = 20.0
#: 大穴の言い方（通知の理由に添える）。
LONGSHOT_ODDS_WORDS = f"単勝 {LONGSHOT_ODDS:.0f}倍以上"


def win_odds(forecast: dict[str, Any]) -> dict[int, float]:
    """馬番 → 単勝オッズ（オッズの無い馬と、0 以下の馬は入らない）。"""
    found = {}
    for horse in forecast.get("horses") or []:
        odds = horse.get(WIN_ODDS)
        if horse.get(HORSE_NO) is not None and isinstance(odds, (int, float)) and not isinstance(odds, bool) and odds > 0:
            found[int(horse[HORSE_NO])] = float(odds)
    return found


def is_longshot(odds: float | None) -> bool:
    """単勝オッズ ``odds`` の馬が大穴か（オッズが無ければ偽）。"""
    return odds is not None and odds >= LONGSHOT_ODDS
