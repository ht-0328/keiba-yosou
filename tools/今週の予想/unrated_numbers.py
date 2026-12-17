"""予想の JSON から、評価できない馬（印にも買い目にも入れない馬）の馬番を読む。"""

from __future__ import annotations

from typing import Any

from 今週の予想.forecast_columns import HORSE_NO, UNRATED


def unrated_numbers(forecast: dict[str, Any]) -> frozenset[int]:
    """評価できない馬（列 ``unrated`` が真のまま残った馬。``UnratedHorse``）の馬番。過去の同じ種類の招待馬の成績で確率を置き換えた馬
    （``UnratedRater`` が ``unrated`` を偽に戻した馬）は入らない。

    型（``RaceType``）・型ごとの印（``TypeMarks``）・型ごとの買い目（``TypeBets`` と、大荒れ・超荒れ・重賞の買い目）が、同じこの集まりを使って、
    評価できない馬を印と買い目の候補から外す。
    """
    return frozenset(int(horse[HORSE_NO]) for horse in forecast.get("horses") or []
                     if horse.get(HORSE_NO) is not None and horse.get(UNRATED))
