"""予想の JSON から、予想の3着以内の確率と、複勝オッズから見た3着以内率を読む。"""

from __future__ import annotations

from typing import Any

from 今週の予想.forecast_columns import HORSE_NO, PLACE_ODDS_LOW, POPULARITY, PROBABILITY, WIN_ODDS

#: 複勝オッズから見た3着以内率を、レースの中でそろえる合計（3着までの頭数）。
PLACES = 3


def priced_horses(forecast: dict[str, Any]) -> dict[int, tuple[int, float, float]]:
    """単勝と複勝のオッズがそろう馬: 馬番 →（人気, 予想の3着以内の確率, 複勝の最低オッズ）。馬番の順。"""
    found = {}
    for horse in forecast.get("horses") or []:
        number, popularity, probability = horse.get(HORSE_NO), horse.get(POPULARITY), horse.get(PROBABILITY)
        win, place = horse.get(WIN_ODDS), horse.get(PLACE_ODDS_LOW)
        if None in (number, popularity, probability, win, place) or not (float(win) > 0 and float(place) > 0):
            continue
        found[int(number)] = (int(popularity), float(probability), float(place))
    return dict(sorted(found.items()))


def place_edges(horses: dict[int, tuple[int, float, float]]) -> dict[int, float]:
    """馬番 → 予想の3着以内の確率 − 複勝オッズから見た3着以内率（複勝の最低オッズの逆数を、合計 ``PLACES`` にそろえたもの）。
    ``horses`` は ``priced_horses`` の戻り値。正の馬は、予想が複勝オッズより来ると見ている馬。"""
    support = {number: 1.0 / place for number, (_, _, place) in horses.items()}
    total = sum(support.values())
    return {number: probability - PLACES * support[number] / total for number, (_, probability, _) in horses.items()}


def top3_without(forecast: dict[str, Any], excluded: tuple[int, ...] = ()) -> dict[int, float]:
    """馬番 → 予想の3着以内の確率を、``excluded``（消 の馬）を除いた残りの馬で出し直した値。

    消 の馬が持っていた確率を、残りの馬に同じ割合で配る（全頭の合計は変えない。1頭の値は 1 を超えない）。除く馬がいなければ元の値のまま。
    例: 3着以内の確率が 0.60・0.50・0.40・… で合計 3.0 のレースから 0.60 の馬を除くと、残りは 3.0 ÷ 2.4 = 1.25 倍になり 0.625・0.50・…。
    """
    raw = {int(horse[HORSE_NO]): max(0.0, float(horse[PROBABILITY])) for horse in forecast.get("horses") or []
           if horse.get(HORSE_NO) is not None and isinstance(horse.get(PROBABILITY), (int, float))}
    left = {number: value for number, value in raw.items() if number not in excluded}
    total = sum(left.values())
    if len(left) == len(raw) or total <= 0:
        return left
    scale = sum(raw.values()) / total
    return {number: min(1.0, value * scale) for number, value in left.items()}
