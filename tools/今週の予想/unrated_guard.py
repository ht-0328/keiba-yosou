"""型ごとの印と買い目に、評価できない馬が入っていないことを、出す直前に確かめる。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from 今週の予想.unrated_numbers import unrated_numbers

#: 組番の馬番1頭ぶんの桁数。
_WIDTH = 2


class UnratedGuard:
    """評価できない馬（``unrated_numbers``）は、印を付ける側と買い目を組む側のそれぞれで候補から外してある。
    ここでは、その結果（印と、精算に使う点の並び）をもう一度見て、評価できない馬が1頭でも入っていれば ``ValueError`` にする。
    外し忘れた経路が新しくできたときに、通知に出る前に気づくためのもの（通知は「予想を通知できませんでした」と知らせる）。

    例: 8番が評価できない馬で、買い目に 3連複 030508 があれば ``ValueError``（評価できない 8 が買い目に入っている）。
    """

    def check(self, forecast: dict[str, Any], marks: Mapping[int, str], tickets: Iterable[tuple[str, str, int]]) -> None:
        unrated = unrated_numbers(forecast)
        if not unrated:
            return
        marked = sorted(unrated & set(marks))
        bought = sorted(unrated & {number for _, combo, _ in tickets for number in _numbers(combo)})
        if marked or bought:
            raise ValueError(f"評価できない馬が、印（{_words(marked)}）か買い目（{_words(bought)}）に入っている")


def _numbers(combo: str) -> list[int]:
    """組番（馬番を2桁ずつつないだもの）の馬番。"""
    return [int(combo[index:index + _WIDTH]) for index in range(0, len(combo), _WIDTH)]


def _words(numbers: list[int]) -> str:
    return "・".join(str(number) for number in numbers) or "なし"
