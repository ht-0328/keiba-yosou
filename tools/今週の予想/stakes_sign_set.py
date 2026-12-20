"""1つの重賞の型: その重賞の過去の開催から見つけた、勝ち馬の型・危険の合図・穴の型・来ない型。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

#: 型1つの判定: 出走馬の表（``StakesSignRepository`` の列）→ 当てはまるかの列。
Sign = Callable[[pd.DataFrame], pd.Series]
#: 型の数の列の名前。
WIN_COUNT, DANGER_COUNT = "win_signs", "danger_signs"


@dataclass(frozen=True)
class StakesSignSet:
    """``name`` は重賞の呼び名。型は「言い方 → 判定」の並びで、4つに分けて持つ（勝ち馬と穴馬は特徴が違うので、同じ型で見ない）。

    - ``win``: 勝ち馬の型（過去の勝ち馬のほとんどが満たした条件）。1着の確率を上げる。
    - ``danger``: 危険の合図（人気馬が負けたときに多かった条件）。1着と3着以内の確率を下げ、数が多い人気馬は 消 にする。
    - ``longshot``: 穴の型（3着以内に来た人気薄に共通した条件）。3着以内の確率だけを上げ、☆ の候補にする。
    - ``fade``: 来ない型（人気薄がほとんど来なかった条件）。3着以内の確率だけを下げ、☆ の候補から外す。

    ``counted`` は、出走馬の表に、型ごとの 0/1 の列（列の名前は言い方）と、勝ち馬の型の数（``WIN_COUNT``）・危険の合図の数（``DANGER_COUNT``）を足す。
    値が欠けていて判定できない型は「当てはまらない」。

    例: 勝ち馬の型が5つで、ある馬が4つ満たせば ``win_signs`` は 4。
    """

    name: str
    win: tuple[tuple[str, Sign], ...]
    danger: tuple[tuple[str, Sign], ...]
    longshot: tuple[tuple[str, Sign], ...]
    fade: tuple[tuple[str, Sign], ...]

    @property
    def win_features(self) -> list[str]:
        """1着の補正に使う列（型の数の2つ。少ない開催で学ぶので、型を1つずつは持たない）。"""
        return [WIN_COUNT, DANGER_COUNT]

    @property
    def place_features(self) -> list[str]:
        """3着以内の補正に使う列（型の数の2つと、穴の型・来ない型を1つずつ）。"""
        return [WIN_COUNT, DANGER_COUNT, *(label for label, _ in (*self.longshot, *self.fade))]

    def counted(self, runners: pd.DataFrame) -> pd.DataFrame:
        out = runners.copy()
        for label, sign in (*self.win, *self.danger, *self.longshot, *self.fade):
            out[label] = sign(out).fillna(False).astype(int)
        out[WIN_COUNT] = out[[label for label, _ in self.win]].sum(axis=1)
        out[DANGER_COUNT] = out[[label for label, _ in self.danger]].sum(axis=1)
        return out

    def words(self, row: pd.Series) -> str:
        """1頭に当てはまった型を、勝・危・穴・減 の順に言葉で並べる（無ければ空）。"""
        groups = (("勝", self.win), ("危", self.danger), ("穴", self.longshot), ("減", self.fade))
        parts = [f"{title}: " + "・".join(label for label, _ in signs if row[label] == 1) for title, signs in groups
                 if any(row[label] == 1 for label, _ in signs)]
        return " ／ ".join(parts)
