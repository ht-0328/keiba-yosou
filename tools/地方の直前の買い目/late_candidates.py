"""目的ごとの候補（勝ち候補・穴の入着候補・購入軸）と、比べる相手（同じ条件の人気最上位）を選ぶ。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .late_columns import HORSE_NO, LIKENESS, ODDS_NOW, PAYBACK, POPULARITY, TOP3_MODEL, WIN_MODEL

#: 勝ち候補にしてよい人気（2番人気以下。1番人気は入れない）と、穴の入着候補にしてよい人気（5番人気以下）。
WINNER_POPULARITY_FROM = 2
HOLE_POPULARITY_FROM = 5
#: 記録の鍵。
WINNER, WINNER_BASE = "勝ち候補", "勝ち候補と比べる馬"
HOLE, HOLE_BASE = "穴の入着候補", "穴の入着候補と比べる馬"
AXIS = "購入軸"


class LateCandidates:
    """◎（購入軸）は「買う馬らしさ」で選ぶので、勝つ馬や3着以内に来る馬をいちばんよく当てる選び方とは限らない。
    目的ごとの候補を別々に選んで記録し、あとで目的ごとの物差しで数える（印と買い目は変えない）。

    - 勝ち候補: 1番人気と 消 を除いた馬の、当日の予想の勝つ確率がいちばん高い馬。1着に来た率で数える。
      比べる馬は、同じ条件（1番人気と 消 を除く）の人気最上位。
    - 穴の入着候補: 5番人気以下の馬の、当日の予想の 3着以内の確率がいちばん高い馬。3着以内に来た率で数える。
      比べる馬は、5番人気以下の人気最上位。
    - 購入軸: 今の ◎（1番人気と 消 を除いた、買う馬らしさ1位）。券種ごとの的中と回収で数える。
    同じ値なら馬番の若い馬。条件に合う馬がいなければ、その候補は None。
    """

    def of(self, ranked: pd.DataFrame, dangers: pd.Series, head: pd.Series | None) -> dict[str, Any]:
        """``ranked`` は人気順の付いた1レースぶんの表、``dangers`` は 消 の行が真、``head`` は軸の馬の行（いなければ None）。"""
        contenders = ranked[~dangers & (ranked[POPULARITY] >= WINNER_POPULARITY_FROM)]
        holes = ranked[ranked[POPULARITY] >= HOLE_POPULARITY_FROM]
        return {
            WINNER: self._entry(self._best(contenders, WIN_MODEL), "1番人気と 消 を除いた馬で、当日の予想の勝つ確率がいちばん高い"),
            WINNER_BASE: self._entry(self._favorite(contenders), "1番人気と 消 を除いた馬の、人気最上位"),
            HOLE: self._entry(self._best(holes, TOP3_MODEL), "5番人気以下の馬で、当日の予想の 3着以内の確率がいちばん高い"),
            HOLE_BASE: self._entry(self._favorite(holes), "5番人気以下の馬の、人気最上位"),
            AXIS: self._axis(head),
        }

    @staticmethod
    def _best(candidates: pd.DataFrame, column: str) -> pd.Series | None:
        rated = candidates[candidates[column].notna()]
        return None if rated.empty else rated.sort_values([column, HORSE_NO], ascending=[False, True]).iloc[0]

    @staticmethod
    def _favorite(candidates: pd.DataFrame) -> pd.Series | None:
        return None if candidates.empty else candidates.sort_values([ODDS_NOW, HORSE_NO]).iloc[0]

    @staticmethod
    def _entry(horse: pd.Series | None, reason: str) -> dict[str, Any] | None:
        if horse is None:
            return None
        return {"馬番": int(horse[HORSE_NO]), "人気": int(horse[POPULARITY]), "単勝オッズ": float(horse[ODDS_NOW]),
                "勝つ確率": round(float(horse[WIN_MODEL]), 4), "3着以内の確率": round(float(horse[TOP3_MODEL]), 4), "理由": reason}

    def _axis(self, head: pd.Series | None) -> dict[str, Any] | None:
        entry = self._entry(head, "1番人気と 消 を除いた馬で、買う馬らしさがいちばん高い（確定のときのモデルが、単勝に妙味ありと見そうな馬）")
        if entry is None:
            return None
        return {**entry, "買う馬らしさ": round(float(head[LIKENESS]), 4), "戻りの見込み": round(float(head[PAYBACK]), 4)}
