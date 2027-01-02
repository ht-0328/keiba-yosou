"""発走前の板の全部の組で、合わせた確率の期待値どおりに当たっているかを数える。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from 共通.render import Table

from 帯狙い.virtual_rules import BLEND, MARGIN, OBI_YEN, UNIT_YEN
from 帯狙い.virtual_store import VirtualStore

#: 期待値（合わせた確率 × 発走前のオッズ）の区切りと、オッズの区切り（倍）。
_VALUE_EDGES = (0.0, 0.85, 1.0, 1.2, 1.5, float("inf"))
_ODDS_EDGES = (0.0, 100.0, 1000.0, 10000.0, float("inf"))
_ODDS_LABELS = ("100倍未満", "100〜1,000倍", "1,000〜1万倍", "1万倍以上")


class VirtualBoardCheck:
    """``table`` は、精算の済んだ対象のレースの板（``板/<開催日>/<rid>.parquet``）を全部読み、期待値の帯 × オッズの帯ごとに数えた表を返す。

    買い目に選ばれなかった組も数えるので、買い方の成績（数レース〜数十レース）よりずっと早く、
    「発走前のオッズで見た期待値が、確定の払戻でも成り立つか」が分かる。
    - 見込みの当たり: 合わせた確率の合計。 当たり: その帯で実際に当たった組の数。
    - 100円ずつの回収率: その帯の組を全部 100円ずつ買ったときの、確定の払戻 ÷ 投資。
    - 帯の金額の回収率: 帯に要る金額（100万円 × 余裕 ÷ 発走前のオッズ）で買ったとき。 帯に届いた当たり: そのうち払戻が 100万円以上。
    """

    def __init__(self, store: VirtualStore) -> None:
        self._store = store

    def table(self, records: list[dict[str, Any]], settlements: dict[str, dict[str, Any]]) -> Table:
        cells = np.zeros((len(_VALUE_EDGES) - 1, len(_ODDS_EDGES) - 1, 7))
        races = 0
        for record in records:
            board = self._store.board(record["rid"]) if record["rid"] in settlements and not record["対象外の理由"] else None
            if board is None:
                continue
            races += 1
            self._add(cells, board, {hit["組"]: hit["払戻"] for hit in settlements[record["rid"]]["3連単の当たり"]})
        rows = [self._row(value_at, odds_at, cells[value_at, odds_at])
                for value_at in range(cells.shape[0]) for odds_at in range(cells.shape[1]) if cells[value_at, odds_at, 0]]
        return Table(["期待値", "発走前のオッズ", "組の数", "見込みの当たり", "当たり", "100円ずつの回収率", "帯の金額の回収率", "帯に届いた当たり"], rows,
                     title="発走前の板の全部の組の当たり方（合わせた確率の期待値の帯ごと）",
                     note=f"精算の済んだ対象のレース {races}。帯の金額は余裕 {MARGIN}。1レースの上限は当てていない。")

    @staticmethod
    def _add(cells: np.ndarray, board: pd.DataFrame, winners: dict[str, int]) -> None:
        odds, chance = board["odds"].to_numpy(dtype=float), board[BLEND].to_numpy(dtype=float)
        live = odds > 0
        yen = board["combo"].map(winners).fillna(0).to_numpy(dtype=float)
        stake = np.ceil(OBI_YEN * MARGIN / np.where(live, odds, 1.0) / UNIT_YEN - 1e-9) * UNIT_YEN
        back = yen * stake / UNIT_YEN
        value_at = np.searchsorted(_VALUE_EDGES, chance * odds, side="right") - 1
        odds_at = np.searchsorted(_ODDS_EDGES, odds, side="right") - 1
        for column, amount in enumerate((np.ones(len(odds)), chance, yen > 0, yen, stake, back, back >= OBI_YEN)):
            np.add.at(cells[:, :, column], (value_at[live], odds_at[live]), np.asarray(amount, dtype=float)[live])

    @staticmethod
    def _row(value_at: int, odds_at: int, cell: np.ndarray) -> list[Any]:
        count, expected, hits, yen, stake, back, obi = cell
        low, high = _VALUE_EDGES[value_at], _VALUE_EDGES[value_at + 1]
        label = f"{low} 以上" if high == float("inf") else f"{low}〜{high}"
        return [label, _ODDS_LABELS[odds_at], int(count), round(float(expected), 2), int(hits),
                round(float(yen / (count * UNIT_YEN)), 3), round(float(back / stake), 3) if stake else None, int(obi)]
