"""帯に届きえたレースで、買い方がどこで取りこぼしたかを1つの分類にする（指示書の (2)）。"""

from __future__ import annotations

import numpy as np

from .combo_year import ComboYear
from .obi_rules import OBI_YEN, UNIT_YEN
from .race_bets import RaceBets

#: 分類の名前（上から順に当てはめる）。
NOT_BOUGHT = "選外（このレースを買っていない）"
OBI = "帯に届いた"
SHORT_STAKE = "配分不足（当たりの組を買ったが 100万円に届かない）"
WRONG_ORDER = "着順違い（同じ3頭の別の並びを買っていた）"
MISSING_COMBO = "組み合わせ漏れ（3頭とも買い目にいたが、この3頭の組が無い）"
MISSING_HORSE = "上位3頭の不足（買い目にいない馬が3着以内に来た）"
CATEGORIES = (NOT_BOUGHT, MISSING_HORSE, MISSING_COMBO, WRONG_ORDER, SHORT_STAKE, OBI)


class MissClassifier:
    """``classify`` は、1レースの買い目（買っていなければ None）を、当たりの組と比べて分類の名前にする。

    見るのは3連単の買い目だけ（今の通知の形の単勝・複勝・馬単は、払戻の合計にだけ入れる）。同着のレースは払戻のいちばん大きい組を当たりとする。

    例: 当たりが 3→7→1 で、買い目が 7→3→1 と 3→1→9 なら「着順違い」。買い目が 3→7→9 と 1→3→9 なら「組み合わせ漏れ」。
    """

    def classify(self, year: ComboYear, at: int, bets: RaceBets | None) -> str:
        if bets is None or bets.cost <= 0:
            return NOT_BOUGHT
        winner = self.winner(year, at)
        payout = float((year.payout[bets.rows].astype(np.float64) * bets.stakes / UNIT_YEN).sum()) + bets.extra_payout
        if payout >= OBI_YEN:
            return OBI
        if winner in bets.rows:
            return SHORT_STAKE
        bought, top3 = year.h[bets.rows], year.h[winner]
        if len(bought) and (np.sort(bought, axis=1) == np.sort(top3)).all(axis=1).any():
            return WRONG_ORDER
        return MISSING_COMBO if np.isin(top3, bought).all() else MISSING_HORSE

    @staticmethod
    def winner(year: ComboYear, at: int) -> int:
        """当たりの組の行の番号（年の表での番号）。"""
        part = year.race_slice(at)
        return part.start + int(np.argmax(year.payout[part]))
