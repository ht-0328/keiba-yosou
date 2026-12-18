"""記録の数の表: 通知が書いたレースのうち、型を決めたもの・決められなかったもの（理由ごと）・記録のあるもの・着順のあるもの。"""

from __future__ import annotations

import re
from collections import Counter

from 共通.render import Table

from .late_bets import BATTLE, SKIP, UNDECIDED
from .late_note_data import LateNoteData

#: 理由の文から落とす、レースごとに変わる部分（馬番の並び・数）。同じ種類の理由を1行にまとめるため。
_VARIABLE = re.compile(r"（[^）]*）|[0-9]+(\.[0-9]+)?")


class NoteCoverageTable:
    """欠けを隠さないための表。型を決められなかったレースは、理由ごとの数を出す（材料不足・断面が無い・前日の時点 など）。"""

    def table(self, data: LateNoteData) -> Table:
        saved = data.saved
        kinds = Counter(bets.kind for _, bets in saved)
        noted = sum(1 for _, bets in saved if bets.notes is not None and bets.notes.inputs is not None)
        finished = sum(1 for rid, _ in saved if rid in data.finished)
        rows = [["通知が書いたレース", len(saved)], ["型を決めたレース（勝負）", kinds.get(BATTLE, 0)], ["型を決めたレース（見送り）", kinds.get(SKIP, 0)],
                ["型を決められなかったレース", kinds.get(UNDECIDED, 0)], *self._reasons(saved),
                ["入力の記録のあるレース", noted], ["入力の記録の無いレース（前の版で書いたファイル）", len(saved) - noted],
                ["着順のあるレース", finished], ["着順のまだ無いレース", len(saved) - finished]]
        return Table(["項目", "レース数"], rows, title="記録の数")

    @staticmethod
    def _reasons(saved: list) -> list[list]:
        """型を決められなかった理由ごとの数（多い順）。"""
        reasons = Counter(_VARIABLE.sub("", bets.reason).strip() for _, bets in saved if bets.kind == UNDECIDED)
        return [[f"　理由: {reason}", count] for reason, count in reasons.most_common()]
