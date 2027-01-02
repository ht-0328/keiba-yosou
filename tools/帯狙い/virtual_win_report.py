"""通常の予想に点数を足した単勝の見立て（仮想）の成績の表を作る。"""

from __future__ import annotations

from typing import Any

from 共通.render import Table

from 帯狙い.virtual_rules import UNIT_YEN, WIN_VALUE_LINE
from 帯狙い.virtual_win_picks import PLAIN, PLUS

#: 記録と精算の中の、単勝の見立ての項目の名前。
WIN_PICKS = "単勝の見立て"


class VirtualWinReport:
    """``table`` は、精算の済んだレースの単勝の見立てを、見立て（予想・予想＋点数）× 買い方（◎・期待値の馬）ごとに数えた表を返す。

    どの行も 100円ずつ買ったつもりの成績（レースの上限・1日の上限は当てない。帯狙いの財布とは別に数える）。
    見立ての無い記録（点数の無いレース・前の版の記録）は数えない。
    """

    def table(self, records: list[dict[str, Any]], settlements: dict[str, dict[str, Any]]) -> Table:
        settled = [settlements[record["rid"]][WIN_PICKS] for record in records
                   if record.get(WIN_PICKS) and settlements.get(record["rid"], {}).get(WIN_PICKS)]
        rows = []
        for name in (PLAIN, PLUS):
            tops = [item[name]["◎"] for item in settled]
            valued = [horse for item in settled for horse in item[name]["期待値の馬"]]
            rows.append(self._row(name, "◎（いちばん確率の高い馬）", len(settled), tops))
            rows.append(self._row(name, f"期待値 {WIN_VALUE_LINE} 以上の馬", len(settled), valued))
        return Table.from_records(rows, title="通常の予想に点数を足した単勝の見立て（仮想。100円ずつ。実際には買っていない）",
                                  note=f"精算の済んだ、見立てのあるレース {len(settled)}。「予想」は保存してある当日の予想の1着の確率、"
                                       "「予想＋点数」はそれにオッズを使わない点数（1着の段）を足した確率。オッズは予想を作った時刻の単勝オッズ、払戻は確定。")

    @staticmethod
    def _row(name: str, kind: str, races: int, bets: list[dict[str, Any]]) -> dict[str, Any]:
        back = sum(bet["払戻"] for bet in bets)
        return {"見立て": name, "買い方": kind, "レース": races, "買った頭数": len(bets), "的中": sum(bet["払戻"] > 0 for bet in bets),
                "的中率": round(sum(bet["払戻"] > 0 for bet in bets) / len(bets), 3) if bets else None,
                "投資": len(bets) * UNIT_YEN, "払戻": back, "回収率": round(back / (len(bets) * UNIT_YEN), 3) if bets else None}
