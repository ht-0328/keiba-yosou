"""今の決まりと候補案の差の95%区間（同じ開催日のレースをまとめて選び直す）。"""

from __future__ import annotations

from datetime import date

import pandas as pd

from 共通.bootstrap_interval import BootstrapInterval

#: 区間の幅（95%）。
CONFIDENCE = 0.95


class PairedInterval:
    """``of`` は、行ごとの（開催日, 今の分母, 今の分子, 候補の分母, 候補の分子）から、候補の比（分子の合計 ÷ 分母の合計）− 今の比 の
    95%区間（下限, 上限）を返す。同じ日のレースは馬場や天気が共通なので、開催日ごとにまとめて選び直す（``BootstrapInterval``）。

    - 回収率の差: 分母 = 投資、分子 = 払戻。
    - 的中率の差: 分母 = 買ったら 1、分子 = 当たったら 1。
    - 誤差（Brier）の差: 分母 = 1、分子 = （確率 − 結果）の2乗。
    どちらかの分母の合計が 0 か、行が無ければ None。区間が 0 をまたげば、差は偶然と区別できない。

    例: 3日ぶんの行で、今の回収率 80%・候補 95% なら差は +0.15。区間が −0.20〜+0.50 なら、まだ決められない。
    """

    def of(self, rows: list[tuple[date, float, float, float, float]]) -> tuple[float, float] | None:
        if not rows:
            return None
        table = pd.DataFrame(rows, columns=["day", "stake", "payout", "other_stake", "other_payout"])
        low, high = BootstrapInterval(confidence=CONFIDENCE).difference(table["day"], table["stake"], table["payout"],
                                                                         table["other_stake"], table["other_payout"])
        return None if low != low or high != high else (low, high)
