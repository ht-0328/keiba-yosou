"""予測に使う単勝オッズを、出走の行に反映する。"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from ..feature import as_numbers


class AnnouncedOddsApplier:
    """渡された「馬番 → 単勝オッズ」で、単勝オッズ（``win_odds``）を置き換える。渡された中に無い馬は、欠損値にする。

    渡すのは、利用者が手で入れたオッズか、締め切り前のオッズ（時系列オッズ）から作ったもの。
    渡された中に無い馬に出走の行の値を残すと、終わったレースを予測し直すときに、渡された馬は締め切り前のオッズ・残りの馬は確定オッズ、
    という実際には無かった組み合わせになる（発走の前は、出走の行に単勝オッズは入っていない）。それを避けるため、無い馬は欠損値にする。
    何も渡されなければ（締め切り前のオッズが DB に無いレース）、出走の行の値のまま（終わったレースなら確定オッズ）。
    発走の前に見えていた値だけで予測し直すときは、先に基準時刻を入れる（``共通.as_of_view.AsOfView``。出走の行の確定オッズも見えなくなる）。

    例: 出走の行が 1番 5.0倍・2番 9.0倍で、``{1: 4.0}`` を渡すと、1番 4.0倍・2番は欠損値。
    """

    def apply(self, entries: pd.DataFrame, odds: Mapping[int, float] | None) -> pd.DataFrame:
        """``odds`` が無ければ ``entries`` をそのまま返す。行の並びと index は変えない。"""
        if not odds:
            return entries
        by_horse_no = {float(horse_no): float(value) for horse_no, value in odds.items()}
        return entries.assign(win_odds=as_numbers(entries["horse_no"]).map(by_horse_no))
