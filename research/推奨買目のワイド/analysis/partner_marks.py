"""高配当の買い目の組に、◎ が入っているかと、◎ の相手の印の分け方を付ける。"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: ◎ の相手にしてよい印（本番の ``今週の予想.recommended_wide.PARTNER_MARKS`` と同じ）。
PARTNER_MARKS: frozenset[str] = frozenset({"○", "▲", "△", "☆", "注"})
#: 相手の分け方の名前。
STRONG, MARKED, UNMARKED = "相手が ○▲ だけ", "相手に △☆注がいる（全部 印あり）", "相手に無印か消がいる"
_STRONG_MARKS = frozenset({"○", "▲"})
_TOP_MARK = "◎"


class PartnerMarks:
    """馬ごとの表（列 ``race_id``・``horse_no``・``mark``）から、組の表（列 ``race_id`` と馬番の ``h1``・``h2``（・``h3``））に
    ``has_top``（◎ が入っているか）・``partner``（◎ の相手の分け方。◎ が入っていない組は空）・``recommended``（◎ と印の馬だけの組か）を付ける。

    例: ◎ 3・○ 9・注 12・無印 5 なら、3-9 は ``相手が ○▲ だけ``、3-12 は ``相手に △☆注がいる（全部 印あり）``、3-5 は ``相手に無印か消がいる``、9-12 は ◎ なし。
    """

    def __init__(self, horses: pd.DataFrame) -> None:
        marks = horses.assign(mark=horses["mark"].fillna(""), race_id=horses["race_id"].astype(str))
        self._mark_of = marks.drop_duplicates(["race_id", "horse_no"]).set_index(["race_id", "horse_no"])["mark"]
        self._top_of = marks[marks["mark"] == _TOP_MARK].drop_duplicates("race_id").set_index("race_id")["horse_no"]

    def attach(self, combos: pd.DataFrame) -> pd.DataFrame:
        columns = [column for column in ("h1", "h2", "h3") if column in combos]
        race_ids = combos["race_id"].astype(str)
        top = race_ids.map(self._top_of).to_numpy()
        is_top = np.column_stack([combos[column].to_numpy() == top for column in columns])
        marks = np.column_stack([self._marks(race_ids, combos[column]) for column in columns])
        partner = np.where(is_top, _TOP_MARK, marks)
        strong = np.isin(partner, list(_STRONG_MARKS | {_TOP_MARK})).all(axis=1)
        marked = np.isin(partner, list(PARTNER_MARKS | {_TOP_MARK})).all(axis=1)
        has_top = is_top.any(axis=1)
        group = np.select([~has_top, strong, marked], ["", STRONG, MARKED], default=UNMARKED)
        return combos.assign(has_top=has_top, partner=group, recommended=has_top & marked)

    def _marks(self, race_ids: pd.Series, numbers: pd.Series) -> np.ndarray:
        index = pd.MultiIndex.from_arrays([race_ids.to_numpy(), numbers.astype(int).to_numpy()])
        return self._mark_of.reindex(index).fillna("").to_numpy()
