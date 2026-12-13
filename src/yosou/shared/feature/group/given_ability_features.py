"""M. 馬の力の材料を、作ってある表から付ける。"""

from __future__ import annotations

import pandas as pd

from ..entry_records import EntryRecords

#: 出走の行と、作ってある表を突き合わせる鍵（1レースの表なので、馬で突き合わせる）。
HORSE_KEY = "horse_id"


class GivenAbilityFeatures:
    """M. 馬の力の材料を作り直さずに、同じレースで先に作ってある表の値をそのまま付ける。

    ``HorseAbilityFeatures`` は、過去の全出走を読んで材料を作るので、1レースでも時間がかかる。同じレースを同じ時点で予測する
    別の予想（全頭の当日の予想）が先に作っていれば、値は同じなので、その表を受け取って付けるだけにする。
    ``table`` は1レースの表（1行 = 1頭。列は ``HORSE_KEY`` と ``columns``）。表に無い馬の行は欠損値。
    """

    def __init__(self, columns: tuple[str, ...], table: pd.DataFrame) -> None:
        self._columns = list(columns)
        horses = table.assign(**{HORSE_KEY: table[HORSE_KEY].astype(str)}).drop_duplicates(HORSE_KEY)
        self._by_horse = horses.set_index(HORSE_KEY)[self._columns]

    def build(self, records: EntryRecords) -> pd.DataFrame:
        entries = records.entries
        return self._by_horse.reindex(entries[HORSE_KEY].astype(str).to_numpy()).set_axis(entries.index)
