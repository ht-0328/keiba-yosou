"""1つのレースの、ある時点に見えていた全券種のオッズ（レコード種別ごとに1つの断面）。"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

import pool_paths  # noqa: F401
from pool_layout import LAYOUTS, SOLD
from pool_slip import OddsSlip

EMPTY = pd.DataFrame({"a": pd.Series(dtype=np.int8), "b": pd.Series(dtype=np.int8), "c": pd.Series(dtype=np.int8), "odds": pd.Series(dtype=float),
                      "odds_high": pd.Series(dtype=float), "rank": pd.Series(dtype=np.int16), "state": pd.Series(dtype=str)})


class OddsBoard:
    def __init__(self, slips: Mapping[str, OddsSlip]) -> None:
        """``slips`` はレコード種別 → 断面。"""
        self._slips = dict(slips)

    @property
    def tickets(self) -> tuple[str, ...]:
        """記録があって、発売されている券種。"""
        return tuple(name for name, layout in LAYOUTS.items() if layout.spec in self._slips and layout.is_sold(self._slips[layout.spec].record))

    def slip(self, ticket: str) -> OddsSlip | None:
        """その券種の入ったレコード（発表時刻・取った時刻・ファイルを見るとき）。記録が無ければ None。"""
        return self._slips.get(LAYOUTS[ticket].spec)

    def table(self, ticket: str) -> pd.DataFrame:
        """その券種の組ごとの表（a・b・c・odds・odds_high・rank・state）。記録が無い券種と、発売の無い券種は空。"""
        if ticket not in self.tickets:
            return EMPTY.copy()
        layout = LAYOUTS[ticket]
        return layout.table([self._slips[layout.spec].record]).drop(columns="row")

    def horses(self) -> pd.DataFrame:
        """単勝と複勝を馬ごとに並べた表（horse_no・win・place_low・place_high）。払戻の見込みの部品（pool_payout）に渡す形。"""
        win = self.table("単勝").rename(columns={"a": "horse_no", "odds": "win"})[["horse_no", "win"]]
        place = self.table("複勝").rename(columns={"a": "horse_no", "odds": "place_low", "odds_high": "place_high"})[["horse_no", "place_low", "place_high"]]
        return win.merge(place, on="horse_no", how="left")

    def pairs(self, ticket: str) -> pd.DataFrame:
        """オッズのある組だけの表（a・b・odds）。枠連と馬連を、払戻の見込みの部品に渡す形。"""
        table = self.table(ticket)
        return table.loc[table["state"] == SOLD, ["a", "b", "odds"]].reset_index(drop=True)
