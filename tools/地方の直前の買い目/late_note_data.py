"""期間の、通知が書いた直前の買い目（記録つき）と、確定着順・精算をまとめて読む。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from 共通 import db

from .late_bets import LateBets
from .late_payouts import LatePayouts
from .late_settlement import COLUMNS, LateSettlement
from .repository import FinishRepository
from .saved_late_bets import DEFAULT_FOLDER, SavedLateBets

_FINISH_COLUMNS = ("race_id", "horse_no", "finish")


@dataclass(frozen=True)
class LateNoteData:
    """``saved`` は（レースID, 直前の買い目）を開催日・レースID の順に、``finishes`` は確定着順（``race_id``・``horse_no``・``finish``。着順の付いた馬だけ）、
    ``settled`` は勝負のレースの精算（1頭1行。``LateSettlement``）。記録の成績の表（``notes.py``）が使う。"""

    saved: list[tuple[str, LateBets]]
    finishes: pd.DataFrame
    settled: pd.DataFrame

    @classmethod
    def read(cls, day_from: str, day_to: str, *, folder: Path = DEFAULT_FOLDER, db_path: Path | None = None) -> LateNoteData:
        """``day_from``〜``day_to``（YYYY-MM-DD。両端を含む）。買い目のファイルが無ければ、元DB を開かずに空を返す。"""
        saved = SavedLateBets(folder).read(day_from, day_to)
        if not saved:
            return cls([], pd.DataFrame(columns=list(_FINISH_COLUMNS)), pd.DataFrame(columns=list(COLUMNS)))
        first, last = saved[0][0][:8], saved[-1][0][:8]
        with db.open_db(db_path, default=db.LOCAL) as con:
            finishes = FinishRepository(con).load(first, last)
            settlement = LateSettlement(LatePayouts.load(con, first, last))
        picks = [(rid, pick) for rid, bets in saved for pick in bets.picks]
        return cls(saved, finishes.assign(race_id=finishes["race_id"].astype(str)), settlement.settle(picks))

    @property
    def finished(self) -> set[str]:
        """着順のあるレースの ID。"""
        return set(self.finishes["race_id"])

    def finish_of(self) -> dict[tuple[str, int], int]:
        """（レースID, 馬番）→ 確定着順。"""
        return {(str(row.race_id), int(row.horse_no)): int(row.finish) for row in self.finishes.itertuples()}
