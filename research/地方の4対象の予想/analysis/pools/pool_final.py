"""確定オッズを返す部品。予想と買い目の入力に使わない（答え合わせだけに使う）。

元DB の写し（pool_copy。9券種・地方の全レース）から引き、確定がまだ取り込まれていないレースは、記録の中の確定の断面（0B30 の9券種、0B41・0B42 の単勝・複勝・枠連・馬連）で補う。
どちらも、確定の区分のものだけを使う。複勝とワイドは下限。
"""

from __future__ import annotations

from collections.abc import Collection

import pandas as pd

import pool_paths  # noqa: F401
from pool_copy import COLUMNS, CopyOdds
from pool_layout import SOLD
from pool_shelf import RecordShelf


class FinalOdds:
    def __init__(self, shelf: RecordShelf, copy: CopyOdds | None = None) -> None:
        self._shelf, self._copy = shelf, copy or CopyOdds()

    def table(self, ticket: str, race_ids: Collection[str]) -> pd.DataFrame:
        """race_id・a・b・c・odds。どこにも無いレースは入らない。"""
        found = self._copy.table(ticket, race_ids)
        parts = [found, *(self._from_record(ticket, race_id) for race_id in sorted(set(race_ids) - set(found["race_id"])))]
        return pd.concat([part for part in parts if len(part)] or [found], ignore_index=True)

    def _from_record(self, ticket: str, race_id: str) -> pd.DataFrame:
        board = self._shelf.confirmed(race_id)
        if board is None:
            return pd.DataFrame(columns=COLUMNS)
        table = board.table(ticket)
        return table[table["state"] == SOLD].assign(race_id=race_id)[COLUMNS]
