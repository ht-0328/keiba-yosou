"""テスト用の、発走前の板を返す偽の部品。"""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class FakeVirtualBoard:
    """``VirtualBoard.board`` と同じ形で、渡された板をそのまま返す。聞かれた rid と基準時刻を ``asked`` に残す。"""

    def __init__(self, board: pd.DataFrame, announced: str | None = "12271450") -> None:
        self._board = board
        self._announced = announced
        self.asked: list[tuple[str, datetime]] = []

    def board(self, race_id: str, as_of: datetime) -> tuple[pd.DataFrame, str | None]:
        self.asked.append((race_id, as_of))
        return self._board, (self._announced if len(self._board) else None)
