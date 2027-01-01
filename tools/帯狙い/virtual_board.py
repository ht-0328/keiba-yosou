"""ある時刻に見えていた、3連単の全部の組のオッズ（発走前の板）と払戻を、元DB から読む。"""

from __future__ import annotations

from datetime import date, datetime

import duckdb
import pandas as pd

from 共通.as_of_view import AsOfView

from yosou.shared.betting import TicketType
from yosou.shared.repository import AnnouncedTicketOddsRepository, PayoutRepository, RaceDayRange

from 今週の予想.input_times_repository import InputTimesRepository

#: 入力の発表時刻の表での、3連単のオッズの名前。
_TRIFECTA_TIME = "3連単のオッズ"


class VirtualBoard:
    """元DB（読み取り専用の接続）から読む。

    - ``board``: 基準時刻までに発表された、締め切り前の3連単のいちばん新しい断面（列 ``combo``・``odds``）と、その発表時刻。
      基準時刻より後に届いた値は見ない（``AsOfView``）。締め切り前の断面が無ければ空の表と None（確定オッズでは代えない）。
    - ``payouts``: その日の3連単の払戻（列 ``race_id``・``combo``・``yen``。100円あたり）。
    """

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self._con = con

    def board(self, race_id: str, as_of: datetime) -> tuple[pd.DataFrame, str | None]:
        view = AsOfView(self._con, as_of).install()
        try:
            board = AnnouncedTicketOddsRepository(self._con, TicketType.TRIFECTA).read(race_id)
            announced = InputTimesRepository(self._con).read(race_id).get(_TRIFECTA_TIME)
        finally:
            view.remove()
        return board, announced

    def payouts(self, day: date) -> pd.DataFrame:
        return PayoutRepository(self._con, TicketType.TRIFECTA).read(RaceDayRange(day, day))
