"""1開催日のレースごとに、発走前の入力だけで帯狙いの買い目を決めて記録する。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

import pandas as pd

from 帯狙い.virtual_board import VirtualBoard
from 帯狙い.virtual_combos import VirtualCombos
from 帯狙い.virtual_picker import VirtualPicker
from 帯狙い.virtual_rules import BLEND_WEIGHTS, DAY_BUDGET_YEN, MARGIN, STRATEGIES, VirtualStrategy
from 帯狙い.virtual_store import VirtualStore

#: 記録の版。項目を変えたら上げる。
RECORD_VERSION = 1
#: 障害のレースの見分け（予想の見出しのコースの頭）と、買い目を決められる予想の時点。
_JUMP, _ON_THE_DAY = "障", "当日"
#: 対象から外す理由の言い方。
NOT_FLAT, NOT_ON_THE_DAY, LATE_FORECAST = "障害のレース", "当日の予想が無い", "予想が発走のあとに作られた"
NO_BOARD, NO_MATERIAL = "発走前の3連単の板が無い", "予想に1着の確率か市場の見立てが無い"
#: 買わない理由の言い方。
BELOW_LINE, NO_TICKET, DAY_FULL, NOT_FOLLOWED = "1レースの帯の確率が線に届かない", "買える組が無い", "1日の上限に届いた", "元の買い方が買わない"


class VirtualRecorder:
    """保存してある予想（今週の予想の JSON）と、その予想を作った時刻に見えていた3連単の板から、買い方ごとの買い目を決めて ``VirtualStore`` に書く。

    使う入力は、予想を作った時刻までに発表された値だけ（板は ``VirtualBoard`` が基準時刻で絞る）。着順・払戻・確定オッズは読まない。
    もう記録のあるレースは飛ばす（上書きしない）。1日の上限は、買い方ごとに、発走時刻が先のレースの記録の金額を足して数える。
    対象から外れたレースは、発走時刻を過ぎてから理由を記録する（発走の前は、あとで当日の予想や板が届くので、記録せずに次の回を待つ）。
    ``now`` は記録した時刻を返す関数（発走の前に記録したかを残す）。
    """

    def __init__(self, store: VirtualStore, board: VirtualBoard, now: Callable[[], datetime] = datetime.now) -> None:
        self._store = store
        self._board = board
        self._now = now
        self._combos, self._picker = VirtualCombos(), VirtualPicker()

    def record_day(self, forecasts: list[dict[str, Any]]) -> int:
        """1開催日の予想の並びを、発走時刻の順に記録する。新しく書いた記録の数を返す。"""
        written = 0
        for forecast in sorted(forecasts, key=lambda item: (_post(item), item["rid"])):
            if self._store.has_record(forecast["rid"]):
                continue
            record, board = self._record(forecast)
            if record["対象外の理由"] and not record["発走を過ぎて記録したか"]:
                continue
            self._store.write_record(record, board)
            written += 1
        return written

    def _record(self, forecast: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame | None]:
        post, made = _post(forecast), datetime.fromisoformat(forecast["made_at"])
        now = self._now()
        record: dict[str, Any] = {
            "版": RECORD_VERSION, "rid": forecast["rid"], "開催日": forecast["header"]["日付"], "発走時刻": post.isoformat(timespec="minutes"),
            "記録した時刻": now.isoformat(timespec="seconds"), "発走を過ぎて記録したか": now >= post,
            "予想を作った時刻": forecast["made_at"], "予想の版": forecast.get("version"), "予想の時点": forecast.get("timing"),
            "発走の何分前の予想か": round((post - made).total_seconds() / 60, 1), "余裕": MARGIN, "重み": list(BLEND_WEIGHTS),
        }
        reason, board, announced = self._ready(forecast, post, made)
        if reason:
            return {**record, "対象外の理由": reason}, None
        try:
            combos = self._combos.build(forecast, board)
        except LookupError:
            return {**record, "対象外の理由": NO_MATERIAL}, None
        record |= {"板の発表時刻": announced, "板の組の数": len(combos), "対象外の理由": "", "買い方": self._bets(forecast, combos, post)}
        return record, combos

    def _ready(self, forecast: dict[str, Any], post: datetime, made: datetime) -> tuple[str, pd.DataFrame | None, str | None]:
        """対象から外す理由（対象なら空の文字）と、予想を作った時刻に見えていた板・その発表時刻。"""
        if str(forecast["header"].get("コース", "")).startswith(_JUMP):
            return NOT_FLAT, None, None
        if forecast.get("timing") != _ON_THE_DAY:
            return NOT_ON_THE_DAY, None, None
        if made >= post:
            return LATE_FORECAST, None, None
        board, announced = self._board.board(forecast["rid"], made)
        return (NO_BOARD, None, None) if board.empty else ("", board, announced)

    def _bets(self, forecast: dict[str, Any], combos: pd.DataFrame, post: datetime) -> dict[str, dict[str, Any]]:
        spent = self._spent(forecast["header"]["日付"], post)
        bets: dict[str, dict[str, Any]] = {}
        for strategy in sorted(STRATEGIES, key=lambda item: item.follows is not None):
            tickets = self._picker.pick(combos, strategy)
            chance, cost = float(tickets["probability"].sum()), int(tickets["stake"].sum())
            reason = self._skip_reason(strategy, chance, cost, spent.get(strategy.name, 0), bets)
            bets[strategy.name] = {
                "買う": not reason, "買わない理由": reason, "1レースの帯の確率": round(chance, 6), "金額": cost if not reason else 0,
                "買い目": [] if reason else [
                    {"組": row.combo, "オッズ": row.odds, "金額": int(row.stake), "確率": round(row.probability, 7), "期待値": round(row.value, 3)}
                    for row in tickets.itertuples()],
            }
        return bets

    @staticmethod
    def _skip_reason(strategy: VirtualStrategy, chance: float, cost: int, spent: int, bets: dict[str, dict[str, Any]]) -> str:
        if cost == 0:
            return NO_TICKET
        if strategy.follows is not None and not bets[strategy.follows]["買う"]:
            return NOT_FOLLOWED
        if strategy.line is not None and chance < strategy.line:
            return BELOW_LINE
        return DAY_FULL if spent + cost > DAY_BUDGET_YEN else ""

    def _spent(self, day: str, post: datetime) -> dict[str, int]:
        """その日の、発走時刻が先のレースで、買い方ごとにもう使った金額。"""
        spent: dict[str, int] = {}
        for record in self._store.records(day):
            if datetime.fromisoformat(record["発走時刻"]) >= post:
                continue
            for name, bet in record.get("買い方", {}).items():
                spent[name] = spent.get(name, 0) + int(bet["金額"])
        return spent


def _post(forecast: dict[str, Any]) -> datetime:
    """発走時刻（予想の見出しの 日付 と 発走）。"""
    return datetime.fromisoformat(f"{forecast['header']['日付']}T{forecast['header']['発走']}:00")
