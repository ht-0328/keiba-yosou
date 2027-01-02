"""1開催日のレースごとに、発走前の入力だけで帯狙いの買い目を決めて記録する。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

import pandas as pd

from 帯狙い.virtual_board import VirtualBoard
from 帯狙い.virtual_combos import VirtualCombos
from 帯狙い.virtual_picker import VirtualPicker
from 帯狙い.virtual_rules import BLEND_WEIGHTS, DAY_BUDGET_YEN, MARGIN, STAGE_WEIGHTS, STRATEGIES, VirtualStrategy
from 帯狙い.virtual_store import VirtualStore
from 帯狙い.virtual_win_picks import VirtualWinPicks
from 帯狙い.virtual_win_report import WIN_PICKS

#: 記録の版。項目を変えたら上げる（3: 単勝の見立てに、全部の馬の確率を足した）。
RECORD_VERSION = 3
#: 障害のレースの見分け（予想の見出しのコースの頭）と、買い目を決められる予想の時点。
_JUMP, _ON_THE_DAY = "障", "当日"
#: 対象から外す理由の言い方。
NOT_FLAT, NOT_ON_THE_DAY, LATE_FORECAST = "障害のレース", "当日の予想が無い", "予想が発走のあとに作られた"
NO_BOARD, NO_MATERIAL = "発走前の3連単の板が無い", "予想に1着の確率か市場の見立てが無い"
#: 買わない理由の言い方。
BELOW_LINE, NO_TICKET, DAY_FULL, NOT_FOLLOWED = "1レースの帯の確率が線に届かない", "買える組が無い", "1日の上限に届いた", "元の買い方が買わない"
NO_SCORE = "そのレースの点数が無い"


class VirtualRecorder:
    """保存してある予想（今週の予想の JSON）と、その予想を作った時刻に見えていた3連単の板から、買い方ごとの買い目を決めて ``VirtualStore`` に書く。

    使う入力は、予想を作った時刻までに発表された値だけ（板は ``VirtualBoard`` が基準時刻で絞る）。着順・払戻・確定オッズは読まない。
    買い方「段」は、置き場所にある馬ごとの点数（``VirtualStore.scores``。オッズを使わない点数）も使う。点数の無いレースでは「段」だけ買わない。
    帯狙いとは別に、通常の予想に点数を足した単勝の見立て（``VirtualWinPicks``。研究の H36）も、同じ記録に残す（点数の無いレースは None）。
    もう記録のあるレースは飛ばす（上書きしない）。1日の上限は、買い方ごとに、発走時刻が先のレースの記録の金額を足して数える。
    対象から外れたレースは、発走時刻を過ぎてから理由を記録する（発走の前は、あとで当日の予想や板が届くので、記録せずに次の回を待つ）。
    ``now`` は記録した時刻を返す関数（発走の前に記録したかを残す）。
    """

    def __init__(self, store: VirtualStore, board: VirtualBoard, now: Callable[[], datetime] = datetime.now) -> None:
        self._store = store
        self._board = board
        self._now = now
        self._combos, self._picker, self._win_picks = VirtualCombos(), VirtualPicker(), VirtualWinPicks()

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
            "段の重み": list(STAGE_WEIGHTS.get(post.year, ())),
        }
        reason, board, announced = self._ready(forecast, post, made)
        if reason:
            return {**record, "対象外の理由": reason}, None
        try:
            scores = self._scores(forecast)
            combos = self._combos.build(forecast, board, scores)
        except LookupError:
            return {**record, "対象外の理由": NO_MATERIAL}, None
        record |= {"板の発表時刻": announced, "板の組の数": len(combos), "対象外の理由": "", "買い方": self._bets(forecast, combos, post),
                   WIN_PICKS: self._win_picks.picks(forecast, scores)}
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
            if strategy.source not in combos.columns:
                bets[strategy.name] = {"買う": False, "買わない理由": NO_SCORE, "1レースの帯の確率": 0.0, "金額": 0, "買い目": []}
                continue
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

    def _scores(self, forecast: dict[str, Any]) -> pd.DataFrame | None:
        """そのレースの馬ごとの点数（その日の点数が無いか、そのレースの行が無ければ None）。"""
        scores = self._store.scores(forecast["header"]["日付"])
        if scores is None:
            return None
        rows = scores[scores["race_id"].astype(str) == str(forecast["rid"])]
        return rows if len(rows) else None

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
