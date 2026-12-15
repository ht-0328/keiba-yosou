"""1レースの印から、買い目を組んで締め切り前のオッズを付ける。"""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from yosou.shared.betting import BRACKET, TicketType, ticket_kind
from yosou.shared.combo_value import BracketBlendWeights, ComboBlendWeights, ComboExpectedValue
from yosou.shared.repository import FrameRepository, RaceDayRange

from 今週の予想.bracket_value_picker import BracketValuePicker
from 今週の予想.combo_value_picker import ComboValuePicker
from 今週の予想.forecast_columns import HORSE_NO, WIN_VALUE_BAND
from 今週の予想.high_payout_picker import HighPayoutPicker
from 今週の予想.mark_ticket_values import MarkTicketValues
from 今週の予想.mark_tickets import COLUMNS, ODDS, RULE, VALUE, MarkTickets
from 今週の予想.race_boards import RaceBoards
from 今週の予想.ticket_rules import BRACKET_VALUE_RULE, COMBO_VALUE_RULES, STAKES_RULES
from 今週の予想.torigami_filter import DROPPED, TorigamiFilter

#: 結果の辞書の鍵（買い目1点）。
TICKET_KEYS: tuple[str, ...] = ("rule", "ticket_type", "combo", "horses", "label", "stake_units", "value", "probability", "odds", "dropped")
#: 結果の辞書に入れる、買い目のオッズの時刻の説明。
ODDS_NOTE_KNOWN = "締め切り前のオッズ（取り込んだ時点のもの）"
ODDS_NOTE_UNKNOWN = "オッズが無いので、期待値とトリガミは出ない"


class ForecastTickets:
    """印を付けた1レースの表（``MarkRule.assign`` の戻り値）から、印のルールの買い目（``MarkTickets``。設計書「買うレースと買い目を決める」08 の 2）を組み、
    締め切り前のオッズ（``AnnouncedTicketOddsRepository``）で組の確率とトリガミ（``TorigamiFilter``）を付けて、JSON にできる辞書の並びにする。

    オッズの無い時点（木曜）は、買い目は組むがオッズ・期待値・トリガミは付かない（複勝と、期待値で絞る3連単・3連複は0点になる）。
    枠順がまだ無く馬番の分からない馬がいるレース（木曜の出走馬名表）は、買い目を組めないので0点。
    当日の予想（``race_day``）では、実際に買う組の期待値の買い目（``COMBO_VALUE_RULES`` の採用したもの。``ComboValuePicker``）も、
    締め切り前のオッズの板で組を選んで足す。重み（``weights``。モデルの置き場所の ``combo_blend.json``）が無ければ足さない。
    枠連の組の期待値の買い目（``BRACKET_VALUE_RULE``。``BracketValuePicker``）も、馬連・3連単・枠連の締め切り前の板と枠番で選んで足す
    （重み ``bracket_weights``。``bracket_blend.json`` が無ければ足さない）。
    平地の重賞（``graded``）の当日の予想では、重賞の買い目の候補（``STAKES_RULES``。組の期待値が線以上の3連複と3連単を、期待値の高い順に
    候補の数まで）も同じ板と重みで選んで足す。買う組（消 の馬を含む組を除いて、点数まで）は ``StakesComboPick`` が選ぶ。候補なのでトリガミは確かめない。
    当日の予想では、全レースで出す印の買い目（単勝・馬連・馬単・3連単。``MARK_VALUE_LABELS``）に、組の期待値と同じ出し方の期待値を付ける（``MarkTicketValues``）。
    当日の予想では、高配当の買い目（``HIGH_PAYOUT_LABELS``。``HighPayoutPicker``。予想「高配当の組が当たるかを予想」の確率 × オッズが線以上の、
    高配当の線以上の組）も、締め切り前の5券種の板で選んで足す。学習済みモデルが無ければ（``high_payout`` を渡さないか、``ready`` が偽）足さない。
    単独で買う買い目なので、トリガミの確かめはしない（``TorigamiFilter`` の ``exempt``）。
    組の期待値の買い目と高配当の買い目の ``probability`` は、組の確率（期待値 ÷ オッズ）。
    締め切り前の板は、1レースにつき券種ごとに1回だけ読む（``RaceBoards``）。
    1点は ``TICKET_KEYS`` の鍵を持つ。``combo`` は組番（馬番を2桁ずつ）、``horses`` は馬番の並び、``label`` は人が読む並び
    （着順を区別する券種は ``3→1→8``、順不同は ``1-3-8``）、``dropped`` は外した理由（空なら買う）。
    """

    def __init__(self, weights: dict[TicketType, ComboBlendWeights] | None = None,
                 bracket_weights: BracketBlendWeights | None = None, high_payout: HighPayoutPicker | None = None) -> None:
        self._tickets = MarkTickets()
        self._value = ComboExpectedValue()
        self._torigami = TorigamiFilter()
        self._picker = ComboValuePicker(tuple(rule for rule in COMBO_VALUE_RULES if rule.adopted), weights or {})
        self._bracket = BracketValuePicker(BRACKET_VALUE_RULE, bracket_weights)
        self._stakes = ComboValuePicker(STAKES_RULES, weights or {})
        self._mark_values = MarkTicketValues(weights or {})
        self._high_payout = high_payout or HighPayoutPicker(None, None)

    def high_payout_conditions(self) -> dict[str, Any]:
        """高配当の買い目の決まり（``HighPayoutPicker.conditions``。予想の結果の JSON に残す）。"""
        return self._high_payout.conditions()

    def build(self, con: duckdb.DuckDBPyConnection, race_id: str, marked: pd.DataFrame, band: str | None,
              odds_known: bool, race_day: bool = False, graded: bool = False) -> list[dict[str, Any]]:
        if marked[HORSE_NO].isna().any():
            return []
        race = marked.assign(race_id=race_id, race_date=pd.Timestamp(f"{race_id[:4]}-{race_id[4:6]}-{race_id[6:8]}"), fold="",
                             **{WIN_VALUE_BAND: band})
        tickets = self._tickets.build(race)
        boards = RaceBoards(con, race_id)
        if odds_known and race_day:
            tickets = pd.concat([tickets, self._combo_value(con, race_id, race, graded, boards)], ignore_index=True)
            tickets = self._mark_values.attach(tickets, race, boards.many(self._mark_values.needed()))
            # 高配当の買い目は印の買い目の期待値を付けたあとに足す（買い方の名前が違うので、ほかの買い目の期待値は変わらない）
            tickets = _joined([tickets, self._high_payout_picks(race, boards)])
        if tickets.empty:
            return []
        if odds_known:
            tickets[ODDS] = self._odds(boards, tickets)
            tickets = self._torigami.apply(tickets)
        else:
            tickets[ODDS] = np.nan
            tickets[DROPPED] = ""
        tickets["probability"] = self._value.probability(tickets[VALUE], tickets[ODDS])
        return [self._row(ticket) for _, ticket in tickets.iterrows()]

    def _high_payout_picks(self, race: pd.DataFrame, boards: RaceBoards) -> pd.DataFrame:
        """高配当の買い目（学習済みモデルが無ければ、板も複勝オッズも読まずに 0点）。"""
        if not self._high_payout.ready:
            return self._high_payout.pick(race, {})
        return self._high_payout.pick(race, boards.many(self._high_payout.needed()), boards.place_odds())

    def _combo_value(self, con: duckdb.DuckDBPyConnection, race_id: str, race: pd.DataFrame, graded: bool, race_boards: RaceBoards) -> pd.DataFrame:
        """組の期待値で選ぶ買い目と、枠連の組の期待値の買い目と、重賞なら重賞の買い目の候補（締め切り前のオッズの板から）。板の無い券種は 0点。"""
        wanted = (*self._picker.needed(), *((TicketType.QUINELLA, TicketType.TRIFECTA) if self._bracket.ready else ()),
                  *(self._stakes.needed() if graded else ()))
        boards = race_boards.many(wanted)
        parts = [self._picker.pick(race, boards), *([self._stakes.pick(race, boards)] if graded else [])]
        if self._bracket.ready:
            bracket_board = race_boards.of(BRACKET)
            day = pd.Timestamp(f"{race_id[:4]}-{race_id[4:6]}-{race_id[6:8]}").date()
            frames = FrameRepository(con).read(RaceDayRange(day, day))
            parts.append(self._bracket.pick(race, boards, bracket_board, frames[frames["race_id"].astype(str) == race_id]))
        return _joined(parts)

    def _odds(self, boards: RaceBoards, tickets: pd.DataFrame) -> pd.Series:
        """券種ごとに締め切り前のオッズを読み、組番で引く。"""
        odds = pd.Series(np.nan, index=tickets.index)
        for label, group in tickets.groupby("ticket_type", sort=False):
            board = boards.of(ticket_kind(label))
            lookup = dict(zip(board["combo"].astype(str), board["odds"].astype(float), strict=True))
            odds.loc[group.index] = group["combo"].map(lookup)
        return odds

    def _row(self, ticket: pd.Series) -> dict[str, Any]:
        ticket_type = ticket_kind(ticket["ticket_type"])
        combo = str(ticket["combo"])
        # 枠連の組番は枠の番号を1桁ずつ並べた2文字、ほかは馬番を2桁ずつ。枠連の horses は枠の番号の並び
        width = 1 if ticket_type is BRACKET else 2
        horses = [int(combo[at:at + width]) for at in range(0, len(combo), width)]
        joiner = "→" if ticket_type.spec.is_ordered else "-"
        return {
            "rule": ticket[RULE], "ticket_type": ticket_type.label, "combo": combo, "horses": horses, "label": joiner.join(map(str, horses)),
            "stake_units": float(ticket["stake_units"]), "value": _plain(ticket[VALUE]), "probability": _plain(ticket["probability"]),
            "odds": _plain(ticket[ODDS]), "dropped": str(ticket[DROPPED]),
        }


def _joined(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """空でない買い目の表をつなぐ（全部が空なら、列だけの空の表）。"""
    kept = [part for part in parts if not part.empty]
    return pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=list(COLUMNS))


def _plain(value: Any) -> float | None:
    """欠損値は None、ほかは Python の float（JSON のため）。"""
    return None if value is None or pd.isna(value) else float(value)
