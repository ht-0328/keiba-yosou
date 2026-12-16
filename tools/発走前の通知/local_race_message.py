"""保存してある地方の1レースの予想（predict の JSON）と直前の買い目（型・印・買い目）から、通知の文と添付する表の画像を作る。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from 今週の予想.forecast_columns import (
    HORSE_NAME,
    HORSE_NO,
    MARK,
    MARKET_TOP3,
    PLACE_VALUE,
    PROBABILITY,
    WIN_ODDS,
    WIN_PROBABILITY,
    WIN_VALUE,
)
from 今週の予想.mark_rule import MARK_ORDER

from 地方の直前の買い目.late_bet_file import LateBetFile
from 地方の直前の買い目.late_bets import BATTLE, STAKE, LateBets

from 高知ファイナルの買い目.final_bet_file import FinalBetFile
from 高知ファイナルの買い目.final_bets import STAKE as FINAL_STAKE
from 高知ファイナルの買い目.final_bets import FinalBets

from 発走前の通知.local_expectation import LocalExpectation
from 発走前の通知.local_forecast_store import LocalForecastStore
from 発走前の通知.local_marks import LocalMarks
from 発走前の通知.race_frames import RaceFrames
from 発走前の通知.race_jockeys import RaceJockeys
from 発走前の通知.local_race_card import BETS_LABEL, LocalRaceCard
from 発走前の通知.mark_lines import MarkLines
from 発走前の通知.race_image import RaceImage
from 発走前の通知.local_race_schedule import LocalRaceSchedule
from 発走前の通知.race_notice import RaceNotice
from 発走前の通知.race_styles import RaceStyles
from 発走前の通知.scheduled_race import ScheduledRace
from 発走前の通知.tendencies import Tendencies

#: predict の表の列名 → 通知の全頭の表の列名。
_COLUMNS: dict[str, str] = {
    "馬番": HORSE_NO,
    "馬名": HORSE_NAME,
    "単勝オッズ": WIN_ODDS,
    "オッズから見た3着以内率": MARKET_TOP3,
    "複勝の期待値": PLACE_VALUE,
    "1着になる確率": WIN_PROBABILITY,
    "単勝の期待値": WIN_VALUE,
    "3着以内に入る確率": PROBABILITY,
}
#: 当日の時点の見出し（predict の title に入る言葉）。
RACE_DAY = "当日"
#: 高知ファイナルの買い目の見出し。荒れる前提の専用の予想で、勝負のレースの買い目とは別の買い方。
KOCHI_FINAL_LABEL = "高知ファイナルの予想（荒れる前提・確かめ中）"


class LocalRaceMessage:
    """流れは中央と同じ順（消 → 型 → 印 → 買い目 → 見送り）で、決めるのは道具「地方の直前の買い目」（``LateFlow``。発走前の予想が
    ``<rid>.直前.json`` に書いたものを読むだけ）。印は ``LocalMarks``（流れの印。無ければ予想の確率だけで付ける）。
    文は 見出し・期待度（``LocalExpectation``。勝負のレースの線への近さの点数の S・A・B・C。当日の時点だけ）・
    その日の馬場の傾向（``tendencies``。先に終わった同じ芝ダのレースがあれば）・印の付いた馬（``MarkLines``。馬ごとに人気を添える）・
    買い目（勝負のレースは 単勝 ◎・馬単 ◎→○・3連単 ◎→○→▲△△・ワイド ◎−○・馬連 ◎−○・3連複 ◎−○−▲△△。
    見送りのレースは「なし」と理由。当日の時点だけ）にし、
    高知のその日の最終レース「ファイナルレース」には、高知ファイナルの買い目（道具「高知ファイナルの買い目」。荒れる前提の専用の予想の印と全券種の買い目。
    ``<rid>.高知ファイナル.json`` を読むだけ。時点を問わず出す）を最後に足す。
    全頭の表は画像（``RaceImage``。推定脚質の列は ``styles``。見出しに期待度の札）にして添付する。画像は ``reports/発走前の通知/地方/<開催日>/<rid>.png`` に置く。"""

    def __init__(self, store: LocalForecastStore | None = None, schedule: LocalRaceSchedule | None = None,
                 marks: LocalMarks | None = None, frames: RaceFrames | None = None,
                 image: RaceImage | None = None,
                 tendencies: Tendencies | None = None, styles: RaceStyles | None = None, jockeys: RaceJockeys | None = None) -> None:
        self._store = store or LocalForecastStore()
        self._schedule = schedule or LocalRaceSchedule()
        self._marks = marks or LocalMarks()
        self._frames = frames or RaceFrames()
        self._image = image or RaceImage()
        self._tendencies = tendencies
        self._styles = styles
        self._jockeys = jockeys or RaceJockeys()
        self._late = LateBetFile()
        self._kochi_final = FinalBetFile()

    def build(self, rid: str) -> RaceNotice:
        forecast = self._store.load(rid)
        if forecast is None:
            raise LookupError(f"予想の結果がありません（{rid}）")
        race = self._find(rid)
        tendency = self._tendencies.of(rid, race.venue) if self._tendencies and race else None
        card = self.card(forecast, race, self._frames.read(rid),
                         tendency.text() if tendency else "", self._styles.read(rid) if self._styles else {},
                         self._late.read(self._store.late_path(rid)), self._kochi_final.read(self._store.kochi_final_path(rid)),
                         self._jockeys.read(rid))
        path = self._store.image_path(rid)
        self._image.draw(card).save(path)
        return RaceNotice(self.describe(card), (path,))

    def marked(self, forecast: dict[str, Any], late: LateBets | None = None) -> pd.DataFrame:
        """predict の JSON の全頭に印を付け、印の順（◎○▲△☆注消、最後に無印）に並べた表。"""
        return self._ordered(self._marks.assign(self._table(forecast), late))

    def card(self, forecast: dict[str, Any], race: ScheduledRace | None, frames: Mapping[int, int],
             tendency: str = "",
             styles: Mapping[int, str] | None = None, late: LateBets | None = None,
             kochi_final: FinalBets | None = None, jockeys: Mapping[int, str] | None = None) -> LocalRaceCard:
        """predict の JSON（``columns``・``rows``・``title``）・レース一覧の行・直前の買い目から、通知の中身を組む。
        前日の時点は、直前の買い目（型・印・買い目）を使わない。"""
        title = str(forecast.get("title", ""))
        race_day = self._race_day(forecast)
        late = late if race_day else None
        timing = f"{RACE_DAY}の時点" if race_day else "前日の時点（馬体重が届く前なのでオッズだけ）"
        return LocalRaceCard(heading=f"{race.venue} {race.number}R" if race else title, name=race.name if race else "",
                             post=f"{race.post:%H:%M} 発走" if race else "", timing=timing, race_day=race_day, table=self.marked(forecast, late),
                             frames=dict(frames), tendency=tendency, styles=dict(styles or {}), jockeys=dict(jockeys or {}),
                             expectation=LocalExpectation.of(late) if race_day else LocalExpectation.not_race_day(),
                             late=late, kochi_final=kochi_final)

    def describe(self, card: LocalRaceCard) -> str:
        """通知の文: 見出し・期待度・馬場の傾向（あれば）・印の付いた馬（1つの印につき1行。馬ごとに人気）・買い目（当日の時点）。"""
        return "\n".join([f"**{card.title}** 地方の予想・{card.timing}", card.expectation.text(), *([card.tendency] if card.tendency else []),
                          *MarkLines(popularity=True).lines(card.table), *self.bet_lines(card), *self.kochi_final_lines(card.kochi_final)])

    @staticmethod
    def bet_lines(card: LocalRaceCard) -> list[str]:
        """買い目の行: 勝負のレースは見出し（型・1点の金額・合計）と 券種ごとの行（6行）、それ以外は「なし（理由）」。
        直前の買い目のファイルが無ければ何も出さない。"""
        late = card.late
        if late is None:
            return []
        if late.empty:
            return [f"{BETS_LABEL}: なし（{card.bet_reason}）"]
        heading = f"{BETS_LABEL}（型: {BATTLE}・1点 {STAKE}円・合計 {late.points}点 {late.points * STAKE:,}円）:"
        return [heading, *(f"- {line}" for line in card.bet_lines)]

    @staticmethod
    def kochi_final_lines(bets: FinalBets | None) -> list[str]:
        """高知ファイナルの買い目の行: 見出し（1点の金額と合計）と、印・券種ごとの組。出せなければ「なし（理由）」。ファイルが無ければ何も出さない。"""
        if bets is None:
            return []
        if bets.empty:
            return [f"{KOCHI_FINAL_LABEL}: なし（{bets.reason}）"]
        return [f"{KOCHI_FINAL_LABEL}（1点 {FINAL_STAKE}円・合計 {bets.points}点 {bets.yen:,}円）:", *(f"- {line}" for line in bets.lines())]

    @staticmethod
    def _race_day(forecast: dict[str, Any]) -> bool:
        return RACE_DAY in str(forecast.get("title", ""))

    @staticmethod
    def _table(forecast: dict[str, Any]) -> pd.DataFrame:
        frame = pd.DataFrame(forecast["rows"], columns=forecast["columns"])
        return frame[list(_COLUMNS)].rename(columns=_COLUMNS)

    @staticmethod
    def _ordered(table: pd.DataFrame) -> pd.DataFrame:
        """印の順（◎○▲△☆注消、最後に無印）。同じ印の中は 3着以内の確率の高い順。"""
        order = table[MARK].map({mark: index for index, mark in enumerate(MARK_ORDER)}).fillna(len(MARK_ORDER))
        return table.assign(_order=order).sort_values(["_order", PROBABILITY], ascending=[True, False]).drop(columns="_order")

    def _find(self, rid: str) -> ScheduledRace | None:
        day = f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}"
        return next((race for race in self._schedule.read(day) if race.rid == rid), None)
