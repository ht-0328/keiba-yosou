"""保存してある中央の1レースの予想から、通知の文（見出し・レースの型と実際にやること・印・型ごとの買い目）と添付（表の画像・全頭の予想根拠）を作る。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from 共通 import db

from 今週の予想.corrected_win import corrected_win
from 今週の予想.forecast_columns import HORSE_NAME, HORSE_NO, MARK, MARK_REASON, PLACE_VALUE, POPULARITY, PROBABILITY, WIN_ODDS, WIN_VALUE
from 今週の予想.forecast_store import ForecastStore
from 今週の予想.mark_rule import MARK_ORDER, NO_MARK, OUT_MARK
from 今週の予想.typed_forecast import TypedForecast

from 発走前の通知.folders import CENTRAL_FOLDER
from 発走前の通知.jra_race_card import JraRaceCard
from 発走前の通知.mark_lines import MarkLines
from 発走前の通知.race_frames import RaceFrames
from 発走前の通知.race_jockeys import RaceJockeys
from 発走前の通知.race_image import RaceImage
from 発走前の通知.race_notice import RaceNotice
from 発走前の通知.race_schedule import RaceSchedule
from 発走前の通知.race_styles import RaceStyles
from 発走前の通知.scheduled_race import ScheduledRace
from 発走前の通知.tendencies import Tendencies

#: 表の列（予想の JSON の馬の鍵と同じ名前）。印の理由は文の ◎ の行に添える。人気は文の印の行に添える（画像には出さない）。
_COLUMNS: tuple[str, ...] = (MARK, HORSE_NO, HORSE_NAME, WIN_ODDS, POPULARITY, PROBABILITY, PLACE_VALUE, WIN_VALUE, MARK_REASON)
#: 当日の時点（予想の JSON の timing）。
_RACE_DAY = "当日"
#: 表の並びを決めるための、作業用の列の名前。
_ORDER = "_order"


class RaceMessage:
    """文は 見出し・レースの型と実際にやること（``TypedForecast.type_line``。自信あり → 的中狙い・荒れる → 高配当狙い・混戦 → 期待値狙い。
    買い目の出ないレースは、狙いの代わりに「見送り」。画像の見出しの札も同じ）・
    その日の馬場の傾向（``tendencies``。先に終わった同じ芝ダのレースがあれば）・型ごとの印（``TypeMarks``。◎ は買う馬、○▲△△ は見立て
    （オッズを見ない予想）の順、☆ は荒れるのレースの穴馬、消 は見立ての低い人気馬。1つの印につき1行で、馬ごとに人気を添え、◎・☆・消 の行には理由を添える）・
    型ごとの買い目（``TypeBets``。印からだけ組む。ただし3連複が超荒れの見込みのレースの超荒れの買い目は、穴の馬と消を除いた全頭も使う。
    買い方が2つ以上なら買い方ごとに1行。買わないレースは「なし」と理由）。
    消 の決まりに当たる馬に買い目のために ◎ か ○ を付けたレースは、印のあとに注意の1行を添える。
    出す買い目は型ごとの買い目だけで、印と関係なく組を選ぶ買い方（公開ルールの単勝・期待値の買い目・印の買い目・推奨買目・高配当の買い目・
    荒れる型の馬単）は通知に出さない（予想の JSON には残るので、道具「その日の結果」の表では数えられる）。
    表の「単勝の期待値」は、文と同じ計算（直した1着の確率 × 単勝オッズ）にそろえる。型を判定できないレース（当日でない予想など）は、前からの印を出して買い目は「なし」。
    ◎ の理由・近走は、添付の全頭の予想根拠で見る。
    添付は、全頭の表の画像（``RaceImage``。推定脚質の列は ``styles``。``reports/発走前の通知/中央/<開催日>/<rid>.png``）と、``ForecastStore`` が書いた
    全頭の予想根拠（``<rid>.md``。あれば）。"""

    def __init__(self, store: ForecastStore | None = None, schedule: RaceSchedule | None = None, frames: RaceFrames | None = None,
                 image: RaceImage | None = None, folder: Path = CENTRAL_FOLDER, tendencies: Tendencies | None = None,
                 styles: RaceStyles | None = None, jockeys: RaceJockeys | None = None) -> None:
        self._store = store or ForecastStore()
        self._schedule = schedule or RaceSchedule()
        self._frames = frames or RaceFrames(default=db.JRA)
        self._image = image or RaceImage()
        self._folder = Path(folder)
        self._tendencies = tendencies
        self._styles = styles
        self._jockeys = jockeys or RaceJockeys(default=db.JRA)

    def build(self, rid: str) -> RaceNotice:
        forecast = self._store.load(rid)
        if forecast is None:
            raise LookupError(f"予想の結果がありません（{rid}）")
        race = self._find(rid)
        tendency = self._tendencies.of(rid, race.venue) if self._tendencies and race else None
        card = self.card(forecast, race, self._frames.read(rid), tendency.text() if tendency else "",
                         self._styles.read(rid) if self._styles else {}, self._jockeys.read(rid))
        path = self.image_path(rid)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._image.draw(card).save(path)
        reasons = self._store.reasons_path(rid)
        return RaceNotice(self.describe(card), (path, reasons) if reasons.is_file() else (path,))

    def image_path(self, rid: str) -> Path:
        return self._folder / f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}" / f"{rid}.png"

    def card(self, forecast: dict[str, Any], race: ScheduledRace | None, frames: Mapping[int, int], tendency: str = "",
             styles: Mapping[int, str] | None = None, jockeys: Mapping[int, str] | None = None) -> JraRaceCard:
        """予想の JSON（``horses``・``tickets``・``public_rule``・配当率・時点）とレース一覧の行から、通知の中身を組む。"""
        typed = TypedForecast.of(forecast)
        timing = str(forecast.get("timing", ""))
        return JraRaceCard(heading=f"{race.venue} {race.number}R" if race else str(forecast["title"]),
                           name=race.name if race else "", post=f"{race.post:%H:%M} 発走" if race else "",
                           timing=f"{timing}の時点", race_day=timing == _RACE_DAY, type_text=typed.type_line(),
                           table=self._table(forecast, typed), frames=dict(frames),
                           bet=typed.bets.shown, bet_parts=typed.bets.parts, bet_yen=typed.bets.yen, bet_reason=typed.bets.reason,
                           tendency=tendency, styles=dict(styles or {}), jockeys=dict(jockeys or {}), type_badge=typed.aim,
                           caution=typed.caution, bet_note=typed.bet_note())

    def describe(self, card: JraRaceCard) -> str:
        """通知の文: 見出し・レースの型と実際にやること・馬場の傾向（あれば）・印の付いた馬（1つの印につき1行）・危険な人気馬の注意（あれば）・
        型ごとの買い目（買い方が1つなら1行。2つ以上なら、見出しの行の下に買い方ごとに1行）・印の無い馬が買い目に入っているときの注（あれば）。"""
        lines = [f"**{card.title}** 中央の予想・{card.timing}", card.type_text, *([card.tendency] if card.tendency else []),
                 *MarkLines(popularity=True).lines(card.table), *([card.caution] if card.caution else []), card.bet_line,
                 *([card.bet_note] if card.bet_note else [])]
        return "\n".join(lines)

    def _table(self, forecast: dict[str, Any], typed: TypedForecast) -> pd.DataFrame:
        """全頭の表。型を判定できたレースは型ごとの印の順（◎○▲△、最後に無印）、できないレースは前からの印の順。"""
        return self._typed_table(forecast, typed) if typed.marks else self._marked_table(forecast)

    @staticmethod
    def _typed_table(forecast: dict[str, Any], typed: TypedForecast) -> pd.DataFrame:
        """型ごとの印を付けた表。印の付いた馬は ``TypedForecast.marks`` の並び（◎○▲△☆注消）、無印は 3着以内の確率の高い順。
        ◎・☆・消 の行に、その印を付けた理由を添える。単勝の期待値は、文（買い目の理由）と同じ 直した1着の確率 × 単勝オッズ にする。"""
        place = {number: index for index, number in enumerate(typed.marks)}
        fixed = corrected_win(forecast)
        rows = [{**{column: horse.get(column) for column in _COLUMNS}, MARK: typed.marks.get(_number(horse), NO_MARK),
                 WIN_VALUE: _fixed_value(horse, fixed),
                 MARK_REASON: typed.reasons.get(_number(horse)),
                 _ORDER: place.get(_number(horse), len(place))}
                for horse in forecast["horses"]]
        table = pd.DataFrame(rows, columns=[*_COLUMNS, _ORDER])
        return table.sort_values([_ORDER, PROBABILITY], ascending=[True, False]).drop(columns=_ORDER)

    @staticmethod
    def _marked_table(forecast: dict[str, Any]) -> pd.DataFrame:
        """前からの印の順（◎○▲△☆注消、最後に無印）。同じ印の中は 3着以内の確率の高い順。危険な人気馬でない消（前の版の予想）は無印にする。"""
        rows = [{**{column: horse.get(column) for column in _COLUMNS},
                 MARK: NO_MARK if horse["mark"] == OUT_MARK and not horse.get("is_danger") else horse["mark"]}
                for horse in forecast["horses"]]
        table = pd.DataFrame(rows, columns=list(_COLUMNS))
        order = table[MARK].map({mark: index for index, mark in enumerate(MARK_ORDER)}).fillna(len(MARK_ORDER))
        return table.assign(**{_ORDER: order}).sort_values([_ORDER, PROBABILITY], ascending=[True, False]).drop(columns=_ORDER)

    def _find(self, rid: str) -> ScheduledRace | None:
        day = f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}"
        return next((race for race in self._schedule.read(day) if race.rid == rid), None)


def _fixed_value(horse: dict[str, Any], fixed: Mapping[int, float]) -> float | None:
    """直した1着の確率 × 単勝オッズ。どちらかが無い馬は、予想の JSON の単勝の期待値のまま。"""
    number, odds = _number(horse), horse.get(WIN_ODDS)
    if number in fixed and isinstance(odds, (int, float)):
        return fixed[number] * float(odds)
    return horse.get(WIN_VALUE)


def _number(horse: dict[str, Any]) -> int | None:
    """馬番（枠順がまだ無い木曜の予想の馬は None）。"""
    return int(horse[HORSE_NO]) if horse.get(HORSE_NO) is not None else None
