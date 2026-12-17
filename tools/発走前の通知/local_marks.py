"""地方の通知の全頭の表に印を付ける。"""

from __future__ import annotations

import pandas as pd

from 今週の予想.forecast_columns import HORSE_NO, MARK, MARK_REASON, PLACE_VALUE, POPULARITY, PROBABILITY, WIN_ODDS, WIN_PROBABILITY, WIN_VALUE
from 今週の予想.mark_rule import NO_MARK, NOTE_MARK, TOP_MARK

from 地方の直前の買い目.late_bets import LateBets
from 地方の直前の買い目.late_marks import LateMarks

#: ◎ のあとに、3着以内の確率の順で付ける印（○・▲・△ 2頭）。
_ORDER_MARKS: tuple[str, ...] = ("○", "▲", "△", "△")
#: ◎ にしない人気（1番人気。流れ ``LateRule`` と同じ）。
_FAVORITE = 1


class LocalMarks:
    """印は、道具「地方の直前の買い目」の流れ（消 → 人気の割れ具合 → 軸 → 型 → 印 → 買い目。``LateFlow``）が決めたものを、そのまま付ける。
    そのとき、表の確率（3着以内 ``PROBABILITY``・勝つ ``WIN_PROBABILITY``）と期待値（複勝 ``PLACE_VALUE``・単勝 ``WIN_VALUE``）も、
    流れが印を決めるのに使った予想の値に置き換える（流れは、学んだときと同じ作りの予想の確率を使うので、predict の表の値とは少し違う。
    置き換えないと、印の並びと表の数字が食い違って見える）。
    単勝オッズと人気も、流れが使った値（買い目を決めたオッズの断面の値。``LateNotes.inputs``）に置き換える。predict の表の単勝オッズは
    元DB の断面のもので、流れが使った時系列オッズの断面と時刻がずれることがあるので、置き換えないと、人気・支持・◎ の候補と表の人気が食い違う。
    流れの入力に無い馬（取消として除いた馬など）は、人気を空にする。入力の記録の無いファイル（前の版で書いたもの）は、表の単勝オッズから人気を作る。
    流れの印が無いレース（馬体重が届く前の前日の時点・時系列オッズが取れなかった・材料不足 など）は、予想の確率だけで付ける:
    ◎ = 1番人気を除いた、勝つ確率がいちばん高い馬（流れと同じで、1番人気は ◎ にしない）、○▲△△ = ◎ を除いた 3着以内の確率の高い順、
    注 = その次の1頭。消 と ☆ は、直前の材料が要るので付けない。
    どちらの場合も、人気（``POPULARITY``。同じオッズは同じ人気）の列を足す（通知の文で、印の馬に人気を添える）。"""

    def assign(self, table: pd.DataFrame, late: LateBets | None) -> pd.DataFrame:
        """``table``（predict の全頭の表）に、人気（``POPULARITY``）・印（``MARK``。無印は ``NO_MARK``）・印の理由（``MARK_REASON``）の列を足す。"""
        table = table.assign(**{POPULARITY: pd.to_numeric(table[WIN_ODDS], errors="coerce").rank(method="min")})
        numbers = pd.to_numeric(table[HORSE_NO], errors="coerce")
        if late is None or late.marks is None:
            marks, reasons = self._plain(table)
            return table.assign(**{MARK: numbers.map(marks).fillna(NO_MARK), MARK_REASON: numbers.map(reasons).fillna("")})
        flow = late.marks
        marked = self._flow_values(self._flow_market(table, numbers, late), numbers, flow)
        return marked.assign(**{MARK: numbers.map(flow.marks).fillna(NO_MARK), MARK_REASON: numbers.map(flow.reasons).fillna("")})

    @staticmethod
    def _flow_market(table: pd.DataFrame, numbers: pd.Series, late: LateBets) -> pd.DataFrame:
        """単勝オッズと人気を、流れが使った値に置き換えた表。入力の記録が無ければそのまま。"""
        horses = (late.notes.inputs or {}).get("馬", []) if late.notes is not None else []
        if not horses:
            return table
        odds = {int(horse["馬番"]): float(horse["単勝オッズ"]) for horse in horses}
        popularity = {int(horse["馬番"]): float(horse["人気"]) for horse in horses}
        return table.assign(**{WIN_ODDS: numbers.map(odds).fillna(table[WIN_ODDS]), POPULARITY: numbers.map(popularity)})

    @staticmethod
    def _flow_values(table: pd.DataFrame, numbers: pd.Series, flow: LateMarks) -> pd.DataFrame:
        """確率と期待値を、流れの予想の値に置き換えた表。流れに値の無い馬は、predict の値のまま。
        複勝の期待値は 3着以内の確率に比例させ、単勝の期待値は 勝つ確率 × 単勝オッズ にする。"""
        top3 = numbers.map(flow.top3).fillna(table[PROBABILITY])
        win = numbers.map(flow.win).fillna(table[WIN_PROBABILITY])
        place_value = table[PLACE_VALUE] * (top3 / table[PROBABILITY]).where(table[PROBABILITY] > 0, 1.0)
        win_value = (win * table[WIN_ODDS]).where(numbers.isin(flow.win), table[WIN_VALUE])
        return table.assign(**{PROBABILITY: top3, WIN_PROBABILITY: win, PLACE_VALUE: place_value.round(3), WIN_VALUE: win_value.round(3)})

    @staticmethod
    def _plain(table: pd.DataFrame) -> tuple[dict[int, str], dict[int, str]]:
        """予想の確率だけで付ける印と理由。馬番や確率の無い馬には付けない。1番人気しか残らなければ、その馬を ◎ にする。"""
        rated = table[table[HORSE_NO].notna() & table[WIN_PROBABILITY].notna()]
        if rated.empty:
            return {}, {}
        others = rated[rated[POPULARITY] != _FAVORITE]
        top = int((others if len(others) else rated).sort_values([WIN_PROBABILITY, HORSE_NO], ascending=[False, True]).iloc[0][HORSE_NO])
        rest = rated[rated[HORSE_NO] != top].sort_values([PROBABILITY, HORSE_NO], ascending=[False, True])
        order = rest[HORSE_NO].astype(int).tolist()
        marks = {top: TOP_MARK, **dict(zip(order, _ORDER_MARKS))}
        reasons = {top: "1番人気を除いて、勝つ確率がいちばん高い馬"}
        if len(order) > len(_ORDER_MARKS):
            note = order[len(_ORDER_MARKS)]
            marks[note] = NOTE_MARK
            reasons[note] = "3着以内の確率が ○▲△△ の次"
        return marks, reasons
