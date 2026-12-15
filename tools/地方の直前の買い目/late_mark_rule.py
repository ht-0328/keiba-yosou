"""1レースの印（◎○▲△△☆注消）の付け方。"""

from __future__ import annotations

import pandas as pd

from .late_columns import FREE_RANK, HORSE_NO, LIKENESS, MARKET_TOP3, PAYBACK, POPULARITY, TOP3_MODEL, WIN_MODEL
from .late_marks import FOURTH_MARK, NOTE_MARK, OUT_MARK, SECOND_MARK, STAR_MARK, THIRD_MARK, TOP_MARK, LateMarks

#: ◎ のあとに、3着以内の確率の順で付ける印（○・▲・△ 2頭）。この4頭が、勝負のレースの買い目の相手になる。
ORDER_MARKS: tuple[str, ...] = (SECOND_MARK, THIRD_MARK, FOURTH_MARK, FOURTH_MARK)


class LateMarkRule:
    """- 消: 危険な人気馬（``LateDanger``）。印にも買い目にも入れない。
    - ◎: 勝負のレースは軸の馬（消 を除いた、買う馬らしさ1位。締め切りまでに買われると見た馬）。見送りのレースは、消 を除いた、勝つ確率1位の馬。
    - ○▲△△: ◎ と 消 を除いた馬の、当日の予想の 3着以内の確率の高い順（同じ確率なら馬番の若い順。確率の無い馬は入れない）。
    - ☆: 穴の候補（``LateHole``）のうち、◎○▲△△ でない馬で、予想と市場の差がいちばん大きい1頭（いるときだけ）。
    - 注: ○▲△△ の次の1頭（☆ の馬は飛ばす）。"""

    def assign(self, race: pd.DataFrame, dangers: pd.Series, holes: pd.Series, head: pd.Series, battle: bool) -> tuple[LateMarks, list[int]]:
        """印と、相手の並び（○▲△△ の馬番）。``race`` は順位の列を足した1レースぶんの表、``head`` は軸の馬の行、``battle`` は勝負のレースか。"""
        alive = race[~dangers]
        top = head if battle else alive.sort_values([WIN_MODEL, HORSE_NO], ascending=[False, True]).iloc[0]
        top_no = int(top[HORSE_NO])
        rest = alive[(alive[HORSE_NO] != top_no) & alive[TOP3_MODEL].notna()].sort_values([TOP3_MODEL, HORSE_NO], ascending=[False, True])
        order = rest[HORSE_NO].astype(int).tolist()
        opponents = order[:len(ORDER_MARKS)]
        marks = {top_no: TOP_MARK, **dict(zip(opponents, ORDER_MARKS))}
        reasons = {top_no: self._top_reason(top, battle)}
        star = self._star(race[holes & ~race[HORSE_NO].isin(marks)])
        if star is not None:
            marks[int(star[HORSE_NO])] = STAR_MARK
            reasons[int(star[HORSE_NO])] = (f"{int(star[POPULARITY])}番人気だが、3着以内の確率が同じオッズの馬より {self._points(star):.0f} ポイント高く、"
                                            f"見立ても {int(star[FREE_RANK])}位")
        note = next((no for no in order[len(ORDER_MARKS):] if no not in marks), None)
        if note is not None:
            marks[note] = NOTE_MARK
            reasons[note] = "3着以内の確率が ○▲△△ の次"
        for _, horse in race[dangers].iterrows():
            marks[int(horse[HORSE_NO])] = OUT_MARK
            reasons[int(horse[HORSE_NO])] = (f"{int(horse[POPULARITY])}番人気だが、3着以内の確率が同じオッズの馬より {-self._points(horse):.0f} ポイント低く、"
                                             f"見立ては {int(horse[FREE_RANK])}位")
        return LateMarks(marks, reasons, self._probabilities(race, TOP3_MODEL), self._probabilities(race, WIN_MODEL)), opponents

    @staticmethod
    def _probabilities(race: pd.DataFrame, column: str) -> dict[int, float]:
        """馬番 → その列の確率（確率の無い馬は入れない）。"""
        rated = race[race[column].notna()]
        return {int(no): float(probability) for no, probability in zip(rated[HORSE_NO], rated[column])}

    @staticmethod
    def _top_reason(top: pd.Series, battle: bool) -> str:
        if battle:
            return f"締め切りまでに買われると見た馬（買う馬らしさ {float(top[LIKENESS]):.2f}・戻りの見込み {float(top[PAYBACK]):.2f}）"
        return "勝つ確率がいちばん高い馬"

    def _star(self, candidates: pd.DataFrame) -> pd.Series | None:
        """穴の候補の中で、予想と市場の差がいちばん大きい馬（同じ差なら馬番の若い馬）。いなければ None。"""
        if candidates.empty:
            return None
        ranked = candidates.assign(_gap=candidates[TOP3_MODEL] - candidates[MARKET_TOP3])
        return ranked.sort_values(["_gap", HORSE_NO], ascending=[False, True]).iloc[0]

    @staticmethod
    def _points(horse: pd.Series) -> float:
        """当日の予想の 3着以内の確率 − 同じオッズの馬が実際に来た率（ポイント）。"""
        return float(horse[TOP3_MODEL] - horse[MARKET_TOP3]) * 100
