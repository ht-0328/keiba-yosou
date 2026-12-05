"""オッズの状態ごとの予想を比べた文書（Markdown）を作る。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from .bets_record import BetsRecord
from .forecast_view import ForecastView
from .gap_summary import GapSummary
from .odds_state import OddsState
from .period_outcome import PeriodOutcome
from .race_gap import RaceGap
from .state_forecasts import RECORDED, StateForecasts
from .state_shape import StateShape
from .top_mark_record import TopMarkRecord

#: 比べる組（もとにする状態, 比べる状態）。先頭は、予想し直しが通知の記録を再現できているかの確かめ。
_PAIRS: tuple[tuple[str, str], ...] = (
    (RECORDED, OddsState.NOTIFIED.label),
    (OddsState.NOTIFIED.label, OddsState.FINAL.label),
    (OddsState.NOTIFIED.label, OddsState.NOTIFIED_POOL_FREE.label),
    (OddsState.NOTIFIED_POOL_FREE.label, OddsState.FINAL.label),
)


class ComparisonReport:
    """``markdown`` は、対象のレース・予想の違い・予想の様子・◎ の成績・買い方ごとの成績を、この順に並べた文書を返す。
    中身は JV-Data から作った数なので、Git の対象外（``reports/``）にだけ書く。"""

    def __init__(self, outcome: PeriodOutcome) -> None:
        self._outcome = outcome

    def markdown(self, forecasts: StateForecasts) -> str:
        sections = [self._scope(forecasts), self._gaps(forecasts), self._shapes(forecasts), self._top_marks(forecasts),
                    self._changed_top_marks(forecasts), self._bets(forecasts)]
        return "\n\n".join(section for section in sections if section) + "\n"

    def _scope(self, forecasts: StateForecasts) -> str:
        days = sorted({race.day for race in forecasts.races})
        period = f"{days[0]}〜{days[-1]}（{len(days)} 日）" if days else "なし"
        missing = "・".join(f"{label} {count}" for label, count in forecasts.missing.items()) or "なし"
        return (f"# 発走前と確定のオッズの食い違い: 比べた結果\n\n- 対象: 対象のレース（通知が発走の直前に予想し、確定のオッズが届いているレース）のうち、どの状態の予想もそろった "
                f"{len(forecasts.races)} レース。開催日 {period}。\n- 予想の無いレース（状態ごと。まだ予想し直していないレースと、予想できなかったレース）: {missing}。\n"
                f"- 精算はどの状態も確定の払戻。「確定」の状態の買い目は、実際には買えない（確かめの上での成績）。\n"
                f"- レースの数が少ないので、回収率の良し悪しはこの表だけでは言えない。印がどれだけ替わるかと、確率がどれだけ動くかを見る。")

    def _gaps(self, forecasts: StateForecasts) -> str:
        rows = [GapSummary().row(f"{base} → {other}", self._race_gaps(forecasts, base, other))
                for base, other in _PAIRS if forecasts.of(base) and forecasts.of(other)]
        return _section("予想の違い（同じレースの2つの状態）", rows,
                        "1行めは、予想し直しが通知の記録を再現できているかの確かめ（同じ材料なら、ほぼ同じ印と確率になるはず）。"
                        "確率の差は絶対値の平均、単勝オッズのずれは比の対数の絶対値の平均（0.1 なら約1割）。")

    def _shapes(self, forecasts: StateForecasts) -> str:
        rows = [StateShape().row(label, [ForecastView(forecast) for forecast in found]) for label, found in forecasts.by_state.items()]
        return _section("予想の様子（状態ごと）", rows, "「1着の確率と市場のずれ」は、モデルの1着の確率と単勝オッズから見た勝率の比の対数の絶対値の平均。")

    def _top_marks(self, forecasts: StateForecasts) -> str:
        record = TopMarkRecord(self._outcome)
        rows = [record.row(label, found) for label, found in forecasts.by_state.items()]
        return _section("◎ の成績（状態ごと）", rows, "単勝・複勝は ◎ を 1点 100円ずつ買ったときの回収率。")

    def _changed_top_marks(self, forecasts: StateForecasts) -> str:
        """通知のときと確定で ◎ が替わったレースだけの、◎ の成績。"""
        base, other = OddsState.NOTIFIED.label, OddsState.FINAL.label
        if not forecasts.of(base) or not forecasts.of(other):
            return ""
        changed = [index for index, gap in enumerate(self._race_gaps(forecasts, base, other)) if not gap.same_top]
        record = TopMarkRecord(self._outcome)
        rows = [record.row(label, [forecasts.of(label)[index] for index in changed]) for label in (base, other)]
        return _section("◎ が替わったレースだけの ◎ の成績（通知のとき と 確定）", rows,
                        "同じレースで、通知のときの ◎ と、確定のオッズで選んだ ◎ のどちらが来たか。")

    def _bets(self, forecasts: StateForecasts) -> str:
        record = BetsRecord(self._outcome)
        rows = [row for label, found in forecasts.by_state.items() for row in record.rows(label, found)]
        return _section("買い方ごとの成績（状態ごと）", rows, "道具「その日の結果」と同じ買い方・同じ精算。「実際に買う買い目」は通知の記録にだけ入る。")

    @staticmethod
    def _race_gaps(forecasts: StateForecasts, base: str, other: str) -> list[RaceGap]:
        return [RaceGap.of(ForecastView(one), ForecastView(two)) for one, two in zip(forecasts.of(base), forecasts.of(other))]


def _section(title: str, rows: Sequence[dict[str, Any]], note: str) -> str:
    """見出し・表・注の1段。行が無ければ空。"""
    if not rows:
        return ""
    return f"## {title}\n\n{pd.DataFrame(rows).to_markdown(index=False)}\n\n{note}"
