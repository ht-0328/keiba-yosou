"""ForecastView・RaceGap・GapSummary・StateShape（予想の違いと様子の数え方）のテスト。値は架空。"""

from __future__ import annotations

import math

import pytest

from 発走前と確定のオッズの食い違い.analysis.forecast_view import ForecastView
from 発走前と確定のオッズの食い違い.analysis.gap_summary import GapSummary
from 発走前と確定のオッズの食い違い.analysis.race_gap import RaceGap
from 発走前と確定のオッズの食い違い.analysis.state_shape import StateShape

from .samples import MARKS, forecast

#: ◎ と ○ が入れ替わり、消が無くなった印。
SWAPPED = {**MARKS, 1: "○", 2: "◎", 5: "－"}
#: ◎ が △ に下がり、△ だった馬が ◎ になった印。
DROPPED = {**MARKS, 1: "△", 4: "◎"}


def test_予想から_印と本命の値を取り出す() -> None:
    view = ForecastView(forecast(scale=1.5, grade="S", pool_free=True))
    assert view.top() == 1 and view.danger() == 5 and view.grade == "S" and view.pool_free
    assert view.marks() == {"◎": [1], "○": [2], "▲": [3], "△": [4]}, "消と無印は印に数えない"
    assert view.leading() == {1, 2, 3} and view.day == "2024-04-06" and not view.skipped
    assert ForecastView(forecast(grade="見送り")).skipped
    assert view.top_odds() == pytest.approx(3.0) and view.top_value() == pytest.approx(0.26 * 3.0)
    # 見本の市場の勝率は小数3桁に丸めてあるので、丸める前の式とは少しだけ違う
    expected = sum(abs(math.log((0.3 - 0.04 * number) / (0.4 / number))) for number in MARKS) / len(MARKS)
    assert view.market_gap() == pytest.approx(expected, abs=5e-3)


def test_同じ予想どうしは_違いが無い() -> None:
    gap = RaceGap.of(ForecastView(forecast()), ForecastView(forecast()))
    assert gap.same_top and gap.same_danger and (gap.same_marks, gap.marks) == (4, 4)
    assert gap.top3_gap == 0 and gap.win_gap == 0 and gap.odds_gap == 0
    assert gap.top_stays_leading and gap.same_leading and gap.same_grade and gap.same_skip and gap.top_odds_move == 0


def test_印が替わり_オッズが動いた予想は_違いを数える() -> None:
    gap = RaceGap.of(ForecastView(forecast()), ForecastView(forecast(marks=SWAPPED, scale=1.2)))
    assert not gap.same_top and not gap.same_danger and (gap.same_marks, gap.marks) == (2, 4)
    assert gap.odds_gap == pytest.approx(math.log(1.2), abs=1e-3) and gap.top3_gap == 0
    assert gap.top_stays_leading and gap.same_leading, "◎ と ○ が入れ替わっても、上位の印の3頭は同じ"
    assert gap.top_odds_move == pytest.approx(math.log(1.2), abs=1e-3), "もとの ◎（馬番1）のオッズが 1.2倍になった"


def test_本命が上位の印から外れた予想と_期待度の違う予想を見分ける() -> None:
    dropped = RaceGap.of(ForecastView(forecast()), ForecastView(forecast(marks=DROPPED, grade="S")))
    assert not dropped.same_top and not dropped.top_stays_leading and not dropped.same_leading
    assert not dropped.same_grade and dropped.same_skip, "A と S は期待度が違うが、どちらも見送りではない"
    skipped = RaceGap.of(ForecastView(forecast()), ForecastView(forecast(grade="見送り")))
    assert not skipped.same_grade and not skipped.same_skip
    no_top = RaceGap.of(ForecastView(forecast(marks={1: "－", 2: "－"})), ForecastView(forecast()))
    assert not no_top.top_stays_leading and no_top.top_odds_move is None, "◎ の無い予想は、動きを数えない"


def test_違いの並びを1行にまとめる() -> None:
    same = RaceGap.of(ForecastView(forecast()), ForecastView(forecast()))
    moved = RaceGap.of(ForecastView(forecast()), ForecastView(forecast(marks=SWAPPED, scale=1.2)))
    row = GapSummary().row("通知のとき → 確定", [same, moved])
    assert row["レース"] == 2 and row["◎ が同じ"] == "50.0%" and row["印が同じ（◎○▲△☆注）"] == "75.0%" and row["消が同じ"] == "50.0%"
    assert row["単勝オッズのずれ"] == pytest.approx(math.log(1.2) / 2, abs=1e-3)
    assert GapSummary().row("空", [])["◎ が同じ"] == "-"


def test_本命と期待度の替わり方を1行にまとめる() -> None:
    same = RaceGap.of(ForecastView(forecast()), ForecastView(forecast()))
    dropped = RaceGap.of(ForecastView(forecast()), ForecastView(forecast(marks=DROPPED, scale=1.2, grade="見送り")))
    row = GapSummary().shift_row("通知のとき → 確定", [same, dropped])
    assert row["レース"] == 2 and row["もとの ◎ が相手の ◎○▲ に入る"] == "50.0%" and row["◎○▲ の3頭が同じ"] == "50.0%"
    assert row["期待度が同じ"] == "50.0%" and row["見送りかどうかが同じ"] == "50.0%"
    assert row["もとの ◎ の単勝オッズの動き"] == pytest.approx(math.log(1.2) / 2, abs=1e-3)
    assert GapSummary().shift_row("空", [])["期待度が同じ"] == "-"


def test_状態の予想の様子を1行にまとめる() -> None:
    views = [ForecastView(forecast(scale=5.0, grade="S")), ForecastView(forecast(grade="見送り", pool_free=True))]
    row = StateShape().row("確定", views)
    assert row["レース"] == 2 and row["券種なしのモデル"] == 1
    assert row["◎ の単勝オッズ（平均）"] == pytest.approx(6.0) and row["◎ の期待値が 1.00 以上"] == 1
    assert row["期待度 S"] == 1 and row["期待度 見送り"] == 1 and row["期待度 A"] == 0
