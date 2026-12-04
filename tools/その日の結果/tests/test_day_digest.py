"""DayDigest（その日の合計を Discord の文にする）のテスト。値は架空。"""

from __future__ import annotations

from datetime import date

from その日の結果.day_digest import DayDigest
from その日の結果.day_tables import DayTables
from その日の結果.race_result import RaceResult
from その日の結果.tests.test_race_result import FINISHES, _forecast, _Payouts

DAY = date(2026, 11, 28)


def test_買った買い方は1行ずつ_買わなかった買い方は1行にまとめる() -> None:
    results = [(_forecast(), RaceResult(_forecast(), FINISHES, _Payouts(), {})),
               (_forecast(), RaceResult(_forecast(), [], _Payouts(known=False), {}))]
    text = DayDigest().text(DAY, results, DayTables().build(DAY, results)[1])
    lines = text.splitlines()
    assert lines[0] == "**2026-11-28 中央の成績**（結果の届いたレース 1／予想のあるレース 2・結果待ち 1）"
    assert lines[1] == "◎: 1着 1・2着 0・3着 0・着外 0"
    assert "実際に買う買い目: 1レース中 1レース的中　1,600円 → 4,200円（回収率 262.5%・収支 +2,600円）" in lines
    assert "印の買い目（AI だけ）: 1レース中 1レース的中　5,000円 → 20,000円（回収率 400.0%・収支 +15,000円）" in lines
    assert lines[-1].startswith("買わなかった買い方: ") and "実際に買う買い目" not in lines[-1]


def test_全部の結果が届いていれば_結果待ちは書かない() -> None:
    results = [(_forecast(), RaceResult(_forecast(), FINISHES, _Payouts(), {}))]
    heading = DayDigest().text(DAY, results, DayTables().build(DAY, results)[1]).splitlines()[0]
    assert heading == "**2026-11-28 中央の成績**（結果の届いたレース 1／予想のあるレース 1）"
