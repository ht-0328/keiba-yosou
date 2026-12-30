"""レースの型ごとの成績の表（summary/s04_race_kind.py）のテスト。作り物の馬の表だけを使う。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "notice", ANALYSIS / "summary"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import race_kind  # noqa: E402
import s04_race_kind  # noqa: E402
import top_pick  # noqa: E402


def horse(race: str, number: int, odds: float, mix: float, finish: float, win_pay: int = 0, place_pay: int = 0, mark: str = "", period: str = "作る") -> dict:
    return {"race_id": race, "race_date": "2025-01-01", "period": period, "horse_no": number, "odds": odds, "p_market": 0.8 / odds, "p_own": mix, "p_mix": mix,
            "finish": finish, "win_pay": win_pay, "place_pay": place_pay, "live_mark": mark}


def races() -> pd.DataFrame:
    """3レース。a は固い（1番が 50%）。b は混戦で、決めた方式が 2番を買った。c は混戦で見送り（決めた方式の ◎ は勝つ確率1位の 1番）。"""
    rows = [horse("a", 1, 1.8, 0.50, 1, 180, 110), horse("a", 2, 4.0, 0.30, 2, 0, 150, "◎"), horse("a", 3, 8.0, 0.20, 3, 0, 300),
            horse("b", 1, 2.5, 0.35, 2, 0, 130, "○"), horse("b", 2, 3.5, 0.33, 1, 350, 160, "◎"), horse("b", 3, 4.0, 0.32, 3, 0, 170),
            horse("c", 1, 2.5, 0.36, 3, 0, 120, "◎", "最後"), horse("c", 2, 3.0, 0.34, 2, 0, 140, period="最後"), horse("c", 3, 5.0, 0.30, 1, 500, 200, period="最後")]
    return pd.DataFrame(rows)


def chosen(table: pd.DataFrame) -> dict[str, tuple[str, int]]:
    found = s04_race_kind.typed(table)
    return {row.race_id: (row.type, row.horse_no) for row in found.itertuples()}


def test_買ったレースの本命だけが_決めた方式の買う馬になる() -> None:
    table = s04_race_kind.prepared(races(), {"a", "b"}, True)
    assert set(zip(table.loc[table["own"], "race_id"], table.loc[table["own"], "horse_no"])) == {("a", 2), ("b", 2)}
    assert not s04_race_kind.prepared(races(), {"a", "b"}, False)["own"].any()          # 買う馬を期待値で選ばない対象


def test_型ごとに本命が変わる() -> None:
    found = chosen(s04_race_kind.prepared(races(), {"a", "b"}, True))
    assert found["a"] == (race_kind.FIRM, 1)          # 固い: 買う馬（2番）でなく、勝つ確率1位
    assert found["b"] == (race_kind.EVEN, 2)          # 混戦: 買う馬
    assert found["c"] == (race_kind.EVEN, 3)          # 混戦・見送り: 期待値 1番 0.90・2番 1.02・3番 1.50


def test_通しの成績は_期間ごとと合計() -> None:
    picked = s04_race_kind.picks(s04_race_kind.prepared(races(), {"a", "b"}, True))
    rows = s04_race_kind.through(picked).set_index(["選び方", "期間"])
    mine = rows.loc[s04_race_kind.BY_TYPE]
    assert mine.loc[s04_race_kind.DECIDED, "レース"] == 2 and mine.loc[s04_race_kind.DECIDED, "単勝の回収率"] == pytest.approx((1.8 + 3.5) / 2)
    assert mine.loc[s04_race_kind.LAST, "勝率"] == 1.0 and mine.loc[top_pick.ALL, "レース"] == 3
    assert rows.loc[(top_pick.FAVORITE, top_pick.ALL), "勝率"] == pytest.approx(1 / 3)


def test_型ごとの成績は_同じレースで比べる() -> None:
    picked = s04_race_kind.picks(s04_race_kind.prepared(races(), {"a", "b"}, True))
    rows = s04_race_kind.by_type(picked).set_index(["型", "選び方", "期間"])
    assert rows.loc[(race_kind.EVEN, s04_race_kind.BY_TYPE, top_pick.ALL), "レース"] == 2
    assert rows.loc[(race_kind.EVEN, s04_race_kind.LIKELIEST, top_pick.ALL), "勝率"] == 0.0          # 混戦の2レースで、勝つ確率1位はどちらも負け
    assert rows.loc[(race_kind.FIRM, top_pick.LIVE, top_pick.ALL), "勝率"] == 0.0                     # 固いレースで、決めた方式の ◎（2番）は2着


def test_本命の単勝の成績は_型と単勝を買ったかで分ける() -> None:
    table = s04_race_kind.prepared(races(), {"a", "b"}, True, {("b", 2), ("a", 2)})
    assert set(zip(table.loc[table["single"], "race_id"], table.loc[table["single"], "horse_no"])) == {("a", 2), ("b", 2)}
    found = s04_race_kind.single_records(s04_race_kind.picks(table))
    with_single, without = found["混戦・単勝も買う"], found["混戦・単勝は買わない"]
    assert [span["name"] for span in with_single] == ["線を決めた期間", "確かめの期間"]
    assert (with_single[0]["count"], with_single[0]["rate"], with_single[1]["count"]) == (1, 3.5, 0)          # b の ◎（2番）は単勝も買った馬
    assert (without[0]["count"], without[1]["count"], without[1]["rate"]) == (0, 1, 5.0)                       # c は見送りで、◎ は期待値で選んだ 3番
    assert found["固い・単勝は買わない"][0]["count"] == 1 and found["固い・単勝も買う"][0]["count"] == 0     # a の ◎ は勝つ確率1位の 1番（単勝を買ったのは 2番）


def test_線を動かすと_型の割合が変わる() -> None:
    rows = s04_race_kind.moved(s04_race_kind.prepared(races(), {"a", "b"}, True)).set_index(["線", "期間"])
    assert rows.loc[("固い 0.30", s04_race_kind.DECIDED), "固いの割合"] == 1.0 and rows.loc[("固い 0.40", s04_race_kind.DECIDED), "固いの割合"] == 0.5
