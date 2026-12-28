"""古いオッズで決めたときの成績を数える部品（届いた発表の選び方・断面の差し替え・書き込みの守り・買い目の比べ方・合計）の確かめ。合成データだけ。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1] / "analysis"
sys.path[:0] = [str(ROOT), str(ROOT / "audit")]

import a16_old_south as south  # noqa: E402
import a19_old_tables as tables  # noqa: E402
import a20_old_report as written  # noqa: E402
import a22_arrivals_now as arrivals  # noqa: E402
import base  # noqa: E402
import odds  # noqa: E402
import old_bets  # noqa: E402
import old_odds  # noqa: E402
import old_scores  # noqa: E402
import old_south  # noqa: E402
import write_guard  # noqa: E402

LOST = old_odds.NEVER
POST = 900          # 15:00 発走


def record(minute: int, kind: str = "1", mark: str = "") -> bytes:
    """断面のまね（データ区分・開催日・発表の月日時分だけ）。"""
    body = bytearray(b" " * 40)
    body[2:3], body[11:19], body[27:35] = kind.encode(), b"20261228", f"1228{minute // 60:02d}{minute % 60:02d}".encode()
    return bytes(body) + mark.encode()


def test_5分おきに届く版は_1分おきの時期なら決まった分の発表だけが残る() -> None:
    times = np.arange(880, 896)
    assert times[old_odds.arrivals(times, 0) != LOST].tolist() == [880, 885, 890, 895]
    assert times[:-1][old_odds.arrivals(times[:-1], 4) != LOST].tolist() == [884, 889, 894]
    assert (old_odds.arrivals(times, None) == times).all()


def test_もともと5分より広い間隔の発表は_減らずに少しおくれて届くだけ() -> None:
    assert old_odds.arrivals(np.array([843, 858, 873]), 0).tolist() == [845, 860, 875]
    assert old_odds.arrivals(np.array([880, 882, 884, 886, 888, 890]), 0).tolist() == [880, LOST, 885, LOST, LOST, 890]


def test_断面は_買う時刻までに届いた最後の発表() -> None:
    times, raws = np.arange(870, 900), [bytes([at - 870]) for at in range(870, 900)]
    assert {k: before for k, (before, _) in old_odds.sections(times, raws, POST, (14, 17, 22), None).items()} == {14: 14, 17: 17, 22: 22}
    assert old_odds.sections(times, raws, POST, (17,), 0) == {17: (20, bytes([10]))}
    assert old_odds.sections(times, raws, POST, (16, 17), 4) == {16: (16, bytes([14])), 17: (21, bytes([9]))}
    assert old_odds.sections(times, raws, POST, (31,), None) == {}


def test_発売中の発表だけを_時刻の順に_同じ分はあとに届いたほうで読む() -> None:
    times, raws = old_odds.announced([record(886), record(885, mark="前"), record(885, mark="後"), record(887, kind="4")])
    assert times.tolist() == [885, 886]
    assert raws[0].endswith("後".encode())


def test_断面の差し替えは_求められた分として返し_古さは使う分から数える(monkeypatch: pytest.MonkeyPatch) -> None:
    table = pd.DataFrame([["R1", old_odds.ALL, 17, 18, b"a"], ["R2", old_odds.ALL, 17, 40, b"b"], ["R9", old_odds.ALL, 17, 17, b"c"], ["R1", old_odds.ALL, 14, 14, b"d"], ["R1", old_odds.FIVE, 17, 20, b"e"]],
                         columns=["race_id", "series", "minutes", "minutes_before", "raw"])
    monkeypatch.setattr(odds, "races", lambda target, period: pd.DataFrame({"race_id": ["R1", "R2"]}))
    shown = old_odds.OldOdds(old_odds.ALL, {14: 17}, table)("0B41", base.SOUTH, "最後", "K14")
    assert shown["race_id"].tolist() == ["R1", "R2"] and shown["raw"].tolist() == [b"a", b"b"] and set(shown["which"]) == {"K14"}
    assert (shown["minutes_before"] - 14).tolist() == [18 - 17, 40 - 17]          # 決めた方式は「14 分前」を求め、古さは 17 分前から数える
    assert old_odds.OldOdds(old_odds.ALL, None, table)("0B41", base.SOUTH, "最後", "K14")["raw"].tolist() == [b"d"]
    with pytest.raises(ValueError):
        old_odds.OldOdds(old_odds.ALL, None, table)("0B42", base.SOUTH, "最後", "K14")


def test_自分の置き場の外への書き込みだけを止める() -> None:
    own, shared = str(old_odds.DATA / "x.parquet"), str(base.DATA / "bets-南関東-最後-K14.parquet")
    assert write_guard.refused("open", (shared, "wb", 0), old_odds.OUT) == shared
    assert write_guard.refused("open", (shared, None, os.O_WRONLY | os.O_CREAT), old_odds.OUT) == shared
    assert write_guard.refused("os.rename", (own, shared, -1, -1), old_odds.OUT) == shared
    assert write_guard.refused("open", (shared, "rb", 0), old_odds.OUT) is None
    assert write_guard.refused("open", (own, "wb", 0), old_odds.OUT) is None
    assert write_guard.refused("open", (str(ROOT / "__pycache__" / "base.pyc"), "wb", 0), old_odds.OUT) is None


def bets(yen: int, kind: str = "通常") -> pd.DataFrame:
    return pd.DataFrame([["R1", "単勝", 3, 0, 0, yen, kind, "A"], ["R1", "枠連", 1, 2, 0, 100, "通常", "A"]], columns=old_bets.COLUMNS)


def test_買い目の違いは_組と金額と種類で見る() -> None:
    assert old_bets.differences(bets(100), bets(100)[::-1]).empty
    assert old_bets.differences(bets(100), bets(200))["ticket"].tolist() == ["単勝"]
    assert old_bets.differences(bets(100), bets(100, "代替"))["ticket"].tolist() == ["単勝"]
    assert old_bets.differences(bets(100), bets(100)[:1])["ticket"].tolist() == ["枠連"]


def test_合計は4対象の3期間を足し_割合で混ぜた見込みは金額どうしで混ぜる() -> None:
    assert len(old_scores.parts(old_scores.WHOLE, old_scores.THREE)) == 12
    assert old_scores.parts(base.BANEI, "最後") == [(base.BANEI, "最後")]
    one, two = pd.DataFrame({"stake": [100.0, 0.0], "paid": [300.0, 0.0]}), pd.DataFrame({"stake": [0.0, 300.0], "paid": [0.0, 0.0]})
    days = old_scores.mixed({"a": one, "b": two}, {"a": 0.6, "b": 0.4})
    assert days["stake"].tolist() == [60.0, 120.0]
    assert old_scores.rate(days) == pytest.approx(180 / 180)


def test_南関東の表は_買う時刻までに届いた発表の行と確定の行だけで作る() -> None:
    table = pd.DataFrame([(1, at, "1", horse) for at in range(878, 886) for horse in (1, 2)] + [(1, 905, "4", 1), (1, 905, "4", 2)], columns=["k", "t", "kubun", "horse_no"])
    post = pd.Series({1: POST})
    assert old_south.arrived(table, post, 17, None) is table
    left = old_south.arrived(table, post, 17, 0)
    assert sorted(left.loc[left["kubun"] == "1", "t"].unique()) == [880]          # 885 の発表は、買う時刻（883）のあとに届く
    assert (left["kubun"] == "4").sum() == 2 and len(left) == 4


def test_南関東の単勝の係数は_使う日を含まない側だけで決める(monkeypatch: pytest.MonkeyPatch) -> None:
    days = ["2024-08-01", "2025-03-01", "2025-09-01", "2026-05-01"]
    monkeypatch.setattr(south.pricing, "learn", lambda rows, kind: rows["race_date"].tolist())
    plans = south.single_plans(pd.DataFrame({"ticket": "単勝", "race_date": days}))
    used = {day: plan for day in days for first, end, plan in plans if first <= day < end}
    assert used == {days[0]: [days[1]], days[1]: [days[0]], days[2]: days[:2], days[3]: days[:3]}
    assert [(first, end) for first, end, _ in plans[1:]] == [(before[1], after[1]) for before, after in zip(plans, plans[1:])]          # すき間も重なりも無い


def fake(stake: float, paid: float, hits: int) -> SimpleNamespace:
    """1開催日だけの成績のまね。"""
    names = {"対象レース": 10, "買い目を出したレース": 4, "買い目提示率": 0.4, "購入レース": 4, "購入率": 0.4, "購入額": stake, "払戻額": paid, "純利益": paid - stake, "的中レース": hits, "払戻の上位5件を除いた回収率": 0.5}
    money = pd.DataFrame({"stake": [stake], "paid": [paid]})
    return SimpleNamespace(values=names, days=money.set_axis(["2026-12-26"]), by_race=money.set_axis(["R1"]), spare=0, points=4)


def test_今の届き方の見込みは_2つの版を割合で混ぜた平均(monkeypatch: pytest.MonkeyPatch) -> None:
    found = {tables.FRESH: fake(1000, 1500, 2), tables.LATE: fake(500, 0, 0), tables.BASIS: fake(1000, 1000, 1)}
    monkeypatch.setattr(tables, "score", lambda target, span, version: found[version])
    row = tables.expected(base.BANEI, old_scores.LAST, {tables.FRESH: 0.6, tables.LATE: 0.4})
    assert (row["購入額"], row["払戻額"], row["純利益"]) == pytest.approx((800, 900, 100))
    assert row["回収率"] == pytest.approx(900 / 800) and row["差"] == pytest.approx(900 / 800 - 1.0) and row["的中率"] == pytest.approx(1.2 / 4)


def test_道具の言葉で_参考の新しい側だけを作れる() -> None:
    assert old_odds.wanted([]) == old_odds.VERSIONS and old_odds.wanted([old_odds.FRESHER_WORD]) == old_odds.FRESHER
    assert len({version.name for version in (*old_odds.VERSIONS, *old_odds.FRESHER)}) == 9


def test_時刻をずらしたときの広がりは_時刻ごとの回収率の平均と幅で_ほぼ同じ断面は2回数えない() -> None:
    names = [*written.SPREAD, old_odds.VERSIONS[4].name]
    rows = pd.DataFrame({"対象": base.BANEI, "期間": "最後", "版": names, "回収率": [1.0] * (len(names) - 2) + [1.8, 9.9]})
    assert "| 100.0% | **110.0%** | 100.0%〜180.0% |" in written.spread_table(rows)


def test_今の届き方は_取り込んだ時刻までの最後の発表で_16分前の組と21分前の組に分ける(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert arrivals.newest([879, 884, 889], 889.9) == 889 and arrivals.newest([879, 884, 890], 889.9) == 884
    assert arrivals.newest([890], 889.9) is None
    table = tmp_path / "今の届き方.csv"
    pd.DataFrame({"場": ["帯広", "帯広", "大井", "大井"], "発走の何分前": [16.0, 18.0, 16.0, 21.0]}).to_csv(table, index=False, encoding="utf-8-sig")
    monkeypatch.setattr(arrivals, "FILE", table)
    assert tables.shares() == {tables.FRESH: 0.75, tables.LATE: 0.25}
    assert "| 大井 | 2 | 18 分前 | 21 分前 | 50% | 50% |" in written.arrival_table() and "| 全部 | 4 | 17 分前 | 21 分前 | 75% | 25% |" in written.arrival_table()


def test_続いて出る差は_損益の入れ替わりが大きいレースを両方から除いて比べる() -> None:
    names = [f"R{at}" for at in range(10)]
    basis = pd.DataFrame({"stake": 100.0, "paid": 100.0}, index=names)
    found = basis.assign(paid=[5000.0, 0.0, *[90.0] * 8])
    assert old_scores.steady_gap(found, basis, 2) == pytest.approx(-0.10)
    basis.loc["R9", "paid"] = 700.0
    assert old_scores.steady_gap(found.drop("R9"), basis, 3) == pytest.approx(-0.10)          # 片方だけが買ったレースも、入れ替わりとして数える
    assert np.isnan(old_scores.steady_gap(found, basis, 5))          # 損益の変わったレースが 10 しか無ければ、出さない


def test_買い目が変わったレースの当たりは_変わったレースの中だけで数える() -> None:
    names = [*old_bets.KEYS, "stake", "paid"]
    old = pd.DataFrame([["R1", "複勝", 1, 0, 0, 100, 150.0], ["R2", "複勝", 2, 0, 0, 100, 130.0], ["R3", "複勝", 3, 0, 0, 100, 0.0]], columns=names)
    new = pd.DataFrame([["R1", "複勝", 1, 0, 0, 100, 150.0], ["R2", "複勝", 4, 0, 0, 100, 0.0], ["R3", "複勝", 3, 0, 0, 200, 0.0], ["R4", "複勝", 5, 0, 0, 100, 0.0]], columns=names)
    assert old_scores.swapped(new, old) == (3, 1, 0)          # 相手・金額が変わった2レースと、増えた1レース。同じ買い目の R1 は数えない
    assert old_scores.swapped(old, old) == (0, 0, 0)


def test_できていない版は数えず_無い表は未完と書く(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(old_odds, "DATA", tmp_path)
    again = old_odds.again(old_odds.RELEARNED[0])
    old_bets.path_of("買い目", base.BANEI, "最後", again).write_bytes(b"")
    assert again in tables.versions(base.BANEI, old_scores.LAST) and again not in tables.versions(base.BANEI, old_scores.ALL_THREE)
    assert tables.versions(base.SOUTH, old_scores.LAST) == [version.name for version in (*old_odds.VERSIONS, *old_odds.FRESHER)]
    assert "未完" in written.south_times()
