"""◎ の選び方の比べ（top_pick）のテスト。作り物の馬の表だけを使う。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "summary"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import top_pick  # noqa: E402


def horse(race: str, number: int, odds: float, own: float, mix: float, finish: float, win_pay: int = 0, place_pay: int = 0, mark: str = "", period: str = "作る") -> dict:
    return {"race_id": race, "race_date": "2025-01-01", "period": period, "horse_no": number, "odds": odds, "p_market": 0.8 / odds, "p_own": own, "p_mix": mix,
            "finish": finish, "win_pay": win_pay, "place_pay": place_pay, "live_mark": mark}


def races() -> pd.DataFrame:
    """2レース。a は1番人気（1番）が勝つ。b は3番人気（3番）が勝ち、独自能力だけが言い当てる。"""
    rows = [horse("a", 1, 2.0, 0.30, 0.50, 1, 200, 110, "○"), horse("a", 2, 4.0, 0.40, 0.30, 2, 0, 150, "◎"), horse("a", 3, 8.0, 0.30, 0.20, 3, 0, 300),
            horse("b", 1, 2.0, 0.20, 0.45, 4, period="選ぶ"), horse("b", 2, 4.0, 0.30, 0.35, 2, 0, 160, period="選ぶ"), horse("b", 3, 8.0, 0.50, 0.20, 1, 800, 310, "◎", period="選ぶ")]
    return pd.DataFrame(rows)


def picked() -> pd.DataFrame:
    return top_pick.picks(top_pick.usable(top_pick.ranked(races())))


def chosen(frame: pd.DataFrame, way: str) -> dict[str, int]:
    rows = frame[frame["way"] == way]
    return dict(zip(rows["race_id"], rows["horse_no"]))


def test_人気は買う時刻のオッズの順で_同じオッズは馬番の小さい方が上() -> None:
    table = pd.DataFrame([horse("a", 3, 4.0, 0.3, 0.3, 1), horse("a", 1, 4.0, 0.3, 0.3, 2), horse("a", 2, 2.0, 0.4, 0.4, 3)])
    found = top_pick.ranked(table)
    assert dict(zip(found["horse_no"], found["pop"])) == {2: 1, 1: 2, 3: 3}


def test_選び方ごとに1レース1頭を選ぶ() -> None:
    found = picked()
    assert chosen(found, top_pick.FAVORITE) == {"a": 1, "b": 1} and chosen(found, top_pick.SECOND) == {"a": 2, "b": 2}
    assert chosen(found, top_pick.LIVE) == {"a": 2, "b": 3}
    assert chosen(found, "独自能力だけ・1番人気を含む") == {"a": 2, "b": 3}
    assert chosen(found, "市場＋独自・1番人気を含む") == {"a": 1, "b": 1}
    assert chosen(found, "市場＋独自・1番人気を除く") == {"a": 2, "b": 2}          # 1番人気を外した中の1位


def test_同じ確率なら人気の上の馬を選ぶ() -> None:
    found = top_pick.picks(top_pick.usable(top_pick.ranked(races().assign(p_own=0.3))))
    assert chosen(found, "独自能力だけ・1番人気を含む") == {"a": 1, "b": 1}
    assert chosen(found, "独自能力だけ・1番人気を除く") == {"a": 2, "b": 2}


def test_成績は期間ごとと合計で数える() -> None:
    scores = top_pick.summary(picked()).set_index(["選び方", "期間"])
    own = scores.loc[("独自能力だけ・1番人気を含む", top_pick.ALL)]
    assert own["レース"] == 2 and own["勝率"] == 0.5 and own["連対率"] == 1.0 and own["複勝率"] == 1.0
    assert own["単勝の回収率"] == pytest.approx(4.0) and own["複勝の回収率"] == pytest.approx(2.3) and own["1番人気の割合"] == 0.0
    favorite = scores.loc[(top_pick.FAVORITE, "選ぶ")]
    assert favorite["レース"] == 1 and favorite["勝率"] == 0.0 and favorite["単勝の回収率"] == 0.0 and favorite["平均人気"] == 1.0


def test_1番人気のときとそうでないときに分ける() -> None:
    parts = top_pick.split(picked())
    mix = parts[(parts["選び方"] == "市場＋独自・1番人気を含む") & (parts["期間"] == top_pick.ALL)].set_index("◎")
    assert mix.loc["1番人気のとき", "レース"] == 2 and mix.loc["1番人気でないとき", "レース"] == 0


def test_単純に1番人気との差は_同じレースで引く() -> None:
    versus = top_pick.against(picked()).set_index(["選び方", "期間"])
    own = versus.loc[("独自能力だけ・1番人気を含む", top_pick.ALL)]
    assert own["レース"] == 2 and own["同じ馬を選んだ割合"] == 0.0
    assert own["勝率の差"] == pytest.approx(0.0) and own["単勝の回収率の差"] == pytest.approx(3.0)          # a は −2.0、b は ＋8.0
    assert own["単勝の回収率の差の標準誤差"] == pytest.approx(np.std([-2.0, 8.0], ddof=1) / np.sqrt(2))
    same = versus.loc[("市場＋独自・1番人気を含む", top_pick.ALL)]
    assert same["同じ馬を選んだ割合"] == 1.0 and same["勝率の差"] == 0.0


def test_複勝の発売が無いレースは_複勝の数字からだけ外す() -> None:
    table = races()
    table.loc[table["race_id"] == "a", "place_pay"] = np.nan
    found = top_pick.picks(top_pick.usable(top_pick.ranked(table)))
    own = top_pick.summary(found).set_index(["選び方", "期間"]).loc[("独自能力だけ・1番人気を含む", top_pick.ALL)]
    assert own["レース"] == 2 and own["単勝の回収率"] == pytest.approx(4.0) and own["複勝の回収率"] == pytest.approx(3.1)          # 複勝は b だけ
    versus = top_pick.against(found).set_index(["選び方", "期間"]).loc[("独自能力だけ・1番人気を含む", top_pick.ALL)]
    assert versus["複勝の回収率の差"] == pytest.approx(3.1) and versus["単勝の回収率の差"] == pytest.approx(3.0)


def test_予想の欠けた馬がいるレースと_勝ち馬のいないレースは数えない() -> None:
    table = races()
    table.loc[(table["race_id"] == "a") & (table["horse_no"] == 3), "p_own"] = np.nan
    assert set(top_pick.usable(top_pick.ranked(table))["race_id"]) == {"b"}
    table = races()
    table.loc[table["race_id"] == "b", "finish"] = np.nan
    assert set(top_pick.usable(top_pick.ranked(table))["race_id"]) == {"a"}


def test_勝ち馬に付けた確率は_レースの中で足して1にしてから比べる() -> None:
    found = top_pick.likelihood(top_pick.usable(top_pick.ranked(races()))).set_index(["予想", "期間"])
    market = found.loc[("市場だけ", top_pick.ALL)]
    own = found.loc[("独自能力だけ", top_pick.ALL)]
    assert market["市場との差"] == 0.0 and market["勝ち馬の確率の対数の平均"] == pytest.approx((np.log(4 / 7) + np.log(1 / 7)) / 2)
    assert own["勝ち馬の確率の対数の平均"] == pytest.approx((np.log(0.3) + np.log(0.5)) / 2) and own["市場との差"] > 0
