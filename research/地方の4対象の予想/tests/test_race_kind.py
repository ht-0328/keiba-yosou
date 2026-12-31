"""レースの型（notice/race_kind.py）のテスト。馬と数字は架空。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "notice"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import race_kind  # noqa: E402

#: 1番が抜けて強い（固い）。
FIRM = (0.45, 0.17, 0.12, 0.10, 0.07, 0.05, 0.03, 0.01)
#: 上位が近く、4番人気以下の合計は 35%（混戦）。
EVEN = (0.30, 0.20, 0.15, 0.12, 0.09, 0.07, 0.05, 0.02)
#: 4番人気以下の合計が 55%（高配当狙い）。4〜6番は、1番の半分以上の確率がある。
BIG = (0.20, 0.15, 0.10, 0.19, 0.18, 0.12, 0.06)


def horses(chances: tuple[float, ...], odds: tuple[float, ...] | None = None) -> pd.DataFrame:
    """馬番 = 人気の順。オッズを渡さなければ、どの馬も期待値が同じ（0.8）になるオッズ。"""
    size = len(chances)
    return pd.DataFrame({"horse_no": range(1, size + 1), "rank": np.arange(1, size + 1, dtype=float), "odds": odds or tuple(0.8 / chance for chance in chances), "p_win": chances})


def test_固いレースは_買う馬が別でも_勝つ確率1位が本命() -> None:
    found = race_kind.of(horses(FIRM), own=4)
    assert (found.name, found.top) == (race_kind.FIRM, 1) and abs(found.chance - 0.45) < 1e-9


def test_混戦は_決めた方式の買う馬が本命() -> None:
    found = race_kind.of(horses(EVEN), own=5)
    assert (found.name, found.top) == (race_kind.EVEN, 5) and abs(found.outsiders - 0.35) < 1e-9


def test_混戦で買う馬が無ければ_勝てそうな馬のうち期待値の高い馬() -> None:
    odds = (2.0, 6.0, 5.0, 30.0, 9.0, 12.0, 16.0, 40.0)          # 期待値は 4番（3.6）がいちばん高いが、勝つ確率が1番の半分に届かない
    found = race_kind.of(horses(EVEN, odds), own=None)
    assert (found.name, found.top) == (race_kind.EVEN, 2) and abs(found.value - 1.2) < 1e-9


def test_高配当狙いは_買う馬が穴馬ならその馬() -> None:
    found = race_kind.of(horses(BIG), own=6)
    assert (found.name, found.top) == (race_kind.BIG, 6) and abs(found.outsiders - 0.55) < 1e-9


def test_高配当狙いで買う馬が人気馬なら_勝てそうな穴馬のうち期待値の高い馬() -> None:
    odds = (3.0, 5.0, 8.0, 5.0, 7.0, 9.0, 60.0)                  # 7番は期待値がいちばん高いが、勝つ確率が1番の半分に届かない
    for own in (2, None):
        found = race_kind.of(horses(BIG, odds), own=own)
        assert (found.name, found.top) == (race_kind.BIG, 5)       # 期待値 4番 0.95・5番 1.26・6番 1.08


def test_勝てそうな穴馬がいなければ_高配当狙いにしない() -> None:
    chances = (0.30, 0.10, 0.08, 0.14, 0.13, 0.13, 0.12)          # 4番人気以下の合計は 52% でも、どの穴馬も1番の半分に届かない
    found = race_kind.of(horses(chances), own=None)
    assert (found.name, found.top) == (race_kind.EVEN, 1)


def test_人気かオッズの無い馬がいれば_型を決めない() -> None:
    table = horses(EVEN)
    assert race_kind.of(table.assign(odds=np.nan), own=None) is None
    assert race_kind.of(table.assign(rank=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan]), own=None) is None


def test_何レース分でも_1レースずつ決めたときと同じ() -> None:
    parts = {"a": (FIRM, 4), "b": (EVEN, 5), "c": (BIG, 2), "d": (EVEN, None)}
    whole = pd.concat([horses(chances).rename(columns={"p_win": "p"}).assign(race_id=name, own=lambda table, own=own: table["horse_no"] == own) for name, (chances, own) in parts.items()])
    found = race_kind.judged(whole)
    for name, (chances, own) in parts.items():
        alone = race_kind.of(horses(chances), own)
        assert (found.loc[name, "name"], found.loc[name, "top"]) == (alone.name, alone.top)


def test_確率の合計が1でなくても_そろえてから線と比べる() -> None:
    doubled = horses(tuple(chance * 2 for chance in EVEN), tuple(0.8 / chance for chance in EVEN))
    found = race_kind.of(doubled, own=None)
    assert found.name == race_kind.EVEN and abs(found.chance - 0.30) < 1e-9


def test_通知の1行() -> None:
    assert race_kind.RaceKind(race_kind.FIRM, 1, 0.52, 0.18, 0.9).text() == "固い（予想の勝つ見込み: 1位の馬 52%・4番人気以下の合計 18%）→ ◎ は能力どおり、いちばん勝ちそうな馬"
    assert race_kind.RaceKind(race_kind.EVEN, 7, 0.27, 0.41, 1.324).text() == "混戦（予想の勝つ見込み: 1位の馬 27%・4番人気以下の合計 41%）→ ◎ は期待値で選んだ馬（7番）"
    assert race_kind.RaceKind(race_kind.BIG, 9, 0.21, 0.58, 2.0).text() == "高配当狙い（予想の勝つ見込み: 1位の馬 21%・4番人気以下の合計 58%）→ ◎ は人気馬に勝てそうな穴馬（9番）"


def test_固い型かは_勝つ確率を足して1にそろえてから_線と比べる() -> None:
    assert race_kind.firm(pd.Series([0.40, 0.35, 0.25])) is True and race_kind.firm(pd.Series([0.39, 0.36, 0.25])) is False
    assert race_kind.firm(pd.Series([0.70, 0.70, 0.60])) is False          # 合計が 1 でなくても、そろえてから比べる（1位は 35%）
    assert race_kind.firm(pd.Series([0.50, np.nan, 0.30])) is None and race_kind.firm(pd.Series([], dtype=float)) is None          # 確率の欠けた馬がいれば、決めない
    table = pd.DataFrame({"race_id": ["a", "a", "b", "b", "b"], "p": [0.9, 0.3, 0.2, 0.2, np.nan]})
    found = race_kind.top_chance(table["p"], table["race_id"])
    assert found["a"] == 0.75 and np.isnan(found["b"])
