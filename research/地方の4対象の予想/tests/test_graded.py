"""交流重賞の strategy.decide が、どんな入力でも出してよい買い目を必ず返すことを確かめる（保存済みの表は使わない）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ROOT, ROOT / "graded"):
    sys.path.insert(0, str(folder))

import base  # noqa: E402
import c03_features  # noqa: E402
import decision  # noqa: E402
import strategy  # noqa: E402
from g_card import Card, place_probability, runners  # noqa: E402

PARAMS = {"powers": [0.8, 0.75], "market_powers": [0.9, 0.82], "curve": {"複勝": [0.05, 0.5, -0.07]}}


def card(win: list[float], place: list[float] | None = None, own: list[float] | None = None, jra: list[bool] | None = None, sold=base.TICKETS, has_odds: bool = True) -> Card:
    count = len(win)
    horses = pd.DataFrame({"horse_no": range(1, count + 1), "frame": [min(number, 8) for number in range(1, count + 1)], "is_jra": jra or [True] * count, "p_own": own or [1 / count] * count, "win": win, "place_low": place or [np.nan] * count})
    return Card("r", horses, tuple(sold), PARAMS, has_odds)


def frames(used: Card) -> dict[int, int]:
    return dict(zip(used.horses["horse_no"], used.horses["frame"]))


FIELD = [1.8, 4.0, 6.0, 9.0, 15.0, 30.0, 60.0, 90.0, 150.0]


@pytest.mark.parametrize("used", [card(FIELD), card([5.0] * 14), card([1.1, 20.0, 30.0, 40.0, 50.0]), card(FIELD, has_odds=False), card([np.nan] * 9), card(FIELD, sold=("単勝", "馬連")), card([1.5, 3.0, 8.0, 20.0], sold=("単勝",))])
def test_どの入力でも_検査を通る買い目が必ず出る(used):
    made = strategy.decide(used)
    assert decision.problems(made, frames(used), used.sold) == []
    assert made.kind != decision.SKIP and len(made.bets) == 1 and made.reasons


def test_確率が線より高い馬の中で_期待値の高い馬を買う():
    used = card(FIELD, place=[1.0, 1.9, 1.5, 2.5, 4.0, 8.0, 12.0, 15.0, 20.0])
    table, _ = runners(used)
    sure = table[table["place"] >= strategy.LINE]
    made = strategy.decide(used)
    assert len(sure) >= 2 and made.bets[0][1] == int(sure.loc[sure["value"].idxmax(), "horse_no"]) == 2
    assert made.kind == decision.NORMAL and made.marks[2] == "◎"


def test_オッズが古いときは_専用の予想で選び_代替と書いて_期待値を作らない():
    own = [0.1, 0.1, 0.4, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05]
    made = strategy.decide(card(FIELD, own=own, has_odds=False))
    assert made.bets == [("複勝", 3, 0, 0, 100)] and made.kind == decision.FALLBACK and made.confidence == "D"
    assert any("期待値は出せない" in text for text in made.reasons) and not any("期待値 " in text for text in made.reasons)


def test_期待値が100に届かないことを_正直に書く():
    assert any("1.00 に届かない" in text for text in strategy.decide(card(FIELD, place=[1.0] * 9)).reasons)


def test_消の馬は買わない_危ない人気の地方馬に付く():
    own = [0.3, 0.2, 0.01, 0.2, 0.2, 0.05, 0.02, 0.01, 0.01]
    made = strategy.decide(card(FIELD, own=own, jra=[True, True, False, True, True, False, False, False, False]))
    assert made.marks[3] == "消" and made.bets[0][1] != 3


def test_オッズも専用の予想も無ければ_作れない理由を出して止まる():
    with pytest.raises(ValueError, match="有効な買い目を作れない"):
        strategy.decide(card([np.nan] * 9, own=[np.nan] * 9))


def test_複勝の確率は_頭数で対象の着順が変わる():
    assert place_probability(np.full(8, 1 / 8), (1.0, 1.0)).sum() == pytest.approx(3.0)
    assert place_probability(np.full(7, 1 / 7), (1.0, 1.0)).sum() == pytest.approx(2.0)


def test_判断は_入力だけで決まる():
    assert strategy.decide(card(FIELD)) == strategy.decide(card(FIELD))


def test_通知の確率は_見立ての確率があればそれで作る() -> None:
    """決めた方式の買う馬は市場の確率で選ぶ。通知の勝率・連対率・3着以内率と印の順は、見立ての確率（市場と材料を合わせた予想）から作る。"""
    sys.path.insert(0, str(ROOT / "notice"))
    import sheet_graded

    used = card([2.0, 4.0, 8.0, 16.0])
    market = sheet_graded.horses_of(used)
    shifted = sheet_graded.horses_of(used, {1: 0.2, 2: 0.5, 3: 0.2, 4: 0.1})
    assert market["p_win"].idxmax() == 0 and shifted["p_win"].idxmax() == 1
    assert shifted["p_win"].tolist() == pytest.approx([0.2, 0.5, 0.2, 0.1]) and shifted["p_top3"].sum() == pytest.approx(3.0)
    assert shifted[["rank", "odds"]].equals(market[["rank", "odds"]])          # 人気とオッズは変わらない


def test_前の行までの合計は_今回の値を変えても1桁も動かない():
    """累計から今回の分を引くと、小数の丸めの誤差に今回の結果が残る（完全一致で比べる）。欠損値は 0 として足す。"""
    table = pd.DataFrame({"horse_id": ["a", "a", "a", "a", "b"]})
    made = [c03_features.before_sum(table, pd.Series([0.1, np.nan, 0.2, last, 5.0]), ["horse_id"]) for last in (0.0, 0.3, 0.77, -0.9, 12.3)]
    assert made[0].tolist() == [0.0, 0.1, 0.1, 0.1 + 0.2, 0.0]
    assert all(np.array_equal(made[0], other) for other in made[1:])
