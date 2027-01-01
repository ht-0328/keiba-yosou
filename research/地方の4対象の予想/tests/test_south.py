"""南関東の判断（strategy.py）と値付け（pricing.py）のテスト。数字は作り物。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "south"):
    sys.path.insert(0, str(folder))

import candidates  # noqa: E402
import decision  # noqa: E402
import materials  # noqa: E402
import pools  # noqa: E402
import pricing  # noqa: E402
import strategy  # noqa: E402
import tickets  # noqa: E402

FRAMED = ("単勝", "複勝", "枠連", "枠単", "馬連", "馬単", "ワイド", "3連複", "3連単")
SMALL = tuple(kind for kind in FRAMED if kind not in ("枠連", "枠単"))


def frames_of(count: int) -> np.ndarray:
    """頭数から枠番を決める（8頭までは1頭1枠。超えた分は後ろの枠から2頭ずつ）。"""
    if count <= 8:
        return np.arange(1, count + 1)
    double = count - 8
    return np.array([frame for frame in range(1, 9) for _ in range(2 if frame > 8 - double else 1)])


def race(seed: int, count: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    p, market = rng.dirichlet(np.ones(count)), rng.dirichlet(np.ones(count))
    horses = pd.DataFrame({"horse_no": np.arange(1, count + 1), "frame": frames_of(count), "p": p, "market": market, "odds": 0.79 / market})
    horses["rank"] = horses["odds"].rank(method="first")
    options = tickets.probabilities(tickets.order_table(p), horses["horse_no"], horses["frame"], ("単勝", "枠連", "枠単"))
    options["ev"] = rng.uniform(0.5, 1.6, len(options))
    return horses, options


@pytest.mark.parametrize("count", [5, 8, 9, 12, 16])
@pytest.mark.parametrize("budget", [0, 500, 1000, 2000, 3000])
def test_判断はいつも検査を通る(count: int, budget: int) -> None:
    sold = FRAMED if count >= 9 else SMALL
    for seed in range(25):
        horses, options = race(seed, count)
        found = strategy.decide("r", horses, options, sold, strategy.Rule(budget=budget, score_min=0.05))
        assert decision.problems(found, dict(zip(horses["horse_no"], horses["frame"])), sold) == []
        if found.kind == decision.NORMAL:
            assert sum(bet[4] for bet in found.bets) == (budget or 100 * len(found.bets))


def test_枠連は線以上を5点まで_単勝は1頭だけ買い_買う馬が本命() -> None:
    horses, options = race(3, 12)
    found = strategy.decide("r", horses, options, FRAMED, strategy.Rule())
    kinds = [bet[0] for bet in found.bets]
    assert kinds.count("枠連") <= 5 and kinds.count("単勝") == 1 and set(kinds) <= {"枠連", "単勝"}
    single = next(bet for bet in found.bets if bet[0] == "単勝")
    assert found.marks[single[1]] == "◎"
    best = options[(options["ticket"] == "単勝") & (options["p"] >= strategy.Rule().p_min)].sort_values("ev").iloc[-1]
    assert single[1] == best["a"]


def test_当たる確率が1パーセント未満の組は_期待値が高くても買わない() -> None:
    horses, options = race(3, 12)
    rare = strategy.decide("r", horses, options.assign(p=0.009, ev=5.0), FRAMED, strategy.Rule())
    kept = strategy.decide("r", horses, options.assign(p=0.011, ev=5.0), FRAMED, strategy.Rule())
    assert rare.kind == decision.SKIP and kept.kind == decision.NORMAL


def test_枠連の無いレースは単勝だけを買う() -> None:
    horses, options = race(3, 7)
    found = strategy.decide("r", horses, options, SMALL, strategy.Rule())
    assert [bet[0] for bet in found.bets] == ["単勝"]


def test_古いオッズと線に届かないレースは理由つきで見送る() -> None:
    horses, options = race(1, 12)
    old = strategy.decide("r", horses, options.head(0), FRAMED, strategy.Rule(), stale=True)
    weak = strategy.decide("r", horses, options.assign(ev=0.9), FRAMED, strategy.Rule())
    low = strategy.decide("r", horses, options, FRAMED, strategy.Rule(score_min=9.0))
    assert [item.kind for item in (old, weak, low)] == [decision.SKIP] * 3
    assert "古い" in old.reasons[0] and "期待値" in weak.reasons[0] and "線に届かない" in low.reasons[0]


def test_点の線を上げた判断は_買ったレースを点で絞ったものと同じ() -> None:
    for seed in range(40):
        horses, options = race(seed, 12)
        free = strategy.decide("r", horses, options, FRAMED, strategy.Rule())
        score, tight = strategy.race_score(strategy.options_for(options, FRAMED, strategy.Rule())), strategy.decide("r", horses, options, FRAMED, strategy.Rule(score_min=0.25))
        assert tight.bets == (free.bets if score >= 0.25 else [])


def test_予算は1点ずつ同じに割り_入りきらない組は期待値の低い順に外す() -> None:
    options = pd.DataFrame({"ticket": ["枠連"] * 5 + ["単勝"], "a": [1, 1, 1, 1, 1, 9], "b": [2, 3, 4, 5, 6, 0], "p": 0.1, "ev": [1.9, 1.8, 1.7, 1.6, 1.5, 1.4]})
    small, large = strategy.Rule(budget=500), strategy.Rule(budget=1000)
    assert strategy.options_for(options, FRAMED, small)["ev"].min() == 1.5
    assert strategy.stakes(strategy.options_for(options, FRAMED, large), large).tolist() == [200, 200, 200, 200, 100, 100]


def test_混ぜた確率はレースごとに合計1で_欠けのある組のレースは外す() -> None:
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"race_id": np.repeat(["a", "b", "c"], 5), "race_date": "2025-01-01", "a": np.tile(np.arange(1, 6), 3), "b": 0, "lqp": rng.random(15), "lqc": rng.random(15), "ll": rng.random(15), "lw": rng.random(15)})
    rows.loc[12, "ll"] = np.nan
    plan = pricing.Plan(np.array([0.8, 0.0, 0.2]), np.array([0.0, 0.5, 0.0, 0.5]), 0.0)
    out = pricing.apply(rows, "単勝", plan)
    assert set(out["race_id"]) == {"a", "b"}
    assert np.allclose(out.groupby("race_id")["p"].sum(), 1.0)
    assert np.allclose(out["ev"], out["p"] * out["pay"])


def test_枠連の組の確率は_速い形でも同じ() -> None:
    rng = np.random.default_rng(1)
    strength, frames = np.zeros((3, 18)), np.zeros((3, 18), dtype=int)
    for row, count in enumerate((9, 12, 16)):
        strength[row, :count], frames[row, :count] = rng.dirichlet(np.ones(count)), frames_of(count)
    slow = np.einsum("rij,ria,rjb->rab", pools.exacta(strength), *[(frames[:, :, None] == np.arange(1, 9)).astype(float)] * 2)
    fast = candidates.bracket_pairs(strength, frames)
    assert np.allclose(np.triu(slow + np.swapaxes(slow, 1, 2), 1) + np.stack([np.diag(np.diag(one)) for one in slow]), fast)


def test_最後の期間は_門が閉じていれば止まり_練習は数え終えた期間だけを使う() -> None:
    import ahead
    import base

    with pytest.raises(PermissionError):
        ahead.span(ahead.LAST)
    first, end = ahead.span(ahead.PRACTICE)
    assert first < end <= base.FINAL_FROM and ahead.odds_period(ahead.PRACTICE) == "選ぶ"


def test_買う時刻より後の発表を足しても_市場と動きの材料は変わらない() -> None:
    import a05_snapshots
    import a08_deck

    rng, names, key, times = np.random.default_rng(5), a05_snapshots.NAMES, "202507014401", ("1000", "1100", "1130", "1140", "1144", "1147", "1149", "1155", "1159")
    rows = [[key, "1", f"0701{at}", 1000 * (order + 1), horse, float(rng.uniform(1.5, 40)), 1.2, 2.4] for order, at in enumerate(times) for horse in range(1, 9)]
    closing = [[key, "4", "07011201", 99999, horse, 5.0, 1.1, 2.0] for horse in range(1, 9)]
    post = pd.DataFrame({"k": [int(key)], "post": [12 * 60]})

    def market(seen: list) -> pd.DataFrame:
        table = a05_snapshots.build(a05_snapshots.with_times(pd.DataFrame(seen + closing, columns=names)), post, (14,))[14]
        made = a08_deck.market_columns(table.sort_values("horse_no").reset_index(drop=True))
        return made[[name for name in made if name.startswith("m_")]]

    early, whole = market([row for row in rows if row[2] <= "07011146"]), market(rows)
    pd.testing.assert_frame_equal(early, whole)
    assert (whole["m_snaps"] == 5).all()


def test_前の日までの平均は_その日の値を変えても1桁も動かない():
    """積み上げた合計からその日の分を引くと、小数の丸めの誤差にその日の結果が残る（完全一致で比べる）。"""
    days = ["2025-01-01", "2025-01-02", "2025-01-03"]
    table = pd.DataFrame({"jockey_code": "a", "race_date": days, "gap": [0.1, 0.2, 0.0]})
    made = [materials.past_mean(table.assign(gap=[0.1, 0.2, last]), ["jockey_code"], "gap").to_numpy() for last in (0.0, 0.3, 0.77, -0.9, 12.3)]
    assert made[0].tolist() == [0.0, 0.1 / (1 + materials.SHRINK), (0.1 + 0.2) / (2 + materials.SHRINK)]
    assert all(np.array_equal(made[0], other) for other in made[1:])
