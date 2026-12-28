"""高知ファイナルの部品のテスト: 必ず買い目が出ること・印と買い目の整合・軽い精算が共通の精算と同じこと・未来を学ばないこと。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "kochi"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import decision  # noqa: E402
import linear_model  # noqa: E402
import money  # noqa: E402
import no_odds  # noqa: E402
import quick  # noqa: E402
import race_view  # noqa: E402
import stage_model  # noqa: E402
import strategy  # noqa: E402

SOLD = {"単勝", "複勝", "枠連", "馬連", "馬単", "ワイド", "3連複", "3連単"}
POWERS = {ticket: np.array([0.9, 0.75, 0.65]) for ticket in ("馬連", "馬単", "ワイド", "3連複", "3連単")}


def made_view(field: int = 12, seed: int = 0, sold: set[str] = SOLD) -> race_view.RaceView:
    rng = np.random.default_rng(seed)
    share = rng.dirichlet(np.full(field, 1.5))
    odds = np.round(0.8 / share, 1).clip(1.0)
    logs = np.log(1 / odds / (1 / odds).sum())
    order = stage_model.order_from_scores(*[logs * power + rng.normal(0, 0.3, field) for power in (0.9, 0.7, 0.6)])
    numbers = np.arange(1, field + 1)
    return race_view.RaceView("2099010154010101", numbers, np.minimum((numbers + 1) // 2, 8), odds, np.maximum(odds / 4, 1.0), order, POWERS, sold)


def frames_of(view: race_view.RaceView) -> dict[int, int]:
    return dict(zip(view.numbers.tolist(), view.frames.tolist()))


@pytest.mark.parametrize("field", [4, 5, 6, 8, 12, 14])
@pytest.mark.parametrize("budget", list(strategy.PLANS))
@pytest.mark.parametrize("fallback", [False, True])
def test_always_gives_valid_bets(field, budget, fallback):
    for seed in range(10):
        view = made_view(field, seed)
        for favorite_top in (False, True):
            found = strategy.decide(view, budget, fallback, favorite_top)
            assert decision.problems(found, frames_of(view), SOLD) == []
            assert any(bet[0] == "3連単" for bet in found.bets)
            assert sum(bet[4] for bet in found.bets) <= budget
            assert found.kind == (decision.FALLBACK if fallback else decision.NORMAL)
            assert len(found.reasons) >= 3


def test_full_field_uses_the_whole_budget():
    for budget in strategy.PLANS:
        assert sum(bet[4] for bet in strategy.decide(made_view(12), budget).bets) == budget


@pytest.mark.parametrize("sold", [{"単勝", "複勝"}, {"単勝"}, {"馬単", "単勝"}, {"ワイド", "単勝"}, {"馬連", "3連複"}])
def test_buys_only_tickets_on_sale(sold):
    view = made_view(12, 3, sold)
    found = strategy.decide(view)
    assert decision.problems(found, frames_of(view), sold) == []


def test_stepped_budget_follows_the_grade():
    seen = set()
    for seed in range(60):
        for fallback in (False, True):
            found = strategy.decide(made_view(12, seed), fallback=fallback)
            assert sum(bet[4] for bet in found.bets) == strategy.STEPPED[found.confidence]
            seen.add(found.confidence)
    assert {"A", "D"} <= seen


def test_marks_match_the_two_heads():
    view = made_view(12, 5)
    found = strategy.decide(view)
    by_mark = {mark: number for number, mark in found.marks.items() if mark in "◎○"}
    assert by_mark["○"] == int(view.numbers[view.favorite])
    assert 2 <= view.rank[by_mark["◎"] - 1] <= 9
    for ticket, a, b, c, _ in found.bets:
        assert {by_mark["◎"], by_mark["○"]} <= {a, b, c}
        assert ticket != "3連単" or a in by_mark.values()


def test_favorite_top_changes_only_marks():
    view = made_view(12, 6)
    plain, swapped = strategy.decide(view), strategy.decide(view, favorite_top=True)
    assert plain.bets == swapped.bets
    assert {plain.marks[number] for number in plain.marks if plain.marks[number] != swapped.marks[number]} == {"◎", "○"}


def test_quick_settlement_equals_money():
    race = "2024010154010112"
    payouts = pd.DataFrame([(race, "3連単", 3, 1, 5, 12340), (race, "3連複", 1, 3, 5, 2340), (race, "ワイド", 1, 3, 0, 410), (race, "ワイド", 3, 5, 0, 980), (race, "ワイド", 1, 5, 0, 700), (race, "馬連", 1, 3, 0, 1500)],
                           columns=["race_id", "ticket", "a", "b", "c", "payout"])
    refunds = pd.DataFrame([(race, "馬", 7)], columns=["race_id", "kind", "number"])
    sold = pd.DataFrame([(race, ticket, 1) for ticket in SOLD], columns=["race_id", "ticket", "sold"])
    book = money.Book(payouts, refunds, sold)
    bets = [("3連単", 3, 1, 5, 200), ("3連単", 3, 7, 5, 100), ("3連複", 5, 1, 3, 100), ("ワイド", 3, 1, 0, 300), ("馬連", 1, 3, 0, 300), ("馬連", 1, 7, 0, 300)]
    done = money.settle(pd.DataFrame([(race, *bet) for bet in bets], columns=["race_id", "ticket", "a", "b", "c", "stake"]), book)
    stake, back, points = quick.Fast.of(book, {race}).one(race, bets)
    assert (stake, back) == (done["stake"].sum(), done["paid"].sum()) == (900.0, 24680.0 + 2340.0 + 1230.0 + 4500.0)
    assert points == 4


def test_no_odds_model_ignores_market_columns():
    """代替の予想は、渡した表の市場の列（オッズから作った値）が何であっても同じ答えになる。"""
    rng, names = np.random.default_rng(1), linear_model.columns(linear_model.USED)
    rows = pd.DataFrame({name: rng.normal(size=600) for name in names})
    rows["race_id"], rows["horse_no"] = np.repeat([f"20180101540101{at:02d}" for at in range(60)], 10), np.tile(np.arange(1, 11), 60)
    rows["race_date"], rows["is_target"], rows["finish"] = "2018-01-01", True, np.tile(np.arange(1, 11), 60)
    rows["lm"], rows["distance_m"], rows["field_size"], rows["class_order"] = np.log(0.1), 1300, 10, 1
    crowd, models = no_odds.fit(rows, "2019-01-01")
    first = no_odds.scores(crowd, models, rows)
    changed = rows.assign(lm=rng.normal(size=600), z_x_favorite=9.0, z_x_longshot=-9.0)
    pd.testing.assert_frame_equal(first, no_odds.scores(crowd, models, changed))


def test_fit_uses_only_races_before_the_end():
    rng, names = np.random.default_rng(2), linear_model.columns(["能力"])
    rows = pd.DataFrame({name: rng.normal(size=400) for name in linear_model.columns(linear_model.USED)})
    rows["race_id"], rows["horse_no"] = np.repeat([f"r{at:02d}" for at in range(40)], 10), np.tile(np.arange(1, 11), 40)
    rows["race_date"] = np.repeat(["2018-01-01", "2020-01-01"], 200)
    rows["is_target"], rows["finish"], rows["lm"] = True, np.tile(np.arange(1, 11), 40), np.log(0.1)
    assert names
    late = rows.assign(finish=np.where(rows["race_date"] >= "2019", 11 - rows["finish"], rows["finish"]))
    one, two = no_odds.fit(rows, "2019-01-01")[1][0], no_odds.fit(late, "2019-01-01")[1][0]
    np.testing.assert_allclose(one.betas[1], two.betas[1])


def test_target_is_always_bet():
    assert base.KOCHI_FINAL in base.ALWAYS
