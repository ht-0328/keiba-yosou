"""高知ファイナルの改善の案（candidates_live.py・few_plan.py・value_plan.py）と、その元の部品（repaired_view.py・tally.py・year_swing.py・gap_fit.py・mixing.py・informed.py・pair_lift.py・bet_hope.py・old_boards.py）のテスト。数字は作り物。"""

from __future__ import annotations

import dataclasses
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel", ANALYSIS / "kochi"):
    sys.path.insert(0, str(folder))

import backtest  # noqa: E402
import base  # noqa: E402
import bet_hope  # noqa: E402
import candidates_live  # noqa: E402
import cases  # noqa: E402
import decision  # noqa: E402
import few_horses  # noqa: E402
import few_plan  # noqa: E402
import gap_fit  # noqa: E402
import informed  # noqa: E402
import k29_pairing  # noqa: E402
import live_candidates  # noqa: E402
import mixing  # noqa: E402
import money  # noqa: E402
import old_boards  # noqa: E402
import pair_lift  # noqa: E402
import places  # noqa: E402
import plan_results  # noqa: E402
import plans  # noqa: E402
import race_view  # noqa: E402
import repaired_view  # noqa: E402
import seen_periods  # noqa: E402
import shapes  # noqa: E402
import snapshot  # noqa: E402
import stage_model  # noqa: E402
import strategy  # noqa: E402
import strength_mix  # noqa: E402
import tally  # noqa: E402
import value_plan  # noqa: E402
import year_swing  # noqa: E402

SOLD = {"単勝", "複勝", "枠連", "馬連", "馬単", "ワイド", "3連複", "3連単"}
POWERS = {ticket: np.array([0.9, 0.75, 0.65]) for ticket in ("馬連", "馬単", "ワイド", "3連複", "3連単")}
WHEN = (few_plan.LIVE, few_plan.OLD, few_plan.NOTHING)
RACE = "2099010154010101"


def made_view(field: int = 12, seed: int = 0, sold: set[str] = SOLD, race: str = RACE) -> race_view.RaceView:
    rng = np.random.default_rng(seed)
    share = rng.dirichlet(np.full(field, 1.5))
    odds = np.round(0.8 / share, 1).clip(1.0)
    logs = np.log(1 / odds / (1 / odds).sum())
    order = stage_model.order_from_scores(logs * 0.9 + rng.normal(0, 0.3, field), *[logs * 0.7 + rng.normal(0, 0.3, field)] * 2)
    numbers = np.arange(1, field + 1)
    return race_view.RaceView(race, numbers, np.minimum((numbers + 1) // 2, 8), odds, np.maximum(odds / 4, 1.0), order, POWERS, sold)


def frames_of(view: race_view.RaceView) -> dict[int, int]:
    return dict(zip(view.numbers.tolist(), view.frames.tolist()))


def seen_of(view: race_view.RaceView, age: float = 0.0) -> snapshot.Snapshot:
    return snapshot.Snapshot(age, {int(number): (float(win), float(low)) for number, win, low in zip(view.numbers, view.win, view.place_low)}, frames_of(view))


def without(view: race_view.RaceView, gone: int) -> race_view.RaceView:
    """1頭を抜いた材料（あとで除外になった馬を、先に落とした表のまね）。"""
    keep = view.numbers != gone
    first, later = repaired_view.stages(view)
    return repaired_view.rebuilt(view, view.numbers[keep], view.frames[keep], view.win[keep], view.place_low[keep], first[keep], later[keep])


@pytest.mark.parametrize("field", [4, 5, 6, 8, 12, 14])
@pytest.mark.parametrize("name", list(candidates_live.DECIDES))
@pytest.mark.parametrize("odds_from", WHEN)
def test_どの案も_オッズの有無と頭数によらず_検査を通る買い目を必ず出し_3連単を1点以上入れる(field: int, name: str, odds_from: str) -> None:
    for seed in range(20):
        view = made_view(field, seed)
        found = candidates_live.DECIDES[name](view, odds_from)
        assert decision.problems(found, frames_of(view), SOLD) == []
        assert any(bet[0] == "3連単" for bet in found.bets)
        assert found.kind == (decision.NORMAL if odds_from == few_plan.LIVE else decision.FALLBACK)
        assert (found.confidence == "D") == (odds_from != few_plan.LIVE)
        assert found.reasons


@pytest.mark.parametrize("sold", [{"単勝", "複勝"}, {"単勝"}, {"馬単", "単勝"}, {"ワイド", "単勝"}, {"馬連", "3連複"}, {"馬連"}, {"3連単"}, {"馬単"}])
@pytest.mark.parametrize("name", list(candidates_live.DECIDES))
def test_案は売っている券種だけを買い_それでも買い目が必ず出る(sold: set[str], name: str) -> None:
    for odds_from in WHEN:
        view = made_view(12, 3, sold)
        assert decision.problems(candidates_live.DECIDES[name](view, odds_from), frames_of(view), sold) == []


def test_軸のある案の印と推奨度は_決めた方式と同じ馬と同じ値() -> None:
    for seed in range(40):
        view = made_view(12, seed)
        decided = strategy.decide(view)
        for plan in candidates_live.PLANS.values():
            found = few_plan.decide(view, plan)
            assert found.confidence == decided.confidence
            assert {mark: number for number, mark in found.marks.items() if mark in "◎○"} == {mark: number for number, mark in decided.marks.items() if mark in "◎○"}


def test_印の付いた馬は必ず買い_消の馬は買わない() -> None:
    for seed in range(40):
        view = made_view(12, seed)
        for decide in candidates_live.DECIDES.values():
            found = decide(view, few_plan.LIVE)
            bought = {number for bet in found.bets for number in bet[1:4] if number}
            assert {number for number, mark in found.marks.items() if mark != "消"} == bought


def test_軸2頭がそろう見込みの低いレースは_金額が小さい() -> None:
    grades = set()
    for seed in range(200):
        view = made_view(14, seed)
        for plan in candidates_live.PLANS.values():
            found = few_plan.decide(view, plan)
            full = sum(bet[4] for bet in few_plan.bets_of(view, plan.likely, plan.two_axis))
            assert (sum(bet[4] for bet in found.bets) < full) == (found.confidence == "C")
            grades.add(found.confidence)
    assert grades == {"A", "B", "C"}


def test_軸1頭の案は1番人気が全部の3連単の1着で_軸2頭の案は軸の2頭が全部の組に入る() -> None:
    view = made_view(12, 5)
    top = {mark: number for number, mark in strategy.decide(view).marks.items() if mark in "◎○"}
    for name, plan in candidates_live.PLANS.items():
        bets = few_plan.decide(view, plan).bets
        if plan.two_axis:
            assert all(set(top.values()) <= set(bet[1:4]) for bet in bets), name
        else:
            assert all(bet[1] == top["○"] for bet in bets if bet[0] == "3連単"), name
            assert all(top["○"] in bet[1:4] for bet in bets if bet[0] in ("ワイド", "馬連", "3連複")), name


def test_案の形は_比べた形の表の同じ名前のものと同じ組と金額() -> None:
    same = {"1頭軸に単勝を足す": "単300ワ300複200単1着6点・Cは単勝のほかを減らす", "2頭軸で相手を2頭に絞る": "軸2頭 単8点複（割安2頭）200ワ600連300・Cは半分", candidates_live.BY_VALUE: "期待値順 ワ500×3複100×10単100×5"}
    tried_forms, mine_forms = plans.PLANS | plans.value_mixes(), plan_results.candidate_forms()
    assert set(same) == set(mine_forms)
    for seed in range(60):
        view = made_view(12, seed)
        case = cases.Case(view, "作る", "2024-01-01", True, {}, {}, np.zeros(12, dtype=bool), np.zeros((8, 8), dtype=bool), np.full((8, 8), np.nan), None)
        for name, tried in same.items():
            mine = {(ticket, tuple(combo) if ticket == "3連単" else tuple(sorted(combo))): yen for ticket, combos, yen in mine_forms[name](case) for combo in combos}
            theirs = {(ticket, tuple(combo) if ticket == "3連単" else tuple(sorted(combo))): yen for ticket, combos, yen in tried_forms[tried](case) if yen for combo in combos}
            assert mine == theirs, (name, seed)


def test_除外馬を足し戻すと_全馬の確率の合計は1で_もとの馬どうしの比は変わらない() -> None:
    for seed in range(20):
        whole = made_view(10, seed)
        less = without(whole, 4)
        back = repaired_view.with_missing(less, seen_of(whole))
        assert back.numbers.tolist() == whole.numbers.tolist() and back.frames.tolist() == whole.frames.tolist()
        assert back.order.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(back.win, whole.win)
        others = back.numbers != 4
        np.testing.assert_allclose(back.p1[others] / back.p1[others].sum(), less.p1, rtol=1e-6)
        ratio = np.log(back.value / np.exp(np.log(back.value)[others].mean()))
        assert ratio[~others][0] <= ratio[others].max() and ratio[~others][0] >= ratio[others].min()          # いちばん割安・割高にはしない


def test_断面に抜けた馬が無ければ_材料をそのまま返す() -> None:
    view = made_view(10, 1)
    assert repaired_view.with_missing(view, seen_of(view)) is view


def test_点数を確率の表から取り戻すと_同じ着順の確率になる() -> None:
    for seed in range(20):
        view = made_view(9, seed)
        first, later = repaired_view.stages(view)
        np.testing.assert_allclose(stage_model.order_from_scores(first, later, later), view.order, atol=1e-9)


def test_古いオッズに入れ替えると_売れ方だけが替わり_売れ方からのずれは残る() -> None:
    view, other = made_view(10, 2), made_view(10, 3)
    moved = repaired_view.with_old_odds(view, seen_of(other, 40.0))
    np.testing.assert_allclose(moved.win, other.win)
    gap = np.log(moved.value) - np.log(view.value)
    np.testing.assert_allclose(gap - gap.mean(), 0.0, atol=1e-6)
    fewer = seen_of(without(other, 5), 40.0)
    assert repaired_view.with_old_odds(view, fewer) is None          # 断面に無い馬がいれば使わない


def board_of(minutes: int = 14) -> tuple[backtest.Board, dict[str, snapshot.Snapshot]]:
    """作り物の5レース: ふつう・除外馬が落ちている・古いオッズがある・古すぎるオッズしかない・断面が無い。"""
    races = [f"209901{day:02d}54010101" for day in range(1, 6)]
    whole = [made_view(11, seed, race=race) for seed, race in enumerate(races)]
    normal, spare = [whole[0], without(whole[1], 3)], whole[2:]
    seen = {races[0]: seen_of(whole[0]), races[1]: seen_of(whole[1]), races[2]: seen_of(made_view(11, 9), 30.0), races[3]: seen_of(made_view(11, 9), 300.0)}
    table = pd.DataFrame({"race_id": races, "date": [f"2099-01-{day:02d}" for day in range(1, 6)]})
    return backtest.Board(minutes, table, normal, spare, {}, {}, None), seen


@pytest.mark.parametrize("name", list(candidates_live.CANDIDATES))
def test_案の関数は_並行記録が記録できる形を_全レースについて返す(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    board, seen = board_of()
    monkeypatch.setattr(snapshot, "read", lambda minutes, races: seen)
    made, missing = candidates_live.CANDIDATES[name](14, board)
    assert missing == {} and [one.race_id for one in made] == board.races["race_id"].tolist()
    assert live_candidates.output_problems(base.KOCHI_FINAL, made, missing) == []
    assert [one.kind for one in made] == [decision.NORMAL] * 2 + [decision.FALLBACK] * 3
    places_bought = [any(bet[0] == "複勝" for bet in one.bets) for one in made]
    assert places_bought == [False, False, True, True, True]          # 買う時刻のオッズが無いときは、複勝を中心にする


def test_案は_あとで除外になった馬も_見えていたとおりに買う(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = made_view(11, 4)
    favorite = int(whole.numbers[whole.favorite])
    table = pd.DataFrame({"race_id": [RACE], "date": ["2099-01-01"]})
    monkeypatch.setattr(snapshot, "read", lambda minutes, races: {RACE: seen_of(whole)})
    board = backtest.Board(14, table, [without(whole, favorite)], [], {}, {}, None)
    back = repaired_view.with_missing(without(whole, favorite), seen_of(whole))
    for name, function in candidates_live.CANDIDATES.items():
        found = function(14, board)[0][0]
        assert found == candidates_live.DECIDES[name](back, few_plan.LIVE)
        assert name not in candidates_live.PLANS or found.marks[favorite] == "○"


def test_案の名前と数は_並行記録の決まりに合い_読み込める() -> None:
    usable, refused = live_candidates.load(ANALYSIS / "kochi", (places.MAIN_METHOD, places.CURRENT_METHOD))
    assert list(usable) == list(candidates_live.CANDIDATES) and len(usable) == live_candidates.LIMIT and refused == {}


def book_of(payouts: list[tuple], gone: list[tuple]) -> money.Book:
    sold = pd.DataFrame([(RACE, ticket, 1) for ticket in SOLD], columns=["race_id", "ticket", "sold"])
    return money.Book(pd.DataFrame(payouts, columns=["race_id", "ticket", "a", "b", "c", "payout"]), pd.DataFrame(gone, columns=["race_id", "kind", "number"]), sold)


def test_形を数える部品の精算は_共通の精算と同じ() -> None:
    """3着まで 3・1・5 番で決まり、7番が除外になったレース。9券種のうち売っている全部の券種を、返還の組も入れて買う。"""
    view = made_view(10, 7)
    first, second, third = 3, 1, 5
    frames = frames_of(view)
    payouts = [(RACE, "単勝", first, 0, 0, 450), *[(RACE, "複勝", number, 0, 0, yen) for number, yen in ((first, 150), (second, 210), (third, 330))], (RACE, "枠連", *sorted((frames[first], frames[second])), 0, 990), (RACE, "馬連", 1, 3, 0, 1500),
               (RACE, "馬単", 3, 1, 0, 2900), (RACE, "ワイド", 1, 3, 0, 410), (RACE, "ワイド", 3, 5, 0, 980), (RACE, "ワイド", 1, 5, 0, 700), (RACE, "3連複", 1, 3, 5, 2340), (RACE, "3連単", 3, 1, 5, 12340)]
    book = book_of(payouts, [(RACE, "馬", 7)])
    rows = {ticket: np.array([row[2:6] for row in payouts if row[1] == ticket], dtype=float) for ticket in cases.TICKETS}
    gone = {"馬": {(RACE, 7)}, "枠": set(), "同枠": set()}
    paid = {ticket: cases.grid(view, ticket, rows[ticket], 0.0, 100.0) for ticket in cases.TICKETS}
    case = cases.Case(view, "作る", "2099-01-01", True, {}, paid, *cases.refunds(view, gone), np.full((8, 8), np.nan), (2, 0, 4))
    group = [2, 0, 4, 6]          # 馬の位置（3・1・5・7番）
    lines = [("単勝", [(at,) for at in group], 200), ("複勝", [(at,) for at in group], 300), ("枠連", few_horses.frame_pairs(view, [(2, 0), (2, 4)]), 100)]
    lines += [(ticket, [combo for combo in permutations(group, 2) if ticket == "馬単" or combo[0] < combo[1]], 100) for ticket in ("馬連", "馬単", "ワイド")]
    lines += [("3連複", [tuple(sorted(combo)) for combo in {frozenset(part) for part in permutations(group, 3)}], 100), ("3連単", list(permutations(group, 3)), 100)]
    mine = tally.one(case, lines, ())
    bets = [(RACE, ticket, *([at + 1 for at in combo] if ticket == "枠連" else [int(view.numbers[at]) for at in combo]), *(0,) * (3 - len(combo)), yen) for ticket, combos, yen in lines for combo in combos]
    done = money.settle(pd.DataFrame(bets, columns=["race_id", "ticket", "a", "b", "c", "stake"]), book)
    assert (mine["stake"], mine["back"]) == (done["stake"].sum(), pytest.approx(done["paid"].sum()))
    assert mine["points"] == (done["stake"] > 0).sum() and mine["back"] > 0


def test_ぶれの計算の払戻は_着順ごとに組を1つずつ数えたものと同じ() -> None:
    view = made_view(8, 11)
    rng = np.random.default_rng(0)
    final = {ticket: rng.uniform(1.5, 90, (8,) * base.SIZE[ticket]) for ticket in cases.TICKETS}          # 8頭立てなので、枠も馬も8つ
    case = cases.Case(view, "作る", "2099-01-01", True, final, {}, np.zeros(8, dtype=bool), np.zeros((8, 8), dtype=bool), np.full((8, 8), np.nan), None)
    lines = [("単勝", [(1,)], 100), ("複勝", [(2,)], 100), ("ワイド", [(1, 2)], 200), ("馬連", [(1, 2)], 100), ("馬単", [(2, 1)], 100), ("枠連", few_horses.frame_pairs(view, [(1, 2)]), 100), ("3連複", [(1, 2, 3)], 100), ("3連単", [(1, 3, 2)], 100)]
    table = year_swing.payoff(case, lines)
    for order in [(1, 2, 3), (2, 1, 3), (1, 3, 2), (3, 2, 1), (4, 5, 6), (0, 1, 2)]:
        frames = {view.frames[order[0]] - 1, view.frames[order[1]] - 1}
        won = 0.0
        for ticket, combos, yen in lines:
            for combo in combos:
                hit = {"単勝": combo[0] == order[0], "複勝": combo[0] in order, "ワイド": set(combo) <= set(order), "馬連": set(combo) == set(order[:2]), "馬単": combo == order[:2], "枠連": set(combo) == frames,
                       "3連複": set(combo) == set(order), "3連単": combo == order}[ticket]
                won += final[ticket][combo] * tally.OVER_LOW.get(ticket, 1.0) * yen if hit else 0.0
        assert table[order] == pytest.approx(won), order


def test_人気順の相手は_2番人気から4番人気() -> None:
    view = made_view(12, 8)
    case = cases.Case(view, "作る", "2024-01-01", True, {}, {}, np.zeros(12, dtype=bool), np.zeros((8, 8), dtype=bool), np.full((8, 8), np.nan), None)
    for plan in candidates_live.PLANS.values():
        used = {int(view.rank[at]) for _, combos, _ in plan_results.by_popularity(plan)(case) for combo in combos for at in combo}
        assert used == {1, 2, 3, 4}


def test_オッズが無いときの買い目は_どの案も同じ() -> None:
    for seed in range(20):
        view = made_view(12, seed)
        for odds_from in (few_plan.OLD, few_plan.NOTHING):
            made = [decide(view, odds_from) for decide in candidates_live.DECIDES.values()]
            assert all((one.bets, one.marks, one.confidence) == (made[0].bets, made[0].marks, "D") for one in made)


def test_期待値の順の案は_全部の組の中で期待値の高いものから買う() -> None:
    for seed in range(10):
        view = made_view(9, seed)
        bets = value_plan.decide(view).bets
        for ticket, (count, yen) in value_plan.POINTS.items():
            groups = permutations(range(9), 3) if ticket == "3連単" else combinations(range(9), base.SIZE[ticket])
            value = {tuple(int(view.numbers[at]) for at in combo): view.chance(ticket)[combo] * view.price(ticket)[combo] for combo in groups}
            best = sorted(value, key=value.get, reverse=True)[:count]
            mine = {tuple(number for number in bet[1:4] if number) for bet in bets if bet[0] == ticket}
            assert mine == set(best) and {bet[4] for bet in bets if bet[0] == ticket} == {yen}


def test_期待値の順の案の印は_金額の多い順で_1番人気は組に入ったときだけ買う() -> None:
    with_favorite = set()
    for seed in range(60):
        view = made_view(12, seed)
        found = value_plan.decide(view)
        amount = value_plan.amounts_of(found.bets)
        names = {mark: number for number, mark in found.marks.items() if mark in "◎○▲"}
        assert amount[names["◎"]] == max(amount.values()) and amount[names["◎"]] >= amount[names["○"]] >= amount[names["▲"]]
        assert list(found.marks.values()).count("☆") <= 1
        favorite = int(view.numbers[view.favorite])
        assert (found.marks.get(favorite, "消") != "消") == (favorite in amount)
        assert any(f"1番人気の {favorite}番は" in line and ("入ったので買う" in line) == (favorite in amount) for line in found.reasons)
        with_favorite.add(favorite in amount)
    assert with_favorite == {True, False}


def priced_case(view: race_view.RaceView, period: str = "作る", seed: int = 0) -> cases.Case:
    """確定オッズと結果のある作り物の1レース（結果は、予想の確率から引く）。"""
    rng, field = np.random.default_rng(seed), len(view.numbers)
    market = np.exp(np.log(view.order + 1e-6) * 0.8)
    market = np.where(view.order > 0, market, 0.0)
    finish = np.unravel_index(rng.choice(view.order.size, p=(view.order / view.order.sum()).ravel()), view.order.shape)
    final = {"3連単": np.divide(0.75 * market.sum(), market, out=np.full(market.shape, np.nan), where=market > 0)}
    paid = {"3連単": np.zeros(view.order.shape)}
    paid["3連単"][finish] = final["3連単"][finish]
    empty = np.zeros((8, 8), dtype=bool)
    return cases.Case(view, period, "2099-01-01", True, final, paid, np.zeros(field, dtype=bool), empty, np.full((8, 8), np.nan), tuple(int(at) for at in finish))


def test_混ぜ方は_予想が正しければ1に近く_市場が正しければ0に近い() -> None:
    right = [priced_case(made_view(8, seed, race=f"r{seed}"), seed=seed) for seed in range(400)]
    rows = mixing.logs(right, "3連単")
    assert len(rows) == 400 and rows["差"].mean() > 0
    assert mixing.best(rows)[0] > 0.6
    swapped = []
    for case in right:          # 予想と市場を入れ替えると、市場のほうが正しい
        market = cases.close_chance(case, "3連単")
        price = np.divide(0.75, case.view.order, out=np.full(market.shape, np.nan), where=case.view.order > 0)
        swapped.append(dataclasses.replace(case, view=dataclasses.replace(case.view, order=market), final={"3連単": price}))
    assert mixing.best(mixing.logs(swapped, "3連単"))[0] < 0.4


def test_見込みの物差しは_買い目を組んだ予想でなく_渡した予想で数える() -> None:
    case = priced_case(made_view(8, 3))
    other = dataclasses.replace(case, view=dataclasses.replace(case.view, order=np.roll(case.view.order, 1, axis=0)))
    ones = {"3連単": 1.0}
    combo = [(0, 1, 2)]
    plain, known = tally.Scale(ones), tally.Scale(ones, [other])
    assert tally.one(case, [("3連単", combo, 100)], [plain, known])["hope0"] == pytest.approx(100 * case.view.order[0, 1, 2] * case.final["3連単"][0, 1, 2])
    assert tally.one(case, [("3連単", combo, 100)], [plain, known])["hope1"] == pytest.approx(100 * other.view.order[0, 1, 2] * np.nan_to_num(case.final["3連単"][0, 1, 2]))


def test_締め切りの予想は_馬の並びを合わせ_いない馬がいれば止める(monkeypatch: pytest.MonkeyPatch) -> None:
    view = made_view(7, 2)
    first, later = repaired_view.stages(view)
    rows = pd.DataFrame({"horse_no": view.numbers, "s1": first, "s2": later, "s3": later}).sample(frac=1.0, random_state=0).set_index("horse_no")
    monkeypatch.setattr(informed, "by_race", lambda: {RACE: rows})
    np.testing.assert_allclose(informed.order_of(view), view.order, atol=1e-9)
    monkeypatch.setattr(informed, "by_race", lambda: {RACE: rows.drop(index=3)})
    with pytest.raises(ValueError):
        informed.order_of(view)


def test_強さの混ざり方は_倍率1だけなら今の予想と同じ確率になる(monkeypatch: pytest.MonkeyPatch) -> None:
    view = made_view(7, 5)
    first, later = repaired_view.stages(view)
    monkeypatch.setattr(informed, "by_race", lambda: {RACE: pd.DataFrame({"s1": first, "s2": later, "s3": later}, index=view.numbers)})
    case = priced_case(view)
    assert strength_mix.chances(case)[strength_mix.NOW] == pytest.approx(view.order[case.finish])
    only = np.where(np.arange(len(strength_mix.TIMES)) == strength_mix.NOW, 1.0, 0.0)
    np.testing.assert_allclose(strength_mix.order_of(case, only), view.order, atol=1e-9)
    assert strength_mix.learn(np.tile(only + 0.01, (50, 1)))[strength_mix.NOW] > 0.99


def test_そろう着順の印は_2頭とも3着以内で_どちらかが1着の着順だけ() -> None:
    view = made_view(8, 4)
    case, horse, favorite = priced_case(view), few_horses.cheap_order(view)[0], view.favorite
    mask = pair_lift.spots(case, horse)
    for order in permutations(range(8), 3):
        assert mask[order] == ({horse, favorite} <= set(order) and order[0] in (horse, favorite)), order
        assert mask[order] == k29_pairing.came(dataclasses.replace(case, finish=order), horse, favorite)
    assert view.order[mask].sum() == pytest.approx(k29_pairing.together(view.order, horse, favorite))


def test_そろいやすさを増やすと_そろう着順だけが倍率どおり増え_合計は1のまま() -> None:
    view = made_view(10, 2)
    order, case = view.order / view.order.sum(), priced_case(view)
    masks = [pair_lift.spots(case, horse) for horse in few_horses.cheap_order(view)[:2]]
    found = pair_lift.lifted(order, masks, (1.4, 1.2))
    rest = ~(masks[0] | masks[1]) & (order > 0)
    assert found.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(found[masks[0]], order[masks[0]] * 1.4)
    np.testing.assert_allclose(found[masks[1] & ~masks[0]], order[masks[1] & ~masks[0]] * 1.2)
    assert np.ptp(found[rest] / order[rest]) < 1e-9 and (found[rest] < order[rest]).all()
    np.testing.assert_allclose(pair_lift.lifted(order, [], ()), order)


def test_そろいやすさの倍率は_そろった回数を見込みの回数で割ったもの(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(informed, "order_of", lambda view: view.order)
    table = [priced_case(made_view(8, seed, race=f"r{seed}"), seed=seed) for seed in range(60)]
    for place in (1, 2, 3):
        masks = [pair_lift.spots(case, few_horses.cheap_order(case.view)[place - 1]) for case in table]
        hits = sum(mask[case.finish] for mask, case in zip(masks, table))
        assert pair_lift.ratio(table, place) == pytest.approx(hits / sum(case.view.order[mask].sum() for mask, case in zip(masks, table)))
    unfinished = dataclasses.replace(table[0], finish=None)
    assert pair_lift.ratio([*table, unfinished], 1) == pair_lift.ratio(table, 1)


def test_買い目の表から数える見込みは_形から数える見込みと同じで_物差しの無い点は数えない(monkeypatch: pytest.MonkeyPatch) -> None:
    weights = {"3連単": 0.6, "枠連": 0.9}
    monkeypatch.setattr(informed, "scale", lambda table: tally.Scale(weights, table))
    table = [priced_case(without(made_view(10, seed, race=f"r{seed}"), 2), seed=seed) for seed in range(4)]          # 2番のいないレース（馬の位置と馬番がずれる）
    for case in table:
        case.final["枠連"], case.paid["枠連"] = np.full((8, 8), 12.5), np.zeros((8, 8))
    lines = {case.view.race_id: [("3連単", few_horses.top_by(case.view, "3連単", list(permutations(range(5), 3)), 7), 100), ("枠連", [(0, 1), (2, 2)], 300)] for case in table}
    whole = tally.run(table, lambda case: lines[case.view.race_id], [tally.Scale(weights, table)])
    bets = [(case.view.race_id, ticket, *([at + 1 for at in combo] if ticket == "枠連" else [int(case.view.numbers[at]) for at in combo]), *(0,) * (3 - len(combo)), yen) for case in table for ticket, combos, yen in lines[case.view.race_id] for combo in combos]
    unknown = [("r0", "3連単", 1, 2, 3, 100), ("r1", "馬連", 2, 5, 0, 100), ("表に無いレース", "3連単", 1, 3, 4, 100)]          # いない馬の入る組・いない馬の組だけの券種・材料の無いレース
    done = bet_hope.Hope(table).added(pd.DataFrame(bets + unknown, columns=["race_id", "ticket", "a", "b", "c", "stake"]))
    assert done["見込み"].isna().sum() == len(unknown)
    assert done["見込み"].sum() == pytest.approx(whole["hope0"].sum())
    assert bet_hope.rate(done) == pytest.approx(whole["hope0"].sum() / whole["stake"].sum())


def test_期間で切った材料の表は_その期間のレースだけを持つ() -> None:
    races, days = ["2023010154010101", "2025010154010101", "2026050154010101"], ["2023-01-01", "2025-01-01", "2026-05-01"]
    views = [made_view(8, seed, race=race) for seed, race in enumerate(races)]
    board = backtest.Board(17, pd.DataFrame({"race_id": races, "date": days}), views[:2], views[2:], {}, {}, None)
    parts = {period: old_boards.part(board, period) for period in seen_periods.PERIODS}
    assert [part.races["race_id"].tolist() for part in parts.values()] == [[race] for race in races]
    assert [[(view.race_id, fallback) for view, fallback in part.views] for part in parts.values()] == [[(races[0], False)], [(races[1], False)], [(races[2], True)]]
    assert {part.minutes for part in parts.values()} == {17}


def test_人気の範囲を絞った期待値の順は_その範囲の馬だけで組む() -> None:
    view = made_view(12, 6)
    case = priced_case(view)
    for ticket in ("ワイド", "馬単", "3連複", "3連単"):
        used = {int(view.rank[at]) for _, combos, _ in shapes.best_form(ticket, 10, "期待値", last=6)(case) for combo in combos for at in combo}
        assert used and max(used) <= 6
        sold = shapes.most_sold(ticket, 3)(case)[0][1]
        assert [view.price(ticket)[combo] for combo in sold] == sorted(view.price(ticket)[combo] for combo in sold) and len(set(sold)) == 3


def rows_for_gap(races: int = 80, field: int = 8) -> pd.DataFrame:
    """作り物の着順の表（2020年と2026年に半分ずつ）。"""
    rng = np.random.default_rng(4)
    out = pd.DataFrame({"race_id": np.repeat([f"r{at:03d}" for at in range(races)], field), "horse_no": np.tile(np.arange(1, field + 1), races), "race_date": np.repeat(["2020-06-01", "2026-05-01"], races * field // 2), "period": np.repeat(["作る", "最後"], races * field // 2)})
    out["finish"] = np.concatenate([rng.permutation(np.arange(1, field + 1)) for _ in range(races)])
    return out.assign(lm=rng.normal(size=len(out)), gap1=rng.normal(size=len(out)), gap2=rng.normal(size=len(out)), 枠連=rng.normal(size=len(out)), 馬連=rng.normal(size=len(out)), 複勝=rng.normal(size=len(out)))


def test_ずれの直しは_確かめる日より前のレースだけで学ぶ(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = rows_for_gap()
    monkeypatch.setattr(gap_fit, "CUTS", ("2026-01-01", "2099-01-01"))
    _, weight = gap_fit.gains(rows, "倍率＋枠連")
    late = rows["race_date"] >= "2026"
    changed = rows.assign(finish=np.where(late, 9 - rows["finish"], rows["finish"]))
    assert gap_fit.gains(changed, "倍率＋枠連")[1] == weight


def test_並べ方は_買う時刻の材料だけから決まる() -> None:
    """並べ方の関数は RaceView だけを受け取る（結果と確定オッズを持つ Case は渡さない）。"""
    view = made_view(12, 9)
    for name, order in shapes.ORDERS.items():
        found = order(view)
        assert len(found) == len(set(found)) and set(found) <= set(range(12)), name
