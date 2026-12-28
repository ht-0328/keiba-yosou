"""南関東の改善の案（candidates_live.py）と、その元の部品（forms.py・frame_fix.py・luck_free.py）、購入率の比べ（rates.py・orders.py）のテスト。数字は作り物。"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel", ANALYSIS / "south"):
    sys.path.insert(0, str(folder))

import backtest  # noqa: E402
import candidates_live  # noqa: E402
import chosen  # noqa: E402
import decision  # noqa: E402
import e20_lottery  # noqa: E402
import e21_other_years  # noqa: E402
import forms  # noqa: E402
import frame_fix  # noqa: E402
import live_candidates  # noqa: E402
import luck_free  # noqa: E402
import orders  # noqa: E402
import rates  # noqa: E402
import settle  # noqa: E402
import setup  # noqa: E402
import strategy  # noqa: E402
import tickets  # noqa: E402

SMALL = ("単勝", "複勝", "馬連", "馬単", "ワイド", "3連複", "3連単")
FRAMED = (*SMALL, "枠連", "枠単")
SAME = frame_fix.Fix(pay=(0.0, 0.0, 0.0), spread=0.0, view=(0.0, 1.0, 0.0))          # 何も直さない係数
HALF = frame_fix.Fix(pay=(float(np.log(0.5)), 0.0, 0.0), spread=0.0, view=(0.0, 1.0, 0.0))          # 払戻の見込みを半分にする係数
JUDGES = {"両方": candidates_live.judge_both, "軸": candidates_live.judge_axis, "直し": partial(candidates_live.judge_fixed, HALF)}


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
    options = tickets.probabilities(tickets.order_table(p), horses["horse_no"], horses["frame"], ("単勝", "枠連"))
    options["ev"] = rng.uniform(0.4, 1.45, len(options))
    return horses, options[backtest.OPTION]


def inputs(count: int, races: int = 40) -> tuple[backtest.Inputs, pd.DataFrame]:
    """作り物のレース。1つはオッズが古く、1つはオッズの記録が無い。"""
    names = [f"r{seed:02d}" for seed in range(races)]
    made = {name: race(seed, count) for seed, name in enumerate(names)}
    horses = {name: made[name][0] for name in names if name != "r01"}
    return backtest.Inputs(horses, {name: made[name][1] for name in names}, dict.fromkeys(names, frozenset(FRAMED if count >= 9 else SMALL)), {"r00"}), pd.DataFrame({"race_id": names})


def main_bets(given: backtest.Inputs, name: str) -> list[tuple]:
    """決めた方式の買い目。"""
    return strategy.decide(name, given.horses[name], given.options[name], given.sold[name], chosen.RULE, name in given.stale).bets


def tickets_of(bets: list[tuple]) -> set[str]:
    return {bet[0] for bet in bets}


@pytest.mark.parametrize("count", [5, 8, 9, 12, 16])
@pytest.mark.parametrize("name", list(JUDGES))
def test_案はいつも記録できる形で_全レースを判断するか理由を返す(count: int, name: str) -> None:
    given, races = inputs(count)
    made, missing = candidates_live.every_race(JUDGES[name], given, races)
    assert live_candidates.output_problems(setup.TARGET, made, missing) == []
    assert {one.race_id for one in made} | set(missing) == set(races["race_id"])
    assert missing == {"r01": candidates_live.NO_ODDS}
    old = next(one for one in made if one.race_id == "r00")
    assert old.kind == decision.SKIP and "オッズが古い" in old.reasons[0]
    assert all(one.reasons for one in made)
    assert {one.confidence for one in made if one.bets} <= {"－"}          # 推奨度は付けない


def test_そろったレースだけの案は_買うなら決めた方式と同じ買い目で_そろわなければ見送る() -> None:
    given, races = inputs(12, 120)
    made, _ = candidates_live.every_race(candidates_live.judge_both, given, races)
    kinds = set()
    for one in made:
        bets = main_bets(given, one.race_id)
        both = tickets_of(bets) == {"単勝", "枠連"}
        assert one.bets == (bets if both else [])
        kinds.add(both)
    assert kinds == {True, False}


def test_単勝の馬の枠からの案は_単勝の馬の枠を含む枠連だけを買う() -> None:
    given, races = inputs(12, 120)
    made, _ = candidates_live.every_race(candidates_live.judge_axis, given, races)
    bought = [one for one in made if one.bets]
    assert bought and any(len(one.bets) > 1 for one in bought)
    for one in made:
        axis = [bet[1] for bet in main_bets(given, one.race_id) if bet[0] == "単勝"]
        assert [bet[1] for bet in one.bets if bet[0] == "単勝"] == axis          # 単勝は決めた方式と同じ（出ないレースは見送る）
        if one.bets:
            frame = given.horses[one.race_id].set_index("horse_no").loc[axis[0], "frame"]
            assert all(frame in bet[1:3] for bet in one.bets if bet[0] == "枠連") and one.marks[axis[0]] == "◎"


def test_見積もり直しの案は_直した期待値で線を引く() -> None:
    given, races = inputs(12, 120)
    same, _ = candidates_live.every_race(partial(candidates_live.judge_fixed, SAME), given, races)
    half, _ = candidates_live.every_race(partial(candidates_live.judge_fixed, HALF), given, races)
    for one, less in zip(same, half):
        if one.race_id in given.stale:
            continue
        options = given.options[one.race_id]
        able = options[(options["ticket"] == "枠連") & (options["p"] >= 0.01) & (options["ev"] >= candidates_live.FIXED_LINE)]
        assert sum(bet[0] == "枠連" for bet in one.bets) == min(len(able), 5)
        assert "枠連" not in tickets_of(less.bets)          # 期待値はどれも 1.45 以下なので、半分にすれば線に届かない
        assert [bet for bet in one.bets if bet[0] == "単勝"] == [bet for bet in less.bets if bet[0] == "単勝"]          # 単勝は直さない


def test_案の名前と数は_並行記録の決まりに合う() -> None:
    assert len(candidates_live.CANDIDATES) <= live_candidates.LIMIT
    for name in candidates_live.CANDIDATES:
        assert live_candidates.name_problem(name, ("決めた方式", "今の方式（実際の通知）")) == ""


def test_買い方の形の切り分けは_重ならず足すと全部になる() -> None:
    picks = pd.DataFrame({"race_id": ["a", "a", "b", "c", "c"], "ticket": ["単勝", "枠連", "枠連", "単勝", "単勝"]})
    assert set(forms.with_single(picks)["race_id"]) == {"a", "c"} and set(forms.without_single(picks)["race_id"]) == {"b"}
    assert set(forms.both(picks)["race_id"]) == {"a"}


def test_枠連の見積もりの直しは_作り物の偏りを当てる() -> None:
    rng = np.random.default_rng(1)
    p, ev = rng.uniform(0.02, 0.4, 40000), rng.uniform(0.6, 2.0, 40000)
    pay = ev / p
    truth = pay * np.exp(-0.05 - 0.3 * np.log(ev))          # 期待値の高い組ほど、実際の払戻は見込みより低い
    rows = pd.DataFrame({"p": p, "ev": ev, "pay": pay, "won": (rng.random(40000) < p).astype(float)})
    rows["back"] = truth * rows["won"]
    fix = frame_fix.learn(rows)
    assert np.allclose(fix.pay, (-0.05, -0.3, 0.0), atol=1e-6) and fix.spread == pytest.approx(0.0, abs=1e-9)
    ready = frame_fix.apply(rows, fix)
    assert np.allclose(ready["pay"], truth) and np.allclose(ready["ev"], ready["p"] * ready["pay"])
    assert abs(ready["p"].mean() - rows["won"].mean()) < 0.002          # 当たる確率の合計は、当たりの数に合う


def test_直しの係数は_当てる日を見ていない側で決める() -> None:
    days = pd.Series(["2024-08-01", "2025-03-01", "2025-09-01", "2026-05-01"])
    use, learn = zip(*[(days[part].tolist(), days[from_].tolist()) for part, from_ in frame_fix.folds(days)])
    assert sorted(sum(use, [])) == days.tolist()
    assert all(not set(one) & set(two) for one, two in zip(use, learn))
    assert learn[2] == ["2024-08-01", "2025-03-01"] and learn[3] == days.tolist()[:3]


def test_運を除いた見積もりの重みは_数える期間の当たりを見ない() -> None:
    rng = np.random.default_rng(2)
    size = 6000
    q = rng.uniform(0.02, 0.5, size)
    table = pd.DataFrame({"ticket": "枠連", "period": rng.choice(["作る", "選ぶ", "最後"], size), "q": q, "p": q, "pay": 0.75 / q, "won": (rng.random(size) < q).astype(float)})
    first, _ = luck_free.mixed(table)
    changed = table.assign(won=table["won"].where(table["period"] != "最後", 1.0))          # 「最後」の当たりだけを替える
    second, _ = luck_free.mixed(changed)
    last = (table["period"] == "最後").to_numpy()
    assert np.allclose(first[last], second[last]) and not np.allclose(first[~last], second[~last])
    assert abs(first.mean() - q.mean()) < 0.01


def test_購入率の線は_作るの全レースに対する割合で決まる(monkeypatch: pytest.MonkeyPatch) -> None:
    names = [f"r{number:02d}" for number in range(20)]
    monkeypatch.setattr(rates, "universe", lambda period: settle.Universe(pd.DataFrame({"race_id": names, "race_date": "2024-08-01"})))
    scores = pd.Series(np.arange(8.0), index=names[:8])          # 買う組のあるレースは 20 レース中 8 レース
    lines = rates.lines(scores)
    assert [(scores >= lines[rate]).sum() for rate in (0.05, 0.10, 0.25, 0.40)] == [1, 2, 5, 8]
    assert lines[0.50] == -np.inf          # 買えるレースが足りなければ、買えるレースの全部


def test_並べ方に渡す列に_結果と確定オッズは入っていない() -> None:
    assert not {"won", "back", "paid", "payout", "final", "q", "mix", "stake", "refunded", "period", "date"} & set(orders.SEEN)
    assert len({order.name for order in orders.ORDERS}) == len(orders.ORDERS)


def test_くじは全部のレースを選べば_ふつうの回収率と同じ() -> None:
    races = pd.DataFrame({"period": ["作る"] * 3 + ["最後"] * 2, "stake": [100.0, 200.0, 100.0, 100.0, 300.0], "paid": [0.0, 500.0, 0.0, 90.0, 270.0]})
    worst = e20_lottery.worst_by_lot(races, {"作る": 3, "最後": 2}, 10, np.random.default_rng(0))
    assert np.allclose(worst, 0.9)
    assert e20_lottery.worst_by_lot(races, {"作る": 1}, 200, np.random.default_rng(0)).min() == 0.0


def test_別の年の分け方は_重ならない2つに分ける() -> None:
    picks = pd.DataFrame({"race_id": ["a", "a", "a", "b", "c"], "ticket": ["単勝", "枠連", "枠連", "枠連", "単勝"], "a": [9, 2, 3, 1, 4], "b": [0, 6, 7, 2, 0], "frame_of": [6, np.nan, np.nan, np.nan, 4], "gap": [0.3, 0.3, 0.3, 0.1, 0.2]})
    made = {title: [part.index.tolist() for part in split(picks)] for title, split in e21_other_years.SPLITS.items()}
    assert list(made.values()) == [[[1, 2], [3]], [[1], [2]], [[0, 1, 2], [3, 4]], [[0, 1, 2, 4], [3]]]
