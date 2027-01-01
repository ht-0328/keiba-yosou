"""ばんえいの部品のテスト: 材料に未来の情報が入らないこと・着順の確率・2段目の重み。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "banei"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402, F401
import ability  # noqa: E402
import decision  # noqa: E402
import features  # noqa: E402
import linear  # noqa: E402
import stage2  # noqa: E402
import strategy  # noqa: E402


def small_runs(days: int = 40, seed: int = 0) -> pd.DataFrame:
    """作り物の出走の表（1日 4 レース・8 頭立て）。"""
    rng, rows = np.random.default_rng(seed), []
    for day in range(days):
        date = pd.Timestamp("2018-01-01") + pd.Timedelta(days=7 * day)
        pool = rng.permutation(60)          # 同じ馬は1日に1回しか走らない
        for race in range(1, 5):
            horses = pool[8 * (race - 1):8 * race]
            order = rng.permutation(8) + 1
            for at, horse in enumerate(horses):
                rows.append({"rid": f"{date:%Y%m%d}83{race:02d}", "ymd": f"{date:%Y%m%d}", "date": date, "race_no": race, "post": f"{13 + race}:00".replace(":", ""), "umaban": at + 1, "waku": at + 1, "hid": f"h{horse}",
                             "jockey": f"j{rng.integers(8)}", "trainer": f"t{horse % 5}", "sex": "1", "age": 4.0, "load": 600.0 + 10 * rng.integers(10), "bw": 900.0 + 10 * rng.integers(10), "bw_change": 0.0,
                             "abnormal": 0, "finish": float(order[at]), "time": 100.0 + 4 * order[at], "win_odds": float(1 + rng.integers(1, 30)), "pop": float(at + 1), "water": 1.0 + rng.random() * 3,
                             "weather": 1.0, "prize1": 2700.0, "cond_name": "　　　Ｂ４－５", "kind": "05", "grade": "", "weight_rule": "8"})
    return pd.DataFrame(rows)


def test_材料は後の日や当日の結果を変えても変わらない() -> None:
    runs = small_runs()
    full, groups = features.build(runs, fit_until="2018-03-01")
    names = [name for some in groups.values() for name in some]
    day = sorted(runs["date"].unique())[30]
    changed = runs[runs["date"] <= day].copy()
    today = changed["date"] == day
    last = today & (changed["race_no"] == 4)
    changed.loc[last, ["finish", "time", "win_odds", "pop"]] = [8.0, 300.0, 99.0, 9.0]          # 当てるレースの結果とオッズを、でたらめにする
    cut, _ = features.build(changed, fit_until="2018-03-01")
    left = full[(full["date"] == day) & (full["race_no"] == 4)].set_index("horse_no")[names]
    right = cut[(cut["date"] == day) & (cut["race_no"] == 4)].set_index("horse_no")[names]
    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)          # 丸めの誤差に残る漏れも見つけるため、少しの違いも許さない


@pytest.mark.parametrize(("before", "used"), [(30, False), (40, False), (44, False), (45, True), (60, True)])
def test_当日の傾向は_45分以上前に発走したレースの結果だけを使う(before: int, used: bool) -> None:
    """買い目を決めるのは発走の 10 分前なので、直前のレースの結果は届いていないことがある。"""
    runs = small_runs()
    last_day, start = runs["date"] == sorted(runs["date"].unique())[30], 17 * 60 - before          # 4R は 17 時の発走。3R を、その before 分前の発走にする
    third = last_day & (runs["race_no"] == 3)
    runs.loc[third, "post"] = f"{start // 60:02d}{start % 60:02d}"
    changed = runs.copy()
    changed.loc[third, ["finish", "pop"]] = runs.loc[third, ["finish", "pop"]].to_numpy()[::-1]          # 3R の着順と人気を、逆の順に入れ替える
    names = ["day_n", "day_bias", "day_favourite", "gate_x_bias", "jockey_day_n", "jockey_day_surprise", "jockey_day_top3"]
    target = f"{runs.loc[third, 'ymd'].iloc[0]}8304"
    left, right = (table[table["race_id"] == target].set_index("horse_no")[names] for table, _ in (features.build(some, fit_until="2018-03-01") for some in (runs, changed)))
    assert left["day_n"].iloc[0] == (3 if used else 2)
    assert left.equals(right) is not used          # 使わないレースなら、着順を入れ替えても1桁も動かない


def test_前の行までの合計は今回の値を変えても1桁も動かない() -> None:
    """「累計 − 今回の値」で作ると、今回の値を足してから引くので、丸めの誤差に今回の結果が残る。"""
    keys = pd.Series(["a", "a", "a", "b", "b"])
    values = pd.Series([0.1, 0.2, 0.3, 0.7, 0.1])
    changed = values.copy()
    changed[[2, 4]] = [0.77, 123.4]          # それぞれの馬の最後の走の値だけを変える
    first, second = features.sum_before(values, [keys]), features.sum_before(changed, [keys])
    assert first.tolist() == [0.0, 0.1, 0.1 + 0.2, 0.0, 0.7]
    assert np.array_equal(first.to_numpy(), second.to_numpy())
    subtracted = [(part.groupby(keys).cumsum() - part).to_numpy() for part in (values, changed)]
    assert not np.array_equal(*subtracted)          # 前の書き方では、変えた値が残る


def test_前の行までの合計は欠損値を0として足す() -> None:
    values = pd.Series([1.0, np.nan, 2.0])
    assert features.sum_before(values, [pd.Series(["a", "a", "a"])]).tolist() == [0.0, 1.0, 1.0]


def test_着順の表は合計1で同じ馬が重ならない() -> None:
    order = stage2.order_table(np.array([0.3, 0.1, -0.5, 0.0]), np.array([0.1, 0.2, 0.0, -1.0]), np.zeros(4))
    assert order.sum() == pytest.approx(1.0)
    assert all(order[at, at].sum() == 0 and order[at, :, at].sum() == 0 and order[:, at, at].sum() == 0 for at in range(4))
    assert order.sum(axis=(1, 2)) == pytest.approx(ability.softmax(np.array([0.3, 0.1, -0.5, 0.0]), np.array([0])))


def test_重みは学べるレースが無ければ出発点のまま() -> None:
    model = stage2.Stage2().fit(pd.DataFrame())
    assert list(model.weights[1]) == list(stage2.FIRST.values())


def test_レースの中から当てる重みを取り戻せる() -> None:
    rng = np.random.default_rng(3)
    x, starts = rng.normal(size=(8 * 3000, 2)), np.arange(0, 8 * 3000, 8)
    p = ability.softmax(x @ np.array([1.0, -0.5]), starts)
    label = np.concatenate([rng.multinomial(1, p[at:at + 8] / p[at:at + 8].sum()) for at in starts]).astype(float)
    assert linear.fit_choice(x, label, starts, np.zeros(2), 1.0) == pytest.approx([1.0, -0.5], abs=0.08)


def test_隣の馬番の上乗せは隣の馬だけを来やすくする() -> None:
    flat, numbers = np.zeros(5), np.arange(1, 6)
    plain = stage2.order_table(flat, flat, flat)
    near = stage2.order_table(flat, flat, flat, numbers, np.array([0.4, 0.0, 0.0]), np.zeros(3))
    assert near.sum(axis=(1, 2)) == pytest.approx(plain.sum(axis=(1, 2)))          # 勝つ確率は変わらない
    assert near[0, 1].sum() > plain[0, 1].sum() and near[0, 4].sum() < plain[0, 4].sum()


def board(edge: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """8頭立ての馬の表と、全部の組の表（期待値はどれも ``edge``）。"""
    from itertools import combinations

    numbers = np.arange(1, 9)
    p = np.array([0.30, 0.20, 0.15, 0.12, 0.09, 0.07, 0.05, 0.02])
    horses = pd.DataFrame({"race_id": "r", "horse_no": numbers, "waku": numbers, "win": 0.8 / p, "p": p, "m": p, "s1": np.log(p), "s2": np.log(p), "s3": np.log(p), **{name: 0.0 for name in stage2.NEAR_COLUMNS}})
    rows = [("単勝", a, 0, 0) for a in numbers] + [("馬連", a, b, 0) for a, b in combinations(numbers, 2)] + [("3連複", *some) for some in combinations(numbers, 3)]
    return horses, pd.DataFrame(rows, columns=["ticket", "a", "b", "c"]).assign(p=0.1, ev=edge)


FRAMES = {number: number for number in range(1, 9)}
SOLD = ["単勝", "複勝", "馬連", "馬単", "ワイド", "3連複", "3連単"]


@pytest.mark.parametrize("budget", [None, 300, 500, 1000, 3000])
def test_買い目は印の馬だけで予算を超えない(budget: int | None) -> None:
    made = strategy.decide("r", *board(1.8), SOLD, budget=budget)
    assert decision.problems(made, FRAMES, SOLD) == []
    assert made.kind == decision.NORMAL and {bet[0] for bet in made.bets} <= set(strategy.PLAN.tickets)
    assert budget is None or sum(bet[4] for bet in made.bets) == budget


def test_割安な組が無ければ理由を書いて見送る() -> None:
    made = strategy.decide("r", *board(0.9), SOLD)
    assert decision.problems(made, FRAMES, SOLD) == []
    assert made.kind == decision.SKIP and "割安な組が無い" in made.reasons[0]


def test_消の馬は買わない() -> None:
    horses, table = board(1.8)
    horses.loc[0, "m"] = 0.60          # 1番人気だが、予想の勝つ確率は世間の半分
    made = strategy.decide("r", horses, table, SOLD)
    assert made.marks[1] == "消" and all(1 not in bet[1:4] for bet in made.bets)
    assert decision.problems(made, FRAMES, SOLD) == []


def test_売っていない券種は買わない() -> None:
    made = strategy.decide("r", *board(1.8), ["単勝", "複勝"])
    assert {bet[0] for bet in made.bets} == {"単勝"}


def test_オッズが古いレースは印だけで見送る() -> None:
    made = strategy.decide("r", *board(1.8), SOLD, stale=True)
    assert made.kind == decision.SKIP and "オッズが古い" in made.reasons[0] and decision.problems(made, FRAMES, SOLD) == []


def only(*kept: tuple[str, int, int, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """線を超える組が ``kept`` だけの表。"""
    horses, table = board(0.9)
    table.loc[[tuple(row) in kept for row in table[["ticket", "a", "b", "c"]].itertuples(index=False, name=None)], "ev"] = 1.8
    return horses, table


def shown(made: decision.Decision) -> dict[int, str]:
    assert decision.problems(made, FRAMES, SOLD) == []
    return dict(sorted(made.marks.items()))


def test_単勝を買う馬が本命になり残りは勝つ確率の順() -> None:
    horses, table = only(("単勝", 4, 0, 0), ("馬連", 1, 2, 0), ("馬連", 1, 3, 0))
    before = strategy.marks_of(horses)
    made = strategy.decide("r", horses, table, SOLD)
    assert [before[number] for number in (1, 2, 3, 4)] == ["◎", "○", "▲", "△"]
    assert [shown(made)[number] for number in (4, 1, 2, 3)] == ["◎", "○", "▲", "△"]
    assert set(made.marks) == set(before)
    assert made.reasons[1] == "4番は単勝を買う馬（勝つ見込み 12%）。勝つ見込みがいちばん高い馬は 1番（30%）"


def test_単勝が無ければいちばん多く買う馬が本命になる() -> None:
    horses, table = only(("馬連", 2, 3, 0), ("馬連", 3, 5, 0), ("3連複", 1, 2, 3))
    made = strategy.decide("r", horses, table, SOLD)
    assert shown(made)[3] == "◎" and "買い目の軸の馬" in made.reasons[1]
    tied = strategy.decide("r", *only(("馬連", 2, 3, 0)), SOLD)          # 回数が同じなら、勝つ確率の高いほう
    assert shown(tied)[2] == "◎"


def test_穴の印の馬が本命になるとその印は無くなる() -> None:
    horses, table = only(("単勝", 7, 0, 0))
    before, made = strategy.marks_of(horses), strategy.decide("r", horses, table, SOLD)
    assert before[7] == "☆"
    assert shown(made)[7] == "◎" and "☆" not in made.marks.values() and set(made.marks) == set(before)


def test_買う馬がはじめから本命なら印は変わらない() -> None:
    horses, table = only(("単勝", 1, 0, 0))
    made = strategy.decide("r", horses, table, SOLD)
    assert made.marks == strategy.marks_of(horses)
    assert made.reasons == ["単勝の期待値 1.80・どれかが当たる見込み 10%", "1番は単勝を買う馬で、勝つ見込みもいちばん高い（30%）"]


def test_見送りの印は今までどおり() -> None:
    horses, table = board(0.9)
    assert strategy.decide("r", horses, table, SOLD).marks == strategy.marks_of(horses)


def test_期待値の幅は違う値のときだけ書く() -> None:
    assert strategy.value_text(pd.DataFrame({"ev": [1.421, 1.419]})) == "1.42"
    assert strategy.value_text(pd.DataFrame({"ev": [1.31, 1.42]})) == "1.31〜1.42"
