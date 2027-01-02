"""交流重賞の重点改善の部品（馬の並び・型に合わせた形・型を入れた確率・成績の数え方・並行記録の案・広げた対象の扱い）を、合成データで確かめる。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel", ANALYSIS / "graded"):
    sys.path.insert(0, str(folder))

import base  # noqa: E402
import candidates_live as live  # noqa: E402
import decision  # noqa: E402
import g_points as points  # noqa: E402
import g_shapes  # noqa: E402
import g_typed as typed  # noqa: E402
import live_candidates  # noqa: E402
import strategy  # noqa: E402
import tickets  # noqa: E402
from g_card import Card  # noqa: E402
from g_field import Field  # noqa: E402
from g_typed_card import TypedCard  # noqa: E402

RACE, POWERS = "2026122944120811", (0.8, 0.75)
CURVE = {ticket: [0.05, 0.9, 0.0] for ticket in base.TICKETS}
PARAMS = {"powers": list(POWERS), "market_powers": [0.9, 0.82], "curve": CURVE}
WINS = [1.8, 4.0, 6.0, 9.0, 15.0, 30.0, 60.0, 90.0, 150.0, 200.0]
SIDES = [True, True, False, True, False, True, False, False, False, False]
ZERO = np.zeros(len(typed.NAMES))


def horses(wins: list[float] = WINS, sides: list[bool] = SIDES) -> pd.DataFrame:
    """9・10 番だけが同じ枠（8 枠）に2頭入る。"""
    count = len(wins)
    return pd.DataFrame({"horse_no": range(1, count + 1), "frame": [1, 2, 3, 4, 5, 6, 7, 7, 8, 8][:count], "is_jra": sides[:count], "p_own": 1 / count, "win": wins, "place_low": [max(1.0, win / 4) for win in wins]})


def card(race: str = RACE, wins: list[float] = WINS, sold: tuple[str, ...] = base.TICKETS, has_odds: bool = True) -> Card:
    return Card(race, horses(wins), sold, PARAMS, has_odds)


def ready(model: typed.Typed, wins: list[float] = WINS) -> pd.DataFrame:
    table = horses(wins).assign(distance=1600, venue="44")
    table["m"] = (1 / table["win"]) / (1 / table["win"]).sum()
    table["pop"] = table["m"].rank(ascending=False, method="first").astype(int)
    return table.assign(side_rank=table.groupby("is_jra")["m"].rank(ascending=False, method="first").astype(int))


# ---- 型を入れた確率 ----

def test_足し算が無ければ_元の割り振りと同じ確率になる():
    model = typed.Typed((1.0, *POWERS), (ZERO, ZERO, ZERO))
    table = ready(model)
    order = model.order(table)
    assert order.sum() == pytest.approx(1.0) and np.allclose(order, tickets.order_table(table["m"], *POWERS))


def test_中央の4番手に足すと_その馬の勝つ確率だけが上がる():
    beta = ZERO.copy()
    beta[typed.NAMES.index("中央の4番手以下")] = 0.3
    table = ready(typed.Typed((1.0, *POWERS), (ZERO, ZERO, ZERO)))
    win = typed.Typed((1.0, *POWERS), (beta, ZERO, ZERO)).order(table).sum(axis=(1, 2))
    fourth = (table["is_jra"] & (table["side_rank"] == 4)).to_numpy()
    assert fourth.sum() == 1 and (win[fourth] > table["m"][fourth]).all() and (win[~fourth] < table["m"][~fourth]).all()


def test_係数は_名前で書いて_名前で読み戻す():
    model = typed.Typed((1.0, *POWERS), tuple(np.arange(len(typed.NAMES)) + stage for stage in range(3)))
    saved = json.loads(json.dumps(model.saved(), ensure_ascii=False))
    saved["betas"] = [dict(reversed(list(beta.items()))) for beta in saved["betas"]]          # 並びが変わっても取り違えない
    back = typed.Typed.read(saved)
    assert back.powers == model.powers and all(np.array_equal(a, b) for a, b in zip(back.betas, model.betas))


# ---- 馬の並びと、型に合わせた形 ----

def test_相手は本命を除いて_売れている順に数える():
    field = Field.of(RACE, horses(), 1600)
    assert (field.top, field.partners(3), field.best_local(), field.jra_at(4)) == (1, (2, 4, 6), (3,), (6,))
    local_top = Field.of(RACE, horses(sides=[False, True, False] + [True] * 7), 1600)
    assert local_top.partners(2) == (2, 4) and local_top.best_local() == (3,)          # ◎ が地方の馬なら、相手の地方は次の馬
    few = Field.of(RACE, horses(sides=[True] + [False] * 9), 1600)
    assert few.jra_at(4) == (1,) and few.partners(3) == ()          # 中央の馬が足りなければ、いる馬だけ


@pytest.mark.parametrize("name", list(g_shapes.shapes(0.3)))
@pytest.mark.parametrize("sides", [SIDES, [True] + [False] * 9, [False] * 10, [False, True] * 5, [True] * 10])
@pytest.mark.parametrize("distance", [1400, 1900, 2100])
def test_どの形も_同じ馬を2度使わず_同じ組を2度買わない(name, sides, distance):
    for venue in ("44", "45"):
        field = Field.of(RACE[:8] + venue + RACE[10:], horses(sides=sides), distance)
        bets = g_shapes.shapes(0.3)[name](field)
        assert len({bet[:4] for bet in bets}) == len(bets)
        for ticket, a, b, c, yen in bets:
            used = [number for number in (a, b, c) if number]
            assert len(used) == base.SIZE[ticket] == len(set(used)) and set(used) <= set(field.ranked) and yen % 100 == 0
            assert ticket not in base.UNORDERED or used == sorted(used)


# ---- 成績の数え方 ----

def test_買い目の無いレースは決めた方式で埋め_上位5件を除いても買った額は残す():
    races = pd.DataFrame({"race_id": [f"r{number}" for number in range(8)], "date": [f"2026-01-0{number + 1}" for number in range(8)]})
    bets = pd.DataFrame({"race_id": [f"r{number}" for number in range(6)] * 2, "stake": 100, "paid": [900, 0, 0, 0, 0, 0] + [0, 0, 100, 0, 0, 0], "payout": 0})
    now = pd.DataFrame({"race_id": races["race_id"], "stake": 100, "paid": 110, "payout": 110})
    value = points.measure(bets, races, now, rounds=50)
    assert (value["レース"], value["自分の形で買ったレース"], value["当たり"], value["買った額"]) == (8, 6, 4, 1400)          # 当たり = 自分の形 2 ＋ 埋めた 2
    assert value["回収率"] == pytest.approx(1220 / 1400) and value["上位5件除き"] == pytest.approx(0.0)
    assert value["当たっても赤字"] == pytest.approx(1 / 4)          # r2 は 200 円買って 100 円


# ---- 並行記録の案 ----

FRAMES = pd.DataFrame([(RACE, a, b, 3.0 * a * b) for a in range(1, 9) for b in range(a, 9) if a != b or a >= 7], columns=["race_id", "a", "b", "odds"])


@pytest.fixture
def prepared(monkeypatch, tmp_path):
    """係数のファイルと、レース・枠連のオッズの読み取りを、合成データに差し替える。"""
    models = tmp_path / "typed-models.json"
    models.write_text(json.dumps({"前": {}, "2026": typed.Typed((1.0, *POWERS), (ZERO, ZERO, ZERO)).saved()}, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(live, "MODELS", models)
    monkeypatch.setattr(live.odds, "races", lambda target, period: pd.DataFrame({"race_id": [RACE, "2027010244120811"], "distance": [2000, 1600]}))
    monkeypatch.setattr(live.odds, "live", lambda target, period, minutes: (None, FRAMES, None))


def frames(used: Card) -> dict[int, int]:
    return dict(zip(used.horses["horse_no"], used.horses["frame"]))


@pytest.mark.parametrize("name", list(live.CANDIDATES))
@pytest.mark.parametrize("used", [card(), card(has_odds=False), card(wins=[np.nan] * 10), card(sold=("単勝", "複勝")), card(sold=("単勝",)), card(wins=[1.4, 3.0, 8.0, 20.0, 40.0]), card("2027010244120811")])
def test_どの案も_どんな入力でも買い目を出す(prepared, name, used):
    made, missing = live.CANDIDATES[name](14, {used.race_id: used})
    assert missing == {} and len(made) == 1 and live_candidates.output_problems(base.GRADED, made, missing) == []
    assert decision.problems(made[0], frames(used), used.sold) == [] and made[0].reasons


def test_案の買い目は_決まりどおり(prepared):
    made = {name: function(14, {RACE: card()})[0][0] for name, function in live.CANDIDATES.items()}
    board = live.typed_cards(14, {RACE: card()}, live.LIVE)[RACE].board
    place, wide, frame = [board[board["ticket"] == ticket] for ticket in ("複勝", "ワイド", "枠連")]
    assert made["型入りの複勝1点"].bets == [("複勝", 1, 0, 0, 100)] and place.loc[place["p"].idxmax(), "a"] == 1
    assert [bet[1:3] for bet in made["型入りのワイド2点"].bets] == list(wide.nlargest(2, "p")[["a", "b"]].itertuples(index=False, name=None))
    likely = frame[frame["p"] >= frame["p"].max() / 3]
    assert [bet[1:3] for bet in made["型入りの枠連3点"].bets] == list(likely.nlargest(3, "value")[["a", "b"]].itertuples(index=False, name=None))
    assert all(one.kind == decision.NORMAL for one in made.values())


def test_買えないレースは_決めた方式の買い目を_代替として出す(prepared):
    for used in (card(has_odds=False), card(sold=("単勝", "複勝"))):
        one = live.CANDIDATES["型入りの枠連3点"](14, {RACE: used})[0][0]
        assert one.bets == strategy.decide(used).bets and one.kind == decision.FALLBACK and "決めた方式の買い目にした" in one.reasons[0]


def test_決めた方式も作れないレースは_理由を残す(prepared):
    empty = Card(RACE, horses().iloc[:1], base.TICKETS, PARAMS, False)
    for function in live.CANDIDATES.values():
        made, missing = function(14, {RACE: empty})
        assert made == [] and "有効な買い目を作れない" in missing[RACE]


def test_枠の買い目では_買う枠ごとに印の付いた馬がいる():
    model = typed.Typed((1.0, *POWERS), (ZERO, ZERO, ZERO))
    one = TypedCard.of(card(), 1600, model, FRAMES)
    picks = one.board[(one.board["ticket"] == "枠連") & one.board[["a", "b"]].apply(tuple, axis=1).isin([(8, 8), (1, 8), (1, 2)])]
    marks = live.marks_of(one, picks)
    assert {9, 10, 1, 2} <= set(marks) and list(marks.values()).count("◎") == 1 and marks[1] == "◎"          # ゾロ目の枠は2頭とも。◎ は買い目にいちばん多く入る馬


def test_枠連のオッズが見えていれば_そのオッズで期待値を出す():
    model = typed.Typed((1.0, *POWERS), (ZERO, ZERO, ZERO))
    seen, blind = [TypedCard.of(card(), 1600, model, frame).board.query("ticket == '枠連'") for frame in (FRAMES, FRAMES.iloc[:0])]
    assert seen["seen"].all() and np.allclose(seen["price"], 3.0 * seen["a"] * seen["b"]) and not blind["seen"].any()


def test_案の名前と数は_並行記録の受け口を通る():
    usable, refused = live_candidates.load(ANALYSIS / "graded", ("決めた方式", "今の方式（実際の通知）", "荒れやすい交流重賞の4・5番人気の単勝"))
    assert list(usable) == list(live.CANDIDATES) and refused == {}


# ---- 広げた対象 ----

def test_格の無い交流重賞にも予想を付け_足りない年だけ作り直す(monkeypatch, tmp_path):
    import c04_ability as ability

    listed = {"races": {"r3"}}
    monkeypatch.setattr(ability.g, "DATA", tmp_path)
    monkeypatch.setattr(ability.g, "graded_races", lambda end: pd.DataFrame({"race_id": sorted(listed["races"])}))
    table = pd.DataFrame({"race_id": ["r1", "r2", "r3", "r4"], "race_date": "2026-05-01", "kind": ["交流重賞", "地方の重賞", "地方の重賞", "地方の重賞"]})
    assert list(ability.wanted(table)) == [True, False, True, False]
    calls = []

    def predicted(table: pd.DataFrame, first: str, end: str) -> pd.DataFrame:
        calls.append(first)
        return table.loc[ability.wanted(table), ["race_id"]]

    monkeypatch.setattr(ability, "predict_year", predicted)
    table.to_parquet(tmp_path / "features.parquet")
    assert list(ability.saved_year(table, 2026, "")["race_id"]) == ["r1", "r3"] and len(calls) == 1
    ability.saved_year(table, 2026, "")
    assert len(calls) == 1          # そろっていれば、作り直さない
    listed["races"].add("r4")
    assert list(ability.saved_year(table, 2026, "")["race_id"]) == ["r1", "r3", "r4"] and len(calls) == 2


def test_年の初めで_交流重賞がまだ走っていなければ_前の年までの予想だけを書く(monkeypatch, tmp_path):
    import c04_ability as ability

    monkeypatch.setattr(ability.g, "DATA", tmp_path)
    monkeypatch.setattr(ability.g, "graded_races", lambda end: pd.DataFrame({"race_id": ["r1", "r3"]}))
    monkeypatch.setattr(ability.common, "lower_priority", lambda: None)
    monkeypatch.setattr(ability.sys, "argv", ["c04_ability.py", "最後"])

    def predicted(table: pd.DataFrame, first: str, end: str) -> pd.DataFrame:
        rows = table[(table["race_date"] >= first) & (table["race_date"] < end) & ability.wanted(table)]
        if rows.empty:
            raise ValueError("当てる行が無い")          # 木のモデルは、0 行の表を渡すと止まる
        return rows.assign(code=0)

    monkeypatch.setattr(ability, "predict_year", predicted)
    # 2027 年は、交流重賞でない重賞（r2）だけが走っている
    table = pd.DataFrame({"race_id": ["r1", "r2"], "race_date": ["2026-12-29", "2027-01-01"], "kind": ["交流重賞", "地方の重賞"]})
    table.to_parquet(tmp_path / "features-最後.parquet")
    ability.main()
    assert list(pd.read_parquet(tmp_path / "ability-最後.parquet")["race_id"]) == ["r1"]
    # その年の最初の交流重賞（r3）が走ったら、その年の予想も入る
    table = pd.concat([table, pd.DataFrame({"race_id": ["r3"], "race_date": ["2027-01-13"], "kind": ["交流重賞"]})], ignore_index=True)
    table.to_parquet(tmp_path / "features-最後.parquet")
    ability.main()
    assert list(pd.read_parquet(tmp_path / "ability-最後.parquet")["race_id"]) == ["r1", "r3"]


def test_決めた方式の係数は_ダートグレードだけで決める(monkeypatch, tmp_path):
    import c08_board as board

    given = {}
    rows = pd.DataFrame({"race_id": ["2025010144120101", "2025010144120102", "2025010144120103"], "race_date": "2025-01-01", "ran": True, "grade_code": ["A", "S", "C"]})
    (tmp_path / "ability.parquet").write_bytes(b"")
    monkeypatch.setattr(board.g, "DATA", tmp_path)
    monkeypatch.setattr(board, "ability", lambda tag="": rows)
    monkeypatch.setattr(board, "sold_map", dict)
    monkeypatch.setattr(board.b, "prepare", lambda table, column: given.setdefault("past", table))
    monkeypatch.setattr(board, "priced_tables", lambda table, sold: given.setdefault("priced", table))
    monkeypatch.setattr(board.price, "fit_curve", lambda table: {})
    monkeypatch.setattr(board.price, "fit_powers", lambda past, column: (0.8, 0.7))
    assert board.params_for(2026)["powers"] == [0.8, 0.7]
    assert list(given["past"]["grade_code"]) == list(given["priced"]["grade_code"]) == ["A", "C"]


def test_格の無い交流重賞は_今日の表で_ダートグレードより下のクラスになる():
    import today_card

    assert all(today_card.UNGRADED_ORDER < order for order in today_card.GRADE_ORDER.values()) and today_card.GRADE_ORDER.get("S", today_card.UNGRADED_ORDER) == today_card.UNGRADED_ORDER
