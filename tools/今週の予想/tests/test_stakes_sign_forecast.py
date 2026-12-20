"""重賞の型（その重賞の過去の開催から見つけた型）で補正する重賞特化予想（架空のレース）。"""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from 共通 import facts, keys
from 合成DB import synth

from 今週の予想.stakes_combo_pick import DANGER_STATE, StakesComboPick
from 今週の予想.race_forecaster import RaceForecaster
from 今週の予想.stakes_forecast import SIGNS, SIGNS_ERROR, marked_order, sign_dangers, stakes_note
from 今週の予想.stakes_marks import StakesMarks
from 今週の予想.stakes_sign_book import StakesSignBook
from 今週の予想.stakes_sign_forecast import StakesSignForecast
from 今週の予想.stakes_sign_model import MIN_EDITIONS, TOP3, WIN, StakesSignModel
from 今週の予想.stakes_sign_repository import StakesSignRepository
from 今週の予想.stakes_sign_set import DANGER_COUNT, WIN_COUNT, StakesSignSet
from 今週の予想.tests.test_stakes_forecast import _eight, _graded
from 今週の予想.tests.typed_sample import stakes_tickets
from 今週の予想.typed_forecast import TypedForecast

#: 架空の重賞の型。勝ち馬の型1つ・危険の合図2つ・穴の型1つ・来ない型1つ。
TOY = StakesSignSet(
    name="架空の重賞",
    win=(("前走1着", lambda x: x["prev_finish"] == 1),),
    danger=(("外枠", lambda x: x["frame_no"] >= 7), ("間隔が長い", lambda x: x["interval_days"] >= 100)),
    longshot=(("前走上がり1位", lambda x: x["prev_last3f_rank"] == 1),),
    fade=(("前走大敗", lambda x: x["prev_finish"] >= 10),),
)
#: 8頭の単勝オッズ（馬番の順に人気）。
ODDS = (2.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0, 50.0)


def _runner(race_id: str, number: int, finish: int | None, **changes) -> dict:
    """1頭の行。2番は前走1着（勝ち馬の型）、7番は前走上がり1位（穴の型）。7・8番は外枠（危険の合図1個）。"""
    row = {"race_id": race_id, "race_date": pd.Timestamp("2020-12-20"), "horse_id": f"{race_id}{number:02d}", "horse_no": number,
           "frame_no": number, "body_weight": 480, "interval_days": 30, "style_before": "先行", "runs_before": 3,
           "prev_finish": 1 if number == 2 else 5, "prev_popularity": 1, "prev_corner4": 3,
           "prev_last3f_rank": 1 if number == 7 else 4, "prev_distance_m": 1600, "long_runs_before": 1,
           "finish": finish, "win_odds": ODDS[number - 1] if finish is not None else None,
           "popularity": number if finish is not None else None, "is_target": finish is None}
    return {**row, **changes}


def _past(editions: int = 10) -> list[dict]:
    """過去の開催。2番（2番人気・前走1着）が10回のうち7回勝ち、7番（7番人気・前走上がり1位）が4回3着に来る。"""
    rows = []
    for edition in range(editions):
        order = [2, 1, 7, 3, 4, 5, 6, 8] if edition < 4 else [2, 1, 3, 4, 5, 6, 7, 8] if edition == 6 else [1, 2, 3, 4, 5, 6, 7, 8]
        rows += [_runner(f"past{edition}", number, order.index(number) + 1) for number in range(1, 9)]
    return rows


def _today(**first) -> list[dict]:
    """今回の8頭。1番（1番人気）だけ ``first`` で変える。"""
    return [_runner("today", number, None, **(first if number == 1 else {})) for number in range(1, 9)]


def _forecast(odds: tuple[float, ...] = ODDS) -> dict:
    return {"rid": "today", "horses": [{"horse_no": number, "win_odds": odds[number - 1], "popularity": number} for number in range(1, 9)]}


def test_型の数を数え_値の欠けた型は当てはまらない():
    signs = StakesSignBook().of("0012")
    runners = pd.DataFrame([
        {"prev_finish": 1, "prev_popularity": 1, "prev_corner4": 3, "long_runs_before": 2, "style_before": "先行", "runs_before": 2,
         "horse_no": 5, "prev_distance_m": 1600, "interval_days": 40, "body_weight": 480, "prev_last3f_rank": 1, "frame_no": 3},
        {"prev_finish": 4, "prev_popularity": 5, "prev_corner4": 9, "long_runs_before": 0, "style_before": "追込", "runs_before": 5,
         "horse_no": 16, "prev_distance_m": 1400, "interval_days": 120, "body_weight": 450, "prev_last3f_rank": 6, "frame_no": 8},
        {"prev_finish": None, "prev_popularity": None, "prev_corner4": None, "long_runs_before": 0, "style_before": None, "runs_before": 0,
         "horse_no": 1, "prev_distance_m": None, "interval_days": None, "body_weight": None, "prev_last3f_rank": None, "frame_no": 1},
    ])
    counted = signs.counted(runners)
    assert counted[WIN_COUNT].tolist() == [5, 0, 0] and counted[DANGER_COUNT].tolist() == [0, 5, 0]
    assert counted["前走を上がり1位で勝った"].tolist() == [1, 0, 0] and counted["7〜8枠"].tolist() == [0, 1, 0]
    assert signs.words(counted.iloc[1]).startswith("危: 馬番が10番より外・前走が1400m以下") and signs.words(counted.iloc[2]) == ""


def test_型の無い重賞には型を返さない():
    assert StakesSignBook().of("9003") is None and StakesSignBook().of(None) is None
    assert StakesSignBook().of("0012").name == "朝日杯FS"


def test_過去に型どおりの馬が来ていれば_その型の重みが付き_今回の確率が市場から動く():
    past = TOY.counted(pd.DataFrame(_past()))
    model = StakesSignModel(TOY)
    assert model.fit(past)
    assert model.weights["win"][WIN_COUNT] > 0 and model.weights["top3"]["前走上がり1位"] > 0
    today = pd.DataFrame(_today()).assign(win_odds=ODDS)
    out = model.predict(TOY.counted(today)).set_index("horse_no")
    assert out.loc[2, WIN] > out.loc[2, "base_win"] and out.loc[7, TOP3] > out.loc[7, "base_top3"]
    assert out[WIN].sum() == pytest.approx(1.0) and out[TOP3].sum() == pytest.approx(3.0, abs=1e-6)


def test_過去の開催が足りなければ学ばず_順位も作らない():
    few = pd.DataFrame(_past(MIN_EDITIONS - 1) + _today())
    assert not StakesSignModel(TOY).fit(TOY.counted(few[~few["is_target"]]))
    assert StakesSignForecast.rank(_forecast(), few, TOY) is None


def test_人気馬で危険の合図が2個なら消_残りの1着の確率1位が軸_穴の型の人気薄が星():
    runners = pd.DataFrame(_past() + _today(frame_no=8, interval_days=120))
    result = StakesSignForecast.rank(_forecast(), runners, TOY)
    assert [row["horse_no"] for row in result["dropped"]] == [1] and "外枠・間隔が長い" in result["dropped"][0]["reason"]
    marks = {row["horse_no"]: row["mark"] for row in result["rows"]}
    assert marks == {2: "◎", 3: "○", 4: "▲", 5: "△", 6: "△", 7: "☆", 8: "注"}
    assert [row["horse_no"] for row in result["rows"]][:6] == [2, 3, 4, 5, 6, 7] and result["editions"] == 10
    # 危険の合図が1個なら 消 にしない（1番人気が残り、型で補正した1着の確率で軸を決める）。
    kept = StakesSignForecast.rank(_forecast(), pd.DataFrame(_past() + _today(frame_no=8)), TOY)
    assert kept["dropped"] == [] and 1 in {row["horse_no"] for row in kept["rows"]}
    # 穴の型の馬でも、単勝 20倍に届かなければ ☆ にしない（大穴の線は、ほかの予想の ☆ と同じ単勝 20倍以上）
    cheap = StakesSignForecast.rank(_forecast((2.0, 4.0, 6.0, 8.0, 12.0, 15.0, 19.0, 50.0)), runners, TOY)
    assert "☆" not in {row["mark"] for row in cheap["rows"]} and 7 in {row["horse_no"] for row in cheap["rows"]}


def test_評価できない馬とオッズの無い馬は順位に入れない():
    forecast = _forecast()
    forecast["horses"][2]["unrated"] = True
    forecast["horses"][3]["win_odds"] = None
    result = StakesSignForecast.rank(forecast, pd.DataFrame(_past() + _today()), TOY)
    assert {row["horse_no"] for row in result["rows"]} == {1, 2, 5, 6, 7, 8}


def _signed() -> dict:
    """型で順位を作った8頭の G1。軸は2番、型の 消 は8番。今までの予想の 消 は見ない。"""
    forecast = _eight(tickets=stakes_tickets({(1, 2, 3): 1.2, (2, 3, 4): 1.5, (2, 3, 8): 1.9, (1, 3, 4): 1.7}, {}))
    marks = {2: "◎", 1: "○", 3: "▲", 4: "△", 5: "△", 6: "☆", 7: "注"}
    forecast["stakes_forecast"] = [{"horse_no": number, "mark": mark, "score": 0.5 - 0.05 * place, "win": 0.3 - 0.03 * place,
                                    "base_win": 0.2, "win_signs": 5, "danger_signs": 0, "signs": "穴: 前走上がり1位",
                                    "prev_key": "", "starts": 0, "adjustment": 0.0} for place, (number, mark) in enumerate(marks.items())]
    forecast[SIGNS] = {"name": "架空の重賞", "editions": 10, "weights": {}, "dropped": [{"horse_no": 8, "reason": "1番人気で危険の合図が2個"}]}
    return forecast


def test_型で作った順位は_今までの消を見ずに印を付け_型の消を消にする():
    forecast = _signed()
    assert marked_order(forecast, {2, 3}) == [2, 1, 3, 4, 5, 6, 7] and sign_dangers(forecast, (2,)) == (8,)
    made = StakesMarks().of(forecast)
    assert made.as_dict() == {2: "◎", 1: "○", 3: "▲", 4: "△", 5: "△", 6: "☆", 7: "注", 8: "消"}
    assert "架空の重賞 の型で補正した1着の確率が1位" in made.top_reason and made.reasons[8] == "1番人気で危険の合図が2個"
    assert stakes_note(forecast) == "重賞特化予想（架空の重賞 の型）の上位は 2・1・3（軸は 2）、消 は 8"


def test_型の補正が失敗しても予想は止めず_失敗を通知の1行に出す():
    forecast = _eight()
    with duckdb.connect(":memory:") as con:
        # 元の表の無い接続では、材料を読めずに失敗する。
        assert RaceForecaster._signed(con, forecast) is None
    assert forecast[SIGNS_ERROR] and SIGNS not in forecast
    assert "重賞の型の補正は失敗したので使っていない" in stakes_note(forecast)
    typed = TypedForecast.of(forecast)
    assert typed.stakes_led and "重賞の型の補正は失敗したので使っていない" in typed.bet_note()


def test_型で作った順位の買い目は_軸と相手の組だけで_型の消を含む組は買わない():
    picked = StakesComboPick.of(_signed(), dangers=(2,))
    assert picked.axis == 2 and picked.mates == (1, 3, 4, 5, 6, 7)
    assert sorted(ticket["combo"] for ticket in picked.tickets) == ["010203", "020304"]
    # 今までの予想の買い目が出る重賞は、印が今までの印なので、今までの印で 消 の馬（3番）を含む組も買わない。
    usual = StakesComboPick.of(_signed(), dangers=(3,), special=False)
    assert usual.tickets == () and usual.state == DANGER_STATE and len(usual.passed) == 2
    assert [ticket["combo"] for ticket in StakesComboPick.of(_signed(), dangers=(4,), special=False).tickets] == ["010203"]


def test_今回と同じ重賞の過去の出走馬を同じ列で読み_開催が足りない重賞は順位を作らない(tmp_path: Path):
    sample = synth.Sample()
    for year in (2024, 2025, 2026):
        target = synth.simple_race(f"{year}1220", grade="A", stakes_no="0012")
        sample.extend(synth.simple_race(f"{year}1101", grade="C", stakes_no="9001")).extend(target)
        if year == 2026:
            rid = "".join(target.ra[0][key] for key in keys.RACE_KEY)
    other = "".join(synth.simple_race("20261101", grade="C", stakes_no="9001").ra[0][key] for key in keys.RACE_KEY)
    forecast = _graded()
    forecast["rid"] = rid
    with duckdb.connect(str(synth.build_db(tmp_path / "signs.duckdb", sample)), read_only=True) as con:
        facts.ensure_facts(con)
        runners, stakes_no = StakesSignRepository(con).read(rid)
        assert stakes_no == "0012" and runners["is_target"].sum() > 0
        past = runners[~runners["is_target"]]
        assert past["race_id"].nunique() == 2 and past["finish"].notna().any() and runners.loc[runners["is_target"], "finish"].isna().all()
        assert {"prev_finish", "prev_popularity", "prev_corner4", "prev_last3f_rank", "prev_distance_m", "long_runs_before",
                "frame_no", "interval_days", "style_before", "runs_before", "body_weight"} <= set(runners.columns)
        assert StakesSignForecast().build(con, forecast) is None
        assert StakesSignForecast().build(con, {**forecast, "rid": other}) is None
        assert StakesSignRepository(con).read("2026010101010101")[1] is None
