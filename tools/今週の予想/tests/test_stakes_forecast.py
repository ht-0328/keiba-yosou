"""重賞特化予想から当日の購入計画・通知まで（架空のレース）。"""

from datetime import date
from itertools import combinations, permutations
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from 共通 import facts, keys
from 合成DB import synth
from yosou.review import ReviewStore, names
from yosou.shared.betting import TicketType
from yosou.shared.combo_value import ComboBlendWeights

from 今週の予想.day_planner import DayPlanner
from 今週の予想.forecast_store import ForecastStore
from 今週の予想.forecast_tickets import ForecastTickets
from 今週の予想.race_forecaster import RaceForecaster
from 今週の予想.stakes_combo_pick import LACK_STATE, StakesComboPick
from 今週の予想.stakes_forecast import StakesForecast
from 今週の予想.tests.test_weekly_tickets import _marked_race
from 今週の予想.tests.typed_sample import stakes_tickets, typed_forecast
from 今週の予想.typed_decision import TypedDecision
from 今週の予想.typed_forecast import TypedForecast
from 今週の予想.wallet import Wallet


def _graded() -> dict:
    forecast = typed_forecast({n: 0.2 for n in range(1, 6)}, {n: 4.0 for n in range(1, 6)}, klass="G2",
                              top3={1: 0.65, 2: 0.63, 3: 0.60, 4: 0.59, 5: 0.53},
                              tickets=stakes_tickets({(1, 2, 3): 0.99, (1, 2, 4): 0.82}, {(1, 2, 4): 0.97}))
    forecast.update(odds_known=True, made_at="2026-12-05T14:50:00", timing_reason="当日の予想", model="テスト")
    for n, horse in enumerate(forecast["horses"], 1):
        horse.update(horse_id=f"2020{n:06d}", place_odds_low=1.5, danger_score=0.0, danger_line=0.1,
                     summary="", good=[], bad=[], rank=n)
    forecast["stakes_forecast"] = [{"horse_no": n, "score": p, "starts": 1, "adjustment": 0.0}
                                   for n, p in [(1, 0.65), (2, 0.63), (4, 0.61), (3, 0.60), (5, 0.53)]]
    return forecast


def test_同じ重賞の過去の開催だけで前走別に補正し_消と評価不能を順位から外す(tmp_path: Path):
    sample = synth.Sample()
    for year in (2025, 2026, 2027):
        prep = synth.simple_race(f"{year}1101", grade="C", stakes_no="9001")
        # 4番だけが別の前走から来て、過去の重賞を勝っている。
        other = synth.race(f"{year}1115", "02", grade="B", stakes_no="9002")
        prep.ra.append(other)
        prep.se.append(synth.runner(other, 4, 1, 1))
        target = synth.simple_race(f"{year}1205", grade="B", stakes_no="9003")
        sample.extend(prep).extend(target)
        if year == 2026:
            rid = "".join(target.ra[0][key] for key in keys.RACE_KEY)
    forecast = _graded()
    forecast["rid"] = rid
    forecast["header"]["日付"] = "2026-12-05"
    forecast["horses"][4]["unrated"] = True
    with duckdb.connect(str(synth.build_db(tmp_path / "stakes.duckdb", sample)), read_only=True) as con:
        facts.ensure_facts(con)
        ranked = StakesForecast().build(con, forecast, (2,))
    assert {row["horse_no"] for row in ranked} == {1, 3, 4}
    four = next(row for row in ranked if row["horse_no"] == 4)
    assert four["prev_key"] == "重賞 9002" and four["starts"] == 1
    assert 0 < four["adjustment"] < 1 / 30
    assert four["score"] == pytest.approx(0.59 + four["adjustment"])
    assert ranked[1]["horse_no"] == 4


def test_過去の開催の行の並びが変わっても_点と順位は変わらない():
    horses = [{"horse_no": n, "horse_id": f"2020{n:06d}", "probability": p} for n, p in [(1, 0.41), (2, 0.37), (3, 0.33)]]
    targets = [{"is_target": True, "race_id": "target", "horse_id": horse["horse_id"], "prev_key": key, "win_odds": None, "finish": None}
               for horse, key in zip(horses, ("重賞 9001", "重賞 9001", "重賞 9002"))]
    # 過去の3開催（7頭ずつ）。端数の出やすいオッズにして、足す順で端数が変わる形にする。
    past = [{"is_target": False, "race_id": f"past{year}", "horse_id": f"{year}{n:06d}", "prev_key": "重賞 9001" if n % 2 else "重賞 9002",
             "win_odds": 1.7 + 1.3 * n + 0.1 * year, "finish": (n + year) % 7 + 1}
            for year in range(3) for n in range(1, 8)]
    runners = pd.DataFrame(targets + past)
    ranked = StakesForecast.rank(horses, runners)
    assert any(row["adjustment"] for row in ranked)
    for seed in range(5):
        assert StakesForecast.rank(horses, runners.sample(frac=1.0, random_state=seed)) == ranked


def test_締切前の板で全組が期待値1未満でも重賞特化予想で3連複を1点出せる(tmp_path: Path):
    sample = synth.simple_race(grade="B", stakes_no="9003")
    ra = sample.ra[0]
    rid = "".join(ra[key] for key in keys.RACE_KEY)
    # 5頭。3連複10通りはすべて8倍、3連単60通りはすべて48倍。市場だけの重みなら期待値は0.8。
    for parent, table, combos, price in (("o5", "o5__3連複オッズ", combinations(range(1, 6), 3), 80),
                                         ("o6", "o6__3連単オッズ", permutations(range(1, 6), 3), 480)):
        sample.odds.append((parent, synth.odds_header(ra, parent, stage="1", announced="04061200")))
        for i, numbers in enumerate(combos, 1):
            combo = "".join(f"{n:02d}" for n in numbers)
            sample.odds.append((table, synth.odds_row(ra, table, combo, price, seq=i, announced="04061200")))
    weights = {kind: ComboBlendWeights(1.0, 0.0, 0.0, 0.0) for kind in (TicketType.TRIO, TicketType.TRIFECTA)}
    with duckdb.connect(str(synth.build_db(tmp_path / "boards.duckdb", sample)), read_only=True) as con:
        tickets = ForecastTickets(weights).build(con, rid, _marked_race(), "1.00 以上", odds_known=True, race_day=True, graded=True)
    saved = RaceForecaster._with_stakes_chosen({**_graded(), "tickets": tickets})
    picked = StakesComboPick.of(saved)
    assert picked.special and len(picked.tickets) == 1
    assert picked.tickets[0]["combo"] == "010204" and picked.tickets[0]["value"] == pytest.approx(0.8)


def test_通常の重賞の候補がなければ専用順位で1点を選び_保存後も計画と通知で同じ組を使う(tmp_path: Path):
    forecast = RaceForecaster._with_stakes_chosen(_graded())
    assert [ticket["combo"] for ticket in forecast["tickets"]] == ["010204"]
    store = ForecastStore(tmp_path / "forecast")
    store.save(forecast)
    saved = store.load(forecast["rid"])
    doc = store.reasons_path(saved["rid"]).read_text(encoding="utf-8")
    assert "重賞特化予想の上位は 1・2・4" in doc and "| 3 | 4 | 馬4 |" in doc
    typed = TypedForecast.of(saved)
    assert typed.aim == "勝負" and typed.bets.graded_stakes() == [("3連複", "010204", 200)]
    assert "重賞特化予想で1点" in typed.bets.line() and "0.82" in typed.bets.line()
    decision = TypedDecision.of(saved, typed)
    assert TypedDecision.from_dict(decision.to_dict()).tickets == (("3連複", "010204", 200, "重賞"),)
    wallet = Wallet(ReviewStore(tmp_path / "review.duckdb"), tmp_path / "財布.json")
    with duckdb.connect(":memory:") as con:
        plan, = DayPlanner(wallet).plan(con, date(2026, 12, 5), [saved])
    pick, = plan.tickets
    assert plan.kind == names.MATCH and "重賞特化予想" in plan.ticket_reason
    assert (pick.kind, pick.combo, pick.value, pick.yen) == (names.MATCH_STAKES, "010204", 0.82, 500)


def test_通常の重賞の候補が1点でもあれば専用の1点は足さない():
    forecast = _graded()
    forecast["tickets"].extend(stakes_tickets({}, {(2, 3, 4): 1.00}))
    assert [ticket["combo"] for ticket in RaceForecaster._with_stakes_chosen(forecast)["tickets"]] == ["020304"]


def test_専用の1点も消と評価不能を避け_材料が欠けると勝負のまま買い目なし():
    forecast = _graded()
    forecast["horses"][3]["unrated"] = True
    assert StakesComboPick.of(forecast).tickets[0]["combo"] == "010203"
    assert not StakesComboPick.of(forecast, (3,)).tickets
    for horse in forecast["horses"]:
        horse.pop("danger_score")
    typed = TypedForecast.of(forecast)
    assert typed.aim == "勝負" and typed.bets.stakes_state == LACK_STATE and not typed.stakes()
    assert "危険な人気馬の予想が無い" in typed.bets.line()


@pytest.mark.parametrize("change", [{"odds": None}, {"odds": 1001}, {"probability": 0.0049}, {"dropped": "除外"}])
def test_専用の1点もオッズと確率の条件を守る(change):
    forecast = _graded()
    forecast["tickets"] = [{**ticket, **change} for ticket in forecast["tickets"]]
    assert not StakesComboPick.of(forecast).tickets


def test_前日と旧版と重賞以外では期待値の線未満の組は出さない():
    forecast = _graded()
    assert not StakesComboPick.of({**forecast, "timing": "前日"}).tickets
    assert not StakesComboPick.of({**forecast, "header": {"クラス": "リステッド"}}).tickets
    del forecast["stakes_forecast"]
    assert not StakesComboPick.of(forecast).tickets


@pytest.mark.parametrize("header", [{"クラス": "G1", "競馬場": "大井"}, {"クラス": "G3", "コース": "障害・芝"}, {"クラス": "J・G2"}])
def test_地方と障害は重賞の勝負の対象外(header):
    forecast = {**_graded(), "header": header}
    assert not TypedForecast.of(forecast).graded
    assert not StakesComboPick.of(forecast).graded
