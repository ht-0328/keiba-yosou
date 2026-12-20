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
from 今週の予想.stakes_combo_pick import LACK_STATE, StakesComboPick, no_axis_candidates
from 今週の予想.stakes_forecast import StakesForecast
from 今週の予想.tests.test_race_type import EIGHT, EIGHT_ODDS, FLAGGED, VIEW
from 今週の予想.tests.test_weekly_tickets import _marked_race
from 今週の予想.tests.typed_sample import big_upset, stakes_tickets, typed_forecast
from 今週の予想.typed_decision import STAKES_SOURCE, TypedDecision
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


#: 8頭の重賞で、重賞特化予想の1点になりうる組（1-2-3。組の期待値 0.90 で、通常の条件には届かない）。
LOW_TRIO = stakes_tickets({(1, 2, 3): 0.90}, {})


def _eight(tickets: tuple[dict, ...] = LOW_TRIO, extras: dict[int, dict] | None = None) -> dict:
    """8頭の G1（``test_race_type`` と同じ馬。期待値1位は 7、見立ての順は 5・4・1・7・3・8・6・2）。重賞特化予想の順位は馬番の順。
    複勝の最低オッズは、人気上位に独自ロジックの 消 を作らない値にする（1〜5番は高く、6〜8番は低い）。G1 なので ◎ と ☆ の買い目はいつも見送り。"""
    forecast = typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G1", tickets=tickets, extras=extras)
    forecast.update(odds_known=True, made_at="2026-12-05T14:50:00", timing_reason="当日の予想", model="テスト")
    for horse in forecast["horses"]:
        number = horse["horse_no"]
        horse.update(horse_id=f"2020{number:06d}", summary="", good=[], bad=[], rank=number,
                     **{"danger_score": 0.0, "danger_line": 0.1, **(extras or {}).get(number, {})})
        horse["place_odds_low"] = 3.0 if number >= 6 else 20.0
    forecast["stakes_forecast"] = [{"horse_no": number, "score": 0.60 - 0.05 * number, "starts": 0, "adjustment": 0.0}
                                   for number in EIGHT if "danger_score" not in (extras or {}).get(number, {})]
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
    assert "- 印: ◎1 ○2 ▲4 △3 △5" in doc and "印と買い目は重賞特化予想で出す" in doc and "| 3 | 4 | 馬4 |" in doc
    typed = TypedForecast.of(saved)
    assert typed.aim == "勝負" and typed.bets.graded_stakes() == [("3連複", "010204", 200)]
    assert "重賞特化予想で1点" in typed.bets.line() and "0.82" in typed.bets.line()
    decision = TypedDecision.of(saved, typed)
    again = TypedDecision.from_dict(decision.to_dict())
    assert again.tickets == (("3連複", "010204", 200, "重賞"),) and again.mark_source == STAKES_SOURCE and again.top == 1
    wallet = Wallet(ReviewStore(tmp_path / "review.duckdb"), tmp_path / "財布.json")
    with duckdb.connect(":memory:") as con:
        plan, = DayPlanner(wallet).plan(con, date(2026, 12, 5), [saved])
    pick, = plan.tickets
    assert plan.kind == names.MATCH and "重賞特化予想" in plan.ticket_reason
    assert (pick.kind, pick.combo, pick.value, pick.yen) == (names.MATCH_STAKES, "010204", 0.82, 500)


def test_通常の重賞の候補が1点でもあれば専用の1点は足さない():
    forecast = _graded()
    forecast["tickets"].extend(stakes_tickets({}, {(3, 1, 4): 1.00}))
    assert [ticket["combo"] for ticket in RaceForecaster._with_stakes_chosen(forecast)["tickets"]] == ["030104"]


def test_重賞の買い目は_軸とその相手だけの組から選び_期待値が高くても軸のいない組や印の無い馬の組は買わない():
    # 順位は馬番の順。軸は 1、相手は 2〜7（8 は印の外）
    tickets = stakes_tickets({(2, 3, 4): 2.00, (1, 2, 8): 1.80, (1, 2, 3): 1.20, (1, 6, 7): 1.10},
                             {(2, 1, 3): 1.50, (2, 3, 1): 1.40, (2, 3, 4): 3.00, (8, 1, 2): 2.50})
    forecast = _eight(tickets=tickets)
    pick = StakesComboPick.of(forecast)
    assert (pick.axis, pick.mates) == (1, (2, 3, 4, 5, 6, 7))
    # 軸のいない 2-3-4 と、印の無い 8 を含む組は、期待値が高くても選ばない。3連単は、軸が何着の組でもよい
    assert [ticket["combo"] for ticket in pick.tickets] == ["010203", "010607", "020103", "020301"]
    # 保存した予想（選んだ組だけが残る）から読み直しても、同じ組
    saved = RaceForecaster._with_stakes_chosen(forecast)
    assert [ticket["combo"] for ticket in StakesComboPick.of(saved).tickets] == ["010203", "010607", "020103", "020301"]
    typed = TypedForecast.of(saved)
    assert typed.stakes_led and set(typed.marks) >= {1, 2, 3, 6, 7}
    assert typed.bets.parts[0].endswith("重賞の買い目。軸 1 − 相手 2・3・4・5・6・7 の組。組の期待値 1.10〜1.20）")
    # 軸と相手の組に線以上の組が無く、重賞特化予想の1点も選べないときは、理由を出す
    none = StakesComboPick.of(_eight(tickets=stakes_tickets({(2, 3, 4): 2.00}, {})))
    assert not none.tickets and none.reason == "重賞特化予想でも、消・評価不能を除くとオッズと組の確率の条件を満たす3連複がない"
    # 重賞特化予想の順位の無い予想（前の版）は、馬を絞らない
    old = {key: value for key, value in forecast.items() if key != "stakes_forecast"}
    assert StakesComboPick.of(old).axis is None and StakesComboPick.of(old).tickets[0]["combo"] == "020304"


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


def test_今までの予想の買い目が出ない重賞は_印と買い目を重賞特化予想で出す():
    typed = TypedForecast.of(_graded())
    # 今までの予想の ◎ は期待値1位の 1（期待値 0.80 で線に届かず、☆ もいない）。印は重賞特化予想の順位 1・2・4・3・5 の上から
    assert typed.stakes_led and typed.marks == {1: "◎", 2: "○", 4: "▲", 3: "△", 5: "△"}
    assert typed.top_reason == "重賞特化予想の1位（軸。3着以内の予想 65%。同じ重賞に同じ前走から来た馬は過去 1頭で、補正 +0.00 ポイント）"
    assert typed.stakes() == [("3連複", "010204", 200)] and typed.stakes_note == ""
    assert typed.bet_note() == ("※ 今までの予想（◎ は 1）の買い目は出ない（◎ 1 の期待値 0.80。1.20 以上で ◎ の買い目を買う。"
                                "☆（単勝 20倍以上で期待値 1.10 以上の馬）もいない）ので、印と買い目は重賞特化予想で出す")
    # 通常の重賞の買い目（組の期待値 1.00 以上）が残る重賞も、印は重賞特化予想で、買い目は通常の組
    normal = _graded()
    normal["tickets"].extend(stakes_tickets({}, {(3, 1, 4): 1.00}))
    found = TypedForecast.of(normal)
    assert found.stakes_led and found.top == 1 and found.stakes() == [("3連単", "030104", 100)]
    assert found.bets.parts[0].endswith("（1点 100円。重賞の買い目。軸 1 − 相手 2・4・3・5 の組。組の期待値 1.00）")
    # 重賞特化予想の順位の無い予想（前の版）は、今までの印のまま
    old = _graded()
    del old["stakes_forecast"]
    assert not TypedForecast.of(old).stakes_led and TypedDecision.of(old, TypedForecast.of(old)).mark_source == ""


def test_重賞特化予想の印は_大穴に星を付け_消の馬を順位に入れない():
    # 今までの予想は ◎7（期待値 1.40）・☆8 だが、G1 なのでどちらの買い目も見送り。3連複は大荒れ・超荒れの見込みでない
    typed = TypedForecast.of(_eight())
    assert typed.stakes_led and typed.race_type.kind == "期待値狙い" and typed.aim == "勝負"
    # 印は順位の上から7頭（軸の ◎ と相手）。◎○▲ は 1・2・3。☆ は、相手の 4〜7位のうち単勝 20倍以上・期待値 1.10 以上の 7。8位の 8 は無印
    assert typed.marks == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△", 7: "☆", 6: "注"}
    assert typed.reasons[7] == "単勝 20.0倍（7番人気）で期待値 1.40（◎ の相手のうち、単勝 20倍以上・期待値 1.10 以上の馬の中でいちばん高い）"
    assert typed.reasons[6] == "重賞特化予想の 6位（◎ の相手）" and typed.top_reason.endswith("同じ重賞に同じ前走から来た馬の実績は無い）")
    assert typed.stakes() == [("3連複", "010203", 200)]
    assert typed.bet_note() == ("※ 今までの予想（◎ は 7）の買い目は出ない（◎ と ☆ の買い目は見送り（オープン以上のレース（G1）で、"
                                "◎ が勝ち切りにくい））ので、印と買い目は重賞特化予想で出す")
    # 1番人気の 1 が 消 なら、順位にも印にも入らず、消 の印が付く
    doubted = TypedForecast.of(_eight(extras={1: FLAGGED}))
    assert doubted.stakes_led and doubted.marks == {2: "◎", 3: "○", 4: "▲", 5: "△", 6: "△", 7: "☆", 8: "注", 1: "消"}


def test_今までの予想の買い目が出る重賞は_今までの印と買い目を優先し_重賞特化予想の1点は足さない(tmp_path: Path):
    # 3連複が大荒れの見込みで、◎ の見立てが低い: G1 でも大荒れの買い目は出る
    forecast = big_upset(_eight())
    usual = TypedForecast.of({key: value for key, value in forecast.items() if key != "stakes_forecast"})
    typed = TypedForecast.of(forecast)
    assert not typed.stakes_led and typed.marks == usual.marks and typed.top == 7
    assert typed.bets.upset_stakes() and typed.stakes() == typed.bets.upset_stakes() and typed.bets.graded_stakes() == []
    assert typed.stakes_note == ("今までの予想の買い目が出る重賞なので、印と買い目は今までの予想を優先する。"
                                 "重賞特化予想の上位は 1・2・3（同じ前走の実績がなく3着以内の予想順）")
    assert typed.bet_note().endswith(f"。{no_axis_candidates(1, (2, 3, 4, 5, 6, 7))}") and TypedDecision.of(forecast, typed).mark_source == ""
    # 通常の重賞の買い目（組の期待値 1.00 以上）は、今までの買い目のあとに足す
    normal = big_upset(_eight(tickets=(*LOW_TRIO, *stakes_tickets({(1, 2, 3): 1.30}, {}))))
    found = TypedForecast.of(normal)
    assert not found.stakes_led and found.bets.graded_stakes() == [("3連複", "010203", 200)]
    assert found.stakes() == [*found.bets.upset_stakes(), ("3連複", "010203", 200)]
    # 買う計画も、通知と同じく、重賞特化予想の1点を買わない
    wallet = Wallet(ReviewStore(tmp_path / "review.duckdb"), tmp_path / "財布.json")
    with duckdb.connect(":memory:") as con:
        plan, = DayPlanner(wallet).plan(con, date(2026, 12, 5), [forecast])
    assert plan.kind == names.MATCH and not plan.tickets and no_axis_candidates(1, (2, 3, 4, 5, 6, 7)) in plan.ticket_reason


def test_型を判定できない当日の重賞も_印と買い目を重賞特化予想で出す():
    forecast = _graded()
    forecast["public_rule"]["corrected"] = {}
    typed = TypedForecast.of(forecast)
    assert not typed.race_type.judged and typed.stakes_led and typed.marks == {1: "◎", 2: "○", 4: "▲", 3: "△", 5: "△"}
    assert typed.type_line().startswith("型: 判定できない → 勝負（重賞。") and typed.stakes() == [("3連複", "010204", 200)]
    assert typed.bet_note() == "※ 今までの予想の買い目は出ない（単勝・複勝・馬連のオッズがそろわない）ので、印と買い目は重賞特化予想で出す"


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
