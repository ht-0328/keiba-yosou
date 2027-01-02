"""道具「帯狙い」の仮想運用の部品のテスト。架空の値だけを使い、実DB と学習済みモデルは使わない（DB は合成DB だけ）。"""

from __future__ import annotations

import itertools
from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from 共通 import keys
from 共通.as_of_view import AsOfView
from 合成DB import synth

from 帯狙い import virtual_recorder as reasons
from 帯狙い.tests.fake_day_payouts import FakeDayPayouts
from 帯狙い.tests.fake_virtual_board import FakeVirtualBoard
from 帯狙い.virtual_board import VirtualBoard
from 帯狙い.virtual_board_check import VirtualBoardCheck
from 帯狙い.virtual_combos import VirtualCombos
from 帯狙い.virtual_picker import VirtualPicker
from 帯狙い.virtual_recorder import VirtualRecorder
from 帯狙い.virtual_report import NOTICE, VirtualReport
from 帯狙い.virtual_rules import BLEND, DAY_BUDGET_YEN, MARKET, MODEL, RACE_BUDGET_YEN, STRATEGIES, VirtualStrategy
from 帯狙い.virtual_settler import VirtualSettler
from 帯狙い.virtual_store import VirtualStore

_DAY = "2026-12-27"
_HORSES = 8
#: 予想がいちばん強いと見る馬（市場では人気が無い）。
_PICK = 8


def _forecast(race_no: int = 11, *, post: str = "15:00", made: str = "14:50:00", timing: str = "当日", course: str = "芝・右") -> dict:
    """8頭のレース。予想は 8番を強く見るが、市場は 8番を軽く見ている。"""
    horses = [{"horse_no": number, "win_probability": 0.5 if number == _PICK else 0.5 / (_HORSES - 1), "probability": 0.8 if number == _PICK else 0.3,
               "market_win": 0.02 if number == _PICK else 0.14, "market_top3": 0.1 if number == _PICK else 0.4} for number in range(1, _HORSES + 1)]
    return {"rid": f"20261227060508{race_no:02d}", "version": 23, "timing": timing, "made_at": f"{_DAY}T{made}",
            "header": {"日付": _DAY, "発走": post, "コース": course}, "horses": horses}


def _board() -> pd.DataFrame:
    """全部の組（8×7×6 = 336）の板。8番が1着の組は 800倍、ほかは 50倍。"""
    combos = list(itertools.permutations(range(1, _HORSES + 1), 3))
    return pd.DataFrame({"combo": [f"{first:02d}{second:02d}{third:02d}" for first, second, third in combos],
                         "odds": [800.0 if first == _PICK else 50.0 for first, _, _ in combos]})


def _recorder(store: VirtualStore, now: str = "16:30:00", board: pd.DataFrame | None = None) -> tuple[VirtualRecorder, FakeVirtualBoard]:
    fake = FakeVirtualBoard(_board() if board is None else board)
    return VirtualRecorder(store, fake, now=lambda: datetime.fromisoformat(f"{_DAY}T{now}")), fake


# ---- 買い目の選び方 ----

def test_帯に要る金額は余裕を掛けて100円単位に切り上げる() -> None:
    stakes = VirtualPicker(margin=1.25).stake(pd.Series([500.0, 3000.0, 12500.0, 0.0]).to_numpy())
    assert stakes[:3].tolist() == [2500.0, 500.0, 100.0] and stakes[3] == float("inf")


def test_帯の効率の高い順に積み_上限を超える組は飛ばして先へ進む() -> None:
    combos = pd.DataFrame({"combo": ["a", "b", "c", "d"], "odds": [200.0, 250.0, 500.0, 100.0], MODEL: [0.02, 0.012, 0.004, 0.02]})
    picked = VirtualPicker(margin=1.0, budget=10_000).pick(combos, VirtualStrategy("試", "", MODEL))
    # 帯に要る金額は a 5,000円・b 4,000円・c 2,000円・d 10,000円。効率は a > b > c = d。a・b のあと c は残り 1,000円に入らない。
    assert picked["combo"].tolist() == ["a", "b"] and picked["stake"].tolist() == [5000, 4000]
    assert picked["value"].tolist() == pytest.approx([4.0, 3.0])


def test_期待値の下限とオッズの上限で組を絞る() -> None:
    combos = pd.DataFrame({"combo": ["a", "b", "c"], "odds": [200.0, 400.0, 1200.0], BLEND: [0.004, 0.004, 0.002]})
    strategy = VirtualStrategy("試", "", BLEND, floor=1.2, max_odds=1000.0)
    assert VirtualPicker(margin=1.0).pick(combos, strategy)["combo"].tolist() == ["b"]  # a は期待値 0.8、c は 1,000倍以上


# ---- 組の確率 ----

def test_組の確率は3つともレースで合計1になり_予想の強い馬の組は合わせた確率が市場より高い() -> None:
    combos = VirtualCombos().build(_forecast(), _board())
    assert len(combos) == 336 and set(combos.columns) == {"combo", "odds", MARKET, MODEL, BLEND}
    assert [combos[name].sum() for name in (MARKET, MODEL, BLEND)] == pytest.approx([1.0, 1.0, 1.0])
    picked = combos[combos["combo"].str.startswith(f"{_PICK:02d}")]
    assert (picked[BLEND] > picked[MARKET]).all() and (picked[MODEL] > picked[BLEND]).all()


def test_予想に市場の見立てが無い馬がいるレースと板が空のレースは組の確率を作らない() -> None:
    forecast = _forecast()
    forecast["horses"][0]["market_win"] = None
    with pytest.raises(LookupError):
        VirtualCombos().build(forecast, _board())
    with pytest.raises(LookupError):
        VirtualCombos().build(_forecast(), _board().iloc[:0])


# ---- 記録 ----

def test_記録は予想を作った時刻の板で買い目を決め_1レースの上限を超えない(tmp_path: Path) -> None:
    store = VirtualStore(tmp_path)
    recorder, fake = _recorder(store)
    assert recorder.record_day([_forecast()]) == 1
    record = store.records(_DAY)[0]
    assert fake.asked == [(record["rid"], datetime.fromisoformat(f"{_DAY}T14:50:00"))]
    assert record["対象外の理由"] == "" and record["発走を過ぎて記録したか"] is True and record["発走の何分前の予想か"] == 10.0
    assert set(record["買い方"]) == {strategy.name for strategy in STRATEGIES}
    bet = record["買い方"]["予"]
    assert bet["買う"] and 0 < bet["金額"] <= RACE_BUDGET_YEN and bet["金額"] == sum(ticket["金額"] for ticket in bet["買い目"])
    assert all(ticket["組"].startswith(f"{_PICK:02d}") and ticket["金額"] == 1600 for ticket in bet["買い目"])  # 100万円 × 1.25 ÷ 800倍 → 1,600円
    assert store.board(record["rid"]) is not None and len(store.board(record["rid"])) == 336


def test_記録は上書きしない(tmp_path: Path) -> None:
    store = VirtualStore(tmp_path)
    recorder, _ = _recorder(store)
    recorder.record_day([_forecast()])
    first = store.records(_DAY)[0]
    later, _ = _recorder(store, now="18:00:00")
    assert later.record_day([_forecast(made="14:55:00")]) == 0 and store.records(_DAY)[0] == first
    with pytest.raises(FileExistsError):
        store.write_record(first, None)


def test_1日の上限は買い方ごとに発走時刻の順で数える(tmp_path: Path) -> None:
    store = VirtualStore(tmp_path)
    recorder, _ = _recorder(store)
    races = [_forecast(12, post="16:00", made="15:50:00"), _forecast(10, post="14:00", made="13:50:00"), _forecast(11)]
    assert recorder.record_day(races) == 3
    bets = {record["rid"][-2:]: record["買い方"]["予"] for record in store.records(_DAY)}
    assert bets["10"]["買う"] and bets["11"]["買う"] and not bets["12"]["買う"]
    assert bets["12"]["買わない理由"] == reasons.DAY_FULL and bets["12"]["金額"] == 0 and bets["12"]["買い目"] == []
    assert bets["10"]["金額"] + bets["11"]["金額"] <= DAY_BUDGET_YEN


def test_市は合が買うレースだけを買う(tmp_path: Path) -> None:
    store = VirtualStore(tmp_path)
    recorder, _ = _recorder(store)
    recorder.record_day([_forecast()])
    bets = store.records(_DAY)[0]["買い方"]
    assert bets["市"]["買う"] == bets["合"]["買う"]
    assert bets["合"]["買う"] or bets["市"]["買わない理由"] == reasons.NOT_FOLLOWED


@pytest.mark.parametrize(("change", "reason"), [
    ({"course": "障・芝"}, reasons.NOT_FLAT),
    ({"timing": "前日"}, reasons.NOT_ON_THE_DAY),
    ({"made": "15:01:00"}, reasons.LATE_FORECAST),
])
def test_対象から外れたレースは理由を残して買い目を作らない(tmp_path: Path, change: dict, reason: str) -> None:
    store = VirtualStore(tmp_path)
    recorder, fake = _recorder(store)
    assert recorder.record_day([_forecast(**change)]) == 1
    record = store.records(_DAY)[0]
    assert record["対象外の理由"] == reason and "買い方" not in record and fake.asked == []


def test_板が無いレースは確定オッズで代えずに対象から外す(tmp_path: Path) -> None:
    store = VirtualStore(tmp_path)
    recorder, _ = _recorder(store, board=_board().iloc[:0])
    recorder.record_day([_forecast()])
    assert store.records(_DAY)[0]["対象外の理由"] == reasons.NO_BOARD


def test_発走の前は_まだ決められないレースを記録せずに次の回を待つ(tmp_path: Path) -> None:
    store = VirtualStore(tmp_path)
    morning, _ = _recorder(store, now="09:00:00")
    assert morning.record_day([_forecast(timing="前日", made="08:00:00")]) == 0 and store.records(_DAY) == []
    before, _ = _recorder(store, now="14:51:00")
    assert before.record_day([_forecast()]) == 1
    assert store.records(_DAY)[0]["発走を過ぎて記録したか"] is False


# ---- 発走前の板（合成DB） ----

@pytest.fixture(scope="module")
def board_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """15:00 発走の1レースに、3連単の締め切り前の断面を2つ（14:40 と 14:55）と確定、3連単の払戻を入れた合成DB。"""
    sample = synth.simple_race("20240406", "02", 発走時刻="1500")
    race_row = sample.ra[0]
    for stage, announced, tenths in (("1", "04061440", 10000), ("1", "04061455", 12345), ("5", "00000000", 20000)):
        sample.odds.append(("o6", synth.odds_header(race_row, "o6", stage=stage, announced=announced)))
        sample.odds.append(("o6__3連単オッズ", synth.odds_row(race_row, "o6__3連単オッズ", "040203", tenths, announced=announced)))
    sample.trifecta.append(synth.combo_payout(race_row, "040203", 200000))
    path = synth.build_db(tmp_path_factory.mktemp("virtual") / "base.duckdb", sample)
    return path, "".join(race_row[name] for name in keys.RACE_KEY)


def test_板は基準時刻までの締め切り前の断面だけを読み_読んだあと接続を元に戻す(board_db) -> None:
    path, race_id = board_db
    with duckdb.connect(str(path), read_only=True) as con:
        board, _ = VirtualBoard(con).board(race_id, datetime(2024, 4, 6, 14, 50))
        assert board["combo"].tolist() == ["040203"] and board["odds"].tolist() == pytest.approx([1000.0])  # 14:55 の断面と確定は見ない
        assert AsOfView.current(con) is None
        early, announced = VirtualBoard(con).board(race_id, datetime(2024, 4, 6, 14, 30))
        assert early.empty and announced is None
        payouts = VirtualBoard(con).payouts(date(2024, 4, 6))
        assert payouts[["race_id", "combo", "yen"]].to_dict("records") == [{"race_id": race_id, "combo": "040203", "yen": 200000}]


# ---- 精算と成績 ----

def _record(race_no: int, tickets: list[tuple[str, float, int]], *, bought: bool = True, chance: float = 0.02) -> dict:
    bet = {"買う": bought, "買わない理由": "" if bought else reasons.BELOW_LINE, "1レースの帯の確率": chance, "金額": sum(stake for _, _, stake in tickets),
           "買い目": [{"組": combo, "オッズ": odds, "金額": stake, "確率": 0.001, "期待値": 1.3} for combo, odds, stake in tickets]}
    empty = {"買う": False, "買わない理由": reasons.BELOW_LINE, "1レースの帯の確率": 0.0, "金額": 0, "買い目": []}
    return {"rid": f"20261227060508{race_no:02d}", "開催日": _DAY, "発走時刻": f"{_DAY}T{race_no + 4}:00", "対象外の理由": "", "発走を過ぎて記録したか": True,
            "買い方": {strategy.name: (bet if strategy.name == "合2" else empty) for strategy in STRATEGIES}}


def _trifecta(rows: list[tuple[int, str, int]]) -> pd.DataFrame:
    return pd.DataFrame([{"race_id": f"20261227060508{race_no:02d}", "combo": combo, "yen": yen} for race_no, combo, yen in rows],
                        columns=["race_id", "combo", "yen"])


def test_精算は帯を_100円の帯と複数口の帯に分ける(tmp_path: Path) -> None:
    settler = VirtualSettler(_trifecta([(1, "010203", 12_000_000), (2, "010203", 500_000), (3, "010203", 500_000)]), FakeDayPayouts({}), tmp_path)
    now = datetime(2026, 12, 27, 17, 0)
    single = settler.settle(_record(1, [("010203", 9000.0, 100), ("020103", 800.0, 1600)]), now)["買い方"]["合2"]
    assert single["払戻"] == 12_000_000 and single["帯"] and single["帯の種類"] == "100円の帯" and single["投資"] == 1700
    several = settler.settle(_record(2, [("010203", 600.0, 2100)]), now)["買い方"]["合2"]
    assert several["払戻"] == 10_500_000 and several["帯の種類"] == "複数口の帯"
    short = settler.settle(_record(3, [("010203", 600.0, 100), ("030201", 700.0, 1800)]), now)["買い方"]["合2"]
    assert short["払戻"] == 500_000 and not short["帯"] and short["帯の種類"] == ""
    assert settler.settle(_record(9, [("010203", 600.0, 100)]), now) is None  # 払戻がまだ届いていない


def test_精算は同じレースの通知の買い目も全券種の払戻で精算する(tmp_path: Path) -> None:
    record = _record(1, [("010203", 600.0, 100)])
    notice = {"rid": record["rid"], "投稿": {"結果": "成功"}, "判断": {"型": "期待値狙い", "買い目": [
        {"券種": "単勝", "組番": "01", "金額": 1000, "区分": ""}, {"券種": "3連単", "組番": "010203", "金額": 100, "区分": ""},
        {"券種": "枠連", "組番": "12", "金額": 500, "区分": ""}]}}
    folder = tmp_path / _DAY
    folder.mkdir()
    (folder / f"{record['rid']}-20261227T145000.json").write_text(pd.io.json.ujson_dumps(notice, ensure_ascii=False), encoding="utf-8")
    payouts = FakeDayPayouts({(record["rid"], "単勝", "01"): 450, (record["rid"], "3連単", "010203"): 60_000})
    settled = VirtualSettler(_trifecta([(1, "010203", 60_000)]), payouts, tmp_path).settle(record, datetime(2026, 12, 27, 17, 0))
    assert settled["通知の買い目"] | {"当たった買い目": None} == {
        "投資": 1600, "払戻": 4500 + 60_000, "帯": False, "帯の種類": "", "当たった買い目": None, "型": "期待値狙い", "精算できなかった点数": 1}
    assert VirtualSettler(_trifecta([(2, "010203", 60_000)]), payouts, tmp_path).settle(_record(2, []), datetime(2026, 12, 27, 17, 0))["通知の買い目"] is None


def test_成績は帯の回数と連敗と落ち込みと_いちばん大きい払戻を除いた収支を出す(tmp_path: Path) -> None:
    records = [_record(1, [("010203", 600.0, 2100)]), _record(2, [("010203", 600.0, 2100)]), _record(3, [("010203", 600.0, 2100)]),
               _record(4, [("010203", 600.0, 2100)], bought=False)]
    settler = VirtualSettler(_trifecta([(1, "030201", 1000), (2, "030201", 1000), (3, "010203", 500_000), (4, "010203", 1000)]), FakeDayPayouts({}), tmp_path)
    settlements = {record["rid"]: settler.settle(record, datetime(2026, 12, 27, 17, 0)) for record in records}
    summary, status, listing = VirtualReport().tables(records, settlements)
    row = dict(zip(summary.columns, summary.rows[[line[0] for line in summary.rows].index("合2")]))
    assert (row["対象のレース"], row["買ったレース"], row["帯の回数"], row["うち複数口の帯"], row["的中したレース"]) == (4, 3, 1, 1, 1)
    assert (row["投資"], row["払戻"], row["最大の連敗"], row["いちばん深い落ち込み"]) == (6300, 10_500_000, 2, 4200)
    assert row["いちばん大きい払戻を除いた収支"] == -6300 and row["帯の回数の見込み"] == pytest.approx(0.06)
    assert [line[0] for line in summary.rows][-1] == NOTICE and dict(status.rows)["対象のレース"] == 4 and len(listing.rows) == 3


def test_板の当たり方は期待値とオッズの帯ごとに数える(tmp_path: Path) -> None:
    store = VirtualStore(tmp_path)
    record = _record(1, [("010203", 600.0, 2100)])
    board = pd.DataFrame({"combo": ["010203", "010302", "020103"], "odds": [500.0, 500.0, 50.0], MARKET: [0.1, 0.1, 0.8], MODEL: [0.1, 0.1, 0.8],
                          BLEND: [0.003, 0.003, 0.994]})
    store.write_record(record, board)
    settlements = {record["rid"]: {"3連単の当たり": [{"組": "010203", "払戻": 40_000}]}}
    table = VirtualBoardCheck(store).table([record], settlements)
    rows = {(line[0], line[1]): dict(zip(table.columns, line)) for line in table.rows}
    hit = rows[("1.5 以上", "100〜1,000倍")]
    assert (hit["組の数"], hit["当たり"], hit["100円ずつの回収率"], hit["帯に届いた当たり"]) == (2, 1, 200.0, 1)  # 200円で払戻 40,000円
    assert hit["帯の金額の回収率"] == pytest.approx(200.0)  # 2,500円 × 2 組 = 5,000円に、払戻 400倍 × 2,500円 = 100万円
    assert rows[("1.5 以上", "100倍未満")]["当たり"] == 0
