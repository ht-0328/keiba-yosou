"""道具「帯狙い」の、段ごとの点数と買い方「段」のテスト。架空の値だけを使い、実DB と研究の固定したモデルは使わない。"""

from __future__ import annotations

import itertools
import json
from argparse import Namespace
from datetime import date, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from 共通 import db

from 帯狙い import virtual
from 帯狙い import virtual_recorder as reasons
from 帯狙い.stage_score_run import StageScoreRun
from 帯狙い.stage_scorer import MANIFEST, StageScorer
from 帯狙い.stage_table import StageTable
from 帯狙い.tests.fake_day_payouts import FakeDayPayouts
from 帯狙い.tests.fake_stage_scorer import FakeStageScorer
from 帯狙い.tests.fake_virtual_board import FakeVirtualBoard
from 帯狙い.virtual_combos import VirtualCombos
from 帯狙い.virtual_recorder import VirtualRecorder
from 帯狙い.virtual_rules import MARKET, REGULAR_WEIGHTS, STAGE, STAGE_WEIGHTS, STRATEGIES
from 帯狙い.virtual_settler import VirtualSettler
from 帯狙い.virtual_store import VirtualStore
from 帯狙い.virtual_win_picks import ALL_HORSES, PLAIN, PLUS, VirtualWinPicks
from 帯狙い.virtual_win_report import WIN_PICKS, VirtualWinReport

_DAY = "2026-12-27"
_HORSES = 8
#: 点数がいちばん高い馬（市場では人気が無い）。
_PICK = 8
#: その馬の1着の段の点数（買うレースの線を超える大きさ）。
_HIGH = 2.5


def _forecast(race_no: int = 11) -> dict:
    horses = [{"horse_no": number, "win_probability": 1 / _HORSES, "probability": 3 / _HORSES, "market_win": 1 / _HORSES, "market_top3": 3 / _HORSES}
              for number in range(1, _HORSES + 1)]
    return {"rid": f"20261227060508{race_no:02d}", "version": 23, "timing": "当日", "made_at": f"{_DAY}T14:50:00",
            "header": {"日付": _DAY, "発走": "15:00", "コース": "芝・右"}, "horses": horses}


def _board() -> pd.DataFrame:
    """全部の組（336）の板。8番が1着の組は 800倍、ほかは 50倍。"""
    combos = list(itertools.permutations(range(1, _HORSES + 1), 3))
    return pd.DataFrame({"combo": [f"{first:02d}{second:02d}{third:02d}" for first, second, third in combos],
                         "odds": [800.0 if first == _PICK else 50.0 for first, _, _ in combos]})


def _scores(race_id: str, horses: int = _HORSES) -> pd.DataFrame:
    """8番の1着の段の点数だけが高い。"""
    numbers = np.arange(1, horses + 1)
    return pd.DataFrame({"race_id": race_id, "no": numbers, "s1": np.where(numbers == _PICK, _HIGH, 0.0), "s2": 0.0, "s3": 0.0})


def _frozen(folder: Path) -> pd.DataFrame:
    """小さいモデル2つ（数の列だけ・文字の列つき）と重みを ``folder`` に固定して、学習に使った材料の表を返す。"""
    rng = np.random.default_rng(7)
    features = pd.DataFrame({"速さ": rng.normal(size=400), "重さ": rng.normal(size=400), "場": rng.choice(["東", "西", "南"], size=400)})
    label = (features["速さ"] + (features["場"] == "東") + rng.normal(scale=0.5, size=400) > 0.5).astype(int)
    table = features.assign(場=features["場"].astype("category"))
    params = {"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 10, "verbosity": -1, "seed": 1, "num_threads": 1}
    models = {"g_甲": ["速さ", "重さ"], "t_甲": ["速さ", "場"]}
    for name, columns in models.items():
        booster = lgb.train(params, lgb.Dataset(table[columns], label=label), num_boost_round=5)
        (folder / f"2026_{name[0]}.txt").write_text(booster.model_to_string(), encoding="utf-8")
    values = {"材料の列": ["速さ", "重さ", "場"], "点数の元の列": list(models),
              "モデル": {"2026": {name: {"ファイル": f"2026_{name[0]}.txt", "列": columns} for name, columns in models.items()}},
              "段ごとの点数の重み": {"s1": [1.0, 1.0, 0.0], "s2": [1.0, 0.0, 1.0], "s3": [1.0, 0.5, 0.5]}}
    (folder / MANIFEST).write_text(json.dumps(values, ensure_ascii=False), encoding="utf-8")
    return features


# ---- 点数 ----

def test_点数は固定したモデルの出す値に段ごとの重みを掛けて足したもの(tmp_path: Path) -> None:
    features = _frozen(tmp_path)
    scores = StageScorer(tmp_path).score(features, 2026)
    table = features.assign(場=features["場"].astype("category"))
    first = lgb.Booster(model_str=(tmp_path / "2026_g.txt").read_text(encoding="utf-8")).predict(table[["速さ", "重さ"]], raw_score=True)
    second = lgb.Booster(model_str=(tmp_path / "2026_t.txt").read_text(encoding="utf-8")).predict(table[["速さ", "場"]], raw_score=True)
    assert scores["s1"].to_numpy() == pytest.approx(first) and scores["s2"].to_numpy() == pytest.approx(second)
    assert scores["s3"].to_numpy() == pytest.approx(0.5 * first + 0.5 * second) and scores.index.equals(features.index)


def test_点数は列の並びが違っても余分な列があっても同じで_知らない種類の行も出る(tmp_path: Path) -> None:
    features = _frozen(tmp_path)
    scorer = StageScorer(tmp_path)
    shuffled = features.assign(余分=1.0)[["余分", "場", "重さ", "速さ"]]
    assert scorer.score(shuffled, 2026)["s3"].to_numpy() == pytest.approx(scorer.score(features, 2026)["s3"].to_numpy())
    unseen = features.head(3).assign(場="北")
    assert scorer.score(unseen, 2026).notna().all().all()


def test_その年のモデルが無いとき_材料の列が足りないとき_固定した値が無いときは点数を出さない(tmp_path: Path) -> None:
    features = _frozen(tmp_path)
    with pytest.raises(LookupError, match="2027年用"):
        StageScorer(tmp_path).score(features, 2027)
    with pytest.raises(LookupError, match="列が足りない"):
        StageScorer(tmp_path).score(features.drop(columns=["重さ"]), 2026)
    with pytest.raises(LookupError, match="固定した値が無い"):
        StageScorer(tmp_path / "無い").score(features, 2026)


def test_点数は開催日ごとに書き_もうある日は上書きしない(tmp_path: Path) -> None:
    store, scorer = VirtualStore(tmp_path), FakeStageScorer()
    ids = pd.DataFrame({"レースID": ["2026122706050811"] * 2 + ["2027010506010101"] * 2, "開催日": pd.to_datetime(["2026-12-27"] * 2 + ["2027-01-05"] * 2),
                        "馬番": [1, 2, 1, 2]})
    features = pd.DataFrame({"力": [0.1, 0.2, 0.3, 0.4]})
    run = StageScoreRun(store, scorer)
    assert run.write_days(ids, features) == ["2026-12-27", "2027-01-05"] and scorer.asked == [2026, 2027]
    saved = store.scores("2027-01-05")
    assert saved.columns.tolist() == ["race_id", "no", "s1", "s2", "s3"] and saved["s1"].tolist() == [0.3, 0.4] and saved["s2"].tolist() == [0.15, 0.2]
    assert run.write_days(ids, features.assign(力=9.0)) == [] and store.scores("2027-01-05")["s1"].tolist() == [0.3, 0.4]
    with pytest.raises(FileExistsError):
        store.write_scores("2027-01-05", saved)
    assert store.scores("2027-01-06") is None and not store.has_scores("2027-01-06")


def test_材料の表は元DBそのものからは作らず_写しはロックを取って作る(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "元" / "jvdata.duckdb"
    source.parent.mkdir()
    source.write_bytes(b"duck")
    monkeypatch.setattr(db, "JRA", db.DatabaseDefault(source, "YOSOU_DB", "jvdata-store"))
    with pytest.raises(ValueError, match="写し"):
        StageTable(tmp_path / "指数").build(source, date(2027, 1, 5))
    copy = StageTable.copy_database(source, tmp_path / "写し" / "copy.duckdb")
    assert copy.read_bytes() == b"duck" and not (tmp_path / "指数").exists()


# ---- 組の確率 ----

def test_段の点数の確率はレースで合計1になり_点数の高い馬を1着に置いた組は市場より高い() -> None:
    forecast = _forecast()
    combos = VirtualCombos().build(forecast, _board(), _scores(forecast["rid"]))
    assert combos[STAGE].sum() == pytest.approx(1.0)
    first = combos["combo"].str.startswith(f"{_PICK:02d}")
    assert (combos.loc[first, STAGE] > combos.loc[first, MARKET]).all() and (combos.loc[~first, STAGE] < combos.loc[~first, MARKET]).all()
    weights = STAGE_WEIGHTS[2026]
    expected = combos[MARKET] ** weights[0] * np.where(first, np.exp(weights[1] * _HIGH), 1.0)
    assert combos[STAGE].to_numpy() == pytest.approx((expected / expected.sum()).to_numpy())


def test_点数の無い馬が板にいるレースと_重みの無い年のレースには_段の点数の確率を付けない() -> None:
    forecast = _forecast()
    assert STAGE not in VirtualCombos().build(forecast, _board(), _scores(forecast["rid"], horses=_HORSES - 1)).columns
    assert STAGE not in VirtualCombos().build(forecast, _board()).columns
    old = {**forecast, "rid": "2025" + forecast["rid"][4:]}
    assert STAGE not in VirtualCombos().build(old, _board(), _scores(old["rid"])).columns


# ---- 記録 ----

def _recorder(store: VirtualStore) -> VirtualRecorder:
    return VirtualRecorder(store, FakeVirtualBoard(_board()), now=lambda: datetime.fromisoformat(f"{_DAY}T16:30:00"))


def test_段は点数のあるレースで_点数の高い馬を1着に置いた組を買う(tmp_path: Path) -> None:
    store, forecast = VirtualStore(tmp_path), _forecast()
    store.write_scores(_DAY, _scores(forecast["rid"]))
    assert _recorder(store).record_day([forecast]) == 1
    record = store.records(_DAY)[0]
    bet = record["買い方"]["段"]
    assert bet["買う"] and all(ticket["組"].startswith(f"{_PICK:02d}") and ticket["金額"] == 1600 for ticket in bet["買い目"])
    assert record["版"] == 3 and record["段の重み"] == list(STAGE_WEIGHTS[2026]) and STAGE in store.board(record["rid"]).columns


def test_段は点数の無いレースでは買わず_ほかの買い方は今までどおり記録する(tmp_path: Path) -> None:
    store, forecast = VirtualStore(tmp_path), _forecast()
    store.write_scores(_DAY, _scores("2026122706050812"))  # 別のレースの点数だけがある
    assert _recorder(store).record_day([forecast]) == 1
    bets = store.records(_DAY)[0]["買い方"]
    assert set(bets) == {strategy.name for strategy in STRATEGIES}
    assert not bets["段"]["買う"] and bets["段"]["買わない理由"] == reasons.NO_SCORE and bets["段"]["買い目"] == []
    assert bets["市"]["買わない理由"] != reasons.NO_SCORE


# ---- 点数待ち ----

def test_taskは点数のまだ無い開催日の記録を2日まで延ばす(tmp_path: Path) -> None:
    store = VirtualStore(tmp_path)
    task = Namespace(task=True, no_scores=False)
    assert virtual.waits_for_scores(store, task, date(2027, 1, 5), date(2027, 1, 5))
    assert virtual.waits_for_scores(store, task, date(2027, 1, 5), date(2027, 1, 7))
    assert not virtual.waits_for_scores(store, task, date(2027, 1, 5), date(2027, 1, 8))  # 3日たったら、点数なしで記録する
    assert not virtual.waits_for_scores(store, Namespace(task=False, no_scores=False), date(2027, 1, 5), date(2027, 1, 5))
    assert not virtual.waits_for_scores(store, Namespace(task=True, no_scores=True), date(2027, 1, 5), date(2027, 1, 5))
    assert not virtual.waits_for_scores(store, task, date(2026, 12, 13), date(2026, 12, 13))  # 点数を付ける最初の日より前
    store.write_scores("2027-01-05", _scores("2027010506010101"))
    assert not virtual.waits_for_scores(store, task, date(2027, 1, 5), date(2027, 1, 5))


# ---- 通常の予想に点数を足した単勝の見立て ----

def _win_forecast() -> dict:
    """予想は 1番を強く見る（1着の確率 0.4・単勝 2倍）。8番は 0.1・20倍、ほかは 0.5 を6頭で分けて 10倍。"""
    forecast = _forecast()
    for horse in forecast["horses"]:
        number = horse["horse_no"]
        horse["win_probability"] = 0.4 if number == 1 else 0.1 if number == _PICK else 0.5 / 6
        horse["win_odds"] = 2.0 if number == 1 else 20.0 if number == _PICK else 10.0
    return forecast


def test_単勝の見立ては_予想そのままと_点数を足したものを並べて作る() -> None:
    forecast = _win_forecast()
    picks = VirtualWinPicks().picks(forecast, _scores(forecast["rid"]))
    assert picks[PLAIN]["◎"] == 1 and picks[PLAIN]["◎の確率"] == pytest.approx(0.4) and picks[PLAIN]["◎のオッズ"] == 2.0
    assert [horse["馬番"] for horse in picks[PLAIN]["期待値の馬"]] == [_PICK]  # 0.1 × 20倍 = 2.0。1番は 0.8、ほかは 0.83
    weights = REGULAR_WEIGHTS
    lifted = np.array([0.4 if number == 1 else 0.1 if number == _PICK else 0.5 / 6 for number in range(1, _HORSES + 1)]) ** weights[0]
    lifted[_PICK - 1] *= np.exp(weights[1] * _HIGH)
    assert picks[PLUS]["◎"] == _PICK and picks[PLUS]["◎の確率"] == pytest.approx(float(lifted[_PICK - 1] / lifted.sum()), abs=1e-5)
    assert [horse["馬番"] for horse in picks[PLUS]["期待値の馬"]] == [_PICK]
    # 全部の馬の確率も残る（あとで、勝ち馬に置いた確率を比べるため）。合計は 1
    for name, chance in ((PLAIN, 0.4), (PLUS, float(lifted[0] / lifted.sum()))):
        horses = picks[name][ALL_HORSES]
        assert [horse["馬番"] for horse in horses] == list(range(1, _HORSES + 1))
        assert horses[0]["確率"] == pytest.approx(chance, abs=1e-7) and sum(horse["確率"] for horse in horses) == pytest.approx(1.0, abs=1e-6)


def test_単勝の見立ては_点数の無いレースと_単勝オッズの無い馬がいるレースでは作らない() -> None:
    forecast = _win_forecast()
    assert VirtualWinPicks().picks(forecast, None) is None
    assert VirtualWinPicks().picks(forecast, _scores(forecast["rid"], horses=_HORSES - 1)) is None
    forecast["horses"][0]["win_odds"] = None
    assert VirtualWinPicks().picks(forecast, _scores(forecast["rid"])) is None


def test_単勝の見立ては記録に残り_確定の単勝の払戻で精算して_成績の表に並ぶ(tmp_path: Path) -> None:
    store, forecast = VirtualStore(tmp_path), _win_forecast()
    store.write_scores(_DAY, _scores(forecast["rid"]))
    _recorder(store).record_day([forecast])
    record = store.records(_DAY)[0]
    assert record[WIN_PICKS][PLAIN]["◎"] == 1 and record[WIN_PICKS][PLUS]["◎"] == _PICK
    trifecta = pd.DataFrame({"race_id": [forecast["rid"]], "combo": ["080102"], "yen": [500_000]})
    settler = VirtualSettler(trifecta, FakeDayPayouts({(forecast["rid"], "単勝", f"{_PICK:02d}"): 1850}), tmp_path / "通知なし")
    settlement = settler.settle(record, datetime.fromisoformat(f"{_DAY}T17:00:00"))
    assert settlement[WIN_PICKS][PLAIN]["◎"] == {"馬番": 1, "買ったときのオッズ": 2.0, "払戻": 0}
    assert settlement[WIN_PICKS][PLUS]["◎"] == {"馬番": _PICK, "買ったときのオッズ": 20.0, "払戻": 1850}
    rows = {(row[0], row[1]): row for row in VirtualWinReport().table([record], {record["rid"]: settlement}).rows}
    plain, plus = rows[(PLAIN, "◎（いちばん確率の高い馬）")], rows[(PLUS, "◎（いちばん確率の高い馬）")]
    assert plain[2:] == [1, 1, 0, 0.0, 100, 0, 0.0] and plus[2:] == [1, 1, 1, 1.0, 100, 1850, 18.5]


def test_単勝の見立ての無い記録は_精算でも成績の表でも数えない(tmp_path: Path) -> None:
    store, forecast = VirtualStore(tmp_path), _win_forecast()
    _recorder(store).record_day([forecast])  # 点数が無い
    record = store.records(_DAY)[0]
    assert record[WIN_PICKS] is None
    trifecta = pd.DataFrame({"race_id": [forecast["rid"]], "combo": ["080102"], "yen": [500_000]})
    settlement = VirtualSettler(trifecta, FakeDayPayouts({}), tmp_path / "通知なし").settle(record, datetime.fromisoformat(f"{_DAY}T17:00:00"))
    assert settlement[WIN_PICKS] is None
    old = {key: value for key, value in record.items() if key != WIN_PICKS}  # 前の版の記録には項目が無い
    table = VirtualWinReport().table([record, old], {record["rid"]: settlement})
    assert all(row[2] == 0 and row[3] == 0 and row[-1] is None for row in table.rows)
