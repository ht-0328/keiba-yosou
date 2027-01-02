"""封をした期間の最終の確かめ（``sealed_evaluation``・``sealed_measures``・``final_boards``）のテスト。架空の値だけを使い、元DB と固定した値は使わない。"""

from __future__ import annotations

import itertools
import json
import sys
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from 帯狙い.virtual_store import VirtualStore
from 帯狙い.virtual_win_picks import ALL_HORSES, PLAIN, PLUS
from 帯狙い.virtual_win_report import WIN_PICKS
from 帯狙いの検証2027.cycles import sealed_evaluation
from 帯狙いの検証2027.cycles.final_boards import combo_table
from 帯狙いの検証2027.cycles.forward_fingerprint import fingerprints
from 帯狙いの検証2027.cycles.sealed_measures import LINE, TRIFECTA, TRIO, combo_races, main_rows, win_bet_rows, win_rows

_HORSES = 6
_DAYS = [f"2027-02-{day:02d}" for day in range(6, 28, 1)]


def _race_id(day: str, number: int = 1) -> str:
    return f"{day.replace('-', '')}060101{number:02d}"


def _board(race_id: str, kind: str = TRIFECTA, price: float = 150.0) -> pd.DataFrame:
    """全部の組が同じオッズの板。"""
    shapes = itertools.permutations if kind == TRIFECTA else itertools.combinations
    combos = ["".join(f"{number:02d}" for number in combo) for combo in shapes(range(1, _HORSES + 1), 3)]
    return pd.DataFrame({"race_id": race_id, "combo": combos, "odds": price})


def _payout(race_id: str, combo: str = "010203", yen: int = 15_000) -> pd.DataFrame:
    return pd.DataFrame({"race_id": [race_id], "combo": [combo], "yen": [yen]})


def _scores(race_id: str, high: tuple[int, ...] = (1, 2, 3)) -> pd.DataFrame:
    """``high`` の馬の点数だけが高い。"""
    numbers = np.arange(1, _HORSES + 1)
    value = np.where(np.isin(numbers, high), 1.0, 0.0)
    return pd.DataFrame({"race_id": race_id, "no": numbers, "s1": value, "s2": value, "s3": value})


def _season(kind: str, high: tuple[int, ...]) -> pd.DataFrame:
    """1日1レース。当たりはいつも 1・2・3 番の組。"""
    races = [_race_id(day) for day in _DAYS]
    combos = combo_table(pd.concat([_board(race, kind) for race in races]), pd.concat([_payout(race) for race in races]))
    return combo_races(kind, combos, pd.concat([_scores(race, high) for race in races]), [1.0, 1.0, 1.0, 1.0])


def _pick(chances: dict[int, float], odds: float = 10.0) -> dict:
    top = max(chances, key=chances.get)
    return {"◎": top, "◎の確率": chances[top], "◎のオッズ": odds, "期待値の馬": [{"馬番": number, "確率": value, "オッズ": odds} for number, value in chances.items() if value * odds >= 1.0],
            ALL_HORSES: [{"馬番": number, "確率": value} for number, value in chances.items()]}


def _picked(day: str, plain: dict[int, float], plus: dict[int, float]) -> dict:
    return {"rid": _race_id(day), "開催日": day, "見立て": {PLAIN: _pick(plain), PLUS: _pick(plus)}}


# ---- 確定の板 ----

def test_確定の板と払戻から_組の表を作る() -> None:
    first, second = _race_id("2027-02-06", 1), _race_id("2027-02-06", 2)
    odds = pd.concat([_board(second), _board(first)], ignore_index=True)          # 並びは逆でもよい
    odds.loc[(odds["race_id"] == first) & (odds["combo"] == "060504"), "odds"] = np.nan          # 無投票の組
    table = combo_table(odds, _payout(first, "020103", 8_000))
    assert table.rids.tolist() == [int(first)] and table.year == 2027          # 払戻の届いていないレースは入れない
    assert table.starts.tolist() == [0, 119] and table.dates.tolist() == [date(2027, 2, 6)]
    assert float(table.q.sum()) == pytest.approx(1.0, abs=1e-5)
    hit = np.flatnonzero(table.payout > 0)
    assert table.h[hit].tolist() == [[2, 1, 3]] and table.payout[hit].tolist() == [8_000.0]


def test_払戻が1つも無ければ_組の表を作らずに止まる() -> None:
    with pytest.raises(ValueError, match="払戻のあるレース"):
        combo_table(_board(_race_id("2027-02-06")), _payout(_race_id("2027-02-07")))


# ---- 主な指標 ----

def test_点数が当たりの組を高く見ていれば_3連単と3連複の主な指標が線を超える() -> None:
    wins = win_rows([_picked(day, {1: 0.2, 2: 0.8}, {1: 0.4, 2: 0.6}) for day in _DAYS], pd.concat([_payout(_race_id(day), "01", 500) for day in _DAYS]))
    rows = {row["案"]: row for row in main_rows(_season(TRIFECTA, (1, 2, 3)), _season(TRIO, (1, 2, 3)), wins)}
    assert [rows[name]["線を超えたか"] for name in ("H40", "H41", "H42")] == ["超えた"] * 3
    assert rows["H40"]["レース"] == len(_DAYS) and rows["H40"]["値"] > 0
    assert rows["H42"]["値"] == pytest.approx(np.log(2.0), abs=1e-4)
    assert rows["H41"]["線"] == LINE == 0.0125


def test_点数が外れの組を高く見ていれば_線を超えない() -> None:
    wins = win_rows([_picked(day, {1: 0.4, 2: 0.6}, {1: 0.2, 2: 0.8}) for day in _DAYS], pd.concat([_payout(_race_id(day), "01", 500) for day in _DAYS]))
    rows = main_rows(_season(TRIFECTA, (4, 5, 6)), _season(TRIO, (4, 5, 6)), wins)
    assert [row["線を超えたか"] for row in rows] == ["超えない"] * 3


def test_回収率がちょうど100なら_3連複の主な指標は線を超えない() -> None:
    table = pd.DataFrame({"date": pd.to_datetime(_DAYS), "割安の組": 10.0, "割安の払戻": 1_000.0, "上積み": 0.0})
    wins = pd.DataFrame({"date": pd.to_datetime(_DAYS), PLAIN: 0.1, PLUS: 0.1})
    row = main_rows(table, table, wins)[1]
    assert row["値"] == 1.0 and row["片側のp"] == 1.0 and row["線を超えたか"] == "超えない"


def test_点数のそろわないレースは_数えない() -> None:
    races = [_race_id(day) for day in _DAYS[:2]]
    combos = combo_table(pd.concat([_board(race) for race in races]), pd.concat([_payout(race) for race in races]))
    short = _scores(races[0]).iloc[:-1]          # 1頭だけ点数が無い
    assert combo_races(TRIFECTA, combos, pd.concat([short, _scores(races[1])]), [1.0, 1.0, 1.0, 1.0])["rid"].tolist() == [int(races[1])]
    with pytest.raises(ValueError, match="点数のあるレースが無い"):
        combo_races(TRIFECTA, combos, short, [1.0, 1.0, 1.0, 1.0])


# ---- 単勝の見立て ----

def test_勝ち馬ごとの表は_同着なら2行_払戻の無いレースは入れない() -> None:
    picks = [_picked(_DAYS[0], {1: 0.3, 2: 0.7}, {1: 0.5, 2: 0.5}), _picked(_DAYS[1], {1: 0.3, 2: 0.7}, {1: 0.5, 2: 0.5})]
    rows = win_rows(picks, pd.concat([_payout(_race_id(_DAYS[0]), "01", 300), _payout(_race_id(_DAYS[0]), "02", 200)]))
    assert rows[["馬番", PLAIN, PLUS]].values.tolist() == [[1, 0.3, 0.5], [2, 0.7, 0.5]]


def test_単勝の並べる表は_100円ずつ買ったつもりで数える() -> None:
    picks = [_picked(day, {1: 0.3, 2: 0.7}, {1: 0.6, 2: 0.4}) for day in _DAYS[:2]]
    rows = {(row["見立て"], row["買い方"][0]): row for row in win_bet_rows(picks, _payout(_race_id(_DAYS[0]), "01", 400))}
    assert rows[(PLAIN, "◎")]["的中率"] == 0.0 and rows[(PLUS, "◎")]["的中率"] == 0.5
    assert rows[(PLUS, "◎")]["回収率"] == 2.0 and rows[(PLAIN, "期")]["頭"] == 4


def test_記録からは_期間に入り_全部の馬の確率が残っている見立てだけを使う() -> None:
    def record(day: str, picks: dict | None) -> dict:
        return {"rid": _race_id(day), "開催日": day, WIN_PICKS: picks}

    full = _picked("2027-02-06", {1: 1.0}, {1: 1.0})["見立て"]
    old = {name: {key: value for key, value in pick.items() if key != ALL_HORSES} for name, pick in full.items()}
    records = [record("2026-12-27", full), record("2027-02-06", full), record("2027-02-07", old), record("2027-02-13", None), record("2027-07-03", full)]
    found = sealed_evaluation.recorded_picks(records, date(2027, 1, 3), date(2027, 6, 30))
    assert [item["開催日"] for item in found] == ["2027-02-06"]


def test_練習では_発走の前に作った当日の予想だけを使う(tmp_path: Path) -> None:
    day = "2026-11-07"
    (tmp_path / day).mkdir()
    made = {1: ("当日", "14:50:00"), 2: ("当日", "15:30:00"), 3: ("前日", "14:50:00")}
    for number, (timing, clock) in made.items():
        horses = [{"horse_no": no, "win_probability": 1 / _HORSES, "win_odds": 5.0} for no in range(1, _HORSES + 1)]
        forecast = {"header": {"日付": day, "発走": "15:00"}, "timing": timing, "made_at": f"{day}T{clock}", "horses": horses}
        (tmp_path / day / f"{_race_id(day, number)}.json").write_text(json.dumps(forecast, ensure_ascii=False), encoding="utf-8")
    scores = pd.concat([_scores(_race_id(day, number)) for number in made])
    found = sealed_evaluation.forecast_picks(tmp_path, date(2026, 10, 1), date(2026, 12, 13), scores)
    assert [item["rid"] for item in found] == [_race_id(day, 1)]


# ---- 数える前の見張り ----

def test_封をした期間が終わるまでは数えない() -> None:
    with pytest.raises(SystemExit, match="終わるまで数えない"):
        sealed_evaluation.check_period_over(date(2027, 6, 30))
    sealed_evaluation.check_period_over(date(2027, 7, 1))


def test_点数の無い開催日や_期間の終わりまで入っていない写しでは数えない() -> None:
    days = np.array(["2027-06-19", "2027-06-26", "2027-06-27"], dtype="datetime64[D]")
    sealed_evaluation.check_complete(days, {"2027-06-19", "2027-06-26", "2027-06-27"}, date(2027, 6, 30))
    with pytest.raises(SystemExit, match="2027-06-26"):
        sealed_evaluation.check_complete(days, {"2027-06-19", "2027-06-27"}, date(2027, 6, 30))
    with pytest.raises(SystemExit, match="写し直してから"):
        sealed_evaluation.check_complete(days[:1], {"2027-06-19"}, date(2027, 6, 30))
    with pytest.raises(SystemExit, match="なし"):
        sealed_evaluation.check_complete(days[:0], set(), date(2027, 6, 30))


def test_結果がもうあれば_写しを開かずに終わる(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    done = tmp_path / "済み.md"
    done.write_text("結果", encoding="utf-8")
    monkeypatch.setattr(sealed_evaluation, "RESULT", done)
    monkeypatch.setattr(sealed_evaluation, "full_speed", lambda: None)
    monkeypatch.setattr(sys, "argv", ["sealed_evaluation.py", str(tmp_path / "無い.duckdb")])
    sealed_evaluation.main()
    assert "もう済んでいる" in capsys.readouterr().out and done.read_text(encoding="utf-8") == "結果"


# ---- 最終の確かめの入口を、架空の板・点数・記録で最後まで動かす（7月に、コードを変えずに動くことの見張り） ----

_EARLY, _SEALED = ["2026-12-19", "2026-12-20"], ["2027-01-10", "2027-03-07", "2027-05-02", "2027-06-26", "2027-06-27"]


def _final_setup(folder: Path, monkeypatch: pytest.MonkeyPatch, scored: list[str]) -> list[str]:
    """架空の一式を ``folder`` に作って、入口の読む先を差し替える。入口に渡す引数を返す。"""
    def read_board(kind: str, first: date, last: date):
        races = [_race_id(day) for day in [*_EARLY, *_SEALED] if first <= date.fromisoformat(day) <= last]
        return combo_table(pd.concat([_board(race, kind) for race in races]), pd.concat([_payout(race) for race in races]))

    store = VirtualStore(folder / "仮想運用")
    for day in scored:
        store.write_scores(day, _scores(_race_id(day)))
    for day in _SEALED:
        store.write_record({"rid": _race_id(day), "開催日": day, WIN_PICKS: _picked(day, {1: 0.2, 2: 0.8}, {1: 0.4, 2: 0.6})["見立て"]}, None)
    fixed = folder / "固定した値"
    fixed.mkdir()
    weights = {"2026": [1.0, 1.0, 1.0, 1.0], "2027": [1.0, 1.0, 1.0, 1.0]}
    (fixed / "固定した値.json").write_text(json.dumps({"3連単の組の重み": weights, "3連複の組の重み": weights}, ensure_ascii=False), encoding="utf-8")
    (folder / "指紋.json").write_text(json.dumps({"ファイル": fingerprints(fixed)}, ensure_ascii=False), encoding="utf-8")
    wins = pd.concat([_payout(_race_id(day), "01", 500) for day in _SEALED])
    replaced = {"RESULT": folder / "研究" / "最終.md", "FOLDER": fixed, "FINGERPRINT": folder / "指紋.json", "VirtualStore": lambda: store, "full_speed": lambda: None,
                "check_period_over": lambda today: None, "open_db": lambda path, use_lock: nullcontext(None), "FinalBoards": lambda con: SimpleNamespace(read=read_board),
                "PayoutRepository": lambda con, ticket: SimpleNamespace(read=lambda days: wins)}
    for name, value in replaced.items():
        monkeypatch.setattr(sealed_evaluation, name, value)
    return ["sealed_evaluation.py", "写し.duckdb"]


def test_最終の確かめは_主な指標の3行と並べる表を1回だけ書く(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", _final_setup(tmp_path, monkeypatch, [*_EARLY, *_SEALED]))
    sealed_evaluation.main()
    text = (tmp_path / "研究" / "最終.md").read_text(encoding="utf-8")
    assert [line.split("|")[1].strip() for line in text.splitlines() if line.startswith("| H4")] == ["H40", "H41", "H42"]
    assert f"点数のそろったレース {len(_SEALED)}" in text and f"単勝の見立てのあるレース {len(_SEALED)}" in text          # 固定前の日は主な指標に入らない
    assert "## 固定前の未使用" in text
    (tmp_path / "研究" / "最終.md").write_text("はじめの結果", encoding="utf-8")
    sealed_evaluation.main()          # 2回目は数え直さない
    assert (tmp_path / "研究" / "最終.md").read_text(encoding="utf-8") == "はじめの結果"


def test_点数の欠けた日があれば_最終の確かめは何も書かずに止まる(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", _final_setup(tmp_path, monkeypatch, [*_EARLY, *_SEALED[:-2], _SEALED[-1]]))
    with pytest.raises(SystemExit, match="2027-06-26"):
        sealed_evaluation.main()
    assert not (tmp_path / "研究").exists()


def test_固定した値が指紋と違えば_最終の確かめは止まる(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", _final_setup(tmp_path, monkeypatch, [*_EARLY, *_SEALED]))
    (tmp_path / "固定した値" / "固定した値.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="指紋と違う"):
        sealed_evaluation.main()
