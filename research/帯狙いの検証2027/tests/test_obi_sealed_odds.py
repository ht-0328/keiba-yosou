"""確定オッズの見立ての最終の確かめ（``h59_final_odds_check``）と、馬連・複勝の断面（``pool_snapshots``）のテスト。架空の値だけを使う。"""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from 共通 import keys
from 帯狙い.virtual_win_picks import ALL_HORSES, PLAIN, PLUS
from 帯狙いの検証2027.cycles import h59_final_odds_check as check
from 帯狙いの検証2027.cycles.forward_fingerprint import fingerprints
from 帯狙いの検証2027.cycles.h56_pre_race_quinella_place_gap import PLACE, QUINELLA
from 帯狙いの検証2027.cycles.h57_final_odds_with_pool_gap import BASE, MAIN, SPECS
from 帯狙いの検証2027.cycles.pool_snapshots import PoolSnapshots
from yosou.shared.repository import POOLS

_RID = {"開催年": "2026", "開催月日": "1004", "競馬場コード": "05", "開催回[第N回]": "04", "開催日目[N日目]": "01", "レース番号": "11"}
_SPECS = {spec.column: spec for spec in POOLS}
#: 1頭ごとの確定の単勝オッズ（4頭）。
_FINAL = np.array([2.0, 4.0, 8.0, 16.0])


def _con() -> duckdb.DuckDBPyConnection:
    """発走 15:40 のレースが1つ。断面は 15:20・15:28・15:35。15:28 の馬連は 1-2 が 2倍・ほかが 4倍、複勝は 1番と2番が 2倍・3番が 4倍。"""
    con = duckdb.connect()
    columns, values = ", ".join(f'"{name}" VARCHAR' for name in keys.RACE_KEY), ", ".join(f"'{_RID[name]}'" for name in keys.RACE_KEY)
    con.execute(f'CREATE TABLE ra ({columns}, "データ区分" VARCHAR, "データ作成年月日" VARCHAR, "発走時刻" VARCHAR)')
    con.execute(f"INSERT INTO ra VALUES ({values}, '7', '20261005', '1540')")
    for header in ("o1", "o2"):
        con.execute(f'CREATE TABLE {header} ({columns}, "データ区分" VARCHAR, "発表月日時分" VARCHAR)')
    con.execute(f'CREATE TABLE "o2__馬連オッズ" ({columns}, "発表月日時分" VARCHAR, "組番" VARCHAR, "オッズ" VARCHAR)')
    con.execute(f'CREATE TABLE "o1__複勝オッズ" ({columns}, "発表月日時分" VARCHAR, "馬番" VARCHAR, "最低オッズ" VARCHAR, "最高オッズ" VARCHAR)')
    for announced, first in (("10041520", "000990"), ("10041528", "000020"), ("10041535", "000770")):
        for header in ("o1", "o2"):
            con.execute(f"INSERT INTO {header} VALUES ({values}, '1', '{announced}')")
        con.execute(f"INSERT INTO \"o2__馬連オッズ\" VALUES ({values}, '{announced}', '0102', '{first}'), ({values}, '{announced}', '0103', '000040'), ({values}, '{announced}', '0203', '000040')")
        con.execute(f"INSERT INTO \"o1__複勝オッズ\" VALUES ({values}, '{announced}', '01', '0015', '0025'), ({values}, '{announced}', '02', '0015', '0025'), ({values}, '{announced}', '03', '0030', '0050')")
    return con


def test_馬連と複勝の断面は_発走の10分前に見えていた板から_馬ごとの確率を出す() -> None:
    quinella = PoolSnapshots(_con()).read(_SPECS["pool_quinella_top2"], "2026-10-01", "2026-10-31", 10)
    assert quinella["no"].tolist() == [1, 2, 3] and quinella["share"].tolist() == pytest.approx([0.75, 0.75, 0.5])
    place = PoolSnapshots(_con()).read(_SPECS["pool_place_top3"], "2026-10-01", "2026-10-31", 10)
    assert place["share"].tolist() == pytest.approx([1.2, 1.2, 0.6])          # 逆数 0.5・0.5・0.25 をそろえて 3倍
    assert PoolSnapshots(_con()).read(_SPECS["pool_quinella_top2"], "2026-11-01", "2026-11-30", 10).empty


def _raw(race_id: str, quinella: np.ndarray, place: np.ndarray, now: np.ndarray = _FINAL) -> pd.DataFrame:
    """``with_shares`` に渡す前の表（1レース4頭）。断面の市場の確率は、どれも ``now`` と同じ。"""
    share = (1 / now) / (1 / now).sum()
    return pd.DataFrame({"race_id": race_id, "no": np.arange(1, 5), "final_odds": _FINAL, "win10": now, "q10": share, "q120": share, "q60": share, "q30": share,
                         QUINELLA: quinella, PLACE: place})


def test_断面のそろわないレースは落とし_比は単勝から見た率との対数の差になる() -> None:
    full, broken = _raw("2027011006010101", np.array([0.9, 0.6, 0.3, 0.2]), np.array([1.0, 0.9, 0.7, 0.4])), _raw("2027011006010102", np.full(4, 0.5), np.full(4, 0.75))
    broken.loc[2, PLACE] = np.nan
    table = check.with_shares(pd.concat([full, broken], ignore_index=True))
    assert table["race_id"].unique().tolist() == ["2027011006010101"] and table["race"].tolist() == [0] * 4
    win = (1 / _FINAL) / (1 / _FINAL).sum()
    second = sum(win[at] * win[0] / (1 - win[at]) for at in (1, 2, 3))          # 1番が2着に来る確率（Harville）
    assert table[QUINELLA].iloc[0] == pytest.approx(np.log(0.9) - np.log(win[0] + second), abs=1e-6)
    assert table["q_final"].to_numpy() == pytest.approx(win)


def test_断面の市場の確率は_その断面に出ていた全部の馬でそろえる() -> None:
    shown = pd.DataFrame({"race_id": ["r1"] * 3, "announced": "1", "combo": ["01", "02", "03"], "odds": [2.0, 4.0, np.nan]})
    share = check.snapshot_share(shown, 60)
    assert share["no"].tolist() == [1, 2] and share["q60"].tolist() == pytest.approx([2 / 3, 1 / 3]) and share["win60"].tolist() == [2.0, 4.0]


def _season(races: int = 30) -> pd.DataFrame:
    """馬連の比が、10分前から確定への動きをちょうど言い当てるレース。"""
    rng = np.random.default_rng(3)
    parts = []
    for at in range(races):
        day = date(2027, 1, 9 + at % 20)
        table = check.with_shares(_raw(f"{day:%Y%m%d}0601{at // 20 + 1:02d}01", np.full(4, 0.5), np.full(4, 0.75), _FINAL * np.exp(rng.normal(scale=0.3, size=4))))
        parts.append(table.assign(race=at, **{QUINELLA: np.log(table["q_final"] / table["q10"])}))
    return pd.concat(parts, ignore_index=True)


def _fixed() -> dict:
    weights = {MAIN: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], BASE: [1.0, 0.0, 0.0, 0.0]}
    return {"形": {name: {"材料": SPECS[name], "重み": value} for name, value in weights.items()}}


def _picks(horses: pd.DataFrame) -> list[dict]:
    found = []
    for race_id, part in horses.groupby("race_id"):
        chances = [{"馬番": int(number), "確率": float(value)} for number, value in zip(part["no"], part["q_final"])]
        found.append({"rid": race_id, "開催日": f"{race_id[:4]}-{race_id[4:6]}-{race_id[6:8]}", "見立て": {name: {ALL_HORSES: chances} for name in (PLAIN, PLUS)}})
    return found


def test_見立てが確定を言い当てていれば線を超え_並べる表も出る() -> None:
    horses = _season()
    wins = pd.DataFrame({"race_id": horses["race_id"].unique(), "combo": "01", "yen": 200})
    text = check.check_text(horses, _fixed(), _picks(horses), wins)
    main_row = next(line for line in text[2].splitlines() if "H59" in line)
    assert "超えた" in main_row and "超えない" not in main_row
    assert "## 見立てで外した馬と残した馬の単勝（予想＋点数。参考）" in text
    assert "単勝の見立てのあるレースが無いので、期待値の表は出さない。" in check.check_text(horses, _fixed(), [], wins)


def _setup(folder: Path, monkeypatch: pytest.MonkeyPatch, flat: int) -> None:
    """架空の一式で、入口の読む先を差し替える。``flat`` は平地のレースの数。"""
    horses, fixed = _season(), folder / "固定した値"
    fixed.mkdir()
    (fixed / "重み.json").write_text(json.dumps(_fixed(), ensure_ascii=False), encoding="utf-8")
    (folder / "指紋.json").write_text(json.dumps({"ファイル": fingerprints(fixed)}, ensure_ascii=False), encoding="utf-8")
    wins = pd.DataFrame({"race_id": horses["race_id"].unique(), "combo": "01", "yen": 200})
    replaced = {"RESULT": folder / "研究" / "最終.md", "FOLDER": fixed, "FINGERPRINT": folder / "指紋.json", "WEIGHTS_FILE": fixed / "重み.json", "check_period_over": lambda today: None,
                "open_db": lambda path, use_lock: nullcontext(None), "snapshot_table": lambda con, first, last: (horses, flat),
                "PayoutRepository": lambda con, ticket: SimpleNamespace(read=lambda days: wins), "VirtualStore": lambda: SimpleNamespace(records=lambda: [])}
    for name, value in replaced.items():
        monkeypatch.setattr(check, name, value)
    monkeypatch.setattr(sys, "argv", ["h59_final_odds_check.py", "写し.duckdb"])


def test_最終の確かめは1回だけ書く(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(tmp_path, monkeypatch, flat=32)
    check.main()
    result = tmp_path / "研究" / "最終.md"
    assert "平地のレース 32 のうち、断面のそろったレース 30" in result.read_text(encoding="utf-8")
    result.write_text("はじめの結果", encoding="utf-8")
    check.main()
    assert result.read_text(encoding="utf-8") == "はじめの結果"


def test_断面のそろったレースが少なければ_取り直すまで数えない(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(tmp_path, monkeypatch, flat=100)
    with pytest.raises(SystemExit, match="取り直してから"):
        check.main()
    assert not (tmp_path / "研究").exists()
