"""並行記録の南関東の段（同じ名前の部品が混ざらないように、ファイルを分ける）。"""

from __future__ import annotations

import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel"):
    sys.path.insert(0, str(folder))

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import decide_south  # noqa: E402
import south_deck  # noqa: E402


def test_2027年のレースには_2026年用の先生をその年の名前で置く(tmp_path):
    (tmp_path / "all-2026-s1.txt").write_text("m", encoding="utf-8")
    decide_south.keep_teacher("2026-12-31", tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["all-2026-s1.txt"]
    decide_south.keep_teacher("2027-01-05", tmp_path)
    assert (tmp_path / "all-2027-s1.txt").read_text(encoding="utf-8") == "m"


def race_rows() -> pd.DataFrame:
    """1レースの断片のまね（発売中の断面が 880・900・910 分、確定の断面が 930 分）。"""
    return pd.DataFrame({"kubun": ["1", "1", "1", "4"], "t": [880, 900, 910, 930], "k": 1})


def test_届いた分の版は_届いていた発表までで切り_発走の何分前の発表かを古さに入れる(monkeypatch):
    seen = {}

    def build(rows, post, offsets):
        seen["rows"], seen["post"] = rows, post
        return {offsets[0]: pd.DataFrame({"k": [1, 1], "t_dec": [900, 900], "age": [14.0, 14.0]})}

    monkeypatch.setattr(south_deck.a05_snapshots, "build", build)
    monkeypatch.setattr(south_deck.a08_deck, "build", lambda snap, facts: snap)
    post, facts = pd.DataFrame({"k": [1], "post": [925]}), pd.DataFrame({"race_id": ["r"]})
    found = south_deck.one_race(race_rows(), facts, post, 14, (900, 10))
    assert seen["rows"]["t"].tolist() == [880, 900, 930]          # 届いていた発表（900）より新しい発売中の断面は使わない。確定の断面は答え合わせ用に残す
    assert seen["post"]["post"].tolist() == [914]                  # 「発走 − 14 分」が、届いていた発表の時刻になる
    assert found["age"].tolist() == [25.0, 25.0]                   # 発走の 25 分前の発表。買う時刻（10 分前）より 15 分前なので、古くない
    old = south_deck.one_race(race_rows(), facts, pd.DataFrame({"k": [1], "post": [935]}), 14, (900, 10))
    assert old["age"].tolist() == [39.0, 39.0]                     # 買う時刻より 25 分前で古い。形の分との差（4）を足して、決めた方式の部品が「古い」と見るようにする
    usual = south_deck.one_race(race_rows(), facts, post, 14)
    assert seen["rows"]["t"].tolist() == [880, 900, 910, 930] and seen["post"]["post"].tolist() == [925] and usual["age"].tolist() == [14.0, 14.0]
    assert south_deck.one_race(race_rows().iloc[:0], facts, post, 14) is None


def test_新しいレースの行は_研究の表の列の並びと型に合わせて足す():
    old = pd.DataFrame({"race_id": ["a"], "x": [1.0], "n": pd.Series([1], dtype="int8")})
    new = pd.DataFrame({"n": [2], "x": [2], "race_id": ["b"]})
    found = south_deck.joined(old, [new])
    assert list(found.columns) == ["race_id", "x", "n"] and found["n"].dtype == "int8" and found["x"].tolist() == [1.0, 2.0]
    assert south_deck.joined(old, []) is old
    with pytest.raises(ValueError):
        south_deck.joined(old, [new.assign(extra=1)])
