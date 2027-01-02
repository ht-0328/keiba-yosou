"""研究に使ってよい日と、封をした期間の決まり（research_period）・固定した値の指紋のテスト。架空の値だけを使う。"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from 帯狙いの検証2027.cycles import research_data_audit
from 帯狙いの検証2027.cycles.forward_fingerprint import changed_files, fingerprints, with_new_files
from 帯狙いの検証2027.cycles.research_period import (BEFORE_FIX, FIX_DAY, LATER, RESEARCH, RESEARCH_LAST_DAY, SEALED, SEALED_FIRST_DAY, check_before_fix,
                                                     check_research_dates, period_of, sealed_rows)


def test_封をした期間は_値を固定した日より後に始まる() -> None:
    assert RESEARCH_LAST_DAY < FIX_DAY < SEALED_FIRST_DAY


@pytest.mark.parametrize(("day", "name"), [(date(2026, 12, 13), RESEARCH), (date(2026, 12, 14), BEFORE_FIX), (date(2026, 12, 27), BEFORE_FIX),
                                           (date(2027, 1, 2), BEFORE_FIX), (date(2027, 1, 3), SEALED), (date(2027, 6, 30), SEALED), (date(2027, 7, 1), LATER)])
def test_開催日は_期間のどれか1つに入る(day: date, name: str) -> None:
    assert period_of(day) == name


def test_研究の表に_最後の日より後の行があれば止まる() -> None:
    check_research_dates(pd.Series(pd.to_datetime(["2021-01-05", "2026-12-13"])), "表")
    with pytest.raises(ValueError, match="研究に使ってよい最後の日"):
        check_research_dates(pd.Series(pd.to_datetime(["2021-01-05", "2026-12-19"])), "表")


def test_固定した日より後の行があれば止まる() -> None:
    check_before_fix(np.array(["2026-12-20"], dtype="datetime64[D]"), "板")
    with pytest.raises(ValueError, match="封をした期間は研究で読まない"):
        check_before_fix(np.array(["2026-12-20", "2027-01-05"], dtype="datetime64[D]"), "板")


def test_封をした期間の行は_固定した日より後で6月30日まで() -> None:
    dates = pd.Series(pd.to_datetime(["2026-12-27", "2027-01-02", "2027-01-05", "2027-06-30", "2027-07-03"]))
    assert sealed_rows(dates).tolist() == [False, False, True, True, False]


def test_とっておいた表の点検は_固定した日より後の行のある表を見つける(tmp_path) -> None:
    pd.DataFrame({"date": pd.to_datetime(["2026-12-13"]), "x": [1.0]}).to_parquet(tmp_path / "研究.parquet")
    pd.DataFrame({"date": pd.to_datetime(["2026-12-20"]), "x": [1.0]}).to_parquet(tmp_path / "固定前.parquet")
    pd.DataFrame({"race_date": ["2027-01-05"], "x": [1.0]}).to_parquet(tmp_path / "固定後.parquet")
    pd.DataFrame({"x": [1.0]}).to_parquet(tmp_path / "日付なし.parquet")
    np.savez(tmp_path / "板.npz", dates=np.array(["2027-02-01"], dtype="datetime64[D]"))
    table = research_data_audit.audit(tmp_path).set_index("ファイル")
    assert table["固定した日より後"].to_dict() == {"研究.parquet": False, "固定前.parquet": False, "固定後.parquet": True, "日付なし.parquet": False, "板.npz": True}
    assert table["研究の最後の日より後"].to_dict() == {"研究.parquet": False, "固定前.parquet": True, "固定後.parquet": True, "日付なし.parquet": False, "板.npz": True}


def test_指紋は_中身を変えたファイルと増えたファイルを見つける(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("model", encoding="utf-8")
    (tmp_path / "b.json").write_text("{}", encoding="utf-8")
    expected = fingerprints(tmp_path)
    assert changed_files(tmp_path, expected) == []
    (tmp_path / "a.txt").write_text("model2", encoding="utf-8")
    (tmp_path / "c.txt").write_text("new", encoding="utf-8")
    assert changed_files(tmp_path, expected) == ["a.txt", "c.txt"]


def test_指紋を足すときは_新しいファイルだけが増え_前のファイルが変わっていれば止まる(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("model", encoding="utf-8")
    recorded = fingerprints(tmp_path)
    (tmp_path / "b.json").write_text("{}", encoding="utf-8")
    added = with_new_files(tmp_path, recorded)
    assert set(added) == {"a.txt", "b.json"} and added["a.txt"] == recorded["a.txt"]
    assert changed_files(tmp_path, added) == []
    (tmp_path / "a.txt").write_text("model2", encoding="utf-8")
    with pytest.raises(ValueError, match="前に固定したファイルが、指紋と違う"):
        with_new_files(tmp_path, added)
