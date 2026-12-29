"""本番（発走前の通知）のための土台（analysis/live/ の共通の部品）を確かめる（合成データだけ）。"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "live"):
    sys.path.insert(0, str(folder))

import arrival  # noqa: E402
import live_odds  # noqa: E402
import live_places  # noqa: E402
import prepare  # noqa: E402
import results  # noqa: E402
import place_odds  # noqa: E402
import today  # noqa: E402
from live_race import LiveRace  # noqa: E402

RACE, OTHER = "2026122944140401", "2026122944140402"
POST = 10 * 60 + 50          # 10:50 発走


def record(kind: str, stamp: str, mark: bytes = b"") -> bytes:
    """時系列の断面のまね（種別 O1・データ区分・開催日・発表の月日時分だけを入れたもの）。"""
    body = bytearray(b" " * 40)
    body[0:2], body[2:3], body[11:19], body[27:35] = b"O1", kind.encode(), b"20261229", stamp.encode()
    return bytes(body) + mark


def test_届いている発表は_いちばん新しい発売中の発表() -> None:
    found = arrival.latest(RACE, POST, [record("1", "12291020"), record("1", "12291030", b"a"), record("1", "12291030", b"b"), record("4", "12291055")])
    assert (found.at, found.minutes_before, found.raw[-1:]) == (10 * 60 + 30, 20, b"b")          # 確定の発表は見ない。同じ分なら、あとに届いた方
    assert len(found.records) == 3


def test_前日発売の締めの断面は_開催日の日付と前の晩の時刻で入っているので_いちばん新しい発表にしない() -> None:
    records = [record("1", "12292051", b"z"), record("1", "12291020"), record("1", "12291030", b"a")]          # 先頭が、前の晩 20:51 の締めの断面
    found = arrival.latest(RACE, POST, records)
    assert (found.at, found.minutes_before, found.raw[-1:]) == (10 * 60 + 30, 20, b"a")
    assert len(found.records) == 2                                                                # オッズの動きを見る断面にも入れない
    assert arrival.latest(RACE, POST, [record("1", "12292051")]) is None                          # それしか無ければ、届いた発表は無い


def test_複勝オッズの低い方は_届いていた発表の断面から読む() -> None:
    body = bytearray(b" " * 962)
    for index, (number, low, high) in enumerate(((1, 11, 14), (2, 0, 0), (3, 125, 310))):          # 2番はオッズなし（取消など）
        body[267 + index * 12:267 + index * 12 + 10] = f"{number:02d}{low:04d}{high:04d}".encode()
    assert place_odds.lows(bytes(body)) == {1: 1.1, 3: 12.5}
    assert place_odds.lows(None) == {}


def test_過去のレースで確かめるときは_その時刻までの発表だけ() -> None:
    records = [record("1", "12291020"), record("1", "12291030"), record("1", "12291040")]
    assert arrival.latest(RACE, POST, records, until=POST - 14).at == 10 * 60 + 30
    assert arrival.latest(RACE, POST, records, until=10 * 60) is None                            # その時刻までに発表が無ければ、無い
    assert arrival.latest(RACE, POST, [record("4", "12291055")]) is None                         # 発売中の発表が無ければ、無い


def test_元ファイルの名前は_開催日と競馬場とレース番号(tmp_path: Path) -> None:
    assert arrival.key_of(RACE) == "202612294401"
    assert arrival.file_of(RACE, tmp_path) == tmp_path / "2026" / "0B41202612294401.rtd"
    assert arrival.read(RACE, POST, folder=tmp_path) is None                                      # 元ファイルが無ければ、無い


def test_断面の差し替えは_判断するレースだけ(monkeypatch: pytest.MonkeyPatch) -> None:
    old = pd.DataFrame({"race_id": [OTHER, RACE], "which": ["K14", "K14"], "minutes_before": [15, 16], "raw": [b"other", b"stale"]})
    monkeypatch.setattr(live_odds.odds, "races", lambda target, period: pd.DataFrame({"race_id": [RACE, OTHER]}))
    found = arrival.latest(RACE, POST, [record("1", "12291015", b"x"), record("1", "12291029", b"y")])
    reader = live_odds.LiveOdds(lambda spec, target, period, which: old.assign(which=which), RACE, found, model=14, buy=10)
    table = reader("0B41", "南関東", "最後", "K14").set_index("race_id")
    assert table.loc[OTHER, "raw"] == b"other"                                                    # ほかのレースは、元のまま
    assert (table.loc[RACE, "minutes_before"], table.loc[RACE, "raw"][-1:]) == (21 + 4, b"y")     # 古さは、買う時刻（10 分前）から数える
    earlier = reader("0B41", "南関東", "最後", "K30").set_index("race_id")
    assert (earlier.loc[RACE, "minutes_before"], earlier.loc[RACE, "raw"][-1:]) == (35, b"x")     # ほかの分は、その時刻までの発表
    assert list(reader("0B41", "南関東", "最後", "final")["race_id"]) == [OTHER]                    # 確定の断面は足さない（古い行も除く）
    assert list(reader("0B42", "南関東", "最後", "K14")["race_id"]) == [OTHER]                      # 馬連の時系列は使わない


def test_届いた発表が無ければ_断面は無いまま(monkeypatch: pytest.MonkeyPatch) -> None:
    old = pd.DataFrame({"race_id": [RACE], "which": ["K14"], "minutes_before": [16], "raw": [b"stale"]})
    monkeypatch.setattr(live_odds.odds, "races", lambda target, period: pd.DataFrame({"race_id": [RACE]}))
    assert live_odds.LiveOdds(lambda *names: old, RACE, None)("0B41", "南関東", "最後", "K14").empty


def test_その日の行だけを入れ替える() -> None:
    old = pd.DataFrame({"race_id": ["2026122844140301", RACE], "name": ["前の日", "古い行"]})
    new = pd.DataFrame({"name": ["新しい行", "足した行"], "race_id": [RACE, OTHER], "extra": [1, 2]})
    table = today.merged(old, new, "2026-12-29")
    assert list(table.columns) == ["race_id", "name"]
    assert dict(zip(table["race_id"], table["name"])) == {"2026122844140301": "前の日", RACE: "新しい行", OTHER: "足した行"}
    assert "\"開催月日\" = '1229'" in today.only_day("2026-12-29")


def test_本番の環境変数() -> None:
    env = live_places.environment("2026-12-30")
    assert (env["LOCAL4_LIVE"], env["LOCAL4_PARALLEL"]) == ("1", "2026-12-30")
    assert live_places.next_day("2026-12-31") == "2027-01-01"
    assert set(live_places.MODULES) == {"交流重賞", "高知ファイナル", "ばんえい", "南関東"}
    assert LiveRace(RACE, "2026-12-29", "南関東", POST, None).stamp == "20261229"


def test_朝の準備は_済んだ段を覚えて_時間の足りない段を始めない(tmp_path: Path) -> None:
    marker = tmp_path / prepare.MARKER
    assert prepare.read_marker(marker, "2026-12-29") == []
    prepare.write_marker(marker, "2026-12-29", ["p03_extract", "facts"])
    assert prepare.read_marker(marker, "2026-12-29") == ["p03_extract", "facts"]
    assert prepare.read_marker(marker, "2026-12-30") == []                                        # 次の日は、やり直す
    now = datetime(2026, 12, 29, 10, 0)
    assert prepare.in_time(300, None, now) and prepare.in_time(300, datetime(2026, 12, 29, 10, 5), now)
    assert not prepare.in_time(301, datetime(2026, 12, 29, 10, 5), now)
    assert all(path.exists() for _, path, _ in prepare.STEPS)
    assert prepare.words_of("warm ばんえい", "2026-12-29") == ["ばんえい", "2026-12-29"] and prepare.words_of("facts", "2026-12-29") == [] and prepare.words_of(prepare.YEAR_MODELS, "2027-01-01") == ["--learn", "2027"]


def test_成績は_通知の文までできた4対象の判断だけを読む(tmp_path: Path) -> None:
    rows = {"a": {"対象": "南関東", "文": "文"}, "b": {"対象": "対象外"}, "c": {"対象": "ばんえい", "失敗": "ValueError"}, "d": {"対象": "ばんえい", "文": "文", "確かめ（過去のレース）": True}}
    for name, body in rows.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "e.json").write_text("{書きかけ", encoding="utf-8")
    assert [one["対象"] for one in results.read_records(tmp_path, ("南関東", "ばんえい"))] == ["南関東"]


def test_成績の行() -> None:
    table = pd.DataFrame({"点数": [3, 0, 2], "購入額": [300.0, 0.0, 100.0], "返還額": [0.0, 0.0, 100.0], "払戻額": [1040.0, 0.0, 0.0], "的中": [1, 0, 0]})
    assert results.line("その日", table) == "その日: 3レース（買った 2・見送り 1）・5点 400円 → 払戻 1,040円・回収率 260%・的中 1レース・返還 100円"
    assert results.percent(0.0, 0.0) == "－"
