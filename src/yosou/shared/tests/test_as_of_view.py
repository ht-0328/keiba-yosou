"""AsOfView（元DB を基準時刻に見えていた形で読む）のテスト。合成DB。値は架空。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from 共通 import db, keys
from 共通.as_of_view import BASIS, AsOfView
from 合成DB import synth

from ..repository import (
    AnnouncedGoingRepository,
    AnnouncedOddsRepository,
    AnnouncedWeightRepository,
    PlaceOddsRepository,
    ScratchRepository,
    TargetScope,
)

_WIN, _PLACE = "o1__単勝オッズ", "o1__複勝オッズ"
#: 比べる時刻。14:30（12:00 の断面と 14:00 の馬体重までが見える）と、14:57（14:55 の断面・14:40 の馬場・14:50 の取消まで見える）。
EARLY, LATE = datetime(2024, 4, 6, 14, 30), datetime(2024, 4, 6, 14, 57)


def _race_id(race_row: dict[str, str]) -> str:
    return "".join(race_row[name] for name in keys.RACE_KEY)


def _sample(late_win: int = 31, final_win: int = 20, finish: int = 4, final_place: tuple[int, int] = (12, 15)) -> synth.Sample:
    """2024-04-06 の2レース。1R は 10:00 発走（基準時刻には走り終わっている）、2R は 15:00 発走（まだ走っていない）。

    2R には、12:00 と 14:55 の締め切り前の断面・15:05 の確定の断面（データ区分 4）・月曜の確定の断面（データ区分 5）の単勝と複勝、
    14:00 の馬体重、9:00（良）と 14:40（重）の馬場、14:50 の 5番の出走取消を入れる。
    ``late_win``・``final_win``・``finish``・``final_place`` は、基準時刻（14:30）より後に届く値（14:55 の単勝・確定の単勝・1番人気の着順・確定の複勝）。
    """
    sample = synth.simple_race("20240406", "01", 発走時刻="1000")
    target = synth.simple_race("20240406", "02", fav_fin=finish, fav_odds=f"{final_win:04d}")
    race_row = target.ra[0]
    first_row = sample.ra[0]
    sample.extend(target)
    weight, weights = synth.weight_report(race_row, {1: ("480", "+", "002"), 2: ("470", "-", "004")}, announced="04061400")
    sample.weight.append(weight)
    sample.weights += weights
    sample.going += [synth.going_report(race_row, announced="04060900", turf="1", dirt="1"),
                     synth.going_report(race_row, announced="04061440", turf="3", dirt="3", change="3")]
    sample.scratches.append(synth.scratch_report(race_row, 5, announced="04061450"))
    sample.odds += [
        ("o1", synth.odds_header(race_row, "o1", stage="1", announced="04061200")),
        ("o1", synth.odds_header(race_row, "o1", stage="1", announced="04061455")),
        ("o1", synth.odds_header(race_row, "o1", stage="4", announced="04061505")),
        ("o1", synth.odds_header(race_row, "o1", stage="5")),
        ("o1", synth.odds_header(first_row, "o1", stage="5")),
        (_WIN, synth.odds_row(race_row, _WIN, "01", 25, announced="04061200")),
        (_WIN, synth.odds_row(race_row, _WIN, "02", 40, seq=2, announced="04061200")),
        (_WIN, synth.odds_row(race_row, _WIN, "01", late_win, announced="04061455")),
        (_WIN, synth.odds_row(race_row, _WIN, "01", final_win + 1, announced="04061505")),
        (_WIN, synth.odds_row(race_row, _WIN, "01", final_win)),
        (_WIN, synth.odds_row(first_row, _WIN, "01", 20)),
        (_PLACE, synth.range_odds_row(race_row, _PLACE, "01", 11, 13, announced="04061200")),
        (_PLACE, synth.range_odds_row(race_row, _PLACE, "01", 14, 19, announced="04061455")),
        (_PLACE, synth.range_odds_row(race_row, _PLACE, "01", *final_place, announced="04061505")),
        (_PLACE, synth.range_odds_row(race_row, _PLACE, "01", *final_place)),
        (_PLACE, synth.range_odds_row(first_row, _PLACE, "01", 12, 15)),
    ]
    return sample


@pytest.fixture(scope="module")
def as_of_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, str]:
    sample = _sample()
    path = synth.build_db(tmp_path_factory.mktemp("as-of") / "base.duckdb", sample)
    return path, _race_id(sample.ra[1]), _race_id(sample.ra[0])


def _inputs(con, race_id: str) -> dict[str, object]:
    """そのレースの入力の読み出し（単勝・複勝・馬体重・馬場・取消・出走の行・レースの行・払戻の数）。"""
    condition, values = keys.rid_condition(race_id)
    scope = TargetScope(f"(SELECT '{race_id}' AS race_id)")
    return {
        "単勝": AnnouncedOddsRepository(con).read(race_id).to_dict("records"),
        "複勝": PlaceOddsRepository(con).read(scope).to_dict("records"),
        "馬体重": AnnouncedWeightRepository(con).read(race_id).to_dict("records"),
        "馬場": AnnouncedGoingRepository(con).read(race_id),
        "取消": ScratchRepository(con).read(race_id),
        "出走の行": con.execute(f"SELECT * FROM se WHERE {condition} ORDER BY 馬番", values).fetchall(),
        "レースの行": con.execute(f"SELECT * FROM ra WHERE {condition}", values).fetchall(),
        "払戻": con.execute(f'SELECT count(*) FROM "hr__単勝払戻" WHERE {condition}', values).fetchone()[0],
    }


def test_まだ走っていないレースは_基準時刻までに発表された値だけが見える(as_of_db: tuple[Path, str, str]) -> None:
    path, race_id, _ = as_of_db
    with db.open_db(path) as con:
        view = AsOfView(con, EARLY).install()
        seen = _inputs(con, race_id)
        # 単勝と複勝は 12:00 の断面（14:55 の断面と確定の断面は見えない）
        assert seen["単勝"] == [{"horse_no": 1, "odds": 2.5}, {"horse_no": 2, "odds": 4.0}]
        assert [(row["horse_no"], row["place_odds_low"], row["place_odds_high"]) for row in seen["複勝"]] == [(1, 1.1, 1.3)]
        # 14:00 の馬体重は見え、14:40 の馬場（重）と 14:50 の取消はまだ見えない
        assert [row["horse_no"] for row in seen["馬体重"]] == [1, 2] and seen["馬場"] == "1" and seen["取消"] == []
        assert seen["払戻"] == 0
        assert AsOfView.current(con) == EARLY
        assert view.summary() == {"基準時刻": "2024-04-06T14:30", "時刻の決め方": BASIS, "まだ走っていないレース": 1,
                                  "レース前の版が無く結果の列を伏せたレース": 1}


def test_結果の入った出走の行とレースの行は_出馬表と同じ空の値に伏せる(as_of_db: tuple[Path, str, str]) -> None:
    path, race_id, _ = as_of_db
    condition, values = keys.rid_condition(race_id)
    columns = "データ区分, 確定着順, 単勝オッズ, 単勝人気順, 異常区分コード, 走破タイム, 馬体重, 騎手コード"
    with db.open_db(path) as con:
        AsOfView(con, datetime(2024, 4, 6, 8, 0)).install()                 # 馬体重（14:00）も馬場（9:00）も、まだ発表されていない
        rows = con.execute(f"SELECT {columns} FROM se WHERE {condition} ORDER BY 馬番", values).fetchall()
        assert len(rows) == 6 and {row[:7] for row in rows} == {("2", "00", "0000", "00", "0", "0000", "")}
        assert rows[0][7] == "00001"                       # レースの前から決まっている列（騎手）はそのまま
        race = con.execute(f"SELECT データ区分, 天候コード, 芝馬場状態コード, 後3ハロン, 発走時刻, 距離 FROM ra WHERE {condition}", values).fetchone()
        assert race == ("2", "0", "0", "000", "1500", "1600")


def test_馬体重と馬場状態は_発表のあとは出走の行とレースの行にも入る(as_of_db: tuple[Path, str, str]) -> None:
    # 実DB は、当日の発表のあと、出走の行に馬体重、レースの行に馬場状態が入る（時点を「当日」と見分ける材料）
    path, race_id, _ = as_of_db
    condition, values = keys.rid_condition(race_id)
    with db.open_db(path) as con:
        AsOfView(con, EARLY).install()                                      # 14:00 の馬体重と 9:00 の馬場（良）が見える
        assert con.execute(f"SELECT DISTINCT 馬体重, 確定着順 FROM se WHERE {condition}", values).fetchall() == [("480", "00")]
        assert con.execute(f"SELECT 芝馬場状態コード, ダート馬場状態コード FROM ra WHERE {condition}", values).fetchone() == ("1", "1")
        AsOfView(con, LATE).install()                                       # 14:40 の馬場（重）が見える
        assert con.execute(f"SELECT 芝馬場状態コード FROM ra WHERE {condition}", values).fetchone() == ("3",)
        AsOfView(con, datetime(2024, 4, 6, 13, 0)).install()                # 馬体重は、まだ発表されていない
        assert con.execute(f"SELECT DISTINCT 馬体重 FROM se WHERE {condition}", values).fetchall() == [("",)]


def test_速報の無い古いレースは_当日だけ_レースの行の馬場状態と_発走の60分前からの馬体重で代える(tmp_path: Path) -> None:
    sample = synth.simple_race("20240406", "02")                            # 馬体重も天候馬場状態も、速報の行が無い
    path = synth.build_db(tmp_path / "old.duckdb", sample)
    condition, values = keys.rid_condition(_race_id(sample.ra[0]))
    with db.open_db(path) as con:
        final_going = con.execute(f"SELECT 芝馬場状態コード FROM ra WHERE {condition}", values).fetchone()[0]
        AsOfView(con, datetime(2024, 4, 5, 18, 0)).install()                # 前の日: 馬場状態は未発表
        assert con.execute(f"SELECT 芝馬場状態コード FROM ra WHERE {condition}", values).fetchone() == ("0",)
        AsOfView(con, datetime(2024, 4, 6, 13, 59)).install()               # 当日: レースの行の馬場状態で代える。馬体重は 14:00 から
        assert con.execute(f"SELECT 芝馬場状態コード FROM ra WHERE {condition}", values).fetchone() == (final_going,)
        assert con.execute(f"SELECT DISTINCT 馬体重 FROM se WHERE {condition}", values).fetchall() == [("",)]
        AsOfView(con, datetime(2024, 4, 6, 14, 0)).install()
        assert con.execute(f"SELECT DISTINCT 馬体重 FROM se WHERE {condition}", values).fetchall() == [("480",)]


def test_走り終わったレースは_確定の値がそのまま見える(as_of_db: tuple[Path, str, str]) -> None:
    path, _, first_id = as_of_db
    condition, values = keys.rid_condition(first_id)
    with db.open_db(path) as con:
        plain = _inputs(con, first_id)
        AsOfView(con, EARLY).install()
        seen = _inputs(con, first_id)
        # 馬場の速報は開催日・競馬場ごとなので、14:40 の発表（重）は、走り終わったレースから見ても、まだ見えない
        assert (plain.pop("馬場"), seen.pop("馬場")) == ("3", "1")
        assert seen == plain and plain["払戻"] == 1
        assert con.execute(f"SELECT DISTINCT データ区分 FROM se WHERE {condition}", values).fetchall() == [("7",)]
        assert [(row["place_odds_low"], row["place_odds_high"]) for row in plain["複勝"]] == [(1.2, 1.5)]


def test_基準時刻を進めると_そのあいだに発表された値が見える(as_of_db: tuple[Path, str, str]) -> None:
    path, race_id, _ = as_of_db
    with db.open_db(path) as con:
        AsOfView(con, EARLY).install()
        AsOfView(con, LATE).install()                      # 入れ直すと、新しい基準時刻に替わる
        seen = _inputs(con, race_id)
        assert seen["単勝"] == [{"horse_no": 1, "odds": 3.1}] and seen["馬場"] == "3" and seen["取消"] == [5]
        assert [(row["place_odds_low"], row["place_odds_high"]) for row in seen["複勝"]] == [(1.4, 1.9)]
        assert AsOfView.current(con) == LATE


def test_外すと_元の表がそのまま見える(as_of_db: tuple[Path, str, str]) -> None:
    path, race_id, _ = as_of_db
    with db.open_db(path) as con:
        plain = _inputs(con, race_id)
        view = AsOfView(con, EARLY).install()
        assert _inputs(con, race_id) != plain
        view.remove()
        assert _inputs(con, race_id) == plain and AsOfView.current(con) is None
        # 外した後は確定の複勝（1.2〜1.5 倍）と着順が見える
        assert [(row["place_odds_low"], row["place_odds_high"]) for row in plain["複勝"]] == [(1.2, 1.5)] and plain["払戻"] == 1


def test_基準時刻より後に届いた値を大きく変えても_見える入力は変わらない(as_of_db: tuple[Path, str, str], tmp_path: Path) -> None:
    path, race_id, _ = as_of_db
    # 14:55 の単勝を 99.9 倍、確定の単勝を 1.1 倍、1番人気の着順を1着、確定の複勝を 9.0〜9.9 倍に変えた DB
    changed = synth.build_db(tmp_path / "changed.duckdb", _sample(late_win=999, final_win=11, finish=1, final_place=(90, 99)))
    with db.open_db(path) as con, db.open_db(changed) as other:
        assert _inputs(con, race_id) != _inputs(other, race_id)             # 基準時刻を入れなければ、後の値で入力が変わる
        AsOfView(con, EARLY).install()
        AsOfView(other, EARLY).install()
        assert _inputs(con, race_id) == _inputs(other, race_id)


def test_出馬表の版の行だけがあるレースは_その行をそのまま見せる(tmp_path: Path) -> None:
    # これから走るレース（出馬表。データ区分 2）だけが入っている DB
    card = synth.card_race("20240406", "03", stage="2")
    path = synth.build_db(tmp_path / "card.duckdb", card)
    condition, values = keys.rid_condition(_race_id(card.ra[0]))
    with db.open_db(path) as con:
        plain = con.execute(f"SELECT * FROM se WHERE {condition} ORDER BY 馬番", values).fetchall()
        view = AsOfView(con, EARLY).install()
        assert con.execute(f"SELECT * FROM se WHERE {condition} ORDER BY 馬番", values).fetchall() == plain and len(plain) == len(card.se)
        assert view.summary()["レース前の版が無く結果の列を伏せたレース"] == 0
        assert con.execute(f"SELECT DISTINCT データ区分 FROM ra WHERE {condition}", values).fetchall() == [("2",)]


def test_レースの表の無いDBでは止まる(tmp_path: Path) -> None:
    path = synth.build_db(tmp_path / "empty.duckdb", tables={"se": []})
    with db.open_db(path) as con, pytest.raises(LookupError, match="レースの表"):
        AsOfView(con, EARLY).install()


def _named_sample() -> synth.Sample:
    """2024-04-06 の 15:00 発走のレース。成績の行（馬番あり）と、枠順の出る前の出走馬名表の行（データ区分 1・馬番が未定）の両方が残っている。"""
    sample = synth.simple_race("20240406", "02")
    race_row = sample.ra[0]
    sample.se += [synth.runner(race_row, num, 0, 0, stage="1", 馬番="00", 枠番="0", 単勝オッズ="0000", 単勝人気順="00", 馬体重="")
                  for num in range(1, len(sample.se) + 1)]
    return sample


def test_枠順が見える時刻は_残っている出走馬名表の行を見せず_馬番のある行だけを見せる(tmp_path: Path) -> None:
    sample = _named_sample()
    path = synth.build_db(tmp_path / "named.duckdb", sample)
    condition, values = keys.rid_condition(_race_id(sample.ra[0]))
    with db.open_db(path) as con:
        assert con.execute(f"SELECT count(*) FROM se WHERE {condition}", values).fetchone()[0] == 12
        view = AsOfView(con, EARLY).install()
        rows = con.execute(f"SELECT 馬番, データ区分, 確定着順 FROM se WHERE {condition} ORDER BY 馬番", values).fetchall()
        assert rows == [(f"{num:02d}", "2", "00") for num in range(1, 7)]
        assert view.summary()["レース前の版が無く結果の列を伏せたレース"] == 1


def test_枠順の出る前の時刻は_出走馬名表の行だけを見せる(tmp_path: Path) -> None:
    sample = _named_sample()
    path = synth.build_db(tmp_path / "named.duckdb", sample)
    condition, values = keys.rid_condition(_race_id(sample.ra[0]))
    with db.open_db(path) as con:
        # 開催日の前日の 12:00 から枠順が見える。その1分前は、まだ出走馬名表
        view = AsOfView(con, datetime(2024, 4, 5, 11, 59)).install()
        rows = con.execute(f"SELECT DISTINCT 馬番, データ区分 FROM se WHERE {condition}", values).fetchall()
        assert rows == [("00", "1")] and view.summary()["レース前の版が無く結果の列を伏せたレース"] == 0
        AsOfView(con, datetime(2024, 4, 5, 12, 0)).install()
        assert con.execute(f"SELECT count(*), count(*) FILTER (WHERE 馬番 = '00') FROM se WHERE {condition}", values).fetchone() == (6, 0)


def test_枠順の出る前の時刻で_出走馬名表の行が残っていなければ_馬番と枠番を未定にして見せる(as_of_db: tuple[Path, str, str]) -> None:
    path, race_id, _ = as_of_db
    condition, values = keys.rid_condition(race_id)
    with db.open_db(path) as con:
        view = AsOfView(con, datetime(2024, 4, 4, 18, 0)).install()
        rows = con.execute(f"SELECT 馬番, 枠番, データ区分, 確定着順, 単勝オッズ FROM se WHERE {condition}", values).fetchall()
        assert len(rows) == 6 and set(rows) == {("00", "0", "2", "00", "0000")}
        assert view.summary()["レース前の版が無く結果の列を伏せたレース"] == 2      # その日の2レースとも、まだ走っていない


def _untimed_sample() -> synth.Sample:
    """15:00 発走のレース。馬体重の速報と、その日の初めの馬場（良）の行には、発表時刻が入っていない（実DB の形）。10:30 に馬場が重に変わる。"""
    sample = synth.simple_race("20240406", "02")
    race_row = sample.ra[0]
    weight, weights = synth.weight_report(race_row, {1: ("480", "+", "002")}, announced="00000000")
    sample.weight.append(weight)
    sample.weights += weights
    sample.going += [synth.going_report(race_row, announced="00000000", turf="1", dirt="1"),
                     synth.going_report(race_row, announced="04061030", turf="3", dirt="3", change="3")]
    return sample


def test_発表時刻の入っていない馬体重は_発走の60分前から見える(tmp_path: Path) -> None:
    sample = _untimed_sample()
    path = synth.build_db(tmp_path / "untimed.duckdb", sample)
    race_id = _race_id(sample.ra[0])
    with db.open_db(path) as con:
        AsOfView(con, datetime(2024, 4, 6, 13, 59)).install()
        assert AnnouncedWeightRepository(con).read(race_id).empty
        AsOfView(con, datetime(2024, 4, 6, 14, 0)).install()
        assert [row["horse_no"] for row in AnnouncedWeightRepository(con).read(race_id).to_dict("records")] == [1]


def test_発表時刻の入っていない馬場の行は_その開催日の朝から見える(tmp_path: Path) -> None:
    sample = _untimed_sample()
    path = synth.build_db(tmp_path / "untimed.duckdb", sample)
    race_id = _race_id(sample.ra[0])
    with db.open_db(path) as con:
        AsOfView(con, datetime(2024, 4, 5, 18, 0)).install()
        assert AnnouncedGoingRepository(con).read(race_id) is None                # 前の日には、まだ見えない
        AsOfView(con, datetime(2024, 4, 6, 9, 0)).install()
        assert AnnouncedGoingRepository(con).read(race_id) == "1"                 # 朝は、初めの状態（良）
        AsOfView(con, datetime(2024, 4, 6, 10, 30)).install()
        assert AnnouncedGoingRepository(con).read(race_id) == "3"                 # 10:30 の発表（重）から


def test_天候だけが変わった速報の行のあとも_レースの行の馬場状態は_その前の発表の値のまま(tmp_path: Path) -> None:
    # 実DB の天候の変更の行（変更識別 2）は、馬場状態の列が未発表の値（0）。いちばん新しい行をそのまま使うと、馬場状態が未発表に戻ってしまう
    sample = _untimed_sample()
    race_row = sample.ra[0]
    sample.going.append({**synth.going_report(race_row, announced="04061100", turf="0", dirt="0", change="2"), "天候状態": "2"})
    path = synth.build_db(tmp_path / "weather.duckdb", sample)
    condition, values = keys.rid_condition(_race_id(race_row))
    with db.open_db(path) as con:
        AsOfView(con, datetime(2024, 4, 6, 11, 30)).install()
        seen = con.execute(f"SELECT 天候コード, 芝馬場状態コード, ダート馬場状態コード FROM ra WHERE {condition}", values).fetchone()
        assert seen == ("2", "3", "3")                                            # 天候は 11:00 の発表、馬場は 10:30 の発表（重）
