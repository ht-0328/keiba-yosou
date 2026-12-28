"""発走前のオッズの記録（0B30）を読む部品と、答え合わせの道具を、手で作ったレコードで確かめる。本物の記録は使わない。"""

from __future__ import annotations

import gzip
import os
import struct
import sys
import zlib
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "pools"))

import pool_paths  # noqa: E402,F401
import base  # noqa: E402
import c18_record_coverage as coverage  # noqa: E402
import c19_live_vs_estimate as estimate  # noqa: E402
import c20_ledger_odds as ledger_odds  # noqa: E402
import c21_live_in_estimate as together  # noqa: E402
import c22_chosen_frames as chosen_frames  # noqa: E402
import raw_odds  # noqa: E402
from pool_card import RaceCards  # noqa: E402
from pool_copy import CopyOdds  # noqa: E402
from pool_final import FinalOdds  # noqa: E402
from pool_layout import LAYOUTS, NO_VOTE, SCRATCHED, SOLD  # noqa: E402
from pool_record import RecordFile  # noqa: E402
from pool_shelf import RecordShelf  # noqa: E402

DAY, RACE = "20261228", "2026122844140301"
POST = 15 * 60 + 25


def record(ticket: str, rows: dict[int, tuple[str, str, str]], at: str = "12281508", kind: str = "1", race: str = RACE, base_record: bytes | None = None) -> bytes:
    """その券種のレコード。``rows`` は 何番目の組か → （組番, オッズの文字, 人気順の文字）。"""
    layout = LAYOUTS[ticket]
    flags = b"0" * (4 if layout.spec == "O1" else 1)
    out = bytearray(base_record or (f"{layout.spec}{kind}{DAY}{race}{at}0909".encode("ascii") + flags).ljust(layout.length - 2) + b"\r\n")
    out[layout.flag] = ord("7")
    for index, (legs, odds, rank) in rows.items():
        text = legs + odds + rank
        assert len(text) == layout.size
        first = layout.start + index * layout.size
        out[first:first + layout.size] = text.encode("ascii")
    assert len(out) == layout.length
    return bytes(out)


def write(folder: Path, clock: str, records: list[bytes], spec: str = "0B30", key: str = RACE) -> Path:
    path = folder / DAY / f"{spec}-{key}-{clock}.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(b"".join(records), mtime=0))
    return path


def write_rtd(path: Path, records: list[bytes], taken: datetime) -> None:
    """NV-Link が手元に残す形（zip の中身だけが並び、末尾の目次は読めない）。"""
    data = b""
    for body in records:
        packer = zlib.compressobj(wbits=-15)
        packed = packer.compress(body) + packer.flush()
        data += b"PK\x03\x04" + struct.pack("<HHHHHIIIHH", 20, 0, 8, 0, 0, 0, len(packed), len(body), 1, 0) + b"a" + packed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data + b"rest")
    os.utime(path, (taken.timestamp(), taken.timestamp()))


def win_record(at: str, odds: str = "0021", kind: str = "1") -> bytes:
    return record("単勝", {0: ("01", odds, "01"), 1: ("02", "0055", "02")}, at, kind)


def shelf_of(tmp_path: Path) -> RecordShelf:
    return RecordShelf(tmp_path, tmp_path / "写し", tmp_path / "置き場")


@pytest.mark.parametrize("ticket", base.TICKETS)
def test_組の並びの終わりは_レコードの長さとつじつまが合う(ticket: str):
    layout = LAYOUTS[ticket]
    end = layout.start + layout.count * layout.size
    following = min([other.start for other in LAYOUTS.values() if other.spec == layout.spec and other.start > layout.start] + [other.total for other in LAYOUTS.values() if other.spec == layout.spec])
    assert end == following
    assert max(other.total for other in LAYOUTS.values() if other.spec == layout.spec) + 11 + 2 == layout.length


@pytest.mark.parametrize(("ticket", "legs", "odds", "rank", "wanted"), [
    ("単勝", "07", "0123", "03", (7, 0, 0, 12.3, 12.3)),
    ("複勝", "07", "00110023", "03", (7, 0, 0, 1.1, 2.3)),
    ("枠連", "38", "01234", "05", (3, 8, 0, 123.4, 123.4)),
    ("枠単", "83", "021897", "44", (8, 3, 0, 2189.7, 2189.7)),
    ("馬連", "0312", "000456", "017", (3, 12, 0, 45.6, 45.6)),
    ("馬単", "1203", "000456", "017", (12, 3, 0, 45.6, 45.6)),
    ("ワイド", "0312", "0012300234", "017", (3, 12, 0, 12.3, 23.4)),
    ("3連複", "031214", "001234", "117", (3, 12, 14, 123.4, 123.4)),
    ("3連単", "140312", "0123456", "1234", (14, 3, 12, 12345.6, 12345.6)),
])
def test_券種ごとの桁の位置(ticket: str, legs: str, odds: str, rank: str, wanted: tuple):
    last = LAYOUTS[ticket].count - 1
    table = LAYOUTS[ticket].table([record(ticket, {0: (legs, odds, rank), last: (legs, odds, rank)})])
    assert len(table) == 2 and set(table["state"]) == {SOLD} and set(table["rank"]) == {int(rank)}
    for row in table.itertuples():
        assert (row.a, row.b, row.c, pytest.approx(row.odds), pytest.approx(row.odds_high)) == wanted


def test_オッズの無い組は_無投票と取消に分け_無い組は返さない():
    table = LAYOUTS["3連単"].table([record("3連単", {0: ("010203", "0000000", "0504"), 1: ("010204", "-------", "----"), 2: ("010205", "*******", "****"), 3: ("010206", "9999999", "0400")})])
    assert table["state"].tolist() == [NO_VOTE, SCRATCHED, SCRATCHED, SOLD]
    assert table["odds"].isna().tolist() == [True, True, True, False] and table["odds"].iloc[3] == pytest.approx(999999.9)


def test_単複枠と馬連は_前からある読み取りと同じ値になる():
    o1 = record("単勝", {4: ("05", "0087", "04")})
    o1 = record("複勝", {4: ("05", "00150029", "03")}, base_record=o1)
    o1 = record("枠連", {10: ("24", "00456", "07")}, base_record=o1)
    old = raw_odds.parse_o1(pd.Series([o1]))
    win, place, bracket = (LAYOUTS[name].table([o1]).iloc[0] for name in ("単勝", "複勝", "枠連"))
    assert (old["win"][0, 4], old["place_low"][0, 4], old["place_high"][0, 4], old["bracket"][0, 1, 3]) == (win.odds, place.odds, place.odds_high, bracket.odds)
    o2 = record("馬連", {20: ("0207", "000333", "009")})
    assert raw_odds.parse_o2(pd.Series([o2]))["quinella"][0, 1, 6] == LAYOUTS["馬連"].table([o2])["odds"].iloc[0]


def test_K分前の選び方は_共通の部品と同じ(tmp_path: Path):
    records = [win_record("12281453", "0030"), win_record("12281508", "0021"), win_record("12281511", "0019"), win_record("12281514", "0018"), win_record("12281528", "0017", "3"), win_record("12281801", "0016", "4")]
    for clock, one in zip(("150000", "151500", "151800", "152200", "153500", "210000"), records):
        write(tmp_path, clock, [one])
    shelf = shelf_of(tmp_path)
    for minutes in (30, 17, 14, 12, 11, 10, 1):
        chosen = raw_odds.choose(records, POST, (minutes,)).get(f"K{minutes}")
        assert shelf.seen(RACE, POST, (minutes,))[minutes].slip("単勝").record == chosen[1]
    assert shelf.seen(RACE, POST, (40,)) == {}
    assert shelf.confirmed(RACE).slip("単勝").record == records[-1]


def test_同じ発表分は1つにまとめ_取った時刻は最初のもの(tmp_path: Path):
    write(tmp_path, "151646", [win_record("12281508")])
    write_rtd(tmp_path / "写し" / f"0B30{RACE}.rtd", [win_record("12281508")], datetime(2026, 12, 28, 15, 15, 20))
    slips = shelf_of(tmp_path).slips(RACE)
    assert len(slips) == 1 and slips[0].path.suffix == ".rtd" and slips[0].taken_minute() == pytest.approx(15 * 60 + 15 + 20 / 60)


def test_1回の取得の中で発表時刻がずれていても_種別ごとに選ぶ(tmp_path: Path):
    write(tmp_path, "150500", [win_record("12281455"), record("枠単", {0: ("12", "000100", "01")}, "12281455")])
    write(tmp_path, "151600", [win_record("12281511"), record("枠単", {0: ("12", "000222", "01")}, "12281512")])
    seen = shelf_of(tmp_path).seen(RACE, POST, (14, 13))
    assert (POST - seen[14].slip("単勝").at, POST - seen[14].slip("枠単").at) == (14, 30)
    assert seen[14].table("枠単")["odds"].tolist() == [10.0] and seen[13].table("枠単")["odds"].tolist() == [22.2]


def test_取った時刻より先の発表は_前の日の分として1日戻す(tmp_path: Path):
    write(tmp_path, "083603", [win_record("12281252")])
    slip = shelf_of(tmp_path).slips(RACE)[0]
    assert slip.at == 12 * 60 + 52 - 1440
    assert shelf_of(tmp_path).seen(RACE, POST, (14,))[14].slip("単勝").at < 0          # 当日の昼の断面とは数えない


def test_時系列の確定から_単複枠と馬連を補う(tmp_path: Path):
    write(tmp_path, "151600", [win_record("12281508")])
    assert shelf_of(tmp_path).confirmed(RACE) is None
    write(tmp_path, "211000", [win_record("12281508"), win_record("12281801", "0016", "4")], "0B41", RACE[:10] + RACE[14:])
    assert shelf_of(tmp_path).confirmed(RACE).table("単勝")["odds"].tolist() == [1.6, 5.5]


def test_出馬表から_最後の発走時刻と枠番を読む(tmp_path: Path):
    def card(post: str) -> list[bytes]:
        race = bytearray(f"RA7{DAY}{RACE}".encode().ljust(1270) + b"\r\n")
        race[873:877] = post.encode()
        horses = [f"SE7{DAY}{RACE}{frame}{number:02d}".encode().ljust(553) + b"\r\n" for number, frame in ((1, 1), (2, 2), (3, 2))]
        return [bytes(race), *horses]

    write(tmp_path, "133000", card("1525"), "0B15", DAY)
    write(tmp_path, "143000", card("1530"), "0B15", DAY)
    cards = RaceCards(shelf_of(tmp_path), ())
    assert cards.races(DAY) == {RACE: 15 * 60 + 30} and cards.frames(RACE) == {1: 1, 2: 2, 3: 2}
    assert RaceCards(shelf_of(tmp_path / "空"), ()).races(DAY) == {}


def database(path: Path, table: str, source: str, column: str, rows: list[tuple[str, str, str, str]]) -> Path:
    """元DB の写しの形の、小さな DB（rows は レース・発表・番号・10 倍のオッズ）。"""
    keys = ("開催年", "開催月日", "競馬場コード", "開催回[第N回]", "開催日目[N日目]", "レース番号")
    with duckdb.connect(str(path)) as con:
        con.execute(f'CREATE TABLE "{table}" ({", ".join(f"""\"{name}\" VARCHAR""" for name in (*keys, "発表月日時分", source, column))})')
        for race, announced, combo, odds in rows:
            con.execute(f'INSERT INTO "{table}" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', [race[:4], race[4:8], race[8:10], race[10:12], race[12:14], race[14:16], announced, combo, odds])
    return path


def test_元DBの写しからは_確定の行だけを返す(tmp_path: Path):
    other = RACE[:-2] + "02"
    path = database(tmp_path / "copy.duckdb", "oa__枠単オッズ", "組番", "オッズ", [(RACE, "00000000", "21", "000200"), (RACE, "12281508", "21", "000350"), (RACE, "00000000", "12", "000000"), (other, "12281543", "21", "000400")])
    table = CopyOdds(path).table("枠単", {RACE, other})
    assert table.to_dict("records") == [{"race_id": RACE, "a": 2, "b": 1, "c": 0, "odds": 20.0}]          # 発売中の断面だけのレースと、票の無い組は入らない
    assert CopyOdds(path).table("枠単", set()).empty
    with pytest.raises(SystemExit, match="並行記録"):
        CopyOdds(tmp_path / "無い.duckdb").table("枠単", {RACE})


def test_写しにまだ無いレースの確定は_記録から補う(tmp_path: Path):
    other = RACE[:-2] + "02"
    path = database(tmp_path / "copy.duckdb", "o1__単勝オッズ", "馬番", "オッズ", [(other, "00000000", "03", "0070")])
    write(tmp_path, "160500", [win_record("12281600", "0021", "4")])
    table = FinalOdds(shelf_of(tmp_path), CopyOdds(path)).table("単勝", {RACE, other, RACE[:-2] + "03"})
    assert set(table["race_id"]) == {RACE, other} and table.loc[table["race_id"] == other, "odds"].tolist() == [7.0] and 2.1 in table.loc[table["race_id"] == RACE, "odds"].tolist()


def test_取れ具合は_古さと取り逃がしと手元にあった時刻を数える(tmp_path: Path):
    write(tmp_path, "150505", [win_record("12281453")])
    write(tmp_path, "151646", [win_record("12281508"), record("枠単", {0: ("12", "000100", "01")})])
    rows = coverage.race_rows(RACE, POST, shelf_of(tmp_path).slips(RACE), [14 * 60 + 53, 15 * 60 + 8, 15 * 60 + 11, 15 * 60 + 14])
    main, late = rows
    assert (main["分前"], main["古さ（分）"], main["取り逃がし（分）"], main["手元にあった時刻（発走の何分前）"], main["枠単"], main["有無"]) == (14, 3, 3, 8.2, True, "あり")
    assert (late["分前"], late["古さ（分）"], late["取り逃がし（分）"]) == (12, 5, 3)
    assert [row["有無"] for row in coverage.race_rows(RACE, POST, [], [])] == ["なし", "なし"]


def test_届くまでの時間は_届いた最短と_まだ届いていない最長で挟む(tmp_path: Path):
    write(tmp_path, "150500", [win_record("12281453")])
    write(tmp_path, "151600", [win_record("12281508")])
    row = coverage.day_row(DAY, {RACE: POST}, {RACE: shelf_of(tmp_path).slips(RACE)}, {RACE: [893, 903, 908, 914]})
    assert row["届いた中でいちばん早い（分）"] == 8.0 and row["まだ届いていない中でいちばん遅い（分）"] == 1.0 and row["発表の間隔のまん中（分）"] == 6.0


def test_見積もりと実際と確定を_組ごとに並べる(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def expected(horses, bracket, frames, target, minutes, date, quinella, sold):
        return pd.DataFrame({"ticket": "枠単", "a": [1, 2], "b": [2, 1], "c": 0, "odds_hat": [12.0, 24.0], "payout_hat": [11.0, 22.0]})

    monkeypatch.setattr(estimate.pool_payout, "expected_payout", expected)
    write(tmp_path, "151646", [win_record("12281508"), record("枠単", {0: ("12", "000100", "01"), 1: ("21", "000200", "02")})])
    board = shelf_of(tmp_path).seen(RACE, POST, (14,))[14]
    table = estimate.race_table(board, {1: 1, 2: 2}, base.SOUTH, 14, "2026-12-28")
    exacta = table[table["ticket"] == "枠単"]
    assert exacta["live"].tolist() == [10.0, 20.0] and exacta["hat"].tolist() == [12.0, 24.0] and set(table["ticket"]) == {"単勝", "枠単"}
    whole = exacta.assign(race_id=RACE, date="2026-12-28", target=base.SOUTH, minutes=14, ahead=17, final=[11.0, 20.0], paid=[11.0, 0.0])
    row = estimate.combos(whole, ["target", "ticket"]).iloc[0]
    assert row["組"] == 2 and row["実際のほうが近い組"] == 0.5 and row["見積もり: まん中の比"] == pytest.approx(np.exp((np.log(11 / 12) + np.log(20 / 24)) / 2))
    hit = estimate.winners(whole, ["target", "ticket"]).iloc[0]
    assert hit["当たった組"] == 1 and hit["払戻÷実際の発走前"] == pytest.approx(1.1) and hit["払戻÷払戻の見込み"] == pytest.approx(1.0)


def ledger(tmp_path: Path) -> Path:
    path = tmp_path / "台帳.csv"
    front = {"記録した時刻": "2026-12-28 22:00:00", "版": "x", "方式": "決めた方式", "対象": base.SOUTH, "分前": 14, "race_id": RACE, "開催日": "2026-12-28", "種類": "通常", "推奨度": "B"}
    bets = [("単勝", 2, 0, 0, 100), ("枠単", 2, 1, 0, 100), ("馬連", 2, 1, 0, 100), ("単勝", 9, 0, 0, 100), ("ワイド", 1, 2, 0, 100)]
    rows = [front | dict(zip(["券種", "a", "b", "c", "金額"], bet)) | {"印": "", "理由": ""} for bet in bets]
    rows.append(front | {"race_id": "2026122844140302", "種類": "見送り", "券種": "", "a": 0, "b": 0, "c": 0, "金額": 0, "印": "", "理由": "見送り"})
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_台帳の買い目に実際のオッズを付け_台帳は変えない(tmp_path: Path):
    path = ledger(tmp_path)
    before = path.read_bytes()
    write(tmp_path, "151646", [win_record("12281508"), record("枠単", {1: ("21", "000200", "02")}), record("馬連", {0: ("0102", "000123", "001")})])
    write(tmp_path, "133000", [bytes(bytearray(f"RA7{DAY}{RACE}".encode().ljust(873) + b"1525").ljust(1270) + b"\r\n")], "0B15", DAY)
    shelf = shelf_of(tmp_path)
    bets = ledger_odds.read_ledger(path)
    table = ledger_odds.attach(bets, shelf, RaceCards(shelf, ()))
    assert len(bets) == 5 and path.read_bytes() == before          # 見送りの行は入らない
    assert table["状態"].tolist() == [SOLD, SOLD, SOLD, ledger_odds.NO_COMBO, ledger_odds.NONE]
    assert table["実際のオッズ"].tolist()[:3] == [5.5, 20.0, 12.3]          # 馬連 2-1 は 1-2 として引く。枠単 2→1 は入れかえない
    assert table["発表（発走の何分前）"].tolist()[:3] == [17, 17, 17]


def test_記録が無くなっても_前に付けたオッズを残す(tmp_path: Path):
    bets = ledger_odds.read_ledger(ledger(tmp_path)).iloc[:2]
    out = tmp_path / "前の回.csv"
    found = {"状態": [SOLD, ledger_odds.NONE], "実際のオッズ": [5.5, np.nan], "上限": [5.5, np.nan], "発表（発走の何分前）": [17, np.nan], "手元にあった時刻（発走の何分前）": [8.2, np.nan], "ファイル": ["f.gz", np.nan]}
    bets.assign(**found, 確定オッズ=np.nan).to_csv(out, index=False, encoding="utf-8-sig")
    lost = bets.assign(**{name: ledger_odds.NONE if name == "状態" else np.nan for name in ledger_odds.ADDED})
    kept = ledger_odds.keep_old(lost, out)
    assert kept["状態"].tolist() == [SOLD, ledger_odds.NONE] and kept["実際のオッズ"].iloc[0] == 5.5
    assert ledger_odds.keep_old(lost, tmp_path / "無い.csv").equals(lost)


def test_台帳の買い目に_ためた見積もりを付ける(tmp_path: Path):
    bets = ledger_odds.read_ledger(ledger(tmp_path))
    kept = pd.DataFrame({"race_id": RACE, "minutes": [14, 14, 12], "ticket": ["馬連", "枠単", "馬連"], "a": [1, 1, 1], "b": [2, 2, 2], "c": 0, "hat": [12.5, 30.0, 99.0], "payout_hat": [11.0, 28.0, 90.0], "live": 1.0})
    kept.astype({"a": "int8", "b": "int8", "c": "int8"}).to_parquet(tmp_path / f"{DAY}.parquet", index=False)
    table = ledger_odds.with_estimate(bets, tmp_path)
    guess = table["見積もり（確定オッズ）"]
    assert guess[table["券種"] == "馬連"].tolist() == [12.5] and guess[table["券種"] != "馬連"].isna().all()          # 枠単 2→1 に 1→2 の値は付けない。12 分前の値も付けない
    assert table["払戻の見込み"].dropna().tolist() == [11.0] and len(table) == len(bets)
    assert ledger_odds.with_estimate(bets, tmp_path / "無い").loc[:, list(ledger_odds.GUESS.values())].isna().all(axis=None)


def test_台帳のまとめは_実際と見積もりと確定の比を数える(tmp_path: Path):
    bets = ledger_odds.read_ledger(ledger(tmp_path)).iloc[:2]
    table = bets.assign(**{"状態": [SOLD, ledger_odds.NONE], "実際のオッズ": [10.0, np.nan], "発表（発走の何分前）": [17, np.nan], "見積もり（確定オッズ）": [12.0, 20.0], "確定オッズ": [9.0, 25.0]})
    row = ledger_odds.summary(table).set_index("券種")
    assert row.loc["単勝", "見積もり÷実際"] == pytest.approx(1.2) and row.loc["単勝", "確定÷実際"] == pytest.approx(0.9) and row.loc["単勝", "確定÷見積もり"] == pytest.approx(0.75)
    assert row.loc["枠単", ["点", "オッズあり"]].tolist() == [1, 0] and np.isnan(row.loc["枠単", "確定÷実際"]) and row.loc["枠単", "確定÷見積もり"] == pytest.approx(1.25)


def test_日を渡さなければ_まだ調べていない日と新しい3日だけを調べる():
    first = coverage.FIRST_DAY
    assert coverage.days_of([], {first, "20261229", "20261230", "20261231", "20270101"}, "20270102") == ["20261231", "20270101", "20270102"]
    assert coverage.days_of([], set(), "20261229") == [first, "20261229"]
    assert coverage.days_of(["20261201", "20261202"], {"20261201"}, "20270102") == ["20261201", "20261202"]


def test_レースの途中でためた日は_作り直す(tmp_path: Path):
    write(tmp_path, "133000", [bytes(bytearray(f"RA7{DAY}{RACE}".encode().ljust(873) + b"1525").ljust(1270) + b"\r\n")], "0B15", DAY)
    cards, path = RaceCards(shelf_of(tmp_path), ()), tmp_path / f"{DAY}.parquet"
    assert not estimate.finished(path, DAY, cards)
    path.write_bytes(b"")
    for clock, done in ((datetime(2026, 12, 28, 15, 0), False), (datetime(2026, 12, 28, 22, 0), True)):
        os.utime(path, (clock.timestamp(), clock.timestamp()))
        assert estimate.finished(path, DAY, cards) is done


def test_取れ具合の出どころは_置き場の名前():
    assert coverage.source(Path("20261228/0B30-1-150000.gz")) == "記録" and coverage.source(coverage.COPIES / "0B301.rtd") == "通知の写し" and coverage.source(Path("C:/cache/2026/0B301.rtd")) == "NV-Link の置き場"


def test_材料の重みは_前半の日だけで決めて後半の日で数える():
    rng = np.random.default_rng(1)
    days = np.repeat(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"], 60)
    table = pd.DataFrame({"date": days, "race_id": [f"r{at // 2}" for at in range(240)], "hat_q": np.exp(rng.uniform(1, 5, 240)), "live": np.exp(rng.uniform(1, 5, 240))})
    early, late = together.halves(table)
    assert set(early["date"]) == {"2026-12-01", "2026-12-02"} and len(late) == 120
    table["final"] = 1.1 * table["hat_q"] ** 0.7 * table["live"] ** 0.3
    assert together.learn(table, ["hat_q", "live"]) == pytest.approx([np.log(1.1), 0.7, 0.3])
    rows = pd.DataFrame(together.rows_of(table)).set_index("材料")
    assert rows.loc["両方", "票の重みのずれ"] == pytest.approx(1.0) and rows.loc["見積もりだけ", "票の重みのずれ"] > 1.01
    assert rows["数えたレース"].tolist() == [60, 60, 60] and not together.rows_of(table[table["race_id"].isin([f"r{at}" for at in range(70)])])          # 後半が 10 レースしか無ければ出さない


def test_期待値の線を超えた組だけを_レースごとに5点まで選ぶ():
    table = pd.DataFrame({"race_id": ["a"] * 7 + ["b"], "ev": [1.3, 1.9, 1.2, 1.1, 1.4, 1.5, 1.6, 1.25], "p": 0.1, "payout_hat": 10.0, "live": 12.0, "hat": 10.0, "final": 9.0, "paid": [0.0] * 7 + [9.0]})
    chosen = chosen_frames.pick(table, 1.2)
    assert chosen[chosen["race_id"] == "a"]["ev"].tolist() == [1.9, 1.6, 1.5, 1.4, 1.3] and len(chosen) == 6 and len(chosen_frames.pick(table, 0.0)) == 8
    row = chosen_frames.row_of(chosen)
    assert row["実際÷見積もり"] == pytest.approx(1.2) and row["確定÷実際"] == pytest.approx(0.75) and row["確定で数えた期待値"] == pytest.approx(0.9) and row["当たり"] == 1 and row["当たりの払戻÷払戻の見込み"] == pytest.approx(0.9)


def test_記録のファイルの名前から_種別とキーと取った時刻を読む(tmp_path: Path):
    file = RecordFile(write(tmp_path, "151646", [win_record("12281508"), record("馬連", {})]))
    assert (file.dataspec, file.key, file.taken) == ("0B30", RACE, datetime(2026, 12, 28, 15, 16, 46))
    assert [len(one) for one in file.records()] == [962, 2042]
