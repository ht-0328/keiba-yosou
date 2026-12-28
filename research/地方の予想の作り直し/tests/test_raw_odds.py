"""時系列オッズの元ファイルを読む部品を、架空の断面で確かめる（実データは使わない）。"""

from __future__ import annotations

import struct
import zlib

import numpy as np
import pandas as pd

from 地方の予想の作り直し.analysis import raw_odds


def o1(announced: str, kubun: str = "1", win: str = "0015", day: str = "20250105") -> bytes:
    head = f"O1{kubun}{day}{day}48010203{announced}02027777"[:42].ljust(43, "3")
    wins = f"01{win}01" + "02----00" + " " * 8 * 26
    places = "01001100150102002200350" + "2" + " " * 12 * 26
    brackets = "120012301" + " " * 9 * 35
    text = head + wins + places + brackets + "00000001234" + "00000000567" + "           " + "\r\n"
    assert len(text) == 962
    return text.encode("ascii")


def packed(bodies: list[bytes]) -> bytes:
    out = b""
    for number, body in enumerate(bodies):
        data = zlib.compressobj(9, zlib.DEFLATED, -15)
        raw = data.compress(body) + data.flush()
        name = f"{number}\\O1.txt".encode()
        out += b"PK\x03\x04" + struct.pack("<HHHHHIIIHH", 20, 0, 8, 0, 0, 0, len(raw), len(body), len(name), 0) + name + raw
    return out


def test_元ファイルの断面を_届いた順に読む_切れた所からは読まない(tmp_path):
    path = tmp_path / "a.rtd"
    data = packed([o1("01051000"), o1("01051001")])
    path.write_bytes(data + b"PK\x01\x02rest")
    assert raw_odds.records(path) == [o1("01051000"), o1("01051001")]
    path.write_bytes(data[:-5])
    assert raw_odds.records(path) == [o1("01051000")]


def test_発表時刻は_開催日の0時からの分_前日発売は負():
    assert raw_odds.minute(o1("01051030")) == 630
    assert raw_odds.minute(o1("01041800")) == 1080 - 1440
    assert raw_odds.minute(o1("12311800")) == 1080 - 5 * 1440          # 年をまたぐ
    assert raw_odds.minute(o1("00000000")) is None


def test_買う時刻に見えていた断面だけを選ぶ():
    found = [o1("01051000"), o1("01051018", win="0020"), o1("01051018", win="0021"), o1("01051019"), o1("01051031", kubun="4"), o1("01051032", kubun="5")]
    picked = raw_odds.choose(found, 630, (12, 30, 40))
    assert picked["K12"] == (618, found[2])          # 同じ分なら、あとに届いたほう。10:19 の断面は、12 分前にはまだ無い
    assert picked["K30"] == (600, found[0])
    assert "K40" not in picked
    assert picked["final"] == (632, found[5])


def test_単勝_複勝_枠連_票数を読む():
    parsed = raw_odds.parse_o1(pd.Series([o1("01051000")]))
    assert parsed["win"][0, 0] == 1.5 and np.isnan(parsed["win"][0, 1:]).all()          # 取消・発売なしは NaN
    assert parsed["place_low"][0, :2].tolist() == [1.1, 2.2] and parsed["place_high"][0, :2].tolist() == [1.5, 3.5]
    assert parsed["bracket"][0, 0, 1] == 12.3 and np.isfinite(parsed["bracket"]).sum() == 1
    assert parsed["totals"][0].tolist() == [1234.0, 567.0, 0.0]


def test_馬連を読む():
    text = "O2" + "1" + "2025010520250105" + "48010203" + "01051000" + "0202" + "7" + "0102001234001" + "0103------000" + " " * 13 * 151 + "00000009876" + "\r\n"
    assert len(text) == 2042
    parsed = raw_odds.parse_o2(pd.Series([text.encode("ascii")]))
    assert parsed["quinella"][0, 0, 1] == 123.4 and np.isfinite(parsed["quinella"]).sum() == 1
    assert parsed["totals"].tolist() == [9876.0]
