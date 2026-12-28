"""買う時刻の断面の選び方（境目・同じ分の2つ・前日発売・年またぎ・オッズの無い馬）を、架空の値で確かめる。"""

from __future__ import annotations

import pandas as pd

from 地方の予想の作り直し.analysis import a05_snapshots

KEY = "202612265410"          # 2026-12-26 の、ある競馬場の 10R（架空）


def rows(items: list[tuple]) -> pd.DataFrame:
    """(レース, 区分, 発表の月日時分, 馬番, 単勝) の並びを、断面の行にする。"""
    table = pd.DataFrame(items, columns=["key", "kubun", "announced", "horse_no", "win"])
    return table.assign(win_total=None, plo=1.1, phi=1.5)[a05_snapshots.NAMES]


def post(minutes: int, key: str = KEY) -> pd.DataFrame:
    return pd.DataFrame({"k": [int(key)], "post": [minutes]})


def build(items: list[tuple], minutes: int | None, offset: int = 12, key: str = KEY) -> pd.DataFrame:
    table = a05_snapshots.with_times(rows(items))
    return a05_snapshots.build(table, None if minutes is None else post(minutes, key), (offset,))[offset]


def test_買う時刻ちょうどの断面は使い_1分あとの断面は使わない():
    # 発走 15:00（900 分）の 12 分前は 14:48
    items = [(KEY, "1", "12261440", 1, 3.0), (KEY, "1", "12261448", 1, 4.0), (KEY, "1", "12261449", 1, 5.0)]
    now = build(items, 900)
    assert now["win"].tolist() == [4.0]
    assert now["age"].tolist() == [12]


def test_買う時刻より前の断面が無い馬は表に入らない():
    items = [(KEY, "1", "12261440", 1, 3.0), (KEY, "1", "12261455", 2, 8.0)]
    now = build(items, 900)
    assert now["horse_no"].tolist() == [1]


def test_同じ分に2つ届いたら_あとに届いたほうを使う():
    items = [(KEY, "1", "12261440", 1, 3.0), (KEY, "1", "12261440", 1, 3.6)]
    assert build(items, 900)["win"].tolist() == [3.6]


def test_オッズが0の行は断面として数えない():
    # 14:45 の断面は 0（発売前・取消の印）なので、その前の 14:40 の値を使う
    items = [(KEY, "1", "12261440", 1, 3.0), (KEY, "1", "12261445", 1, 0.0)]
    assert build(items, 900)["win"].tolist() == [3.0]


def test_前日に発表された断面は_当日の断面より前に並ぶ():
    items = [(KEY, "1", "12252300", 1, 9.0), (KEY, "1", "12261440", 1, 3.0)]
    now = build(items, 900)
    assert now["win"].tolist() == [3.0]
    assert now["win_first"].tolist() == [9.0]


def test_年をまたぐ前日発売は_1年前でなく前の日として読む():
    key = "202701015410"
    items = [(key, "1", "12312300", 1, 9.0), (key, "1", "01011440", 1, 3.0)]
    table = a05_snapshots.with_times(rows(items))
    assert table["t"].tolist() == [-60, 14 * 60 + 40]
    assert build(items, 900, key=key)["win"].tolist() == [3.0]


def test_動きの材料は_買う時刻の断面より前の値だけから作る():
    items = [(KEY, "1", "12261400", 1, 6.0), (KEY, "1", "12261438", 1, 4.0), (KEY, "1", "12261448", 1, 3.0), (KEY, "1", "12261455", 1, 2.0),
             (KEY, "2", "12261503", 1, 1.8)]
    now = build(items, 900).iloc[0]
    assert now["win"] == 3.0
    assert now["win_b10"] == 4.0          # 14:38 以前でいちばん新しい断面
    assert now["win_b45"] == 6.0
    assert now["final_win"] == 1.8        # 確定の値は答え合わせ用の列にだけ入る


def test_発走時刻が無いときは_確定の断面の発表時刻を基準にする():
    items = [(KEY, "1", "12261440", 1, 3.0), (KEY, "1", "12261452", 1, 2.5), (KEY, "2", "12261503", 1, 2.0)]
    now = build(items, None)
    assert now["win"].tolist() == [3.0]          # 15:03 の 12 分前 = 14:51 より前の断面
    assert now["ref_kind"].tolist() == ["確定の断面の発表"]


def test_発走時刻の分からないレースは表に入らない():
    items = [(KEY, "1", "12261440", 1, 3.0)]
    table = a05_snapshots.with_times(rows(items))
    other = pd.DataFrame({"k": [202612265411], "post": [900]})
    assert a05_snapshots.build(table, other, (12,))[12].empty


def test_発表の回数は買う時刻までの分だけ数える():
    before = [(KEY, "1", "12261430", 1, 3.0), (KEY, "1", "12261440", 1, 3.2)]
    after = [(KEY, "1", "12261450", 1, 9.0), (KEY, "1", "12261455", 1, 9.5)]
    assert build(before, 900)["snaps"].tolist() == [2]
    assert build(before + after, 900)["snaps"].tolist() == [2]
